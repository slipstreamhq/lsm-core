//! Pure `#![no_std]` + `alloc`, runtime-agnostic compacted actor event journal,
//! tag secondary index, snapshot store, and projection offset store built directly on
//! [`crate::LsmEngine`].
//!
//! Usable unchanged across Linux `io_uring` (`glommio-lsm` / `glommio-actors-object-store`),
//! Tokio (`s3-tokio`), and bare-metal UEFI (`glommio-metal-net::aws_s3`).
//!
//! ## Key Properties
//! - **Epoch-fenced conditional-PUT CAS:** All journal events, metadata watermarks,
//!   snapshots, tag index entries, and projection offsets live inside one epoch-fenced
//!   [`crate::LsmEngine`] prefix (stale-epoch zombie writers are permanently fenced with
//!   [`LsmError::FencedOut`]).
//! - **Zero data-block reads on cold open:** Opening a compacted tablet fetches ONLY the
//!   SSTable footers, Bloom filters, and block indexes (`2` `Range` GETs per SSTable).
//! - **O(1) Bloom-filter miss skips:** Querying an entity absent from an SSTable checks its
//!   metadata key (`NS_JOURNAL_META`) against per-SSTable [`crate::BloomFilter`]s with zero
//!   `Range` GETs.
//! - **Compaction-stable `eventsByTag` index:** Tagged events receive a strictly monotonic
//!   tablet-wide ordinal key (`NS_JOURNAL_TAG`) backed by `manifest.next_lsn`, yielding
//!   `O(log N + limit)` scans whose [`JournalProjectionOffset`] cursors never shift across
//!   flushes, leveled compaction, or failover.
//! - **Atomic group-commit & physical retention GC:** Concurrent appends, `delete_events_to`,
//!   and `save_snapshot` requests coalesce into one atomic [`KvWriteBatch`] per roundtrip,
//!   and `delete_events_to` emits point tombstones reclaimed at the bottommost LSM level.

use alloc::{
    borrow::ToOwned,
    boxed::Box,
    collections::{BTreeMap, BTreeSet, VecDeque},
    rc::Rc,
    string::String,
    vec::Vec,
};
use core::{cell::RefCell, fmt};

use s3_core::{ObjectStore, PutCondition};

use crate::{
    engine::{
        LsmBlockCache, LsmDurabilityMode, LsmEngine, LsmRuntime, LsmStoreConfig, LsmStoreMetrics,
    },
    engine_error::LsmError,
    error::LsmCoreError,
    journal_codec::{
        EntityMetaRecord, JournalEventRecord, JournalProjectionOffset, JournalSnapshotRecord,
        decode_event_key, decode_event_value, decode_meta_value, decode_offset_blob,
        decode_snapshot_value, decode_tag_key, decode_tag_value, encode_event_key,
        encode_event_prefix_end, encode_event_value, encode_meta_key, encode_meta_value,
        encode_offset_blob, encode_snapshot_key, encode_snapshot_value, encode_tag_key,
        encode_tag_prefix_end, encode_tag_value,
    },
    oneshot::LocalOneshotSender,
    pipeline::EnvelopePipeline,
    sstable::{KvManifest, KvWriteBatch, LsmKeySpace},
};

/// Upper bound on in-memory cached per-entity metadata/snapshot-seq entries.
///
/// The authoritative copies always reside in [`LsmEngine`]; when this bound is exceeded,
/// cached entries are cleared lazily and re-resolved on demand via O(1) point lookups.
const MAX_ENTITY_META_CACHE: usize = 65_536;

/// Error returned by [`LsmJournal`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LsmJournalError {
    /// Underlying [`LsmEngine`] I/O, fencing, corruption, crypto, or closed error.
    Lsm(LsmError),
    /// Optimistic concurrency sequence check failed on `append_events`.
    SequenceConflict {
        /// Entity whose sequence number conflicted.
        entity_id: String,
        /// Sequence number expected by the caller.
        expected: u64,
        /// Actual highest committed sequence number.
        actual: u64,
    },
}

impl fmt::Display for LsmJournalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lsm(err) => fmt::Display::fmt(err, f),
            Self::SequenceConflict {
                entity_id,
                expected,
                actual,
            } => write!(
                f,
                "sequence conflict for `{entity_id}`: expected {expected}, actual {actual}"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for LsmJournalError {}

impl From<LsmError> for LsmJournalError {
    fn from(err: LsmError) -> Self {
        Self::Lsm(err)
    }
}

impl From<LsmCoreError> for LsmJournalError {
    fn from(err: LsmCoreError) -> Self {
        Self::Lsm(LsmError::from(err))
    }
}

/// Configuration for [`LsmJournal`].
#[derive(Clone, Debug)]
pub struct LsmJournalConfig {
    /// Underlying [`LsmEngine`] configuration (prefix, durability, pipeline, SST block/Bloom sizes).
    pub lsm: LsmStoreConfig,
    /// Number of uncompacted WAL batches triggering automatic background MemTable flush to L0
    /// (`0` disables automatic background flush and automatic background L0 -> L1 compaction;
    /// explicit [`LsmJournal::compact_now`] always remains available).
    pub compaction_wal_batch_threshold: usize,
    /// Number of L0 SSTables required before merging L0 -> L1 (minimum `2`).
    pub l0_compaction_threshold: usize,
}

impl Default for LsmJournalConfig {
    fn default() -> Self {
        Self {
            lsm: LsmStoreConfig::default(),
            compaction_wal_batch_threshold: 8,
            l0_compaction_threshold: 4,
        }
    }
}

impl LsmJournalConfig {
    /// Creates an [`LsmJournalConfig`] rooted at `bucket_prefix`.
    #[must_use]
    pub fn new(bucket_prefix: impl Into<String>) -> Self {
        Self {
            lsm: LsmStoreConfig::new(bucket_prefix),
            ..Self::default()
        }
    }

    /// Sets the underlying [`LsmDurabilityMode`].
    #[must_use]
    pub const fn with_durability(mut self, durability: LsmDurabilityMode) -> Self {
        self.lsm.durability = durability;
        self
    }

    /// Sets the compression + optional KMS envelope [`EnvelopePipeline`].
    #[must_use]
    pub fn with_pipeline(mut self, pipeline: EnvelopePipeline) -> Self {
        self.lsm.pipeline = pipeline;
        self
    }

    /// Sets the maximum write ops coalesced into one group-commit batch.
    #[must_use]
    pub const fn with_max_batch_ops(mut self, max_ops: usize) -> Self {
        self.lsm.max_batch_ops = if max_ops == 0 { 1 } else { max_ops };
        self
    }

    /// Sets the target SSTable data block size in bytes.
    #[must_use]
    pub const fn with_sst_block_bytes(mut self, bytes: usize) -> Self {
        self.lsm.sst_block_bytes = bytes;
        self
    }

    /// Sets the Bloom filter bits per key inside compacted SSTables.
    #[must_use]
    pub const fn with_bloom_bits_per_key(mut self, bits: usize) -> Self {
        self.lsm.bloom_bits_per_key = bits;
        self
    }

    /// Sets the automatic background WAL-batch flush threshold (`0` disables auto compaction).
    #[must_use]
    pub const fn with_compaction_wal_batch_threshold(mut self, threshold: usize) -> Self {
        self.compaction_wal_batch_threshold = threshold;
        self
    }

    /// Sets the L0 SSTable count triggering L0 -> L1 merge compaction (minimum `2`).
    #[must_use]
    pub const fn with_l0_compaction_threshold(mut self, threshold: usize) -> Self {
        self.l0_compaction_threshold = if threshold < 2 { 2 } else { threshold };
        self
    }

    /// Sets the bounded async failover prefetch concurrency.
    #[must_use]
    pub const fn with_prefetch_concurrency(mut self, concurrency: usize) -> Self {
        self.lsm.prefetch_concurrency = if concurrency == 0 { 1 } else { concurrency };
        self
    }

    /// Sets the background compaction I/O shares hint.
    #[must_use]
    pub const fn with_compaction_io_shares(mut self, shares: usize) -> Self {
        self.lsm.compaction_io_shares = shares;
        self
    }

    /// Sets the active MemTable auto-freeze threshold in bytes.
    #[must_use]
    pub const fn with_memtable_max_bytes(mut self, bytes: usize) -> Self {
        self.lsm.memtable_max_bytes = if bytes < 256 { 256 } else { bytes };
        self
    }

    /// Produces the effective [`LsmStoreConfig`] passed to [`LsmEngine::open_shared_at`].
    #[must_use]
    pub fn effective_lsm_config(&self) -> LsmStoreConfig {
        let mut cfg = self.lsm.clone();
        cfg.l0_compaction_threshold = if self.compaction_wal_batch_threshold == 0 {
            0
        } else {
            self.l0_compaction_threshold.max(2)
        };
        cfg
    }
}

/// Point-in-time telemetry snapshot for [`LsmJournal`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LsmJournalMetrics {
    /// Total entity append requests committed.
    pub append_requests: u64,
    /// Total WAL batch objects uploaded to the object store.
    pub wal_batches_uploaded: u64,
    /// Total SSTables produced by flushes and leveled compaction.
    pub sstables_compacted: u64,
    /// Total obsolete WAL/SSTable objects deleted after manifest CAS.
    pub objects_gc_deleted: u64,
    /// Total SSTables skipped in O(1) via [`crate::BloomFilter`] with zero `Range` GETs.
    pub bloom_skips: u64,
    /// Total SSTable data blocks read via partial `Range` GETs from the object store.
    pub sst_range_gets: u64,
    /// Total SSTable data blocks served directly from the local [`LsmBlockCache`].
    pub sst_cache_hits: u64,
    /// Total snapshots saved.
    pub snapshots_saved: u64,
    /// Total conditional-PUT manifest CAS retries resolved cleanly.
    pub manifest_cas_retries: u64,
    /// Total point tombstones reclaimed during bottommost leveled compaction.
    pub tombstones_reclaimed: u64,
    /// Raw underlying [`LsmStoreMetrics`].
    pub lsm: LsmStoreMetrics,
}

/// One event item passed to [`LsmJournal::append_events_with_timestamps`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalAppendItem {
    /// Event persistence timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Optional event tags for `eventsByTag` projection queries.
    pub tags: Vec<String>,
    /// Raw encoded event bytes.
    pub payload: Vec<u8>,
}

enum PendingJournalKind {
    Append {
        entity_id: String,
        expected_seq_nr: u64,
        items: Vec<JournalAppendItem>,
    },
    DeleteTo {
        entity_id: String,
        to_seq_nr: u64,
    },
    SaveSnapshot {
        entity_id: String,
        seq_nr: u64,
        timestamp_ns: u64,
        payload: Vec<u8>,
    },
}

struct PendingJournalOp {
    kind: PendingJournalKind,
    reply: LocalOneshotSender<Result<u64, LsmJournalError>>,
}

struct JournalState {
    config: LsmJournalConfig,
    entity_meta: BTreeMap<String, EntityMetaRecord>,
    entity_snap_seq: BTreeMap<String, u64>,
    next_tag_ordinal: u64,
    pending_ops: VecDeque<PendingJournalOp>,
    write_driver_running: bool,
    closed: bool,
    append_requests: u64,
    snapshots_saved: u64,
}

impl JournalState {
    fn cache_meta(&mut self, entity_id: String, meta: EntityMetaRecord) {
        if self.entity_meta.len() >= MAX_ENTITY_META_CACHE && !self.entity_meta.contains_key(&entity_id)
        {
            self.entity_meta.clear();
        }
        self.entity_meta.insert(entity_id, meta);
    }

    fn cache_snap_seq(&mut self, entity_id: String, seq_nr: u64) {
        if self.entity_snap_seq.len() >= MAX_ENTITY_META_CACHE
            && !self.entity_snap_seq.contains_key(&entity_id)
        {
            self.entity_snap_seq.clear();
        }
        self.entity_snap_seq.insert(entity_id, seq_nr);
    }
}

/// Shard-local, epoch-fenced, `#![no_std]` compacted actor event journal, snapshot store,
/// and projection offset store backed directly by [`LsmEngine`].
///
/// Cloning is cheap (`Rc`) and shares the underlying [`LsmEngine`] lease, MemTables,
/// Bloom/index caches, block cache, and group-commit write coalescer.
pub struct LsmJournal<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> {
    engine: LsmEngine<S, C, Rt>,
    state: Rc<RefCell<JournalState>>,
}

impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> Clone for LsmJournal<S, C, Rt> {
    fn clone(&self) -> Self {
        Self {
            engine: self.engine.clone(),
            state: Rc::clone(&self.state),
        }
    }
}

impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> fmt::Debug for LsmJournal<S, C, Rt> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let st = self.state.borrow();
        f.debug_struct("LsmJournal")
            .field("engine", &self.engine)
            .field("cached_entities", &st.entity_meta.len())
            .field("append_requests", &st.append_requests)
            .field("snapshots_saved", &st.snapshots_saved)
            .finish()
    }
}

impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> LsmJournal<S, C, Rt> {
    /// Opens an [`LsmJournal`] rooted at `config.lsm.bucket_prefix` with monotonic `fence_epoch`.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on invalid prefix, fencing (`FencedOut`), I/O, or corruption.
    pub async fn open(
        store: S,
        cache: C,
        runtime: Rt,
        config: LsmJournalConfig,
        fence_epoch: u64,
    ) -> Result<Self, LsmJournalError> {
        let keys = LsmKeySpace::new(&config.lsm.bucket_prefix)?;
        Self::open_shared_at(Rc::new(store), cache, runtime, config, keys, fence_epoch).await
    }

    /// Opens an [`LsmJournal`] at an explicit [`LsmKeySpace`] and `fence_epoch`.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on fencing, I/O, or corruption errors.
    pub async fn open_at(
        store: S,
        cache: C,
        runtime: Rt,
        config: LsmJournalConfig,
        keys: LsmKeySpace,
        fence_epoch: u64,
    ) -> Result<Self, LsmJournalError> {
        Self::open_shared_at(Rc::new(store), cache, runtime, config, keys, fence_epoch).await
    }

    /// Opens an [`LsmJournal`] sharing an existing `Rc<S>` object store at `keys` and `fence_epoch`.
    ///
    /// Cold open fetches ONLY SSTable footers + Bloom/index metadata (`2` `Range` GETs per
    /// SSTable, zero data blocks) and replays any uncompacted WAL batches into the MemTable.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on fencing, I/O, or corruption errors.
    pub async fn open_shared_at(
        store: Rc<S>,
        cache: C,
        runtime: Rt,
        config: LsmJournalConfig,
        keys: LsmKeySpace,
        fence_epoch: u64,
    ) -> Result<Self, LsmJournalError> {
        let lsm_cfg = config.effective_lsm_config();
        let engine =
            LsmEngine::open_shared_at(store, cache, runtime, lsm_cfg, keys, fence_epoch).await?;
        let next_tag_ordinal = engine.manifest().next_lsn.max(1);
        Ok(Self {
            engine,
            state: Rc::new(RefCell::new(JournalState {
                config,
                entity_meta: BTreeMap::new(),
                entity_snap_seq: BTreeMap::new(),
                next_tag_ordinal,
                pending_ops: VecDeque::new(),
                write_driver_running: false,
                closed: false,
                append_requests: 0,
                snapshots_saved: 0,
            })),
        })
    }

    /// Borrows the underlying [`LsmEngine`].
    #[inline]
    #[must_use]
    pub const fn engine(&self) -> &LsmEngine<S, C, Rt> {
        &self.engine
    }

    /// Returns this journal's monotonic lease fencing epoch.
    #[inline]
    #[must_use]
    pub fn fence_epoch(&self) -> u64 {
        self.engine.fence_epoch()
    }

    /// Returns `Some(newer_epoch)` if this handle was fenced out by a newer owner.
    #[inline]
    #[must_use]
    pub fn fenced_by(&self) -> Option<u64> {
        self.engine.fenced_by()
    }

    /// Returns a cloned snapshot of the underlying leveled [`KvManifest`].
    #[must_use]
    pub fn manifest(&self) -> KvManifest {
        self.engine.manifest()
    }

    /// Returns this journal's normalized [`LsmKeySpace`].
    #[must_use]
    pub fn key_space(&self) -> LsmKeySpace {
        self.engine.key_space()
    }

    /// Returns a point-in-time [`LsmJournalMetrics`] snapshot.
    #[must_use]
    pub fn metrics(&self) -> LsmJournalMetrics {
        let lsm = self.engine.metrics();
        let st = self.state.borrow();
        LsmJournalMetrics {
            append_requests: st.append_requests,
            wal_batches_uploaded: lsm.wal_batches_uploaded,
            sstables_compacted: lsm.memtables_flushed.saturating_add(lsm.sstables_compacted),
            objects_gc_deleted: lsm.objects_gc_deleted,
            bloom_skips: lsm.bloom_skips,
            sst_range_gets: lsm.sst_range_gets,
            sst_cache_hits: lsm.sst_cache_hits,
            snapshots_saved: st.snapshots_saved,
            manifest_cas_retries: lsm.manifest_cas_retries,
            tombstones_reclaimed: lsm.tombstones_reclaimed,
            lsm,
        }
    }

    /// Resolves and returns the highest committed sequence number for `entity_id` (`0` if unseen).
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on invalid `entity_id`, closed store, I/O, or corruption.
    pub async fn entity_last_seq(&self, entity_id: &str) -> Result<u64, LsmJournalError> {
        Ok(self.resolve_entity_meta(entity_id).await?.last_seq_nr)
    }

    /// Appends raw encoded events (with optional per-event tags) for `entity_id` with optimistic
    /// `expected_seq_nr` verification, coalesced through the shard's group-commit write driver.
    ///
    /// # Errors
    /// Returns [`LsmJournalError::SequenceConflict`] on `expected_seq_nr` mismatch, or
    /// [`LsmJournalError::Lsm`] on validation, fencing, closed, or I/O failure.
    pub async fn append_events(
        &self,
        entity_id: &str,
        expected_seq_nr: u64,
        timestamp_ns: u64,
        events: Vec<Vec<u8>>,
        tags: Vec<Vec<String>>,
    ) -> Result<u64, LsmJournalError> {
        if events.is_empty() {
            return Ok(expected_seq_nr);
        }
        let items: Vec<JournalAppendItem> = events
            .into_iter()
            .enumerate()
            .map(|(i, payload)| JournalAppendItem {
                timestamp_ns,
                tags: tags.get(i).cloned().unwrap_or_default(),
                payload,
            })
            .collect();
        self.append_events_with_timestamps(entity_id, expected_seq_nr, items)
            .await
    }

    /// Appends raw encoded events carrying explicit per-event timestamps for `entity_id`.
    ///
    /// # Errors
    /// Returns [`LsmJournalError::SequenceConflict`] on `expected_seq_nr` mismatch, or
    /// [`LsmJournalError::Lsm`] on validation, fencing, closed, or I/O failure.
    pub async fn append_events_with_timestamps(
        &self,
        entity_id: &str,
        expected_seq_nr: u64,
        items: Vec<JournalAppendItem>,
    ) -> Result<u64, LsmJournalError> {
        if items.is_empty() {
            return Ok(expected_seq_nr);
        }
        // Fail fast on invalid entity_id / tags / value bounds before enqueuing.
        let _ = encode_meta_key(entity_id)?;
        for item in &items {
            let _ = encode_event_value(item.timestamp_ns, &item.tags, &item.payload)?;
            if !item.tags.is_empty() {
                let _ = encode_tag_value(
                    entity_id,
                    1,
                    item.timestamp_ns,
                    &item.tags,
                    &item.payload,
                )?;
                for tag in &item.tags {
                    let _ = encode_tag_key(tag, 1)?;
                }
            }
        }
        self.enqueue_write(PendingJournalKind::Append {
            entity_id: entity_id.to_owned(),
            expected_seq_nr,
            items,
        })
        .await
    }

    /// Records a durable `delete_events_to` retention watermark for `entity_id` and emits
    /// point tombstones for existing events `<= to_seq_nr` so leveled compaction reclaims them.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on validation, fencing, closed, or I/O failure.
    pub async fn delete_events_to(
        &self,
        entity_id: &str,
        to_seq_nr: u64,
    ) -> Result<(), LsmJournalError> {
        if to_seq_nr == 0 {
            return Ok(());
        }
        let _ = encode_meta_key(entity_id)?;
        let _ = self
            .enqueue_write(PendingJournalKind::DeleteTo {
                entity_id: entity_id.to_owned(),
                to_seq_nr,
            })
            .await?;
        Ok(())
    }

    /// Loads persisted event records for `entity_id` with `seq_nr >= from_seq_nr`.
    ///
    /// Performs an O(1) Bloom-filtered point lookup on `entity_id`'s metadata key first,
    /// returning immediately with zero S3 `Range` GETs if `entity_id` does not exist or has
    /// no events `>= max(from_seq_nr, deleted_to + 1)`.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on validation, closed store, I/O, or corruption errors.
    pub async fn load_events(
        &self,
        entity_id: &str,
        from_seq_nr: u64,
    ) -> Result<Vec<JournalEventRecord>, LsmJournalError> {
        if self.state.borrow().closed || self.engine.is_closed() {
            return Err(LsmJournalError::Lsm(LsmError::Closed));
        }
        let meta = self.resolve_entity_meta(entity_id).await?;
        let effective_from = from_seq_nr.max(meta.deleted_to.saturating_add(1));
        if meta.last_seq_nr == 0 || effective_from > meta.last_seq_nr {
            return Ok(Vec::new());
        }
        let start = encode_event_key(entity_id, effective_from)?;
        let end = encode_event_prefix_end(entity_id)?;
        let raw_pairs = self
            .engine
            .scan_range(Some(&start), Some(&end), usize::MAX)
            .await?;
        let mut out = Vec::with_capacity(raw_pairs.len());
        for (k, v) in raw_pairs {
            let (pid, seq_nr) = decode_event_key(&k)?;
            if pid == entity_id && seq_nr >= effective_from {
                out.push(decode_event_value(pid, seq_nr, &v)?);
            }
        }
        Ok(out)
    }

    /// Loads up to `limit` tagged events matching `tag` strictly after `after_offset` using
    /// the compaction-stable LSM tag secondary index (`O(log N + limit)`).
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on invalid tag, closed store, I/O, or corruption errors.
    pub async fn load_events_by_tag(
        &self,
        tag: &str,
        after_offset: Option<JournalProjectionOffset>,
        limit: usize,
    ) -> Result<Vec<(JournalProjectionOffset, JournalEventRecord)>, LsmJournalError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        if self.state.borrow().closed || self.engine.is_closed() {
            return Err(LsmJournalError::Lsm(LsmError::Closed));
        }
        let start_ord = match after_offset {
            None => 0u64,
            Some(off) if off.segment_id > 0 => return Ok(Vec::new()),
            Some(off) => match off.position.checked_add(1) {
                Some(next) => next,
                None => return Ok(Vec::new()),
            },
        };
        let start = encode_tag_key(tag, start_ord)?;
        let end = encode_tag_prefix_end(tag)?;
        let raw_pairs = self.engine.scan_range(Some(&start), Some(&end), limit).await?;
        let mut out = Vec::with_capacity(raw_pairs.len());
        for (k, v) in raw_pairs {
            let (_decoded_tag, ord) = decode_tag_key(&k)?;
            let off = JournalProjectionOffset::new(0, ord);
            if after_offset.is_none_or(|after| off > after) {
                out.push((off, decode_tag_value(&v)?));
            }
        }
        Ok(out)
    }

    /// Atomically saves a snapshot for `entity_id` at `seq_nr`, ignoring older snapshots
    /// (`seq_nr < existing_seq_nr`) and advancing `entity_last_seq` monotonically.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on validation, fencing, closed, or I/O failure.
    pub async fn save_snapshot(
        &self,
        entity_id: &str,
        seq_nr: u64,
        timestamp_ns: u64,
        payload: &[u8],
    ) -> Result<(), LsmJournalError> {
        let _ = encode_snapshot_key(entity_id)?;
        let _ = encode_snapshot_value(seq_nr, timestamp_ns, payload)?;
        let _ = self
            .enqueue_write(PendingJournalKind::SaveSnapshot {
                entity_id: entity_id.to_owned(),
                seq_nr,
                timestamp_ns,
                payload: payload.to_vec(),
            })
            .await?;
        Ok(())
    }

    /// Loads the newest snapshot for `entity_id`, if any exists.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on validation, closed store, I/O, or corruption errors.
    pub async fn load_latest_snapshot(
        &self,
        entity_id: &str,
    ) -> Result<Option<JournalSnapshotRecord>, LsmJournalError> {
        if self.state.borrow().closed || self.engine.is_closed() {
            return Err(LsmJournalError::Lsm(LsmError::Closed));
        }
        let key = encode_snapshot_key(entity_id)?;
        let Some(raw) = self.engine.get(&key).await? else {
            return Ok(None);
        };
        let snap = decode_snapshot_value(&raw)?;
        self.state
            .borrow_mut()
            .cache_snap_seq(entity_id.to_owned(), snap.seq_nr);
        Ok(Some(snap))
    }

    /// Loads the persisted CRC32C-verified projection offset for `projection_name`, if any exists.
    ///
    /// Stored under `offsets/<hex>.off` outside the event MemTable so reader checkpoints never
    /// create extra event L0 SSTables or perturb compaction schedules.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on validation, closed store, I/O, or corruption errors.
    pub async fn load_offset(
        &self,
        projection_name: &str,
    ) -> Result<Option<JournalProjectionOffset>, LsmJournalError> {
        if self.state.borrow().closed || self.engine.is_closed() {
            return Err(LsmJournalError::Lsm(LsmError::Closed));
        }
        let key = self.engine.key_space().offset_key(projection_name)?;
        let store = self.engine.store();
        match store.get(&key).await.map_err(LsmError::from) {
            Ok(out) => Ok(Some(decode_offset_blob(&out.bytes)?)),
            Err(LsmError::NotFound(_)) => Ok(None),
            Err(err) => Err(LsmJournalError::Lsm(err)),
        }
    }

    /// Persists a CRC32C-verified projection offset checkpoint for `projection_name`.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on validation, fencing, closed, or I/O failure.
    pub async fn save_offset(
        &self,
        projection_name: &str,
        offset: JournalProjectionOffset,
    ) -> Result<(), LsmJournalError> {
        if self.state.borrow().closed || self.engine.is_closed() {
            return Err(LsmJournalError::Lsm(LsmError::Closed));
        }
        if let Some(newer) = self.engine.fenced_by() {
            return Err(LsmJournalError::Lsm(LsmError::FencedOut {
                prefix: self.engine.key_space().base_prefix().to_owned(),
                local_epoch: self.engine.fence_epoch(),
                observed_epoch: newer,
            }));
        }
        let key = self.engine.key_space().offset_key(projection_name)?;
        let blob = encode_offset_blob(offset).to_vec();
        let store = self.engine.store();
        store
            .put(&key, blob, PutCondition::Overwrite)
            .await
            .map_err(LsmError::from)?;
        Ok(())
    }

    /// Flushes all active and frozen MemTables durably into L0 SSTables and GC-deletes
    /// covered WAL batches.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on fencing, closed, or object-store failure.
    pub async fn flush(&self) -> Result<usize, LsmJournalError> {
        Ok(self.engine.flush().await?)
    }

    /// Runs one journal compaction step:
    /// 1. If MemTables hold unflushed records (or WAL batches remain), flushes them into one
    ///    L0 SSTable and GC-deletes the covered WAL batches.
    /// 2. Otherwise, if `levels[0].len() >= l0_compaction_threshold` (or any deeper level
    ///    exceeds its byte budget), merges overlapping SSTables down one level.
    ///
    /// Returns the number of flushed MemTables or compacted source SSTables (`0` if idle).
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on fencing, closed, or object-store failure.
    pub async fn compact_now(&self) -> Result<usize, LsmJournalError> {
        if self.state.borrow().closed || self.engine.is_closed() {
            return Err(LsmJournalError::Lsm(LsmError::Closed));
        }
        if let Some(newer) = self.engine.fenced_by() {
            return Err(LsmJournalError::Lsm(LsmError::FencedOut {
                prefix: self.engine.key_space().base_prefix().to_owned(),
                local_epoch: self.engine.fence_epoch(),
                observed_epoch: newer,
            }));
        }
        if self.engine.has_pending_memtable() {
            return Ok(self.engine.flush().await?);
        }
        let l0_thresh = self.state.borrow().config.l0_compaction_threshold.max(2);
        let l0_ready = self.engine.level_sst_count(0) >= l0_thresh;
        let deeper_over_budget = {
            let manifest = self.engine.manifest();
            let policy = self.engine.config().compaction_policy();
            (1..manifest.levels.len().saturating_sub(1))
                .any(|lvl| manifest.level_bytes(lvl) > policy.level_max_bytes(lvl))
        };
        if l0_ready || deeper_over_budget {
            return Ok(self.engine.compact_now().await?);
        }
        Ok(0)
    }

    /// Flushes all MemTables and runs leveled compaction until Level 0 is empty and every
    /// deeper level satisfies its byte budget.
    ///
    /// # Errors
    /// Returns [`LsmJournalError`] on fencing, closed, or object-store failure.
    pub async fn compact_all(&self) -> Result<usize, LsmJournalError> {
        Ok(self.engine.compact_all().await?)
    }

    /// Gracefully flushes buffered MemTables and closes this handle.
    ///
    /// # Errors
    /// Never fails in normal shutdown; pending writers receive [`LsmError::Closed`].
    pub async fn close(&self) -> Result<(), LsmJournalError> {
        let pending = {
            let mut st = self.state.borrow_mut();
            st.closed = true;
            core::mem::take(&mut st.pending_ops)
        };
        for op in pending {
            let _ = op.reply.send(Err(LsmJournalError::Lsm(LsmError::Closed)));
        }
        self.engine.close().await?;
        Ok(())
    }

    async fn enqueue_write(&self, kind: PendingJournalKind) -> Result<u64, LsmJournalError> {
        let (reply, rx) = LocalOneshotSender::<Result<u64, LsmJournalError>>::channel();
        let spawn_rt = {
            let mut st = self.state.borrow_mut();
            if st.closed || self.engine.is_closed() {
                return Err(LsmJournalError::Lsm(LsmError::Closed));
            }
            if let Some(newer) = self.engine.fenced_by() {
                return Err(LsmJournalError::Lsm(LsmError::FencedOut {
                    prefix: self.engine.key_space().base_prefix().to_owned(),
                    local_epoch: self.engine.fence_epoch(),
                    observed_epoch: newer,
                }));
            }
            st.pending_ops.push_back(PendingJournalOp { kind, reply });
            if !st.write_driver_running {
                st.write_driver_running = true;
                Some(self.engine.runtime())
            } else {
                None
            }
        };
        if let Some(rt) = spawn_rt {
            let this = self.clone();
            rt.spawn_foreground(Box::pin(async move {
                this.drive_write_batches().await;
            }));
        }
        match rx.await {
            Ok(res) => res,
            Err(()) => Err(LsmJournalError::Lsm(LsmError::Closed)),
        }
    }

    async fn resolve_entity_meta(
        &self,
        entity_id: &str,
    ) -> Result<EntityMetaRecord, LsmJournalError> {
        if let Some(&cached) = self.state.borrow().entity_meta.get(entity_id) {
            return Ok(cached);
        }
        let key = encode_meta_key(entity_id)?;
        let meta = match self.engine.get(&key).await? {
            Some(raw) => decode_meta_value(&raw)?,
            None => EntityMetaRecord::default(),
        };
        self.state
            .borrow_mut()
            .cache_meta(entity_id.to_owned(), meta);
        Ok(meta)
    }

    async fn resolve_entity_snap_seq(&self, entity_id: &str) -> Result<u64, LsmJournalError> {
        if let Some(&cached) = self.state.borrow().entity_snap_seq.get(entity_id) {
            return Ok(cached);
        }
        let key = encode_snapshot_key(entity_id)?;
        let seq = match self.engine.get(&key).await? {
            Some(raw) => decode_snapshot_value(&raw)?.seq_nr,
            None => 0,
        };
        self.state
            .borrow_mut()
            .cache_snap_seq(entity_id.to_owned(), seq);
        Ok(seq)
    }

    async fn scan_entity_event_keys_up_to(
        &self,
        entity_id: &str,
        upper_seq: u64,
    ) -> Result<Vec<(u64, Vec<u8>)>, LsmJournalError> {
        let start = encode_event_key(entity_id, 1)?;
        let end = match upper_seq.checked_add(1) {
            Some(next) => encode_event_key(entity_id, next)?,
            None => encode_event_prefix_end(entity_id)?,
        };
        let pairs = self
            .engine
            .scan_range(Some(&start), Some(&end), usize::MAX)
            .await?;
        let mut list = Vec::with_capacity(pairs.len());
        for (k, _) in pairs {
            if let Ok((_, seq_nr)) = decode_event_key(&k) {
                list.push((seq_nr, k));
            }
        }
        Ok(list)
    }

    async fn drive_write_batches(&self) {
        struct DriverGuard {
            state: Rc<RefCell<JournalState>>,
        }
        impl Drop for DriverGuard {
            fn drop(&mut self) {
                self.state.borrow_mut().write_driver_running = false;
            }
        }
        let _guard = DriverGuard {
            state: Rc::clone(&self.state),
        };

        loop {
            let ops = {
                let mut st = self.state.borrow_mut();
                if st.pending_ops.is_empty() || st.closed {
                    return;
                }
                let max_ops = st.config.lsm.max_batch_ops.max(1);
                let mut batch = Vec::with_capacity(st.pending_ops.len().min(max_ops));
                while batch.len() < max_ops {
                    if let Some(op) = st.pending_ops.pop_front() {
                        batch.push(op);
                    } else {
                        break;
                    }
                }
                batch
            };
            self.execute_batch(ops).await;
        }
    }

    async fn execute_batch(&self, ops: Vec<PendingJournalOp>) {
        // Phase 1: resolve cold metadata, snapshot watermarks, and keys to physically delete
        // without holding any RefCell borrow across `.await`.
        let mut meta_ids: BTreeSet<String> = BTreeSet::new();
        let mut snap_ids: BTreeSet<String> = BTreeSet::new();
        let mut delete_scans: BTreeMap<String, u64> = BTreeMap::new();
        for op in &ops {
            match &op.kind {
                PendingJournalKind::Append { entity_id, .. } => {
                    meta_ids.insert(entity_id.clone());
                }
                PendingJournalKind::DeleteTo {
                    entity_id,
                    to_seq_nr,
                } => {
                    meta_ids.insert(entity_id.clone());
                    let slot = delete_scans.entry(entity_id.clone()).or_insert(0);
                    if *to_seq_nr > *slot {
                        *slot = *to_seq_nr;
                    }
                }
                PendingJournalKind::SaveSnapshot { entity_id, .. } => {
                    meta_ids.insert(entity_id.clone());
                    snap_ids.insert(entity_id.clone());
                }
            }
        }

        let mut staged_meta: BTreeMap<String, EntityMetaRecord> = BTreeMap::new();
        for pid in meta_ids {
            match self.resolve_entity_meta(&pid).await {
                Ok(m) => {
                    staged_meta.insert(pid, m);
                }
                Err(err) => {
                    for op in ops {
                        let _ = op.reply.send(Err(err.clone()));
                    }
                    return;
                }
            }
        }

        let mut staged_snap_seq: BTreeMap<String, u64> = BTreeMap::new();
        for pid in snap_ids {
            match self.resolve_entity_snap_seq(&pid).await {
                Ok(seq) => {
                    staged_snap_seq.insert(pid, seq);
                }
                Err(err) => {
                    for op in ops {
                        let _ = op.reply.send(Err(err.clone()));
                    }
                    return;
                }
            }
        }

        let mut existing_keys_to_delete: BTreeMap<String, Vec<(u64, Vec<u8>)>> = BTreeMap::new();
        for (pid, max_del_seq) in delete_scans {
            let meta = staged_meta.get(&pid).copied().unwrap_or_default();
            let upper_seq = max_del_seq.min(meta.last_seq_nr);
            if upper_seq == 0 {
                continue;
            }
            let scan_res = self.scan_entity_event_keys_up_to(&pid, upper_seq).await;
            match scan_res {
                Ok(list) => {
                    existing_keys_to_delete.insert(pid, list);
                }
                Err(err) => {
                    for op in ops {
                        let _ = op.reply.send(Err(err.clone()));
                    }
                    return;
                }
            }
        }

        // Phase 2: validate optimistic concurrency and build one atomic KvWriteBatch.
        let mut tag_ord = self
            .state
            .borrow()
            .next_tag_ordinal
            .max(self.engine.manifest().next_lsn)
            .max(1);
        let mut kv_batch = KvWriteBatch::new();
        let mut batch_written_events: BTreeMap<String, Vec<(u64, Vec<u8>)>> = BTreeMap::new();
        let mut accepted: Vec<(LocalOneshotSender<Result<u64, LsmJournalError>>, u64)> = Vec::new();
        let mut appends_in_batch = 0u64;
        let mut snaps_in_batch = 0u64;

        for op in ops {
            match op.kind {
                PendingJournalKind::Append {
                    entity_id,
                    expected_seq_nr,
                    items,
                } => {
                    let mut meta = staged_meta.get(&entity_id).copied().unwrap_or_default();
                    if meta.last_seq_nr != expected_seq_nr {
                        let _ = op.reply.send(Err(LsmJournalError::SequenceConflict {
                            entity_id,
                            expected: expected_seq_nr,
                            actual: meta.last_seq_nr,
                        }));
                        continue;
                    }
                    let mut seq = meta.last_seq_nr;
                    let mut staged_ops: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
                    let mut written_for_pid: Vec<(u64, Vec<u8>)> = Vec::new();
                    let mut local_tag_ord = tag_ord;
                    let mut encode_err: Option<LsmCoreError> = None;

                    for item in items {
                        seq = seq.saturating_add(1);
                        let ev_key = match encode_event_key(&entity_id, seq) {
                            Ok(k) => k,
                            Err(e) => {
                                encode_err = Some(e);
                                break;
                            }
                        };
                        let ev_val =
                            match encode_event_value(item.timestamp_ns, &item.tags, &item.payload) {
                                Ok(v) => v,
                                Err(e) => {
                                    encode_err = Some(e);
                                    break;
                                }
                            };
                        written_for_pid.push((seq, ev_key.clone()));
                        staged_ops.push((ev_key, ev_val));

                        if !item.tags.is_empty() {
                            let ord = local_tag_ord;
                            local_tag_ord = local_tag_ord.saturating_add(1);
                            let tag_val = match encode_tag_value(
                                &entity_id,
                                seq,
                                item.timestamp_ns,
                                &item.tags,
                                &item.payload,
                            ) {
                                Ok(v) => v,
                                Err(e) => {
                                    encode_err = Some(e);
                                    break;
                                }
                            };
                            for tag in &item.tags {
                                match encode_tag_key(tag, ord) {
                                    Ok(tk) => staged_ops.push((tk, tag_val.clone())),
                                    Err(e) => {
                                        encode_err = Some(e);
                                        break;
                                    }
                                }
                            }
                            if encode_err.is_some() {
                                break;
                            }
                        }
                    }

                    let meta_key = match encode_meta_key(&entity_id) {
                        Ok(k) => k,
                        Err(e) => {
                            let _ = op.reply.send(Err(LsmJournalError::from(e)));
                            continue;
                        }
                    };
                    if let Some(e) = encode_err {
                        let _ = op.reply.send(Err(LsmJournalError::from(e)));
                        continue;
                    }

                    tag_ord = local_tag_ord;
                    meta.last_seq_nr = seq;
                    staged_meta.insert(entity_id.clone(), meta);
                    for (k, v) in staged_ops {
                        kv_batch.put(k, v);
                    }
                    kv_batch.put(meta_key, encode_meta_value(meta).to_vec());
                    batch_written_events
                        .entry(entity_id)
                        .or_default()
                        .extend(written_for_pid);
                    appends_in_batch += 1;
                    accepted.push((op.reply, seq));
                }
                PendingJournalKind::DeleteTo {
                    entity_id,
                    to_seq_nr,
                } => {
                    let meta_key = match encode_meta_key(&entity_id) {
                        Ok(k) => k,
                        Err(e) => {
                            let _ = op.reply.send(Err(LsmJournalError::from(e)));
                            continue;
                        }
                    };
                    if let Some(existing) = existing_keys_to_delete.get(&entity_id) {
                        for (seq_nr, k) in existing {
                            if *seq_nr <= to_seq_nr {
                                kv_batch.delete(k.clone());
                            }
                        }
                    }
                    if let Some(in_batch) = batch_written_events.get(&entity_id) {
                        for (seq_nr, k) in in_batch {
                            if *seq_nr <= to_seq_nr {
                                kv_batch.delete(k.clone());
                            }
                        }
                    }
                    let mut meta = staged_meta.get(&entity_id).copied().unwrap_or_default();
                    if to_seq_nr > meta.deleted_to {
                        meta.deleted_to = to_seq_nr;
                    }
                    if to_seq_nr > meta.last_seq_nr {
                        meta.last_seq_nr = to_seq_nr;
                    }
                    staged_meta.insert(entity_id, meta);
                    kv_batch.put(meta_key, encode_meta_value(meta).to_vec());
                    accepted.push((op.reply, to_seq_nr));
                }
                PendingJournalKind::SaveSnapshot {
                    entity_id,
                    seq_nr,
                    timestamp_ns,
                    payload,
                } => {
                    let snap_key = match encode_snapshot_key(&entity_id) {
                        Ok(k) => k,
                        Err(e) => {
                            let _ = op.reply.send(Err(LsmJournalError::from(e)));
                            continue;
                        }
                    };
                    let snap_val = match encode_snapshot_value(seq_nr, timestamp_ns, &payload) {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = op.reply.send(Err(LsmJournalError::from(e)));
                            continue;
                        }
                    };
                    let existing_snap = staged_snap_seq.get(&entity_id).copied().unwrap_or(0);
                    if seq_nr >= existing_snap {
                        kv_batch.put(snap_key, snap_val);
                        staged_snap_seq.insert(entity_id.clone(), seq_nr);
                    }
                    let mut meta = staged_meta.get(&entity_id).copied().unwrap_or_default();
                    if seq_nr > meta.last_seq_nr {
                        meta.last_seq_nr = seq_nr;
                        if let Ok(mk) = encode_meta_key(&entity_id) {
                            kv_batch.put(mk, encode_meta_value(meta).to_vec());
                        }
                        staged_meta.insert(entity_id, meta);
                    }
                    snaps_in_batch += 1;
                    accepted.push((op.reply, seq_nr));
                }
            }
        }

        if accepted.is_empty() {
            return;
        }

        // Phase 3: commit durably via LsmEngine BEFORE mutating cached entity watermarks.
        if !kv_batch.is_empty()
            && let Err(err) = self.engine.write_batch(kv_batch).await
        {
            let jerr = LsmJournalError::Lsm(err);
            for (reply, _) in accepted {
                let _ = reply.send(Err(jerr.clone()));
            }
            return;
        }

        let spawn_flush_rt = {
            let mut st = self.state.borrow_mut();
            for (pid, meta) in staged_meta {
                st.cache_meta(pid, meta);
            }
            for (pid, sseq) in staged_snap_seq {
                st.cache_snap_seq(pid, sseq);
            }
            if tag_ord > st.next_tag_ordinal {
                st.next_tag_ordinal = tag_ord;
            }
            st.append_requests = st.append_requests.saturating_add(appends_in_batch);
            st.snapshots_saved = st.snapshots_saved.saturating_add(snaps_in_batch);
            let thresh = st.config.compaction_wal_batch_threshold;
            if thresh > 0
                && self.engine.uncompacted_wal_batches() >= thresh
                && !self.engine.is_flush_in_progress()
            {
                Some(self.engine.runtime())
            } else {
                None
            }
        };

        for (reply, new_seq) in accepted {
            let _ = reply.send(Ok(new_seq));
        }

        if let Some(rt) = spawn_flush_rt {
            let eng = self.engine.clone();
            rt.spawn_background(Box::pin(async move {
                let _ = eng.flush().await;
            }));
        }
    }
}
