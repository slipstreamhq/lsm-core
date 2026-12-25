//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, runtime-agnostic
//! disaggregated LSM key-value engine ([`LsmEngine`]) parameterized over any
//! [`s3_core::ObjectStore`], [`LsmBlockCache`], and [`LsmRuntime`].
//!
//! Runs unchanged across:
//! - Bare-metal UEFI unikernels (`glommio-metal-net` S3 + `InMemoryBlockCache` / NVMe + `glommio-core`)
//! - Linux `io_uring` Glommio (`glommio-lsm` over `glommio-object-store` + `NvmeObjectCache`)
//! - Tokio `LocalSet` / `LocalRuntime` (`s3-tokio` + `InMemoryBlockCache` / local cache)
//!
//! Features:
//! - **Bounded RAM MemTables & incremental checkpoints:** Active writes land in a bounded
//!   `BTreeMap` MemTable with optional synchronous WAL group commit
//!   ([`LsmDurabilityMode::DisaggregatedSync`]) or ultra-fast incremental MemTable flushing
//!   ([`LsmDurabilityMode::BufferedCheckpoint`]).
//! - **Epoch-fenced conditional-PUT manifest (`manifest.bin`):** Every WAL upload, MemTable
//!   flush, and leveled compaction updates `manifest.bin` via `If-Match` / `If-None-Match: *`
//!   carrying monotonic `u64` lease fencing tokens.
//! - **Multi-level non-overlapping leveled compaction (`L0 -> L1 -> L2+`):** Splits merged
//!   runs into bounded non-overlapping SSTables (`sst[i].max_key < sst[i+1].min_key`),
//!   preserving point tombstones whenever deeper levels exist (`LSM-2`) and reclaiming them
//!   only at the bottommost non-empty level before scan-safe post-CAS GC (`LSM-4`).
//! - **Lazy Bloom + single-`Range`-GET lookups & streaming forward/reverse range scans:**
//!   Cold open downloads only 48-byte footers, Bloom filters, and block indexes (zero data
//!   blocks). Point lookups skip non-matching SSTables in O(1) via [`BloomFilter`], and
//!   forward/prefix/reverse scans lazily pull only overlapping SSTable blocks until `limit`
//!   live keys are produced.

use alloc::{
    borrow::ToOwned,
    boxed::Box,
    collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque},
    format,
    rc::Rc,
    string::String,
    vec::Vec,
};
use core::{
    cell::RefCell,
    cmp::Ordering as CmpOrdering,
    fmt,
    future::Future,
    pin::Pin,
    task::Poll,
};

use s3_core::{ByteRange, ObjectStore, PutCondition};

use crate::{
    bloom::BloomFilter,
    compaction::{
        CompactionPolicy, collect_memtable_range, find_block_for_key, merge_compaction_records,
        pick_compaction_plan, split_records_into_sst_chunks,
    },
    engine_error::LsmError,
    oneshot::LocalOneshotSender,
    pipeline::EnvelopePipeline,
    sstable::{
        DEFAULT_KV_SST_BLOCK_BYTES, KV_SST_FOOTER_LEN, KvManifest, KvRecord, KvSstFooter,
        KvSstIndex, KvSstMeta, KvValue, KvWalMeta, KvWriteBatch, KvWriteOp, LsmKeySpace,
        MAX_KV_VALUE_BYTES, build_kv_sstable, decode_kv_sstable_block, decode_kv_wal_batch,
        encode_kv_wal_batch, prefix_upper_bound, validate_kv_key,
    },
};

const MAX_MANIFEST_CAS_RETRIES: usize = 16;

/// Boxed `!Send` future returned by [`LsmBlockCache`] operations.
pub type BoxCacheFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Runtime-agnostic shard-local SSTable and WAL block cache used by [`LsmEngine`].
///
/// Implementations include [`NoopBlockCache`], [`InMemoryBlockCache`], and
/// Linux `io_uring` NVMe `DmaFile` caches (`glommio-lsm`).
pub trait LsmBlockCache: Clone + 'static {
    /// Looks up a cached block by `key`.
    fn get<'a>(&'a self, key: &'a str) -> BoxCacheFuture<'a, Option<Vec<u8>>>;

    /// Best-effort insertion of `data` under `key`.
    fn put<'a>(&'a self, key: &'a str, data: &'a [u8]) -> BoxCacheFuture<'a, ()>;

    /// Removes `key` from the cache after manifest GC.
    fn invalidate<'a>(&'a self, key: &'a str) -> BoxCacheFuture<'a, ()>;
}

/// Zero-overhead [`LsmBlockCache`] that performs no local caching.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopBlockCache;

impl LsmBlockCache for NoopBlockCache {
    fn get<'a>(&'a self, _key: &'a str) -> BoxCacheFuture<'a, Option<Vec<u8>>> {
        Box::pin(async { None })
    }

    fn put<'a>(&'a self, _key: &'a str, _data: &'a [u8]) -> BoxCacheFuture<'a, ()> {
        Box::pin(async {})
    }

    fn invalidate<'a>(&'a self, _key: &'a str) -> BoxCacheFuture<'a, ()> {
        Box::pin(async {})
    }
}

struct InMemoryCacheState {
    max_bytes: usize,
    used_bytes: usize,
    entries: BTreeMap<String, Vec<u8>>,
    order: VecDeque<String>,
}

/// Bounded `#![no_std]` shard-local in-memory FIFO [`LsmBlockCache`].
///
/// Suitable for bare-metal RAM caching, Tokio deployments without local NVMe,
/// and deterministic unit tests.
#[derive(Clone)]
pub struct InMemoryBlockCache {
    state: Rc<RefCell<InMemoryCacheState>>,
}

impl fmt::Debug for InMemoryBlockCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let st = self.state.borrow();
        f.debug_struct("InMemoryBlockCache")
            .field("entries", &st.entries.len())
            .field("used_bytes", &st.used_bytes)
            .field("max_bytes", &st.max_bytes)
            .finish()
    }
}

impl InMemoryBlockCache {
    /// Creates an [`InMemoryBlockCache`] bounded to `max_bytes` of cached values.
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            state: Rc::new(RefCell::new(InMemoryCacheState {
                max_bytes,
                used_bytes: 0,
                entries: BTreeMap::new(),
                order: VecDeque::new(),
            })),
        }
    }

    /// Returns the number of cached entries currently retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.state.borrow().entries.len()
    }

    /// Returns `true` if no entries are currently cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.state.borrow().entries.is_empty()
    }

    /// Returns total cached payload bytes currently retained.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.state.borrow().used_bytes
    }
}

impl LsmBlockCache for InMemoryBlockCache {
    fn get<'a>(&'a self, key: &'a str) -> BoxCacheFuture<'a, Option<Vec<u8>>> {
        let hit = self.state.borrow().entries.get(key).cloned();
        Box::pin(async move { hit })
    }

    fn put<'a>(&'a self, key: &'a str, data: &'a [u8]) -> BoxCacheFuture<'a, ()> {
        {
            let mut st = self.state.borrow_mut();
            let sz = data.len();
            if sz > st.max_bytes {
                return Box::pin(async {});
            }
            if let Some(prev) = st.entries.remove(key) {
                st.used_bytes = st.used_bytes.saturating_sub(prev.len());
            }
            while st.used_bytes.saturating_add(sz) > st.max_bytes {
                let Some(oldest) = st.order.pop_front() else {
                    break;
                };
                if let Some(evicted) = st.entries.remove(&oldest) {
                    st.used_bytes = st.used_bytes.saturating_sub(evicted.len());
                }
            }
            if st.used_bytes.saturating_add(sz) <= st.max_bytes {
                st.entries.insert(key.to_owned(), data.to_vec());
                st.order.push_back(key.to_owned());
                st.used_bytes = st.used_bytes.saturating_add(sz);
            }
        }
        Box::pin(async {})
    }

    fn invalidate<'a>(&'a self, key: &'a str) -> BoxCacheFuture<'a, ()> {
        {
            let mut st = self.state.borrow_mut();
            if let Some(removed) = st.entries.remove(key) {
                st.used_bytes = st.used_bytes.saturating_sub(removed.len());
            }
        }
        Box::pin(async {})
    }
}

/// Minimal shard-local task spawner driving [`LsmEngine`] write coalescing
/// and background MemTable flush, leveled compaction, and post-scan GC.
pub trait LsmRuntime: Clone + 'static {
    /// Spawns a foreground shard-local task (used for the WAL group-commit write driver).
    fn spawn_foreground(&self, fut: Pin<Box<dyn Future<Output = ()>>>);

    /// Spawns a background shard-local task (used for MemTable flush, leveled compaction,
    /// and deferred scan GC).
    fn spawn_background(&self, fut: Pin<Box<dyn Future<Output = ()>>>);
}

/// Durability policy for [`LsmEngine`] writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LsmDurabilityMode {
    /// Group-commits concurrent `put` / `delete` / `write_batch` calls into an immutable
    /// encrypted WAL batch object in S3 (`If-None-Match: *`) + conditional-PUT manifest CAS
    /// before acknowledging callers (zero data loss across node/disk/AZ destruction).
    #[default]
    DisaggregatedSync,
    /// Applies writes directly into the bounded in-memory MemTable for microsecond latency
    /// and flushes dirty MemTables as incremental L0 SSTables to the object store on
    /// [`LsmEngine::flush`] / [`LsmEngine::checkpoint`] or when `memtable_max_bytes` is exceeded.
    BufferedCheckpoint,
}

/// Configuration for [`LsmEngine`].
#[derive(Clone, Debug)]
pub struct LsmStoreConfig {
    /// Bucket key prefix shared by the application or namespace.
    pub bucket_prefix: String,
    /// Durability policy (`DisaggregatedSync` vs `BufferedCheckpoint`).
    pub durability: LsmDurabilityMode,
    /// Compression and optional KMS AES-256-GCM envelope encryption pipeline.
    pub pipeline: EnvelopePipeline,
    /// Maximum concurrent write batches coalesced into one WAL group-commit object.
    pub max_batch_ops: usize,
    /// Soft byte cap for the active in-memory MemTable before freezing & flushing to L0
    /// (default `4 MiB`).
    pub memtable_max_bytes: usize,
    /// Maximum frozen (flushing) MemTables retained in RAM before backpressuring writes
    /// (default `4`).
    pub max_immutable_memtables: usize,
    /// Target encoded byte size per non-overlapping L1+ SSTable during leveled compaction
    /// (default `8 MiB`).
    pub target_sst_bytes: usize,
    /// Target raw data block byte size inside KV SSTables (default `32 KiB`).
    pub sst_block_bytes: usize,
    /// Bloom filter bits per distinct key inside KV SSTables (default `10`).
    pub bloom_bits_per_key: usize,
    /// Number of L0 SSTables triggering automatic background L0 -> L1 compaction
    /// (`0` disables automatic background compaction; manual [`LsmEngine::compact_now`]
    /// always remains available).
    pub l0_compaction_threshold: usize,
    /// Byte budget for Level 1 before spilling overlapping slices into Level 2
    /// (Level `L >= 1` budget scales by `level_size_multiplier^(L - 1)`).
    pub level_base_bytes: u64,
    /// Exponential size multiplier between adjacent levels `L` and `L + 1` (default `10`).
    pub level_size_multiplier: u64,
    /// Bounded parallelism for cold-open metadata prefetching (default `8`).
    pub prefetch_concurrency: usize,
    /// Relative I/O share hint for background MemTable flush & leveled compaction tasks
    /// (consumed by runtimes with QoS task queues such as Glommio; default `100`).
    pub compaction_io_shares: usize,
}

impl Default for LsmStoreConfig {
    fn default() -> Self {
        Self {
            bucket_prefix: String::from("glommio-lsm"),
            durability: LsmDurabilityMode::DisaggregatedSync,
            pipeline: EnvelopePipeline::default(),
            max_batch_ops: 128,
            memtable_max_bytes: 4 * 1024 * 1024,
            max_immutable_memtables: 4,
            target_sst_bytes: 8 * 1024 * 1024,
            sst_block_bytes: DEFAULT_KV_SST_BLOCK_BYTES,
            bloom_bits_per_key: 10,
            l0_compaction_threshold: 4,
            level_base_bytes: 32 * 1024 * 1024,
            level_size_multiplier: 10,
            prefetch_concurrency: 8,
            compaction_io_shares: 100,
        }
    }
}

impl LsmStoreConfig {
    /// Creates an [`LsmStoreConfig`] rooted at `bucket_prefix`.
    #[must_use]
    pub fn new(bucket_prefix: impl Into<String>) -> Self {
        Self {
            bucket_prefix: bucket_prefix.into(),
            ..Self::default()
        }
    }

    /// Sets the [`LsmDurabilityMode`].
    #[must_use]
    pub const fn with_durability(mut self, durability: LsmDurabilityMode) -> Self {
        self.durability = durability;
        self
    }

    /// Sets the compression + optional KMS AES-256-GCM [`EnvelopePipeline`].
    #[must_use]
    pub fn with_pipeline(mut self, pipeline: EnvelopePipeline) -> Self {
        self.pipeline = pipeline;
        self
    }

    /// Sets the active MemTable byte threshold before freezing and flushing to L0.
    #[must_use]
    pub const fn with_memtable_max_bytes(mut self, bytes: usize) -> Self {
        self.memtable_max_bytes = if bytes < 256 { 256 } else { bytes };
        self
    }

    /// Sets the target per-file byte size when splitting L1+ SSTables during leveled compaction.
    #[must_use]
    pub const fn with_target_sst_bytes(mut self, bytes: usize) -> Self {
        self.target_sst_bytes = if bytes < 512 { 512 } else { bytes };
        self
    }

    /// Sets the target raw data block size inside KV SSTables.
    #[must_use]
    pub const fn with_sst_block_bytes(mut self, bytes: usize) -> Self {
        self.sst_block_bytes = if bytes < 128 { 128 } else { bytes };
        self
    }

    /// Sets the Bloom filter bits per distinct key inside KV SSTables.
    #[must_use]
    pub const fn with_bloom_bits_per_key(mut self, bits: usize) -> Self {
        self.bloom_bits_per_key = bits;
        self
    }

    /// Sets the L0 SSTable count triggering automatic background L0 -> L1 compaction
    /// (`0` disables automatic background compaction).
    #[must_use]
    pub const fn with_l0_compaction_threshold(mut self, threshold: usize) -> Self {
        self.l0_compaction_threshold = threshold;
        self
    }

    /// Sets Level 1 byte budget and per-level exponential multiplier for leveled compaction.
    #[must_use]
    pub const fn with_level_budgets(mut self, base_bytes: u64, multiplier: u64) -> Self {
        self.level_base_bytes = if base_bytes < 512 { 512 } else { base_bytes };
        self.level_size_multiplier = if multiplier < 2 { 2 } else { multiplier };
        self
    }

    /// Sets the bounded async failover metadata prefetch concurrency.
    #[must_use]
    pub const fn with_prefetch_concurrency(mut self, concurrency: usize) -> Self {
        self.prefetch_concurrency = if concurrency == 0 { 1 } else { concurrency };
        self
    }

    /// Returns the derived sans-IO [`CompactionPolicy`].
    #[must_use]
    pub const fn compaction_policy(&self) -> CompactionPolicy {
        CompactionPolicy {
            l0_compaction_threshold: self.l0_compaction_threshold,
            level_base_bytes: self.level_base_bytes,
            level_size_multiplier: self.level_size_multiplier,
        }
    }

    /// Computes the byte budget for `level >= 1`.
    #[must_use]
    pub fn level_max_bytes(&self, level: usize) -> u64 {
        self.compaction_policy().level_max_bytes(level)
    }
}

/// Point-in-time telemetry snapshot for [`LsmEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LsmStoreMetrics {
    /// Total `Put` operations committed.
    pub puts: u64,
    /// Total `Delete` tombstones committed.
    pub deletes: u64,
    /// Total atomic write batches committed.
    pub write_batches: u64,
    /// Total point `get` lookups executed.
    pub gets: u64,
    /// Total range/prefix scans executed.
    pub scans: u64,
    /// Point lookups satisfied directly from active or frozen RAM MemTables.
    pub memtable_hits: u64,
    /// SSTables skipped in O(1) via [`BloomFilter`] with zero `Range` GETs.
    pub bloom_skips: u64,
    /// SSTable data blocks fetched from the remote object store via `Range` GET.
    pub sst_range_gets: u64,
    /// SSTable data blocks served directly from the local [`LsmBlockCache`].
    pub sst_cache_hits: u64,
    /// Total KV WAL batch objects uploaded to the object store.
    pub wal_batches_uploaded: u64,
    /// Total MemTables flushed into L0 SSTables.
    pub memtables_flushed: u64,
    /// Total new SSTables produced by leveled compaction.
    pub sstables_compacted: u64,
    /// Total obsolete WAL/SSTable objects deleted after manifest CAS.
    pub objects_gc_deleted: u64,
    /// Total point tombstones reclaimed during bottommost leveled compaction.
    pub tombstones_reclaimed: u64,
    /// Total conditional-PUT manifest CAS retries resolved.
    pub manifest_cas_retries: u64,
}

#[derive(Clone, Debug)]
struct LoadedKvSst {
    meta: KvSstMeta,
    bloom: BloomFilter,
    index: KvSstIndex,
}

#[derive(Clone, Debug)]
struct FrozenMemTable {
    id: u64,
    entries: BTreeMap<Vec<u8>, (u64, KvValue)>,
    min_lsn: u64,
    max_lsn: u64,
}

struct PendingKvOp {
    ops: Vec<KvWriteOp>,
    reply: LocalOneshotSender<Result<(), LsmError>>,
}

struct LsmEngineInner<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> {
    store: Rc<S>,
    cache: C,
    runtime: Rt,
    config: LsmStoreConfig,
    keys: LsmKeySpace,
    fence_epoch: u64,
    manifest: KvManifest,
    manifest_etag: String,
    fenced_by: Option<u64>,
    closed: bool,
    active_memtable: BTreeMap<Vec<u8>, (u64, KvValue)>,
    active_memtable_bytes: usize,
    active_min_lsn: u64,
    active_max_lsn: u64,
    next_frozen_id: u64,
    frozen_memtables: VecDeque<FrozenMemTable>,
    loaded_ssts: BTreeMap<u64, LoadedKvSst>,
    pending_writes: VecDeque<PendingKvOp>,
    write_driver_running: bool,
    flush_in_progress: bool,
    flush_waiters: Vec<LocalOneshotSender<Result<usize, LsmError>>>,
    active_scans: usize,
    deferred_gc_keys: Vec<String>,
    compaction_in_progress: bool,
    metrics: LsmStoreMetrics,
}

/// Shard-local, epoch-fenced, `#![no_std]` out-of-core disaggregated LSM key-value engine.
///
/// Cloning is cheap (`Rc`) and shares the store's manifest lease, MemTables, Bloom/index
/// caches, [`LsmBlockCache`], and [`LsmRuntime`].
pub struct LsmEngine<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> {
    inner: Rc<RefCell<LsmEngineInner<S, C, Rt>>>,
}

impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> Clone for LsmEngine<S, C, Rt> {
    fn clone(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }
}

impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> fmt::Debug for LsmEngine<S, C, Rt> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.inner.borrow();
        f.debug_struct("LsmEngine")
            .field("prefix", &inner.keys.base_prefix())
            .field("fence_epoch", &inner.fence_epoch)
            .field("manifest_seq", &inner.manifest.manifest_seq)
            .field("active_memtable_keys", &inner.active_memtable.len())
            .field("frozen_memtables", &inner.frozen_memtables.len())
            .field("total_sstables", &inner.manifest.total_sst_count())
            .field("fenced_by", &inner.fenced_by)
            .field("metrics", &inner.metrics)
            .finish()
    }
}

impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> LsmEngine<S, C, Rt> {
    /// Opens an [`LsmEngine`] rooted at `config.bucket_prefix` with monotonic `fence_epoch`,
    /// acquiring the conditional-PUT lease on `manifest.bin`, prefetching SSTable footers,
    /// Bloom filters, and block indexes in parallel (zero data-block downloads), and
    /// replaying any uncompacted KV WAL batches into the active MemTable.
    ///
    /// # Errors
    /// Returns [`LsmError::FencedOut`] if a strictly newer owner already holds the lease in
    /// the bucket, or [`LsmError`] on invalid config / I/O / corruption errors.
    pub async fn open(
        store: S,
        cache: C,
        runtime: Rt,
        config: LsmStoreConfig,
        fence_epoch: u64,
    ) -> Result<Self, LsmError> {
        let keys = LsmKeySpace::new(&config.bucket_prefix)?;
        Self::open_shared_at(Rc::new(store), cache, runtime, config, keys, fence_epoch).await
    }

    /// Opens an [`LsmEngine`] at an explicit [`LsmKeySpace`] and `fence_epoch`.
    ///
    /// # Errors
    /// Returns [`LsmError::FencedOut`] if a strictly newer owner already holds the lease,
    /// or [`LsmError`] on I/O or corruption errors.
    pub async fn open_at(
        store: S,
        cache: C,
        runtime: Rt,
        config: LsmStoreConfig,
        keys: LsmKeySpace,
        fence_epoch: u64,
    ) -> Result<Self, LsmError> {
        Self::open_shared_at(Rc::new(store), cache, runtime, config, keys, fence_epoch).await
    }

    /// Opens an [`LsmEngine`] sharing an existing `Rc<S>` object-store client at `keys` and
    /// `fence_epoch`.
    ///
    /// # Errors
    /// Returns [`LsmError::FencedOut`] if a strictly newer owner already holds the lease,
    /// or [`LsmError`] on I/O or corruption errors.
    pub async fn open_shared_at(
        store: Rc<S>,
        cache: C,
        runtime: Rt,
        config: LsmStoreConfig,
        keys: LsmKeySpace,
        fence_epoch: u64,
    ) -> Result<Self, LsmError> {
        let (mut manifest, manifest_etag, cas_retries) =
            acquire_kv_manifest_lease(store.as_ref(), &keys, fence_epoch).await?;
        manifest.normalize_levels();

        let (loaded_ssts, active_memtable, active_memtable_bytes, active_min_lsn, active_max_lsn) =
            prefetch_kv_state(
                store.as_ref(),
                &cache,
                &config.pipeline,
                &manifest,
                config.prefetch_concurrency,
            )
            .await?;

        if active_max_lsn >= manifest.next_lsn {
            manifest.next_lsn = active_max_lsn.saturating_add(1);
        }

        let metrics = LsmStoreMetrics {
            manifest_cas_retries: cas_retries,
            ..LsmStoreMetrics::default()
        };

        Ok(Self {
            inner: Rc::new(RefCell::new(LsmEngineInner {
                store,
                cache,
                runtime,
                config,
                keys,
                fence_epoch,
                manifest,
                manifest_etag,
                fenced_by: None,
                closed: false,
                active_memtable,
                active_memtable_bytes,
                active_min_lsn,
                active_max_lsn,
                next_frozen_id: 1,
                frozen_memtables: VecDeque::new(),
                loaded_ssts,
                pending_writes: VecDeque::new(),
                write_driver_running: false,
                flush_in_progress: false,
                flush_waiters: Vec::new(),
                active_scans: 0,
                deferred_gc_keys: Vec::new(),
                compaction_in_progress: false,
                metrics,
            })),
        })
    }

    /// Returns this engine's monotonic lease fencing epoch.
    #[inline]
    #[must_use]
    pub fn fence_epoch(&self) -> u64 {
        self.inner.borrow().fence_epoch
    }

    /// Returns this engine's normalized object-store [`LsmKeySpace`].
    #[must_use]
    pub fn key_space(&self) -> LsmKeySpace {
        self.inner.borrow().keys.clone()
    }

    /// Returns a cloned snapshot of the current leveled [`KvManifest`].
    #[must_use]
    pub fn manifest(&self) -> KvManifest {
        self.inner.borrow().manifest.clone()
    }

    /// Returns a point-in-time [`LsmStoreMetrics`] snapshot.
    #[must_use]
    pub fn metrics(&self) -> LsmStoreMetrics {
        self.inner.borrow().metrics
    }

    /// Returns `Some(newer_epoch)` if this handle was fenced out by a newer owner.
    #[must_use]
    pub fn fenced_by(&self) -> Option<u64> {
        self.inner.borrow().fenced_by
    }

    /// Returns `true` if this engine has been closed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.inner.borrow().closed
    }

    /// Returns `true` if any active or frozen MemTable holds unflushed entries.
    #[must_use]
    pub fn has_pending_memtable(&self) -> bool {
        let inner = self.inner.borrow();
        !inner.active_memtable.is_empty() || !inner.frozen_memtables.is_empty()
    }

    /// Returns the number of uncompacted WAL batch objects currently referenced by the manifest.
    #[must_use]
    pub fn uncompacted_wal_batches(&self) -> usize {
        self.inner.borrow().manifest.wal_batches.len()
    }

    /// Returns `true` if a MemTable flush to L0 SSTable is currently executing.
    #[must_use]
    pub fn is_flush_in_progress(&self) -> bool {
        self.inner.borrow().flush_in_progress
    }

    /// Returns a cloned handle to the configured [`LsmRuntime`].
    #[must_use]
    pub fn runtime(&self) -> Rt {
        self.inner.borrow().runtime.clone()
    }

    /// Returns a cloned handle to the configured [`LsmBlockCache`].
    #[must_use]
    pub fn cache(&self) -> C {
        self.inner.borrow().cache.clone()
    }

    /// Returns a cloned `Rc` handle to the underlying [`ObjectStore`].
    #[must_use]
    pub fn store(&self) -> Rc<S> {
        Rc::clone(&self.inner.borrow().store)
    }

    /// Returns a cloned copy of the engine's [`LsmStoreConfig`].
    #[must_use]
    pub fn config(&self) -> LsmStoreConfig {
        self.inner.borrow().config.clone()
    }

    /// Returns the number of SSTables currently stored at LSM level `level`.
    #[must_use]
    pub fn level_sst_count(&self, level: usize) -> usize {
        self.inner
            .borrow()
            .manifest
            .levels
            .get(level)
            .map_or(0, Vec::len)
    }

    /// Inserts or overwrites `key` with `value`.
    ///
    /// # Errors
    /// Returns [`LsmError`] on validation, fencing, closed, or object-store failure.
    pub async fn put(
        &self,
        key: impl Into<Vec<u8>>,
        value: impl Into<Vec<u8>>,
    ) -> Result<(), LsmError> {
        let mut batch = KvWriteBatch::new();
        batch.put(key, value);
        self.write_batch(batch).await
    }

    /// Records a point delete tombstone for `key`.
    ///
    /// # Errors
    /// Returns [`LsmError`] on validation, fencing, closed, or object-store failure.
    pub async fn delete(&self, key: impl Into<Vec<u8>>) -> Result<(), LsmError> {
        let mut batch = KvWriteBatch::new();
        batch.delete(key);
        self.write_batch(batch).await
    }

    /// Atomically applies all `Put` and `Delete` operations in `batch`.
    ///
    /// # Errors
    /// Returns [`LsmError`] on validation, fencing, closed, or object-store failure.
    pub async fn write_batch(&self, batch: KvWriteBatch) -> Result<(), LsmError> {
        let ops = batch.into_ops();
        if ops.is_empty() {
            return Ok(());
        }
        for op in &ops {
            match op {
                KvWriteOp::Put { key, value } => {
                    validate_kv_key(key)?;
                    if value.len() > MAX_KV_VALUE_BYTES {
                        return Err(LsmError::InvalidConfig(format!(
                            "KV value length {} exceeds max {}",
                            value.len(),
                            MAX_KV_VALUE_BYTES
                        )));
                    }
                }
                KvWriteOp::Delete { key } => {
                    validate_kv_key(key)?;
                }
            }
        }

        let (reply, rx) = LocalOneshotSender::<Result<(), LsmError>>::channel();
        let spawn_rt = {
            let mut inner = self.inner.borrow_mut();
            if inner.closed {
                return Err(LsmError::Closed);
            }
            if let Some(newer) = inner.fenced_by {
                return Err(LsmError::FencedOut {
                    prefix: inner.keys.base_prefix().to_owned(),
                    local_epoch: inner.fence_epoch,
                    observed_epoch: newer,
                });
            }
            inner.pending_writes.push_back(PendingKvOp { ops, reply });
            if !inner.write_driver_running {
                inner.write_driver_running = true;
                Some(inner.runtime.clone())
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
            Err(()) => Err(LsmError::Closed),
        }
    }

    /// Point lookup for `key` across active MemTable, frozen MemTables, L0 SSTables (newest
    /// to oldest), and strictly non-overlapping `L1..L_max` SSTables.
    ///
    /// Stops immediately on the first live value or point tombstone (`Ok(None)`), skipping
    /// non-matching SSTables in O(1) via [`BloomFilter`] with zero S3 `Range` GETs.
    ///
    /// # Errors
    /// Returns [`LsmError`] on key validation, closed store, I/O, or corruption errors.
    pub async fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, LsmError> {
        validate_kv_key(key)?;
        let (store, cache, pipeline, candidates) = {
            let mut inner = self.inner.borrow_mut();
            if inner.closed {
                return Err(LsmError::Closed);
            }
            inner.metrics.gets += 1;

            if let Some(res) = inner.active_memtable.get(key).map(|(_, val)| match val {
                KvValue::Put(v) => Some(v.clone()),
                KvValue::Delete => None,
            }) {
                inner.metrics.memtable_hits += 1;
                return Ok(res);
            }

            if let Some(res) = inner.frozen_memtables.iter().rev().find_map(|frozen| {
                frozen.entries.get(key).map(|(_, val)| match val {
                    KvValue::Put(v) => Some(v.clone()),
                    KvValue::Delete => None,
                })
            }) {
                inner.metrics.memtable_hits += 1;
                return Ok(res);
            }

            let mut cands: Vec<(KvSstMeta, usize, u64, u32)> = Vec::new();
            let mut bloom_skips = 0u64;

            if let Some(l0) = inner.manifest.levels.first() {
                let mut l0_sorted: Vec<&KvSstMeta> = l0.iter().collect();
                l0_sorted.sort_by_key(|a| core::cmp::Reverse(a.sst_id));
                for meta in l0_sorted {
                    if !meta.may_contain_key_range(key) {
                        continue;
                    }
                    if let Some(loaded) = inner.loaded_ssts.get(&meta.sst_id) {
                        if !loaded.bloom.may_contain(key) {
                            bloom_skips += 1;
                            continue;
                        }
                        if let Some((bidx, off, len)) = find_block_for_key(&loaded.index, key) {
                            cands.push((meta.clone(), bidx, off, len));
                        }
                    }
                }
            }

            for lvl in inner.manifest.levels.iter().skip(1) {
                if lvl.is_empty() {
                    continue;
                }
                let idx = lvl.partition_point(|s| s.max_key.as_slice() < key);
                if let Some(meta) = lvl.get(idx)
                    && meta.may_contain_key_range(key)
                    && let Some(loaded) = inner.loaded_ssts.get(&meta.sst_id)
                {
                    if !loaded.bloom.may_contain(key) {
                        bloom_skips += 1;
                        continue;
                    }
                    if let Some((bidx, off, len)) = find_block_for_key(&loaded.index, key) {
                        cands.push((meta.clone(), bidx, off, len));
                    }
                }
            }

            inner.metrics.bloom_skips += bloom_skips;
            (
                Rc::clone(&inner.store),
                inner.cache.clone(),
                inner.config.pipeline.clone(),
                cands,
            )
        };

        for (meta, block_idx, offset, len) in candidates {
            let records = self
                .read_sst_block(
                    store.as_ref(),
                    &cache,
                    &pipeline,
                    &meta,
                    block_idx,
                    offset,
                    len,
                )
                .await?;
            let pos = records.partition_point(|r| r.key.as_slice() < key);
            if let Some(rec) = records.get(pos)
                && rec.key.as_slice() == key
            {
                return Ok(match &rec.value {
                    KvValue::Put(v) => Some(v.clone()),
                    KvValue::Delete => None,
                });
            }
        }

        Ok(None)
    }

    /// Scans up to `limit` live `(key, value)` pairs in ascending lexicographic order within
    /// `[start, end)`, lazily fetching only overlapping SSTable blocks until `limit` is reached.
    ///
    /// # Errors
    /// Returns [`LsmError`] on closed store, I/O, or block decoding failures.
    pub async fn scan_range(
        &self,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>, LsmError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        if let (Some(lo), Some(hi)) = (start, end)
            && lo >= hi
        {
            return Ok(Vec::new());
        }

        let (store, cache, pipeline, mut mem_sources, mut sst_cursors) =
            self.prepare_scan_sources(start, end, false)?;
        let _scan_guard = ScanGuard::enter(self.clone());

        let mut heap: BinaryHeap<FwdMergeItem> = BinaryHeap::new();
        for (src_idx, recs) in mem_sources.iter_mut().enumerate() {
            if let Some(rec) = recs.pop_front() {
                heap.push(FwdMergeItem {
                    rec,
                    source: MergeSource::Mem(src_idx),
                });
            }
        }

        for (sst_idx, cursor) in sst_cursors.iter_mut().enumerate() {
            if let Some(rec) = cursor
                .next_record(self, store.as_ref(), &cache, &pipeline)
                .await?
            {
                heap.push(FwdMergeItem {
                    rec,
                    source: MergeSource::Sst(sst_idx),
                });
            }
        }

        let mut results = Vec::new();
        let mut last_emitted_key: Option<Vec<u8>> = None;

        while results.len() < limit {
            let Some(item) = heap.pop() else {
                break;
            };
            let source = item.source;
            let rec = item.rec;

            match source {
                MergeSource::Mem(idx) => {
                    if let Some(next_rec) = mem_sources[idx].pop_front() {
                        heap.push(FwdMergeItem {
                            rec: next_rec,
                            source: MergeSource::Mem(idx),
                        });
                    }
                }
                MergeSource::Sst(idx) => {
                    if let Some(next_rec) = sst_cursors[idx]
                        .next_record(self, store.as_ref(), &cache, &pipeline)
                        .await?
                    {
                        heap.push(FwdMergeItem {
                            rec: next_rec,
                            source: MergeSource::Sst(idx),
                        });
                    }
                }
            }

            if last_emitted_key.as_deref() == Some(rec.key.as_slice()) {
                continue;
            }
            last_emitted_key = Some(rec.key.clone());
            if let KvValue::Put(val) = rec.value {
                results.push((rec.key, val));
            }
        }

        Ok(results)
    }

    /// Scans up to `limit` live `(key, value)` pairs whose key starts with `prefix` in
    /// ascending lexicographic order.
    ///
    /// # Errors
    /// Returns [`LsmError`] on closed store, I/O, or block decoding failures.
    pub async fn scan_prefix(
        &self,
        prefix: &[u8],
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>, LsmError> {
        let upper = prefix_upper_bound(prefix);
        self.scan_range(
            if prefix.is_empty() {
                None
            } else {
                Some(prefix)
            },
            upper.as_deref(),
            limit,
        )
        .await
    }

    /// Scans up to `limit` live `(key, value)` pairs in **descending** lexicographic order
    /// within `[start, end)`, lazily fetching only the highest overlapping SSTable blocks
    /// first until `limit` is reached.
    ///
    /// # Errors
    /// Returns [`LsmError`] on closed store, I/O, or block decoding failures.
    pub async fn scan_range_reverse(
        &self,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>, LsmError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        if let (Some(lo), Some(hi)) = (start, end)
            && lo >= hi
        {
            return Ok(Vec::new());
        }

        let (store, cache, pipeline, mut mem_sources, mut sst_cursors) =
            self.prepare_scan_sources(start, end, true)?;
        let _scan_guard = ScanGuard::enter(self.clone());

        let mut heap: BinaryHeap<RevMergeItem> = BinaryHeap::new();
        for (src_idx, recs) in mem_sources.iter_mut().enumerate() {
            if let Some(rec) = recs.pop_front() {
                heap.push(RevMergeItem {
                    rec,
                    source: MergeSource::Mem(src_idx),
                });
            }
        }

        for (sst_idx, cursor) in sst_cursors.iter_mut().enumerate() {
            if let Some(rec) = cursor
                .next_record(self, store.as_ref(), &cache, &pipeline)
                .await?
            {
                heap.push(RevMergeItem {
                    rec,
                    source: MergeSource::Sst(sst_idx),
                });
            }
        }

        let mut results = Vec::new();
        let mut last_emitted_key: Option<Vec<u8>> = None;

        while results.len() < limit {
            let Some(item) = heap.pop() else {
                break;
            };
            let source = item.source;
            let rec = item.rec;

            match source {
                MergeSource::Mem(idx) => {
                    if let Some(next_rec) = mem_sources[idx].pop_front() {
                        heap.push(RevMergeItem {
                            rec: next_rec,
                            source: MergeSource::Mem(idx),
                        });
                    }
                }
                MergeSource::Sst(idx) => {
                    if let Some(next_rec) = sst_cursors[idx]
                        .next_record(self, store.as_ref(), &cache, &pipeline)
                        .await?
                    {
                        heap.push(RevMergeItem {
                            rec: next_rec,
                            source: MergeSource::Sst(idx),
                        });
                    }
                }
            }

            if last_emitted_key.as_deref() == Some(rec.key.as_slice()) {
                continue;
            }
            last_emitted_key = Some(rec.key.clone());
            if let KvValue::Put(val) = rec.value {
                results.push((rec.key, val));
            }
        }

        Ok(results)
    }

    /// Scans up to `limit` live `(key, value)` pairs whose key starts with `prefix` in
    /// **descending** lexicographic order.
    ///
    /// # Errors
    /// Returns [`LsmError`] on closed store, I/O, or block decoding failures.
    pub async fn scan_prefix_reverse(
        &self,
        prefix: &[u8],
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>, LsmError> {
        let upper = prefix_upper_bound(prefix);
        self.scan_range_reverse(
            if prefix.is_empty() {
                None
            } else {
                Some(prefix)
            },
            upper.as_deref(),
            limit,
        )
        .await
    }

    /// Freezes the active MemTable (if non-empty) and flushes all frozen MemTables durably
    /// into sorted, Bloom-filtered L0 SSTables in the object store, CAS-updating
    /// `manifest.bin` and GC-deleting covered WAL batches strictly after CAS.
    ///
    /// Returns the number of L0 SSTables flushed (`0` if MemTables were already empty).
    ///
    /// # Errors
    /// Returns [`LsmError`] on fencing, closed store, encoding, or object-store failure.
    pub async fn flush(&self) -> Result<usize, LsmError> {
        {
            let mut inner = self.inner.borrow_mut();
            if inner.closed {
                return Err(LsmError::Closed);
            }
            if let Some(newer) = inner.fenced_by {
                return Err(LsmError::FencedOut {
                    prefix: inner.keys.base_prefix().to_owned(),
                    local_epoch: inner.fence_epoch,
                    observed_epoch: newer,
                });
            }
            freeze_active_memtable(&mut inner);
        }
        self.flush_frozen_memtables().await
    }

    /// Alias for [`Self::flush`] highlighting incremental checkpointing (only newly dirtied
    /// MemTables are uploaded as L0 SSTables).
    ///
    /// # Errors
    /// Returns [`LsmError`] on fencing, closed store, encoding, or object-store failure.
    pub async fn checkpoint(&self) -> Result<usize, LsmError> {
        self.flush().await
    }

    /// Runs one leveled compaction step (flushing pending frozen MemTables first).
    ///
    /// Point delete tombstones are preserved whenever levels strictly deeper than the target
    /// level contain SSTables (`LSM-2`), and reclaimed only at the bottommost non-empty level.
    /// Returns the number of source SSTables compacted (`0` if nothing needed compaction).
    ///
    /// # Errors
    /// Returns [`LsmError`] on fencing, closed store, encoding, or object-store failure.
    pub async fn compact_now(&self) -> Result<usize, LsmError> {
        let _ = self.flush_frozen_memtables().await?;
        self.run_leveled_compaction_step(true).await
    }

    /// Flushes the active MemTable and runs leveled compaction repeatedly until Level 0 is
    /// empty and every level `L >= 1` is within its byte budget.
    ///
    /// # Errors
    /// Returns [`LsmError`] on fencing, closed store, encoding, or object-store failure.
    pub async fn compact_all(&self) -> Result<usize, LsmError> {
        let _ = self.flush().await?;
        let mut total = 0usize;
        for _ in 0..64 {
            let n = self.run_leveled_compaction_step(true).await?;
            if n == 0 {
                break;
            }
            total += n;
        }
        Ok(total)
    }

    /// Gracefully flushes all buffered MemTable writes to the object store and closes this handle.
    ///
    /// # Errors
    /// Never fails in normal shutdown; pending write callers receive [`LsmError::Closed`].
    pub async fn close(&self) -> Result<(), LsmError> {
        let _ = self.flush().await;
        let mut inner = self.inner.borrow_mut();
        inner.closed = true;
        let pending = core::mem::take(&mut inner.pending_writes);
        for op in pending {
            let _ = op.reply.send(Err(LsmError::Closed));
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn prepare_scan_sources(
        &self,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
        reverse: bool,
    ) -> Result<
        (
            Rc<S>,
            C,
            EnvelopePipeline,
            Vec<VecDeque<KvRecord>>,
            Vec<SstBlockCursor>,
        ),
        LsmError,
    > {
        let mut inner = self.inner.borrow_mut();
        if inner.closed {
            return Err(LsmError::Closed);
        }
        inner.metrics.scans += 1;

        let mut mem_sources: Vec<VecDeque<KvRecord>> = Vec::new();
        let active_slice = collect_memtable_range(&inner.active_memtable, start, end, reverse);
        if !active_slice.is_empty() {
            mem_sources.push(active_slice);
        }
        for frozen in inner.frozen_memtables.iter().rev() {
            let slice = collect_memtable_range(&frozen.entries, start, end, reverse);
            if !slice.is_empty() {
                mem_sources.push(slice);
            }
        }

        let mut sst_cursors: Vec<SstBlockCursor> = Vec::new();
        for lvl in &inner.manifest.levels {
            for meta in lvl {
                if !meta.overlaps_range(start, end) {
                    continue;
                }
                let Some(loaded) = inner.loaded_ssts.get(&meta.sst_id) else {
                    continue;
                };
                let mut block_queue: VecDeque<(usize, u64, u32)> = loaded
                    .index
                    .blocks
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| h.overlaps_range(start, end))
                    .map(|(idx, h)| (idx, h.offset, h.len))
                    .collect();
                if block_queue.is_empty() {
                    continue;
                }
                if reverse {
                    let mut v: Vec<_> = block_queue.into_iter().collect();
                    v.reverse();
                    block_queue = v.into();
                }
                sst_cursors.push(SstBlockCursor {
                    meta: meta.clone(),
                    remaining_blocks: block_queue,
                    current_records: VecDeque::new(),
                    start: start.map(<[u8]>::to_vec),
                    end: end.map(<[u8]>::to_vec),
                    reverse,
                });
            }
        }

        Ok((
            Rc::clone(&inner.store),
            inner.cache.clone(),
            inner.config.pipeline.clone(),
            mem_sources,
            sst_cursors,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn read_sst_block(
        &self,
        store: &S,
        cache: &C,
        pipeline: &EnvelopePipeline,
        meta: &KvSstMeta,
        block_idx: usize,
        offset: u64,
        len: u32,
    ) -> Result<Vec<KvRecord>, LsmError> {
        let cache_key = format!("{}#blk={block_idx}", meta.object_key);
        let framed = if let Some(cached) = cache.get(&cache_key).await {
            self.inner.borrow_mut().metrics.sst_cache_hits += 1;
            cached
        } else {
            let range = ByteRange::from_offset_len(offset, u64::from(len))?;
            let fetched = store.get_range(&meta.object_key, range).await?;
            self.inner.borrow_mut().metrics.sst_range_gets += 1;
            cache.put(&cache_key, &fetched).await;
            fetched
        };
        Ok(decode_kv_sstable_block(
            &framed,
            block_idx,
            pipeline,
            &meta.object_key,
            meta.fence_epoch,
        )?)
    }

    async fn drive_write_batches(&self) {
        struct DriverGuard<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> {
            inner: Rc<RefCell<LsmEngineInner<S, C, Rt>>>,
        }
        impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> Drop for DriverGuard<S, C, Rt> {
            fn drop(&mut self) {
                self.inner.borrow_mut().write_driver_running = false;
            }
        }
        let _guard = DriverGuard {
            inner: Rc::clone(&self.inner),
        };

        loop {
            let need_backpressure_flush = {
                let inner = self.inner.borrow();
                if inner.pending_writes.is_empty() || inner.closed {
                    return;
                }
                inner.frozen_memtables.len() >= inner.config.max_immutable_memtables.max(1)
            };
            if need_backpressure_flush {
                let _ = self.flush_frozen_memtables().await;
            }

            let (batch_ops, durability) = {
                let mut inner = self.inner.borrow_mut();
                if inner.pending_writes.is_empty() || inner.closed {
                    return;
                }
                let max_ops = inner.config.max_batch_ops.max(1);
                let mut popped = Vec::with_capacity(inner.pending_writes.len().min(max_ops));
                while popped.len() < max_ops {
                    if let Some(op) = inner.pending_writes.pop_front() {
                        popped.push(op);
                    } else {
                        break;
                    }
                }
                (popped, inner.config.durability)
            };

            self.execute_write_batch(batch_ops, durability).await;
        }
    }

    async fn execute_write_batch(
        &self,
        pending: Vec<PendingKvOp>,
        durability: LsmDurabilityMode,
    ) {
        let mut records: Vec<KvRecord> = Vec::new();
        let mut replies: Vec<LocalOneshotSender<Result<(), LsmError>>> =
            Vec::with_capacity(pending.len());
        let mut put_count = 0u64;
        let mut del_count = 0u64;
        let batch_count = pending.len() as u64;

        let (start_lsn, wal_seq, store, cache, pipeline, keys, fence_epoch) = {
            let mut inner = self.inner.borrow_mut();
            if let Some(newer) = inner.fenced_by {
                let err = LsmError::FencedOut {
                    prefix: inner.keys.base_prefix().to_owned(),
                    local_epoch: inner.fence_epoch,
                    observed_epoch: newer,
                };
                drop(inner);
                for op in pending {
                    let _ = op.reply.send(Err(err.clone()));
                }
                return;
            }
            let base_lsn = inner.manifest.next_lsn;
            let mut cur_lsn = base_lsn;
            for item in pending {
                for op in item.ops {
                    let (key, value) = match op {
                        KvWriteOp::Put { key, value } => {
                            put_count += 1;
                            (key, KvValue::Put(value))
                        }
                        KvWriteOp::Delete { key } => {
                            del_count += 1;
                            (key, KvValue::Delete)
                        }
                    };
                    records.push(KvRecord {
                        key,
                        lsn: cur_lsn,
                        value,
                    });
                    cur_lsn = cur_lsn.saturating_add(1);
                }
                replies.push(item.reply);
            }
            let wseq = inner.manifest.next_wal_seq;
            if durability == LsmDurabilityMode::DisaggregatedSync {
                inner.manifest.next_wal_seq = inner.manifest.next_wal_seq.saturating_add(1);
            }
            (
                base_lsn,
                wseq,
                Rc::clone(&inner.store),
                inner.cache.clone(),
                inner.config.pipeline.clone(),
                inner.keys.clone(),
                inner.fence_epoch,
            )
        };

        let end_lsn = start_lsn + (records.len() as u64) - 1;

        if durability == LsmDurabilityMode::DisaggregatedSync {
            let wal_key = keys.wal_batch_key(wal_seq, fence_epoch);
            let framed = match encode_kv_wal_batch(&records, &pipeline, &wal_key, fence_epoch)
                .map_err(LsmError::from)
            {
                Ok(b) => b,
                Err(err) => {
                    for r in replies {
                        let _ = r.send(Err(err.clone()));
                    }
                    return;
                }
            };
            let byte_len = framed.len() as u64;
            if let Err(err) = store
                .put(&wal_key, framed.clone(), PutCondition::IfNotExists)
                .await
                .map_err(LsmError::from)
            {
                for r in replies {
                    let _ = r.send(Err(err.clone()));
                }
                return;
            }

            let wm = KvWalMeta {
                batch_seq: wal_seq,
                fence_epoch,
                object_key: wal_key.clone(),
                byte_len,
                min_lsn: start_lsn,
                max_lsn: end_lsn,
                record_count: records.len() as u32,
            };
            let next_wal_min = wal_seq.saturating_add(1);
            let next_lsn_min = end_lsn.saturating_add(1);

            let cas_res = self
                .commit_manifest_cas(move |m| {
                    m.wal_batches.push(wm.clone());
                    if m.next_wal_seq < next_wal_min {
                        m.next_wal_seq = next_wal_min;
                    }
                    if m.next_lsn < next_lsn_min {
                        m.next_lsn = next_lsn_min;
                    }
                })
                .await;

            if let Err(err) = cas_res {
                for r in replies {
                    let _ = r.send(Err(err.clone()));
                }
                return;
            }
            cache.put(&wal_key, &framed).await;
            self.inner.borrow_mut().metrics.wal_batches_uploaded += 1;
        }

        let spawn_flush_rt = {
            let mut inner = self.inner.borrow_mut();
            let next_lsn_min = end_lsn.saturating_add(1);
            if inner.manifest.next_lsn < next_lsn_min {
                inner.manifest.next_lsn = next_lsn_min;
            }
            for rec in records {
                let add_bytes = rec.approx_bytes();
                if inner.active_min_lsn == 0 || rec.lsn < inner.active_min_lsn {
                    inner.active_min_lsn = rec.lsn;
                }
                if rec.lsn > inner.active_max_lsn {
                    inner.active_max_lsn = rec.lsn;
                }
                let prev_bytes = inner
                    .active_memtable
                    .insert(rec.key, (rec.lsn, rec.value))
                    .map_or(0, |(_, prev_v)| match prev_v {
                        KvValue::Put(b) => b.len(),
                        KvValue::Delete => 0,
                    });
                inner.active_memtable_bytes = inner
                    .active_memtable_bytes
                    .saturating_sub(prev_bytes)
                    .saturating_add(add_bytes);
            }
            inner.metrics.puts += put_count;
            inner.metrics.deletes += del_count;
            inner.metrics.write_batches += batch_count;

            if inner.active_memtable_bytes >= inner.config.memtable_max_bytes {
                freeze_active_memtable(&mut inner);
                if !inner.flush_in_progress {
                    Some(inner.runtime.clone())
                } else {
                    None
                }
            } else {
                None
            }
        };

        for r in replies {
            let _ = r.send(Ok(()));
        }

        if let Some(rt) = spawn_flush_rt {
            let this = self.clone();
            rt.spawn_background(Box::pin(async move {
                let _ = this.flush_frozen_memtables().await;
            }));
        }
    }

    async fn flush_frozen_memtables(&self) -> Result<usize, LsmError> {
        loop {
            let wait_rx = {
                let mut inner = self.inner.borrow_mut();
                if inner.flush_in_progress {
                    let (tx, rx) = LocalOneshotSender::channel();
                    inner.flush_waiters.push(tx);
                    Some(rx)
                } else if inner.frozen_memtables.is_empty() {
                    return Ok(0);
                } else {
                    inner.flush_in_progress = true;
                    None
                }
            };

            if let Some(rx) = wait_rx {
                let _ = rx.await.map_err(|()| LsmError::Closed)??;
                if self.inner.borrow().frozen_memtables.is_empty() {
                    return Ok(0);
                }
                continue;
            }
            break;
        }

        struct FlushGuard<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> {
            inner: Rc<RefCell<LsmEngineInner<S, C, Rt>>>,
            completed: bool,
        }
        impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> Drop for FlushGuard<S, C, Rt> {
            fn drop(&mut self) {
                let waiters = {
                    let mut inner = self.inner.borrow_mut();
                    inner.flush_in_progress = false;
                    if !self.completed {
                        core::mem::take(&mut inner.flush_waiters)
                    } else {
                        Vec::new()
                    }
                };
                for w in waiters {
                    let _ = w.send(Err(LsmError::Transient(String::from(
                        "LSM flush future cancelled",
                    ))));
                }
            }
        }
        let mut guard = FlushGuard {
            inner: Rc::clone(&self.inner),
            completed: false,
        };

        let res = self.flush_frozen_memtables_inner().await;

        guard.completed = true;
        let waiters = {
            let mut inner = self.inner.borrow_mut();
            inner.flush_in_progress = false;
            core::mem::take(&mut inner.flush_waiters)
        };
        for w in waiters {
            let _ = w.send(res.clone());
        }
        res
    }

    async fn flush_frozen_memtables_inner(&self) -> Result<usize, LsmError> {
        let mut flushed_count = 0usize;

        loop {
            let (frozen, sst_id, store, cache, keys, pipeline, fence_epoch, block_bytes, bpk) = {
                let mut inner = self.inner.borrow_mut();
                if let Some(newer) = inner.fenced_by {
                    return Err(LsmError::FencedOut {
                        prefix: inner.keys.base_prefix().to_owned(),
                        local_epoch: inner.fence_epoch,
                        observed_epoch: newer,
                    });
                }
                let Some(front) = inner.frozen_memtables.front().cloned() else {
                    break;
                };
                let sid = inner.manifest.next_sst_id;
                inner.manifest.next_sst_id = inner.manifest.next_sst_id.saturating_add(1);
                (
                    front,
                    sid,
                    Rc::clone(&inner.store),
                    inner.cache.clone(),
                    inner.keys.clone(),
                    inner.config.pipeline.clone(),
                    inner.fence_epoch,
                    inner.config.sst_block_bytes,
                    inner.config.bloom_bits_per_key,
                )
            };

            let records: Vec<KvRecord> = frozen
                .entries
                .into_iter()
                .map(|(key, (lsn, value))| KvRecord { key, lsn, value })
                .collect();
            if records.is_empty() {
                self.inner.borrow_mut().frozen_memtables.pop_front();
                continue;
            }

            let sst_key = keys.sst_key(sst_id, fence_epoch, 0);
            let built = build_kv_sstable(
                records,
                block_bytes,
                bpk,
                &pipeline,
                &sst_key,
                fence_epoch,
            )?;
            let byte_len = built.bytes.len() as u64;

            store
                .put(&sst_key, built.bytes, PutCondition::IfNotExists)
                .await?;

            let meta = KvSstMeta {
                sst_id,
                level: 0,
                fence_epoch,
                object_key: sst_key,
                byte_len,
                entry_count: built.footer.entry_count,
                min_key: built.min_key,
                max_key: built.max_key,
                min_lsn: frozen.min_lsn.min(built.min_lsn),
                max_lsn: frozen.max_lsn.max(built.max_lsn),
            };
            let loaded = LoadedKvSst {
                meta: meta.clone(),
                bloom: built.bloom,
                index: built.index,
            };

            let covered_lsn = meta.max_lsn;
            let alloc_next_sst = sst_id.saturating_add(1);
            let alloc_next_lsn = covered_lsn.saturating_add(1);
            let meta_for_cas = meta.clone();

            let gc_wal_keys = self
                .commit_manifest_cas(move |m| {
                    m.normalize_levels();
                    let mut obsolete = Vec::new();
                    m.wal_batches.retain(|wm| {
                        if wm.max_lsn <= covered_lsn {
                            obsolete.push(wm.object_key.clone());
                            false
                        } else {
                            true
                        }
                    });
                    m.levels[0].push(meta_for_cas.clone());
                    if m.next_sst_id < alloc_next_sst {
                        m.next_sst_id = alloc_next_sst;
                    }
                    if m.next_lsn < alloc_next_lsn {
                        m.next_lsn = alloc_next_lsn;
                    }
                    obsolete
                })
                .await?;

            let spawn_compact_rt = {
                let mut inner = self.inner.borrow_mut();
                if inner
                    .frozen_memtables
                    .front()
                    .is_some_and(|f| f.id == frozen.id)
                {
                    inner.frozen_memtables.pop_front();
                }
                inner.loaded_ssts.insert(sst_id, loaded);
                inner.metrics.memtables_flushed += 1;
                let thresh = inner.config.l0_compaction_threshold;
                if thresh > 0
                    && inner.manifest.levels[0].len() >= thresh
                    && !inner.compaction_in_progress
                {
                    Some(inner.runtime.clone())
                } else {
                    None
                }
            };

            let gc_count = gc_wal_keys.len();
            for old_wal in gc_wal_keys {
                let _ = store.delete(&old_wal).await;
                cache.invalidate(&old_wal).await;
            }
            if gc_count > 0 {
                self.inner.borrow_mut().metrics.objects_gc_deleted += gc_count as u64;
            }

            flushed_count += 1;

            if let Some(rt) = spawn_compact_rt {
                let this = self.clone();
                rt.spawn_background(Box::pin(async move {
                    let _ = this.run_leveled_compaction_step(false).await;
                }));
            }
        }

        Ok(flushed_count)
    }

    async fn run_leveled_compaction_step(&self, allow_any_l0: bool) -> Result<usize, LsmError> {
        let plan_bundle = {
            let mut inner = self.inner.borrow_mut();
            if inner.closed {
                return Err(LsmError::Closed);
            }
            if let Some(newer) = inner.fenced_by {
                return Err(LsmError::FencedOut {
                    prefix: inner.keys.base_prefix().to_owned(),
                    local_epoch: inner.fence_epoch,
                    observed_epoch: newer,
                });
            }
            if inner.compaction_in_progress {
                return Ok(0);
            }
            inner.manifest.normalize_levels();

            let policy = inner.config.compaction_policy();
            let Some(plan) = pick_compaction_plan(&inner.manifest, &policy, allow_any_l0) else {
                return Ok(0);
            };
            inner.compaction_in_progress = true;
            (
                plan,
                Rc::clone(&inner.store),
                inner.cache.clone(),
                inner.keys.clone(),
                inner.config.pipeline.clone(),
                inner.fence_epoch,
                inner.config.target_sst_bytes,
                inner.config.sst_block_bytes,
                inner.config.bloom_bits_per_key,
            )
        };

        let (
            plan,
            store,
            cache,
            keys,
            pipeline,
            fence_epoch,
            target_sst_bytes,
            block_bytes,
            bpk,
        ) = plan_bundle;

        struct CompactGuard<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> {
            inner: Rc<RefCell<LsmEngineInner<S, C, Rt>>>,
        }
        impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> Drop for CompactGuard<S, C, Rt> {
            fn drop(&mut self) {
                self.inner.borrow_mut().compaction_in_progress = false;
            }
        }
        let _guard = CompactGuard {
            inner: Rc::clone(&self.inner),
        };

        let mut merged_raw: Vec<KvRecord> = Vec::new();
        let mut src_ids: BTreeSet<u64> = BTreeSet::new();
        let mut dst_ids: BTreeSet<u64> = BTreeSet::new();
        let mut gc_keys: Vec<String> = Vec::new();

        for meta in plan.src_ssts.iter().chain(plan.dst_ssts.iter()) {
            let loaded = self.inner.borrow().loaded_ssts.get(&meta.sst_id).cloned();
            if let Some(loaded) = loaded {
                for (block_idx, handle) in loaded.index.blocks.iter().enumerate() {
                    let recs = self
                        .read_sst_block(
                            store.as_ref(),
                            &cache,
                            &pipeline,
                            meta,
                            block_idx,
                            handle.offset,
                            handle.len,
                        )
                        .await?;
                    merged_raw.extend(recs);
                }
            }
            if usize::from(meta.level) == plan.src_level {
                src_ids.insert(meta.sst_id);
            } else {
                dst_ids.insert(meta.sst_id);
            }
            gc_keys.push(meta.object_key.clone());
        }

        let (merged, tombstones_reclaimed) =
            merge_compaction_records(merged_raw, plan.drop_tombstones);

        let chunks = split_records_into_sst_chunks(merged, target_sst_bytes);
        let mut new_outputs: Vec<(KvSstMeta, LoadedKvSst)> = Vec::with_capacity(chunks.len());
        let mut max_alloc_id = 0u64;

        for chunk in chunks {
            let sst_id = {
                let mut inner = self.inner.borrow_mut();
                let id = inner.manifest.next_sst_id;
                inner.manifest.next_sst_id = inner.manifest.next_sst_id.saturating_add(1);
                id
            };
            if sst_id > max_alloc_id {
                max_alloc_id = sst_id;
            }
            let sst_key = keys.sst_key(sst_id, fence_epoch, plan.dst_level as u8);
            let built = build_kv_sstable(
                chunk,
                block_bytes,
                bpk,
                &pipeline,
                &sst_key,
                fence_epoch,
            )?;
            let byte_len = built.bytes.len() as u64;
            store
                .put(&sst_key, built.bytes, PutCondition::IfNotExists)
                .await?;
            let meta = KvSstMeta {
                sst_id,
                level: plan.dst_level as u8,
                fence_epoch,
                object_key: sst_key,
                byte_len,
                entry_count: built.footer.entry_count,
                min_key: built.min_key,
                max_key: built.max_key,
                min_lsn: built.min_lsn,
                max_lsn: built.max_lsn,
            };
            let loaded = LoadedKvSst {
                meta: meta.clone(),
                bloom: built.bloom,
                index: built.index,
            };
            new_outputs.push((meta, loaded));
        }

        let src_level = plan.src_level;
        let dst_level = plan.dst_level;
        let src_set = src_ids.clone();
        let dst_set = dst_ids.clone();
        let new_metas_for_cas: Vec<KvSstMeta> =
            new_outputs.iter().map(|(m, _)| m.clone()).collect();
        let alloc_next = max_alloc_id.saturating_add(1);

        self.commit_manifest_cas(move |m| {
            m.normalize_levels();
            m.levels[src_level].retain(|s| !src_set.contains(&s.sst_id));
            m.levels[dst_level].retain(|s| !dst_set.contains(&s.sst_id));
            m.levels[dst_level].extend(new_metas_for_cas.iter().cloned());
            if dst_level >= 1 {
                m.levels[dst_level].sort_by(|a, b| a.min_key.cmp(&b.min_key));
            }
            if max_alloc_id > 0 && m.next_sst_id < alloc_next {
                m.next_sst_id = alloc_next;
            }
        })
        .await?;

        let new_count = new_outputs.len() as u64;
        {
            let mut inner = self.inner.borrow_mut();
            for sid in src_ids.iter().chain(dst_ids.iter()) {
                inner.loaded_ssts.remove(sid);
            }
            for (meta, loaded) in new_outputs {
                inner.loaded_ssts.insert(meta.sst_id, loaded);
            }
            inner.metrics.sstables_compacted += new_count;
            inner.metrics.tombstones_reclaimed += tombstones_reclaimed;
        }

        let defer = {
            let mut inner = self.inner.borrow_mut();
            if inner.active_scans > 0 {
                inner.deferred_gc_keys.extend(gc_keys.iter().cloned());
                true
            } else {
                false
            }
        };
        if !defer {
            let gc_count = gc_keys.len();
            for old_key in gc_keys {
                let _ = store.delete(&old_key).await;
                cache.invalidate(&old_key).await;
            }
            self.inner.borrow_mut().metrics.objects_gc_deleted += gc_count as u64;
        }

        Ok(src_ids.len() + dst_ids.len())
    }

    async fn commit_manifest_cas<R, F>(&self, mut mutate: F) -> Result<R, LsmError>
    where
        F: FnMut(&mut KvManifest) -> R,
    {
        for attempt in 0..MAX_MANIFEST_CAS_RETRIES {
            let (store, manifest_key, prefix, local_epoch, mut candidate, prev_etag) = {
                let inner = self.inner.borrow();
                if let Some(newer) = inner.fenced_by {
                    return Err(LsmError::FencedOut {
                        prefix: inner.keys.base_prefix().to_owned(),
                        local_epoch: inner.fence_epoch,
                        observed_epoch: newer,
                    });
                }
                (
                    Rc::clone(&inner.store),
                    inner.keys.manifest_key(),
                    inner.keys.base_prefix().to_owned(),
                    inner.fence_epoch,
                    inner.manifest.clone(),
                    inner.manifest_etag.clone(),
                )
            };

            let ret = mutate(&mut candidate);
            candidate.manifest_seq = candidate.manifest_seq.saturating_add(1);
            let encoded = candidate.encode()?;

            match store
                .put(&manifest_key, encoded, PutCondition::IfMatch(prev_etag))
                .await
                .map_err(LsmError::from)
            {
                Ok(meta) => {
                    let mut inner = self.inner.borrow_mut();
                    let prev_wal = inner.manifest.next_wal_seq;
                    let prev_sst = inner.manifest.next_sst_id;
                    let prev_lsn = inner.manifest.next_lsn;
                    inner.manifest = candidate;
                    if inner.manifest.next_wal_seq < prev_wal {
                        inner.manifest.next_wal_seq = prev_wal;
                    }
                    if inner.manifest.next_sst_id < prev_sst {
                        inner.manifest.next_sst_id = prev_sst;
                    }
                    if inner.manifest.next_lsn < prev_lsn {
                        inner.manifest.next_lsn = prev_lsn;
                    }
                    inner.manifest_etag = meta.etag;
                    return Ok(ret);
                }
                Err(LsmError::PreconditionFailed { .. }) => {
                    let fetched = store.get(&manifest_key).await?;
                    let remote = KvManifest::decode(&fetched.bytes)?;
                    if remote.fence_epoch > local_epoch {
                        self.inner.borrow_mut().fenced_by = Some(remote.fence_epoch);
                        return Err(LsmError::FencedOut {
                            prefix,
                            local_epoch,
                            observed_epoch: remote.fence_epoch,
                        });
                    }
                    let mut inner = self.inner.borrow_mut();
                    let prev_wal = inner.manifest.next_wal_seq;
                    let prev_sst = inner.manifest.next_sst_id;
                    let prev_lsn = inner.manifest.next_lsn;
                    inner.manifest = remote;
                    if inner.manifest.next_wal_seq < prev_wal {
                        inner.manifest.next_wal_seq = prev_wal;
                    }
                    if inner.manifest.next_sst_id < prev_sst {
                        inner.manifest.next_sst_id = prev_sst;
                    }
                    if inner.manifest.next_lsn < prev_lsn {
                        inner.manifest.next_lsn = prev_lsn;
                    }
                    inner.manifest_etag = fetched.etag;
                    inner.metrics.manifest_cas_retries += 1;
                    if attempt + 1 == MAX_MANIFEST_CAS_RETRIES {
                        return Err(LsmError::Transient(String::from(
                            "LSM manifest CAS exceeded max retries",
                        )));
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Err(LsmError::Transient(String::from(
            "LSM manifest CAS exhausted retries",
        )))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MergeSource {
    Mem(usize),
    Sst(usize),
}

struct ScanGuard<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> {
    kv: LsmEngine<S, C, Rt>,
}

impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> ScanGuard<S, C, Rt> {
    fn enter(kv: LsmEngine<S, C, Rt>) -> Self {
        kv.inner.borrow_mut().active_scans += 1;
        Self { kv }
    }
}

impl<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime> Drop for ScanGuard<S, C, Rt> {
    fn drop(&mut self) {
        let to_gc = {
            let mut inner = self.kv.inner.borrow_mut();
            inner.active_scans = inner.active_scans.saturating_sub(1);
            if inner.active_scans == 0 && !inner.deferred_gc_keys.is_empty() {
                Some((
                    core::mem::take(&mut inner.deferred_gc_keys),
                    Rc::clone(&inner.store),
                    inner.cache.clone(),
                    inner.runtime.clone(),
                ))
            } else {
                None
            }
        };
        if let Some((keys, store, cache, rt)) = to_gc {
            let kv = self.kv.clone();
            rt.spawn_background(Box::pin(async move {
                let count = keys.len() as u64;
                for k in keys {
                    let _ = store.delete(&k).await;
                    cache.invalidate(&k).await;
                }
                kv.inner.borrow_mut().metrics.objects_gc_deleted += count;
            }));
        }
    }
}

struct FwdMergeItem {
    rec: KvRecord,
    source: MergeSource,
}

impl PartialEq for FwdMergeItem {
    fn eq(&self, other: &Self) -> bool {
        self.rec.key == other.rec.key && self.rec.lsn == other.rec.lsn
    }
}
impl Eq for FwdMergeItem {}

impl PartialOrd for FwdMergeItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for FwdMergeItem {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        other
            .rec
            .key
            .cmp(&self.rec.key)
            .then_with(|| self.rec.lsn.cmp(&other.rec.lsn))
    }
}

struct RevMergeItem {
    rec: KvRecord,
    source: MergeSource,
}

impl PartialEq for RevMergeItem {
    fn eq(&self, other: &Self) -> bool {
        self.rec.key == other.rec.key && self.rec.lsn == other.rec.lsn
    }
}
impl Eq for RevMergeItem {}

impl PartialOrd for RevMergeItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for RevMergeItem {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.rec
            .key
            .cmp(&other.rec.key)
            .then_with(|| self.rec.lsn.cmp(&other.rec.lsn))
    }
}

struct SstBlockCursor {
    meta: KvSstMeta,
    remaining_blocks: VecDeque<(usize, u64, u32)>,
    current_records: VecDeque<KvRecord>,
    start: Option<Vec<u8>>,
    end: Option<Vec<u8>>,
    reverse: bool,
}

impl SstBlockCursor {
    async fn next_record<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime>(
        &mut self,
        kv: &LsmEngine<S, C, Rt>,
        store: &S,
        cache: &C,
        pipeline: &EnvelopePipeline,
    ) -> Result<Option<KvRecord>, LsmError> {
        loop {
            if let Some(rec) = self.current_records.pop_front() {
                return Ok(Some(rec));
            }
            let Some((block_idx, offset, len)) = self.remaining_blocks.pop_front() else {
                return Ok(None);
            };
            let mut decoded = kv
                .read_sst_block(store, cache, pipeline, &self.meta, block_idx, offset, len)
                .await?;
            decoded.dedup_by(|a, b| a.key == b.key);
            decoded.retain(|r| {
                if let Some(ref lo) = self.start
                    && r.key.as_slice() < lo.as_slice()
                {
                    return false;
                }
                if let Some(ref hi) = self.end
                    && r.key.as_slice() >= hi.as_slice()
                {
                    return false;
                }
                true
            });
            if self.reverse {
                decoded.reverse();
            }
            self.current_records = decoded.into();
        }
    }
}

fn freeze_active_memtable<S: ObjectStore, C: LsmBlockCache, Rt: LsmRuntime>(
    inner: &mut LsmEngineInner<S, C, Rt>,
) {
    if inner.active_memtable.is_empty() {
        return;
    }
    let entries = core::mem::take(&mut inner.active_memtable);
    inner.active_memtable_bytes = 0;
    let min_lsn = core::mem::replace(&mut inner.active_min_lsn, 0);
    let max_lsn = core::mem::replace(&mut inner.active_max_lsn, 0);
    let id = inner.next_frozen_id;
    inner.next_frozen_id = inner.next_frozen_id.saturating_add(1);
    inner.frozen_memtables.push_back(FrozenMemTable {
        id,
        entries,
        min_lsn,
        max_lsn,
    });
}

async fn acquire_kv_manifest_lease<S: ObjectStore>(
    store: &S,
    keys: &LsmKeySpace,
    fence_epoch: u64,
) -> Result<(KvManifest, String, u64), LsmError> {
    let manifest_key = keys.manifest_key();
    let mut retries = 0u64;

    for _ in 0..MAX_MANIFEST_CAS_RETRIES {
        match store.get(&manifest_key).await.map_err(LsmError::from) {
            Ok(existing) => {
                let mut manifest = KvManifest::decode(&existing.bytes)?;
                if manifest.fence_epoch > fence_epoch {
                    return Err(LsmError::FencedOut {
                        prefix: keys.base_prefix().to_owned(),
                        local_epoch: fence_epoch,
                        observed_epoch: manifest.fence_epoch,
                    });
                }
                manifest.fence_epoch = fence_epoch;
                manifest.manifest_seq = manifest.manifest_seq.saturating_add(1);
                let encoded = manifest.encode()?;
                match store
                    .put(&manifest_key, encoded, PutCondition::IfMatch(existing.etag))
                    .await
                    .map_err(LsmError::from)
                {
                    Ok(meta) => return Ok((manifest, meta.etag, retries)),
                    Err(LsmError::PreconditionFailed { .. }) => {
                        retries += 1;
                    }
                    Err(err) => return Err(err),
                }
            }
            Err(LsmError::NotFound(_)) => {
                let manifest = KvManifest::empty(fence_epoch);
                let encoded = manifest.encode()?;
                match store
                    .put(&manifest_key, encoded, PutCondition::IfNotExists)
                    .await
                    .map_err(LsmError::from)
                {
                    Ok(meta) => return Ok((manifest, meta.etag, retries)),
                    Err(LsmError::PreconditionFailed { .. }) => {
                        retries += 1;
                    }
                    Err(err) => return Err(err),
                }
            }
            Err(err) => return Err(err),
        }
    }

    Err(LsmError::Transient(String::from(
        "exceeded max retries acquiring LSM manifest lease",
    )))
}

type LocalKvFut<'a, T> = Pin<Box<dyn Future<Output = Result<T, LsmError>> + 'a>>;

#[allow(clippy::type_complexity)]
async fn prefetch_kv_state<S: ObjectStore, C: LsmBlockCache>(
    store: &S,
    cache: &C,
    pipeline: &EnvelopePipeline,
    manifest: &KvManifest,
    concurrency: usize,
) -> Result<
    (
        BTreeMap<u64, LoadedKvSst>,
        BTreeMap<Vec<u8>, (u64, KvValue)>,
        usize,
        u64,
        u64,
    ),
    LsmError,
> {
    let max_conc = concurrency.max(1);
    let mut loaded_ssts = BTreeMap::new();

    let all_ssts: Vec<KvSstMeta> = manifest
        .levels
        .iter()
        .flat_map(|lvl| lvl.iter().cloned())
        .collect();

    for chunk in all_ssts.chunks(max_conc) {
        let mut futs: Vec<LocalKvFut<'_, LoadedKvSst>> = Vec::with_capacity(chunk.len());
        for meta in chunk {
            let meta_c = meta.clone();
            futs.push(Box::pin(async move {
                load_kv_sst_metadata(store, cache, meta_c).await
            }));
        }
        for loaded in join_all_local(futs).await? {
            loaded_ssts.insert(loaded.meta.sst_id, loaded);
        }
    }

    let mut active_memtable: BTreeMap<Vec<u8>, (u64, KvValue)> = BTreeMap::new();
    let mut approx_bytes = 0usize;
    let mut min_lsn = 0u64;
    let mut max_lsn = 0u64;

    for chunk in manifest.wal_batches.chunks(max_conc) {
        let mut futs: Vec<LocalKvFut<'_, Vec<KvRecord>>> = Vec::with_capacity(chunk.len());
        for wm in chunk {
            let wm_c = wm.clone();
            futs.push(Box::pin(async move {
                let framed = if let Some(c) = cache.get(&wm_c.object_key).await {
                    c
                } else {
                    let fetched = store.get(&wm_c.object_key).await?.bytes;
                    cache.put(&wm_c.object_key, &fetched).await;
                    fetched
                };
                Ok(decode_kv_wal_batch(
                    &framed,
                    pipeline,
                    &wm_c.object_key,
                    wm_c.fence_epoch,
                )?)
            }));
        }
        for batch_recs in join_all_local(futs).await? {
            for rec in batch_recs {
                if min_lsn == 0 || rec.lsn < min_lsn {
                    min_lsn = rec.lsn;
                }
                if rec.lsn > max_lsn {
                    max_lsn = rec.lsn;
                }
                let should_apply = active_memtable
                    .get(&rec.key)
                    .is_none_or(|(prev_lsn, _)| rec.lsn >= *prev_lsn);
                if should_apply {
                    let add = rec.approx_bytes();
                    let sub = active_memtable
                        .insert(rec.key, (rec.lsn, rec.value))
                        .map_or(0, |(_, prev)| match prev {
                            KvValue::Put(b) => b.len(),
                            KvValue::Delete => 0,
                        });
                    approx_bytes = approx_bytes.saturating_sub(sub).saturating_add(add);
                }
            }
        }
    }

    Ok((loaded_ssts, active_memtable, approx_bytes, min_lsn, max_lsn))
}

async fn load_kv_sst_metadata<S: ObjectStore, C: LsmBlockCache>(
    store: &S,
    cache: &C,
    meta: KvSstMeta,
) -> Result<LoadedKvSst, LsmError> {
    if meta.byte_len < KV_SST_FOOTER_LEN as u64 {
        return Err(LsmError::CorruptData(String::from(
            "KV SSTable shorter than 48-byte footer",
        )));
    }
    let footer_key = format!("{}#footer", meta.object_key);
    let footer_bytes = if let Some(cached) = cache.get(&footer_key).await {
        cached
    } else {
        let range = ByteRange::from_offset_len(
            meta.byte_len - KV_SST_FOOTER_LEN as u64,
            KV_SST_FOOTER_LEN as u64,
        )?;
        let fetched = store.get_range(&meta.object_key, range).await?;
        cache.put(&footer_key, &fetched).await;
        fetched
    };
    let footer = KvSstFooter::decode(&footer_bytes)?;

    let bloom_end_abs = footer
        .bloom_offset
        .checked_add(u64::from(footer.bloom_len))
        .ok_or_else(|| LsmError::CorruptData(String::from("KV footer bloom overflow")))?;
    let index_end_abs = footer
        .index_offset
        .checked_add(u64::from(footer.index_len))
        .ok_or_else(|| LsmError::CorruptData(String::from("KV footer index overflow")))?;
    let meta_range_start = footer.bloom_offset.min(footer.index_offset);
    let meta_range_end = bloom_end_abs.max(index_end_abs);
    if meta_range_end > meta.byte_len.saturating_sub(KV_SST_FOOTER_LEN as u64) {
        return Err(LsmError::CorruptData(String::from(
            "KV SSTable metadata range exceeds file bounds",
        )));
    }
    let meta_cache_key = format!("{}#meta", meta.object_key);
    let meta_blob = if let Some(cached) = cache.get(&meta_cache_key).await {
        cached
    } else {
        let range = ByteRange::new(meta_range_start, meta_range_end)?;
        let fetched = store.get_range(&meta.object_key, range).await?;
        cache.put(&meta_cache_key, &fetched).await;
        fetched
    };

    let bloom_rel = (footer.bloom_offset - meta_range_start) as usize;
    let bloom_end = bloom_rel
        .checked_add(footer.bloom_len as usize)
        .ok_or_else(|| LsmError::CorruptData(String::from("KV bloom slice overflow")))?;
    let index_rel = (footer.index_offset - meta_range_start) as usize;
    let index_end = index_rel
        .checked_add(footer.index_len as usize)
        .ok_or_else(|| LsmError::CorruptData(String::from("KV index slice overflow")))?;
    let bloom_slice = meta_blob
        .get(bloom_rel..bloom_end)
        .ok_or_else(|| LsmError::CorruptData(String::from("KV bloom truncated")))?;
    let index_slice = meta_blob
        .get(index_rel..index_end)
        .ok_or_else(|| LsmError::CorruptData(String::from("KV index truncated")))?;
    let bloom = BloomFilter::decode(bloom_slice)?;
    let index = KvSstIndex::decode(index_slice)?;
    Ok(LoadedKvSst { meta, bloom, index })
}

async fn join_all_local<'a, T>(mut futs: Vec<LocalKvFut<'a, T>>) -> Result<Vec<T>, LsmError> {
    let mut results: Vec<Option<T>> = (0..futs.len()).map(|_| None).collect();
    let mut remaining = futs.len();

    core::future::poll_fn(|cx| {
        for i in 0..futs.len() {
            if results[i].is_some() {
                continue;
            }
            match futs[i].as_mut().poll(cx) {
                Poll::Ready(Ok(val)) => {
                    results[i] = Some(val);
                    remaining -= 1;
                }
                Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                Poll::Pending => {}
            }
        }
        if remaining == 0 {
            let out = results
                .iter_mut()
                .map(|slot| slot.take().expect("all futures completed"))
                .collect();
            Poll::Ready(Ok(out))
        } else {
            Poll::Pending
        }
    })
    .await
}
