//! Binary formats for disaggregated leveled LSM key-value stores:
//!
//! - [`KvRecord`], [`KvValue`], [`KvWriteOp`], and [`KvWriteBatch`]: arbitrary binary keys &
//!   values with monotonic logical sequence numbers (`lsn`) and point delete tombstones.
//! - [`LsmKeySpace`]: path-traversal-safe object-store key layout (`manifest.bin`, `wal/*.kwal`,
//!   `sst/*.ksst`).
//! - [`KvManifest`] (`GAKM` v1, CRC32C-verified): monotonic `u64` epoch-fenced leveled LSM
//!   manifest tracking uncompacted KV WAL batches and multi-level SSTables (overlapping L0 plus
//!   strictly non-overlapping `L >= 1` sorted key ranges).
//! - [`encode_kv_wal_batch`] / [`decode_kv_wal_batch`] (`GAKW` v1, CRC32C-verified inside
//!   [`EnvelopePipeline`]): atomic group-committed `Put`/`Delete` write batches.
//! - Multi-block [`build_kv_sstable`] / [`decode_kv_sstable_block`] (`GAKF` 48-byte EOF footer,
//!   `GAKI` CRC32C block index, `GABL` [`BloomFilter`], per-block compression + AES-256-GCM AAD
//!   authentication).

use alloc::{borrow::ToOwned, format, string::String, vec, vec::Vec};

use crate::{bloom::BloomFilter, crc32c, error::LsmCoreError, pipeline::EnvelopePipeline};

/// Hard ceiling on object-store key/prefix UTF-8 byte length (`1024` bytes, matching AWS S3).
pub const MAX_OBJECT_KEY_BYTES: usize = 1024;

/// Magic bytes identifying a v1 KV manifest (`GAKM`).
pub const KV_MANIFEST_MAGIC: [u8; 4] = *b"GAKM";
/// Current KV manifest wire version.
pub const KV_MANIFEST_VERSION: u16 = 1;

/// Magic bytes identifying a v1 KV WAL batch (`GAKW`).
pub const KV_WAL_MAGIC: [u8; 4] = *b"GAKW";
/// Magic bytes identifying a v1 KV SSTable block (`GAKS`).
pub const KV_SST_BLOCK_MAGIC: [u8; 4] = *b"GAKS";
/// Magic bytes identifying a v1 KV SSTable index (`GAKI`).
pub const KV_SST_INDEX_MAGIC: [u8; 4] = *b"GAKI";
/// Magic bytes identifying a v1 KV SSTable 48-byte EOF footer (`GAKF`).
pub const KV_SST_FOOTER_MAGIC: [u8; 4] = *b"GAKF";

/// Fixed byte length of a serialized [`KvSstFooter`] at the end of every KV SSTable object.
pub const KV_SST_FOOTER_LEN: usize = 48;

/// Default target raw data block size inside KV SSTables (`32 KiB`).
pub const DEFAULT_KV_SST_BLOCK_BYTES: usize = 32 * 1024;
/// Maximum allowed user key byte length (`64 KiB`).
pub const MAX_KV_KEY_BYTES: usize = 64 * 1024;
/// Maximum allowed user value byte length (`16 MiB`).
pub const MAX_KV_VALUE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum LSM levels supported (`L0..=L6`).
pub const MAX_KV_LSM_LEVELS: usize = 7;
/// Maximum WAL batch descriptors allowed in a single [`KvManifest`].
pub const MAX_KV_MANIFEST_WAL_BATCHES: usize = 4096;
/// Maximum SSTables allowed across all levels in a single [`KvManifest`].
pub const MAX_KV_MANIFEST_SSTABLES: usize = 8192;
/// Maximum data blocks allowed in one KV SSTable.
pub const MAX_KV_SST_BLOCKS: usize = 65_536;
/// Maximum records allowed in one KV SSTable data block or WAL batch.
pub const MAX_KV_RECORDS_PER_BLOCK: usize = 131_072;

const KV_KIND_PUT: u8 = 1;
const KV_KIND_DELETE: u8 = 2;

/// Validates an object-store key against empty, oversized, path-traversal, and header-injection
/// bytes.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `key` violates object-key constraints.
pub fn validate_object_key(key: &str) -> Result<(), LsmCoreError> {
    if key.is_empty() || key.len() > MAX_OBJECT_KEY_BYTES {
        return Err(LsmCoreError::InvalidConfig(format!(
            "object key length must be in 1..={MAX_OBJECT_KEY_BYTES}"
        )));
    }
    if key.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n') {
        return Err(LsmCoreError::InvalidConfig(String::from(
            "object key must not contain NUL, CR, or LF bytes",
        )));
    }
    if key.split('/').any(|seg| seg == "..") {
        return Err(LsmCoreError::InvalidConfig(String::from(
            "object key must not contain `..` path traversal segments",
        )));
    }
    Ok(())
}

/// Validates a KV user key against [`MAX_KV_KEY_BYTES`].
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `key.len() > MAX_KV_KEY_BYTES`.
pub fn validate_kv_key(key: &[u8]) -> Result<(), LsmCoreError> {
    if key.len() > MAX_KV_KEY_BYTES {
        return Err(LsmCoreError::InvalidConfig(format!(
            "KV key length {} exceeds max {}",
            key.len(),
            MAX_KV_KEY_BYTES
        )));
    }
    Ok(())
}

/// One mutation inside an atomic [`KvWriteBatch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvWriteOp {
    /// Insert or overwrite `key` with `value`.
    Put {
        /// Arbitrary binary key.
        key: Vec<u8>,
        /// Arbitrary binary value.
        value: Vec<u8>,
    },
    /// Record a point delete tombstone for `key`.
    Delete {
        /// Arbitrary binary key to delete.
        key: Vec<u8>,
    },
}

/// Atomic multi-key mutation batch applied all-or-nothing under consecutive LSNs.
///
/// Ideal for maintaining consistent secondary indexes (e.g., atomically deleting an old
/// `(old_score, user)` leaderboard entry and inserting `(new_score, user)`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvWriteBatch {
    ops: Vec<KvWriteOp>,
}

impl KvWriteBatch {
    /// Creates an empty [`KvWriteBatch`].
    #[must_use]
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    /// Appends a `Put(key, value)` operation to this batch.
    pub fn put(&mut self, key: impl Into<Vec<u8>>, value: impl Into<Vec<u8>>) -> &mut Self {
        self.ops.push(KvWriteOp::Put {
            key: key.into(),
            value: value.into(),
        });
        self
    }

    /// Appends a `Delete(key)` tombstone operation to this batch.
    pub fn delete(&mut self, key: impl Into<Vec<u8>>) -> &mut Self {
        self.ops.push(KvWriteOp::Delete { key: key.into() });
        self
    }

    /// Returns `true` if this batch contains no operations.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Returns the number of operations in this batch.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Borrows the queued write operations in submission order.
    #[inline]
    #[must_use]
    pub fn ops(&self) -> &[KvWriteOp] {
        &self.ops
    }

    /// Consumes this batch and returns its queued write operations.
    #[inline]
    #[must_use]
    pub fn into_ops(self) -> Vec<KvWriteOp> {
        self.ops
    }
}

/// Stored value variant inside the LSM engine (`Put` payload or `Delete` point tombstone).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvValue {
    /// Live binary value associated with a key.
    Put(Vec<u8>),
    /// Point tombstone shadowing any older version of the same key at deeper LSM levels.
    Delete,
}

/// One versioned LSM record ordered by `(key ASC, lsn DESC)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvRecord {
    /// Arbitrary binary user key (need not be UTF-8; compared lexicographically).
    pub key: Vec<u8>,
    /// Monotonic logical sequence number (`>= 1`).
    pub lsn: u64,
    /// Value payload or delete tombstone.
    pub value: KvValue,
}

impl KvRecord {
    /// Returns the approximate in-memory byte footprint of this record.
    #[inline]
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        let val_len = match &self.value {
            KvValue::Put(v) => v.len(),
            KvValue::Delete => 0,
        };
        self.key.len().saturating_add(val_len).saturating_add(24)
    }
}

/// Computes the smallest byte vector strictly greater than every key starting with `prefix`.
///
/// Returns `None` when `prefix` is empty or consists exclusively of `0xFF` bytes (meaning
/// every key `>= prefix` matches and there is no finite upper bound).
#[must_use]
pub fn prefix_upper_bound(prefix: &[u8]) -> Option<Vec<u8>> {
    if prefix.is_empty() {
        return None;
    }
    for idx in (0..prefix.len()).rev() {
        if prefix[idx] < u8::MAX {
            let mut out = prefix[..=idx].to_vec();
            out[idx] += 1;
            return Some(out);
        }
    }
    None
}

/// Deterministic, path-traversal-safe object-store key layout for an LSM KV store
/// (`<base_prefix>/manifest.bin`, `<base_prefix>/wal/...`, `<base_prefix>/sst/...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LsmKeySpace {
    base_prefix: String,
}

impl LsmKeySpace {
    /// Constructs a validated [`LsmKeySpace`] rooted at `base_prefix`.
    ///
    /// Leading and trailing `/` characters are trimmed. An empty `base_prefix` places
    /// `manifest.bin`, `wal/`, and `sst/` directly at the bucket root.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::InvalidConfig`] if `base_prefix` contains invalid bytes,
    /// `..` traversal segments, or exceeds key length bounds when combined with object names.
    pub fn new(base_prefix: impl AsRef<str>) -> Result<Self, LsmCoreError> {
        let trimmed = base_prefix.as_ref().trim_matches('/');
        if !trimmed.is_empty() {
            validate_object_key(trimmed)?;
            if trimmed.len() + 64 > MAX_OBJECT_KEY_BYTES {
                return Err(LsmCoreError::InvalidConfig(format!(
                    "LSM base_prefix length {} leaves insufficient room for object names",
                    trimmed.len()
                )));
            }
        }
        Ok(Self {
            base_prefix: trimmed.to_owned(),
        })
    }

    /// Returns the normalized base prefix (empty string for bucket root).
    #[inline]
    #[must_use]
    pub fn base_prefix(&self) -> &str {
        &self.base_prefix
    }

    /// Key for this store's conditional-PUT fenced KV manifest (`.../manifest.bin`).
    #[must_use]
    pub fn manifest_key(&self) -> String {
        if self.base_prefix.is_empty() {
            String::from("manifest.bin")
        } else {
            format!("{}/manifest.bin", self.base_prefix)
        }
    }

    /// Key for one immutable group-committed KV WAL batch object.
    #[must_use]
    pub fn wal_batch_key(&self, batch_seq: u64, fence_epoch: u64) -> String {
        if self.base_prefix.is_empty() {
            format!("wal/{batch_seq:016}-e{fence_epoch:016}.kwal")
        } else {
            format!(
                "{}/wal/{batch_seq:016}-e{fence_epoch:016}.kwal",
                self.base_prefix
            )
        }
    }

    /// Key for one immutable KV SSTable object at `(sst_id, fence_epoch, level)`.
    ///
    /// Embedding `fence_epoch` guarantees an orphaned SSTable uploaded by a fenced zombie writer
    /// can never collide with a newer owner's `If-None-Match: *` upload.
    #[must_use]
    pub fn sst_key(&self, sst_id: u64, fence_epoch: u64, level: u8) -> String {
        if self.base_prefix.is_empty() {
            format!("sst/{sst_id:016}-e{fence_epoch:016}-l{level}.ksst")
        } else {
            format!(
                "{}/sst/{sst_id:016}-e{fence_epoch:016}-l{level}.ksst",
                self.base_prefix
            )
        }
    }

    /// Key for a durable projection offset checkpoint (`.../offsets/<hex>.off`).
    ///
    /// Lowercase hex encoding is bijective (collision-free) and strictly path-traversal-safe
    /// for arbitrary UTF-8 projection names.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::InvalidConfig`] if `projection_name` is empty or the resulting
    /// object key exceeds [`MAX_OBJECT_KEY_BYTES`].
    pub fn offset_key(&self, projection_name: &str) -> Result<String, LsmCoreError> {
        if projection_name.is_empty() || projection_name.len() > 256 {
            return Err(LsmCoreError::InvalidConfig(format!(
                "invalid projection_name length {}",
                projection_name.len()
            )));
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut stem = String::with_capacity(projection_name.len() * 2);
        for &b in projection_name.as_bytes() {
            stem.push(HEX[(b >> 4) as usize] as char);
            stem.push(HEX[(b & 0x0F) as usize] as char);
        }
        let key = if self.base_prefix.is_empty() {
            format!("offsets/{stem}.off")
        } else {
            format!("{}/offsets/{stem}.off", self.base_prefix)
        };
        validate_object_key(&key)?;
        Ok(key)
    }
}

/// Metadata descriptor for one uncompacted KV WAL batch recorded inside [`KvManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvWalMeta {
    /// Monotonic WAL batch sequence number.
    pub batch_seq: u64,
    /// Monotonic fencing epoch under which this WAL batch was uploaded (used in AAD).
    pub fence_epoch: u64,
    /// Object key in the remote bucket.
    pub object_key: String,
    /// Byte length of the encoded object.
    pub byte_len: u64,
    /// Lowest `lsn` contained in this batch.
    pub min_lsn: u64,
    /// Highest `lsn` contained in this batch.
    pub max_lsn: u64,
    /// Number of KV records in this batch.
    pub record_count: u32,
}

/// Metadata descriptor for one immutable KV SSTable recorded inside [`KvManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSstMeta {
    /// Monotonic SSTable identifier.
    pub sst_id: u64,
    /// LSM compaction level (`0` = overlapping flushed MemTables; `1..` = non-overlapping sorted runs).
    pub level: u8,
    /// Monotonic fencing epoch under which this SSTable was uploaded (used in block AAD).
    pub fence_epoch: u64,
    /// Object key in the remote bucket.
    pub object_key: String,
    /// Total byte length of the SSTable object in the bucket.
    pub byte_len: u64,
    /// Total number of versioned records inside this SSTable.
    pub entry_count: u64,
    /// Smallest binary user key in this SSTable (inclusive).
    pub min_key: Vec<u8>,
    /// Largest binary user key in this SSTable (inclusive).
    pub max_key: Vec<u8>,
    /// Lowest `lsn` inside this SSTable.
    pub min_lsn: u64,
    /// Highest `lsn` inside this SSTable.
    pub max_lsn: u64,
}

impl KvSstMeta {
    /// Returns `true` if `key` lies within `[min_key, max_key]`.
    #[inline]
    #[must_use]
    pub fn may_contain_key_range(&self, key: &[u8]) -> bool {
        key >= self.min_key.as_slice() && key <= self.max_key.as_slice()
    }

    /// Returns `true` if `[min_key, max_key]` overlaps `[start, end)`.
    #[inline]
    #[must_use]
    pub fn overlaps_range(&self, start: Option<&[u8]>, end: Option<&[u8]>) -> bool {
        if let Some(lo) = start
            && self.max_key.as_slice() < lo
        {
            return false;
        }
        if let Some(hi) = end
            && self.min_key.as_slice() >= hi
        {
            return false;
        }
        true
    }

    /// Returns `true` if `[min_key, max_key]` overlaps `[other_min, other_max]` (inclusive).
    #[inline]
    #[must_use]
    pub fn overlaps_inclusive(&self, other_min: &[u8], other_max: &[u8]) -> bool {
        self.min_key.as_slice() <= other_max && self.max_key.as_slice() >= other_min
    }
}

/// Authoritative epoch-fenced leveled LSM manifest (`manifest.bin`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvManifest {
    /// Monotonic fencing epoch (`u64`) guarding conditional-PUT CAS updates.
    pub fence_epoch: u64,
    /// Monotonic manifest revision incremented on every conditional-PUT CAS.
    pub manifest_seq: u64,
    /// Next logical sequence number (`>= 1`) allocated on write.
    pub next_lsn: u64,
    /// Next WAL batch sequence number allocated on WAL upload.
    pub next_wal_seq: u64,
    /// Next SSTable identifier allocated on MemTable flush or compaction.
    pub next_sst_id: u64,
    /// Active uncompacted KV WAL batches in ascending `batch_seq` order.
    pub wal_batches: Vec<KvWalMeta>,
    /// Multi-level SSTable descriptors (`levels[0]` = L0, `levels[1]` = L1, ...).
    pub levels: Vec<Vec<KvSstMeta>>,
}

impl KvManifest {
    /// Creates an empty [`KvManifest`] owned by `fence_epoch`.
    #[must_use]
    pub fn empty(fence_epoch: u64) -> Self {
        Self {
            fence_epoch,
            manifest_seq: 1,
            next_lsn: 1,
            next_wal_seq: 1,
            next_sst_id: 1,
            wal_batches: Vec::new(),
            levels: vec![Vec::new(); MAX_KV_LSM_LEVELS],
        }
    }

    /// Ensures `levels` has length [`MAX_KV_LSM_LEVELS`].
    pub fn normalize_levels(&mut self) {
        if self.levels.len() < MAX_KV_LSM_LEVELS {
            self.levels.resize_with(MAX_KV_LSM_LEVELS, Vec::new);
        } else if self.levels.len() > MAX_KV_LSM_LEVELS {
            self.levels.truncate(MAX_KV_LSM_LEVELS);
        }
    }

    /// Returns the total number of SSTables across all levels.
    #[must_use]
    pub fn total_sst_count(&self) -> usize {
        self.levels.iter().map(Vec::len).sum()
    }

    /// Returns `true` if any level strictly deeper than `level` currently holds SSTables.
    #[must_use]
    pub fn has_ssts_below(&self, level: usize) -> bool {
        self.levels
            .iter()
            .skip(level.saturating_add(1))
            .any(|lvl| !lvl.is_empty())
    }

    /// Returns the total encoded byte size of all SSTables in `level`.
    #[must_use]
    pub fn level_bytes(&self, level: usize) -> u64 {
        self.levels
            .get(level)
            .map_or(0, |lvl| lvl.iter().map(|s| s.byte_len).sum())
    }

    /// Encodes this manifest into CRC32C-verified `GAKM` v1 binary bytes.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::InvalidConfig`] if counts or keys exceed hard caps.
    pub fn encode(&self) -> Result<Vec<u8>, LsmCoreError> {
        if self.wal_batches.len() > MAX_KV_MANIFEST_WAL_BATCHES {
            return Err(LsmCoreError::InvalidConfig(format!(
                "KV manifest WAL count {} exceeds max {}",
                self.wal_batches.len(),
                MAX_KV_MANIFEST_WAL_BATCHES
            )));
        }
        if self.levels.len() > MAX_KV_LSM_LEVELS {
            return Err(LsmCoreError::InvalidConfig(format!(
                "KV manifest level count {} exceeds max {}",
                self.levels.len(),
                MAX_KV_LSM_LEVELS
            )));
        }
        let total_ssts = self.total_sst_count();
        if total_ssts > MAX_KV_MANIFEST_SSTABLES {
            return Err(LsmCoreError::InvalidConfig(format!(
                "KV manifest SSTable count {total_ssts} exceeds max {MAX_KV_MANIFEST_SSTABLES}"
            )));
        }

        let mut out = Vec::with_capacity(128 + self.wal_batches.len() * 80 + total_ssts * 128);
        out.extend_from_slice(&KV_MANIFEST_MAGIC);
        out.extend_from_slice(&KV_MANIFEST_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let crc_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        let body_start = out.len();

        out.extend_from_slice(&self.fence_epoch.to_le_bytes());
        out.extend_from_slice(&self.manifest_seq.to_le_bytes());
        out.extend_from_slice(&self.next_lsn.to_le_bytes());
        out.extend_from_slice(&self.next_wal_seq.to_le_bytes());
        out.extend_from_slice(&self.next_sst_id.to_le_bytes());

        out.extend_from_slice(&(self.wal_batches.len() as u32).to_le_bytes());
        for wm in &self.wal_batches {
            validate_object_key(&wm.object_key)?;
            out.extend_from_slice(&wm.batch_seq.to_le_bytes());
            out.extend_from_slice(&wm.fence_epoch.to_le_bytes());
            put_str_u16(&mut out, &wm.object_key)?;
            out.extend_from_slice(&wm.byte_len.to_le_bytes());
            out.extend_from_slice(&wm.min_lsn.to_le_bytes());
            out.extend_from_slice(&wm.max_lsn.to_le_bytes());
            out.extend_from_slice(&wm.record_count.to_le_bytes());
        }

        out.push(self.levels.len() as u8);
        for lvl in &self.levels {
            out.extend_from_slice(&(lvl.len() as u32).to_le_bytes());
            for sm in lvl {
                validate_object_key(&sm.object_key)?;
                validate_kv_key(&sm.min_key)?;
                validate_kv_key(&sm.max_key)?;
                out.extend_from_slice(&sm.sst_id.to_le_bytes());
                out.push(sm.level);
                out.extend_from_slice(&sm.fence_epoch.to_le_bytes());
                put_str_u16(&mut out, &sm.object_key)?;
                out.extend_from_slice(&sm.byte_len.to_le_bytes());
                out.extend_from_slice(&sm.entry_count.to_le_bytes());
                put_bytes_u32(&mut out, &sm.min_key);
                put_bytes_u32(&mut out, &sm.max_key);
                out.extend_from_slice(&sm.min_lsn.to_le_bytes());
                out.extend_from_slice(&sm.max_lsn.to_le_bytes());
            }
        }

        let crc = crc32c(&out[body_start..]);
        out[crc_pos..crc_pos + 4].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Decodes and CRC32C-verifies a `GAKM` v1 binary manifest with strict bounds checks.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::CorruptData`] or [`LsmCoreError::InvalidConfig`] on malformed input.
    pub fn decode(bytes: &[u8]) -> Result<Self, LsmCoreError> {
        if bytes.len() < 12 {
            return Err(LsmCoreError::CorruptData(String::from(
                "KV manifest truncated header",
            )));
        }
        if bytes[0..4] != KV_MANIFEST_MAGIC {
            return Err(LsmCoreError::CorruptData(String::from(
                "KV manifest bad magic",
            )));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != KV_MANIFEST_VERSION {
            return Err(LsmCoreError::CorruptData(format!(
                "KV manifest unsupported version {version}"
            )));
        }
        let expected_crc = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let body = &bytes[12..];
        if crc32c(body) != expected_crc {
            return Err(LsmCoreError::CorruptData(String::from(
                "KV manifest CRC32C mismatch",
            )));
        }

        let mut cur = Cursor::new(body);
        let fence_epoch = cur.read_u64()?;
        let manifest_seq = cur.read_u64()?;
        let next_lsn = cur.read_u64()?.max(1);
        let next_wal_seq = cur.read_u64()?.max(1);
        let next_sst_id = cur.read_u64()?.max(1);

        let wal_count = cur.read_u32()? as usize;
        if wal_count > MAX_KV_MANIFEST_WAL_BATCHES {
            return Err(LsmCoreError::CorruptData(format!(
                "KV manifest WAL count {wal_count} exceeds max {MAX_KV_MANIFEST_WAL_BATCHES}"
            )));
        }
        let mut wal_batches = Vec::with_capacity(wal_count.min(256));
        for _ in 0..wal_count {
            let batch_seq = cur.read_u64()?;
            let wm_epoch = cur.read_u64()?;
            let object_key = cur.read_str_u16()?;
            validate_object_key(&object_key)?;
            let byte_len = cur.read_u64()?;
            let min_lsn = cur.read_u64()?;
            let max_lsn = cur.read_u64()?;
            let record_count = cur.read_u32()?;
            wal_batches.push(KvWalMeta {
                batch_seq,
                fence_epoch: wm_epoch,
                object_key,
                byte_len,
                min_lsn,
                max_lsn,
                record_count,
            });
        }

        let level_count = cur.read_u8()? as usize;
        if level_count > MAX_KV_LSM_LEVELS {
            return Err(LsmCoreError::CorruptData(format!(
                "KV manifest level count {level_count} exceeds max {MAX_KV_LSM_LEVELS}"
            )));
        }
        let mut levels = Vec::with_capacity(MAX_KV_LSM_LEVELS);
        let mut total_ssts = 0usize;
        for _ in 0..level_count {
            let count = cur.read_u32()? as usize;
            total_ssts = total_ssts.saturating_add(count);
            if total_ssts > MAX_KV_MANIFEST_SSTABLES {
                return Err(LsmCoreError::CorruptData(format!(
                    "KV manifest SSTable count exceeds max {MAX_KV_MANIFEST_SSTABLES}"
                )));
            }
            let mut lvl = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                let sst_id = cur.read_u64()?;
                let level = cur.read_u8()?;
                if usize::from(level) >= MAX_KV_LSM_LEVELS {
                    return Err(LsmCoreError::CorruptData(format!(
                        "KV manifest SSTable level {level} out of range"
                    )));
                }
                let sm_epoch = cur.read_u64()?;
                let object_key = cur.read_str_u16()?;
                validate_object_key(&object_key)?;
                let byte_len = cur.read_u64()?;
                let entry_count = cur.read_u64()?;
                let min_key = cur.read_bytes_u32(MAX_KV_KEY_BYTES)?;
                let max_key = cur.read_bytes_u32(MAX_KV_KEY_BYTES)?;
                if min_key > max_key {
                    return Err(LsmCoreError::CorruptData(String::from(
                        "KV SSTable metadata min_key > max_key",
                    )));
                }
                let min_lsn = cur.read_u64()?;
                let max_lsn = cur.read_u64()?;
                lvl.push(KvSstMeta {
                    sst_id,
                    level,
                    fence_epoch: sm_epoch,
                    object_key,
                    byte_len,
                    entry_count,
                    min_key,
                    max_key,
                    min_lsn,
                    max_lsn,
                });
            }
            levels.push(lvl);
        }

        if !cur.is_empty() {
            return Err(LsmCoreError::CorruptData(String::from(
                "trailing bytes in KV manifest",
            )));
        }

        let mut manifest = Self {
            fence_epoch,
            manifest_seq,
            next_lsn,
            next_wal_seq,
            next_sst_id,
            wal_batches,
            levels,
        };
        manifest.normalize_levels();
        Ok(manifest)
    }
}

/// Encodes one KV WAL batch into a CRC32C-checked, compressed, optionally KMS-encrypted blob.
///
/// # Errors
/// Returns [`LsmCoreError`] if record counts, keys/values, or envelope encoding fail.
pub fn encode_kv_wal_batch(
    records: &[KvRecord],
    pipeline: &EnvelopePipeline,
    object_key: &str,
    fence_epoch: u64,
) -> Result<Vec<u8>, LsmCoreError> {
    if records.len() > MAX_KV_RECORDS_PER_BLOCK {
        return Err(LsmCoreError::InvalidConfig(format!(
            "KV WAL batch record count {} exceeds max {}",
            records.len(),
            MAX_KV_RECORDS_PER_BLOCK
        )));
    }
    let mut raw = Vec::with_capacity(16 + records.len() * 32);
    raw.extend_from_slice(&KV_WAL_MAGIC);
    let crc_pos = raw.len();
    raw.extend_from_slice(&0u32.to_le_bytes());
    let body_start = raw.len();
    encode_record_slice(records, &mut raw)?;
    let crc = crc32c(&raw[body_start..]);
    raw[crc_pos..crc_pos + 4].copy_from_slice(&crc.to_le_bytes());
    pipeline.encode(&raw, object_key, fence_epoch)
}

/// Decodes and verifies a KV WAL batch blob.
///
/// # Errors
/// Returns [`LsmCoreError`] if decryption, decompression, magic, CRC32C, or record decoding fail.
pub fn decode_kv_wal_batch(
    framed: &[u8],
    pipeline: &EnvelopePipeline,
    object_key: &str,
    fence_epoch: u64,
) -> Result<Vec<KvRecord>, LsmCoreError> {
    let raw = pipeline.decode(framed, object_key, fence_epoch)?;
    if raw.len() < 8 {
        return Err(LsmCoreError::CorruptData(String::from(
            "KV WAL batch truncated header",
        )));
    }
    if raw[0..4] != KV_WAL_MAGIC {
        return Err(LsmCoreError::CorruptData(String::from(
            "KV WAL batch bad magic",
        )));
    }
    let expected_crc = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let body = &raw[8..];
    if crc32c(body) != expected_crc {
        return Err(LsmCoreError::CorruptData(String::from(
            "KV WAL batch CRC32C mismatch",
        )));
    }
    decode_record_slice(body)
}

/// Byte handle and key bounds for one compressed/encrypted data block in a KV SSTable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSstBlockHandle {
    /// Byte offset from the start of the SSTable object.
    pub offset: u64,
    /// Encoded byte length of this block.
    pub len: u32,
    /// Smallest user key stored in this block (inclusive).
    pub min_key: Vec<u8>,
    /// Largest user key stored in this block (inclusive).
    pub max_key: Vec<u8>,
}

impl KvSstBlockHandle {
    /// Returns `true` if `key` lies within `[min_key, max_key]`.
    #[inline]
    #[must_use]
    pub fn may_contain_key(&self, key: &[u8]) -> bool {
        key >= self.min_key.as_slice() && key <= self.max_key.as_slice()
    }

    /// Returns `true` if `[min_key, max_key]` overlaps `[start, end)`.
    #[inline]
    #[must_use]
    pub fn overlaps_range(&self, start: Option<&[u8]>, end: Option<&[u8]>) -> bool {
        if let Some(lo) = start
            && self.max_key.as_slice() < lo
        {
            return false;
        }
        if let Some(hi) = end
            && self.min_key.as_slice() >= hi
        {
            return false;
        }
        true
    }
}

/// Block directory stored before the [`KvSstFooter`] inside every KV SSTable (`GAKI`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSstIndex {
    /// Ordered data block handles.
    pub blocks: Vec<KvSstBlockHandle>,
}

impl KvSstIndex {
    /// Encodes the block index with CRC32C checksum.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::InvalidConfig`] if block count or keys exceed bounds.
    pub fn encode(&self) -> Result<Vec<u8>, LsmCoreError> {
        if self.blocks.len() > MAX_KV_SST_BLOCKS {
            return Err(LsmCoreError::InvalidConfig(format!(
                "KV SSTable block count {} exceeds max {}",
                self.blocks.len(),
                MAX_KV_SST_BLOCKS
            )));
        }
        let mut out = Vec::with_capacity(12 + self.blocks.len() * 40);
        out.extend_from_slice(&KV_SST_INDEX_MAGIC);
        let crc_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        let body_start = out.len();
        out.extend_from_slice(&(self.blocks.len() as u32).to_le_bytes());
        for b in &self.blocks {
            validate_kv_key(&b.min_key)?;
            validate_kv_key(&b.max_key)?;
            out.extend_from_slice(&b.offset.to_le_bytes());
            out.extend_from_slice(&b.len.to_le_bytes());
            put_bytes_u32(&mut out, &b.min_key);
            put_bytes_u32(&mut out, &b.max_key);
        }
        let crc = crc32c(&out[body_start..]);
        out[crc_pos..crc_pos + 4].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Decodes and verifies a `GAKI` KV SSTable block index.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::CorruptData`] on bad magic, CRC mismatch, or malformed handles.
    pub fn decode(bytes: &[u8]) -> Result<Self, LsmCoreError> {
        if bytes.len() < 12 {
            return Err(LsmCoreError::CorruptData(String::from(
                "KV SSTable index truncated",
            )));
        }
        if bytes[0..4] != KV_SST_INDEX_MAGIC {
            return Err(LsmCoreError::CorruptData(String::from(
                "KV SSTable index bad magic",
            )));
        }
        let expected_crc = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let body = &bytes[8..];
        if crc32c(body) != expected_crc {
            return Err(LsmCoreError::CorruptData(String::from(
                "KV SSTable index CRC32C mismatch",
            )));
        }
        let mut cur = Cursor::new(body);
        let count = cur.read_u32()? as usize;
        if count > MAX_KV_SST_BLOCKS {
            return Err(LsmCoreError::CorruptData(format!(
                "KV SSTable block count {count} exceeds max {MAX_KV_SST_BLOCKS}"
            )));
        }
        let mut blocks = Vec::with_capacity(count.min(256));
        for _ in 0..count {
            let offset = cur.read_u64()?;
            let len = cur.read_u32()?;
            let min_key = cur.read_bytes_u32(MAX_KV_KEY_BYTES)?;
            let max_key = cur.read_bytes_u32(MAX_KV_KEY_BYTES)?;
            if min_key > max_key {
                return Err(LsmCoreError::CorruptData(String::from(
                    "KV SSTable block handle min_key > max_key",
                )));
            }
            blocks.push(KvSstBlockHandle {
                offset,
                len,
                min_key,
                max_key,
            });
        }
        if !cur.is_empty() {
            return Err(LsmCoreError::CorruptData(String::from(
                "trailing bytes in KV SSTable index",
            )));
        }
        Ok(Self { blocks })
    }
}

/// Fixed 48-byte EOF footer at the end of every KV SSTable object (`GAKF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSstFooter {
    /// Byte offset of the encoded [`BloomFilter`].
    pub bloom_offset: u64,
    /// Byte length of the encoded [`BloomFilter`].
    pub bloom_len: u32,
    /// Total number of data blocks.
    pub block_count: u32,
    /// Byte offset of the encoded [`KvSstIndex`].
    pub index_offset: u64,
    /// Byte length of the encoded [`KvSstIndex`].
    pub index_len: u32,
    /// Reserved flags (must be `0`).
    pub flags: u32,
    /// Total number of versioned records inside this SSTable.
    pub entry_count: u64,
}

impl KvSstFooter {
    /// Serializes this footer into exactly [`KV_SST_FOOTER_LEN`] (48) bytes with CRC32C.
    #[must_use]
    pub fn encode(&self) -> [u8; KV_SST_FOOTER_LEN] {
        let mut buf = [0u8; KV_SST_FOOTER_LEN];
        buf[0..8].copy_from_slice(&self.bloom_offset.to_le_bytes());
        buf[8..12].copy_from_slice(&self.bloom_len.to_le_bytes());
        buf[12..16].copy_from_slice(&self.block_count.to_le_bytes());
        buf[16..24].copy_from_slice(&self.index_offset.to_le_bytes());
        buf[24..28].copy_from_slice(&self.index_len.to_le_bytes());
        buf[28..32].copy_from_slice(&self.flags.to_le_bytes());
        buf[32..40].copy_from_slice(&self.entry_count.to_le_bytes());
        let crc = crc32c(&buf[0..40]);
        buf[40..44].copy_from_slice(&crc.to_le_bytes());
        buf[44..48].copy_from_slice(&KV_SST_FOOTER_MAGIC);
        buf
    }

    /// Decodes and CRC32C-verifies a 48-byte [`KvSstFooter`].
    ///
    /// # Errors
    /// Returns [`LsmCoreError::CorruptData`] if length, magic, CRC, block count, or flags fail.
    pub fn decode(bytes: &[u8]) -> Result<Self, LsmCoreError> {
        if bytes.len() != KV_SST_FOOTER_LEN {
            return Err(LsmCoreError::CorruptData(format!(
                "KV SSTable footer must be {KV_SST_FOOTER_LEN} bytes, got {}",
                bytes.len()
            )));
        }
        if bytes[44..48] != KV_SST_FOOTER_MAGIC {
            return Err(LsmCoreError::CorruptData(String::from(
                "KV SSTable footer bad magic",
            )));
        }
        let expected_crc = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
        if crc32c(&bytes[0..40]) != expected_crc {
            return Err(LsmCoreError::CorruptData(String::from(
                "KV SSTable footer CRC32C mismatch",
            )));
        }
        let bloom_offset = u64::from_le_bytes(bytes[0..8].try_into().expect("8"));
        let bloom_len = u32::from_le_bytes(bytes[8..12].try_into().expect("4"));
        let block_count = u32::from_le_bytes(bytes[12..16].try_into().expect("4"));
        let index_offset = u64::from_le_bytes(bytes[16..24].try_into().expect("8"));
        let index_len = u32::from_le_bytes(bytes[24..28].try_into().expect("4"));
        let flags = u32::from_le_bytes(bytes[28..32].try_into().expect("4"));
        let entry_count = u64::from_le_bytes(bytes[32..40].try_into().expect("8"));
        if block_count as usize > MAX_KV_SST_BLOCKS {
            return Err(LsmCoreError::CorruptData(format!(
                "KV SSTable footer block_count {block_count} exceeds max {MAX_KV_SST_BLOCKS}"
            )));
        }
        if flags != 0 {
            return Err(LsmCoreError::CorruptData(format!(
                "KV SSTable footer unsupported flags {flags}"
            )));
        }
        Ok(Self {
            bloom_offset,
            bloom_len,
            block_count,
            index_offset,
            index_len,
            flags,
            entry_count,
        })
    }
}

/// Output of [`build_kv_sstable`] ready to upload via conditional `If-None-Match: *`.
#[derive(Clone, Debug)]
pub struct BuiltKvSstable {
    /// Complete immutable SSTable object bytes.
    pub bytes: Vec<u8>,
    /// Embedded Bloom filter for immediate in-memory caching.
    pub bloom: BloomFilter,
    /// Embedded block index for immediate in-memory caching.
    pub index: KvSstIndex,
    /// Fixed 48-byte EOF footer.
    pub footer: KvSstFooter,
    /// Smallest binary user key stored in this SSTable.
    pub min_key: Vec<u8>,
    /// Largest binary user key stored in this SSTable.
    pub max_key: Vec<u8>,
    /// Lowest `lsn` stored in this SSTable.
    pub min_lsn: u64,
    /// Highest `lsn` stored in this SSTable.
    pub max_lsn: u64,
}

/// Builds a sorted, multi-block, Bloom-filtered, compressed & optionally encrypted KV SSTable.
///
/// Sorts `records` by `(key ASC, lsn DESC)` and deduplicates identical `(key, lsn)` pairs.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `records` is empty or exceeds caps, or
/// compression/encryption errors from [`EnvelopePipeline`].
pub fn build_kv_sstable(
    mut records: Vec<KvRecord>,
    target_block_bytes: usize,
    bloom_bits_per_key: usize,
    pipeline: &EnvelopePipeline,
    object_key: &str,
    fence_epoch: u64,
) -> Result<BuiltKvSstable, LsmCoreError> {
    if records.is_empty() {
        return Err(LsmCoreError::InvalidConfig(String::from(
            "cannot build empty KV SSTable",
        )));
    }
    records.sort_by(|a, b| a.key.cmp(&b.key).then_with(|| b.lsn.cmp(&a.lsn)));
    records.dedup_by(|a, b| a.key == b.key && a.lsn == b.lsn);

    let block_target = target_block_bytes.max(128);
    let min_key = records.first().expect("non-empty").key.clone();
    let max_key = records.last().expect("non-empty").key.clone();
    let mut min_lsn = u64::MAX;
    let mut max_lsn = 0u64;

    let mut distinct_keys = 0usize;
    let mut prev_key: Option<&[u8]> = None;
    for r in &records {
        validate_kv_key(&r.key)?;
        if let KvValue::Put(ref v) = r.value
            && v.len() > MAX_KV_VALUE_BYTES
        {
            return Err(LsmCoreError::InvalidConfig(format!(
                "KV value length {} exceeds max {}",
                v.len(),
                MAX_KV_VALUE_BYTES
            )));
        }
        if r.lsn < min_lsn {
            min_lsn = r.lsn;
        }
        if r.lsn > max_lsn {
            max_lsn = r.lsn;
        }
        if prev_key != Some(r.key.as_slice()) {
            distinct_keys += 1;
            prev_key = Some(r.key.as_slice());
        }
    }

    let mut bloom = BloomFilter::with_capacity(distinct_keys.max(1), bloom_bits_per_key);
    let mut prev_inserted: Option<&[u8]> = None;
    for r in &records {
        if prev_inserted != Some(r.key.as_slice()) {
            bloom.insert(&r.key);
            prev_inserted = Some(r.key.as_slice());
        }
    }

    let mut sst_bytes = Vec::new();
    let mut blocks = Vec::new();
    let mut cur_slice_start = 0usize;
    let mut cur_raw_est = 0usize;

    let flush_block = |slice: &[KvRecord],
                       block_idx: usize,
                       out: &mut Vec<u8>,
                       handles: &mut Vec<KvSstBlockHandle>|
     -> Result<(), LsmCoreError> {
        let mut raw = Vec::with_capacity(slice.len() * 32 + 12);
        raw.extend_from_slice(&KV_SST_BLOCK_MAGIC);
        let crc_pos = raw.len();
        raw.extend_from_slice(&0u32.to_le_bytes());
        let body_start = raw.len();
        encode_record_slice(slice, &mut raw)?;
        let crc = crc32c(&raw[body_start..]);
        raw[crc_pos..crc_pos + 4].copy_from_slice(&crc.to_le_bytes());

        let aad = format!("{object_key}#blk={block_idx}");
        let encoded = pipeline.encode(&raw, &aad, fence_epoch)?;
        let offset = out.len() as u64;
        let len = u32::try_from(encoded.len()).map_err(|_| {
            LsmCoreError::InvalidConfig(String::from("KV SSTable block exceeds u32::MAX"))
        })?;
        out.extend_from_slice(&encoded);
        handles.push(KvSstBlockHandle {
            offset,
            len,
            min_key: slice.first().expect("non-empty block").key.clone(),
            max_key: slice.last().expect("non-empty block").key.clone(),
        });
        Ok(())
    };

    for idx in 0..records.len() {
        let est = records[idx].approx_bytes();
        let same_key_as_prev = idx > cur_slice_start && records[idx].key == records[idx - 1].key;
        if idx > cur_slice_start
            && !same_key_as_prev
            && (cur_raw_est >= block_target || idx - cur_slice_start >= MAX_KV_RECORDS_PER_BLOCK)
        {
            flush_block(
                &records[cur_slice_start..idx],
                blocks.len(),
                &mut sst_bytes,
                &mut blocks,
            )?;
            cur_slice_start = idx;
            cur_raw_est = 0;
        }
        cur_raw_est = cur_raw_est.saturating_add(est);
    }
    if cur_slice_start < records.len() {
        flush_block(
            &records[cur_slice_start..],
            blocks.len(),
            &mut sst_bytes,
            &mut blocks,
        )?;
    }

    let bloom_offset = sst_bytes.len() as u64;
    let mut bloom_bytes = Vec::new();
    bloom.encode(&mut bloom_bytes);
    let bloom_len = u32::try_from(bloom_bytes.len()).map_err(|_| {
        LsmCoreError::InvalidConfig(String::from("Bloom filter exceeds u32::MAX"))
    })?;
    sst_bytes.extend_from_slice(&bloom_bytes);

    let index = KvSstIndex { blocks };
    let index_offset = sst_bytes.len() as u64;
    let index_bytes = index.encode()?;
    let index_len = u32::try_from(index_bytes.len()).map_err(|_| {
        LsmCoreError::InvalidConfig(String::from("KV SSTable index exceeds u32::MAX"))
    })?;
    sst_bytes.extend_from_slice(&index_bytes);

    let footer = KvSstFooter {
        bloom_offset,
        bloom_len,
        block_count: index.blocks.len() as u32,
        index_offset,
        index_len,
        flags: 0,
        entry_count: records.len() as u64,
    };
    sst_bytes.extend_from_slice(&footer.encode());

    Ok(BuiltKvSstable {
        bytes: sst_bytes,
        bloom,
        index,
        footer,
        min_key,
        max_key,
        min_lsn,
        max_lsn,
    })
}

/// Decodes and authenticates a single compressed/encrypted KV SSTable data block.
///
/// # Errors
/// Returns [`LsmCoreError`] if decryption, decompression, magic, CRC32C, or record decoding fail.
pub fn decode_kv_sstable_block(
    framed_block: &[u8],
    block_idx: usize,
    pipeline: &EnvelopePipeline,
    object_key: &str,
    fence_epoch: u64,
) -> Result<Vec<KvRecord>, LsmCoreError> {
    let aad = format!("{object_key}#blk={block_idx}");
    let raw = pipeline.decode(framed_block, &aad, fence_epoch)?;
    if raw.len() < 8 {
        return Err(LsmCoreError::CorruptData(String::from(
            "KV SSTable block truncated header",
        )));
    }
    if raw[0..4] != KV_SST_BLOCK_MAGIC {
        return Err(LsmCoreError::CorruptData(String::from(
            "KV SSTable block bad magic",
        )));
    }
    let expected_crc = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let body = &raw[8..];
    if crc32c(body) != expected_crc {
        return Err(LsmCoreError::CorruptData(String::from(
            "KV SSTable block CRC32C mismatch",
        )));
    }
    decode_record_slice(body)
}

fn encode_record_slice(records: &[KvRecord], out: &mut Vec<u8>) -> Result<(), LsmCoreError> {
    if records.len() > MAX_KV_RECORDS_PER_BLOCK {
        return Err(LsmCoreError::InvalidConfig(format!(
            "record slice length {} exceeds max {}",
            records.len(),
            MAX_KV_RECORDS_PER_BLOCK
        )));
    }
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for r in records {
        validate_kv_key(&r.key)?;
        out.extend_from_slice(&r.lsn.to_le_bytes());
        put_bytes_u32(out, &r.key);
        match &r.value {
            KvValue::Put(v) => {
                if v.len() > MAX_KV_VALUE_BYTES {
                    return Err(LsmCoreError::InvalidConfig(format!(
                        "KV value length {} exceeds max {}",
                        v.len(),
                        MAX_KV_VALUE_BYTES
                    )));
                }
                out.push(KV_KIND_PUT);
                put_bytes_u32(out, v);
            }
            KvValue::Delete => {
                out.push(KV_KIND_DELETE);
            }
        }
    }
    Ok(())
}

fn decode_record_slice(body: &[u8]) -> Result<Vec<KvRecord>, LsmCoreError> {
    let mut cur = Cursor::new(body);
    let count = cur.read_u32()? as usize;
    if count > MAX_KV_RECORDS_PER_BLOCK {
        return Err(LsmCoreError::CorruptData(format!(
            "KV record count {count} exceeds max {MAX_KV_RECORDS_PER_BLOCK}"
        )));
    }
    let mut out = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let lsn = cur.read_u64()?;
        let key = cur.read_bytes_u32(MAX_KV_KEY_BYTES)?;
        let kind = cur.read_u8()?;
        let value = match kind {
            KV_KIND_PUT => KvValue::Put(cur.read_bytes_u32(MAX_KV_VALUE_BYTES)?),
            KV_KIND_DELETE => KvValue::Delete,
            other => {
                return Err(LsmCoreError::CorruptData(format!(
                    "unknown KV record kind {other}"
                )));
            }
        };
        out.push(KvRecord { key, lsn, value });
    }
    if !cur.is_empty() {
        return Err(LsmCoreError::CorruptData(String::from(
            "trailing bytes in KV record block",
        )));
    }
    Ok(out)
}

fn put_str_u16(out: &mut Vec<u8>, s: &str) -> Result<(), LsmCoreError> {
    if s.len() > MAX_OBJECT_KEY_BYTES {
        return Err(LsmCoreError::InvalidConfig(format!(
            "object key length {} exceeds max {}",
            s.len(),
            MAX_OBJECT_KEY_BYTES
        )));
    }
    let len = u16::try_from(s.len())
        .map_err(|_| LsmCoreError::InvalidConfig(String::from("string exceeds u16::MAX")))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn put_bytes_u32(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], LsmCoreError> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| LsmCoreError::CorruptData(String::from("unexpected EOF")))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, LsmCoreError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, LsmCoreError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, LsmCoreError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes(b.try_into().expect("8")))
    }

    fn read_str_u16(&mut self) -> Result<String, LsmCoreError> {
        let lb = self.read_exact(2)?;
        let len = u16::from_le_bytes([lb[0], lb[1]]) as usize;
        if len > MAX_OBJECT_KEY_BYTES {
            return Err(LsmCoreError::CorruptData(format!(
                "string length {len} exceeds max {MAX_OBJECT_KEY_BYTES}"
            )));
        }
        let s = core::str::from_utf8(self.read_exact(len)?)
            .map_err(|_| LsmCoreError::CorruptData(String::from("invalid UTF-8 string")))?;
        Ok(s.to_owned())
    }

    fn read_bytes_u32(&mut self, max_len: usize) -> Result<Vec<u8>, LsmCoreError> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(LsmCoreError::CorruptData(format!(
                "byte field length {len} exceeds max {max_len}"
            )));
        }
        Ok(self.read_exact(len)?.to_vec())
    }
}
