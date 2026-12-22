//! Pure sans-IO leveled compaction planner, record merge/dedup with bottommost-only
//! tombstone reclamation (`LSM-2`), SSTable chunk splitting, block binary search, and
//! MemTable range extraction.

use alloc::{
    collections::{BTreeMap, VecDeque},
    vec,
    vec::Vec,
};

use crate::sstable::{KvManifest, KvRecord, KvSstIndex, KvSstMeta, KvValue, MAX_KV_LSM_LEVELS};

/// Leveled compaction budget & threshold policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactionPolicy {
    /// Number of L0 SSTables triggering automatic L0 -> L1 compaction (`0` disables automatic L0).
    pub l0_compaction_threshold: usize,
    /// Byte budget for Level 1 before spilling overlapping slices into Level 2.
    pub level_base_bytes: u64,
    /// Exponential size multiplier between adjacent levels `L` and `L + 1` (minimum `2`).
    pub level_size_multiplier: u64,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            l0_compaction_threshold: 4,
            level_base_bytes: 32 * 1024 * 1024,
            level_size_multiplier: 10,
        }
    }
}

impl CompactionPolicy {
    /// Computes the byte budget for `level >= 1` (`u64::MAX` for L0).
    #[must_use]
    pub fn level_max_bytes(&self, level: usize) -> u64 {
        if level == 0 {
            return u64::MAX;
        }
        let mult = self.level_size_multiplier.max(2);
        let mut budget = self.level_base_bytes.max(512);
        for _ in 1..level {
            budget = budget.saturating_mul(mult);
        }
        budget
    }
}

/// Pure compaction plan produced by [`pick_compaction_plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionPlan {
    /// Source LSM level (`0` for L0 -> L1, `>= 1` for deeper levels).
    pub src_level: usize,
    /// Destination LSM level (`src_level + 1`).
    pub dst_level: usize,
    /// Source SSTables selected from `src_level`.
    pub src_ssts: Vec<KvSstMeta>,
    /// Overlapping SSTables selected from `dst_level`.
    pub dst_ssts: Vec<KvSstMeta>,
    /// Whether point delete tombstones may be reclaimed (`true` ONLY when no level strictly
    /// deeper than `dst_level` contains SSTables).
    pub drop_tombstones: bool,
}

/// Selects the next leveled compaction slice for `manifest` under `policy`.
///
/// When `allow_any_l0` is `true` (explicit manual compaction), any non-empty Level 0 triggers
/// an L0 -> L1 merge regardless of `l0_compaction_threshold`.
#[must_use]
pub fn pick_compaction_plan(
    manifest: &KvManifest,
    policy: &CompactionPolicy,
    allow_any_l0: bool,
) -> Option<CompactionPlan> {
    let l0 = manifest.levels.first()?;
    let l0_trigger = if allow_any_l0 {
        !l0.is_empty()
    } else {
        policy.l0_compaction_threshold > 0 && l0.len() >= policy.l0_compaction_threshold
    };

    if l0_trigger {
        let src_ssts = l0.clone();
        let min_k = src_ssts
            .iter()
            .map(|s| s.min_key.as_slice())
            .min()
            .expect("non-empty L0");
        let max_k = src_ssts
            .iter()
            .map(|s| s.max_key.as_slice())
            .max()
            .expect("non-empty L0");
        let dst_ssts: Vec<KvSstMeta> = manifest
            .levels
            .get(1)
            .map(|l1| {
                l1.iter()
                    .filter(|s| s.overlaps_inclusive(min_k, max_k))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        return Some(CompactionPlan {
            src_level: 0,
            dst_level: 1,
            src_ssts,
            dst_ssts,
            drop_tombstones: !manifest.has_ssts_below(1),
        });
    }

    for level in 1..(MAX_KV_LSM_LEVELS - 1) {
        let lvl = manifest.levels.get(level)?;
        if lvl.is_empty() {
            continue;
        }
        let budget = policy.level_max_bytes(level);
        if manifest.level_bytes(level) > budget {
            let picked = lvl
                .iter()
                .max_by_key(|s| s.byte_len)
                .cloned()
                .expect("non-empty level");
            let dst_level = level + 1;
            let dst_ssts: Vec<KvSstMeta> = manifest
                .levels
                .get(dst_level)
                .map(|next| {
                    next.iter()
                        .filter(|s| s.overlaps_inclusive(&picked.min_key, &picked.max_key))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            return Some(CompactionPlan {
                src_level: level,
                dst_level,
                src_ssts: vec![picked],
                dst_ssts,
                drop_tombstones: !manifest.has_ssts_below(dst_level),
            });
        }
    }

    None
}

/// Sorts `records` by `(key ASC, lsn DESC)`, keeps only the newest version per distinct key,
/// and optionally reclaims point tombstones when `drop_tombstones` is `true`.
///
/// Returns `(merged_records, tombstones_reclaimed)`.
#[must_use]
pub fn merge_compaction_records(
    mut records: Vec<KvRecord>,
    drop_tombstones: bool,
) -> (Vec<KvRecord>, u64) {
    records.sort_by(|a, b| a.key.cmp(&b.key).then_with(|| b.lsn.cmp(&a.lsn)));
    records.dedup_by(|a, b| a.key == b.key);

    let mut tombstones_reclaimed = 0u64;
    if drop_tombstones {
        let before = records.len();
        records.retain(|r| !matches!(r.value, KvValue::Delete));
        tombstones_reclaimed = (before - records.len()) as u64;
    }
    (records, tombstones_reclaimed)
}

/// Splits deduplicated, key-sorted `records` into bounded chunks sized near `target_sst_bytes`
/// so each emitted L1+ SSTable has strictly non-overlapping `[min_key, max_key]` bounds.
#[must_use]
pub fn split_records_into_sst_chunks(
    records: Vec<KvRecord>,
    target_sst_bytes: usize,
) -> Vec<Vec<KvRecord>> {
    if records.is_empty() {
        return Vec::new();
    }
    let limit = target_sst_bytes.max(512);
    let mut chunks: Vec<Vec<KvRecord>> = Vec::new();
    let mut current: Vec<KvRecord> = Vec::new();
    let mut cur_bytes = 0usize;

    for rec in records {
        let est = rec.approx_bytes();
        if !current.is_empty() && cur_bytes.saturating_add(est) > limit {
            chunks.push(core::mem::take(&mut current));
            cur_bytes = 0;
        }
        cur_bytes = cur_bytes.saturating_add(est);
        current.push(rec);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Binary-searches `index` for the unique block handle whose `[min_key, max_key]` may contain
/// `key`, returning `(block_idx, offset, len)`.
#[must_use]
pub fn find_block_for_key(index: &KvSstIndex, key: &[u8]) -> Option<(usize, u64, u32)> {
    let idx = index.blocks.partition_point(|b| b.max_key.as_slice() < key);
    let handle = index.blocks.get(idx)?;
    if handle.may_contain_key(key) {
        Some((idx, handle.offset, handle.len))
    } else {
        None
    }
}

/// Extracts all records from a sorted MemTable map within `[start, end)` in either ascending
/// or descending (`reverse = true`) key order.
#[must_use]
pub fn collect_memtable_range(
    map: &BTreeMap<Vec<u8>, (u64, KvValue)>,
    start: Option<&[u8]>,
    end: Option<&[u8]>,
    reverse: bool,
) -> VecDeque<KvRecord> {
    let mut out = VecDeque::new();
    let iter_match = |k: &[u8]| -> bool {
        if let Some(lo) = start
            && k < lo
        {
            return false;
        }
        if let Some(hi) = end
            && k >= hi
        {
            return false;
        }
        true
    };
    if reverse {
        for (k, (lsn, val)) in map.iter().rev() {
            if iter_match(k.as_slice()) {
                out.push_back(KvRecord {
                    key: k.clone(),
                    lsn: *lsn,
                    value: val.clone(),
                });
            }
        }
    } else {
        for (k, (lsn, val)) in map.iter() {
            if iter_match(k.as_slice()) {
                out.push_back(KvRecord {
                    key: k.clone(),
                    lsn: *lsn,
                    value: val.clone(),
                });
            }
        }
    }
    out
}
