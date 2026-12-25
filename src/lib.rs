//! Pure-Rust `#![no_std]` + `alloc`, runtime-agnostic, sans-IO disaggregated LSM
//! key-value storage core and opt-in runtime-agnostic LSM engine
//! (`#![forbid(unsafe_code)]`, zero async runtime lock-in).
//!
//! Provides the complete on-disk & object-store format layer for SlateDB / Flink-ForSt style
//! disaggregated LSM engines:
//! - [`bloom`]: Kirsch-Mitzenmacher double-hashing [`BloomFilter`] with CRC32C framing.
//! - [`pipeline`]: Pure-Rust LZ4 (plus optional `zstd`) compression and pluggable
//!   [`KmsProvider`] AES-256-GCM envelope encryption with injectable [`EntropySource`],
//!   `(aad_context, fence_epoch)` AAD authentication, and key zeroization.
//! - [`sstable`]: Multi-block sorted SSTables (`GAKS` / `GAKI` / `GAKF`), group-committed WAL
//!   batches (`GAKW`), epoch-fenced leveled manifests (`GAKM`), and path-safe [`LsmKeySpace`].
//! - [`compaction`]: Deterministic leveled compaction planning, bottommost-only tombstone
//!   reclamation, non-overlapping chunk splitting, and binary-search block routing.
//! - `engine` (opt-in feature `engine`): Complete `#![no_std]` disaggregated `LsmEngine`
//!   over any `s3_core::ObjectStore`, `LsmBlockCache`, and `LsmRuntime`.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

extern crate alloc;

pub mod bloom;
pub mod compaction;
#[cfg(feature = "engine")]
pub mod engine;
#[cfg(feature = "engine")]
pub mod engine_error;
pub mod error;
#[cfg(feature = "engine")]
pub mod journal;
pub mod journal_codec;
#[cfg(feature = "engine")]
mod oneshot;
pub mod pipeline;
pub mod sstable;

#[cfg(feature = "engine")]
pub use crate::{
    engine::{
        BoxCacheFuture, InMemoryBlockCache, LsmBlockCache, LsmDurabilityMode, LsmEngine,
        LsmRuntime, LsmStoreConfig, LsmStoreMetrics, NoopBlockCache,
    },
    engine_error::LsmError,
    journal::{
        JournalAppendItem, LsmJournal, LsmJournalConfig, LsmJournalError, LsmJournalMetrics,
    },
};
#[cfg(feature = "std")]
pub use crate::pipeline::OsEntropy;
pub use crate::{
    bloom::{BLOOM_MAGIC, BloomFilter, MAX_BLOOM_BYTES, MAX_BLOOM_HASHES},
    compaction::{
        CompactionPlan, CompactionPolicy, collect_memtable_range, find_block_for_key,
        merge_compaction_records, pick_compaction_plan, split_records_into_sst_chunks,
    },
    error::LsmCoreError,
    journal_codec::{
        EntityMetaRecord, JOURNAL_VALUE_VERSION, JournalEventRecord, JournalProjectionOffset,
        JournalSnapshotRecord, MAX_JOURNAL_ENTITY_ID_BYTES, MAX_JOURNAL_PROJECTION_NAME_BYTES,
        MAX_JOURNAL_TAG_BYTES, MAX_JOURNAL_TAGS_PER_EVENT, NS_JOURNAL_EVENT, NS_JOURNAL_META,
        NS_JOURNAL_OFFSET, NS_JOURNAL_SNAPSHOT, NS_JOURNAL_TAG, decode_escaped_segment,
        decode_event_key, decode_event_value, decode_meta_value, decode_offset_blob,
        decode_offset_value, decode_snapshot_value, decode_tag_key, decode_tag_value,
        encode_escaped_segment, encode_event_key, encode_event_prefix, encode_event_prefix_end,
        encode_event_value, encode_meta_key, encode_meta_value, encode_offset_blob,
        encode_offset_key, encode_offset_value, encode_snapshot_key, encode_snapshot_value,
        encode_tag_key, encode_tag_prefix, encode_tag_prefix_end, encode_tag_value,
    },
    pipeline::{
        CompressionCodec, ENVELOPE_MAGIC, ENVELOPE_VERSION, EntropySource, EnvelopePipeline,
        KmsProvider, MAX_ENVELOPE_RAW_BYTES, MAX_KEY_ID_BYTES, MAX_WRAPPED_DEK_BYTES,
        StaticKeyKms,
    },
    sstable::{
        BuiltKvSstable, DEFAULT_KV_SST_BLOCK_BYTES, KV_MANIFEST_MAGIC, KV_MANIFEST_VERSION,
        KV_SST_BLOCK_MAGIC, KV_SST_FOOTER_LEN, KV_SST_FOOTER_MAGIC, KV_SST_INDEX_MAGIC,
        KV_WAL_MAGIC, KvManifest, KvRecord, KvSstBlockHandle, KvSstFooter, KvSstIndex, KvSstMeta,
        KvValue, KvWalMeta, KvWriteBatch, KvWriteOp, LsmKeySpace, MAX_KV_KEY_BYTES,
        MAX_KV_LSM_LEVELS, MAX_KV_MANIFEST_SSTABLES, MAX_KV_MANIFEST_WAL_BATCHES,
        MAX_KV_RECORDS_PER_BLOCK, MAX_KV_SST_BLOCKS, MAX_KV_VALUE_BYTES, MAX_OBJECT_KEY_BYTES,
        build_kv_sstable, decode_kv_sstable_block, decode_kv_wal_batch, encode_kv_wal_batch,
        prefix_upper_bound, validate_kv_key, validate_object_key,
    },
};

const CRC32C_POLY: u32 = 0x82F6_3B78;

const fn make_crc32c_tables() -> [[u32; 256]; 16] {
    let mut tables = [[0u32; 256]; 16];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1usize;
    while t < 16 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = tables[t - 1][idx];
            tables[t][idx] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            idx += 1;
        }
        t += 1;
    }
    tables
}

static CRC32C_TABLES: [[u32; 256]; 16] = make_crc32c_tables();

/// Incrementally updates a Castagnoli CRC32C checksum using slicing-by-16 tables.
#[must_use]
pub fn crc32c_update(initial_crc: u32, data: &[u8]) -> u32 {
    let mut crc = !initial_crc;
    let (chunks, tail) = data.as_chunks::<16>();
    for c in chunks {
        let w0 = crc ^ u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let w1 = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        let w2 = u32::from_le_bytes([c[8], c[9], c[10], c[11]]);
        let w3 = u32::from_le_bytes([c[12], c[13], c[14], c[15]]);
        crc = CRC32C_TABLES[15][(w0 & 0xFF) as usize]
            ^ CRC32C_TABLES[14][((w0 >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[13][((w0 >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[12][((w0 >> 24) & 0xFF) as usize]
            ^ CRC32C_TABLES[11][(w1 & 0xFF) as usize]
            ^ CRC32C_TABLES[10][((w1 >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[9][((w1 >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[8][((w1 >> 24) & 0xFF) as usize]
            ^ CRC32C_TABLES[7][(w2 & 0xFF) as usize]
            ^ CRC32C_TABLES[6][((w2 >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[5][((w2 >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[4][((w2 >> 24) & 0xFF) as usize]
            ^ CRC32C_TABLES[3][(w3 & 0xFF) as usize]
            ^ CRC32C_TABLES[2][((w3 >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[1][((w3 >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[0][((w3 >> 24) & 0xFF) as usize];
    }
    for &b in tail {
        crc = CRC32C_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Pure-Rust slicing-by-16 Castagnoli CRC32C checksum used across manifests, WAL batches,
/// SSTables, Bloom filters, and envelope frames.
#[inline]
#[must_use]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

#[cfg(test)]
mod tests {
    use alloc::{format, sync::Arc, vec, vec::Vec};
    use core::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_usize(&mut self, max: usize) -> usize {
            if max == 0 {
                0
            } else {
                (self.next_u64() as usize) % max
            }
        }
    }

    #[derive(Debug)]
    struct TestEntropy(AtomicU64);

    impl TestEntropy {
        fn new(seed: u64) -> Arc<Self> {
            Arc::new(Self(AtomicU64::new(seed)))
        }
    }

    impl EntropySource for TestEntropy {
        fn fill_bytes(&self, dst: &mut [u8]) -> Result<(), LsmCoreError> {
            let mut x = self.0.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
            for slot in dst.iter_mut() {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *slot = (x >> 24) as u8;
            }
            Ok(())
        }
    }

    fn crc32c_bitwise_reference(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (CRC32C_POLY & mask);
            }
        }
        !crc
    }

    #[test]
    fn crc32c_slicing16_matches_rfc3720_and_bitwise_reference() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        let mut buf = Vec::with_capacity(260);
        for len in 0..=257usize {
            buf.clear();
            for i in 0..len {
                buf.push(((i * 31 + 17) & 0xFF) as u8);
            }
            let expected = crc32c_bitwise_reference(&buf);
            assert_eq!(crc32c(&buf), expected, "mismatch at len {len}");
            let split = len / 2;
            let inc = crc32c_update(crc32c(&buf[..split]), &buf[split..]);
            assert_eq!(inc, expected, "incremental mismatch at len {len}");
        }
    }

    #[test]
    fn bloom_filter_fixed_point_num_hashes_and_low_fpr() {
        // Verify fixed-point integer num_hashes matches exact round(bpk * ln(2)) for 4..=32.
        let expected_k: [u8; 29] = [
            3, 3, 4, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11, 12, 12, 13, 14, 15, 15, 16, 16, 16, 16, 16,
            16, 16, 16, 16, 16,
        ];
        for (idx, bpk) in (4..=32).enumerate() {
            assert_eq!(
                BloomFilter::with_capacity(100, bpk).num_hashes(),
                expected_k[idx],
                "num_hashes mismatch at bpk={bpk}"
            );
        }

        let mut bloom = BloomFilter::with_capacity(500, 10);
        for i in 0..500u32 {
            bloom.insert(format!("key-{i:04}").as_bytes());
        }
        let mut encoded = Vec::new();
        bloom.encode(&mut encoded);
        let decoded = BloomFilter::decode(&encoded).expect("decode bloom");
        assert_eq!(decoded, bloom);

        for i in 0..500u32 {
            assert!(decoded.may_contain(format!("key-{i:04}").as_bytes()));
        }
        let false_positives = (500..1_500u32)
            .filter(|i| decoded.may_contain(format!("key-{i:04}").as_bytes()))
            .count();
        assert!(false_positives < 40, "unexpected FPR: {false_positives}/1000");

        let mut corrupted = encoded.clone();
        corrupted[10] ^= 0xFF;
        assert!(matches!(
            BloomFilter::decode(&corrupted),
            Err(LsmCoreError::CorruptData(_))
        ));
    }

    #[cfg(not(feature = "std"))]
    #[test]
    fn no_std_encryption_fails_closed_without_entropy_source() {
        let kms = Arc::new(StaticKeyKms::new("kek-v1", [0x11; 32]).unwrap());
        let p = EnvelopePipeline::new(CompressionCodec::Lz4).with_kms(kms);
        assert!(matches!(
            p.encode(b"secret", "aad", 1),
            Err(LsmCoreError::Crypto(_))
        ));
    }

    #[test]
    fn envelope_pipeline_compression_kms_rotation_and_aad_binding() {
        let ent = TestEntropy::new(0x1234_5678);
        let kms_v1: Arc<dyn KmsProvider> = Arc::new(
            StaticKeyKms::new("kek-v1", [0x11; 32])
                .expect("kms v1")
                .with_entropy(ent.clone()),
        );
        let kms_v2: Arc<dyn KmsProvider> = Arc::new(
            StaticKeyKms::new("kek-v2", [0x22; 32])
                .expect("kms v2")
                .add_key("kek-v1", [0x11; 32], false)
                .expect("retain kek-v1")
                .with_entropy(ent.clone()),
        );
        let payload = b"highly repetitive payload for compression ".repeat(64);
        let aad_key = "app/wal/000001.kwal";

        #[cfg(feature = "zstd")]
        let codecs = [
            CompressionCodec::None,
            CompressionCodec::Lz4,
            CompressionCodec::Zstd(3),
        ];
        #[cfg(not(feature = "zstd"))]
        let codecs = [CompressionCodec::None, CompressionCodec::Lz4];

        for codec in codecs {
            let p_v1 = EnvelopePipeline::new(codec)
                .with_kms(Arc::clone(&kms_v1))
                .with_entropy(ent.clone());
            let p_v2 = EnvelopePipeline::new(codec)
                .with_kms(Arc::clone(&kms_v2))
                .with_entropy(ent.clone());
            let sealed = p_v1.encode(&payload, aad_key, 7).expect("seal v1");
            if codec != CompressionCodec::None {
                assert!(sealed.len() < payload.len() / 2);
            }
            assert_eq!(p_v2.decode(&sealed, aad_key, 7).expect("open v2"), payload);
            assert!(matches!(
                p_v2.decode(&sealed, "app/wal/000002.kwal", 7),
                Err(LsmCoreError::Crypto(_))
            ));
            assert!(matches!(
                p_v2.decode(&sealed, aad_key, 8),
                Err(LsmCoreError::Crypto(_))
            ));
        }
    }

    #[test]
    fn keyspace_prefix_math_sstable_roundtrip_and_hostile_fuzz() {
        assert_eq!(prefix_upper_bound(b""), None);
        assert_eq!(prefix_upper_bound(&[0xFF]), None);
        assert_eq!(prefix_upper_bound(b"abc"), Some(b"abd".to_vec()));
        assert_eq!(prefix_upper_bound(&[b'a', 0xFF]), Some(vec![b'b']));

        let ks = LsmKeySpace::new("/my-app/kv/").expect("valid keyspace");
        assert_eq!(ks.manifest_key(), "my-app/kv/manifest.bin");
        assert_eq!(
            ks.wal_batch_key(3, 9),
            "my-app/kv/wal/0000000000000003-e0000000000000009.kwal"
        );
        assert_eq!(
            ks.sst_key(4, 9, 1),
            "my-app/kv/sst/0000000000000004-e0000000000000009-l1.ksst"
        );
        let root_ks = LsmKeySpace::new("").expect("root keyspace");
        assert_eq!(root_ks.manifest_key(), "manifest.bin");
        assert!(LsmKeySpace::new("a/../b").is_err());
        assert!(LsmKeySpace::new("bad\nkey").is_err());

        let ent = TestEntropy::new(0x9988_7766);
        let kms: Arc<dyn KmsProvider> = Arc::new(
            StaticKeyKms::new("kv-kek-1", [0x31; 32])
                .expect("kms")
                .with_entropy(ent.clone()),
        );
        let pipeline = EnvelopePipeline::new(CompressionCodec::Lz4)
            .with_kms(kms)
            .with_entropy(ent);

        let mut records = Vec::new();
        for i in 0..40u32 {
            records.push(KvRecord {
                key: vec![0x00, (i >> 8) as u8, (i & 0xFF) as u8, 0xFF],
                lsn: u64::from(i) + 1,
                value: if i % 7 == 0 {
                    KvValue::Delete
                } else {
                    KvValue::Put(vec![(i as u8).wrapping_mul(3); 64])
                },
            });
        }
        records.push(KvRecord {
            key: Vec::new(),
            lsn: 100,
            value: KvValue::Put(b"empty-key-ok".to_vec()),
        });

        let wal_key = ks.wal_batch_key(1, 5);
        let wal_blob = encode_kv_wal_batch(&records, &pipeline, &wal_key, 5).expect("wal enc");
        assert_eq!(
            decode_kv_wal_batch(&wal_blob, &pipeline, &wal_key, 5).expect("wal dec"),
            records
        );
        assert!(decode_kv_wal_batch(&wal_blob, &pipeline, &wal_key, 6).is_err());

        let sst_key = ks.sst_key(1, 5, 1);
        let built =
            build_kv_sstable(records.clone(), 512, 10, &pipeline, &sst_key, 5).expect("build sst");
        assert!(built.index.blocks.len() >= 3);
        let footer_raw = &built.bytes[built.bytes.len() - KV_SST_FOOTER_LEN..];
        let footer = KvSstFooter::decode(footer_raw).expect("decode footer");
        assert_eq!(footer, built.footer);
        let idx_raw = &built.bytes
            [footer.index_offset as usize..(footer.index_offset as usize + footer.index_len as usize)];
        let idx = KvSstIndex::decode(idx_raw).expect("decode index");
        assert_eq!(idx, built.index);
        assert!(find_block_for_key(&idx, &records[0].key).is_some());

        let mut total = 0usize;
        for (bidx, handle) in idx.blocks.iter().enumerate() {
            let blk =
                &built.bytes[handle.offset as usize..(handle.offset as usize + handle.len as usize)];
            let decoded =
                decode_kv_sstable_block(blk, bidx, &pipeline, &sst_key, 5).expect("decode blk");
            total += decoded.len();
        }
        assert_eq!(total, records.len());

        let manifest = KvManifest::empty(9);
        let manifest_raw = manifest.encode().expect("encode manifest");
        assert_eq!(
            KvManifest::decode(&manifest_raw).expect("decode manifest"),
            manifest
        );

        let corpus: Vec<&[u8]> = vec![&manifest_raw, footer_raw, idx_raw, &wal_blob];
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF0u64);
        for iter in 0..5_000usize {
            let buf = if iter % 3 == 0 {
                let len = rng.next_usize(256);
                let mut b = vec![0u8; len];
                for byte in &mut b {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                b
            } else {
                let base = corpus[iter % corpus.len()];
                let mut b = base.to_vec();
                match rng.next_usize(3) {
                    0 if !b.is_empty() => b.truncate(rng.next_usize(b.len())),
                    1 if !b.is_empty() => {
                        for _ in 0..=rng.next_usize(4) {
                            let p = rng.next_usize(b.len());
                            b[p] ^= 1u8 << rng.next_usize(8);
                        }
                    }
                    _ => {
                        for _ in 0..rng.next_usize(24) {
                            b.push((rng.next_u64() & 0xFF) as u8);
                        }
                    }
                }
                b
            };
            let _ = KvManifest::decode(&buf);
            let _ = KvSstFooter::decode(&buf);
            let _ = KvSstIndex::decode(&buf);
            let _ = BloomFilter::decode(&buf);
            let _ = decode_kv_wal_batch(&buf, &pipeline, &wal_key, 5);
            let _ = decode_kv_sstable_block(&buf, 0, &pipeline, &sst_key, 5);
        }
    }

    #[test]
    fn compaction_planner_preserves_tombstones_above_l2_and_reclaims_at_bottom() {
        let mut m = KvManifest::empty(1);
        let mk_sst = |id: u64, level: u8, min_k: &[u8], max_k: &[u8], bytes: u64| KvSstMeta {
            sst_id: id,
            level,
            fence_epoch: 1,
            object_key: format!("sst/{id:016}-e1-l{level}.ksst"),
            byte_len: bytes,
            entry_count: 10,
            min_key: min_k.to_vec(),
            max_key: max_k.to_vec(),
            min_lsn: 1,
            max_lsn: 10,
        };
        m.levels[0].push(mk_sst(1, 0, b"b", b"d", 500));
        m.levels[1].push(mk_sst(2, 1, b"a", b"c", 1000));
        m.levels[1].push(mk_sst(3, 1, b"x", b"z", 1000));
        m.levels[2].push(mk_sst(4, 2, b"a", b"z", 4000));

        let policy = CompactionPolicy {
            l0_compaction_threshold: 4,
            level_base_bytes: 1500,
            level_size_multiplier: 4,
        };
        let auto_plan = pick_compaction_plan(&m, &policy, false).expect("L1 over budget");
        assert_eq!(auto_plan.src_level, 1);
        assert_eq!(auto_plan.dst_level, 2);
        assert!(auto_plan.drop_tombstones);

        let manual_l0 = pick_compaction_plan(&m, &policy, true).expect("manual L0");
        assert_eq!(manual_l0.src_level, 0);
        assert_eq!(manual_l0.dst_level, 1);
        assert_eq!(manual_l0.dst_ssts.len(), 1);
        assert_eq!(manual_l0.dst_ssts[0].sst_id, 2);
        assert!(!manual_l0.drop_tombstones);

        let (kept, reclaimed) = merge_compaction_records(
            vec![
                KvRecord {
                    key: b"k".to_vec(),
                    lsn: 1,
                    value: KvValue::Put(b"old".to_vec()),
                },
                KvRecord {
                    key: b"k".to_vec(),
                    lsn: 2,
                    value: KvValue::Delete,
                },
            ],
            false,
        );
        assert_eq!(reclaimed, 0);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].value, KvValue::Delete);

        let (dropped, reclaimed_bottom) = merge_compaction_records(kept, true);
        assert_eq!(reclaimed_bottom, 1);
        assert!(dropped.is_empty());
    }

    #[cfg(feature = "engine")]
    #[test]
    fn no_std_lsm_engine_roundtrip_flush_compact_reopen_and_fence() {
        use alloc::{boxed::Box, collections::VecDeque, rc::Rc};
        use core::{
            cell::RefCell,
            future::Future,
            pin::{Pin, pin},
            task::{Context, Poll, Waker},
        };
        use s3_core::InMemoryObjectStore;

        type BoxTask = Pin<Box<dyn Future<Output = ()>>>;

        #[derive(Clone, Default)]
        struct LocalTestRuntime {
            tasks: Rc<RefCell<VecDeque<BoxTask>>>,
        }

        impl LsmRuntime for LocalTestRuntime {
            fn spawn_foreground(&self, fut: Pin<Box<dyn Future<Output = ()>>>) {
                self.tasks.borrow_mut().push_back(fut);
            }
            fn spawn_background(&self, fut: Pin<Box<dyn Future<Output = ()>>>) {
                self.tasks.borrow_mut().push_back(fut);
            }
        }

        impl LocalTestRuntime {
            fn block_on<F: Future>(&self, fut: F) -> F::Output {
                let w = Waker::noop();
                let mut cx = Context::from_waker(w);
                let mut main = pin!(fut);
                for _ in 0..10_000 {
                    if let Poll::Ready(out) = main.as_mut().poll(&mut cx) {
                        // Drain any remaining background tasks once
                        let mut rem = VecDeque::new();
                        while let Some(mut t) = self.tasks.borrow_mut().pop_front() {
                            if t.as_mut().poll(&mut cx).is_pending() {
                                rem.push_back(t);
                            }
                        }
                        self.tasks.borrow_mut().extend(rem);
                        return out;
                    }
                    let task = self.tasks.borrow_mut().pop_front();
                    if let Some(mut t) = task
                        && t.as_mut().poll(&mut cx).is_pending()
                    {
                        self.tasks.borrow_mut().push_back(t);
                    }
                }
                panic!("LocalTestRuntime exceeded poll budget");
            }
        }

        let rt = LocalTestRuntime::default();
        let store = InMemoryObjectStore::new();
        let cache = InMemoryBlockCache::new(256 * 1024);
        let ent = TestEntropy::new(0xfeed_cafe);
        let kms = Arc::new(
            StaticKeyKms::new("metal-kek", [0x5a; 32])
                .unwrap()
                .with_entropy(ent.clone()),
        );
        let cfg = LsmStoreConfig::new("metal-kv")
            .with_pipeline(
                EnvelopePipeline::new(CompressionCodec::Lz4)
                    .with_kms(kms)
                    .with_entropy(ent),
            )
            .with_memtable_max_bytes(512)
            .with_sst_block_bytes(256)
            .with_l0_compaction_threshold(2);

        rt.block_on(async {
            let eng = LsmEngine::open(store.clone(), cache.clone(), rt.clone(), cfg.clone(), 1)
                .await
                .expect("open epoch 1");
            for i in 0..20u32 {
                eng.put(format!("k:{i:02}"), format!("v:{i:02}"))
                    .await
                    .expect("put");
            }
            eng.delete(b"k:05").await.expect("delete");
            assert_eq!(eng.get(b"k:05").await.unwrap(), None);
            assert_eq!(eng.get(b"k:10").await.unwrap(), Some(b"v:10".to_vec()));

            eng.compact_all().await.expect("compact_all");
            assert_eq!(eng.level_sst_count(0), 0);
            assert!(eng.level_sst_count(1) >= 1);

            let fwd = eng.scan_prefix(b"k:1", 5).await.unwrap();
            assert_eq!(fwd.len(), 5);
            assert_eq!(fwd[0].0, b"k:10");
            let rev = eng.scan_prefix_reverse(b"k:1", 3).await.unwrap();
            assert_eq!(rev.len(), 3);
            assert_eq!(rev[0].0, b"k:19");

            // Cold reopen at epoch 2 with NoopBlockCache reads back compacted SSTables
            let eng2 = LsmEngine::open(
                store.clone(),
                NoopBlockCache,
                rt.clone(),
                cfg.clone(),
                2,
            )
            .await
            .expect("reopen epoch 2");
            assert_eq!(eng2.get(b"k:05").await.unwrap(), None);
            assert_eq!(eng2.get(b"k:19").await.unwrap(), Some(b"v:19".to_vec()));

            // Stale epoch 1 writer is fenced out cleanly
            let fenced = eng.put(b"k:99", b"stale").await;
            assert!(matches!(
                fenced,
                Err(LsmError::FencedOut {
                    local_epoch: 1,
                    observed_epoch: 2,
                    ..
                })
            ));
            eng2.close().await.unwrap();
        });
    }

    #[test]
    fn journal_codec_order_preserving_nul_escaping_and_hostile_fuzz() {
        // Verify strict lexicographic ordering and prefix isolation across tricky UTF-8 + NUL keys.
        let ids = ["a", "a\0", "a\0a", "a-1", "a\u{00e9}", "b"];
        let encoded_prefixes: Vec<Vec<u8>> =
            ids.iter().map(|id| encode_event_prefix(id).unwrap()).collect();
        for w in encoded_prefixes.windows(2) {
            assert!(w[0] < w[1], "order violated: {:?} vs {:?}", w[0], w[1]);
            assert!(!w[1].starts_with(&w[0]), "prefix collision: {:?} vs {:?}", w[0], w[1]);
        }

        let ek = encode_event_key("wallet\0-α", 42).unwrap();
        assert_eq!(decode_event_key(&ek).unwrap(), (alloc::string::String::from("wallet\0-α"), 42));
        assert!(encode_event_key("wallet-a", 1).unwrap() < encode_event_key("wallet-a", 2).unwrap());

        let tk = encode_tag_key("ledger\0tag", 99).unwrap();
        assert_eq!(decode_tag_key(&tk).unwrap(), (alloc::string::String::from("ledger\0tag"), 99));

        let ev_val = encode_event_value(
            12345,
            &[alloc::string::String::from("tx"), alloc::string::String::from("vip")],
            b"payload-bytes",
        )
        .unwrap();
        let ev_dec = decode_event_value(alloc::string::String::from("wallet-a"), 7, &ev_val).unwrap();
        assert_eq!(ev_dec.timestamp_ns, 12345);
        assert_eq!(ev_dec.tags, vec!["tx", "vip"]);
        assert_eq!(ev_dec.payload, b"payload-bytes");

        let meta = EntityMetaRecord {
            last_seq_nr: 17,
            deleted_to: 9,
        };
        let meta_val = encode_meta_value(meta);
        assert_eq!(decode_meta_value(&meta_val).unwrap(), meta);

        let snap_val = encode_snapshot_value(17, 99_000, b"snap-state").unwrap();
        let snap_dec = decode_snapshot_value(&snap_val).unwrap();
        assert_eq!(snap_dec.seq_nr, 17);
        assert_eq!(snap_dec.timestamp_ns, 99_000);
        assert_eq!(snap_dec.payload, b"snap-state");

        let tag_val = encode_tag_value(
            "wallet-a",
            7,
            12345,
            &[alloc::string::String::from("tx")],
            b"payload-bytes",
        )
        .unwrap();
        assert_eq!(decode_tag_value(&tag_val).unwrap().entity_id, "wallet-a");

        let off = JournalProjectionOffset::new(0, 77);
        let off_blob = encode_offset_blob(off);
        assert_eq!(decode_offset_blob(&off_blob).unwrap(), off);
        let mut bad_off = off_blob;
        bad_off[10] ^= 0x80;
        assert!(decode_offset_blob(&bad_off).is_err());

        // Hostile fuzz across 20,000 arbitrary/mutated byte buffers: zero panics.
        let corpus: Vec<&[u8]> = vec![&ek, &tk, &ev_val, &meta_val, &snap_val, &tag_val, &off_blob];
        let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
        for iter in 0..20_000usize {
            let buf = if iter % 3 == 0 {
                let len = rng.next_usize(128);
                let mut b = vec![0u8; len];
                for slot in &mut b {
                    *slot = (rng.next_u64() & 0xFF) as u8;
                }
                b
            } else {
                let base = corpus[iter % corpus.len()];
                let mut b = base.to_vec();
                match rng.next_usize(3) {
                    0 if !b.is_empty() => b.truncate(rng.next_usize(b.len())),
                    1 if !b.is_empty() => {
                        for _ in 0..=rng.next_usize(4) {
                            let p = rng.next_usize(b.len());
                            b[p] ^= 1u8 << rng.next_usize(8);
                        }
                    }
                    _ => {
                        for _ in 0..rng.next_usize(16) {
                            b.push((rng.next_u64() & 0xFF) as u8);
                        }
                    }
                }
                b
            };
            let _ = decode_escaped_segment(&buf);
            let _ = decode_event_key(&buf);
            let _ = decode_tag_key(&buf);
            let _ = decode_event_value(alloc::string::String::from("e"), 1, &buf);
            let _ = decode_meta_value(&buf);
            let _ = decode_snapshot_value(&buf);
            let _ = decode_tag_value(&buf);
            let _ = decode_offset_value(&buf);
            let _ = decode_offset_blob(&buf);
        }
    }

    #[cfg(feature = "engine")]
    #[test]
    fn no_std_lsm_journal_compaction_bloom_skip_tag_index_snapshots_and_fencing() {
        use alloc::{boxed::Box, collections::VecDeque, rc::Rc};
        use core::{
            cell::RefCell,
            future::Future,
            pin::{Pin, pin},
            task::{Context, Poll, Waker},
        };
        use s3_core::{FaultInjectingObjectStore, InMemoryObjectStore};

        type BoxTask = Pin<Box<dyn Future<Output = ()>>>;

        #[derive(Clone, Default)]
        struct LocalTestRuntime {
            tasks: Rc<RefCell<VecDeque<BoxTask>>>,
        }

        impl LsmRuntime for LocalTestRuntime {
            fn spawn_foreground(&self, fut: Pin<Box<dyn Future<Output = ()>>>) {
                self.tasks.borrow_mut().push_back(fut);
            }
            fn spawn_background(&self, fut: Pin<Box<dyn Future<Output = ()>>>) {
                self.tasks.borrow_mut().push_back(fut);
            }
        }

        impl LocalTestRuntime {
            fn block_on<F: Future>(&self, fut: F) -> F::Output {
                let w = Waker::noop();
                let mut cx = Context::from_waker(w);
                let mut main = pin!(fut);
                for _ in 0..20_000 {
                    if let Poll::Ready(out) = main.as_mut().poll(&mut cx) {
                        return out;
                    }
                    let task = self.tasks.borrow_mut().pop_front();
                    if let Some(mut t) = task
                        && t.as_mut().poll(&mut cx).is_pending()
                    {
                        self.tasks.borrow_mut().push_back(t);
                    }
                }
                panic!("LocalTestRuntime exceeded poll budget");
            }
        }

        let rt = LocalTestRuntime::default();
        let store = InMemoryObjectStore::new();
        let cache = InMemoryBlockCache::new(512 * 1024);
        let ent = TestEntropy::new(0x0102_0304);
        let kms = Arc::new(
            StaticKeyKms::new("j-kek", [0x44; 32])
                .unwrap()
                .with_entropy(ent.clone()),
        );
        let cfg = LsmJournalConfig::new("actor-journal")
            .with_pipeline(
                EnvelopePipeline::new(CompressionCodec::Lz4)
                    .with_kms(kms)
                    .with_entropy(ent),
            )
            .with_sst_block_bytes(256)
            .with_bloom_bits_per_key(12)
            .with_compaction_wal_batch_threshold(0)
            .with_l0_compaction_threshold(2);

        rt.block_on(async {
            let j1 = LsmJournal::open(store.clone(), cache.clone(), rt.clone(), cfg.clone(), 1)
                .await
                .expect("open j1");

            assert_eq!(
                j1.append_events(
                    "wallet-a",
                    0,
                    100,
                    vec![b"c100".to_vec(), b"c50".to_vec(), b"c25".to_vec()],
                    vec![
                        vec![alloc::string::String::from("wallet-tx")],
                        vec![alloc::string::String::from("wallet-tx")],
                        vec![alloc::string::String::from("wallet-tx")],
                    ],
                )
                .await
                .unwrap(),
                3
            );
            j1.save_snapshot("wallet-a", 3, 101, b"175").await.unwrap();
            j1.delete_events_to("wallet-a", 3).await.unwrap();
            assert_eq!(
                j1.append_events(
                    "wallet-a",
                    3,
                    102,
                    vec![b"c10".to_vec()],
                    vec![vec![alloc::string::String::from("wallet-tx")]],
                )
                .await
                .unwrap(),
                4
            );
            assert_eq!(
                j1.append_events(
                    "wallet-b",
                    0,
                    103,
                    vec![b"b1".to_vec(), b"b2".to_vec()],
                    vec![
                        vec![alloc::string::String::from("wallet-tx")],
                        vec![alloc::string::String::from("wallet-tx")],
                    ],
                )
                .await
                .unwrap(),
                2
            );

            // Step 1: compact WAL -> L0 #1
            assert!(j1.compact_now().await.unwrap() >= 1);
            assert_eq!(j1.manifest().wal_batches.len(), 0);
            assert_eq!(j1.manifest().total_sst_count(), 1);
            assert_eq!(j1.engine().level_sst_count(0), 1);

            // Step 2: write wallet-z -> compact WAL -> L0 #2 -> compact L0 -> L1
            assert_eq!(
                j1.append_events(
                    "wallet-z",
                    0,
                    200,
                    vec![b"z1".to_vec(), b"z2".to_vec(), b"z3".to_vec(), b"z4".to_vec()],
                    vec![vec![alloc::string::String::from("wallet-tx")]; 4],
                )
                .await
                .unwrap(),
                4
            );
            assert!(j1.compact_now().await.unwrap() >= 1);
            assert_eq!(j1.manifest().total_sst_count(), 2);

            assert_eq!(j1.compact_now().await.unwrap(), 2);
            assert_eq!(j1.manifest().total_sst_count(), 1);
            assert_eq!(j1.engine().level_sst_count(1), 1);

            // Tag index query + offset persistence (must NOT create a 2nd SSTable!)
            let tagged = j1.load_events_by_tag("wallet-tx", None, 100).await.unwrap();
            assert_eq!(tagged.len(), 10);
            let last_off = tagged.last().unwrap().0;
            j1.save_offset("ledger-proj", last_off).await.unwrap();
            assert_eq!(j1.load_offset("ledger-proj").await.unwrap(), Some(last_off));
            assert!(
                j1.load_events_by_tag("wallet-tx", Some(last_off), 100)
                    .await
                    .unwrap()
                    .is_empty()
            );

            j1.close().await.unwrap();

            // Cold reopen at epoch 2 with fresh cache: MUST do exactly 2 Range GETs (metadata only)
            let fresh_cache = InMemoryBlockCache::new(512 * 1024);
            let rg_before = store.stats().range_gets;
            let j2 = LsmJournal::open(store.clone(), fresh_cache, rt.clone(), cfg.clone(), 2)
                .await
                .expect("cold open j2");
            assert_eq!(store.stats().range_gets - rg_before, 2);

            // Missing entity between wallet-b and wallet-z MUST Bloom-skip with 0 Range GETs
            let rg_miss = store.stats().range_gets;
            assert!(j2.load_events("wallet-m-missing", 1).await.unwrap().is_empty());
            assert_eq!(store.stats().range_gets, rg_miss);
            assert!(j2.metrics().bloom_skips >= 1);

            // Cold read wallet-z hits S3 Range GET, second read hits block cache (0 Range GETs)
            let rg_z0 = store.stats().range_gets;
            let z_evs = j2.load_events("wallet-z", 1).await.unwrap();
            assert_eq!(z_evs.len(), 4);
            let rg_z1 = store.stats().range_gets;
            assert!(rg_z1 > rg_z0);
            let z_evs2 = j2.load_events("wallet-z", 1).await.unwrap();
            assert_eq!(z_evs2.len(), 4);
            assert_eq!(store.stats().range_gets, rg_z1);
            assert!(j2.metrics().sst_cache_hits >= 1);

            // Lazy SequenceConflict on cold entity wallet-b
            let conflict = j2
                .append_events("wallet-b", 0, 300, vec![b"bad".to_vec()], vec![])
                .await;
            assert!(matches!(
                conflict,
                Err(LsmJournalError::SequenceConflict {
                    expected: 0,
                    actual: 2,
                    ..
                })
            ));

            // wallet-a snapshot + surviving event 4 after delete_events_to(3)
            let snap_a = j2.load_latest_snapshot("wallet-a").await.unwrap().unwrap();
            assert_eq!((snap_a.seq_nr, snap_a.payload.as_slice()), (3, b"175".as_slice()));
            let evs_a = j2.load_events("wallet-a", 1).await.unwrap();
            assert_eq!(evs_a.len(), 1);
            assert_eq!((evs_a[0].seq_nr, evs_a[0].payload.as_slice()), (4, b"c10".as_slice()));

            // Compaction-stable tag offset still works after epoch-2 failover
            assert!(
                j2.load_events_by_tag("wallet-tx", Some(last_off), 100)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                j2.append_events(
                    "wallet-z",
                    4,
                    301,
                    vec![b"z5".to_vec()],
                    vec![vec![alloc::string::String::from("wallet-tx")]],
                )
                .await
                .unwrap(),
                5
            );
            let after_failover = j2
                .load_events_by_tag("wallet-tx", Some(last_off), 100)
                .await
                .unwrap();
            assert_eq!(after_failover.len(), 1);
            assert_eq!(after_failover[0].1.payload, b"z5");

            // Transient PUT fault preserves exact seq_nr without dirty RAM mutation
            let faulty = FaultInjectingObjectStore::new(store.clone());
            let j3 = LsmJournal::open(faulty.clone(), NoopBlockCache, rt.clone(), cfg.clone(), 3)
                .await
                .expect("open j3");
            faulty.fail_next_puts(1);
            let tr = j3
                .append_events("wallet-z", 5, 302, vec![b"fail".to_vec()], vec![])
                .await;
            assert!(matches!(tr, Err(LsmJournalError::Lsm(LsmError::Transient(_)))));
            assert_eq!(
                j3.append_events("wallet-z", 5, 303, vec![b"ok6".to_vec()], vec![])
                    .await
                    .unwrap(),
                6
            );

            // Stale epoch-2 writer j2 is fenced out cleanly
            let fenced = j2
                .append_events("wallet-z", 5, 304, vec![b"zombie".to_vec()], vec![])
                .await;
            assert!(matches!(
                fenced,
                Err(LsmJournalError::Lsm(LsmError::FencedOut {
                    local_epoch: 2,
                    observed_epoch: 3,
                    ..
                }))
            ));
            assert!(matches!(
                j2.save_snapshot("wallet-z", 5, 304, b"zsnap").await,
                Err(LsmJournalError::Lsm(LsmError::FencedOut { .. }))
            ));
            assert!(matches!(
                j2.compact_now().await,
                Err(LsmJournalError::Lsm(LsmError::FencedOut { .. }))
            ));

            j2.close().await.unwrap();
            j3.close().await.unwrap();
        });
    }
}
