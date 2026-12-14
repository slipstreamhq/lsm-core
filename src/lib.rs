//! Pure-Rust, runtime-agnostic, sans-IO disaggregated LSM key-value storage core
//! (`#![forbid(unsafe_code)]`, zero async runtime, zero I/O lock-in).
//!
//! Provides the complete on-disk & object-store format layer for SlateDB / Flink-ForSt style
//! disaggregated LSM engines:
//! - [`bloom`]: Kirsch-Mitzenmacher double-hashing [`BloomFilter`] with CRC32C framing.
//! - [`pipeline`]: Pure-Rust LZ4 (plus optional `zstd`) compression and pluggable
//!   [`KmsProvider`] AES-256-GCM envelope encryption with `(aad_context, fence_epoch)` AAD
//!   authentication and key zeroization.
//! - [`sstable`]: Multi-block sorted SSTables (`GAKS` / `GAKI` / `GAKF`), group-committed WAL
//!   batches (`GAKW`), epoch-fenced leveled manifests (`GAKM`), and path-safe [`LsmKeySpace`].
//! - [`compaction`]: Deterministic leveled compaction planning, bottommost-only tombstone
//!   reclamation, non-overlapping chunk splitting, and binary-search block routing.

#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

pub mod bloom;
pub mod compaction;
pub mod error;
pub mod pipeline;
pub mod sstable;

pub use crate::{
    bloom::{BLOOM_MAGIC, BloomFilter, MAX_BLOOM_BYTES, MAX_BLOOM_HASHES},
    compaction::{
        CompactionPlan, CompactionPolicy, collect_memtable_range, find_block_for_key,
        merge_compaction_records, pick_compaction_plan, split_records_into_sst_chunks,
    },
    error::LsmCoreError,
    pipeline::{
        CompressionCodec, ENVELOPE_MAGIC, ENVELOPE_VERSION, EnvelopePipeline, KmsProvider,
        MAX_ENVELOPE_RAW_BYTES, MAX_KEY_ID_BYTES, MAX_WRAPPED_DEK_BYTES, StaticKeyKms,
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

/// Pure-Rust Castagnoli CRC32C checksum used across manifests, WAL batches, SSTables,
/// Bloom filters, and envelope frames.
#[must_use]
pub fn crc32c(data: &[u8]) -> u32 {
    const POLY: u32 = 0x82F6_3B78;
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (POLY & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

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

    #[test]
    fn crc32c_matches_rfc3720_test_vector() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn bloom_filter_zero_false_negatives_and_low_fpr() {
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

    #[test]
    fn envelope_pipeline_compression_kms_rotation_and_aad_binding() {
        let kms_v1: Arc<dyn KmsProvider> =
            Arc::new(StaticKeyKms::new("kek-v1", [0x11; 32]).expect("kms v1"));
        let kms_v2: Arc<dyn KmsProvider> = Arc::new(
            StaticKeyKms::new("kek-v2", [0x22; 32])
                .expect("kms v2")
                .add_key("kek-v1", [0x11; 32], false)
                .expect("retain kek-v1"),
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
            let p_v1 = EnvelopePipeline::new(codec).with_kms(Arc::clone(&kms_v1));
            let p_v2 = EnvelopePipeline::new(codec).with_kms(Arc::clone(&kms_v2));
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

        let kms: Arc<dyn KmsProvider> =
            Arc::new(StaticKeyKms::new("kv-kek-1", [0x31; 32]).expect("kms"));
        let pipeline = EnvelopePipeline::new(CompressionCodec::Lz4).with_kms(kms);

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
        assert_eq!(KvManifest::decode(&manifest_raw).expect("decode manifest"), manifest);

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
}
