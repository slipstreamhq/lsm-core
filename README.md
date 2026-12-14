# `lsm-core`

> [!WARNING]
> **NB: Beta software — use with caution.** This crate is in beta and under active development; public APIs and interfaces may change without further notice prior to `1.0`.

Pure-Rust, runtime-agnostic, sans-IO disaggregated LSM key-value storage core (`#![forbid(unsafe_code)]`, zero async runtime, zero I/O lock-in).

Powers [`glommio-lsm`](https://github.com/glommio/glommio-lsm) (on Glommio `io_uring` + `glommio-object-store`) and can be paired with any object-store transport or async/blocking runtime.

---

## Components

- **Indexed multi-block SSTables (`sstable`):**
  - Sorted `(key ASC, lsn DESC)` data blocks (`GAKS`), CRC32C-verified block index (`GAKI`), Kirsch-Mitzenmacher Bloom filter (`GABL`), and fixed 48-byte EOF footer (`GAKF`) enabling single-roundtrip `Range` GET lookups without downloading full objects.
- **Epoch-fenced leveled manifests & WAL batches (`sstable`):**
  - CRC32C-verified `GAKM` v1 multi-level manifest (`L0..=L6`) carrying monotonic `u64` lease fencing tokens and bounded pre-allocation caps against hostile inputs.
  - Atomic group-committed `GAKW` v1 WAL batch framing (`Put` / `Delete` point tombstones) and path-traversal-safe [`LsmKeySpace`] object layout.
- **Kirsch-Mitzenmacher Bloom filter (`bloom`):**
  - O(1) negative lookups with SplitMix64 double hashing and CRC32C-verified binary codec.
- **Compression & KMS envelope encryption (`pipeline`):**
  - Pure-Rust LZ4 (plus optional `zstd` feature) and client-side AES-256-GCM envelope encryption via pluggable [`KmsProvider`] (with zeroized KEKs/DEKs and `(object_key, fence_epoch)` AAD binding).
- **Sans-IO leveled compaction planner (`compaction`):**
  - Deterministic L0 -> L1 -> L2+ slice selection, `LSM-2` bottommost-only tombstone reclamation, non-overlapping SSTable chunk splitting, and binary-search block routing.

---

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
