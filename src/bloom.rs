//! Pure-Rust Kirsch-Mitzenmacher double-hashing [`BloomFilter`] for O(1) negative
//! SSTable lookups without issuing object-store `Range` GETs.

use alloc::{format, string::String, vec, vec::Vec};

use crate::{crc32c, error::LsmCoreError};

/// Hard ceiling on serialized Bloom filter bit-array bytes (`4 MiB`).
pub const MAX_BLOOM_BYTES: usize = 4 * 1024 * 1024;

/// Maximum hash function count `k` supported by [`BloomFilter`].
pub const MAX_BLOOM_HASHES: u8 = 16;

/// Magic header for serialized [`BloomFilter`] blocks.
pub const BLOOM_MAGIC: [u8; 4] = *b"GABL";

/// Fixed-size binary Bloom filter stored in each SSTable's metadata section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BloomFilter {
    num_hashes: u8,
    bits: Vec<u8>,
}

impl BloomFilter {
    /// Creates an empty [`BloomFilter`] sized for `expected_items` at `bits_per_key`
    /// (typically `10` bits/key ≈ 1% false-positive rate).
    #[must_use]
    pub fn with_capacity(expected_items: usize, bits_per_key: usize) -> Self {
        let items = expected_items.max(1);
        let bpk = bits_per_key.clamp(4, 32);
        let num_bytes = items
            .saturating_mul(bpk)
            .div_ceil(8)
            .clamp(8, MAX_BLOOM_BYTES);
        // Fixed-point integer approximation of round(bpk * ln(2)) — bit-identical to
        // ((bpk as f64) * LN_2).round() across all bpk in 4..=32 without floating point.
        let num_hashes = ((bpk.saturating_mul(693_147).saturating_add(500_000)) / 1_000_000)
            .clamp(1, usize::from(MAX_BLOOM_HASHES)) as u8;
        Self {
            num_hashes,
            bits: vec![0u8; num_bytes],
        }
    }

    /// Inserts `key` bytes into the filter.
    pub fn insert(&mut self, key: &[u8]) {
        let bit_count = self.bit_len();
        if bit_count == 0 {
            return;
        }
        let (h1, h2) = double_hash(key);
        for i in 0..u64::from(self.num_hashes) {
            let pos = (h1.wrapping_add(i.wrapping_mul(h2)) % bit_count) as usize;
            self.bits[pos / 8] |= 1u8 << (pos % 8);
        }
    }

    /// Returns `false` if `key` is definitely NOT present, or `true` if `key` may be present.
    #[inline]
    #[must_use]
    pub fn may_contain(&self, key: &[u8]) -> bool {
        let bit_count = self.bit_len();
        if bit_count == 0 {
            return true;
        }
        let (h1, h2) = double_hash(key);
        for i in 0..u64::from(self.num_hashes) {
            let pos = (h1.wrapping_add(i.wrapping_mul(h2)) % bit_count) as usize;
            if (self.bits[pos / 8] & (1u8 << (pos % 8))) == 0 {
                return false;
            }
        }
        true
    }

    /// Returns the number of hash probes `k`.
    #[inline]
    #[must_use]
    pub const fn num_hashes(&self) -> u8 {
        self.num_hashes
    }

    /// Returns the total bit capacity of this filter.
    #[inline]
    #[must_use]
    pub fn bit_len(&self) -> u64 {
        (self.bits.len() as u64).saturating_mul(8)
    }

    /// Returns the underlying byte slice length.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.bits.len()
    }

    /// Encodes the filter into a CRC32C-verified binary block.
    pub fn encode(&self, out: &mut Vec<u8>) {
        let start = out.len();
        out.extend_from_slice(&BLOOM_MAGIC);
        out.push(self.num_hashes);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&(self.bits.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.bits);
        let checksum = crc32c(&out[start..]);
        out.extend_from_slice(&checksum.to_le_bytes());
    }

    /// Decodes and verifies a CRC32C-protected [`BloomFilter`] block.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::CorruptData`] if the magic, bounds, length, or CRC32C fail.
    pub fn decode(bytes: &[u8]) -> Result<Self, LsmCoreError> {
        if bytes.len() < 16 {
            return Err(LsmCoreError::CorruptData(String::from(
                "bloom filter block truncated",
            )));
        }
        if bytes[0..4] != BLOOM_MAGIC {
            return Err(LsmCoreError::CorruptData(String::from(
                "invalid bloom filter magic",
            )));
        }
        let num_hashes = bytes[4];
        if num_hashes == 0 || num_hashes > MAX_BLOOM_HASHES {
            return Err(LsmCoreError::CorruptData(format!(
                "invalid bloom num_hashes: {num_hashes}"
            )));
        }
        let byte_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if byte_len == 0 || byte_len > MAX_BLOOM_BYTES {
            return Err(LsmCoreError::CorruptData(format!(
                "bloom byte_len {byte_len} out of bounds (1..={MAX_BLOOM_BYTES})"
            )));
        }
        let expected_total = 12usize
            .checked_add(byte_len)
            .and_then(|n| n.checked_add(4))
            .ok_or_else(|| LsmCoreError::CorruptData(String::from("bloom length overflow")))?;
        if bytes.len() != expected_total {
            return Err(LsmCoreError::CorruptData(format!(
                "bloom length mismatch: got {}, expected {expected_total}",
                bytes.len()
            )));
        }
        let stored_crc = u32::from_le_bytes([
            bytes[expected_total - 4],
            bytes[expected_total - 3],
            bytes[expected_total - 2],
            bytes[expected_total - 1],
        ]);
        let computed = crc32c(&bytes[..expected_total - 4]);
        if stored_crc != computed {
            return Err(LsmCoreError::CorruptData(format!(
                "bloom CRC32C mismatch: stored {stored_crc:#010x}, computed {computed:#010x}"
            )));
        }
        Ok(Self {
            num_hashes,
            bits: bytes[12..12 + byte_len].to_vec(),
        })
    }
}

#[inline]
fn double_hash(key: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let h1 = splitmix64(h1);
    let h2 = splitmix64(h1 ^ 0x9e37_79b9_7f4a_7c15) | 1;
    (h1, h2)
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
