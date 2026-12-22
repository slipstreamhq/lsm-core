//! Error types for pure sans-IO LSM encoding, decoding, compression, encryption,
//! and configuration validation.

use alloc::string::String;
use core::fmt;

/// Errors returned by [`crate`] codecs, Bloom filters, envelope encryption,
/// and compaction planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LsmCoreError {
    /// Manifest, WAL batch, SSTable, Bloom filter, or envelope bytes were corrupt or exceeded caps.
    CorruptData(String),
    /// Key, value, prefix, or parameter validation error.
    InvalidConfig(String),
    /// Compression or decompression failure.
    Compression(String),
    /// Envelope encryption, decryption, AAD authentication, or KMS failure.
    Crypto(String),
}

impl fmt::Display for LsmCoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CorruptData(msg) => write!(f, "corrupt LSM data: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid LSM config: {msg}"),
            Self::Compression(msg) => write!(f, "compression error: {msg}"),
            Self::Crypto(msg) => write!(f, "envelope encryption error: {msg}"),
        }
    }
}

impl core::error::Error for LsmCoreError {}
