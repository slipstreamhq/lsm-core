//! Error types for the `#![no_std]` disaggregated [`crate::engine::LsmEngine`].

use alloc::string::String;
use core::fmt;

use crate::error::LsmCoreError;

/// Errors returned by [`crate::engine::LsmEngine`] operations, conditional-PUT lease fencing,
/// block caching, SSTable decoding, compression, or envelope encryption.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LsmError {
    /// Target object key does not exist (`HTTP 404`).
    NotFound(String),
    /// Conditional `If-Match` or `If-None-Match` precondition failed (`HTTP 412`).
    PreconditionFailed {
        /// Object key whose precondition failed.
        key: String,
        /// Optional diagnostic detail from the storage backend.
        detail: String,
    },
    /// This writer was permanently fenced out by a strictly higher monotonic lease epoch.
    FencedOut {
        /// Normalized LSM key-space prefix.
        prefix: String,
        /// Stale epoch held by this writer.
        local_epoch: u64,
        /// Newer authoritative epoch observed in `manifest.bin`.
        observed_epoch: u64,
    },
    /// Manifest, WAL batch, SSTable, Bloom filter, or envelope bytes were corrupt or exceeded caps.
    CorruptData(String),
    /// Configuration, key, bucket, or parameter validation error.
    InvalidConfig(String),
    /// Compression or decompression failure.
    Compression(String),
    /// Envelope encryption, decryption, AAD authentication, or KMS failure.
    Crypto(String),
    /// Transient backend error (5xx, 429, connection reset, or timeout) eligible for bounded retry.
    Transient(String),
    /// Non-retryable underlying I/O or HTTP error.
    Io(String),
    /// Store handle has been closed.
    Closed,
}

impl fmt::Display for LsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(key) => write!(f, "object not found: `{key}`"),
            Self::PreconditionFailed { key, detail } => {
                write!(
                    f,
                    "conditional PUT precondition failed for `{key}`: {detail}"
                )
            }
            Self::FencedOut {
                prefix,
                local_epoch,
                observed_epoch,
            } => write!(
                f,
                "LSM prefix `{prefix}` fenced out: local epoch {local_epoch} < bucket epoch {observed_epoch}"
            ),
            Self::CorruptData(msg) => write!(f, "corrupt LSM data: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid LSM config: {msg}"),
            Self::Compression(msg) => write!(f, "compression error: {msg}"),
            Self::Crypto(msg) => write!(f, "envelope encryption error: {msg}"),
            Self::Transient(msg) => write!(f, "transient LSM error: {msg}"),
            Self::Io(msg) => write!(f, "LSM I/O error: {msg}"),
            Self::Closed => f.write_str("LSM store is closed"),
        }
    }
}

impl core::error::Error for LsmError {}

impl From<LsmCoreError> for LsmError {
    fn from(err: LsmCoreError) -> Self {
        match err {
            LsmCoreError::CorruptData(m) => Self::CorruptData(m),
            LsmCoreError::InvalidConfig(m) => Self::InvalidConfig(m),
            LsmCoreError::Compression(m) => Self::Compression(m),
            LsmCoreError::Crypto(m) => Self::Crypto(m),
        }
    }
}

impl From<s3_core::ObjectStoreError> for LsmError {
    fn from(err: s3_core::ObjectStoreError) -> Self {
        match err {
            s3_core::ObjectStoreError::NotFound(k) => Self::NotFound(k),
            s3_core::ObjectStoreError::PreconditionFailed { key, detail } => {
                Self::PreconditionFailed { key, detail }
            }
            s3_core::ObjectStoreError::CorruptData(m) => Self::CorruptData(m),
            s3_core::ObjectStoreError::InvalidConfig(m) => Self::InvalidConfig(m),
            s3_core::ObjectStoreError::Transient(m) => Self::Transient(m),
            s3_core::ObjectStoreError::Io(m) => Self::Io(m),
            s3_core::ObjectStoreError::Closed => Self::Closed,
        }
    }
}

#[cfg(feature = "std")]
impl From<std::io::Error> for LsmError {
    fn from(err: std::io::Error) -> Self {
        use alloc::string::ToString;
        match err.kind() {
            std::io::ErrorKind::TimedOut
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::UnexpectedEof => Self::Transient(err.to_string()),
            _ => Self::Io(err.to_string()),
        }
    }
}
