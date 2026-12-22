//! Composable storage payload pipeline: block compression (`None`, `Lz4`, optional `Zstd`),
//! pluggable [`KmsProvider`] envelope encryption (`AES-256-GCM` with per-object random 256-bit
//! DEKs, zeroized key material, injectable [`EntropySource`], and key/epoch AAD binding), and
//! CRC32C-verified binary [`EnvelopePipeline`] framing.

use alloc::{collections::BTreeMap, format, string::String, sync::Arc, vec::Vec};
use core::fmt;

use aes_gcm::{
    Aes256Gcm, Key, Nonce,
    aead::{Aead, KeyInit, Payload},
};
use zeroize::Zeroize as _;

use crate::{crc32c, error::LsmCoreError};

/// Magic bytes identifying a v1 [`EnvelopePipeline`] object frame.
pub const ENVELOPE_MAGIC: [u8; 4] = *b"GAEV";

/// Current binary version of [`EnvelopePipeline`] framing.
pub const ENVELOPE_VERSION: u8 = 1;

/// Maximum uncompressed payload bytes permitted by [`EnvelopePipeline::decode`] (`128 MiB`).
pub const MAX_ENVELOPE_RAW_BYTES: usize = 128 * 1024 * 1024;

/// Maximum UTF-8 byte length of a KMS key identifier stored inside an envelope header.
pub const MAX_KEY_ID_BYTES: usize = 256;

/// Maximum wrapped-DEK byte length stored inside an envelope header.
pub const MAX_WRAPPED_DEK_BYTES: usize = 512;

const CODEC_NONE: u8 = 0;
const CODEC_LZ4: u8 = 1;
const CODEC_ZSTD: u8 = 2;

const CIPHER_NONE: u8 = 0;
const CIPHER_AES256_GCM: u8 = 1;

/// Cryptographically secure random byte source used to mint per-object 256-bit
/// DEKs and 96-bit AES-256-GCM nonces.
///
/// Under `feature = "std"`, `OsEntropy` is installed by default on
/// [`EnvelopePipeline`] and [`StaticKeyKms`]. Under `#![no_std]` bare-metal
/// builds, callers must inject a hardware CSPRNG (`RDRAND`/`RNDR` or platform
/// DRBG) via `with_entropy`; encryption fails closed if no [`EntropySource`] is
/// configured.
pub trait EntropySource: fmt::Debug + Send + Sync + 'static {
    /// Fills `dst` with cryptographically strong random bytes.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::Crypto`] if the underlying CSPRNG fails.
    fn fill_bytes(&self, dst: &mut [u8]) -> Result<(), LsmCoreError>;
}

/// OS-backed [`EntropySource`] delegating to `getrandom::getrandom`.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug, Default)]
pub struct OsEntropy;

#[cfg(feature = "std")]
impl EntropySource for OsEntropy {
    fn fill_bytes(&self, dst: &mut [u8]) -> Result<(), LsmCoreError> {
        getrandom::getrandom(dst)
            .map_err(|err| LsmCoreError::Crypto(format!("CSPRNG failed: {err}")))
    }
}

fn default_entropy() -> Option<Arc<dyn EntropySource>> {
    #[cfg(feature = "std")]
    {
        Some(Arc::new(OsEntropy))
    }
    #[cfg(not(feature = "std"))]
    {
        None
    }
}

/// Block compression codec applied before optional envelope encryption.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompressionCodec {
    /// Store payload uncompressed (useful for already-compressed payloads or minimal CPU tests).
    None,
    /// Pure-Rust LZ4 block compression (fast, zero-unsafe default for WAL batches and SST blocks).
    #[default]
    Lz4,
    /// Optional Zstandard compression at the configured level (`1..=19`, enabled via `zstd` feature).
    #[cfg(feature = "zstd")]
    Zstd(i32),
}

impl CompressionCodec {
    const fn wire_id(self) -> u8 {
        match self {
            Self::None => CODEC_NONE,
            Self::Lz4 => CODEC_LZ4,
            #[cfg(feature = "zstd")]
            Self::Zstd(_) => CODEC_ZSTD,
        }
    }
}

/// Pluggable Key Management Service (KMS) seam wrapping and unwrapping per-object 256-bit
/// Data Encryption Keys (DEKs) for client-side envelope encryption.
///
/// Production deployments can wrap DEKs with AWS KMS, Google Cloud KMS, HashiCorp Vault,
/// or an HSM, while [`StaticKeyKms`] provides a fast local KEK implementation with key rotation.
pub trait KmsProvider: fmt::Debug + Send + Sync + 'static {
    /// Returns the currently active Key Encryption Key (KEK) identifier for new writes.
    fn active_key_id(&self) -> &str;

    /// Wraps a freshly generated 256-bit DEK under the KEK identified by `key_id`.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::Crypto`] if `key_id` is unknown or wrapping fails.
    fn wrap_dek(&self, key_id: &str, dek: &[u8; 32]) -> Result<Vec<u8>, LsmCoreError>;

    /// Unwraps a previously wrapped 256-bit DEK using the KEK identified by `key_id`.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::Crypto`] if `key_id` is unknown or authentication fails.
    fn unwrap_dek(&self, key_id: &str, wrapped_dek: &[u8]) -> Result<[u8; 32], LsmCoreError>;
}

/// In-process [`KmsProvider`] wrapping per-object DEKs with local 256-bit AES-256-GCM KEKs
/// and supporting multi-key rotation for reading older sealed segments and SSTables.
///
/// Zeroizes all stored KEKs on drop and redacts key bytes in [`fmt::Debug`].
#[derive(Clone)]
pub struct StaticKeyKms {
    active_key_id: String,
    keys: BTreeMap<String, [u8; 32]>,
    entropy: Option<Arc<dyn EntropySource>>,
}

impl Drop for StaticKeyKms {
    fn drop(&mut self) {
        for kek in self.keys.values_mut() {
            kek.zeroize();
        }
    }
}

impl fmt::Debug for StaticKeyKms {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaticKeyKms")
            .field("active_key_id", &self.active_key_id)
            .field("key_count", &self.keys.len())
            .field("has_entropy", &self.entropy.is_some())
            .finish()
    }
}

impl StaticKeyKms {
    /// Creates a [`StaticKeyKms`] with one initial active 256-bit Key Encryption Key.
    ///
    /// Under `#![no_std]` builds, call [`Self::with_entropy`] before wrapping DEKs
    /// or [`KmsProvider::wrap_dek`] will fail closed.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::InvalidConfig`] if `active_key_id` is empty or exceeds
    /// [`MAX_KEY_ID_BYTES`].
    pub fn new(active_key_id: impl Into<String>, key: [u8; 32]) -> Result<Self, LsmCoreError> {
        let id = active_key_id.into();
        if id.is_empty() || id.len() > MAX_KEY_ID_BYTES {
            return Err(LsmCoreError::InvalidConfig(format!(
                "KMS key_id length must be in 1..={MAX_KEY_ID_BYTES}"
            )));
        }
        let mut keys = BTreeMap::new();
        keys.insert(id.clone(), key);
        Ok(Self {
            active_key_id: id,
            keys,
            entropy: default_entropy(),
        })
    }

    /// Configures the [`EntropySource`] used to mint 96-bit AES-GCM nonces during DEK wrapping.
    #[must_use]
    pub fn with_entropy(mut self, entropy: Arc<dyn EntropySource>) -> Self {
        self.entropy = Some(entropy);
        self
    }

    /// Registers an additional historical or rotated KEK so older objects remain readable,
    /// optionally making it the active key for new writes.
    ///
    /// # Errors
    /// Returns [`LsmCoreError::InvalidConfig`] if `key_id` is empty or exceeds
    /// [`MAX_KEY_ID_BYTES`].
    pub fn add_key(
        mut self,
        key_id: impl Into<String>,
        key: [u8; 32],
        make_active: bool,
    ) -> Result<Self, LsmCoreError> {
        let id = key_id.into();
        if id.is_empty() || id.len() > MAX_KEY_ID_BYTES {
            return Err(LsmCoreError::InvalidConfig(format!(
                "KMS key_id length must be in 1..={MAX_KEY_ID_BYTES}"
            )));
        }
        self.keys.insert(id.clone(), key);
        if make_active {
            self.active_key_id = id;
        }
        Ok(self)
    }
}

impl KmsProvider for StaticKeyKms {
    fn active_key_id(&self) -> &str {
        &self.active_key_id
    }

    fn wrap_dek(&self, key_id: &str, dek: &[u8; 32]) -> Result<Vec<u8>, LsmCoreError> {
        let kek = self
            .keys
            .get(key_id)
            .ok_or_else(|| LsmCoreError::Crypto(format!("unknown KMS key_id `{key_id}`")))?;
        let entropy = self.entropy.as_ref().ok_or_else(|| {
            LsmCoreError::Crypto(String::from(
                "no EntropySource configured on StaticKeyKms (required under no_std)",
            ))
        })?;
        let mut nonce_bytes = [0u8; 12];
        entropy.fill_bytes(&mut nonce_bytes)?;
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(kek));
        let ciphertext = cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: dek.as_slice(),
                    aad: key_id.as_bytes(),
                },
            )
            .map_err(|_| LsmCoreError::Crypto(String::from("DEK wrap failed")))?;
        let mut out = Vec::with_capacity(12 + ciphertext.len());
        out.extend_from_slice(&nonce_bytes);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    fn unwrap_dek(&self, key_id: &str, wrapped_dek: &[u8]) -> Result<[u8; 32], LsmCoreError> {
        if wrapped_dek.len() < 12 + 32 + 16 {
            return Err(LsmCoreError::Crypto(String::from(
                "wrapped DEK too short",
            )));
        }
        let kek = self
            .keys
            .get(key_id)
            .ok_or_else(|| LsmCoreError::Crypto(format!("unknown KMS key_id `{key_id}`")))?;
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(kek));
        let mut plain = cipher
            .decrypt(
                Nonce::from_slice(&wrapped_dek[..12]),
                Payload {
                    msg: &wrapped_dek[12..],
                    aad: key_id.as_bytes(),
                },
            )
            .map_err(|_| {
                LsmCoreError::Crypto(String::from("DEK unwrap authentication failed"))
            })?;
        let dek: [u8; 32] = match plain.as_slice().try_into() {
            Ok(arr) => arr,
            Err(_) => {
                plain.zeroize();
                return Err(LsmCoreError::Crypto(String::from(
                    "unwrapped DEK length mismatch",
                )));
            }
        };
        plain.zeroize();
        Ok(dek)
    }
}

/// Composable object-store payload pipeline applying optional compression and optional
/// client-side AES-256-GCM envelope encryption with key+epoch AAD authentication.
#[derive(Clone, Debug)]
pub struct EnvelopePipeline {
    compression: CompressionCodec,
    kms: Option<Arc<dyn KmsProvider>>,
    entropy: Option<Arc<dyn EntropySource>>,
}

impl Default for EnvelopePipeline {
    fn default() -> Self {
        Self {
            compression: CompressionCodec::Lz4,
            kms: None,
            entropy: default_entropy(),
        }
    }
}

impl EnvelopePipeline {
    /// Creates an [`EnvelopePipeline`] using `compression` and no encryption.
    #[must_use]
    pub fn new(compression: CompressionCodec) -> Self {
        Self {
            compression,
            kms: None,
            entropy: default_entropy(),
        }
    }

    /// Enables client-side AES-256-GCM envelope encryption using `kms`.
    #[must_use]
    pub fn with_kms(mut self, kms: Arc<dyn KmsProvider>) -> Self {
        self.kms = Some(kms);
        self
    }

    /// Configures the [`EntropySource`] used to generate per-object DEKs and nonces.
    ///
    /// Required when encrypting under `#![no_std]` builds; omitted encryption calls
    /// fail closed with [`LsmCoreError::Crypto`].
    #[must_use]
    pub fn with_entropy(mut self, entropy: Arc<dyn EntropySource>) -> Self {
        self.entropy = Some(entropy);
        self
    }

    /// Returns the configured compression codec.
    #[inline]
    #[must_use]
    pub const fn compression(&self) -> CompressionCodec {
        self.compression
    }

    /// Returns `true` if envelope encryption is enabled.
    #[inline]
    #[must_use]
    pub fn is_encrypted(&self) -> bool {
        self.kms.is_some()
    }

    /// Compresses, optionally envelope-encrypts (binding AAD to `aad_context` and `fence_epoch`),
    /// and frames `raw` with a CRC32C-protected v1 [`ENVELOPE_MAGIC`] envelope.
    ///
    /// # Errors
    /// Returns [`LsmCoreError`] on oversized payloads, compression failures, missing entropy
    /// under `#![no_std]`, or KMS/encryption errors.
    pub fn encode(
        &self,
        raw: &[u8],
        aad_context: &str,
        fence_epoch: u64,
    ) -> Result<Vec<u8>, LsmCoreError> {
        if raw.len() > MAX_ENVELOPE_RAW_BYTES {
            return Err(LsmCoreError::InvalidConfig(format!(
                "raw payload {} bytes exceeds MAX_ENVELOPE_RAW_BYTES ({MAX_ENVELOPE_RAW_BYTES})",
                raw.len()
            )));
        }

        let compressed = compress_bytes(self.compression, raw)?;
        let (cipher_id, key_id_bytes, wrapped_dek, data_nonce, payload) = match &self.kms {
            None => (CIPHER_NONE, Vec::new(), Vec::new(), [0u8; 12], compressed),
            Some(kms) => {
                let key_id = kms.active_key_id();
                if key_id.is_empty() || key_id.len() > MAX_KEY_ID_BYTES {
                    return Err(LsmCoreError::Crypto(String::from(
                        "active KMS key_id has invalid length",
                    )));
                }
                let entropy = self.entropy.as_ref().ok_or_else(|| {
                    LsmCoreError::Crypto(String::from(
                        "no EntropySource configured on EnvelopePipeline (required under no_std)",
                    ))
                })?;
                let mut dek = [0u8; 32];
                let mut nonce_bytes = [0u8; 12];
                if let Err(err) = entropy.fill_bytes(&mut dek) {
                    dek.zeroize();
                    return Err(err);
                }
                if let Err(err) = entropy.fill_bytes(&mut nonce_bytes) {
                    dek.zeroize();
                    return Err(err);
                }

                let wrapped = match kms.wrap_dek(key_id, &dek) {
                    Ok(w) => w,
                    Err(err) => {
                        dek.zeroize();
                        return Err(err);
                    }
                };
                if wrapped.len() > MAX_WRAPPED_DEK_BYTES {
                    dek.zeroize();
                    return Err(LsmCoreError::Crypto(format!(
                        "wrapped DEK {} bytes exceeds MAX_WRAPPED_DEK_BYTES ({MAX_WRAPPED_DEK_BYTES})",
                        wrapped.len()
                    )));
                }

                let aad = build_aad(aad_context, fence_epoch);
                let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&dek));
                let ciphertext_res = cipher.encrypt(
                    Nonce::from_slice(&nonce_bytes),
                    Payload {
                        msg: &compressed,
                        aad: aad.as_bytes(),
                    },
                );
                dek.zeroize();
                let ciphertext = ciphertext_res.map_err(|_| {
                    LsmCoreError::Crypto(String::from("AES-256-GCM encrypt failed"))
                })?;
                (
                    CIPHER_AES256_GCM,
                    key_id.as_bytes().to_vec(),
                    wrapped,
                    nonce_bytes,
                    ciphertext,
                )
            }
        };

        let mut out =
            Vec::with_capacity(36 + key_id_bytes.len() + wrapped_dek.len() + payload.len());
        out.extend_from_slice(&ENVELOPE_MAGIC);
        out.push(ENVELOPE_VERSION);
        out.push(self.compression.wire_id());
        out.push(cipher_id);
        out.push(0u8);
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&(key_id_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&(wrapped_dek.len() as u16).to_le_bytes());
        out.extend_from_slice(&data_nonce);
        out.extend_from_slice(&key_id_bytes);
        out.extend_from_slice(&wrapped_dek);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let checksum = crc32c(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Verifies CRC32C integrity, optionally decrypts & authenticates AAD via KMS,
    /// and decompresses a framed envelope back to its exact raw payload bytes.
    ///
    /// # Errors
    /// Returns [`LsmCoreError`] on corrupt framing, CRC mismatch, KMS/AAD failure, or
    /// decompression errors.
    pub fn decode(
        &self,
        framed: &[u8],
        aad_context: &str,
        fence_epoch: u64,
    ) -> Result<Vec<u8>, LsmCoreError> {
        if framed.len() < 36 {
            return Err(LsmCoreError::CorruptData(String::from(
                "envelope frame truncated",
            )));
        }
        if framed[0..4] != ENVELOPE_MAGIC {
            return Err(LsmCoreError::CorruptData(String::from(
                "invalid envelope magic",
            )));
        }
        if framed[4] != ENVELOPE_VERSION {
            return Err(LsmCoreError::CorruptData(format!(
                "unsupported envelope version {}",
                framed[4]
            )));
        }

        let stored_crc = u32::from_le_bytes([
            framed[framed.len() - 4],
            framed[framed.len() - 3],
            framed[framed.len() - 2],
            framed[framed.len() - 1],
        ]);
        let computed_crc = crc32c(&framed[..framed.len() - 4]);
        if stored_crc != computed_crc {
            return Err(LsmCoreError::CorruptData(format!(
                "envelope CRC32C mismatch: stored {stored_crc:#010x}, computed {computed_crc:#010x}"
            )));
        }

        let codec_id = framed[5];
        let cipher_id = framed[6];
        let raw_len = u32::from_le_bytes([framed[8], framed[9], framed[10], framed[11]]) as usize;
        if raw_len > MAX_ENVELOPE_RAW_BYTES {
            return Err(LsmCoreError::CorruptData(format!(
                "envelope raw_len {raw_len} exceeds MAX_ENVELOPE_RAW_BYTES"
            )));
        }
        let key_id_len = u16::from_le_bytes([framed[12], framed[13]]) as usize;
        let wrapped_len = u16::from_le_bytes([framed[14], framed[15]]) as usize;
        if key_id_len > MAX_KEY_ID_BYTES || wrapped_len > MAX_WRAPPED_DEK_BYTES {
            return Err(LsmCoreError::CorruptData(String::from(
                "envelope KMS metadata exceeds caps",
            )));
        }

        let data_nonce = &framed[16..28];
        let mut cursor = 28usize;
        let body_end = framed.len() - 4;
        if cursor
            .saturating_add(key_id_len)
            .saturating_add(wrapped_len)
            .saturating_add(4)
            > body_end
        {
            return Err(LsmCoreError::CorruptData(String::from(
                "envelope header extends past payload",
            )));
        }

        let key_id_slice = &framed[cursor..cursor + key_id_len];
        cursor += key_id_len;
        let wrapped_slice = &framed[cursor..cursor + wrapped_len];
        cursor += wrapped_len;
        let payload_len = u32::from_le_bytes([
            framed[cursor],
            framed[cursor + 1],
            framed[cursor + 2],
            framed[cursor + 3],
        ]) as usize;
        cursor += 4;
        if cursor.checked_add(payload_len) != Some(body_end) {
            return Err(LsmCoreError::CorruptData(String::from(
                "envelope payload_len mismatch",
            )));
        }
        let payload = &framed[cursor..body_end];

        let compressed = match cipher_id {
            CIPHER_NONE => payload.to_vec(),
            CIPHER_AES256_GCM => {
                let kms = self.kms.as_ref().ok_or_else(|| {
                    LsmCoreError::Crypto(String::from(
                        "object is encrypted but no KmsProvider is configured",
                    ))
                })?;
                let key_id = core::str::from_utf8(key_id_slice).map_err(|_| {
                    LsmCoreError::CorruptData(String::from("envelope key_id is invalid UTF-8"))
                })?;
                let mut dek = kms.unwrap_dek(key_id, wrapped_slice)?;
                let aad = build_aad(aad_context, fence_epoch);
                let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&dek));
                let plain_res = cipher.decrypt(
                    Nonce::from_slice(data_nonce),
                    Payload {
                        msg: payload,
                        aad: aad.as_bytes(),
                    },
                );
                dek.zeroize();
                plain_res.map_err(|_| {
                    LsmCoreError::Crypto(String::from(
                        "AES-256-GCM decryption or AAD authentication failed",
                    ))
                })?
            }
            other => {
                return Err(LsmCoreError::CorruptData(format!(
                    "unsupported envelope cipher_id {other}"
                )));
            }
        };

        decompress_bytes(codec_id, &compressed, raw_len)
    }
}

fn build_aad(aad_context: &str, fence_epoch: u64) -> String {
    format!("{aad_context}\0epoch={fence_epoch}")
}

fn compress_bytes(codec: CompressionCodec, raw: &[u8]) -> Result<Vec<u8>, LsmCoreError> {
    match codec {
        CompressionCodec::None => Ok(raw.to_vec()),
        CompressionCodec::Lz4 => Ok(lz4_flex::block::compress(raw)),
        #[cfg(feature = "zstd")]
        CompressionCodec::Zstd(level) => zstd::bulk::compress(raw, level.clamp(1, 19))
            .map_err(|err| LsmCoreError::Compression(format!("zstd compress failed: {err}"))),
    }
}

fn decompress_bytes(
    codec_id: u8,
    compressed: &[u8],
    expected_raw_len: usize,
) -> Result<Vec<u8>, LsmCoreError> {
    match codec_id {
        CODEC_NONE => {
            if compressed.len() != expected_raw_len {
                return Err(LsmCoreError::CorruptData(format!(
                    "uncompressed length {} != header raw_len {expected_raw_len}",
                    compressed.len()
                )));
            }
            Ok(compressed.to_vec())
        }
        CODEC_LZ4 => {
            let out = lz4_flex::block::decompress(compressed, expected_raw_len).map_err(|err| {
                LsmCoreError::Compression(format!("lz4 decompress failed: {err}"))
            })?;
            if out.len() != expected_raw_len {
                return Err(LsmCoreError::CorruptData(format!(
                    "lz4 output length {} != header raw_len {expected_raw_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        CODEC_ZSTD => {
            #[cfg(feature = "zstd")]
            {
                let out = zstd::bulk::decompress(compressed, expected_raw_len).map_err(|err| {
                    LsmCoreError::Compression(format!("zstd decompress failed: {err}"))
                })?;
                if out.len() != expected_raw_len {
                    return Err(LsmCoreError::CorruptData(format!(
                        "zstd output length {} != header raw_len {expected_raw_len}",
                        out.len()
                    )));
                }
                Ok(out)
            }
            #[cfg(not(feature = "zstd"))]
            {
                let _ = (compressed, expected_raw_len);
                Err(LsmCoreError::Compression(String::from(
                    "zstd payload encountered but `zstd` feature is not enabled",
                )))
            }
        }
        other => Err(LsmCoreError::CorruptData(format!(
            "unsupported compression codec_id {other}"
        ))),
    }
}
