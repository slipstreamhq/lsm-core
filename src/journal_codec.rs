//! Pure `#![no_std]` + `alloc` binary key/value codecs for compacted actor journals,
//! tag secondary indexes, entity snapshots, and projection offsets stored inside
//! [`crate::LsmEngine`] / [`crate::sstable`].
//!
//! ## Key Namespace Layout (Strictly Prefix-Isolated, Order-Preserving)
//!
//! Every logical namespace starts with a distinct 1-byte tag, followed by an
//! order-preserving NUL-escaped UTF-8 identifier terminated by `[0x00, 0x00]`:
//! - `0x01 || escape(entity_id) || 0x00 0x00 || seq_nr_be8` — Event record
//! - `0x02 || escape(entity_id) || 0x00 0x00` — Entity metadata (`last_seq_nr`, `deleted_to`)
//! - `0x03 || escape(tag)       || 0x00 0x00 || ordinal_be8` — Tag secondary index entry
//! - `0x04 || escape(entity_id) || 0x00 0x00` — Latest entity snapshot
//! - `0x05 || escape(proj_name) || 0x00 0x00` — Projection offset checkpoint

use alloc::{format, string::String, vec::Vec};

use crate::{
    error::LsmCoreError,
    sstable::{MAX_KV_KEY_BYTES, MAX_KV_VALUE_BYTES, prefix_upper_bound},
};

/// Namespace byte prefix for entity event records (`(entity_id, seq_nr)`).
pub const NS_JOURNAL_EVENT: u8 = 0x01;

/// Namespace byte prefix for entity metadata (`last_seq_nr`, `deleted_to`).
pub const NS_JOURNAL_META: u8 = 0x02;

/// Namespace byte prefix for `eventsByTag` secondary index entries (`(tag, ordinal)`).
pub const NS_JOURNAL_TAG: u8 = 0x03;

/// Namespace byte prefix for latest entity snapshot records.
pub const NS_JOURNAL_SNAPSHOT: u8 = 0x04;

/// Namespace byte prefix for projection offset records.
pub const NS_JOURNAL_OFFSET: u8 = 0x05;

/// Binary format version byte for journal value payloads.
pub const JOURNAL_VALUE_VERSION: u8 = 1;

/// Hard ceiling on UTF-8 byte length of an entity identifier.
pub const MAX_JOURNAL_ENTITY_ID_BYTES: usize = 512;

/// Hard ceiling on UTF-8 byte length of a single event tag.
pub const MAX_JOURNAL_TAG_BYTES: usize = 256;

/// Hard ceiling on the number of tags attached to a single event.
pub const MAX_JOURNAL_TAGS_PER_EVENT: usize = 64;

/// Hard ceiling on UTF-8 byte length of a projection name.
pub const MAX_JOURNAL_PROJECTION_NAME_BYTES: usize = 256;

/// Decoded persisted event record stored in [`crate::LsmJournal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalEventRecord {
    /// Owning entity identifier.
    pub entity_id: String,
    /// Monotonic 1-based entity sequence number.
    pub seq_nr: u64,
    /// Persistence timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Optional event tags for `eventsByTag` projection queries.
    pub tags: Vec<String>,
    /// Raw encoded event bytes.
    pub payload: Vec<u8>,
}

/// Durable per-entity metadata persisted atomically with every append, delete-to, or snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntityMetaRecord {
    /// Highest committed sequence number for this entity (`0` if never written).
    pub last_seq_nr: u64,
    /// Highest durable `delete_events_to` retention watermark (`0` if never deleted).
    pub deleted_to: u64,
}

/// Latest persisted snapshot payload for an entity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalSnapshotRecord {
    /// Entity sequence number reflected by this snapshot.
    pub seq_nr: u64,
    /// Snapshot creation timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Raw encoded snapshot bytes.
    pub payload: Vec<u8>,
}

/// Monotonic cursor returned by `eventsByTag` queries and persisted by projection offset stores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JournalProjectionOffset {
    /// Logical segment / partition cursor component (`0` for LSM tag-index ordinals).
    pub segment_id: u64,
    /// Monotonic ordinal position within `segment_id`.
    pub position: u64,
}

impl JournalProjectionOffset {
    /// Constructs a [`JournalProjectionOffset`] from `(segment_id, position)`.
    #[inline]
    #[must_use]
    pub const fn new(segment_id: u64, position: u64) -> Self {
        Self {
            segment_id,
            position,
        }
    }
}

/// Validates a non-empty bounded UTF-8 identifier.
fn validate_ident(label: &str, value: &str, max_bytes: usize) -> Result<(), LsmCoreError> {
    if value.is_empty() {
        return Err(LsmCoreError::InvalidConfig(format!(
            "{label} must not be empty"
        )));
    }
    if value.len() > max_bytes {
        return Err(LsmCoreError::InvalidConfig(format!(
            "{label} length {} exceeds max {max_bytes}",
            value.len()
        )));
    }
    Ok(())
}

/// Appends an order-preserving NUL-escaped byte segment terminated by `[0x00, 0x00]`.
///
/// Every `0x00` in `bytes` is encoded as `[0x00, 0x01]`, while all non-zero bytes are
/// copied verbatim. Because `0x00 0x00 < 0x00 0x01 < 0x01..=0xFF`, unsigned bytewise
/// lexicographic ordering is preserved and no segment can be a prefix of another.
pub fn encode_escaped_segment(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        if b == 0x00 {
            out.push(0x00);
            out.push(0x01);
        } else {
            out.push(b);
        }
    }
    out.push(0x00);
    out.push(0x00);
}

/// Decodes an order-preserving NUL-escaped segment produced by [`encode_escaped_segment`],
/// returning `(unescaped_bytes, remaining_slice)`.
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on unterminated or invalid escape sequences.
pub fn decode_escaped_segment(bytes: &[u8]) -> Result<(Vec<u8>, &[u8]), LsmCoreError> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == 0x00 {
            let next = *bytes.get(i + 1).ok_or_else(|| {
                LsmCoreError::CorruptData(String::from("truncated escaped key segment"))
            })?;
            match next {
                0x00 => return Ok((out, &bytes[i + 2..])),
                0x01 => {
                    out.push(0x00);
                    i += 2;
                }
                _ => {
                    return Err(LsmCoreError::CorruptData(String::from(
                        "invalid escape byte in journal key segment",
                    )));
                }
            }
        } else {
            out.push(b);
            i += 1;
        }
    }
    Err(LsmCoreError::CorruptData(String::from(
        "unterminated escaped journal key segment",
    )))
}

fn check_key_len(key: &[u8]) -> Result<(), LsmCoreError> {
    if key.len() > MAX_KV_KEY_BYTES {
        return Err(LsmCoreError::InvalidConfig(format!(
            "encoded journal key length {} exceeds max {MAX_KV_KEY_BYTES}",
            key.len()
        )));
    }
    Ok(())
}

/// Encodes the prefix `[NS_JOURNAL_EVENT] || escape(entity_id) || [0x00, 0x00]`.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `entity_id` is empty or exceeds bounds.
pub fn encode_event_prefix(entity_id: &str) -> Result<Vec<u8>, LsmCoreError> {
    validate_ident("entity_id", entity_id, MAX_JOURNAL_ENTITY_ID_BYTES)?;
    let mut key = Vec::with_capacity(entity_id.len() + 4);
    key.push(NS_JOURNAL_EVENT);
    encode_escaped_segment(entity_id.as_bytes(), &mut key);
    check_key_len(&key)?;
    Ok(key)
}

/// Encodes the exclusive upper bound for all event keys belonging to `entity_id`.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `entity_id` is invalid.
pub fn encode_event_prefix_end(entity_id: &str) -> Result<Vec<u8>, LsmCoreError> {
    let prefix = encode_event_prefix(entity_id)?;
    prefix_upper_bound(&prefix).ok_or_else(|| {
        LsmCoreError::InvalidConfig(String::from("cannot compute event prefix upper bound"))
    })
}

/// Encodes the composite event key `(entity_id, seq_nr)` in ascending `(entity_id, seq_nr)` order.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `entity_id` is invalid or exceeds key bounds.
pub fn encode_event_key(entity_id: &str, seq_nr: u64) -> Result<Vec<u8>, LsmCoreError> {
    validate_ident("entity_id", entity_id, MAX_JOURNAL_ENTITY_ID_BYTES)?;
    let mut key = Vec::with_capacity(entity_id.len() + 12);
    key.push(NS_JOURNAL_EVENT);
    encode_escaped_segment(entity_id.as_bytes(), &mut key);
    key.extend_from_slice(&seq_nr.to_be_bytes());
    check_key_len(&key)?;
    Ok(key)
}

/// Decodes a composite event key into `(entity_id, seq_nr)`.
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on namespace mismatch, bad escaping, UTF-8 error, or wrong tail.
pub fn decode_event_key(key: &[u8]) -> Result<(String, u64), LsmCoreError> {
    if key.first().copied() != Some(NS_JOURNAL_EVENT) {
        return Err(LsmCoreError::CorruptData(String::from(
            "invalid event key namespace",
        )));
    }
    let (raw_id, tail) = decode_escaped_segment(&key[1..])?;
    if tail.len() != 8 {
        return Err(LsmCoreError::CorruptData(String::from(
            "event key sequence suffix length != 8",
        )));
    }
    let entity_id = String::from_utf8(raw_id)
        .map_err(|_| LsmCoreError::CorruptData(String::from("non-utf8 entity_id in event key")))?;
    if entity_id.is_empty() || entity_id.len() > MAX_JOURNAL_ENTITY_ID_BYTES {
        return Err(LsmCoreError::CorruptData(String::from(
            "entity_id length out of bounds in event key",
        )));
    }
    let seq_nr = u64::from_be_bytes([
        tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
    ]);
    Ok((entity_id, seq_nr))
}

/// Encodes the entity metadata point-lookup key `[NS_JOURNAL_META] || escape(entity_id) || [0,0]`.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `entity_id` is invalid.
pub fn encode_meta_key(entity_id: &str) -> Result<Vec<u8>, LsmCoreError> {
    validate_ident("entity_id", entity_id, MAX_JOURNAL_ENTITY_ID_BYTES)?;
    let mut key = Vec::with_capacity(entity_id.len() + 4);
    key.push(NS_JOURNAL_META);
    encode_escaped_segment(entity_id.as_bytes(), &mut key);
    check_key_len(&key)?;
    Ok(key)
}

/// Encodes the prefix `[NS_JOURNAL_TAG] || escape(tag) || [0,0]`.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `tag` is invalid.
pub fn encode_tag_prefix(tag: &str) -> Result<Vec<u8>, LsmCoreError> {
    validate_ident("tag", tag, MAX_JOURNAL_TAG_BYTES)?;
    let mut key = Vec::with_capacity(tag.len() + 4);
    key.push(NS_JOURNAL_TAG);
    encode_escaped_segment(tag.as_bytes(), &mut key);
    check_key_len(&key)?;
    Ok(key)
}

/// Encodes the exclusive upper bound for all tag index keys matching `tag`.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `tag` is invalid.
pub fn encode_tag_prefix_end(tag: &str) -> Result<Vec<u8>, LsmCoreError> {
    let prefix = encode_tag_prefix(tag)?;
    prefix_upper_bound(&prefix).ok_or_else(|| {
        LsmCoreError::InvalidConfig(String::from("cannot compute tag prefix upper bound"))
    })
}

/// Encodes the secondary tag-index key `(tag, ordinal)` in ascending ordinal order.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `tag` is invalid.
pub fn encode_tag_key(tag: &str, ordinal: u64) -> Result<Vec<u8>, LsmCoreError> {
    validate_ident("tag", tag, MAX_JOURNAL_TAG_BYTES)?;
    let mut key = Vec::with_capacity(tag.len() + 12);
    key.push(NS_JOURNAL_TAG);
    encode_escaped_segment(tag.as_bytes(), &mut key);
    key.extend_from_slice(&ordinal.to_be_bytes());
    check_key_len(&key)?;
    Ok(key)
}

/// Decodes a secondary tag-index key into `(tag, ordinal)`.
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on invalid namespace, escaping, UTF-8, or suffix length.
pub fn decode_tag_key(key: &[u8]) -> Result<(String, u64), LsmCoreError> {
    if key.first().copied() != Some(NS_JOURNAL_TAG) {
        return Err(LsmCoreError::CorruptData(String::from(
            "invalid tag key namespace",
        )));
    }
    let (raw_tag, tail) = decode_escaped_segment(&key[1..])?;
    if tail.len() != 8 {
        return Err(LsmCoreError::CorruptData(String::from(
            "tag key ordinal suffix length != 8",
        )));
    }
    let tag = String::from_utf8(raw_tag)
        .map_err(|_| LsmCoreError::CorruptData(String::from("non-utf8 tag in tag key")))?;
    if tag.is_empty() || tag.len() > MAX_JOURNAL_TAG_BYTES {
        return Err(LsmCoreError::CorruptData(String::from(
            "tag length out of bounds in tag key",
        )));
    }
    let ordinal = u64::from_be_bytes([
        tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
    ]);
    Ok((tag, ordinal))
}

/// Encodes the latest-snapshot point-lookup key for `entity_id`.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `entity_id` is invalid.
pub fn encode_snapshot_key(entity_id: &str) -> Result<Vec<u8>, LsmCoreError> {
    validate_ident("entity_id", entity_id, MAX_JOURNAL_ENTITY_ID_BYTES)?;
    let mut key = Vec::with_capacity(entity_id.len() + 4);
    key.push(NS_JOURNAL_SNAPSHOT);
    encode_escaped_segment(entity_id.as_bytes(), &mut key);
    check_key_len(&key)?;
    Ok(key)
}

/// Encodes the projection-offset point-lookup key for `projection_name`.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if `projection_name` is invalid.
pub fn encode_offset_key(projection_name: &str) -> Result<Vec<u8>, LsmCoreError> {
    validate_ident(
        "projection_name",
        projection_name,
        MAX_JOURNAL_PROJECTION_NAME_BYTES,
    )?;
    let mut key = Vec::with_capacity(projection_name.len() + 4);
    key.push(NS_JOURNAL_OFFSET);
    encode_escaped_segment(projection_name.as_bytes(), &mut key);
    check_key_len(&key)?;
    Ok(key)
}

/// Encodes the value bytes for an event record (`NS_JOURNAL_EVENT`).
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if tags or total value size exceed bounds.
pub fn encode_event_value(
    timestamp_ns: u64,
    tags: &[String],
    payload: &[u8],
) -> Result<Vec<u8>, LsmCoreError> {
    if tags.len() > MAX_JOURNAL_TAGS_PER_EVENT {
        return Err(LsmCoreError::InvalidConfig(format!(
            "event tag count {} exceeds max {MAX_JOURNAL_TAGS_PER_EVENT}",
            tags.len()
        )));
    }
    let mut tag_bytes = 0usize;
    for t in tags {
        validate_ident("tag", t, MAX_JOURNAL_TAG_BYTES)?;
        tag_bytes = tag_bytes.saturating_add(4 + t.len());
    }
    let total = 1usize
        .saturating_add(8)
        .saturating_add(4)
        .saturating_add(tag_bytes)
        .saturating_add(4)
        .saturating_add(payload.len());
    if total > MAX_KV_VALUE_BYTES {
        return Err(LsmCoreError::InvalidConfig(format!(
            "encoded event value {total} exceeds max {MAX_KV_VALUE_BYTES}"
        )));
    }
    let mut out = Vec::with_capacity(total);
    out.push(JOURNAL_VALUE_VERSION);
    out.extend_from_slice(&timestamp_ns.to_le_bytes());
    out.extend_from_slice(&(tags.len() as u32).to_le_bytes());
    for t in tags {
        out.extend_from_slice(&(t.len() as u32).to_le_bytes());
        out.extend_from_slice(t.as_bytes());
    }
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Decodes an event value byte slice given its already-decoded `(entity_id, seq_nr)`.
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on version mismatch, truncation, bad UTF-8, or trailing bytes.
pub fn decode_event_value(
    entity_id: String,
    seq_nr: u64,
    bytes: &[u8],
) -> Result<JournalEventRecord, LsmCoreError> {
    let mut cur = 0usize;
    let ver = read_u8(bytes, &mut cur)?;
    if ver != JOURNAL_VALUE_VERSION {
        return Err(LsmCoreError::CorruptData(format!(
            "unsupported journal event value version {ver}"
        )));
    }
    let timestamp_ns = read_u64(bytes, &mut cur)?;
    let tags = read_tags(bytes, &mut cur)?;
    let payload = read_blob(bytes, &mut cur)?;
    if cur != bytes.len() {
        return Err(LsmCoreError::CorruptData(String::from(
            "trailing bytes in journal event value",
        )));
    }
    Ok(JournalEventRecord {
        entity_id,
        seq_nr,
        timestamp_ns,
        tags,
        payload,
    })
}

/// Encodes an [`EntityMetaRecord`] into a fixed 17-byte payload.
#[must_use]
pub fn encode_meta_value(meta: EntityMetaRecord) -> [u8; 17] {
    let mut buf = [0u8; 17];
    buf[0] = JOURNAL_VALUE_VERSION;
    buf[1..9].copy_from_slice(&meta.last_seq_nr.to_le_bytes());
    buf[9..17].copy_from_slice(&meta.deleted_to.to_le_bytes());
    buf
}

/// Decodes a 17-byte [`EntityMetaRecord`] payload.
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on wrong length or unsupported version byte.
pub fn decode_meta_value(bytes: &[u8]) -> Result<EntityMetaRecord, LsmCoreError> {
    if bytes.len() != 17 {
        return Err(LsmCoreError::CorruptData(format!(
            "journal entity metadata length {} != 17",
            bytes.len()
        )));
    }
    if bytes[0] != JOURNAL_VALUE_VERSION {
        return Err(LsmCoreError::CorruptData(format!(
            "unsupported journal entity metadata version {}",
            bytes[0]
        )));
    }
    let last_seq_nr = u64::from_le_bytes([
        bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8],
    ]);
    let deleted_to = u64::from_le_bytes([
        bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15], bytes[16],
    ]);
    Ok(EntityMetaRecord {
        last_seq_nr,
        deleted_to,
    })
}

/// Encodes a tag secondary-index value (`NS_JOURNAL_TAG`) storing the full event envelope.
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if identifiers, tags, or payload exceed bounds.
pub fn encode_tag_value(
    entity_id: &str,
    seq_nr: u64,
    timestamp_ns: u64,
    tags: &[String],
    payload: &[u8],
) -> Result<Vec<u8>, LsmCoreError> {
    validate_ident("entity_id", entity_id, MAX_JOURNAL_ENTITY_ID_BYTES)?;
    if tags.len() > MAX_JOURNAL_TAGS_PER_EVENT {
        return Err(LsmCoreError::InvalidConfig(format!(
            "event tag count {} exceeds max {MAX_JOURNAL_TAGS_PER_EVENT}",
            tags.len()
        )));
    }
    let mut tag_bytes = 0usize;
    for t in tags {
        validate_ident("tag", t, MAX_JOURNAL_TAG_BYTES)?;
        tag_bytes = tag_bytes.saturating_add(4 + t.len());
    }
    let total = 1usize
        .saturating_add(8)
        .saturating_add(8)
        .saturating_add(4)
        .saturating_add(entity_id.len())
        .saturating_add(4)
        .saturating_add(tag_bytes)
        .saturating_add(4)
        .saturating_add(payload.len());
    if total > MAX_KV_VALUE_BYTES {
        return Err(LsmCoreError::InvalidConfig(format!(
            "encoded tag value {total} exceeds max {MAX_KV_VALUE_BYTES}"
        )));
    }
    let mut out = Vec::with_capacity(total);
    out.push(JOURNAL_VALUE_VERSION);
    out.extend_from_slice(&seq_nr.to_le_bytes());
    out.extend_from_slice(&timestamp_ns.to_le_bytes());
    out.extend_from_slice(&(entity_id.len() as u32).to_le_bytes());
    out.extend_from_slice(entity_id.as_bytes());
    out.extend_from_slice(&(tags.len() as u32).to_le_bytes());
    for t in tags {
        out.extend_from_slice(&(t.len() as u32).to_le_bytes());
        out.extend_from_slice(t.as_bytes());
    }
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Decodes a tag secondary-index value into a [`JournalEventRecord`].
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on version mismatch, truncation, bad UTF-8, or trailing bytes.
pub fn decode_tag_value(bytes: &[u8]) -> Result<JournalEventRecord, LsmCoreError> {
    let mut cur = 0usize;
    let ver = read_u8(bytes, &mut cur)?;
    if ver != JOURNAL_VALUE_VERSION {
        return Err(LsmCoreError::CorruptData(format!(
            "unsupported journal tag value version {ver}"
        )));
    }
    let seq_nr = read_u64(bytes, &mut cur)?;
    let timestamp_ns = read_u64(bytes, &mut cur)?;
    let entity_id = read_str(bytes, &mut cur, MAX_JOURNAL_ENTITY_ID_BYTES)?;
    if entity_id.is_empty() {
        return Err(LsmCoreError::CorruptData(String::from(
            "empty entity_id in tag value",
        )));
    }
    let tags = read_tags(bytes, &mut cur)?;
    let payload = read_blob(bytes, &mut cur)?;
    if cur != bytes.len() {
        return Err(LsmCoreError::CorruptData(String::from(
            "trailing bytes in journal tag value",
        )));
    }
    Ok(JournalEventRecord {
        entity_id,
        seq_nr,
        timestamp_ns,
        tags,
        payload,
    })
}

/// Encodes a snapshot value (`NS_JOURNAL_SNAPSHOT`).
///
/// # Errors
/// Returns [`LsmCoreError::InvalidConfig`] if the encoded value exceeds [`MAX_KV_VALUE_BYTES`].
pub fn encode_snapshot_value(
    seq_nr: u64,
    timestamp_ns: u64,
    payload: &[u8],
) -> Result<Vec<u8>, LsmCoreError> {
    let total = 1usize
        .saturating_add(8)
        .saturating_add(8)
        .saturating_add(4)
        .saturating_add(payload.len());
    if total > MAX_KV_VALUE_BYTES {
        return Err(LsmCoreError::InvalidConfig(format!(
            "encoded snapshot value {total} exceeds max {MAX_KV_VALUE_BYTES}"
        )));
    }
    let mut out = Vec::with_capacity(total);
    out.push(JOURNAL_VALUE_VERSION);
    out.extend_from_slice(&seq_nr.to_le_bytes());
    out.extend_from_slice(&timestamp_ns.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Decodes a snapshot value (`NS_JOURNAL_SNAPSHOT`).
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on version mismatch, truncation, or trailing bytes.
pub fn decode_snapshot_value(bytes: &[u8]) -> Result<JournalSnapshotRecord, LsmCoreError> {
    let mut cur = 0usize;
    let ver = read_u8(bytes, &mut cur)?;
    if ver != JOURNAL_VALUE_VERSION {
        return Err(LsmCoreError::CorruptData(format!(
            "unsupported journal snapshot version {ver}"
        )));
    }
    let seq_nr = read_u64(bytes, &mut cur)?;
    let timestamp_ns = read_u64(bytes, &mut cur)?;
    let payload = read_blob(bytes, &mut cur)?;
    if cur != bytes.len() {
        return Err(LsmCoreError::CorruptData(String::from(
            "trailing bytes in journal snapshot value",
        )));
    }
    Ok(JournalSnapshotRecord {
        seq_nr,
        timestamp_ns,
        payload,
    })
}

/// Encodes a [`JournalProjectionOffset`] into a fixed 17-byte payload.
#[must_use]
pub fn encode_offset_value(offset: JournalProjectionOffset) -> [u8; 17] {
    let mut buf = [0u8; 17];
    buf[0] = JOURNAL_VALUE_VERSION;
    buf[1..9].copy_from_slice(&offset.segment_id.to_le_bytes());
    buf[9..17].copy_from_slice(&offset.position.to_le_bytes());
    buf
}

/// Decodes a 17-byte [`JournalProjectionOffset`] payload.
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on wrong length or unsupported version byte.
pub fn decode_offset_value(bytes: &[u8]) -> Result<JournalProjectionOffset, LsmCoreError> {
    if bytes.len() != 17 {
        return Err(LsmCoreError::CorruptData(format!(
            "journal offset value length {} != 17",
            bytes.len()
        )));
    }
    if bytes[0] != JOURNAL_VALUE_VERSION {
        return Err(LsmCoreError::CorruptData(format!(
            "unsupported journal offset version {}",
            bytes[0]
        )));
    }
    let segment_id = u64::from_le_bytes([
        bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8],
    ]);
    let position = u64::from_le_bytes([
        bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15], bytes[16],
    ]);
    Ok(JournalProjectionOffset {
        segment_id,
        position,
    })
}

/// Encodes a [`JournalProjectionOffset`] into a 21-byte CRC32C-verified standalone offset blob.
#[must_use]
pub fn encode_offset_blob(offset: JournalProjectionOffset) -> [u8; 21] {
    let val = encode_offset_value(offset);
    let crc = crate::crc32c(&val);
    let mut out = [0u8; 21];
    out[0..17].copy_from_slice(&val);
    out[17..21].copy_from_slice(&crc.to_le_bytes());
    out
}

/// Decodes and CRC32C-verifies a 21-byte standalone projection offset blob.
///
/// # Errors
/// Returns [`LsmCoreError::CorruptData`] on wrong length, CRC32C mismatch, or invalid version.
pub fn decode_offset_blob(bytes: &[u8]) -> Result<JournalProjectionOffset, LsmCoreError> {
    if bytes.len() != 21 {
        return Err(LsmCoreError::CorruptData(format!(
            "journal offset blob length {} != 21",
            bytes.len()
        )));
    }
    let stored_crc = u32::from_le_bytes([bytes[17], bytes[18], bytes[19], bytes[20]]);
    let computed = crate::crc32c(&bytes[0..17]);
    if stored_crc != computed {
        return Err(LsmCoreError::CorruptData(format!(
            "journal offset CRC32C mismatch: stored {stored_crc:#010x}, computed {computed:#010x}"
        )));
    }
    decode_offset_value(&bytes[0..17])
}

fn read_u8(bytes: &[u8], cur: &mut usize) -> Result<u8, LsmCoreError> {
    let v = *bytes
        .get(*cur)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("unexpected EOF reading u8")))?;
    *cur += 1;
    Ok(v)
}

fn read_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, LsmCoreError> {
    let end = cur
        .checked_add(4)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("cursor overflow reading u32")))?;
    let s = bytes
        .get(*cur..end)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("unexpected EOF reading u32")))?;
    *cur = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], cur: &mut usize) -> Result<u64, LsmCoreError> {
    let end = cur
        .checked_add(8)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("cursor overflow reading u64")))?;
    let s = bytes
        .get(*cur..end)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("unexpected EOF reading u64")))?;
    *cur = end;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_str(bytes: &[u8], cur: &mut usize, max_len: usize) -> Result<String, LsmCoreError> {
    let len = read_u32(bytes, cur)? as usize;
    if len > max_len {
        return Err(LsmCoreError::CorruptData(format!(
            "string length {len} exceeds max {max_len}"
        )));
    }
    let end = cur
        .checked_add(len)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("cursor overflow reading str")))?;
    let s = bytes
        .get(*cur..end)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("unexpected EOF reading str")))?;
    *cur = end;
    let text = core::str::from_utf8(s)
        .map_err(|_| LsmCoreError::CorruptData(String::from("invalid utf8 in journal string")))?;
    Ok(String::from(text))
}

fn read_tags(bytes: &[u8], cur: &mut usize) -> Result<Vec<String>, LsmCoreError> {
    let count = read_u32(bytes, cur)? as usize;
    if count > MAX_JOURNAL_TAGS_PER_EVENT || count.saturating_mul(4) > bytes.len().saturating_sub(*cur) {
        return Err(LsmCoreError::CorruptData(String::from(
            "journal tag count out of bounds",
        )));
    }
    let mut tags = Vec::with_capacity(count);
    for _ in 0..count {
        let tag = read_str(bytes, cur, MAX_JOURNAL_TAG_BYTES)?;
        if tag.is_empty() {
            return Err(LsmCoreError::CorruptData(String::from(
                "empty tag in journal event",
            )));
        }
        tags.push(tag);
    }
    Ok(tags)
}

fn read_blob(bytes: &[u8], cur: &mut usize) -> Result<Vec<u8>, LsmCoreError> {
    let len = read_u32(bytes, cur)? as usize;
    if len > MAX_KV_VALUE_BYTES {
        return Err(LsmCoreError::CorruptData(format!(
            "journal blob length {len} exceeds max {MAX_KV_VALUE_BYTES}"
        )));
    }
    let end = cur
        .checked_add(len)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("cursor overflow reading blob")))?;
    let s = bytes
        .get(*cur..end)
        .ok_or_else(|| LsmCoreError::CorruptData(String::from("unexpected EOF reading blob")))?;
    *cur = end;
    Ok(s.to_vec())
}
