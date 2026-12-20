//! Provenance: written in this repository (packet MEM-1, 2026-12-18). The
//! BM25 values are the vendor's own defaults of `qdrant-edge` 0.9.0
//! (`EdgeBm25Config::default`: k 1.2, b 0.75, average length 256); they are
//! written out here so the configuration digest names them and a change of
//! either side shows. They are not tuned: there is no data to tune on, and
//! tuning on test data is not allowed (ONE_MIND.md rule R3).
//!
//! The identity of a shard directory: which schema it was made under and the
//! digest of the configuration it was made with. Reopening under another
//! schema or configuration is refused, naming both. The record is a plain
//! text file read by a strict hand-written reader; no JSON.

// Without the `edge` feature the store that calls the rest of this file does not
// exist; the unit tests below still call it, so it is checked in both builds.
#![cfg_attr(not(feature = "edge"), allow(dead_code))]

use om_ir::harness::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::Path;

/// Version of this crate's layout in the shard: payload keys, id derivation,
/// digests and the identity file. Bump it when any of them changes.
pub const SCHEMA_VERSION: u32 = 1;

/// The engine version the crate is pinned to (`qdrant-edge = "=0.9.0"`). A
/// test reads `Cargo.toml` and fails if the two differ.
pub const ENGINE_VERSION: &str = "0.9.0";

/// File name of the identity record, inside the directory given to `open`.
pub const IDENTITY_FILE: &str = "om-memory.identity";

/// Directory of the engine's shard, inside the directory given to `open`.
pub const SHARD_DIR: &str = "shard";

/// Name of the one sparse vector field every point carries (its BM25 terms).
pub const TEXT_VECTOR: &str = "text";

/// BM25 term-frequency saturation.
pub(crate) const BM25_K: f64 = 1.2;
/// BM25 length normalization.
pub(crate) const BM25_B: f64 = 0.75;
/// BM25 expected document length, in tokens.
pub(crate) const BM25_AVG_LEN: f64 = 256.0;
/// Language of the stemmer and the stopword list.
pub(crate) const LANGUAGE: &str = "english";

/// Hashed first in the configuration digest; it names the scheme.
const CONFIG_SCHEME: &str = "om-memory-config-v1";
/// First line of the identity file.
const IDENTITY_MAGIC: &str = "om-memory-identity";

/// The configuration, in words, exactly as hashed. It names the engine
/// version, the one sparse field and its inverse-document-frequency modifier,
/// the BM25 numbers, the tokenizer settings and where the payload lives.
pub fn config_description() -> String {
    format!(
        "{CONFIG_SCHEME}\n\
         schema={SCHEMA_VERSION}\n\
         engine=qdrant-edge {ENGINE_VERSION}\n\
         field={TEXT_VECTOR} kind=sparse modifier=idf\n\
         bm25 k={BM25_K:?} b={BM25_B:?} avg_len={BM25_AVG_LEN:?}\n\
         tokenizer=word language={LANGUAGE} lowercase=true ascii_folding=false stemmer=language-default stopwords=language-default min_token_len=unset max_token_len=unset\n\
         payload_memory=cold\n\
         id=content-digest-prefix-16\n"
    )
}

/// The identity of a shard directory.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Identity {
    /// Schema version the directory was made under.
    pub schema: u32,
    /// SHA-256 of [`config_description`] as it was when the directory was made.
    pub config_digest: Digest32,
}

impl Identity {
    /// The identity this build writes and accepts.
    pub fn current() -> Identity {
        Identity {
            schema: SCHEMA_VERSION,
            config_digest: Digest32(Sha256::digest(config_description().as_bytes()).into()),
        }
    }

    /// The identity file's bytes.
    pub(crate) fn encode(&self) -> String {
        format!(
            "{IDENTITY_MAGIC}\nschema={}\nconfig_digest={}\n",
            self.schema, self.config_digest
        )
    }

    /// Reads an identity file's text. Refuses any text that is not exactly the
    /// three lines `encode` writes.
    pub(crate) fn decode(text: &str, site: &str) -> Result<Identity, OmError> {
        let bad = |what: &str| {
            OmError::Refused(format!(
                "{site}: the identity record is malformed: {what} (file={IDENTITY_FILE})"
            ))
        };
        let mut lines = text.split('\n');
        if lines.next() != Some(IDENTITY_MAGIC) {
            return Err(bad("the first line is not the magic"));
        }
        let schema = lines
            .next()
            .and_then(|l| l.strip_prefix("schema="))
            .ok_or_else(|| bad("no schema line"))?;
        let schema: u32 = schema
            .parse()
            .map_err(|_| bad("the schema is not a number"))?;
        let digest = lines
            .next()
            .and_then(|l| l.strip_prefix("config_digest="))
            .ok_or_else(|| bad("no config_digest line"))?;
        let config_digest =
            parse_hex32(digest).ok_or_else(|| bad("the digest is not 64 hex digits"))?;
        if lines.next() != Some("") || lines.next().is_some() {
            return Err(bad("text after the digest line"));
        }
        Ok(Identity {
            schema,
            config_digest,
        })
    }

    /// Reads the record at `dir`/[`IDENTITY_FILE`]; `Ok(None)` when there is
    /// none.
    pub(crate) fn read(dir: &Path, site: &str) -> Result<Option<Identity>, OmError> {
        let path = dir.join(IDENTITY_FILE);
        match std::fs::read_to_string(&path) {
            Ok(text) => Identity::decode(&text, site).map(Some),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(OmError::Refused(format!(
                "{site}: the identity record cannot be read: {e} (file={IDENTITY_FILE})"
            ))),
        }
    }

    /// Writes the record to `dir`/[`IDENTITY_FILE`]: a temporary file, synced,
    /// then renamed, so a crash leaves the old record or the new one.
    pub(crate) fn write(&self, dir: &Path, site: &str) -> Result<(), OmError> {
        use std::io::Write;
        let fail = |e: std::io::Error| {
            OmError::Refused(format!(
                "{site}: the identity record cannot be written: {e} (file={IDENTITY_FILE})"
            ))
        };
        let tmp = dir.join(format!("{IDENTITY_FILE}.tmp"));
        let mut file = std::fs::File::create(&tmp).map_err(fail)?;
        file.write_all(self.encode().as_bytes()).map_err(fail)?;
        file.sync_all().map_err(fail)?;
        drop(file);
        std::fs::rename(&tmp, dir.join(IDENTITY_FILE)).map_err(fail)
    }
}

impl fmt::Display for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "schema={} config={}", self.schema, self.config_digest)
    }
}

impl fmt::Debug for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Identity({self})")
    }
}

/// 64 lowercase hex digits to a digest; `None` for anything else.
pub(crate) fn parse_hex32(text: &str) -> Option<Digest32> {
    if text.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in text.as_bytes().chunks(2).enumerate() {
        let hi = hex_val(pair[0])?;
        let lo = hex_val(pair[1])?;
        out[i] = hi << 4 | lo;
    }
    Some(Digest32(out))
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_identity_file_round_trips_and_is_read_strictly() {
        let id = Identity::current();
        assert_eq!(Identity::decode(&id.encode(), "t").unwrap(), id);
        let text = id.encode();
        for broken in [
            text.replace("om-memory-identity", "other"),
            text.replace("schema=1", "schema=one"),
            text.replace("config_digest=", "config_digest=0"),
            format!("{text}extra\n"),
            text.trim_end().to_string(),
            text.to_uppercase(),
        ] {
            assert!(Identity::decode(&broken, "t").is_err(), "{broken:?}");
        }
    }

    #[test]
    fn the_configuration_names_what_it_digests() {
        let text = config_description();
        for needle in [
            "engine=qdrant-edge 0.9.0",
            "modifier=idf",
            "k=1.2",
            "b=0.75",
            "avg_len=256.0",
            "schema=1",
        ] {
            assert!(text.contains(needle), "{needle} not in {text}");
        }
    }

    #[test]
    fn the_engine_version_is_the_pinned_one() {
        let manifest = include_str!("../Cargo.toml");
        let pin = format!("qdrant-edge = {{ version = \"={ENGINE_VERSION}\"");
        assert!(manifest.contains(&pin), "Cargo.toml does not pin {pin}");
    }
}
