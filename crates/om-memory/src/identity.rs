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

use om_ir::digest::{unhex, Digest32};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt;
#[cfg(feature = "edge")]
use std::path::Path;

/// Version of this crate's layout of the folder: payload keys, id derivation,
/// digests, the identity file and the ledger. Bump it when any of them
/// changes. Version 1 is version 2 without the ledger; `open` migrates it.
pub const SCHEMA_VERSION: u32 = 2;

/// The version of a point's payload, stored in every point. Version 2 of the
/// folder did not change it.
pub(crate) const POINT_SCHEMA: u32 = 1;

/// The folder version `open` migrates from.
const PREVIOUS_SCHEMA: u32 = 1;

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
/// More than any identity record is long.
#[cfg(feature = "edge")]
const MAX_RECORD: u64 = 4096;
/// First line of the identity file.
const IDENTITY_MAGIC: &str = "om-memory-identity";

/// The configuration, in words, exactly as hashed. It names the engine
/// version, the one sparse field and its inverse-document-frequency modifier,
/// the BM25 numbers, the tokenizer settings and where the payload lives.
pub fn config_description() -> String {
    description_of(SCHEMA_VERSION)
}

/// The configuration of a folder of version `schema`.
fn description_of(schema: u32) -> String {
    format!(
        "{CONFIG_SCHEME}\n\
         schema={schema}\n\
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
        Identity::of(SCHEMA_VERSION)
    }

    /// The identity of a folder of the version `open` migrates.
    pub(crate) fn previous() -> Identity {
        Identity::of(PREVIOUS_SCHEMA)
    }

    fn of(schema: u32) -> Identity {
        Identity {
            schema,
            config_digest: Digest32(Sha256::digest(description_of(schema).as_bytes()).into()),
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
    /// three lines `encode` writes. A record of a newer version is refused by
    /// that, whatever follows its schema line.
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
        if schema > SCHEMA_VERSION {
            return Err(OmError::Refused(format!(
                "{site}: the directory was made by a newer version and is not touched \
                 (found=schema={schema}, expected=schema={SCHEMA_VERSION})"
            )));
        }
        let digest = lines
            .next()
            .and_then(|l| l.strip_prefix("config_digest="))
            .ok_or_else(|| bad("no config_digest line"))?;
        let config_digest =
            parse_hex32(digest).ok_or_else(|| bad("the digest is not 64 lowercase hex digits"))?;
        if lines.next() != Some("") || lines.next().is_some() {
            return Err(bad("text after the digest line"));
        }
        Ok(Identity {
            schema,
            config_digest,
        })
    }

    /// Reads the record at `dir`/[`IDENTITY_FILE`]; `Ok(None)` when there is
    /// none. A regular file, no link, of a bounded size; a pipe or a device
    /// there does not hold the open. Its mode is not judged: a directory of
    /// version 1 may hold a record others can read.
    #[cfg(feature = "edge")]
    pub(crate) fn read(dir: &Path, site: &str) -> Result<Option<Identity>, OmError> {
        use std::io::Read;
        use std::os::unix::fs::OpenOptionsExt;
        let cannot = |why: &dyn fmt::Display| {
            OmError::Refused(format!(
                "{site}: the identity record cannot be read: {why} (file={IDENTITY_FILE})"
            ))
        };
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(dir.join(IDENTITY_FILE));
        let file = match file {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(cannot(&e)),
        };
        if !file.metadata().map_err(|e| cannot(&e))?.is_file() {
            return Err(cannot(&"not a regular file"));
        }
        let mut text = String::new();
        file.take(MAX_RECORD)
            .read_to_string(&mut text)
            .map_err(|e| cannot(&e))?;
        // A record that is cut here does not decode.
        Identity::decode(&text, site).map(Some)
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
    unhex(text).map(Digest32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_identity_file_round_trips_and_is_read_strictly() {
        let id = Identity::current();
        assert_eq!(Identity::decode(&id.encode(), "t").unwrap(), id);
        let text = id.encode();
        let (rest, digest) = text.trim_end().split_once("config_digest=").unwrap();
        let upper_digest = format!("{rest}config_digest={}\n", digest.to_uppercase());
        for broken in [
            text.replace("om-memory-identity", "other"),
            text.replace("schema=2", "schema=two"),
            text.replace("config_digest=", "config_digest=0"),
            format!("{text}extra\n"),
            text.trim_end().to_string(),
            text.to_uppercase(),
            upper_digest,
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
            "schema=2",
        ] {
            assert!(text.contains(needle), "{needle} not in {text}");
        }
    }

    /// The digest the builds of version 1 wrote. A folder is migrated only if
    /// its record holds exactly this.
    #[test]
    fn the_previous_identity_is_the_one_version_1_wrote() {
        assert_eq!(
            Identity::previous().encode(),
            "om-memory-identity\nschema=1\nconfig_digest=\
             087ab16a090a6b63b4d99db00d0ae42b50429df1c898eb294322004e4d830db3\n"
        );
    }

    #[test]
    fn a_record_of_a_newer_version_is_named_so_whatever_follows() {
        let err = Identity::decode("om-memory-identity\nschema=3\nnew=line\n", "t").unwrap_err();
        assert!(matches!(&err, OmError::Refused(m) if m.contains("newer version")));
    }

    #[test]
    fn the_engine_version_is_the_pinned_one() {
        let manifest = include_str!("../Cargo.toml");
        let pin = format!("qdrant-edge = {{ version = \"={ENGINE_VERSION}\"");
        assert!(manifest.contains(&pin), "Cargo.toml does not pin {pin}");
    }
}
