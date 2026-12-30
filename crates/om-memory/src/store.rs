//! Provenance: written in this repository (packet MEM-1, 2026-12-18) against
//! `qdrant-edge` 0.9.0's public API, read in the cargo registry source before
//! use: `EdgeShard::{new, load, update, query, scroll, retrieve, count,
//! optimize, flush}`, `EdgeConfigBuilder`, `EdgeSparseVectorParamsBuilder`,
//! `bm25_embed::{EdgeBm25, EdgeBm25Config}` and the request builders. The
//! probe `evidence/harness/r22-probe/qdrant-edge/` shows the same calls for a
//! dense field. No code is carried from another repository.
//!
//! The storage edge. Everything the engine needs as JSON (a point's payload)
//! is built and read here and nowhere else; the public types are in
//! `entry.rs` and `identity.rs`.
//!
//! BM25 as the engine runs it: the document side is embedded here
//! (`EdgeBm25::embed_document`: term counts with length normalization), the
//! query side is embedded here (`embed_query`: the query's terms, weight one),
//! and the field's `Idf` modifier applies the inverse document frequency from
//! the shard's own statistics at search time. So a score depends on the shard's
//! contents: committing or withdrawing an entry can move the scores of the
//! others, never their text.
//!
//! A search here is exact: no index is built unless the caller asks
//! ([`Memory::optimize`]), and the engine runs no optimizer of its own.
//!
//! The order of a write (a commit, or a withdrawal, which is one batch):
//! 1. the ledger as it will be is written beside the ledger (`ledger.next`);
//! 2. the engine gets the whole batch as one operation of its log;
//! 3. the engine is flushed;
//! 4. `ledger.next` is renamed over the ledger.
//!
//! A stop between any two steps leaves a shard that adds up to the ledger (the
//! batch is wholly out, and `ledger.next` is dropped at the next open) or to
//! `ledger.next` (wholly in, and the open finishes steps 3 and 4). A shard
//! that adds up to neither has lost, gained or changed an entry and is refused.

use crate::entry::{Answer, Committed, Entry, EntryId, Hit, MAX_SOURCES};
use crate::identity::{
    parse_hex32, Identity, BM25_AVG_LEN, BM25_B, BM25_K, IDENTITY_FILE, LANGUAGE, POINT_SCHEMA,
    SHARD_DIR, TEXT_VECTOR,
};
use crate::ledger::{self, Totals, LEDGER_FILE, NEXT_FILE};
use crate::stop;
use om_ir::digest::Digest32;
use om_ir::OmError;
use qdrant_edge::bm25_embed::{EdgeBm25, EdgeBm25Config};
use qdrant_edge::external::ordered_float::NotNan;
use qdrant_edge::external::serde_json::{Map, Value};
use qdrant_edge::external::uuid::Uuid;
use qdrant_edge::{
    Condition, EdgeConfigBuilder, EdgeShard, EdgeSparseVectorParamsBuilder, FieldCondition, Filter,
    JsonPath, Match, Memory as EngineMemory, Modifier, NamedQuery, PointId, PointInsertOperations,
    PointOperations, PointStruct, QueryEnum, QueryRequestBuilder, RetrieveRequestBuilder,
    ScoredPoint, ScoringQuery, ScrollRequestBuilder, SparseVector, UpdateOperation, Vector,
    VectorInternal, VectorStructInternal, Vectors, WithPayloadInterface, WithVector,
};
use std::cmp::Ordering;
use std::fs::{File, TryLockError};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

/// Threads of the engine's search pool. The engine's default is four per core;
/// `om-loop` shares the four performance cores of the M1 with the served model
/// (R22 card, 3.1), so this is a stated cap, not a measured optimum. It is a
/// tunable of the shard and not part of the identity.
const SEARCH_THREADS: usize = 2;

/// How often a migration makes a summary's search terms again before it says
/// a stored value is none of them.
const EMBEDDINGS: usize = 64;

/// Points read per page when a scan walks the whole shard.
const SCAN_PAGE: usize = 1024;

/// Payload keys. `summary` is the text; `text_sha256` its SHA-256 as hex;
/// `receipt` the admitting receipt digest as hex; `sources` the source
/// digests as hex; `schema` the schema version.
const KEY_SUMMARY: &str = "summary";
const KEY_TEXT_SHA256: &str = "text_sha256";
const KEY_RECEIPT: &str = "receipt";
const KEY_SOURCES: &str = "sources";
const KEY_SCHEMA: &str = "schema";

fn refused(site: &str, what: impl std::fmt::Display, keys: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-memory {site}: {what} ({keys})"))
}

fn engine<T, E: std::fmt::Display>(site: &str, r: Result<T, E>) -> Result<T, OmError> {
    r.map_err(|e| {
        refused(
            site,
            format!("the engine reports: {e}"),
            "source=qdrant-edge",
        )
    })
}

/// The embedded short-term memory over one shard directory.
///
/// One process owns a shard directory. `commit` and `withdraw` take `&mut
/// self`, so one `Memory` has one writer; `recall` and `verify` take `&self`.
pub struct Memory {
    shard: Arc<EdgeShard>,
    bm25: EdgeBm25,
    identity: Identity,
    dir: PathBuf,
    /// The first refusal after which the shard is not used again: the engine
    /// panicked, or the shard did not add up to the ledger.
    broken: OnceLock<String>,
    /// What the ledger on disk records.
    recorded: Totals,
    /// True from the moment a write reaches the engine until the ledger records
    /// it; left true by a write that failed, and then only an open can settle,
    /// but for the case below.
    unfinished: bool,
    /// The ledger of a write the engine took and could not yet flush. The
    /// next write flushes and records it first.
    unrecorded: Option<Totals>,
    migrated: Option<usize>,
    /// Cleared by a flush, set by everything that changes the shard.
    unflushed: AtomicBool,
    /// The lock on the directory. The last field: the shard is closed first.
    _lock: File,
}

impl std::fmt::Debug for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Memory({})", self.identity)
    }
}

/// The BM25 model of the configuration the identity digests.
pub(crate) fn bm25_model() -> Result<EdgeBm25, OmError> {
    let number = |site: &str, v: f64| {
        NotNan::new(v).map_err(|_| refused("open", "a BM25 constant is NaN", site))
    };
    let config = EdgeBm25Config {
        k: number("k", BM25_K)?,
        b: number("b", BM25_B)?,
        avg_len: number("avg_len", BM25_AVG_LEN)?,
        language: Some(LANGUAGE.to_string()),
        lowercase: Some(true),
        ascii_folding: Some(false),
        ..Default::default()
    };
    engine("open", EdgeBm25::new(config))
}

fn shard_config() -> qdrant_edge::EdgeConfig {
    EdgeConfigBuilder::new()
        .payload_memory(EngineMemory::Cold)
        .max_search_threads(SEARCH_THREADS)
        .sparse_vector(
            TEXT_VECTOR,
            EdgeSparseVectorParamsBuilder::new()
                .modifier(Modifier::Idf)
                .build(),
        )
        .build()
}

impl Drop for Memory {
    /// Dropping the engine's shard writes it, so a broken one is forgotten
    /// instead; the process then keeps its lock until it ends.
    fn drop(&mut self) {
        if self.broken.get().is_some() {
            std::mem::forget(Arc::clone(&self.shard));
        }
    }
}

/// Runs one call into the engine, turning a panic of it (a damaged file can
/// cause one) into a refusal that keeps the engine's words. The panic itself is
/// still printed by the process's panic hook. Carrying on is sound only if what
/// the call was working on is never used again: a load that panicked returns no
/// shard, and a [`Memory`] whose call panicked refuses every later call.
fn unpanicked<T>(site: &str, dir: &Path, call: impl FnOnce() -> T) -> Result<T, OmError> {
    catch_unwind(AssertUnwindSafe(call)).map_err(|panic| {
        let words = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("no message");
        refused(
            site,
            format!("the engine panicked: {words}"),
            format!("dir={}", dir.display()),
        )
    })
}

/// The lock one process holds on the directory, on its descriptor, so no file
/// is added. It is taken before any record is read, and let go by the system
/// when the process ends.
fn lock(dir: &Path) -> Result<File, OmError> {
    let cannot = |what: &dyn std::fmt::Display| {
        refused(
            "open",
            format!("the directory cannot be locked: {what}"),
            format!("dir={}", dir.display()),
        )
    };
    let held = File::open(dir).map_err(|e| cannot(&e))?;
    match held.try_lock() {
        Ok(()) => Ok(held),
        Err(TryLockError::WouldBlock) => Err(refused(
            "open",
            "the directory is open already, in this process or in another process",
            format!("dir={}", dir.display()),
        )),
        Err(TryLockError::Error(e)) => Err(cannot(&e)),
    }
}

/// The identity record of `dir`, refused unless this build opens it.
fn accepted(dir: &Path) -> Result<Option<Identity>, OmError> {
    let expected = Identity::current();
    let found = Identity::read(dir, "om-memory open")?;
    match found.filter(|f| *f != expected && *f != Identity::previous()) {
        Some(other) => Err(refused(
            "open",
            "the directory was made under another schema or configuration and is not reopened",
            format!("found={other}, expected={expected}"),
        )),
        None => Ok(found),
    }
}

/// Opens the memory at `dir`, creating it when `dir` holds none.
///
/// A new directory gets a ledger, an identity record (schema version and
/// configuration digest) and then a shard. An existing one is reopened only if
/// its identity record equals this build's: a record of another configuration
/// or of a newer version is refused with an error that names both. A shard
/// with no identity record is refused too, and so is a shard whose own stored
/// configuration is not the one the record says (no dense vector, one sparse
/// field with the `Idf` modifier).
///
/// Every entry is then read back, checked ([`Memory::verify`]) and added up,
/// and the directory is refused if the sum is not the ledger's: an entry is
/// missing, changed or extra. A directory of version 1, which has no ledger,
/// gets one from what it holds, and [`Memory::migrated`] says so.
pub fn open(dir: &Path) -> Result<Memory, OmError> {
    let expected = Identity::current();
    // A link to the directory is followed here: `keep` refuses one.
    let dir = &dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    // Refused before anything, the directory's mode too, is changed.
    accepted(dir)?;
    // The memory holds what past runs said: only this account may enter it.
    om_private::keep(dir).map_err(|e| refused("open", e, format!("dir={}", dir.display())))?;
    let lock = lock(dir)?;
    // What the open goes by is read under the lock.
    let found = accepted(dir)?;
    let old = found == Some(Identity::previous());
    let shard_path = dir.join(SHARD_DIR);
    let (mut recorded, mut next) = (Totals::default(), None);
    if found == Some(expected) {
        recorded = ledger::read(dir, LEDGER_FILE, "om-memory open")?.ok_or_else(|| {
            refused(
                "open",
                "the ledger is missing, so what the directory holds cannot be checked",
                format!("file={LEDGER_FILE}, dir={}", dir.display()),
            )
        })?;
        next = ledger::read(dir, NEXT_FILE, "om-memory open")?;
        if recorded.count > 0 && !shard_path.is_dir() {
            return Err(refused(
                "open",
                "the shard is missing",
                format!("dir={}, found=0, wanted={}", dir.display(), recorded.count),
            ));
        }
    }
    if found.is_none() {
        if shard_path.exists() {
            return Err(refused(
                "open",
                format!("a shard directory has no identity record `{IDENTITY_FILE}`"),
                format!("expected={expected}, dir={}", dir.display()),
            ));
        }
        // A ledger that records entries was left by a directory that lost its
        // record and its shard: it is not written over.
        if ledger::read(dir, LEDGER_FILE, "om-memory open")?.is_some_and(|t| t.count > 0) {
            return Err(refused(
                "open",
                format!("a ledger of entries has no identity record `{IDENTITY_FILE}`"),
                format!("dir={}", dir.display()),
            ));
        }
        stop::point();
        // The ledger first: a directory with this record always has one.
        write_file(dir, LEDGER_FILE, &recorded.encode())?;
        remove_file(dir, NEXT_FILE)?;
        write_file(dir, IDENTITY_FILE, expected.encode().as_bytes())?;
    }
    let shard = unpanicked("open", dir, || {
        if shard_path.is_dir() {
            EdgeShard::load(&shard_path, Some(shard_config()))
        } else {
            EdgeShard::new(&shard_path, shard_config())
        }
    })?;
    let shard = engine("open", shard)?;
    {
        let config = shard.config();
        let sparse_ok = config.sparse_vectors.len() == 1
            && config
                .sparse_vectors
                .get(TEXT_VECTOR)
                .is_some_and(|p| p.modifier == Some(Modifier::Idf));
        if !config.vectors.is_empty() || !sparse_ok {
            return Err(refused(
                "open",
                "the shard's stored configuration is not the one the identity record names",
                format!(
                    "dense={}, sparse={}, expected_sparse={TEXT_VECTOR}+idf",
                    config.vectors.len(),
                    config.sparse_vectors.len()
                ),
            ));
        }
    }
    let mut memory = Memory {
        shard: Arc::new(shard),
        bm25: bm25_model()?,
        identity: expected,
        dir: dir.to_path_buf(),
        broken: OnceLock::new(),
        recorded,
        unfinished: false,
        unrecorded: None,
        migrated: None,
        // The engine may have replayed its log.
        unflushed: AtomicBool::new(true),
        _lock: lock,
    };
    let settled = if old {
        memory.migrate()
    } else {
        memory.reconcile(next)
    };
    match settled {
        Ok(()) => Ok(memory),
        Err(e) => {
            // Nothing is written into a directory that is refused.
            let _ = memory.broken.set(e.to_string());
            Err(e)
        }
    }
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), OmError> {
    ledger::replace(dir, name, bytes).map_err(|e| {
        refused(
            "open",
            format!("a record cannot be written: {e}"),
            format!("file={name}, dir={}", dir.display()),
        )
    })
}

fn remove_file(dir: &Path, name: &str) -> Result<(), OmError> {
    ledger::remove(&dir.join(name)).map_err(|e| {
        refused(
            "open",
            format!("a record cannot be removed: {e}"),
            format!("file={name}, dir={}", dir.display()),
        )
    })
}

fn point_id(id: EntryId) -> PointId {
    PointId::Uuid(Uuid::from_bytes(id.0))
}

fn payload_of(entry: &Entry) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert(KEY_SCHEMA.to_string(), Value::from(POINT_SCHEMA));
    map.insert(
        KEY_SUMMARY.to_string(),
        Value::String(entry.summary().to_string()),
    );
    map.insert(
        KEY_TEXT_SHA256.to_string(),
        Value::String(entry.text_digest().to_string()),
    );
    map.insert(
        KEY_RECEIPT.to_string(),
        Value::String(entry.receipt().to_string()),
    );
    map.insert(
        KEY_SOURCES.to_string(),
        Value::Array(
            entry
                .sources()
                .iter()
                .map(|d| Value::String(d.to_string()))
                .collect(),
        ),
    );
    map
}

/// Rebuilds an entry from a stored point and checks it against its bytes.
///
/// Fails, naming the point and the check, when: the id is not a UUID; the
/// payload is absent or lacks a key, or a key has the wrong type; the receipt
/// digest is absent or zero; the stored text digest is not the SHA-256 of the
/// stored summary; the schema is not this build's; or the id is not the
/// content digest's prefix (a summary changed together with its text digest
/// still fails here).
fn read_point(
    site: &str,
    id: &PointId,
    payload: Option<&qdrant_edge::Payload>,
) -> Result<(EntryId, Entry), OmError> {
    let PointId::Uuid(uuid) = id else {
        return Err(refused(
            site,
            "a point id is not a UUID, so it was not written by this crate",
            format!("point={id:?}"),
        ));
    };
    let entry_id = EntryId(*uuid.as_bytes());
    let bad = |what: &str| refused(site, what, format!("point={entry_id}"));
    let map = &payload.ok_or_else(|| bad("the point has no payload"))?.0;
    let text = |key: &str| -> Result<&str, OmError> {
        match map.get(key) {
            Some(Value::String(s)) => Ok(s.as_str()),
            Some(_) => Err(bad(&format!("payload key `{key}` is not a string"))),
            None => Err(bad(&format!("payload key `{key}` is missing"))),
        }
    };
    match map.get(KEY_SCHEMA).and_then(Value::as_u64) {
        Some(v) if v == u64::from(POINT_SCHEMA) => {}
        Some(v) => {
            return Err(refused(
                site,
                "the point was written under another schema",
                format!("point={entry_id}, found={v}, expected={POINT_SCHEMA}"),
            ))
        }
        None => return Err(bad("payload key `schema` is missing or not a number")),
    }
    let receipt = match map.get(KEY_RECEIPT) {
        None => return Err(bad("the point has no receipt digest")),
        Some(Value::String(s)) => parse_hex32(s)
            .filter(|d| *d != Digest32::ZERO)
            .ok_or_else(|| bad("the receipt digest is not 64 lowercase hex digits or is zero"))?,
        Some(_) => return Err(bad("the receipt digest is not a string")),
    };
    let summary = text(KEY_SUMMARY)?.to_string();
    let stored_text_digest = parse_hex32(text(KEY_TEXT_SHA256)?)
        .ok_or_else(|| bad("the stored text digest is not 64 lowercase hex digits"))?;
    let sources = match map.get(KEY_SOURCES) {
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .and_then(parse_hex32)
                    .ok_or_else(|| bad("a source digest is not 64 lowercase hex digits"))
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err(bad("payload key `sources` is not an array")),
        None => return Err(bad("payload key `sources` is missing")),
    };
    let entry = Entry::new(summary, receipt, sources)
        .map_err(|e| bad(&format!("the stored fields are not an entry: {e}")))?;
    if entry.text_digest() != stored_text_digest {
        return Err(refused(
            site,
            "the summary does not match its stored SHA-256; it was changed after it was committed",
            format!(
                "point={entry_id}, stored={stored_text_digest}, computed={}",
                entry.text_digest()
            ),
        ));
    }
    if entry.id() != entry_id {
        return Err(refused(
            site,
            "the point id is not the content digest of what is stored under it",
            format!("point={entry_id}, computed={}", entry.id()),
        ));
    }
    Ok((entry_id, entry))
}

fn no_terms(site: &str, id: EntryId) -> OmError {
    refused(
        site,
        "the stored search terms are not the summary's, so a recall could pass the entry over",
        format!("point={id}"),
    )
}

/// The stored BM25 vector of point `id`.
fn stored_terms<'a>(
    site: &str,
    id: EntryId,
    vector: Option<&'a VectorStructInternal>,
) -> Result<&'a SparseVector, OmError> {
    match vector {
        Some(VectorStructInternal::Named(named)) => match named.get(TEXT_VECTOR) {
            Some(VectorInternal::Sparse(terms)) => Ok(terms),
            _ => Err(no_terms(site, id)),
        },
        _ => Err(no_terms(site, id)),
    }
}

/// [`ledger::entry_digest`] of an entry and its stored terms.
fn entry_digest(content: Digest32, terms: &SparseVector) -> Digest32 {
    ledger::entry_digest(content, &terms.indices, &terms.values)
}

fn receipt_filter(receipt: Digest32) -> Result<Filter, OmError> {
    let key: JsonPath = KEY_RECEIPT.parse().map_err(|()| {
        refused(
            "withdraw",
            "the receipt payload key is not a valid path",
            format!("key={KEY_RECEIPT}"),
        )
    })?;
    Ok(Filter::new_must(Condition::Field(
        FieldCondition::new_match(key, Match::from(receipt.to_string())),
    )))
}

impl Memory {
    /// Every call into the shard goes through here ([`unpanicked`]).
    fn call<T, E: std::fmt::Display>(
        &self,
        site: &str,
        call: impl FnOnce(&EdgeShard) -> Result<T, E>,
    ) -> Result<T, OmError> {
        if let Some(first) = self.broken.get() {
            return Err(refused(
                site,
                "an earlier call failed and the shard is not used again",
                format!("first={first}"),
            ));
        }
        match unpanicked(site, &self.dir, || call(&self.shard)) {
            Ok(r) => engine(site, r),
            Err(e) => {
                let _ = self.broken.set(e.to_string());
                Err(e)
            }
        }
    }

    /// Reads every point back, checks its payload as a recall does, and adds
    /// up what the ledger adds up: the content and the stored search terms. A
    /// migration has no ledger to hold the terms against, so it asks whether
    /// the summary can give them.
    fn scan(&self, site: &str, migrating: bool) -> Result<Totals, OmError> {
        let mut totals = Totals::default();
        let mut offset: Option<PointId> = None;
        loop {
            let mut request = ScrollRequestBuilder::new()
                .limit(SCAN_PAGE)
                .with_payload(WithPayloadInterface::Bool(true))
                .with_vector(WithVector::Bool(true));
            if let Some(from) = offset {
                request = request.offset(from);
            }
            let (page, next) = self.call(site, |shard| shard.scroll(request.build()))?;
            for record in &page {
                let (id, entry) = read_point(site, &record.id, record.payload.as_ref())?;
                let terms = stored_terms(site, id, record.vector.as_ref())?;
                if migrating && !self.gives(entry.summary(), terms) {
                    return Err(no_terms(site, id));
                }
                totals = totals.with(entry_digest(entry.content_digest(), terms));
            }
            match next {
                Some(from) => offset = Some(from),
                None => return Ok(totals),
            }
        }
    }

    /// Whether an embedding of `summary` can give `stored`: the same token
    /// ids, and each value one that id gets in some embedding. Where two words
    /// share an id the value differs between embeddings ([`EMBEDDINGS`] of
    /// them miss one of two counts once in 2^64); everywhere else the first
    /// embedding settles it.
    fn gives(&self, summary: &str, stored: &SparseVector) -> bool {
        let mut made = self.bm25.embed_document(summary);
        if stored.indices != made.indices || stored.values.len() != made.values.len() {
            return false;
        }
        let mut seen = vec![false; stored.values.len()];
        for _ in 0..EMBEDDINGS {
            for ((seen, a), b) in seen.iter_mut().zip(&stored.values).zip(&made.values) {
                *seen |= a.to_bits() == b.to_bits();
            }
            if seen.iter().all(|&s| s) {
                return true;
            }
            made = self.bm25.embed_document(summary);
        }
        false
    }

    /// [`Memory::scan`], with a failure naming the directory and both counts.
    fn scan_against(&self, site: &str, wanted: Totals) -> Result<Totals, OmError> {
        self.scan(site, false).map_err(|e| {
            let found = self
                .len()
                .map_or_else(|_| "unknown".to_string(), |n| n.to_string());
            refused(
                site,
                format!("an entry is not as it was committed: {e}"),
                format!(
                    "dir={}, found={found}, wanted={}",
                    self.dir.display(),
                    wanted.count
                ),
            )
        })
    }

    /// The refusal of a shard that does not add up to the ledger `wanted`.
    fn differs(&self, site: &str, found: Totals, wanted: Totals, next: Option<Totals>) -> OmError {
        let what = match found.count.cmp(&wanted.count) {
            Ordering::Less => "entries are missing",
            Ordering::Greater => "there are entries that were not committed",
            Ordering::Equal => "an entry is changed or replaced",
        };
        let under_way = next.map_or_else(String::new, |n| {
            format!(", or wanted={} with the write under way", n.count)
        });
        refused(
            site,
            format!("the shard does not hold what the ledger records: {what}"),
            format!(
                "dir={}, found={}, wanted={}{under_way}",
                self.dir.display(),
                found.count,
                wanted.count
            ),
        )
    }

    /// At open: the shard adds up to the ledger, or to the ledger of the write
    /// that was under way, which is then finished; anything else is refused.
    fn reconcile(&mut self, next: Option<Totals>) -> Result<(), OmError> {
        let found = self.scan_against("open", self.recorded)?;
        if found == self.recorded {
            // The write under way never reached the shard.
            if next.is_some() {
                remove_file(&self.dir, NEXT_FILE)?;
            }
        } else if next == Some(found) {
            self.flush()?;
            self.promote("open", found)?;
        } else {
            return Err(self.differs("open", found, self.recorded, next));
        }
        Ok(())
    }

    /// Makes the ledger of a version 1 directory from what it holds, then says
    /// version 2 in its record. A stop before the record leaves version 1, and
    /// the next open does it all again.
    fn migrate(&mut self) -> Result<(), OmError> {
        let found = self.scan("open", true)?;
        self.flush()?;
        stop::point();
        remove_file(&self.dir, NEXT_FILE)?;
        write_file(&self.dir, LEDGER_FILE, &found.encode())?;
        stop::point();
        write_file(&self.dir, IDENTITY_FILE, self.identity.encode().as_bytes())?;
        self.recorded = found;
        self.migrated = Some(usize::try_from(found.count).unwrap_or(usize::MAX));
        Ok(())
    }

    /// Step 4 of a write: the ledger of the write under way becomes the ledger.
    fn promote(&mut self, site: &str, next: Totals) -> Result<(), OmError> {
        ledger::rename(&self.dir, &self.dir.join(NEXT_FILE), LEDGER_FILE).map_err(|e| {
            refused(
                site,
                format!("the ledger cannot be written: {e}"),
                format!("file={LEDGER_FILE}, dir={}", self.dir.display()),
            )
        })?;
        self.recorded = next;
        Ok(())
    }

    /// Refuses a write after one that did not finish: what the shard holds is
    /// not known until it is opened again.
    fn settled(&self, site: &str) -> Result<(), OmError> {
        if self.unfinished {
            return Err(refused(
                site,
                "an earlier write did not finish; open the directory again",
                format!("dir={}", self.dir.display()),
            ));
        }
        Ok(())
    }

    /// Before a write: one whose flush failed is finished now, so a caller
    /// that sends it again is answered only once it is on disk.
    fn caught_up(&mut self, site: &str) -> Result<(), OmError> {
        if let Some(next) = self.unrecorded {
            self.finish(site, next)?;
        }
        self.settled(site)
    }

    /// One write, in the order the head of this file gives. `next` is what the
    /// shard adds up to after `operation`.
    fn write(
        &mut self,
        site: &str,
        next: Totals,
        operation: UpdateOperation,
    ) -> Result<(), OmError> {
        stop::point();
        ledger::replace(&self.dir, NEXT_FILE, &next.encode()).map_err(|e| {
            refused(
                site,
                format!("the ledger cannot be written: {e}"),
                format!("file={NEXT_FILE}, dir={}", self.dir.display()),
            )
        })?;
        stop::point();
        self.unfinished = true;
        self.unflushed.store(true, AtomicOrdering::SeqCst);
        self.call(site, |shard| shard.update(operation))?;
        self.unrecorded = Some(next);
        stop::point();
        self.finish(site, next)
    }

    /// Steps 3 and 4 of a write.
    fn finish(&mut self, site: &str, next: Totals) -> Result<(), OmError> {
        self.flush()?;
        self.unrecorded = None;
        stop::point();
        self.promote(site, next)?;
        stop::point();
        self.unfinished = false;
        Ok(())
    }

    /// What the version 1 directory held, if this open made its ledger: the
    /// number of entries. Those were each checked, but whether entries were
    /// lost before cannot be known, so the caller should say this.
    pub fn migrated(&self) -> Option<usize> {
        self.migrated
    }

    /// The identity this directory was opened under.
    pub fn identity(&self) -> Identity {
        self.identity
    }

    /// Stores `entry`, or confirms it is already stored. A stored entry is on
    /// disk, and in the ledger, when this returns.
    ///
    /// The point id is the entry's content digest prefix, so committing the
    /// same entry again writes nothing: the stored point is read back, checked
    /// as a recall checks it, and `already_present` is true. A stored point
    /// under that id that fails its checks makes the commit fail; it is not
    /// overwritten silently.
    ///
    /// Refused when the summary has no indexable terms (only stopwords or
    /// punctuation): such an entry could never be recalled.
    pub fn commit(&mut self, entry: &Entry) -> Result<Committed, OmError> {
        // Checked here and not in `Entry::new`, which also reads what an
        // earlier build stored.
        if entry.sources().len() > MAX_SOURCES {
            return Err(OmError::Invalid(format!(
                "om-memory commit: more sources than the limit (sources={}, limit={MAX_SOURCES})",
                entry.sources().len()
            )));
        }
        self.caught_up("commit")?;
        let id = entry.id();
        let request = RetrieveRequestBuilder::new(vec![point_id(id)])
            .with_payload(WithPayloadInterface::Bool(true))
            .build();
        let existing = self.call("commit", |shard| shard.retrieve(request))?;
        if let Some(record) = existing.first() {
            let (stored_id, stored) = read_point("commit", &record.id, record.payload.as_ref())?;
            if stored_id != id || stored != *entry {
                return Err(refused(
                    "commit",
                    "the stored point under this id is not this entry",
                    format!("point={id}"),
                ));
            }
            return Ok(Committed {
                id,
                already_present: true,
            });
        }
        let terms = self.bm25.embed_document(entry.summary());
        if terms.indices.is_empty() {
            return Err(OmError::Invalid(format!(
                "om-memory commit: the summary has no indexable terms, so it could never be recalled (point={id})"
            )));
        }
        let next = self
            .recorded
            .with(entry_digest(entry.content_digest(), &terms));
        let point = PointStruct::new(
            point_id(id),
            Vectors::new_named([(TEXT_VECTOR, Vector::from(terms))]),
            Value::Object(payload_of(entry)),
        );
        let upsert = UpdateOperation::PointOperation(PointOperations::UpsertPoints(
            PointInsertOperations::PointsList(vec![point.into()]),
        ));
        self.write("commit", next, upsert)?;
        Ok(Committed {
            id,
            already_present: false,
        })
    }

    /// BM25 search: the `k` best entries for `query`, in a fixed order, and
    /// the digest of that order.
    ///
    /// Order: score descending, then entry id ascending (the 16 bytes
    /// compared as bytes). Scores are `f32`; two are tied exactly when the two
    /// floats are equal, and then the smaller id comes first. The engine cuts
    /// a result at its limit by its own order, so when the `k`-th place is
    /// tied with the last point the engine returned, this asks again with a
    /// larger limit until a strictly lower score closes the list or every
    /// point is in it, and only then sorts and cuts at `k`. A tie across the
    /// cut is therefore settled by id and never by the engine. Two scores one
    /// ulp apart are not a tie: the engine's float sums decide them.
    ///
    /// Every hit is read back and checked as [`Memory::commit`] describes; a
    /// changed summary, a missing receipt digest or a foreign id is an error
    /// for the whole recall, not a hit that is left out.
    ///
    /// Refused: `k` of zero; a query with no indexable terms (only stopwords
    /// or punctuation), which would otherwise answer empty for the wrong
    /// reason. An empty shard, or a query whose terms occur nowhere, is a
    /// valid empty answer.
    pub fn recall(&self, query: &str, k: usize) -> Result<Answer, OmError> {
        if k == 0 {
            return Err(OmError::Invalid(
                "om-memory recall: k is zero (k=0)".to_string(),
            ));
        }
        let terms = self.bm25.embed_query(query);
        if terms.indices.is_empty() {
            return Err(OmError::Invalid(
                "om-memory recall: the query has no indexable terms (only stopwords or punctuation)"
                    .to_string(),
            ));
        }
        // After a write that did not finish the shard is not known to be whole.
        self.settled("recall")?;
        let total = self.len()?;
        let mut scored = self.search(&terms, k, total)?;
        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| id_bytes(a).cmp(&id_bytes(b)))
        });
        scored.truncate(k);
        let mut hits = Vec::with_capacity(scored.len());
        for point in &scored {
            let (id, entry) = read_point("recall", &point.id, point.payload.as_ref())?;
            hits.push(Hit {
                id,
                entry,
                score: point.score,
            });
        }
        Ok(Answer::new(hits))
    }

    /// The engine's points for `terms`, widened until the cut at `k` is not a
    /// tie. The result is every point the engine returned, in no promised
    /// order.
    fn search(
        &self,
        terms: &SparseVector,
        k: usize,
        total: usize,
    ) -> Result<Vec<ScoredPoint>, OmError> {
        let mut limit = k.min(total).max(1);
        loop {
            let request = QueryRequestBuilder::new(limit)
                .query(ScoringQuery::Vector(QueryEnum::Nearest(NamedQuery {
                    query: VectorInternal::Sparse(terms.clone()),
                    using: Some(TEXT_VECTOR.to_string()),
                })))
                .with_payload(WithPayloadInterface::Bool(true))
                .build();
            let points = self.call("recall", |shard| shard.query(request))?;
            let may_have_more = points.len() == limit && limit < total;
            if !may_have_more {
                return Ok(points);
            }
            let mut scores: Vec<f32> = points.iter().map(|p| p.score).collect();
            scores.sort_by(|a, b| b.total_cmp(a));
            let kth = scores[k.min(scores.len()) - 1];
            let last = scores[scores.len() - 1];
            if last.total_cmp(&kth) == Ordering::Less {
                return Ok(points);
            }
            limit = limit.saturating_mul(2).min(total);
        }
    }

    /// Removes exactly the entries committed under `receipt`, and returns how
    /// many. The removal is on disk when this returns. A receipt that admitted nothing removes nothing and returns zero.
    /// The zero digest is refused: it is the harness's "no receipt".
    ///
    /// The points are found by a payload filter on the receipt field, listed,
    /// and then deleted by id, so the count is the number deleted. A point
    /// with no receipt digest at all cannot be found this way; [`Memory::verify`]
    /// reports it.
    pub fn withdraw(&mut self, receipt: Digest32) -> Result<usize, OmError> {
        if receipt == Digest32::ZERO {
            return Err(OmError::Invalid(
                "om-memory withdraw: the receipt digest is zero (receipt=zero)".to_string(),
            ));
        }
        self.caught_up("withdraw")?;
        let filter = receipt_filter(receipt)?;
        let mut next = self.recorded;
        let mut ids: Vec<PointId> = Vec::new();
        let mut offset: Option<PointId> = None;
        loop {
            let mut request = ScrollRequestBuilder::new()
                .limit(SCAN_PAGE)
                .filter(filter.clone())
                .with_payload(WithPayloadInterface::Bool(true))
                .with_vector(WithVector::Bool(true));
            if let Some(from) = offset {
                request = request.offset(from);
            }
            let (page, more) = self.call("withdraw", |shard| shard.scroll(request.build()))?;
            for record in page {
                let (id, entry) = read_point("withdraw", &record.id, record.payload.as_ref())?;
                let terms = stored_terms("withdraw", id, record.vector.as_ref())?;
                next = next.without(entry_digest(entry.content_digest(), terms));
                ids.push(record.id);
            }
            match more {
                Some(from) => offset = Some(from),
                None => break,
            }
        }
        // Nothing to flush either: every write that returned was flushed.
        if ids.is_empty() {
            return Ok(0);
        }
        let count = ids.len();
        let delete = UpdateOperation::PointOperation(PointOperations::DeletePoints { ids });
        self.write("withdraw", next, delete)?;
        Ok(count)
    }

    /// Reads every point, checks it as a recall does (its id is its content
    /// digest's prefix among that), and compares what the points and their
    /// stored search terms add up to with the ledger on disk; returns how many
    /// points there are. The first failure ends it with an error naming the directory and
    /// the found and wanted counts. After a shard that does not add up, this
    /// `Memory` refuses every call. [`open`] does the same, so call this for a
    /// memory that has stayed open.
    pub fn verify(&self) -> Result<usize, OmError> {
        self.settled("verify")?;
        let recorded =
            ledger::read(&self.dir, LEDGER_FILE, "om-memory verify")?.ok_or_else(|| {
                refused(
                    "verify",
                    "the ledger is missing",
                    format!("file={LEDGER_FILE}, dir={}", self.dir.display()),
                )
            })?;
        let found = self.scan_against("verify", recorded)?;
        if found != recorded || recorded != self.recorded {
            let e = self.differs("verify", found, recorded, None);
            let _ = self.broken.set(e.to_string());
            return Err(e);
        }
        usize::try_from(found.count).map_err(|e| refused("verify", e, "count"))
    }

    /// The number of entries stored (exact).
    pub fn len(&self) -> Result<usize, OmError> {
        let request = qdrant_edge::CountRequestBuilder::new().exact(true).build();
        self.call("len", |shard| shard.count(request))
    }

    /// True when no entry is stored.
    pub fn is_empty(&self) -> Result<bool, OmError> {
        Ok(self.len()? == 0)
    }

    /// Runs the engine's optimizers in process, blocking, and says whether it
    /// changed anything. The engine runs none on its own. It builds the
    /// engine's sparse index once a segment is large enough; a recall before
    /// and after is the same answer digest (tested) and may differ in score
    /// bits (measured, see the tests).
    pub fn optimize(&mut self) -> Result<bool, OmError> {
        self.unflushed.store(true, AtomicOrdering::SeqCst);
        self.call("optimize", |shard| shard.optimize())
    }

    /// Makes what the shard holds durable now. Every commit and withdrawal
    /// does this before it returns, so after one there is nothing to flush and
    /// this does nothing.
    pub fn flush(&self) -> Result<(), OmError> {
        if !self.unflushed.load(AtomicOrdering::SeqCst) && self.broken.get().is_none() {
            return Ok(());
        }
        self.call("flush", |shard| shard.flush())?;
        self.unflushed.store(false, AtomicOrdering::SeqCst);
        Ok(())
    }
}

fn id_bytes(point: &ScoredPoint) -> [u8; 16] {
    match &point.id {
        PointId::Uuid(u) => *u.as_bytes(),
        // A non-UUID id is refused by `read_point` after the sort; it sorts
        // last so the refusal, not the order, is what the caller sees.
        PointId::NumId(_) => [0xff; 16],
    }
}
