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

use crate::entry::{Answer, Committed, Entry, EntryId, Hit, MAX_SOURCES};
use crate::identity::{
    parse_hex32, Identity, BM25_AVG_LEN, BM25_B, BM25_K, IDENTITY_FILE, LANGUAGE, SCHEMA_VERSION,
    SHARD_DIR, TEXT_VECTOR,
};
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
    VectorInternal, Vectors, WithPayloadInterface,
};
use std::cmp::Ordering;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Threads of the engine's search pool. The engine's default is four per core;
/// `om-loop` shares the four performance cores of the M1 with the served model
/// (R22 card, 3.1), so this is a stated cap, not a measured optimum. It is a
/// tunable of the shard and not part of the identity.
const SEARCH_THREADS: usize = 2;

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
    /// The refusal of the first call the engine panicked in.
    broken: OnceLock<String>,
}

impl std::fmt::Debug for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Memory({})", self.identity)
    }
}

/// The BM25 model of the configuration the identity digests.
fn bm25_model() -> Result<EdgeBm25, OmError> {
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

/// Opens the memory at `dir`, creating it when `dir` holds none.
///
/// A new directory gets an identity record (schema version and configuration
/// digest) and then a shard. An existing one is reopened only if its identity
/// record equals this build's: a record of another schema or configuration is
/// refused with an error that names both. A shard with no identity record is
/// refused too, and so is a shard whose own stored configuration is not the
/// one the record says (no dense vector, one sparse field with the `Idf`
/// modifier).
pub fn open(dir: &Path) -> Result<Memory, OmError> {
    let expected = Identity::current();
    // A link to the directory is followed here: `keep` refuses one.
    let dir = &dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    // The memory holds what past runs said: only this account may enter it.
    om_private::keep(dir).map_err(|e| refused("open", e, format!("dir={}", dir.display())))?;
    let shard_path = dir.join(SHARD_DIR);
    match Identity::read(dir, "om-memory open")? {
        Some(found) if found != expected => {
            return Err(refused(
                "open",
                "the directory was made under another schema or configuration and is not reopened",
                format!("found={found}, expected={expected}"),
            ));
        }
        Some(_) => {}
        None => {
            if shard_path.exists() {
                return Err(refused(
                    "open",
                    format!("a shard directory has no identity record `{IDENTITY_FILE}`"),
                    format!("expected={expected}, dir={}", dir.display()),
                ));
            }
            expected.write(dir, "om-memory open")?;
        }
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
    Ok(Memory {
        shard: Arc::new(shard),
        bm25: bm25_model()?,
        identity: expected,
        dir: dir.to_path_buf(),
        broken: OnceLock::new(),
    })
}

fn point_id(id: EntryId) -> PointId {
    PointId::Uuid(Uuid::from_bytes(id.0))
}

fn payload_of(entry: &Entry) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert(KEY_SCHEMA.to_string(), Value::from(SCHEMA_VERSION));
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
        Some(v) if v == u64::from(SCHEMA_VERSION) => {}
        Some(v) => {
            return Err(refused(
                site,
                "the point was written under another schema",
                format!("point={entry_id}, found={v}, expected={SCHEMA_VERSION}"),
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
                "the engine panicked earlier and the shard is not used again",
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

    /// The identity this directory was opened under.
    pub fn identity(&self) -> Identity {
        self.identity
    }

    /// Stores `entry`, or confirms it is already stored.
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
        let point = PointStruct::new(
            point_id(id),
            Vectors::new_named([(TEXT_VECTOR, Vector::from(terms))]),
            Value::Object(payload_of(entry)),
        );
        let upsert = UpdateOperation::PointOperation(PointOperations::UpsertPoints(
            PointInsertOperations::PointsList(vec![point.into()]),
        ));
        self.call("commit", |shard| shard.update(upsert))?;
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
        let filter = receipt_filter(receipt)?;
        let mut ids: Vec<PointId> = Vec::new();
        let mut offset: Option<PointId> = None;
        loop {
            let mut request = ScrollRequestBuilder::new()
                .limit(SCAN_PAGE)
                .filter(filter.clone())
                .with_payload(WithPayloadInterface::Bool(false));
            if let Some(from) = offset {
                request = request.offset(from);
            }
            let (page, next) = self.call("withdraw", |shard| shard.scroll(request.build()))?;
            ids.extend(page.into_iter().map(|r| r.id));
            match next {
                Some(from) => offset = Some(from),
                None => break,
            }
        }
        if ids.is_empty() {
            // An earlier call may have deleted them and failed to flush.
            self.flush()?;
            return Ok(0);
        }
        let count = ids.len();
        let delete = UpdateOperation::PointOperation(PointOperations::DeletePoints { ids });
        self.call("withdraw", |shard| shard.update(delete))?;
        self.flush()?;
        Ok(count)
    }

    /// Reads every point and checks it as a recall does (and that its id is
    /// its content digest's prefix); returns how many points were checked.
    /// The first point that fails ends the scan with an error naming it. Use
    /// it after a restore or before relying on a shard of unknown history.
    pub fn verify(&self) -> Result<usize, OmError> {
        let mut checked = 0usize;
        let mut offset: Option<PointId> = None;
        loop {
            let mut request = ScrollRequestBuilder::new()
                .limit(SCAN_PAGE)
                .with_payload(WithPayloadInterface::Bool(true));
            if let Some(from) = offset {
                request = request.offset(from);
            }
            let (page, next) = self.call("verify", |shard| shard.scroll(request.build()))?;
            for record in &page {
                read_point("verify", &record.id, record.payload.as_ref())?;
                checked += 1;
            }
            match next {
                Some(from) => offset = Some(from),
                None => return Ok(checked),
            }
        }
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
        self.call("optimize", |shard| shard.optimize())
    }

    /// Makes every committed entry durable now. Dropping a `Memory` flushes
    /// too (the engine has no `close`); call this at a step boundary when the
    /// process might die before the drop.
    pub fn flush(&self) -> Result<(), OmError> {
        self.call("flush", |shard| shard.flush())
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
