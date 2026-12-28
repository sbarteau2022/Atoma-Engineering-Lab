//! The hosted research library's client: Qdrant's REST API, BM25 on the
//! server, typed answers.
//!
//! Provenance: written in this repository (2026-12-20) for packet LIB-H of
//! the R22 card `evidence/review/harness-r22.txt` (section 11, A-1: the
//! hosted Qdrant holds the research library and is queried first; section
//! 14a: the write-back). The API is Qdrant's documented REST API, read
//! 2026-12-20 at <https://qdrant.tech/documentation/inference/inference-bm25/>
//! and <https://qdrant.tech/documentation/search/text-search/full-text-search/>,
//! and checked against a real Qdrant 1.20.4 on loopback (`scripts/hosted/`,
//! `tests/live.rs`). No client crate is used and no source is carried.
//!
//! # Calls
//!
//! | what | request |
//! |---|---|
//! | is the collection there | `GET /collections/{c}` |
//! | make it (orchestrator's send only) | `PUT /collections/{c}` `{"sparse_vectors":{"text":{"modifier":"idf"}}}` |
//! | query | `POST /collections/{c}/points/query` `{"query":{"text":Q,"model":"qdrant/bm25"},"using":"text","limit":K,"with_payload":true}` |
//! | read by id | `POST /collections/{c}/points` `{"ids":[..],"with_payload":true}` |
//! | by source, by what supersedes | `POST /collections/{c}/points/scroll` with a `match` filter |
//! | write | `PUT /collections/{c}/points?wait=true` |
//!
//! The key, when the flags name one, goes in the `api-key` header. BM25 runs
//! on the server (`qdrant/bm25`, IDF modifier on the sparse vector): no
//! embedding model is on this side (ruling R-1).
//!
//! # What an answer is
//!
//! [`LibraryAnswer`]: the hits in the server's order, each checked by
//! `check_payload` in [`crate::entry`] (one bad point refuses the whole answer,
//! naming it), with every hit that another point supersedes taken out and
//! listed. Its digest covers this library's identity, the query, `k`, the
//! ordered (point, entry) pairs and the superseded ids, and no score: a score
//! is a float the server computed, so the answer is a recorded input, kept by
//! digest in the run folder (see [`crate::pull`]), never asked again in
//! replay.

use crate::endpoint::scrub;
use crate::entry::{check_payload, hex, LibraryHit, PointId, ResearchEntry, PAYLOAD_SCHEMA};
use crate::http::{Client, Fault};
use om_harness::ir::harness_loop::LibraryFault;
use om_harness::sha256;
use om_ir::digest::Digest32;
use om_ir::OmError;
use om_json::{self as json, write_string, Node};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// The sparse vector the text is indexed under.
const VECTOR: &str = "text";
/// Qdrant's server-side BM25 model name.
const BM25_MODEL: &str = "qdrant/bm25";
/// The header the key goes in (Qdrant's `api-key`).
pub const KEY_HEADER: &str = "api-key";
/// The most hits one query asks for.
pub(crate) const MAX_K: u32 = 64;
/// The largest answer body read.
pub const MAX_ANSWER: usize = 8 * 1024 * 1024;
/// The most points one scroll page asks for, and the most pages one scroll
/// reads: a server that always names a next page is refused.
const PAGE: u32 = 256;
const MAX_PAGES: u32 = 64;
const IDENTITY_SCHEME: &[u8] = b"om-hosted-library-v1";
const RAW_SCHEME: &[u8] = b"om-hosted-library-raw-v1";

/// A call that failed, with the kind of the failure (packet LIB-PORT): the
/// loop's library port records the kind and shows fixed text for it; the
/// words (scrubbed of the key) go beside the run, never to the model. The
/// queue records the status.
#[derive(Debug)]
pub struct QueryError {
    pub fault: LibraryFault,
    /// The status of an answer that refused the call; 0 for any other fault.
    pub status: u16,
    pub error: OmError,
}

impl QueryError {
    pub(crate) fn not_asked(error: OmError) -> QueryError {
        QueryError {
            fault: LibraryFault::NotAsked,
            status: 0,
            error,
        }
    }
}

impl From<QueryError> for OmError {
    fn from(e: QueryError) -> OmError {
        e.error
    }
}

/// The reply bodies of one query's calls, hashed as they arrive: for each
/// call in order, the body's length (`u64`, little endian) and its bytes,
/// after the scheme `"om-hosted-library-raw-v1" 0x00`.
struct Raw(Sha256);

impl Raw {
    fn new() -> Raw {
        let mut h = Sha256::new();
        h.update(RAW_SCHEME);
        h.update([0u8]);
        Raw(h)
    }

    fn take(&mut self, body: &[u8]) {
        self.0.update((body.len() as u64).to_le_bytes());
        self.0.update(body);
    }

    fn digest(self) -> Digest32 {
        Digest32(self.0.finalize().into())
    }
}

/// A hosted collection.
#[derive(Debug)]
pub struct Library {
    client: Client,
    collection: String,
}

/// What a query answered. See the module docs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryAnswer {
    pub library: Digest32,
    pub query: String,
    pub k: u32,
    pub hits: Vec<LibraryHit>,
    /// Hits the server gave that another point supersedes, taken out.
    pub superseded: Vec<PointId>,
}

impl LibraryAnswer {
    pub fn digest(&self) -> Digest32 {
        let mut b = Vec::new();
        b.extend_from_slice(b"om-hosted-library-answer-v1\0");
        b.extend_from_slice(&self.library.0);
        b.extend_from_slice(&(self.query.len() as u32).to_le_bytes());
        b.extend_from_slice(self.query.as_bytes());
        b.extend_from_slice(&self.k.to_le_bytes());
        b.extend_from_slice(&(self.hits.len() as u32).to_le_bytes());
        for h in &self.hits {
            b.extend_from_slice(&h.point.0);
            b.extend_from_slice(&h.entry.0);
        }
        b.extend_from_slice(&(self.superseded.len() as u32).to_le_bytes());
        for p in &self.superseded {
            b.extend_from_slice(&p.0);
        }
        sha256(&b)
    }
}

fn check_collection(name: &str) -> Result<(), OmError> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(OmError::Invalid(format!(
            "om-hosted library: a collection name is 1 to 64 letters, digits, '_' or '-' (bytes={})",
            name.len()
        )));
    }
    Ok(())
}

impl Library {
    pub fn new(client: Client, collection: &str) -> Result<Library, OmError> {
        check_collection(collection)?;
        Ok(Library {
            client,
            collection: collection.to_string(),
        })
    }

    /// A digest of what this library is: the endpoint (scheme, host, port,
    /// prefix), the collection, the vector, the model and the payload schema.
    /// No key.
    pub fn identity(&self) -> Digest32 {
        let mut b = Vec::new();
        b.extend_from_slice(IDENTITY_SCHEME);
        b.push(0);
        b.extend_from_slice(&self.client.endpoint().identity_bytes());
        b.push(0);
        b.extend_from_slice(self.collection.as_bytes());
        b.push(0);
        b.extend_from_slice(VECTOR.as_bytes());
        b.push(0);
        b.extend_from_slice(BM25_MODEL.as_bytes());
        b.extend_from_slice(&PAYLOAD_SCHEMA.to_le_bytes());
        sha256(&b)
    }

    pub fn collection(&self) -> &str {
        &self.collection
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    fn path(&self, tail: &str) -> String {
        format!("/collections/{}{tail}", self.collection)
    }

    fn refuse(&self, what: &str, detail: String) -> OmError {
        OmError::Refused(scrub(
            self.client.secret(),
            format!(
                "om-hosted library: {what} (endpoint={}, collection={}, {detail})",
                self.client.endpoint().authority(),
                self.collection
            ),
        ))
    }

    /// An answer that came and cannot be used.
    fn bad(&self, what: &str, detail: String) -> QueryError {
        QueryError {
            fault: LibraryFault::BadReply,
            status: 0,
            error: self.refuse(what, detail),
        }
    }

    /// Sends a call and reads `{"result":..,"status":"ok"}`. Another status
    /// is refused with the server's own error words, scrubbed and cut to 200
    /// characters. Every reply body that came is given to `raw`, whatever
    /// its status.
    fn call(
        &self,
        method: &str,
        tail: &str,
        body: Option<&[u8]>,
        raw: &mut Raw,
    ) -> Result<Node, QueryError> {
        let answer = self
            .client
            .try_call(method, &self.path(tail), body, MAX_ANSWER)
            .map_err(|e| QueryError {
                fault: match e.fault {
                    Fault::Unreachable => LibraryFault::Unreachable,
                    Fault::Tls => LibraryFault::TlsRefused,
                    Fault::BadAnswer | Fault::TooLarge => LibraryFault::BadReply,
                    Fault::NotSent => LibraryFault::NotAsked,
                },
                status: 0,
                error: e.into(),
            })?;
        let (status, body) = (answer.status, answer.body);
        raw.take(&body);
        let node = json::parse(&body);
        if status != 200 {
            let words = node
                .as_ref()
                .ok()
                .and_then(|n| n.get("status"))
                .and_then(|s| s.value.get("error"))
                .and_then(|e| e.value.as_str())
                // Scrubbed before the cut: a key cut in two is not found.
                .map(|t| scrub(self.client.secret(), t.to_string()))
                .map(|t| t.chars().take(200).collect::<String>())
                .unwrap_or_else(|| "none".to_string());
            return Err(QueryError {
                fault: LibraryFault::Refused,
                status,
                error: self.refuse(
                    "the library answered with an error status",
                    format!("status={status}, server=\"{words}\""),
                ),
            });
        }
        node.map_err(|e| self.bad("the answer is not JSON", format!("json=\"{e}\"")))
    }

    /// Whether the collection exists.
    pub fn exists(&self) -> Result<bool, OmError> {
        let r = self.client.call("GET", &self.path(""), None, MAX_ANSWER)?;
        match r.status {
            200 => Ok(true),
            404 => Ok(false),
            s => Err(self.refuse(
                "the collection check answered an error status",
                format!("status={s}"),
            )),
        }
    }

    /// Makes the collection when it is not there; answers whether it made it.
    pub fn ensure(&self) -> Result<bool, OmError> {
        if self.exists()? {
            return Ok(false);
        }
        let mut body = Vec::new();
        body.extend_from_slice(b"{\"sparse_vectors\":{");
        write_string(&mut body, VECTOR);
        body.extend_from_slice(b":{\"modifier\":\"idf\"}}}");
        self.call("PUT", "", Some(&body), &mut Raw::new())?;
        Ok(true)
    }

    /// The best `k` points for `text`, checked, superseded ones taken out.
    pub fn query(&self, text: &str, k: u32) -> Result<LibraryAnswer, OmError> {
        Ok(self.query_recorded(text, k)?.0)
    }

    /// [`Self::query`], with the digest of the raw reply beside the answer
    /// and the kind of a failure beside its words (packet LIB-PORT). The
    /// raw reply is the bodies of this query's calls as they came off the
    /// wire (the query's answer, then each page of the superseding scroll),
    /// hashed in order with their lengths. One query is at least two calls,
    /// each made once: nothing is retried here.
    pub fn query_recorded(
        &self,
        text: &str,
        k: u32,
    ) -> Result<(LibraryAnswer, Digest32), QueryError> {
        let not_asked = |why: String| QueryError::not_asked(OmError::Invalid(why));
        if text.trim().is_empty() || text.len() > 4096 {
            return Err(not_asked(format!(
                "om-hosted library: a query is 1 to 4096 bytes of text (bytes={})",
                text.len()
            )));
        }
        if k == 0 || k > MAX_K {
            return Err(not_asked(format!(
                "om-hosted library: k is 1 to {MAX_K} (k={k})"
            )));
        }
        let mut body = Vec::new();
        body.extend_from_slice(b"{\"query\":{\"text\":");
        write_string(&mut body, text);
        body.extend_from_slice(b",\"model\":");
        write_string(&mut body, BM25_MODEL);
        body.extend_from_slice(b"},\"using\":");
        write_string(&mut body, VECTOR);
        body.extend_from_slice(format!(",\"limit\":{k},\"with_payload\":true}}").as_bytes());
        let mut raw = Raw::new();
        let node = self.call("POST", "/points/query", Some(&body), &mut raw)?;
        let points = node
            .get("result")
            .and_then(|r| r.value.get("points"))
            .and_then(|p| p.value.as_array())
            .ok_or_else(|| self.bad("a query answer has no result.points array", String::new()))?;
        let found = self.hits(points)?;
        if found.len() > k as usize {
            return Err(self.bad(
                "a query answer holds more points than were asked for",
                format!("points={}, k={k}", found.len()),
            ));
        }
        let ids: Vec<PointId> = found.iter().map(|h| h.point).collect();
        let superseding = self.superseding(&ids, &mut raw)?;
        let gone: BTreeSet<PointId> = superseding
            .iter()
            .flat_map(|h| h.supersedes.iter().copied())
            .collect();
        let (superseded, hits): (Vec<LibraryHit>, Vec<LibraryHit>) =
            found.into_iter().partition(|h| gone.contains(&h.point));
        Ok((
            LibraryAnswer {
                library: self.identity(),
                query: text.to_string(),
                k,
                hits,
                superseded: superseded.into_iter().map(|h| h.point).collect(),
            },
            raw.digest(),
        ))
    }

    fn hits(&self, points: &[Node]) -> Result<Vec<LibraryHit>, QueryError> {
        let mut out = Vec::with_capacity(points.len());
        for p in points {
            let id = p
                .get("id")
                .and_then(|i| i.value.as_str())
                .ok_or_else(|| self.bad("a point's id is not a UUID string", String::new()))?;
            let payload = p.get("payload").map(|m| &m.value).ok_or_else(|| {
                self.bad("a point came without its payload", format!("point={id}"))
            })?;
            out.push(check_payload(id, payload).map_err(|e| QueryError {
                fault: LibraryFault::BadReply,
                status: 0,
                error: crate::endpoint::scrub_error(self.client.secret(), e),
            })?);
        }
        Ok(out)
    }

    /// The points with these ids that exist, checked.
    pub(crate) fn get(&self, ids: &[PointId]) -> Result<Vec<LibraryHit>, QueryError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut body = Vec::new();
        body.extend_from_slice(b"{\"ids\":[");
        for (i, id) in ids.iter().enumerate() {
            if i > 0 {
                body.push(b',');
            }
            write_string(&mut body, &id.text());
        }
        body.extend_from_slice(b"],\"with_payload\":true}");
        let node = self.call("POST", "/points", Some(&body), &mut Raw::new())?;
        let points = node
            .get("result")
            .and_then(|r| r.value.as_array())
            .ok_or_else(|| self.bad("a read answer has no result array", String::new()))?;
        self.hits(points)
    }

    /// Every point matching one filter condition, by scroll pages.
    fn scroll(&self, condition: &[u8], raw: &mut Raw) -> Result<Vec<LibraryHit>, QueryError> {
        let mut out = Vec::new();
        let mut offsets = BTreeSet::new();
        let mut offset: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let mut body = Vec::new();
            body.extend_from_slice(b"{\"filter\":{\"must\":[");
            body.extend_from_slice(condition);
            body.extend_from_slice(
                format!("]}},\"limit\":{PAGE},\"with_payload\":true").as_bytes(),
            );
            if let Some(o) = &offset {
                body.extend_from_slice(b",\"offset\":");
                write_string(&mut body, o);
            }
            body.push(b'}');
            let node = self.call("POST", "/points/scroll", Some(&body), raw)?;
            let result = node
                .get("result")
                .ok_or_else(|| self.bad("a scroll answer has no result", String::new()))?;
            let points = result
                .value
                .get("points")
                .and_then(|p| p.value.as_array())
                .ok_or_else(|| self.bad("a scroll answer has no points array", String::new()))?;
            if points.len() > PAGE as usize {
                return Err(self.bad(
                    "a scroll page holds more points than were asked for",
                    format!("points={}, limit={PAGE}", points.len()),
                ));
            }
            out.extend(self.hits(points)?);
            match result.value.get("next_page_offset").map(|m| &m.value) {
                None => return Ok(out),
                Some(n) if matches!(n.value, json::Value::Null) => return Ok(out),
                Some(n) => match n.as_str() {
                    Some(s) if offsets.insert(s.to_string()) => offset = Some(s.to_string()),
                    Some(_) => {
                        return Err(self.bad("a scroll offset came twice", String::new()));
                    }
                    None => {
                        return Err(self.bad("a scroll offset is not a point id", String::new()));
                    }
                },
            }
        }
        Err(self.bad(
            "a scroll goes on past the pages one reads",
            format!("limit={MAX_PAGES}"),
        ))
    }

    /// Every point read from `source`.
    pub fn by_source(&self, source: &str) -> Result<Vec<LibraryHit>, QueryError> {
        let mut c = Vec::new();
        c.extend_from_slice(b"{\"key\":\"source\",\"match\":{\"value\":");
        write_string(&mut c, source);
        c.extend_from_slice(b"}}");
        self.scroll(&c, &mut Raw::new())
    }

    /// Every point that supersedes one of `ids`.
    fn superseding(&self, ids: &[PointId], raw: &mut Raw) -> Result<Vec<LibraryHit>, QueryError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut c = Vec::new();
        c.extend_from_slice(b"{\"key\":\"supersedes\",\"match\":{\"any\":[");
        for (i, id) in ids.iter().enumerate() {
            if i > 0 {
                c.push(b',');
            }
            write_string(&mut c, &id.text());
        }
        c.extend_from_slice(b"]}}");
        self.scroll(&c, raw)
    }

    /// The exact body `upsert` sends for `entry`.
    pub fn upsert_body(entry: &ResearchEntry, supersedes: &[PointId]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"{\"points\":[{\"id\":");
        write_string(&mut b, &entry.point().text());
        b.extend_from_slice(b",\"vector\":{");
        write_string(&mut b, VECTOR);
        b.extend_from_slice(b":{\"text\":");
        write_string(&mut b, entry.text());
        b.extend_from_slice(b",\"model\":");
        write_string(&mut b, BM25_MODEL);
        b.extend_from_slice(
            format!("}}}},\"payload\":{{\"schema\":{PAYLOAD_SCHEMA},\"entry\":").as_bytes(),
        );
        write_string(&mut b, &hex(&entry.identity()));
        b.extend_from_slice(b",\"source\":");
        write_string(&mut b, entry.source());
        b.extend_from_slice(b",\"date_read\":");
        write_string(&mut b, entry.date_read());
        b.extend_from_slice(b",\"receipt\":");
        write_string(&mut b, &hex(&entry.receipt()));
        b.extend_from_slice(b",\"text\":");
        write_string(&mut b, entry.text());
        b.extend_from_slice(b",\"supersedes\":[");
        for (i, p) in supersedes.iter().enumerate() {
            if i > 0 {
                b.push(b',');
            }
            write_string(&mut b, &p.text());
        }
        b.extend_from_slice(b"]}}]}");
        b
    }

    /// Sends a body of [`Self::upsert_body`], waiting for the server to
    /// apply it.
    pub(crate) fn upsert(&self, body: &[u8]) -> Result<(), QueryError> {
        self.call("PUT", "/points?wait=true", Some(body), &mut Raw::new())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::endpoint::Endpoint;
    use std::time::Duration;

    fn lib() -> Library {
        let c = Client::new(
            Endpoint::parse("http://127.0.0.1:9", "--url").unwrap(),
            None,
            Duration::from_secs(1),
            None,
        )
        .unwrap();
        Library::new(c, "research").unwrap()
    }

    #[test]
    fn the_write_body_is_json_its_payload_reads_back() {
        let e = ResearchEntry::new(
            "https://qdrant.tech/documentation/edge/",
            "2026-12-20",
            Digest32([3; 32]),
            "Edge runs \"in process\"\nwith no server.",
            &[],
        )
        .unwrap();
        let sup = [PointId([1; 16])];
        let body = Library::upsert_body(&e, &sup);
        let node = json::parse(&body).unwrap();
        let point = &node.get("points").unwrap().value.as_array().unwrap()[0];
        let id = point.get("id").unwrap().value.as_str().unwrap();
        let hit = check_payload(id, &point.get("payload").unwrap().value).unwrap();
        assert_eq!(hit.text, e.text());
        assert_eq!(hit.supersedes, sup.to_vec());
        let doc = &point
            .get("vector")
            .unwrap()
            .value
            .get(VECTOR)
            .unwrap()
            .value;
        assert_eq!(doc.get("model").unwrap().value.as_str(), Some(BM25_MODEL));
    }

    #[test]
    fn identity_names_the_place_and_never_a_key() {
        let a = lib();
        let c = Client::new(
            Endpoint::parse("http://127.0.0.1:9", "--url").unwrap(),
            Some((
                KEY_HEADER.into(),
                crate::endpoint::tests_secret("K", "secret-1"),
            )),
            Duration::from_secs(1),
            None,
        )
        .unwrap();
        let b = Library::new(c, "research").unwrap();
        assert_eq!(a.identity(), b.identity());
        let c2 = Client::new(
            Endpoint::parse("http://127.0.0.1:10", "--url").unwrap(),
            None,
            Duration::from_secs(1),
            None,
        )
        .unwrap();
        assert_ne!(
            Library::new(c2, "research").unwrap().identity(),
            a.identity()
        );
        assert!(Library::new(lib().client, "bad/name").is_err());
    }

    #[test]
    fn a_query_is_bounded() {
        let l = lib();
        assert!(l.query("", 3).is_err());
        assert!(l.query("x", 0).is_err());
        assert!(l.query("x", MAX_K + 1).is_err());
    }
}
