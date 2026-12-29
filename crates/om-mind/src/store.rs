//! One copy of the mind in SurrealDB: the embedded local copy (`surrealkv://`)
//! or the canonical home (`ws://` on a server, or another embedded store).
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22; design
//! ONE_MIND.md §3.5.4). The engine is the published crate `surrealdb` 4.1.2
//! (Apache-2.0 for the SDK, BSL 1.1 for the core with its additional use
//! grant; source `surrealdb/surrealdb`), used through its public API only; no
//! source of it is copied. Built only with the `surreal` feature.
//!
//! What a row is. Every table stores the record's canonical encoding
//! ([`crate::record`]) as `body` (a SurrealDB `bytes` value), its id in hex as
//! `key` (also the record id), its bucket, and the hex strings a withdrawal
//! queries by (`run`, and a link's `src` and `dst`). No JSON is stored or
//! read: values cross the edge as SurrealDB's typed `bytes`, `string` and
//! `int` (rule 6 of §3.5.1).
//!
//! Every change goes through [`Store::apply`] or [`Store::replace_bucket`],
//! which write the records and the bucket summaries in one transaction, so a
//! crash leaves the summaries true to the rows.
//!
//! The SDK is async; this type is not. It owns a small Tokio runtime and
//! blocks on each call, so a caller on an async runtime must call it from a
//! blocking thread (`spawn_blocking`). It counts its own calls
//! ([`Store::calls`]): the served view never makes one (rule 1), and the tests
//! count to show it.

use crate::bucket::{bucket_of, Summary, BUCKETS};
use crate::record::{Record, Table};
use crate::sync::check;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use surrealdb::engine::any::{connect, Any};
use surrealdb::types::{Bytes, SurrealValue, Value};
use surrealdb::Surreal;

/// The schema version this build writes and reads. Another is refused.
pub const SCHEMA_VERSION: u32 = 1;

/// The namespace and database every copy of the mind uses.
pub const NAMESPACE: &str = "om";
pub const DATABASE: &str = "mind";

/// Most record ids one read of stored bodies asks for.
const CHUNK: usize = 512;

/// The longest any one call to a server home is waited for. A server that
/// takes a connection and never answers would hang the open otherwise. An
/// embedded copy has no such limit: its calls end with the disk's.
pub const HOME_WAIT: Duration = Duration::from_secs(30);

/// Most times a write is worked out again because another writer moved what it
/// was worked out from.
pub(crate) const TRIES: u32 = 64;

/// What the transaction of a write raises when a summary it read has moved.
const MOVED: &str = "om-mind summary moved";

/// One row as the store holds it: the key and the bytes, neither checked.
pub(crate) type Row = (String, Vec<u8>);

fn sv<T: SurrealValue>(t: T) -> Value {
    t.into_value()
}

fn hex(d: &Digest32) -> String {
    d.to_string()
}

pub(crate) fn unhex(s: &str) -> Result<Digest32, OmError> {
    om_ir::digest::unhex(s).map(Digest32).ok_or_else(|| {
        OmError::Refused(format!(
            "om-mind store: a stored key is not 64 lowercase hex characters (key={s})"
        ))
    })
}

fn summary_key(table: Table, bucket: u8) -> String {
    format!("{}-{bucket:03}", table.name())
}

/// One copy of the mind.
pub struct Store {
    db: Surreal<Any>,
    rt: tokio::runtime::Runtime,
    url: String,
    calls: AtomicU64,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Store")
            .field("url", &self.url)
            .field("calls", &self.calls.load(Ordering::Relaxed))
            .finish()
    }
}

impl Drop for Store {
    /// Shuts the engine down before the handle and the runtime go, so an
    /// embedded copy's directory lock is released when this returns (measured
    /// 2026-12-22: without it a reopen in the same process is refused with
    /// "LOCK is already locked"). An error here cannot be returned; every
    /// write was already committed when its call answered.
    fn drop(&mut self) {
        let db = &self.db;
        let _ = self.rt.block_on(async { db.shutdown().await });
    }
}

fn schema() -> String {
    let mut q = String::new();
    for t in Table::ALL {
        let n = t.name();
        q.push_str(&format!(
            "DEFINE TABLE IF NOT EXISTS {n} SCHEMAFULL;\n\
             DEFINE FIELD IF NOT EXISTS key ON {n} TYPE string;\n\
             DEFINE FIELD IF NOT EXISTS bucket ON {n} TYPE int;\n\
             DEFINE FIELD IF NOT EXISTS body ON {n} TYPE bytes;\n\
             DEFINE FIELD IF NOT EXISTS run ON {n} TYPE string;\n\
             DEFINE INDEX IF NOT EXISTS {n}_bucket ON {n} FIELDS bucket;\n\
             DEFINE INDEX IF NOT EXISTS {n}_run ON {n} FIELDS run;\n"
        ));
    }
    q.push_str(
        "DEFINE FIELD IF NOT EXISTS src ON link TYPE string;\n\
         DEFINE FIELD IF NOT EXISTS dst ON link TYPE string;\n\
         DEFINE INDEX IF NOT EXISTS link_src ON link FIELDS src;\n\
         DEFINE INDEX IF NOT EXISTS link_dst ON link FIELDS dst;\n\
         DEFINE TABLE IF NOT EXISTS summary SCHEMAFULL;\n\
         DEFINE FIELD IF NOT EXISTS key ON summary TYPE string;\n\
         DEFINE FIELD IF NOT EXISTS tab ON summary TYPE int;\n\
         DEFINE FIELD IF NOT EXISTS body ON summary TYPE bytes;\n\
         DEFINE INDEX IF NOT EXISTS summary_tab ON summary FIELDS tab;\n",
    );
    q
}

/// The extra fields a record's row carries, besides key, bucket and body.
fn row_fields(r: &Record) -> (String, Option<(String, String)>) {
    match r {
        Record::Atom(a) => (hex(&a.run), None),
        Record::Link(l) => (hex(&l.run), Some((hex(&l.from), hex(&l.to)))),
        Record::Trajectory(t) => (hex(&t.run), None),
        Record::Withdrawal(w) => (hex(&w.run), None),
    }
}

impl Store {
    /// Connects to `url` and checks (or writes, on an empty store) the schema
    /// version. `surrealkv://DIR` is an embedded copy; `ws://HOST:PORT` a
    /// server (feature `surreal-ws`). No in-memory engine is built in.
    pub fn open(url: &str) -> Result<Store, OmError> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|e| OmError::Refused(format!("om-mind store open: no runtime: {e}")))?;
        let err = |what: &str, e: surrealdb::Error| {
            OmError::Refused(format!("om-mind store open: {what}: {e} (url={url})"))
        };
        let db = waited(&rt, url, "open", async { connect(url).await })?
            .map_err(|e| err("cannot connect", e))?;
        waited(&rt, url, "open", async {
            db.use_ns(NAMESPACE).use_db(DATABASE).await
        })?
        .map_err(|e| err("cannot select om/mind", e))?;
        let s = Store {
            db,
            rt,
            url: url.to_string(),
            calls: AtomicU64::new(0),
        };
        // The version is read before anything but its own table is defined: a
        // store of another version is refused as it was found.
        s.query(
            "DEFINE TABLE IF NOT EXISTS meta SCHEMAFULL;\n\
             DEFINE FIELD IF NOT EXISTS schema ON meta TYPE int;",
            Vec::<(&str, Value)>::new(),
            "define schema version",
        )?;
        let mut res = s.query(
            "SELECT VALUE schema FROM ONLY meta:mind;",
            Vec::<(&str, Value)>::new(),
            "read schema",
        )?;
        let found: Option<i64> = res
            .take(0)
            .map_err(|e| err("cannot read the schema version", e))?;
        if let Some(v) = found.filter(|v| *v != i64::from(SCHEMA_VERSION)) {
            return Err(OmError::Refused(format!(
                "om-mind store open: the store holds schema version {v}, this build reads \
                 {SCHEMA_VERSION} (url={url})"
            )));
        }
        s.query(&schema(), Vec::<(&str, Value)>::new(), "define schema")?;
        if found.is_none() {
            s.query(
                "CREATE meta:mind SET schema = $v;",
                vec![("v", sv(i64::from(SCHEMA_VERSION)))],
                "write schema",
            )?;
        }
        Ok(s)
    }

    /// Where this copy is.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// How many calls this store has served since it was opened.
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    fn query<K: Into<String>>(
        &self,
        q: &str,
        binds: Vec<(K, Value)>,
        site: &str,
    ) -> Result<surrealdb::IndexedResults, OmError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let mut call = self.db.query(q.to_string());
        for (k, v) in binds {
            call = call.bind((k.into(), v));
        }
        let res = waited(&self.rt, &self.url, site, async { call.await })?.map_err(|e| {
            OmError::Refused(format!("om-mind store {site}: {e} (url={})", self.url))
        })?;
        let mut res = res;
        let errs = res.take_errors();
        if errs.is_empty() {
            return Ok(res);
        }
        // A failed transaction reports every statement as failed; name the
        // statement that failed first, with its own error.
        let mut errs: Vec<(usize, surrealdb::Error)> = errs.into_iter().collect();
        errs.sort_by_key(|(i, _)| *i);
        let first = errs
            .iter()
            .find(|(_, e)| !e.to_string().contains("failed transaction"))
            .unwrap_or(&errs[0]);
        Err(OmError::Refused(format!(
            "om-mind store {site}: statement {} of the query failed: {} ({} statements failed, url={})",
            first.0,
            first.1,
            errs.len(),
            self.url
        )))
    }

    /// Every bucket summary of `table`. A bucket with no stored summary is
    /// empty; a damaged one is an error.
    pub fn summaries(&self, table: Table) -> Result<Vec<Summary>, OmError> {
        self.stored_summaries(table)?
            .iter()
            .enumerate()
            .map(|(b, s)| summary_of(s.as_deref(), table, b as u8))
            .collect()
    }

    /// The bytes stored for every bucket summary of `table`, none where no
    /// summary is stored.
    pub(crate) fn stored_summaries(&self, table: Table) -> Result<Vec<Option<Vec<u8>>>, OmError> {
        let mut res = self.query(
            "SELECT VALUE [key, body] FROM summary WHERE tab = $t;",
            vec![("t", sv(i64::from(table.code())))],
            "read summaries",
        )?;
        let rows: Vec<(String, Bytes)> = res.take(0).map_err(|e| {
            OmError::Refused(format!(
                "om-mind store read summaries: {e} (table={}, url={})",
                table.name(),
                self.url
            ))
        })?;
        let mut out = vec![None; BUCKETS];
        for (key, body) in rows {
            let b: u8 = key
                .rsplit('-')
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| {
                    OmError::Refused(format!(
                        "om-mind store: a summary key does not name a bucket (key={key})"
                    ))
                })?;
            out[b as usize] = Some(body.to_vec());
        }
        Ok(out)
    }

    /// Every row of `table`, by the bucket its row names, each bucket's rows
    /// sorted by key. Not checked.
    pub(crate) fn table_rows(&self, table: Table) -> Result<Vec<Vec<Row>>, OmError> {
        let q = format!(
            "SELECT VALUE [key, body, bucket] FROM {} ORDER BY key;",
            table.name()
        );
        let mut res = self.query(&q, Vec::<(&str, Value)>::new(), "read table")?;
        let rows: Vec<(String, Bytes, i64)> = res.take(0).map_err(|e| {
            OmError::Refused(format!(
                "om-mind store read table: {e} (table={}, url={})",
                table.name(),
                self.url
            ))
        })?;
        let mut out = vec![Vec::new(); BUCKETS];
        for (key, body, bucket) in rows {
            // A bucket number out of range is damage; bucket 0 then holds a
            // row that is not its own, and says so.
            let b = usize::from(u8::try_from(bucket).unwrap_or(0));
            out[b].push((key, body.to_vec()));
        }
        Ok(out)
    }

    /// Every withdrawal row as `(key, body, run)`, the run column being what
    /// still says which run a row withdraws when its bytes no longer do.
    pub(crate) fn withdrawal_rows(&self) -> Result<Vec<(String, Vec<u8>, String)>, OmError> {
        let mut res = self.query(
            "SELECT VALUE [key, body, run] FROM withdrawal;",
            Vec::<(&str, Value)>::new(),
            "read withdrawals",
        )?;
        let rows: Vec<(String, Bytes, String)> = res.take(0).map_err(|e| {
            OmError::Refused(format!(
                "om-mind store read withdrawals: {e} (url={})",
                self.url
            ))
        })?;
        Ok(rows
            .into_iter()
            .map(|(k, b, r)| (k, b.to_vec(), r))
            .collect())
    }

    /// The rows of one bucket, as `(key, body)`, sorted by key. Not checked:
    /// [`crate::sync`] and the load check every row.
    pub fn bucket_rows(&self, table: Table, bucket: u8) -> Result<Vec<Row>, OmError> {
        let q = format!(
            "SELECT VALUE [key, body] FROM {} WHERE bucket = $b ORDER BY key;",
            table.name()
        );
        let mut res = self.query(&q, vec![("b", sv(i64::from(bucket)))], "read bucket")?;
        let rows: Vec<(String, Bytes)> = res.take(0).map_err(|e| {
            OmError::Refused(format!(
                "om-mind store read bucket: {e} (table={}, bucket={bucket}, url={})",
                table.name(),
                self.url
            ))
        })?;
        Ok(rows.into_iter().map(|(k, b)| (k, b.to_vec())).collect())
    }

    /// The rows of `table` whose `run` is `run`, as `(key, body)`.
    pub fn rows_of_run(
        &self,
        table: Table,
        run: &Digest32,
    ) -> Result<Vec<(Digest32, Vec<u8>)>, OmError> {
        let q = format!(
            "SELECT VALUE [key, body] FROM {} WHERE run = $r;",
            table.name()
        );
        self.rows(&q, vec![("r", sv(hex(run)))], "rows of run")
    }

    /// The links that start or end at one of `atoms`, as `(key, body)`.
    pub fn links_touching(&self, atoms: &[Digest32]) -> Result<Vec<(Digest32, Vec<u8>)>, OmError> {
        if atoms.is_empty() {
            return Ok(Vec::new());
        }
        let keys: Vec<String> = atoms.iter().map(hex).collect();
        self.rows(
            "SELECT VALUE [key, body] FROM link WHERE src IN $a OR dst IN $a;",
            vec![("a", sv(keys))],
            "links touching",
        )
    }

    fn rows<K: Into<String>>(
        &self,
        q: &str,
        binds: Vec<(K, Value)>,
        site: &str,
    ) -> Result<Vec<(Digest32, Vec<u8>)>, OmError> {
        let mut res = self.query(q, binds, site)?;
        let rows: Vec<(String, Bytes)> = res.take(0).map_err(|e| {
            OmError::Refused(format!("om-mind store {site}: {e} (url={})", self.url))
        })?;
        rows.into_iter()
            .map(|(k, b)| Ok((unhex(&k)?, b.to_vec())))
            .collect()
    }

    /// Writes `puts` (insert or replace) and deletes `deletes`, with the
    /// summaries of every bucket they touch, all in one transaction. Each
    /// record is checked first; nothing is written when one fails, or when two
    /// different records in `puts` share an id.
    pub fn apply(&self, puts: &[Record], deletes: &[(Table, Digest32)]) -> Result<(), OmError> {
        for r in puts {
            r.check()?;
        }
        // One record per id: an identical repeat is written once, two
        // different records under one id are refused (each would count in the
        // summary while only one row exists).
        let mut seen: BTreeMap<(Table, [u8; 32]), Vec<u8>> = BTreeMap::new();
        let mut unique: Vec<&Record> = Vec::with_capacity(puts.len());
        for r in puts {
            let body = r.encode();
            match seen.get(&(r.table(), r.id().0)) {
                Some(prev) if *prev == body => continue,
                Some(_) => {
                    return Err(OmError::Invalid(format!(
                    "om-mind store apply: two different {} records under one id {} in one write",
                    r.table().name(),
                    r.id()
                )))
                }
                None => {
                    seen.insert((r.table(), r.id().0), body);
                    unique.push(r);
                }
            }
        }
        // Another writer of this store (a second thread, or a second machine
        // at a server home) may commit between the reads below and the write.
        // The write then changes nothing, and is worked out again.
        for attempt in 1..=TRIES {
            match self.apply_once(&unique, deletes) {
                Err(e) if moved(&e) && attempt < TRIES => {
                    std::thread::sleep(Duration::from_millis(u64::from(attempt.min(20))));
                }
                done => return done,
            }
        }
        unreachable!("the last try returns")
    }

    /// One try of [`Store::apply`]: the summaries are worked out from what is
    /// read here, and the transaction refuses if one of them has moved since.
    fn apply_once(&self, puts: &[&Record], deletes: &[(Table, Digest32)]) -> Result<(), OmError> {
        // The current bytes of every row touched, so each summary changes by
        // exactly what is removed and added.
        let mut touched: BTreeMap<(Table, u8), Vec<Digest32>> = BTreeMap::new();
        for r in puts {
            let id = r.id();
            touched
                .entry((r.table(), bucket_of(&id)))
                .or_default()
                .push(id);
        }
        for (t, id) in deletes {
            touched.entry((*t, bucket_of(id))).or_default().push(*id);
        }
        let mut sums: BTreeMap<(Table, u8), Summary> = BTreeMap::new();
        let mut old: BTreeMap<(Table, Digest32), Vec<u8>> = BTreeMap::new();
        let mut read: BTreeMap<Table, Vec<Option<Vec<u8>>>> = BTreeMap::new();
        let mut stmts: Vec<String> = Vec::new();
        let mut binds: Vec<(String, Value)> = Vec::new();
        for (j, (t, b)) in touched.keys().enumerate() {
            if !read.contains_key(t) {
                read.insert(*t, self.stored_summaries(*t)?);
            }
            let stored = read[t][usize::from(*b)].as_deref();
            // A damaged summary stays wrong whatever is added to it, so the
            // bucket stays refused until a sync rebuilds it from its rows.
            sums.insert((*t, *b), summary_of(stored, *t, *b).unwrap_or_default());
            guard(&mut stmts, &mut binds, j, (*t, *b), stored);
        }
        for ((t, b), ids) in &touched {
            for (id, body) in self.bodies(*t, ids)? {
                old.insert((*t, id), body);
            }
            // A damaged row that goes, or is written again, leaves the sum
            // wrong for good. Where every other row passes, the bucket is
            // summed again from its rows.
            let damaged = |id: &Digest32| {
                old.get(&(*t, *id))
                    .is_some_and(|body| Record::from_row(*t, id, body).is_err())
            };
            if !ids.iter().any(damaged) {
                continue;
            }
            let rows = self.bucket_rows(*t, *b)?;
            let bad = check(*t, *b, &rows, None).bad;
            if bad.iter().all(|k| ids.iter().any(|id| hex(id) == *k)) {
                let now = Summary::of(rows.iter().map(|(_, body)| body.as_slice()));
                sums.insert((*t, *b), now);
            }
        }

        let mut i = 0usize;
        for (t, id) in deletes {
            if let Some(body) = old.remove(&(*t, *id)) {
                if let Some(s) = sums.get_mut(&(*t, bucket_of(id))) {
                    s.remove(&body);
                }
                stmts.push(format!("DELETE type::record('{}', $k{i});", t.name()));
                binds.push((format!("k{i}"), sv(hex(id))));
                i += 1;
            }
        }
        for r in puts {
            let id = r.id();
            let t = r.table();
            let body = r.encode();
            let s = sums.entry((t, bucket_of(&id))).or_default();
            if let Some(prev) = old.remove(&(t, id)) {
                if prev == body {
                    continue;
                }
                s.remove(&prev);
            }
            s.add(&body);
            let (run, ends) = row_fields(r);
            let mut set = format!(
                "UPSERT type::record('{}', $k{i}) SET key = $k{i}, bucket = $b{i}, body = $y{i}, run = $r{i}",
                t.name()
            );
            binds.push((format!("k{i}"), sv(hex(&id))));
            binds.push((format!("b{i}"), sv(i64::from(bucket_of(&id)))));
            binds.push((format!("y{i}"), sv(Bytes::from(body))));
            binds.push((format!("r{i}"), sv(run)));
            if let Some((src, dst)) = ends {
                set.push_str(&format!(", src = $s{i}, dst = $d{i}"));
                binds.push((format!("s{i}"), sv(src)));
                binds.push((format!("d{i}"), sv(dst)));
            }
            set.push(';');
            stmts.push(set);
            i += 1;
        }
        for ((t, b), s) in &sums {
            stmts.push(format!(
                "UPSERT type::record('summary', $k{i}) SET key = $k{i}, tab = $t{i}, body = $y{i};"
            ));
            binds.push((format!("k{i}"), sv(summary_key(*t, *b))));
            binds.push((format!("t{i}"), sv(i64::from(t.code()))));
            binds.push((format!("y{i}"), sv(Bytes::from(s.encode(*t, *b)))));
            i += 1;
        }
        // One transaction: the summaries are true to the rows after every
        // commit.
        self.transaction(stmts, binds, "apply")
    }

    fn transaction(
        &self,
        stmts: Vec<String>,
        binds: Vec<(String, Value)>,
        site: &str,
    ) -> Result<(), OmError> {
        if stmts.is_empty() {
            return Ok(());
        }
        let mut q = String::from("BEGIN TRANSACTION;\n");
        for s in &stmts {
            q.push_str(s);
            q.push('\n');
        }
        q.push_str("COMMIT TRANSACTION;");
        let b: Vec<(&str, Value)> = binds.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        self.query(&q, b, site).map(|_| ())
    }

    /// The stored bodies of `ids` in `table` (absent ids are left out), with
    /// the id each body's key names.
    fn bodies(&self, table: Table, ids: &[Digest32]) -> Result<Vec<(Digest32, Vec<u8>)>, OmError> {
        let mut out = Vec::new();
        // Read by record id, never by a scan: a `WHERE key IN` filter has no
        // index and read the whole table once a bucket (measured, MIND-G6:
        // 100,000 atoms took 1,687 s to mint that way).
        for chunk in ids.chunks(CHUNK) {
            let targets: Vec<String> = (0..chunk.len())
                .map(|i| format!("type::record('{}', $k{i})", table.name()))
                .collect();
            let q = format!("SELECT VALUE [key, body] FROM {};", targets.join(", "));
            let binds: Vec<(String, Value)> = chunk
                .iter()
                .enumerate()
                .map(|(i, id)| (format!("k{i}"), sv(hex(id))))
                .collect();
            out.extend(self.rows(&q, binds, "read bodies")?);
        }
        Ok(out)
    }

    /// Replaces one bucket with exactly `records` and sets its summary to
    /// theirs, in one transaction that refuses when the stored summary is no
    /// longer `expect` (another writer moved the bucket since it was read). The
    /// caller has checked the records and that each is of this table and
    /// bucket ([`crate::sync`] reads them through its own check).
    pub(crate) fn replace_bucket(
        &self,
        table: Table,
        bucket: u8,
        records: &[Record],
        expect: Option<&[u8]>,
    ) -> Result<(), OmError> {
        let mut stmts = Vec::new();
        let mut binds: Vec<(String, Value)> = vec![("bk".to_string(), sv(i64::from(bucket)))];
        guard(&mut stmts, &mut binds, 0, (table, bucket), expect);
        stmts.push(format!("DELETE {} WHERE bucket = $bk;", table.name()));
        let mut sum = Summary::EMPTY;
        for (i, r) in records.iter().enumerate() {
            let id = r.id();
            let body = r.encode();
            sum.add(&body);
            let (run, ends) = row_fields(r);
            let mut set = format!(
                "CREATE type::record('{}', $k{i}) SET key = $k{i}, bucket = $bk, body = $y{i}, run = $r{i}",
                table.name()
            );
            binds.push((format!("k{i}"), sv(hex(&id))));
            binds.push((format!("y{i}"), sv(Bytes::from(body))));
            binds.push((format!("r{i}"), sv(run)));
            if let Some((src, dst)) = ends {
                set.push_str(&format!(", src = $s{i}, dst = $d{i}"));
                binds.push((format!("s{i}"), sv(src)));
                binds.push((format!("d{i}"), sv(dst)));
            }
            set.push(';');
            stmts.push(set);
        }
        stmts.push(
            "UPSERT type::record('summary', $sk) SET key = $sk, tab = $st, body = $sy;".to_string(),
        );
        binds.push(("sk".to_string(), sv(summary_key(table, bucket))));
        binds.push(("st".to_string(), sv(i64::from(table.code()))));
        binds.push(("sy".to_string(), sv(Bytes::from(sum.encode(table, bucket)))));
        self.transaction(stmts, binds, "replace bucket")
    }

    /// Fault injection for the tests, which damage a store as a disk would:
    /// one statement, with `$k` and `$y` bound.
    #[cfg(feature = "fault-hooks")]
    pub fn raw(&self, q: &str, key: &str, body: &[u8]) -> Result<(), OmError> {
        let binds = vec![
            ("k", sv(key.to_string())),
            ("y", sv(Bytes::from(body.to_vec()))),
        ];
        self.query(q, binds, "fault hook").map(|_| ())
    }
}

/// The summary stored bytes hold; none stored is the empty summary.
pub(crate) fn summary_of(
    stored: Option<&[u8]>,
    table: Table,
    bucket: u8,
) -> Result<Summary, OmError> {
    match stored {
        None => Ok(Summary::EMPTY),
        Some(body) => Summary::decode(body, table, bucket),
    }
}

/// Adds the statement that makes a transaction refuse when the summary of
/// `(table, bucket)` is no longer `stored`.
fn guard(
    stmts: &mut Vec<String>,
    binds: &mut Vec<(String, Value)>,
    j: usize,
    (table, bucket): (Table, u8),
    stored: Option<&[u8]>,
) {
    stmts.push(format!(
        "IF (SELECT VALUE body FROM ONLY type::record('summary', $g{j})) != $o{j} {{ THROW '{MOVED}' }};"
    ));
    binds.push((format!("g{j}"), sv(summary_key(table, bucket))));
    let old = match stored {
        Some(body) => sv(Bytes::from(body.to_vec())),
        None => Value::None,
    };
    binds.push((format!("o{j}"), old));
}

/// Whether a write failed only because another writer got there first.
pub(crate) fn moved(e: &OmError) -> bool {
    let said = e.to_string();
    said.contains(MOVED) || said.contains("Transaction conflict")
}

/// Runs `call` to its end, or for a server home no longer than [`HOME_WAIT`].
fn waited<T>(
    rt: &tokio::runtime::Runtime,
    url: &str,
    site: &str,
    call: impl std::future::Future<Output = T>,
) -> Result<T, OmError> {
    if !url.starts_with("ws") {
        return Ok(rt.block_on(call));
    }
    rt.block_on(async { tokio::time::timeout(HOME_WAIT, call).await })
        .map_err(|_| {
            OmError::Refused(format!(
                "om-mind store {site}: the server did not answer in {} s (url={url})",
                HOME_WAIT.as_secs()
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::{connect, moved, unhex, Store, Value, DATABASE, NAMESPACE};
    use crate::record::Table;

    /// Two writers meet here by chance only, so the stale read is handed in.
    #[test]
    fn a_bucket_is_not_replaced_under_a_summary_that_has_moved() {
        let dir = std::env::temp_dir().join(format!("om-mind-guard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = Store::open(&format!("surrealkv://{}", dir.display())).unwrap();
        let e = s
            .replace_bucket(Table::Atom, 0, &[], Some(b"read before"))
            .unwrap_err();
        assert!(moved(&e), "{e}");
        assert_eq!(s.stored_summaries(Table::Atom).unwrap()[0], None);
        s.replace_bucket(Table::Atom, 0, &[], None).unwrap();
        assert!(s.stored_summaries(Table::Atom).unwrap()[0].is_some());
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_store_of_another_version_is_refused_as_it_was_found() {
        let dir = std::env::temp_dir().join(format!("om-mind-version-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let url = format!("surrealkv://{}", dir.display());
        Store::open(&url)
            .unwrap()
            .raw(
                "REMOVE TABLE atom; UPDATE meta:mind SET schema = 2;",
                "",
                &[],
            )
            .unwrap();
        let e = Store::open(&url).unwrap_err().to_string();
        assert!(e.contains("schema version 2"), "{e}");
        let rt = tokio::runtime::Runtime::new().unwrap();
        let tables = rt.block_on(async {
            let db = connect(&url).await.unwrap();
            db.use_ns(NAMESPACE).use_db(DATABASE).await.unwrap();
            let mut res = db.query("INFO FOR DB;").await.unwrap();
            let v: Value = res.take(0).unwrap();
            let _ = db.shutdown().await;
            format!("{v:?}")
        });
        assert!(tables.contains("TABLE link"), "{tables}");
        assert!(!tables.contains("TABLE atom"), "{tables}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_key_of_64_bytes_that_is_not_ascii_is_refused_and_does_not_panic() {
        assert!(unhex(&format!("a\u{e9}{}", "0".repeat(61))).is_err());
        assert_eq!(unhex(&"0".repeat(64)).unwrap().0, [0; 32]);
    }

    #[test]
    fn a_key_in_upper_case_is_refused() {
        assert!(unhex(&"AB".repeat(32)).is_err());
    }
}
