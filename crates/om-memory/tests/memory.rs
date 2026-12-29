//! Provenance: written in this repository (packet MEM-1, 2026-12-18) for the
//! R22 card `evidence/review/harness-r22.txt` (H-LIB-1, H-LIB-4, and the three
//! planted faults of packet MEM-1). Real shards in temporary directories; no
//! stand-in for the engine. Run with `--features edge`.
#![cfg(feature = "edge")]

mod common;

use common::{corpus_query, corpus_text, digest_of, TempDir};
use om_ir::digest::Digest32;
use om_ir::OmError;
use om_memory::{
    open, Entry, EntryId, Memory, IDENTITY_FILE, MAX_SOURCES, SCHEMA_VERSION, SHARD_DIR,
};
use qdrant_edge::external::serde_json::Value;
use qdrant_edge::{
    EdgeShard, PointId, PointInsertOperations, PointOperations, PointStruct,
    RetrieveRequestBuilder, UpdateOperation, Vectors, WithPayloadInterface, WithVector,
};
use std::path::Path;

fn entry(i: u64, receipt_group: u64) -> Entry {
    Entry::new(
        corpus_text(i),
        digest_of("receipt", receipt_group),
        vec![digest_of("source", i), digest_of("source", i + 1_000_000)],
    )
    .unwrap()
}

fn message(err: &OmError) -> String {
    match err {
        OmError::Refused(m) | OmError::Invalid(m) => m.clone(),
        other => format!("{other:?}"),
    }
}

/// Rewrites one stored point's payload in place, keeping its vector. The
/// memory must be dropped first: one process owns a shard directory.
fn tamper(
    dir: &Path,
    id: EntryId,
    change: impl FnOnce(&mut qdrant_edge::external::serde_json::Map<String, Value>),
) {
    let shard = EdgeShard::load(&dir.join(SHARD_DIR), None).unwrap();
    let point_id = PointId::Uuid(qdrant_edge::external::uuid::Uuid::from_bytes(id.0));
    let record = shard
        .retrieve(
            RetrieveRequestBuilder::new(vec![point_id])
                .with_payload(WithPayloadInterface::Bool(true))
                .with_vector(WithVector::Bool(true))
                .build(),
        )
        .unwrap()
        .into_iter()
        .next()
        .expect("the point to tamper with is stored");
    let mut payload = record.payload.unwrap().0;
    change(&mut payload);
    let point = PointStruct::new(
        record.id,
        Vectors(record.vector.expect("vectors were asked for")),
        Value::Object(payload),
    );
    shard
        .update(UpdateOperation::PointOperation(
            PointOperations::UpsertPoints(PointInsertOperations::PointsList(vec![point.into()])),
        ))
        .unwrap();
}

fn fill(memory: &mut Memory, n: u64, group_size: u64) {
    for i in 0..n {
        memory.commit(&entry(i, i / group_size)).unwrap();
    }
}

#[test]
fn commit_then_recall_finds_it() {
    let dir = TempDir::new("commit-recall");
    let mut memory = open(dir.path()).unwrap();
    let wanted = Entry::new(
        "The ingest queue rejects new work at depth one hundred and has no dead letter path.",
        digest_of("receipt", 77),
        vec![digest_of("source", 5)],
    )
    .unwrap();
    fill(&mut memory, 200, 20);
    let committed = memory.commit(&wanted).unwrap();
    assert!(!committed.already_present);
    assert_eq!(committed.id, wanted.id());
    let answer = memory.recall("ingest queue dead letter", 5).unwrap();
    let top = &answer.hits()[0];
    assert_eq!(top.id, wanted.id());
    assert_eq!(top.entry, wanted);
    assert_eq!(top.entry.receipt(), digest_of("receipt", 77));
    assert_eq!(top.entry.sources(), wanted.sources());
    assert!(top.score > 0.0);
    assert_ne!(answer.digest(), Digest32::ZERO);
}

#[test]
fn committing_the_same_entry_twice_is_idempotent() {
    let dir = TempDir::new("idempotent");
    let mut memory = open(dir.path()).unwrap();
    let e = entry(1, 1);
    let first = memory.commit(&e).unwrap();
    let before = memory.recall(&corpus_query(1), 3).unwrap();
    let second = memory.commit(&e).unwrap();
    assert!(!first.already_present);
    assert!(second.already_present);
    assert_eq!(first.id, second.id);
    assert_eq!(memory.len().unwrap(), 1);
    assert_eq!(memory.recall(&corpus_query(1), 3).unwrap(), before);
    // The same sources in another order are the same entry.
    let reordered = Entry::new(
        e.summary(),
        e.receipt(),
        e.sources().iter().rev().copied().collect(),
    )
    .unwrap();
    assert!(memory.commit(&reordered).unwrap().already_present);
    assert_eq!(memory.len().unwrap(), 1);
}

#[test]
fn entries_survive_a_reload_and_the_identity_is_kept() {
    let dir = TempDir::new("reload");
    let identity;
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 100, 10);
        identity = memory.identity();
    }
    let memory = open(dir.path()).unwrap();
    assert_eq!(memory.identity(), identity);
    assert_eq!(memory.len().unwrap(), 100);
    assert_eq!(memory.verify().unwrap(), 100);
}

#[test]
fn h_lib_4_same_shard_same_query_same_answer_over_1000_repeats_and_a_reload() {
    let dir = TempDir::new("h-lib-4");
    let queries: Vec<String> = (0..20).map(|i| corpus_query(i * 13)).collect();
    let mut first_digests = Vec::new();
    let mut first_scores: Vec<Vec<u32>> = Vec::new();
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 500, 25);
        for q in &queries {
            let a = memory.recall(q, 8).unwrap();
            assert!(!a.hits().is_empty());
            first_digests.push(a.digest());
            first_scores.push(a.hits().iter().map(|h| h.score.to_bits()).collect());
        }
        for q_at in 0..queries.len() {
            for repeat in 0..1_000 {
                let again = memory.recall(&queries[q_at], 8).unwrap();
                assert_eq!(
                    again.digest(),
                    first_digests[q_at],
                    "query {q_at} repeat {repeat}"
                );
                let bits: Vec<u32> = again.hits().iter().map(|h| h.score.to_bits()).collect();
                assert_eq!(
                    bits, first_scores[q_at],
                    "score bits, query {q_at} repeat {repeat}"
                );
            }
        }
    }
    // Reload: drop (done above), open again.
    let memory = open(dir.path()).unwrap();
    for (q_at, q) in queries.iter().enumerate() {
        let after = memory.recall(q, 8).unwrap();
        assert_eq!(
            after.digest(),
            first_digests[q_at],
            "after reload, query {q_at}"
        );
        let bits: Vec<u32> = after.hits().iter().map(|h| h.score.to_bits()).collect();
        assert_eq!(
            bits, first_scores[q_at],
            "score bits after reload, query {q_at}"
        );
    }
}

/// What this measures and prints (it asserts only what H-LIB-4 states: the
/// answer digest and, here, the score bits, across repeats and a reload):
/// the same questions after `optimize()` and in a second shard that received
/// the same entries in the reverse order. Those two are reported, not
/// asserted, because nothing promises them.
#[test]
fn score_bit_stability_across_optimize_and_build_order_is_measured() {
    let dir_a = TempDir::new("bits-a");
    let dir_b = TempDir::new("bits-b");
    let queries: Vec<String> = (0..50).map(|i| corpus_query(i * 7)).collect();
    let n = 1_500u64;
    let mut a = open(dir_a.path()).unwrap();
    fill(&mut a, n, 30);
    let mut b = open(dir_b.path()).unwrap();
    for i in (0..n).rev() {
        b.commit(&entry(i, i / 30)).unwrap();
    }
    let bits = |m: &Memory| -> Vec<(common_digest::D, Vec<u32>)> {
        queries
            .iter()
            .map(|q| {
                let ans = m.recall(q, 10).unwrap();
                (
                    common_digest::D(ans.digest()),
                    ans.hits().iter().map(|h| h.score.to_bits()).collect(),
                )
            })
            .collect()
    };
    let base = bits(&a);
    let reversed = bits(&b);
    let optimized_changed = a.optimize().unwrap();
    let optimized = bits(&a);
    let count = |x: &Vec<(common_digest::D, Vec<u32>)>, y: &Vec<(common_digest::D, Vec<u32>)>| {
        let digest_equal = x.iter().zip(y).filter(|(p, q)| p.0 == q.0).count();
        let bits_equal = x.iter().zip(y).filter(|(p, q)| p.1 == q.1).count();
        (digest_equal, bits_equal)
    };
    let (d1, b1) = count(&base, &reversed);
    let (d2, b2) = count(&base, &optimized);
    println!(
        "score_bits entries={n} queries={} reverse_build: answer_digest_equal={d1} score_bits_equal={b1} | optimize(changed={optimized_changed}): answer_digest_equal={d2} score_bits_equal={b2}",
        queries.len()
    );
    // Reload after optimize must still equal the optimized state (H-LIB-4 on the built index).
    drop(a);
    let a = open(dir_a.path()).unwrap();
    let reloaded = bits(&a);
    let (d3, b3) = count(&optimized, &reloaded);
    println!(
        "score_bits after optimize and reload: answer_digest_equal={d3} score_bits_equal={b3}"
    );
    assert_eq!(d3, queries.len());
    assert_eq!(b3, queries.len());
}

mod common_digest {
    use om_ir::digest::Digest32;
    #[derive(PartialEq)]
    pub struct D(pub Digest32);
}

#[test]
fn h_lib_1_no_network_is_needed() {
    // (1) The closure of the crate with the feature on holds no HTTP, TLS or
    // RPC client. Read from the committed lock file, which lists every package
    // any feature can pull, so this is an over-count: a package absent here is
    // absent for sure. (2) The whole flow below runs in a process that has
    // opened no socket (checked outside the test, by running this binary in a
    // network namespace with no interface; see the packet report).
    let lock = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock"))
        .expect("the workspace lock file");
    let closure = lock_closure(&lock, "om-memory");
    assert!(
        closure.contains("qdrant-edge"),
        "the closure walk found the engine"
    );
    assert!(
        closure.len() > 100,
        "the closure walk found {} packages",
        closure.len()
    );
    for client in [
        "reqwest",
        "hyper",
        "hyper-util",
        "h2",
        "ureq",
        "isahc",
        "attohttpc",
        "curl",
        "curl-sys",
        "surf",
        "tonic",
        "tungstenite",
        "rustls",
        "native-tls",
        "openssl",
        "openssl-sys",
        "webpki",
        "tokio-rustls",
        "http",
        "httparse",
    ] {
        assert!(
            !closure.contains(client),
            "{client} is in the closure of om-memory with the edge feature"
        );
    }
    // The flow: open, commit, recall, withdraw, reload, verify.
    let dir = TempDir::new("h-lib-1");
    let mut memory = open(dir.path()).unwrap();
    fill(&mut memory, 60, 20);
    assert_eq!(
        memory.recall(&corpus_query(3), 5).unwrap().hits()[0].entry,
        entry(3, 0)
    );
    assert_eq!(memory.withdraw(digest_of("receipt", 1)).unwrap(), 20);
    drop(memory);
    let memory = open(dir.path()).unwrap();
    assert_eq!(memory.verify().unwrap(), 40);
}

/// Package names reachable from `root` in a Cargo.lock, by name only (a name
/// with two versions counts as one node; that only widens the set).
fn lock_closure(lock: &str, root: &str) -> std::collections::BTreeSet<String> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for block in lock.split("[[package]]").skip(1) {
        let mut name = None;
        let mut list = Vec::new();
        let mut in_deps = false;
        for line in block.lines() {
            if let Some(n) = line.strip_prefix("name = \"") {
                name = Some(n.trim_end_matches('"').to_string());
            } else if line.starts_with("dependencies = [") {
                in_deps = true;
            } else if in_deps {
                if line.starts_with(']') {
                    in_deps = false;
                } else if let Some(d) = line.trim().strip_prefix('"') {
                    let d = d.trim_end_matches(',').trim_end_matches('"');
                    list.push(d.split(' ').next().unwrap().to_string());
                }
            }
        }
        if let Some(n) = name {
            deps.entry(n).or_default().extend(list);
        }
    }
    let mut seen = BTreeSet::new();
    let mut stack = vec![root.to_string()];
    while let Some(n) = stack.pop() {
        if !seen.insert(n.clone()) {
            continue;
        }
        if let Some(next) = deps.get(&n) {
            stack.extend(next.iter().cloned());
        }
    }
    seen
}

#[test]
fn withdrawal_removes_exactly_one_receipts_points() {
    let dir = TempDir::new("withdraw");
    let mut memory = open(dir.path()).unwrap();
    // 60 entries, three receipts of 20.
    fill(&mut memory, 60, 20);
    let doomed = digest_of("receipt", 1);
    let doomed_ids: Vec<EntryId> = (20..40).map(|i| entry(i, 1).id()).collect();
    let others: Vec<Entry> = (0..20).chain(40..60).map(|i| entry(i, i / 20)).collect();

    assert_eq!(memory.withdraw(doomed).unwrap(), 20);
    assert_eq!(memory.len().unwrap(), 40);
    // None of the withdrawn is recallable, whatever the query; all the rest still are, intact.
    for i in 20..40 {
        let ans = memory.recall(&corpus_query(i), 60).unwrap();
        assert!(
            ans.hits().iter().all(|h| !doomed_ids.contains(&h.id)),
            "entry {i}"
        );
    }
    for e in &others {
        let ans = memory
            .recall(&common::corpus_query_of(e.summary()), 60)
            .unwrap();
        let hit = ans
            .hits()
            .iter()
            .find(|h| h.id == e.id())
            .expect("another receipt's entry is kept");
        assert_eq!(hit.entry, *e);
    }
    assert_eq!(memory.verify().unwrap(), 40);
    // A second withdrawal finds nothing; an unknown receipt finds nothing.
    assert_eq!(memory.withdraw(doomed).unwrap(), 0);
    assert_eq!(memory.withdraw(digest_of("receipt", 999)).unwrap(), 0);
    assert!(matches!(
        memory.withdraw(Digest32::ZERO),
        Err(OmError::Invalid(_))
    ));
    // It holds across a reload, and the same entries can be admitted again.
    drop(memory);
    let mut memory = open(dir.path()).unwrap();
    assert_eq!(memory.len().unwrap(), 40);
    let again = memory.commit(&entry(25, 1)).unwrap();
    assert!(!again.already_present);
    assert_eq!(memory.len().unwrap(), 41);
}

#[test]
fn withdrawal_can_remove_more_than_one_page_of_points() {
    let dir = TempDir::new("withdraw-pages");
    let mut memory = open(dir.path()).unwrap();
    // 1,100 entries under one receipt: more than one scan page (1,024).
    fill(&mut memory, 1_100, 1_100);
    memory.commit(&entry(5_000, 5_000)).unwrap();
    assert_eq!(memory.withdraw(digest_of("receipt", 0)).unwrap(), 1_100);
    assert_eq!(memory.len().unwrap(), 1);
}

#[test]
fn planted_fault_a_point_without_a_receipt_digest_fails_loudly() {
    let dir = TempDir::new("fault-receipt");
    let victim = entry(3, 0);
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 30, 10);
        assert_eq!(memory.verify().unwrap(), 30);
    }
    tamper(dir.path(), victim.id(), |p| {
        p.remove("receipt");
    });
    let memory = open(dir.path()).unwrap();
    let err = memory.verify().unwrap_err();
    assert!(message(&err).contains("no receipt digest"), "{err:?}");
    assert!(message(&err).contains(&victim.id().to_string()), "{err:?}");
    // A recall that would return the point fails; it is not left out of the answer.
    let err = memory
        .recall(&common::corpus_query_of(victim.summary()), 5)
        .unwrap_err();
    assert!(message(&err).contains("no receipt digest"), "{err:?}");
}

#[test]
fn planted_fault_a_zero_receipt_digest_in_the_payload_fails_loudly() {
    let dir = TempDir::new("fault-zero-receipt");
    let victim = entry(4, 0);
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 10, 10);
    }
    tamper(dir.path(), victim.id(), |p| {
        p.insert("receipt".to_string(), Value::String("0".repeat(64)));
    });
    let memory = open(dir.path()).unwrap();
    assert!(message(&memory.verify().unwrap_err()).contains("is zero"));
}

#[test]
fn planted_fault_a_changed_summary_is_an_error_not_a_result() {
    let dir = TempDir::new("fault-summary");
    let victim = entry(7, 0);
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 30, 10);
    }
    // (1) The text is changed, its stored SHA-256 is not.
    tamper(dir.path(), victim.id(), |p| {
        let text = p["summary"].as_str().unwrap().to_string();
        p.insert(
            "summary".to_string(),
            Value::String(format!("{text} and one more claim")),
        );
    });
    let memory = open(dir.path()).unwrap();
    let err = memory
        .recall(&common::corpus_query_of(victim.summary()), 5)
        .unwrap_err();
    assert!(message(&err).contains("stored SHA-256"), "{err:?}");
    assert!(message(&memory.verify().unwrap_err()).contains("stored SHA-256"));
    drop(memory);
}

#[test]
fn planted_fault_a_summary_rewritten_with_its_digest_fails_on_the_point_id() {
    // The text and its stored SHA-256 are both rewritten, so the digest check
    // passes. The point id is the content digest's prefix and no longer
    // matches what is stored under it.
    let dir = TempDir::new("fault-summary-and-digest");
    let victim = entry(9, 0);
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 30, 10);
    }
    tamper(dir.path(), victim.id(), |p| {
        let changed = "a different summary of the same point";
        p.insert("summary".to_string(), Value::String(changed.to_string()));
        let digest = Entry::new(changed, digest_of("receipt", 0), vec![])
            .unwrap()
            .text_digest();
        p.insert("text_sha256".to_string(), Value::String(digest.to_string()));
    });
    let memory = open(dir.path()).unwrap();
    let err = memory.verify().unwrap_err();
    let text = message(&err);
    assert!(text.contains("content digest"), "{err:?}");
    assert!(text.contains(&victim.id().to_string()), "{err:?}");
}

#[test]
fn planted_fault_a_point_written_under_another_schema_is_refused_on_read() {
    let dir = TempDir::new("fault-point-schema");
    let victim = entry(2, 0);
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 5, 5);
    }
    tamper(dir.path(), victim.id(), |p| {
        p.insert("schema".to_string(), Value::from(0u32));
    });
    let memory = open(dir.path()).unwrap();
    let err = memory.verify().unwrap_err();
    assert!(message(&err).contains("another schema"), "{err:?}");
}

#[test]
fn planted_fault_an_older_schema_is_refused_on_open_naming_both() {
    let dir = TempDir::new("fault-schema");
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 5, 5);
    }
    let path = dir.path().join(IDENTITY_FILE);
    let current = std::fs::read_to_string(&path).unwrap();
    let older = current.replace(
        &format!("schema={SCHEMA_VERSION}"),
        &format!("schema={}", SCHEMA_VERSION - 1),
    );
    assert_ne!(older, current);
    std::fs::write(&path, &older).unwrap();
    let err = open(dir.path()).unwrap_err();
    let text = message(&err);
    assert!(
        text.contains(&format!("schema={}", SCHEMA_VERSION - 1)),
        "{text}"
    );
    assert!(text.contains(&format!("schema={SCHEMA_VERSION}")), "{text}");
    assert!(
        text.contains("found=") && text.contains("expected="),
        "{text}"
    );
}

#[test]
fn planted_fault_another_configuration_is_refused_on_open_naming_both() {
    let dir = TempDir::new("fault-config");
    drop(open(dir.path()).unwrap());
    let path = dir.path().join(IDENTITY_FILE);
    let current = std::fs::read_to_string(&path).unwrap();
    let digest_line = current.lines().last().unwrap().to_string();
    let other = format!("config_digest={}", "ab".repeat(32));
    std::fs::write(&path, current.replace(&digest_line, &other)).unwrap();
    let err = open(dir.path()).unwrap_err();
    let text = message(&err);
    assert!(text.contains(&"ab".repeat(32)), "{text}");
    assert!(
        text.contains(&om_memory::Identity::current().config_digest.to_string()),
        "{text}"
    );
}

#[test]
fn a_shard_with_no_identity_record_is_refused() {
    let dir = TempDir::new("fault-no-identity");
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 3, 3);
    }
    std::fs::remove_file(dir.path().join(IDENTITY_FILE)).unwrap();
    let err = open(dir.path()).unwrap_err();
    assert!(message(&err).contains("no identity record"), "{err:?}");
    // And a malformed record is refused as malformed.
    std::fs::write(dir.path().join(IDENTITY_FILE), "garbage\n").unwrap();
    assert!(message(&open(dir.path()).unwrap_err()).contains("malformed"));
}

#[test]
fn ties_are_broken_by_entry_id_and_the_cut_is_never_the_engines() {
    let dir = TempDir::new("ties");
    let mut memory = open(dir.path()).unwrap();
    // Nine entries with the same text and different receipts: the same BM25
    // vector, so exactly equal scores. Plus noise that scores lower.
    let tied: Vec<Entry> = (0..9)
        .map(|g| {
            Entry::new(
                "quarterly kiln inspection reveals cracked glaze",
                digest_of("receipt", 100 + g),
                vec![],
            )
            .unwrap()
        })
        .collect();
    for e in &tied {
        memory.commit(e).unwrap();
    }
    fill(&mut memory, 40, 10);
    let mut expected: Vec<EntryId> = tied.iter().map(Entry::id).collect();
    expected.sort();
    for k in [1, 3, 5, 9, 12] {
        let ans = memory.recall("kiln glaze inspection", k).unwrap();
        let got: Vec<EntryId> = ans.hits().iter().take(9).map(|h| h.id).collect();
        let want: Vec<EntryId> = expected.iter().copied().take(k.min(9)).collect();
        assert_eq!(got, want, "k={k}");
        let first = ans.hits()[0].score;
        assert!(
            ans.hits().iter().take(k.min(9)).all(|h| h.score == first),
            "k={k}"
        );
    }
    // Insertion order does not matter: a second shard built in reverse gives the same digest.
    let dir2 = TempDir::new("ties-reverse");
    let mut other = open(dir2.path()).unwrap();
    for i in (0..40u64).rev() {
        other.commit(&entry(i, i / 10)).unwrap();
    }
    for e in tied.iter().rev() {
        other.commit(e).unwrap();
    }
    for k in [3, 5] {
        assert_eq!(
            memory.recall("kiln glaze inspection", k).unwrap().digest(),
            other.recall("kiln glaze inspection", k).unwrap().digest(),
            "k={k}"
        );
    }
}

#[test]
fn recall_refuses_a_zero_k_and_a_query_with_no_terms_and_answers_an_empty_shard() {
    let dir = TempDir::new("recall-edges");
    let mut memory = open(dir.path()).unwrap();
    let empty = memory.recall("anything at all", 3).unwrap();
    assert!(empty.hits().is_empty());
    memory.commit(&entry(1, 1)).unwrap();
    assert!(matches!(memory.recall("kiln", 0), Err(OmError::Invalid(_))));
    let err = memory.recall("the of and", 3).unwrap_err();
    assert!(message(&err).contains("no indexable terms"), "{err:?}");
    // A query whose terms occur nowhere is a valid empty answer.
    assert!(memory.recall("zzzzzzzz", 3).unwrap().hits().is_empty());
}

#[test]
fn a_summary_with_no_indexable_terms_is_refused_at_commit() {
    let dir = TempDir::new("commit-no-terms");
    let mut memory = open(dir.path()).unwrap();
    let e = Entry::new("the of and to a", digest_of("receipt", 1), vec![]).unwrap();
    let err = memory.commit(&e).unwrap_err();
    assert!(message(&err).contains("no indexable terms"), "{err:?}");
    assert_eq!(memory.len().unwrap(), 0);
}

/// Every file called `name` under `dir`.
fn files_named(dir: &Path, name: &str, found: &mut Vec<std::path::PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            files_named(&p, name, found);
        } else if p.file_name().is_some_and(|n| n == name) {
            found.push(p);
        }
    }
}

#[test]
fn a_shard_file_the_engine_panics_on_is_refused_by_folder_and_words() {
    for name in ["mutable_id_tracker.mappings", "status.dat"] {
        let dir = TempDir::new("fault-panic");
        {
            let mut memory = open(dir.path()).unwrap();
            fill(&mut memory, 20, 10);
        }
        let mut found = Vec::new();
        files_named(dir.path(), name, &mut found);
        found.retain(|p| name != "status.dat" || p.to_string_lossy().contains("deleted"));
        assert!(!found.is_empty(), "{name}");
        for p in &found {
            std::fs::write(p, b"").unwrap();
        }
        let err = open(dir.path()).unwrap_err();
        let text = message(&err);
        assert!(text.contains("panicked"), "{name}: {err:?}");
        assert!(text.contains(&dir.path().display().to_string()), "{err:?}");
    }
}

/// The engine writes a removal to its log at once and to its own files at a
/// flush; only the second is synced.
#[test]
fn a_withdrawal_is_in_the_synced_files_when_it_returns() {
    let dir = TempDir::new("withdraw-durable");
    let mut memory = open(dir.path()).unwrap();
    fill(&mut memory, 4, 2);
    memory.flush().unwrap();
    assert_eq!(memory.withdraw(digest_of("receipt", 1)).unwrap(), 2);
    let mut found = Vec::new();
    files_named(dir.path(), "mutable_id_tracker.mappings", &mut found);
    let written: Vec<u8> = found
        .iter()
        .flat_map(|p| std::fs::read(p).unwrap())
        .collect();
    for i in [2, 3] {
        // A removal of a UUID point: the byte 4, then the id.
        let removal = [&[4u8][..], &entry(i, 1).id().0].concat();
        assert!(written.windows(17).any(|w| w == removal), "entry {i}");
    }
}

#[test]
fn a_panic_in_a_search_is_a_refusal_and_the_shard_is_not_used_again() {
    let dir = TempDir::new("fault-search-panic");
    {
        let mut memory = open(dir.path()).unwrap();
        fill(&mut memory, 2000, 50);
    }
    let mut found = Vec::new();
    files_named(dir.path(), "tracker.dat", &mut found);
    found.retain(|p| p.to_string_lossy().contains("payload_storage"));
    assert!(!found.is_empty());
    for p in &found {
        let mut bytes = std::fs::read(p).unwrap();
        bytes[..64].fill(0xff);
        std::fs::write(p, bytes).unwrap();
    }
    let mut memory = open(dir.path()).unwrap();
    // Something the drop of a whole shard would write.
    memory.commit(&entry(5000, 1)).unwrap();
    let err = memory.recall(&corpus_query(3), 5).unwrap_err();
    assert!(message(&err).contains("panicked"), "{err:?}");
    let err = memory.len().unwrap_err();
    assert!(message(&err).contains("not used again"), "{err:?}");
    let before = files(dir.path());
    drop(memory);
    assert!(before == files(dir.path()), "the drop wrote the shard");
}

/// Every file under `dir` with its bytes.
fn files(dir: &Path) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut found = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            found.extend(files(&p));
        } else {
            found.insert(p.clone(), std::fs::read(&p).unwrap());
        }
    }
    found
}

/// A first call may have deleted and failed to flush; the retry finds nothing.
#[test]
fn a_withdrawal_that_finds_nothing_still_flushes() {
    let dir = TempDir::new("withdraw-nothing");
    let mut memory = open(dir.path()).unwrap();
    fill(&mut memory, 4, 2);
    let before = files(dir.path());
    assert_eq!(memory.withdraw(digest_of("receipt", 9)).unwrap(), 0);
    assert!(before != files(dir.path()), "nothing was flushed");
}

#[cfg(unix)]
#[test]
fn a_memory_directory_reached_by_a_link_opens() {
    let dir = TempDir::new("linked");
    drop(open(&dir.path().join("real")).unwrap());
    std::os::unix::fs::symlink(dir.path().join("real"), dir.path().join("link")).unwrap();
    let mut memory = open(&dir.path().join("link")).unwrap();
    memory.commit(&entry(1, 1)).unwrap();
}

/// The limit is on what is committed, repeats not counted. An entry an earlier
/// build stored with more is still read.
#[test]
fn more_sources_than_the_limit_are_not_committed_and_stored_ones_are_read() {
    let dir = TempDir::new("sources-limit");
    let receipt = digest_of("receipt", 1);
    let most: Vec<_> = (0..MAX_SOURCES as u64)
        .map(|i| digest_of("source", i))
        .collect();
    let over = [most.clone(), vec![digest_of("source", MAX_SOURCES as u64)]].concat();
    let small = Entry::new("a summary", receipt, vec![]).unwrap();
    let large = Entry::new("a summary", receipt, over).unwrap();
    {
        let mut memory = open(dir.path()).unwrap();
        let twice = [most.clone(), most].concat();
        memory
            .commit(&Entry::new("a summary", receipt, twice).unwrap())
            .unwrap();
        let err = memory.commit(&large).unwrap_err();
        assert!(matches!(&err, OmError::Invalid(m) if m.contains("sources=4097")));
        memory.commit(&small).unwrap();
    }
    let sources = large.sources().iter().map(|d| Value::from(d.to_string()));
    store_under(dir.path(), small.id(), large.id(), sources.collect());
    assert_eq!(open(dir.path()).unwrap().verify().unwrap(), 3);
}

/// Stores a copy of the point `from` under `to`, with `sources` for its own.
fn store_under(dir: &Path, from: EntryId, to: EntryId, sources: Vec<Value>) {
    let shard = EdgeShard::load(&dir.join(SHARD_DIR), None).unwrap();
    let id = |e: EntryId| PointId::Uuid(qdrant_edge::external::uuid::Uuid::from_bytes(e.0));
    let record = shard
        .retrieve(
            RetrieveRequestBuilder::new(vec![id(from)])
                .with_payload(WithPayloadInterface::Bool(true))
                .with_vector(WithVector::Bool(true))
                .build(),
        )
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let mut payload = record.payload.unwrap().0;
    payload.insert("sources".to_string(), Value::Array(sources));
    let point = PointStruct::new(
        id(to),
        Vectors(record.vector.unwrap()),
        Value::Object(payload),
    );
    shard
        .update(UpdateOperation::PointOperation(
            PointOperations::UpsertPoints(PointInsertOperations::PointsList(vec![point.into()])),
        ))
        .unwrap();
}

#[test]
fn ids_the_identity_and_the_memory_print_what_they_are() {
    let dir = TempDir::new("printing");
    let memory = open(dir.path()).unwrap();
    let id = EntryId([0xab; 16]);
    assert_eq!(id.to_string(), "ab".repeat(16));
    assert_eq!(format!("{id:?}"), format!("EntryId({id})"));
    let identity = memory.identity();
    assert_eq!(format!("{identity:?}"), format!("Identity({identity})"));
    assert_eq!(format!("{memory:?}"), format!("Memory({identity})"));
    assert_eq!(om_memory::MAX_SUMMARY_BYTES, 65_536);
}

#[test]
fn emptiness_and_a_small_shard_with_nothing_to_optimize_are_said() {
    let dir = TempDir::new("empty-says");
    let mut memory = open(dir.path()).unwrap();
    assert!(memory.is_empty().unwrap());
    memory.commit(&entry(1, 1)).unwrap();
    assert!(!memory.is_empty().unwrap());
    assert!(!memory.optimize().unwrap());
}

#[test]
fn an_identity_record_that_cannot_be_read_is_not_taken_for_none() {
    let dir = TempDir::new("identity-unreadable");
    std::fs::create_dir_all(dir.path().join(IDENTITY_FILE)).unwrap();
    let err = open(dir.path()).unwrap_err();
    assert!(message(&err).contains("cannot be read"), "{err:?}");
}

/// The identity record is this build's and the shard under it is not.
#[test]
fn a_shard_of_another_configuration_under_the_right_record_is_refused() {
    use qdrant_edge::{EdgeConfigBuilder, EdgeSparseVectorParamsBuilder, Modifier};
    let sparse = |modifier: Option<Modifier>| {
        let params = EdgeSparseVectorParamsBuilder::new();
        match modifier {
            Some(m) => params.modifier(m).build(),
            None => params.build(),
        }
    };
    let text = om_memory::TEXT_VECTOR;
    let wrong = [
        EdgeConfigBuilder::new()
            .sparse_vector(text, sparse(None))
            .build(),
        EdgeConfigBuilder::new()
            .sparse_vector(text, sparse(Some(Modifier::Idf)))
            .sparse_vector("another", sparse(None))
            .build(),
    ];
    for config in wrong {
        let dir = TempDir::new("wrong-config");
        drop(open(dir.path()).unwrap());
        let shard = dir.path().join(SHARD_DIR);
        std::fs::remove_dir_all(&shard).unwrap();
        drop(EdgeShard::new(&shard, config).unwrap());
        assert!(open(dir.path()).is_err());
    }
}

#[cfg(unix)]
#[test]
fn the_memory_folder_is_for_this_account_only() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("closed");
    drop(open(dir.path()).unwrap());
    let mode = std::fs::metadata(dir.path()).unwrap().permissions().mode();
    assert_eq!(mode & 0o077, 0, "{mode:o}");
}
