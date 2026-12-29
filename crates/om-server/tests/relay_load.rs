//! Packet SYS-1 (RELAY-2, ONE_MIND.md §8.4.50): the recorded live sessions
//! under `evidence/review/relay-live/records/` served by the reference
//! engine with their replies forced.
//!
//! Provenance: written in this repository (2026-12-24).
//!
//! What is real: the thirteen records are what `om-loop` asked five API
//! models and what they answered on 2026-12-19 (card 6.6 of
//! `evidence/review/relay-r22.txt`); the backend, the scheduler, the shadow
//! regulator, the run record and its replay are the shipped ones. What is
//! not: the tokenizer is the tests' byte-level vocabulary and template (the
//! reference executor refuses more than 4,096 ids), so the token counts are
//! bytes and template marks, not a real tokenizer's; and the engine's own
//! tokens are the reference oracle's. The path is proven, not a model.

mod common;

use common::*;
use om_server::reference::{attach, start as start_reference, ReferenceConfig};
use om_server::relay_load::drive;
use om_server::TextEdge;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Packet SYS-2: every session file the gate reads is checked against
/// `evidence/system/sessions.sha256` first, so an edited session is refused
/// by its path before anything is served from it.
fn check_manifest() {
    let manifest = std::fs::read_to_string(repo().join("evidence/system/sessions.sha256")).unwrap();
    let mut n = 0;
    for line in manifest.lines() {
        let (want, path) = line.split_once("  ").expect("sha256sum line");
        let bytes = std::fs::read(repo().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
        let got = om_ir::digest::hex(&Sha256::digest(&bytes));
        assert_eq!(
            got, want,
            "{path}: the session file is not the one in the manifest"
        );
        n += 1;
    }
    assert!(n > 0);
}

/// The relay records under `root`, any depth, in path order.
fn records_under(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display())) {
            let p = e.unwrap().path();
            if p.is_dir() {
                if p.join("relay.log").is_file() {
                    out.push(p);
                } else {
                    stack.push(p);
                }
            }
        }
    }
    out.sort();
    out
}

/// A checkpoint whose context holds a whole recorded session in bytes.
fn long_checkpoint(name: &str) -> Dir {
    let dir = Dir::new(name);
    let mut cfg: serde_json::Value = serde_json::from_str(&config_json(260, 3)).unwrap();
    cfg["max_position_embeddings"] = serde_json::json!(65536);
    std::fs::write(dir.file("config.json"), cfg.to_string()).unwrap();
    std::fs::write(dir.file("model.safetensors"), weight_file()).unwrap();
    dir
}

/// Totals over a set of records.
#[derive(Default, Debug)]
struct Totals {
    records: usize,
    served: usize,
    skipped: usize,
    later_hits: usize,
    prompt_tokens: u64,
    prefix_hit_tokens: u64,
}

/// Serves each record on its own reference backend and run folder, then
/// checks what the gate needs of it: every exchange served or listed, the
/// edge log names each served request by its recorded bytes, and the run
/// record verifies by replay.
fn load_all(records: &[PathBuf]) -> Totals {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let ck = long_checkpoint("relay-load");
    let (identity, spec) = attach(
        om_discover::discover(&ck.0).unwrap(),
        &vocabulary(),
        &tool_template(),
    )
    .unwrap();
    let text = TextEdge::new(
        om_transduce::compile(&vocabulary()).unwrap(),
        tool_template(),
        vec![259],
    );
    let cfg = ReferenceConfig {
        pages: 4096,
        ..ReferenceConfig::default()
    };
    let mut t = Totals::default();
    for record in records {
        let dir = Dir::new("relay-load-run");
        let load = rt.block_on(async {
            let (backend, engine) =
                start_reference(identity.clone(), spec.clone(), cfg.clone(), &dir.0).unwrap();
            let load = drive(record, &text, &engine).await;
            drop(engine);
            let end = backend.shutdown().await.unwrap();
            let rec = end.record.expect("a run record");
            verify(&dir.0, rec.digest, &spec)
                .unwrap_or_else(|e| panic!("{}: replay: {e}", record.display()));
            load.unwrap_or_else(|e| panic!("{}: {e}", record.display()))
        });
        let verified = om_server::relay::verify(record).unwrap();
        assert_eq!(
            load.served.len() + load.skipped.len(),
            verified.exchanges.len(),
            "{}: every exchange is served or listed",
            record.display()
        );
        let edge = om_server::edge_log::read_edge_log(&dir.0).unwrap();
        for s in &load.served {
            let x = verified.exchanges.iter().find(|x| x.seq == s.seq).unwrap();
            assert_eq!(s.body.0, <[u8; 32]>::from(Sha256::digest(&x.request)));
            let frame = edge.frames.iter().find(|f| f.ticket == s.ticket);
            let frame = frame.expect("a frame per ticket");
            assert_eq!(frame.body, s.body);
        }
        t.records += 1;
        t.later_hits += load
            .served
            .iter()
            .skip(1)
            .filter(|s| s.prefix_hit_tokens > 0)
            .count();
        t.served += load.served.len();
        t.skipped += load.skipped.len();
        t.prompt_tokens += load
            .served
            .iter()
            .map(|s| u64::from(s.prompt_tokens))
            .sum::<u64>();
        t.prefix_hit_tokens += load
            .served
            .iter()
            .map(|s| u64::from(s.prefix_hit_tokens))
            .sum::<u64>();
        println!("{}", load.render(record));
    }
    println!("relay-load totals: {t:?}");
    t
}

// The thirteen records committed beside card 6.6: each answered exchange
// is served with its reply committed, a later turn of a session meets the
// earlier turns in the prefix cache, and every run record replays.
#[test]
fn the_committed_sessions_are_served_with_their_replies_forced_and_replay() {
    check_manifest();
    let t = load_all(&records_under(
        &repo().join("evidence/review/relay-live/records"),
    ));
    assert_eq!(t.records, 13);
    assert!(t.served > 0, "no exchange was served");
    assert!(
        t.later_hits > 0,
        "no later turn met an earlier one in the prefix cache"
    );
}

// The archived pass of PR-HAR-1-API (162 records in three archives under
// `evidence/harness/har1-api/live-2`), unpacked to scratch space and served
// the same way. Minutes of CPU, so it runs in the system gate
// (`scripts/ci/system_gate.sh`), not with every change.
#[test]
#[ignore = "system gate: run by scripts/ci/system_gate.sh"]
fn the_archived_sessions_are_served_with_their_replies_forced_and_replay() {
    check_manifest();
    let scratch = Dir::new("relay-load-archives");
    for name in ["beam", "nemotron35vl", "nemotron35vl-retry"] {
        let archive = repo().join(format!(
            "evidence/harness/har1-api/live-2/{name}-raw.tar.xz"
        ));
        let st = std::process::Command::new("tar")
            .arg("-xJf")
            .arg(&archive)
            .arg("-C")
            .arg(&scratch.0)
            .status()
            .unwrap();
        assert!(st.success(), "{}: tar failed", archive.display());
    }
    let records = records_under(&scratch.0);
    assert!(!records.is_empty());
    let t = load_all(&records);
    assert!(t.served > 0 && t.later_hits > 0, "{t:?}");
}
