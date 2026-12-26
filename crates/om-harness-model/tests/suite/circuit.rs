//! Packet CIRC-5 (ONE_MIND.md §8.4.52, gate G-CIRC-1): the first circuit as
//! one system-gate row. Run A is an `om-loop` run its own test-command gate
//! passed; it enrols its atoms in the mind at close (`--enrol-mind`). The
//! mind exports them (`om-loop mind export`), and a recall store is built
//! from the export through the served tokenizer (`om_server::atom_store`).
//! Run B is this repository's server (the CPU reference executor, in
//! process) with lane R reading that store; the same requests are served
//! again with no lane. B's tokens must equal the lane-off run's, B's
//! regulator must have admitted recall drafts, and each admitted draft is
//! read back from B's own record (`atom_store::sources`) to the atom it came
//! from, whose export line names run A's head and its enrolment receipt.
//!
//! Run A's model is the protocol peer (a conformance fixture: the test
//! chooses every reply); run B's is the small checkpoint of
//! `reference_model.rs`, so what it says is noise. What is tested is the
//! chain of custody: a verified close reaches a later run's draft, every hop
//! with a digest, and the lane changes no token.
//!
//! Provenance: written in this repository (packet CIRC-5, 2026-12-24).

use super::common::*;
use super::dispatch::{s, shown};
use super::gate_runs::{attempt, gate_text, om_loop, shell, write, COMMIT, TASK_A};
use super::reference_model::{template, vocabulary, write_model};
use om_drive::lane::{DraftLane, DraftLength, DraftSource, RecallLane};
use om_server::atom_store;
use om_server::reference::{attach, start as start_reference, ReferenceConfig};
use om_server::{serve, ServerConfig, TextEdge};
use om_torus::recall_store::{Rule, CARD_PARAMS};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

/// One non-streamed `/v1/generate` over HTTP/1.1; the reply's tokens.
fn generate(addr: std::net::SocketAddr, prompt: &[u32], max_new: u32) -> Vec<u32> {
    let body =
        serde_json::json!({"prompt_tokens": prompt, "max_new_tokens": max_new, "stream": false})
            .to_string();
    let mut c = std::net::TcpStream::connect(addr).unwrap();
    write!(
        c,
        "POST /v1/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = Vec::new();
    c.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, json) = text.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{text}");
    let v: serde_json::Value = serde_json::from_str(json).unwrap_or_else(|e| panic!("{e}: {text}"));
    v["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect()
}

/// Serves `prompts` one at a time on the reference executor, with `draft`
/// as its draft lane, then drains and closes the run record in `run_dir`.
fn serve_run(
    model_dir: &Path,
    run_dir: &Path,
    draft: Option<DraftLane>,
    prompts: &[Vec<u32>],
) -> Vec<Vec<u32>> {
    let (identity, spec) = attach(
        om_discover::discover(model_dir).unwrap(),
        &vocabulary(),
        &template(),
    )
    .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let cfg = ReferenceConfig {
        draft,
        ..ReferenceConfig::default()
    };
    let (backend, engine) = {
        let _guard = rt.enter();
        start_reference(identity, spec, cfg, run_dir).unwrap()
    };
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = rt.spawn(serve(
        listener,
        engine,
        ServerConfig::default(),
        async move {
            let _ = stopped.await;
        },
    ));
    let replies = prompts.iter().map(|p| generate(addr, p, 12)).collect();
    let _ = stop.send(());
    rt.block_on(server).unwrap().unwrap();
    rt.block_on(backend.shutdown()).unwrap();
    replies
}

/// The longest leading run of `ids` that spells printable ASCII under
/// `edge`, with its text.
fn printable_prefix(edge: &TextEdge, ids: &[u32]) -> (usize, String) {
    let mut out = Vec::new();
    let mut n = 0;
    for id in ids {
        match edge.program().bytes_of(*id) {
            Some(b) if b.iter().all(|c| (0x20..0x7f).contains(c)) => out.extend_from_slice(b),
            _ => break,
        }
        n += 1;
    }
    (n, String::from_utf8(out).unwrap())
}

#[test]
fn a_verified_run_feeds_a_later_runs_drafts_and_every_hop_is_bound() {
    let dir = TempDir::new("circuit");
    let mind = dir.path().join("mind");
    let model = dir.path().join("model");
    std::fs::create_dir_all(&model).unwrap();
    write_model(&model);
    let edge = TextEdge::new(
        om_transduce::compile(&vocabulary()).unwrap(),
        template(),
        vec![259],
    );
    let ids = |t: &str| edge.program().ingress(t.as_bytes()).unwrap().ids;

    // What the served model says after each candidate opening, lane off.
    // The first whose reply starts with at least three tokens of printable
    // text, which tokenize back to the opening followed by those tokens, is
    // what run A's finish will report: a later run that opens the same way
    // then holds, in the mind, the text its model goes on to say. The model
    // is noise, so the candidates are many.
    let openings: Vec<String> = (0..64)
        .map(|i| format!("case {i}: the gate passed on "))
        .collect();
    let probe: Vec<Vec<u32>> = openings.iter().map(|t| ids(t)).collect();
    let said = serve_run(&model, &dir.path().join("run-probe"), None, &probe);
    let (opening, reply_text) = openings
        .iter()
        .zip(&said)
        .find_map(|(t, r)| {
            let (n, text) = printable_prefix(&edge, r);
            let whole = ids(&format!("{t}{text}"));
            (n >= 3 && whole == [ids(t), r[..n].to_vec()].concat()).then(|| (t.clone(), text))
        })
        .unwrap_or_else(|| {
            panic!("no opening gives a reply that starts with printable text: {said:?}")
        });

    // Run A: the gate fails, the workspace is fixed, the gate passes; the
    // finish reports the opening and what follows it. The run enrols its
    // atoms at close.
    let gate_file = dir.path().join("gate.txt");
    std::fs::write(&gate_file, gate_text("10", "src/a.rs")).unwrap();
    let task = dir.path().join("task.txt");
    std::fs::write(&task, TASK_A).unwrap();
    let edit = "printf 'pub fn a() -> u32 {\\n    10\\n}\\n' > src/a.rs";
    let finish = format!(
        "call\tf1\tfinish\t{}",
        serde_json::json!({
            "answers": 1,
            "cause": "the test command of attempt 1",
            "changes": "change 1",
            "summary": format!("{opening}{reply_text}"),
        })
    );
    let lines = [attempt("f0", 0), shell("c1", edit), finish];
    let fixtures: Vec<&str> = lines.iter().map(String::as_str).collect();
    let peer = Peer::start(&fixtures);
    let run_a = dir.path().join("run-a");
    let work = run_a.join("work");
    write(&work.join("src/a.rs"), "pub fn a() -> u32 {\n    1\n}\n");
    let o = om_loop(
        &peer,
        &run_a,
        &task,
        &[
            "--verifier",
            "test_command",
            "--gate",
            s(&gate_file),
            "--stall-limit",
            "2",
            "--workspace",
            s(&work),
            "--workspace-commit",
            COMMIT,
            "--enrol-mind",
            s(&mind),
        ],
    );
    assert!(o.status.success(), "{}", shown(&o));
    let text_a = std::fs::read_to_string(run_a.join("run.txt")).unwrap();
    assert!(text_a.contains("outcome: Finished"), "{text_a}");
    let head_a = std::fs::read_to_string(run_a.join("loop.head")).unwrap();
    let head_a = head_a.trim();
    let receipt_a =
        om_ir::digest::hex(&sha(&std::fs::read(run_a.join("enrol/receipt.txt")).unwrap()).0);

    // The export, and the store built from it through the served tokenizer.
    let export = dir.path().join("export");
    let o = std::process::Command::new(recorder_path())
        .args(["mind", "export", "--dir"])
        .arg(&mind)
        .arg("--out")
        .arg(&export)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", shown(&o));
    let (atoms, _) = atom_store::read_export(&export).unwrap();
    let manifest = std::fs::read_to_string(export.join("atoms.txt")).unwrap();
    let store = Arc::new(atom_store::build(CARD_PARAMS, &atoms, &edge).unwrap());

    // Run B: a later request that opens the same way, and one that does
    // not; served with lane R on the store, and again with no lane.
    let other = openings.iter().find(|t| **t != opening).unwrap();
    let prompts = vec![ids(&opening), ids(other)];
    let lane = DraftLane {
        length: DraftLength::MatchLength,
        source: DraftSource::Recall(RecallLane {
            store: Arc::clone(&store),
            rule: Rule::Freq,
            pools: None,
        }),
        efe_beta: None,
    };
    let run_b = dir.path().join("run-b");
    let replies = serve_run(&model, &run_b, Some(lane), &prompts);
    let off = serve_run(&model, &dir.path().join("run-off"), None, &prompts);
    assert_eq!(replies, off, "lane R changed a token");

    // Each admitted draft of run B, read back from B's own record, to the
    // atom it came from and from there to run A.
    let sources = atom_store::sources(&run_b, &store, Rule::Freq, &replies).unwrap();
    assert!(!sources.is_empty(), "no recall draft was admitted in run B");
    let mut named = std::collections::BTreeSet::new();
    for src in &sources {
        let name = src
            .name
            .expect("a store built from atoms names every stream");
        let id = om_ir::digest::hex(&name);
        let line = manifest
            .lines()
            .find(|l| l.starts_with(&format!("atom {id} ")))
            .unwrap_or_else(|| panic!("draft {src:?} names {id}, not an exported atom"));
        assert!(
            line.contains(&format!(" run {head_a} "))
                && line.contains(&format!(" receipt {receipt_a} ")),
            "{line} does not name run A ({head_a}) and its enrolment receipt ({receipt_a})"
        );
        named.insert(name);
    }

    // A store without the atoms the drafts came from recalls nothing there:
    // refused, never attributed.
    let rest: Vec<_> = atoms
        .iter()
        .filter(|a| !named.contains(&a.id))
        .cloned()
        .collect();
    if !rest.is_empty() {
        let without = atom_store::build(CARD_PARAMS, &rest, &edge).unwrap();
        let e = atom_store::sources(&run_b, &without, Rule::Freq, &replies).unwrap_err();
        assert!(e.contains("another store or rule than the run's"), "{e}");
    }
    // The replies given to the wrong requests are not the contexts the
    // receipts bind.
    assert_ne!(replies[0], replies[1]);
    let swapped = vec![replies[1].clone(), replies[0].clone()];
    let e = atom_store::sources(&run_b, &store, Rule::Freq, &swapped).unwrap_err();
    assert!(
        e.contains("not the context the receipt binds") || e.contains("longer than the prompt"),
        "{e}"
    );
    println!(
        "CIRC-5: run A {head_a} minted {} atoms; run B admitted {} recall drafts ({} tokens) from {} of them; its tokens equal the lane-off run",
        atoms.len(),
        sources.len(),
        sources.iter().map(|x| u32::from(x.drafted)).sum::<u32>(),
        named.len()
    );
}
