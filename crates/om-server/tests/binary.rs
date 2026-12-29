//! The `om-server` binary itself: its flags, its start line, its signal
//! handling, its run record and `verify-run`.
//!
//! The tests that need the real Qwen3.5 tokenizer files (for the chat
//! template, which this build recognises by the SHA-256 of its text) are
//! marked ignored: set `OM_TOKENIZER_DIR` to a folder holding
//! `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` and run
//! `cargo test -p om-server --test binary -- --include-ignored`. With the
//! variable unset they fail with that instruction.
//!
//! Provenance: written in this repository (first added in commit b675f42,
//! 2026-12-13, "om-server: tests for the reference engine backend").

mod common;

use common::process::*;
use common::*;
use std::net::SocketAddr;
use std::path::Path;

#[test]
fn without_the_flag_the_start_line_and_every_generation_request_are_unchanged() {
    let port = free_port();
    let listen = format!("127.0.0.1:{port}");
    let mut srv = Server::start(&["--listen", &listen]);
    let line = srv.wait_for("listening on");
    assert_eq!(
        line,
        format!("om-server: listening on {listen} (HTTP/1.1 and h2c); engine not linked (hole H-ENGINE-01)")
    );
    let addr: SocketAddr = listen.parse().unwrap();
    let (status, headers, body) = http(
        addr,
        "POST",
        "/v1/generate",
        r#"{"prompt_tokens":[1,2],"max_new_tokens":4}"#,
    );
    assert_eq!(status, "HTTP/1.1 501 Not Implemented");
    assert!(!headers.to_lowercase().contains("x-om-engine"), "{headers}");
    assert_eq!(
        body,
        r#"{"error":{"code":"hole","hole":"H-ENGINE-01","message":"hole H-ENGINE-01: specified in ONE_MIND.md section 3.4, not built","section":"3.4"}}"#
    );
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    assert!(
        !lines
            .iter()
            .any(|l| l.contains("reference executor") || l.contains("run record")),
        "{lines:#?}"
    );
}

#[test]
fn reference_flags_are_refused_by_name_and_acting_is_not_offered() {
    for (args, code, message) in [
        (
            &["--engine", "real"][..],
            2,
            "--engine real: need mlx (real weights, only a checkpoint with a passing PR-MLX-3 row) or reference (the CPU reference executor, which loads no weights); no other engine exists",
        ),
        (
            &["--engine", "reference"][..],
            2,
            "--engine reference needs --model DIR",
        ),
        (
            &["--engine", "reference", "--model", "/m"][..],
            2,
            "--engine reference needs --run-dir DIR",
        ),
        (
            &["--model", "/m"][..],
            2,
            "--model belongs to --engine; without it no engine is linked (hole H-ENGINE-01)",
        ),
        (
            &["--run-dir", "/r"][..],
            2,
            "--run-dir belongs to --engine; without",
        ),
        (
            &["--ref-pages", "9"][..],
            2,
            "--ref-pages belongs to --engine reference",
        ),
        (
            &["--engine", "reference", "--model", "/m", "--run-dir", "/r", "--regulator", "acting"][..],
            2,
            "--regulator acting: the server does not offer acting; need shadow or off",
        ),
        (
            &["--engine", "mlx", "--model", "/m", "--run-dir", "/r", "--ref-pages", "9"][..],
            2,
            "--ref-pages belongs to --engine reference, not to --engine mlx",
        ),
        (
            &["--engine", "reference", "--model", "/m", "--run-dir", "/r", "--context", "9"][..],
            2,
            "--context belongs to --engine mlx, not to --engine reference",
        ),
        (
            &["--engine", "reference", "--model", "/m", "--run-dir", "/r", "--ref-pages", "0"][..],
            2,
            "--ref-pages 0: need a count >= 1",
        ),
        (
            &["verify-run", "--run-dir", "/r", "--model", "/m"][..],
            2,
            "verify-run needs --manifest-digest HEX, or --unclosed",
        ),
        (
            &["verify-run", "--run-dir", "/r", "--model", "/m", "--manifest-digest", "abc"][..],
            2,
            "--manifest-digest abc: ",
        ),
    ] {
        let (c, _out, err) = run(args);
        assert_eq!(c, code, "{args:?}: {err}");
        assert!(err.contains(message), "{args:?}: wanted {message:?} in {err:?}");
    }
}

#[test]
fn a_checkpoint_the_reference_executor_cannot_stand_for_stops_the_start_and_names_why() {
    let run_dir = Dir::new("bin-norun");
    std::fs::remove_dir_all(&run_dir.0).unwrap();
    let (code, _out, err) = run(&[
        "--engine",
        "reference",
        "--model",
        "/nonexistent/checkpoint",
        "--run-dir",
        run_dir.0.to_str().unwrap(),
        "--listen",
        "127.0.0.1:0",
    ]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.contains("cannot start the reference executor from /nonexistent/checkpoint: discover.config.json: cannot be read (path="),
        "{err}"
    );
    assert!(
        !run_dir.0.exists(),
        "nothing is written when the start fails"
    );

    // A folder with no tokenizer: the identity cannot bind one.
    let ck = checkpoint("bin-notok", 260);
    let (code, _out, err) = run(&[
        "--engine",
        "reference",
        "--model",
        ck.0.to_str().unwrap(),
        "--run-dir",
        run_dir.0.to_str().unwrap(),
        "--listen",
        "127.0.0.1:0",
    ]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("tokenizer.json"), "{err}");
    assert!(!run_dir.0.exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn verify_run_accepts_the_record_a_server_wrote_and_refuses_a_wrong_digest_or_an_edit() {
    let srv = start("verifycli", Options::default()).await;
    let a = post_json(
        hyper::Version::HTTP_11,
        srv.addr,
        "/v1/generate",
        &generate_body(&prompt(4, 30), 12, false),
    )
    .await;
    assert_eq!(a.status, hyper::StatusCode::OK);
    let (end, run_dir, _spec, checkpoint) = srv.shutdown_keeping_the_checkpoint().await;
    let rec = end.record.unwrap();
    let digest = rec.digest.to_string();
    let dir = run_dir.0.to_str().unwrap();
    let model = checkpoint.0.to_str().unwrap();
    let ok = tokio::task::spawn_blocking({
        let (dir, digest, model) = (dir.to_string(), digest.clone(), model.to_string());
        move || {
            run(&[
                "verify-run",
                "--run-dir",
                &dir,
                "--manifest-digest",
                &digest,
                "--model",
                &model,
            ])
        }
    })
    .await
    .unwrap();
    assert_eq!(ok.0, 0, "{}", ok.2);
    assert!(
        ok.1.contains(&format!("run verified (dir={dir}, manifest={digest})")),
        "{}",
        ok.1
    );
    assert!(
        ok.1.contains("reference executor: the CPU stand-in of om-engine-sys; it loads no weights"),
        "{}",
        ok.1
    );
    assert!(ok.1.contains("regulator_mode=Shadow"), "{}", ok.1);
    let activation = rec.manifest.activation.expect("a served run records one");
    assert!(
        ok.1.contains(&format!("activation={activation}")),
        "{}",
        ok.1
    );

    // Another run's activation, as a forger would put it: the file, the
    // manifest rebound to it, and the new manifest digest handed over. It
    // was made on another machine, so what is computed now is not it.
    let path = Path::new(dir).join(om_drive::run::FILE_ACTIVATION);
    let original = std::fs::read(&path).unwrap();
    let mut attached = om_server::reference::attached_entries().unwrap();
    attached
        .iter_mut()
        .find(|e| e.name == "machine")
        .unwrap()
        .value = "another".into();
    let real = om_drive::Activation::decode(&original).unwrap();
    let planned = [
        "page_tokens",
        "page_count",
        "snapshot_count",
        "max_running",
        "max_seqs_per_step",
        "token_budget",
        "prefill_chunk",
        "max_waiting",
        "prefix",
        "checkpoint_stride",
        "regulator",
        "sched_policy",
        "pipeline_depth",
    ]
    .map(|n| real.get(n).unwrap().clone())
    .to_vec();
    let another = om_drive::Activation::new(attached, planned).unwrap();
    std::fs::write(&path, another.encode()).unwrap();
    let mut manifest = rec.manifest;
    manifest.activation = Some(another.digest());
    let manifest_path = Path::new(dir).join(om_drive::run::FILE_MANIFEST);
    std::fs::write(&manifest_path, manifest.encode()).unwrap();
    let (code, _o, err) = run(&[
        "verify-run",
        "--run-dir",
        dir,
        "--manifest-digest",
        &manifest.digest().to_string(),
        "--model",
        model,
    ]);
    assert_eq!(code, 1);
    assert!(
        err.contains("entry=machine") && err.contains("recorded=\"another\""),
        "{err}"
    );
    std::fs::write(&path, original).unwrap();
    std::fs::write(&manifest_path, rec.manifest.encode()).unwrap();

    let wrong = "9".repeat(64);
    let (code, _o, err) = run(&[
        "verify-run",
        "--run-dir",
        dir,
        "--manifest-digest",
        &wrong,
        "--model",
        model,
    ]);
    assert_eq!(code, 1);
    assert!(
        err.contains("run NOT verified")
            && err.contains("the manifest is not the one the caller holds"),
        "{err}"
    );

    let path = Path::new(dir).join("core.log");
    let mut bytes = std::fs::read(&path).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    let (code, _o, err) = run(&[
        "verify-run",
        "--run-dir",
        dir,
        "--manifest-digest",
        &digest,
        "--model",
        model,
    ]);
    assert_eq!(code, 1);
    assert!(
        err.contains("run NOT verified") && err.contains("core.log"),
        "{err}"
    );
}

fn real_tokenizer_dir() -> std::path::PathBuf {
    std::env::var_os("OM_TOKENIZER_DIR")
        .map(std::path::PathBuf::from)
        .expect(
            "OM_TOKENIZER_DIR is not set: point it at a folder holding tokenizer.json, \
         tokenizer_config.json and chat_template.jinja of Qwen3.5-0.8B",
        )
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_binary_serves_the_reference_executor_writes_its_record_on_sigterm_and_verifies_it() {
    // The real chat template and added tokens of Qwen3.5, over a vocabulary
    // cut to 289 ids so that the reference executor takes it.
    let (folder, ids) = tiny_qwen_folder("bin-e2e", &real_tokenizer_dir());
    assert_eq!(ids, 289);
    let run_dir = Dir::new("bin-e2e-run");
    std::fs::remove_dir_all(&run_dir.0).unwrap();
    let model = folder.0.to_str().unwrap();
    let rd = run_dir.0.to_str().unwrap();
    let mut srv = Server::start(&[
        "--engine",
        "reference",
        "--model",
        model,
        "--tokenizer-dir",
        model,
        "--run-dir",
        rd,
        "--listen",
        "127.0.0.1:0",
    ]);
    let line = srv.wait_for("listening on");
    assert!(
        line.contains("engine: reference executor: the CPU stand-in of om-engine-sys; it loads no weights and its tokens are not a model's output; driven through om-drive (regulator=shadow, pages=256, page_tokens=16, max_running=4, token_budget=256, max_waiting=64, ingress=64, pipeline_depth=2)"),
        "{line}"
    );
    assert!(
        line.contains(&format!("run record -> {rd} at shutdown")),
        "{line}"
    );
    let addr = listen_addr(&line);

    let (status, headers, body) = http(
        addr,
        "POST",
        "/v1/generate",
        r#"{"prompt_tokens":[10,20,30,40],"max_new_tokens":5}"#,
    );
    assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    assert!(
        headers
            .to_lowercase()
            .contains("x-om-engine: reference-executor; loads-no-weights"),
        "{headers}"
    );
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(j["tokens"].as_array().unwrap().len(), 5);
    assert_eq!(j["engine"]["loads_weights"], false);

    let (status, _h, body) = http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":6}"#,
    );
    assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(j["prompt_tokens"].as_u64().unwrap() > 10);
    assert!(j.get("choices").is_none() && j.get("text").is_none());
    assert_eq!(j["engine"]["kind"], "reference-executor");

    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    let written = lines
        .iter()
        .find(|l| l.contains("run record written to"))
        .expect("record line");
    assert!(
        written.contains(rd) && written.contains("it loads no weights"),
        "{written}"
    );
    let digest_line = lines
        .iter()
        .find(|l| l.contains("manifest digest "))
        .expect("digest line");
    let digest = digest_line.rsplit(' ').next().unwrap();
    assert_eq!(digest.len(), 64);
    assert!(
        lines.iter().any(|l| l.contains("run: steps=")
            && l.contains("submitted=2")
            && l.contains("ended=2")),
        "{lines:#?}"
    );

    let (code, out, err) = run(&[
        "verify-run",
        "--run-dir",
        rd,
        "--manifest-digest",
        digest,
        "--model",
        model,
    ]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("run verified"), "{out}");
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_real_qwen_files_cannot_be_served_by_the_reference_executor_and_the_refusals_say_why() {
    use om_server::reference::{attach, attach_checkpoint, start, ReferenceConfig};
    let real = real_tokenizer_dir();
    // The real vocabulary (248,320 ids) cannot be bound to a model that
    // cannot embed it.
    let small = checkpoint("real-vs-small", 4096);
    let e = attach(
        om_discover::discover(&small.0).unwrap(),
        &om_discover::vocabulary(&real).unwrap(),
        &om_discover::template(&real).unwrap(),
    )
    .map(|_| ())
    .expect_err("refused");
    assert!(
        e.to_string()
            .contains("the vocabulary has an id the model cannot embed")
            && e.to_string().contains("model_vocab_size=4096"),
        "{e}"
    );
    // A model with that vocabulary is a model the reference executor refuses.
    let big = Dir::new("real-vs-big");
    std::fs::write(big.file("config.json"), config_json(248_320, 3)).unwrap();
    std::fs::write(big.file("model.safetensors"), weight_file()).unwrap();
    for f in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ] {
        std::fs::copy(real.join(f), big.file(f)).unwrap();
    }
    let (identity, spec) = attach_checkpoint(&big.0).unwrap();
    let run_dir = Dir::new("real-vs-big-run");
    std::fs::remove_dir_all(&run_dir.0).unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let e = rt
        .block_on(async { start(identity, spec, ReferenceConfig::default(), &run_dir.0) })
        .err()
        .expect("refused");
    assert!(
        e.to_string()
            .contains("vocab_size above the CPU oracle limit (got=248320, max=4096)"),
        "{e}"
    );
}

// --------------------------------- packet INT-4: --width-costs FILE
//
// The reference executor's step costs are its wall clock and no model's, so
// nothing here asserts a cost.

fn arg(p: &Path) -> &str {
    p.to_str().unwrap()
}

struct Served {
    srv: Server,
    run: Dir,
}

/// Starts the binary with the width policy and the file, and serves three
/// requests, so there are steps to measure.
fn served(model: &str, file: &Path, name: &str) -> Served {
    let run = Dir::new(name);
    std::fs::remove_dir_all(&run.0).unwrap();
    let listen = format!("127.0.0.1:{}", free_port());
    let mut srv = Server::start(&[
        "--listen",
        &listen,
        "--engine",
        "reference",
        "--model",
        model,
        "--tokenizer-dir",
        model,
        "--run-dir",
        arg(&run.0),
        "--sched-policy",
        "fcfs-lane+width",
        "--width-costs",
        arg(file),
    ]);
    let addr = listen_addr(&srv.wait_for("listening on"));
    for seed in 1..=3 {
        let body = serde_json::json!({
            "prompt_tokens": [10, 20, 30, 40 + seed],
            "max_new_tokens": 8,
        });
        let (status, _, body) = http(addr, "POST", "/v1/generate", &body.to_string());
        assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    }
    Served { srv, run }
}

fn verify(run: &Dir, model: &str, lines: &[String]) {
    let digest = lines
        .iter()
        .find_map(|l| l.strip_prefix("om-server: manifest digest "))
        .expect("a manifest digest");
    let (code, out, err) = common::process::run(&[
        "verify-run",
        "--run-dir",
        arg(&run.0),
        "--manifest-digest",
        digest,
        "--model",
        model,
    ]);
    assert_eq!(code, 0, "{out}{err}");
}

fn stopped(s: Served) -> (Dir, Vec<String>) {
    let (code, lines) = s.srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("om-server: width costs: ")),
        "{lines:#?}"
    );
    (s.run, lines)
}

/// The first run leaves the file, the second starts from it and binds what
/// it started from in its own directory: it verifies with the file gone. A
/// killed server leaves the file as it was. A file that is not a store stops
/// the start and is left alone.
/// Packet WAL-1: a server's run record is written as it serves. A backend
/// that ends without its shutdown (the record is never closed) leaves a run
/// that `verify-run --unclosed` checks up to its last checkpoint, and that
/// `--manifest-digest` cannot check: there is no manifest. The process-kill
/// case is om-drive's `a_process_killed_mid_run_...` test.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_that_never_closed_is_verified_with_unclosed() {
    let mut srv = start("unclosedcli", Options::default()).await;
    for seed in 0..3 {
        let a = post_json(
            hyper::Version::HTTP_11,
            srv.addr,
            "/v1/generate",
            &generate_body(&prompt(seed, 30), 9, false),
        )
        .await;
        assert_eq!(a.status, hyper::StatusCode::OK);
    }
    srv.stop_listener().await;
    let backend = srv.backend.take().unwrap();
    // Dropped, not shut down: the driver settles nothing into a record.
    tokio::task::spawn_blocking(move || drop(backend))
        .await
        .unwrap();
    let dir = srv.run_dir.0.to_str().unwrap().to_string();
    let model = srv.checkpoint.0.to_str().unwrap().to_string();
    assert!(!Path::new(&dir).join(om_drive::run::FILE_MANIFEST).exists());
    let (code, out, err) = tokio::task::spawn_blocking({
        let (dir, model) = (dir.clone(), model.clone());
        move || {
            run(&[
                "verify-run",
                "--run-dir",
                &dir,
                "--unclosed",
                "--model",
                &model,
            ])
        }
    })
    .await
    .unwrap();
    assert_eq!(code, 0, "{out}{err}");
    assert!(
        out.contains(&format!(
            "unclosed run verified up to its last checkpoint (dir={dir}, checkpoint="
        )),
        "{out}"
    );
    assert!(out.contains("torn_checkpoint_bytes=0"), "{out}");
    assert!(out.contains("fault: none recorded"), "{out}");
    assert!(out.contains("regulator_mode=Shadow"), "{out}");
    let (code, _o, err) = run(&[
        "verify-run",
        "--run-dir",
        &dir,
        "--manifest-digest",
        &"9".repeat(64),
        "--model",
        &model,
    ]);
    assert_eq!(code, 1);
    assert!(err.contains("run NOT verified"), "{err}");
    let (code, _o, err) = run(&[
        "verify-run",
        "--run-dir",
        &dir,
        "--unclosed",
        "--manifest-digest",
        &"9".repeat(64),
        "--model",
        &model,
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains("--unclosed checks a run that has no manifest"),
        "{err}"
    );
}

/// Packet WAL-1's acceptance on the binary: `kill -9` of a serving server,
/// with a request mid-decode, leaves a run record on disk that
/// `verify-run --unclosed` checks up to its last checkpoint. While it served,
/// `/healthz` said ok and `/v1/engine` said the engine was alive.
#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn a_server_killed_mid_run_leaves_a_record_that_verifies_unclosed() {
    let (folder, _) = tiny_qwen_folder("wal-kill-model", &real_tokenizer_dir());
    let model = arg(&folder.0).to_string();
    let run_dir = Dir::new("wal-kill-run");
    std::fs::remove_dir_all(&run_dir.0).unwrap();
    let rd = arg(&run_dir.0).to_string();
    let mut srv = Server::start(&[
        "--engine",
        "reference",
        "--model",
        &model,
        "--tokenizer-dir",
        &model,
        "--run-dir",
        &rd,
        "--listen",
        "127.0.0.1:0",
    ]);
    let addr = listen_addr(&srv.wait_for("listening on"));
    let (status, _h, body) = http(addr, "GET", "/healthz", "");
    assert_eq!(
        (status.as_str(), body.as_str()),
        ("HTTP/1.1 200 OK", "ok\n")
    );
    let (_s, _h, body) = http(addr, "GET", "/v1/engine", "");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(j["engine"]["alive"], true, "{body}");
    for seed in 0..3u32 {
        let body = serde_json::json!({
            "prompt_tokens": [10, 20, 30 + seed, 40],
            "max_new_tokens": 6,
        });
        let (status, _, body) = http(addr, "POST", "/v1/generate", &body.to_string());
        assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    }
    let count = || om_drive::journal::read_checkpoints(&run_dir.0).map_or(0, |c| c.all.len());
    let before = count();
    // A long request on its own connection; the server dies under it.
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        let body = r#"{"prompt_tokens":[11,12,13,14,15],"max_new_tokens":4000}"#;
        let Ok(mut s) = std::net::TcpStream::connect(addr) else {
            return;
        };
        let _ = write!(
            s,
            "POST /v1/generate HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        // Read until the server dies under it.
        let _ = s.read_to_end(&mut Vec::new());
    });
    let start = std::time::Instant::now();
    while count() < before + 30 {
        assert!(start.elapsed() < std::time::Duration::from_secs(120));
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    srv.child.kill().unwrap(); // SIGKILL
    srv.child.wait().unwrap();
    assert!(!run_dir.0.join(om_drive::run::FILE_MANIFEST).exists());
    let (code, out, err) = run(&[
        "verify-run",
        "--run-dir",
        &rd,
        "--unclosed",
        "--model",
        &model,
    ]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(
        out.contains("unclosed run verified up to its last checkpoint"),
        "{out}"
    );
    assert!(out.contains("fault: none recorded"), "{out}");
    eprintln!("{out}");
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_server_carries_width_costs_across_runs() {
    let (folder, _) = tiny_qwen_folder("int4-model", &real_tokenizer_dir());
    let model = folder.0.to_str().unwrap();
    let store = Dir::new("int4-store");
    let file = store.file("widths");

    let (first, lines) = stopped(served(model, &file, "int4-first"));
    let seeds = |run: &Dir| run.0.join(om_drive::run::FILE_WIDTH_SEEDS);
    assert!(
        !seeds(&first).exists(),
        "the first run had nothing to start from"
    );
    let after_first = std::fs::read(&file).unwrap();
    verify(&first, model, &lines);

    let (second, lines) = stopped(served(model, &file, "int4-second"));
    let given = om_drive::width::WidthSeeds::decode(&std::fs::read(seeds(&second)).unwrap());
    assert!(!given.unwrap().costs.is_empty());
    let after_second = std::fs::read(&file).unwrap();
    assert_ne!(after_first, after_second, "the second run merged nothing");

    let mut third = served(model, &file, "int4-third");
    third.srv.child.kill().unwrap();
    third.srv.child.wait().unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), after_second);

    std::fs::remove_file(&file).unwrap();
    verify(&second, model, &lines);

    std::fs::write(&file, b"not a store").unwrap();
    let run = Dir::new("int4-refused");
    std::fs::remove_dir_all(&run.0).unwrap();
    let (code, _, err) = common::process::run(&[
        "--listen",
        "127.0.0.1:0",
        "--engine",
        "reference",
        "--model",
        model,
        "--tokenizer-dir",
        model,
        "--run-dir",
        arg(&run.0),
        "--sched-policy",
        "fcfs-lane+width",
        "--width-costs",
        arg(&file),
    ]);
    assert_ne!(code, 0, "{err}");
    assert!(err.contains("server.width_costs"), "{err}");
    assert_eq!(std::fs::read(&file).unwrap(), b"not a store");
}

/// Two processes of one command on one machine name one activation, on the
/// start line, in `GET /v1/engine` and in the run record.
#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn two_server_processes_name_the_same_activation() {
    let (folder, _) = tiny_qwen_folder("int5-model", &real_tokenizer_dir());
    let model = folder.0.to_str().unwrap();
    let named = |name: &str| {
        let run = Dir::new(name);
        std::fs::remove_dir_all(&run.0).unwrap();
        let listen = format!("127.0.0.1:{}", free_port());
        let mut srv = Server::start(&[
            "--listen",
            &listen,
            "--engine",
            "reference",
            "--model",
            model,
            "--tokenizer-dir",
            model,
            "--run-dir",
            arg(&run.0),
        ]);
        let line = srv.wait_for("listening on");
        let started = line
            .rsplit_once("; activation=")
            .expect("on the start line")
            .1;
        let (status, _, body) = http(listen_addr(&line), "GET", "/v1/engine", "");
        assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
        let j: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["engine"]["activation_digest"], started);
        let (code, lines) = srv.terminate();
        assert_eq!(code, 0, "{lines:#?}");
        verify(&run, model, &lines);
        let bytes = std::fs::read(run.0.join(om_drive::run::FILE_MANIFEST)).unwrap();
        let manifest = om_drive::run::RunManifest::decode(&bytes).unwrap();
        assert_eq!(manifest.activation.unwrap().to_string(), started);
        started.to_string()
    };
    assert_eq!(named("int5-one"), named("int5-two"));
}

#[test]
fn the_flag_without_the_width_policy_is_refused_by_name() {
    for policy in [&[][..], &["--sched-policy", "fcfs-lane"][..]] {
        let mut args = vec![
            "--engine",
            "reference",
            "--model",
            "/m",
            "--run-dir",
            "/r",
            "--width-costs",
            "/w",
        ];
        args.extend_from_slice(policy);
        let (code, _, err) = run(&args);
        assert_eq!(code, 2, "{err}");
        assert!(
            err.contains("--width-costs belongs to --sched-policy fcfs-lane+width"),
            "{err}"
        );
    }
    let (code, _, err) = common::process::run(&["--width-costs", "/w"]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--width-costs belongs to --engine"), "{err}");
}

/// `verify-run --draft` checks a drafted run under that lane, and without it
/// under the counted lane, which this run was not served with.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn verify_run_takes_the_draft_lane_the_run_was_served_with() {
    let lane = om_drive::DraftLane {
        length: om_drive::DraftLength::MatchLength,
        source: om_drive::DraftSource::Session,
        efe_beta: None,
    };
    let reference = om_server::reference::ReferenceConfig {
        draft: Some(lane),
        ..Default::default()
    };
    let srv = start(
        "verifycli-draft",
        Options {
            reference,
            ..Options::default()
        },
    )
    .await;
    let body = generate_body(&prompt(4, 30), 24, false);
    let a = post_json(hyper::Version::HTTP_11, srv.addr, "/v1/generate", &body).await;
    assert_eq!(a.status, hyper::StatusCode::OK);
    let (end, run_dir, _spec, checkpoint) = srv.shutdown_keeping_the_checkpoint().await;
    let digest = end.record.unwrap().digest.to_string();
    let dir = run_dir.0.to_str().unwrap().to_string();
    let model = checkpoint.0.to_str().unwrap().to_string();
    let verify = move |lane: &[&str]| {
        let base = [
            "verify-run",
            "--run-dir",
            &dir,
            "--manifest-digest",
            &digest,
            "--model",
            &model,
        ];
        run(&[&base[..], lane].concat())
    };
    let (with, without) =
        tokio::task::spawn_blocking(move || (verify(&["--draft", "lookup"]), verify(&[])))
            .await
            .unwrap();
    assert_eq!(with.0, 0, "{}", with.2);
    assert_eq!(without.0, 1, "{}", without.2);
}
