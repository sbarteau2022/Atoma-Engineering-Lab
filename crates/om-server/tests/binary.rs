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

use common::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

const BIN: &str = env!("CARGO_BIN_EXE_om-server");

/// Runs the binary to its end and returns its exit code and both outputs.
fn run(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(BIN).args(args).output().unwrap();
    (
        out.status.code().unwrap(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// A running server process: its stderr lines arrive on a channel.
struct Server {
    child: Child,
    lines: mpsc::Receiver<String>,
    seen: Vec<String>,
}

impl Server {
    fn start(args: &[&str]) -> Server {
        let mut child = Command::new(BIN)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stderr = child.stderr.take().unwrap();
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                match line {
                    Ok(l) => {
                        if tx.send(l).is_err() {
                            return;
                        }
                    }
                    Err(_) => return,
                }
            }
        });
        Server {
            child,
            lines,
            seen: Vec::new(),
        }
    }

    /// Waits for a stderr line containing `needle` and returns it.
    fn wait_for(&mut self, needle: &str) -> String {
        loop {
            match self.lines.recv_timeout(Duration::from_secs(60)) {
                Ok(l) => {
                    self.seen.push(l.clone());
                    if l.contains(needle) {
                        return l;
                    }
                }
                Err(e) => panic!(
                    "no line with {needle:?} ({e}); stderr so far: {:#?}",
                    self.seen
                ),
            }
        }
    }

    /// SIGTERM, as a process manager sends it; returns the exit code.
    fn terminate(mut self) -> (i32, Vec<String>) {
        let status = Command::new("kill")
            .arg("-TERM")
            .arg(self.child.id().to_string())
            .status()
            .unwrap();
        assert!(status.success());
        let code = self
            .child
            .wait()
            .unwrap()
            .code()
            .expect("exited, not killed");
        self.seen.extend(self.lines.try_iter());
        // The reader thread may still hold the last lines.
        std::thread::sleep(Duration::from_millis(50));
        self.seen.extend(self.lines.try_iter());
        (code, std::mem::take(&mut self.seen))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // A test that failed before terminate() must not leave the process.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// One HTTP/1.1 request on a fresh connection; returns the status line, the
/// header block and the body.
fn http(addr: SocketAddr, method: &str, path: &str, body: &str) -> (String, String, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").expect("a response");
    let (status, headers) = head.split_once("\r\n").unwrap_or((head, ""));
    (status.to_string(), headers.to_string(), body.to_string())
}

/// A free loopback port, found by binding and letting go.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn listen_addr(line: &str) -> SocketAddr {
    let after = line
        .split("listening on ")
        .nth(1)
        .expect("a listening line");
    after.split(' ').next().unwrap().parse().unwrap()
}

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
            "verify-run needs --manifest-digest HEX",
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
        err.contains("cannot start the reference executor from /nonexistent/checkpoint: discover.checkpoint: cannot read a file of the checkpoint"),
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
        line.contains("engine: reference executor: the CPU stand-in of om-engine-sys; it loads no weights and its tokens are not a model's output; driven through om-drive (regulator=shadow, pages=256, max_running=4, max_waiting=64, ingress=64)"),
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
        .block_on(async {
            start(identity, spec, ReferenceConfig::default(), &run_dir.0)
        })
        .err()
        .expect("refused");
    assert!(
        e.to_string()
            .contains("vocab_size above the CPU oracle limit (got=248320, max=4096)"),
        "{e}"
    );
}
