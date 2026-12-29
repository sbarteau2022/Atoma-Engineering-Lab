//! Provenance: written 2026-12-29 (planted faults of crate 26).
//! What the binary's commands refuse and fail on, by their exit and words; the
//! check of a scope store's byte table; and `decisions` on a run served here.

mod common;

use common::process::{run, Server};
use common::*;
use hyper::{StatusCode, Version};
use om_server::reference::ReferenceConfig;
use om_torus::recall_store::{Pieces, Store, CARD_PARAMS};
use std::io::{Read, Write};

#[test]
fn each_command_refuses_by_name_and_fails_on_what_it_cannot_read() {
    let dir = Dir::new("commands");
    let at = |name: &str| dir.file(name).to_str().unwrap().to_string();
    let (ids, store, none) = (at("ids.u32"), at("store.bin"), at("none"));
    let words: Vec<u8> = (100u32..120).flat_map(u32::to_le_bytes).collect();
    std::fs::write(&ids, words).unwrap();
    // (arguments, exit code, words of the error output)
    let cases: &[(&[&str], i32, &str)] = &[
        (
            &["recall-store", "--out", &store],
            2,
            "one or more id files",
        ),
        (
            &["recall-store", "--out", &store, "--atoms", &none, &ids],
            2,
            "not given together",
        ),
        (
            &["recall-store", "--out", &store, "--atoms", &none],
            2,
            "needs --tokenizer-dir",
        ),
        (
            &["recall-store", "--out", &store, "--x", &ids],
            2,
            "unknown argument --x",
        ),
        (&["recall-store", "--out", &store, &ids], 0, ""),
        (
            &["relay-draft", &none, "--store", "x"],
            2,
            "needs NAME=FILE",
        ),
        (
            &["relay-draft", &none, "--store", "=f"],
            2,
            "needs NAME=FILE",
        ),
        (
            &["relay-draft", &none, "--store", "a b=f"],
            2,
            "needs NAME=FILE",
        ),
        (
            &["relay-draft", &none, "--store", "a=f", "--store", "a=g"],
            2,
            "two stores are named a",
        ),
        (
            &["relay-draft", &none, "other"],
            2,
            "unknown argument other",
        ),
        (&["relay-draft", "--x"], 2, "unknown argument --x"),
        (
            &[
                "relay-draft",
                &none,
                "--store",
                "a=f",
                "--store",
                "b=g",
                "--tokenizer-dir",
                &none,
            ],
            1,
            "--tokenizer-dir",
        ),
        // A tap that cannot run fails: with no MLX, or on the model it reads.
        (
            &["tap", "--model", "m", "--out", "o", "--steps", "1", "p"],
            1,
            if cfg!(feature = "mlx") {
                "m/tokenizer.json"
            } else {
                "MLX"
            },
        ),
        (&["relay-report", &none], 1, "none"),
        (
            &[
                "relay-report",
                &none,
                "--recall-store",
                &store,
                "--tokenizer-dir",
                &none,
            ],
            1,
            "--tokenizer-dir",
        ),
        (&["decisions", "--run-dir", &none], 1, "none"),
        (
            &[
                "tap", "--model", "m", "--out", "o", "--steps", "1", "--x", "p",
            ],
            2,
            "unknown argument --x",
        ),
        (
            &[
                "verify-run",
                "--engine",
                "reference",
                "--run-dir",
                "r",
                "--model",
                "m",
                "--manifest-digest",
                &"0".repeat(64),
                "--step-program",
                "compiled",
            ],
            2,
            "--step-program belongs to --engine mlx",
        ),
        (
            &[
                "verify-run",
                "--engine",
                "reference",
                "--run-dir",
                "r",
                "--model",
                "m",
                "--manifest-digest",
                &"0".repeat(64),
                "--math",
                "exact",
            ],
            2,
            "--math belongs to --engine mlx",
        ),
        (
            &[
                "verify-run",
                "--engine",
                "reference",
                "--run-dir",
                "r",
                "--model",
                "m",
                "--manifest-digest",
                &"0".repeat(64),
                "--recurrence",
                "one-token",
            ],
            2,
            "--recurrence belongs to --engine mlx",
        ),
        (
            &[
                "--engine",
                "reference",
                "--model",
                "m",
                "--run-dir",
                "r",
                "--draft",
                "counted",
                "--efe-beta",
                "1e9",
            ],
            2,
            "--efe-beta 1e9",
        ),
        // A scope store is held to the served tokenizer before anything starts.
        (
            &[
                "--engine",
                "reference",
                "--model",
                "m",
                "--run-dir",
                "r",
                "--draft",
                "recall",
                "--recall-store",
                &store,
                "--recall-rule",
                "scope",
                "--tokenizer-dir",
                &none,
            ],
            2,
            "--tokenizer-dir",
        ),
        // A server to load has its arguments read before the load is begun.
        (
            &[
                "relay-load",
                &none,
                "--engine",
                "reference",
                "--model",
                &none,
                "--run-dir",
                "r",
                "--tokenizer-dir",
                &none,
            ],
            1,
            "cannot",
        ),
    ];
    let bytes = |id: u32| Some(if id < 256 { &b"a"[..] } else { &b"b"[..] });
    let table = Pieces::from_fn(300, bytes).unwrap();
    let scope = at("scope.bin");
    let stream: Vec<u32> = (100..120).collect();
    let built = Store::build_named(CARD_PARAMS, &[stream], table, vec![[1; 32]]).unwrap();
    std::fs::write(&scope, built.encode()).unwrap();
    for (args, code, words) in cases {
        let args: Vec<&str> = args
            .iter()
            .map(|a| {
                if *a == store && args[0] == "--engine" {
                    &scope
                } else {
                    *a
                }
            })
            .collect();
        let (got, _, err) = run(&args);
        assert_eq!(got, *code, "{args:?}: {err}");
        assert!(err.contains(words), "{args:?}: {err}");
    }
    assert!(Store::decode(&std::fs::read(&store).unwrap()).is_ok());
}

#[test]
fn a_scope_store_of_another_tokenizer_is_refused_by_the_first_id_that_differs() {
    let edge = text_edge();
    let program = edge.program();
    let n = program.id_count();
    let dir = std::path::Path::new("tok");
    let ours = Pieces::from_fn(n, |id| program.bytes_of(id)).unwrap();
    edge.check_table(Some(&ours), dir).unwrap();
    let shorter = Pieces::from_fn(n - 1, |id| program.bytes_of(id)).unwrap();
    let other = Pieces::from_fn(n, |id| {
        if id == 7 {
            Some(&b"zz"[..])
        } else {
            program.bytes_of(id)
        }
    })
    .unwrap();
    for (table, words) in [
        (None, "no byte table"),
        (Some(&shorter), "the store's byte table has"),
        (Some(&other), "id 7 has other bytes"),
    ] {
        let e = edge.check_table(table, dir).unwrap_err();
        assert!(e.contains(words), "{e}");
    }
}

#[test]
fn the_server_takes_the_names_given_and_says_what_it_runs_on() {
    let mut srv = Server::start(&["--listen", "127.0.0.1:0", "--allow-host", "box.internal"]);
    let addr = common::process::listen_addr(&srv.wait_for("listening on"));
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.write_all(b"GET /v1/engine HTTP/1.1\r\nHost: box.internal\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut reply = String::new();
    s.read_to_string(&mut reply).unwrap();
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    let status = head.lines().next().unwrap();
    assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    assert!(
        v["machine"].is_object() && !v["accelerator"].is_null(),
        "{body}"
    );
    assert_eq!(srv.terminate().0, 0);
}

/// Every kind of scheduler decision a reference run makes has its own line.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn decisions_prints_a_line_of_its_own_for_each_kind_of_decision() {
    let srv = start(
        "decisions",
        Options {
            reference: ReferenceConfig {
                pages: 14,
                ..ReferenceConfig::default()
            },
            ..Options::default()
        },
    )
    .await;
    for seed in [1, 2, 3, 1, 4, 5] {
        let body = generate_body(&prompt(seed, 150), 4, false);
        let a = post_json(Version::HTTP_11, srv.addr, "/v1/generate", &body).await;
        assert_eq!(
            a.status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&a.body)
        );
    }
    let (end, dir, _) = srv.shutdown().await;
    end.record.unwrap();
    let (code, out, err) = run(&["decisions", "--run-dir", dir.0.to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    for start in [
        "manifest=",
        "opened pages=14 snapshots=",
        "queued request=1 prompt_len=150",
        "admitted request=1 hit_tokens=0",
        "evicted_pages need=",
        "finished request=1 generated=4",
    ] {
        assert!(out.lines().any(|l| l.starts_with(start)), "{start}:\n{out}");
    }
}

/// A variable that is set to nothing is no key.
#[test]
fn an_empty_key_variable_is_refused_as_empty() {
    let run = Dir::new("commands-empty-key");
    let args = [
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--upstream-url",
        "http://127.0.0.1:1",
        "--upstream-model",
        "m",
        "--context-window",
        "8",
        "--run-dir",
        run.0.to_str().unwrap(),
        "--api-key-env",
        "OM_EMPTY",
        "--unauthenticated-listen",
    ];
    let (code, _, err) = common::process::run_env(&args, &[("OM_EMPTY", " ")]);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.contains("--api-key-env OM_EMPTY: the variable is empty"),
        "{err}"
    );
}

/// A connection that ends before a request is counted and said at each
/// doubling of the count.
#[test]
fn a_tls_server_says_which_connections_it_did_not_open() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("tls-missed");
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tls");
    let (cert, key) = (dir.file("cert.pem"), dir.file("key.pem"));
    std::fs::copy(fixtures.join("one.pem"), &cert).unwrap();
    std::fs::copy(fixtures.join("one.key"), &key).unwrap();
    std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
    let mut srv = Server::start(&[
        "--listen",
        "127.0.0.1:0",
        "--tls-cert",
        cert.to_str().unwrap(),
        "--tls-key",
        key.to_str().unwrap(),
    ]);
    let addr = common::process::listen_addr(&srv.wait_for("listening on"));
    for n in 1..=2 {
        let mut clear = std::net::TcpStream::connect(addr).unwrap();
        clear.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
        let _ = clear.read_to_end(&mut Vec::new());
        srv.wait_for(&format!("tls: {n} connections ended"));
    }
    assert_eq!(srv.terminate().0, 0);
}

/// `intel --model` names what it took from the reference for the rotary
/// scheme, and says nothing of it where the checkpoint states it.
#[test]
fn an_unstated_rotary_scheme_is_listed_with_its_layers() {
    let dir = Dir::new("intel-rotary");
    let source = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../om-discover/testdata/qwen3_6_moe_text_config.json"
    );
    let config = std::fs::read_to_string(source).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(&config).unwrap();
    let report = |config: &serde_json::Value| {
        std::fs::write(dir.file("config.json"), config.to_string()).unwrap();
        let (code, out, err) = run(&["intel", "--model", dir.0.to_str().unwrap()]);
        assert_eq!(code, 0, "{err}");
        out
    };
    assert!(!report(&config).contains("rotary scheme on"));
    for pointer in ["/text_config/rope_parameters", "/rope_parameters"] {
        if let Some(serde_json::Value::Object(o)) = config.pointer_mut(pointer) {
            o.remove("type");
        }
    }
    let text = report(&config);
    assert!(
        text.contains("  rotary scheme on 10 attention layers\n"),
        "{text}"
    );
    assert!(!text.contains("partial_rotary_factor=1"), "{text}");
}
