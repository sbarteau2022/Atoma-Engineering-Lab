//! What the harness bounds and what it keeps from others: the size of what a
//! document reader gives, the model's key, the record's folder, who may open
//! a connection, and who may read the harness's memory.
//!
//! Provenance: written in this repository (packet PLE audit, 2026-12-29). No
//! source file is carried.

mod common;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use common::*;
use om_ple::documents::Readers;
use om_ple::session::Session;
use om_ple::stream::assemble;
use om_ple::workspace;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tungstenite::client::IntoClientRequest as _;
use tungstenite::WebSocket;

/// An empty folder of this test's own.
fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("om-ple-limits-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Readers whose program is the shell script `script`.
fn stand_in(dir: &Path, script: &str) -> Readers {
    let python = dir.join("reader.sh");
    std::fs::write(&python, format!("#!/bin/sh\n{script}\n")).unwrap();
    std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
    Readers {
        python,
        folder: dir.to_path_buf(),
    }
}

fn read(script: &str, name: &str) -> Result<usize, String> {
    let dir = folder(name);
    let readers = stand_in(&dir, script);
    let ends = Instant::now() + Duration::from_secs(60);
    let out = readers
        .read(&dir.join("work"), "plan.csv", b"a,b\n", ends)
        .map(|r| r.text.len());
    let _ = std::fs::remove_dir_all(&dir);
    out
}

const BIG: &str = "/usr/bin/head -c 34000000 /dev/zero | /usr/bin/tr '\\0' a";
const LAST: &str = "for a in \"$@\"; do last=$a; done";

#[test]
fn a_reading_over_32_mib_is_refused_by_the_documents_name() {
    let why = read(
        &format!("printf '{{\"format\":\"'; {BIG}; printf '\"}}'"),
        "text",
    )
    .expect_err("taken in");
    assert!(why.contains("plan.csv") && why.contains("32 MiB"), "{why}");
    assert!(why.contains("a part"), "{why}");
}

#[test]
fn pictures_over_32_mib_are_refused_by_the_documents_name() {
    let script = format!("{LAST}; {BIG} > \"$last/p.png\"; echo '{{}}'");
    let why = read(&script, "pictures").expect_err("taken in");
    assert!(why.contains("plan.csv") && why.contains("32 MiB"), "{why}");
}

#[test]
fn a_reader_s_long_error_text_is_not_said_whole() {
    let why = read(&format!("{BIG} >&2; exit 1"), "error").expect_err("no reading");
    assert!(
        why.contains("the reader failed"),
        "{}",
        &why[..200.min(why.len())]
    );
    assert!(why.len() < 8192, "{} bytes", why.len());
}

#[test]
fn the_key_an_endpoint_quotes_back_is_in_no_frame() {
    let (base, _) = model(|_, _| {
        let body = json!({"error": {"message": "Incorrect API key provided: test-key."}});
        (400, body.to_string())
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    let said = format!(
        "{}\n{}\n{:?}",
        seen.logs.join("\n"),
        seen.done,
        seen.commands
    );
    assert!(said.contains("Incorrect API key"), "{said}");
    assert!(!said.contains("test-key"), "{said}");
}

#[test]
fn an_edit_is_said_to_be_on_the_line_it_is_on() {
    let (base, asked) = model(|n, _| match n {
        0 => call(
            "a",
            "edit_file",
            json!({"path": "/app/f.txt", "old": "three", "new": "drei"}),
        ),
        _ => call("z", "finish", json!({"summary": "done"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let files = HashMap::from([("/app/f.txt".to_string(), b"one\ntwo\nthree\n".to_vec())]);
    evaluate(&mut ws, files);
    let asked = asked.lock().unwrap();
    let said = asked[1]["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .to_string();
    assert!(said.contains("near line 3"), "{said}");
}

#[test]
fn a_rule_that_is_spent_is_let_go_once() {
    let (base, _) = model(|n, _| call(&format!("f{n}"), "finish", json!({"summary": "done"})));
    let mut ws = connect("gemini-test", &base);
    let mut first = task(3600, json!([]));
    first["instruction"] = json!("Write one file, `/app/results.json`, holding a JSON object.");
    send(&mut ws, first);
    let seen = evaluate(&mut ws, HashMap::new());
    let let_go = seen
        .logs
        .iter()
        .filter(|l| l.contains("finish is taken") && l.contains("missing or empty"))
        .count();
    assert_eq!(let_go, 1, "{:?}", seen.logs);
}

#[test]
fn a_kept_record_can_be_reached_by_its_owner_alone() {
    let (base, _) = model(|_, _| call("a", "finish", json!({"summary": "done"})));
    let (mut ws, records) = connect_keeping("gemini-test", &base, &[], true);
    send(&mut ws, task(3600, json!([])));
    evaluate(&mut ws, HashMap::new());
    let kept = records_after(ws, &records);
    assert!(!kept.is_empty());
    for record in kept {
        let folder = record.ancestors().find(|p| p.parent() == Some(&records));
        let folder = folder.unwrap_or(&record);
        let mode = std::fs::metadata(folder).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0, "{} is {mode:o}", folder.display());
    }
    let _ = std::fs::remove_dir_all(records);
}

/// A browser names the page it acts for in every WebSocket handshake, and no
/// evaluator does: a page a developer has open must not give this server
/// tasks, which it works with the developer's key.
#[test]
fn a_handshake_with_an_origin_is_refused_by_name() {
    let (base, asked) = model(|_, _| call("a", "finish", json!({"summary": "done"})));
    let (ws, _) = connect_keeping("gemini-test", &base, &[], false);
    let address = ws.get_ref().peer_addr().unwrap();
    let mut request = format!("ws://{address}/").into_client_request().unwrap();
    request
        .headers_mut()
        .insert("Origin", "http://example.invalid".parse().unwrap());
    let stream = TcpStream::connect(address).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    let refused = match tungstenite::client(request, stream) {
        Err(tungstenite::HandshakeError::Failure(tungstenite::Error::Http(answer))) => answer,
        other => panic!("not refused: {:?}", other.map(|(_, answer)| answer)),
    };
    assert_eq!(refused.status(), 403);
    let body = refused.body().as_deref().unwrap_or_default();
    assert!(String::from_utf8_lossy(body).contains("Origin"), "{body:?}");
    assert!(asked.lock().unwrap().is_empty());
}

#[test]
fn past_64_open_connections_the_next_is_refused() {
    let (ws, _) = connect_keeping("gemini-test", "http://127.0.0.1:1/v1", &[], false);
    let address = ws.get_ref().peer_addr().unwrap();
    // With the one above, 64 are open.
    let held: Vec<TcpStream> = (1..64)
        .map(|_| TcpStream::connect(address).unwrap())
        .collect();
    let mut over = TcpStream::connect(address).unwrap();
    over.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut said = String::new();
    let _ = over.write_all(b"GET / HTTP/1.1\r\n\r\n");
    let _ = over.read_to_string(&mut said);
    assert!(said.starts_with("HTTP/1.1 503"), "{said:?}");
    drop(held);
}

/// The key is in the harness's environment. A program of the same account
/// (a document reader that a file took over) must not read it there.
#[test]
fn another_program_of_the_same_account_cannot_read_the_harness_environment() {
    // Root reads every process: the two run as an account that is not.
    let root = om_private::user() == Some(0);
    let as_other = |command: &mut Command| {
        if root {
            command.uid(65_534).gid(65_534);
        }
    };
    let dir = folder("environ");
    let program = dir.join("om-ple");
    std::fs::copy(env!("CARGO_BIN_EXE_om-ple"), &program).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    let environ = |pid: u32| {
        let mut cat = Command::new("/bin/cat");
        cat.arg(format!("/proc/{pid}/environ"));
        as_other(&mut cat);
        cat.output().unwrap()
    };
    let mut plain = Command::new("/bin/sleep");
    plain.arg("30").env("MARK", "seen");
    as_other(&mut plain);
    let mut plain = plain.spawn().unwrap();
    let control = environ(plain.id());
    let _ = plain.kill();
    let _ = plain.wait();
    assert!(
        String::from_utf8_lossy(&control.stdout).contains("MARK=seen"),
        "the reader cannot read any process here: {control:?}"
    );

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Command::new(&program);
    server
        .env_clear()
        .env("PORT", port.to_string())
        .env("MODEL_NAME", "gemini-test")
        .env("MODEL_BASE_URL", "http://127.0.0.1:1/v1")
        .env("MODEL_API_KEY", "test-key")
        .stderr(Stdio::null());
    as_other(&mut server);
    let mut server = server.spawn().unwrap();
    let ends = Instant::now() + Duration::from_secs(20);
    while TcpStream::connect(("127.0.0.1", port)).is_err() && Instant::now() < ends {
        std::thread::sleep(Duration::from_millis(50));
    }
    let listening = TcpStream::connect(("127.0.0.1", port)).is_ok();
    let got = environ(server.id());
    let _ = server.kill();
    let _ = server.wait();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(listening, "the server did not listen");
    assert!(
        !String::from_utf8_lossy(&got.stdout).contains("test-key"),
        "the key was read"
    );
}

/// A reply's thinking comes in many pieces. Joining them takes no longer than
/// joining as many pieces of text.
#[test]
fn many_thinking_pieces_are_joined_as_fast_as_text() {
    let piece = "x".repeat(100);
    let timed = |delta: Value| {
        let mut body = String::new();
        let chunk = json!({"choices": [{"delta": delta}]});
        let end = json!({"choices": [{"delta": {}, "finish_reason": "stop"}]});
        for _ in 0..20_000 {
            body.push_str(&format!("data: {chunk}\n\n"));
        }
        body.push_str(&format!(
            "data: {end}\n\ndata: {}\n\ndata: [DONE]\n\n",
            usage()
        ));
        let start = Instant::now();
        let got = assemble(body.as_bytes(), true, || "c".to_string());
        assert!(got.is_ok(), "{:?}", got.err());
        start.elapsed()
    };
    let text = timed(json!({"content": piece}));
    let thinking = timed(json!({"thinking_blocks": [{"type": "thinking", "thinking": piece}]}));
    assert!(
        thinking < text * 3 + Duration::from_millis(300),
        "thinking {thinking:?}, text {text:?}"
    );
}

const LONG_KEY: &str = "sk-abcdefghijklmnopqrstuvwxyz-0123456789-ABCDEFGH";

/// What is said of a run whose endpoint answers 200 with `body`.
fn said_of(body: String) -> String {
    let (base, _) = model_keyed(LONG_KEY, move |n, _| match n {
        0 => (200, body.clone()),
        _ => call("z", "finish", json!({"summary": "done"})),
    });
    let (mut ws, _) = connect_keyed(LONG_KEY, "gemini-test", &base, &[], false);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    format!("{}\n{}", seen.logs.join("\n"), seen.done)
}

/// An answer that is not JSON is quoted in part, and the part must not be of
/// the key: at its start, further in, or split over two events.
#[test]
fn no_part_of_the_key_is_quoted_from_an_answer_that_is_not_json() {
    let (one, two) = LONG_KEY.split_at(20);
    for body in [
        format!("data: {LONG_KEY}\n\n"),
        format!("data: {{\"said\": {LONG_KEY}}}\n\n"),
        format!("data: {one}\n\ndata: {two}\n\n"),
    ] {
        let said = said_of(body);
        assert!(said.contains("not strict JSON"), "{said}");
        for part in [&LONG_KEY[..12], &LONG_KEY[20..32]] {
            assert!(!said.contains(part), "{said}");
        }
    }
}

/// Plays the evaluator until `done`; `run` gives what a command answers: exit
/// code, output, whether it was cut and whether it ran out of time.
fn play(ws: &mut WebSocket<TcpStream>, run: impl Fn(&str) -> (i32, String, bool, bool)) {
    loop {
        let Ok(tungstenite::Message::Text(text)) = ws.read() else {
            return;
        };
        let frame: Value = serde_json::from_str(&text).unwrap();
        let id = frame["id"].clone();
        match frame["type"].as_str().unwrap() {
            "exec" => {
                let (exit, output, cut, late) = run(frame["command"].as_str().unwrap());
                send(
                    ws,
                    json!({"type": "result", "id": id, "ok": true, "exit_code": exit,
                        "output": output, "truncated": cut, "timed_out": late}),
                );
            }
            "read_file" => {
                let bytes = std::fs::read(frame["path"].as_str().unwrap()).unwrap();
                send(
                    ws,
                    json!({"type": "result", "id": id, "ok": true, "content_b64": B64.encode(&bytes),
                        "size": bytes.len(), "truncated": false}),
                );
            }
            "done" => return,
            _ => {}
        }
    }
}

/// The digests of many files are more than one command's output holds.
#[test]
fn a_list_of_files_that_was_cut_is_read_whole() {
    let dir = folder("many");
    for n in 0..60 {
        std::fs::write(dir.join(format!("f{n:02}")), format!("{n}")).unwrap();
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let evaluator = std::thread::spawn(move || {
        let stream = TcpStream::connect(address).unwrap();
        let (mut ws, _) = tungstenite::client(format!("ws://{address}/"), stream).unwrap();
        send(&mut ws, task(3600, json!([])));
        play(&mut ws, |command| {
            let ran = Command::new("bash")
                .arg("-c")
                .arg(command)
                .output()
                .unwrap();
            let mut said = String::from_utf8(ran.stdout).unwrap();
            // As the kit cuts a long output: its middle.
            let cut = said.len() > 1000;
            if cut {
                said = format!("{}\n[...]\n{}", &said[..500], &said[said.len() - 500..]);
            }
            (ran.status.code().unwrap_or(-1), said, cut, false)
        });
    });
    let (session, _, owner) = Session::serve(listener.accept().unwrap().0).unwrap();
    let paths = vec![dir.display().to_string()];
    let sums = workspace::sums(&session, "", &paths).unwrap();
    assert_eq!(sums.lines().count(), 60, "{sums}");
    assert!(sums.lines().all(|l| l.contains("/f")), "{sums}");
    let state = workspace::state(&session, &paths[0]).unwrap();
    assert_eq!(state.len(), 60, "{state:?}");
    session.finish("done");
    drop(session);
    let _ = owner.join();
    evaluator.join().unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_search_that_did_not_finish_is_said_to_be_so() {
    let (base, asked) = model(|n, _| match n {
        0 => call("a", "find_files", json!({"path": "/app"})),
        _ => call("z", "finish", json!({"summary": "done"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    play(&mut ws, |command| {
        if command.contains("head -n") {
            (2, "/app/a\n".to_string(), true, true)
        } else {
            (0, "1000.5\n".to_string(), false, false)
        }
    });
    let asked = asked.lock().unwrap();
    let said = asked[1]["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .to_string();
    for part in ["exit_code=2", "stopped after 120 s", "was cut"] {
        assert!(said.contains(part), "{part}: {said}");
    }
}

#[test]
fn places_that_overlap_are_each_counted() {
    let (base, asked) = model(|n, _| match n {
        0 => call(
            "a",
            "edit_file",
            json!({"path": "/app/f.txt", "old": "aa", "new": "b"}),
        ),
        _ => call("z", "finish", json!({"summary": "done"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let files = HashMap::from([("/app/f.txt".to_string(), b"xaaay\n".to_vec())]);
    evaluate(&mut ws, files);
    let asked = asked.lock().unwrap();
    let said = asked[1]["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .to_string();
    assert!(said.contains("occurs 2 times"), "{said}");
}

/// A list too long to be read even from a file is not taken in part.
#[test]
fn a_list_of_files_too_long_to_read_whole_is_refused() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let evaluator = std::thread::spawn(move || {
        let stream = TcpStream::connect(address).unwrap();
        let (mut ws, _) = tungstenite::client(format!("ws://{address}/"), stream).unwrap();
        send(&mut ws, task(3600, json!([])));
        loop {
            let frame = next(&mut ws);
            let id = frame["id"].clone();
            let answer = match frame["type"].as_str().unwrap() {
                "exec" => json!({"type": "result", "id": id, "ok": true, "exit_code": 0,
                    "output": "/tmp/list\n", "truncated": true, "timed_out": false}),
                "read_file" => json!({"type": "result", "id": id, "ok": true,
                    "content_b64": "", "size": 200_000_000, "truncated": true}),
                "done" => return,
                _ => continue,
            };
            // The command that writes the list to a file says its name whole.
            let mut answer = answer;
            let command = frame["command"].as_str().unwrap_or("");
            if command.starts_with("t=$(mktemp)") || command.starts_with("rm ") {
                answer["truncated"] = json!(false);
            }
            send(&mut ws, answer);
        }
    });
    let (session, _, owner) = Session::serve(listener.accept().unwrap().0).unwrap();
    let why = workspace::sums(&session, "", &["/app".to_string()]).expect_err("taken in part");
    assert!(why.contains("cannot be read whole"), "{why}");
    session.finish("done");
    drop(session);
    let _ = owner.join();
    evaluator.join().unwrap();
}
