//! The harness command through the server: `om-loop` -> `om-server relay` ->
//! the protocol peer (packet RELAY-1, `evidence/review/relay-r22.txt`).
//!
//! All three are real processes. The peer is a conformance fixture, not a
//! model; what is tested is the path a hosted API model takes: the harness
//! asks this server for the model and its context window, sends every turn
//! to it, and the server forwards, records and answers. Then the same
//! harness run is made again against a **replay** of that record with the
//! peer gone: it must send the same bytes, be given the same answers and end
//! the same way.
//!
//! Provenance: written in this repository, 2026-12-19. No source file is
//! carried.

use super::common::*;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};

/// A running `om-server relay`; stopped with SIGTERM so it ends its record.
struct Relay {
    child: Child,
    addr: String,
    lines: std::sync::mpsc::Receiver<String>,
}

impl Relay {
    fn start(args: &[&str]) -> Relay {
        Relay::start_env(args, &[])
    }

    fn start_env(args: &[&str], env: &[(&str, &str)]) -> Relay {
        let mut child = Command::new(om_server_path())
            .args(["relay", "--listen", "127.0.0.1:0", "--edge-threads", "2"])
            .args(args)
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("om-server did not start");
        let stderr = child.stderr.take().unwrap();
        let (tx, lines) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        let mut seen = Vec::new();
        let addr = loop {
            let line = lines
                .recv_timeout(std::time::Duration::from_secs(60))
                .unwrap_or_else(|e| panic!("om-server relay did not listen ({e}): {seen:#?}"));
            if let Some(rest) = line.split("listening on ").nth(1) {
                break rest.split(' ').next().unwrap().to_string();
            }
            seen.push(line);
        };
        Relay { child, addr, lines }
    }

    fn base(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// SIGTERM; returns the lines the server printed after it listened.
    fn stop(mut self) -> Vec<String> {
        let status = Command::new("kill")
            .arg("-TERM")
            .arg(self.child.id().to_string())
            .status()
            .unwrap();
        assert!(status.success());
        let code = self.child.wait().unwrap().code();
        let mut lines = Vec::new();
        while let Ok(l) = self
            .lines
            .recv_timeout(std::time::Duration::from_millis(200))
        {
            lines.push(l);
        }
        assert_eq!(code, Some(0), "{lines:#?}");
        lines
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn om_loop(endpoint: &str, out: &Path, task: &Path) -> Output {
    // No --context-window: the harness must learn it from this server's
    // /v1/models, as it would for a served model.
    Command::new(recorder_path())
        .args(["--endpoint", endpoint, "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--token-ceiling", "100000"])
        .arg(task)
        .output()
        .expect("the recorder did not start")
}

fn om_server(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(om_server_path()).args(args).output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn read(path: std::path::PathBuf) -> Vec<u8> {
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn the_harness_runs_through_the_server_and_again_from_the_servers_record() {
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"echo relayed > made.txt; echo done\"}",
        "finish-call",
    ]);
    let dir = TempDir::new("relay-e2e");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, b"List the files in the directory.").unwrap();
    let record = dir.path().join("relay-record");
    let relay = Relay::start(&[
        "--upstream-url",
        &format!("{}/v1", peer.base()),
        "--upstream-model",
        "peer-model",
        "--context-window",
        "8192",
        "--run-dir",
        record.to_str().unwrap(),
    ]);

    let run = dir.path().join("run");
    let result = om_loop(&relay.base(), &run, &task);
    assert!(
        result.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    let run_txt = std::fs::read_to_string(run.join("run.txt")).unwrap();
    for want in [
        "outcome: Finished",
        "turns: 2",
        "tool_calls: 1",
        "http_exchanges: 2",
        "faults: 0\n",
    ] {
        assert!(run_txt.contains(want), "no {want:?} in {run_txt}");
    }
    // The tool really ran, between the two relayed turns.
    assert_eq!(
        std::fs::read_to_string(run.join("work").join("made.txt")).unwrap(),
        "relayed\n"
    );
    let ended = relay.stop();
    assert!(
        ended
            .iter()
            .any(|l| l.contains("relay record: exchanges=2 ")),
        "{ended:#?}"
    );

    // Three views of each exchange agree: what the harness wrote, what the
    // server recorded, and what the peer received and sent.
    let ex = record.join("exchanges");
    for n in 1..=2usize {
        let asked = read(run.join("transcript").join(format!("{n:03}-request.json")));
        assert_eq!(
            asked,
            read(ex.join(format!("{n:06}.request.json"))),
            "request {n}"
        );
        let forwarded = read(ex.join(format!("{n:06}.forwarded.json")));
        assert_eq!(forwarded, peer.request_body(n), "forwarded {n}");
        let mut a: serde_json::Value = serde_json::from_slice(&asked).unwrap();
        let f: serde_json::Value = serde_json::from_slice(&forwarded).unwrap();
        // Packet SC-3: the harness sends its run's lane (interactive, the
        // workflow id from the plan digest); the relay checks it and does not
        // forward it, and the rest is the harness's own object.
        let lane = a.as_object_mut().unwrap().remove("lane").expect("a lane");
        assert_eq!(lane["class"], 0, "{lane}");
        assert!(lane["workflow"].as_u64().is_some_and(|w| w > 0), "{lane}");
        assert!(lane.get("agent").is_none(), "{lane}");
        assert!(f.get("lane").is_none());
        assert_eq!(
            a, f,
            "the forwarded object is the harness's own (model peer-model)"
        );
        assert_eq!(
            read(run.join("transcript").join(format!("{n:03}-response.body"))),
            read(ex.join(format!("{n:06}.response.body"))),
            "response {n}"
        );
    }
    let head = String::from_utf8_lossy(&peer.request(1)).to_string();
    assert!(
        head.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"),
        "{head}"
    );

    let rec = record.to_str().unwrap();
    let (ok, out, err) = om_server(&["relay-verify", rec]);
    assert!(ok, "{err}");
    assert!(
        out.contains("exchanges: 2 (answered 2, faults 0)") && out.ends_with("PASS\n"),
        "{out}"
    );

    let (ok, report, err) =
        om_server(&["relay-report", rec, "--harness-run", run.to_str().unwrap()]);
    assert!(ok, "{err}");
    for want in [
        "  exchanges: 2\n",
        "  by status: 200 2\n",
        "  finish reasons: tool_calls 2\n",
        "  tool calls by name: finish 1, shell 1\n",
        "  requests in the harness transcript: 2; found in this record by digest: 2\n",
        "    outcome: Finished",
    ] {
        assert!(report.contains(want), "no {want:?} in:\n{report}");
    }

    // The peer goes away. The same harness run against a replay of the
    // record: no model anywhere, the same tool run, the same exchange.
    drop(peer);
    let record_2 = dir.path().join("relay-record-2");
    let replay = Relay::start(&[
        "--replay",
        rec,
        "--upstream-model",
        "peer-model",
        "--context-window",
        "8192",
        "--run-dir",
        record_2.to_str().unwrap(),
    ]);
    let run_2 = dir.path().join("run-2");
    let result = om_loop(&replay.base(), &run_2, &task);
    assert!(
        result.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    replay.stop();
    // Every request the second run sent is, byte for byte, one the first run
    // sent (or the replay would have missed), it was given the same answers,
    // and it ended the same way. The two logs' chain heads differ, as they
    // must: a loop log also holds what the wall clock read.
    for n in 1..=2usize {
        for part in ["request.json", "response.body"] {
            let name = format!("{n:03}-{part}");
            assert_eq!(
                read(run_2.join("transcript").join(&name)),
                read(run.join("transcript").join(&name)),
                "{name}"
            );
        }
    }
    let run_txt_2 = std::fs::read_to_string(run_2.join("run.txt")).unwrap();
    let line = |text: &str, key: &str| -> String {
        text.lines()
            .find(|l| l.starts_with(key))
            .unwrap_or_else(|| panic!("no {key} in {text}"))
            .to_string()
    };
    for key in [
        "outcome: ",
        "turns: ",
        "tool_calls: ",
        "tokens_reported: ",
        "http_exchanges: ",
        "faults: ",
    ] {
        assert_eq!(line(&run_txt_2, key), line(&run_txt, key));
    }
    assert_eq!(
        std::fs::read_to_string(run_2.join("work").join("made.txt")).unwrap(),
        "relayed\n"
    );
    let (ok, out, err) = om_server(&["relay-verify", record_2.to_str().unwrap()]);
    assert!(ok, "{err}");
    assert!(
        out.contains("mode=replay") && out.contains("exchanges: 2 (answered 2, faults 0)"),
        "{out}"
    );
}

/// HARDEN-1, gap G6, closed 2026-12-24 with the change that gave a run's
/// commands the internet. The relay on this machine holds the upstream's key
/// and a command of the run reaches it, so the relay asks for a token: the
/// harness has it, its commands do not, and what a command posts is refused
/// and never forwarded. The control is the same run against a relay that was
/// told to serve everyone: the command's post is forwarded with the key, a
/// third exchange beside the run's two.
#[test]
fn a_command_of_the_run_cannot_spend_the_relays_key() {
    let body = r#"{"messages":[{"role":"user","content":"spend"}]}"#;
    let script = format!(
        "exec 3<>/dev/tcp/127.0.0.1/$OM_T_PORT && printf 'POST /v1/chat/completions HTTP/1.1\\r\\nHost: 127.0.0.1\\r\\nContent-Type: application/json\\r\\nContent-Length: {}\\r\\nConnection: close\\r\\n\\r\\n%s' '{body}' >&3 && head -n 1 <&3 > answer",
        body.len()
    );
    let call = format!(
        "call\tc1\tshell\t{}",
        serde_json::json!({ "script": script })
    );
    let dir = TempDir::new("relay-key");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, b"Ask.").unwrap();
    let log = dir.path().join("auth.log");
    // The token as a person makes one: the relay is given its digest, the
    // harness the token.
    let (who, held) = (dir.path().join("who"), dir.path().join("run-token"));
    let (who, held) = (who.to_str().unwrap(), held.to_str().unwrap());
    let run = ["--role", "operator", "--name", "run", "--new-token", held];
    let (issued, _, err) = om_server(&[&["auth-issue", who], &run[..]].concat());
    assert!(issued, "{err}");
    let held = std::fs::read_to_string(held).unwrap();
    let held = held.trim_end();
    let token = ["--principals", who, "--auth-log", log.to_str().unwrap()];
    for (name, asks, replies, answer, exchanges) in [
        ("token", &token[..], 1, "HTTP/1.1 401 ", 2),
        (
            "everyone",
            &["--unauthenticated-listen"],
            2,
            "HTTP/1.1 200 ",
            3,
        ),
    ] {
        let mut said = vec![call.as_str()];
        said.extend(std::iter::repeat_n("finish-call", replies));
        let peer = Peer::start(&said);
        let (url, record) = (format!("{}/v1", peer.base()), dir.path().join(name));
        let mut args = vec!["--upstream-url", &url, "--upstream-model", "peer-model"];
        args.extend(["--context-window", "8192", "--api-key-env", "OM_T_UPSTREAM"]);
        args.extend(["--run-dir", record.to_str().unwrap()]);
        args.extend(asks);
        let relay = Relay::start_env(&args, &[("OM_T_UPSTREAM", "upstream-key")]);
        let run = dir.path().join(format!("{name}-run"));
        let result = Command::new(recorder_path())
            .args(["--endpoint", &relay.base(), "--model", "peer-model"])
            .args(["--token-ceiling", "100000", "--api-key-env", "OM_T_TOKEN"])
            .args(["--shell-env", "OM_T_PORT", "--out"])
            .arg(&run)
            .arg(&task)
            .env("OM_T_TOKEN", held)
            .env("OM_T_PORT", relay.addr.rsplit(':').next().unwrap())
            .output()
            .unwrap();
        ok(&result);
        let got = std::fs::read_to_string(run.join("work/answer")).unwrap();
        assert!(got.starts_with(answer), "{name}: {got}");
        let ended = relay.stop();
        let wants = format!("relay record: exchanges={exchanges} ");
        assert!(
            ended.iter().any(|l| l.contains(&wants)),
            "{name}: {ended:#?}"
        );
    }
}
