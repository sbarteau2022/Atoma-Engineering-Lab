//! `om-loop --mcp-url URL --mcp-tool NAME` (packet MCP-HTTP, contract rules
//! C32 and C33): the model's call reaches the tool of an MCP server over
//! Streamable HTTP on a real loopback socket (the HTTP test server, a
//! bridge to the stdio test server), the run's record names the URL as the
//! tools' whole egress and replays with no server, and the options that
//! belong to a server's process are refused beside it. The protocol peer is
//! a conformance fixture, not a model: the test chooses the replies.
//!
//! Provenance: written in this repository (2026-12-24).

use super::common::*;
use super::text_yield::{ok, om_loop, read_run, refused, run_txt, server, task_file};
use om_harness::ir::harness_loop::{Disposition, EntryKind, ToolTarget};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

struct Bridge(Child, String);

impl Drop for Bridge {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn bridge(dir: &TempDir, sse: bool) -> Bridge {
    let port_file = dir.path().join("mcp-port");
    let mut c = Command::new(mcp_http_server_path());
    if sse {
        c.arg("--sse");
    }
    let child = c
        .arg("--port-file")
        .arg(&port_file)
        .arg("--")
        .arg(mcp_server_path())
        .spawn()
        .unwrap();
    let start = Instant::now();
    let port = loop {
        if let Ok(p) = std::fs::read_to_string(&port_file) {
            break p;
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(5));
    };
    Bridge(child, format!("http://127.0.0.1:{port}/mcp"))
}

#[test]
fn a_tool_is_called_over_streamable_http_and_the_run_replays_without_it() {
    for sse in [false, true] {
        let peer = Peer::start(&[
            "call\tc1\techo\t{\"text\":\"over http\"}",
            "call\tc2\tfinish\t{\"summary\":\"done\"}",
        ]);
        let dir = TempDir::new("mcp-url");
        let task = task_file(&dir);
        let b = bridge(&dir, sse);
        let out = dir.path().join("run");
        ok(&om_loop(
            &peer,
            &out,
            &task,
            &["--mcp-url", &b.1, "--mcp-tool", "echo"],
        ));
        let text = run_txt(&out);
        assert!(text.contains(&format!("mcp_url: {:?}\n", b.1)), "{text}");
        assert!(text.contains("mcp-confinement: remote"), "{text}");
        assert!(text.contains("replay: the same chain"), "{text}");
        let second = String::from_utf8(peer.request_body(2)).unwrap();
        assert!(second.contains("over http"), "{second}");
        drop(b);
        // The chain replays from the store alone, with the server gone.
        let (plan, log) = read_run(&out);
        let echo = plan.tool(b"echo").unwrap();
        assert!(matches!(echo.1.target, ToolTarget::Tool(_)));
        let ran = log.entries().iter().any(|e| match &e.body().kind {
            EntryKind::Turn(t) => t
                .calls
                .iter()
                .any(|c| matches!(c.disposition, Disposition::Ran { .. })),
            _ => false,
        });
        assert!(ran, "sse={sse}");
    }
}

#[test]
fn the_url_options_refuse_what_belongs_to_a_process() {
    let peer = Peer::start(&[]);
    let dir = TempDir::new("mcp-url-refused");
    let task = task_file(&dir);
    let out = dir.path().join("run");
    let (program, sha) = server();
    let url = "http://127.0.0.1:9/mcp";
    for (extra, words) in [
        (
            vec![
                "--mcp-url",
                url,
                "--mcp-server",
                &program,
                "--mcp-server-sha256",
                &sha,
                "--mcp-tool",
                "echo",
            ],
            "--mcp-url and --mcp-server",
        ),
        (
            vec!["--mcp-url", url, "--mcp-server", &program],
            "--mcp-url and --mcp-server",
        ),
        (
            vec!["--mcp-url", url, "--mcp-server-sha256", &sha],
            "--mcp-url and --mcp-server",
        ),
        (
            vec!["--mcp-url", url, "--mcp-arg", "x", "--mcp-tool", "echo"],
            "--mcp-arg is of an MCP server's process",
        ),
        (
            vec!["--mcp-url", url],
            "--mcp-url needs at least one --mcp-tool",
        ),
        (
            vec!["--mcp-key-env", "K", "--mcp-tool", "echo"],
            "--mcp-key-env needs --mcp-url",
        ),
        (
            vec![
                "--mcp-url",
                "http://127.0.0.1:9/a/../b",
                "--mcp-tool",
                "echo",
            ],
            "the MCP server URL is refused",
        ),
        (
            vec!["--mcp-url", "http://example.com/mcp", "--mcp-tool", "echo"],
            "a remote host needs https://",
        ),
    ] {
        let e = refused(&om_loop(&peer, &out, &task, &extra), 2);
        assert!(e.contains(words), "{extra:?}: {e}");
        assert!(!out.exists(), "{extra:?} wrote the run folder");
    }
}
