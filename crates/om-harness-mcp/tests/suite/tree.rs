//! A server and everything it started end together: at a timeout, a fault,
//! the client's end, and after the server exited by itself (audit MCP-1).
//! The server's grandchild holds its pipes, and on Linux left its session.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-harness-mcp).

use crate::common::*;
use om_harness::TransportReply;
use om_harness_mcp::McpClient;
use std::time::Duration;

/// The grandchild's id, killed when the test is over so that a failing run
/// leaves nothing behind.
struct Grandchild(u32);

impl Drop for Grandchild {
    fn drop(&mut self) {
        if alive(self.0) {
            let _ = std::process::Command::new("kill")
                .args(["-9", &self.0.to_string()])
                .status();
        }
    }
}

fn start(mode: &str) -> (Rig, McpClient, Grandchild) {
    let rig = Rig::new("tree");
    let file = rig.dir.path().join("grandchild");
    let mut config = rig.config(mode);
    config
        .args
        .extend(["--grandchild".to_string(), file.display().to_string()]);
    let client = McpClient::start(config).unwrap();
    let id = std::fs::read_to_string(file).unwrap().parse().unwrap();
    assert!(alive(id));
    (rig, client, Grandchild(id))
}

fn assert_gone(rig: &Rig, grandchild: &Grandchild, when: &str) {
    // `Tree::end` checks before it returns, so no waiting is owed; but where
    // the system reaps an orphan, it does so in its own time.
    let reaping = Duration::from_secs(if cfg!(target_os = "linux") { 0 } else { 3 });
    assert!(!alive(rig.pid()), "{when}: the server is left");
    assert!(
        gone_within(grandchild.0, reaping),
        "{when}: the grandchild is left"
    );
}

#[test]
fn a_timeout_ends_what_the_server_started() {
    let (rig, mut client, grandchild) = start("never-answers");
    let reply = call(&mut client, "echo", r#"{"text":"a"}"#, &limits(200, 4096)).unwrap();
    assert_eq!(reply, TransportReply::TimedOut);
    assert_gone(&rig, &grandchild, "timeout");
}

#[test]
fn a_fault_ends_what_the_server_started() {
    let (rig, mut client, grandchild) = start("garbage");
    let text = message(call(&mut client, "echo", r#"{"text":"a"}"#, &easy()).unwrap_err());
    assert!(text.contains("stderr_complete=true"), "{text}");
    assert_gone(&rig, &grandchild, "fault");
}

#[test]
fn the_end_of_the_client_ends_what_the_server_started() {
    let (rig, client, grandchild) = start("honest");
    drop(client);
    assert_gone(&rig, &grandchild, "drop");
}

/// The server exits by itself. Its grandchild holds the output open, so the
/// call runs to its deadline; or another test's end has taken the orphan
/// already, and the output closes.
#[test]
fn what_a_server_that_exited_left_running_is_ended() {
    let (rig, mut client, grandchild) = start("exit-before-answer");
    match call(&mut client, "echo", r#"{"text":"a"}"#, &limits(500, 4096)) {
        Ok(reply) => assert_eq!(reply, TransportReply::TimedOut),
        Err(e) => assert!(e.to_string().contains("closed its output"), "{e}"),
    }
    assert_gone(&rig, &grandchild, "exit");
}

/// A shell command's tree ends while a server runs, and a server ends while a
/// command runs: neither takes the other's processes.
#[test]
fn a_command_s_tree_and_a_server_s_tree_leave_each_other_alone() {
    let sleeper = || {
        let mut c = std::process::Command::new("sleep");
        c.arg("600");
        om_jail::tree::start(&mut c).unwrap()
    };
    let (rig, client, grandchild) = start("honest");
    let (mut first, mut tree) = sleeper();
    let (mut second, mut other) = sleeper();
    tree.end(&mut first, om_jail::tree::END_BOUND).unwrap();
    assert!(alive(rig.pid()) && alive(grandchild.0));
    drop(client);
    assert_gone(&rig, &grandchild, "drop beside a command");
    std::thread::sleep(Duration::from_millis(20));
    assert!(
        second.try_wait().unwrap().is_none(),
        "the command was taken"
    );
    other.end(&mut second, om_jail::tree::END_BOUND).unwrap();
}

/// PREREG A2: 100 ends, none leaves a process.
#[test]
#[ignore = "A2: run once"]
fn a_hundred_ends_leave_nothing() {
    for round in 0..100u32 {
        match round % 4 {
            0 => a_timeout_ends_what_the_server_started(),
            1 => a_fault_ends_what_the_server_started(),
            2 => the_end_of_the_client_ends_what_the_server_started(),
            _ => what_a_server_that_exited_left_running_is_ended(),
        }
    }
}

/// PREREG A3: a line of 64 MiB, in a release build.
#[test]
#[ignore = "A3: a timing, run in release"]
fn a_line_of_64_mib_is_read_in_under_a_second() {
    let rig = Rig::new("long");
    let mut config = rig.config("big");
    config.args = vec![
        "--mode".to_string(),
        "big".to_string(),
        "--oversize".to_string(),
        (64usize << 20).to_string(),
    ];
    config.max_line_bytes = 65 << 20;
    let mut client = McpClient::start(config).unwrap();
    let started = std::time::Instant::now();
    let reply = call(
        &mut client,
        "echo",
        r#"{"text":"a"}"#,
        &limits(600_000, 65 << 20),
    )
    .unwrap();
    let took = started.elapsed();
    let TransportReply::Returned(bytes) = reply else {
        panic!("not returned");
    };
    println!("A3: bytes={}, millis={}", bytes.len(), took.as_millis());
    assert!(took < Duration::from_secs(1), "{took:?}");
}
