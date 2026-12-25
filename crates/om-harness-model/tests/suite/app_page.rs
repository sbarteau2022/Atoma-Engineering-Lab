//! The app edge's page in a real browser: `apps/ares/test/page.mjs` works it
//! as a person does, against `om-ares serve`, a run of this crate's `om-loop`
//! and a protocol peer as its model. What the person did is then read from
//! the run's own record, not from the page.
//!
//! Provenance: written in this repository (packet EDGE-7, 2026-12-25).

use super::app_edge::{verified, Home, ANN, VIEWER};
use super::common::*;
use super::dispatch::{RoutedPeer, ALPHA, A_SCRIPT};
use om_coord::CoordLog;
use om_harness::ir::harness_loop::bus::CoordKind;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};

/// An agent's words that would do something if a page took them for markup,
/// or would show as other words than they are.
const HOSTILE: &str = "<img src=x onerror=\"document.title='taken'\"><script>document.title='taken'</script> edit \u{202e}a()\u{2066} by hand";

#[test]
#[ignore = "needs a browser and the built page: scripts/ci/ares_app.sh"]
fn a_person_works_a_run_in_the_page() {
    let app = std::env::var_os("OM_ARES_APP").expect("OM_ARES_APP: the folder ares_app.py made");
    let shell = |id: &str, script: &str| {
        let args = serde_json::json!({ "script": script });
        format!("call\t{id}\tshell\t{args}")
    };
    let propose = serde_json::json!({"approach": HOSTILE, "why": "the module is new"});
    let lines = vec![
        shell("c1", "echo one"),
        // The nudge and the order are made while this reply is waited for.
        "slow\t12000".to_string(),
        shell("c2", "echo two"),
        format!("call\tp1\tpropose\t{propose}"),
        shell("c3", A_SCRIPT),
        "finish-call".to_string(),
    ];
    let mut waits = vec![shell("c1", "echo one")];
    waits.extend(vec!["stall\t600000".to_string(); 4]);
    let peer = RoutedPeer::start(&[(ALPHA, lines)]);
    let stalls = RoutedPeer::start(&[(ALPHA, waits)]);
    let alone = Peer::start(&["stall\t600000"]);
    let mut home = Home::new("app-page");
    home.app = Some(app.into());
    let answered = [
        ("answerer rule", "answerer seat"),
        ("wait-ms 0", "wait-ms 60000"),
    ];
    home.coordinated_with("pair.txt", &peer, 120, &answered)
        .coordinated("long.txt", &stalls, 600)
        .plan("small.txt", &alone, 600, &[]);
    let mut edge = home.serve();
    let at = edge.at.clone();

    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../apps/ares/")
        .join("test/page.mjs");
    let mut page = Command::new("node")
        .arg(script)
        .arg(format!("http://{at}/"))
        .arg(home.dir.path().join(format!("token-{ANN}")))
        .arg(home.dir.path().join(format!("token-{VIEWER}")))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("node");
    let mut to = page.stdin.take().unwrap();
    let mut run = None;
    let mut done = false;
    for line in BufReader::new(page.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        eprintln!("page: {line}");
        match line.split_once(' ').unwrap_or((&line, "")) {
            ("run", id) => run = Some(id.to_string()),
            // The edge goes and comes back at its address, under the page.
            ("restart", _) => {
                edge.stop();
                edge = home.serve_at(&at);
                to.write_all(b"back\n").unwrap();
            }
            ("done", _) => done = true,
            _ => {}
        }
    }
    let status = page.wait().unwrap();
    assert!(status.success() && done, "{status}");
    edge.stop();

    let run = home.run(&run.expect("the page said which run it started"));
    let said = verified(&run);
    assert!(said.contains("sent"), "{said}");
    // Verified just now, to its head.
    let log = CoordLog::read_so_far(&run.join("coord/coord.log")).unwrap();
    let seated = log
        .entries()
        .iter()
        .filter(|e| matches!(e.body().kind, CoordKind::Seat { .. }))
        .count();
    let refused = log
        .entries()
        .iter()
        .any(|e| matches!(e.body().kind, CoordKind::SeatRefused { .. }));
    assert!(
        seated == 3 && !refused,
        "a nudge, an order and an answer: {seated}"
    );
    // Each act and start once, and all of them hers: the viewer's were
    // refused, and nothing was sent twice.
    let acts = home.acts();
    assert!(acts.seated().iter().all(|a| a.name == ANN), "{acts:?}");
    assert_eq!(acts.seated().len(), 3);
    let requests: String = std::fs::read_dir(run.join("slices/packet-a/run/transcript"))
        .unwrap()
        .map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap_or_default())
        .collect();
    for words in [
        "raise it to ten, no more",
        // The model is shown the two line ends by their numbers.
        "check the empty input\\\\u{2028}first,\\\\u{2029}then\u{fe0f} the rest",
        "keep the old name, and say so",
    ] {
        assert!(requests.contains(words), "{words}");
    }
}
