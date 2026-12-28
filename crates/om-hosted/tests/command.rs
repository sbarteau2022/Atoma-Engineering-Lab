//! `om-loop library` and `om-loop export` by their effects: the exit status,
//! the files made and the bytes sent.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).

mod common;

use common::{answer, capture, point_json, query_bodies, recorded_runs, scratch};
use om_hosted::command::{export_command, library};
use om_hosted::entry::{hex, ResearchEntry};
use om_hosted::export::read_cursor;
use om_hosted::pull::read_record;
use om_hosted::queue::{Kind, Queue, Role};
use om_ir::digest::Digest32;
use std::path::Path;
use std::process::ExitCode;
use std::sync::mpsc::Receiver;
use std::time::Duration;

const SOURCE: &str = "https://a.example/p";

fn code(c: u8) -> String {
    format!("{:?}", ExitCode::from(c))
}

fn run(f: fn(&[String]) -> ExitCode, args: &[&str]) -> String {
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    format!("{:?}", f(&args))
}

fn text(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn entry() -> ResearchEntry {
    ResearchEntry::new(SOURCE, "2026-12-20", Digest32([3; 32]), "a finding", &[]).unwrap()
}

fn request(got: &Receiver<Vec<u8>>) -> String {
    String::from_utf8(got.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap()
}

#[test]
fn submit_queues_what_its_flags_say_and_show_reads_it() {
    let dir = scratch("cmd-submit");
    let (queue, file) = (dir.join("q"), dir.join("text"));
    std::fs::write(&file, "a finding\n\n").unwrap();
    let receipt = hex(&Digest32([3; 32]));
    let good = [
        "submit",
        "--queue",
        text(&queue),
        "--role",
        "orchestrator",
        "--source",
        SOURCE,
        "--date-read",
        "2026-12-20",
        "--receipt",
        &receipt,
        "--text-file",
        text(&file),
    ];
    // Lines that are not a command: status 2, nothing made.
    let twice = [&good[..], &["--role", "agent"]].concat();
    let short = [&good[..], &["--key-env"]].concat();
    let unknown = [&good[..], &["--url", "http://127.0.0.1:9"]].concat();
    let no_receipt = [&good[..9], &good[11..]].concat();
    let bad_receipt = [&good[..10], &["AB"], &good[11..]].concat();
    for args in [
        &[][..],
        &["publish"],
        &twice,
        &short,
        &unknown,
        &no_receipt,
        &bad_receipt,
    ] {
        assert_eq!(run(library, args), code(2), "{args:?}");
    }
    // A key in the text is refused.
    std::env::set_var("OM_HOSTED_TEST_CMD_SUBMIT", "a finding");
    let keyed = [&good[..], &["--key-env", "OM_HOSTED_TEST_CMD_SUBMIT"]].concat();
    assert_eq!(run(library, &keyed), code(1));
    assert!(!queue.exists());
    assert_eq!(run(library, &good), code(0));
    let q = Queue::read(&queue).unwrap();
    assert_eq!(
        q.pending(),
        vec![(Role::Orchestrator, entry())],
        "one entry, as the flags say"
    );
    assert_eq!(run(library, &["show", "--queue", text(&queue)]), code(0));
    std::fs::write(queue.join("queue.bin"), b"\x04\0\0\0junk").unwrap();
    assert_eq!(run(library, &["show", "--queue", text(&queue)]), code(1));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn query_asks_for_eight_or_k_and_keeps_the_answer() {
    let dir = scratch("cmd-query");
    let record = dir.join("pulls");
    let (first, second) = query_bodies(&[point_json(&entry(), &[])]);
    for (more, limit) in [(&[][..], 8), (&["--k", "3"][..], 3)] {
        let _ = std::fs::remove_dir_all(&record);
        let (port, got) = capture(vec![answer(200, &first), answer(200, &second)]);
        let url = format!("http://127.0.0.1:{port}");
        let mut args = vec![
            "query",
            "--url",
            &url,
            "--collection",
            "research",
            "--record",
            text(&record),
            "--query",
            "finding",
        ];
        args.extend(more);
        assert_eq!(run(library, &args), code(0));
        assert!(request(&got).contains(&format!("\"limit\":{limit},")));
        let kept: Vec<_> = std::fs::read_dir(&record)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(kept.len(), 1);
        let (_, pulled) = read_record(&kept[0]).unwrap();
        assert_eq!((pulled.k, pulled.hits[0].source.as_str()), (limit, SOURCE));
    }
    let bad_k = [
        "query",
        "--record",
        "r",
        "--query",
        "q",
        "--collection",
        "c",
        "--k",
        "x",
    ];
    assert_eq!(run(library, &bad_k), code(2));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn send_writes_the_queue_for_the_orchestrator_only() {
    let dir = scratch("cmd-send");
    Queue::open(&dir)
        .unwrap()
        .enqueue(Role::Orchestrator, entry())
        .unwrap();
    let done = "{\"result\":{\"status\":\"completed\"},\"status\":\"ok\"}";
    let none = "{\"result\":{\"points\":[],\"next_page_offset\":null},\"status\":\"ok\"}";
    let (port, got) = capture(vec![
        answer(200, "{\"result\":{},\"status\":\"ok\"}"),
        answer(200, "{\"result\":[],\"status\":\"ok\"}"),
        answer(200, none),
        answer(200, done),
    ]);
    let url = format!("http://127.0.0.1:{port}");
    let send = |role| {
        run(
            library,
            &[
                "send",
                "--queue",
                text(&dir),
                "--role",
                role,
                "--url",
                &url,
                "--collection",
                "research",
            ],
        )
    };
    assert_eq!(send("agent"), code(1));
    assert_eq!(send("orchestrator"), code(0));
    for _ in 0..3 {
        request(&got);
    }
    assert!(request(&got).starts_with("PUT "));
    let q = Queue::read(&dir).unwrap();
    assert!(matches!(
        q.records().last().unwrap().kind,
        Kind::Sent { .. }
    ));
    assert!(q.pending().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_writes_where_its_flags_say_in_batches_of_their_size() {
    let dir = scratch("cmd-export");
    let runs = recorded_runs(&dir.join("runs"));
    let db = dir.join("t.sqlite");
    let folders: Vec<&Path> = runs.iter().map(std::path::PathBuf::as_path).collect();
    om_telemetry::index_all(&folders, &db).unwrap();
    let (cursor, out) = (dir.join("cursor"), dir.join("out"));
    let base = ["--db", text(&db), "--cursor", text(&cursor)];
    let with = |more: &[&str]| run(export_command, &[&base[..], more].concat());
    for (batch, bodies) in [
        ("0", None),
        ("1", Some(3)),
        ("1024", Some(1)),
        ("1025", None),
    ] {
        let _ = std::fs::remove_file(&out);
        let said = with(&["--dry-run", text(&out), "--batch", batch]);
        assert_eq!(said, code(if bodies.is_some() { 0 } else { 2 }), "{batch}");
        let lines = std::fs::read_to_string(&out).map(|t| t.lines().count());
        assert_eq!(lines.ok(), bodies, "{batch}");
    }
    assert_eq!(with(&[]), code(2));
    assert_eq!(with(&["--url", "u", "--dry-run", "d"]), code(2));
    assert_eq!(with(&["--nothing", "1"]), code(2));
    assert_eq!(run(export_command, &["--db", text(&db)]), code(2));
    assert_eq!(with(&["--dry-run", text(&dir)]), code(1));
    assert!(!cursor.exists());

    std::env::set_var("OM_HOSTED_TEST_CMD_EXPORT", "cmd-key");
    let (port, got) = capture(vec![answer(200, "{}")]);
    let url = format!("http://127.0.0.1:{port}");
    let env = "OM_HOSTED_TEST_CMD_EXPORT";
    assert_eq!(with(&["--url", &url, "--key-env", env]), code(0));
    let sent = request(&got);
    assert!(sent.contains("\r\nauthorization: cmd-key\r\n"), "{sent}");
    assert_eq!(read_cursor(&cursor).unwrap().len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}
