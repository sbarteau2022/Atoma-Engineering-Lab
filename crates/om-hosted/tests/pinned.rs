//! The bytes this crate stores and sends, pinned: the queue file and its
//! records, a pull record, an entry's digests, the request bodies, the OTLP
//! bodies and the cursor's lines. Each digest was taken from the code before
//! the audit's fixes (2026-12-28), and `scripts/verify/crate_bits.sh` holds
//! them on ARM64 and on a big-endian machine.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).

mod common;

use common::{answer, capture, point_json, query_bodies, recorded_runs, scratch};
use om_harness::sha256;
use om_hosted::endpoint::Endpoint;
use om_hosted::entry::ResearchEntry;
use om_hosted::export::{export, Target};
use om_hosted::http::Client;
use om_hosted::library::Library;
use om_hosted::queue::{Queue, Role, QUEUE_FILE};
use om_ir::digest::Digest32;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn entry(text: &str) -> ResearchEntry {
    ResearchEntry::new(
        "https://a.example/paper",
        "2026-12-20",
        Digest32([4; 32]),
        text,
        &[],
    )
    .unwrap()
}

fn hex(bytes: &[u8]) -> String {
    sha256(bytes).to_string()
}

#[test]
fn an_entry_s_bytes_and_names() {
    let e = entry("first \"finding\"\n\u{e9}");
    assert_eq!(
        [
            hex(&e.encode()),
            e.identity().to_string(),
            e.content_digest().to_string(),
            e.point().text(),
        ],
        [
            "69416ecc415219fd43d98fd4600db185a8d2ee3b828ffd39160256ff994cc1be",
            "ad7d8357668ed974ae3ea1f8ff95eba40f295f26a18cce87e92bf34b89c6ed76",
            "69416ecc415219fd43d98fd4600db185a8d2ee3b828ffd39160256ff994cc1be",
            "ad7d8357-668e-8974-ae3e-a1f8ff95eba4"
        ]
    );
}

/// One queue with a record of each kind, the bodies of the requests that
/// made it, and the pull of a query.
#[test]
fn the_queue_file_the_request_bodies_and_a_pull_record() {
    let dir = scratch("pinned-queue");
    let (a, b, c) = (entry("one finding"), entry("two finding"), entry("three"));
    let older = entry("an older finding");
    let ok = "{\"result\":true,\"status\":\"ok\"}";
    let none = "{\"result\":[],\"status\":\"ok\"}";
    let page = |points: &[String]| {
        format!(
            "{{\"result\":{{\"points\":[{}],\"next_page_offset\":null}},\"status\":\"ok\"}}",
            points.join(",")
        )
    };
    let held = format!("{{\"result\":[{}],\"status\":\"ok\"}}", point_json(&b, &[]));
    let (query, superseding) = query_bodies(&[point_json(&a, &[older.point()])]);
    let answers = [
        (404, ""),
        (200, ok),
        (200, none),
        (200, &page(&[point_json(&older, &[])])),
        (200, ok),
        (200, &held),
        (200, none),
        (200, &page(&[])),
        (503, "{}"),
        (200, &query),
        (200, &superseding),
    ];
    let (port, got) = capture(answers.iter().map(|(s, b)| answer(*s, b)).collect());
    let url = format!("http://127.0.0.1:{port}");
    let client = Client::new(
        Endpoint::parse(&url, "--url").unwrap(),
        None,
        Duration::from_secs(5),
        None,
    )
    .unwrap();
    let lib = Library::new(client, "research").unwrap();

    let mut q = Queue::open(&dir).unwrap();
    for e in [&a, &b, &c] {
        q.enqueue(Role::Orchestrator, e.clone()).unwrap();
    }
    let report = q.send(&lib).unwrap();
    assert_eq!(
        (report.sent.len(), report.present.len(), report.failed.len()),
        (1, 1, 1)
    );
    let found = lib.query("finding", 4).unwrap();
    let mut bodies = Vec::new();
    for _ in 0..answers.len() {
        let request = got.recv_timeout(Duration::from_secs(5)).unwrap();
        let end = request.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        bodies.extend_from_slice(&request[end + 4..]);
        bodies.push(b'\n');
    }
    // The pull names the library, which names the port: a fixed one for the
    // record's bytes.
    let pull = om_hosted::pull::encode(&om_hosted::library::LibraryAnswer {
        library: Digest32([1; 32]),
        ..found
    });
    let fixed = Client::new(
        Endpoint::parse("http://127.0.0.1:6333/base", "--url").unwrap(),
        None,
        Duration::from_secs(5),
        None,
    )
    .unwrap();
    assert_eq!(
        [
            hex(&std::fs::read(dir.join(QUEUE_FILE)).unwrap()),
            q.head().to_string(),
            hex(&bodies),
            hex(&pull),
            Library::new(fixed, "research")
                .unwrap()
                .identity()
                .to_string(),
        ],
        [
            "d3d9087d8bf87d166a8c828f1f22fa4228d4c6fa5e84bd3cf1f00e32dff7a292",
            "7e5bf41d658fda48d0b4d48a09dd639aede9ac2fefd85cef52c3094495f8e003",
            "cd6e6ef6f712a5f203ebd36c11a4f1d2dc9f4a37bb2a7b544827facd4539bbad",
            "4b5af3209997bd119361ea1f02faa143ddb31b016208336a30a09b8e4fddc8d1",
            "087022928a393a361872a579577556ee1e440f4802590d77999bcbe005365ee2"
        ]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_otlp_bodies_and_the_cursor_s_lines() {
    let dir = scratch("pinned-export");
    let runs = recorded_runs(&dir.join("runs"));
    let db = dir.join("telemetry.sqlite");
    let folders: Vec<&Path> = runs.iter().map(PathBuf::as_path).collect();
    om_telemetry::index_all(&folders, &db).unwrap();
    let mut bodies = Vec::new();
    let mut keep = |b: &[u8]| {
        bodies.extend_from_slice(b);
        bodies.push(b'\n');
        Ok(())
    };
    let port = capture(vec![answer(200, ""), answer(200, "{}")]);
    let client = Client::new(
        Endpoint::parse(&format!("http://127.0.0.1:{}", port.0), "--url").unwrap(),
        None,
        Duration::from_secs(5),
        None,
    )
    .unwrap();
    let anchor = 1_766_000_000_000_000_000;
    export(&db, Target::DryRun(&mut keep), &dir.join("dry"), anchor, 2).unwrap();
    let cursor = dir.join("cursor");
    export(&db, Target::Endpoint(&client), &cursor, anchor, 2).unwrap();
    assert_eq!(
        [hex(&bodies), hex(&std::fs::read(&cursor).unwrap())],
        [
            "b6bb63dcc57cb236f1680f96e65ae141b65b94ddfb65e8eaf59f284371887486",
            "cff5802fa333787ee69613a64058b15826977e29f21674281f0830a3977912ce"
        ]
    );
    let _ = std::fs::remove_dir_all(&dir);
}
