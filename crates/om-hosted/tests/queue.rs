//! The write queue as a command sees it: one chain, one writer, the owner's
//! alone.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).
//! The older cases are moved whole from the unit tests of `src/queue.rs`.

use om_hosted::entry::ResearchEntry;
use om_hosted::library::Library;
use om_hosted::queue::{Queue, Role, QUEUE_FILE};
use om_ir::digest::Digest32;
use std::path::{Path, PathBuf};

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("om-hosted-queued-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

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

#[test]
fn the_queue_is_a_chain_that_survives_reopening() {
    let d = dir("chain");
    let mut q = Queue::open(&d).unwrap();
    q.enqueue(Role::Orchestrator, entry("first finding"))
        .unwrap();
    q.enqueue(Role::Orchestrator, entry("second finding"))
        .unwrap();
    let head = q.head();
    // Reading needs no writer's lock and writes nothing.
    let q2 = Queue::read(&d).unwrap();
    assert_eq!(q2.head(), head);
    assert_eq!(q2.pending().len(), 2);
    assert_eq!(q2.records()[1].prev, q2.records()[0].digest);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn an_agent_cannot_queue_and_nothing_is_queued_twice() {
    let d = dir("role");
    let mut q = Queue::open(&d).unwrap();
    let why = q
        .enqueue(Role::Agent, entry("x finding"))
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("only the orchestrator") && why.contains("role=agent"),
        "{why}"
    );
    assert!(q.records().is_empty());
    q.enqueue(Role::Orchestrator, entry("x finding")).unwrap();
    let again = ResearchEntry::new(
        "https://a.example/paper",
        "2026-12-21",
        Digest32([8; 32]),
        "x finding",
        &[],
    )
    .unwrap();
    let why = q
        .enqueue(Role::Orchestrator, again)
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("already queued") && why.contains("record=0"),
        "{why}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_broken_chain_or_another_version_is_refused() {
    let d = dir("broken");
    let mut q = Queue::open(&d).unwrap();
    q.enqueue(Role::Orchestrator, entry("one finding")).unwrap();
    q.enqueue(Role::Orchestrator, entry("two finding")).unwrap();
    drop(q);
    let path = d.join(QUEUE_FILE);
    let good = std::fs::read(&path).unwrap();
    // Flip a byte of the first record's text: its digest changes, so the
    // second record's prev no longer matches.
    let mut bad = good.clone();
    let i = bad.windows(11).position(|w| w == b"one finding").unwrap();
    bad[i] = b'O';
    std::fs::write(&path, &bad).unwrap();
    let why = Queue::open(&d).unwrap_err().to_string();
    assert!(
        why.contains("chain is broken") && why.contains("record=1"),
        "{why}"
    );
    let mut old = good;
    old[8] = 0; // version of record 0 (after the 4-byte length and magic)
    std::fs::write(&path, &old).unwrap();
    let why = Queue::open(&d).unwrap_err().to_string();
    assert!(
        why.contains("found_version=0") && why.contains("supported_version=1"),
        "{why}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_failed_send_leaves_the_entry_pending() {
    let d = dir("failed");
    let mut q = Queue::open(&d).unwrap();
    q.enqueue(Role::Orchestrator, entry("z finding")).unwrap();
    // A loopback port nothing listens on: the send fails at connect.
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    drop(l);
    let c = om_hosted::http::Client::new(
        om_hosted::endpoint::Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap(),
        None,
        std::time::Duration::from_millis(500),
        None,
    )
    .unwrap();
    let lib = Library::new(c, "research").unwrap();
    assert!(
        q.send(&lib).is_err(),
        "the collection check cannot reach the server"
    );
    assert_eq!(q.pending().len(), 1);
    let _ = std::fs::remove_dir_all(&d);
}

/// HOS-4: one writer at a time, held until the queue is dropped.
#[test]
fn one_writer_at_a_time() {
    let d = dir("lock");
    let q = Queue::open(&d).unwrap();
    let why = Queue::open(&d).unwrap_err().to_string();
    assert!(why.contains("another process"), "{why}");
    drop(q);
    Queue::open(&d).unwrap();
    let _ = std::fs::remove_dir_all(&d);
}

/// HOS-4: the folder, its files and what was cut are the owner's alone.
#[test]
fn the_queue_is_the_owner_s_alone() {
    use std::os::unix::fs::PermissionsExt;
    let d = dir("modes");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut q = Queue::open(&d).unwrap();
    q.enqueue(Role::Orchestrator, entry("one finding")).unwrap();
    let mode = |p: PathBuf| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        [
            mode(d.clone()),
            mode(d.join("sent")),
            mode(d.join(QUEUE_FILE))
        ],
        [0o700, 0o700, 0o600]
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// The files of `dir` whose names say they were cut off a file in it.
fn cut(dir: &Path) -> Vec<Vec<u8>> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().contains(".torn-"))
        .collect();
    found.sort();
    found.iter().map(|p| std::fs::read(p).unwrap()).collect()
}

/// HOS-4: an unfinished write at the end is cut and kept; damage is
/// refused and nothing is changed.
#[test]
fn an_unfinished_write_is_cut_and_damage_is_refused() {
    let d = dir("torn");
    let path = d.join(QUEUE_FILE);
    let mut q = Queue::open(&d).unwrap();
    q.enqueue(Role::Orchestrator, entry("one finding")).unwrap();
    let first = std::fs::read(&path).unwrap().len();
    q.enqueue(Role::Orchestrator, entry("two finding")).unwrap();
    drop(q);
    let good = std::fs::read(&path).unwrap();
    let zeros = [&good[..first], &[0; 40]].concat();
    for torn in [&good[..first + 2], &good[..good.len() - 3], &zeros] {
        std::fs::write(&path, torn).unwrap();
        let mut q = Queue::open(&d).unwrap();
        assert_eq!(q.records().len(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), good[..first]);
        assert!(cut(&d).contains(&torn[first..].to_vec()));
        q.enqueue(Role::Orchestrator, entry("two finding")).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), good);
    }
    // The file has its new size and the end of it was not on the disk: cut,
    // or read as it stands where no zero tells it from a whole record.
    for from in first + 4..good.len() {
        let mut torn = good.clone();
        torn[from..].fill(0);
        std::fs::write(&path, &torn).unwrap();
        let q = Queue::open(&d).unwrap();
        assert_eq!(q.records().len(), 1, "from={from}");
        assert_eq!(std::fs::read(&path).unwrap(), good[..first]);
    }
    let why = ResearchEntry::new(
        "https://a.example/p",
        "2026-12-20",
        Digest32([4; 32]),
        "a\0b",
        &[],
    )
    .unwrap_err();
    assert!(why.to_string().contains("zero byte"), "{why}");
    // Another version is refused, whatever it ends in.
    let mut newer = good.clone();
    newer[first + 8] = 9;
    *newer.last_mut().unwrap() = 0;
    std::fs::write(&path, &newer).unwrap();
    assert!(Queue::open(&d).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), newer);
    // A length that runs past the end over whole records, and one that
    // runs past the end of its own whole record.
    for at in [0, first] {
        let mut bad = good.clone();
        bad[at + 1] ^= 0x40;
        std::fs::write(&path, &bad).unwrap();
        assert!(Queue::open(&d).is_err(), "at={at}");
        assert_eq!(std::fs::read(&path).unwrap(), bad, "at={at}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_role_is_one_of_two_words_and_only_a_missing_file_is_an_empty_queue() {
    use om_hosted::queue::{Queue, Role};
    assert_eq!(Role::parse("orchestrator").unwrap(), Role::Orchestrator);
    assert_eq!(Role::parse("agent").unwrap(), Role::Agent);
    assert!(Role::parse("owner").is_err());
    let dir = std::env::temp_dir().join(format!("om-hosted-it-empty-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(Queue::read(&dir).unwrap().records().is_empty());
    // Opened again, a whole queue has nothing cut off it.
    drop(Queue::open(&dir).unwrap());
    drop(Queue::open(&dir).unwrap());
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        2,
        "file and sent/"
    );
    std::fs::remove_file(dir.join("queue.bin")).unwrap();
    std::fs::create_dir(dir.join("queue.bin")).unwrap();
    let why = Queue::read(&dir).unwrap_err().to_string();
    assert!(why.contains("cannot read the queue"), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}
