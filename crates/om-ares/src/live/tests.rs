//! The feed by itself. A run followed while it goes on, and what stands of it
//! at every length of its chain, is tested where one is made:
//! `om-harness-model/tests/suite/app_edge.rs`.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25).

use super::*;
use crate::view::{Digest, EventBody, EventSource};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::Wake;

fn event(seq: u64) -> RunEvent {
    RunEvent {
        seq,
        source: EventSource::Coord,
        receipt: Digest([seq as u8; 32]),
        body: EventBody::CoordEntry {
            entry: "read".into(),
        },
    }
}

#[derive(Default)]
struct Told(AtomicUsize);

impl Wake for Told {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

/// The seqs a stream gives now, and whether it then ended.
fn drain(s: &mut Following, told: &Arc<Told>) -> (Vec<u64>, bool) {
    let waker = Waker::from(told.clone());
    let mut cx = Context::from_waker(&waker);
    let mut out = Vec::new();
    loop {
        match s.poll_next(&mut cx) {
            Poll::Ready(Some(e)) => out.push(e.seq),
            Poll::Ready(None) => return (out, true),
            Poll::Pending => return (out, false),
        }
    }
}

#[test]
fn each_stream_gets_every_event_once_and_ends_after_the_last() {
    let feed = Arc::new(Feed::default());
    let told = Arc::new(Told::default());
    let count = || told.0.load(Ordering::Relaxed);
    assert!(feed.events().is_empty() && feed.head() == 0);
    feed.add([event(0), event(1)], false);
    assert_eq!(feed.head(), 1);
    let (mut all, mut late) = (feed.follow(0), feed.follow(2));
    assert_eq!(drain(&mut all, &told), (vec![0, 1], false));
    assert_eq!(drain(&mut late, &told), (vec![], false));
    // Asked again, one stream waits once; and both are told.
    assert_eq!(drain(&mut late, &told), (vec![], false));
    feed.add([event(2)], false);
    assert_eq!(count(), 2);
    assert_eq!(drain(&mut all, &told), (vec![2], false));
    // One that is gone is not told, and nothing of it stays.
    drop(late);
    drain(&mut all, &told);
    let gone = {
        let mut gone = feed.follow(3);
        drain(&mut gone, &told);
        gone
    };
    assert_eq!(feed.held().waiting.len(), 2);
    drop(gone);
    assert_eq!(feed.held().waiting.len(), 1);
    // The whole list of the closed run: only what was not given is.
    feed.close((0..5).map(event).collect());
    assert_eq!(count(), 3);
    assert_eq!(drain(&mut all, &told), (vec![3, 4], true));
    assert_eq!(drain(&mut feed.follow(4), &told), (vec![4], true));
}

/// A run that left no record, or an edge that stops.
#[test]
fn a_feed_that_is_ended_gives_what_it_holds_and_no_more() {
    let feed = Arc::new(Feed::default());
    let told = Arc::new(Told::default());
    feed.add([event(0)], false);
    let mut s = feed.follow(0);
    assert_eq!(drain(&mut s, &told), (vec![0], false));
    feed.end();
    assert_eq!(told.0.load(Ordering::Relaxed), 1);
    assert_eq!(drain(&mut s, &told), (vec![], true));
    assert_eq!(drain(&mut feed.follow(0), &told), (vec![0], true));
    // Its run closes later: the list is whole for the next one that asks.
    feed.close(vec![event(0), event(1)]);
    assert_eq!(drain(&mut feed.follow(0), &told), (vec![0, 1], true));
}

#[test]
fn a_reading_that_fails_is_said_again_once_one_has_succeeded() {
    let run = std::env::temp_dir().join(format!("om-ares-said-{}", std::process::id()));
    std::fs::create_dir_all(run.join("coord")).unwrap();
    let chain = run.join("coord/coord.log");
    let feed = Feed::default();
    let mut f = Follower::new(run.clone(), &feed);
    let look = |f: &mut Follower<'_>, bytes: Option<&[u8]>| {
        match bytes {
            Some(bytes) => std::fs::write(&chain, bytes).unwrap(),
            None => std::fs::remove_file(&chain).unwrap(),
        }
        f.next = Instant::now();
        f.look();
        f.said
    };
    assert!(look(&mut f, Some(&[7; 100])));
    assert!(look(&mut f, Some(&[8; 200])));
    // A run whose chain is not there yet reads well, as nothing.
    f.read = 1;
    assert!(!look(&mut f, None));
    assert!(look(&mut f, Some(&[7; 100])));
    std::fs::remove_dir_all(&run).unwrap();
}

/// The next reading waits ten times as long as the last one took, and
/// nothing is read before then.
#[test]
fn a_reading_is_not_made_again_before_its_time() {
    let run = std::env::temp_dir().join(format!("om-ares-paced-{}", std::process::id()));
    std::fs::create_dir_all(run.join("coord")).unwrap();
    // Large, so that reading it takes a time that shows.
    std::fs::write(run.join("coord/coord.log"), vec![7; 32 << 20]).unwrap();
    let feed = Feed::default();
    let mut f = Follower::new(run.clone(), &feed);
    let before = Instant::now();
    f.look();
    let after = Instant::now();
    assert!(f.said);
    assert!(f.next.saturating_duration_since(after) > (after - before) * 2);
    (f.said, f.next) = (false, after + Duration::from_secs(3600));
    f.look();
    assert!(!f.said, "it was read before its time");
    std::fs::remove_dir_all(&run).unwrap();
}

#[test]
fn an_uncoordinated_loop_run_is_followed_entry_by_entry_to_closed_parity() {
    use crate::record::{check, fill, loop_agent_status, loop_so_far, LOOP_JOURNAL};
    use om_harness::agent::{header_bytes, LoopLog};
    use om_ir::digest::unhex;
    use std::io::Write;
    use std::path::Path;

    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/harness/three-step");
    let head_hex = std::fs::read_to_string(src.join("loop.head")).unwrap();
    let head = om_ir::digest::Digest32(unhex(head_hex.trim()).unwrap());
    let whole_log = LoopLog::read_verified(&src.join("loop.log"), head).unwrap();
    assert!(whole_log.len() >= 4);

    let run = std::env::temp_dir().join(format!(
        "om-ares-live-loop-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&run);
    std::fs::create_dir_all(&run).unwrap();

    let feed = Arc::new(Feed::default());
    let told = Arc::new(Told::default());
    let mut stream = feed.follow(0);
    let mut f = Follower::new(run.clone(), &feed);

    // Before journal exists: nothing emitted, no error.
    f.look();
    assert!(!f.said);
    assert_eq!(drain(&mut stream, &told), (vec![], false));

    // Header only: still no whole entry, no error.
    let journal = run.join(LOOP_JOURNAL);
    std::fs::write(&journal, header_bytes()).unwrap();
    f.next = Instant::now();
    f.look();
    assert!(!f.said);
    assert_eq!(drain(&mut stream, &told), (vec![], false));

    let mut received: Vec<RunEvent> = Vec::new();
    let waker = Waker::from(told.clone());
    let mut cx = Context::from_waker(&waker);

    // Grow loop.journal one entry at a time, testing a mid-write torn frame before each complete frame.
    for (idx, receipt) in whole_log.entries().iter().enumerate() {
        let frame = receipt.frame();
        let half = frame.len() / 2;

        // Write partial frame (simulating mid-append): must not fail and must not emit.
        {
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&journal)
                .unwrap();
            file.write_all(&frame[..half]).unwrap();
        }
        f.next = Instant::now();
        f.look();
        assert!(!f.said, "torn tail at entry {idx} should not fail");
        assert!(matches!(stream.poll_next(&mut cx), Poll::Pending));

        // Finish writing the rest of the frame.
        {
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&journal)
                .unwrap();
            file.write_all(&frame[half..]).unwrap();
        }
        f.next = Instant::now();
        f.look();
        assert!(!f.said, "complete frame at entry {idx} should succeed");

        // Exactly one new event is delivered in sequential order.
        let got = match stream.poll_next(&mut cx) {
            Poll::Ready(Some(e)) => e,
            other => panic!("expected event {idx}, got {other:?}"),
        };
        assert_eq!(got.seq, idx as u64);
        assert_eq!(got.source, EventSource::Loop);
        assert_eq!(got.receipt, Digest(receipt.digest().0));
        received.push(got);
        assert!(matches!(stream.poll_next(&mut cx), Poll::Pending));

        // Live agent status matches the prefix so far.
        let (_, so_far_log) = loop_so_far(&run).unwrap().unwrap();
        let status = loop_agent_status(&so_far_log);
        assert_eq!(status.name, "loop");
        assert_eq!(status.entries, (idx + 1) as u64);
        assert_eq!(status.chain_head, Digest(receipt.digest().0));
    }

    // Close the run: rename loop.journal -> loop.log, write loop.head, drop follower, fill & close.
    drop(f);
    std::fs::rename(&journal, run.join("loop.log")).unwrap();
    std::fs::write(run.join("loop.head"), &head_hex).unwrap();

    let filled = fill(&run).unwrap();
    assert_eq!(filled.held, whole_log.len());
    assert_eq!(filled.added, 1, "only the End event remains at close");
    let checked = check(&run).unwrap();
    assert_eq!(checked.missing, 0);

    feed.close(checked.log.events.clone());

    // Stream delivers the final End event and closes cleanly.
    let end_event = match stream.poll_next(&mut cx) {
        Poll::Ready(Some(e)) => e,
        other => panic!("expected End event, got {other:?}"),
    };
    assert_eq!(end_event.seq, whole_log.len() as u64);
    assert_eq!(
        end_event.body,
        EventBody::End {
            head: Digest(head.0)
        }
    );
    received.push(end_event);
    assert!(matches!(stream.poll_next(&mut cx), Poll::Ready(None)));

    // Full parity between live-followed events and the closed record's verified events log.
    assert_eq!(received, checked.log.events);

    std::fs::remove_dir_all(&run).unwrap();
}

#[test]
fn a_damaged_loop_journal_is_refused_by_live_follower() {
    use crate::record::{loop_so_far, LOOP_JOURNAL};
    use std::path::Path;

    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/harness/three-step");
    let mut bytes = std::fs::read(src.join("loop.log")).unwrap();
    // Corrupt a byte inside the first frame's body (not a torn tail: valid frames follow).
    bytes[24] ^= 0xff;

    let run = std::env::temp_dir().join(format!(
        "om-ares-live-damaged-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&run);
    std::fs::create_dir_all(&run).unwrap();
    std::fs::write(run.join(LOOP_JOURNAL), &bytes).unwrap();

    let err = loop_so_far(&run).unwrap_err();
    assert!(err.contains("damaged"), "{err}");

    let feed = Feed::default();
    let mut f = Follower::new(run.clone(), &feed);
    f.look();
    assert!(f.said);
    assert!(feed.events().is_empty());

    std::fs::remove_dir_all(&run).unwrap();
}
