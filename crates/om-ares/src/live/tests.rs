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
