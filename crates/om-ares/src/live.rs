//! The events of a run that has not closed (packet EDGE-5, ONE_MIND.md
//! §3.4.2.1).
//!
//! A coordinated run's coordinator writes its chain entry by entry, and what
//! stands of it fixes the first events of the run's whole list
//! ([`crate::record::so_far`]). The run's own thread reads it again when it
//! has grown (`Follower`), holds the events already given against it, and
//! appends the new ones to the run's `edge/events.log`; only what stands
//! there, synced, is given to whoever follows (`Feed`). So the events of a
//! run that was followed are the ones its closed record fixes, with the same
//! numbers, and a client that lost its stream asks again from the last it
//! read.
//!
//! What no `end` event follows has not been held against a closed record: the
//! chains were read from their first entry, and that nothing was cut at
//! their end is not known yet. Both coordinated runs (`coord/coord.log`) and
//! plain `om-loop` runs (`loop.journal` via LOOP-WAL, renamed to `loop.log`
//! at close) are followed entry by entry as their chain grows.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25). No
//! source file is carried.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use crate::events::EventsLog;
use crate::record::{live_so_far, stands, EVENTS_LOG, LOOP_JOURNAL};
use crate::view::RunEvent;

/// A reading takes the whole of the chains, so the next one waits this many
/// times as long as the last one took, and at most 60 s: while that cap is not
/// reached, following a run takes at most one part in eleven of its thread's
/// time.
const REST: u32 = 10;

#[derive(Debug, Default)]
struct Shown {
    events: Vec<RunEvent>,
    /// No more will come.
    over: bool,
    /// Who waits for the next one, by the number of its stream.
    waiting: BTreeMap<u64, Waker>,
    streams: u64,
}

/// What is shown of one run under way: every event that stands in its events
/// log, and whether more may come.
#[derive(Debug, Default)]
pub(crate) struct Feed(Mutex<Shown>);

impl Feed {
    fn held(&self) -> MutexGuard<'_, Shown> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn add(&self, events: impl IntoIterator<Item = RunEvent>, over: bool) {
        let mut held = self.held();
        held.events.extend(events);
        held.over |= over;
        for (_, waker) in std::mem::take(&mut held.waiting) {
            waker.wake();
        }
    }

    /// Ends every stream once it has given what is held, and every later one.
    pub(crate) fn end(&self) {
        self.add([], true);
    }

    /// The rest of a run that closed, `whole` being all of its events, then
    /// the end.
    pub(crate) fn close(&self, whole: Vec<RunEvent>) {
        let given = self.held().events.len();
        self.add(whole.into_iter().skip(given), true);
    }

    pub(crate) fn events(&self) -> Vec<RunEvent> {
        self.held().events.clone()
    }

    /// The seq of the last event, 0 when there is none.
    pub(crate) fn head(&self) -> u64 {
        self.held().events.last().map_or(0, |e| e.seq)
    }

    /// The events from place `next` on, as they come.
    pub(crate) fn follow(self: &Arc<Self>, next: usize) -> Following {
        let mut held = self.held();
        held.streams += 1;
        Following {
            feed: self.clone(),
            next,
            stream: held.streams,
        }
    }
}

/// One stream of a run's `Feed`.
pub struct Following {
    feed: Arc<Feed>,
    next: usize,
    stream: u64,
}

impl Following {
    pub(crate) fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<RunEvent>> {
        let mut held = self.feed.held();
        if let Some(e) = held.events.get(self.next) {
            self.next += 1;
            return Poll::Ready(Some(e.clone()));
        }
        if held.over {
            return Poll::Ready(None);
        }
        held.waiting.insert(self.stream, cx.waker().clone());
        Poll::Pending
    }
}

impl Drop for Following {
    fn drop(&mut self) {
        self.feed.held().waiting.remove(&self.stream);
    }
}

/// The one that reads a run while it goes on, on the run's own thread.
/// Dropped before the closed record is read, which then finishes the log.
pub(crate) struct Follower<'a> {
    run: PathBuf,
    feed: &'a Feed,
    log: Option<EventsLog>,
    /// How long the coordinator's chain was when it was last read well.
    read: u64,
    next: Instant,
    /// The last reading failed, and that was said.
    said: bool,
}

impl<'a> Follower<'a> {
    pub(crate) fn new(run: PathBuf, feed: &'a Feed) -> Follower<'a> {
        Follower {
            run,
            feed,
            log: None,
            read: 0,
            next: Instant::now(),
            said: false,
        }
    }

    fn chain_len(&self) -> u64 {
        for name in ["coord/coord.log", LOOP_JOURNAL, "loop.log"] {
            if let Ok(m) = std::fs::symlink_metadata(self.run.join(name)) {
                return m.len();
            }
        }
        0
    }

    /// Reads what is new, when something is and the last reading is long
    /// enough ago. A reading that fails ends nothing: it is said, once until one
    /// succeeds, and tried again, and the closed record decides.
    pub(crate) fn look(&mut self) {
        let since = Instant::now();
        if since < self.next {
            return;
        }
        // The length first: what is written while it is read makes it longer.
        let long = self.chain_len();
        if long == self.read {
            return;
        }
        match self.take() {
            Ok(()) => (self.read, self.said) = (long, false),
            Err(why) if !self.said => {
                self.said = true;
                eprintln!(
                    "om-ares: run {}: it cannot be followed now: {why}",
                    self.run.display()
                );
            }
            Err(_) => {}
        }
        self.next = Instant::now() + (since.elapsed() * REST).min(Duration::from_secs(60));
    }

    fn take(&mut self) -> Result<(), String> {
        let Some(all) = live_so_far(&self.run)? else {
            return Ok(());
        };
        let given = stands(&self.feed.events(), &all)?;
        if given == all.len() {
            return Ok(());
        }
        let log = match &mut self.log {
            Some(log) => log,
            none => {
                let path = self.run.join(EVENTS_LOG);
                om_private::keep(path.parent().expect("the log stands in a folder"))?;
                none.insert(EventsLog::create(&path).map_err(|e| e.to_string())?)
            }
        };
        for e in all.into_iter().skip(given) {
            let e = log
                .append(e.source, e.receipt, e.body)
                .map_err(|e| e.to_string())?;
            self.feed.add([e], false);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
