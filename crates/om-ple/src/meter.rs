//! What each agent of the brigade uses, held against what the principal
//! engineer allowed it.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
//! No source file is carried. The rule is the owner's of that day (ONE_MIND.md
//! section 8.4.78): the principal gives each package an allocation, the
//! harness meters every agent against it, one that is over it is stopped, and
//! one whose use jumps while its work stands still is brought to the
//! principal at once, who lets it go on, stops it or starts it again.
//!
//! An agent is told nothing of this but how long one program may take. The
//! limits were set from fourteen recorded runs of agents on one practice task
//! (the default is about twice what the largest that ended well had used),
//! so they are a first setting and not a finding.
//!
//! What is counted is the endpoint's own count of tokens, the replies, and
//! the seconds of programs and checks. A good step is a call that worked.

use crate::packet::{clip, Packet};
use om_json::Node;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// What one agent, in one round, may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    /// Replies of its model.
    pub replies: u64,
    /// Tokens its model writes.
    pub output_tokens: u64,
    /// Minutes in programs and checks, all together.
    pub program_minutes: u64,
    /// Seconds one program or check may take.
    pub program_seconds: u64,
}

impl Default for Allocation {
    fn default() -> Allocation {
        Allocation {
            replies: 120,
            output_tokens: 60_000,
            program_minutes: 10,
            program_seconds: 60,
        }
    }
}

/// Each part by its name, with its bounds.
pub const PARTS: [(&str, i64, i64, &str); 4] = [
    ("output_tokens", 1_000, 1_000_000, "Tokens its model may write; 60000 when left out."),
    ("program_minutes", 1, 240, "Minutes in programs and checks, all together; 10 when left out."),
    ("program_seconds", 5, 600, "Seconds one program or check may take, with all it starts; 60 when left out. Raise it only for a program known to need it."),
    ("replies", 1, 1_000, "Replies of its model; 120 when left out."),
];

impl Allocation {
    /// `base` with the parts that `given` names.
    pub fn read(given: Option<&Node>, base: Allocation) -> Result<Allocation, String> {
        let mut out = base;
        let Some(given) = given else { return Ok(out) };
        for (name, lo, hi, _) in PARTS {
            let Some(m) = given.get(name) else { continue };
            let n = m
                .value
                .as_i64()
                .filter(|n| (lo..=hi).contains(n))
                .ok_or_else(|| format!("the allocation's {name} must be {lo} to {hi}"))?
                as u64;
            match name {
                "output_tokens" => out.output_tokens = n,
                "program_minutes" => out.program_minutes = n,
                "program_seconds" => out.program_seconds = n,
                _ => out.replies = n,
            }
        }
        Ok(out)
    }

    pub fn words(&self) -> String {
        format!(
            "replies={}, output_tokens={}, program_minutes={}, program_seconds={}",
            self.replies, self.output_tokens, self.program_minutes, self.program_seconds
        )
    }
}

/// Failed programs and checks since the last good one, in time and in number.
/// Of the recorded agents those that ended well had at most 100 s.
const FAILED_TIME: Duration = Duration::from_secs(180);
const FAILED_IN_A_ROW: u32 = 8;
const CUT_IN_A_ROW: u32 = 2;
/// Tokens and replies since the last good step. Those that ended well had at
/// most 14,482 and 8.
const IDLE_TOKENS: u64 = 25_000;
const IDLE_REPLIES: u64 = 12;
/// No sign of an agent. The longest reply was 138 s.
const SILENT: Duration = Duration::from_secs(300);
/// The most of a program's words the principal is shown.
const SAID_BYTES: usize = 1_500;

/// How a program or a check ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    Passed,
    Failed,
    /// Its time ran out.
    Cut,
}

/// What was used since the last good step of its kind.
#[derive(Default)]
struct Since {
    tokens: u64,
    replies: u64,
    failed: Duration,
    fails: u32,
    cuts: u32,
}

struct Used {
    replies: u64,
    tokens: u64,
    programs: Duration,
    fails: u32,
    cuts: u32,
    since: Since,
    last_sign: Instant,
    /// When it last wrote a file its package hands in.
    wrote: Option<Instant>,
    /// How its last program ended, in words.
    said: String,
    /// Why it was stopped.
    stopped: Option<String>,
    /// Whether the principal has been told that.
    told: bool,
    closed: bool,
}

/// One agent's meter, shared by all that acts for it.
pub struct Meter {
    pub agent: String,
    /// The package's name, or that of the whole.
    pub scope: String,
    pub round: u32,
    pub root: String,
    pub allocation: Allocation,
    ends: Instant,
    stop: AtomicBool,
    used: Mutex<Used>,
}

/// The most time an agent was silent or behind, in the words of a clock.
fn clock(d: Duration) -> String {
    format!("{}:{:02} min", d.as_secs() / 60, d.as_secs() % 60)
}

impl Meter {
    pub fn new(packet: &Packet, ends: Instant) -> Meter {
        Meter {
            agent: packet.name(),
            scope: packet.scope.clone(),
            round: packet.round,
            root: packet.root.clone(),
            allocation: packet.allocation,
            ends,
            stop: AtomicBool::new(false),
            used: Mutex::new(Used {
                replies: 0,
                tokens: 0,
                programs: Duration::ZERO,
                fails: 0,
                cuts: 0,
                since: Since::default(),
                last_sign: Instant::now(),
                wrote: None,
                said: String::new(),
                stopped: None,
                told: false,
                closed: false,
            }),
        }
    }

    fn used(&self) -> MutexGuard<'_, Used> {
        self.used.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether it was stopped: nothing it asks for is done any more.
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Why it was stopped, if it was.
    pub fn why(&self) -> Option<String> {
        self.used().stopped.clone()
    }

    /// Stops the agent. The first reason stands.
    pub fn halt(&self, why: &str, told: bool) {
        let mut used = self.used();
        if used.stopped.is_some() {
            // An order for one that was stopped answers the news of it.
            used.told |= told;
            return;
        }
        if used.closed {
            return;
        }
        used.stopped = Some(why.to_string());
        used.told = told;
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Whether its model may be asked once more. An agent that has used up
    /// its replies or tokens is stopped here, when what its last reply asked
    /// for is done.
    pub fn may_ask(&self) -> bool {
        let over = {
            let mut used = self.used();
            used.last_sign = Instant::now();
            let a = &self.allocation;
            if used.replies >= a.replies {
                Some(format!("used its {} replies", a.replies))
            } else if used.tokens >= a.output_tokens {
                Some(format!("used its {} output tokens", a.output_tokens))
            } else {
                None
            }
        };
        if let Some(over) = over {
            self.halt(&over, false);
        }
        !self.stopped()
    }

    /// One reply of its model.
    pub fn reply(&self, tokens: u64) {
        let mut used = self.used();
        used.replies += 1;
        used.tokens += tokens;
        used.since.replies += 1;
        used.since.tokens += tokens;
        used.last_sign = Instant::now();
    }

    /// One call of a tool, and whether it worked.
    pub fn called(&self, good: bool) {
        let mut used = self.used();
        used.last_sign = Instant::now();
        if good {
            used.since.tokens = 0;
            used.since.replies = 0;
        }
    }

    pub fn wrote(&self) {
        self.used().wrote = Some(Instant::now());
    }

    /// The seconds its next program gets of the `asked`. None are left to one
    /// that has used up its time in programs; it is stopped.
    pub fn seconds(&self, asked: u64) -> Option<u64> {
        let all = Duration::from_secs(self.allocation.program_minutes * 60);
        let left = all.saturating_sub(self.used().programs).as_secs();
        if left == 0 {
            let all = self.allocation.program_minutes;
            self.halt(&format!("used its {all} minutes in programs"), false);
            return None;
        }
        Some(asked.min(self.allocation.program_seconds).min(left))
    }

    /// One program or check, its time and what it said.
    pub fn program(&self, took: Duration, how: How, said: &str) {
        let mut used = self.used();
        used.last_sign = Instant::now();
        used.programs += took;
        used.said = clip(said, SAID_BYTES);
        if how == How::Passed {
            used.since = Since::default();
            return;
        }
        used.fails += 1;
        used.since.fails += 1;
        used.since.failed += took;
        if how == How::Cut {
            used.cuts += 1;
            used.since.cuts += 1;
        } else {
            used.since.cuts = 0;
        }
    }

    /// Whether the agent still runs.
    pub fn running(&self) -> bool {
        !self.used().closed
    }

    /// What the principal must be told of it now, once: that it was stopped,
    /// or that its use jumps while its work stands still. After that the
    /// counts since the last good step start again.
    pub fn news(&self) -> Option<News> {
        let mut used = self.used();
        if let (Some(why), false) = (used.stopped.clone(), used.told) {
            used.told = true;
            return Some(News::Stopped(format!(
                "{} {why} and was stopped",
                self.agent
            )));
        }
        if used.closed || used.stopped.is_some() {
            return None;
        }
        let since = &used.since;
        let silent = used.last_sign.elapsed();
        let why = if since.cuts >= CUT_IN_A_ROW {
            format!("{} programs in a row ran out of time", since.cuts)
        } else if since.fails >= FAILED_IN_A_ROW {
            format!("{} programs in a row failed", since.fails)
        } else if since.failed >= FAILED_TIME {
            format!(
                "{} in programs that failed since the last good one",
                clock(since.failed)
            )
        } else if since.tokens >= IDLE_TOKENS {
            format!(
                "{} output tokens since its last call that worked",
                since.tokens
            )
        } else if since.replies >= IDLE_REPLIES {
            format!("{} replies since its last call that worked", since.replies)
        } else if silent >= SILENT.max(Duration::from_secs(self.allocation.program_seconds + 60)) {
            format!("no sign of it for {}", clock(silent))
        } else {
            return None;
        };
        used.since = Since::default();
        used.last_sign = Instant::now();
        Some(News::Alarm(format!(
            "{} may be going in circles: {why}",
            self.agent
        )))
    }

    /// Where it stands against its allocation, for the principal only.
    pub fn render(&self) -> String {
        let used = self.used();
        let a = &self.allocation;
        let wrote = used.wrote.map_or_else(
            || "has written no file of its package yet".to_string(),
            |at| {
                format!(
                    "last wrote a file of its package {} ago",
                    clock(at.elapsed())
                )
            },
        );
        let mut out = format!(
            "{}: {} of {} replies, {} of {} output tokens, {} of {} min in programs ({} failed, {} of them out of time), {wrote}, {} left. Its workspace is {}.",
            self.agent,
            used.replies,
            a.replies,
            used.tokens,
            a.output_tokens,
            clock(used.programs),
            a.program_minutes,
            used.fails,
            used.cuts,
            clock(self.ends.saturating_duration_since(Instant::now())),
            self.root,
        );
        if !used.said.is_empty() {
            let _ = write!(out, " Its last program: {}", used.said);
        }
        out
    }

    /// Ends the count, and gives it as a line of the record.
    pub fn close(&self) -> Vec<(&'static str, String)> {
        let mut used = self.used();
        used.closed = true;
        vec![
            ("agent", self.agent.clone()),
            ("allocation", self.allocation.words()),
            ("replies", used.replies.to_string()),
            ("output_tokens", used.tokens.to_string()),
            ("program_ms", used.programs.as_millis().to_string()),
            ("programs_failed", used.fails.to_string()),
            ("programs_out_of_time", used.cuts.to_string()),
            ("stopped", used.stopped.clone().unwrap_or_default()),
        ]
    }
}

/// What the principal is told of an agent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum News {
    Stopped(String),
    Alarm(String),
}

/// The meters of a task's agents, in the order they started.
#[derive(Default)]
pub struct Meters(Mutex<Vec<Arc<Meter>>>);

impl Meters {
    fn all(&self) -> MutexGuard<'_, Vec<Arc<Meter>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn open(&self, packet: &Packet, ends: Instant) -> Arc<Meter> {
        let meter = Arc::new(Meter::new(packet, ends));
        self.all().push(meter.clone());
        meter
    }

    /// The last meter of the agent of `packet`.
    pub fn of(&self, packet: &Packet) -> Option<Arc<Meter>> {
        let name = packet.name();
        self.all().iter().rev().find(|m| m.agent == name).cloned()
    }

    pub fn running(&self) -> Vec<Arc<Meter>> {
        self.all().iter().filter(|m| m.running()).cloned().collect()
    }

    /// Those with something the principal was not told, also one that has
    /// ended since.
    pub fn news(&self) -> Vec<(Arc<Meter>, News)> {
        let all = self.all().clone();
        all.into_iter()
            .filter_map(|m| m.news().map(|n| (m, n)))
            .collect()
    }

    /// Stops every running agent of `scope`.
    pub fn halt(&self, scope: &str, why: &str) {
        for meter in self.all().iter().filter(|m| m.scope == scope) {
            meter.halt(why, true);
        }
    }

    /// The agents of `scope` in `round` that were stopped.
    pub fn stopped(&self, scope: &str, round: u32) -> Vec<Arc<Meter>> {
        self.all()
            .iter()
            .filter(|m| m.scope == scope && m.round == round && m.stopped())
            .cloned()
            .collect()
    }

    /// The agent that was stopped last in `scope`.
    pub fn last_stopped(&self, scope: &str) -> Option<Arc<Meter>> {
        let all = self.all();
        all.iter()
            .rev()
            .find(|m| m.scope == scope && m.stopped())
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::Role;
    use std::time::Duration as D;

    fn meter(allocation: Allocation) -> Meter {
        let packet = Packet {
            scope: "frame".into(),
            role: Role::Engineer,
            round: 1,
            brief: String::new(),
            owns: Vec::new(),
            check: String::new(),
            root: Packet::root_of("frame"),
            apps: false,
            uid: None,
            sums: String::new(),
            allocation,
        };
        Meter::new(&packet, Instant::now() + D::from_secs(600))
    }

    fn alarm(m: &Meter) -> Option<String> {
        match m.news() {
            Some(News::Alarm(why)) => Some(why),
            Some(other) => panic!("{other:?}"),
            None => None,
        }
    }

    #[test]
    fn an_agent_does_what_its_last_reply_asked_for_and_is_then_stopped() {
        let m = meter(Allocation {
            replies: 2,
            ..Allocation::default()
        });
        for _ in 0..2 {
            assert!(m.may_ask());
            m.reply(10);
        }
        assert!(!m.stopped());
        assert!(!m.may_ask() && m.stopped());
        let told = "frame used its 2 replies and was stopped".to_string();
        assert_eq!(m.news(), Some(News::Stopped(told)));
        assert_eq!(m.news(), None);
        // The first reason stands.
        m.halt("something else", false);
        assert_eq!(m.why().as_deref(), Some("used its 2 replies"));

        let m = meter(Allocation {
            output_tokens: 1_000,
            ..Allocation::default()
        });
        m.reply(1_000);
        assert!(!m.may_ask());
    }

    #[test]
    fn a_program_gets_its_own_limit_and_no_more_than_all_have_left() {
        let m = meter(Allocation {
            program_minutes: 1,
            ..Allocation::default()
        });
        assert_eq!(m.seconds(500), Some(60));
        assert_eq!(m.seconds(7), Some(7));
        m.program(D::from_secs(50), How::Passed, "");
        assert_eq!(m.seconds(500), Some(10));
        m.program(D::from_secs(10), How::Passed, "");
        assert_eq!(m.seconds(500), None);
        assert!(m.stopped());
    }

    #[test]
    fn each_sign_of_going_in_circles_is_told_once_and_a_good_step_clears_it() {
        let m = meter(Allocation::default());
        m.program(D::from_secs(60), How::Cut, "x");
        m.program(D::from_secs(1), How::Failed, "x");
        m.program(D::from_secs(60), How::Cut, "x");
        assert_eq!(alarm(&m), None);
        m.program(D::from_secs(60), How::Cut, "x");
        assert!(alarm(&m)
            .unwrap()
            .contains("2 programs in a row ran out of time"));
        assert_eq!(alarm(&m), None);

        for _ in 0..7 {
            m.program(D::from_secs(1), How::Failed, "x");
        }
        assert_eq!(alarm(&m), None);
        m.program(D::from_secs(1), How::Failed, "x");
        assert!(alarm(&m).unwrap().contains("8 programs in a row failed"));

        m.program(D::from_secs(179), How::Failed, "x");
        m.program(D::from_secs(1), How::Passed, "x");
        m.program(D::from_secs(179), How::Failed, "x");
        assert_eq!(alarm(&m), None);
        m.program(D::from_secs(1), How::Failed, "x");
        assert!(alarm(&m)
            .unwrap()
            .contains("3:00 min in programs that failed"));

        m.reply(24_999);
        m.called(false);
        assert_eq!(alarm(&m), None);
        m.reply(1);
        assert!(alarm(&m).unwrap().contains("25000 output tokens"));
        m.reply(24_999);
        m.called(true);
        for _ in 0..11 {
            m.reply(10);
        }
        assert_eq!(alarm(&m), None);
        m.reply(10);
        assert!(alarm(&m).unwrap().contains("12 replies"));
    }

    #[test]
    fn a_part_that_is_not_named_is_left_as_it_was() {
        let node = om_json::parse(br#"{"replies": 7}"#).unwrap();
        let read = Allocation::read(Some(&node), Allocation::default()).unwrap();
        assert_eq!(
            read,
            Allocation {
                replies: 7,
                ..Allocation::default()
            }
        );
        let node = om_json::parse(br#"{"program_seconds": 601}"#).unwrap();
        let why = Allocation::read(Some(&node), Allocation::default()).unwrap_err();
        assert!(why.contains("5 to 600"), "{why}");
    }

    #[test]
    fn every_part_of_an_allocation_is_read_and_said() {
        let json =
            br#"{"replies": 7, "output_tokens": 2000, "program_minutes": 3, "program_seconds": 9}"#;
        let node = om_json::parse(json).unwrap();
        let read = Allocation::read(Some(&node), Allocation::default()).unwrap();
        assert_eq!(
            read.words(),
            "replies=7, output_tokens=2000, program_minutes=3, program_seconds=9"
        );
    }

    #[test]
    fn what_the_principal_is_shown_and_told_follows_the_agent() {
        let m = meter(Allocation::default());
        assert!(m.render().contains("has written no file"));
        m.wrote();
        assert!(m.render().contains("last wrote a file"));
        m.program(D::from_secs(1), How::Failed, "x");
        m.program(D::from_secs(1), How::Cut, "x");
        assert!(m.render().contains("(2 failed, 1 of them out of time)"));
        // An order for a stopped agent answers the news of it.
        m.halt("asked too much", false);
        m.halt("again", true);
        assert_eq!(m.news(), None);

        // One that has ended is no longer watched.
        let m = meter(Allocation::default());
        m.reply(30_000);
        assert!(m.running());
        m.close();
        assert!(!m.running());
        assert_eq!(m.news(), None);

        // No sign for longer than its longest program and a minute.
        let m = meter(Allocation {
            program_seconds: 250,
            ..Allocation::default()
        });
        for (quiet, told) in [(305, false), (311, true)] {
            let Some(then) = Instant::now().checked_sub(D::from_secs(quiet)) else {
                return;
            };
            m.used().last_sign = then;
            assert_eq!(alarm(&m).is_some(), told, "{quiet}");
        }
    }

    #[test]
    fn the_stopped_agents_of_a_package_are_those_of_that_package() {
        let meters = Meters::default();
        let open = |scope: &str, round| {
            let mut packet = Packet {
                scope: scope.into(),
                role: Role::Engineer,
                round,
                brief: String::new(),
                owns: Vec::new(),
                check: String::new(),
                root: Packet::root_of(scope),
                apps: false,
                uid: None,
                sums: String::new(),
                allocation: Allocation::default(),
            };
            packet.round = round;
            meters.open(&packet, Instant::now() + D::from_secs(600))
        };
        let (a, b, c) = (open("a", 1), open("a", 2), open("b", 1));
        let _running = open("a", 1);
        for m in [&a, &b, &c] {
            m.halt("x", true);
        }
        let of = |list: Vec<Arc<Meter>>| {
            list.iter()
                .map(|m| (m.scope.clone(), m.round))
                .collect::<Vec<_>>()
        };
        assert_eq!(of(meters.stopped("a", 1)), [("a".to_string(), 1)]);
        assert_eq!(meters.last_stopped("a").unwrap().round, 2);
        assert_eq!(meters.last_stopped("b").unwrap().scope, "b");
        assert!(meters.last_stopped("c").is_none());
    }
}
