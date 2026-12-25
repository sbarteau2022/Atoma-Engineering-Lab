//! The view types of the app edge (ONE_MIND.md §3.4.2.1) and their JSON.
//!
//! Every JSON response the edge sends is one of these, and every request body
//! it reads is [`StartRun`] or [`SeatAct`]; no handler writes a field that is
//! not here (API3). The TypeScript in `bindings/ares/view.ts` is generated
//! from these types and never edited (G-BND-2, G-APP-1).
//!
//! Wire rules, one place for all of them:
//!
//! - a digest or run id is 64 lowercase hex digits ([`Digest`], [`RunId`]);
//! - a `u64` is a decimal string with no sign and no leading zero, because a
//!   JavaScript number is exact only to 2^53; a `u32` or `u16` is a number;
//! - an enum that carries data is an object tagged by `kind`; an enum of
//!   words only is the word;
//! - a member is absent never: an `Option` is written `null`;
//! - a record is closed: the reader refuses a member it does not know, one
//!   it lacks, one of the wrong type and one out of range, and names it by
//!   its path from `body` (the house rule: point to the hole). `om-json`
//!   already refuses a duplicate member and anything after the value.
//!
//! Provenance: written in this repository (packet EDGE-6, 2026-12-24). No
//! source file is carried.

use std::fmt;

use om_json::{parse, write_string, Member, Node, Value};

use crate::routes::{RouteClass, MAX_TASK_BYTES};

/// Why a body was refused, and where: `at` is the member's path from `body`
/// (`body.act.agent`), `what` what is wrong with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewError {
    pub at: String,
    pub what: String,
}

impl fmt::Display for ViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.at, self.what)
    }
}

impl std::error::Error for ViewError {}

fn refused(at: &str, what: impl Into<String>) -> ViewError {
    ViewError {
        at: at.to_string(),
        what: what.into(),
    }
}

/// One view type: its one JSON form, written and read.
pub trait View: Sized {
    fn write(&self, out: &mut Vec<u8>);
    fn read(node: &Node, at: &str) -> Result<Self, ViewError>;
}

/// The JSON of `v`.
pub fn to_json<T: View>(v: &T) -> Vec<u8> {
    let mut out = Vec::new();
    v.write(&mut out);
    out
}

/// A body read as `T`; a document `om-json` refuses is refused at `body`
/// with its offset.
pub fn from_json<T: View>(bytes: &[u8]) -> Result<T, ViewError> {
    let node = parse(bytes).map_err(|e| refused("body", e.to_string()))?;
    T::read(&node, "body")
}

// ---- writing -------------------------------------------------------------

struct Obj<'a> {
    out: &'a mut Vec<u8>,
    first: bool,
}

impl<'a> Obj<'a> {
    fn open(out: &'a mut Vec<u8>) -> Self {
        out.push(b'{');
        Obj { out, first: true }
    }

    fn tagged(out: &'a mut Vec<u8>, kind: &str) -> Self {
        let mut o = Obj::open(out);
        o.key("kind");
        write_string(o.out, kind);
        o
    }

    fn key(&mut self, k: &str) {
        if !self.first {
            self.out.push(b',');
        }
        self.first = false;
        write_string(self.out, k);
        self.out.push(b':');
    }

    fn field<T: View>(&mut self, k: &str, v: &T) {
        self.key(k);
        v.write(self.out);
    }

    fn close(self) {
        self.out.push(b'}');
    }
}

// ---- reading -------------------------------------------------------------

fn path(at: &str, key: &str) -> String {
    format!("{at}.{key}")
}

/// The members of an object whose every member is one of `keys`.
fn closed<'a>(n: &'a Node, at: &str, keys: &[&str]) -> Result<&'a [Member], ViewError> {
    let members = n
        .as_object()
        .ok_or_else(|| refused(at, format!("must be an object, and {} was sent", n.kind())))?;
    for m in members {
        if !keys.contains(&m.key.as_str()) {
            return Err(refused(&path(at, &m.key), "is not a member of this type"));
        }
    }
    Ok(members)
}

fn field<T: View>(members: &[Member], at: &str, key: &str) -> Result<T, ViewError> {
    let at = path(at, key);
    match members.iter().find(|m| m.key == key) {
        Some(m) => T::read(&m.value, &at),
        None => Err(refused(&at, "is missing")),
    }
}

/// The variant word of a tagged object and its members, the members checked
/// against the fields `table` gives that word.
fn variant<'a>(
    n: &'a Node,
    at: &str,
    table: &[(&'static str, &[&'static str])],
) -> Result<(&'static str, &'a [Member]), ViewError> {
    let members = n
        .as_object()
        .ok_or_else(|| refused(at, format!("must be an object, and {} was sent", n.kind())))?;
    let word: String = field(members, at, "kind")?;
    let Some(&(w, fields)) = table.iter().find(|(w, _)| *w == word) else {
        let words: Vec<&str> = table.iter().map(|(w, _)| *w).collect();
        return Err(refused(
            &path(at, "kind"),
            format!("must be one of {}, and {word:?} was sent", words.join(", ")),
        ));
    };
    for m in members {
        if m.key != "kind" && !fields.contains(&m.key.as_str()) {
            return Err(refused(
                &path(at, &m.key),
                format!("is not a member of kind {w}"),
            ));
        }
    }
    Ok((w, members))
}

fn sent(n: &Node) -> &'static str {
    n.kind()
}

// ---- the leaves ----------------------------------------------------------

impl View for String {
    fn write(&self, out: &mut Vec<u8>) {
        write_string(out, self);
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        match &n.value {
            Value::Str(s) => Ok(s.clone()),
            _ => Err(refused(
                at,
                format!("must be a string, and {} was sent", sent(n)),
            )),
        }
    }
}

impl View for bool {
    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(if *self { b"true" } else { b"false" });
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        n.as_bool()
            .ok_or_else(|| refused(at, format!("must be a boolean, and {} was sent", sent(n))))
    }
}

macro_rules! small_int {
    ($t:ty) => {
        impl View for $t {
            fn write(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(self.to_string().as_bytes());
            }
            fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
                let i = n.as_i64().ok_or_else(|| {
                    refused(at, format!("must be an integer, and {} was sent", sent(n)))
                })?;
                <$t>::try_from(i).map_err(|_| {
                    refused(
                        at,
                        format!("must be from 0 to {}, and {i} was sent", <$t>::MAX),
                    )
                })
            }
        }
    };
}
small_int!(u16);
small_int!(u32);

/// A `u64` crosses as a decimal string (wire rule 2).
impl View for u64 {
    fn write(&self, out: &mut Vec<u8>) {
        out.push(b'"');
        out.extend_from_slice(self.to_string().as_bytes());
        out.push(b'"');
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let Value::Str(s) = &n.value else {
            return Err(refused(
                at,
                format!(
                    "must be a decimal string (a u64 is not a JSON number), and {} was sent",
                    sent(n)
                ),
            ));
        };
        let canonical = !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_digit())
            && (s == "0" || !s.starts_with('0'));
        if !canonical {
            return Err(refused(
                at,
                format!("must be decimal digits with no leading zero, and {s:?} was sent"),
            ));
        }
        s.parse().map_err(|_| {
            refused(
                at,
                format!("must be at most {}, and {s} was sent", u64::MAX),
            )
        })
    }
}

impl<T: View> View for Vec<T> {
    fn write(&self, out: &mut Vec<u8>) {
        out.push(b'[');
        for (i, v) in self.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            v.write(out);
        }
        out.push(b']');
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let items = n
            .as_array()
            .ok_or_else(|| refused(at, format!("must be a list, and {} was sent", sent(n))))?;
        items
            .iter()
            .enumerate()
            .map(|(i, x)| T::read(x, &format!("{at}[{i}]")))
            .collect()
    }
}

impl<T: View> View for Option<T> {
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Some(v) => v.write(out),
            None => out.extend_from_slice(b"null"),
        }
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        match n.value {
            Value::Null => Ok(None),
            _ => T::read(n, at).map(Some),
        }
    }
}

fn write_hex(out: &mut Vec<u8>, bytes: &[u8; 32]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push(b'"');
    for b in bytes {
        out.push(HEX[usize::from(b >> 4)]);
        out.push(HEX[usize::from(b & 15)]);
    }
    out.push(b'"');
}

fn read_hex(n: &Node, at: &str) -> Result<[u8; 32], ViewError> {
    let Value::Str(s) = &n.value else {
        return Err(refused(
            at,
            format!(
                "must be a string of 64 hex digits, and {} was sent",
                sent(n)
            ),
        ));
    };
    let lower = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    let b = s.as_bytes();
    if b.len() != 64 {
        return Err(refused(
            at,
            format!(
                "must be 64 hex digits, and {} characters were sent",
                s.chars().count()
            ),
        ));
    }
    let mut d = [0u8; 32];
    for (i, pair) in b.chunks(2).enumerate() {
        match (lower(pair[0]), lower(pair[1])) {
            (Some(h), Some(l)) => d[i] = h << 4 | l,
            _ => {
                return Err(refused(
                    at,
                    format!(
                        "must be lowercase hex digits; character {} is not one",
                        2 * i + 1
                    ),
                ))
            }
        }
    }
    Ok(d)
}

/// A SHA-256 digest: an entry's receipt, a plan, a log's head.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(test, derive(ts_rs::TS), ts(type = "string"))]
pub struct Digest(pub [u8; 32]);

/// A run's id: the digest the edge names it by, never a path (API1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(test, derive(ts_rs::TS), ts(type = "string"))]
pub struct RunId(pub [u8; 32]);

impl std::fmt::Display for Digest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl View for Digest {
    fn write(&self, out: &mut Vec<u8>) {
        write_hex(out, &self.0);
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        read_hex(n, at).map(Digest)
    }
}

impl View for RunId {
    fn write(&self, out: &mut Vec<u8>) {
        write_hex(out, &self.0);
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        read_hex(n, at).map(RunId)
    }
}

/// An enum of words only: written as its word.
macro_rules! words {
    ($t:ident { $($v:ident => $w:literal),* $(,)? }) => {
        impl $t {
            pub fn word(self) -> &'static str {
                match self { $($t::$v => $w),* }
            }
        }
        impl View for $t {
            fn write(&self, out: &mut Vec<u8>) {
                write_string(out, self.word());
            }
            fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
                let w = String::read(n, at)?;
                match w.as_str() {
                    $($w => Ok($t::$v),)*
                    _ => Err(refused(
                        at,
                        format!(concat!("must be one of " $(, $w, " ")*, "and {:?} was sent"), w),
                    )),
                }
            }
        }
    };
}

/// A closed record: each field written in declaration order, each read.
macro_rules! record {
    ($t:ident { $($f:ident),* $(,)? }) => {
        impl View for $t {
            fn write(&self, out: &mut Vec<u8>) {
                let mut o = Obj::open(out);
                $(o.field(stringify!($f), &self.$f);)*
                o.close();
            }
            fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
                let m = closed(n, at, &[$(stringify!($f)),*])?;
                Ok($t { $($f: field(m, at, stringify!($f))?,)* })
            }
        }
    };
}

// ---- runs ----------------------------------------------------------------

/// One run in a list.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct RunSummary {
    pub id: RunId,
    /// The digest of the plan its record names (in a coordinated run, of the
    /// coordinator's policy); `null` while it has no whole record.
    pub plan: Option<Digest>,
    /// For a run started here, the plan's digest in the plan library.
    pub library: Option<Digest>,
    /// The name, in the principals file, of the one who started it; for a run
    /// added by `om-ares runs add`, the name given with `--as`.
    pub started_by: String,
    /// The `edge.log` place of the entry that started or added it.
    #[cfg_attr(test, ts(type = "string"))]
    pub started_seq: u64,
    pub state: RunState,
}
record!(RunSummary {
    id,
    plan,
    library,
    started_by,
    started_seq,
    state
});

/// Where a run is.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(tag = "kind", rename_all = "snake_case"))]
pub enum RunState {
    Starting,
    Running,
    /// The run's record is whole. `outcome` is the loop's own word for why it
    /// closed (`LoopOutcome`), or `coordinated` for a coordinated run; a finish
    /// is a claim by the model, not a verdict (C41 b), so the edge does not
    /// call it one.
    Closed {
        head: Digest,
        outcome: String,
    },
    Stopped {
        by: StopBy,
    },
    /// The run has no record that can be shown; `hole` is a word for why:
    /// `not_started`, `not_closed` or `record_does_not_verify`.
    Failed {
        hole: String,
    },
}

impl View for RunState {
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            RunState::Starting => Obj::tagged(out, "starting").close(),
            RunState::Running => Obj::tagged(out, "running").close(),
            RunState::Closed { head, outcome } => {
                let mut o = Obj::tagged(out, "closed");
                o.field("head", head);
                o.field("outcome", outcome);
                o.close();
            }
            RunState::Stopped { by } => {
                let mut o = Obj::tagged(out, "stopped");
                o.field("by", by);
                o.close();
            }
            RunState::Failed { hole } => {
                let mut o = Obj::tagged(out, "failed");
                o.field("hole", hole);
                o.close();
            }
        }
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let (w, m) = variant(
            n,
            at,
            &[
                ("starting", &[]),
                ("running", &[]),
                ("closed", &["head", "outcome"]),
                ("stopped", &["by"]),
                ("failed", &["hole"]),
            ],
        )?;
        Ok(match w {
            "starting" => RunState::Starting,
            "running" => RunState::Running,
            "closed" => RunState::Closed {
                head: field(m, at, "head")?,
                outcome: field(m, at, "outcome")?,
            },
            "stopped" => RunState::Stopped {
                by: field(m, at, "by")?,
            },
            _ => RunState::Failed {
                hole: field(m, at, "hole")?,
            },
        })
    }
}

/// Who stopped a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(rename_all = "snake_case"))]
pub enum StopBy {
    /// No answer of this edge says it yet.
    Coordinator,
    /// No answer of this edge says it yet.
    Seat,
    /// The edge that started it was stopped.
    Edge,
    /// The wall its plan gives.
    Wall,
}
words!(StopBy { Coordinator => "coordinator", Seat => "seat", Edge => "edge", Wall => "wall" });

/// One agent of a run: the head of its chain and how many entries it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct AgentStatus {
    pub name: String,
    pub chain_head: Digest,
    #[cfg_attr(test, ts(type = "string"))]
    pub entries: u64,
}
record!(AgentStatus {
    name,
    chain_head,
    entries
});

/// A proposal that waits for a person's `answer`, which names it. The texts are the agent's own words, for a person to read; they
/// prove nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct OpenProposal {
    pub agent: String,
    /// The coordinator's entry that took it in: its receipt.
    pub entry: Digest,
    pub proposal: Digest,
    pub why: String,
    pub approach: String,
    /// What it asks the coordinator, when it asks something.
    pub ask: Option<String>,
}
record!(OpenProposal {
    agent,
    entry,
    proposal,
    why,
    approach,
    ask
});

/// A nudge an agent was sent: what a person's `order` names.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct SentNudge {
    pub agent: String,
    /// The coordinator's entry that sent it: its receipt.
    pub entry: Digest,
    pub nudge: Digest,
    pub text: String,
}
record!(SentNudge {
    agent,
    entry,
    nudge,
    text
});

/// One run's state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct RunStatus {
    pub summary: RunSummary,
    pub agents: Vec<AgentStatus>,
    /// The `seq` of the last entry of the run's `events.log`.
    #[cfg_attr(test, ts(type = "string"))]
    pub events_head: u64,
    /// The run is under way and its plan has a seat; `false` once it has closed.
    pub seat: bool,
    /// Both only while a person can act on the run, oldest first; of the
    /// nudges the newest [`MAX_NUDGES`](crate::seat::MAX_NUDGES).
    pub proposals: Vec<OpenProposal>,
    pub nudges: Vec<SentNudge>,
}
record!(RunStatus {
    summary,
    agents,
    events_head,
    seat,
    proposals,
    nudges
});

/// A page of runs in start order; `next` is the id to ask after, or `null`
/// at the end.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct RunList {
    pub runs: Vec<RunSummary>,
    pub next: Option<RunId>,
}
record!(RunList { runs, next });

/// `POST /v1/runs`: start a run of a plan from the plan library.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct StartRun {
    pub plan: Digest,
    /// The task, 1 to `MAX_TASK_BYTES` bytes of UTF-8.
    pub task: String,
    /// Must say what the plan says ([`PlanRow::seat`]); a request that differs
    /// is refused and nothing is started.
    pub seat: bool,
}

impl View for StartRun {
    fn write(&self, out: &mut Vec<u8>) {
        let mut o = Obj::open(out);
        o.field("plan", &self.plan);
        o.field("task", &self.task);
        o.field("seat", &self.seat);
        o.close();
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let m = closed(n, at, &["plan", "task", "seat"])?;
        let task: String = field(m, at, "task")?;
        if task.is_empty() || task.len() > MAX_TASK_BYTES as usize {
            return Err(refused(
                &path(at, "task"),
                format!(
                    "must be 1 to {MAX_TASK_BYTES} bytes, and {} were sent",
                    task.len()
                ),
            ));
        }
        Ok(StartRun {
            plan: field(m, at, "plan")?,
            task,
            seat: field(m, at, "seat")?,
        })
    }
}

// ---- the stream ----------------------------------------------------------

/// Which log an event comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(tag = "kind", rename_all = "snake_case"))]
pub enum EventSource {
    Loop,
    /// The coordinator's tap of one agent.
    Tap {
        agent: String,
    },
    Coord,
    /// An engine call, joined to its turn through the run's seal (SEAL-5).
    /// Nothing in this build writes it.
    Engine {
        #[cfg_attr(test, ts(type = "string"))]
        request_id: u64,
    },
    Seat,
    /// The events log itself: what the edge did to its own file.
    Edge,
}

impl View for EventSource {
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            EventSource::Loop => Obj::tagged(out, "loop").close(),
            EventSource::Tap { agent } => {
                let mut o = Obj::tagged(out, "tap");
                o.field("agent", agent);
                o.close();
            }
            EventSource::Coord => Obj::tagged(out, "coord").close(),
            EventSource::Engine { request_id } => {
                let mut o = Obj::tagged(out, "engine");
                o.field("request_id", request_id);
                o.close();
            }
            EventSource::Seat => Obj::tagged(out, "seat").close(),
            EventSource::Edge => Obj::tagged(out, "edge").close(),
        }
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let (w, m) = variant(
            n,
            at,
            &[
                ("loop", &[]),
                ("tap", &["agent"]),
                ("coord", &[]),
                ("engine", &["request_id"]),
                ("seat", &[]),
                ("edge", &[]),
            ],
        )?;
        Ok(match w {
            "loop" => EventSource::Loop,
            "tap" => EventSource::Tap {
                agent: field(m, at, "agent")?,
            },
            "coord" => EventSource::Coord,
            "engine" => EventSource::Engine {
                request_id: field(m, at, "request_id")?,
            },
            "seat" => EventSource::Seat,
            _ => EventSource::Edge,
        })
    }
}

/// What an event shows.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(tag = "kind", rename_all = "snake_case"))]
pub enum EventBody {
    /// An entry of a loop log: its kind's word (`entry`, since `kind` is the
    /// tag) and the digest it chains to.
    LoopEntry { entry: String, prev: Digest },
    /// An entry of the coordinator's chain: its kind's word.
    CoordEntry { entry: String },
    /// One model call as the seal binds it: the loop's turn and attempt, the
    /// server's ticket and admission frame, and the core log's receipt when
    /// the run record closed it. Nothing in this build writes it.
    EngineCall {
        turn: u32,
        attempt: u32,
        #[cfg_attr(test, ts(type = "string"))]
        ticket: u64,
        frame: Digest,
        core: Option<Digest>,
    },
    /// A person's act on the seat, and the digest of the credential it was
    /// made with. The run's record holds that digest and no name; the names
    /// stand in the gate's token file, which is not the run's.
    SeatAct { act: SeatAct, principal: Digest },
    /// A frame cut short by a crash was removed from the end of the events log
    /// when it was opened again: how many bytes went. The event's receipt is
    /// the digest of those bytes. That event had never been sent.
    Cut {
        #[cfg_attr(test, ts(type = "string"))]
        bytes: u64,
    },
    /// The run's last event: the head of the run's own record (its loop
    /// log, or the coordinator's chain for a coordinated run).
    End { head: Digest },
}

impl View for EventBody {
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            EventBody::LoopEntry { entry, prev } => {
                let mut o = Obj::tagged(out, "loop_entry");
                o.field("entry", entry);
                o.field("prev", prev);
                o.close();
            }
            EventBody::CoordEntry { entry } => {
                let mut o = Obj::tagged(out, "coord_entry");
                o.field("entry", entry);
                o.close();
            }
            EventBody::EngineCall {
                turn,
                attempt,
                ticket,
                frame,
                core,
            } => {
                let mut o = Obj::tagged(out, "engine_call");
                o.field("turn", turn);
                o.field("attempt", attempt);
                o.field("ticket", ticket);
                o.field("frame", frame);
                o.field("core", core);
                o.close();
            }
            EventBody::SeatAct { act, principal } => {
                let mut o = Obj::tagged(out, "seat_act");
                o.field("act", act);
                o.field("principal", principal);
                o.close();
            }
            EventBody::Cut { bytes } => {
                let mut o = Obj::tagged(out, "cut");
                o.field("bytes", bytes);
                o.close();
            }
            EventBody::End { head } => {
                let mut o = Obj::tagged(out, "end");
                o.field("head", head);
                o.close();
            }
        }
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let (w, m) = variant(
            n,
            at,
            &[
                ("loop_entry", &["entry", "prev"]),
                ("coord_entry", &["entry"]),
                (
                    "engine_call",
                    &["turn", "attempt", "ticket", "frame", "core"],
                ),
                ("seat_act", &["act", "principal"]),
                ("cut", &["bytes"]),
                ("end", &["head"]),
            ],
        )?;
        Ok(match w {
            "loop_entry" => EventBody::LoopEntry {
                entry: field(m, at, "entry")?,
                prev: field(m, at, "prev")?,
            },
            "coord_entry" => EventBody::CoordEntry {
                entry: field(m, at, "entry")?,
            },
            "engine_call" => EventBody::EngineCall {
                turn: field(m, at, "turn")?,
                attempt: field(m, at, "attempt")?,
                ticket: field(m, at, "ticket")?,
                frame: field(m, at, "frame")?,
                core: field(m, at, "core")?,
            },
            "seat_act" => EventBody::SeatAct {
                act: field(m, at, "act")?,
                principal: field(m, at, "principal")?,
            },
            "cut" => EventBody::Cut {
                bytes: field(m, at, "bytes")?,
            },
            _ => EventBody::End {
                head: field(m, at, "head")?,
            },
        })
    }
}

/// One event of a run's stream: its place in the run's `events.log`, where
/// it comes from, the digest of the entry it shows (on every event, so no
/// screen shows an act without the receipt it links to: G-APP-2), and what
/// it shows.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct RunEvent {
    #[cfg_attr(test, ts(type = "string"))]
    pub seq: u64,
    pub source: EventSource,
    pub receipt: Digest,
    pub body: EventBody,
}
record!(RunEvent {
    seq,
    source,
    receipt,
    body
});

// ---- the seat ------------------------------------------------------------

/// `POST /v1/runs/{run}/seat`: a person's act on the coordinator's bus
/// (`om_coord::seat`). Text bounds are the coordinator's and are checked by
/// it (`SeatAct::check`), not copied here.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(tag = "kind", rename_all = "snake_case"))]
pub enum SeatAct {
    Nudge {
        agent: String,
        text: String,
    },
    /// An order that cites a nudge the coordinator sent this agent.
    Order {
        agent: String,
        nudge: Digest,
    },
    /// The answer to an open proposal (only under the seat answerer).
    Answer {
        agent: String,
        proposal: Digest,
        verdict: SeatVerdict,
    },
    Cancel {
        agent: String,
    },
}

impl View for SeatAct {
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            SeatAct::Nudge { agent, text } => {
                let mut o = Obj::tagged(out, "nudge");
                o.field("agent", agent);
                o.field("text", text);
                o.close();
            }
            SeatAct::Order { agent, nudge } => {
                let mut o = Obj::tagged(out, "order");
                o.field("agent", agent);
                o.field("nudge", nudge);
                o.close();
            }
            SeatAct::Answer {
                agent,
                proposal,
                verdict,
            } => {
                let mut o = Obj::tagged(out, "answer");
                o.field("agent", agent);
                o.field("proposal", proposal);
                o.field("verdict", verdict);
                o.close();
            }
            SeatAct::Cancel { agent } => {
                let mut o = Obj::tagged(out, "cancel");
                o.field("agent", agent);
                o.close();
            }
        }
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let (w, m) = variant(
            n,
            at,
            &[
                ("nudge", &["agent", "text"]),
                ("order", &["agent", "nudge"]),
                ("answer", &["agent", "proposal", "verdict"]),
                ("cancel", &["agent"]),
            ],
        )?;
        let agent = field(m, at, "agent")?;
        Ok(match w {
            "nudge" => SeatAct::Nudge {
                agent,
                text: field(m, at, "text")?,
            },
            "order" => SeatAct::Order {
                agent,
                nudge: field(m, at, "nudge")?,
            },
            "answer" => SeatAct::Answer {
                agent,
                proposal: field(m, at, "proposal")?,
                verdict: field(m, at, "verdict")?,
            },
            _ => SeatAct::Cancel { agent },
        })
    }
}

/// A person's answer to a proposal.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(tag = "kind", rename_all = "snake_case"))]
pub enum SeatVerdict {
    Approve,
    Amend { text: String },
    Stop { text: String },
}

impl View for SeatVerdict {
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            SeatVerdict::Approve => Obj::tagged(out, "approve").close(),
            SeatVerdict::Amend { text } => {
                let mut o = Obj::tagged(out, "amend");
                o.field("text", text);
                o.close();
            }
            SeatVerdict::Stop { text } => {
                let mut o = Obj::tagged(out, "stop");
                o.field("text", text);
                o.close();
            }
        }
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let (w, m) = variant(
            n,
            at,
            &[("approve", &[]), ("amend", &["text"]), ("stop", &["text"])],
        )?;
        Ok(match w {
            "approve" => SeatVerdict::Approve,
            "amend" => SeatVerdict::Amend {
                text: field(m, at, "text")?,
            },
            _ => SeatVerdict::Stop {
                text: field(m, at, "text")?,
            },
        })
    }
}

/// What a seat act left in the record: its `edge.log` place, the digest of
/// the message it caused, and the coordinator's `Seat` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct SeatReceipt {
    #[cfg_attr(test, ts(type = "string"))]
    pub edge_seq: u64,
    pub message: Digest,
    pub coord_entry: Digest,
}
record!(SeatReceipt {
    edge_seq,
    message,
    coord_entry
});

// ---- receipts and replay -------------------------------------------------

/// Which log of a run an entry is in. The receipt route finds entries of
/// `loop`, `coord` and `tap` only.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(tag = "kind", rename_all = "snake_case"))]
pub enum LogName {
    Loop,
    Coord,
    Tap { agent: String },
    Events,
    Edge,
    Seal,
}

impl View for LogName {
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            LogName::Tap { agent } => {
                let mut o = Obj::tagged(out, "tap");
                o.field("agent", agent);
                o.close();
            }
            LogName::Loop => Obj::tagged(out, "loop").close(),
            LogName::Coord => Obj::tagged(out, "coord").close(),
            LogName::Events => Obj::tagged(out, "events").close(),
            LogName::Edge => Obj::tagged(out, "edge").close(),
            LogName::Seal => Obj::tagged(out, "seal").close(),
        }
    }
    fn read(n: &Node, at: &str) -> Result<Self, ViewError> {
        let (w, m) = variant(
            n,
            at,
            &[
                ("loop", &[]),
                ("coord", &[]),
                ("tap", &["agent"]),
                ("events", &[]),
                ("edge", &[]),
                ("seal", &[]),
            ],
        )?;
        Ok(match w {
            "loop" => LogName::Loop,
            "coord" => LogName::Coord,
            "tap" => LogName::Tap {
                agent: field(m, at, "agent")?,
            },
            "events" => LogName::Events,
            "edge" => LogName::Edge,
            _ => LogName::Seal,
        })
    }
}

/// Where an entry of that digest sits, and the chain from it to the log's
/// head, which the client can recompute.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct ReceiptView {
    pub digest: Digest,
    pub run: RunId,
    pub log: LogName,
    #[cfg_attr(test, ts(type = "string"))]
    pub place: u64,
    pub path: Vec<Digest>,
    pub head: Digest,
}
record!(ReceiptView {
    digest,
    run,
    log,
    place,
    path,
    head
});

/// Whether a replay leg held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(rename_all = "snake_case"))]
pub enum LegVerdict {
    Pass,
    Fail,
    /// Not checked here, so neither.
    NotRun,
}
words!(LegVerdict { Pass => "pass", Fail => "fail", NotRun => "not_run" });

/// One leg of a replay ([`crate::replay`] names them) and the first fault it
/// named, or why it was not run.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct ReplayLeg {
    pub name: String,
    pub verdict: LegVerdict,
    pub first_fault: Option<String>,
}
record!(ReplayLeg {
    name,
    verdict,
    first_fault
});

/// A closed run replayed from its files. `verdict` is `fail` when a leg
/// failed, else `not_run` when one was not run, else `pass`; `edge_seq` is the
/// replay's entry in `edge.log`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct ReplayVerdict {
    pub run: RunId,
    pub legs: Vec<ReplayLeg>,
    pub verdict: LegVerdict,
    #[cfg_attr(test, ts(type = "string"))]
    pub edge_seq: u64,
}
record!(ReplayVerdict {
    run,
    legs,
    verdict,
    edge_seq
});

/// The facts sheet (R-4): its digest, the commit it was generated from, and
/// its text.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct FactsSheet {
    pub digest: Digest,
    pub generated_from: String,
    pub body: String,
}
record!(FactsSheet {
    digest,
    generated_from,
    body
});

// ---- the edge ------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS), ts(rename_all = "snake_case"))]
pub enum Method {
    /// A `HEAD` is taken as this.
    Get,
    Post,
}
words!(Method { Get => "get", Post => "post" });

words!(RouteClass { Public => "public", Read => "read", Act => "act", Own => "own" });

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct RouteRow {
    pub method: Method,
    pub path: String,
    pub class: RouteClass,
}
record!(RouteRow {
    method,
    path,
    class
});

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct Limits {
    pub runs_page: u32,
    pub task_bytes: u32,
}
record!(Limits {
    runs_page,
    task_bytes
});

/// A plan of the plan library: what `StartRun.plan` may be.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct PlanRow {
    pub name: String,
    pub digest: Digest,
    /// A run of it has a seat, and `StartRun.seat` must say so.
    pub seat: bool,
}
record!(PlanRow { name, digest, seat });

/// `GET /v1/edge`: the route table (API9), the limits, the plans a run can be
/// started of (none when the edge starts no runs), the edge's version and its page.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct EdgeInfo {
    pub version: String,
    pub routes: Vec<RouteRow>,
    pub limits: Limits,
    pub plans: Vec<PlanRow>,
    /// The page the edge serves: the digest of its manifest.
    pub app: Option<Digest>,
}
record!(EdgeInfo {
    version,
    routes,
    limits,
    plans,
    app
});

/// Every refusal of a route: the status, one stable word per cause, the hole's
/// name when the cause is one, and words for the developer. They never echo a
/// token or a query. A refused body is answered with the member's path, which
/// for an unknown member is the name that was sent, and for a word or number
/// out of range with the value sent. A 421 names the host that is not served.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct EdgeError {
    pub status: u16,
    pub code: String,
    pub hole: Option<String>,
    pub detail: String,
}
record!(EdgeError {
    status,
    code,
    hole,
    detail
});

#[cfg(test)]
mod tests;
