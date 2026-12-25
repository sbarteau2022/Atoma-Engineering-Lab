//! The app edge's listener (packet EDGE-2, ONE_MIND.md §3.4.2.1): who may
//! call, which route it is, and what is answered.
//!
//! One request, in order: how it is framed and whether it was meant for this
//! listener ([`om_edge::admit::meant_for_us`]); whether its query is one the
//! route takes (a credential there is refused unread and unwritten); the gate
//! ([`om_gate`]), with the class its method and path have in
//! [`crate::ROUTES`]; then the handler. There is no way to open this edge
//! without a gate: [`Class`]'s `NoGate` has no value.
//!
//! Every answer but a stream, `/healthz`, which is empty, and the files of the
//! page ([`crate::app`]) is one JSON view type. A run is read from its
//! folder and verified for every request ([`crate::root::load`]), at most
//! [`MAX_LOADS`] at once; one that does not verify is 409 and is never
//! shown. A replay reads outside that count, at most [`MAX_REPLAYS`] at once.
//! Of the routes that act, a replay ([`crate::replay`]) stands in
//! `edge.log` before its verdict is sent, and a verdict that could not be
//! written down is not given; a start ([`crate::start`]) stands there before
//! there is a process, and an act on a run's seat ([`crate::seat`]) before it
//! is in the seat's queue.
//!
//! Provenance: written in this repository (packet EDGE-2, 2026-12-25). No
//! source file is carried.

use std::collections::HashMap;
use std::convert::Infallible;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Buf, Bytes, Frame, Incoming, SizeHint};
use hyper::header::{
    HeaderName, HeaderValue, ALLOW, CACHE_CONTROL, CONTENT_ENCODING, CONTENT_SECURITY_POLICY,
    CONTENT_TYPE, REFERRER_POLICY, RETRY_AFTER, X_CONTENT_TYPE_OPTIONS,
};
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use hyper_util::server::graceful::GracefulShutdown;
use om_edge::admit::{admit, meant_for_us, Denied, AUTH_SEQ};
use om_edge::limits::EdgeLimits;
use om_edge::listen::{accept, Framing};
use om_edge::request::field;
use om_gate::origin::{Field, HostPolicy};
use om_gate::{Admitted, Gate, Principal, Principals, Role, Route};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

use crate::acts::{Acts, Added, How, NewStart, Replayed, Started, MAX_SEAT_ACTS};
use crate::app::{App, File, INDEX, PAGE_POLICY, POLICY};
use crate::events::after;
use crate::live::{Feed, Follower, Following};
use crate::plans::{Library, Plan};
use crate::record::{check_against, Record};
use crate::replay::{replay, verdict};
use crate::root::{folder, load, Loaded, EDGE_LOG, RUNS};
use crate::routes::{limits, rows, MAX_RUNS_PAGE};
use crate::seat::{self, Taken};
use crate::start::{attend, left, refill, whole};
use crate::view::{
    from_json, to_json, Digest, EdgeError, EdgeInfo, FactsSheet, LogName, Method, ReceiptView,
    ReplayVerdict, RunEvent, RunId, RunList, RunState, RunStatus, RunSummary, SeatAct, SeatReceipt,
    StartRun, StopBy, View,
};
use crate::{RouteClass, ROUTES};

/// Runs read and verified at once; the next reader waits.
pub const MAX_LOADS: usize = 2;
/// Event streams open at once for one principal, and in all.
pub const MAX_STREAMS_EACH: usize = 8;
pub const MAX_STREAMS: usize = 64;
/// Replays under way at once for one principal, and in all.
pub const MAX_REPLAYS_EACH: usize = 1;
pub const MAX_REPLAYS: usize = 2;
/// Runs under way at once that one principal started, and in all.
pub const MAX_STARTED_EACH: usize = 4;
pub const MAX_STARTED: usize = 16;
/// Acts on seats that wait for the coordinator's word, for one principal and
/// in all.
pub const MAX_SEATED_EACH: usize = 1;
pub const MAX_SEATED: usize = 8;
/// The most bytes of a request's body, and how long it may take to come.
pub const MAX_BODY_BYTES: usize = 64 * 1024;
pub const BODY_TIME: Duration = Duration::from_secs(10);
/// How long open answers may take to finish once the edge is told to stop.
pub const DRAIN: Duration = Duration::from_secs(5);
const HOLE_FACTS: &str = "H-FACTS-01";
/// A run that writes its record when it closes cannot be followed.
const HOLE_LIVE: &str = "H-EDGE-LIVE-01";
/// The largest facts sheet.
const MAX_FACTS_BYTES: usize = 1024 * 1024;

/// The gate's classes at this edge: the route table's four, and the one of
/// every path and method the table does not hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Public,
    Read,
    Act,
    Own,
    Unknown,
}

impl From<RouteClass> for Class {
    fn from(c: RouteClass) -> Class {
        match c {
            RouteClass::Public => Class::Public,
            RouteClass::Read => Class::Read,
            RouteClass::Act => Class::Act,
            RouteClass::Own => Class::Own,
        }
    }
}

impl Route for Class {
    const EDGE: &'static str = "om-ares";
    const ALL: &'static [Class] = &[
        Class::Public,
        Class::Read,
        Class::Act,
        Class::Own,
        Class::Unknown,
    ];
    type NoGate = Infallible;

    fn word(self) -> &'static str {
        match self {
            Class::Public => "public",
            Class::Read => "read",
            Class::Act => "act",
            Class::Own => "own",
            Class::Unknown => "unknown",
        }
    }

    fn public(self) -> bool {
        self == Class::Public
    }

    fn opens_to(self, role: Role) -> bool {
        match self {
            Class::Public | Class::Read => true,
            Class::Act | Class::Unknown => role != Role::Viewer,
            Class::Own => role == Role::Owner,
        }
    }
}

/// What a method and a path name in the route table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Named<'a> {
    /// Its place in [`ROUTES`] and the path's one variable segment.
    Route(usize, Option<&'a str>),
    /// The path is there, for these methods only.
    OtherMethod(&'static str),
    Nothing,
}

/// The variable segment of `path`, when it has the shape of `pattern`.
fn fits<'a>(pattern: &str, path: &'a str) -> Option<Option<&'a str>> {
    let mut var = None;
    let mut segments = path.split('/');
    for p in pattern.split('/') {
        let s = segments.next()?;
        if p.starts_with('{') && !s.is_empty() {
            var = Some(s);
        } else if p != s {
            return None;
        }
    }
    segments.next().is_none().then_some(var)
}

fn named<'a>(method: &hyper::Method, path: &'a str) -> Named<'a> {
    let asked = match *method {
        hyper::Method::GET | hyper::Method::HEAD => Some(Method::Get),
        hyper::Method::POST => Some(Method::Post),
        _ => None,
    };
    let (mut get, mut post) = (false, false);
    for (i, (m, pattern, _)) in ROUTES.iter().enumerate() {
        let Some(var) = fits(pattern, path) else {
            continue;
        };
        if asked == Some(*m) {
            return Named::Route(i, var);
        }
        match m {
            Method::Get => get = true,
            Method::Post => post = true,
        }
    }
    match (get, post) {
        (true, true) => Named::OtherMethod("GET, HEAD, POST"),
        (true, false) => Named::OtherMethod("GET, HEAD"),
        (false, true) => Named::OtherMethod("POST"),
        (false, false) => Named::Nothing,
    }
}

/// The class the gate is asked about: read from the same answer the handler
/// is chosen by, so nothing is classed as one route and served as another.
fn class_of(named: Named<'_>) -> Class {
    match named {
        Named::Route(i, _) => ROUTES[i].2.into(),
        Named::OtherMethod(_) | Named::Nothing => Class::Unknown,
    }
}

/// An answer's body: nothing, bytes sent whole (a JSON document or a file of
/// the page), or a run's events one by one.
#[derive(Default)]
pub enum Answer {
    #[default]
    Empty,
    Whole(Bytes),
    Events {
        rest: std::vec::IntoIter<RunEvent>,
        /// Given back when the stream ends or its connection does.
        _place: Place,
    },
    /// The events of a run under way, each once it stands in its log.
    Live {
        rest: Following,
        _place: Place,
    },
}

/// `id:` is the event's seq and `data:` its bytes in the events log, which
/// hold no line break.
fn sse(e: &RunEvent) -> Bytes {
    let mut out = format!("id: {}\ndata: ", e.seq).into_bytes();
    out.extend(to_json(e));
    out.extend(b"\n\n");
    out.into()
}

impl Body for Answer {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        let this = self.get_mut();
        let next = match this {
            Answer::Empty => None,
            Answer::Whole(b) => Some(std::mem::take(b)),
            Answer::Events { rest, .. } => rest.next().as_ref().map(sse),
            Answer::Live { rest, .. } => match rest.poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(e) => e.as_ref().map(sse),
            },
        };
        if !matches!(this, Answer::Events { .. } | Answer::Live { .. }) || next.is_none() {
            *this = Answer::Empty;
        }
        Poll::Ready(next.map(|b| Ok(Frame::data(b))))
    }

    fn is_end_stream(&self) -> bool {
        matches!(self, Answer::Empty)
    }

    fn size_hint(&self) -> SizeHint {
        match self {
            Answer::Empty => SizeHint::with_exact(0),
            Answer::Whole(b) => SizeHint::with_exact(b.len() as u64),
            Answer::Events { .. } | Answer::Live { .. } => SizeHint::default(),
        }
    }
}

/// What is open of one kind, by the credential it is open for.
#[derive(Clone)]
struct Places {
    open: Arc<Mutex<HashMap<[u8; 32], usize>>>,
    each: usize,
    all: usize,
    /// What they are, for the answer to one too many.
    what: &'static str,
}

/// One place, given back when it is dropped.
pub struct Place {
    of: Places,
    who: [u8; 32],
}

impl Places {
    fn new(what: &'static str, each: usize, all: usize) -> Places {
        Places {
            open: Arc::default(),
            each,
            all,
            what,
        }
    }

    fn take(&self, who: [u8; 32]) -> Result<Place, Failed> {
        let no = |whose: &str, cap: usize| {
            let detail = format!("{whose} has as many {} open as allowed ({cap})", self.what);
            Err(
                Failed::new(StatusCode::TOO_MANY_REQUESTS, self.what, detail)
                    .with(RETRY_AFTER, "1"),
            )
        };
        let mut open = self.open.lock().unwrap_or_else(PoisonError::into_inner);
        if open.values().sum::<usize>() >= self.all {
            return no("the edge", self.all);
        }
        let mine = open.entry(who).or_default();
        if *mine >= self.each {
            return no("this principal", self.each);
        }
        *mine += 1;
        Ok(Place {
            of: self.clone(),
            who,
        })
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let mut open = self.of.open.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(n) = open.get_mut(&self.who) {
            *n -= 1;
            if *n == 0 {
                open.remove(&self.who);
            }
        }
    }
}

/// What the edge is started with.
pub struct Config {
    /// `ARES_ROOT`: made when it is not there, and kept to this account.
    pub root: PathBuf,
    /// Who may sign in, and the new file every decision is written to.
    pub principals: Principals,
    pub log: PathBuf,
    pub hosts: HostPolicy,
    /// The file `scripts/release/facts.sh` wrote.
    pub facts: Option<PathBuf>,
    /// The plans a run can be started of; none, and no run is started.
    pub library: Option<Library>,
    /// The page served to a person's browser; none, and no page is a client.
    pub app: Option<App>,
}

/// One run of the root, as `edge.log` has it.
#[derive(Clone, Debug)]
struct Run {
    seq: u64,
    id: RunId,
    principal: Digest,
    name: String,
    library: Option<Digest>,
    stand: Stand,
}

#[derive(Clone, Debug)]
enum Stand {
    /// Its record is whole.
    Whole(Added),
    /// Started here, and nothing says it ended.
    Open(UnderWay),
    /// Ended without a whole record.
    Not(How),
}

#[derive(Clone, Debug)]
struct UnderWay {
    /// The folder it writes.
    folder: String,
    feed: Arc<Feed>,
}

impl From<Added> for Run {
    fn from(a: Added) -> Run {
        Run {
            seq: a.seq,
            id: a.run,
            principal: a.principal,
            name: a.name.clone(),
            library: None,
            stand: Stand::Whole(a),
        }
    }
}

impl From<&Started> for Run {
    fn from(s: &Started) -> Run {
        Run {
            seq: s.seq,
            id: s.run,
            principal: s.principal,
            name: s.name.clone(),
            library: Some(s.library),
            stand: match (s.added(), s.ended) {
                (Some(a), _) => Stand::Whole(a),
                (None, Some(how)) => Stand::Not(how),
                (None, None) => Stand::Open(UnderWay {
                    folder: s.folder(),
                    feed: Arc::default(),
                }),
            },
        }
    }
}

impl Run {
    /// The run as one that can be read.
    fn whole(&self) -> Result<Added, Failed> {
        match &self.stand {
            Stand::Whole(a) => Ok(a.clone()),
            Stand::Open(_) => Err(Failed::new(
                StatusCode::CONFLICT,
                "not_closed",
                "the run is under way, and this is of a run that has closed",
            )),
            Stand::Not(_) => Err(Failed::new(
                StatusCode::CONFLICT,
                "not_closed",
                "the run ended without a closed record, so there is none to show",
            )),
        }
    }

    fn summary(&self, state: RunState) -> RunSummary {
        RunSummary {
            id: self.id,
            plan: match (&self.stand, &state) {
                (Stand::Whole(a), _) => Some(a.plan),
                _ => None,
            },
            library: self.library,
            started_by: self.name.clone(),
            started_seq: self.seq,
            state,
        }
    }
}

/// Where a chain's entry stands: the run's place, the chain's in its record,
/// the entry's in the chain.
type Entries = HashMap<[u8; 32], (usize, usize, usize)>;

/// Two runs of one opening share its entries: the first answers.
fn note(entries: &mut Entries, run: usize, record: &Record) {
    for (c, (_, chain)) in record.chains.iter().enumerate() {
        for (i, d) in chain.iter().enumerate() {
            entries.entry(d.0).or_insert((run, c, i));
        }
    }
}

/// The runs under way that this edge started.
#[derive(Default)]
struct Live {
    count: usize,
    /// No run is started any more, and those under way are asked to close.
    stopping: bool,
}

/// The edge's state: the root it serves, whose `edge.log` it holds against
/// every other writer.
pub struct Edge {
    gate: Gate<Class>,
    hosts: HostPolicy,
    root: PathBuf,
    /// The runs in the order of their entries. One is added at the end and
    /// none is taken away, so a run's place stays.
    runs: RwLock<Vec<Run>>,
    acts: Mutex<Acts>,
    entries: RwLock<Entries>,
    /// Runs that did not verify at the start, so `entries` has none of
    /// theirs.
    unread: usize,
    facts: Option<FactsSheet>,
    loads: Arc<Semaphore>,
    streams: Places,
    replays: Places,
    library: Option<Library>,
    app: Option<App>,
    started: Places,
    seated: Places,
    live: Mutex<Live>,
    /// Told when a run under way ends.
    ended: Condvar,
}

/// A facts sheet as `om-freeze facts` writes it: it names the commit it was
/// read at, and that is where `generated_from` comes from.
fn facts_sheet(path: &Path) -> Result<FactsSheet, String> {
    let no = |why: &str| format!("--facts {}: {why}", path.display());
    let size = std::fs::metadata(path).map_err(|e| no(&e.to_string()))?;
    if !size.is_file() || size.len() > MAX_FACTS_BYTES as u64 {
        return Err(no("not a file of at most 1 MiB"));
    }
    let bytes = std::fs::read(path).map_err(|e| no(&e.to_string()))?;
    let digest = crate::sha256(&[&bytes]);
    let body = String::from_utf8(bytes).map_err(|_| no("not UTF-8"))?;
    let named = body
        .split_once("from ONE_MIND.md at commit `")
        .and_then(|(_, rest)| rest.split_once('`'))
        .map(|(commit, _)| commit.to_string())
        .filter(|c| [40, 64].contains(&c.len()) && c.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| no("it does not name the commit it was made from; make it with scripts/release/facts.sh"))?;
    Ok(FactsSheet {
        digest: Digest(digest),
        generated_from: named,
        body,
    })
}

impl Edge {
    /// Settles the runs an earlier edge left without an end, then reads and
    /// verifies every run of the root once. A run that does not
    /// verify does not stop the edge: it is named in what is returned beside
    /// it, listed as failed, and answered 409.
    pub fn open(cfg: Config) -> Result<(Edge, Vec<String>), String> {
        om_private::keep(&cfg.root)?;
        let root = std::fs::canonicalize(&cfg.root)
            .map_err(|e| format!("--root {}: {e}", cfg.root.display()))?;
        if cfg.log.parent().is_some_and(|p| {
            std::fs::canonicalize(if p.as_os_str().is_empty() {
                Path::new(".")
            } else {
                p
            })
            .map_or(true, |p| p.starts_with(&root))
        }) {
            return Err(
                "--auth-log: inside the root; what the edge serves and who asked for it \
                        are kept apart"
                    .into(),
            );
        }
        let facts = cfg.facts.as_deref().map(facts_sheet).transpose()?;
        let mut acts = Acts::open(&root.join(EDGE_LOG))?;
        let mut said = Vec::new();
        if acts.torn() > 0 {
            said.push(format!(
                "{EDGE_LOG} ended in {} bytes of an entry that was not finished; they were cut",
                acts.torn()
            ));
        }
        let open = acts.started().iter().filter(|s| s.ended.is_none());
        let open = open
            .map(|run| Ok((run.clone(), left(&root, run)?)))
            .collect::<Result<Vec<_>, String>>()?;
        for (run, how) in open {
            let how = whole(&root, &run).map_or(how, |(r, _)| closed_as(&r));
            acts.end(&run, how)?;
            said.push(format!(
                "run {} was left without an end by an earlier edge: {how:?}",
                run.folder()
            ));
        }
        // The last thing that may refuse the start: a log of sign-ins is
        // written once, so a start that is refused leaves none.
        let gate = Gate::open(&cfg.principals, &cfg.log).map_err(|e| e.to_string())?;
        let mut runs: Vec<Run> = acts.added().iter().cloned().map(Run::from).collect();
        runs.extend(acts.started().iter().map(Run::from));
        runs.sort_by_key(|r| r.seq);
        let mut entries = HashMap::new();
        let mut unread = 0;
        for (r, run) in runs.iter().enumerate() {
            let Stand::Whole(act) = &run.stand else {
                continue;
            };
            // A run that closed here and whose events log could not be filled
            // then is filled now.
            let read = load(&root, act).or_else(|why| match run.library {
                Some(_) => refill(&root, act).and_then(|f| {
                    said.push(format!(
                        "run {}: its events log was not finished ({why}); it held {} of the \
                         run's events and {} were added",
                        Digest(act.run.0),
                        f.held,
                        f.added
                    ));
                    load(&root, act)
                }),
                None => Err(why),
            });
            match read {
                Ok(l) => note(&mut entries, r, &l.record),
                Err(why) => {
                    unread += 1;
                    said.push(format!("run {} does not verify: {why}", Digest(act.run.0)));
                }
            }
        }
        let mut hosts = cfg.hosts;
        if cfg.app.is_some() {
            hosts.serve_a_page();
        }
        let edge = Edge {
            gate,
            hosts,
            root,
            runs: RwLock::new(runs),
            acts: Mutex::new(acts),
            entries: RwLock::new(entries),
            unread,
            facts,
            loads: Arc::new(Semaphore::new(MAX_LOADS)),
            streams: Places::new("streams", MAX_STREAMS_EACH, MAX_STREAMS),
            replays: Places::new("replays", MAX_REPLAYS_EACH, MAX_REPLAYS),
            library: cfg.library,
            app: cfg.app,
            started: Places::new("runs", MAX_STARTED_EACH, MAX_STARTED),
            seated: Places::new("seat acts", MAX_SEATED_EACH, MAX_SEATED),
            live: Mutex::default(),
            ended: Condvar::new(),
        };
        Ok((edge, said))
    }

    pub fn gate(&self) -> &Gate<Class> {
        &self.gate
    }

    pub fn runs(&self) -> usize {
        self.all().len()
    }

    /// The plans a run can be started of.
    pub fn plans(&self) -> usize {
        self.library.as_ref().map_or(0, |l| l.rows().len())
    }

    /// The digest of the page it serves.
    pub fn app(&self) -> Option<Digest> {
        self.app.as_ref().map(|a| a.digest)
    }

    fn all(&self) -> std::sync::RwLockReadGuard<'_, Vec<Run>> {
        self.runs.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn acts(&self) -> std::sync::MutexGuard<'_, Acts> {
        self.acts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn live(&self) -> std::sync::MutexGuard<'_, Live> {
        self.live.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts no more runs, asks those under way to close, and waits until
    /// each is ended and written down. Each is held to
    /// [`crate::start::GRACE`], so this ends.
    pub fn end_runs(&self) {
        let mut live = self.live();
        live.stopping = true;
        while live.count > 0 {
            live = self
                .ended
                .wait(live)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Starts no more runs, asks those under way to close, and ends the
    /// streams that follow one: a client asks again from its last event once
    /// an edge serves again.
    pub fn stopping(&self) {
        self.live().stopping = true;
        for run in self.all().iter() {
            if let Stand::Open(o) = &run.stand {
                o.feed.end();
            }
        }
    }

    /// What the thread of a started run does. `n` is the run's place.
    fn see_through(
        &self,
        (n, feed): (usize, &Feed),
        plan: &Plan,
        program: &Path,
        run: &Started,
        task: &str,
    ) {
        let mut follower = Follower::new(self.root.join(RUNS).join(run.folder()), feed);
        let look = || {
            follower.look();
            self.live().stopping
        };
        let keep = self.library.as_ref().map_or(&[][..], Library::keep_out);
        let (how, why) = attend(&self.root, (program, keep), plan, run, task, look);
        drop(follower);
        let mut events = Vec::new();
        let (how, record) = match whole(&self.root, run) {
            Ok((record, unfilled)) => {
                if let Some(why) = why {
                    eprintln!("om-ares: run {} closed, and {why}", run.folder());
                }
                let shown =
                    folder(&self.root, &run.folder()).and_then(|dir| check_against(&dir, &record));
                if let Ok(c) = shown {
                    events = c.log.events;
                }
                if let Some(why) = unfilled {
                    eprintln!(
                        "om-ares: run {} closed and its events log is not finished; the next \
                         edge to start finishes it: {why}",
                        run.folder()
                    );
                }
                (closed_as(&record), Some(record))
            }
            Err(unread) => {
                let why = why.unwrap_or(unread);
                eprintln!(
                    "om-ares: run {} has no closed record, {how:?}: {why}",
                    run.folder()
                );
                (how, None)
            }
        };
        let done = match self.acts().end(run, how) {
            Ok(done) => done,
            // It is shown as under way until the edge starts again, which
            // then writes its end.
            Err(why) => {
                feed.end();
                return eprintln!("om-ares: run {}: {why}", run.folder());
            }
        };
        if let Some(record) = record {
            let mut entries = self.entries.write().unwrap_or_else(PoisonError::into_inner);
            note(&mut entries, n, &record);
        }
        self.runs.write().unwrap_or_else(PoisonError::into_inner)[n] = Run::from(&done);
        // Last: whoever reads the end and asks finds the run closed.
        feed.close(events);
    }

    /// Gives `act` its number, writes it down, and puts it in the seat's queue
    /// of `run`. Its entry's seq and its digest.
    fn put(
        &self,
        run: &Run,
        folder: &str,
        who: (Digest, String),
        mut act: om_coord::SeatAct,
    ) -> Result<(u64, Digest), Failed> {
        let undelivered = |why: String| {
            let detail = self.told(&why);
            Failed::new(StatusCode::SERVICE_UNAVAILABLE, "not_delivered", detail)
        };
        // Held over both, so that the queue and the log have one order.
        let mut acts = self.acts();
        let mut queue = seat::queue(&self.root, folder).map_err(undelivered)?;
        act.seq = queue.next_seq();
        if act.seq > MAX_SEAT_ACTS {
            return Err(Failed::new(
                StatusCode::TOO_MANY_REQUESTS,
                "seat_acts",
                format!("a run takes at most {MAX_SEAT_ACTS} acts on its seat"),
            ));
        }
        let bytes = act.encode().map_err(|e| undelivered(e.to_string()))?;
        let digest = Digest(crate::sha256(&[&bytes]));
        let seq = acts
            .seat(who, run.id, act.seq, digest)
            .map_err(|why| unrecorded(self, why))?;
        queue.write(&act).map_err(|e| {
            undelivered(format!(
                "the act may or may not be in the seat's queue, so look before it is sent \
                 again; {}: {e}",
                named_act(seq, &digest)
            ))
        })?;
        Ok((seq, digest))
    }

    /// `f` where blocking is allowed, one of [`MAX_LOADS`] at a time.
    async fn reading<T: Send + 'static>(
        self: &Arc<Self>,
        f: impl FnOnce(&Edge) -> T + Send + 'static,
    ) -> Result<T, Failed> {
        let place = self.loads.clone().acquire_owned().await;
        self.working(place, f).await
    }

    /// `f` where blocking is allowed. `place` is held by the work and not by
    /// the caller, so one that goes away makes no room.
    async fn working<T: Send + 'static>(
        self: &Arc<Self>,
        place: impl Send + 'static,
        f: impl FnOnce(&Edge) -> T + Send + 'static,
    ) -> Result<T, Failed> {
        let edge = self.clone();
        let work = tokio::task::spawn_blocking(move || {
            let _place = place;
            f(&edge)
        });
        work.await.map_err(|_| {
            Failed::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "reader_panicked",
                "the reader of the run's files panicked; its message is on the edge's stderr",
            )
        })
    }

    /// `why` without the root's place on this machine.
    fn told(&self, why: &str) -> String {
        why.replace(&*self.root.to_string_lossy(), "ARES_ROOT")
    }

    fn unverified(&self, why: &str) -> Failed {
        let detail = self.told(why);
        Failed::new(StatusCode::CONFLICT, "record_does_not_verify", detail)
    }

    fn run_of(&self, id: Option<&str>) -> Result<Run, Failed> {
        let id: Option<RunId> = id.and_then(hex_id);
        id.and_then(|id| self.all().iter().find(|r| r.id == id).cloned())
            .ok_or_else(|| {
                Failed::new(
                    StatusCode::NOT_FOUND,
                    "no_such_run",
                    "no run of that id here",
                )
            })
    }

    /// A person can act on `run` now, or once its coordinator is there.
    fn has_seat(&self, run: &Run) -> bool {
        matches!(run.stand, Stand::Open(_)) && self.of_plan(run, |p| p.seat)
    }

    /// What the plan `run` was started of says; a plan that is not there says
    /// no.
    fn of_plan(&self, run: &Run, says: impl Fn(&Plan) -> bool) -> bool {
        let plan = run.library.as_ref().zip(self.library.as_ref());
        plan.is_some_and(|(d, l)| l.plan(d).is_some_and(says))
    }

    async fn loaded(self: &Arc<Self>, act: Added) -> Result<Loaded, Failed> {
        self.reading(move |edge| load(&edge.root, &act).map_err(|why| edge.unverified(&why)))
            .await?
    }
}

/// By what an act whose fate is not known is found again.
fn named_act(seq: u64, digest: &Digest) -> String {
    format!("it is entry {seq} of the edge's log, and its events will name it {digest}")
}

fn closed_as(record: &Record) -> How {
    How::Closed {
        head: record.head,
        plan: record.plan,
    }
}

/// 64 lowercase hex digits and nothing else. The length first: nothing JSON
/// would unescape comes through.
fn hex_id<T: View>(text: &str) -> Option<T> {
    if text.len() != 64 {
        return None;
    }
    from_json(format!("\"{text}\"").as_bytes()).ok()
}

/// An answer that is not what was asked for.
#[derive(Debug)]
struct Failed {
    status: StatusCode,
    code: &'static str,
    hole: Option<&'static str>,
    detail: String,
    headers: Vec<(HeaderName, HeaderValue)>,
}

impl Failed {
    fn new(status: StatusCode, code: &'static str, detail: impl Into<String>) -> Failed {
        Failed {
            status,
            code,
            hole: None,
            detail: detail.into(),
            headers: Vec::new(),
        }
    }

    fn with(mut self, name: HeaderName, value: &'static str) -> Failed {
        self.headers.push((name, HeaderValue::from_static(value)));
        self
    }

    fn hole(mut self, hole: &'static str) -> Failed {
        self.hole = Some(hole);
        self
    }
}

impl From<Denied> for Failed {
    fn from(d: Denied) -> Failed {
        Failed {
            headers: d.headers,
            ..Failed::new(d.status, d.code, d.detail)
        }
    }
}

impl From<Failed> for Response<Answer> {
    fn from(f: Failed) -> Response<Answer> {
        let mut resp = json(&EdgeError {
            status: f.status.as_u16(),
            code: f.code.into(),
            hole: f.hole.map(Into::into),
            detail: f.detail,
        });
        *resp.status_mut() = f.status;
        resp.headers_mut().extend(f.headers);
        resp
    }
}

fn json<T: View>(v: &T) -> Response<Answer> {
    let mut resp = Response::new(Answer::Whole(to_json(v).into()));
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=utf-8"),
    );
    resp
}

/// The page `GET /v1/runs` is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Page {
    after: Option<RunId>,
    limit: usize,
}

/// The query of a request: `after` and `limit`, each once, on the list of
/// runs, and none anywhere else. What was sent is not repeated, because a
/// token a person put there would be.
fn page(named: Named<'_>, query: Option<&str>) -> Result<Page, Failed> {
    let no = |why: &str| Err(Failed::new(StatusCode::BAD_REQUEST, "query", why));
    let mut page = Page {
        after: None,
        limit: MAX_RUNS_PAGE as usize,
    };
    let Some(query) = query else {
        return Ok(page);
    };
    if !matches!(named, Named::Route(i, _) if (ROUTES[i].0, ROUTES[i].1) == (Method::Get, "/v1/runs"))
    {
        return no(
            "this route takes no query; a credential goes in the Authorization header alone",
        );
    }
    let mut limit = None;
    for pair in query.split('&') {
        match pair.split_once('=') {
            Some(("after", id)) if page.after.is_none() => match hex_id(id) {
                Some(id) => page.after = Some(id),
                None => return no("after is a run's id, 64 lowercase hex digits"),
            },
            Some(("limit", n)) if limit.is_none() => {
                let plain = n.bytes().all(|b| b.is_ascii_digit()) && !n.starts_with('0');
                match n.parse::<u32>() {
                    Ok(n) if plain && n <= MAX_RUNS_PAGE => limit = Some(n as usize),
                    _ => return no("limit is a number from 1 to 100"),
                }
            }
            _ => return no("the list of runs takes after and limit, each once, and nothing else"),
        }
    }
    page.limit = limit.unwrap_or(page.limit);
    Ok(page)
}

/// The state of a run with no whole record.
fn unclosed(root: &Path, stand: &Stand) -> RunState {
    let hole = |word: &str| RunState::Failed { hole: word.into() };
    match stand {
        Stand::Open(o) => {
            let dir = root.join(RUNS).join(&o.folder);
            match ["plan.bin", "coord/coord.log"]
                .iter()
                .any(|f| dir.join(f).exists())
            {
                true => RunState::Running,
                false => RunState::Starting,
            }
        }
        Stand::Not(How::Wall) => RunState::Stopped { by: StopBy::Wall },
        Stand::Not(How::EdgeStopped) => RunState::Stopped { by: StopBy::Edge },
        Stand::Not(How::NotStarted) => hole("not_started"),
        Stand::Not(How::NotClosed | How::Closed { .. }) | Stand::Whole(_) => hole("not_closed"),
    }
}

fn closed(l: &Loaded) -> RunState {
    RunState::Closed {
        head: l.record.head,
        outcome: l.record.outcome.clone(),
    }
}

/// One request the gate let in.
async fn answer<B: Body>(
    edge: &Arc<Edge>,
    named: Named<'_>,
    page: Page,
    req: Admitted<Class, Request<B>>,
) -> Result<Response<Answer>, Failed> {
    let of = &req;
    let (route, var) = match named {
        Named::Route(i, var) => (&ROUTES[i], var),
        Named::OtherMethod(allow) => {
            return Err(Failed::new(
                StatusCode::METHOD_NOT_ALLOWED,
                "method",
                "the path is served, and not for this method",
            )
            .with(ALLOW, allow))
        }
        Named::Nothing => {
            return Err(Failed::new(
                StatusCode::NOT_FOUND,
                "no_such_route",
                "GET /v1/edge lists every route",
            ))
        }
    };
    match (route.0, route.1) {
        (Method::Get, "/healthz") => Ok(Response::new(Answer::Empty)),
        (Method::Get, "/v1/edge") => Ok(json(&EdgeInfo {
            version: env!("CARGO_PKG_VERSION").into(),
            routes: rows(),
            limits: limits(),
            plans: edge.library.as_ref().map(Library::rows).unwrap_or_default(),
            app: edge.app(),
        })),
        (Method::Get, "/") => page_file(edge, INDEX),
        (Method::Get, "/app/{file}") => page_file(edge, var.unwrap_or_default()),
        (Method::Get, "/v1/runs") => list(edge, page).await,
        (Method::Post, "/v1/runs") => started(edge, req).await,
        (Method::Get, "/v1/runs/{run}") => status(edge, var).await,
        (Method::Get, "/v1/runs/{run}/events") => events(edge, var, of).await,
        (Method::Get, "/v1/receipts/{digest}") => receipt(edge, var).await,
        (Method::Post, "/v1/runs/{run}/replay") => replayed(edge, var, of).await,
        (Method::Post, "/v1/runs/{run}/seat") => {
            let id = var.map(String::from);
            seated(edge, id, req).await
        }
        (Method::Get, "/v1/facts") => match &edge.facts {
            Some(sheet) => Ok(json(sheet)),
            None => Err(Failed::new(
                StatusCode::NOT_FOUND,
                "no_facts",
                "the edge was started without --facts FILE (scripts/release/facts.sh makes it)",
            )
            .hole(HOLE_FACTS)),
        },
        // A row of the table with no arm here says so by its name.
        (method, path) => Err(Failed::new(
            StatusCode::NOT_IMPLEMENTED,
            "not_built",
            format!(
                "{} {path} is in the route table and not built",
                method.word()
            ),
        )),
    }
}

/// A file of the page, with what the browser is to hold it to.
fn page_file(edge: &Edge, name: &str) -> Result<Response<Answer>, Failed> {
    let none = |code, detail: &str| Failed::new(StatusCode::NOT_FOUND, code, detail);
    let Some(app) = &edge.app else {
        return Err(none(
            "no_app",
            "the edge was started without --app DIR and serves no page",
        ));
    };
    let Some(File { media, bytes, .. }) = app.file(name) else {
        return Err(none("no_such_file", "the page has no file of that name"));
    };
    let mut resp = Response::new(Answer::Whole(bytes.clone()));
    let h = resp.headers_mut();
    for (name, value) in [
        (CONTENT_TYPE, *media),
        (CONTENT_SECURITY_POLICY, PAGE_POLICY),
        (REFERRER_POLICY, "no-referrer"),
        (
            HeaderName::from_static("cross-origin-opener-policy"),
            "same-origin",
        ),
    ] {
        h.insert(name, HeaderValue::from_static(value));
    }
    Ok(resp)
}

async fn list(edge: &Arc<Edge>, page: Page) -> Result<Response<Answer>, Failed> {
    let all = edge.all().clone();
    let from = match page.after {
        None => 0,
        Some(id) => match all.iter().position(|r| r.id == id) {
            Some(i) => i + 1,
            None => {
                return Err(Failed::new(
                    StatusCode::BAD_REQUEST,
                    "query",
                    "after names no run that is here",
                ))
            }
        },
    };
    let to = all.len().min(from + page.limit);
    let more = to < all.len();
    let runs = edge
        .reading(move |edge| {
            let one = |run: &Run| {
                let state = match &run.stand {
                    Stand::Whole(act) => match load(&edge.root, act) {
                        Ok(l) => closed(&l),
                        Err(_) => RunState::Failed {
                            hole: "record_does_not_verify".into(),
                        },
                    },
                    other => unclosed(&edge.root, other),
                };
                run.summary(state)
            };
            all[from..to].iter().map(one).collect::<Vec<_>>()
        })
        .await?;
    let next = more.then(|| runs.last().map(|r| r.id)).flatten();
    Ok(json(&RunList { runs, next }))
}

async fn status(edge: &Arc<Edge>, id: Option<&str>) -> Result<Response<Answer>, Failed> {
    let run = edge.run_of(id)?;
    let Stand::Whole(act) = &run.stand else {
        let status = edge.reading(move |edge| under_way(edge, &run)).await??;
        return Ok(json(&status));
    };
    let l = edge.loaded(act.clone()).await?;
    Ok(json(&RunStatus {
        summary: run.summary(closed(&l)),
        events_head: l.events.last().map_or(0, |e| e.seq),
        agents: l.record.agents,
        // A run that has closed reads no seat queue.
        seat: false,
        proposals: Vec::new(),
        nudges: Vec::new(),
    }))
}

/// The status of a run with no whole record: where it is, and of one with a
/// coordinator the agents its chain names, verified as far as it is written.
fn under_way(edge: &Edge, run: &Run) -> Result<RunStatus, Failed> {
    let no = |why: String| edge.unverified(&why);
    let seat = edge.has_seat(run);
    let (mut log, mut events_head) = (None, 0);
    let (mut proposals, mut nudges) = Default::default();
    if let Stand::Open(o) = &run.stand {
        log = seat::journal(&edge.root, &o.folder).map_err(no)?;
        events_head = o.feed.head();
        if let (true, Some(log)) = (seat, &log) {
            (proposals, nudges) = seat::asks(&edge.root, &o.folder, log).map_err(no)?;
        }
    }
    Ok(RunStatus {
        summary: run.summary(unclosed(&edge.root, &run.stand)),
        events_head,
        agents: log.as_ref().map(seat::agents).unwrap_or_default(),
        seat,
        proposals,
        nudges,
    })
}

/// Whom the gate let in. The table gives every route that asks this a class
/// that is not public, and there the gate names one.
fn caller<B>(req: &Admitted<Class, Request<B>>) -> Result<&Principal, Failed> {
    req.principal().ok_or_else(|| {
        Failed::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "no_principal",
            "a request came past the gate with no principal",
        )
    })
}

async fn events<B>(
    edge: &Arc<Edge>,
    id: Option<&str>,
    req: &Admitted<Class, Request<B>>,
) -> Result<Response<Answer>, Failed> {
    let run = edge.run_of(id)?;
    let live = match &run.stand {
        Stand::Open(_) if !edge.of_plan(&run, |p| p.coordinated) => {
            return Err(Failed::new(
                StatusCode::CONFLICT,
                "not_closed",
                "a run without a coordinator writes its record when it closes, and is shown \
                 then; one of a coordinated plan, of one slice too, can be followed",
            )
            .hole(HOLE_LIVE))
        }
        // Followed from its start: a stream that is open waits for the first.
        Stand::Open(o) => Some(o.feed.clone()),
        _ => None,
    };
    let act = live.is_none().then(|| run.whole()).transpose()?;
    let place = edge.streams.take(caller(req)?.credential().digest().0)?;
    let not_an_event = || {
        Failed::new(
            StatusCode::BAD_REQUEST,
            "last_event_id",
            "Last-Event-ID is not the seq of an event of this run",
        )
    };
    let last = match field(req.request(), "last-event-id") {
        Field::Absent => None,
        Field::One(v) => Some(std::str::from_utf8(v).map_err(|_| not_an_event())?),
        Field::Many => return Err(not_an_event()),
    };
    let mut all = match (&live, act) {
        (Some(feed), _) => feed.events(),
        (None, Some(act)) => edge.loaded(act).await?.events,
        (None, None) => Vec::new(),
    };
    let next = all.len() - after(&all, last).map_err(|_| not_an_event())?.len();
    let mut resp = Response::new(match live {
        Some(feed) => Answer::Live {
            rest: feed.follow(next),
            _place: place,
        },
        None => Answer::Events {
            rest: all.split_off(next).into_iter(),
            _place: place,
        },
    });
    let h = resp.headers_mut();
    for (name, value) in [
        (CONTENT_TYPE, "text/event-stream; charset=utf-8"),
        // Asked of what stands between here and the client: pass each event
        // on as it comes.
        (CACHE_CONTROL, "no-store, no-transform"),
        (HeaderName::from_static("x-accel-buffering"), "no"),
    ] {
        h.insert(name, HeaderValue::from_static(value));
    }
    Ok(resp)
}

/// Replays a run and writes down that it was, then answers. The work goes on
/// when the caller goes away, and is written down all the same.
async fn replayed<B: Body>(
    edge: &Arc<Edge>,
    id: Option<&str>,
    req: &Admitted<Class, Request<B>>,
) -> Result<Response<Answer>, Failed> {
    let run = edge.run_of(id)?;
    let who = caller(req)?;
    let (name, principal) = (who.name().to_string(), who.credential().digest().0);
    if who.role() != Role::Owner && run.principal.0 != principal {
        return Err(Failed::new(
            StatusCode::FORBIDDEN,
            "not_your_run",
            "an operator replays the runs added or started under its own credential, an owner any",
        ));
    }
    if !req.request().body().is_end_stream() {
        return Err(Failed::new(
            StatusCode::BAD_REQUEST,
            "body",
            "this route takes no body",
        ));
    }
    let act = run.whole()?;
    let place = edge.replays.take(principal)?;
    edge.working(place, move |edge| {
        // Asked before the work: a log that takes no entry gives no verdict.
        edge.acts().next().map_err(|why| unrecorded(edge, why))?;
        let mut legs = replay(&edge.root, &act);
        for leg in &mut legs {
            leg.first_fault = leg.first_fault.take().map(|why| edge.told(&why));
        }
        let mut acts = edge.acts();
        let seq = acts.next().map_err(|why| unrecorded(edge, why))?;
        let view = ReplayVerdict {
            run: act.run,
            verdict: verdict(&legs),
            legs,
            edge_seq: seq,
        };
        let done = Replayed {
            seq,
            principal: Digest(principal),
            name,
            run: act.run,
            verdict: view.verdict,
            answer: Digest(crate::sha256(&[&to_json(&view)])),
        };
        acts.replayed(done).map_err(|why| unrecorded(edge, why))?;
        Ok(json(&view))
    })
    .await?
}

fn unrecorded(edge: &Edge, why: String) -> Failed {
    let detail = edge.told(&why);
    Failed::new(StatusCode::SERVICE_UNAVAILABLE, "not_recorded", detail)
}

/// The request's body was read to its end.
#[derive(Clone, Copy)]
struct BodyRead;

/// The body of a request that has one: JSON as it is, of at most
/// [`MAX_BODY_BYTES`], within [`BODY_TIME`].
async fn body_of<B: Body>(req: Request<B>) -> Result<Vec<u8>, Failed> {
    let media = || {
        Failed::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "media_type",
            "the body is application/json, said so once, and in no content coding",
        )
    };
    match field(&req, "content-type") {
        Field::One(v) => {
            let named = v.split(|&b| b == b';').next().unwrap_or(b"").trim_ascii();
            if !named.eq_ignore_ascii_case(b"application/json") {
                return Err(media());
            }
        }
        _ => return Err(media()),
    }
    if req.headers().contains_key(CONTENT_ENCODING) {
        return Err(media());
    }
    let too_large = || {
        Failed::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "body",
            format!("a request body is at most {MAX_BODY_BYTES} bytes"),
        )
    };
    let mut body = std::pin::pin!(req.into_body());
    if body.size_hint().lower() > MAX_BODY_BYTES as u64 {
        return Err(too_large());
    }
    let read = async {
        let mut held: Vec<u8> = Vec::new();
        while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
            let broken = |_| {
                Failed::new(
                    StatusCode::BAD_REQUEST,
                    "body",
                    "the connection failed before the body's end",
                )
            };
            let Ok(mut data) = frame.map_err(broken)?.into_data() else {
                continue;
            };
            if held.len() + data.remaining() > MAX_BODY_BYTES {
                return Err(too_large());
            }
            while data.has_remaining() {
                let n = data.chunk().len();
                held.extend_from_slice(data.chunk());
                data.advance(n);
            }
        }
        Ok(held)
    };
    tokio::time::timeout(BODY_TIME, read)
        .await
        .unwrap_or_else(|_| {
            Err(Failed::new(
                StatusCode::REQUEST_TIMEOUT,
                "body",
                format!("the body did not come within {BODY_TIME:?}"),
            ))
        })
}

/// Starts a run of a plan of the library: its entry, then its thread, then
/// the answer. The caller gives a plan's digest and a task; nothing of who it
/// is reaches the run.
async fn started<B: Body>(
    edge: &Arc<Edge>,
    req: Admitted<Class, Request<B>>,
) -> Result<Response<Answer>, Failed> {
    let who = caller(&req)?;
    let (name, principal) = (who.name().to_string(), who.credential().digest().0);
    let no_plan = |code, detail: &str| Failed::new(StatusCode::NOT_FOUND, code, detail);
    let Some(library) = &edge.library else {
        return Err(no_plan(
            "no_plans",
            "the edge was started without --plans DIR and starts no runs",
        ));
    };
    let body = body_of(req.into_request()).await?;
    let bad = |detail: String| Failed::new(StatusCode::BAD_REQUEST, "body", detail);
    let ask: StartRun = from_json(&body).map_err(|e| bad(e.to_string()))?;
    let Some(plan) = library.plan(&ask.plan).cloned() else {
        return Err(no_plan(
            "no_such_plan",
            "the plan library has no plan of that digest; GET /v1/edge lists them",
        ));
    };
    if ask.seat != plan.seat {
        return Err(bad(format!(
            "body.seat: a run of this plan has {} seat, and the request says otherwise",
            if plan.seat { "a" } else { "no" }
        )));
    }
    let place = edge.started.take(principal)?;
    let edge = edge.clone();
    let made = edge.clone();
    // The place goes on to the run: it is the run that is counted.
    let run = made.working((), move |_| {
        let new = NewStart {
            principal: Digest(principal),
            name,
            library: plan.digest,
            request: Digest(crate::sha256(&[&body])),
            program: Digest([0; 32]),
        };
        begin(edge, place, plan, new, ask.task)
    });
    let status = under_way(&made, &run.await??)?;
    let mut resp = json(&status);
    *resp.status_mut() = StatusCode::ACCEPTED;
    resp.extensions_mut().insert(BodyRead);
    Ok(resp)
}

/// Counts a run out again, whatever became of its thread.
struct Counted(Arc<Edge>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.live().count -= 1;
        self.0.ended.notify_all();
    }
}

/// Ends the streams of a run that nobody reads any more.
struct Ends(Arc<Feed>);

impl Drop for Ends {
    fn drop(&mut self) {
        self.0.end();
    }
}

fn begin(
    edge: Arc<Edge>,
    place: Place,
    plan: Plan,
    new: NewStart,
    task: String,
) -> Result<Run, Failed> {
    let unavailable =
        |code, detail: String| Failed::new(StatusCode::SERVICE_UNAVAILABLE, code, detail);
    let library = edge.library.as_ref().expect("the plan is out of it");
    let (program, program_digest) = library.program().map_err(|why| {
        eprintln!("om-ares: {why}");
        unavailable(
            "program_changed",
            "the program that runs a plan is not the one the edge was started with".into(),
        )
    })?;
    let program = program.to_path_buf();
    let counted = {
        let mut live = edge.live();
        if live.stopping {
            return Err(unavailable("stopping", "the edge is being stopped".into()));
        }
        live.count += 1;
        Counted(edge.clone())
    };
    let new = NewStart {
        program: program_digest,
        ..new
    };
    // The log is held until the run has its place, so that both have one
    // order.
    let (act, run, n, feed) = {
        let mut acts = edge.acts();
        let act = acts.start(new).map_err(|why| unrecorded(&edge, why))?;
        let run = Run::from(&act);
        let Stand::Open(o) = &run.stand else {
            unreachable!("a run that was just written down has no end")
        };
        let feed = o.feed.clone();
        let mut runs = edge.runs.write().unwrap_or_else(PoisonError::into_inner);
        runs.push(run.clone());
        (act, run, runs.len() - 1, feed)
    };
    // Told to stop meanwhile, `stopping` may have looked before it was there.
    if edge.live().stopping {
        feed.end();
    }
    let thread = std::thread::Builder::new().name("om-ares run".into());
    let folder = act.folder();
    // With the thread, whether it ends, panics or is never there.
    let ends = Ends(feed);
    let spawned = thread.spawn(move || {
        let _held = (place, &counted);
        counted
            .0
            .see_through((n, &ends.0), &plan, &program, &act, &task);
    });
    if let Err(e) = spawned {
        // It stands as under way until the next start settles it.
        eprintln!("om-ares: run {folder}: cannot start its thread: {e}");
        return Err(unavailable(
            "no_thread",
            "the system gave no thread for the run".into(),
        ));
    }
    Ok(run)
}

/// A person's act on the seat of a run under way: its entry in `edge.log`,
/// then its place in the seat's queue, then the coordinator's word on it.
async fn seated<B: Body>(
    edge: &Arc<Edge>,
    id: Option<String>,
    req: Admitted<Class, Request<B>>,
) -> Result<Response<Answer>, Failed> {
    let run = edge.run_of(id.as_deref())?;
    let who = caller(&req)?;
    let (name, principal) = (who.name().to_string(), who.credential().digest().0);
    if who.role() != Role::Owner && run.principal.0 != principal {
        return Err(Failed::new(
            StatusCode::FORBIDDEN,
            "not_your_run",
            "an operator acts on the runs it started, an owner on any",
        ));
    }
    let body = body_of(req.into_request()).await?;
    let bad = |detail: String| Failed::new(StatusCode::BAD_REQUEST, "body", detail);
    let ask: SeatAct = from_json(&body).map_err(|e| bad(e.to_string()))?;
    // Every rule of the act but its number, which it gets below.
    let act = seat::act(&ask, principal, 1).map_err(bad)?;
    let conflict = |code, detail: &str| Failed::new(StatusCode::CONFLICT, code, detail);
    let over = "the run is not under way, so nothing of it can be asked for";
    let Stand::Open(UnderWay { folder, .. }) = run.stand.clone() else {
        return Err(conflict("not_under_way", over));
    };
    if !edge.has_seat(&run) {
        return Err(conflict("seat_off", "the run's plan has no seat"));
    }
    let place = edge.seated.take(principal)?;
    let done = edge.working(place, move |edge| {
        let unverified = |why: String| edge.unverified(&why);
        let Some(log) = seat::journal(&edge.root, &folder).map_err(unverified)? else {
            return Err(conflict(
                "starting",
                "the run's coordinator is not there yet; ask again",
            ));
        };
        let known = seat::agents(&log);
        if !known.iter().any(|a| a.name.as_bytes() == act.agent) {
            return Err(Failed::new(
                StatusCode::NOT_FOUND,
                "no_such_agent",
                "the run has no agent of that name; GET /v1/runs/{run} lists them",
            ));
        }
        let (edge_seq, digest) = edge.put(&run, &folder, (Digest(principal), name), act)?;
        // It is written down and queued: whatever is not known from here on is
        // not an act that was refused.
        let unknown = |why: String| {
            let name = named_act(edge_seq, &digest);
            Failed::new(
                StatusCode::GATEWAY_TIMEOUT,
                "not_taken",
                format!(
                    "the act is in the seat's queue, and {why}; the coordinator may still take \
                     it, so do not send it again: {name}"
                ),
            )
        };
        let taken =
            seat::taken(&edge.root, &folder, &digest, seat::TAKEN_WITHIN).map_err(|why| {
                unknown(format!(
                    "the coordinator's chain does not read: {}",
                    edge.told(&why)
                ))
            })?;
        match taken {
            Taken::Sent { entry, message } => Ok(SeatReceipt {
                edge_seq,
                message,
                coord_entry: entry,
            }),
            Taken::Refused(why) => Err(conflict("seat_refused", seat::refusal(why))),
            Taken::Closed => Err(conflict(
                "not_under_way",
                "the run's coordinator closed before it took the act; nothing was sent",
            )),
            Taken::NotYet => Err(unknown(format!(
                "the coordinator did not take it within {:?}",
                seat::TAKEN_WITHIN
            ))),
        }
    });
    let mut resp = json(&done.await??);
    resp.extensions_mut().insert(BodyRead);
    Ok(resp)
}

async fn receipt(edge: &Arc<Edge>, id: Option<&str>) -> Result<Response<Answer>, Failed> {
    let none = || {
        let detail = match edge.unread {
            0 => "no run here has an entry of that digest".to_string(),
            n => format!(
                "no run that verified when the edge started has an entry of that digest ({n} did not)"
            ),
        };
        Failed::new(StatusCode::NOT_FOUND, "no_such_receipt", detail)
    };
    let digest: Digest = id.and_then(hex_id).ok_or_else(none)?;
    let found = {
        let entries = edge.entries.read().unwrap_or_else(PoisonError::into_inner);
        entries.get(&digest.0).copied()
    };
    let (r, c, i) = found.ok_or_else(none)?;
    let act = edge.all()[r].whole()?;
    let run = act.run;
    let mut record = edge.loaded(act).await?.record;
    let (log, mut chain): (LogName, Vec<Digest>) = record.chains.swap_remove(c);
    // The place was found when the run was first read. What an agent without a
    // head of its own wrote after the coordinator's last read can be cut since.
    if chain.get(i) != Some(&digest) {
        return Err(Failed::new(
            StatusCode::CONFLICT,
            "record_does_not_verify",
            "the entry no longer stands where it was when the run was first read",
        ));
    }
    let path = chain.split_off(i);
    Ok(json(&ReceiptView {
        digest,
        run,
        log,
        place: i as u64,
        head: *path.last().unwrap_or(&digest),
        path,
    }))
}

async fn route(edge: Arc<Edge>, req: Request<Incoming>) -> Result<Response<Answer>, Infallible> {
    let framing = Framing::of(&req);
    let mut resp = served(&edge, req).await.unwrap_or_else(Response::from);
    let h = resp.headers_mut();
    h.entry(CACHE_CONTROL)
        .or_insert(HeaderValue::from_static("no-store"));
    h.insert(X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    // Every answer has the page's origin, so none may be read as a page or
    // by another site.
    h.entry(CONTENT_SECURITY_POLICY)
        .or_insert(HeaderValue::from_static(POLICY));
    h.insert(
        HeaderName::from_static("cross-origin-resource-policy"),
        HeaderValue::from_static("same-origin"),
    );
    let read = resp.extensions_mut().remove::<BodyRead>().is_some();
    Ok(framing.finish(resp, read))
}

async fn served<B: Body>(edge: &Arc<Edge>, req: Request<B>) -> Result<Response<Answer>, Failed> {
    meant_for_us(&req, &edge.hosts, false)?;
    let uri = req.uri().clone();
    let named = named(req.method(), uri.path());
    let page = page(named, uri.query())?;
    let req = admit(&edge.gate, class_of(named), req).map_err(|d| *d)?;
    let decision = req.decision();
    let mut resp = answer(edge, named, page, req)
        .await
        .unwrap_or_else(Response::from);
    if let Some((seq, _)) = decision {
        resp.headers_mut().insert(AUTH_SEQ, HeaderValue::from(seq));
    }
    Ok(resp)
}

/// Serves until `shutdown` resolves, then lets open answers finish for up to
/// [`DRAIN`]. The address must be loopback: this listener speaks clear text.
pub async fn serve(
    listener: TcpListener,
    edge: Arc<Edge>,
    shutdown: impl Future<Output = ()>,
) -> Result<(), String> {
    let at = listener.local_addr().map_err(|e| e.to_string())?;
    if !at.ip().is_loopback() {
        return Err(format!("{at} is not a loopback address"));
    }
    let limits = EdgeLimits::STATED;
    limits.check(0).map_err(|e| e.to_string())?;
    let mut builder = Builder::new(TokioExecutor::new());
    limits.apply(&mut builder);
    let graceful = GracefulShutdown::new();
    accept(
        listener,
        limits.max_connections,
        "om-ares",
        shutdown,
        |stream, place| {
            let edge = edge.clone();
            let service = service_fn(move |req| route(edge.clone(), req));
            let conn = builder.serve_connection(TokioIo::new(stream), service);
            let conn = graceful.watch(conn.into_owned());
            tokio::spawn(async move {
                // A connection error is the peer's problem.
                let _ = conn.await;
                drop(place);
            });
        },
    )
    .await;
    edge.stopping();
    tokio::time::timeout(DRAIN, graceful.shutdown())
        .await
        .map_err(|_| format!("connections were still open {DRAIN:?} after the stop"))
}

#[cfg(test)]
mod tests;
