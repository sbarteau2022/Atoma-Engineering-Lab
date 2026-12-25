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
//! Every answer but a stream is one JSON view type. A run is read from its
//! folder and verified for every request ([`crate::root::load`]), at most
//! [`MAX_LOADS`] at once; one that does not verify is 409 and is never
//! shown. Of the routes that act, a replay is built ([`crate::replay`]): it
//! stands in `edge.log` before its verdict is sent, and a verdict that could
//! not be written down is not given. The others answer 501 with their hole.
//!
//! Provenance: written in this repository (packet EDGE-2, 2026-12-25). No
//! source file is carried.

use std::collections::HashMap;
use std::convert::Infallible;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::header::{
    HeaderName, HeaderValue, ALLOW, CACHE_CONTROL, CONTENT_TYPE, RETRY_AFTER,
    X_CONTENT_TYPE_OPTIONS,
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
use om_gate::{Admitted, Gate, Principal, Role, Route};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

use crate::acts::{Acts, Added, Replayed};
use crate::events::after;
use crate::replay::{replay, verdict};
use crate::root::{load, Loaded, EDGE_LOG};
use crate::routes::{limits, rows, MAX_RUNS_PAGE};
use crate::view::{
    from_json, to_json, Digest, EdgeError, EdgeInfo, FactsSheet, LogName, Method, ReceiptView,
    ReplayVerdict, RunEvent, RunId, RunList, RunState, RunStatus, RunSummary, View,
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
/// How long open answers may take to finish once the edge is told to stop.
pub const DRAIN: Duration = Duration::from_secs(5);
/// The routes that act and are not built: start and seat.
const HOLE_ACTS: &str = "H-EDGE-ACTS-01";
const HOLE_FACTS: &str = "H-FACTS-01";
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

/// An answer's body: one JSON document, or a run's events one by one.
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
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        let this = self.get_mut();
        let next = match this {
            Answer::Empty => None,
            Answer::Whole(b) => Some(std::mem::take(b)),
            Answer::Events { rest, .. } => rest.next().as_ref().map(sse),
        };
        if !matches!(this, Answer::Events { .. }) || next.is_none() {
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
            Answer::Events { .. } => SizeHint::default(),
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
    pub root: PathBuf,
    pub gate: Gate<Class>,
    pub hosts: HostPolicy,
    /// The file `scripts/release/facts.sh` wrote.
    pub facts: Option<PathBuf>,
}

/// The edge's state: the root it serves, whose `edge.log` it holds against
/// every other writer.
pub struct Edge {
    gate: Gate<Class>,
    hosts: HostPolicy,
    root: PathBuf,
    /// The runs, as `acts` had them at the start: none is added while this
    /// holds the log.
    runs: Vec<Added>,
    acts: Mutex<Acts>,
    /// Where an entry of that digest stands: the run's place in `runs`, the
    /// chain's in its record, the entry's in the chain.
    entries: HashMap<[u8; 32], (usize, usize, usize)>,
    /// Runs that did not verify at the start, so `entries` has none of
    /// theirs.
    unread: usize,
    facts: Option<FactsSheet>,
    loads: Arc<Semaphore>,
    streams: Places,
    replays: Places,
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
    /// Reads and verifies every run of the root once. A run that does not
    /// verify does not stop the edge: it is named in what is returned beside
    /// it, listed as failed, and answered 409.
    pub fn open(cfg: Config) -> Result<(Edge, Vec<String>), String> {
        om_private::keep(&cfg.root)?;
        let root = std::fs::canonicalize(&cfg.root)
            .map_err(|e| format!("--root {}: {e}", cfg.root.display()))?;
        if cfg.gate.path().parent().is_some_and(|p| {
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
        let acts = Acts::open(&root.join(EDGE_LOG))?;
        let mut said = Vec::new();
        if acts.torn() > 0 {
            said.push(format!(
                "{EDGE_LOG} ended in {} bytes of an entry that was not finished; they were cut",
                acts.torn()
            ));
        }
        let runs = acts.added().to_vec();
        let mut entries = HashMap::new();
        let mut unread = 0;
        for (r, act) in runs.iter().enumerate() {
            match load(&root, act) {
                Ok(l) => {
                    for (c, (_, chain)) in l.record.chains.iter().enumerate() {
                        for (i, d) in chain.iter().enumerate() {
                            // Two runs of one opening share its entries: the
                            // first added answers.
                            entries.entry(d.0).or_insert((r, c, i));
                        }
                    }
                }
                Err(why) => {
                    unread += 1;
                    said.push(format!("run {} does not verify: {why}", Digest(act.run.0)));
                }
            }
        }
        let edge = Edge {
            gate: cfg.gate,
            hosts: cfg.hosts,
            root,
            runs,
            acts: Mutex::new(acts),
            entries,
            unread,
            facts,
            loads: Arc::new(Semaphore::new(MAX_LOADS)),
            streams: Places::new("streams", MAX_STREAMS_EACH, MAX_STREAMS),
            replays: Places::new("replays", MAX_REPLAYS_EACH, MAX_REPLAYS),
        };
        Ok((edge, said))
    }

    pub fn gate(&self) -> &Gate<Class> {
        &self.gate
    }

    pub fn runs(&self) -> usize {
        self.runs.len()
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

    fn act_of(&self, id: Option<&str>) -> Result<Added, Failed> {
        let id: Option<RunId> = id.and_then(hex_id);
        id.and_then(|id| self.runs.iter().find(|a| a.run == id))
            .cloned()
            .ok_or_else(|| {
                Failed::new(
                    StatusCode::NOT_FOUND,
                    "no_such_run",
                    "no run of that id here",
                )
            })
    }

    async fn loaded(self: &Arc<Self>, act: Added) -> Result<Loaded, Failed> {
        self.reading(move |edge| load(&edge.root, &act).map_err(|why| edge.unverified(&why)))
            .await?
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

fn summary(act: &Added, state: RunState) -> RunSummary {
    RunSummary {
        id: act.run,
        plan: act.plan,
        started_by: act.name.clone(),
        started_seq: act.seq,
        state,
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
    req: &Admitted<Class, Request<B>>,
) -> Result<Response<Answer>, Failed> {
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
        })),
        (Method::Get, "/v1/runs") => list(edge, page).await,
        (Method::Get, "/v1/runs/{run}") => status(edge, var).await,
        (Method::Get, "/v1/runs/{run}/events") => events(edge, var, req).await,
        (Method::Get, "/v1/receipts/{digest}") => receipt(edge, var).await,
        (Method::Post, "/v1/runs/{run}/replay") => replayed(edge, var, req).await,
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
        )
        .hole(HOLE_ACTS)),
    }
}

async fn list(edge: &Arc<Edge>, page: Page) -> Result<Response<Answer>, Failed> {
    let all = &edge.runs;
    let from = match page.after {
        None => 0,
        Some(id) => match all.iter().position(|a| a.run == id) {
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
    let runs = edge
        .reading(move |edge| {
            let one = |act: &Added| {
                let state = match load(&edge.root, act) {
                    Ok(l) => closed(&l),
                    Err(_) => RunState::Failed {
                        hole: "record_does_not_verify".into(),
                    },
                };
                summary(act, state)
            };
            edge.runs[from..to].iter().map(one).collect::<Vec<_>>()
        })
        .await?;
    let next = (to < all.len())
        .then(|| runs.last().map(|r| r.id))
        .flatten();
    Ok(json(&RunList { runs, next }))
}

async fn status(edge: &Arc<Edge>, id: Option<&str>) -> Result<Response<Answer>, Failed> {
    let act = edge.act_of(id)?;
    let l = edge.loaded(act.clone()).await?;
    Ok(json(&RunStatus {
        summary: summary(&act, closed(&l)),
        events_head: l.events.last().map_or(0, |e| e.seq),
        agents: l.record.agents,
        // A run that has closed reads no seat queue.
        seat: false,
    }))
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
    let act = edge.act_of(id)?;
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
    let mut all = edge.loaded(act).await?.events;
    let left = after(&all, last).map_err(|_| not_an_event())?.len();
    let rest = all.split_off(all.len() - left).into_iter();
    let mut resp = Response::new(Answer::Events {
        rest,
        _place: place,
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
    let act = edge.act_of(id)?;
    let who = caller(req)?;
    let (name, principal) = (who.name().to_string(), who.credential().digest().0);
    if who.role() != Role::Owner && act.principal.0 != principal {
        return Err(Failed::new(
            StatusCode::FORBIDDEN,
            "not_your_run",
            "an operator replays the runs added under its own credential, an owner any",
        ));
    }
    if !req.request().body().is_end_stream() {
        return Err(Failed::new(
            StatusCode::BAD_REQUEST,
            "body",
            "this route takes no body",
        ));
    }
    let place = edge.replays.take(principal)?;
    let unrecorded = |edge: &Edge, why: String| {
        let detail = edge.told(&why);
        Failed::new(StatusCode::SERVICE_UNAVAILABLE, "not_recorded", detail)
    };
    edge.working(place, move |edge| {
        let acts = || edge.acts.lock().unwrap_or_else(PoisonError::into_inner);
        // Asked before the work: a log that takes no entry gives no verdict.
        acts().next().map_err(|why| unrecorded(edge, why))?;
        let mut legs = replay(&edge.root, &act);
        for leg in &mut legs {
            leg.first_fault = leg.first_fault.take().map(|why| edge.told(&why));
        }
        let mut acts = acts();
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
    let &(r, c, i) = edge.entries.get(&digest.0).ok_or_else(none)?;
    let act = edge.runs[r].clone();
    let run = act.run;
    // The head is the one read at the start (it stands in `edge.log`), so the
    // chain is too.
    let mut record = edge.loaded(act).await?.record;
    let (log, mut chain): (LogName, Vec<Digest>) = record.chains.swap_remove(c);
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
    // No route reads a body.
    Ok(framing.finish(resp, false))
}

async fn served<B: Body>(edge: &Arc<Edge>, req: Request<B>) -> Result<Response<Answer>, Failed> {
    meant_for_us(&req, &edge.hosts, false)?;
    let uri = req.uri().clone();
    let named = named(req.method(), uri.path());
    let page = page(named, uri.query())?;
    let req = admit(&edge.gate, class_of(named), req).map_err(|d| *d)?;
    let mut resp = answer(edge, named, page, &req)
        .await
        .unwrap_or_else(Response::from);
    if let Some((seq, _)) = req.decision() {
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
    tokio::time::timeout(DRAIN, graceful.shutdown())
        .await
        .map_err(|_| format!("connections were still open {DRAIN:?} after the stop"))
}

#[cfg(test)]
mod tests;
