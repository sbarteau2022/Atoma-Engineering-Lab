//! The HTTP/1.1 and HTTP/2 listener, in clear text or over TLS 1.3.
//!
//! Provenance: written in this repository (2026-12-12, ONE_MIND.md §3.4.2).
//! The source engine had no HTTP front (its binary only idles), so this is
//! new code, not an intake. No source file is carried.
//!
//! Routes:
//!
//! | Method and path | What it does |
//! |---|---|
//! | `GET /healthz` | 200 `ok`; 503 once the engine behind the server has ended |
//! | `GET /v1/engine` | whether an engine is linked, the limits this server applies, and the working memory the engine needed beside its reserve |
//! | `POST /v1/generate` | token ids in, token ids out; SSE when `"stream": true` |
//! | `POST /v1/completions`, `POST /v1/chat/completions` | text in (see [`crate::text`]), text out in the OpenAI shape, streamed when `"stream": true` (see [`crate::reply`]); hole `H-ENGINE-01` (501) with no engine, `H-TOKENIZER-01` (501) with no tokenizer loaded |
//! | `GET /v1/models` | the one model served by name, or an empty list when the server has no tokenizer loaded |
//!
//! Every generation body (`/v1/generate` and both text routes) may carry a
//! `lane` object: the request's priority class (0 interactive, 1 background,
//! up to 7) and its agent and workflow ids (packet SC-3). A body with no
//! `lane` is interactive with no agent and no workflow; a class above 7 is
//! refused by name (400). The rules are in [`crate::text`], "The lane".
//!
//! What every answer and every body is held to (the conformance pass of
//! packet HARDEN-1, `evidence/review/http-conformance/`): a `GET` route
//! answers `HEAD` too, with the head of the `GET` and no body, on both
//! protocols; every answer this module makes carries `cache-control:
//! no-store` and `x-content-type-options: nosniff` (what the HTTP parser
//! refuses by itself, 400, 414 and 431, carries neither); a body whose
//! `Content-Type` is not `application/json` is answered 415 and not read (a
//! body with no `Content-Type` is taken as JSON), and so is one with a
//! `Content-Encoding`, which this server does not undo; a body whose first
//! character is not `{` is 400 on every route, and the route reads the rest;
//! a `Transfer-Encoding` that ends in `chunked` and names another coding is
//! 501, whoever sent it (one that does not end in `chunked` is the parser's
//! 400, and over HTTP/2 the field is no request at all); and an
//! HTTP/1.1 answer made before the request's body was read to its end says
//! `connection: close`, because the connection ends with it. Over HTTP/2 no
//! `100 Continue` is sent, since hyper 1.13 sends none there: a client that
//! asks for one waits its own limit and then sends its body.
//!
//! After the transfer coding and before anything else, on every server, a
//! request is held to where it was
//! sent and what sent it ([`om_gate::origin`], packet HARDEN-1): its host must
//! be an address, `localhost` or a name the operator gave
//! ([`ServerConfig::origin`], `--allow-host`), or it is answered 421; its
//! target and its `Host` field must agree, or 400; and a request a web page
//! made (an `Origin` field, or a `Sec-Fetch-Site` that is not `none` or
//! `same-origin`) is answered 403. Such a request, like one refused for its
//! transfer coding, reaches no gate, no route and no engine, and has no frame.
//!
//! With a gate ([`ServerConfig::auth`]) every request is then decided on
//! and recorded before anything else happens to it: a refused one is
//! answered 401, or 403 when its principal's role does not open the route,
//! with its body unread; one that could not be recorded 503,
//! and every answer to a recorded request names its frame in `x-om-auth-seq`
//! ([`crate::auth`], packet SEC-1). Decisions about callers who show no
//! right credential are recorded at a stated rate and no faster (packet
//! HARDEN-1): past it a refusal is answered 429 with `retry-after`, counted
//! and not written, so a caller with no credential cannot fill the disk the
//! log is on. What the HTTP parser itself refuses (400, 414, 431) reaches no gate
//! and has no frame.
//!
//! An event stream (`"stream": true`) opens with its status once the engine
//! has taken the request, and not with the first token: what the engine
//! refuses keeps its own status, and what fails after that is an event. It is
//! sent with `cache-control: no-store, no-transform` and `x-accel-buffering:
//! no`, so that a proxy passes each event on as it comes, and with a comment
//! line whenever nothing was sent for `sse_keep_alive_ms`. It is whole only if
//! it ends in `event: done` (`/v1/generate`) or `data: [DONE]` (the text
//! routes): one that failed ends without it, in order, and leaves its
//! connection as it was. The drain time bounds how long [`serve`] waits and
//! cuts nothing: a stream still running then goes on until the program ends,
//! and `om-server` lets its engine finish what it runs before it ends.
//!
//! Status codes: 400 invalid input, or a target and a `Host` that differ,
//! 401 no or wrong credential and 403 one whose role does not open the route
//! (both only with a gate), 403 also a request from a web page, 404 unknown path, 405 wrong method,
//! 408 a body that did not arrive in time, 413 body too large, 414 (the
//! parser's) a target over 65,534 bytes, 415 a body
//! that says it is not JSON or is in a content coding, 421 a host name this server was not told it is
//! reached by, or a target whose scheme this listener does not speak (an
//! `https` one over HTTP/1.1 in clear text, an `http` one over TLS), 422 a feature
//! that is not built, 429 engine queue full, as many bytes of bodies held as
//! may be, or more refusals than the gate records (each with `retry-after`),
//! 500 the engine's ids could not be written as text,
//! 501 hole, or a transfer coding that is not built, 503 engine stopped or
//! faulted, or a decision the gate could not record. A relay adds the
//! upstream's own statuses and, for an exchange with no answer to give, 502,
//! 503 (it is stopping), 504 (the time limit), 404 `upstream_replay_miss` and
//! 500 `relay_record` (the exchange could not be recorded).
//!
//! When the engine is the reference executor ([`crate::reference`]) every
//! response carries the header `x-om-engine: reference-executor;
//! loads-no-weights`, and every JSON body and event stream a generation route
//! makes of a request it has read carries an `engine` object that says the
//! same in words (a refusal made before that, such as 401, 405, 413 or 415,
//! has the header alone), and the text routes answer ids only, whole or
//! streamed as `/v1/generate` does: no text is made of a reference executor's
//! tokens.

use crate::auth::{ungated, Admitted, Gate, RouteClass};
use crate::edge_log::Gated;
use crate::engine::{
    reference_label_json, Asked, BackendInfo, EngineHandle, EngineKind, Event, GenerateRequest,
    REFERENCE_HEADER,
};
use crate::intake::{gather, HeldBody, Untaken};
use crate::limits::{EdgeLimits, LimitField, BODY_UNIT};
use crate::reply::{Shape, TextSse, Writer};
use crate::sse::SseBody;
use crate::text::{Prepared, TextEdge, TextRoute};
use crate::tls::{Agreed, TlsEdge};
use bytes::Bytes;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body as _, Incoming};
use hyper::header::{
    HeaderValue, ACCEPT, ACCEPT_ENCODING, ALLOW, AUTHORIZATION, CACHE_CONTROL, CONNECTION,
    CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, RETRY_AFTER, WWW_AUTHENTICATE,
    X_CONTENT_TYPE_OPTIONS,
};
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode, Version};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use hyper_util::server::graceful::{GracefulShutdown, Watcher};
use om_drive::MemoryWatch;
use om_engine_ir::substrate::Substrate;
use om_gate::origin::{judge, Field, HostPolicy, Refusal, Seen};
use om_gate::{Checked, DenyCause, Role, Shown};
use om_ir::digest::Digest32;
use om_ir::{HoleId, OmError};
use serde::Deserialize;
use std::convert::Infallible;
use std::future::Future;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};

type Body = BoxBody<Bytes, Infallible>;

/// Limits and timeouts of the listener, all enforced, and the machine record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerConfig {
    /// Largest request body accepted, in bytes (413 above it).
    pub max_body_bytes: usize,
    /// Largest prompt accepted, in tokens (400 above it).
    pub max_prompt_tokens: usize,
    /// Largest `max_new_tokens` accepted (400 above it).
    pub max_new_tokens: u32,
    /// Events the engine may buffer per request ahead of a slow client.
    pub event_buffer: usize,
    /// Every transport limit ([`crate::limits`]): checked by [`serve`] before
    /// it accepts, and the only source of what the protocol builders are set to.
    pub limits: EdgeLimits,
    /// After shutdown is signalled, time in-flight responses get to finish.
    pub drain_timeout: Duration,
    /// The hardware record read at start (ONE_MIND.md §3.4.3), reported by
    /// `GET /v1/engine` with the kernel sets usable on it. `None` when the
    /// embedding program did not probe.
    pub machine: Option<Substrate>,
    /// What the accelerator probe answered at start, reported by
    /// `GET /v1/engine`. `None` when the embedding program did not probe.
    pub accelerator: Option<crate::intel::AcceleratorAnswer>,
    /// The tokenizer and chat template of the served checkpoint, for the text
    /// routes. `None` when none was loaded: those routes answer
    /// `H-TOKENIZER-01`.
    pub text: Option<Arc<TextEdge>>,
    /// `om-server relay`: the chat route is forwarded to an API model and
    /// recorded ([`crate::relay`]). `None` on every other server.
    pub relay: Option<Arc<crate::relay::Relay>>,
    /// Who may ask ([`crate::auth`]). `None`: every request is served and
    /// none is recorded, as before packet SEC-1.
    pub auth: Option<Arc<Gate>>,
    /// The host names requests may be sent to, beside addresses and
    /// `localhost` ([`om_gate::origin`]). Judged on every server, gate or none.
    pub origin: HostPolicy,
    /// The listener's certificate and key ([`crate::tls`], packet XPORT-3):
    /// with them it speaks TLS 1.3 and nothing in clear text. `None`: clear
    /// text and nothing else.
    pub tls: Option<Arc<TlsEdge>>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            max_body_bytes: 8 * 1024 * 1024,
            max_prompt_tokens: 262_144,
            max_new_tokens: 65_536,
            event_buffer: 256,
            limits: EdgeLimits::STATED,
            drain_timeout: Duration::from_secs(30),
            machine: None,
            accelerator: None,
            text: None,
            relay: None,
            auth: None,
            origin: HostPolicy::local(),
            tls: None,
        }
    }
}

struct State {
    engine: EngineHandle,
    cfg: ServerConfig,
    /// What is left of [`EdgeLimits::body_budget_bytes`], in [`BODY_UNIT`]s.
    bodies: Arc<Semaphore>,
}

impl State {
    fn new(engine: EngineHandle, cfg: ServerConfig) -> State {
        let units = cfg.limits.body_budget_bytes / BODY_UNIT;
        State {
            engine,
            cfg,
            bodies: Arc::new(Semaphore::new(units as usize)),
        }
    }
}

/// One connection over TLS: its opening ([`TlsEdge::accept`]), within `limit`,
/// and then the protocol the two sides agreed on. One still opening when the
/// server stops is dropped at once: no request came with it.
struct Secured {
    tls: Arc<TlsEdge>,
    /// The protocol builder for each [`Agreed`]: what was agreed is what is
    /// spoken, whatever the first bytes look like.
    h1: Arc<Builder<TokioExecutor>>,
    h2: Arc<Builder<TokioExecutor>>,
    limit: Duration,
}

impl Secured {
    async fn serve(
        self: Arc<Self>,
        stream: TcpStream,
        state: Arc<State>,
        watcher: Watcher,
        mut stopping: watch::Receiver<()>,
        place: OwnedSemaphorePermit,
    ) {
        let opening = tokio::time::timeout(self.limit, self.tls.accept(stream));
        let done = tokio::select! {
            done = opening => done,
            // Its sender is dropped when the server stops accepting.
            _ = stopping.changed() => return,
        };
        let (stream, agreed) = match done {
            Ok(Ok(open)) => open,
            Ok(Err(why)) => return self.tls.missed(&why),
            Err(_) => {
                return self
                    .tls
                    .missed(&format_args!("no end after {:?}", self.limit))
            }
        };
        let builder = match agreed {
            Agreed::H1 => &self.h1,
            Agreed::H2 => &self.h2,
        };
        let service = service_fn(move |req| route(state.clone(), req));
        let conn = builder.serve_connection(TokioIo::new(stream), service);
        // As in clear text: a connection error is the peer's problem.
        let _ = watcher.watch(conn.into_owned()).await;
        drop(place);
    }
}

/// Accept connections until `shutdown` resolves, then stop accepting, let
/// in-flight responses finish for up to `cfg.drain_timeout`, and return.
/// Each connection speaks HTTP/1.1 or cleartext HTTP/2, detected from its
/// first bytes, or with [`ServerConfig::tls`] the one agreed on in a TLS 1.3
/// handshake. While as many are open as `cfg.limits` allows, none is
/// accepted; a record that [`EdgeLimits::check`] refuses is an
/// `InvalidInput` error and nothing is accepted at all.
pub async fn serve(
    listener: TcpListener,
    engine: EngineHandle,
    cfg: ServerConfig,
    shutdown: impl Future<Output = ()>,
) -> io::Result<()> {
    cfg.limits
        .check(cfg.max_body_bytes)
        .map_err(|why| io::Error::new(io::ErrorKind::InvalidInput, why))?;
    let mut builder = Builder::new(TokioExecutor::new());
    cfg.limits.apply(&mut builder);
    let places = Arc::new(Semaphore::new(cfg.limits.max_connections as usize));
    let drain = cfg.drain_timeout;
    let secured = cfg.tls.clone().map(|tls| {
        Arc::new(Secured {
            tls,
            h1: Arc::new(builder.clone().http1_only()),
            h2: Arc::new(builder.clone().http2_only()),
            limit: cfg.limits.tls_handshake_timeout,
        })
    });
    let state = Arc::new(State::new(engine, cfg));
    let graceful = GracefulShutdown::new();
    let (accepting, stopping) = watch::channel(());
    tokio::pin!(shutdown);
    loop {
        // A place first, then a connection to put in it: one that has none
        // waits in the kernel's queue and costs this process nothing.
        let place = async {
            let place = places.clone().acquire_owned().await;
            (place.expect("never closed"), listener.accept().await)
        };
        tokio::select! {
            (place, accepted) = place => {
                let stream = match accepted {
                    Ok((stream, _peer)) => stream,
                    // Per-connection accept errors (reset before accept, fd
                    // pressure) must not stop the listener.
                    Err(e) => {
                        eprintln!("om-server: accept failed: {e}");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                };
                // Tokens are small writes; do not let Nagle hold them back.
                if let Err(e) = stream.set_nodelay(true) {
                    eprintln!("om-server: set_nodelay failed: {e}");
                }
                let state = state.clone();
                if let Some(secured) = &secured {
                    tokio::spawn(secured.clone().serve(
                        stream,
                        state,
                        graceful.watcher(),
                        stopping.clone(),
                        place,
                    ));
                    continue;
                }
                let service = service_fn(move |req| route(state.clone(), req));
                let conn = builder.serve_connection(TokioIo::new(stream), service).into_owned();
                let conn = graceful.watch(conn);
                tokio::spawn(async move {
                    // A connection error is the peer's problem (reset, bad
                    // preface); the listener carries on.
                    let _ = conn.await;
                    drop(place);
                });
            }
            () = &mut shutdown => break,
        }
    }
    drop(listener);
    drop(accepting);
    // A relay's waiting exchanges end now, each recorded as `shutdown` and
    // answered, so the drain below is not held by an upstream's silence; the
    // drain then also covers exchanges whose clients have gone and whose
    // record lines are still being written.
    let relay = state.cfg.relay.clone();
    if let Some(r) = &relay {
        r.stop();
    }
    let drained = async {
        graceful.shutdown().await;
        if let Some(r) = &relay {
            r.settled().await;
        }
    };
    match tokio::time::timeout(drain, drained).await {
        Ok(()) => Ok(()),
        Err(_) => Err(io::Error::new(
            io::ErrorKind::TimedOut,
            format!("drain timeout: connections still open after {drain:?}"),
        )),
    }
}

/// Goes with an HTTP/1.x request that has a body; set by [`read_body`] when
/// it has read the body to its end.
#[derive(Clone, Default)]
struct BodyTaken(Arc<AtomicBool>);

async fn route(
    state: Arc<State>,
    mut req: Request<Incoming>,
) -> Result<Response<Body>, Infallible> {
    // hyper takes the body off an answer to HEAD on HTTP/1.1 and sends it on
    // HTTP/2, where the client then breaks off the stream. Taken off here,
    // once, whatever made the answer.
    let no_body = req.method() == Method::HEAD && req.version() == Version::HTTP_2;
    let due =
        (req.version() < Version::HTTP_2 && !req.body().is_end_stream()).then(BodyTaken::default);
    if let Some(taken) = &due {
        req.extensions_mut().insert(taken.clone());
    }
    let mut resp = served(&state, req).await;
    // hyper closes a connection whose request body was not read to its end,
    // unless the rest had already come, and does not say so. Told here, once,
    // whatever made the answer; hyper then always closes (RFC 9112, 9.6).
    if due.is_some_and(|taken| !taken.0.load(Ordering::Relaxed)) {
        resp.headers_mut()
            .insert(CONNECTION, HeaderValue::from_static("close"));
    }
    if no_body {
        // The length of the body a GET would have had, as on HTTP/1.1.
        let length = resp.body().size_hint().exact();
        *resp.body_mut() = Full::default().boxed();
        if let Some(n) = length {
            resp.headers_mut()
                .insert(CONTENT_LENGTH, HeaderValue::from(n));
        }
    }
    Ok(labelled(&state, resp))
}

async fn served(state: &State, req: Request<Incoming>) -> Response<Body> {
    // How the message is framed, where it was sent and what sent it, before
    // who asks: a request a web page made is not one, and costs the gate no
    // frame.
    if other_transfer_coding(&req) {
        return transfer_coding();
    }
    let seen = seen(&req, state.cfg.tls.is_some());
    if let Err(refusal) = judge(&state.cfg.origin, &seen) {
        return misdirected(&refusal);
    }
    let Some(gate) = &state.cfg.auth else {
        return answer(state, ungated(req)).await;
    };
    match admit(gate, req) {
        Err(refusal) => *refusal,
        Ok(req) => {
            let seq = req.decision().map(|(seq, _)| seq);
            let mut resp = answer(state, req).await;
            if let Some(seq) = seq {
                resp.headers_mut().insert(AUTH_SEQ, HeaderValue::from(seq));
            }
            resp
        }
    }
}

/// Whether the request names a transfer coding other than one `chunked`.
/// hyper reads such a body by its last coding alone, so `gzip, chunked` came
/// to a route as if nothing but the chunks had to be undone (RFC 9112, 6.1:
/// a coding the server does not understand is 501).
fn other_transfer_coding(req: &Request<Incoming>) -> bool {
    match field(req, "transfer-encoding") {
        Field::Absent => false,
        Field::One(v) => !v.trim_ascii().eq_ignore_ascii_case(b"chunked"),
        Field::Many => true,
    }
}

/// 501 for [`other_transfer_coding`]. The body is not read, so the connection
/// ends with this answer.
fn transfer_coding() -> Response<Body> {
    json(
        StatusCode::NOT_IMPLEMENTED,
        r#"{"error":{"code":"transfer_coding","message":"the only transfer coding this server reads is chunked"}}"#
            .into(),
    )
}

/// One header field's values, for [`om_gate::origin::judge`].
fn field<'a>(req: &'a Request<Incoming>, name: &'static str) -> Field<'a> {
    let mut all = req.headers().get_all(name).iter();
    match (all.next(), all.next()) {
        (None, _) => Field::Absent,
        (Some(v), None) => Field::One(v.as_bytes()),
        (Some(_), Some(_)) => Field::Many,
    }
}

/// What [`om_gate::origin::judge`] looks at of one request.
fn seen(req: &Request<Incoming>, tls: bool) -> Seen<'_> {
    Seen {
        // HTTP/2 carries the host as `:authority` and HTTP/1.0 may name none.
        host_required: req.version() == Version::HTTP_11,
        tls,
        // On HTTP/2 every request has a scheme, and a front that ends TLS
        // passes on the `https` it was asked for.
        scheme: match (req.version(), req.uri().scheme_str()) {
            (Version::HTTP_2, Some("https")) if !tls => None,
            (_, scheme) => scheme,
        },
        authority: req.uri().authority().map(|a| a.as_str().as_bytes()),
        host: field(req, "host"),
        origin: field(req, "origin"),
        fetch_site: field(req, "sec-fetch-site"),
    }
}

/// 403 for a request a page made, 421 for a name that is not served, 400 for
/// a host that cannot be read. The body of the request is not read.
fn misdirected(refusal: &Refusal) -> Response<Body> {
    let status = match refusal {
        Refusal::CrossOrigin | Refusal::CrossSite => StatusCode::FORBIDDEN,
        Refusal::HostNotServed(_) | Refusal::OtherScheme { .. } => StatusCode::MISDIRECTED_REQUEST,
        _ => StatusCode::BAD_REQUEST,
    };
    json(
        status,
        serde_json::json!({"error": {"code": refusal.code(), "message": refusal.to_string()}})
            .to_string(),
    )
}

/// The number of the decision's frame in the gate's log.
const AUTH_SEQ: &str = "x-om-auth-seq";

/// Asks the gate about one request. Nothing of the request but its path and
/// its `Authorization` fields is looked at. The path is the one [`answer`]
/// matches, so no spelling of it is classed as one route and served as another.
fn admit(
    gate: &Gate,
    req: Request<Incoming>,
) -> Result<Admitted<Request<Incoming>>, Box<Response<Body>>> {
    let mut fields = req.headers().get_all(AUTHORIZATION).iter();
    let shown = match (fields.next(), fields.next()) {
        (None, _) => Shown::Absent,
        (Some(v), None) => Shown::One(v.as_bytes()),
        (Some(_), Some(_)) => Shown::Many,
    };
    let class = RouteClass::of(req.uri().path());
    let recorded = match gate.check(class, shown, std::time::Instant::now()) {
        Ok(Checked::Recorded(r)) => r,
        // Over the rate at which callers with no right credential are
        // recorded: a public route is served, the rest is answered at once.
        Ok(Checked::Spared(spared)) => {
            return spared.pass(req).map_err(|_| {
                let mut resp = json(
                    StatusCode::TOO_MANY_REQUESTS,
                    serde_json::json!({"error": {"code": "refusals_over_rate",
                        "message": format!("edge.auth: refused and not recorded: more requests \
                            without a right credential arrive than this server records \
                            ({} a second)", gate.rate().per_second)}})
                    .to_string(),
                );
                resp.headers_mut()
                    .insert(RETRY_AFTER, HeaderValue::from_static("1"));
                Box::new(resp)
            })
        }
        Err(e) => {
            return Err(Box::new(json(
                StatusCode::SERVICE_UNAVAILABLE,
                serde_json::json!({"error": {"code": "auth_log", "message": e.to_string()}})
                    .to_string(),
            )))
        }
    };
    let (seq, _) = recorded.decision();
    recorded.pass(req).map_err(|cause| {
        // Who they are is known and is not the question (RFC 9110, 15.5.4).
        let (status, code) = match cause {
            DenyCause::RoleMayNot => (StatusCode::FORBIDDEN, "forbidden"),
            _ => (StatusCode::UNAUTHORIZED, "unauthenticated"),
        };
        let mut resp = json(
            status,
            serde_json::json!({"error": {"code": code,
                "message": format!("edge.auth: {}", cause.words())}})
            .to_string(),
        );
        let headers = resp.headers_mut();
        headers.insert(WWW_AUTHENTICATE, HeaderValue::from_static(challenge(cause)));
        headers.insert(AUTH_SEQ, HeaderValue::from(seq));
        Box::new(resp)
    })
}

/// The challenge of a 401 or a 403 (RFC 6750, 3): the realm always, and that
/// the token is not a right one, or not enough, only when one token was
/// shown. A credential of another scheme, or one that cannot be read as a
/// token, gets the realm alone. The body says which it was.
fn challenge(cause: DenyCause) -> &'static str {
    match cause {
        DenyCause::NoCredential | DenyCause::MalformedCredential => r#"Bearer realm="om-server""#,
        DenyCause::CredentialTooLong | DenyCause::WrongCredential => {
            r#"Bearer realm="om-server", error="invalid_token""#
        }
        DenyCause::RoleMayNot => r#"Bearer realm="om-server", error="insufficient_scope""#,
    }
}

async fn answer(state: &State, req: Admitted<Request<Incoming>>) -> Response<Body> {
    let path = req.request().uri().path();
    let method = req.request().method();
    match path {
        "/healthz" => match *method {
            // Packet WAL-1 (audit B1 item 5): a server whose engine thread
            // has ended is not healthy, whatever the edge still answers.
            Method::GET | Method::HEAD => match engine_stopped(state) {
                None => text(StatusCode::OK, "ok\n"),
                Some(why) => {
                    // Behind a gate this route alone is public, and a fault's
                    // words may name files: the cause is in GET /v1/engine.
                    let words = match &state.cfg.auth {
                        Some(gate) if !gate.policy().is_open() => "engine stopped\n".into(),
                        _ => format!("engine stopped: {why}\n"),
                    };
                    let mut resp = Response::new(Full::new(Bytes::from(words)).boxed());
                    *resp.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
                    resp.headers_mut().insert(
                        CONTENT_TYPE,
                        HeaderValue::from_static("text/plain; charset=utf-8"),
                    );
                    resp
                }
            },
            _ => method_not_allowed("GET, HEAD"),
        },
        "/v1/engine" => match *method {
            Method::GET | Method::HEAD => {
                engine_info(state, may_read_memory(req.principal().map(|p| p.role())))
            }
            _ => method_not_allowed("GET, HEAD"),
        },
        "/v1/generate" => match *method {
            Method::POST => generate(state, req).await,
            _ => method_not_allowed("POST"),
        },
        "/v1/completions" => match *method {
            Method::POST => text_route(state, req, TextRoute::Completions).await,
            _ => method_not_allowed("POST"),
        },
        "/v1/chat/completions" => match *method {
            Method::POST => match &state.cfg.relay {
                Some(relay) => relay_route(state, req, relay.clone()).await,
                None => text_route(state, req, TextRoute::ChatCompletions).await,
            },
            _ => method_not_allowed("POST"),
        },
        "/v1/models" => match *method {
            Method::GET | Method::HEAD => models(state),
            _ => method_not_allowed("GET, HEAD"),
        },
        _ => json(
            StatusCode::NOT_FOUND,
            r#"{"error":{"code":"not_found","message":"no such route"}}"#.into(),
        ),
    }
}

/// What every response made here carries: that nothing keeps it (each describes the
/// state of the moment, or holds a caller's own text), that its type is the
/// one it states, and, on a reference-executor server, that it is one.
fn labelled(state: &State, mut resp: Response<Body>) -> Response<Body> {
    let headers = resp.headers_mut();
    // An event stream says more ([`event_stream`]).
    headers
        .entry(CACHE_CONTROL)
        .or_insert(HeaderValue::from_static("no-store"));
    headers.insert(X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    if state.engine.is_reference() {
        resp.headers_mut()
            .insert("x-om-engine", HeaderValue::from_static(REFERENCE_HEADER));
    }
    resp
}

/// Why the engine behind the server ended, `None` while it runs or when no
/// engine is linked (an unlinked server's routes fail with the hole).
fn engine_stopped(state: &State) -> Option<String> {
    state
        .engine
        .backend_info()
        .and_then(|b| b.liveness.stopped_why())
}

/// Whether a caller may read what the engine needed (packet AIN-8): the
/// figure grows with the sequences and the tokens served together, so it
/// tells one principal of another's work. An owner may; a server with no
/// principals tells nobody apart and keeps it from nobody.
fn may_read_memory(role: Option<Role>) -> bool {
    matches!(role, None | Some(Role::Owner))
}

/// `engine.working_memory` of `GET /v1/engine`. Null where no plan is
/// followed, as on the reference executor, which does not allocate through
/// MLX.
fn memory_json(watch: Option<&MemoryWatch>, may_read: bool) -> serde_json::Value {
    let Some(watch) = watch else {
        return serde_json::Value::Null;
    };
    if !may_read {
        return serde_json::json!({
            "withheld": "it tells of every principal's requests; an owner may read it",
        });
    }
    let r = watch.report();
    let p = r.planned;
    let mut shown = serde_json::json!({
        "reserve_bytes": p.working_reserve_bytes,
        "weights_bytes": p.weights_bytes,
        "page_pool_bytes": p.page_pool_bytes,
        "snapshot_store_bytes": p.snapshot_store_bytes,
        "states_outside_pool_bytes": p.states_outside_pool_bytes,
    });
    match r.seen {
        Err(why) => shown["unread"] = why.into(),
        Ok(seen) => {
            let need = p.need(seen.peak_active_bytes);
            // Out of JSON's integers only past 2^63: then its digits.
            shown["needed_bytes"] = serde_json::Number::from_i128(need)
                .map_or_else(|| need.to_string().into(), serde_json::Value::Number);
            shown["reserve_passed"] = p.passes_reserve(need).into();
            shown["peak_active_bytes"] = seen.peak_active_bytes.into();
            shown["kept_bytes"] = seen.kept_bytes.into();
            shown["measured"] = MEMORY_MEASURED.into();
        }
    }
    shown
}

/// What `needed_bytes` is, beside it in the answer.
const MEMORY_MEASURED: &str =
    "the whole process's peak of active bytes, less the four planned parts; \
     below zero while those were not all in use. kept_bytes is beside it and not in it: the most \
     freed buffers seen held for reuse, read after each step";

fn engine_info(state: &State, may_read_memory: bool) -> Response<Body> {
    let c = &state.cfg;
    let mut info = serde_json::json!({
            "linked": state.engine.is_linked(),
            "protocols": ["http/1.1", if c.tls.is_some() { "h2" } else { "h2c" }],
            "tls": c.tls.as_ref().map(|t| t.json()),
            "limits": {
                "max_body_bytes": c.max_body_bytes,
                "drain_timeout_ms": u64::try_from(c.drain_timeout.as_millis()).unwrap_or(u64::MAX),
            },
            "holes": HoleId::ALL.iter().map(|h| h.code()).collect::<Vec<_>>(),
            "machine": c.machine.as_ref().map(crate::intel::machine_json),
            "accelerator": c.accelerator.as_ref().map(crate::intel::accelerator_json),
            "kernel_sets": c.machine.as_ref().map(|m| {
                crate::intel::kernel_sets_json(m, &om_engine_sys::describe_accelerator_arch())
            }),
    });
    if let Some(shown) = info["limits"].as_object_mut() {
        shown.extend(c.limits.json());
        // In clear text there is no handshake for it to bound.
        if c.tls.is_none() {
            shown.remove(LimitField::TlsHandshakeTimeout.name());
        }
        // A relay counts no token (it has no tokenizer) and buffers no
        // event, and none of its routes applies one of these three.
        if c.relay.is_none() {
            shown.insert("max_prompt_tokens".into(), c.max_prompt_tokens.into());
            shown.insert("max_new_tokens".into(), c.max_new_tokens.into());
            shown.insert("event_buffer".into(), c.event_buffer.into());
        } else {
            // It answers whole replies only.
            shown.remove(LimitField::SseKeepAlive.name());
        }
    }
    if let Some(b) = state.engine.backend_info() {
        info["engine"] = backend_json(b);
        info["engine"]["working_memory"] = memory_json(state.engine.memory(), may_read_memory);
    }
    if let Some(relay) = &c.relay {
        info["relay"] = crate::relay::info_json(relay);
    }
    info["origin"] = serde_json::json!({
        "hosts": c.origin.names(),
        "always": ["an address", "localhost"],
        "from_a_web_page": "refused",
    });
    if let Some(gate) = &c.auth {
        info["auth"] = serde_json::json!({
            "open": gate.policy().is_open(),
            "policy": gate.policy_digest().to_string(),
            "refusals_recorded_per_second": gate.rate().per_second,
            "refusals_recorded_at_once": gate.rate().burst,
            "unrecorded": gate.unrecorded(),
        });
    }
    json(StatusCode::OK, info.to_string())
}

/// The `engine` object of `GET /v1/engine`: which executor it is, what was
/// asked of the backend, and the faults it could not pass on.
fn backend_json(r: &BackendInfo) -> serde_json::Value {
    let mut engine = match &r.kind {
        EngineKind::Reference => reference_label_json(),
        EngineKind::Mlx {
            weights_digest,
            row,
            mlx_version,
            facts,
        } => serde_json::json!({
            "kind": "mlx",
            "loads_weights": true,
            "weights_digest": weights_digest,
            "proven_by": row,
            "mlx_version": mlx_version,
            "facts": facts
                .iter()
                .map(|f| serde_json::json!({
                    "name": f.name,
                    "value": f.value,
                    "source": f.source,
                }))
                .collect::<Vec<_>>(),
        }),
    };
    engine["regulator"] = r.regulator.into();
    engine["identity"] = r.identity.clone().into();
    engine["activation_digest"] = r.activation.clone().into();
    engine["run_dir"] = r.run_dir.clone().into();
    // Packet SEAL: the run record's id, also sent as `x-om-record`.
    engine["record"] = r.record.map(|d| d.to_string()).into();
    engine["pages"] = r.pages.into();
    engine["page_tokens"] = r.page_tokens.into();
    engine["max_running"] = r.max_running.into();
    engine["max_waiting"] = r.max_waiting.into();
    engine["token_budget"] = r.token_budget.into();
    if let Some(n) = r.max_positions {
        engine["max_positions"] = n.into();
    }
    engine["prefix"] = r.prefix.into();
    engine["pipeline_depth"] = r.pipeline_depth.into();
    engine["pipeline_depth_asked"] = r.pipeline_depth_asked.into();
    // Null, not an absent key, when some step may be planned ahead.
    engine["no_step_ahead"] = r.no_step_ahead.into();
    engine["sched_policy"] = r.sched_policy.into();
    engine["ingress"] = r.ingress.into();
    engine["cancel_refusals"] = r.faults.cancel_refusals().into();
    engine["pump_faults"] = r.faults.pump_faults().into();
    engine["lost_faults"] = r.faults.lost_faults().into();
    let stopped = r.liveness.stopped_why();
    engine["alive"] = stopped.is_none().into();
    engine["stopped_why"] = stopped.into();
    engine
}

/// Wire form of `POST /v1/generate`. Unknown fields are rejected so a typo
/// cannot silently change a request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateBody {
    prompt_tokens: Vec<u32>,
    max_new_tokens: u32,
    #[serde(default)]
    stop_tokens: Vec<u32>,
    #[serde(default)]
    stream: bool,
    /// Packet SC-3: the request's lane ([`crate::text`] states the member).
    #[serde(default)]
    lane: Option<crate::text::WireLane>,
}

/// Whether the request says its body is something else than JSON. A request
/// that names no type is taken as JSON (RFC 9110, 8.3 leaves that to the
/// server); two fields name none that can be relied on.
fn other_media_type(req: &Request<Incoming>) -> bool {
    match field(req, "content-type") {
        Field::Absent => false,
        Field::One(v) => {
            let named = v.split(|&b| b == b';').next().unwrap_or(b"").trim_ascii();
            !named.eq_ignore_ascii_case(b"application/json")
        }
        Field::Many => true,
    }
}

/// Whether the request says its body is in a content coding. None is undone
/// here: compressed JSON was refused as no JSON, which hid the cause.
fn content_coded(req: &Request<Incoming>) -> bool {
    req.headers()
        .get_all(CONTENT_ENCODING)
        .iter()
        .flat_map(|v| v.as_bytes().split(|b| *b == b','))
        .map(<[u8]>::trim_ascii)
        .any(|c| !c.is_empty() && !c.eq_ignore_ascii_case(b"identity"))
}

/// The decision that let a request in, as the edge log states it.
fn gated(req: &Admitted<Request<Incoming>>) -> Gated {
    match req.decision() {
        None => Gated::NoGate,
        Some((seq, digest)) => Gated::Decided { seq, digest },
    }
}

/// The request body, or the response that refuses it: not JSON by its type,
/// coded, too large, unreadable, or not a JSON object.
async fn read_body(
    state: &State,
    req: Admitted<Request<Incoming>>,
) -> Result<HeldBody, Response<Body>> {
    let limit = state.cfg.max_body_bytes;
    let mut req = req.into_request();
    if other_media_type(&req) {
        return Err(media_type(&req));
    }
    if content_coded(&req) {
        return Err(content_coding());
    }
    let taken = req.extensions_mut().remove::<BodyTaken>();
    let declared = req
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let wait = state.cfg.limits.body_read_timeout;
    // One clock for the whole body: a byte now and then does not start it
    // again.
    let body = gather(req.into_body(), declared, limit, &state.bodies);
    let body = tokio::time::timeout(wait, body).await;
    if let (Ok(Ok(_)), Some(taken)) = (&body, taken) {
        taken.0.store(true, Ordering::Relaxed);
    }
    match body {
        // Asked here, for every route: a reader made from a struct also takes
        // a JSON array, its members by position.
        Ok(Ok(held)) => match held.bytes.iter().find(|b| !b" \t\r\n".contains(b)) {
            Some(b'{') => Ok(held),
            _ => Err(fail(
                state,
                &OmError::Invalid("the body is not a JSON object".into()),
            )),
        },
        Ok(Err(Untaken::TooLarge)) => Err(too_large(limit)),
        Ok(Err(Untaken::NoRoom)) => Err(bodies_full()),
        Ok(Err(Untaken::Broken(e))) => Err(error_response(&OmError::Invalid(format!(
            "could not read the request body: {e}"
        )))),
        Err(_) => Err(json(
            StatusCode::REQUEST_TIMEOUT,
            serde_json::json!({"error": {"code": "body_timeout",
                "message": format!("the request body did not arrive in {} s", wait.as_secs())}})
            .to_string(),
        )),
    }
}

/// `GET /v1/models`: the model the text routes serve, by the name a request
/// may ask for. A server with no tokenizer loaded serves no model by name and
/// answers an empty list. `context_length` is the most positions one request
/// may take, prompt and reply together, when the engine states it
/// ([`BackendInfo::max_positions`]); a server whose engine states none says
/// nothing, and a harness then refuses to open a run.
fn models(state: &State) -> Response<Body> {
    if let Some(relay) = &state.cfg.relay {
        let c = relay.config();
        return json(
            StatusCode::OK,
            serde_json::json!({"object": "list", "data": [{
                "id": c.model, "object": "model", "owned_by": "upstream",
                "context_length": c.context_window}]})
            .to_string(),
        );
    }
    let data: Vec<serde_json::Value> = state
        .cfg
        .text
        .as_ref()
        .and_then(|edge| edge.model_name())
        .map(|name| {
            let mut entry =
                serde_json::json!({"id": name, "object": "model", "owned_by": "om-server"});
            if let Some(n) = state.engine.backend_info().and_then(|b| b.max_positions) {
                entry["context_length"] = n.into();
            }
            entry
        })
        .into_iter()
        .collect();
    let mut body = serde_json::json!({"object": "list", "data": data});
    if state.engine.is_reference() {
        body["engine"] = reference_label_json();
    }
    json(StatusCode::OK, body.to_string())
}

/// `POST /v1/completions` and `POST /v1/chat/completions`: the body becomes ids
/// and spans ([`crate::text`]), the ids go to the engine, and what comes back
/// is written out as text ([`crate::reply`]).
async fn text_route(
    state: &State,
    req: Admitted<Request<Incoming>>,
    route: TextRoute,
) -> Response<Body> {
    let cfg = &state.cfg;
    let gated = gated(&req);
    let bytes = match read_body(state, req).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let body = crate::edge_log::body_digest(&bytes);
    let asked = Asked { body, gated };
    let Some(edge) = cfg.text.as_ref() else {
        return fail(state, &OmError::hole(HoleId::Tokenizer01));
    };
    let prepared = match edge.prepare(route, &bytes, cfg.max_prompt_tokens, cfg.max_new_tokens) {
        Ok(p) => p,
        Err(e) => return fail(state, &e),
    };
    // The reply may stream for minutes; the body is done with.
    drop(bytes);
    if state.engine.is_reference() {
        // The reference executor's tokens are answered as ids, with the
        // prompt's length and the statement that no text is made of them.
        let prompt_tokens = prepared.request.prompt_tokens.len();
        let extra = serde_json::json!({
            "prompt_tokens": prompt_tokens,
            "text_reply": REFERENCE_TEXT_REPLY,
        });
        return run(state, prepared.request, prepared.stream, Some(extra), asked).await;
    }
    run_text(state, edge.clone(), prepared, asked).await
}

/// `POST /v1/chat/completions` on a relay: the body is forwarded to the API
/// model and the exchange is recorded before the client is answered with the
/// upstream's status, content type, body and
/// [`crate::relay::PASSED_HEADERS`]. The exchange runs in its own task, so it
/// is recorded even when the client leaves while it waits: this handler is
/// then dropped, which the task sees as `client_gone`, and it drops the
/// upstream call and records the exchange as that fault. The call was made
/// and is part of the history; its late answer, which nobody saw, is not.
async fn relay_route(
    state: &State,
    req: Admitted<Request<Incoming>>,
    relay: Arc<crate::relay::Relay>,
) -> Response<Body> {
    let bytes = match read_body(state, req).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let forwarded = match relay.forwardable(&bytes) {
        Ok(f) => f,
        Err(crate::relay::Unforwardable(why)) => {
            return error_response(&OmError::Invalid(format!("relay: {why}")))
        }
    };
    // Dropped with this handler: when the client's connection closes, or
    // normally after the exchange has ended.
    let (_waiting, gone) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        let client_gone = async move {
            // Nothing is ever sent; the receiver ends when the sender drops.
            let _ = gone.await;
        };
        let HeldBody { bytes, share } = bytes;
        let relayed = relay.exchange(bytes, forwarded, client_gone).await;
        drop(share);
        relayed
    });
    let relayed = match task.await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return relay_failure(StatusCode::INTERNAL_SERVER_ERROR, "relay_record", &e),
        Err(e) => {
            return relay_failure(
                StatusCode::INTERNAL_SERVER_ERROR,
                "relay_record",
                &format!("the exchange ended abnormally: {e}"),
            )
        }
    };
    let resp = match relayed.outcome {
        Ok(answer) => {
            let mut resp = Response::new(Full::new(Bytes::from(answer.body)).boxed());
            // The relay gives no status below 200 as an answer; a record that
            // was written by hand may hold a number that is no status at all.
            let status = StatusCode::from_u16(answer.status).unwrap_or(StatusCode::BAD_GATEWAY);
            *resp.status_mut() = status;
            let headers = resp.headers_mut();
            if let Ok(v) = HeaderValue::from_str(&answer.content_type) {
                if !answer.content_type.is_empty() {
                    headers.insert(CONTENT_TYPE, v);
                }
            }
            for (name, value) in answer.passed {
                if let Ok(v) = HeaderValue::from_str(&value) {
                    headers.insert(name, v);
                }
            }
            if status == StatusCode::UNAUTHORIZED {
                headers.insert(
                    WWW_AUTHENTICATE,
                    HeaderValue::from_static(r#"Bearer realm="upstream""#),
                );
            }
            resp
        }
        Err(fault) => relay_failure(
            fault.status(),
            &format!("upstream_{}", fault.word()),
            &fault.message(),
        ),
    };
    with_edge_id(resp, relayed.seq)
}

fn relay_failure(status: StatusCode, code: &str, message: &str) -> Response<Body> {
    json(
        status,
        serde_json::json!({"error": {"code": code, "message": message}}).to_string(),
    )
}

/// What a text route of a reference-executor server says in place of text.
pub const REFERENCE_TEXT_REPLY: &str =
    "not made: the reference executor's ids are not a model's output; the reply is ids only";

/// Seconds since 1970 on this machine's clock, for the `created` field of a
/// text reply and nothing else. A clock set before 1970 gives 0.
fn unix_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Sends a text request's ids to the engine and answers with text: one JSON
/// reply, or a stream of chunks.
async fn run_text(
    state: &State,
    edge: Arc<TextEdge>,
    prepared: Prepared,
    asked: Asked,
) -> Response<Body> {
    let cfg = &state.cfg;
    let Prepared {
        route,
        request,
        stream,
        model,
        tools,
        usage_chunk,
    } = prepared;
    let prompt_tokens = request.prompt_tokens.len();
    let writer = Writer::new(
        edge.clone(),
        request.stop_tokens.clone(),
        request.max_new_tokens,
    );
    let (edge_id, mut events, ticket) =
        match state
            .engine
            .try_submit_body(request, cfg.event_buffer, asked)
        {
            Ok(x) => x,
            Err(e) => return fail(state, &e),
        };
    let id = Ids {
        edge: edge_id,
        ticket,
        record: state.engine.backend_info().and_then(|i| i.record),
    };
    // As in `run`: the status line waits for the engine's first answer.
    let first = events
        .recv()
        .await
        .unwrap_or(Event::Error(OmError::EngineGone));
    if let Some(f) = Failure::of_event(&first) {
        return with_request_id(f.response(false), &id);
    }
    let shape = Shape {
        route,
        id: id.edge,
        created: unix_seconds(),
        model: edge
            .model_name()
            .map(str::to_string)
            .or(model)
            .unwrap_or_default(),
        prompt_tokens,
        usage_chunk,
    };
    if stream {
        let every = cfg.limits.sse_keep_alive;
        let body = TextSse::new(shape, writer, tools, first, events, every);
        return with_request_id(event_stream(body.boxed()), &id);
    }
    let mut writer = writer;
    let mut text = String::new();
    let mut next = Some(first);
    loop {
        let ev = match next.take() {
            Some(ev) => ev,
            None => events
                .recv()
                .await
                .unwrap_or(Event::Error(OmError::EngineGone)),
        };
        let failure = match ev {
            Event::Admitted => continue,
            Event::Token(t) => match writer.token(t) {
                Ok(s) => {
                    text.push_str(&s);
                    continue;
                }
                // Dropping `events` on return is the cancel: the engine stops
                // spending work on a reply that cannot be written.
                Err(fault) => fault.failure(),
            },
            Event::Done {
                reason,
                prefix_hit_tokens,
            } => match writer.end(reason, prefix_hit_tokens) {
                Ok(end) => {
                    let body = shape.collected(&text, &end, &tools);
                    return with_request_id(json(StatusCode::OK, body.to_string()), &id);
                }
                Err(fault) => fault.failure(),
            },
            failure => Failure::of_event(&failure).expect("every other event is a failure"),
        };
        return with_request_id(failure.response(false), &id);
    }
}

async fn generate(state: &State, req: Admitted<Request<Incoming>>) -> Response<Body> {
    let cfg = &state.cfg;
    let gated = gated(&req);
    let bytes = match read_body(state, req).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    // A relay has no engine and never will: it says so before it judges the
    // request by limits it does not list.
    if cfg.relay.is_some() {
        return error_response(&OmError::hole(HoleId::Engine01));
    }
    let asked = Asked {
        body: crate::edge_log::body_digest(&bytes),
        gated,
    };
    let body: GenerateBody = match serde_json::from_slice(&bytes) {
        Ok(b) => b,
        Err(e) => {
            return fail(
                state,
                &OmError::Invalid(format!("body is not a valid generate request: {e}")),
            )
        }
    };
    drop(bytes);
    if body.prompt_tokens.is_empty() {
        return fail(state, &OmError::Invalid("prompt_tokens is empty".into()));
    }
    if body.prompt_tokens.len() > cfg.max_prompt_tokens {
        return fail(
            state,
            &OmError::Invalid(format!(
                "prompt_tokens has {} tokens; the limit is {}",
                body.prompt_tokens.len(),
                cfg.max_prompt_tokens
            )),
        );
    }
    if body.max_new_tokens == 0 || body.max_new_tokens > cfg.max_new_tokens {
        return fail(
            state,
            &OmError::Invalid(format!(
                "max_new_tokens is {}; it must be between 1 and {}",
                body.max_new_tokens, cfg.max_new_tokens
            )),
        );
    }
    let lane = match crate::text::lane_of(body.lane) {
        Ok(lane) => lane,
        Err(e) => return fail(state, &e),
    };
    let stream = body.stream;
    let request = GenerateRequest {
        prompt_tokens: body.prompt_tokens,
        max_new_tokens: body.max_new_tokens,
        stop_tokens: body.stop_tokens,
        spans: None,
        lane,
        forced: None,
    };
    run(state, request, stream, None, asked).await
}

/// Sends `request` to the engine and answers with what comes back: the
/// collected ids, or a stream of them. `extra` is merged into the JSON body of
/// a collected answer.
async fn run(
    state: &State,
    request: GenerateRequest,
    stream: bool,
    extra: Option<serde_json::Value>,
    asked: Asked,
) -> Response<Body> {
    let cfg = &state.cfg;
    let reference = state.engine.is_reference();
    let (edge_id, mut events, ticket) =
        match state
            .engine
            .try_submit_body(request, cfg.event_buffer, asked)
        {
            Ok(x) => x,
            Err(e) => return fail(state, &e),
        };
    let id = Ids {
        edge: edge_id,
        ticket,
        record: state.engine.backend_info().and_then(|i| i.record),
    };
    // Hold the status line until the engine has answered once, so a request
    // the engine refuses gets a real error status instead of a 200 stream
    // that fails. That answer is `Admitted` and does not wait for a token, so
    // a stream opens while the engine still reads the prompt. If the client
    // leaves while we wait, this future is dropped, the receiver with it, and
    // the engine sees the request as cancelled.
    let first = events
        .recv()
        .await
        .unwrap_or(Event::Error(OmError::EngineGone));
    if let Some(f) = Failure::of_event(&first) {
        return with_request_id(f.response(reference), &id);
    }
    if stream {
        let body = SseBody::new(first, events, reference, cfg.limits.sse_keep_alive);
        return with_request_id(event_stream(body.boxed()), &id);
    }
    let mut tokens: Vec<u32> = Vec::new();
    let mut next = Some(first);
    loop {
        let ev = match next.take() {
            Some(ev) => ev,
            None => events
                .recv()
                .await
                .unwrap_or(Event::Error(OmError::EngineGone)),
        };
        match ev {
            Event::Admitted => {}
            Event::Token(t) => tokens.push(t),
            Event::Done {
                reason,
                prefix_hit_tokens,
            } => {
                let mut body = serde_json::json!({
                    "id": id.edge,
                    "tokens": tokens,
                    "reason": reason.as_str(),
                    "prefix_hit_tokens": prefix_hit_tokens,
                });
                if let Some(serde_json::Value::Object(more)) = extra {
                    for (k, v) in more {
                        body[k] = v;
                    }
                }
                if reference {
                    body["engine"] = reference_label_json();
                }
                return with_request_id(json(StatusCode::OK, body.to_string()), &id);
            }
            failure => {
                let f = Failure::of_event(&failure).expect("every other event is a failure");
                return with_request_id(f.response(reference), &id);
            }
        }
    }
}

/// A 200 whose body is an event stream, with the two fields that ask what is
/// between here and the client to pass each event on as it comes:
/// `no-transform`, because a proxy that compresses first gathers, and nginx's
/// own word for "do not buffer".
fn event_stream(body: Body) -> Response<Body> {
    let mut resp = Response::new(body);
    let h = resp.headers_mut();
    h.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    h.insert(
        CACHE_CONTROL,
        HeaderValue::from_static("no-store, no-transform"),
    );
    h.insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

/// The numbers a reply of a request that reached the engine carries.
struct Ids {
    /// The edge's number (`x-om-request-id`).
    edge: u64,
    /// The driver's ticket, set once the driver admitted the request.
    ticket: crate::engine::Ticket,
    /// The run record's id ([`crate::edge_log`]).
    record: Option<Digest32>,
}

/// `x-om-request-id`, and for a request the driver admitted `x-om-ticket`
/// and `x-om-record` (packet SEAL): what a client keeps to find the steps
/// that served it.
fn with_request_id(mut resp: Response<Body>, id: &Ids) -> Response<Body> {
    let h = resp.headers_mut();
    h.insert("x-om-request-id", HeaderValue::from(id.edge));
    if let Some(ticket) = id.ticket.get() {
        h.insert("x-om-ticket", HeaderValue::from(*ticket));
        if let Some(record) = id.record {
            if let Ok(v) = HeaderValue::from_str(&record.to_string()) {
                h.insert("x-om-record", v);
            }
        }
    }
    resp
}

fn with_edge_id(mut resp: Response<Body>, id: u64) -> Response<Body> {
    resp.headers_mut()
        .insert("x-om-request-id", HeaderValue::from(id));
    resp
}

/// A failure as the edge reports it: a status, the error object, and whether
/// the client is told to come back (`retry-after`).
pub(crate) struct Failure {
    status: StatusCode,
    error: serde_json::Value,
    retry_after: bool,
}

impl Failure {
    pub(crate) fn of_error(e: &OmError) -> Failure {
        let (status, error) = match e {
            OmError::Hole { id, section } => (
                StatusCode::NOT_IMPLEMENTED,
                serde_json::json!({
                    "code": "hole", "hole": id.code(), "section": section, "message": e.to_string()}),
            ),
            OmError::Busy => (
                StatusCode::TOO_MANY_REQUESTS,
                serde_json::json!({"code": "busy", "message": e.to_string()}),
            ),
            OmError::EngineGone => (
                StatusCode::SERVICE_UNAVAILABLE,
                serde_json::json!({"code": "engine_gone", "message": e.to_string()}),
            ),
            OmError::Invalid(_) => (
                StatusCode::BAD_REQUEST,
                serde_json::json!({"code": "invalid", "message": e.to_string()}),
            ),
            OmError::Refused(_) => (
                StatusCode::UNPROCESSABLE_ENTITY,
                serde_json::json!({"code": "refused", "message": e.to_string()}),
            ),
        };
        Failure {
            status,
            error,
            retry_after: matches!(e, OmError::Busy),
        }
    }

    /// The failure an event reports, or `None` for a token or a normal end.
    pub(crate) fn of_event(ev: &Event) -> Option<Failure> {
        match ev {
            Event::Admitted | Event::Token(_) | Event::Done { .. } => None,
            Event::Error(e) => Some(Failure::of_error(e)),
            Event::Backpressure(message) => Some(Failure {
                status: StatusCode::TOO_MANY_REQUESTS,
                error: serde_json::json!({"code": "busy", "message": message}),
                retry_after: true,
            }),
            Event::EngineFault(message) => Some(Failure {
                status: StatusCode::SERVICE_UNAVAILABLE,
                error: serde_json::json!({"code": "engine_fault", "message": message}),
                retry_after: false,
            }),
        }
    }

    /// The engine's ids could not be written as text: the transducer's
    /// refusal, as a failure of this server and not of the request.
    pub(crate) fn egress_refused(e: &OmError) -> Failure {
        Failure {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            error: serde_json::json!({"code": "egress_refused", "message": e.to_string()}),
            retry_after: false,
        }
    }

    /// The JSON body, shared by error responses and SSE `error` events.
    pub(crate) fn json(&self, labelled: bool) -> String {
        let mut v = serde_json::json!({"error": self.error});
        if labelled {
            v["engine"] = reference_label_json();
        }
        v.to_string()
    }

    pub(crate) fn response(&self, labelled: bool) -> Response<Body> {
        let mut resp = json(self.status, self.json(labelled));
        if self.retry_after {
            resp.headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from_static("1"));
        }
        resp
    }
}

/// A refusal of the edge itself, labelled when the engine is the reference
/// executor.
fn fail(state: &State, e: &OmError) -> Response<Body> {
    Failure::of_error(e).response(state.engine.is_reference())
}

fn error_response(e: &OmError) -> Response<Body> {
    Failure::of_error(e).response(false)
}

fn bodies_full() -> Response<Body> {
    let mut resp = json(
        StatusCode::TOO_MANY_REQUESTS,
        r#"{"error":{"code":"bodies_full","message":"the server holds as many bytes of request bodies as it may (body_budget_bytes); try again"}}"#
            .into(),
    );
    resp.headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static("1"));
    resp
}

/// 415, with the type the request named: `curl -d` and others name one of
/// their own unless told otherwise.
fn media_type(req: &Request<Incoming>) -> Response<Body> {
    let named = match field(req, "content-type") {
        Field::One(v) => {
            let shown: String = String::from_utf8_lossy(v).chars().take(128).collect();
            format!("{shown:?}")
        }
        _ => "more than one type".into(),
    };
    let mut resp = json(
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        serde_json::json!({"error": {"code": "media_type", "message": format!(
            "the request body must be application/json, or name no type; its Content-Type is {named}"
        )}})
        .to_string(),
    );
    resp.headers_mut()
        .insert(ACCEPT, HeaderValue::from_static("application/json"));
    resp
}

/// 415 for [`content_coded`], with what is taken (RFC 9110, 12.5.3).
fn content_coding() -> Response<Body> {
    let mut resp = json(
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        r#"{"error":{"code":"content_coding","message":"the request body must be sent as it is: no Content-Encoding is undone"}}"#
            .into(),
    );
    resp.headers_mut()
        .insert(ACCEPT_ENCODING, HeaderValue::from_static("identity"));
    resp
}

fn too_large(limit: usize) -> Response<Body> {
    json(
        StatusCode::PAYLOAD_TOO_LARGE,
        serde_json::json!({"error": {"code": "too_large",
            "message": format!("request body is larger than {limit} bytes")}})
        .to_string(),
    )
}

fn method_not_allowed(allow: &'static str) -> Response<Body> {
    let mut resp = json(
        StatusCode::METHOD_NOT_ALLOWED,
        r#"{"error":{"code":"method_not_allowed","message":"method not allowed on this route"}}"#
            .into(),
    );
    resp.headers_mut()
        .insert(ALLOW, HeaderValue::from_static(allow));
    resp
}

fn json(status: StatusCode, body: String) -> Response<Body> {
    let mut resp = Response::new(Full::new(Bytes::from(body)).boxed());
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    resp
}

fn text(status: StatusCode, body: &'static str) -> Response<Body> {
    let mut resp = Response::new(Full::new(Bytes::from_static(body.as_bytes())).boxed());
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_an_event_reports_is_a_typed_status_with_its_code_and_retry_hint() {
        let busy = Failure::of_event(&Event::Backpressure("sched.submit: full (k=1)".into()))
            .expect("backpressure is a failure");
        assert_eq!(busy.status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(busy.error["code"], "busy");
        assert!(busy.retry_after);

        let fault = Failure::of_event(&Event::EngineFault("drive.outcome: stopped (k=1)".into()))
            .expect("a fault is a failure");
        assert_eq!(fault.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(fault.error["code"], "engine_fault");
        assert_eq!(fault.error["message"], "drive.outcome: stopped (k=1)");
        assert!(!fault.retry_after);

        assert!(Failure::of_event(&Event::Token(1)).is_none());
    }

    /// GET /v1/engine states each kernel set under the arch the device
    /// probe answers. Only a build with a device backend tells that answer
    /// from none: the MLX CPU build does, without a device.
    #[tokio::test]
    async fn the_engine_route_keys_the_kernel_sets_by_the_probed_arch() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let arch = om_engine_sys::describe_accelerator_arch();
        let listed = crate::intel::kernel_sets_json(&machine, &arch);
        let state = State::new(
            EngineHandle::unlinked(),
            ServerConfig {
                machine: Some(machine),
                ..ServerConfig::default()
            },
        );
        let body = engine_info(&state, true).into_body().collect().await;
        let info: serde_json::Value = serde_json::from_slice(&body.unwrap().to_bytes()).unwrap();
        assert_eq!(info["kernel_sets"], listed);
    }

    /// Packet AIN-8: the need of the recorded load (b) beside its reserve, an
    /// engine that cannot be read, and none followed.
    #[test]
    fn the_working_memory_is_shown_beside_the_reserve_it_was_planned_with() {
        let planned = om_drive::PlannedMemory {
            weights_bytes: 799_886_088,
            page_pool_bytes: 126 * 786_432,
            snapshot_store_bytes: 2 * 20_201_472,
            states_outside_pool_bytes: 3 * 20_201_472,
            working_reserve_bytes: 116_601_440,
        };
        let read = |peak| {
            let watch = MemoryWatch::new(planned);
            watch.note(Ok(om_engine_sys::engine::MemoryStats {
                active_bytes: 999_966_009,
                cache_bytes: 33_553_779,
                peak_active_bytes: peak,
                cache_limit_bytes: None,
            }));
            memory_json(Some(&watch), true)
        };
        let at = read(1_116_585_320);
        assert_eq!(at["needed_bytes"], 116_601_440);
        assert_eq!(at["reserve_bytes"], 116_601_440);
        assert_eq!(at["reserve_passed"], false, "a need at the reserve");
        assert_eq!(at["peak_active_bytes"], 1_116_585_320);
        assert_eq!(at["kept_bytes"], 33_553_779);
        assert_eq!(read(1_116_585_321)["reserve_passed"], true);
        assert_eq!(read(0)["needed_bytes"], 116_601_440_i64 - 1_116_585_320);

        let watch = MemoryWatch::new(planned);
        watch.note(Err(OmError::Refused("engine.memory: (UNSUPPORTED)".into())));
        let unread = memory_json(Some(&watch), true);
        assert!(unread["unread"].as_str().unwrap().contains("UNSUPPORTED"));
        assert!(unread.get("needed_bytes").is_none());
        assert!(memory_json(None, true).is_null());
    }

    #[test]
    fn each_fault_count_is_reported_under_its_own_name() {
        let faults = Arc::new(crate::engine::Faults::default());
        faults.count_cancel_refusal();
        for _ in 0..2 {
            faults.count_pump_fault();
        }
        for _ in 0..3 {
            faults.count_lost_fault();
        }
        let info = BackendInfo {
            kind: EngineKind::Reference,
            regulator: "shadow",
            identity: "ab".into(),
            activation: "cd".into(),
            run_dir: "/r".into(),
            pages: 1,
            page_tokens: 16,
            max_running: 2,
            max_waiting: 3,
            token_budget: 5,
            max_positions: None,
            prefix: "dag",
            pipeline_depth: 1,
            pipeline_depth_asked: 2,
            no_step_ahead: Some("typed_index"),
            sched_policy: "fcfs-lazy-lru",
            ingress: 4,
            faults,
            liveness: Default::default(),
            record: None,
        };
        let j = backend_json(&info);
        assert_eq!(j["prefix"], "dag");
        assert_eq!(j["pipeline_depth"], 1);
        assert_eq!(j["pipeline_depth_asked"], 2);
        assert_eq!(j["no_step_ahead"], "typed_index");
        let open = BackendInfo {
            pipeline_depth: 2,
            no_step_ahead: None,
            sched_policy: "fcfs-lazy-lru",
            ..info
        };
        assert!(backend_json(&open)["no_step_ahead"].is_null());
        assert_eq!(j["cancel_refusals"], 1);
        assert_eq!(j["pump_faults"], 2);
        assert_eq!(j["lost_faults"], 3);
        assert_eq!(j["kind"], "reference-executor");
        assert_eq!(j["activation_digest"], "cd");
    }
}
