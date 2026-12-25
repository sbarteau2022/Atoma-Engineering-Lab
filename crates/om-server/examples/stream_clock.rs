//! When a streamed token is in the client's hands, by the clock (packet
//! XPORT-3, ONE_MIND.md §8.4.56; results in `evidence/xport/tls/`).
//!
//! Provenance: written in this repository (2026-12-25, packet XPORT-3).
//!
//! ```text
//! stream_clock serve   --listen ADDR --every-us N [--tls-cert F --tls-key F]
//!                      [--tokenizer-dir DIR --records DIR]
//! stream_clock measure --addr ADDR --http 1|2 [--ca F] --streams N --tokens N
//! ```
//!
//! `serve` is this crate's own listener with a clock in the engine's place: it
//! takes a request and then, every N microseconds and for the first time
//! after N, sends one token whose id is the time it was made (microseconds
//! since 1970, the low 32 bits). No model runs and no reply means anything;
//! what is measured is the way of a token from the engine's side of the
//! channel to the client. `measure` is the client: it opens its connections
//! (HTTP/2: one for all streams, HTTP/1.1: one each), sends all requests at
//! once, reads each id against its own clock and prints one line. Both run on
//! one machine, so the clock is one. The server in `evidence/xport/tls/peer/`
//! sends the same bytes from Go's `net/http` at the same pace, and is measured
//! by the same client. With N = 0 the bytes differ: this crate's server puts
//! the tokens that are ready into one event, up to 64, and the peer sends an
//! event for each.
//!
//! With `--records` a chat request that is in one of the relay records under
//! DIR (`*/record`, packet RELAY-1) is answered with the tokens of the reply
//! an API model gave to it then, so that a client this repository did not
//! write can read a real reply streamed and whole
//! (`evidence/xport/tls/interop.sh`). One that is not there is refused.

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::{http1, http2};
use hyper::Request;
use hyper_util::rt::{TokioExecutor, TokioIo};
use om_server::tls::TlsEdge;
use om_server::{relay, EngineHandle, Event, FinishReason, ServerConfig, Submission, TextEdge};
use std::collections::HashMap;
use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::rustls::crypto::aws_lc_rs;
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, ServerName};
use tokio_rustls::rustls::version::TLS13;
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use tokio_rustls::TlsConnector;

type Fault = Box<dyn Error + Send + Sync>;

trait Wire: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Wire for T {}

fn now() -> u32 {
    let us = SystemTime::now().duration_since(UNIX_EPOCH);
    us.expect("the clock is past 1970").as_micros() as u32
}

/// The value of `--name`.
fn flag(name: &str) -> Option<String> {
    let mut args = std::env::args().skip_while(|a| a != name);
    args.next().and_then(|_| args.next())
}

fn number(name: &str) -> Result<u64, Fault> {
    let v = flag(name).ok_or(format!("{name} N is needed"))?;
    Ok(v.parse().map_err(|e| format!("{name} {v}: {e}"))?)
}

#[tokio::main]
async fn main() -> Result<(), Fault> {
    match std::env::args().nth(1).as_deref() {
        Some("serve") => serve().await,
        Some("measure") => measure().await,
        _ => Err("usage: stream_clock serve|measure ... (see the top of the source)".into()),
    }
}

async fn serve() -> Result<(), Fault> {
    let addr: SocketAddr = flag("--listen").ok_or("--listen ADDR is needed")?.parse()?;
    let every = Duration::from_micros(number("--every-us")?);
    let tls = match (flag("--tls-cert"), flag("--tls-key")) {
        (Some(cert), Some(key)) => Some(Arc::new(TlsEdge::load(cert.as_ref(), key.as_ref())?)),
        _ => None,
    };
    let text = match flag("--tokenizer-dir") {
        Some(dir) => Some(Arc::new(TextEdge::load(dir.as_ref())?)),
        None => None,
    };
    let said = match (&text, flag("--records")) {
        (Some(text), Some(dir)) => Some(Arc::new(recorded(text, dir.as_ref())?)),
        _ => None,
    };
    let (engine, mut taken) = EngineHandle::channel(64);
    let cfg = ServerConfig {
        tls,
        text,
        max_new_tokens: 1_000_000,
        ..ServerConfig::default()
    };
    tokio::spawn(async move {
        while let Some(sub) = taken.recv().await {
            tokio::spawn(answer(sub, every, said.clone()));
        }
    });
    let listener = TcpListener::bind(addr).await?;
    println!("listening {}", listener.local_addr()?);
    om_server::serve(listener, engine, cfg, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await?;
    Ok(())
}

/// The recorded replies in token space, by the tokens of what was asked.
type Said = HashMap<Vec<u32>, Vec<u32>>;

fn recorded(text: &TextEdge, dir: &Path) -> Result<Said, Fault> {
    let (mut said, mut asked) = (Said::new(), 0);
    for session in std::fs::read_dir(dir)? {
        for x in relay::verify(&session?.path().join("record"))?.exchanges {
            asked += 1;
            let Some(answer) = x.outcome.ok().filter(|a| a.status == 200) else {
                continue;
            };
            // Without what the model thought first: the template opens the
            // reply after an empty thought.
            let mut whole: serde_json::Value = serde_json::from_slice(&answer.body)?;
            let message = &mut whole["choices"][0]["message"];
            if let Some(m) = message.as_object_mut() {
                m.remove("reasoning_content");
            }
            match text.forced_reply(&x.request, message) {
                Ok(f) => drop(said.insert(f.prompt, f.reply)),
                Err(e) => println!("left out: exchange {}: {e}", x.seq),
            }
        }
    }
    println!("replies {} of {asked} recorded exchanges", said.len());
    Ok(said)
}

async fn answer(sub: Submission, every: Duration, said: Option<Arc<Said>>) {
    let reply = match &said {
        None => None,
        Some(said) => match said.get(&sub.request.prompt_tokens) {
            Some(reply) => Some(reply),
            None => {
                let why = om_ir::OmError::Refused("this request is in no record".into());
                let _ = sub.events.send(Event::Error(why)).await;
                return;
            }
        },
    };
    let _ = sub.events.send(Event::Admitted).await;
    let first = tokio::time::Instant::now() + every;
    let mut clock = (!every.is_zero()).then(|| tokio::time::interval_at(first, every));
    let mut reason = FinishReason::Length;
    for i in 0..sub.request.max_new_tokens as usize {
        if let Some(clock) = &mut clock {
            clock.tick().await;
        }
        let token = match reply {
            None => now(),
            Some(ids) => ids[i],
        };
        if sub.events.send(Event::Token(token)).await.is_err() {
            return;
        }
        if reply.is_some() && sub.request.stop_tokens.contains(&token) {
            reason = FinishReason::Stop;
            break;
        }
    }
    let end = Event::Done {
        reason,
        prefix_hit_tokens: 0,
    };
    let _ = sub.events.send(end).await;
}

/// What one stream came to, in microseconds.
struct Seen {
    head: u64,
    delays: Vec<u32>,
    events: usize,
}

async fn measure() -> Result<(), Fault> {
    let addr: SocketAddr = flag("--addr").ok_or("--addr ADDR is needed")?.parse()?;
    let (http, streams) = (number("--http")?, number("--streams")?);
    let tokens = number("--tokens")?;
    let ca = flag("--ca");
    let config = match &ca {
        None => None,
        Some(file) => {
            let mut roots = RootCertStore::empty();
            roots.add(CertificateDer::from_pem_file(file)?)?;
            let provider = Arc::new(aws_lc_rs::default_provider());
            let mut c = ClientConfig::builder_with_provider(provider)
                .with_protocol_versions(&[&TLS13])?
                .with_root_certificates(roots)
                .with_no_client_auth();
            let name = if http == 2 { "h2" } else { "http/1.1" };
            c.alpn_protocols = vec![name.into()];
            Some(TlsConnector::from(Arc::new(c)))
        }
    };
    let open = || async {
        let from = Instant::now();
        let tcp = TcpStream::connect(addr).await?;
        tcp.set_nodelay(true)?;
        let io: Box<dyn Wire> = match &config {
            None => Box::new(tcp),
            Some(tls) => {
                let name = ServerName::try_from("localhost")?;
                Box::new(tls.connect(name, tcp).await?)
            }
        };
        Ok::<_, Fault>((TokioIo::new(io), from.elapsed()))
    };
    let body = format!(r#"{{"prompt_tokens":[1],"max_new_tokens":{tokens},"stream":true}}"#);
    let scheme = if ca.is_some() { "https" } else { "http" };
    let req = |uri: String| {
        Request::post(uri)
            .header("host", "localhost")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body.clone())))
    };
    // One that is not counted: the first handshake of a process also pays for
    // the start of its cryptography.
    drop(open().await?);
    let (mut calls, mut opened) = (Vec::new(), Vec::new());
    if http == 2 {
        let (io, took) = open().await?;
        opened.push(took);
        let (to, conn) = http2::handshake(TokioExecutor::new(), io).await?;
        tokio::spawn(conn);
        for _ in 0..streams {
            let mut to = to.clone();
            let mut req = req(format!("{scheme}://localhost/v1/generate"))?;
            req.headers_mut().remove("host");
            calls.push(tokio::spawn(async move {
                let from = Instant::now();
                let resp = to.send_request(req).await?;
                read(resp, from).await
            }));
        }
    } else {
        let mut ready = Vec::new();
        for _ in 0..streams {
            let (io, took) = open().await?;
            opened.push(took);
            let (to, conn) = http1::handshake(io).await?;
            tokio::spawn(conn);
            ready.push(to);
        }
        for mut to in ready {
            let req = req("/v1/generate".into())?;
            calls.push(tokio::spawn(async move {
                let from = Instant::now();
                let resp = to.send_request(req).await?;
                read(resp, from).await
            }));
        }
    }
    let from = Instant::now();
    let (mut heads, mut delays, mut events) = (Vec::new(), Vec::new(), 0);
    for call in calls {
        let seen = call.await??;
        if seen.delays.len() as u64 != tokens {
            return Err(format!("{} of {tokens} tokens came", seen.delays.len()).into());
        }
        heads.push(seen.head);
        delays.extend(seen.delays.iter().map(|&d| u64::from(d)));
        events += seen.events;
    }
    let all = from.elapsed();
    let opened: Vec<u64> = opened.iter().map(|d| d.as_micros() as u64).collect();
    println!(
        "{scheme}\t{http}\t{streams}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.0}",
        at(&opened, 50),
        at(&heads, 50),
        at(&delays, 50),
        at(&delays, 99),
        at(&delays, 100),
        delays.len() as f64 / events as f64,
        delays.len() as f64 / all.as_secs_f64(),
    );
    Ok(())
}

/// The value that `percent` of them do not exceed.
fn at(values: &[u64], percent: usize) -> u64 {
    let mut v = values.to_vec();
    v.sort_unstable();
    v[(v.len() * percent).div_ceil(100).clamp(1, v.len()) - 1]
}

async fn read(resp: hyper::Response<hyper::body::Incoming>, from: Instant) -> Result<Seen, Fault> {
    let head = from.elapsed().as_micros() as u64;
    if resp.status() != 200 {
        return Err(format!("status {}", resp.status()).into());
    }
    let mut seen = Seen {
        head,
        delays: Vec::new(),
        events: 0,
    };
    let (mut body, mut held) = (resp.into_body(), Vec::new());
    while let Some(frame) = body.frame().await {
        let Ok(data) = frame?.into_data() else {
            continue;
        };
        let now = now();
        held.extend_from_slice(&data);
        while let Some(end) = held.windows(2).position(|w| w == b"\n\n") {
            let event: Vec<u8> = held.drain(..end + 2).collect();
            let event = std::str::from_utf8(&event)?;
            if event.starts_with("event: done") {
                return Ok(seen);
            }
            let Some(ids) = event.strip_prefix("event: token\ndata: {\"t\":[") else {
                continue;
            };
            seen.events += 1;
            for id in ids.trim_end().trim_end_matches("]}").split(',') {
                seen.delays.push(now.wrapping_sub(id.parse()?));
            }
        }
    }
    Err("the stream ended without its last event".into())
}
