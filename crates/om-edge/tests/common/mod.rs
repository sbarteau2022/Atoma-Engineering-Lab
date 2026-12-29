//! What the tests of `om-edge` share: a folder, a gate, a listener built of
//! the crate's own parts, a client on a real socket, and this test run again
//! as a process of its own.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-edge).

#![allow(dead_code)] // Each test file uses its own part.

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Request, Response, Version};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use om_edge::limits::EdgeLimits;
use om_edge::listen::{accept, Framing};
use om_gate::{CredentialDigest, Gate, Principals, RefusalRate, Role, Route};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

pub const WAIT: Duration = Duration::from_secs(10);
pub const ANSWER: &str = "hello";

pub const OWNER: &str = "an-owner-of-the-edge-tests-0123456789";
pub const VIEWER: &str = "a-viewer-of-the-edge-tests-0123456789";

/// One route anyone may ask, and one only an owner may.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Public,
    Act,
}

impl Route for Class {
    const EDGE: &'static str = "test-edge";
    const ALL: &'static [Class] = &[Class::Public, Class::Act];
    type NoGate = Infallible;

    fn word(self) -> &'static str {
        match self {
            Class::Public => "public",
            Class::Act => "act",
        }
    }

    fn public(self) -> bool {
        self == Class::Public
    }

    fn opens_to(self, role: Role) -> bool {
        self == Class::Public || role == Role::Owner
    }
}

pub struct Dir(pub PathBuf);

impl Dir {
    pub fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("om-edge-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn gate(dir: &Dir, rate: RefusalRate) -> Gate<Class> {
    let mut text = format!("{}\n", om_gate::FILE_HEADER);
    for (role, name, token) in [("owner", "o", OWNER), ("viewer", "v", VIEWER)] {
        let digest = CredentialDigest::of(token.as_bytes()).digest();
        text += &format!("{role} {name} {digest}\n");
    }
    let principals = Principals::parse(text.as_bytes()).unwrap();
    Gate::open_at_rate(&principals, &dir.0.join("log"), rate).unwrap()
}

/// A listener made as the edges make theirs: the record applied, the accept
/// loop with its places, every answer framed. `/read` reads the request's
/// body; every other path leaves it.
pub async fn listen(limits: EdgeLimits) -> (SocketAddr, oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel::<()>();
    let mut builder = Builder::new(TokioExecutor::new());
    limits.apply(&mut builder);
    let builder = Arc::new(builder);
    tokio::spawn(async move {
        let stopped = async move {
            let _ = stopped.await;
        };
        accept(
            listener,
            limits.max_connections,
            "test",
            stopped,
            |stream, place| {
                let builder = builder.clone();
                tokio::spawn(async move {
                    let _place = place;
                    let conn = builder.serve_connection(TokioIo::new(stream), service_fn(answer));
                    let _ = conn.await;
                });
            },
        )
        .await;
    });
    (addr, stop)
}

async fn answer(req: Request<Incoming>) -> Result<Response<Full<Bytes>>, hyper::Error> {
    let framing = Framing::of(&req);
    let read = req.uri().path() == "/read";
    if read {
        req.into_body().collect().await?;
    }
    let resp = Response::new(Full::new(Bytes::from_static(ANSWER.as_bytes())));
    Ok(framing.finish(resp, read))
}

/// One `GET /` on a connection of its own, closed before this returns.
pub async fn get(addr: SocketAddr, version: Version) -> Result<(u16, Bytes), String> {
    let stream = TcpStream::connect(addr).await.map_err(|e| e.to_string())?;
    let io = TokioIo::new(stream);
    let h2 = version == Version::HTTP_2;
    let req = Request::builder()
        .uri(if h2 {
            format!("http://{addr}/")
        } else {
            "/".into()
        })
        .header("host", addr.to_string())
        .body(Full::<Bytes>::default())
        .unwrap();
    let asked = async {
        let (resp, conn) = if h2 {
            let (mut send, conn) =
                hyper::client::conn::http2::handshake(TokioExecutor::new(), io).await?;
            let conn = tokio::spawn(conn);
            (send.send_request(req).await?, conn)
        } else {
            let (mut send, conn) = hyper::client::conn::http1::handshake(io).await?;
            let conn = tokio::spawn(conn);
            (send.send_request(req).await?, conn)
        };
        let status = resp.status().as_u16();
        let body = resp.into_body().collect().await?.to_bytes();
        // The sender is gone, so the connection ends and gives its place up.
        let _ = conn.await;
        Ok::<_, hyper::Error>((status, body))
    };
    match tokio::time::timeout(WAIT, asked).await {
        Ok(r) => r.map_err(|e| format!("{e:?}")),
        Err(_) => Err("no answer".into()),
    }
}

/// Set in the process [`again`] starts, to the role the test plays there.
pub const CHILD: &str = "OM_EDGE_CHILD";

/// This test binary run again for the one test `test`, in a shell that did
/// `before` first: what a process inherits is set from outside it.
pub fn again(test: &str, before: &str) -> Command {
    let mut command = Command::new("sh");
    command
        .args(["-c", &format!("{before}; exec \"$0\" \"$@\"")])
        .arg(std::env::current_exe().unwrap())
        .args([test, "--exact", "--nocapture"])
        .env(CHILD, "1");
    command
}
