//! The loop that takes connections, and how an answer is framed on them.
//!
//! Provenance: written in this repository (packets SERVE and XPORT-1), moved
//! here from `om-server` on 2026-12-25 (packet EDGE-2) so that every edge
//! has the one loop.

use std::future::Future;
use std::io::{stderr, Write};
use std::sync::Arc;
use std::time::Duration;

use hyper::body::Body;
use hyper::header::{HeaderValue, CONNECTION, CONTENT_LENGTH};
use hyper::{Method, Request, Response, Version};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Hands each connection to `take` with its place, until `shutdown`
/// resolves; the listener is closed when this returns. Of `most` places each
/// open connection holds one. A place first, then a connection to put in it:
/// one that has none waits in the kernel's queue and costs this process
/// nothing. `who` stands before what is said on stderr.
pub async fn accept(
    listener: TcpListener,
    most: u32,
    who: &str,
    shutdown: impl Future<Output = ()>,
    mut take: impl FnMut(TcpStream, OwnedSemaphorePermit),
) {
    let places = Arc::new(Semaphore::new(most as usize));
    tokio::pin!(shutdown);
    // The accept error that lasts now; empty while connections are taken.
    let mut failing = String::new();
    loop {
        let place = async {
            let place = places.clone().acquire_owned().await;
            (place.expect("never closed"), listener.accept().await)
        };
        tokio::select! {
            (place, accepted) = place => match accepted {
                Ok((stream, _peer)) => {
                    if !failing.is_empty() {
                        failing.clear();
                        let _ = writeln!(stderr(), "{who}: accepting again");
                    }
                    // Events are small writes; do not let Nagle hold them back.
                    if let Err(e) = stream.set_nodelay(true) {
                        let _ = writeln!(stderr(), "{who}: set_nodelay failed: {e}");
                    }
                    take(stream, place);
                }
                // Per-connection accept errors (reset before accept, fd
                // pressure) must not stop the listener.
                Err(e) => {
                    let line = format!("{who}: accept failed: {e}");
                    if failing != line {
                        // Not `eprintln!`, which panics when nobody reads.
                        let _ = writeln!(stderr(), "{line}");
                        failing = line;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            },
            () = &mut shutdown => return,
        }
    }
}

/// What of a request decides how its answer is framed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Framing {
    no_body: bool,
    body_due: bool,
}

impl Framing {
    pub fn of<B: Body>(req: &Request<B>) -> Framing {
        Framing {
            // hyper takes the body off an answer to HEAD on HTTP/1.1 and
            // sends it on HTTP/2, where the client then breaks off the
            // stream.
            no_body: req.method() == Method::HEAD && req.version() == Version::HTTP_2,
            body_due: req.version() < Version::HTTP_2 && !req.body().is_end_stream(),
        }
    }

    /// Whether the request is an HTTP/1.x one that has a body.
    pub fn body_due(self) -> bool {
        self.body_due
    }

    /// The answer as it goes out, whatever made it. `body_read`: the
    /// request's body was read to its end.
    pub fn finish<B: Body + Default>(self, mut resp: Response<B>, body_read: bool) -> Response<B> {
        // hyper closes a connection whose request body was not read to its
        // end, unless the rest had already come, and does not say so. Told
        // here; hyper then always closes (RFC 9112, 9.6).
        if self.body_due && !body_read {
            resp.headers_mut()
                .insert(CONNECTION, HeaderValue::from_static("close"));
        }
        if self.no_body {
            // The length of the body a GET would have had, as on HTTP/1.1.
            let length = resp.body().size_hint().exact();
            *resp.body_mut() = B::default();
            if let Some(n) = length {
                resp.headers_mut()
                    .insert(CONTENT_LENGTH, HeaderValue::from(n));
            }
        }
        resp
    }
}
