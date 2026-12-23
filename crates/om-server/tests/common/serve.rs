//! A tiny listener-only test server: bind a loopback port, spawn `om_server::serve`
//! on it, and hand back the address plus a shutdown handle. Shared by the
//! text-route and transport tests, which both need an engine handle they
//! already have and a `ServerConfig` they already built.
//!
//! Provenance: written in this repository, 2026-12-22, by a recorded refactor
//! session of work corpus c3 (evidence/mem/corpus-c3), from helpers that the
//! test files of this crate each carried; merged and checked by hand.

use om_server::{serve, EngineHandle, ServerConfig};
use std::net::SocketAddr;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

pub const WAIT: Duration = Duration::from_secs(10);

pub struct Running {
    pub addr: SocketAddr,
    pub stop: Option<oneshot::Sender<()>>,
    pub task: JoinHandle<std::io::Result<()>>,
}

impl Running {
    /// Stops the listener (open responses finish) and waits for `serve` to
    /// return, propagating its result (an error when a stream outlives the
    /// drain timeout).
    pub async fn shutdown(mut self) -> std::io::Result<()> {
        let _ = self.stop.take().expect("shutdown once").send(());
        tokio::time::timeout(WAIT, self.task)
            .await
            .expect("serve returns after shutdown")
            .expect("serve task")
    }
}

/// Binds a loopback listener and spawns `serve` on it with the given engine
/// handle and server config.
pub async fn start(engine: EngineHandle, cfg: ServerConfig) -> Running {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel::<()>();
    let task = tokio::spawn(serve(listener, engine, cfg, async move {
        let _ = stopped.await;
    }));
    Running {
        addr,
        stop: Some(stop),
        task,
    }
}
