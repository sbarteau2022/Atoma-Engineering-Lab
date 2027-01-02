//! The harness as an entry for Google's Physical-Engineering's Last Exam:
//! `om-harness`'s agent loop behind version 1 of the kit's serve protocol.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. The protocol is the kit's `docs/protocol.md`
//! (google-research/ple at commit 40357c9).
//!
//! The evaluator opens one WebSocket per task. The loop runs here; every
//! command, file and application call it makes is asked of the evaluator and
//! happens in the task's own container ([`session`], [`tools`], [`mcp`]);
//! every model call goes out through the evaluator's proxy ([`egress`],
//! [`stream`], [`model`]). The loop, its budgets, its archive and its record
//! are `om-harness`'s, and nothing in it is changed for this.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod board;
pub mod certify;
pub mod code;
pub mod constraints;
pub mod context;
pub mod coordinate;
pub mod delegate;
pub mod deliverables;
pub mod delivery;
pub mod documents;
pub mod egress;
mod evidence;
pub mod fit;
pub mod gate;
pub mod givens;
pub mod grounds;
pub mod library;
pub mod mcp;
pub mod meter;
pub mod model;
pub mod packet;
pub mod plan;
mod quantity;
mod recall;
pub mod receipts;
pub mod second;
pub mod session;
#[cfg(test)]
mod stand;
pub mod stream;
pub mod team;
pub mod tools;
pub mod traced;
pub mod workspace;

use board::Board;
use egress::Proxies;
use model::Settings;
use plan::Desk;
use session::Session;
use std::io::{Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// What every task of a server shares.
pub struct Server {
    pub settings: Settings,
    pub key: String,
    pub proxies: Proxies,
    /// Each task's record goes in a new directory under this one.
    pub records: PathBuf,
    /// Whether that directory stays when the task ends. If not it is
    /// removed, and nothing of the run is left to read or replay.
    pub keep: bool,
}

impl Server {
    /// Serves tasks, one thread each, for as long as `listener` lives. A
    /// connection past [`MOST_OPEN`] open ones is refused.
    pub fn serve(self, listener: &TcpListener) {
        let server = Arc::new(self);
        let tasks = AtomicU64::new(0);
        let open = Arc::new(AtomicUsize::new(0));
        for stream in listener.incoming() {
            let stream = match stream {
                Ok(stream) => stream,
                Err(e) => {
                    eprintln!("om-ple: a connection was not accepted: {e}");
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    continue;
                }
            };
            let place = Place(open.clone());
            if open.fetch_add(1, Ordering::Relaxed) >= MOST_OPEN {
                refuse(stream);
                continue;
            }
            let server = server.clone();
            let number = tasks.fetch_add(1, Ordering::Relaxed);
            std::thread::spawn(move || {
                let _place = place;
                if let Err(e) = server.task(stream, number) {
                    eprintln!("om-ple: connection {number}: {e}");
                }
            });
        }
    }

    fn task(&self, stream: TcpStream, number: u64) -> Result<(), String> {
        let (session, task, owner) = Session::serve(stream)?;
        let record =
            self.records
                .join(format!("{}-{}-{number}", since_epoch(), std::process::id()));
        // The record holds the task's text: for this account alone.
        if let Err(why) = om_private::keep(&record) {
            session.log(&format!("om-ple: {why}"));
            session.finish(&format!("No final answer was made: {why}"));
            drop(session);
            let _ = owner.join();
            return Ok(());
        }
        // A panic must not leave the evaluator waiting for `done`.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            plan::run_task(Desk {
                session: session.clone(),
                task,
                settings: self.settings.clone(),
                key: self.key.clone(),
                proxies: self.proxies.clone(),
                records: record.clone(),
                board: Board::new(record.join("board.jsonl")),
                deliverables: Vec::new(),
                loose: Vec::new(),
                templates: Vec::new(),
                copies: Default::default(),
                readbacks: Default::default(),
                sources: Default::default(),
                opening: workspace::Opening::default(),
                runs: AtomicU64::new(0),
                groups: AtomicU64::new(0),
                documents: AtomicU64::new(0),
                checks: Mutex::new(()),
                users: AtomicU32::new(0),
                walled: OnceLock::new(),
                meters: meter::Meters::default(),
                team: Mutex::new(None),
                second: Mutex::new(None),
            })
        }))
        .unwrap_or_else(|_| Err("the run broke off (a defect in the harness)".to_string()));
        match ran {
            Ok(answer) => session.finish(&answer),
            Err(why) => {
                session.log(&format!("om-ple: {why}"));
                session.finish(&format!("No final answer was made: {why}"));
            }
        }
        drop(session);
        let _ = owner.join();
        if self.keep {
            eprintln!("om-ple: the record is kept at {}", record.display());
        } else if let Err(e) = std::fs::remove_dir_all(&record) {
            // An entry keeps its record on a 1 GB scratch disk that the next
            // task needs too. A task that never opened a run has none.
            if e.kind() != std::io::ErrorKind::NotFound {
                eprintln!("om-ple: {} was not removed: {e}", record.display());
            }
        }
        Ok(())
    }
}

/// The most connections open at once. An evaluator opens one for a task.
pub const MOST_OPEN: usize = 64;

/// One of the [`MOST_OPEN`] places, given back when dropped.
struct Place(Arc<AtomicUsize>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Answers a connection for which there is no place.
fn refuse(mut stream: TcpStream) {
    let wait = Some(std::time::Duration::from_millis(100));
    let _ = stream.set_write_timeout(wait);
    let _ = stream.set_read_timeout(wait);
    let _ = stream.write_all(
        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    );
    let _ = stream.shutdown(std::net::Shutdown::Write);
    // What was sent to us is taken, or the close would discard the answer.
    let _ = stream.read(&mut [0; 4096]);
    eprintln!("om-ple: a connection was refused: {MOST_OPEN} are open");
}

/// Seconds of the wall clock, so that a kept record's name is not one an
/// earlier process of the same number gave.
fn since_epoch() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
