//! Run seal (packet SEAL, ONE_MIND.md §8.4): one record that binds a harness
//! run to the server run records that served its model calls.
//!
//! Provenance: written in this repository (2026-12-24, packet SEAL). No
//! source file is carried.
//!
//! # What it binds
//!
//! A run made with `om-loop --seal` (the plan's sealed option, loop plan
//! version 21 or later) records, for every model attempt, a `Sealed` entry: the edge's request id and, when the
//! driver admitted the request, the server's record id and the driver's
//! ticket (`x-om-record`, `x-om-ticket`). The server's run directory holds
//! `record-id.bin` and `edge.log` (crates/om-server/src/edge_log.rs) beside
//! the run record. [`build`] reads both sides and joins every call by four
//! independent facts, each refused by name when it does not hold:
//!
//! 1. the record id names one of the server directories given;
//! 2. that directory's admission log has a frame for the ticket, and the
//!    frame's edge id is the request id the harness recorded;
//! 3. the frame's body digest is the SHA-256 of a request the harness's
//!    transcript kept, in transcript order (the bytes the harness sent are
//!    the bytes the server received);
//! 4. the frame's prompt digest is the digest of the prompt the scheduler's
//!    input log admitted under that ticket (the tokens the server tokenized
//!    are the tokens it ran).
//!
//! The seal then binds the core log's receipt of the request (its digest
//! chains every step that served it) when the run record closed it.
//!
//! # The times (packet TAP, version 2)
//!
//! Where a side has a `times.log` (`om_times`), the seal binds its head, so
//! an edited or cut one is a field that differs. The log must stand beside
//! what it is sealed with: a server's names the record's identity, a run's
//! names the plan, and the requests of a run's calls are the transcript's, in
//! order. A side that was not timed is sealed as absent.
//!
//! # What verifying means
//!
//! [`verify`] matches the server directories given to the records the seal
//! names (by record id, so their order does not matter; a record with no
//! directory and a directory the seal does not name are refused), rebuilds
//! the seal body from the two sides and compares it with the stored body field
//! by field, naming the first field that differs. [`sign`] and [`steps`] do
//! the same before they act; `steps` asks for no signature. The
//! loop side is replayed (`replay_loop` gives the same chain). Of the server
//! side, the core log and the input log are checked against the manifest's
//! heads (each chain is whole and ends where the manifest says) and
//! `edge.log` against its own chain; the other logs are not read. Recomputing
//! the engine's steps is `om-server verify`, which needs the model, and is
//! named, not done, here.
//!
//! # Authentication (from the security packet, 2026-12-24)
//!
//! The seal ends with a list of signatures: `auth_count:u8`, then per entry
//! `alg:u16 key_id:[u8;32] len:u32 bytes`. Each entry signs
//! SHA-256("om-seal-auth-v1" 0x00 alg key_id body_digest) ([`auth`], with
//! the algorithm numbers of ONE_MIND.md §8.4.48.1: ECDSA P-256 and P-384,
//! Ed25519, ML-DSA-65, HMAC-SHA-256). Every entry present is checked against
//! the keys the caller trusts, none is skipped. The caller states what it
//! requires ([`Requirement`]): a seal with no signature never satisfies a
//! caller that asked for one, so stripping the list is not an edit nobody
//! sees; and a requirement of two algorithms is two entries that both hold.
//! A list holds one entry per key: a second is refused, so nobody without a
//! key can make one signature count twice.
//!
//! # Completeness
//!
//! A chain that lost its newest entries still verifies. A closed run's
//! admission log is therefore checked against its input and decision logs,
//! whose heads the manifest holds: one whole frame per request the scheduler
//! took (a submit it refused has none), or [`ServerRun::open`] refuses it, as it
//! does when the core log holds the receipt of a request that was not taken.
//! Every frame's prompt is the one the scheduler was given, in a run closed
//! or not. [`Verified::unclaimed`] counts the admitted
//! requests no call of the harness run names.
//!
//! # Stated limits
//!
//! - **Spans are bound, not checked against the body.** A request a server
//!   took as `SubmitTyped` (the typed-DAG prefix index, `--prefix dag`) joins
//!   its admission frame on its prompt like a plain `Submit`. Its spans are
//!   held by the input log, whose head the manifest holds, so a changed span
//!   is refused; nothing here rebuilds them from the request body.
//! - **An unclosed run may lack its last admissions.** A kill can fall between
//!   the scheduler's admission and the frame's sync, so the check above is for
//!   closed runs only: on an unclosed one a cut tail and a crash look alike.
//! - **A run whose admission log could not be written does not seal.** The
//!   server refuses that request's reply, but the input log still names it.
//! - **A seal is named by its body's digest, not its file's.** Anyone can turn
//!   an ECDSA signature (r, s) into (r, n-s), which holds too: other bytes,
//!   the same body, the same key's word.
//! - **A request no call was served for is not bound** in a run that was not
//!   timed: the transcript may hold others than were there at sealing. A timed
//!   run's `times.log` names each request.
//! - **Who signs.** Unsigned, the seal detects an edit relative to a seal
//!   digest someone holds; it does not say who made it. Signed, it says which
//!   key vouched for the body, and only as far as the caller's trust in that
//!   key goes. The signer rebuilds the body from both sides before it signs
//!   (`om-seal sign`), so a key never vouches for a body it did not check.
//! - **Plain content digests.** Body and prompt digests are unkeyed SHA-256,
//!   guessable for a known prompt. Fine inside the client's own run
//!   directories; a seal that leaves that trust domain needs keyed digests
//!   first (as the history crossing rule says).
//! - **An unclosed run is sealed to its last checkpoint.** [`ServerRun::open`]
//!   refuses a directory without `manifest.bin` by name; a run that died
//!   (packet SYS, the system gate's crash leg) is opened with
//!   [`ServerRun::open_unclosed`], which reads its logs up to the last whole
//!   checkpoint (`om_drive::journal`) and stands that checkpoint's digest
//!   where a closed run's manifest digest goes, marked `unclosed`. A call
//!   whose admission lies past that checkpoint is refused by name: the
//!   record of it died with the server. Its replay is checked by
//!   `om-server verify-run --unclosed`, not here.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};

pub mod auth;
mod codec;
mod join;
mod runs;
pub use auth::{Signer, TrustedKey};
pub use join::{build, sign, steps, verify, Verified};
pub use runs::{read_file, LoopRun, ServerRun};

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("seal: {what} ({detail})"))
}

fn sha(parts: &[&[u8]]) -> Digest32 {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    Digest32(h.finalize().into())
}

/// One server run directory, as the seal binds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedRecord {
    pub record: Digest32,
    pub identity: Digest32,
    pub activation: Digest32,
    /// The digest of `manifest.bin`, which names every log's head.
    pub manifest: Digest32,
    /// Packet SYS: the run did not close; `manifest` is the digest of its
    /// last whole checkpoint (`om_drive::journal::Checkpoint::digest`).
    pub unclosed: bool,
    pub edge_head: Digest32,
    pub edge_frames: u64,
    /// The head of its times log, when it was timed.
    pub times: Option<Digest32>,
}

/// Where a call was served, when the driver admitted it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedAt {
    /// Index into [`SealBody::records`].
    pub record: u16,
    pub ticket: u64,
    /// The admission frame's digest.
    pub frame: Digest32,
    /// The transcript request (0-based, in file order) the frame's body is.
    pub transcript: u32,
    /// The core log's receipt of the request (its last attempt), when the
    /// run record closed it.
    pub core: Option<Digest32>,
}

/// One model attempt of the harness run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedCall {
    pub turn: u32,
    pub attempt: u32,
    pub request_id: Option<u64>,
    pub at: Option<ServedAt>,
}

/// What a seal says, without its signatures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealBody {
    /// The plan digest the loop log's Open entry names.
    pub plan: Digest32,
    pub loop_head: Digest32,
    pub loop_entries: u64,
    /// The head of the run's times log, when it was timed.
    pub times: Option<Digest32>,
    pub records: Vec<SealedRecord>,
    pub calls: Vec<SealedCall>,
}

/// One signature entry of the list ([`auth`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthEntry {
    pub alg: u16,
    pub key_id: [u8; 32],
    pub bytes: Vec<u8>,
}

/// A seal as stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seal {
    pub body: SealBody,
    pub auth: Vec<AuthEntry>,
}

/// What the caller of [`verify`] requires of the signature list. Whatever
/// it requires, every entry present must hold under a key it trusts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Requirement {
    /// No signature is required.
    Unsigned,
    /// At least one signature that holds.
    Signed,
    /// For each algorithm number listed, at least one signature of it that
    /// holds: two algorithms is two entries that must both hold.
    All(Vec<u16>),
}
