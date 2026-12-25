//! Who may ask: the sign-in gate an edge puts in front of every route.
//!
//! Provenance: written in this repository. It came out of `om-server`
//! (packets SEC-1 and HARDEN-1, 2026-12-23 and 24) in packet GATE
//! (2026-12-24, ONE_MIND.md §8.4.55), so that the server's edge and the app
//! edge use one gate. No source file is carried from another repository.
//!
//! The first thing a request meets, once its framing and where it was sent
//! have been looked at ([`origin`]), is one pure function, [`decide`], over
//! three typed values: the [`Policy`], the class of the route ([`Route`],
//! which each edge names for itself) and what the request [`Presented`]. The
//! verdict is appended to a chained log before anything acts on it: always for
//! a principal, and for anyone else up to the rate below. Only an admission, or
//! an edge that says it has no gate, yields an [`Admitted`] request. An edge
//! whose handlers take `Admitted<C, Request>` and nothing else has no handler
//! that reads a body before the gate was asked: it would not compile.
//!
//! This crate knows no HTTP. An edge hands it the bytes of a field and
//! answers what it says.
//!
//! Records are canonical binary (integers little-endian, every enum one tag
//! byte, tag 0 never used). A decoder refuses an unknown magic, version or
//! tag at its offset, input that ends inside a field, and bytes after the
//! last field.
//!
//! ```text
//! name     = len:u8 (1..=32)  bytes ([a-z0-9][a-z0-9._-]*)
//! policy   = "om-edge-policy" version:u16 (=2)  edge:name
//!            classes:u8 (1..=16) name*  public:u16
//!            principals:u16 (0..=256) principal*
//! principal= role:u8 (1 viewer, 2 operator, 3 owner)  name:name
//!            digest:32  routes:u16
//! decision = "om-edge-decision" version:u16 (=2)  seq:u64  prev:32
//!            policy:32  route:u8  shown  verdict
//! shown    = 0x01 none | 0x02 malformed | 0x03 too long
//!          | 0x04 digest:32 | 0x05 unread (the route is public)
//! verdict  = 0x01 who | 0x02 cause:u8 (1..=5)
//! who      = 0x01 anonymous | 0x02 digest:32
//! log      = "om-edge-log" version:u16 (=2)  policy_len:u32  policy  frame*
//! frame    = body_len:u32 (<= 158)  body  SHA-256(body):32
//! ```
//!
//! Bit `n - 1` of a mask is the class with tag `n`. The first frame's `prev`
//! is SHA-256 of everything before it, so the head of a log covers the policy
//! the log ran under. Version 1 (one credential, no names, a first `prev` of
//! zero) is read by [`verify`] and written by nothing.
//!
//! A decision holds no time, no address and no byte of the request; a token
//! is held and written only as [`CredentialDigest`].
//!
//! # What this does not do
//!
//! - It makes no listener safe. On clear text a token can be read on the way
//!   (SEC-7).
//! - It does not take a credential back while it runs: the principals file is
//!   read once, at the start.
//! - It separates what may be asked, not what may be inferred.
//! - The chain has no key and its head is written beside it. It detects an
//!   edit, a truncation or a reordering against a head the reader holds
//!   elsewhere, and nothing more (SEC-5).
//! - A refused bearer value is recorded as its digest. A short password sent
//!   by mistake could be guessed from that, so the log is made mode 0600.
//! - Under a policy that names principals, a caller who shows no right
//!   credential cannot make the log grow faster than [`RefusalRate::STATED`]
//!   (packet HARDEN-1): past that rate a refusal is counted
//!   ([`Gate::unrecorded`]) and not written, and a public route is served and
//!   not written. The count is in memory and not in the chain. A decision
//!   about a principal, admitted or not, is always a frame, so a principal
//!   can make the log grow by asking.
//! - The log is not the record of everything sent to an edge. What a parser
//!   refuses and what [`origin`] refuses never reach the gate.
//! - A frame is written, not synced, before the answer. A crash can lose the
//!   frames the operating system had not yet written.

mod decision;
mod gate;
pub mod origin;
mod policy;
mod principals;
mod route;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod tests;
pub mod verify;
mod wire;

pub use decision::{DecisionBody, DenyCause, Presented, Shown, Verdict, Who};
pub use gate::{head_path, plain_name, Admitted, Checked, Gate, Recorded, RefusalRate, Spared};
pub use policy::{
    decide, CredentialDigest, Policy, Principal, Role, MAX_TOKEN_BYTES, MIN_TOKEN_BYTES,
};
pub use principals::{issue, Principals, TokenAt, FILE_HEADER, MAX_FILE_BYTES};
pub use route::Route;
