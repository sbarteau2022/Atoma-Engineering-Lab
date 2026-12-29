//! The contract between an orchestrator and a subagent on a long piece of
//! engineering (packet WHY-1, ONE_MIND.md §3.6.5).
//!
//! Provenance: written in this repository (2026-12-23, packet WHY-1), from the
//! owner's words of that day quoted in §3.6.5. No source file is carried. The
//! module `coord::contract` of `om-harness` until 2026-12-24: when the
//! coordinator left for `om-coord` (§3.3.1, Result 5) nothing of it read these
//! records, and their two users need neither it nor the harness for them.
//!
//! Two records, both canonical text (one field a line, `parse` refuses any
//! text that `render` would not have written, so one record has one text and
//! one digest):
//!
//! - [`Contract`], down: the packet, the base commit, the digest of the code
//!   graph, the symbols to be touched, every **place** the graph ties to them
//!   (callers and dependencies) and every **context** node of the typed record
//!   the work must take account of (results, preregistrations, attempts).
//! - [`Handback`], up: an answer to every place and every context node, and a
//!   [`Bound`] for every limit the work met.
//!
//! [`check_handback`] is the orchestrator's side. It believes nothing the
//! subagent says about the two trees: the places come from the base tree's
//! graph, what moved comes from both ([`Seen`]), and every answer is held
//! against them.
//!
//! # What an answer proves, and what it does not (version 3)
//!
//! - `changed` is taken only where the place did change, and `holds` only
//!   where it did not: by its symbol, and for a symbol that holds others, or a
//!   place outside every symbol, by its own lines and how far in they stand.
//!   A line that only changed places with its neighbours holds. A whole-file
//!   place may hold in a changed file, when every line quoted for it still stands.
//! - `holds` quotes the whole line of *every* site of a caller place, as the
//!   base tree has it (a dependency takes one line); for a place that is a
//!   whole file, a line that writes a name the file was issued for. The
//!   contract gives line numbers and names, never a line. Version 1 took a
//!   name the contract itself listed (review R15, F1), and version 2 took
//!   `#[cfg(test)]` for a whole file (second read, S5). A short line can
//!   still be guessed.
//! - Whatever differs between the trees and is not a touched symbol is named
//!   in an `also` line: a manifest, a script, a `use`, a macro's constants, a
//!   new `impl`. The graph cannot say what those touch, so somebody must.
//! - A symbol that was to be touched and was not has an `untouched` line that
//!   says why, and the check prints it. "It needed no change" is a reason. A
//!   handback in which *nothing* that was to be touched did change needs a
//!   bound besides.
//!
//! - A contract may name nothing to be touched: the work is given whole files,
//!   and is held to the contract issued again over what it changed (packet
//!   GOVERN-2). A handback of it in which nothing changed needs a bound.
//!
//! None of it proves that a reason is right, or that a line was understood. A
//! program that opens the files can still fetch every quote. The reason beside
//! the line is the reviewer's to judge (R15), who is also told how many
//! different reasons there are ([`Verdict::reasons`]).
//!
//! # A bound is a question ([`judge_bound`])
//!
//! A limit is not an end state, and there is no word for "blocked". A report
//! must say what kind of limit it is, why it holds, and what was or will be
//! tried against it:
//!
//! 1. *Measured* (a test read nothing): the instrument is shown on worlds with
//!    a known answer first. `null`: how often it cries where nothing is there;
//!    `power`: how often it sees what was planted. One that was not shown, or
//!    that cries in over [`MAX_FALSE_ALARM_PERCENT`] of them, or that sees
//!    under [`MIN_POWER_PERCENT`], is refused, whatever the report ends in,
//!    unless the instrument is named as a cause and a redesign goes at it.
//! 2. *Derived* (a proof or arithmetic): every assumption is listed and
//!    stands as held, broken or untested. One that is not held is where the
//!    next attempt goes; the limit is not closed over it.
//! 3. *Frozen* (a preregistration does not allow it): a preregistration says
//!    how one test is judged. It never says an idea may not be pursued. The
//!    frozen text is not touched; the redesign gets its own.
//! 4. *Resource* (time, memory, a tool, a grant): the claim is to name the
//!    need, which a reader has to see to.
//!
//! What is open is listed for the reader whatever the end ([`open_points`]).
//! The judge reads the form. A redesign written to fill it ("some other way")
//! passes, and a reader sees that it does; no program here can.
//!
//! A redesign names what it attacks, what it predicts, what would refute it,
//! the data the idea was **found on** and the data it will be **judged on**.
//! The two differ, as texts: iterating on an idea is engineering, iterating on
//! the data that suggested it until it passes is not. One that failed even on
//! the data that suggested it may say so.
//!
//! A bound ends in one of three ways: `iterate N`; `owner` (a question only
//! the owner can answer, with a redesign ready or working beside it); or
//! `law`, which is allowed only when nothing listed above is open and
//! redesigns against different causes were refuted, each with evidence of its
//! own: [`LAW_REFUTED`] of them, or one where the limit is derived and every
//! premise is held. A law is a finding, and it is kept for its `applies`
//! lines: where else the reason holds, or `none-found` and where that was
//! looked for.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

mod bound;
mod handback;
mod record;
mod text;

pub use bound::{judge_bound, open_points, ReadFile};
pub use handback::{check_handback, is_a_reason, site_lines_differ, writes, Seen, Verdict};
pub use record::{
    Answer, Bound, BoundKind, Cause, Contract, Ends, Handback, Place, Redesign, Share, Side, Site,
    Standing, State, Taken,
};
pub use text::{digest_of, path_word};

/// An instrument that cries on more than this share of empty worlds is broken.
pub const MAX_FALSE_ALARM_PERCENT: u32 = 10;
/// An instrument that sees less than this share of what was planted cannot
/// close anything.
pub const MIN_POWER_PERCENT: u32 = 50;
/// The least worlds either share may be read from.
pub const MIN_WORLDS: u32 = 20;
/// Redesigns refuted, against different causes, before a limit is a law.
pub const LAW_REFUTED: usize = 2;
/// The least characters, white space not counted, of a line quoted where the
/// contract does not say which line: a definition, or a whole file.
pub const MIN_QUOTE: usize = 8;
/// The least words of a line that has to say something, words being what white
/// space parts: a text in a script without spaces has to be given some.
pub const MIN_WORDS: usize = 3;
/// The largest evidence file, in bytes.
pub const MAX_EVIDENCE: u64 = 64 << 20;
