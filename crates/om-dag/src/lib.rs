//! `om-dag`: the recurrent, context-relational typed IR DAG of Pillar B
//! (ONE_MIND.md §3.5 and §3.5.2), version 1.
//!
//! A node is one typed span of a prompt (system prompt, tool schema,
//! document, turn, tool call or result, code, media reference, raw span). Its
//! identity is the tokenizer's span identity, `SHA-256(parent || "rt-node-v1"
//! || kind || len(salt) || salt || ids)` ([`om_transduce::span_identity`]), so
//! a node names its whole prefix: the same text under another parent, kind or
//! salt is another node, and two prompts share a node only when everything
//! before it is the same.
//!
//! What the crate decides, and nothing else:
//! - **Lookup without reading tokens.** A request carries its path (one
//!   identity per span, computed once when the text was tokenized,
//!   [`path_of`]). [`Dag::lookup`] walks that path through a map: one probe
//!   per span, no token read, no hash computed.
//! - **Reuse only along DAG paths, and only bytes a fresh prefill would
//!   write.** State written by decode steps is not what a prefill of the same
//!   tokens writes (one token a step against chunks; measured, R-034 and
//!   S-2b). The one way a node gets in is [`Dag::insert_prompt`], which a
//!   caller gives prefilled state only; generated replies are not stored.
//! - **One chunk plan.** [`next_cut`] cuts a sequence at every multiple of
//!   `chunk` and nowhere else, which is also the plan with no prefix cache.
//!   So the state stored at a page edge that is a cut is the state a fresh
//!   prefill of any prompt through that edge writes, with the DAG or without.
//! - **Eviction.** Leaf-first, under a token ceiling, by one of two policies
//!   ([`Policy`]): `Lru` (arm H0 of PR-MEM-1) and `Value` (arm R1: the chance
//!   that a node of this kind is reused, counted online, times the ids it
//!   would cost to recompute, compared in exact integers; recency only breaks
//!   ties). Arm S0 (session-aware) is not
//!   a [`Policy`]: `om-reuse` runs it, with its own leaf order, through
//!   [`Dag::evict_by`]. Eviction refuses, evicting nothing, when the pinned
//!   nodes and their ancestors alone are above the ceiling.
//! - **Partial reuse within a span.** [`Dag::shared_starts`] finds
//!   siblings that begin with some of a span's ids; unlike
//!   lookup it reads ids. [`Dag::record_reuse`] counts what a request reused.
//!
//! Elsewhere: the scheduler wiring (pages, snapshots and the served path,
//! `PrefixIndex::Dag`, packet DAG-2) is in `om-sched`, and the PR-MEM-1
//! simulator is in `om-reuse`. There is no geometry here (PR-MEM-2 decides
//! whether an address ships).
//!
//! Provenance: written in this repository. The node identity and the closed
//! kind set are `ctx_trie.rs` of Rust-TS-Tokio-Inference-Engine at
//! `023d4c98d6e1af65950601e0bea88a432ca6e1db` (copy in
//! `sandbox/scheduler/src/rt/ctx_trie.rs`, `node_hash` and `insert_path`),
//! through `om-transduce::span`; its cone geometry is not carried. The value
//! rule is ONE_MIND.md §3.5 ("V = P(reuse | typed edges) x C(recompute),
//! leaf-first, recency only as a tie-break").

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

mod chunk;
mod dag;
mod policy;

pub use chunk::{next_cut, next_turn_cut, turn_edges};
pub use dag::{path_of, Dag, Hit, Node, PathSpan, KINDS};
pub use policy::Policy;
