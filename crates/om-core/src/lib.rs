//! The persistent model core's records (ONE_MIND.md §3.4.5; packet P2-37):
//! an identity computed from bytes, sealed step and request receipts, a
//! chained log verified against a head the caller holds, and a replay
//! comparator, proven on real steps of the CPU reference engine of
//! `native/rt`.
//!
//! The data and its canonical encoding are in [`crate::ir`]. This crate
//! hashes them, mints receipts, chains them, reads them back and compares:
//!
//! - [`Identity`] is attached from typed inputs (the weights digest bytes of
//!   `om-discover`, the typed vocabulary and template digests, the model's
//!   geometry, the element types, the numeric profile, the adapter). There is
//!   no function that takes a combined digest. [`Identity::check`] refuses
//!   another identity naming the component that differs; [`PageTag`] and
//!   [`Identity::verify_page`] bind a page to the identity it was written
//!   under (the page digest's preimage contains the identity digest).
//! - [`StepReceipt`] and [`RequestReceipt`] have private fields and no public
//!   constructor. Only [`CoreLog`] mints them, while recording, after the
//!   per-step rules, or hands them back from [`CoreLog::decode_verified`].
//! - [`CoreLog`] chains steps within a request, requests within a session and
//!   frames within the file, and accepts a file only if its last link is the
//!   head the caller holds.
//! - [`replay::compare`] names the first entry and the first deterministic
//!   field in which a recorded log and a recomputed log differ, never looks at
//!   a measured field, and refuses (naming the component) logs made under
//!   different identities or numeric profiles.
//! - [`metric`] derives bytes read per output token from request receipts.
//! - Receipts of real engine steps are recorded by `om-drive`'s `Recorder`
//!   (the adapter `reference::ReferenceCore` that did this here was removed,
//!   DEL-3).
//!
//! Provenance: ours. The CoreLM source persisted nothing, minted no receipt
//! and tagged no page with an identity (`evidence/intake/hypercore/AUDIT.txt`,
//! findings H1 to H3, H5, H7, H8); no code was carried over.
//!
//! # The two halves of a receipt
//!
//! A step body has 22 deterministic fields (hashed, chained, reproduced by
//! replay) and a measured part (wall, encode and GPU time, per-launch times)
//! that has its own encoding and is never in the digest preimage. The
//! measured bytes are covered by the log frame's link, so a stored time cannot
//! be edited unnoticed, but they never decide whether two runs agree. A field
//! the engine cannot supply is `NotReported(reason)`, encoded and hashed as
//! exactly that; it is never zero. The tests in `tests/fields.rs` change every
//! field of both halves, one at a time, and `match` over the field enums with
//! no wildcard arm, so a field added without a test line does not compile.
//!
//! # What the reference engine fills, and what the kernel set must supply
//!
//! The reference executor (`native/rt/rt_reference_executor.cpp`) is a
//! hash-based toy: its pages, states, logits and tokens are deterministic
//! functions of the plan, not of any weight bytes. It reports a token per
//! sequence, final-row logits, a receipt hash, a step timeline, and the bytes
//! of its pages and snapshots on request. It reports no kernel registry, no
//! launch, no per-kernel byte count, no compile or graph-build counter and no
//! store counter. The table is for the step receipt (22 deterministic fields,
//! 4 measured); `reference` is the reference engine as `om-drive` records it.
//!
//! | Field | Status with the reference engine |
//! |---|---|
//! | `identity` | not an engine fact: the identity digest the core attached |
//! | `request_id`, `step_index`, `phase`, `position_start`, `input_tokens`, `sampling`, `prev` | not an engine fact: the caller's plan and the log's chain; the engine receives them in the plan |
//! | `outputs` | **from the engine**: the token it returned per sequence |
//! | `plan_id` | the plan id the caller assigned; the engine echoes it and the adapter checks it |
//! | `engine_receipt` | **from the engine**: `rt_step_result.receipt_sha256` |
//! | `pages_appended` | **from the engine**: page bytes read after the step with `rt_page_read_raw`, tagged under the identity |
//! | `state_after` | **from the engine**: snapshot bytes after the step, tagged under the identity |
//! | `logits` | **from the engine** for a one-row step (its returned final-row logits, hashed); `NotReported(OnlyFinalRowLogits)` for a step of several rows, because the engine returns only the last row |
//! | `pages_read` | derived: the sequence's context pages, bytes read before the step; the engine does not report which pages a kernel touched |
//! | `band` | **not reported by the engine**: `NoKernelRegistry` |
//! | `launches`, `weight_bytes_read` | **not reported by the engine**: `NoPerKernelCounters` (per-kernel operation, variant, layer, rows, bytes read and written) |
//! | `store_calls` | **not reported by the engine**: `NoStoreCounter` |
//! | `compiles`, `graph_builds` | **not reported by the engine**: `NoBuildCounters` |
//! | `refusal` | no refusal path in the engine's step: a step the engine fails aborts the run with the engine's own message and records nothing |
//! | measured `wall_ns`, `encode_ns` | **from the engine**: its step timeline and `encode_ns` |
//! | measured `gpu_ns` | **not reported**: `NoGpuTimer` (the engine's 0 on a CPU executor is not a time) |
//! | measured `launch_times` | **not reported**: `NoPerKernelCounters` |
//!
//! The request receipt's `kv_bytes_read` is `NoKvByteCounter`; its restored
//! pages and snapshots are empty because this adapter has no store. The
//! kernel set (packet P2-04 onward) must supply: a kernel registry and the
//! band choice, a launch list with operation, variant, layer, rows and bytes
//! read and written per launch, compile and graph-build counters that read
//! zero after warm-up, a store-call counter, K/V bytes read, per-launch and
//! GPU times, and logits for every row of a multi-row step. Until then the
//! derived metric ([`metric`]) says `NotReported` with the reason for the
//! weight and total parts.
//!
//! # Stated limits
//!
//! - **A hash chain, not a signature.** Whoever can rewrite both a log and the
//!   head the caller holds can forge a consistent one. The chain detects an
//!   edit, a truncation, an insertion and a reordering relative to the held
//!   head, and nothing more (the decision recorded in §3.4.5).
//! - **Order between requests is bound only by the head.** Within a request the
//!   chain (`prev`, step index, positions) refuses a reordering even if every
//!   link were recomputed; frames of different requests may interleave, so the
//!   order of two such frames is bound by the file links and therefore by the
//!   held head only.
//! - **The reference engine is a toy.** Its numbers do not depend on the weight
//!   bytes, so a replay under it proves the records, the chain and the
//!   comparator, and says nothing about a transformer's numerics. The weights
//!   digest in the identity is a real digest of a real file set, passed to the
//!   engine as its fingerprint; the engine hashes it into its receipts and
//!   does nothing else with it.
//! - **`NotApplicable` for model-level fields is the reference family's.** The
//!   reference executor has no normalisation, logit cap, tied head or rotary
//!   scaling, so [`GeometryExtras::REFERENCE_EXECUTOR`] states those
//!   `NotApplicable`, and the rules accept that only under
//!   `KernelFamily::CpuReference`. Under any other family an unstated field
//!   refuses the attach (`hole=H-DISCOVER-01`).
//! - **`pages_read` over-approximates for a sliding window** and is the full
//!   context for full attention; the engine does not say which pages a layer
//!   read.
//! - **No store.** Nothing is hydrated from a store, so `pages_restored` and
//!   `snapshots_restored` are always empty here; `Identity::verify_page` is the
//!   check a store hydration must call and is tested on its own.
//! - **Prompt ids are bound by digest.** The request receipt holds the prompt
//!   length and the opening digest, whose preimage holds the prompt ids; the
//!   ids themselves are in the input tokens of the prefill steps.
//! - **A log is written whole after a run.** [`CoreLog::write_new`] syncs the
//!   file but not its directory and refuses to overwrite; a crash mid-run
//!   loses the run's receipts. A request that is still open cannot be written.
//! - **One engine step is recorded as one receipt per sequence.** A plan with
//!   two sequences gives two step receipts that share a `plan_id` and an
//!   `engine_receipt`.
//! - **Not built:** the kernel set, the store, hydration, fork and continue,
//!   speculative drafts (the binding cannot plan them), host spill, the real
//!   weight executor, and any signature.
#![forbid(unsafe_code)]

pub mod digest;
pub mod identity;
mod ids;
pub mod ir;
pub mod log;
pub mod metric;
#[cfg(feature = "mlx")]
pub mod mlx;
pub mod receipt;
pub mod replay;

pub use digest::{request_open_digest, RequestOpen, StateScheme};
pub use identity::{Attach, GeometryExtras, Identity, ModelSource, PageTag, StateTag};
pub use log::{CoreLog, KernelBinding, RequestClose, StepDraft};
pub use receipt::{Entry, EntryKind, RequestReceipt, StepReceipt};
