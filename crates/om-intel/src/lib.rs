//! AtomaIntelligence (ONE_MIND.md §3.4.4).
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.4). No source file is carried.
//!
//! The selection layer between "what machine is this" and "how the engine is
//! started on it". Three typed inputs go in:
//!
//! - the hardware record ([`om_engine_ir::substrate::Substrate`], read by the native
//!   probe),
//! - the model facts ([`om_engine_ir::model::ModelFacts`]: layer kinds, K/V geometry,
//!   recurrent state, vocabulary),
//! - what the operator states ([`Operator`]: purpose, context length, memory
//!   budget).
//!
//! For verifying, one typed [`Activation`] comes out ([`resolve`]): the kernel
//! set bound to each layer kind, the thread plan, and every engine value (page count, snapshot
//! count, running sequences, step budget). Each value names the rule that
//! produced it ([`RuleId`]) and where the rule's inputs came from
//! ([`Evidence`]).
//!
//! Three properties are held by construction:
//!
//! - **Pure.** [`resolve`] reads its arguments and nothing else: no clock, no
//!   environment, no file. The same inputs give the same activation.
//! - **Nothing guessed.** An input nobody has supplied is a hole or a
//!   refusal that names it; no default is invented to keep going.
//! - **No oracle in a serving seat.** The CPU reference oracle may verify.
//!   Asked to serve, [`select_kernels`] binds the kernel network the server
//!   binds, or answers with the network's refusal (`H-KERNEL-01` where no
//!   device kernel fits), and the pools are the server's, sized by
//!   [`size_memory`].
//!
//! Below the kernel sets is the kernel network ([`kernels`]): per operation
//! of a model's forward pass and per band of a step, the one registered
//! variant, or a refusal that names the operation, the band and the hole
//! (§3.4.5). [`speculation`] uses it to say which draft lengths may be put
//! before the regulator at all (§3.6). [`verify_cost`] holds what a verify
//! pass measured on the M1 (PR-SPEC-S1), refusing every cell not sat.
//!
//! None of the values is claimed to be optimal. Preregistration PR-AI-1
//! (§6) is the test of that claim.

pub mod calibration;
pub mod kernels;
pub mod registry;
pub mod resolve;
pub mod rule;
pub mod speculation;
pub mod tokenizer;
pub mod verify_cost;

pub use calibration::{
    in_motion, lossless_receipt, CalibrationRecord, CalibrationStore, DeviceFingerprint,
    EngineDigest, InMotion, StoreKey, WeightsDigest, WidthRecord, ENGINE_DIGEST_MISMATCH,
    MODEL_MISMATCH, REGISTRY_MISMATCH, STORE_MAGIC, STORE_VERSION,
};
pub use registry::{
    cert_key, certify_bound, network_rows, ArchReceipt, Certified, KernelClass, KernelSet,
    KernelSetId, SubstrateClass, ARCH_RECEIPTS, REGISTRY,
};
pub use resolve::{
    choice_values, device_budget, fit, page_bytes, per_sequence_bytes, resolve, reuse_checkpoints,
    select_kernels, served_bands, size_memory, thread_plan, Activation, Completion, DeviceBudget,
    KernelPlan, MemoryPlan, Note, Operator, Purpose, Style, ThreadPlan, Value, ValueKind,
    ENGINE_COMPLETION, PAGE_TOKENS, PREFILL_CHUNK,
};
pub use rule::{Evidence, RuleId};
pub use tokenizer::{tokenizer_plan, TokenizerClass, TokenizerPlan};
