//! Model discovery: a checkpoint's own files in, the typed model description
//! out (ONE_MIND.md §3.2, §3.4.4).
//!
//! This is the one crate where a model's JSON enters the system. Nothing
//! past it sees JSON: the description is `om_ir::model::ModelDescription`,
//! the weights descriptor is `om_engine_sys::weights::WeightsDesc`.
//!
//! Provenance: rebuilt from `src/rt/discover.rs` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`; intake record
//! IR-A-ADAPT-01 (ONE_MIND.md §4.6). The audit is
//! `evidence/intake/discover/AUDIT.txt`; the parity evidence and the list of
//! declared differences from the source are under
//! `evidence/intake/discover/parity/`.
//!
//! Every refusal is `OmError::Refused` with the text
//! `discover.<field>: <what is wrong> (<key>=<value>, ...)`. A value is never
//! read as absent because its type is wrong, and nothing the checkpoint does
//! not state is filled in without the description saying so.

mod cfg;
mod checkpoint;
mod describe;
mod digest;
mod family;
mod numerics;
pub mod safetensors;
pub mod template;
mod towers;
pub mod vocabulary;
mod weights;

pub use checkpoint::{
    discover, identity_bytes, manifest_fingerprint, Checkpoint, DtypeTotal, Shard,
};
pub use describe::{family_of, from_config_json, FamilyNote};
pub use digest::WEIGHTS_DIGEST_SCHEME;
pub use numerics::{overrides_digest, QUANT_OVERRIDES_SCHEME};
pub use template::{
    template, template_digest, template_for_digest, template_from_source,
    QWEN35_CHAT_TEMPLATE_SHA256,
};
pub use towers::{discover_towers, towers_from_config, Towers, TOWER_KEYS};
pub use vocabulary::{vocab_digest, vocabulary, vocabulary_from_json, VOCAB_DIGEST_SCHEME};
pub use weights::{check_conventions, discover_weights, weights_from_config, TensorShape};
