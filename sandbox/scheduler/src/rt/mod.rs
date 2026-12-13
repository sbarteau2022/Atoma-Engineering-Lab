//! v2 runtime split — Rust/tokio scheduler side of the C++ `rt_*` engine.
//! Evidence label: PROPOSED (first-draft structure; nothing qualified).
//! Design: docs/RUNTIME_SPLIT_DESIGN.md. Contract: native/rt/rt_abi.h.
//!
//! Ownership: Rust decides admission, sampling seeds, and page *policy*
//! (which pages stay, spill or drop). The C++ engine owns page memory and
//! execution and sees only `rt_page_ref` / `rt_snapshot_ref` values.
//!
//! Public API each module must provide (cross-module contract):
//!
//! `determinism`
//!   pub enum Mode { Deterministic, Fast }            // .raw() -> u32 (RT_MODE_*)
//!   pub fn derive_seed(request_seed: u64, seq_id: u64, step: u64) -> u64
//!
//! `plan`
//!   pub enum Sampling { Greedy, Seeded { seed: u64, temperature: f32, top_p: f32, top_k: u32 } }
//!   pub struct SeqStep { pub seq_id: u64, pub tokens: Vec<u32>, pub context_len: u32,
//!       pub pages: Vec<abi::rt_page_ref>, pub snapshot_in: Option<abi::rt_snapshot_ref>,
//!       pub snapshot_out: Option<abi::rt_snapshot_ref>, pub sample: Sampling,
//!       pub drafts: Vec<u32>, pub emit_logits: bool }
//!   pub struct PlanLimits { pub page_tokens: u32, pub page_count: u32, pub snapshot_count: u32,
//!       pub vocab_size: u32, pub has_recurrent: bool }
//!   pub struct PlanError { pub seq: Option<usize>, pub field: &'static str, pub message: String }
//!   pub struct StepPlan;  // owns packed tokens, cu_seqlens, block table, drafts, rt_seq_plan rows
//!   impl StepPlan {
//!       pub fn build(plan_id: u64, mode: Mode, seqs: Vec<SeqStep>, limits: &PlanLimits)
//!           -> Result<StepPlan, PlanError>;      // same invariants as C++ validate_plan
//!       pub fn as_raw(&self) -> abi::rt_step_plan;  // pointers borrow self
//!       pub fn plan_id(&self) -> u64;
//!       pub fn seq_count(&self) -> usize;
//!       pub fn token_count(&self) -> usize;
//!       pub fn seq_ids(&self) -> Vec<u64>;
//!       pub fn max_output_tokens(&self) -> usize;  // sum(draft_count + 1)
//!       pub fn logits_rows(&self) -> usize;        // sequences with emit_logits
//!   }
//!
//! `pages`
//!   pub type BlockHash = [u8; 32];
//!   pub fn pages_needed(context_len: u32, query_len: u32, page_tokens: u32) -> u32;
//!   pub struct BlockManager;  // exact-prefix chain-hash index + page refcounts
//!   impl BlockManager {
//!       pub fn new(page_tokens: u32) -> Self;
//!       pub fn chain_hash(parent: Option<&BlockHash>, tokens: &[u32], extra: &[u8]) -> BlockHash;
//!       pub fn lookup_prefix(&self, tokens: &[u32], extra: &[u8]) -> Vec<(BlockHash, abi::rt_page_ref)>;
//!       pub fn register_full_block(&mut self, hash: BlockHash, page: abi::rt_page_ref);
//!       pub fn acquire(&mut self, page: abi::rt_page_ref);
//!       pub fn release(&mut self, page: abi::rt_page_ref);
//!       pub fn refcount(&self, page: abi::rt_page_ref) -> u32;
//!       pub fn evictable(&self) -> Vec<(Option<BlockHash>, abi::rt_page_ref)>;  // refcount 0
//!       pub fn forget(&mut self, page: abi::rt_page_ref);  // after free/spill
//!   }
//!
//! `policy`
//!   pub struct PageMeta { pub page: abi::rt_page_ref, pub hash: Option<pages::BlockHash>,
//!       pub last_access: u64, pub hits: u64, pub prefix_depth: u32 }
//!   pub enum Placement { Host, Drop }
//!   pub trait PagePolicy: Send {
//!       fn name(&self) -> &'static str;
//!       fn on_access(&mut self, page: abi::rt_page_ref, tick: u64);
//!       fn choose_victims(&mut self, need: usize, candidates: &[PageMeta]) -> Vec<(abi::rt_page_ref, Placement)>;
//!   }
//!   pub struct LruPolicy;          // arm H0
//!   pub struct HyperbolicPolicy;   // arm H1, experimental, unqualified
//!
//! `discover`
//!   pub struct ModelDesc { pub layers: Vec<abi::rt_layer_desc>, pub hidden_size: u32,
//!       pub vocab_size: u32, pub q_heads: u32, pub kv_heads: u32, pub head_dim: u32,
//!       pub position_scheme: u32, pub rope_theta: f32, pub rope_dims: u32,
//!       pub recurrent_state_bytes: u64, pub dtype: u32,
//!       pub weights_manifest: Option<std::path::PathBuf>, pub weights_sha256: [u8; 32] }
//!   pub struct RawModelDesc;  // keeps layers + CString alive; .raw() -> &abi::rt_model_desc
//!   impl ModelDesc { pub fn to_raw(&self) -> RawModelDesc; pub fn has_recurrent(&self) -> bool; }
//!   pub struct DiscoverError(pub String);
//!   pub fn from_config_json(json: &str) -> Result<ModelDesc, DiscoverError>;
//!   pub fn discover(checkpoint_dir: &std::path::Path) -> Result<ModelDesc, DiscoverError>;
//!   pub fn reference_test_model() -> ModelDesc;  // 3 attention + 1 recurrent layer, vocab 512
//!
//! `scheduler` (docs/RT_SCHEDULER_DESIGN.md)
//!   pub struct SchedulerCore;  // synchronous, deterministic: submit / next_step / complete_step
//!   pub mod driver;            // feature "rt-engine": recurrent tokio loop, SchedulerHandle::generate
//!
//! `engine` (feature "rt-engine")
//!   pub enum ExecutorKind { Reference, Mlx }
//!   pub struct PoolConfig { pub page_tokens: u32, pub page_count: u32, pub host_page_count: u32,
//!       pub snapshot_count: u32, pub max_in_flight: u32, pub executor: ExecutorKind }
//!   pub struct EngineError { pub status: i32, pub message: String }
//!   pub struct SeqOutput { pub seq_id: u64, pub tokens: Vec<u32>, pub accepted_drafts: u32,
//!       pub status: i32, pub snapshot_out: abi::rt_snapshot_ref, pub logits: Option<Vec<f32>> }
//!   pub struct StepOutput { pub plan_id: u64, pub seqs: Vec<SeqOutput>, pub receipt: [u8; 32],
//!       pub encode_ns: u64, pub gpu_ns: u64 }
//!   pub struct Engine;  // Send + Sync
//!   impl Engine {
//!       pub fn create(model: &ModelDesc, pool: &PoolConfig) -> Result<Engine, EngineError>;
//!       pub fn caps(&self) -> &abi::rt_engine_caps;
//!       pub fn stats(&self) -> Result<abi::rt_engine_stats, EngineError>;
//!       pub async fn run(&self, plan: &StepPlan) -> Result<StepOutput, EngineError>;
//!       pub fn alloc_pages(&self, n: u32) -> Result<Vec<abi::rt_page_ref>, EngineError>;
//!       pub fn free_pages(&self, pages: &[abi::rt_page_ref]) -> Result<(), EngineError>;
//!       pub fn copy_page(&self, src: abi::rt_page_ref, dst: abi::rt_page_ref) -> Result<(), EngineError>;
//!       pub fn spill_page(&self, page: abi::rt_page_ref) -> Result<abi::rt_host_ref, EngineError>;
//!       pub fn restore_page(&self, host: abi::rt_host_ref) -> Result<abi::rt_page_ref, EngineError>;
//!       pub fn alloc_snapshots(&self, n: u32) -> Result<Vec<abi::rt_snapshot_ref>, EngineError>;
//!       pub fn free_snapshots(&self, snaps: &[abi::rt_snapshot_ref]) -> Result<(), EngineError>;
//!   }

pub mod abi;
pub mod active_inference;
pub mod b4_policy;
pub mod b4_superpage;
pub mod ctx_trie;
pub mod determinism;
pub mod discover;
#[cfg(feature = "rt-engine")]
pub mod engine;
pub mod free_address;
pub mod georesolver;
pub mod golden_step;
pub mod m6_hazard;
pub mod m6_policy_sim;
pub mod m6_r2_sim;
pub mod pages;
pub mod plan;
pub mod policy;
#[cfg(feature = "rt-predict")]
pub mod predict;
pub mod scheduler;
pub mod twister;
#[cfg(test)]
mod twister_ab;
#[cfg(feature = "rt-stores")]
pub mod store;

#[cfg(feature = "rt-mlx")]
pub mod metal4 {
    use std::ffi::CStr;

    extern "C" {
        fn rt_m4_ffi_probe(err_buf: *mut std::os::raw::c_char, err_cap: u32) -> i32;
        fn rt_m4_ffi_bench_int4_matmul(M: u32, N: u32, K: u32, block_k: u32) -> f64;
        fn rt_m4_ffi_bench_moe_postfix(M: u32, H: u32, I: u32, block_k: u32) -> f64;
        fn rt_m4_ffi_bench_splitkv(M_gqa: u32, ctx: u32, D: u32, block_k: u32, minkowski_4d: i32) -> f64;
        fn rt_m4_ffi_bench_gdn_chunkwise(C: u32, Dk: u32, Dv: u32) -> f64;
        fn rt_m4_ffi_verify_parity(report_buf: *mut std::os::raw::c_char, report_cap: u32) -> i32;
    }

    pub fn probe() -> (bool, String) {
        let mut err = vec![0i8; 256];
        let ok = unsafe { rt_m4_ffi_probe(err.as_mut_ptr(), err.len() as u32) };
        let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
        (ok != 0, msg)
    }

    pub fn bench_int4_matmul(m: u32, n: u32, k: u32, block_k: u32) -> f64 {
        unsafe { rt_m4_ffi_bench_int4_matmul(m, n, k, block_k) }
    }

    pub fn bench_moe_postfix(m: u32, h: u32, i: u32, block_k: u32) -> f64 {
        unsafe { rt_m4_ffi_bench_moe_postfix(m, h, i, block_k) }
    }

    pub fn bench_splitkv(m_gqa: u32, ctx: u32, d: u32, block_k: u32, minkowski_4d: bool) -> f64 {
        unsafe { rt_m4_ffi_bench_splitkv(m_gqa, ctx, d, block_k, if minkowski_4d { 1 } else { 0 }) }
    }

    pub fn bench_gdn_chunkwise(c: u32, dk: u32, dv: u32) -> f64 {
        unsafe { rt_m4_ffi_bench_gdn_chunkwise(c, dk, dv) }
    }

    pub fn verify_parity() -> (bool, String) {
        let mut buf = vec![0i8; 8192];
        let ok = unsafe { rt_m4_ffi_verify_parity(buf.as_mut_ptr(), buf.len() as u32) };
        let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        (ok != 0, msg)
    }
}

#[cfg(test)]
mod tests;
