// Intake IR-A-SCHED-01, stage I2: the part of src/rt/mod.rs this harness can
// mount. The source mod.rs (sandbox copy ../src/rt/mod.rs) has 24 module declarations
// (cfg-gated ones and the test module included); the 14 below plus `tests` are the scheduler,
// determinism and everything they import. Not mounted: active_inference, free_address, georesolver,
// golden_step, twister, twister_ab, predict, store, metal4.
// Same names and same crate paths as the source (crate::rt::<module>).
#[rustfmt::skip] #[path = "../src/rt/abi.rs"] pub mod abi;
#[rustfmt::skip] #[path = "../src/rt/b4_policy.rs"] pub mod b4_policy;
#[rustfmt::skip] #[path = "../src/rt/b4_superpage.rs"] pub mod b4_superpage;
#[rustfmt::skip] #[path = "../src/rt/ctx_trie.rs"] pub mod ctx_trie;
#[rustfmt::skip] #[path = "../src/rt/determinism.rs"] pub mod determinism;
#[rustfmt::skip] #[path = "../src/rt/discover.rs"] pub mod discover;
#[cfg(feature = "rt-engine")]
#[rustfmt::skip] #[path = "../src/rt/engine.rs"] pub mod engine;
#[rustfmt::skip] #[path = "../src/rt/m6_hazard.rs"] pub mod m6_hazard;
#[rustfmt::skip] #[path = "../src/rt/m6_policy_sim.rs"] pub mod m6_policy_sim;
#[rustfmt::skip] #[path = "../src/rt/m6_r2_sim.rs"] pub mod m6_r2_sim;
#[rustfmt::skip] #[path = "../src/rt/pages.rs"] pub mod pages;
#[rustfmt::skip] #[path = "../src/rt/plan.rs"] pub mod plan;
#[rustfmt::skip] #[path = "../src/rt/policy.rs"] pub mod policy;
#[rustfmt::skip] #[path = "../src/rt/scheduler.rs"] pub mod scheduler;
#[cfg(test)]
#[rustfmt::skip] #[path = "../src/rt/tests.rs"] mod tests;
