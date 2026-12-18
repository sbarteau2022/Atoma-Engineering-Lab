# Q0: MLX correctness at main, on the M1 (2026-12-18)

Provenance: ours. Run on the Apple M1 (8 GB, macOS 27.2.1, on AC power) on 2026-12-18 between 16:45Z and 16:58Z.
Commit tested: `bef3d417df935ad048d35236114924e80a1bcc363d3e75f39c104a107c535e11` (origin/main at the time).
MLX: `~/baselines/mlx-lm/lib/python3.12/site-packages/mlx`, mlx 0.32.5 (still installed; nothing reinstalled).
Checkpoints: `~/models/Qwen3.5-0.8B-8bit`, `~/models/Qwen3.5-0.8B-4bit`. Hashes and paths in `env.txt`.
Every log has `vm.swapusage` and `pmset -g therm` before and after (no thermal or performance warning in any).

## Verdict: FAIL. The queue was stopped here.

| Part | Result |
|---|---|
| `native/rt/tests/run_tests.sh` with `OM_MLX_ROOT` | PASS, 16 of 16 (the three MLX suites included: `test_paged_decode`, `test_qmv_rows`, `test_mlx_model_executor`) |
| `cargo test --release --offline -p om-drive --features mlx` | PASS, every target (`cargo-om-drive.log`) |
| `cargo test --release --offline -p om-server --features mlx` | FAIL: 13 tests in 6 targets, every one at MLX attach (`cargo-om-server.log`) |
| `om-server intel --model` 8-bit and 4-bit | exit 0, but the machine line says `backends=reference` (`intel-*.log`) |
| R-033-style replay, twice | NOT RUN: `om-server --engine mlx` refuses to start (`serve-start-4bit.log`) |

## The fault

Every MLX attach refuses with

    server.mlx: H-KERNEL-01: a band the server steps in has no served kernel for an operation the model needs
    (intel.kernel: no throughput variant for embed in band [prefill rows=1 context=0..=1 id=0x5040]
    (hole=H-KERNEL-01, mlx-embed: backend mlx is not compiled into this build))

The hardware probe reports `backends=reference` in a build that has the MLX executor. `native/rt/rt_substrate.cpp`
adds `RT_BACKEND_MLX` only under `#ifdef RT_HAVE_MLX_EXECUTOR` (line 105), and `crates/om-engine-sys/build.rs`
compiles that file on its own (lines 108-110) before it defines `RT_HAVE_MLX_EXECUTOR`, which it does for the engine
files only (line 120). Since B2-NET (`149117d`, PR 108) attach binds every served band through `om-intel`'s
selection, whose condition 3 (`crates/om-intel/src/kernels.rs` line 705) refuses an MLX variant when the substrate
does not list MLX. So no MLX checkpoint can be served at this commit. Nothing in this run changed any code.

Failing tests (all the same refusal; `mlx_server` shows it as "no line with listening on" with the refusal in stderr):

    acting.rs     acting_on_the_mlx_engine_refuses_a_two_option_admission_by_name
    dag_gate.rs   at_4bit_a_reply_with_reused_state_is_the_reply_from_nothing, at_4bit_live_sequences_and_strides_reuse_exactly,
                  at_8bit_a_reply_with_reused_state_is_the_reply_from_nothing, at_8bit_live_sequences_and_strides_reuse_exactly
    engines.rs    an_engine_made_while_another_steps_ends_no_reply
    mlx_server.rs the_4bit_..._as_it_serves_each_alone, the_8bit_..._as_it_serves_each_alone
    overlap.rs    at_4bit_/at_8bit_a_sequence_that_ends_leaves_what_it_leaves_without_the_overlap,
                  the_overlap_and_the_content_check_refuse_each_other_and_a_late_change
    rows.rs       at_4bit_/at_8bit_a_pass_of_several_sequences_gives_each_the_bits_it_has_alone

Not run because of it: both R-033 replays, and with them the byte comparison against R-033 and `verify-run`.
No test printed "not run" for an unset model variable: both variables were set for every run.

## `wd-target-attempt/`

The first runs had `CARGO_TARGET_DIR` on the WD drive. That drive is exFAT, and macOS writes `._model.safetensors`
attribute files next to the temporary checkpoints the tests make under `target/tmp`; discovery then reads them as
weight shards and refuses (`discover.safetensors.header: ... ._model.safetensors`). That failed the reference-engine
tests too. Those logs are kept to show the cause; the logs at the top of this folder are from a target folder on the
internal disk (`~/dev/targets/mtest`), where every reference-engine test passes. Lesson for later sittings: a cargo
target folder must not be on the exFAT drive. Before these runs `cargo fetch --locked` filled the empty registry cache
(crates.io, checked against Cargo.lock).
