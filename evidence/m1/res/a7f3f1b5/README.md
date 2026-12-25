# RES-M6: Metal gate for PR 172 on the M1, 2026-12-22

Result: **FAIL** at A5. Part B was not run.

Commit tested: `a7f3f1b5fccd5585fa1ddc1bfc4bc0e6e3684df55f417ed2399e33fe5679245b`, the head of
`claude/project-thread-0xjo64` when fetched. The packet named 6f1db856. The branch had moved by two commits
(bb1737cd, a7f3f1b5), and they change `crates/om-drive/tests/mlx_residency.rs` (the A2 test) and `scripts/kaggle/kaggle0.py`,
so the newest head was used, as the packet says.

Setup: worktree `~/dev/atoma-res`, detached at that commit. `env.sh` holds the variables (CARGO_TARGET_DIR `~/dev/targets/res`,
OM_MLX_ROOT, the same MLX as Q0 (libmlx.dylib sha256 0b8158bf…, the value in Q0's env.txt), OM_MLX_MODEL_8BIT/4BIT set to `~/models`).
Swap was 0.6 GB at start (under 1 GB, so nothing was stopped). `env.txt` records the machine and toolchain after A5.

| Step | Command | Result |
|---|---|---|
| A1 | `cargo test --release -p om-core --features mlx --test mlx_real_model residency -- --nocapture --test-threads=1` | PASS, 3 passed. Every `together: true` arm reports rows=(9, 22), and both `overlap: true` arms report enqueued 22, used 7, dropped 15, on both checkpoints |
| A2 | `cargo test --release -p om-drive --features mlx --test mlx_residency -- --nocapture --test-threads=1` | PASS, 2 passed, 1 ignored (`step_rate`, `#[ignore = "prints times"]`, added by bb1737cd). 4-bit and 8-bit: steps=17 rows=11 ahead=8 |
| A3 | `cargo test --release -p om-server --features mlx --test overlap --test rows -- --nocapture --test-threads=1` | PASS, overlap 3 passed, rows 2 passed |
| A4 | `cargo test --release -p om-core --features mlx --test mlx_real_model -- --nocapture --test-threads=1` | PASS, 15 passed, 0 ignored |
| A5 | `native/rt/tests/run_tests.sh` with OM_MLX_ROOT set (OUT_DIR=`~/dev/targets/res/rt-tests`) | **FAIL**, 14 passed, 4 failed (exit 1). All three MLX suites passed (test_paged_decode, test_qmv_rows, test_mlx_model_executor). test_engine, test_diag, test_completion and test_fault fail to build. There is no "not run" line |

Full output of each step: `logs/A1.log` to `logs/A5.log`.

## The A5 failure

```
=== test_engine
native/rt/rt_engine.cpp:1168:1: error: empty struct has size 0 in C, size 1 in C++ [-Werror,-Wextern-c-compat]
 1168 | struct rt_state_lease {
      | ^
1 error generated.
```

The same error stops test_diag, test_completion and test_fault. Commit 61da7851 (Packet RES) adds `struct rt_state_lease` inside the
`extern "C"` block of `native/rt/rt_engine.cpp`, and its only members sit under `#ifdef RT_HAVE_MLX_EXECUTOR`. The four portable
suites build without that define, so the struct is empty and Apple clang 21 refuses it under `-Werror`. The MLX suites build with
the define and pass. The failure comes from the PR's code, not from the machine (Q0 passed 16 of 16 with the same MLX). The PR was not patched.

## Part B

Not run, because Part A failed. `bin/partb.sh` is the script prepared for it (OFF ON ON OFF per checkpoint, the ROWS-PROF-M1 server
command without --step-profile, plus the arm's flags and --max-running 4). It was never executed.
