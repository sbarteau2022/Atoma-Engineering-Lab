# Q0 re-run at e41c6ea (fix branch, NOT main), on the M1, 2026-12-18

Tested tree: `e41c6ea` on `submit/mlx-substrate-backend` (PR 120) = main `bef3d41` + the substrate-probe fix
(`RT_HAVE_MLX_EXECUTOR` in the shared builder of `crates/om-engine-sys/build.rs`) + test-only review fixes.
MLX 0.32.5 at `~/baselines/mlx-lm` (hashes in `env.txt`); target folder `~/dev/targets/mtest` (internal disk).
Every step log has `vm.swapusage` and `pmset -g therm` before and after; no thermal or performance warning.

## Verdict: PASS

| Part | Result |
|---|---|
| `cargo test --release --offline -p om-engine-sys --features mlx` | PASS, 31 passed, 0 failed |
| `om-server intel --model` 8-bit and 4-bit | `backends=reference+mlx` on both (`intel-*.log`) |
| `native/rt/tests/run_tests.sh` with `OM_MLX_ROOT` | PASS, 16 of 16 (MLX suites included) |
| `cargo test --release --offline -p om-server --features mlx --no-fail-fast` | PASS, 135 passed, 0 failed (rows.rs: 200 sequence steps in 42 passes equal alone, both checkpoints) |
| `cargo test --release --offline -p om-drive --features mlx --no-fail-fast` | PASS, 136 passed, 0 failed |
| R-033 replay 1 (`mlx_server` inside the om-server run) and replay 2 (`mlx_server-replay2.log`) | 4 of 4 runs: every prompt/solo/first/second/r030 line byte-equal to `evidence/m1/s2/<bits>-raw.txt` (413 lines each, 0 differ), `s2_accept.py` PASS, `verify-run --engine mlx` verified (`compare-r033.txt`) |

Reply digests equal R-033's: 4-bit `3c29631dc0575f1d...`, 8-bit `99b669898f28f187...`; R-030 cases with the same 32
tokens 12 of 13 (4-bit) and 8 of 13 (8-bit), as in R-033. No test printed "not run": both model variables were set.
The token times in the reports are one reading with no thermal gate: not a benchmark.

`compare_r033.py` (the byte comparison) is in this folder. `../rerun-79d9128/` is the first fix commit's run, stopped
after its om-server suite on the coordinator's word: there one unit test (`intel::tests::a_model_report_lists_the_kernel_network_per_operation_and_names_each_hole`,
`crates/om-server/src/intel.rs:1392`) still expected the reference-only probe text; e41c6ea fixed it.
