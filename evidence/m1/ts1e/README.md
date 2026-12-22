# PR 117 untimed queue on the M1 (2026-12-22)

Apple M1, 8 GB; swap 3.2 to 3.8 GB in use, so nothing here is timed. Home folder paths in the logs are written as `~`.

## At `17a321aec1c851ee56ea422bc51c624fca897bb6a0dc0529c0194037ad9f6dd2`

| Step | Result | First line |
|---|---|---|
| 1. S1e-8 G1: `test_qmv_rows`, `test_mlx_model_executor` | PASS | 8-bit and 4-bit, rows 1-16 and 32: 0 outputs differ (RU too) |
| 1. `cargo test -p om-server --features mlx --test rows` | FAIL, does not compile | `crates/om-drive/src/restore.rs:333: usage of an unsafe block` (`#![forbid(unsafe_code)]`) |
| 2. GR-1: `test_mlx_fx_gdn`, `test_mlx_model_executor`, `test_engine` | PASS | 180 replays, every state equal to the chain's, device gpu (Metal chain) |
| 3. GR-2: `gdn_replay.sh --dry-run` | FAIL in the reader | `8bit.txt:129: an unknown or repeated line (kernel_answer)`; both files written (`../gdn-replay-dry/`) |
| 4. S1e-7: `run_rows_probe.sh` (APPLEGPU_DIR unset) | FAIL, exit 8 | `E_HALF_VARIANT: the body does not declare "thread float x_thread[ROWS][values_per_thread];" exactly once` |
| 5. `test_exact_qmv` | PASS | digest 0b0cef958b9c7fe7 |
| 5. `test_mlx_exact_qmv` | FAIL, Metal compile | `[metal::Device] Unable to build metal library from source`; `utils.h:557:520: error: cannot combine with previous 'type-name' declaration specifier` in `rtex_i64_f` |
| 5. `test_mlx_step_program` | PASS | |
| 5. `test_fx` | FAIL | `exp2_is_within_its_bound_of_the_long_double_value`: 2.220e-16 against 2^-53; digests 41e514ce82667e12 and 47a3fa4732b984dc equal the file |
| 5. `test_fx_qmv`, `test_fx_kernels`, `test_mlx_fx_qmv` | PASS | 7cc0e2244f51ac66 equals the file; device gpu |
| 5. `test_fx_ops`, `test_mlx_fx_ops` | PASS | 1115d253a30a20bf equals the file; device gpu |
| 5. `test_mlx_fx_attn` | PASS | device gpu |
| 5. `test_fx_gdn` | FAIL | head step: worst error / bound delta 1.000, state word 341.306, readout 914.950; digest 6014a4c9f40b6bd5 equals the file |
| 5. `test_mlx_fx_gdn` | PASS | device equals the twin, gpu (Metal chain) |

## At `3f026e8895a9bf91d6ae342e7e359199b67e3c0d9a0674f7f1616ee619359435`

FAIL, does not compile on macOS: `crates/om-engine-sys/src/file_cache.rs:25: usage of an unsafe block` (crate lint `unsafe_code = "deny"`, no `allow` on the new module). So the rows test, S1e-2 and OFF-SMOKE did not run. The Rust copy is a git archive with the optional TLS dependencies and crates om-server does not use removed, and the lock pruned to those crates (429 to 85 packages, none new or changed; `source.diff`).
