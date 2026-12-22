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

## At `10a53c769b17697f06f5af52de46f0de8e77d2d8bb4b802df1261ea2d1558a0e` (2026-12-22, swap 4.1 to 4.4 GB, untimed)

| Step | Result | First line |
|---|---|---|
| build (`cargo build --release --offline --locked -p om-server --features mlx`) | PASS | |
| `cargo test -p om-server --features mlx --test rows` | PASS | 8-bit and 4-bit: 200 sequence steps in 42 passes equal the same steps alone |
| OFF-SMOKE (arm R `--restore-points`, arm C without; `--prefix dag --checkpoint-stride 1`) | replies equal; no restore | both widths: index `2 points, 40402944 bytes, 0 restores`; A1 == A2; R's record verifies |

## At `12c8372a1a8f1b2ec5b0bc12ee0f98cd7bf8a78c2541e228c3074c587af44eb8` (2026-12-22, swap 4.1 to 4.4 GB, untimed)

| Step | Result | First line |
|---|---|---|
| build | PASS | |
| rows test | PASS | 8-bit and 4-bit: 200 sequence steps in 42 passes equal the same steps alone |
| `test_mlx_exact_qmv` | PASS | device gpu (Metal kernels); exact correctly rounded 8192 of 8192 (8-bit), 8189 of 8192 (4-bit) |
| `test_fx`, `test_fx_gdn` | PASS | digests 41e514ce82667e12, 47a3fa4732b984dc, 6014a4c9f40b6bd5 |
| GR-2 reader on the 17a321ae dry records | PASS | both widths: dry record whole, 33 cells x 2 modes, every commit equal |
| rows probe | not finished | the Mac restarted during it (`rows-probe-interrupted.log`) |
| spill smoke tries (`c-try/`) | no restore | my own eviction patterns; left to the OFF runner |
| S1e-2 | not run at this head | |

## At `6cd7de0021fbb78e5c8e47396272f70f668c042ce713b6b00d9531f6334675dd` (2026-12-22, swap 0.9 to 1.1 GB, untimed)

Built in a worktree of the commit itself (no trimmed copy): `cargo build --release --offline -p om-server --features mlx`, 39 s. Scripts in `src/`.

| Step | Result | First line |
|---|---|---|
| rows test (`a/rows.log`) | PASS | 8-bit and 4-bit: 200 sequence steps in 42 passes equal the same steps alone |
| `run_tests.sh test_exact_qmv test_mlx_exact_qmv test_mlx_step_program` (`n/exact-qmv.log`) | 2 PASS, 1 FAIL | `test_exact_qmv` PASS, digest 0b0cef958b9c7fe7; `test_mlx_exact_qmv` PASS on gpu (Metal kernels), exact correctly rounded 8192 of 8192 (8-bit), 8189 of 8192 (4-bit); `test_mlx_step_program` FAIL (run, exit 2) in `exact_math_makes_lazy_compiled_and_fused_bit_equal`: `rt_step_driver: seq 1 status 7 token_count 0` (status 7 = RT_INTERNAL); its first two tests pass |
| S1e-2 (`b/`, `b2/`): R-033 served with `--overlap off --step-program compiled --math exact` (X) and `--math pinned` (P), both widths | all four runs verify-run OK; replies differ | X on Metal is slow: the client's 300 s wait ran out on 11 requests at 8 bit and 14 at 4 bit (`b/`). Served again with the wait at 1800 s (`b2/`, replies only): exact against pinned differ in 89 of 313 replies at 8 bit (solo, first, second 28 of 100 each; r030 5 of 13; first differing token median 4) and 71 of 313 at 4 bit (23 of 100 each; r030 2 of 13; median 10). X's own solo against its batched replies: 0 of 200 differ at both widths |
| `test_fx`, `test_fx_gdn` (`n/test_fx+test_fx_gdn.log`) | PASS | digests 41e514ce82667e12, 47a3fa4732b984dc, 6014a4c9f40b6bd5 equal `native/rt/fx_digests.txt` |
| rows probe with `APPLEGPU_DIR` (applegpu at 28dd804) (`rows-probe/run/`) | exit 0; served arm SPILL-SIGNAL at both widths, every shape | stack_store first at ROWS 5 (4 bit) and ROWS 7 (8 bit) on every shape for the served arm; half arm from ROWS 9; every output check passes. Archives, disassembly and kernel sources (3 GB with the drive's block size) are kept on the Mac, `disasm.csv` holds the counts |
| GR-2 reader on the 17a321ae dry records (`n/gr2-reader.log`) | PASS | both widths: dry record whole, 33 cells x 2 modes, every commit equal |
| OFF-SMOKE (`c/`) | replies equal; no restore | both widths: index `2 points, 40402944 bytes, 0 restores`; A1 == A2; R's record verifies |
| OFF dry run, `scripts/bench/off_restore.sh --dry-run` (`off-dry/`) | exit 0, every round VOID | reader: `VOID rounds: 12`; every cell `dry; restored depth None; arm R read False; arm C read False`. The decision records show no eviction and no spill, and B's `hit_tokens=0` in both arms |
| OFF sitting | not run | swap 1.12 GB after the dry run (above 1 GB), and the dry run shows every round would be VOID |
