# GDB-M1b: Metal gate for PR 175 on the M1, 2026-12-22 (re-run after the memory fix)

Result: **PASS**. Part A passes in full, with no "not run" line. In Part B the reply text is identical between BASE and NEW for every request
(12 of 12), and verify-run `--engine mlx` passes on one NEW run dir per checkpoint. **H-GDB-7 holds:** NEW's peak footprint is now *below* every BASE
run of its checkpoint (GDB-M1 at 72edf05a had NEW above BASE by 359 to 485 MB).

Commit tested (NEW): `b4e9ae9ef4571019fa521317b86ecac1736c91a88273768abe6787f2f91063b7`, head of `claude/project-thread-0xjo64` when fetched.
Worktree `~/dev/atoma-res`, detached at that commit, 0 dirty files. Changes since 72edf05a outside `evidence/`: `native/rt/rt_mlx_model_executor.cpp`,
the new `crates/om-core/tests/mlx_real_model/cache.rs` and its 2-line `mod` registration in `crates/om-core/tests/mlx_real_model.rs`, plus docs
(`ONE_MIND.md`, two `adjustment-log/` rows). No other code changed (`env.txt`), so I did not stop.
BASE: main `919e217df16b3f45e4a7d22c82ae4e55caf301f20855491639e193becd79dac7` in `~/dev/atoma-gdb-base`, 0 dirty files. Not rebuilt: the
GDB-M1 binary `~/dev/targets/gdb-base/release/om-server` was reused; its sha256 `51c68b01…b3cc` equals the one GDB-M1 recorded.
Everything was written to `~/dev/gdb-evidence/b4e9ae9e` during the run and copied here unchanged. `env.sh` is GDB-M1's, sourced for every step.

Swap at start 1.22 GB of 2 GB (`env.txt`); 2.00 GB of 3 GB after Part A; 1.92 GB through Part B (`partb/swap.txt`). I stopped nothing.

## Part A (`env.sh` sourced; `--release --features mlx -- --nocapture --test-threads=1`; `bin/parta.sh` stops at the first failure)

| step | command | result |
|---|---|---|
| A1 | `cargo test -p om-core --test mlx_real_model` (all) | 16 passed, 0 failed; includes `cache::a_stream_that_leaves_takes_its_buffers_with_it` |
| A2 | `cargo test -p om-drive --test mlx_residency` | 2 passed, 0 failed, 1 ignored (`step_rate`, by design) |
| A3 | `cargo test -p om-server --test overlap --test rows` | overlap 3 passed; rows 2 passed |
| A5 | `native/rt/tests/run_tests.sh`, OUT_DIR=`~/dev/targets/res/rt-tests` | all suites PASS, exit 0 (15 `[SKIP]` shape lines inside `test_paged_decode`, as in GDB-M1) |

## Part B

`bin/partb.sh` is GDB-M1's script with the BASE build step removed (BASE binary reused). Per checkpoint, arms BASE NEW NEW BASE, each a fresh
`om-server --engine mlx --overlap on --state-residency on --max-running 4` and fresh run dir; warmup, then SIZE 4000 at STREAMS 1 and 4,
256 tokens, `scripts/bench/inf1_client.py` from the PR head. Untimed first look, m1_gate conditions not checked. Reader `bin/partb_read.py` is GDB-M1's
plus the longest single chunk gap; output `partb/summary.txt`. Part B took about 5 minutes, so the 10-minute status tick never fired (`partb/status.txt` empty).

Peak memory footprint (`/usr/bin/time -l`), bytes:

| checkpoint | BASE #1 | NEW #2 | NEW #3 | BASE #4 | BASE spread | NEW − max(BASE) |
|---|---|---|---|---|---|---|
| 8bit | 2734033536 | 2469906856 | 2427406688 | 2741144192 | 7.1 MB | −271 MB |
| 4bit | 2360379768 | 2202798336 | 2205092072 | 2313603448 | 46.8 MB | −108 MB |

ms/step (median chunk gap, chunks 32 to 256):

| checkpoint | streams | BASE #1 | NEW #2 | NEW #3 | BASE #4 |
|---|---|---|---|---|---|
| 8bit | 1 | 18.31 | 17.99 | 18.38 | 18.43 |
| 8bit | 4 | 32.48 | 31.13 | 31.14 | 32.68 |
| 4bit | 1 | 12.11 | 12.02 | 12.16 | 12.11 |
| 4bit | 4 | 33.56 | 32.25 | 32.31 | 33.66 |

Longest single gap between chunks, 4-stream cells (all chunks of all 4 requests), ms: 8bit BASE 133.39 / 282.79, NEW 197.64 / 240.98;
4bit BASE 254.73 / 269.41, NEW 284.10 / 256.00. Every one falls at chunk 1 or 2 (while the four streams are being admitted).

Engine start, s: 8bit BASE 6.07 / 6.59, NEW 6.15 / 6.09; 4bit BASE 5.39 / 5.65, NEW 5.69 / 5.64.

Every run: steps_failed=0, refused=0, submitted=6 ended=6, tokens_out=1536; kept_as_arrays=1629 digested_in_place=1629. Client stderr empty for all eight.

Reply text: 12 requests, each compared across all four arms: **0 differ**.

verify-run `--engine mlx`: 8bit-2-NEW rc=0 (plans_rerun=820, plans_failed_as_logged=0); 4bit-2-NEW rc=0 (plans_rerun=818, plans_failed_as_logged=0).
