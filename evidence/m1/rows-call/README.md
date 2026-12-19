# ROWS-CALL-M1: the row kernel launched 4 rows at a time, on the M1

Apple M1, 8 GB, 2026-12-19. Tested commit: main `34f717274c223b3073e3779206339626b2d5f73eef158b2d71287f7cd0567135` (`8124ac3` plus ONE_MIND.md and one adjustment-log row).

| Step | Result | Files |
|---|---|---|
| 1. Correctness (P3) | PASS | `step1-run_tests.log`, `step1-rows.log` |
| 2. Metal compiler statistics | NO ANSWER: no register or spill figure could be read | `step2-*` |
| 3. Exploratory timing (P1, P2) | NOT RUN: 4,040 MB of swap in use, limit 1 GB | `step3-swap.txt` |

MLX: main 34f717274c223b3073e3779206339626b2d5f73eef158b2d71287f7cd0567135 rows-call PASS

**Step 1.** `run_tests.sh` with `OM_MLX_ROOT` set: 18 of 18 suites. `rows.rs`: on each checkpoint (8-bit and 4-bit), 200 sequence
steps in 42 passes equal the same steps alone. `rows.rs` ran on a git archive of the commit with om-server's two optional TLS
dependencies taken out (`notls.diff`), because their crates are not on this Mac; that feature is off by default.

**A first run of `rows.rs` is void** (`step1-rows-INVALID-stale-engine-build.log`): it stopped at
`abi.layout: ... (rust=243, header=251)`. The build folder was shared with a PR 117 build made after this source copy was
written, so cargo kept PR 117's C++ engine (251 fields) under main's Rust (243). The run above used an empty build folder.

**Step 2.** `rows_stats.mm` compiles the source MLX generates for `rt_qmv_rows` (1,024 by 1,024 matrix). The Metal compiler tools
are not installed (`step2-tools.txt`), and the driver's undocumented `performanceStatistics` came back empty. What the public
pipeline state gives, with no inference drawn:

| Bits | Rows in the launch | maxTotalThreadsPerThreadgroup | threadExecutionWidth |
|---|---|---|---|
| 8 | 4 | 576 | 32 |
| 8 | 8 | 896 | 32 |
| 4 | 4 | 448 | 32 |
| 4 | 8 | 1,024 | 32 |
