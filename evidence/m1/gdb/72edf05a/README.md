# GDB-M1: Metal gate for PR 175 on the M1, 2026-12-22

Result: **PASS**. Part A passes in full, with no "not run" line. In Part B the reply text is identical between BASE and NEW for every request (12 of 12),
and verify-run `--engine mlx` passes on one NEW run dir per checkpoint.

Commit tested (NEW): `72edf05ad1094715213a0b73f7cfd67da2f175ac246ee545325ed70764ef5bcc`, the head of `claude/project-thread-0xjo64` when fetched;
the head had not moved. Worktree `~/dev/atoma-res`, detached at that commit, 0 dirty files.
BASE: main `919e217df16b3f45e4a7d22c82ae4e55caf301f20855491639e193becd79dac7`, as the packet names, in worktree `~/dev/atoma-gdb-base`
(target `~/dev/targets/gdb-base`), 0 dirty files. It is an ancestor of NEW. (origin/main had moved on to 324b2b18 by then; BASE stays at 919e217d.)
Everything here was written to `~/dev/gdb-evidence/72edf05a` during the run (so the tested worktree stayed clean) and copied here unchanged.
`env.sh` is the RES-M6 env (target `~/dev/targets/res`, same OM_MLX_ROOT, OM_MLX_MODEL_8BIT/4BIT in `~/models`). It was sourced for every step.

Swap at start was 1.07 GB (`env.txt`). It was 2.08 GB when Part B started, after the Part A builds and runs, and stayed between 2.08 and 2.31 GB (`partb/swap.txt`).
I stopped nothing.

## Part A (all with `env.sh` sourced, `--release --features mlx -- --nocapture --test-threads=1`)

| step | command | result |
|---|---|---|
| A1 | `cargo test -p om-core --test mlx_real_model residency` | 3 passed, 0 failed, 12 filtered out |
| A2 | `cargo test -p om-drive --test mlx_residency` | 2 passed, 0 failed, 1 ignored (`step_rate`, ignored by design: "prints times") |
| A3 | `cargo test -p om-server --test overlap --test rows` | overlap 3 passed; rows 2 passed |
| A4 | `cargo test -p om-core --test mlx_real_model` | 15 passed, 0 failed |
| A5 | `native/rt/tests/run_tests.sh`, OUT_DIR=`~/dev/targets/res/rt-tests` | 18 passed, 0 failed, exit 0 |

No log contains "not run". A5 prints 15 `[SKIP]` shape lines inside the passing `test_paged_decode` (unsupported shapes going to the gather path);
the RES-M6 A5 log at b5c117da has the same 15. The engine did not refuse to start anywhere; no width self-check line is printed by either build.
Full output: `logs/A1.log` to `logs/A5.log`.

## Part B

`bin/partb.sh` is RES-M6's `bin/partb.sh` adapted: two binaries (BASE and NEW), both run with `--overlap on --state-residency on --max-running 4`;
per checkpoint, arms BASE NEW NEW BASE, each a fresh `om-server --engine mlx` and a fresh run dir. Warmup, then SIZE 4000 at STREAMS 1 and 4 with
`scripts/bench/inf1_client.py` from the PR head (same client for every arm), 256 tokens, prompts from `ONE_MIND.md` at 651cb11.
Untimed first look: not a timing gate, the m1_gate conditions were not checked. Start time is measured from launch until the port accepts a connection.
Commands: `partb/commands.txt`. Reader: `bin/partb_read.py` (RES-M6's reader with the arm names changed), output `partb/summary.txt`.

ms/step: median of the gaps between text chunks from chunk 32 to 256, over all requests of the cell (every request gave 256 chunks for 256 tokens).

| checkpoint | streams | BASE #1 | NEW #2 | NEW #3 | BASE #4 |
|---|---|---|---|---|---|
| 8bit | 1 | 20.80 | 18.38 | 18.63 | 18.56 |
| 8bit | 4 | 33.89 | 31.54 | 32.94 | 33.47 |
| 4bit | 1 | 12.21 | 12.53 | 12.37 | 13.01 |
| 4bit | 4 | 34.39 | 32.89 | 33.06 | 34.85 |

Engine start, seconds (launch to listening): 8bit BASE 6.27 / 6.67, NEW 6.24 / 6.09; 4bit BASE 5.57 / 6.05, NEW 5.34 / 5.88.

Peak memory footprint (`/usr/bin/time -l`), bytes: 8bit BASE 2733820520 / 2736425648, NEW 3195243448 / 3116206960;
4bit BASE 2360002936 / 2319862160, NEW 2805271168 / 2718665344. NEW peaks above every BASE run of its checkpoint, by 359 to 485 MB (decimal).

Every run: steps_failed=0, refused=0, submitted=6 ended=6, tokens_out=1536; recurrent states kept_as_arrays=1629 digested_in_place=1629 in all eight.
Client stderr is empty for all eight.

Reply text: 12 requests (6 per checkpoint), each compared across all four arms: **0 differ**.

verify-run `--engine mlx` on the first NEW run dir of each checkpoint: 8bit-2-NEW rc=0 (plans_rerun=819, plans_failed_as_logged=0),
4bit-2-NEW rc=0 (plans_rerun=818, plans_failed_as_logged=0). Logs: `partb/*.verify.log`.
