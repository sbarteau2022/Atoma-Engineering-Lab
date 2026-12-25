# ATT-M1: Metal gate for PR 184 on the M1, 2026-12-23 UTC

Result: **PASS** on the gate. Part A passes in full; the engine did not refuse to start anywhere (no width 2-8 self-check refusal).
In Part B the reply text is identical between BASE and NEW for every request (12 of 12), and verify-run `--engine mlx` passes on one NEW
run dir per checkpoint. Of the four predictions on record, **the 4-bit one misses** (NEW shorter by 1.4 ms on the mean, not 3 ms);
the 8-bit one holds on the mean but not on the worst pair; 1 stream and peak footprint hold. Details below.

Commit tested (NEW): `b514522cbda764342e3fcff6c046a72e21f95b7128f0e8f20862ced3651dc44c`, head of `claude/project-thread-0xjo64` when fetched;
the head had not moved. Its parent is main `7d8e2b56`. Worktree `~/dev/atoma-res`, detached; target `~/dev/targets/res`.
BASE: main `7d8e2b564211a0835099e3db15fe1407dbc187f81d792d27bc54d38840f6ea8d` in a new worktree `~/dev/atoma-att-base`, its own target
`~/dev/targets/att-base` (built fresh, `partb/build-base.log`). Code changes BASE..NEW: `native/rt/rt_mlx_model_executor.cpp`, `rt_paged_sdpa.{h,cpp}`,
`rt_paged_sdpa_portable.cpp`, `tests/test_paged_sdpa.cpp`, `scripts/verify/paged_streams_cpu.py` (`env.txt`).
Both worktrees show 8 modified files, all `evidence/mem/corpus-c3/pilot/*/RUN.txt`; they show modified in a freshly added worktree too
(a checkout artifact), and no code file is dirty.
Everything was written to `~/dev/att-evidence/b514522c` during the run and copied here unchanged. `env.sh` is the RES-M6 / GDB-M1b env
(OM_MLX_ROOT, both checkpoints set), sourced for every step. No other server was running at start. Swap at start 494 MB of 2 GB;
1.25 GB after Part A; 1.24 GB through Part B (`partb/swap.txt`). I stopped nothing.

## Part A (`env.sh` sourced; `bin/parta.sh` stops at the first failure)

| step | command | result |
|---|---|---|
| A1 | `native/rt/tests/run_paged_sdpa_tests.sh $OM_MLX_ROOT $OM_MLX_MODEL_8BIT/model.safetensors` | ALL PAGED_SDPA TESTS PASSED |
| A2 | `cargo test --release -p om-core --features mlx --test mlx_real_model residency -- --nocapture --test-threads=1` | 3 passed, 0 failed, 13 filtered out |
| A3 | `cargo test --release -p om-drive --features mlx --test mlx_residency -- --nocapture --test-threads=1` | 2 passed, 0 failed, 1 ignored (`step_rate`, by design) |
| A4 | `cargo test --release -p om-server --features mlx --test overlap --test rows -- --nocapture --test-threads=1` | overlap 3 passed; rows 2 passed |

The new A1 lines (`logs/A1.log`, lines 171-173):

    streams: 88 rows bitwise equal to paged_sdpa of the sequence alone (P=16); bad tables refused
    streams: 88 rows bitwise equal to paged_sdpa of the sequence alone (P=256); bad tables refused
    streams rotation: 32768 offsets, 0 differ

## Part B (untimed; m1_gate conditions not checked)

`bin/partb.sh` is GDB-M1b's script with paths changed (BASE built beforehand). Per checkpoint, arms BASE NEW NEW BASE, each a fresh
`om-server --engine mlx --overlap on --state-residency on --max-running 4` and fresh run dir; warmup, then SIZE 4000 at STREAMS 1 and 4,
256 tokens, `scripts/bench/inf1_client.py` from the PR head, prompts from `ONE_MIND.md` at 651cb11. Reader `bin/partb_read.py` (GDB-M1b's),
output `partb/summary.txt`. Part B took about 5 minutes, so the 10-minute status tick never fired.

ms/step (median chunk gap, chunks 32 to 256, all requests of the cell):

| checkpoint | streams | BASE #1 | NEW #2 | NEW #3 | BASE #4 |
|---|---|---|---|---|---|
| 8bit | 1 | 18.81 | 18.80 | 18.91 | 18.97 |
| 8bit | 4 | 32.60 | 31.67 | 31.89 | 33.44 |
| 4bit | 1 | 12.61 | 12.67 | 13.01 | 12.95 |
| 4bit | 4 | 33.18 | 32.11 | 33.12 | 34.81 |

Predictions on record:

| prediction | numbers | verdict |
|---|---|---|
| 4-bit, 4 streams: NEW at least 3 ms shorter than BASE | mean BASE 34.00, NEW 32.62: 1.38 ms shorter; best pair (34.81 vs 32.11) 2.70 ms | **misses** |
| 8-bit, 4 streams: shorter by more than the spread between repeats | mean BASE 33.02, NEW 31.78: 1.24 ms shorter; spreads BASE 0.84, NEW 0.22; closest pair (32.60 vs 31.89) 0.71 ms | holds on the mean, not on the closest pair (0.71 < 0.84) |
| 1 stream: no change | 8bit BASE 18.81/18.97, NEW 18.80/18.91; 4bit BASE 12.61/12.95, NEW 12.67/13.01 | holds (inside repeat spread) |
| peak footprint: NEW no more than 50 MB above BASE | see below | holds against max BASE (+31 MB on 4bit); 4bit BASE itself spreads 175 MB |

Peak memory footprint (`/usr/bin/time -l`), bytes:

| checkpoint | BASE #1 | NEW #2 | NEW #3 | BASE #4 | NEW − max(BASE) | NEW − min(BASE) |
|---|---|---|---|---|---|---|
| 8bit | 2583939544 | 2548926912 | 2549746160 | 2554546672 | −34 MB | −5 MB |
| 4bit | 2000947360 | 2141636816 | 2207451344 | 2176370944 | +31 MB | +207 MB |

Engine start, s (launch to listening): 8bit BASE 5.97 / 6.17, NEW 5.92 / 5.66; 4bit BASE 5.35 / 5.77, NEW 4.99 / 5.01.

Longest single chunk gap, 4-stream cells, ms: 8bit BASE 263.42 / 212.22, NEW 482.54 (chunk 3) / 211.97; 4bit BASE 227.10 / 265.64,
NEW **566.03 at chunk 255** (4bit-2-NEW, stream 0) / 259.32. All others fall at chunk 1-3 (admission). The 566 ms stall at the last chunk is
outside the median window's effect but is new; it did not repeat in 4bit-3-NEW.

Every run: steps_failed=0, refused=0, submitted=6 ended=6, tokens_out=1536; kept_as_arrays=1629 digested_in_place=1629. Client stderr empty for all eight.

Reply text: 12 requests, each compared across all four arms: **0 differ**.

verify-run `--engine mlx`: 8bit-2-NEW rc=0 (plans_rerun=819, plans_failed_as_logged=0); 4bit-2-NEW rc=0 (plans_rerun=817, plans_failed_as_logged=0).
Logs: `partb/*.verify.log`.
