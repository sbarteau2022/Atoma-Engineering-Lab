# UNP-M1: Metal gate for PR 180 on the M1, 2026-12-22

Result: **FAIL on the speed claim; the correctness gates pass.**
- Part A passes in full: A1 (`test_qmv_rows`, `test_qmv_rows_emulated`, `test_mlx_model_executor`, every row count 1 to 16 plus 32 at both widths, 0 outputs differ), A2 (om-server `rows` 2 passed, `overlap` 3 passed), A3 (om-core `mlx_real_model` 16 passed). Logs in `logs/`.
- Part B: the reply text is identical across all six arms for every request (12 of 12 requests, 6 arms each, 0 differing). verify-run `--engine mlx` passes on one NEW run dir per checkpoint (8bit-3-NEW, 4bit-3-NEW).
- The claim on record (4 streams: NEW at least 5 ms/step shorter than BASE at 4-bit and 3 ms shorter at 8-bit; no change at 1 stream; PACKED less than half of that) **is not reproduced.** At 4 streams, NEW is 0.46 ms/step *longer* than BASE at 8-bit and 4.22 ms/step *longer* at 4-bit. PACKED is within 0.6 ms of BASE everywhere. At 1 stream there is no change, as stated.

## Heads
| arm | commit | `git rev-parse <commit>:native/rt/rt_qmv_rows.h` | binary sha256 |
|---|---|---|---|
| BASE | main `d0faf9b8fc719fe3a75c54770d1a0ffa885baf982f4e6a73a1d4e7eeb152f3c6` | `efcbe7f138588e27ffecdfd20843c9ae65bee57c6eddb27287090a38b8929c65` | `43451d5c…` (the GDB-M1b NEW binary built from b4e9ae9e, reused because `git diff b4e9ae9e d0faf9b8 -- crates native` is empty) |
| PACKED | `c0af1b27bdbb77e277c79267efce504c7676eb841f292dbc63bc6257fa715e0d` (ancestor of NEW) | `7498b92bc17e088e7271dce8fcdad460484a09dcddd246d690a33dc45656e705` | `c48f3e01…` (own worktree, own target dir) |
| NEW | PR 180 head `64125702ea8ff36066a44cb7752e7ff774d554da3581a858fe68788900be7193` | `da8ef69f20a3a93d4a2283fdd6c543453e0d56b66916c3f3513f91e5857c9927` | `f936ead5…` |
Full shas in `partb/env.txt` and `env.txt`. No other om-server was running; swap 1757 MB used before, 1701 MB after (3072 MB total).

## Part B (untimed; m1_gate conditions not checked)
Arms per checkpoint in order BASE PACKED NEW NEW PACKED BASE, fresh server and run dir each, `--overlap on --state-residency on --max-running 4`, SIZE 4000, streams 1 and 4, 256 tokens, client `scripts/bench/inf1_client.py` from NEW, prompts ONE_MIND.md at 651cb11. Metric: median of chunk deltas from chunk 32 to the end over all requests of the cell (all streams decoding); one chunk per token.

Mean of the two runs per arm, ms/step:
| checkpoint | streams | BASE | PACKED | NEW | NEW−BASE | PACKED−BASE |
|---|---|---|---|---|---|---|
| 8bit | 1 | 18.99 | 19.27 | 18.92 | −0.07 | +0.28 |
| 8bit | 4 | 32.55 | 33.17 | 33.02 | +0.46 | +0.61 |
| 4bit | 1 | 12.83 | 12.76 | 12.92 | +0.10 | −0.07 |
| 4bit | 4 | 34.24 | 34.16 | 38.45 | +4.22 | −0.07 |

Per run (4 streams): 8bit BASE 31.70 / 33.41, PACKED 32.68 / 33.65, NEW 32.66 / 33.38; 4bit BASE 32.58 / 35.90, PACKED 32.96 / 35.37, NEW 36.86 / 40.05. The 4-bit 4-stream cell drifts up across the session (both BASE runs differ by 3.3 ms), so its spread is large; NEW is still above every BASE and PACKED run there.

Peak footprint (bytes, `/usr/bin/time -l`):
| run | 8bit | 4bit |
|---|---|---|
| 1 BASE | 2582284736 | 2134919400 |
| 2 PACKED | 2469349776 | 2136688872 |
| 3 NEW | 2583185904 | 2026457248 |
| 4 NEW | 2469382568 | 2141243552 |
| 5 PACKED | 2585364952 | 2025965704 |
| 6 BASE | 2582612392 | 2140899536 |
No arm is separated from the others by footprint.

Everything is in `partb/summary.txt` (from `bin/partb_read.py partb`), with the commands in `partb/commands.txt`, and per-run stderr, jsonl and verify logs. The PR was not patched.
