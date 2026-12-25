# RES-M6 rerun: Metal gate for PR 172 on the M1, 2026-12-22

Result: **PASS**. A5 passes in full, and in Part B the reply text is identical between ON and OFF for every request.

Commit tested: `b5c117da54642020b4e501c247b35db628532a1d0cf6117c8200fbadcc29d5c4`, the head of `claude/project-thread-0xjo64`
when fetched (it moves `struct rt_state_lease` out of the `extern "C"` block; it also touches `.github/workflows/gate.yml` and `ONE_MIND.md`).
A1 to A4 at a7f3f1b5 stand (`../a7f3f1b5/`). Worktree `~/dev/atoma-res`, detached at that commit, 0 dirty files.
`env.sh` is the same as at a7f3f1b5 (target `~/dev/targets/res`, same OM_MLX_ROOT, OM_MLX_MODEL_8BIT/4BIT in `~/models`).

Swap at start was 1.3 GB (over 1 GB). Memory free was 69% (`memory_pressure`). I did not stop the plugin MCP helpers: the
young ones belong to the session that ran this, and the others to another live Claude session. Swap is logged per arm in `partb/swap.txt`;
it stayed between 1.2 and 1.3 GB.

## A5

`native/rt/tests/run_tests.sh` with OM_MLX_ROOT set, OUT_DIR=`~/dev/targets/res/rt-tests`: **18 passed, 0 failed**, exit 0, no "not run" line.
The four suites that failed to build at a7f3f1b5 (test_engine, test_diag, test_completion, test_fault) pass. Full output: `logs/A5.log`.
(A first attempt ran without env.sh sourced, so the MLX suites were skipped; I discarded it and ran again with the env. Only the second run counts.)

## Part B

`bin/partb.sh` is the prepared script from `../a7f3f1b5/bin/partb.sh` with only the output directory changed. Per checkpoint, arms OFF ON ON OFF,
each a fresh `om-server --engine mlx --max-running 4` and a fresh run dir; OFF = `--overlap off --state-residency off`, ON = `--overlap on --state-residency on`.
Warmup, then SIZE 4000 at STREAMS 1 and 4 with `scripts/bench/inf1_client.py`, 256 tokens. Untimed first look (not a timing gate; the m1_gate conditions were not checked).
Commands: `partb/commands.txt`. Reader: `bin/partb_read.py`, output `partb/summary.txt`.

ms/step: median of the gaps between text chunks from chunk 32 to 256, over all requests of the cell (every request gave 256 chunks for 256 tokens).

| checkpoint | streams | OFF #1 | ON #2 | ON #3 | OFF #4 |
|---|---|---|---|---|---|
| 8bit | 1 | 22.23 | 19.35 | 19.60 | 22.82 |
| 8bit | 4 | 44.42 | 33.62 | 34.37 | 47.12 |
| 4bit | 1 | 16.47 | 13.26 | 13.74 | 17.96 |
| 4bit | 4 | 47.66 | 34.85 | 35.16 | 49.40 |

Peak memory footprint (`/usr/bin/time -l`), bytes: 8bit OFF 2437335416 / 2437122424, ON 2729806440 / 2736966248;
4bit OFF 1993590920 / 2057783432, ON 2359232864 / 2359986552.
The server prints no planned-width or memory line at start in this build; the start line gives pages=512, page_tokens=64, max_running=4, token_budget=256.

End lines (whole server run: warmup + streams 1 + streams 4):

| arm | steps enqueued ahead | recurrent states |
|---|---|---|
| 8bit ON #2 | enqueued=1525 used=1515 dropped=10 | kept_as_arrays=1629 written_to_the_pool_later=8 digested_in_place=1629 |
| 8bit ON #3 | enqueued=1525 used=1515 dropped=10 | same |
| 4bit ON #2 | enqueued=1517 used=1507 dropped=10 | same |
| 4bit ON #3 | enqueued=1521 used=1509 dropped=12 | same |
| every OFF arm | overlap=off enqueued=0 used=0 dropped=0 | all 0 |

Every run: steps_failed=0, refused=0, submitted=6 ended=6, tokens_out=1536.

Reply text: 12 requests (6 per checkpoint), each compared across all four arms: **0 differ**.

verify-run `--engine mlx` on the first ON run dir of each checkpoint: 8bit-2-ON rc=0 (plans_rerun=818, plans_failed_as_logged=0),
4bit-2-ON rc=0 (plans_rerun=820, plans_failed_as_logged=0). Logs: `partb/*.verify.log`.
