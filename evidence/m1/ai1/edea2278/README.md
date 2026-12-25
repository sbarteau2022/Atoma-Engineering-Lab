# AI1-M1 for PR 181 at edea2278: PARTIAL, stopped on the owner's word

Stopped at 01:2xZ on 2026-12-23 when the owner said Mac testing has ended (work moves to cloud/Kaggle). Only item 1 had started; the
exploratory sway run (item 2) never started. I stopped my own processes (screen ai1-s and its children, pids 4476 4480 4507 4508 4519 5109)
with SIGTERM; `progress.txt` shows exit=143 from that stop.

Commit: `edea2278fe65b676822d93ff984611255a9d29d19105dc597ab55ff7c41b4f49` (head of `claude/project-thread-vsifyu` when fetched; merge-base
with main 7d8e2b56). Worktree `~/dev/atoma-ai1`, target `~/dev/targets/ai1`. env: `env.sh`, `env.txt` (includes the RUN.txt/run.txt case-collision
note and the local skip-worktree flags).

What ran (`logs/S1.log`): `OUT_DIR=$CARGO_TARGET_DIR/rt-tests native/rt/tests/run_tests.sh` with OM_MLX_ROOT set. It runs every suite and decides at
the end, so it was still going when stopped, inside `test_mlx_fx_gdn`. 332 PASS lines before that. **One suite had failed: `test_fx_attn`**
(a portable suite, not Metal), 15 tests, 2 failures:

    CHECK failed native/rt/tests/test_fx_attn.cpp:202: worst < 2.0L
    CHECK failed native/rt/tests/test_fx_attn.cpp:274: worst <= 1.0L
    rope table digest 5f8215abe28062f2, worst |table - long double| 256 units of 2^-62
    FAIL the_rope_tables_are_the_committed_ones_and_near_long_double
    rope (theta 1000000, rope_dims 64) has no frozen inverse-frequency table (frozen: (10000000, 64), (10000, 64), (10000, 128), (1000000, 128), (500000, 128), (10000, 256)); add it to scripts/fx/gen_fx_tables.py and record the new digest
    rope: worst error beyond half a step, as a fraction of the stated bound: 66.6
    FAIL rope_is_within_half_a_step_and_its_stated_error

Not run: the rest of the Metal suites after test_mlx_fx_gdn, and `cargo test -p om-server --features mlx --test rows --test overlap`.
I did not check whether the test_fx_attn failure also happens on main.
