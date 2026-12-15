Decode of batch V1 with the certifier's fix, timed again against main. M1 8 GB, 2026-12-15, mlx 0.32.5.
Provenance: run in this repository for the audit of PR 48. Consumer: that audit.

  main  c7d5699 (origin/main)
  fix   e6cfd09 (origin/claude/project-thread-mc96ms; the engine change is 8cf78f4, content check off by default)

8-bit checkpoint, paged-decode, prompt 1,024, 64 new tokens, steps 16 to 63, three alternating rounds:
  main 21.281 ms a step, fix 21.213 ms (medians of the rounds), fix/main 0.997. Same tokens in every round, and
  the same as in ../digest-cost. Before the fix V1 took 222.621 ms against main's 19.937 there.

summary.txt calls the second binary "v1": run.sh is the unchanged script of ../digest-cost, and here that binary is the fix.
Compare within this sitting only: main itself read 21.3 ms here and 19.9 in the earlier sitting.
This times the default, content check off. The cost with the check on was not measured again.
The gate refused once (GPU 81 percent) and then passed at its normal limits. No app quit.

Suites on the fix commit:
  run_tests-with-mlx.txt          15 passed, 0 failed
  cargo-test-om-engine-sys.txt    26 passed (19 + 7), 0 failed

Commands, each worktree fresh and with its own target folder:
  OM_MLX_ROOT=<mlx> CARGO_TARGET_DIR=<own folder> cargo build --offline --release   (in sandbox/mlx-executor/parity)
  evidence/m1/v1-audit/retime/run.sh <main binary> <fix binary>
  OM_MLX_ROOT=<mlx> bash native/rt/tests/run_tests.sh
  cargo test -p om-engine-sys --offline
The two binaries are the parity program, as in ../digest-cost, not om-server.
