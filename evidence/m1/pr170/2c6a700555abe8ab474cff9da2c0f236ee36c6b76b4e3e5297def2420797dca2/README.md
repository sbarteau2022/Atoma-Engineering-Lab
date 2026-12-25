# PR 170 (Linux/CPU port) Q0 MLX suites on the M1, 2026-12-22, untimed

Head `2c6a700555abe8ab474cff9da2c0f236ee36c6b76b4e3e5297def2420797dca2` (branch claude/project-thread-xk6xsc), built in a worktree of the commit itself, cargo target outside the tree, `OM_MLX_ROOT` = the mlx-lm 0.32.2 environment's mlx. Swap about 1.05 GB at the start. Script: `src/pr170.sh`.

| Step | Result | First line |
|---|---|---|
| `native/rt/tests/run_tests.sh` with `OM_MLX_ROOT` (`run_tests.log`) | PASS, 18 of 18 | MLX suites `test_paged_decode`, `test_qmv_rows`, `test_mlx_model_executor` included; device architecture applegpu_g13g |
| `cargo build --release --offline -p om-server --features mlx` (`build.log`) | PASS | |
| `om-server --engine mlx` at 8 bit: start, one chat request, 32 tokens, SIGTERM (`serve-8bit-*`) | PASS | starts, replies, exits 0 |
| the same at 4 bit (`serve-4bit-*`) | PASS | starts, replies, exits 0 |
