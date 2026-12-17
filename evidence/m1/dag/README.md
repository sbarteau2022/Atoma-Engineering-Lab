# G-DAG-1 on the M1

Provenance: ours, measured on 2026-12-16 at 254bef9 (PR 80, DAG-2b part 1) with a clean tree. Consumer: the decision to
let the served path use the typed DAG (ONE_MIND.md section 3.5.2).

- `g-dag-1-2026-12-16.txt`: the whole output of `crates/om-server/tests/dag_gate.rs`, run once on the 8-bit and the
  4-bit Qwen3.5-0.8B. Nothing was changed in the test or its case file.
- `env.txt`: commit, MLX library hashes, system, start time.

Again: `OM_MLX_MODEL_8BIT=<dir> OM_MLX_MODEL_4BIT=<dir> cargo test --release --features mlx -p om-server --test dag_gate
-- --nocapture`, with `OM_MLX_ROOT` set. About 5.5 minutes.
