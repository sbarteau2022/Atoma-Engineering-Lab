# G-DAG-1 on the M1

Provenance: ours, measured on 2026-12-16 at 254bef9 (PR 80, DAG-2b part 1) with a clean tree. Consumer: the decision to
let the served path use the typed DAG (ONE_MIND.md section 3.5.2).

- `g-dag-1-2026-12-16.txt`: the whole output of `crates/om-server/tests/dag_gate.rs`, run once on the 8-bit and the
  4-bit Qwen3.5-0.8B. Nothing was changed in the test or its case file.
- `gate-planted-stale-state.txt`: the same test with a stale recurrent state planted; it fails, as it should.
- `overlap-two-models-run1..3.txt`: not the gate. A copy of it with overlapped steps on (`overlap-gate-copy.diff`), both
  models in one process; in each run one reply ends early. Run 1
  was made before the copy printed short replies. Finding F1 of `evidence/review/om-dag-2b-R15.txt`.
- `overlap-two-models-run4-message.txt`: the same with the engine's text printed. `stream-race.cpp`, `stream-race.txt`:
  the cause in plain MLX.
- `env.txt`: commit, MLX library hashes, system, start time.

Again: `OM_MLX_MODEL_8BIT=<dir> OM_MLX_MODEL_4BIT=<dir> cargo test --release --features mlx -p om-server --test dag_gate
-- --nocapture`, with `OM_MLX_ROOT` set. About 5.5 minutes.

## 2026-12-17, after the review's fixes

- `g-dag-1-2026-12-17-d57a79d.txt`: the gate as committed at d57a79d, overlap off: the new way "parting inside system"
  included, 48 reuses and 444 pages byte-equal on each model.
- `overlap-two-models-edaaf25-run1..3.txt`: the copy with overlap on (`overlap-gate-copy-2026-12-17.diff`), both models in
  one process, at edaaf25, which holds the stream fix (PR 84). It asserts that every driver used overlapped steps. The same
  setting ended a reply early in each of runs 1 to 4 above.

## cuts/: the same request with reuse on and off (2026-12-17, packet dag-equal-cuts)

Provenance: ours, on the M1, by the author of the change. Consumer: ONE_MIND.md section 3.5.2 rule 3 and the
`--prefix dag` row of section 8.7. Made by `scripts/bench/dag_cuts.sh`, which says what each arm is. Nothing is timed.

- `run.txt`: the result, with the commits and the digests of both servers and of every request. Every reply with reuse
  on is the reply with it off, at 8 and 4 bit. The last column is the server from before the change with nothing reused:
  its other cuts alone change 3 of 7 replies at 4 bit and none at 8 bit.
- `requests/`: saved requests of the agent loop against our own server. a1 to a4 are from a run of 2026-12-16 at
  temperature 0, b2 to b4 from `evidence/m1/harness/three-step` (its first request is a1). They are turns of one task
  and share their start, so they are not seven independent prompts.
- `g-dag-1.txt`: gate G-DAG-1 again, on the changed code.

The server from before the change was built from a branch whose `crates` and `native` equal 71fa809's.
Again: `scripts/bench/dag_cuts.sh <om-server> <commit> <old om-server> <commit> <models dir> <out file>`.
