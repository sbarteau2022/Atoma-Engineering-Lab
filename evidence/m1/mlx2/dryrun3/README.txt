PR-MLX-2, THIRD STAND-IN DRY RUN (review part 6, step c). Not a run of ours and not a result.

Taken 2026-12-15 on the M1 at main ef8ec49, into an empty ~/dev/atoma-fixtures/mlx2-dryrun (the
second dry run's folder was moved to ~/dev/atoma-fixtures/mlx2-dryrun-second-2026-12-14), with
evidence/m1/mlx2/dryrun/dryrun.sh unchanged. The stand-in now states the computed weights digest.
Last lines, as review part 6 expects them:
  8bit standin-b16-stepwise PASS weights 7c337305...c509d93
  4bit standin-b16-stepwise PASS weights b4e3f20b...d547e469
  judge_sha256 bf84be6d...e39dc78f
  PR-MLX-2 PASS, exit=0
Counts as before: 8bit decided 232 of 297, 4bit 248 of 297. A and B byte-identical, both checkpoints.
Stderr was empty. command.txt has the home directory written as ~.

Before it, on the same tree (review part 6, steps a, b, d):
  a  cargo build --release --offline: exit 0. cargo clippy --offline -- -D warnings: exit 0.
     cargo test --offline -p sandbox-mlx-executor-parity-files: 6 passed, 0 failed.
     python -B -m unittest sandbox/mlx-executor/parity/test_mlx2_runner.py: Ran 6 tests, OK.
  b  weights_digest.weights_digest: 8bit 7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93,
     4bit b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469. Both equal the judge's table.
  d  parity mlx2 ... --only one, 8bit, reads gather-sdpa and paged-decode, into scratch: exit 0 each,
     one OURS file of 32,778,240 bytes (33 rows of 248,320 float32), and 8bit-ours.partial.txt whose
     first seven lines are the contract's and next four arch applegpu_g13g, ignored_prefixes
     vision_tower., moe_path decode-fast, page_tokens 64.

SHA256SUMS: the 98 .f32 files of this dry run, which stay on the M1.
