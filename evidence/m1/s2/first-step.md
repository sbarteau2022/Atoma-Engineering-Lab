# The first model step of every process behind a MEASURED row that ran the MLX executor

Provenance: ours, read from the committed commands and scripts on 2026-12-15 (local time). Nothing was run again.
Consumers: the certifier, ONE_MIND.md row R-033.

Why: until packet S-2, the first call of MLX 0.32.5's `gated_delta_update` in a process chose its kernel for good:
more than 8 tokens, chunk 8; 8 or fewer, chunk 1. The bits differ (README.md beside this file). From S-2 on the
engine makes that call itself with 64 tokens and checks the result.

| Row | Processes | First step, tokens | Read from | Kernel |
|---|---|---|---|---|
| R-020 | runs 11 to 14, one process each | 13 (case `chat-b02`, whole prompt) | `runs/RUNS.txt`, the first case of `run-11` to `run-14` | chunk 8 |
| R-022 | 8 (two reads, two widths, A and B) | 13 (`chat-b02`, whole prompt) | `evidence/m1/mlx2/run/run.sh`, `cases-mlx2.txt` | chunk 8 |
| R-025 | 6 page captures (three prompts, two widths) | 512 (prompts 1,024, 8,128 and 32,704, in steps of 512) | `evidence/m1/bytes/byte_budget.sh`, `decode_loop.rs` | chunk 8 |
| R-026 | every `ours-*` run | 512 (prompt 1,024) | `scripts/bench/bus_share.sh`, `decode_loop.rs` | chunk 8 |
| R-030 | 8 (two reads, two widths, A and B) | 13 (`chat-b02`, whole prompt) | `evidence/m1/mlx3/run/run.sh`, `cases-mlx3.txt` | chunk 8 |
| R-031, times and bus | every run of ours | 512 (prompt 1,024) | `scripts/bench/k11_arms.sh`, `decode_loop.rs` | chunk 8 |
| R-032, times and bus | every run of ours | 512 (prompt 1,024) | `scripts/bench/k11_arms.sh`, `decode_loop.rs` | chunk 8 |
| **R-031 and R-032, the 13-prompt exactness check** | one per prompt, width and arm | 12 prompts: 13 to 512. **Prompt `one`: 1** | `evidence/m1/k11-arms/exact.txt`, `scripts/bench/k11_exact.sh` | 12 prompts chunk 8, **`one` chunk 1** |

Named: **R-031 and R-032, prompt `one` of the exactness check, both widths, every arm and main.** Main and the arms
were compared on the same kernel, so "equal to main" was a fair comparison, but it was made on the kernel R-030 did
not judge. The check was owed once more over all 13 prompts (PR 54, finding F1). It has since
run on the fixed engine: 26 of 26, differences 0 (`evidence/m1/k11-arms/exact-script.txt`).

Not in the table, because they never reach this operation: R-021 and R-027 (the attention kernels called directly);
R-002, R-004 and R-013 (the CPU oracle); R-009, R-010 and R-011 and every mlx-lm arm or reference pass (mlx-lm 0.32.2
runs its own kernel, `mlx_lm/models/gated_delta.py`); R-023 (file bytes only).

Not a ledger row: the SV-7b timing (`evidence/m1/sv7b/run.sh`) began with 512 tokens. The suite
`crates/om-core/tests/mlx_real_model.rs` began with 3 or fewer wherever it ran before S-2; it compares runs of one
process with each other and records no tokens.
