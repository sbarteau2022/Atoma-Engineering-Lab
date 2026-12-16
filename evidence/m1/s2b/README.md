# S-2b: PR-MLX-3's gates on the prompt schedule the server uses

Provenance: run by its author, the M1 device session, 2026-12-16; not certified by its author. Ours MEASURED on the
M1 at commit `2a45776`. R32, S and O EXTERNAL (mlx-lm 0.32.2 on mlx 0.32.5). Consumer: ledger row R-034.

**Why.** R-030 judged a prompt fed in one step. `om-server` feeds it in pieces of 64 tokens, which is other
arithmetic, so prompts over 64 tokens were not judged (review `s2-R15.txt`, F1).

**What was run.** The runner of PR-MLX-3 with one more setting, `paged-decode-served`: the paged read, the prompt in
pieces of 64 and then what is left, as `om-sched`'s `take` cuts it for a recurrent model. The 13 cases, the reference
program and the judge are PR-MLX-3's, unchanged. The references were taken on the ids ours chose here.

**Order.** The runner was pushed before any run. `run.sh ours` ran; its texts and hashes were pushed (`72dc76f`)
before `run.sh reference` started. Taken once, nothing rerun. The runner's new setting was not reviewed before the run.

**Result.** The committed judge prints PASS for both checkpoints, old cases and held-out prompts, 0 failing positions.

| | 8bit old | 8bit held-out | 4bit old | 4bit held-out |
|---|---|---|---|---|
| positions decided | 221 of 297 | 110 of 132 | 248 of 297 | 114 of 132 |
| mean offset (bound 0.02967, 0.02847) | 0.01265 | 0.01090 | 0.01309 | 0.01023 |

Closest to a bound, all 429 positions: gate 1a 0.694 of it at 8-bit (chat-b04 17) and 0.809 at 4-bit (held-c 2);
gate 2 0.884 (p1-256 17) and 0.972 (chat-b02 13); largest offset 0.1086 and 0.1663 (bounds 0.4159, 0.3582).

**Why this is the served path and not a likeness of it.** The runner copies the schedule; it does not call `om-sched`.
`scripts/verify/s2b_served_ids.py` compares the 32 ids ours fed with the 32 tokens the server replied with in R-033:
26 of 26 cases are equal. The same check on R-030's whole-prompt ids finds 8 of 13 and 12 of 13, so it can tell the two
apart.

**What it does not say.** One sequence at a time, which R-033 ties to the served load by byte equality. Pieces of 64
only: another chunk size, a prefix cache hit, or overlap is another schedule and needs its own run. Nothing about speed.

Take it again with no Mac: `bash scripts/repro/all.sh` (row R-034; the 138 logits files stay on the M1 under
`~/dev/atoma-fixtures/s2b-run/`, named by `SHA256SUMS`).
