PR-MLX-3, THE RUN. Verdict of the committed judge: PR-MLX-3 PASS, for both attention reads.
Provenance: run by its author, the M1 device session, 2026-12-16; not certified by its author.
Label: ours MEASURED on the M1 at commit eadef0c (full hash in env-before.txt). R32, S and O EXTERNAL.

Taken once, 02:00 to 02:19 UTC, Apple M1 8 GB, macOS 27.2.1 (26B131), mlx 0.32.5, mlx-lm 0.32.2. AC power, no
thermal or performance warning before or after. The Mac was not idle (load about 5); nothing here is timed.

Order kept as the block requires: the runner and judge were certified (evidence/review/pr-mlx-3-judge-R15.txt);
run.sh ours, eight processes, all exit 0; our text files and hashes committed and pushed (c23e4dc); then run.sh
reference, on the ids of run A, the judge and the verdicts. Nothing was rerun.

WHAT THE JUDGE PRINTED
  read gather-sdpa:  8bit PASS (old PASS, held-out PASS), 4bit PASS (old PASS, held-out PASS), PR-MLX-3 PASS
  read paged-decode: the same

PER GATE (the two reads give the same figures). Failing positions, of 297 old and 132 held-out:
  gate                            8bit old   8bit held-out   4bit old   4bit held-out
  1a shape error                  0          0               0          0
  1b offset at every position     0          0               0          0
  1b mean offset                  0.01325    0.01105         0.01341    0.01075     (bounds 0.02967, 0.02847)
  2 error where it matters        0          0               0          0
  3 the token                     0          0               0          0
  4 the top ten                   0          0               0          0
  5 same twice                    equal      equal           equal      equal
  6 positions decided             229        114             249        114
  7 two sequences in one plan     bit-identical to solo, so server width 2 or more (decides no part)

HOW CLOSE (read from the judgements, all 429 positions)
  gate 1a, largest share of its bound: 8bit 0.694 (chat-b04 17), 4bit 0.662 (chat-b02 13)
  gate 1b, largest offset: 8bit 0.1086 (chat-b04 13), 4bit 0.1663 (chat-b02 13), bounds 0.4159 and 0.3582
  gate 2, largest share of its bound: 8bit 0.898 (new-a 32), 4bit 0.972 (chat-b02 13)

WHAT IT DOES AND DOES NOT SAY
  The old cases were expected to pass: the gate was written after R-022 was seen. The held-out prompts are the
  blind test, and they pass alone. PR-MLX-2 stays FAIL (R-022). Scope: this model's two checkpoints, greedy,
  prompts to 1,024 ids and 32 steps. Nothing about speed.

FILES
  run.sh, command-*.txt, stderr-*.txt, env-*.txt    the script, what it printed, the machine (home as ~)
  <read>/<q>-ours-A.txt, -ours-B.txt, -reference3.txt, -judgement.txt
  SHA256SUMS-ours   the 120 .f32 files of ours as committed before the reference ran
  SHA256SUMS        all 276 .f32 files, ours unchanged. They stay on the M1 under ~/dev/atoma-fixtures/mlx3-run/.
