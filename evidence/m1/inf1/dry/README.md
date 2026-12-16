# PR-INF-1-M1, trial rounds: no time was kept

Provenance: ours, `scripts/bench/inf1_m1.sh <dir> dry` on the Apple M1 (8 GB), 2026-12-16 local time. Consumer: the
review the block asks for before the sitting. Nothing here is a result of the block, and no file holds a time.

- This directory: the trial at commit `43a9e48`, the scripts as submitted.
- `first/`: the trial before it, at `506e784`, before piece sizes and the leading-space rule were added. Its
  `summary.txt` is what the reader printed then.

What the two say:

1. Every request our server and mlx-lm got was answered with 256 tokens, equal prompt counts and no reused tokens, and
   each gave the same 28 texts in both trials. Our run records replay.
2. **oMLX answered all 12 cells in the first trial and refused 5 in the second**, all at 8-bit, by its own memory guard
   ("process memory limit exceeded", "prefill memory guard rejected this prompt"). The settings were the same. The Mac
   had other apps open and 2.8 to 5.0 GB in swap in both. Cause not established; its messages name a limit of about
   1.9 GB, far under the 8 GB.
3. oMLX sends its text in 25 to 100 pieces for 256 tokens, and its first piece is at most 4 characters, as ours and
   mlx-lm's are.
