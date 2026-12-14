PR-MLX-2, STAND-IN DRY RUN of the reference mode and the judge. Not a run of ours and not a result.

No logit of the engine is in this directory. The files named *-ours-*.standin.txt were written by
`reference.py mlx2-standin`: mlx-lm's own token-by-token half-precision computation choosing its
32 ids greedily, laid out as a run of ours. Their setting line reads standin-b16-stepwise and
their commit line reads none; every judgement made from them carries both. The stand-in is one of
the two half-precision computations the bounds of gates 1 and 2 are taken from, so those gates
hold for it by construction. What this shows is that the files flow end to end and that the
judge accepts what the reference mode writes; it shows nothing about the engine.

Made 2026-12-14 on the M1 (Apple M1, 8 GB, macOS 27.2.1), mlx 0.32.5, mlx-lm 0.32.2, numpy 2.5.5,
python of ~/baselines/mlx-lm, on the tree of branch submit/mlx2-kit as of the commit that holds
this text: the judge (sha256 3412071527ded8bb...e740d231b3, written into both reference files)
and the reference script after the review of evidence/review/mlx-executor-R15.txt part 5.

This is the second dry run. The first, at 46c657a with the scripts as on main 0062138, is in
this directory's history (commit a0f1620) and printed the same counts. Between the two the
reference began to keep its half-precision rows (S and O) and to state the token id file's
sha256, and the judge began to recompute e_mean and d from the rows and to check the float32
type. The 62 files both runs wrote (OURS, JOINT, R32) are byte-identical between them: the
whole stand-in and the float32 pass were recomputed from an empty directory and gave the same bytes.

dryrun.sh       the script that was run, from the tree's root
command.txt     its output: every command line, what it printed, its exit status. Stderr was empty.
<q>-ours-A.standin.txt, <q>-ours-B.standin.txt   the stand-in's two runs (<label>-ours.txt of
                directories A and B). A and B are byte-identical for both checkpoints.
<q>-reference2.txt          written by `reference.py mlx2` on the ids of A
<q>-judgement.standin.txt   written by `pr_mlx2.py judge`
SHA256SUMS      sha256 of the 98 .f32 files (per checkpoint 9 OURS and 2 JOINT in A, the same in
                B, and 9 each of R32, S and O in ref), which stay on the M1 under
                ~/dev/atoma-fixtures/mlx2-dryrun/

What was printed:
  8bit  reference: cases=9 positions=297 decided=232   judge: exit 0, gates 1 to 6 PASS,
        gate 7 bit-identical to solo (the stand-in writes its solo rows as the joint file)
  4bit  reference: cases=9 positions=297 decided=248   judge: exit 0, the same
  verdict: "8bit standin-b16-stepwise PASS / 4bit standin-b16-stepwise PASS / PR-MLX-2 PASS", exit 0
Decided positions per case, of 33 (8bit / 4bit): chat-b02 26/27, chat-b04 26/19, p1-64 28/29,
p1-256 26/32, p1-1024 29/29, one 25/29, new-a 27/33, new-b 19/27, new-c 26/23.
In the reference text, both half-precision arms (S and O) hold gates 1 to 4 at all 297 positions
of both checkpoints.
