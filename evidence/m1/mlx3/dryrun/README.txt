Dry run of PR-MLX-3's reference and judge at full size. NOT a run of ours and not a result.
Provenance: made 2026-12-16 on the M1 for this repository, before the review of the judge.

mlx-lm's own token-by-token half-precision computation stands in for ours (setting
standin-b16-stepwise), on the 8-bit checkpoint, as both run A and run B. It is also arm S of the
reference, so its pass says nothing about the gates' strength: it shows that the files, the case
file, the bounds and the two parts go through at 248,320 logits a row.

  reference.py mlx3-standin <8-bit checkpoint> evidence/m1/mlx3/cases-mlx3.txt <a> 8bit
  reference.py mlx3 <8-bit checkpoint> evidence/m1/mlx3/cases-mlx3.txt <a> <ref> 8bit
  pr_mlx3_judge.py judge evidence/m1/mlx3/cases-mlx3.txt <ref>/8bit-reference3.txt <ref> <a> <a> 8bit <out>

The 39 logit files of the reference (R32, S and O on 13 cases) have the sha256 the calibration
recorded: the reference repeats bit for bit on this machine. The .f32 files were then deleted.
