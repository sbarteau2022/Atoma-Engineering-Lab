PR-MLX-2, search for the cause of the uniform logit offset at 8bit new-a position 16.
Outcome: NO EXECUTOR DEFECT FOUND. No code was changed. No rerun was taken. The verdict of the run stands.

What was asked: find the stage (final norm, head, dtype entering them) where our computation leaves
mlx-lm's, fix it by principle, rerun once. Rule: if no real cause is found, stop and report.

What was done (locate.py, output in locate.txt; it reads the run's raw rows and runs mlx-lm only):
  1. Read the code. Our head is mx::quantized_matmul over the tied embedding, the primitive mlx-lm's
     as_linear calls; our final norm is mx::fast::rms_norm with the checkpoint's bfloat16 weight and
     eps 1e-06, the primitive mlx.nn.RMSNorm calls. Hidden state is bfloat16 in both. No difference in
     operation, order or dtype at the last shared stage.
  2. Recovered the final hidden state h (1,024 values) behind each row of logits by least squares over
     the head (248,320 rows, full rank). Checked on mlx-lm's own arm against the h it computed: largest
     error 0.002 on values of size up to 12; error along the offset direction 0.00002 or less.
  3. The offset is exactly the hidden-state difference seen through the head's mean row:
     +0.03620 against a measured +0.03619. So it enters before the head, in h.
  4. Our h differs from mlx-lm's token-by-token h by 1.44 in length at that position. mlx-lm's own
     one-pass h differs from its token-by-token h by 1.31 there, and by 1.3 to 1.9 at the neighbours,
     where ours is 1.2 to 2.1. Ours is no further from the reference than the reference is from itself.
  5. The difference is spread over the values (53% push the offset up, 47% down; cosine with the offset
     direction 0.09). Eight values carry most of it; each moved by a whole number of bfloat16 steps
     (2 to 12), which is rounding carried through the layers, as between mlx-lm's own two arms.
  6. Over all 297 positions the offset of ours less mlx-lm token by token has sd 0.0215; mlx-lm one pass
     less token by token has sd 0.0256. An offset at least as large as position 16's occurs at 18 of 297
     positions for ours and 23 of 297 for mlx-lm's one-pass arm. Position 16 is not an outlier of ours.

Reading: the offset is ordinary half-precision rounding in the hidden state, of the size mlx-lm's own
two computations differ by. It failed the gate there because the reference's two arms happened to
agree with float32 unusually well at that position (smallest bound of the 297), not because ours moved
unusually far. There is no stage to correct. Any change made now would be chosen by its effect on one
position, which the rules of this search forbid.

Not done, and why: no tap was added to the executor to read h directly; the recovery through the head
is exact to 0.00002 along the direction in question, and a tap would be new code inside the model
boundary for a diagnosis only.
