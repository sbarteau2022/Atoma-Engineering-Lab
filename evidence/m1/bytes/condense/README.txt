K-10, condense: group scales and biases read through a value table. One sitting, M1 8 GB, 2026-12-16 (UTC).
MEASURED. Off by default; nothing about the model changes.
Provenance: written in this repository for packet K-10 (ONE_MIND.md 8.4.7), 2026-12-16. Consumer: K-10.

  scripts/bench/k11_arms.sh evidence/m1/bytes/condense paged-decode paged-decode,token-only \
      paged-decode,scale-port paged-decode,scale-table

Same meter, gate, inputs, window and reader as evidence/m1/k11-arms. The gate refused once, then passed.

The 11,748,352 group scales hold 1,762 (8-bit) and 1,759 (4-bit) distinct values and the biases 1,810
(../dup-scan), so one table of each and an 11-bit index a value replace 32 bits a group by 22. "scale-table" reads
them that way in the kernel. "scale-port" is the same kernel on the plain scales and biases, so that the table is
read apart from our port of MLX's kernel. Both answer single-token steps only, and the plain arrays stay loaded:
this arm saves bus traffic, not memory.

Median of three rounds, every round in brackets.

                        8-bit                                       4-bit
  arm                   ms/step                     GPU MB/step     ms/step                     GPU MB/step
  main, paged           19.98 (19.98 19.91 20.48)         837.3     14.09 (13.97 14.34 14.09)         461.0
  token-only            18.99 (18.99 18.83 19.15)         836.8     12.95 (12.85 13.01 12.95)         460.7
  scale-port            19.18 (19.18 18.90 19.40)         836.9     12.90 (12.90 13.30 12.89)         460.2
  scale-table           18.76 (18.70 18.76 18.91)         822.1     12.91 (12.86 12.95 12.91)         446.6
  mlx-lm 0.32.2         16.10 (16.21 16.10 16.06)         837.5     10.01 (10.03 10.01 9.91)          461.1

What it says. The table saves 14.7 MB a step at 8-bit (1.8%) and 14.1 MB at 4-bit (3.1%), as computed from shapes.
In time it is 1.2% under token-only at 8-bit, with rounds that overlap, and level at 4-bit. Both are far under
K-10's 15% rule for building a coded kernel. Tokens equal main's in all 768 steps of every arm of ours.
