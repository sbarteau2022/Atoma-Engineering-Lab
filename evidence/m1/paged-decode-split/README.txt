J-2 (V3-3): where the time of a paged decode call goes. One sitting, M1 8 GB, 2026-12-15. MEASURED, deciding nothing.
Provenance: written in this repository for packet J-2 (ONE_MIND.md 8.4.7), 2026-12-15. Consumers: the draft block
PR-PAGED-3 in ONE_MIND.md section 6, and R-021's explanation.

  scripts/bench/paged_decode_split.sh evidence/m1/paged-decode-split

The inputs and geometry of PR-PAGED-1 (real ids, layer 3, 8 query heads on 2 K/V heads, pages of 16 tokens, 64 blocks, two
passes), one new token, 30 rounds, arms rotated. Every arm's output equals MLX's byte for byte, except the
16-token launch arm, which is another input. GPU time is the command buffer's own start and end.

  cached tokens     step us   launch   kernel   gather   sum against step   step against MLX
   4,096              647.3    55.8%    22.7%    17.0%        -4.5%              1.217
   8,192            1,781.3    25.2%    33.7%    39.8%        -1.2%              1.746
  16,384            2,219.7    19.7%    40.3%    39.7%        -0.2%              1.733
  32,768            2,677.8    21.9%    55.9%    19.1%        -3.2%              1.388

The split sums to the step within 5 percent at all four contexts, which is the packet's test.

What it says. The gap to MLX is almost all the gather, and the gather is address arithmetic, not scattered pages: the
same kernel over pages in order costs the same (-34 to +45 us), and with flat addresses it is 0.90 to 1.12 times MLX's
GPU time. The reason is in the kernel: one block's keys are 64 apart and a page holds 16, so every key is in another
page and pays its own table load, division and remainder. Prefetching four keys (TK = 4) against one changes little
(0 to 8 percent). Host time explains 24 to 77 us of the gap.

Limits. 1,024 tokens takes the one-pass kernel and is not split. The ratios to MLX at 8,192 and 16,384 are larger
than R-021's (1.438 and 1.590); R-021 was taken before the launch change of P7-06 and is not corrected by
this. The gather's cost falls from 16,384 to 32,768, which is not explained here; step times are compared only
within a context, where the arms alternate. This is one attention call alone. In a whole model the
paged read is the faster of our two (evidence/m1/bus-share: 20.06 against 22.96 ms a step), because the other
read copies every page first. Swap was in use (env.txt). The first gate lines are from an earlier try that
took nothing; the sitting ran with the display off and no app quit.
