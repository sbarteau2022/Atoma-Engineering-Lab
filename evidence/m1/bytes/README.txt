Weight code entropy on the M1, first reading for K-10. Taken 2026-12-15 at main cff9bfd.

Command, run from this folder for q in 8 and 4 (stderr was empty both times):
  HF_HUB_OFFLINE=1 ~/baselines/mlx-lm/bin/python -I -B weight_entropy.py ~/models/Qwen3.5-0.8B-${q}bit $q \
      ../../../sandbox/mlx-executor/parity/weights_digest.py ${q}bit-per-tensor.tsv > ${q}bit-totals.txt

Counted: the 187 uint32 tensors of the language model (the packed quantized codes), 751,894,528 codes.
Not counted in the entropy: 507 floating-point tensors (scales, biases, norm weights and the like),
47,990,976 bytes in each checkpoint; 153 tensors under vision_tower.

  checkpoint   stored codes     order-0 floor    share of stored
  8bit         751,894,528 B    721,254,868 B    95.93%
  4bit         375,947,264 B    347,288,864 B    92.38%

One table per tensor instead of one for all changes the floor by less than 0.01 point.
This is the per-symbol floor only. A coder conditioned on neighbouring codes or on the group is not
measured here. Files: <q>bit-totals.txt (the script's output), <q>bit-per-tensor.tsv (per tensor:
shape, code count, entropy, the full histogram).

--------------------------------------------------------------------------------------------------------
SECOND READING: every part of a decode step (V3-4, K-10). Taken 2026-12-15 on the same M1 8 GB.
Provenance: written in this repository for packet K-10 (ONE_MIND.md 8.4.7). Consumer: K-10's rule.

Command, from the repository root, with an empty work folder:
  evidence/m1/bytes/byte_budget.sh <work folder>
It builds the parity program and coder.cpp, runs test_coder.py (streams with a known answer and planted
faults; test_coder.txt), captures K/V pages and recurrent state from real runs of this repository's MLX
executor (captures.txt: run, page count, sha256; the page files themselves are not kept), and prints
<q>bit-budget.txt. <q>bit-raw-counts.tsv.gz holds the histogram of every stream. Not a timing: the machine was
not quiet and did not need to be.

Checks met: order 0 reproduces R-023 to the byte on both checkpoints (the script stops otherwise); all 847
tensors fall in one part and the parts add up to the checkpoint; every floor is given as a closed form and as
the size of a real rANS encoding that was decoded and compared, frequency tables counted.

  part (coded, best model tried)      8-bit saves    4-bit saves    (of the part's own bytes)
  weight codes                             4.50%          8.44%
  group scales and biases                 46.79%         46.68%
  norms, conv, other language floats      31.29%         31.29%
  K/V pages, 32,768 tokens                35.20%         35.23%
  recurrent state                         15.9%          15.9%
  vision tower (no text step reads it)    33.99%         33.99%

  share of ALL bytes a step reads, saved by coding one part
                              8-bit: 1,024   8,192   32,768      4-bit: 1,024   8,192   32,768 tokens
  weight codes                       4.07%   3.68%    2.77%             6.95%   5.83%    3.75%
  group scales and biases            2.64%   2.39%    1.80%             4.80%   4.03%    2.59%
  K/V pages                          0.52%   3.77%   11.59%             0.94%   6.38%   16.75%

THE 15% RULE. Weight codes: not built. No model tried passes, and at no context can it save more than 4.13%
(8-bit) or 7.15% (4-bit) of a step. Scales, biases and other floats: not built, under 5% of a step each.
K/V pages: below 15% except at long context. They cross at about 26,800 tokens on 4-bit (measured at 32,768:
16.75%) and at about 49,600 on 8-bit (computed with the 32,768-token ratio; no run that long was made).
So the rule admits one candidate, a coded-K/V kernel for long contexts, and nothing else.

What the K/V figure is and is not. Nearly all of it is the exponent (8 bits stored, about 2.5 needed); sign and
mantissa hardly compress. It is the size under one sequential stream with tables fitted to the very run it
codes. A kernel needs a fixed place for every page, so a usable format saves less, and at 4-bit the margin
over 15% is 1.75 points. Fewer bytes is not yet less time; K-11 measures how much the bus matters.

Limits. "Floor" means under the models listed in byte_budget.py; no script can show no better model exists.
One text, one model size. Bytes per accepted token are given for plain decode only, one token a step: no
acceptance rate has been measured on this system, so the drafted figure K-10 also asks for is still owed.
