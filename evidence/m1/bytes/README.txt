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
