K-10: repeats in the language model of Qwen3.5-0.8B, 8-bit and 4-bit. M1, 2026-12-16 (UTC). Reads only; not timed.
Provenance: written in this repository for packet K-10 (ONE_MIND.md 8.4.7), 2026-12-16. Consumer: K-10.

  evidence/m1/bytes/dup-scan/run.sh <out dir>      (run twice; all eight files came out identical)

<q>-summary.txt is the reading; <q>-digests.tsv lists every tensor, <q>-pairs.tsv.gz every pair of same-shape
matrices with its cosine, <q>-values.tsv every scales and biases tensor. dup_check.py compares the dequantized
matrices with mx.dequantize (0 of 187 differ).

                                                  8-bit          4-bit
  tensors that are byte for byte another          0 of 694       0 of 694
  same-shape pairs compared                       2,850          2,850
  pairs with cosine over 0.99 / over 0.999        0 / 0          0 / 0
  highest cosine                                  0.4425         0.4395
  scales: values, distinct                        11,748,352, 1,762    11,748,352, 1,759
  biases: values, distinct                        11,748,352, 1,810    11,748,352, 1,810

What it says. There is no repeated or nearly repeated matrix to share. The repetition is inside the group scales and
biases; ../condense times what reading them through a table is worth. Equal shapes only, no transposes.
