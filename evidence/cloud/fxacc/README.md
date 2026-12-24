# PR-FX-ACC-1: fixed-point accuracy against full precision (2026-12-23)

Preregistered in ONE_MIND.md section 6 (block PR-FX-ACC-1) at commit 3699a61, before either comparison ran.
AUTHOR-REGISTERED (no non-author freeze). Both parts: **PASS**.

## Part A, H-FX-3 on checkpoint activations (cloud CPU, this folder, `part-a/`)

Inputs: the first 4,096 ids of ONE_MIND.md at e3c8c20 (text sha256 d7f3a18f...), a float32 mlx-lm 0.32.2 pass on
MLX 0.32.5 CPU (`scripts/fx/capture_gdn_inputs.py`; `*-capture-meta.txt`). Each of the 18 gated-delta layers, 16 value
heads each, stepped through the FX twin and the long double reference on the same block-grid inputs
(`native/rt/tests/fx_gdn_real.cpp`, run by `scripts/fx/fx_acc_part_a.sh`, read by `scripts/fx/fx_acc_read.py`).
Per-layer reports `<label>-layer-NN.txt`, per-position curves in `curves.tar.gz`, summaries `<label>-part-a.txt`.

| | 8 bit | 4 bit | line |
|---|---|---|---|
| worst state error, any head, any position | 3.15e-8 (layer 10 head 10, position 1) | 1.10e-8 (layer 22 head 14, position 1024) | predicted < 1e-4; kill > 1e-2 |
| error at position 4,096, median / max over 288 heads | 2.23e-9 / 6.74e-9 | 2.16e-9 / 8.15e-9 | |
| largest fitted error at 32,768 | 1.99e-8 (layer 0 head 14, slope 0.42) | 3.68e-8 (layer 0 head 8, slope 0.67) | kill >= 1e-2 |
| monotone heads | 0 of 288 | 0 of 288 | predicted none |
| worst gated-output error | 2.77e-7 | 2.68e-7 | reported |
| stalled-decay census: largest word fraction / Frobenius share | 6.1e-5 / 9.04e-10 | 6.1e-5 / 7.87e-10 | share predicted < 1e-9 (holds, narrowly) |

## Part B, the 13 cases' tokens against float32 (Kaggle T4, `evidence/kaggle/fxacc-t4/`)

`KAGGLE0_MODE=fxacc` at 3699a61 (Kaggle run fxacc-run1, about 0.3 GPU h): reference.py mlx3 (mlx-lm 0.32.2, MLX
0.32.5 CUDA) over each case and the fixed run's ids, judged by `scripts/fx/fx_acc_tokens.py`; re-judged in the cloud
from the copied reference files with the same result.

| | 8 bit | 4 bit |
|---|---|---|
| rows where the fixed token is not float32's top id | 1 of 429 (held-a row 12, gap 0.0091, m 0.85) | 2 of 429 (chat-b02 row 29, gap 0.0137, m 1.35; one row 1, gap 0.0022, m 1.82) |
| of them where float32 is decided | 0 | 0 |
| gate 3 failures (prediction 0; kill at 1) | 0 | 0 |

Not preregistered, a reading for comparison: the library (bf16) runs of PR-MLX-3, each judged on its own ids, leave
float32's top id at 7 to 10 of their 416 rows 0 to 31 (M1 gather and paged 7 and 7, cloud CPU 7 and 8, T4 9 and 10;
4 bit and 8 bit), all at near ties. The fixed run does so at 2 and 1 of the same 416 rows. So the earlier token splits
between fixed and the float runs sit where float32 itself is a near tie, and the fixed run is nearer float32's choice.

## Not shown

H-FX-2 (perplexity, the 313-reply agreement and GSM8K against a float64 forward pass): it needs fixed logits out (a
named refusal today) and the float64 forward. Part A's reference is long double on float32-captured inputs, part B's
is float32. Nothing about Metal, speed, batching or several sequences.
