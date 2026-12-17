# PR-IEX-1, steps 1 to 4 and N1: the packer, the exact sums, the ground, its check, the replay and the arms

Provenance: ours, made on the M1 on 2026-12-16 from the weights at `2fc06364` (`evidence/m1/mtp-checkpoint/`) and the
development texts of U-1. Consumer: the certifier's review before step 3. No number here is a result of PR-IEX-1.

**Step 1, the packer** (`scripts/quant/iex_pack`, Rust; `scripts/quant/iex_pack_check.py`, independent, numpy)
- `pack.txt`: 187 matrices, X16 and X8; per matrix the SHA-256 of codes, multipliers and scales, the relative squared
  error and how often each of the eight scales won. About 70 s for both formats.
- `pack-check.txt`: the model packed twice, byte for byte the same; three matrices (1,552 rows) derived again in both
  formats, 0 rows differ; 1,024 blocks in exact rational arithmetic, 0 choose another multiplier.
- `pack-faults.txt`: seven planted faults, each caught and named.

**Step 2, the integer linear layer** (`scripts/quant/iex_linear.py`) **and E1** (`iex_e1_dev.py` on the GPU,
`iex_e1_check.py` on the CPU in int64, no shared code)
- `e1/*-calls.txt`, `e1/*-check.txt`: three development texts (1, 13 and 60 rows), every matrix, both formats: 561
  calls and 47,970,944 sums each, 0 differ.
- `e1-faults.txt`: the layer's limit test and four planted faults, each caught.

**What step 2 does not show.** Without mlx-lm the model cannot be run layer after layer. Only layer 0's input
projections got the input they get in the model; every other matrix got real numbers of the right width made from the
text with the checkpoint's own tensors (head of `iex_e1_dev.py`). That tests the arithmetic on every matrix. E1 as the
block states it, held-a through the model, is still to be run.

**Found on the way**
- Real sums stay small: the largest is 1,992,480, an eighth of 2^24. Chunks that are too long would pass E1 on them, so
  the limit test uses constructed inputs up to 54,620,160.
- 14 rows of `layers.0.linear_attn.in_proj_qkv` are so near zero that their scale is a subnormal float32. The GPU takes
  it as 0, numpy does not, so y differs there (values under 1e-34). The integer sums are equal. In E2's reading of GPU
  against CPU this can show as a difference in that layer's output, and it is not the sum's.
- The original checkpoint stores five kinds of norm weight less 1 (`kShifted`, `rt_mlx_model_executor.cpp`); whoever
  loads it must add the 1. The sum in bf16 rounds and in float32 does not, so G32 has to say which it uses.

Again: `iex_pack_faults.sh` and `iex_e1_faults.sh` in `scripts/quant/tests` state their arguments. The packs and the
recorded inputs are on the M1 in `~/dev/atoma-fixtures/iex`.

## Step 3: the ground G32 and the fed-ids mode (2026-12-17)

Consumer: the certifier's review before step 4. Development texts only; none of the thirteen cases was run.

- **The ground**: `reference.py iex-g32`. It widens each stored tensor to float32 first and lets mlx-lm rename and add
  the 1 afterwards, so the 1 is added in float32. `mlx_lm.load` adds it in bf16, which changes all 61 norms. It names
  and refuses a tensor that is neither the language model's nor under `model.visual.` or `mtp.`.
- **The replay**: `parity fed`, in `src/fed.rs`, for A8 and A4 as served (paged read, pieces of one page, then one step
  per fed id). `native/rt` is unchanged.
- `step3/run.txt`: the whole output of `scripts/quant/tests/iex_step3_dev.sh` at the commit it names (home and temporary
  paths shortened). `G32-dev.txt`, `A8-fed-dev.txt` and `A4-fed-dev.txt` are the records it wrote. The logits are on the
  M1 in `~/dev/atoma-fixtures/iex/step3-dev` (1.7 GB).

What it shows
- All 320 tensors equal the file's bytes, read without MLX, in float32. Two runs of the ground are byte for byte equal.
- Fed the ids that PR-VERIFY-M-1's development runs chose, the replay gives the rows those runs recorded, bit for bit:
  8 texts at 8 and at 4 bit, 16 of 16. Another mode of the runner wrote those records.
- The planted faults are refused by name or change what they should; one changed id moves the rows from that id on.
- MLX's two hashes after the run are those before it (`env-mlx-lm.txt`).

What it does not show. The table of distances at the end of `run.txt` is a check of direction on practice texts (8-bit
nearer than 4-bit), not Q1 and not a result. Nothing independent of mlx-lm checks the ground's forward pass.

Found on the way: on its first try the loader asked the GPU to convert all the weights while the file was still being
read, and the GPU stopped with a timeout. It now reads each tensor before converting it, and has not failed since.

## N1: the ground against an independent program (2026-12-17)

Consumer: the certifier's point N1 (`evidence/review/iex-1-step3-R15.txt`), owed before any judged case. Reported, judged
by nothing; the eight development texts only.

`sandbox/mlx-executor/parity/hf_check.py` runs the same checkpoint in HF transformers on PyTorch, CPU, float32 and
compares with the rows of step 3's G32. It shares no code with mlx-lm or MLX. At commit `77cc2a3`:

| Run | Texts whose 32 greedy ids are G32's | Rows with G32's highest logit | Largest absolute difference |
|---|---|---|---|
| `n1/hf.txt` | 8 of 8 | 264 of 264 | 0.0000699 |
| `n1/hf-bf16-norm.txt`, planted fault: norm weights rounded to bf16 after the 1 is added | 7 of 8 | 263 of 264 | 0.0885 |

- The second run shows that the check can see a wrong ground, and why G32 must add the 1 in float32: the rounding alone
  changes the ids of `dev-1015` from the second on, where G32's two highest logits are 0.0029 apart.
- Each text's 32 ids come from this program's own greedy run with a cache; the 33 rows come from one pass over the text
  and G32's ids.

Environment: interpreter `~/.local/pipx/venvs/sentence-transformers/bin/python` (Python 3.14), torch 2.12.1, transformers
5.13.0, numpy 2.5.1, safetensors 0.8.0, 4 threads; its `libtorch_cpu.dylib` has the hash its install record states. That
environment was already on the Mac and was used read only: nothing was downloaded or installed. `~/elletest` (torch
2.13.0), named first for this check, was not used: its `libtorch_cpu.dylib` is missing, so torch does not load there.

What it does not show: anything about the thirteen judged cases, or about texts longer than 1,023 ids.

## Step 4: the arms, E1 through the model and the order map (2026-12-17)

Consumer: the certifier's review before step 5. Development texts only; none of the thirteen cases was run, and none
will be until step 4 is reviewed.

- **The runner**: `scripts/quant/iex_run.py`, one file, four modes. `arm` writes the 33 rows of each text; `sums` keeps
  every integer linear call for E1; `map` runs E2's ways and both readings; `cpu` compares the GPU with MLX's CPU stream.
  It loads the model through mlx-lm, replaces every linear layer and the embedding, and refuses to run if one is left.
- **The test**: `scripts/quant/tests/iex_step4_dev.sh <python> <bf16> <4-bit> <pack> <G32 dir> <new out dir>`, with
  `test_iex_taps.py` (the taps change no logit).
- `step4/run.txt`: the whole output at the commit it names (`4cdf5b1`, after the review) (home and temporary paths shortened). `*-arm.txt`, `*-map.txt`
  and `X16-cpu.txt` are the records; `*-operations.txt` list the operations in model order (the same for every text);
  `*-e1-calls.txt` list E1's calls. Logits, digests and sums stay on the M1 in `~/dev/atoma-fixtures/iex/step4-dev-c`.

Conditions agreed before the run, written into each record's `says` line:
- (a) A4s runs with float32 activations, and its stored bf16 scales, biases and norms widened to float32. It is not
  as served, and it is used for E2 only.
- (b) Q2's 33 rows per text come from one pass over the text and G32's ids, for X16, X8, X16w and BFa. E2's ways
  (token by token, one pass, pieces of 64, M = 1 to 16) are separate runs.
- (c) BFa: y = s (q Wᵀ), W the bf16 weights widened to float32, q the INT8 codes as float32, the sum in float32 in no
  fixed order (that is the point of the arm), s applied after the sum. The embedding lookup reads the bf16 rows widened.

What it shows
- The arms: four arms on eight texts, 33 rows each. X16 run twice gives the same record. Three full runs of the
  whole test (at `4f2f378`, `1bd145e` and `4cdf5b1`) give the same logits, digests and sums, byte for byte; the
  records differ only in the program's hash and, after the review, X16w's weight lines. Compared each time: the
  map, CPU and E1 files and every logit file.
- E1 through the model, dev-late: X16 and X8 each make 187 integer calls, 42,784,896 sums, and none differs from int64
  on the CPU (largest |sum| 963,725, under 2^24). The rescaled outputs of all 187 calls and the embedding's looked-up
  rows equal numpy's, bit for bit, once numpy flushes subnormals as the GPU does (layers.0 `in_proj_qkv` has 14 rows
  of subnormal β, found in step 2). X16w's 187 float32 weights equal beta m c computed from the pack.
- E2 on dev-late, dev-13 and dev-1015, with token by token run again as a control (it differs nowhere, for both arms):
  - X16: one pass, pieces of 64 and M = 16 differ in attention only, in all 6 attention layers. M = 1, 2, 4 and 8
    differ nowhere. No linear layer differs in any way.
  - A4s: one pass, pieces of 64 and M = 16 differ in nearly every linear layer, plus attention. M = 4 and 8 differ in
    linear layers only. M = 1 and 2 differ nowhere.
  - Both readings agree on every text: the first difference is always on the isolated list.
- Read by the block's rule, on practice texts: for M = 4 and 8, the linear layers are the only operations that differ
  in A4s and none differs in X16, so for those widths the format removes the order dependence of mlx-lm's operations.
  For one pass, pieces of 64 and M = 16, attention still differs in X16. It is the next place that would need fixed
  point.
- GPU against CPU, X16, dev-late: the norms, `conv1d`, the gated-delta recurrence and its state, rope, attention and the
  final norm differ. Among the linear layers, only layer 0's `in_proj_qkv` differs (the subnormal β).
- Refusals: the 4-bit checkpoint as X16 or BFa, the original checkpoint as A4s, the judged cases on a development G32,
  a folder that already holds a run, and a case not in the file.
- Planted faults, each in a copy of the scripts: a float16 sum (E1 fails at call 0, layer 0 `in_proj_qkv`); one INT8
  weight changed on the GPU side only (E1 fails at call 76, `layers.9.mlp.up_proj`, 44 sums); one `conv1d` input
  doubled (the isolated test names `conv1d` in one pass and pieces only, where it was changed).

**After the review** (`evidence/review/iex-1-step4-R15.txt`, F1 to F4):
- F1: the embedding's looked-up rows of X16 and X8 (beta[id] m c[id]) and X16w's float32 weights were checked by
  nothing. `sums` now records the rows' digest with their ids, and `iex_e1_check.py` recomputes them from the pack. The
  X16w record holds each matrix's weight digest, and `iex_x16w_check.py` (no code shared with the runner) recomputes
  all 187.
- F2: the rescale comparison only counted. It now fails by name on any call that differs. numpy takes a subnormal
  float32 as a zero of the same sign, as the GPU does. With that, all 187 calls match, including layers.0 `in_proj_qkv`
  with its 14 subnormal β, so no call is excused.
- Planted faults, each in a copy of the scripts, each failing the check by name: C1, the looked-up rows without β;
  C2, y = β (s S) in place of (β s) S; C3, X16w's weight m c without β (all 187 matrices differ).
- F3: BFa's arithmetic is checked only by reading (see below). F4: the E2 reading for M = 4 and 8 is on practice texts
  and maps mlx-lm's operations; it decides nothing until step 5 runs on held-a, chat-b02 and held-d.

What it does not show. BFa's arithmetic is checked only by reading the code: its sum is float32 in no fixed order by
design, so no bit check of it exists, and no bound can tell s applied before the sum from s applied after it. The distance table in `run.txt` is a check of direction on practice texts, not Q1 or Q2: BFa is
nearest to G32 (mean |difference| 0.16 to 0.22). X8, X16w and X16 (0.43 to 0.55) are a little nearer than A4 was in
step 3 (0.53 to 0.63) and far from A8 (0.05 to 0.06). Nothing is timed. E2 describes mlx-lm's
operations under each way, not our executor's. The ways are the block's, but the texts are not held-a, chat-b02 and
held-d, and the CPU comparison ran on dev-late, not held-a.

Found on the way: the first full run (`step4/run-first.txt`, at `4f2f378`) failed one line. The refusal test for BFa
was handed the original checkpoint, so BFa ran instead of refusing. The test was wrong, not the runner: `1bd145e` gives
it the 4-bit checkpoint, and the second run passes every line.
