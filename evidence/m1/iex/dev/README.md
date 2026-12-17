# PR-IEX-1, steps 1 to 3 and N1: the packer, the exact sums, the ground, the replay and the ground's check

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
