# Fixed-point step on the cloud CPU: the 13 PR-MLX-3 cases (same output on every device)

Provenance: run in thread "Ship same output on every device", 2026-12-23, commit 216c3ada (main 6bde604 + PR 194 + the
KAGGLE0_MODE=fixed runner). Cloud container, 4-core Xeon, MLX 0.32.5 CPU backend (OM_MLX_DEVICE=cpu), real
Qwen3.5-0.8B 8-bit and 4-bit weights (digests in each file).

Command (per checkpoint, A then B):
`sandbox-mlx-executor-parity fixed <ckpt dir> <weights digest> evidence/m1/mlx3/cases-mlx3.txt <out> <commit> vision_tower.`

Results:
- All 13 cases ran on both checkpoints; nothing refused. About 1 h 45 min per checkpoint (fixed mode prefills one token
  at a time). CPU timings are not speed results.
- Run B equals run A byte for byte on both checkpoints (`cmp`): same-machine replay holds.
- SHA-256: 8bit-cpu-A.txt 5d6f3738d18340d1ee89c0da777f95a707356d0af2d8edbb5cbc7d56a82a38d0,
  4bit-cpu-A.txt 07012082744574cfe90e92e0cb0bdb994abaae28ecbdb9bd4e73ddb361e8c3d3.
- The cross-device test is the T4 run of the same commit (Kaggle fixed-run1, KAGGLE0_MODE=fixed): its four
  *-fixed-*.txt files must equal these byte for byte. Not yet compared (Kaggle output download refused since 07:44Z).
- For information only, not a gate: the fixed-point tokens against the M1's float run (evidence/m1/mlx3/run/gather-sdpa),
  first differing generated position per case (32 = all equal):
  8bit chat-b02 26, chat-b04 13, p1-64 32, p1-256 32, p1-1024 32, one 32, new-a 16, new-b 0, new-c 4, held-a 12,
  held-b 32, held-c 32, held-d 19; 4bit chat-b02 26, chat-b04 15, p1-64 32, p1-256 32, p1-1024 32, one 1, new-a 32,
  new-b 25, new-c 15, held-a 32, held-b 32, held-c 32, held-d 0. How close fixed point stays to a float32 pass is
  H-FX-3 (FX-6), not judged here.

## Cross-device result (2026-12-23 15:57Z): PASS

The T4 run (Kaggle fixed-run2, commit a51dda3e, MLX 0.32.5 CUDA, FX kernels through `mx::fast::cuda_kernel`;
files in evidence/kaggle/fixed-t4/) gives the same file as the CPU on both checkpoints: every line is equal except
the `commit` line. Between 216c3ada and a51dda3e only the CUDA build's collect deadline (engine.rs) and the Kaggle
script changed; neither touches the math. The T4's A and B runs are also identical. So the 13 cases give the same
33 tokens, the same K/V page bytes and the same recurrent-state bytes (FNV) on the CPU and on NVIDIA.
T4 wall time: about 10 to 12 min per checkpoint for 13 cases (fixed-run1 failed only on the 60 s collect bound).
Not measured: Metal (NO MAC order), so the M1 is recorded as not measured, not owed.
