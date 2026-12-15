K-11, first step (V3-4): the share of the memory bus a decode step uses. One sitting, M1 8 GB, 2026-12-15.
MEASURED. Decides nothing; it is not PR-PLACE-1 and opens no arm.
Provenance: written in this repository for packet K-11 (ONE_MIND.md 8.4.7), 2026-12-15. Consumer: K-11.

  scripts/bench/bus_share.sh evidence/m1/bus-share

The memory controller's own byte counters (IOReport, no root), sampled about every 30 ms beside: traffic of a
known size, an idle wait, this repository's MLX executor with both reads, and mlx-lm 0.32.2. Prompt 1,024
tokens of real text, 256 greedy tokens, steps 16 to 255 counted, three rounds in a fixed order of arms. Files:
bus.log (every sample), runs.log (every step), summary.txt (scripts/bench/bus_share.py, the only reading),
env.txt, gate.txt, cpu-integer-matrix.txt.

The instrument: against known GPU traffic the counters read 1.000 (read), 0.999 and 1.006 (copy) of the bytes
asked. The decode steps of the paged read and of mlx-lm read 1.003 to 1.007 times what K-10 computes from shapes,
so the two packets confirm each other.

  arm                 ms/step   all traffic   of nominal 68.25   of the most moved here, 59.81 GB/s
  ours, gather 8-bit    22.96     44.88 GB/s        65.8%              75.0%
  ours, paged 8-bit     20.06     47.03             68.9%              78.6%
  mlx-lm 8-bit          16.28     54.97             80.5%              91.9%
  ours, gather 4-bit    16.98     38.45             56.3%              64.3%
  ours, paged 4-bit     14.03     39.45             57.8%              66.0%
  mlx-lm 4-bit           9.94     50.02             73.3%              83.6%

What it says. (1) Our step reads the same bytes as mlx-lm's (the paged read; the gather read takes 5 to 9 percent
more) and takes 1.23 times (8-bit) and 1.41 times (4-bit) as long. So what separates us from mlx-lm is time in
which the bus is not filled, not bytes. (2) mlx-lm is near the ceiling. Against the most this sitting
moved it could gain at most 1.09 times at 8-bit and 1.20 times at 4-bit; against the nominal bus 1.24 and 1.36.
The 1.35 times over MLX that K-11 quotes for arm (a) would need 99 percent of the nominal bus at 4-bit. (3) The
row's estimate for mlx-lm, about 42 GB/s, is 46.4 GB/s of GPU reads and 50.0 GB/s of all traffic when measured.

Limits. "The most moved here" is a GPU copy loop, not a proof of the bus's limit. mlx-lm queues its next step
before the last is read and our parity program waits for each token, so part of the gap is that program's
loop; this sitting does not separate it. The two mlx-lm and our token streams are the same for all 256 steps at
4-bit and part after 70 at 8-bit; the bytes a step reads do not depend on the token. One context length.

The gate refused for over an hour (gate.txt): the GPU stood at 15 to 16 percent drawing the moving wallpaper. It
passed at unchanged limits once the display was turned off (nobody at the Mac). No app was quit. The sitting
was taken with the display off, so it has no screen traffic in it. The scripts were not yet committed; env.txt
holds their SHA-256, and they are committed unchanged with these files.

For K-11 arm (b): this M1's cores report dot product yes (FEAT_DotProd 1) and no 8-bit matrix multiply (FEAT_I8MM),
as the system's own sysctl states it: cpu-integer-matrix.txt.
