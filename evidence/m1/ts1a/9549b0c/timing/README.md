# Speed ablation at PR 117 head 9549b0c (EXPLORATORY)

**EXPLORATORY, not a ledger row:** swap was 1,459 to 1,499 MB in use, above the 1 GB rule, and no override was used.
Apple M1, 8 GB, 2026-12-20 20:46 to 22:03Z, on the owner's word ("kill anything running, and run the speedtest").
R-035's one-stream cell: a 4,000-byte prompt, 256 new tokens, greedy. Three rounds; within a round the arms rotate, and the
two checkpoints alternate order. Committed client (`scripts/bench/inf1_client.py`), the committed gate `m1_gate.sh` before every
run, and the reader's own figures (`inf1_read.py`). Binary SHA-256 5c6002b3…0da765, from an empty build folder.

| Arm | Flags | 8-bit tok/s | 8-bit first token ms | 4-bit tok/s | 4-bit first token ms |
|---|---|---|---|---|---|
| A | `--overlap on --step-program off` (default) | 50.96 (50.76–51.55) | 1404 (1403–1411) | 76.12 (73.53–76.81) | 1378 (1376–1381) |
| B | `--overlap off --step-program off` | 47.20 (47.10–47.80) | 1401 (1400–1409) | 65.98 (65.26–66.09) | 1390 (1379–1416) |
| C | `--overlap off --step-program compiled` | 45.79 (45.76–45.84) | 1399 (1399–1401) | 64.08 (61.90–64.71) | 1378 (1377–1390) |
| D | `--overlap off --step-program fused` (replies fail gate 1) | 45.95 (45.72–45.97) | 1328 (1325–1329) | 64.44 (60.88–65.30) | 1297 (1287–1304) |
| P | `--overlap off --step-program compiled --math pinned` | 45.15 (44.51–45.34) | 1458 (1451–1469) | 62.63 (59.77–63.71) | 1446 (1432–1449) |

Median of three runs, with the lowest and highest in brackets. Median of paired ratios (by round):

| Ratio | 8-bit decode | 8-bit first token | 4-bit decode | 4-bit first token |
|---|---|---|---|---|
| C/A | 0.899 | 0.997 | 0.842 | 1.002 |
| C/B | 0.970 | 0.999 | 0.970 | 0.991 |
| D/C | 1.002 | 0.948 | 1.006 | 0.938 |
| P/C | 0.987 | 1.041 | 0.977 | 1.040 |

Server lines: no retrace in any run (`programs=2 traces=2` on every C, D and P server); fused stacked 48 groups.

Conditions (`conditions.txt`, `gate.txt`, `stopped.txt`): no thermal limit reported; no cargo, rustc or mutants process at the end
of any run; load after each run 1.4 to 3.2. Stopped on the owner's word: mediaanalysisd (launchd restarted it, about one core
throughout), and at 21:53Z the animated wallpaper (WallpaperAerialsExtension, VTDecoderXPCService), which had held the GPU at
15 percent and the gate shut from 21:01Z. The cargo-mutants runs and Zed were already gone.
