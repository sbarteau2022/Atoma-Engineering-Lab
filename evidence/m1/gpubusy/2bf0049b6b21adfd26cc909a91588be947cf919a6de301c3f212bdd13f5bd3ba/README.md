# GPU-BUSY-M1 on the M1, 2026-12-22, untimed

`claude/project-thread-yebbp2` at `2bf0049b6b21adfd26cc909a91588be947cf919a6de301c3f212bdd13f5bd3ba` (adds the `RT_PROFILE exec seqs exec_ms gap_ms` line under `--step-profile`), built in a detached worktree of that commit, target dir `~/dev/targets/gpubusy` (`build.log`, rc 0). Packet gpu-busy-m1-2026-12-22. 8-bit checkpoint only. No other server running. Load average was 6.3 at the start: Spotlight (`mdworker_shared`) was indexing; untimed, so not waited out. Swap 1.0 GB, AC power.

Sitting (`src/gpubusy.sh`): the ROWS-PROF-M1 server and client (`commands.txt`: `om-server --engine mlx --step-profile`, INF-1 prompts from `651cb11:ONE_MIND.md`, `scripts/bench/inf1_client.py now`): warm-up, then 4000 bytes at 1, 2, 4 streams. Then the same server without `--step-profile`, warm-up and the same three cells, for the token check (`spot.txt`: 1 of 1, 2 of 2, 4 of 4 equal text and usage).

Reading (`src/gpubusy_read.py`, `medians.txt`): every exec line closes a group of the pass lines printed since the previous one. A steady step of width W is a group of exactly one `rows_in_one_pass=W` line (W 2, 4) or exactly one run_seq line with L=1 (W 1). Prefill and mixed groups are counted, not in the medians. Warm-up left out.

| width | steps | gap_ms median (p10–p90) | exec_ms | gap/(gap+exec) | build | encode | wait | writeback |
|---|---|---|---|---|---|---|---|---|
| 1 | 260 | 2.043 (1.991–2.189) | 17.298 | 0.106 | 0.010 | 15.778 | 0.011 | 1.060 |
| 2 | 253 | 2.990 (2.922–3.079) | 25.221 | 0.106 | 0.689 | 13.354 | 9.588 | 1.336 |
| 4 | 251 | 5.911 (5.848–6.163) | 38.256 | 0.134 | 0.912 | 23.148 | 11.061 | 2.784 |

Width 1 decode steps are mostly enqueued ahead (`overlap=1`, as in ROWS-PROF-M1), so at width 1 the GPU may still be working during the gap; widths 2 and 4 are not.

True GPU busy time (`gpubusy_probe.txt`, `powermetrics.err`): `xctrace` is not installed (`xcrun --find xctrace`, rc 72; no full Xcode). `sudo -n powermetrics --samplers gpu_power -i 500` during the 4-stream cell: "a password is required", rc 1, no samples (`powermetrics.txt` empty). Both NOT RUN. Beside them, unprivileged and coarse: ioreg `IOAccelerator` "Device Utilization %" sampled about every 0.55 s (`gpu_util.tsv`), median per cell: 100 at width 1 (12 samples), 85 at width 2 (19), 86 at width 4 (32). This counter is the driver's, not a trace, and the whole machine's GPU, not ours alone.
