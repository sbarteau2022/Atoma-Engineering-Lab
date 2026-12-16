# PR-INF-1-M1: the run folder of the sitting

Provenance: ours, MEASURED on the M1 (MacBookAir10,1, 8 GB), 2026-12-16, 14:53 to 16:22 UTC; record checks and reader
until 17:01 UTC. Run by the M1 device session, which also wrote the scripts. Consumer: the certifier's audit, then
packet S-6's ledger row. This file states no speed and no verdict; the audit and the figures are in `evidence/review/inf1-m1-sitting-R15.txt` and ledger R-035.

**What ran.** `scripts/bench/inf1_m1.sh` in sitting mode at `0344473`, the certified scripts, nothing changed. Exit 0.
30 of 30 server processes; 420 of 420 measured requests and 30 of 30 warm-ups answered; 0 refusals, 0 errors.

| Arm | Processes | What each ran | First prompt step of the process |
|---|---|---|---|
| ours | 10 | `om-server` built from `0344473`, sha256 `0a9e46ca...` | the engine's own 64-token call at start (hole H-KERNEL-PIN-01), then 64 tokens of the warm-up prompt |
| mlx-lm | 10 | mlx-lm 0.32.2 on mlx 0.32.5 | 997 tokens, read from each of the 10 logs |
| oMLX | 10 | oMLX 0.8.5 | **not recorded**: the kept log is the last 20,000 characters and starts later. The warm-up prompt is 998 tokens and oMLX's limit is 2,048 a step, less when its memory guard throttles |

Ours at 64 is read from the code (`crates/om-core/src/mlx.rs`, `om-sched`'s `take`), not from a log line.

**The machine.**
- Not restarted: up 3 days 15 h. Swap in use 1,765 MB before round 0 (`before.txt`) and 3,974 MB after the last run.
- On power throughout. Speed-limit code 0 after all 30 runs (`therm.txt`).
- The gate passed 30 times and refused 46 times, each time tried again (`gate.txt`).
- Antigravity, Gemini and Terminal were closed first. **Gemini's background helper stayed open** for all 30 runs
  (`GeminiAppLauncher`, about 5 MB, 3 s of processor time in 22 h), so `before.txt` is wrong to say only Claude was left.
- The Claude app was open. While the runs went on, this session answered a few messages and four times read the
  status files and counted replies, at about 14:58, 15:21, 15:46 and 16:04 UTC. No time was read before the last run ended.

**Our run records.** `om-server verify-run` replayed all 10 and all verify (`verify-run.txt`). The records are 120 MB
and stay on the M1 in `~/dev/atoma-fixtures/inf1-m1-sitting/runs/`; `SHA256SUMS-runs` names their 60 files.

**The key check, run again by hand on this folder:** see `key-check.txt`.

**Files.** `summary.txt` is the certified reader's output, unedited. Take it again with
`python3 -I scripts/bench/inf1_read.py evidence/m1/inf1/sitting`. `raw.jsonl` has every measured request. In
`before.txt` and `stdout.txt` the home folder is written `~`; every other file is as the script wrote it.
