# The retrace fix, arm C at 9549b0c

Apple M1, 8 GB, 2026-12-20, empty build folder, server from a git archive with the optional TLS dependencies and the crates
om-server does not use taken out (`source.diff`). PR 117 at `9549b0cf4f28f8879211f12407c4f41b70583c4b5f343ce5f4b449df80e0ca43`.

PASS: 8-bit, `--overlap off --step-program compiled`, R-033's cases: programs=7 steps=2748 traces=7, 0 `RT_STEP_PROGRAM retrace`
lines, 313 of 313 replies equal R-033, and the record verifies with `--step-program compiled` (`C-8bit-*`).

The 4-bit checkpoint was not run at this head.
