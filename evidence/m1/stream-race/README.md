# Engines made while another one steps

Provenance: ours, measured on 2026-12-17 on the M1 of `evidence/m1/dag/env.txt` (MLX 0.32.5), on `submit/mlx-stream-race`
with `submit/om-dag-2b` (d57a79d) merged in. Consumer: the review of the fix for finding F1 of
`evidence/review/om-dag-2b-R15.txt`, and the test owed there for B3.

Cause: every MLX executor made a GPU stream of its own, and MLX keeps those streams' encoders in one unlocked map of the
process. A stream made while another executor ran a step could make that step fail, and the reply ended early. Fix: 16
streams are made before the first executor has one; executors take one and give it back.

- `planted-faults.txt`: `crates/om-server/tests/engines.rs` as it is (2 of 2 runs pass, 120 engines made beside a working
  one in each) and with each fault planted by `planted-faults.sh`:

| Fault | Test that checks the source | Test on the real model |
|---|---|---|
| a dropped engine keeps its stream | passes (not its subject) | fails, 1 of 1: no stream left |
| a stream made with every engine (the old way) | fails, 4 of 4 | fails in 0 of 4 |
| the same, and the driver drops the engine's words (B3) | fails | fails, 1 of 1: the words are missing |

- `planted-until-it-fires.txt`: the old way repeated until the race fired (run 1). The failure carries MLX's text:
  `There is no Stream(gpu, 17) in current thread`.

The test on the real model meets the race only some of the time. With the old way, an earlier form of it (60 engines)
failed in 2 of 6 runs; this form failed in 2 of 6 (the 4 runs and the B3 run above, and the repeated one). That is why a
second test reads the engine's sources and fails whenever a stream is made anywhere else. MLX's source was not read: that
the map is unlocked is inferred from what it does.
