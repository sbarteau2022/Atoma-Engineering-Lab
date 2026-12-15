M1 checks of PR 48 (submit/v1-batch, commit eb89d3f), 2026-12-15, M1 8 GB, mlx 0.32.5.
Provenance: run in this repository for the audit of PR 48. Consumer: that audit. PR 48 could not run the MLX
suites (OM_MLX_ROOT unset). Each output starts with its command, commit and time and ends with the exit status.

  run_tests-with-mlx.txt          native suites, MLX ones included     15 passed, 0 failed
  run_parity.txt, parity/         I8 parity against the source         P1 pass, P2 8 of 8, P3 286 lines identical
  run_paged_sdpa_tests.txt        paged attention on real K/V          all passed
  cargo-test-om-engine-sys.txt    cargo test -p om-engine-sys          26 passed (19 + 7), 0 failed
  om-core-mlx_real_model.txt      real 8-bit and 4-bit checkpoints     9 passed, 0 failed
  intel-8bit.txt, intel-4bit.txt  om-server intel --model              both read, exit 0

run_parity.sh wrote its receipt into the V1 worktree's evidence/intake; it is copied to parity/ here.

DEFECT FOUND BY TIMING, not by any suite: digest-cost/.
Decode of the 8-bit checkpoint, paged-decode, prompt 1,024, 64 new tokens, steps 16 to 63, main (c7d5699)
and V1 alternating, three rounds, through scripts/bench/m1_gate.sh (refused three times, then passed):

  main 19.937 ms a step, V1 222.621 ms a step (medians of three rounds). V1 takes 11.2 times as long, 202.7 ms more.
  The tokens are the same in every round.

Where it goes (v1-profile.txt, a separate untimed run sampled at 1 ms for 4 s, engine worker thread, 2,737 samples):
SHA-256 is 93 percent of the thread. SnapshotStore::host_row checking the recurrent snapshot 1,219;
SnapshotStore::commit_open_digests hashing it again 1,233; the same two for pages 50 and 47. So the snapshot
is hashed twice a step and the pages cost little. The check runs only in deterministic mode, but the Engine
wrapper always sends that mode (crates/om-engine-sys/src/engine.rs:840); the second hash runs in both modes.

The hash is the portable software one (native/rt/rt_sha256.cpp). This CPU has SHA-256 instructions (cpu-sha.txt);
what they would save was not measured.

Method note: V1 branched before the decode mode existed, so sandbox/mlx-executor/parity/src/decode_loop.rs and
main.rs were copied from main into the V1 worktree. No engine source was changed. Each build had its own worktree
and its own CARGO_TARGET_DIR; env.txt holds both binaries' SHA-256. V1 also carries SV-2, and the timing alone does not
separate the two packets; the profile does. Display off, no app quit.

  OM_MLX_ROOT=<mlx> CARGO_TARGET_DIR=<one per worktree> cargo build --offline --release   (in sandbox/mlx-executor/parity)
  evidence/m1/v1-audit/digest-cost/run.sh <main binary> <v1 binary>
