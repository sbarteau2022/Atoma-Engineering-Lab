PR-MLX-2, THE RUN. Verdict of the committed judge: PR-MLX-2 FAIL, for both attention reads.
Label: ours MEASURED on the M1 at commit f26ac003fd7ddd393862c51e4650c9aa4472b09f9c3dae03d74e4046618f4184
(main ef8ec49 plus the third dry run and run.sh; the block PR-MLX-2 is in it, unchanged). R32 and B16 EXTERNAL.

Taken once, 2026-12-15, Apple M1 8 GB, macOS 27.2.1 (26B131), mlx 0.32.5, mlx-lm 0.32.2, numpy 2.5.5,
rustc 1.100.1, arch applegpu_g13g. AC power; `pmset -g therm` recorded no thermal or performance
warning before (06:31 UTC) or after (06:54 UTC); no baseline server was running (env-before.txt,
env-after.txt). The block states no thermal rule. Nothing was rerun and no file was edited between steps.

Order kept as the block requires: run.sh ours (eight runner processes, all exit 0) -> our text files and
hashes committed and pushed (2448365) -> run.sh reference (reference on the ids of A, judge, verdict).

WHAT THE JUDGE PRINTED (judge sha256 bf84be6d76a64651f5b82fe5afe93a073e56607b60282c14594e0386e39dc78f)
  read gather-sdpa:  8bit FAIL, 4bit PASS, PR-MLX-2 FAIL (exit 1)
  read paged-decode: 8bit FAIL, 4bit PASS, PR-MLX-2 FAIL (exit 1)

PER GATE (297 compared positions per checkpoint; the two reads give the same figures at every position)
  gate                         8bit                         4bit
  1 mean error                 FAIL, 1 of 297 fail          PASS, 0 of 297
  2 error where it matters     PASS, 0 of 297               PASS, 0 of 297
  3 the token                  PASS, 0 of 297               PASS, 0 of 297
  4 the top ten                PASS, 0 of 297               PASS, 0 of 297
  5 same twice                 PASS (A and B equal)         PASS (A and B equal)
  6 not empty                  PASS, 229 of 297 decided     PASS, 249 of 297 decided
  7 two sequences in one plan  bit-identical to solo        bit-identical to solo (does not decide)

THE ONE FAILING POSITION: 8bit, case new-a, position 16 (a near tie, token 15), both reads:
  mean absolute difference of ours from R32   0.034999616641516136
  bound 2 e_mean                              0.029882607242327958     ratio 1.171
  gate 2 at the same position: 0.0933 against a bound of 0.1678 (holds).
Read from the judgement, not an explanation: this bound is the smallest of the 297 of the 8bit run
(next 0.0321, 0.0325; median near 0.060), and ours' mean at this position is about twice that of its
neighbours in the case (0.018 to 0.022 at positions 8 to 15, 17 and 18). Over all positions ours' mean
is on average 0.457 of its bound (8bit) and 0.450 (4bit); the 4bit worst is 0.943 of its bound.

BY THE KILL RULE: the executor is not linked into om-server. A fix is followed by a full re-run under
these same bytes; no bound, case or gate is changed, and a change is a new preregistration.

ALSO RECORDED: at this commit `cargo test --workspace` fails 1 of 1,543 (om-drive tests/seam.rs,
no_other_manifest_in_the_workspace_enables_the_seam: crates/om-regulator/Cargo.toml names test-seam).
The runner depends on neither crate. The MLX suites pass (suites/): native run_tests exit 0,
ALL PAGED_SDPA TESTS PASSED, om-engine-sys --features mlx exit 0, mlx_real_model 9 passed, fmt and
clippy clean. suites/gate-test.txt stops at the first failing crate; gate-test-nofailfast.txt is the
whole workspace (1,542 passed, 1 failed, 22 ignored).

FILES
  run.sh                       the script, two phases
  command-ours.txt, stderr-ours.txt, command-reference.txt    what was run and printed (home as ~)
  <read>/<q>-ours-A.txt, -ours-B.txt     our text files (A and B byte-identical, all four)
  <read>/<q>-reference2.txt              written by reference.py mlx2 on the ids of A
  <read>/<q>-judgement.txt               written by pr_mlx2.py judge, every position
  SHA256SUMS-ours   the 88 .f32 files of ours as committed before the reference ran
  SHA256SUMS        all 196 .f32 files (ours unchanged, plus 108 of the reference: R32, S, O)
  The .f32 files (2.7 GB and the reference's) stay on the M1 under ~/dev/atoma-fixtures/mlx2-run/.
  Binary sha256 a68976bcdae35a4a2a5ab833dc843bde23ee1eb3d07cfc75e17efa32ffc36f0d (env-before.txt).

DIAGNOSIS (after the verdict, decides nothing, changes no gate): diagnose.py over the raw rows, output
in diagnosis.txt, both reads and both checkpoints. The verdict above stands as printed.
  - At 8bit new-a 16, ours differs from R32 by 0.03500, of which a uniform offset of +0.03455 on every
    logit is nearly all. With that one constant removed ours is 0.01512 from R32; the reference's own
    half-precision arms are 0.01483 and 0.01486. A constant on every logit changes no probability and
    no order. The arms' own offsets there are -0.0016 and -0.0018; elsewhere they reach 0.09 and 0.15.
  - Over the 297 positions ours is as close to R32 as the reference's arms: mean 0.0327 against 0.0319
    (token by token) and 0.0349 (one pass). Offsets: ours mean 0.0133, the arms 0.0125 and 0.0153.
  - The reference's e_mean at that position is the smallest of the 297 (0.0149; median 0.0301).
  - Each reference arm judged by twice the other arm's error alone fails at 1 and 2 of 297 positions
    (8bit) and 3 and 0 (4bit). So a half-precision computation that is correct by construction does not
    always hold a bound of this form. That is a one-arm bound and not the block's two-arm bound.
  - With offsets removed on both sides, ours fails 0 of 297 on either checkpoint. Not the block's gate.
