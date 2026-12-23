# MC-T-S1b again, and the retrace line, at fd0e237

Apple M1, 8 GB, 2026-12-20, from an empty build folder. The tests of step 1 ran on the commit itself; the server was built from a
git archive with the optional TLS dependencies and the crates om-server does not use taken out (`source.diff`).

MLX: PR 117 at fd0e237b12566e1a24a68bfc2ceb60b9b5cc123eaf59c7759ef3ff5c36f12c32 ts1b PASS for steps 1 and 2 (step 3 is the cloud's, step 4 is timing, not in this file)

| Step | Result | Files |
|---|---|---|
| 1. `test_pmath`, `test_mlx_pmath`, `test_mlx_step_program` | PASS, 3 of 3 suites; all eight Metal digests are the file's; silu, swiglu and sig_mul 0 of 65,536 off the exact graph | `step1-native.log` |
| 2. Serve R-033's cases with `--math pinned`, then `verify-run` in the same mode | PASS on both checkpoints | `step2/` |
| 3. The same record verified on the CPU library | OWED BY THE CLOUD | `runs/*.tar.gz`, `runs/*.manifest-digest`, `runs/SHA256SUMS` |

**Arm used.** Section 3.4.5.3 at this head still names `--step-program fused`. Fused failed gate 1 and stays off, so step 2 used
`--overlap off --step-program compiled --math pinned`.

**Replies against the library math (recorded, not a gate).** 101 of 313 replies differ at 8-bit and 75 of 313 at 4-bit; the
pinned run gives the same reply alone or batched (`step2/P-*-diverge.txt`). No quality claim either way.

**Retrace** (`../../ts1a/fd0e237/C-8bit-server.log`): arm C, 8-bit, 313 of 313 replies equal R-033, record verifies,
programs=7 steps=2748 traces=8, one line:

    RT_STEP_PROGRAM retrace key=s1c1p1k0b0k0b0k0b0k0b0k0b0k0b0 first=[t3(1)r t7(1)r t10(8,5050368)r t7(1)r t12(128,393216)r t3(1)r t3(2)r ] now=[t3(1)r t7(1)r t10(8,5050368)r t7(1)r t12(128,393216)r t3(1)r t3(2)r ]

The two input lists are the same text, so no printed type, shape or flag changed: in this run the retrace is not pool growth.
