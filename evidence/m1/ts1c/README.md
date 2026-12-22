# MC-T-S1b: pinned math on the M1

Apple M1, 8 GB, 2026-12-20. Tested: PR 117 at `aa34156da08502aeff2a57764f69395c2b8a8670439d14fae59b5cb294b668cd`.

MLX: PR 117 at aa34156da08502aeff2a57764f69395c2b8a8670439d14fae59b5cb294b668cd ts1b FAIL

| Step | Result | Files |
|---|---|---|
| 1. `run_tests.sh test_pmath test_mlx_pmath test_mlx_step_program` | FAIL: `test_mlx_pmath` fails 4 of 4 tests (15 checks); the other two suites pass | `step1-native.log` |
| 2 to 4 | NOT RUN: the packet stops at the first failure | |

**H-PM-1 is falsified.** The Metal build gives the file's digest for log1p only; exp, log, recip, rsqrt, sigmoid, silu and
softplus differ. H-PM-3's test on the GPU also fails (elementwise 2,208, g 31, beta 11 differ from the twin).

**Cause, checked: Metal here flushes subnormal numbers to zero.** `cause.cpp` (a scratch program, output in `cause.txt`) ran the
digest sweep of 1,047,821 inputs on all eight functions. Every differing input is subnormal or has a subnormal expected output.
The same C++ twin run with the CPU's flush-to-zero mode on (FPCR.FZ) equals the Metal result on every input of every function,
0 differences. This explains the digests; the 16-bit ops of `test_mlx_pmath` were not put through the same check.
