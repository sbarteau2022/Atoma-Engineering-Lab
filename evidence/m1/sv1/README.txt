V3-1: the SV-1 checks owed on the M1. Taken 2026-12-15 at 1d984c9 (Apple M1 8 GB, macOS 27.2.1, 26B131).
Provenance: written in this repository for batch V3 (ONE_MIND.md 8.4.10). Each file holds its command,
commit, time, full output and exit status.

All three commands exit 0. run_tests.txt: 12 suites pass, test_substrate among them (6 tests), MLX suites
not run because the command as listed leaves OM_MLX_ROOT unset; run_tests-with-mlx.txt is the same script
with it set, 15 of 15 suites pass. cargo-test-om-engine-sys.txt: 26 tests pass, 0 fail.
om-server-intel.txt: arch_id=applegpu_g13g, families apple7, metal3 and metal4, simdgroup_matrix=yes,
bf16=yes, tensor_ops=no. The Metal probe file compiles and the packet's line (an arch id of the
applegpu_g13 family, and the probe results) is met.

One finding, not fixed here: tensor_ops=no is a FALSE NEGATIVE. The probe's shader does not compile
("no matching member function for call to 'run'"), because it passes the temporaries tb.slice(0, 0) and
ta.slice(0, 0) where this macOS's MPPTensorOpsMatMul2d.h takes `thread LeftOperandType &`. With the two
slices named first, the same kernel compiles and becomes a pipeline on this M1 at MSL 4.0 and 4.1
(tensor-ops-probe-diagnosis.txt). That agrees with R-015, which built Metal 4.1 tensor-op pipelines on
this machine. As written the probe would be expected to answer no on any chip with this header. Compiling
is all that is shown: nothing was dispatched or timed. No rule reads the bit today (H-KERNEL-01).
Why no test caught it: the tests accept either answer, so a probe that cannot compile anywhere passes.
