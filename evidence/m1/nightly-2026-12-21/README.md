# Nightly M1 pass, 2026-12-21 (untimed; no timing evidence here)

- main `99e1ef02fc4723dc03c9c8398cbf0b7f3ce570fd6c7a239eb66bd0f0a85288d3` (origin/main when fetched).
- PR 117 `a3676bb0b107fc25f63c3da7b87f1440766aa3a35faa9b5c43237c776200b0d4`, built from an empty target dir.
- MacBookAir10,1, M1, 8 GB, macOS 27.2.1, MLX 0.32.5. Cargo runs are `--release --offline --features mlx`.
- Swap used: 5621 MB at session start, 7335 MB after step A, 7400 MB after step B. Battery power throughout, 71% to 29%.
- The WD drive was not mounted, so there is no copy of these logs on it.
- `summary.txt` has one exit code per item. Scripts are in `src/`: `gate.sh` ran A; `gateB.sh` ran B.

## A. main

| Item | Result | Log |
|---|---|---|
| build om-server with mlx | PASS | main/build.log |
| run_tests.sh, 18 suites | PASS | main/run_tests.log |
| om-engine-sys | PASS | main/cargo-om-engine-sys.log |
| om-server | PASS | main/cargo-om-server.log |
| om-drive | PASS | main/cargo-om-drive.log |
| om-server --test rows, both checkpoints | PASS | main/rows.log |
| R-033 replays, 2 runs x 2 widths | PASS, 0 of 413 lines differ in each | main/compare-r033.txt |

No fix was needed on main.

## B. PR 117

| Item | Result | First failure | Log |
|---|---|---|---|
| S1e-8 | PASS | | pr117/S1e-8-native.log, pr117/S1e-8-rows.log |
| S1e-1 | FAIL | device_equals_the_twin_bit_for_bit | pr117/S1e-1.log |
| S1e-5 | FAIL | exp2_is_within_its_bound_of_the_long_double_value | pr117/S1e-5.log |
| S1e-6 | PASS, gpu | | pr117/S1e-6.log |
| S1e-9 | PASS, gpu | | pr117/S1e-9.log |
| S1e-10 | FAIL | the_head_step_delta_state_and_readout_are_within_their_bounds | pr117/S1e-10.log |
| S1e-2 pinned | served and verified, both widths | | pr117/S1e-2/ |
| S1e-2 exact | FAIL, both widths | first request, HTTP 503 engine_fault | pr117/S1e-2/ |
| S1e-7 | FAIL | E_HALF_VARIANT | pr117/S1e-7.log |

- S1e-1: the exact Metal kernel does not compile. `rt_exact_qmv.h:79` names a variable `half`, which is a type in
  Metal. The compiler message is verbatim in the log. `test_exact_qmv` passes with digest `0b0cef958b9c7fe7`.
  `test_mlx_step_program` stops with status 7 after its second test and prints no name for the third, which in source
  order is `exact_math_makes_lazy_compiled_and_fused_bit_equal`; the two tests after it did not run.
- S1e-2 exact: no reply was served, so there is no exact-against-pinned count. The `verify-run` exit 0 of the exact
  runs covers one plan with no tokens and is not evidence for H-EX-2. The `*-exact-vs-pinned.txt` files hold only the
  comparison script's missing-file error. Pinned replies differ from R-033 (library math) in 101 of 313 (8-bit) and
  75 of 313 (4-bit); that comparison is across math modes.
- S1e-5: only `test_fx` fails, on the CPU. Worst relative error is 2.220e-16 against a bound of 2^-53. `long double`
  on this Mac has a 53-bit mantissa (LDBL_MANT_DIG measured as 53), so the reference cannot resolve that bound. All
  digests equal `fx_digests.txt`, and `test_mlx_fx_qmv` passes on the GPU.
- S1e-10: only `test_fx_gdn` fails, also on the CPU against long double (test_fx_gdn.cpp:651). The same cause is
  likely but was not checked. Digest `6014a4c9f40b6bd5` matches; `test_mlx_fx_gdn` passes on "gpu (Metal chain)".
- S1e-7: the probe looks for `x_thread[ROWS][values_per_thread]`; the PR's row kernel now declares
  `x_thread[values_per_thread]`. A second try with `--arms served,tg64`, not in the packet, stops at the same check
  (pr117/S1e-7-served-tg64-EXPLORATORY.log). APPLEGPU_DIR was left unset: applegpu was not on this Mac and I did not
  download and run it.

## C. Timed items: NOT RUN

Swap was above 1 GB and the Mac was on battery. ROWS-CALL-M1 step 3, S1e-3 and S1e-4 were not started.
