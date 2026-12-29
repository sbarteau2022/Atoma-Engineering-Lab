# om-pmath: SITREP

Crate 21 of the sweep. Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-pmath/PREREG.txt`.

**Goal.** As built (packet T-S1c): float32 exp, log, log1p, recip, div, rsqrt, sigmoid, silu, softplus from correctly rounded operations only, the Rust twin of `native/rt/rt_pmath.h`.
**Dependents.** None. No Cargo.toml names it but the workspace list.
**Owner, 2026-12-27.** The om-fixed crate has superseded pmath.

**Who uses what.**
 - The Rust crate: its own tests. They assert the digests in `native/rt/pmath_digests.txt` and the largest error of each function against f64.
 - The digests file: also read by `native/rt/tests/test_pmath.cpp` and `test_mlx_pmath.cpp`, which assert it without the crate.
 - The C++ header `rt_pmath.h` and `rt_pmath_mlx.h`: a different thing, and needed. `--math pinned` serves them; `--math exact` is built from them (`rt_exact_qmv.h`); `--math fixed`, the successor, takes its launch helpers from `rt_pmath_mlx.h`.
 - Named only: `crate_domains.toml`, the root `Cargo.toml` and lock, the README table, ONE_MIND §3.3, §3.4.5.3, §8.8.
 - Recorded runs that name it: none. Runs that name `--math pinned` (evidence/m1/ts1c, ts1e, nightly-2026-12-21) are of the native mode.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| PM-1 | medium | superseded and unwired: no crate and no served path uses it | the served pinned math is the C++ twin | remove, on the owner's answer |
| PM-2 | low | `div` is in no digest, so the two `div`s are held together by nothing | the digest list has the functions of one argument only | goes with PM-1; else add a line |
| PM-3 | low | the crate's head says ONE_MIND §3.4.5.3 records an exhaustive run of the error. The errors there are over the sweep; the exhaustive runs compare flush-to-zero with IEEE | | goes with PM-1; else mend the sentence |

**Recommendation: remove the Rust crate, keep the C++ headers and the digests file.** What goes: `crates/om-pmath`, its lines in the workspace list, lock, `crate_domains.toml`, README and ONE_MIND.
**What is lost.** (1) A second implementation in another language: after it, the digests are the C++ header's own answers, so they still catch a change of bits or a compiler's contraction but no longer a fault both were meant to show by differing. (2) The bounds on the error in units of the last place, unless they are first carried into `test_pmath.cpp` (about 40 lines; proposed with the removal). (3) The one check of this math that needs no C++ build. No served mode and no recorded result is lost.
**Keep instead** only if a Rust caller is planned that must give the engine's bits (ONE_MIND §8.8 names the regulator's and sampler's float functions). The fixed-point functions of om-fixed are the route the owner named for those.
**Math.** All float, pinned by bits. Today's tests pass on ARM64 and s390x.
