# om-fixed: SITREP

Crate 20 of the sweep. Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-fixed/PREREG.txt`.

**Goal.** The Q32.31 functions every exact result of the regulator, the server and the torus rests on: add, multiply, divide, exp, ln, cosh, sinh, sin, cos, atan2.
**Dependents.** om-regulator (which re-exports part of it), om-server, om-torus.
**Compatibility.** Every output bit for every argument a shipped caller can give: recorded replays, `native/rt/tests/fx_cordic_vectors.txt`, the C++ port `native/rt/rt_fx_trig.h` and the Metal copy in `om-torus` depend on it.
**Trust boundary.** None of its own: it reads numbers. Callers bound what they pass.

**How it was checked.** 26,000 to 45,000 arguments a function (edges, every magnitude, dense over the hyperbolic range) against mpmath at 60 digits; the tables against mpmath.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| FX-1 | medium | `cosh_sinh` does not saturate. Right up to an argument of about 22.6; from 22.87, where the true value passes the range, to any size it returns 3,284,855,277.39, not the range's end 4,294,967,296 (sinh of a negative argument the same with the sign). Between the two it is up to 23 % short | the halving count stops at 31, and what is left of the argument is then outside what the rotation converges on | P1 |
| FX-2 | medium | `exp_neg` of the least word panics in a debug build and in a release build returns the word 1 where the answer is the range's end | `-u.0` overflows | P1 |
| FX-3 | low | `from_f64(NaN)` is the word 0. Every shipped caller checks for a finite value first | the comparisons are all false and the cast gives 0 | P1: say so |
| FX-4 | low | the error of `sin`, `cos` of radians is stated for three turns only. Measured: 1.9e-9 within one turn, 3.7e-8 up to 1,000, 3.8e-5 up to 1e6, 0.16 over the whole range | the angle is divided by a rounded pi | P1: state it |
| FX-5 | low | not said anywhere: `mul` rounds down and `div` toward zero; 0 / 0 is the greatest word; `atan2` gives minus pi for a y just above zero and a negative x (the same angle); `ln` is within 3.6 units of the last place, `atan2` within 5, `atan2_pi` within 1.001, `exp_neg` of a positive argument and sin and cos of pi units within 1 | | P1: say so |
| FX-6 | low | no certificate: only sin and cos have pinned vectors; cosh, sinh, exp, ln, atan2 are held to the platform's own libm within 1e-8 | | P1: a digest of every public function, a `[om-fixed]` entry in `scripts/checks/crate_math.toml` |
| FX-7 | low | the hyperbolic rotation is written three times | carried from the source | P1: once, no bit changes |

**Reach of FX-1 and FX-2.** No shipped caller passes such an argument, as read: the governor's loss takes at most 1, the torus hold at most 11 nats, the others are negative exponents. The fix changes no bit up to 22.5.
An earlier reading (2026-12-23) said the halving limit still saturates correctly. It does not.
**Checked and right.** `mul` and `div` equal the exact quotient and product cut as above on every case; `ATANH` and `ATAN_PI` are the floor of the true values at every index; the three constants are the nearest words; sin and cos of pi units within 1 unit.
**Math.** No float in the arithmetic. Two lines touch one: `from_f64` (a product by 2^31 and a round, both exact in IEEE 754) and the constant pi that goes through it. Today's tests pass on ARM64 and s390x.
**Kept.** `cordic` as the one module; `from_f64`; the pi-unit and radian pairs (the torus uses both). `wrap_pi`, `ATANH` and `HYP_GAIN_60` are public with no user but a re-export in om-regulator: they can become private when that goes.

**Done (2026-12-29).**
 - FX-1, FX-2 fixed; tests `tests/range.rs`. From 23 the hyperbolic functions give the range's end; above 22.5 the count of halvings is the nearest one.
 - FX-3, FX-4, FX-5 are said on the functions, FX-4 with a test of the bound over every width of word.
 - FX-6: `tests/digests.rs` (13 digests over 1,000,000 arguments each) and the `[om-fixed]` entry of `crate_math.toml`. `from_f64` now reads the float's bits as whole numbers, so the crate computes with no float and denies `float_arithmetic`.
 - FX-7: one rotation and one list of steps. Two redundant branches also went (the shortcut of `ln` at a power of two, the two-sided half turn of `atan2_pi`).

**Measured.** Old against new: no differing word on 6.8 million grid and 10 million random hyperbolic arguments of magnitude at most 22.5, 10 million random word pairs for the other functions, 283 million float patterns for `from_f64`. Over 1,000,000 arguments of the whole range no cosh, sinh or exp is further than 1e-8 relative or 2 units from the true value held into the range. Planted faults and the rest: `evidence/crate-audit/om-fixed/RESULTS.txt`.
