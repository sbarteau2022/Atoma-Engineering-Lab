# Reader A: audit of ONE_MIND.md section 3.7.13 (TPPE on H3 x T2, the 2:1 clock)

Scope: ONE_MIND.md lines 2993-3044, `scripts/verify/tppe_formal_check.py` (32 checks), `scripts/verify/tppe_lorentz_address.py`. Sources read: atlas.tex, PLE-Harness `torus.rs`, `tppe.rs`, `whitehead.rs`, the TPE spec, `MATH-INVARIANTS.md`.

My scripts (all in this folder): `a_rederive.py` -> `a_rederive.out`, `a_p3_returns.py` -> `a_p3_returns.out`. Repo runs: `formal_check_run.txt`, `lorentz_run.txt`.

**Reproduction.** `python3 -I scripts/verify/tppe_formal_check.py`: 32 PASS, exit 0, byte-identical to `evidence/d2-attention/linux-x86_64/tppe_formal_check.txt` (diff empty). `tppe_lorentz_address.py`: byte-identical to its committed output (diff rc 0, 18.8 s).

---

## Findings

### A-1 HIGH. P-7 / R5: the "restoring force" does not remove the error; the check measures two different things in its two arms
- Place: 3.7.13 P-7 "What 2:1 buys: a restoring force. A 0.3 rad error on the fast phase of a locked 2:1 pair is gone after 400 steps (0.0e+00)"; T-R "the clock and its error correction"; checker R5 (`err_after`).
- What is wrong: for the locked arm R5 reports the difference in psi = f - 2s between the kicked and the reference copy; for the golden arm it reports the difference in the fast phase itself. Only psi relaxes. The recurrence has the exact invariant `Ks*f + Kf*s` (its increment does not depend on psi), so a kick on f is shared out and kept: after relaxation the fast phase is still wrong by `2*Ks*0.3/(2*Ks+Kf)` = 0.15 rad and the slow by 0.075 rad. The lock puts the ratio back, not the position. Half the stated error stays, as a permanent shift along the clock.
- Evidence: `a_rederive.py`, "R5" block: after 400 steps "psi error 0.0e+00; fast-phase error 0.150000; slow-phase error 0.075000", and the prediction from the invariant gives the same 0.150000 / 0.075000.
- Fix: in P-7 and T-R, say that the lock corrects the deviation psi and does not correct the clock reading: a kick of e on the fast phase leaves a lasting clock offset of e/2 (fast) and e/4 (slow) at the coded constants. Make R5 report the same quantity in both arms (psi and the per-phase error), or compare psi with psi. "Error correction" should read "ratio correction".

### A-2 MED. P-6: the three "FORCED" steps rest on premises the cited invariants do not state
- Place: P-6, the steps "Homogeneity forces a constant turn (FORCED)", "Isotropy forces the turn to be irrational (FORCED)", "Evenness picks the golden turn ... (FORCED given 'even at every count')".
- What is wrong:
  1. `MATH-INVARIANTS.md` defines its invariants as something else. Invariant 1 HOMOGENEITY is "same law, every substrate" (the implementations agree with each other). Invariant 2 ISOTROPIC SUPPRESSION is "pruning and suppression act on scalars, never on identity, source, or direction" (fair selection). It also says outright that the golden detuning is a directional choice that the encoder is allowed to make. Invariant 3 is "every no-answer path mandates iteration". None of them is a statement about a heading on a sphere. The section does say "my reading of invariant 2" for the last step only. The first two are labelled FORCED with no such caveat.
  2. Even read geometrically, a constant turn needs three premises: the rule is autonomous in time, it is memoryless (the next direction depends on the current one alone), and it is equivariant under rotation (F(θ + c) = F(θ) + c gives F(θ) = θ + a). Homogeneity alone does not give it.
  3. "Irrational" is a limit statement. In f64 every turn is a dyadic rational, so "no direction is ever used twice" fails for the coded rule too, though only after a very long run. A rational p/q with q larger than the horizon is equally "never repeating" within any finite run.
  4. Which turn counts as most even depends on how evenness is measured. Under the measure the section picked (largest over smallest gap) golden is best: I confirm φ² = 2.6180 at every n up to 3,000, and 1,500 random turns did no better than 3.5247. Under star discrepancy, another standard "even at every count" measure, golden is not the best: max over N in [100, 6000] of N·D*_N/ln N is 0.5177 for golden, 0.4866 for √2-1 and 0.4526 for √3-1.
- Evidence: `MATH-INVARIANTS.md` lines quoted above; `a_rederive.out` blocks "P-6 / G2-G3" and "star discrepancy".
- Fix: relabel the three steps POSTULATE or CHOICE. State the premises: time-autonomy, no memory, rotation equivariance, and the gap-ratio measure. Say the invariants file does not state them.

### A-3 MED. P-3: "lock lost = dispersal" is not the only outcome, and the check drops the quantity that would test it
- Place: P-3, "Lock lost (push beyond K_eff): ψ runs through the whole circle and the pair never settles (dispersal)"; checker P3.
- What is wrong: psi follows the sine circle map `ψ ← ψ + δ − K sin ψ`. For K < 1 this map has Arnold tongues of positive width at every rational rotation number, so a push past K often locks onto another rational ratio. The result is a closed periodic orbit: perseveration, not dispersal. In the checker, P3 computes the nearest returns `rl` and `ru` and never uses them. The check tests only that psi visits all 8 sectors, and a closed p/q orbit with q ≥ 8 does that too.
- Evidence: `a_rederive.out`, P-3 block: at K = 0.6, 131 of 2,000 pushes in (K, π] give a periodic psi orbit of period ≤ 40, for example period 2 at δ = 3.05, period 3 at 2.12 and period 5 at 1.37. `a_p3_returns.out`: the unlocked arm (1.5 K) returns to within 1.49e-02, so it does return close.
- Fix: P-3 should name three outcomes: 2:1 lock, another rational lock (closed), and quasi-periodic drift. Either use `ru` in the check with a stated threshold or delete it.

### A-4 MED. C-4: nonnegativity does not pick out the 2:1 line
- Place: C-4, "the weight is never negative exactly on the 2:1 line (least value 0) and reaches −1 off it".
- What is wrong: on the 2:1 line the least value is 0, and the free minimum is −1; both are confirmed. But "exactly on" reads as "if and only if", and that is false. On the line Δfast = 0 the least weight is also 0. Some other lines reach only −0.52 (Δfast = 4Δslow). And 79.1% of the whole (Δslow, Δfast) torus has weight ≥ 0. So positivity is not what selects the ratio 2.
- Evidence: `a_rederive.out` C-4/K1 block: least weight on Δfast = mΔslow is +0.0000, -1, +0.0000, -1, -0.5225, -1 for m = 0 to 5; the fraction ≥ 0 is 0.791.
- Fix: write "on the 2:1 line the weight is never negative; on other lines it can reach −1". Drop "exactly". P-1 ("the lock is what makes striking the first note sufficient") is then correct as stated.

### A-5 MED. P-7 / R2, R3: "what golden buys: places" is not specific to golden
- Place: P-7 "What golden buys: places ... use all 256 of 256 states (R2)"; R3.
- What is wrong: any irrational ratio fills the grid. 256 of 256 is also reached at √2 and at e−1. Rational ratios fill less: 192 at 8/5, 64 at 3/2, 32 at 2. R2 therefore shows "irrational, or a large denominator", not golden. R3 builds both 2:1 locks into the states it counts, with no coupling simulated, so "each keeps its lock" is assumed and not checked.
- Evidence: `a_rederive.out` R2 block.
- Fix: say "an irrational ratio buys places". If golden is claimed to be better than other irrationals here, give a criterion that could show it.

### A-6 LOW. S-2: a rate stated as a distance
- Place: S-2, "one radian of angle is a distance sinh u: 0.01 at u = 0.01, 74 at u = 5".
- What is wrong: sinh u is the rate (distance per radian for small angles), which is what H1c measures. The geodesic distance between two directions one radian apart at u = 5 is 8.53, not 74; at u = 1 it is 1.074, not 1.175.
- Evidence: `a_rederive.out` S-2 block.
- Fix: write "an angle dΔ is a distance sinh u · dΔ for small dΔ". The conclusion (the resolution depends on the radius and is zero at the origin) stands.

### A-7 LOW. C-1: the lock condition is modulo 2π, and for an unwrapped phase that matters
- Place: C-1, "A resting offset exists exactly when |δ| ≤ K".
- What is wrong: a fixed point of the wrapped map exists whenever δ is within K of a multiple of 2π. At δ = 2π + 0.3 the wrapped psi holds still (moves 8e-12 over 1,000 steps), but the unwrapped psi gains 2π every step, so the unwrapped ratio is not 2. `tppe.rs` keeps unwrapped phases and counts revolutions, so the condition should name the branch. The source spec already says "on the principal branch".
- Evidence: `a_rederive.out` C-1 block. The block also confirms the stated attraction condition: at K = 2.5 and 4.0 with δ = 0.1 the fixed point exists and does not attract (a 2-cycle, then chaos).
- Fix: "for |δ| < π, a resting offset exists exactly when |δ| ≤ K".

### A-8 LOW. C-2: the clock/deviation split is local, not a product
- Place: C-2, "the torus splits at right angles into the clock ... and the deviation".
- What is wrong: the lattice vectors along (2, 1) and (1, −2) span a sublattice of index 5. Going once around psi along (1, −2) does not return to the same clock point: it lands 0.6 of a clock turn (that is, −1.4 turns) away along the locked curve. So `along² + across²` holds in the universal cover (T2 is a rotation identity), but the torus is not the orthogonal product of a clock circle and a psi circle.
- Evidence: `a_rederive.out` C-2 block.
- Fix: say "locally (in the cover)". Name (s, ψ) as global coordinates and say they are not orthogonal.

### A-9 LOW. C-2 / A4: the (t, 2t) curve is embedded; the figure-eight is a projection
- Place: C-2, "The locked curve is the paper's ℓ(t) = (t, 2t) ... The figure-eight is that curve's shadow"; atlas.tex def. lemniscate says the curve has a self-intersection and lobes.
- What is wrong: (t, 2t) mod 2π has no repeated point on T2 (0 repeats in 100,000 samples). The paper's "self-intersection" and "two lobes" exist only in a planar projection such as (sin t, sin 2t). Orientation: the paper's (t, 2t) puts the slow phase first, while C-1 orders (fast, slow).
- Evidence: `a_rederive.out` lemniscate block.

### A-10 LOW. S-3: a point of T2 carries no turn count either
- Place: S-3, "each phase carries an integer count of turns"; contrasted with S-2, "no count of turns can be read from a point" of the sheet.
- What is wrong: a winding number belongs to a path, or to an unwrapped lift with its history, not to a point of T2. The real contrast is that loops in T2 have nontrivial classes, while loops in H3, and in H3 minus the origin since π1(S²) = 0, do not. The checker works in H2 (`sheet()` has 3 components), where the punctured plane does carry winding.
- Fix: rephrase in terms of paths. I checked S-1 in H3 as well: ball and Lorentz distances agree to 3.0e-14 (`a_rederive.out`), so the H2 shortcut does not change that result.

### A-11 LOW. The checker: which checks could not have failed
- Identities that hold by algebra and could fail only through a coding bug. They are acceptable as algebra confirmations, as the header says, but they are not evidence for anything beyond the formula:
  - H1a, H1b, T1, A1: textbook formulas.
  - T2: a rotation identity, plus the literal `2*1 + 1*(-2) == 0`.
  - K1a: a trigonometric identity.
  - P1: K1a evaluated with b = 2a.
  - A4: the winding of a linear function with step < π.
  - G1: 3/8 repeats after 8 steps.
  - C1c: δ = 0 started at 0 gives psi ≡ 0 exactly.
  - P2: C1a rerun with K rescaled, so under P-K it is the same statement.
  - The "locked" half of P3: the same as C1c.
- Checks that could fail and are informative: C1a, C1b, C1d, C2a to C2c (C2c compares against a number the Rust source printed), K1b, Q1, A2, A3, G2, G3, G4, G5, R1, R2, R4.
- R5 is informative but measures the wrong quantity (A-1). R3 assumes the locks it claims (A-5). P3's dispersal half drops its own measurement (A-3).
- G2/G3 claim "every count to 3,000" but loop `range(2, upto+1, 7)`, so they sample every 7th count. Re-run at every n, the numbers hold: 2.6180, 3.4142, 9.5227 and 293.6346 (`a_rederive.out`).
- "Checks: ... (32 pass)" sits beside claims that rest on L2, L6, W3, W4 and W6, which are not among the 32. They live in `toroidal_math_check.py` under other sections. A reader can take the 32 to cover more than they do.

### A-12 LOW. C-3 premise
min(mq, q²) is right, but under an exact lock the same 2q places come from reading the slow hand at 2q levels. The "extra bit" exists because each hand is assumed to have the same fixed q. State that premise.

---

## Checked and sound
- S-1: the Poincaré ball and the Lorentz sheet give the same distance under ball radius tanh(u/2): 7.8e-14 in H2 (checker) and 3.0e-14 in H3 (mine). H3 x T2 has 5 dimensions.
- S-2 formula `cosh d = 1 + sinh²u (1 − cos Δ)`; zero resolution at u = 0.
- S-3 chord identity: chord² = 2[(1 − cos Δf) + (1 − cos Δs)], twice `torus_distance_sq` (`whitehead.rs:730`, confirmed).
- C-1 algebra: K = Kf + 2Ks = 0.6; fixed point at sin ψ* = δ/K; attraction when 0 < K cos ψ* < 2; locked step ratio 2. Source signs confirmed in `tppe.rs:100-106`.
- D-1 confirmed in the source. `torus.rs:111-115` couples with sin(θs − θf), a 1:1 lock. The spec line 35 claim of "diff_sf = −ψ up to wrap convention" is false. The replica's 0.066667, 0.035441 and −273.0194 match.
- D-2: `joint_well_cost = d_H + 0.25·torus_distance_sq` (`whitehead.rs:743`) breaks the triangle inequality (direct 0.1149 against 0.0612 through a midpoint). The paper's composite metric does not (it is a weighted ℓ2 of metrics). The paper's weights are φ^-1 and φ^-2 (atlas.tex eq. dt).
- K1: the identity holds and the unlocked minimum is −1. Q1: min(mq, q²).
- P-2: under the postulate P-K, the threshold a* = |δ|/K follows from C-1. It is correctly labelled a POSTULATE.
- G2/G3 numbers hold at every n. G4: 0.937, 1.894, 5.860, 9.859, with the limit 2u + 2 ln sin(a/2) = 2u − 0.1408. G5 values hold.
- R1: 32 and 128 against 65,536. R3: 1,024, with nearest returns 0.0583 and 0.00013. R4: critical K = (2 − φ)·0.05 = 0.01910, the ratio becomes 2.0000 at the coded strength and 1.665 at half the critical strength.
- Both scripts reproduce their committed outputs byte for byte.
