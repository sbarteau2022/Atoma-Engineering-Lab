# Reader C: ONE_MIND.md §3.7.13 (TPPE on H3 x T2), questions Q1 to Q3

Scope: ONE_MIND.md 2993-3044, `tppe_channel_spacing.py` and output, `tppe_formal_check.py` G1-G5, MATH-INVARIANTS.md, atlas.tex. Repo untouched.

Scripts (this folder, `python3 -I`, each with a `.txt` output): `q1_spacing.py` (lock ratios, exact P-8 replication, ratio sweep), `q2_sphere.py` (second-angle schemes at every N, isometry check, G2 at every count), `q2b_noble.py` (noble turns), `q3_relpos.py` (hyperboloid distances at fixed offset).

## What "the premises" say, before any derivation

MATH-INVARIANTS.md, as written, defines the three invariants differently from how §3.7.13 P-6 uses them:
- Homogeneity is "same law, every substrate" (line 11): one recurrence across implementations. It does not say "the same map at every step".
- Isotropic suppression applies to the suppressor, not to the encoder. Lines 47-52 call the vault's golden detuning a directional choice that "live[s] in the encoder ... bias the representation all you like (measured), keep the selection blind".
- Invariant 3 is "no-answer ⇒ plan/research/execute" (line 54). It is about control flow, not about orbits that never close.

P-6 works from the owner's 2026-12-24 paraphrase and reads the invariants as:
- **H'**: the step is the same map every time;
- **I'**: no preferred set of directions in the encoding;
- **F'**: the walk never closes, and step n comes from step n−1.

As written, the invariants say almost nothing about Q1 to Q3; every verdict below is conditional on H', I', F'.

## Q1. Is it right to lock 2:1 inside a channel, with golden only for the direction and not for the spacing between channels?

**Inside a channel: the ratio must be rational. SETTLED, by dissipation together with the torus.**

A coupling term must be a function on T², so only integer modes sin(pθf − qθs) occur. Check (`q1_spacing.txt` A): under θs → θs + 2π, sin(θf − cθs) changes by ≤ 1e-14 for c = 1, 2, 3 and by up to 1.864 for c = φ; a golden lock cannot be written down.

Dissipation (a restoring force, R5) therefore forces a rational lock.

**Which rational ratio: NARROWED, not settled.** The 2:1, 3:1 and 5:1 locks all remove a 0.3 rad error in 400 steps (0, 7e-15, 0). Dissipation does not pick m = 2; any one of these would:
- "minimum needed" (I'), since m = 2 is the smallest m that adds a harmonic;
- C-4's degree-2 kernel;
- the owner's statement.

**Between channels: golden is not privileged, and the premises predict that. OPEN under the invariants; a task criterion settles it.**

The argument that picks golden (P-6, evenness at every count) is about the orbit of one rotation on one circle. Channel spacing is a scale ratio r in w_k = w0·r^−k. Both P-8 arms belong to this one family: the ladder is r = 10000^(1/K) (100, 10 and 3.162 at K = 2, 4, 8) and golden is r = φ.

My replication with P-8's own random draws reproduces all 12 cells to the printed digits. Sweeping r over 60 values from 1.1 to 120:
- The best r per cell ranges from 1.10 to 17.79.
- φ is within the near-best band in 2 of 12 cells. Between 5 and 60 of the 60 grid values beat φ, depending on the cell.
- The winner follows span. In the 2 cells where golden's slowest period is at least L = 2048, golden is lower in both. In the 10 cells where it wraps inside L, golden is lower in 3.

Spacing is ruled by L, σ, w0 and K, which no invariant mentions; P-8's MIXED result is what the premises predict.

The ladder at K = 2 and K = 4 has integer ratios, so its slow phases lie on a closed curve of T^K, with periods 12,566 and 125,664 positions at w0 = 0.05. It still wins 7 cells. "Never closes" does not matter once the period is longer than L.

**Direction turn: golden, NARROWED to the noble turns.** This holds under H', I' and F' plus "even at every count". Other noble turns tie golden at every count to 5,000 (finding C2).

## Q2. What sets the second angle on H3's sphere of directions?

All of these are measured at every N from 20 to 1000 (`q2_sphere.txt`). Least separation is divided by the hexagonal packing reference sqrt(8π/(√3N)): higher is better, 1 is hexagonal. Covering radius is divided by sqrt(8π/(3√3N)): lower is better. These references are asymptotic, not best-known tables for each N; I could not get those offline.

| Scheme | Forward-only | Fixed isometry? (max angle change) | Separation, worst / at N = 1000 | Covering, worst / at N = 1000 |
|---|---|---|---|---|
| SF(N), re-laid for each N | no (needs N) | n/a | 0.812 / 0.812 | 1.240 / 1.210 |
| SF(1000) used as a prefix | yes | n/a | 0.115 / 0.812 | 16.09 / 1.210 |
| golden turn + (√2−1) height | yes | no (2.53) | 0.254 / 0.439 | 1.846 / 1.627 |
| R2 (1/ρ, 1/ρ²), ρ the plastic number | yes | no (2.54) | 0.293 / 0.433 | 2.115 / 1.444 |
| golden turn + 1/ρ² height | yes | no (2.60) | 0.113 / 0.122 | 2.229 / 1.318 |
| golden turn + (e−2) height | yes | no (2.77) | 0.187 / 0.337 | 2.215 / 1.832 |
| golden turn + slow-clock phase 0.05/2π | yes | no (2.81) | 0.008 / 0.012 | 5.714 / 2.438 |
| golden turn + golden height (dependent) | yes | no | 0.019 / 0.019 | 15.32 / 15.32 |
| one SO(3) rotation by the golden angle | yes | **yes (5.7e-14)** | 0.023 / 0.024 | 22.38 / 22.38 |
| i.i.d. uniform | yes | no | 0.004 / 0.004 | 2.972 / 2.505 |

**The SF cost, quantified.**
- Adding one point moves every existing point (mean 0.0143, 0.0030, 0.0015 rad at N = 100, 500, 999): a token's direction depends on the final length.
- A fixed SF(1000) design used forward leaves the first 100 points in the cap z ≥ 0.80, with covering 11.3× the reference.
- The best forward-only schemes (R2, or golden + √2−1) reach about 0.25 to 0.29 of SF's worst-case separation in absolute terms (0.293 against 0.812, about a third) and cover about 1.5× worse (1.846 against 1.240).
- Tying the second angle to the clock is the worst of the sphere-filling options (0.008), because 0.05/2π is far too small a turn per step.

**The crux, SETTLED by the math.** Under H', read as "the step is an isometry of the direction sphere", the step is one element of SO(3), which is always a rotation about an axis. Its orbit is a circle: the angle to the axis has standard deviation 2.3e-16, and covering at N = 1000 is 1.556 rad. A rotoreflection alternates between two circles (derived, not run), and a loxodromic map sends the directions to one boundary point (measured in Q3, scheme E). So no isometric step can fill the sphere, and the second angle cannot be turned by the step: it is the start's polar angle about the axis, fixed for the whole sequence.

Every scheme that does fill the sphere uses a fixed translation on a hidden T² followed by the equal-area map. That is "the same map" on the torus, but not on the sphere (angle changes of 2.5 to 2.8 rad).

**Verdict: NARROWED.**
- If the step must be an isometry (which Q3's offset invariance requires), the second angle is set by the start (content or a constant) and the step only turns the azimuth.
- If it need not be, the forward-only choice is a 2D Kronecker pair, and no premise picks the pair. R2 and golden + √2−1 measured best here; they differ by at most a factor of 2.6 on separation (0.293 against 0.113).
- From memory, not checked: the best 2D simultaneous-approximation constant is an open problem (conjecturally the plastic-number field, discriminant −23), so the math may never single out one pair.
- The single extra premise that decides: **must the per-step map preserve H3 distances?**

## Q3. Does content set the starting direction, or does the step alone turn it?

Distances are on the upper sheet, at offsets k = 1, 5 and 20 (`q3_relpos.txt`). "Position spread" is the max − min of d_H(x_i(a), x_{i+k}(b)) over i from 0 to 199 for one content pair; 0 means the score depends only on the offset. "Content spread" is the same quantity across 20 content pairs; 0 means the sheet ignores content.

| Scheme | Position spread | Content spread |
|---|---|---|
| A: radius by the source's position law, start the same for all content | 2.2 to 4.4 | 0 |
| B: radius by position law, content start | 4.0 to 5.3 | 1.4 to 1.7 |
| C: radius = content amplitude, content start, golden rotation | ≤ 7e-14 | 2.4 to 2.8 |
| D: fixed radius, start the same for all content | ≤ 4e-14 | 0 |
| E: loxodromic g = boost(0.05)·rot(golden), g^i applied to a content start | ≤ 1e-7 (rounding at d ≈ 20) | 2.4 to 3.0 |
| F: Q2's even filling (Kronecker), content shift | 0.24 to 0.75 | 0.7 to 1.0 |
| G: content start, radius = content + 0.01·i | 3.7 to 4.0 | 2.9 to 3.8 |

**Derivation.** If d(T^i a, T^j b) = h(j − i, a, b) for every start a, b, then setting j = i gives d(T^i a, T^i b) = d(a, b). So T must be an isometry on the set of starts. Conversely, any isometric T gives the property, exactly as in RoPE.

So: invariance does not depend on the start (C and D both hold); any position-dependent radius breaks it (A, B by 2 to 5; even 0.01 per step, G); the sphere-filling second angle breaks it (F; its Gram matrix is not Toeplitz, deviation 1.894).

A loxodromic isometry (E) grows the radius (5.44 at step 100, 20.4 at 400) with exact invariance, but its directions from the origin converge to one boundary point (z = 1.0000 at steps 200, 400, 800): the golden turn is no longer a visible direction.

**The start.** H' constrains the map, not the initial condition. A content-free start makes the sheet content-blind (D), repeating the torus clock; only P-4's reading asks for a content start.

**Verdict: OPEN on the start under the invariants; P-4 decides it (content start).** Two things are SETTLED: offset invariance requires an isometric step and no position-dependent radius, and the source's radial law breaks it whichever start is used.

## Findings

**C1. MED. ONE_MIND.md lines 3025-3027 (P-6) label three steps FORCED that rest on re-read invariants.**
- *What is wrong:* "Isotropy forces the turn to be irrational ... which invariant 2 forbids (FORCED)". But MATH-INVARIANTS.md lines 47-52 scope invariant 2 to selection and explicitly allow directional choices in the encoder. Homogeneity there (line 11) is "same law, every substrate", and invariant 3 (line 54) is about the path taken on a no-answer, not about closed orbits.
- *Evidence:* the quoted lines themselves.
- *Fix:* mark them "FORCED under H', I', F' (the owner's paraphrase)", or record the owner's ruling that the paraphrase governs.

**C2. MED. Line 3028: "Evenness picks the golden turn among the irrationals ... the best such bound" (labelled FORCED).**
- *What is wrong:* other noble turns tie it at every count, so evenness picks a class and golden is one member of it. G3 tested only non-noble irrationals.
- *Evidence (`q2b_noble.txt`, worst gap ratio at every count to 5,000):* golden 2.6180339931, [0;3,1,1,…] 2.6180339933, [0;2,2,1,1,…] 2.6180339924 (differences are rounding), [0;5,1,1,…] 4.618.
- *Fix:* "picks the noble turns; golden is the simplest representative (a choice)".

**C3. MED. Lines 3036 and 3039 (P-7 "What golden buys: places", and T-R "the address that never repeats").**
- *What is wrong:* never repeating has no value once the slowest period exceeds L, and no invariant singles out golden for a scale ratio.
- *Evidence (`q1_spacing.txt`):*
  - The ladder's integer ratios (100 and 10) put it on closed curves, yet it wins 7 of 12 cells.
  - The best ratio per cell runs from 1.10 to 17.79; φ is near-best in 2 of 12.
  - P-8's untested hypothesis, "irrational steps keeping the span", is already covered: r = 6.85 gives error 0.000 at w0 = 1, K = 4, σ = 0.3, where the ladder gives 3.192 and golden 576.2.
- *Fix:* treat spacing as a range-and-noise parameter set by a task criterion; drop "golden between channels" as a principle.

**C4. MED. Line 3031 (G5) and OPEN item (0) at line 3043.**
- *What is wrong:* "A second, incommensurate constant turn for the height would be homogeneous and forward-only" is true only on a hidden torus. The section leaves out that such a step is not an isometry of the sphere (angle change up to 2.81 rad) and that it breaks relative-position invariance on H3 (spread 0.71 at k = 1). Meanwhile the one homogeneous isometric step has a circle orbit (std 2.3e-16; covering 22× the reference). OPEN item (0) is really a forced choice between two goals that cannot both hold.
- *Evidence:* `q2_sphere.txt`, `q3_relpos.txt`.
- *Fix:* record the dichotomy, and the single premise that decides it (whether the step must be an isometry).

**C5. MED. Lines 3029 (spiral: golden turn "with a rising radius") and 3021 (P-4, radius by amplitude): an untested consequence.**
- *What is wrong:* the two radius rules behave very differently. A radius that rises with position breaks offset invariance by 2 to 5 distance units (A, B, G). A radius set by content keeps it to 1e-14 (C). The section records both readings without this test.
- *Evidence:* `q3_relpos.txt`.
- *Fix:* add this as a check before choosing between the radius rules.

**C6. LOW. Line 3028, "G2, every count to 3,000".**
- *What is wrong:* `tppe_formal_check.py` line 206 samples n = 2, 9, 16, … (every 7th count), not every count. Re-run at every count, the result is unchanged (2.6180 at n = 2686).
- *Evidence:* `q2_sphere.txt`.
- *Fix:* change `range(2, upto + 1, 7)` to step 1, or change the text to "every 7th count".

**C7. LOW. Line 3039, "where the atlas paper puts φ (on the torus coordinates)".** atlas.tex lines 197-231 use φ^−k as metric weights, not rates, so it gives no support to golden rate spacing. Fix: say "as metric weights, not rates".

## Claims checked and found sound

- P-8's output reproduces exactly: all 12 cells, both arms, to the printed digits.
- P-8's verdict (MIXED, T-R not supported) holds, and its explanation (golden's span φ^(K−1) is too short) is confirmed by the span counts.
- C-1 (a 2:1 lock removes a 0.3 rad error to 0; only rational locks are definable on T²); G1, G4; G2's φ² at every count; G5 (one angle leaves the sphere empty, a fixed-N lattice needs N); P-6's constant turn under H'.
