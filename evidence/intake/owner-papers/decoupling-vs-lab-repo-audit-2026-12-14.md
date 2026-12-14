# Decoupling the Mind vs Atoma-Engineering-Lab — math audit
2026-12-14. Repo checked live: sbarteau2022/Atoma-Engineering-Lab,
main at ceb5bd5 (2026-12-14 10:45 CST), 341 Rust files, 16 crates.
Paper: "Decoupling the Mind from the Model", 19 Oct 2026 version,
Appendix equations (1)-(14).

Bottom line: the toroidal kernel core survived and got stronger.
The manifold around it mostly did not — it is in ONE_MIND.md as
design and preregistrations, not in code. The paper itself is not
in the repo: ONE_MIND.md states no paper by that title is in any
clone, and evidence/intake/owner-papers/ does not hold it.

## Equation by equation

(1) Q32.31 fixed-point product manifold H3 x T2 / Gamma12 — PARTIAL
om-fixed carries Q32.31 arithmetic and CORDIC (sin/cos/atan2,
cosh/sinh, exp_neg), used by om-torus. The Lorentz half is
explicitly "not carried" (comment in om-fixed/src/cordic.rs).
No Lorentz hyperboloid coordinates, no Poincare ball map, no
geodesic distance in code. Hyperbolic is design text (30 md
files) and preregistrations PR-MEM-3 / PR-ARCH-1, unmeasured.

(2) Toroidal phase, 2:1 Kuramoto lock, 12x12 quotient — PARTIAL, strong
om-torus/clock.rs: LOCK = 2, psi = theta_f - 2 theta_s,
psi' = psi + D - K sin psi + disturbance, slip detection,
winding counts. That is the paper's lock, re-derived in
ONE_MIND 3.7.1 Part W. The 12x12 sector quotient, fundamental
domain area pi^2/36, and QUOTIENT_PROOF.md are not in the repo.

(3) Twelve-around-one icosahedral basins — ABSENT in code
No icosahedron, no Atlas13, no basin type in any crate.
"Basin" appears in one markdown file. The 12-basin topology is
design intent only.

(4) Whitehead-link quotient generators — ABSENT
Was already an open specification in the paper. Still open.

(5)-(7) Harmonic kernel, 5D feature map, O(1) recurrent state — YES, generalized
om-torus/kernel.rs: k(delta) = (1 + cos delta)^n for n up to 32
(paper is n = 2), exact 2n+1 feature inner product, fixed-size
running state, f64 and Q32.31 versions, 56 tests across
om-torus + om-fixed. Two changes from the paper, both repairs:
an isotropic floor epsilon so the normalizer cannot go negative,
and a leak rho applied to running sums. ONE_MIND 3.7.1 K3 proves
the original coded form (radial weight on harmonics only) went
negative for rho > 1; that original toroidal_attention.rs is
sandboxed at sandbox/torus-attn/ with the defect named, not
carried into the crate. Direct-recall 16x16 phase grid, Moore
neighborhood, dot_product_count == 0: not in crates.

(8)-(10) Rank-8 Jacobian charts, two-pass MGS, adapter lenses,
entropy sieve — ABSENT in crates
No Gram-Schmidt, no Jacobian, no CoupledOperatorAtomPayload in
the workspace crates. ATOMA_OP_V3 appears only inside the
sandboxed toroidal_attention.rs, referencing an atoma_immune
crate that is not in this repo. Teacher accretion is not built.

(11) TaskCarvedView specialization by subtraction — ABSENT as named
No carved-view type. Memory records exist (om-ir Record,
om-torus Hold with leak/recall), but not the paper's
role/phase/radius subcomplex filter.

(12) Variational free energy curiosity — PARTIAL, different form
om-regulator/free_energy.rs computes F for plan options and
argmin choice. It is not the paper's trajectory VFE with
epistemic rank term and compiler obstacle potential.

(13) Domain resonance distribution over 12 silos — ABSENT
Depends on (3), which is absent.

(14) Discrete Gauss-Bonnet holonomy closure — ABSENT
No Gauss-Bonnet, no holonomy code. Dream consolidation as
macro-opcode folding is not in the crates.

## What the repo added beyond the paper
- ONE_MIND 3.7.1 (2026-12-14): the D-2 math re-proved and
  re-derived with PROVED / CHECKED / POSTULATE / OPEN marks,
  28 checks in scripts/verify/toroidal_math_check.py.
- Kernel generalized to degree n, softmax-relation sandwich (K6),
  half-width law (K5), negativity proof and floor repair (K3/K4).
- Lift/ledger math (Part L): amplitude accumulation over rotation,
  octave pump, radius law a' = g(1-rho)a + c, implemented in
  om-torus/ledger.rs and hold.rs (leak, recall re-pump).
- Clock disturbance/slip theory (Part W) beyond the paper's lock.

## Reading
Roughly: the kernel, clock, fixed-point arithmetic, and ledger
survived — about the toroidal third of the paper, in tighter
form. The hyperbolic manifold, 12 basins, operator charts,
accretion, carved views, resonance, and holonomy did not make
the crossing as code; they live as ONE_MIND design, intake
records, and preregistrations waiting on gates (PR-MEM-3 asks
whether real content is hyperbolic at all before D-2 commits).
Code that was never pushed is gone, per Stewart 2026-12-14;
sandbox/torus-attn/ is the one original source file preserved,
defect and all, as provenance.
