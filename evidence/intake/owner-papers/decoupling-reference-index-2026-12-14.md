# Decoupling the Mind — reference index for Atoma-Engineering-Lab
Prepared 2026-12-14 for Stewart. Source paper: "Decoupling the Mind
from the Model", 19 October 2026 version (PDF rendered 2026-11-04).
Purpose, in Stewart's words 2026-12-14: reference for the lab repo
while he rewrites it, so aspects that already work are not redone.
Stewart states he has proved/proofed the math for the toroidal
kernel and its relation to the system; that proof is his to land in
the repo — this index does not restate or verify it.

## Sections in the source
1. The Frozen-Weight Trap
2. A Place Instead of a Pass: The Product Manifold
3. The Toroidal Runtime: Remembering in Constant Space
4. Disposing of the Teachers: Multi-Model Accretion
5. One Door in Rust: Structural Silos, the Immune System, and Atoma.app
6. What the Map Revealed—and What It Did in Its Sleep
7. The Ledger: What Works, What Fails, and What Remains Open
8. Conclusion: The Map Survives the Teacher
Appendix: Mathematical Formulations and Proofs
References

## Reuse as-is (do not redo)
- Section 3, Toroidal Runtime — the toroidal kernel's system role
  as originally framed; check against the new proof, keep what
  the proof confirms.
- Appendix formulations/proofs — baseline to diff the new math
  against, line by line, rather than re-deriving.
- Section 7, The Ledger — reported October results with failures
  stated plainly: HumanEval 94/164 (57.3% Pass@1) teacher off,
  full GSM8K 53/1,319 (4.02%), native byte-level free-running
  generation 0/24. Dated evidence; keep the date on it.
- Core claim: teachers as temporary instruments, persistent
  geometric map, deterministic verification. Framing (2026-11-20):
  the architecture the PLE harness implements, model-agnostic.

## Rewrite, do not carry forward
- Names: monster-hybrid-server, Atoma.app (argon) — predate the
  custom Rust server rule (2026-11-03).
- "Specialist silos / sub-agents" (Section 5) — ruled 2026-10-26:
  twelve basins in the knowledge map, not separate specialists.
- MLIR compiler-in-the-loop arena — MLIR paused 2026-11-03.
- Storage as .atoma_map vault — superseded 2026-11-01 store lock:
  SurrealDB mind map, Qdrant RAG, HyperDX telemetry.
- Missing entirely, to add in the rewrite: automaton re-ranker,
  superposition holding, native MTP / speculative decoding,
  Glimmer seat, Lorentz hyperboloid map with nested Poincare KV
  and the orthogonal dual clock (fast horizontal, slow vertical).
- "Production" language — October claim, not December state.
  Lab repo state 2026-12-14: generation still answers 501, no
  serving kernel selected.
- Title: "from the Model" on disc; "from the Machine" raised
  2026-11-04, never ruled. Stewart's call in the rewrite.

## Provenance
- Markdown source on file: 62K, 8 sections + appendix + references.
- PDF on file: 3-Decoupling-the-Mind-from-the-Model-2026-11-04.pdf.
- Nothing submitted to the repo by this note. Submission follows
  ONE_MIND.md instructions in sbarteau2022/Atoma-Engineering-Lab.
