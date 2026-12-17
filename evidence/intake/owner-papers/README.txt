Owner papers and design notes, attached by the owner in the project thread
on 2026-12-13 in answer to question Q26 of ONE_MIND.md. Copied byte for byte;
nothing here is edited. They are references: nothing in them is a result of
this repository, and every number in them is INHERITED until re-measured.

paper1-weightless-inference.md
    The weightless-inference thesis. Its own section 6 limits the claim: the
    16x speedup is from Metal kernels replacing a CPU fallback, not from the
    map, and inference with no transformer "remains to be demonstrated".
UNIVERSAL-DECODER-DESIGN.md
    Candidate contract (2026-11-03) for a model-neutral typed binary forward
    ABI with identity-bound K/V pages. States that a bounded geometric top-k
    of prior K/V changes softmax and is a separate retrieval ablation.
meta-superposition-v2.tex
    Preprint (2026-11-05): one automaton with a total deterministic
    transition (Reject, Clarify, Admit), confidence moved only by a verified
    outcome, deterministic re-rank, multi-token prediction and drafting under
    one envelope. Measured draft loop: 1320 of 1368 accepted, 1965 tokens over
    645 target calls. Cites code in ares-backend-loop, which is in no source
    repository this project has been given.
ACTIVE-INFERENCE-RESOURCE-POLICY-DESIGN.md
    Preregistered bounded selector (2026-11-02) in Q32.31: filter by quality
    floor, budget and unit, then the lexicographic minimum of
    (cost, -information gain, -quality, id). Claims no free-energy theorem.
Invariant-Constraint-Networks-Self-Recursive-Dissipative-Systems.html
    The same paper as the Markdown copy in the MetaHackathon repo @ 3a2ceca.
decoupling-the-mind-from-the-model.md
    Owner paper, 19 October 2026 version, submitted 2026-12-14 at the
    owner's order as reference for the rewrite: the toroidal kernel and
    its relation to the system, so aspects that already work are not
    redone. ONE_MIND.md previously recorded no paper by this title in
    any clone. Names and numbers are October state (monster-hybrid-
    server, specialist silos, .atoma_map); every number is INHERITED
    until re-measured. The kernel core is re-derived in ONE_MIND
    3.7.1 and implemented in om-torus; the manifold, basins and
    operator charts are not in the crates.
decoupling-reference-index-2026-12-14.md
    Section index: what to reuse as-is, what to rewrite against later
    locks. Prepared for the owner 2026-12-14; not an owner paper.
decoupling-vs-lab-repo-audit-2026-12-14.md
    Equation-by-equation audit of the paper against this repository
    at ceb5bd5 (2026-12-14). Prepared for the owner 2026-12-14; not
    an owner paper and not a result of this repository.
SUPERPOSITION_HOLDING.md
HOLDING_UNDER_ARCHITECTURE.md
    Byte copies from the read-only repository Elle, docs/, at commit
    7cd7236, taken 2026-12-14 on the owner's direction that these two are
    the math that regulates the unified loop between MTP and speculative
    decode. What the build takes from them is ONE_MIND section 3.7.8.
    Their simulation scripts are not copied; their figures are INHERITED.
superpositionholding.md
    Byte copy from the read-only repository atoma-rust-runtime, design/,
    at commit d31b11f, taken 2026-12-14. A different document from
    SUPERPOSITION_HOLDING.md: this one is the hold state machine (stop,
    hold branches, roll forward, prune, collapse, fail closed). Used in
    ONE_MIND section 3.7.8.
meta_automaton.py.txt
    The owner's MetaAutomaton (uploaded in the project thread 2026-12-14,
    added here 2026-12-17; the .txt suffix only keeps it out of the code
    checks, the bytes are unchanged). A controller that, per cell of
    (temperature, top_k, context/4096, arm, length bucket), picks among a
    lookup draft and MTP depths 1 to 3 to maximise verified committed tokens
    per measured round millisecond: every arm tried once, then
    (1 + accepted EMA) / round-ms EMA plus 0.05 sqrt(ln(total+1)/count),
    EMA alpha 0.12. Python and float; a reference, not ported.
automaton.rs.txt
    The owner's single Meta Automaton (Rust), named by the owner on
    2026-12-17 as being in the MetaHackathon repo. Found there on branch
    automaton-loop-closure-clean @ 09afb603 (2026-11-18), path
    "Ares WebSite : App/backend/src/harness/automaton.rs", blob d234d8c8;
    the same blob is on claude/automaton-loop-closure, and an older
    541-line version is on codex/consolidate-n3-globalmind-20261102. Not on
    that repo's default branch. One deterministic transition, Reject /
    Clarify / Admit, over one typed proposal envelope whose proposer kinds
    are Retrieval, Prefill, Mtp and Drafter; Q32.31 confidence per strategy
    with a preregistered floor, moved only by a verified outcome (a tenth of
    the way, or toward 1 - rejected share); probe admission past the floor;
    chained SHA-256 receipts. The .txt suffix only keeps it out of the code
    checks; bytes unchanged. A reference, not ported.
speculative.rs.txt
    The loop that uses it (same branch and commit, harness/speculative.rs):
    a prompt-lookup drafter proposes up to 16 tokens, the automaton admits
    or refuses, the model verifies in one forward and the rejected tail rolls
    back; a control arm must give identical greedy output.
speculative-automaton-2026-11-04.md
    The owner's one-prompt hardware run of that loop on Muse Glimmer
    (same branch, results/glimmer-forward/): identical tokens to control,
    2 of 32 drafted tokens accepted, 12 to 10 rounds. INHERITED.
native_automaton.rs.txt
    Rust-TS-Tokio-Inference-Engine src/serving/native_automaton.rs at
    4f6372ab (2026-11-17, last commit before 3e4f1395 removed it), blob
    296d9d81. Serving adapter: draft proposers (request-local suffix draft,
    native MTP) are admitted, benched or queued by the cache controller's
    Spec 15 accounting and verified by a greedy transaction; "this adapter
    supplies no second controller". Located by the owner's Mac 2026-12-17.
cache_meta_automaton.rs.txt
    Same commit, src/cache/meta_automaton.rs, blob 9f8a0b18 (renamed here
    to keep it apart from meta_automaton.py.txt). Page-level K/V book-
    keeping for a 10 full-attention + 30 linear-attention model (not
    Qwen3.5-0.8B): 256-token pages to 256K, BF16/FP32 or TurboQuant K/V with
    a kept 128-token sink and 1,024-token recent window, an MTP sidecar
    ring, hot/warm/cold prefix tiers, and rewind of the draft tail on a
    rejected draft. TurboQuant and sink+window are lossy (Q12 closed).
