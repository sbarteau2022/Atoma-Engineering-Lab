# om-reuse: SITREP

Crate of the sweep, set E. Written 2026-12-29 on `e5ce33f2`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-reuse/PREREG.txt`.

**Goal.** The offline programs behind the memory preregistrations: a corpus made from recorded sessions, and the simulators and lookup arms run on it. No served path runs them.
**Dependents.** none (a binary).
**Compatibility.** The corpus file and the printed lines that records under evidence/ quote.
**Trust boundary.** Corpus files, recorded sessions, a code repository and the arguments, all local.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| REU-1 | low | the corpus reader cuts numbers to 32 bits without a word: a token id of 4294967297 and a span end of 4294967298 are accepted | `as` casts in corpus.rs | P1 |
| REU-2 | low | `mem4-sched --budget-gb 18446744074` runs as a budget of 290448384 bytes and prints results for it | an unchecked product | P1 |
| REU-3 | low | `mem4` panics on a corpus with no session (mem4.rs, index of an empty list); `pieces` takes times that fit to a negative time for a piece and prints results from them | cases not asked | P1 |
| REU-4 | owner | mem2, mem2x, mem2c, mem2d, mem2p and sig2 served preregistrations that have their verdicts; which stay in the tree? Every command has a recorded result, so none is dead without that decision | by design of the preregistrations | P2 |
| REU-5 | low | the BM25 weight is written twice (mem2, mem2x) and the SHA-256 helper twice (corpus, reads) | copies | P1 |

Suspected, not proved, not counted: a response file that cannot be read or parsed is left out of a corpus without a word (meant for refused calls, takes damaged ones too); the ln, log2, powi and cos of the platform enter mem2, mem2c, mem2x and helix0, so another machine might print other digits.

**Reproduced today on corpus c1.** Every line printed appears in the record: `mem1` with the recorded seeds (the lines after the header, against mem1/precondition.txt), `mem4` (memory-audit/mem4-states.txt), `mem4-sched` of MEM-8's first arm, with `--piece 512` and with `--valued` (memory-audit/mem8-sched.txt), `pieces` (metal4/piece-plan/RESULTS.txt). Not run: corpus, mem2 and its family, helix0, sig2, ktrace (they want a tokenizer, a code repository or long fits).

**Math.** The scheduler runs (mem4_sched) are integers. The arms, the simulators, the fits and the bootstrap use f64. No result decides anything at run time; they decide the verdicts written in the preregistrations.

**Questions for the owner.** REU-4: keep all in the tree so each record can be run again from main, or remove the ones with a verdict and name the commit that holds them in ONE_MIND? mem4_sched.txt already works the second way (it names its commit).

**Not read.** Most of the crate. Read: the module headers, the command list, the corpus reader and writer, and searches for panics, casts, hidden errors and platform maths. Not read line by line: the arms (mem2, mem2x, mem2c, mem2d, mem2p, helix0, sig2), sim, s0, the body of mem4_sched, reads, pieces and the inline tests, about 8,000 lines. Faults in their logic would not have been seen.
