# om-torus: SITREP

Crate of the sweep, set E. Written 2026-12-29 on `e5ce33f2`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-torus/PREREG.txt`.

**Goal.** The toroidal kernel memory: keys as phases, reads under stated rules, stores with a name of their content, the two to one clock, the ledger and hold that decide what stays.
**Dependents.** om-drive, om-harness-model, om-server, om-regulator (tests only).
**Compatibility.** The bytes of a store and its name, every read result on the served path (recall_store, scope), the ledger and feed decisions in Q32.31.
**Trust boundary.** Store bytes read back from disk, keys and values, and f64 arguments from callers.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| TOR-1 | medium | the guard against platform maths reads 9 files and claims all production files: 8 modules of this crate are not read, among them the served recall_store and scope. A `sin().exp()` planted in recall_store.rs passes all 15 tests | a list of files written by hand | P1 |
| TOR-2 | medium | a leak smaller than half a Q32.31 unit is no leak and says nothing: Hold, LedgerQ and RunningQ keep their weight for ever at rate 1e-11. The read loop of Hold takes time linear in the gap (1.5 s for 1e8 steps) | 1 minus rho rounds to 1; one multiply for each step | P1 |
| TOR-3 | low | the Q32.31 paths of the clock cut an argument that is too large down to the end of the range, where the f64 path refuses or reports a slip | from_f64 saturates and nothing is asked first | P1 |
| TOR-4 | low | the public coeffs and phi give wrong numbers above degree 32 (36 and 40 without a word) and panic at 64; the text says exact up to 64 | binomials in i64 shifted; the crate itself asks for 32 at most | P1 |
| TOR-5 | owner | kernel::RunningQ loses the hull at high degree (59 of 200 reads empty at n=24). Already recorded in ONE_MIND with the question whether kernel.rs and its Metal twin are rebuilt. Not to be fixed here | fixed point sum of near cancelling terms | none |
| TOR-6 | owner | recall_store::Chain and record have no shipped user since the lane R chain was removed; one test here and one line of om-server's atom_store test (result thrown away) use them | left after a removal | P2 |
| TOR-7 | low | text that is false: the Cargo description says no caller in the server yet; the note on VERSION_NAMED still leans on Chain | not kept up | P1 |
| TOR-8 | low | the checked Q32.31 helpers are written four times (kernel, ledger, clock, hold); consensus is public with no user outside the crate and panics on a position out of range; mind_read::bytes_read_per_token_ff is replaced by ff_read::block_bytes; feed works the gain out twice; a store builds its table of 65,536 entries at each decode (21 ms at best on the audit machine, release build, under load) | copies and left overs | P1 |

Suspected, not proved, not counted: the feed gain loses bits above 2^53 through to_f64; the step check of Flux::new is done in f64 close to pi.

**Math.** The served path (recall_store, scope) computes in integers only. Ledger and feed decide in integers (f64 arguments enter through om_fixed from_f64). f64 stands in reference paths only: kernel::Running, direct and phi (platform cos and sin), the f64 path of block, clock::State, ledger::Ledger (LedgerQ::new uses it to check its arguments), mind_read::read_f64 and tests of ff_read. phi_q takes one square root of exact coefficients. Hold stores f64 amplitudes and computes in Q32.31. No result of a platform maths library decides anything on the served path.

**Read and found sound:** the bounds of block, the overflow bounds of mind_read_scaled, the window numbers of flux, Store::decode (3,000 changed stores: 360 accepted, each written back byte for byte; 2,640 refused; no panic).

**Kept and why.** ONE_MIND §8.7 lists mind_read, mind_read_scaled, block, flux, ff_read and recall as waiting for a caller with a stated packet; feed is owed a runtime caller. hold::leak_eager and leak_lazy are used by om-server d2 verify.

**Questions for the owner.** TOR-5: rebuild of kernel.rs and its Metal twin (already open). TOR-6: may Chain and record go (needs one line of om-server's test and a line in ONE_MIND)?

**The tests, looked at in stage 2** (by a script over every test body and by reading what it pointed at, not line by line): one test asserts nothing, `time_of_one_read_on_this_machine` in mind_read_scaled.rs, which prints a time. One body stands twice, `a_one_word_change_is_refused` in kernel_vectors.rs and block_vectors.rs, each over its own vector file, so both stay. The removed items were held by `the_chain_binds_every_field`, the second half of the named store test and `bytes_ff_is_two_d_ff_d`, all gone with them.

**Stage 2.** TOR-1 to TOR-4 and TOR-6 to TOR-8 are done; TOR-5 is left to the owner. One thing stands beside the plan: the Hold read has no closed form that gives the same bits (each step cuts its product), so a read that would take more than 2^24 steps is refused; sweep keeps a record it can not read, and the next query of it is refused by name. `phi` and `coeffs` now return a Result, which changed one line of om-server's d2.rs. Results: `evidence/crate-audit/om-torus/RESULTS.txt`.

**Recorded values were asked before refusing.** The pinned vectors scripts/verify/d2_vectors.txt were decoded: leak rates 0.05, 0.1 and 0.2, degrees 1 to 8, steps up to 40. ONE_MIND.md and evidence/ were searched for a leak written as e-9 or smaller and for a kernel degree above 32: none. The callers in other crates were listed with git grep.

**Not read.** The inline test modules and tests/ line by line.

**After the independent review.** Kept though no shipped source uses them: `ff_read`'s reads and costs (ONE_MIND names the module as waiting for TC-1), `LedgerQ::from_regulator` (named in L7b), `two_oscillator_weight` and `read_f64` (f64 references), `scores_in_order` (the full sort the selection is checked against), `to_scaled` (in the pinned read digest), `BlockState::floor_sums` (the block vector test compares those words). The other items on the review's list for this crate are removed.
