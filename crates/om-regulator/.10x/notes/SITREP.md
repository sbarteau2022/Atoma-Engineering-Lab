# om-regulator: SITREP

Crate of the sweep, set E. Written 2026-12-29 on `e5ce33f2`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-regulator/PREREG.txt`.

**Goal.** The governor of the loop: the conviction law, its Q32.31 control values, typed events with chained sealed receipts and replay, the belief about draft acceptance, the holding governor, the width selection and the objective of a decision.
**Dependents.** om-drive, om-harness-model, om-intel, om-server.
**Compatibility.** The bytes of receipts (versions 1 to 4), of a policy, of a log and of the selection ledger digests, and every decision a replay works out again.
**Trust boundary.** A log and its head read back from disk, engine counts, and proposals named by callers.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| REG-1 | medium | a version 1 log is accepted by decode_verified, but written out again it is refused at receipt 0 (the digest is not that of the bytes), and replay of it is refused the same way. The module text says encode of an accepted body gives its bytes back: false for version 1. No version 1 log is recorded (the six under evidence/ are version 2) | encode always writes version 2 or higher; a receipt does not keep the version it was read under | P1 |
| REG-2 | low | cordic.rs only hands om-fixed on and carries tests that repeat om-fixed's; outside the crate only one test names it. ATANH and HYP_GAIN_60 are used by nobody outside om-fixed | left from the move to om-fixed | P1 |
| REG-3 | owner | no shipped user: epistemic (belief has its own information_gain), hold, select, retired, DriftEstimator and Widening, holding::estimate_rho and RhoPersistence, score_drafts, with_learning, set_state, ForwardPolicy::new_on | built ahead of a caller; ONE_MIND keeps several by name | P2 |
| REG-4 | low | text that is false: the module note of ir/regulator.rs lists proposal kinds without 0x04 counted; SELECTION_MAGIC speaks of a ledger file that nothing writes or reads. The surprise of an outcome is written and read twice by hand. Policy::decode keeps a value it does not use | not kept up | P1 |

Suspected, not proved, not counted: hold::trigger copies every emitted token at each step (work grows with the square of the length); replay_with on a log whose frames were taken replays the rest only and fails with a message about something else.

**Math.** The conviction law and the operator compute in f64 with add, multiply, divide, min and max only, and their bits go into receipts and decide the state: IEEE makes these the same on every machine. The one platform function in the sources is the exp in law::kappa_f64, a report value that no receipt holds. The control values, the belief, learning, the objective, holding, counted, balance, selection and the free energy are integers. retired takes f64 in through om_fixed from_f64 and then computes in integers.

**Checked and found sound.** holding::Valve::loss adds cosh and sinh with plain addition: in 3,000,000 driven steps rho times drift stayed under 0.17 and the loss under 0.19, far from the end of the range. ReceiptBody::decode: 490,713 changed bodies were accepted; the 100 that did not write back byte for byte were all version 1. Policy::decode: 262,497 accepted, all written back byte for byte.

**Questions for the owner.** REG-1: keep reading version 1 (then a receipt must remember its version, no stored byte changes) or drop it (then a format that was promised to be read is no longer read)? REG-3: which of these modules stay?

**The tests, looked at in stage 2** (by a script over every test body and by reading what it pointed at, not line by line): no two tests have one body; one asserts nothing that runs, `an_emitting_state_cannot_be_cloned` in tests/hold.rs, a compile time check. The removed items were held by the inline tests of cordic.rs and epistemic.rs (gone with them) and by two tests that plant states (cost.rs, operator_tests.rs; set_state is now under `test-seam`).

**Stage 2.** REG-1: version 1 is refused by its number. No ONE_MIND line promises that this regulator reads version 1; lines 9465 and 9680 say that the version 1 reader they name was removed, and its lines on the regulator already refuse an observe event without a surprise. With it went replay's check for a missing surprise, which nothing decoded can now reach. REG-2 done. REG-3: hold, select, retired, DriftEstimator, Widening, estimate_rho and RhoPersistence stay by the owner's table; epistemic is removed; score_drafts, with_learning and new_on stay because ONE_MIND names them; set_state is under `test-seam`. REG-4 done. The two suspected: hold::trigger made 2 allocations for each step, each as long as what was emitted, now none; replay of a log that gave frames away is refused as not whole. Results: `evidence/crate-audit/om-regulator/RESULTS.txt`.

**Not read.** tests/*.rs and the inline test modules line by line.

**After the independent review.** `Surprise::Absent` is removed from om-ir, with every refusal of it: decode could no longer give it. Kept though no shipped source uses them: `estimate_rho` (J-8), `hold_round`, `next_request` and `argmin_bounded` (PR-HOLD-1), `score_drafts` (ONE_MIND names it), `CONSTANTS_DIGEST_HEX` and `canonical_constants` (the frozen constants' digest), `status_of` (the f64 reference for `status_q`). Removed: `observe_return`, `DraftScores::default_loses`, `SelectionTable::controllers`.
