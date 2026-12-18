Adversarial audit of the repository and README (R15, R22)
Reviewer: independent session (thread "Audit the repo and README adversarially"), 2026-12-18.
The reviewer wrote none of the audited code or text and edits none of it here.
Audited at main e24d6c0; the recorder change audited at main cb4b2be.
Machine: cloud, Linux x86_64. Nothing below was run on the M1; no MLX path was run.

VERDICT
README: accurate against the ledger, with two defects (F4, F5). Not misleading on any
measured result: every row it cites says what the README says, losses included.
Repository: builds; every gate passes locally at e24d6c0 except one test (F1).
Process: three breaches of the repository's own rules (F1, F2, F3).
Direction: see the last section. No implementation is finished under R22, by the
inventory's own count; the pieces that carry the thesis are not on the served path.

WHAT WAS RUN (all at e24d6c0 unless said)
cargo build --workspace --all-targets            ok
cargo test --workspace --no-fail-fast            1,838 passed, 1 failed, 23 ignored (full history fetched)
  the failure: om-drive tests/g3_status.rs, the G-3 row test (F1)
om-freeze verify                                 13 entries ok
om-freeze check holes | boundary | doc | prov syn | claims | wiring | intake parity   all ok
scripts/docs/check_readme.py                     README OK
scripts/repro/all.sh                             26 rows re-derived, 34 need the M1, 0 not run
native/rt/tests/run_tests.sh (ASan, UBSan)       0 failures; the four MLX suites not run (no MLX here)
In a shallow clone verify, check doc and three tests fail for want of history; that is
the clone, not the tree.

FINDINGS

F1 (process, high). Main was red in CI for 33 commits, 2026-12-17 20:38Z to 2026-12-18 01:34Z.
Commit 925f453 condensed ONE_MIND §8.3 to §8.4.13 and removed the text that
crates/om-drive/tests/g3_status.rs asserts. Every gate run on main from then until cb4b2be
failed at "Workspace tests" (29 consecutive failed runs on main; last green 333d0de).
In that span: PR 95 was merged, R-038, R-039 and R-040 were certified, PR-PAGED-5 was
frozen, and brigades B1 and B2 were started. Because the test step comes first, every
om-freeze step, the README check and the reproduction kit were SKIPPED in CI for all of
those commits. The reviewer ran them by hand at e24d6c0 and they pass, so no bad state
landed; but the gate did not show that, and a certification was made on a red main three
times. Fixed in cb4b2be (CI green).
Owed: (a) a rule that nothing is certified or merged while main's gate is red; (b) the
om-freeze steps and the README check marked to run even when the tests fail, so one red
test does not hide the others; (c) the second test of g3_status.rs passes when no G-3
row exists at all (it asserts only inside the loop), so it would not have caught the
row's removal on its own.

F2 (process, high). cb4b2be (packet B1-REC) is on main with no review file.
R22 role (a) and R15 require an independent review file in evidence/review/ before a
submission is integrated. evidence/review/ has none for B1-REC, and the commit went to
main, not through submit/b1-rec. The commit also carries two unrelated changes (the
g3_status test rewrite and the widening of DEL-5). This file's next section is the
independent review it lacked.

F3 (rule R22 / G-WIRE, medium). B1-REC is wired but not finished, and its check is off where it matters.
- Driver::set_page_digest_check has no caller outside crates/om-drive/tests/recorder_cache.rs.
  On the served path a reused digest is never compared with the page.
- The tests run on the reference engine only. The claim the cache rests on ("every write of
  page bytes goes through alloc, write_page or a submitted step's range; an overlapped step
  writes no page until a plan uses it") is stated for the MLX executor in rt_abi.h but has
  not been exercised with the check on under --engine mlx, with overlap on, on the M1.
  Receipts and replay depend on these digests being right.
- Not timed. The inventory row says so. Until PR-INF-1-M1b is sat, the change has no
  measured effect on R-035's loss.
Owed: one M1 run of the served path with the digest check on (overlap on and off, dag
prefix on and off), before the change is called certified; then the timing.

F4 (README, low). "A write-first read (PR-PAGED-5) is written, not yet frozen" is stale.
preregistrations.freeze has the PR-PAGED-5 entry (d5a50c8) and the same README's facts
line counts 13 frozen. check_readme.py passes because it checks the count, not the prose.
The janitor is rewriting the README; this is for that run.

F5 (README, medium). The opening sentence promises more than is served.
"model-agnostic ... deterministic, persistent inference engine (... C++/Metal core)".
What `om-server serve` runs today: two whitelisted weight digests of one model
(crates/om-server/src/mlx.rs PROVEN), one MLX version, an executor that follows mlx-lm's
qwen3_5.py operation for operation (native/rt/rt_mlx_model_executor.cpp), MoE refused,
the graph rebuilt every step (inventory, §8.8), fixed PAGE_TOKENS 64, and a kernel
network that selects nothing (§8.4.16). The status table below the sentence is honest;
the sentence should say "goal", or the table should carry a row "Model coverage: one
model, two checkpoints".

F6 (rule: no model-specific constants, medium). Known and listed, still open.
PAGE_TOKENS 64, bf16 pages, f32 state, DEFAULT_MAX_RUNNING 4 and the PROVEN table are
constants of one model's run. §8.8 names this and B1-FACTS is assigned. Stated here so
the certification of B1-FACTS is checked against the list, not against its own summary.

F7 (hygiene, low).
- gate.yml still carries the IR-A-CORE-01 allowance; `check intake parity` is clean now
  and the step's own text says to delete the allowance when it is.
- The repository is public; the owner's 2026-12-12 decision was private.
- 27 submit/ branches on the remote.
- cb4b2be's message names a model; nothing in the rules forbids it, noted only.

No synthetic code found: no todo!/unimplemented! in crates/ or native/; `check prov syn`
ok; the 14 hits for stub/mock/placeholder outside tests are prose that forbids them.
No Python inside the model boundary (`check boundary` ok); serde_json is in om-discover
(reads a model's config.json), om-server (HTTP edge) and the two harness edge crates.

INDEPENDENT REVIEW OF cb4b2be (B1-REC), reference engine, cloud
om-drive tests at cb4b2be: 16 targets ok.
Planted faults in crates/om-engine-sys/src/engine.rs run_drafted, each reverted after:
  M-A  skip(first + 1): the first written page is not stamped            CAUGHT
  M-B  stamp only when context_len is at a page boundary                 CAUGHT (3 tests)
  M-C  drop the drafts term from the written range                       NOT CAUGHT
  M-D  floor instead of ceil for the last page                           CAUGHT
M-C is the gap the author named (waits for B1-LANE's tests). Until it is caught, a draft
row that crosses into a page past the token rows can be answered from a stale digest, and
nothing fails. Drafts are refused on the served path today, so it is latent, not live.
Reading of the design: sound. The cache key is (slot, packed id with generation, stamp);
free moves the stamp; write_page stamps before the call. Snapshot writes do not touch
pages. The one unproven premise is the MLX one in F3.
Result: NOT CERTIFIED as finished. Accept as wired; owed are M-C's test, the M1 run with
the check on, and the timing.

IS THE WORK ON THE RIGHT PATH (reviewer's judgement, from the repository's own records)
1. The honesty machinery works. Preregistrations are frozen by hash and verify; losses and
   refuted predictions (the owner's and the orchestrator's) are written as such; the README
   repeats them. That part needs no change.
2. The only same-chip throughput result is R-035, a 72 of 72 loss, with three named causes:
   no cross-request batching, 64-token prefill pieces, per-step work outside the model step
   (graph rebuilt every step, recorder). The three sittings after it (R-038 to R-040) went to
   the paged decode read instead, which ended closed. B1 (recorder, batching, model facts)
   is the first batch aimed at R-035's causes. That order is right; PR-PAGED-5 should not
   go ahead of it on the M1's time.
3. The thesis is untested on the served path. Toroidal recall (om-torus::recall, mind_read),
   the acting regulator (shadow only; acting refused), the in-motion kernel selection
   (om-regulator::selection, om-intel::calibration) and the frontier loop are all "tests
   only" in §8.7. The owner's framing of 2026-12-16 (S-6 judges only how well the standard
   system is copied) still stands unanswered: PR-RECALL-1 has not been sat. By R22 these
   are the unfinished implementations that matter most, and none is in B1 or B2.
4. Inventory §8.8: 39 rows, none at its limit, one T row. §8.7: 20 module rows unwired.
   B2 adds design cards (text). The risk is more text than finished rows: ONE_MIND is
   937 KB (design 274, preregistrations 206, adjustment log 136) against about 162,000
   lines of Rust and 22,000 of C++.
5. One machine, one model. Every measured row is the 8 GB M1 with Qwen3.5-0.8B under about
   3 GB of swap in the latest sittings (R-038 to R-040 say so). Results taken under swap on
   an 8 GB machine are weak ground for kernel decisions; the Kaggle GPUs the owner has are
   unused because no CUDA backend exists.
Recommended order: finish B1 (batching, facts at attach), sit PR-INF-1-M1b once to get a
second T row, then PR-RECALL-1 on the served path, before any further paged-read or
kernel-card work.

ORCHESTRATOR AUDIT (engine thread, 2026-12-18, owner's queue ruling of 17:44Z)
PR 103 adds this file only; CI green at its head. It is an audit, not code: merged as evidence.
Its findings stay owed where not yet closed (F1 was fixed in cb4b2be; the rule it asks for, no
certification while main's gate is red, is now kept by checking CI on main before each merge).
CERTIFIED: PR 103 at 83319ca406b64c679133f0b280e63f8845687d5bda8c34a5760def4627627e0d
