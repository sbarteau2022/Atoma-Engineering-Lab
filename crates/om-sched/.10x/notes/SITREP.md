# om-sched: SITREP

Crate 10 of the sweep. Written 2026-12-28 on `df4d8cee`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph of the crate and its callers, as main stood then: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-sched/PREREG.txt`.

**Goal.** One decision core whose record always reads back and always replays; no code without a caller; the same bytes on any machine.
**Dependents.** om-drive (runs it, writes and replays its logs), om-server (configures it, maps its refusals), om-seal (reads the input log), om-reuse (MEM-4 measurements).
**Compatibility.** Nine recorded runs in the repository hold a scheduler log (one fixture, eight on M1). All nine were made with `prompt_end_states`
on and the page index, so that rule stays. A change that moves a byte of any of them stops and goes to the owner.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| SCH-1 | high | an input the core refuses (65 stop tokens, a salt over 1,024 bytes, over 256 result rows) or accepts (an adopted block with a long salt) is sealed into the input log, and the log's own reader then refuses the whole log. `POST /v1/generate` passes a client's stop tokens through unchecked | the reader has limits the writer does not | P1 |
| SCH-2 | high | the eight recorded M1 runs no longer replay: every `Planned` digest differs. With ABI version 3 all eight replay to the byte | the plan digest holds `RT_ABI_VERSION`, raised from 3 to 4 for a settings field no plan holds | P1 |
| SCH-3 | high | a teacher-forced request that is preempted starts its forced reply again from the first token | the reply is indexed by tokens since readmission, not since submission | P2 |
| SCH-4 | medium | a submit the checks let through can still latch a fault, which stops the core for everyone, if the typed path refuses it | the path is made after the checks | P2 |
| SCH-5 | medium | work per step grows with the waiting queue and with the pool: each step hashes the held request's prefix again, each admission rebuilds the queue view, each eviction round sorts every candidate, the page account is proved from scratch | written for correctness first | P3 |
| SCH-6 | low | the step and the step ahead build a plan in two copies; page grants are written three times, release twice, caching a block three times | grew by packet | P3 |
| SCH-7 | low | `machine.rs` is 4,354 lines for seven jobs | grew by packet | P3 |
| SCH-8 | low | items with no caller outside tests | to be listed by P3 | P3 |

**Math.** Whole numbers only; probabilities are exact ratios. Two `f32` sampling fields are carried as bits and compared with a bound.

**Rules for every packet.** Root cause first; a failing test before the fix; no recorded byte changes; smallest code that does it;
nothing without a caller; stay in the packet's files; do not push.

**Found on the way.** SCH-9: two requests that do not fit the pool together preempt each other for ever. SCH-10: a pool that lists one slot twice is taken.
SCH-11: a lone request that fits is cut short, because idle pages with cached children stay.

**After the fixes and the review (2026-12-28).** All are fixed but SCH-4, which was no fault. The core is nine files, with one owner for each job. The
scheduler's half of restart persistence is gone, since nothing could turn it on; whoever builds M-2 or SV-9 starts from the commit that removed it.
Left for later: a cached page's last use is a tick, so its order inside one step is the rows' order and must stay so; `PrefixIndex::DagDecoded` and
`piece_tokens` have only om-reuse's measurements as a caller. Numbers: `evidence/crate-audit/om-sched/RESULTS.txt`; the review: `review-1.txt` there.
