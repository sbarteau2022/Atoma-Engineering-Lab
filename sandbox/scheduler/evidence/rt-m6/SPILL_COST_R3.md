# M6 round 3: what the SSD spill tier costs, and what survives

Evidence label: **COMPONENT-TESTED (simulation of the KV prefix cache + a modelled SSD write queue, not the live engine).**
Code: `src/rt/m6_r2_sim.rs` (`SpillCfg`, `replay3`, test `m6_r3_report`). `replay2` still runs round 2 bit-for-bit (`r3_legacy_cfg_reproduces_round2_exactly`). `HEADROOM.md` and `HEADROOM_R2.md` are untouched.
Raw per-(variant, seed) lines: `spill_r3_tier16GiB.jsonl`, `spill_r3_tier64GiB.jsonl` (main), `spill_r3_arrival_clock.jsonl`, `spill_r3_slow_1GBs.jsonl`, `spill_r3_read_priority.jsonl`; device measurement: `spill_r3_write_bench.txt`.
Workload and seeds are round 2's: W1, mean arrival 2000 ms, the ten fresh seeds `45671 530 61392 56045 31810 23668 41878 58545 19597 4334`, 12,615-block (15.4 GiB) pool, all numbers are medians over the ten seeds. These seeds were already consumed by round 2, so nothing here is a fresh-seed hypothesis test; round 3 measures a cost model on them and **no preregistration was written**: the cost model, the clocks and the budget grid were fixed before the runs, but two rules were changed after seeing results (disclosed in section 5).
Reproduce: `M6_SEEDS="45671 530 61392 56045 31810 23668 41878 58545 19597 4334" M6_TIER=52428 M6_VARIANTS="H0 S0p INF S0p:allbprk S0p:cap25rk S0p:cap6rk" cargo test --release --lib rt::m6_r2_sim::tests::m6_r3_report -- --ignored --nocapture | sed -n 's/^M6R3JSON //p'` (variant grammar in the test doc comment; `M6_CLOCK=arrival`, `M6_WRITE_US`, `M6_PRIO=1`, `M6_TIER` select the sensitivities).

## 1. Verdict in four lines
1. **The 80 % survives the bandwidth charge.** With every spill write queued on a modelled device and restores waiting behind it, spill-all still cuts critical-path prefill by **80.5 % (H0) and 80.9 % (S0')** at the measured write speed, 78-80 % at a pessimistic 1 GB/s. It does **not** survive if the engine really ran at the trace's arrival rate (59 % / 72.7 % for H0, section 3), but H0's prefill work is ~32x the arrival span (~6x even with the tier), so that regime is a stress bound, not the expected case.
2. **It does not survive endurance as a standing policy.** Spill-all writes 1.70 TiB per trace for H0 (0.99 TiB for S0'), i.e. **0.78 / 0.46 TiB per engine-busy hour**: a 600 TB-TBW drive lasts **29 / 49 days of continuous saturated load** (116 / 196 days at 25 % duty). Against a 3-year target that is 37x / 22x over budget at 24/7.
3. **Admissible spill rate: 6.3 MB/s of wall time for a 3-year life (600 TBW, WAF 1)**, i.e. 6.3 / duty-cycle MB/s per busy second (25 MB/s at 25 % duty, 63 MB/s at 10 %). Bandwidth is not the binding limit (~6.45 GB/s measured, so endurance binds 100-1,000x earlier). In the simulated saturated pressure that is **~9 % of S0' evictions at 24/7, ~18-31 % at 25 % duty**.
4. **Under that budget the tier still pays, and capacity beats selectivity.** S0' + 16 GiB tier + chain-closed capped spill: 57 % reduction at 6.3 MB/s, 66.5 % at 25 MB/s (vs 42 % for S0' alone, 0 for H0). With a **64 GiB tier and write-once copies** (what the content-addressed B1 files already are), spill-everything writes only **0.21 TiB per trace (0.16 TiB/busy-hour)** and reaches **88.1 % against an 88.7 % no-eviction floor**; at 25 MB/s it is 80 %. The value-ranked second knapsack does **not** beat a plain first-come cap once spills are chain-closed (section 5).

## 2. Cost model and where every assumption comes from
| Item | Value | Source / status |
|---|---|---|
| Block | 64 tokens x 20,480 B = 1.25 MiB (1,310,720 B) | round 2 / Qwen3.6 KV layout |
| Restore | 203 us per block (104 ms per 32k) | measured in B1 (round 2 constant) |
| Recompute | 28.2 ms per block (0.44 ms/token), hi case 58.9 ms; attention-aware: x(1 + position/32k) in the spill value | measured prefill, round 2 |
| **Write** | **203 us per block = 6.45 GB/s** | **measured this round**: sequential 1 MiB `write` + `fsync` with `F_NOCACHE`, outside the repo, 2 GiB: 6.37 GB/s, 8 GiB: 6.98 GB/s, **48 GiB: 8.98 GB/s** (no cliff inside 48 GiB). I used the lowest, rounded to the round-2 constant. Read-back right after was 3.87-5.37 GB/s here, below the owner's 11.6-12.0 GB/s uncached read, so the write figure is **not** "slower than read" on this machine. Sensitivity run at 1 GB/s (1,310 us/block). |
| Per-file cost | **not measured** | the real tier writes 1.25 MiB files with a SHA-256 digest and a receipt; file creation, digest CPU and metadata are not in the 6.45 GB/s. The 1 GB/s run bounds a 6x slowdown. |
| Queue | one device, FIFO: restores wait behind queued writes unless `read_priority`; writes are skipped when backlog > 2 s (`allbp`, backpressure) | modelled; NVMe read priority run shows 0 wait |
| Clock | **work clock**: device time advances with engine-busy time (recompute at 0.44 ms/token + restores + waits) | the arrival span is ~1,253 s but H0 needs ~40,000 s of prefill, so the trace is compute-saturated; charging the queue on the arrival clock would pretend the engine keeps pace with arrivals. Both are reported. Decode time is excluded from busy time, which **overstates** TiB per busy hour (conservative for endurance). |
| Endurance | TBW 600 TB (545.7 TiB), WAF 1.0 | stated budget; sequential 1.25 MiB files, WAF 1 assumed not measured; WAF 2 halves every life below |
| **Not charged** | recurrent (GDN) snapshots, ~31.5 MiB each | **open and potentially dominant**: if the tier wrote one snapshot per spilled block the bytes would be up to ~26x higher. The real policy must write snapshots at sparse boundaries; not measured here. |
| Not modelled | SSD thermal throttle, drive fullness, host-memory staging, tier hit latency under load, real-trace gap/tool-loop distributions (W1 is uncalibrated) | |

## 3. Does the 80 % survive? (spill-all P* rule with the write queue charged)
16 GiB tier (13,107 blocks), median of 10 seeds, critical path = recompute at the lo cost + restores + restore waits.

| Variant | recompute M tok | critical path s | reduction vs H0 | TiB / trace | TiB / busy-hour | device write util | restore wait s |
|---|---|---|---|---|---|---|---|
| H0, no tier | 90.9 | 40,012 | 0 % | 0 | 0 | 0 | 0 |
| S0', no tier | 52.7 | 23,206 | 42.0 % | 0 | 0 | 0 | 0 |
| H0 + tier, spill all | 17.2 | 7,813 | **80.5 %** (per seed 76.7-82.7) | 1.70 | 0.783 | 3.7 % | 34.1 |
| S0' + tier, spill all | 17.1 | 7,661 | **80.9 %** (77.2-83.2) | 0.99 | 0.464 | 2.2 % | 19.9 |
| H0 + tier, spill all, copy retained after restore | 30.8 | 13,784 | 65.6 % | 1.06 | 0.277 | 1.3 % | 27.3 |
| S0' + tier, spill all, copy retained | 22.3 | 9,933 | 75.2 % | 0.64 | 0.232 | 1.1 % | 13.3 |
| INF (no eviction) | 10.3 | 4,530 | 88.7 % | | | | |

Retaining the tier copy after a restore saves writes but the retained copies occupy the 16 GiB tier, so it costs hit rate there (it is free at 64 GiB, section 6). The written bytes are identical by construction to round 2's 1.7 TiB for H0, so the write cost was the thing round 2 left out: it changes the critical path by 0.4 % (34 s of 7,813 s), not the conclusion.

Sensitivity of the reduction (spill-all with backpressure unless noted; lo / hi recompute cost):
| Condition | Arm | reduction lo | reduction hi | restore wait | write util | max backlog |
|---|---|---|---|---|---|---|
| work clock, 6.45 GB/s, FIFO | H0 | 80.5 % | 80.8 % | 34 s | 3.7 % | 0.7 s |
| work clock, 6.45 GB/s, FIFO | S0' | 80.9 % | 81.0 % | 20 s | 2.2 % | 0.7 s |
| work clock, read priority | H0 | 80.6 % | 80.9 % | 0 | 3.7 % | 0.8 s |
| work clock, 1 GB/s writes | H0 | 78.2 % | 79.3 % | 548 s | 21.1 % | 2.0 s |
| work clock, 1 GB/s writes | S0' | 80.0 % | 80.4 % | 239 s | 13.3 % | 2.0 s |
| arrival clock (engine at trace rate), unbounded queue | H0 | **59.0 %** | 70.5 % | 8,599 s | 3.7 % | 18.3 s |
| arrival clock, 2 s backpressure | H0 | 72.7 % | 74.9 % | 1,516 s | 2.9 % | 2.0 s |
| arrival clock, 2 s backpressure | S0' | 80.5 % | 80.8 % | 182 s | 2.1 % | 1.9 s |

Reading: the write bandwidth is never the limit at 6.45 GB/s (3.7 % device utilisation). It only bites when the same burst of evictions is compressed into the arrival clock (H0 evicts 1.43 M blocks, S0' 0.83 M, so S0' also needs the device less).

## 4. Endurance
Budget 600 TB = 545.7 TiB, WAF 1. "busy-hour" = one hour of engine-busy time under this saturated load. Life at duty cycle d = life_busy_hours / d.

| Configuration | TiB / trace | TiB / busy-hour | MB/s while busy | life 24/7 | life 25 % duty | life 10 % duty | life 24/7 at WAF 2 |
|---|---|---|---|---|---|---|---|
| H0 + 16 GiB, spill all | 1.70 | 0.783 | 239 | 29 d | 116 d | 290 d | 15 d |
| S0' + 16 GiB, spill all | 0.99 | 0.464 | 142 | 49 d | 196 d | 490 d | 24 d |
| S0' + 16 GiB, spill all, retained | 0.64 | 0.232 | 71 | 98 d | 391 d | 2.7 y | 49 d |
| S0' + 64 GiB, spill all, retained (write-once) | 0.21 | 0.160 | 49 | 142 d | 569 d | 3.9 y | 71 d |
| H0 + 64 GiB, spill all, retained | 0.21 | 0.157 | 48 | 145 d | 580 d | 4.0 y | 73 d |

An architecture that spills everything it evicts burns a consumer drive in one to four months of saturated serving. That is the number the 80 % rested on and had not charged. The deployable question is therefore the admissible rate, below. Note the load matters: these rates are per busy second of an over-subscribed W1 workload (peak 88-105 live sessions, pressure 2.3-3.0x); a deployment below the crossover (about 23 concurrent 32k sessions) evicts, and therefore spills, far less.

**Admissible spill rate.** Mean write budget for a life L: 600e12 B / L. L = 3 y: **6.34 MB/s** of wall time = 4.8 blocks/s; L = 2 y: 9.5 MB/s; L = 5 y: 3.8 MB/s. Per busy second divide by the duty cycle d. Bandwidth budget (writes <= 10 % of the measured 6.45 GB/s) is 645 MB/s, and 100 MB/s at the pessimistic 1 GB/s: **endurance binds 100-1,000x before bandwidth**. In fraction of evictions (S0', 16 GiB, chain-closed capped spill, section 5): 6 MB/s = **9.4 %**, 12 MB/s = 17 %, 25 MB/s = 31 %, 50 MB/s = 53 %, spill-all with retained copies = 65 %; with a 64 GiB tier the whole unique set is only 21.5 % of evictions (0.21 TiB / trace).

## 5. Selective spill: budgeted second knapsack vs spill-everything vs spill-nothing
The round-2 P* rule (spill when P(reuse) > 0.35-0.73 %) marked 100 % of evictions, so it cannot select. Round 3 compares, at equal hard write budgets (bytes per busy second, 30 s burst, deterministic, integer):
- `cap` = first-come under the cap (P* gate + budget only);
- `sel` = value-ranked: spill the top fraction of eligible evictions by value = P(reuse) x (recompute(depth) - restore), whole histogram bins while they fit and the boundary bin at its remaining fraction (a fractional knapsack on write budget);
- `k` = **chain commit**: a spilled victim commits its parent, which is written when it is evicted regardless of its own score, because a restore needs the whole prefix chain.
S0' arm, reduction of critical path vs H0 (median; spill-nothing = S0' alone = 42.0 %; spill-everything = 80.9 % at 0.99 TiB or 75.2 % at 0.64 TiB retained):

| Tier | Budget (MB/s per busy s) | cap | cap + chain | **sel + chain** | H0 cap + chain | TiB / trace (cap+chain) | MB/s achieved | spilled / evictions |
|---|---|---|---|---|---|---|---|---|
| 16 GiB | 100 | 75.2 % | 75.2 % | 75.2 % | 65.6 % | 0.641 | 71 | 64.9 % |
| 16 GiB | 50 | 69.4 % | 71.5 % | 71.5 % | 60.3 % | 0.520 | 50 | 52.6 % |
| 16 GiB | 25 | 58.6 % | 66.5 % | 66.4 % | 53.0 % | 0.305 | 25 | 30.9 % |
| 16 GiB | 12 | 51.9 % | 61.4 % | 62.2 % | 46.3 % | 0.169 | 12 | 17.1 % |
| 16 GiB | 6 | 47.1 % | 57.3 % | 56.9 % | 39.9 % | 0.093 | 6 | 9.4 % |
| 64 GiB | 100 / 50 | 88.1 % | 88.1 % | 88.1 % | 87.8 % | 0.212 | 49 | 21.5 % |
| 64 GiB | 25 | 78.9 % | 80.1 % | 80.1 % | 79.0 % | 0.183 | 25 | 18.5 % |
| 64 GiB | 12 | 65.1 % | 69.6 % | 69.7 % | 64.9 % | 0.134 | 12 | 13.5 % |
| 64 GiB | 6 | 52.2 % | 60.2 % | 58.7 % | 46.5 % | 0.088 | 6 | 8.9 % |

Per seed, S0' cap + chain at 25 MB/s: 61.6-68.7 % (16 GiB), 77.9-83.9 % (64 GiB); at 6 MB/s: 54.9-59.6 % and 57.8-62.9 %.

What this says, without spin:
- **Selective beats spill-everything per byte, not per millisecond.** At 25 MB/s (31 % of evictions, 0.305 TiB) S0' keeps 24.5 of spill-all's 33.2 points (74 %) for 48 % of its writes (retained case); at 6 MB/s it keeps 15 points (46 %) for 14.5 % of the writes. Versus spill-nothing it adds +15 / +24.5 points. If latency is all that matters spill-all is better; under an endurance budget the budgeted rule is.
- **The value ranking adds nothing over a first-come cap once spills are chain-closed** (66.4 vs 66.5, 62.2 vs 61.4, 56.9 vs 57.3, 80.1 vs 80.1; differences <= 1.5 points, mixed sign). Without chain commit ranking is actually worse than first-come (50.4 % vs 58.6 % at 25 MB/s, 16 GiB), because ranking by value prefers deep blocks whose ancestors are not in the tier, and a lone deep block cannot be restored. **The second knapsack as specified is therefore not supported; chain closure and the cap are what matter.** The scheduler wiring (part B) defaults to the simpler first-come rule (`SpillBudget::ranked = false`).
- **Disclosed post-hoc changes.** I first ran `sel` without chain commit and with a histogram that counted ineligible evictions; `sel` spent under half of its budget and lost to `cap` by 12 points at 25 MB/s. I then (1) restricted the quantile histogram to spill-eligible evictions, (2) added the fractional boundary bin, and (3) added chain commit, and re-ran everything. All tables above are from the final code; the pre-fix runs were not kept. The chain-commit finding is a post-hoc repair found by measuring, not a preregistered arm; it should be re-tested on fresh seeds before it is relied on.
- **Policy matters for endurance even where it does not for latency.** With a tier, S0' vs H0 is +0.4 point at spill-all (80.9 vs 80.5) but writes 42 % fewer bytes (fewer evictions); at budgets S0' + cap beats H0 + cap by 10-17 points on 16 GiB and by 0.3-14 points on 64 GiB (largest at the tightest budgets).

## 6. What to do with the tier (owner decision, not made here)
- The cheapest way to cut written bytes is **capacity + write-once**, not ranking: 64 GiB with retained copies writes 0.21 TiB per trace (0.16 TiB/busy-hour, 142 days at 24/7, 3.9 years at 10 % duty) and reaches the no-eviction floor to within 0.6 point. Free disk on this machine is ~280 GiB; the default `RT_KV_SSD_MAX_BYTES` is 16 GiB. The B1 files are content-addressed and `persist_block` is idempotent, so "retain" is the existing behaviour, but the current write-behind persists every block at creation (every cached block), which is the spill-everything cost, not the evict-selected one.
- For a 3-year / 24/7 budget (6.3 MB/s) the tier adds about 15 points over S0' alone on 16 GiB and about 18 on 64 GiB; at 25 % duty (25 MB/s) about 24 and 38.
- Open before any of this is trusted: snapshot (GDN state) write volume; per-file write cost; recorded-trace calibration; fresh-seed confirmation of the chain-commit repair; a live-engine run (nothing here touches the GPU engine).

## 7. Part B: S0' in the real scheduler (default OFF)
Code: `src/rt/m6_hazard.rs` (pure integer estimator, ranking and spill rule) wired into `src/rt/scheduler.rs`. Evidence label: **COMPONENT-TESTED** (unit tests; the policy itself was only ever measured in the simulator, never on the live engine).
- **Flag.** `SchedulerCore::set_session_policy(Some(SessionPolicyConfig))`; default `None` = exactly today's configured `PagePolicy` (test `m6_flag_off_reproduces_h0_exactly` compares plan digests, eviction log and stats against an untouched core, and the API is inert, including after being switched on and off).
- **No clocks in the core.** The caller supplies `note_session_clock(ms)`, `bind_session(request_id, session)` (before `submit`) and `note_session_done(session, tool_call, end_ms)`; continuation signals (unanswered `tool_call` = near-certain return within seconds, otherwise a thinking session with a 180 s window, tool window 60 s) and P(continue) / mean-residual-life estimates are online integer state, `BTreeMap`-ordered, constants asserted equal to the simulator's.
- **Eviction order.** Victim = largest `min(tau / P(continue), cross-session reuse interval)`, ties by oldest access then page index; unbound or dead-owner blocks go first. Candidates are still the leaf-filtered set, so **leaf-first remains mandatory** (checked: after every request of a pressured workload the cached set is prefix-closed). One victim per iteration, so a parent becomes a candidate only after its last child is gone. B4's superpage governor, prefix-hit admission and the memory split are not touched (no change on those paths; the flag-off test covers it); P0 addressing is unchanged (no page ref or generation is created or reinterpreted, victims go through the same `blocks.forget` / `free_pages` path).
- **Spill wiring to the B1 tier.** With `SessionPolicyConfig { spill: Some(SpillBudget) }` the core stops emitting creation-time `PersistBlock` / `PersistSnapshot` and instead emits them at eviction (`take_spill_io`) for victims the capped, chain-closed rule selects (hard byte budget, P* gate, written-set dedup, parent commit). **Driver contract:** `driver::drain_spills` must run right after `next_step` and before `engine.run` of that plan, because the freed page may be rewritten by the plan itself (wired in the tokio driver; with no sink the queue is dropped). Side effect to know about: with spill gating on, the SurrealDB restart-hydration sink sees only spilled blocks, not every cached block.
- **Not done / honest limits.** `Request` has no session field and nothing in the engine, server or `SsdSink` path calls `bind_session` / `note_session_*` yet, so the flag has no production call site; the live-engine A/B the round-2 report requires has not been run. The value-ranked rule exists (`SpillBudget::ranked`) but is off by default (section 5).
- **Tests (`rt::scheduler::tests::m6_*`, `rt::m6_hazard::tests`).** same inputs -> same eviction log, plans and stats; an open session's tail is protected while its tool call is pending (LRU control evicts it, S0' evicts the thinking session's tail); a finished session's tail ages out at 180 s (LRU control would pick the other one); leaf-first/prefix-closure holds under pressure; flag off reproduces H0 exactly; the spill decision lands as a `PersistBlock` for exactly the evicted victim at eviction and none at creation; the hard budget, written-set dedup and chain-commit-past-the-cap are checked in the module tests.
