# B4 amendments

## A1 (2026-11-29, owner-approved)

Reason 1: the replay was saturated (P99 TTFT about 97 s in both the baseline and the flag runs). It used an uncalibrated toy cost model (2 ms plus one ms per token), so it could not detect SRPT: P99 TTFT was identical with and without the flag, and the schedule digests differed only in order.

Reason 2: the cycle order was wrong. Budget-sized recurrent chunks (item b) were scheduled before the VelServe budget source (item a) they are meant to sit inside.

Changes:
- Replay cost model calibrated to measured engine numbers (owner-supplied): decode step 12.4 ms at 8k context and 14.9 ms at 32k, linear in context between them; prefill 2048-token chunk 1.29 s at context 0 rising linearly to 2.13 s at context 30k (per-token 0.63 to 1.04 ms). Batched decode is assumed to cost one decode step per scheduler step (assumption, documented in the code).
- Arrivals at about 50% and 80% of the serial capacity (not saturated). Capacity is defined as 1 / mean serial service time of the trace.
- Mixed prompt lengths (512 / 2k / 8k / 32k) and mixed output lengths.
- Each replay prints a schedule digest per policy and FAILS if a flag under test yields the same schedule digest as the baseline (flag-not-wired check).
- Cycle order is replaced by: (a) VelServe calibration as an optional budget source; (b) budget-sized recurrent chunks within that budget; (c) superpage band governor; (d) SRPT; (e) prefix-hit ordering and memory split.

Unchanged: no GPU benchmarks; all new behaviour behind flags default off; two strikes stop the campaign; the existing recurrent-align test keeps its original expectation while the chunk flag is off.


## A1b (2026-11-30, owner addressing contract for item (c), binding)

Superpage band governor, contract:
- The block table stays at base-page P0 granularity at all times: one entry per P0 block, each naming a base page.
- A superpage S = 2^k * P0 is only an allocator property: a run of 2^k contiguous base pages handed out together. It is never encoded in the table, and nothing may assume every entry belongs to a full or aligned superpage.
- Mixed tables are valid: superpage runs, fallback base pages after fragmentation, and a partially filled tail superpage.
- Tests required: (1) mixed table after fragmentation fallback; (2) partial tail superpage; (3) resize mid-sequence (blocks already mapped keep their pages); (4) a table walk that resolves every token at P0 granularity regardless of the current k.
- Governor: P0 fixed (hashes, snapshots and the SSD tier stay at P0); S = 2^k * P0 within [S_min, S_max], with S_max a hard config cap; band +-1 around the best observed k; resize only after M consecutive out-of-band windows of N step receipts; one step at a time; cooldown after each change; pool page count fixed; fall back to base pages on fragmentation; pure Rust, deterministic, no clocks in SchedulerCore (receipts passed in).
- All behind flags, default off.

Replay change (A1 follow-up): snapshot_count raised from 64 to 4096 in the replay, because 64 boundary snapshots starved align-mode caching (baseline showed zero prefix hits at 80% load). Gate fix: B4-REPLAY lines are matched anywhere in the line, since the test harness prefixes the first printed line.

## A2 (2026-11-29, owner-approved): page contract frozen, replay gate scored, strikes reset
Page contract in force for every later cycle (frozen here and in docs/RT_BATCHING_TRACKS_DESIGN.md §B4 amendment):
- Base page P0 is fixed at compile/config time; block hashes, recurrent snapshots and SSD-tier keys are defined at P0 and are never invalidated by a superpage change.
- Superpage S = 2^k·P0 with S_max a hard config cap; a superpage is only an allocator property (2^k contiguous base pages handed out together), never encoded in the block table.
- Block table and kernels always address at P0 (one entry per P0 block, kernel PT = P0); table walk and pool lookup never assume full, aligned or contiguous superpages; mixed tables (superpage runs, fragmentation-fallback base pages, partial tail) are valid.
- Governor: Rust control plane, reads step receipts; soft band ±1 k around best observed; resize only after M consecutive out-of-band windows of N steps, one step at a time, with cool-down; pool page count fixed; fall back to base pages on fragmentation.
- Existing sequences keep their layout across a resize; only newly allocated blocks use the new S.
Scoring: replay gate primary metric = candidate P99 TBT at 80% load (minimize, min 96 = baseline, min_delta 2 ms); hard guard = candidate P99 TTFT <= baseline × 1.02 at 50% and 80% load (gate fails otherwise). Candidate = `b4_candidate()` in the scheduler test module = all kept flags enabled; cycles extend only that function; the replay harness is the gate and must not change inside a cycle (reviewers reject any diff to it).
Strikes reset: earlier strikes were scored by an unmeasurable pass/fail regime. Cycles 3 (VelServe budget) and 4 (budget-sized chunks) re-run under this gate and this contract.

## A2b (2026-11-29, owner-approved): A2 scoring applied to the frozen preregistration gates; strikes reset
Cycles 5-6 were scored with the old pass/fail gates because the A2 metric was added only to the goal's gate copy, not to the preregistration stage gates the harness actually uses. Fixed (replay: metric p99_tbt_ms, minimize, min 96, min_delta 2); noise cleared; strikes reset. Cycle 6 code (VelServe budget + budget-sized chunks) is re-submitted unchanged; cycle 5 stays rejected (TTFT guard +3.0% at 50% load).

## A3 (2026-11-29, owner-approved continuation of B4 items c-e)
The B4 goal completed at cycle 7 (items a+b kept, 0a8a2c1; replay P99 TBT 96 -> 54 ms). Prior results archived in frontier-loop/archive/. A new goal covers items c-e on the same worktree with the A2 page contract in force. Gates: tests, unit (as before); contract (new: >= 4 b4_superpage tests exist and pass; fails today, so item c's gain is measurable as fail -> pass, because a superpage change is allocator-only and cannot move the simulated schedule); replay_tbt (metric p99_tbt_ms, minimize, min 54 = current (loop CLI has no min_delta; deterministic replay noise is 0, so any decrease counts); regression beyond noise rejects); replay_ttft (metric p99_ttft80_ms, minimize, min 120012 = current; the 2% TTFT guard inside the replay still fails any cycle).

## A4 (2026-11-29): continuation goal for items d-e plus review fixes for c
Item c kept (4d5a8c0, receipt a7582290...). Coordinator review of c: (R-c1) the governor is fed the scheduler's own predicted step cost, which superpage size cannot change, so its "best band" is not measured; it must take measured step receipts (wall or GPU time per step, passed in by the caller; no clock inside SchedulerCore). (R-c2) fragmented() drops k straight to k_min; the contract allows per-allocation fallback to base pages, but the band move must stay one step with cool-down. New gate `items` (fail today): >= 2 passing tests each for b4_srpt_*, b4_prefixhit_*, b4_memsplit_*. Existing gates unchanged (tests, unit, contract, replay_tbt min 54, replay_ttft min 120012).
