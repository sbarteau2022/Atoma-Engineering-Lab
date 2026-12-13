# B4 design, revision 3 (A4): c-fix, items d and e

Scope: src/rt/b4_policy.rs, src/rt/b4_superpage.rs, src/rt/scheduler.rs, src/rt/mod.rs, README.md. Flags are default off and enabled cumulatively in b4_candidate. The replay harness and gate scripts are never edited.

## c-fix (R-c1, R-c2)

R-c1, measured receipts only. Remove the governor feed from next_step (the predicted chosen cost). Add to SchedulerCore:
- a field last_plan_id: Option<u64>, set in complete_step when a step completes;
- pub fn observe_step_receipt(&mut self, plan_id: u64, measured_us: u64) -> Result<(), SchedError>: errors unless plan_id == last_plan_id; then calls sp_gov.observe(measured_us) once and clears last_plan_id, so a receipt is counted once.
No clock is read inside the core: the caller measures and passes microseconds.

R-c2, band move, not a jump. fragmented() no longer sets k to k_min. Per-allocation fallback to the lowest free base page is kept in take_superpage_pages. The governor records fragmentation as a flag; at the next window close, if fragmented was flagged in that window, k moves one step down (k - 1, clamped to k_min) and starts the cooldown. A window with no fragmentation follows the existing band rule.

Pure tests (names b4_superpage_*): measured receipt sequence drives the band (a synthetic sequence where the best window is at k=2, then fragmentation moves k down one step and cooldown holds it); observe_step_receipt rejects a wrong plan id; predicted cost cannot change k.

## d: SRPT among prefills (flag srpt_prefill)

In next_step, the prefill-phase order is sorted by Seq::pending() ascending with sort_by_key (stable on admission order). The decode phase and preemption victims are unchanged. Tests named b4_srpt_*: shorter pending prefill is scheduled first; ties keep admission order; decode order unchanged.

Falsifier F-d: with flags c and d on, p99_ttft80_ms is not below 120012 ms, or the TTFT guard fails at 50% or 80% load.

## e: prefix-hit order (flag prefix_hit_order) and memory split (pure)

Prefix-hit order: a requeued counter (incremented in preempt, decremented when admit pops the front) marks the preempted prefix of waiting. waiting[requeued..] is stable-sorted by exact-prefix hit pages, descending, FCFS ties. lookup stays pure. Tests named b4_prefixhit_*: higher-hit request admitted first; preempted requests keep the front; no-hit order is FCFS.

Memory split (pure, not wired): memory_split(m, f_kv, f_state) -> Result<(m_kv, m_state, c), CalibError> with m_kv = m*f_kv/(f_kv+f_state) (integer, rounded down), m_state = m - m_kv, c = floor(m/(f_kv+f_state)). Errors on f_kv+f_state == 0 (BadParams). Tests named b4_memsplit_*: worked example M=3,000,000, F_kv=1000, F_state=500 gives 2,000,000, 1,000,000, 2000; zero denominator is rejected.

Falsifier F-e: with c, d and e on, p99_ttft80_ms is not below the d-cycle value, or the TTFT guard fails, or the memory split tests fail.

## Gates
tests (full suite), unit (b4_), contract (>=4 b4_superpage_*), items (>=2 each of b4_srpt_, b4_prefixhit_, b4_memsplit_), replay_tbt (min 54), replay_ttft (min 120012), and the 2% TTFT guard at 50% and 80% load. Order: c-fix, then d, then e; each kept cycle is committed.

## Sources
Research stage sources: arXiv 2611.16661 Sec. 3.1 (read), arXiv 2611.18392 (abstract), arXiv 2309.06180 (abstract).
