# B4 preregistration, revision 3 (A4): c-fix, items d and e

Goal: c-fix (governor fed only measured receipts; one-step band move with cool-down on fragmentation), d (SRPT prefill ordering), e (prefix-hit queue order and memory split). Flags default off, enabled cumulatively in b4_candidate. Current candidate: P99 TBT 54 ms, P99 TTFT at 80% load 120012 ms. Two strikes stop the loop and report.

The replay harness (run_policy, replay_jobs, print_replay, plan_cost_us, Replay, p99) and scripts/ are never modified. No GPU benchmarks. No push, merge, or other worktrees. frontier-loop/ and vendor/ are never committed. Each kept cycle is committed immediately.

```scope
{"allowed_paths": ["src/rt/b4_policy.rs", "src/rt/b4_superpage.rs", "src/rt/scheduler.rs", "src/rt/mod.rs", "README.md"]}
```

```gates
[
 {"name": "tests", "cmd": "bash scripts/frontier/b4_gates.sh tests", "timeout_sec": 1800},
 {"name": "unit", "cmd": "bash scripts/frontier/b4_gates.sh unit", "timeout_sec": 1800},
 {"name": "contract", "cmd": "bash scripts/frontier/b4_gates.sh contract", "timeout_sec": 1800},
 {"name": "items", "cmd": "bash scripts/frontier/b4_gates.sh items", "timeout_sec": 1800},
 {"name": "replay_tbt", "cmd": "bash scripts/frontier/b4_gates.sh replay", "metric": "p99_tbt_ms=([0-9]+)", "direction": "minimize", "min": 54, "timeout_sec": 1800},
 {"name": "replay_ttft", "cmd": "bash scripts/frontier/b4_gates.sh replay", "metric": "p99_ttft80_ms=([0-9]+)", "direction": "minimize", "min": 120012, "timeout_sec": 1800}
]
```

## Hypotheses and falsifiers

c-fix. Feeding the governor only measured receipts through observe_step_receipt(plan_id, measured_us), with a one-step down move and cool-down on fragmentation, keeps the contract gate at >= 4 passing b4_superpage_* tests and leaves replay timing within the 2 ms noise.
- F-c1: fewer than 4 passing b4_superpage_* tests, or any failing test, rejects the cycle.
- F-c2: a wrong plan id is accepted, or the predicted cost changes the governor's k in the synthetic sequence test, rejects the cycle.

d (SRPT among prefills). Ordering prefills by pending tokens ascending lowers P99 TTFT at 80% load.
- Pass: p99_ttft80_ms strictly below 120012 ms, the TTFT guard holds at 50% and 80%, and at least 2 passing b4_srpt_* tests.
- F-d: p99_ttft80_ms is not below 120012 ms, or the guard fails, rejects item d.

e (prefix-hit order and memory split). Ordering waiting requests by exact-prefix hit pages, with preempted requests kept first, does not raise P99 TTFT at 80% above the d-cycle value; memory_split matches the makespan worked example.
- Pass: at least 2 passing b4_prefixhit_* tests, at least 2 passing b4_memsplit_* tests, p99_ttft80_ms not above the d-cycle value, and the guard holds.
- F-e: fewer than 2 tests in either family, a memsplit mismatch (M=3,000,000, F_kv=1000, F_state=500 must give 2,000,000, 1,000,000, 2000), or a TTFT rise above the guard rejects item e.

## Global falsifiers
- G1: any edit to the replay harness or gate scripts rejects the cycle.
- G2: any 2% TTFT guard failure at 50% or 80% load rejects the cycle.
- G3: two consecutive rejected cycles stop the loop and report.

## Arithmetic
Memory split arithmetic is checked with the math-olympiad-unified skill, against makespan Sec. 3.1 Eqs. 5-7 (arXiv 2611.16661, read in the research stage).
