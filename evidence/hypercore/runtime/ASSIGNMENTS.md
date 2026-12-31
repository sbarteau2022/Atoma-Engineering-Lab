# Throughput work that can run independently

Provenance: written in this repository on 2026-12-31 from the M1 step ledger, record, parts and width experiments. These are proposed assignments. Keep the incumbent as the default.

## 1. Bounded writer and digest throughput

Start here. Own `crates/om-drive/src/writer.rs` and a new writer benchmark. The operation queue has four slots. Digest jobs use a separate channel with up to four workers. Measure time blocked per enqueue, queued bytes, worker utilization, hashing time, page copy time and checkpoint drain. Attach plan IDs. Sweep worker count and a fixed byte budget on identical eight-stream workloads. Check whether batching small jobs or reusing buffers reduces the recurring stalls at plans 18 and 19. Look for work moving back into engine wait.

Deliver a comparison with identical receipt bytes, replay, crash recovery, bounded peak memory, and clean shutdown under a stalled writer. Run journal, record_growth and journal_cost. Report delivered tokens/s, p99 step interval and p99 time to first token. Reject wins from dropping state reads, relaxing durability or draining after the timer stops.

## 2. GPU attribution on Metal

Own native timing in `native/rt/rt_mlx_model_executor.cpp` and a separate experiment log. Tag queued work with plan, route generation and actual kernel implementation. Track matrix and recurrence time, GPU idle periods, host waits and transferred bytes where available. Separate warm compilation and retracing from steady decode. Compare depth one and two. Check the tags under cancellation and overlap. Quantify instrumentation overhead with tracing off and on. An unavailable device counter stays unknown.

## 3. Twin QMV comparison

Own offline kernel probes and a proposed identity mapping in `crates/om-engine-ir/src/kernel.rs`. Coordinate tag names with assignment 2. Compare rt_qmv_rows and rt_qmv_rows_few on supported uniform group-64 shapes only. Use 4-bit rows 2, 3, 4 and 8, and 8-bit rows 8. Include negative eligibility tests and exact output, state and replay checks. Compare warm ABBA rounds on the same device with identical prompts and context lengths. Report retraces, switching cost, p99 and whole-run throughput separately. A mismatch vetoes promotion. No live dispatch until recorded identities and rollback exist.

## 4. Mixed arrivals and fairness

Own a new `crates/om-server/tests` load driver. Replay identical open-loop arrivals with 1, 4 and 8 slots, fixed and adaptive widths, interactive requests and long background prefills. Measure enqueue-to-first-token, per-token gaps, completion, queue depth, overtakes, cancellations, timeouts and served tokens/s by class. Include a narrow width with more active sequences than rows. Match output to solo and verify replay. Hold checkpoint cadence and client behavior fixed. Avoid a global width cap based on full-width decode alone.

## Decision rule

Run assignment 1 first on the target machine. Assignments 2 and 4 can proceed independently. Assignment 3 can start offline and needs 2 for integrated attribution. Run measurements exclusively on a given device. Publish raw cells and a paired comparison with uncertainty. Only recommend switching after repeatable end-to-end gain, no tail regression at matched load, and all correctness gates pass. Keep the Linux debug baseline separate from target-hardware evidence.

## 5. Admission under page pressure

Own a separate scheduler policy experiment and tests in `crates/om-sched`. Start with the R22 small-pool reproduction in RESULTS.txt. Compare the existing lane and reuse policies before adding a new policy. Try predicting the next page boundary before admitting another long request. Measure preemptions, discarded tokens, steps and time to first token by request. Cover both arrival orders and the 32-page control. Preserve the overtake limit, per-step token budget, class protections and replay. Reject a policy that reduces preemptions by starving the long request. Use assignment 4 for the final wall-clock comparison.
