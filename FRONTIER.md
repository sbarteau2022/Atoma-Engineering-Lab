# FRONTIER.md

Frontier literature document for the One Mind system (ONE_MIND.md §4.7). One file, grouped by aspect id (§4.0.1). It holds the stage I5 deepdive output defined in ONE_MIND.md §4.0 and §4.7: summaries of other people's work, each with a metadata block, and nothing else. Every claim below is **EXTERNAL**: reported by others, never a result of this system, never cited in ONE_MIND.md §9. Decisions drawn from it are made in ONE_MIND.md §4.6 and §6, not here.

One section per aspect, kept in §4.0.1 order. Each aspect section is written by its own deepdive session. Sections are independent; a session edits only its own section, and a section may be revised only by a later deepdive of the same aspect.

---

## A-SCHED — Request scheduling

Scope (§4.0.1): continuous batching, chunked prefill, admission, preemption, step budgets, prefill and decode disaggregation. Source component: engine `src/rt/scheduler.rs`.

### A-SCHED.0 Deepdive record

**Search scope.** Run 2026-12-12 by Claude (cloud session, claude-fable-5-2). Date window 2025-01 to 2026-12, plus the two 2024 papers the rest are measured against. Sources: arXiv (through web search and page fetch), conference listings where a page stated one, vendor documentation and engineering blogs for shipping systems. Query terms: LLM inference scheduling; continuous batching; chunked prefill; preemption and fairness; SLO and goodput; prefill and decode disaggregation; agentic workload scheduling, KV time-to-live and admission; scheduling under KV memory constraints and makespan; output-length prediction and shortest-job-first; on-device, unified-memory and Apple Silicon serving; hybrid (recurrent plus attention) model serving; Rust inference frameworks; and the arXiv ids already cited inside the source repo (2611.18392, 2611.16661, 2611.10611).

**How sources were read.** 47 sources are summarized below; a further list was found and set aside or not read (A-SCHED.9). Pages were fetched one by one. Long papers came back with roughly the first half verbatim and the rest as an extracted summary; each entry's `read_by` line says which parts were read verbatim, and numbers that came only from an extracted summary are marked "as summarized". Nothing here was reproduced by us. Titles, authors and ids were taken from the fetched pages, not from memory. Where a page did not state a date or version the field says unknown, with the month implied by the arXiv id.

**Current best published method (as of this pass).** There is no single one; the frontier is three results that fit together.

- Step composition: tail-calibrated budgets. VelServe (LIT-A-SCHED-03) sets the per-step token budget from a fitted step-cost model plus a margin taken from the measured tail of the model's own residuals. Two-step lookahead (LIT-A-SCHED-04) and operator-level preemption (LIT-A-SCHED-07) are the published refinements.
- Admission and victim choice under memory pressure, for agents on one node: MARS (LIT-A-SCHED-20), which reports beating Continuum, Autellix and Concur on its own workloads by admitting whole workflows against free KV, shrinking prefill chunks before evicting, and preempting in reverse priority order.
- Capacity: the queueing result of Nie, Si and Zhou (LIT-A-SCHED-34, ICML 2026) gives the sustainable arrival rate under a KV limit in closed form and checks it against vLLM within 10%.

**Best shipping implementation.** On CUDA, vLLM's scheduler (LIT-A-SCHED-41) is the control arm of most papers here. On Apple Silicon, vllm-metal (LIT-A-SCHED-42), which reuses that scheduler over a paged, packed Metal kernel. With a Rust control plane, NVIDIA Dynamo (LIT-A-SCHED-40), which routes and disaggregates but leaves step composition to the engine under it.

**What the literature says, in eight lines.**

1. The step shape is settled: every running decode first, then prefill chunks, inside one budget (Sarathi-Serve). All progress since is in how the budget and the chunk are chosen.
2. Static budgets are obsolete. The budget should come from a fitted cost model with a margin for the unexplained tail. Two independent fits of the same three-term model (prefill tokens, context read, fixed cost) report R² above 0.99.
3. Chunk size should not double as the preemption grain. Yielding between operators lets prefill run in large chunks and still give the device back in milliseconds.
4. Disaggregating prefill from decode is not a general win. It helps when per-token latency is the tight target and the input-to-output ratio is high; it loses on first-token latency, on energy, and on any system with few devices. The one single-device variant (semi-PD) shares memory and splits only compute.
5. For agents, memory decides, not ordering. Under KV pressure, the baseline schedulers in one study spent 37% to 85% of their prefill work rebuilding prefixes they had evicted. The levers are admission at workflow or agent level, retention across tool calls with a deadline, and victim choice.
6. Ordering alone is worth little. Isolated from admission and memory, changing the queue order moved throughput 2% to 13% on small models. Shortest-first has no guarantee once prompt sizes differ, and any order driven by a learned length predictor can be steered by the requester.
7. Strict FCFS admission with last-in preemption, the policy our source has, is the exact target of a published denial-of-service pattern. Bounded skip-ahead and per-lane quotas are the named defences.
8. Hybrid models make chunk boundaries part of cache correctness. Cutting chunks at checkpoint positions, as vLLM's align mode and our source do, inflates prefill steps by 1.44x to 1.86x; an exact replay method removes the cut.

**Where our sources stand against this.** This is input to stage I6, not a decision. Statements about our repos are INHERITED from the source at the commits pinned in `ONE_MIND.md` §4.1 and were read, not re-run.

| Topic | Rust-TS-Tokio-Inference-Engine `src/rt/scheduler.rs` | Frontier position |
|---|---|---|
| Core structure | Synchronous, deterministic state machine (`submit`, `next_step`, `complete_step`), no clock, ordered collections, plan digests; a tokio driver does only I/O; one step in flight | No source in this pass treats replay determinism as a scheduler property. Every adaptive controller here reads wall time. This is the source's distinguishing feature, and it constrains which published controllers can be ported unchanged. |
| Step shape | Decode first, then prefill chunks, within `token_budget` and `max_seqs_per_step` | At the frontier baseline (Sarathi-Serve) |
| Step budget | `StepBudget` weights for decode, prefill and context depth; `b4_policy.rs` ports VelServe's fit, tail margin and N*, fed by caller-measured receipts. Inherited replay result: P99 time between tokens 96 to 54 ms at 80% load. The B4 design records that only VelServe's abstract had been read. | Near the frontier. Missing against the full paper: the infeasibility flag, the token-budget or time-budget mode switch, two-step lookahead. |
| Prefill order | FCFS; SRPT prefill order implemented and falsified in replay, flag off; prefix-hit order implemented, flag off | Consistent with the literature's negative results on ordering (points 6 above). Dynamo's one-line cost adds decode load to the prefix-hit term. |
| Admission | FCFS, head-of-line blocking by design, per request; lazy per-block page assignment | Behind. No workflow or agent-level admission, no window on KV utilization, no skip-ahead, no cap on concurrent partial prefills. Exposed to the pattern in LIT-A-SCHED-27. |
| Preemption | Recompute preemption of the most recently admitted sequence | Behind. The literature shrinks the chunk before evicting, picks victims by priority and restore cost, and chooses swap or recompute by size. The source's SSD tier (inherited: 104 ms restore against 14.5 to 30 s recompute at 32k) makes a size-thresholded spill the obvious missing arm. |
| Sessions and tools | Session hazard policy with tool-call signal and selective spill at eviction (`m6_hazard.rs`), off by default. Inherited: below the session crossover no eviction policy can win. | In the same family as Continuum and SAGA. Missing: a hard time-to-live and a per-tool latency prior. |
| Hybrid models | Align mode: chunks trimmed to page boundaries, recurrent snapshot cached per block; `memory_split` implements the makespan paper's Eq. 5 to 7 but is not wired | Matches vllm-metal and vLLM align mode, which the exact-replay paper measures as the baseline to beat. |
| Priority classes | None | Behind for a personal device: Agent.xpu separates interactive from background work. |
| Disaggregation | None; inherited probe P2 found no overlap from two MLX GPU streams | Consistent with the negative evidence at small scale. |

`atoma-rust-runtime` (at `d31b11f6fe`): a keyword search found no request scheduler; `design/DESIGN.md` names continuous batching as a deliverable. Its free-energy orchestrator and outcome ledger are C-REG material, not A-SCHED.

MetaHackathon `MasterDesignDocument/C12` (at `3a2ceca9f1`): a PROPOSED design, no code. Admission as an integer program (maximize priority-weighted throughput under a memory budget, an in-flight cap of min(16, max connections) and a depth budget), solved greedily by weight per unit memory, plus prefix-aware batching and task-depth-aware ordering. Two notes from this pass. The document calls the greedy solution optimal; for binary admission that holds only for the fractional relaxation, and LIT-A-SCHED-31 proves the heterogeneous-size problem NP-hard. And memory-weighted admission is where the literature has gone (MARS, Concur), so the C12 direction is sound even though its optimality claim is not.

**Candidate inputs to the novelty decision (I6).** Listed in the order this pass would test them; each is a `challenger arm` or `adopt` disposition below.

1. Re-audit the calibrated budget against the full VelServe text (adopt; already the control arm).
2. Exact, cut-free checkpointing for hybrid prefill (LIT-A-SCHED-36).
3. Shrink-before-evict and priority-ordered victims; workflow or agent-level admission window (LIT-A-SCHED-20, LIT-A-SCHED-17).
4. Size-thresholded choice between recompute and spill-to-SSD preemption (LIT-A-SCHED-28).
5. Time-to-live retention across tool calls against the existing hazard order (LIT-A-SCHED-15).
6. A Fill-and-Squeeze trace in the red suite, with bounded skip-ahead as the fix (LIT-A-SCHED-27, LIT-A-SCHED-44).
7. A phase signal exported to the harness and retrieval (LIT-A-SCHED-47); two-class priority (LIT-A-SCHED-46).
8. Wire the KV-to-state memory split and compute the stability bound per trace (LIT-A-SCHED-21, LIT-A-SCHED-34).

One direction is not in any source read: a scheduler whose adaptive controllers (budget calibration, admission window, memory split, retention deadlines) are all pure functions of recorded receipts, so that every scheduling decision replays bit for bit. The source already has the core of it. Whether that is a publishable contribution or only good engineering is for I6 to decide.

### A-SCHED.1 Lineage: the two designs everything since is measured against

These two are outside the 2025 to 2026 window. They are here because nearly every later entry uses one of them as its baseline or its foil.

```text
id            LIT-A-SCHED-01
aspect        A-SCHED
title         Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve
authors       Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, Ramachandran Ramjee
venue         arXiv:2403.02310v3; published at OSDI 2024 per the USENIX listing (the arXiv text itself does not state the venue)
date          first posted unknown (id implies Mar 2024); v3 read
links         https://arxiv.org/abs/2403.02310 ; code https://github.com/microsoft/sarathi-serve (commit unknown)
evidence      peer reviewed
claims        Serving capacity under latency targets: 2.6x over vLLM for Mistral-7B on one A100; up to 3.7x for Yi-34B on two A100; up to 5.6x for Falcon-180B with pipeline parallelism on eight A100. Traces: openchat_sharegpt4 and arxiv_summarization, Poisson arrivals, prompts above 8,192 or 16,384 tokens filtered out.
value_to_us   Defines the step shape our scheduler already has: every running decode first, then prefill chunks, all inside one per-step token budget chosen from the inter-token latency target, so a decode never waits behind a whole prompt. The paper leaves the budget static and names dynamic adjustment as future work, which is the gap the entries in A-SCHED.2 fill.
disposition   baseline (it is our control arm's step shape)
repro         code public; not reproduced by us
conflicts     LIT-A-SCHED-07 (chunk size should not be the preemption unit); LIT-A-SCHED-04 (greedy per-step filling is not optimal)
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first half verbatim
```

```text
id            LIT-A-SCHED-02
aspect        A-SCHED
title         DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving
authors       Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang
venue         arXiv:2401.09670v3 (cs.DC); the version read does not state a venue (commonly cited as OSDI 2024; not verified in this pass)
date          first posted unknown (id implies Jan 2024); v3 dated 2024-06-06
links         https://arxiv.org/abs/2401.09670 ; code https://github.com/LLMServe/DistServe (commit unknown)
evidence      preprint as read
claims        Serves 7.4x more requests or meets 12.6x tighter SLOs than prior systems with over 90% of requests inside latency constraints. Motivating measurement, 13B model on one A100-80GB, 512 in and 64 out: about 1.6 requests/s colocated, 5.6 prefill-only, 10 decode-only. Evaluation as summarized: 4 nodes x 8 A100-80GB, OPT-13B, 66B, 175B.
value_to_us   The origin of prefill and decode disaggregation and of "goodput" (requests per second that meet both latency targets) as the metric. Its own stated limits bound its relevance to us: it needs spare GPUs and fast KV transfer, has no preemption, runs FCFS online, and is "less suited" to a few GPUs.
disposition   baseline (for the disaggregation question only; see A-SCHED.3 for why it is rejected at one device)
repro         code public; not reproduced by us
conflicts     LIT-A-SCHED-10 and LIT-A-SCHED-12 (disaggregation is not uniformly better)
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first half verbatim
```

### A-SCHED.2 Step composition: token budgets, chunk sizing and tail control

```text
id            LIT-A-SCHED-03
aspect        A-SCHED
title         VelServe: Taming Decode Jitters in LLM Inference with Tail-Calibrated Scheduling
authors       Ishaan Datta, Alind Khare, Koushik Kumar Dey, Ratnesh Jamidar, Anand Kumar Singh
venue         arXiv:2611.18392 (version unknown); no venue stated
date          unknown (id implies Nov 2026); stored copy read was dated 2026-12-01
links         https://arxiv.org/abs/2611.18392 ; code promised, no URL given
evidence      preprint
claims        Under a 150 ms per-request P99 time-between-tokens target: 2.4x to 2.9x the SLO goodput of the strongest baseline on Qwen3-8B and DeepSeek-V4-Flash, at least 4.4x on DeepSeek-V2-Lite. One H100, aggregated serving. Mixed Poisson workload (75% prompts 128 to 2k, 20% 8k to 32k, 5% 64k to 120k; outputs 64 to 512). Baselines: vLLM, Sarathi-Serve, SGLang shortest-prompt-first, Medha, Niyama. Disaggregated, 8x RTX PRO 6000 (4 prefill, 4 decode): SLO met for 35% of requests against 15 to 16% for vLLM and Niyama. Starting margin 2.3 ms, rising to about 50 ms under load on Qwen3-8B.
value_to_us   This is the paper our `b4_policy.rs` already implements from (the B4 design records that only the abstract was read at the time). The full text adds what the port is missing. Cost model (Eq. 1): t = a + c_p*p + c_d*b + g*sum(C_i*k_i) + residual, with p prefill tokens, b decodes, and a context term per chunk of C_i tokens at offset k_i. Calibration (Algorithm 1, every 500 iterations, Huber fit on the last 8k): compute residuals; eta = beta*(1-alpha)*(k+1)/mean_output_length; f_min = share of residuals that break the target even at the smallest budget; Q = the residual exceeded by a share eta + f_min of iterations; N* = max N with t_hat(N) + Q <= S_D - delta; if N* hits its floor, flag the target infeasible. Two further parts we do not have: a switch between a plain token budget and a time budget depending on whether cost is context-free, and, under disaggregation, a decode-side gate that admits newly prefilled requests only at shared epochs.
disposition   adopt (already the control arm). Re-audit `b4_policy.rs` against the full Eq. 1 and Algorithm 1 at stage I2; the infeasibility flag and the token/time mode switch are candidates for I7.
repro         code not yet public; not reproduced by us. Our port has unit tests on the fit and N* but no parity receipt against the authors' implementation, because there is none to run.
conflicts     VelServe orders waiting prompts shortest-remaining first. Our inherited B4 replay falsified SRPT prefill ordering on our trace (flag kept off). Different workload and scale, so not a contradiction of the paper, but the ordering half must not be adopted on its authority. LIT-A-SCHED-26 and LIT-A-SCHED-27 show length-ordered queues can be gamed.
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; Eq. 1 and Algorithm 1 read verbatim, evaluation details partly from an extracted summary
```

Value. The useful idea is not the budget, it is where the margin comes from. The step budget is set from a fitted cost model plus a margin taken from the measured tail of the model's own residuals, sized so the expected number of late tokens per request stays inside the miss budget. That makes host stalls and unexplained jitter part of the control law instead of noise. The authors state its limits: calibration lags shifts in the stall distribution, and stalls above about 100 ms cannot be absorbed.

```text
id            LIT-A-SCHED-04
aspect        A-SCHED
title         Beyond Greedy Chunking: SLO-Aware Sliding-Window Scheduling for LLM Inference
authors       Yuansheng Chen, Yue Zhang, Xuan Mo, Weigang Wu, Jialun Li
venue         arXiv:2606.05933v1; no venue stated
date          unknown (id implies Jun 2026); v1 read
links         https://arxiv.org/abs/2606.05933 ; no code
evidence      preprint
claims        Goodput 25% to 111% above Sarathi-EDF and 9.7% to 30% above QoServe (Llama3-8B and Qwen2.5-7B, RTX 3090 with TP2; ShareGPT, arXiv and mixed datasets). Up to 53% lower violation rate than QoServe at high load. Ablation against Sarathi-EDF: the sliding chunker +16.7% throughput, the sorter +5.7%, the batch constructor +5.4%. Latency predictor MAE 2.52 to 2.72 ms, R^2 0.992 to 0.996 across RTX 3090, A6000, A100.
value_to_us   Greedy chunking spends all of the current step's slack on prefill and leaves the next step none. SlidingServe budgets two steps together: bound the current step by the tightest decode slack, bound the next by what that leaves, convert both to token budgets through a latency predictor, and search for the split that minimizes the sum of the two predicted step times. Prefill candidates are sorted by a lexicographic key (deadline feasibility, urgency, remaining tokens). When a request's first-token slack is shorter than a full batch, the batch is rebuilt around that request with a knapsack.
disposition   challenger arm. Two-step lookahead on the chunk size is a pure function of state the core already has and of the fitted cost model, so it can be deterministic. Measure against the calibrated single-step budget.
repro         no code; not reproduced by us
conflicts     LIT-A-SCHED-05 picks the largest chunk that fits before the earliest decode deadline, which is the greedy rule this paper argues against
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; algorithms read verbatim
```

```text
id            LIT-A-SCHED-05
aspect        A-SCHED
title         Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving
authors       Siyu Song, Qi Bai, Jinbo Hao, Kai Li, Chenchen Wang, Jiayu Sun
venue         arXiv:2609.07883 (version unknown); no venue stated
date          2026-09-09 as listed by the aggregator page read
links         https://arxiv.org/abs/2609.07883 (abstract read through an aggregator page, full text not read) ; no code
evidence      preprint
claims        Against the strongest fixed-chunk baseline: goodput +39% on mixed requests and +38% on long-context requests under a 25 ms time-per-output-token objective; 3.3x and 2.4x under a 10 ms objective. Evaluated in an event-driven simulator and an iteration-level GPU runtime. Hardware, models and baselines not given in the abstract.
value_to_us   States the simplest correct adaptive rule and proves it: choose the largest prefill chunk predicted to finish before the earliest active decode deadline, found by a logarithmic search over a monotone cost model. If a decode-only step is feasible and the predictor is accurate, this maximizes immediate prefill progress among choices that keep every next-token deadline.
disposition   baseline. It is the natural reference point between a fixed chunk and two-step lookahead.
repro         unknown; not reproduced by us
conflicts     LIT-A-SCHED-04 (greedy per-step choice is not optimal across steps)
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; abstract only
```

```text
id            LIT-A-SCHED-06
aspect        A-SCHED
title         Fairness-Aware and Latency-Controllable Scheduling for Chunked-Prefill LLM Serving
authors       Haoxin Liu, Jiayi Wang, Yueshen Xu, Rui Li
venue         arXiv:2606.09061 (version unknown); no venue stated
date          unknown (id implies Jun 2026)
links         https://arxiv.org/abs/2606.09061 ; code https://github.com/Charmstok/Chunked_Prefill_Serving and https://github.com/lhx-666-cool/vllm-ascend/tree/aging (commits unknown)
evidence      preprint
claims        Aging order against FCFS on Sarathi-Serve, one RTX 4090, 200 ShareGPT requests, chunk 256: mean end-to-end latency 118.72 s to 106.56 s (10.24%). On two RTX 5090 the gain is small (61.77 s to 60.55 s) and at one low-concurrency setting aging was worse than FCFS. Adaptive prefill concurrency on a 49:1 short-to-long mix: mean end-to-end 143.65 to 111.68 (-22.26%), P90 -24.62%. Latency predictor MAE 1.13 ms on its test set.
value_to_us   Three small controls on a single GPU, at our scale. Aging priority for prefill order, P = alpha*(wait) + beta*(remaining), beta < 0, which is SRPT with a starvation guard. A chunk size chosen from candidates by a latency predictor with an asymmetric penalty (overshoot costs more than undershoot). A cap on how many prefills are active at once, with a minimum chunk, so many long prefills do not each get a sliver.
disposition   idea only. The honest negative rows matter most: gains shrink with larger chunks and reverse at low concurrency, which agrees with our SRPT falsification. The cap on concurrent partial prefills is worth a unit test in our step builder, which currently lets every running prefill take a share.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; core equations verbatim, most results from an extracted summary
```

```text
id            LIT-A-SCHED-07
aspect        A-SCHED
title         FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity to Mitigate Head-of-Line Blocking in LLM Serving
authors       Chia-chi Hsieh, Zan Zong, Xinyang Chen, Jianjiang Li, Jidong Zhai, Lijie Wen
venue         arXiv:2602.16603v1 (cs.DC); no venue stated
date          2026-02-18 (v1, the version read)
links         https://arxiv.org/abs/2602.16603 ; no code
evidence      preprint
claims        Up to 5.6x higher goodput than prior systems and 3.1x tighter SLOs met. As summarized: 4.7x to 5.6x higher request rates than DistServe; operator-level preemption cuts average blocking 3.5x to 4.2x against layer-level, with all observed blocking under 4.5 ms; colocated mode up to 1.6x attainment against vLLM 0.11.2 with 2k chunks. Hardware as summarized: one server with 8x A800-80GB; Llama3-8B, Qwen2.5-14B, Llama3-70B, Qwen3-30B-A3B. Workload: a production trace with four task types.
value_to_us   Separates two things chunked prefill ties together: how often the scheduler can take the GPU back, and how big a unit of prefill work is. A higher-priority arrival sets a flag; the runner checks it at the boundary between operators (projection, attention, MLP halves), finishes the kernel in flight, and suspends. So prefill can run in large efficient chunks and still yield within milliseconds. Scheduling runs only on arrival and completion events, ordered by slack-aware earliest deadline first.
disposition   challenger arm (design-level). Our ABI runs one step plan to completion; a yield point between layer primitives inside a plan is the analogous change, and the layer-primitive dispatch already has the boundaries. It conflicts with nothing in determinism as long as a suspended plan resumes with the same reduction order. Gate on batch invariance (A-DET) first.
repro         no code; not reproduced by us
conflicts     Small-chunk designs (LIT-A-SCHED-01 lineage, LIT-A-SCHED-04, LIT-A-SCHED-05) treat chunk size as the preemption granularity; this paper says that coupling is the problem
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; mechanism verbatim, results mostly from an extracted summary
```

```text
id            LIT-A-SCHED-08
aspect        A-SCHED
title         A Predictive and Synergistic Two-Layer Scheduling Framework for LLM Serving
authors       Yue Zhang, Alex Xi, Yuansheng Chen, Jialun Li, Xuan Mo, WeiGang Wu
venue         arXiv:2509.23384 (version unknown); no venue stated
date          unknown (id implies Sep 2025)
links         https://arxiv.org/abs/2509.23384 ; no code
evidence      preprint
claims        SLO attainment improved 43% on average and throughput up to 3x in long-context and heterogeneous scenarios. As summarized: 8x H100 with Llama3-8B and QwQ-32B against vLLM and Sarathi-Serve; engine layer alone 2.5x average attainment; performance model R^2 0.95 to 0.99; converges from no configuration in about 30 s. States a production deployment.
value_to_us   The engine layer searches batch size and token budget jointly each step against an online-learned saturating throughput model, T(B,S) = t0 + Work(S)/Thr(B,S) + tB*B + tS*S with Thr = Pmax*(1 - exp(-kB*B))*(1 - exp(-kS*S)), and exports its state to a router. The zero-configuration, learn-online stance is the opposite of VelServe's periodic offline-style refit, and its model is nonlinear where VelServe's is linear.
disposition   idea only. A saturating throughput term is a candidate extra feature for our fitted cost model if the linear fit's residuals show curvature in batch size.
repro         no code; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; mechanism verbatim, results from an extracted summary
```

### A-SCHED.3 Prefill and decode: aggregate, disaggregate, or share one device

```text
id            LIT-A-SCHED-09
aspect        A-SCHED
title         semi-PD: Towards Efficient LLM Serving via Phase-Wise Disaggregated Computation and Unified Storage
authors       Ke Hong, Lufang Chen, Zhong Wang, Xiuhong Li, Qiuli Mao, Jianping Ma, Chao Xiong, Guanyu Wu, Buhe Han, Guohao Dai, Yu Wang
venue         arXiv:2504.19867v1 (cs.CL); no venue stated
date          2025-04-28 (v1, the version read)
links         https://arxiv.org/abs/2504.19867 ; no code link on the page
evidence      preprint
claims        Average end-to-end latency per request reduced 1.27x to 2.58x on DeepSeek-series models; 1.55x to 1.72x more requests served within SLOs on Llama-series models against vLLM default, vLLM with chunked prefill, and DistServe. The dynamic controller adds 1.11x over a static 100/100 split. Hardware ranges from one A100-80GB (DeepSeek-V2-Lite) to 8x H200 (DeepSeek-V3). In full disaggregation it measures up to 89.33% of the prefill instance's GPU memory wasted, and KV transfer costing about one token of latency.
value_to_us   The only disaggregation design that makes sense on one device with one memory pool, which is what a Mac is. Prefill and decode are separate workers on the same GPU; compute is divided between them as a percentage pair (through NVIDIA MPS); weights and KV live in one shared region so nothing is copied between phases. A feedback controller moves the compute share toward whichever phase is missing its latency target, with bounded step size and delayed switching. The Metal analogue is two command queues with a governed share.
disposition   challenger arm, conditional. Our inherited probe P2 found two MLX GPU streams gave no overlap (-5.5% and +1.5%), and track B5 already says naive two-stream is falsified. This entry is the published evidence that a governed share can work where the platform offers real partitioning; whether Metal does is an A-KERN and A-MLX question that must be answered before this arm opens.
repro         no code; not reproduced by us
conflicts     Our P2 result (no overlap on Apple GPU with naive streams). The paper's own closest comparison shows most of the gain is from the static split, not the controller.
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; read in full
```

```text
id            LIT-A-SCHED-10
aspect        A-SCHED
title         Prefill-Decode Aggregation or Disaggregation? Unifying Both for Goodput-Optimized LLM Serving
authors       Pengfei Zuo, Chao Wang, Yunkai Liang, Zhou Yu, Zhangyu Chen, Ming-Chang Yang
venue         arXiv:2508.01989v1; no venue stated
date          unknown (id implies Aug 2025); v1 read
links         https://arxiv.org/abs/2508.01989 ; code planned, not released
evidence      preprint
claims        Goodput 9% to 47% above aggregation and 29% to 77% above disaggregation at 90% SLO attainment (Qwen2.5 14B and 32B, ShareGPT and arXiv summarization, one node with 8x A100-80GB, vLLM). Its motivating table: with a relaxed first-token target and a tight per-token target, aggregation attains 7% and disaggregation 98%; with the targets reversed, 97% and 42%; balanced, 16% and 50%.
value_to_us   Settles the framing: neither aggregation nor disaggregation wins in general, and which wins is decided by which latency target is tight. Aggregation is right when time to first token is tight; disaggregation when per-token latency is tight. TaiChi's own answer (instances with large and small chunk sizes, decodes migrating between them under a memory watermark) needs several instances.
disposition   idea only. On one device the transferable part is the rule, expressed through chunk size: a large chunk when first-token latency binds, a small one when per-token latency binds, which is what the calibrated budget in A-SCHED.2 already does continuously.
repro         no code; not reproduced by us
conflicts     LIT-A-SCHED-02 (disaggregation presented as generally better for goodput)
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; read in full
```

```text
id            LIT-A-SCHED-11
aspect        A-SCHED
title         DynaServe: Unified and Elastic Execution for Dynamic Disaggregated LLM Serving
authors       Chaoyi Ruan, Yandong Shi, Yinhe Chen, Yongji Wu, Cheng Li, Dongqi Tian, Jialin Li
venue         arXiv:2504.09285v2; no venue stated
date          unknown (id implies Apr 2025); v2 read
links         https://arxiv.org/abs/2504.09285 ; code promised, not released
evidence      preprint
claims        Serving capacity 1.15x to 3.07x over colocation and 1.09x to 1.67x over disaggregation; goodput up to 1.91x and 1.61x. Two servers with 4x A100-80GB each; Qwen-2.5 14B, 32B, 72B; Azure Code, BurstGPT, arXiv summarization, a reasoning set. Its own table shows plain disaggregation losing to colocation by 44% on a long-prompt, short-output case and 41% on a short-prompt, long-output case. Scheduler overhead 13.7 to 17.5 ms per request.
value_to_us   Each request is split at an arbitrary token position into two parts that may run on different engines, so colocation and disaggregation become two ends of one dial chosen per request. The local batch builder is the part that transfers: all decodes first, then a prefill budget looked up from a profile table keyed on prompt length, context, decode count and time. That is a table-driven version of the fitted cost model.
disposition   idea only (cluster design; needs a length predictor for the split point)
repro         no code; not reproduced by us
conflicts     LIT-A-SCHED-10 describes DynaServe as assuming known output lengths; the paper itself uses predictions
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; read in full
```

```text
id            LIT-A-SCHED-12
aspect        A-SCHED, A-KERN
title         When Does Disaggregation Pay? Simulating Prefill-Decode-Attention-FFN Specialization for Agentic LLM Inference
authors       Przemyslaw Forys, Haoran Wu, Can Xiao, Jiayi Nie, Tony Liu, Rika Antonova, Timothy Jones, Robert Mullins, Wayne Luk, Aaron Zhao, George A. Constantinides
venue         arXiv:2608.03741 (version unknown); no venue stated
date          unknown (id implies Aug 2026)
links         https://arxiv.org/abs/2608.03741 ; code promised on acceptance
evidence      preprint (simulation only; components validated against one 8x B200 server, end-to-end behavior not validated)
claims        Simulated: prefill and decode disaggregation gives up to 1.82x throughput over unified execution on agentic workloads against 1.29x on chat. A four-way split (prefill and decode, each into attention and feed-forward pools) is the most consistent winner on custom accelerators (1.05x to 1.92x across eight models at an input-to-output ratio of 100) but does not pay on GPUs. At input-to-output ratios of 1 or below, no disaggregation is best for every model. The abstract says "up to 75%" and the contributions say "up to 2.06x"; the paper does not reconcile them.
value_to_us   A map of when splitting pays as a function of the input-to-output token ratio: overhead dominates when prefill is small relative to decode, benefit peaks at ratios of roughly 10 to 500, and falls again at 1000. Agent traffic sits in the high-ratio band, which is why agent papers keep finding prefill-side wins.
disposition   idea only. Simulation, and a multi-pool design; keep the ratio map as a way to classify our traces.
repro         no code; not reproduced by us
conflicts     LIT-A-SCHED-13 measures the opposite sign on a small real system
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; read in full
```

```text
id            LIT-A-SCHED-13
aspect        A-SCHED
title         Revisiting Disaggregated Large Language Model Serving for Performance and Energy Implications
authors       Jiaxi Li, Yue Zhu, Eun Kyung Lee, Klara Nahrstedt
venue         arXiv:2601.08833v1 (cs.PF); no venue stated
date          submitted 2025-11-14 (v1, the version read)
links         https://arxiv.org/abs/2601.08833 ; no code
evidence      preprint
claims        A measurement study on vLLM V1 with LMCache, two A100-40GB on one node, Llama-3.2-3B, 16,384 tokens in and 256 out. Disaggregation's benefits "are not guaranteed and depend on the request load and KV transfer mediums." As summarized: the colocated two-GPU setup gives the best time to first token at every batch size tested, and no disaggregated configuration beats colocation on energy. Per-stage GPU frequency scaling does not recover the energy.
value_to_us   The small-system reality check, on a 3B model, at the scale closest to ours among the disaggregation entries. Dedicating a device to each phase doubles per-device load and loses on first-token latency and on energy unless the interconnect is fast.
disposition   baseline (negative evidence). Together with our P2 probe it is the reason A-SCHED does not recommend phase disaggregation at T-M1 or T-MAC.
repro         no code; not reproduced by us
conflicts     LIT-A-SCHED-12, LIT-A-SCHED-02
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; abstract, setup and introduction verbatim, results from an extracted summary
```

```text
id            LIT-A-SCHED-14
aspect        A-SCHED
title         Taming Request Imbalance: SLO-Aware Scheduling for Disaggregated LLM Inference
authors       Qipeng Wang
venue         arXiv:2605.02329 (version unknown); the text prints "Preprint. August 12, 2026."
date          unknown (id implies May 2026)
links         https://arxiv.org/abs/2605.02329 ; no code
evidence      preprint (single author; the text read has unresolved cross-references)
claims        Against DistServe with FCFS prefill and plain decode batching, one server with 8x H200, a 229B MoE model and an 8B vision-language model, on a private 1,000-request trace: first-token attainment up by up to 23.9 points, per-token attainment by up to 27.1 points, end-to-end by up to 33.8 points, median decode throughput 23.6 to 28.1 tokens/s. Motivating measurement: an 8k-token request waits about 29.3 ms per step when batched with a 128k-token request.
value_to_us   One idea worth keeping: decode does not have to run every sequence every step. If a subset's step fits inside the tightest slack and improves throughput, only that subset decodes and the long-context stragglers wait a step. Our step builder always includes every decode. With context lengths differing by 16x in one batch, the straggler cost is real, and our `context_block_weight` already prices it.
disposition   idea only (one mechanism; single-author preprint with a private trace)
repro         no code, private trace; not reproducible as published
conflicts     Departs from the "every decode, every step" rule of LIT-A-SCHED-01
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; read in full
```

### A-SCHED.4 Agent-aware and session-aware scheduling

```text
id            LIT-A-SCHED-15
aspect        A-SCHED, A-PREFIX
title         Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live
authors       Hanchen Li, Qiuyang Mang, Runyuan He, Qizheng Zhang, Huanzhi Mao, Xiaokun Chen, Hangrui Zhou, Alvin Cheung, Joseph Gonzalez, Ion Stoica
venue         arXiv:2511.02230v2 (cs.OS); no venue stated. Search results list versions up to v6; v2 is the one read.
date          first posted unknown (id implies Nov 2025); v2 dated 2025-12-20
links         https://arxiv.org/abs/2511.02230 ; code https://github.com/Hanchenli/vllm-continuum (described as a preview; commit unknown)
evidence      preprint
claims        Delay reduced 1.12x to 3.66x and throughput improved 1.10x to 3.22x on multi-turn agent workloads "across three hardware and model setups"; up to 8.18x delay reduction on real SWE-agent workloads on an internal testbed. Setups as summarized: Llama-3.1-8B on A100 and B200, Llama-3.1-70B on H100 and B200 (TP=4). Workloads: SWE-Bench via mini-swe-agent and BFCL, 100 traces each, Poisson arrivals. Baselines: vLLM, Autellix, InferCept. Per-setup tables were not read verbatim.
value_to_us   Bears directly on the scheduler's session policy (`m6_hazard.rs`, `set_session_policy`, `note_session_done(tool_call)`). When a turn ends in a tool call, the KV is pinned with a time-to-live chosen by weighing reload or re-prefill cost and avoided queueing against the memory held; expiry bounds the damage of a slow tool. Waiting work is ordered program-level FCFS, and under pressure the latest-arriving program is unpinned first. This is the closest published design to our hazard-ordered eviction, and it adds one thing ours lacks: a hard expiry that makes the worst case bounded.
disposition   challenger arm. TTL pinning against our hazard-ordered eviction, on the same agent trace, below and above the session crossover.
repro         code public (preview fork of vLLM); weights are public models; not reproduced by us
conflicts     LIT-A-SCHED-17 argues admission control at agent level, not retention, is the lever; our own inherited M6 round 2 result (no eviction policy can win below 24 sessions at 32k in 15.4 GiB) limits where either can matter
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first third read verbatim, remainder from an extracted summary
```

Value. A tool call is a scheduling signal, not only an end of request. Continuum turns it into a retention decision with an explicit cost model and a deadline. Its stated weak points are also ours to plan for: the benefit assumes the next turn arrives inside the TTL, cold start depends on defaults or tool history, and tool-call parsing is schema specific.

```text
id            LIT-A-SCHED-16
aspect        A-SCHED
title         Autellix: An Efficient Serving Engine for LLM Agents as General Programs
authors       Michael Luo, Xiaoxiang Shi, Colin Cai, Tianjun Zhang, Justin Wong, Yichuan Wang, Chi Wang, Yanping Huang, Zhifeng Chen, Joseph E. Gonzalez, Ion Stoica
venue         arXiv:2502.13965v1 (cs.LG); no venue stated in the version read
date          2025-02-19 (v1, the version read)
links         https://arxiv.org/abs/2502.13965 ; no code link seen
evidence      preprint
claims        Abstract: throughput of programs improved 4x to 15x at the same latency against vLLM. As summarized (not verbatim): up to 8x for single-threaded programs, 5x for LATS, 15x mixed; multi-engine routing up to 1.4x over round robin. Hardware as summarized: one GCP node with 8x A100-80GB; Llama-3.1-8B, 70B, Falcon-180B. Workloads: ShareGPT, BFCL, LATS, mixed, Poisson arrivals. Baselines: vLLM v0.6.1, tuned vLLM, MLFQ.
value_to_us   The scheduling unit becomes the program (a DAG of model calls and tool waits). Priority is the program's cumulative service so far (PLAS, or a critical-path version ATLAS for parallel calls), fed to a multilevel feedback queue with quantum demotion and an anti-starvation promotion. Needs no length prediction and no knowledge of the DAG. Preemption swaps KV between GPU and CPU in batched contiguous transfers.
disposition   idea only. Least-attained-service at program level is a deterministic integer rule that fits `SchedulerCore`, but it only pays with many concurrent programs, and our inherited SRPT falsification says reordering did not help at our scale. Revisit at T-CUDA.
repro         code not found; not reproduced by us
conflicts     LIT-A-SCHED-15 reports beating Autellix by keeping KV rather than by reordering
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first half verbatim, remainder from an extracted summary
```

```text
id            LIT-A-SCHED-17
aspect        A-SCHED
title         Concur: Proactive Agent-Level Admission Control for Efficient Agentic Batch Inference
authors       Qiaoling Chen, Zhisheng Ye, Tian Tang, Peng Sun, Boyu Tian, Guoteng Wang, Shenggui Li, Yonggang Wen, Zhenhua Han, Tianwei Zhang
venue         arXiv:2601.22705v1 (cs.DC); no venue stated (HTML keywords mention ICML)
date          2026-01-30 (v1, the version read)
links         https://arxiv.org/abs/2601.22705 ; no code
evidence      preprint
claims        End-to-end batch latency, Qwen3-32B, 256 agents, 8x H100: SGLang 1480 s, Concur 362 s (4.09x). DeepSeek-V3, 40 agents, 16x H100: 3877 s to 2043 s (1.90x). Cache hit rate at batch 40: SGLang 35.41%, request-level cap 32.21%, Concur 73.36%, HiCache 96.08%. Workload: offline agentic batch inference.
value_to_us   Admission at the level of the agent, not the request. A window of concurrently active agents is grown additively while KV usage is low and cut multiplicatively when usage is high and the hit rate is falling (AIMD). Agents are paused only at the boundary between generation and tool execution, so a paused agent's prefix is not evicted by a newcomer. The failure it removes is "middle-phase thrashing": too many agents admitted, each one's cache evicted while it waits on a tool, each turn re-prefilled. Our scheduler admits per request and FCFS, so it is exposed to exactly this once sessions exceed the crossover.
disposition   challenger arm. An AIMD agent window is a small, deterministic, integer controller driven by counters the core already keeps (`reclaimable_pages`, `prefix_hit_tokens`, `preemptions`).
repro         no code; not reproduced by us
conflicts     LIT-A-SCHED-15 (retention with TTL) attacks the same waste from the other side; the two compose
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first half verbatim, remainder from an extracted summary
```

```text
id            LIT-A-SCHED-18
aspect        A-SCHED, A-PREFIX
title         SAGA: Workflow-Atomic Scheduling for AI Agent Inference on GPU Clusters
authors       Dongxin Guo, Jikun Wu, Siu-Ming Yiu
venue         arXiv:2605.00528 (version unknown); no venue stated
date          unknown (id implies May 2026)
links         https://arxiv.org/abs/2605.00528 ; no code
evidence      preprint
claims        Task completion time reduced 1.64x (geometric mean, p < 0.001) against vLLM v0.15.1 with prefix caching and affinity routing; SWE-bench 1.73x, WebArena 1.55x; GPU memory utilization 1.22x; 99.2% SLO attainment under multi-tenant interference; about 30% lower peak throughput than throughput-optimal batching. Its workflow-aware LRU is within 1.31x of Belady offline. Hardware: 8 nodes x 8 A100-80GB; Llama-3-70B-Instruct. Workloads: SWE-bench Verified (500 tasks), WebArena (812), a BurstGPT-derived multi-tenant mix.
value_to_us   Three single-node ideas inside a cluster paper. A tool-aware TTL set to a percentile (default 95th) of that tool's observed latency, shrunk under memory pressure, capped at 300 s. An eviction score that mixes recency, predicted reuse from the workflow graph, and size. A measured comparison of an online eviction rule against Belady, which is the right yardstick for our `m6_*` simulators. It is also honest about the price: about 30% of peak throughput.
disposition   idea only. Per-tool latency percentile is a better TTL prior than a fixed default and can be computed from receipts. The cluster parts (session affinity, work stealing, migration) are out of scope until there is more than one engine.
repro         no code; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; about half verbatim, remainder from an extracted summary
```

```text
id            LIT-A-SCHED-19
aspect        A-SCHED, A-PREFIX
title         Efficient LLM Serving for Agentic Workflows: A Data Systems Perspective (Extended)
authors       Noppanat Wadlom, Junyi Shen, Yao Lu
venue         arXiv:2603.16104v1 (cs.MA); no venue stated
date          2026-03-17 (v1, the version read)
links         https://arxiv.org/abs/2603.16104 ; code https://github.com/mlsys-io/helium_demo (commit unknown)
evidence      preprint
claims        Abstract: up to 1.56x speedup over state-of-the-art agent serving systems. As summarized (not verbatim): large gains over naive vLLM on microbenchmarks, and on a 19-agent, 88-operator trading workflow 1.34x over KVFlow and 1.49x over LangGraph. Hardware as summarized: two H100 NVL, one model instance each; Qwen3-8B and 14B.
value_to_us   Treats a workflow as a query plan. The DAG is compiled into a templated radix tree of shared static and dynamic prefixes, and a cost-based greedy scheduler orders calls so that calls sharing a prefix run back to back. That is the published form of our flag-off `prefix_hit_order` (waiting queue sorted by exact-prefix hit pages).
disposition   idea only. Supports keeping prefix-hit ordering as a tested option; the stated limit (dynamic control flow breaks the DAG) is the common case for our harness.
repro         demo code public; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first third verbatim, remainder from an extracted summary
```

```text
id            LIT-A-SCHED-20
aspect        A-SCHED, A-PREFIX
title         MARS: Towards High Goodput and Low KV Thrashing in Agent Serving under GPU Memory Constraints
authors       Yifei Wang, Tsun-yu Yang, Hancheng Ye, Yechen Xu, Cong Guo, Chiyue Wei, Qinsi Wang, Dongting Li, Tingjun Chen, Hai "Helen" Li, Danyang Zhuo, Yiran Chen
venue         arXiv:2604.26963 (version unknown); "Preprint. Under review."
date          unknown (id implies Apr 2026); stored copy read was retrieved 2026-11-21
links         https://arxiv.org/abs/2604.26963 ; code https://github.com/Afterglow231/MARS_preview (commit unknown)
evidence      preprint
claims        Mean end-to-end latency speedup of 1.59x to 7.56x over the fastest baseline across two models and three GPU configurations: Qwen3-Coder-30B on one H200 (1.90x to 5.94x over 28 operating points), GPT-OSS-120B on one H100 (1.59x to 7.56x), Qwen3-Coder-30B on four RTX A5000 24 GiB (1.64x to 6.53x). SLO attainment 71% against 7% for the strongest baseline on one workload. In baselines, rebuilding evicted prefixes was 37% to 85% of all prefix tokens processed; MARS nearly removes it. With OpenCode, Codex and OpenHands: workflow completion 1.17x to 1.87x. Baselines: vLLM FCFS, LightLLM, Autellix, InferCept, Continuum, a dynamic Continuum, Concur admission. Workloads built from SWE-bench, GitTaskBench, Terminal-Bench, RepoBench, InfBench; 400 root workflows each.
value_to_us   The closest published match to our setting: one node, one replica, memory is the binding constraint, coding agents are the load. Four mechanisms. (1) Admission of whole workflows from their initial prefix footprint against live free KV blocks, with a guard margin and an AIMD window on KV utilization. (2) Multi-level queues inside the engine: a call drops one level per prefill quantum, jumps to the top level once it is decoding, and ages up one level per 30 s of waiting. (3) When a prefill chunk does not fit, shrink the chunk (down to one KV block) before evicting anything. (4) When memory must be reclaimed, preempt in reverse priority order and requeue the call while its workflow stays admitted. A draining mode handles workflows whose prefix is too large to admit normally.
disposition   challenger arm, and the lead candidate for the published method to beat at T-M1 and T-MAC. Mechanism (3) is a one-branch change to our step builder, which today preempts the most recently admitted sequence when pages are short.
repro         preview code public (about 5,000 lines of Python inside vLLM V1); not reproduced by us
conflicts     Reports beating LIT-A-SCHED-15, LIT-A-SCHED-16 and LIT-A-SCHED-17 on its own workloads; those papers' authors have not, to our knowledge, responded. Its own stated gap: state retention across tool waits is unresolved, which is what Continuum addresses.
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first part verbatim, limitations from an extracted summary
```

Value. MARS names the failure mode precisely: KV thrashing, where admitted work evicts other admitted work's prefixes and most of the GPU's prefill effort goes to rebuilding what it already computed. Its measurement that rebuilds were 37% to 85% of prefix work in its baseline schedulers is the strongest external evidence that admission and victim choice, not step composition, decide agent throughput under memory pressure.

```text
id            LIT-A-SCHED-21
aspect        A-SCHED, A-PREFIX
title         Reducing Batch Makespan for LLM Agent Workloads through Inference-Environment Coordination
authors       Wei Feng, Meiling Chen, Boxiao Chen, Lu Liu, Bin Zi, Libin Ye, Xingyu Lu, Lei Xu, Jun Zhou
venue         arXiv:2611.16661v1 (cs.DC, cs.AI); no venue stated
date          submitted 2026-11-13 (v1, the version read)
links         https://arxiv.org/abs/2611.16661 ; no code
evidence      preprint
claims        Batch makespan (time to finish every trajectory in a batch) reduced 10.4% to 65.0% with evaluation scores unchanged, on BFCL, SWE-bench Multilingual, WideSearch and MCP-Atlas with Ling-3.0-Flash and Ling-3.1-Flash (hybrid models), served by SGLang on H20 GPUs at TP4. Balanced state-to-KV ratios it reports: 0.09 (SWE), 2.26 (BFCL), 0.10 (WideSearch).
value_to_us   This is the "makespan paper" our B4 work cites, and it is the only entry that schedules for hybrid models with recurrent state. Capacity model, section 3.1: split the cache budget M between a KV pool and a recurrent-state pool with ratio r = M_state/M_kv; per-trajectory footprints F_kv and F_state; capacity C = min(M_kv/F_kv, M_state/F_state); balance when both pools hold the same number of trajectories, giving r_bal = F_state/F_kv and C(r_bal) = M/(F_kv + F_state). Our `memory_split` function implements exactly Eq. 5 to 7 and is, per the B4 design, pure and not wired. The other parts: route by trajectory label for cache affinity, reorder the waiting queue toward recently served trajectories, decouple sample admission from tool execution, and order pending tool jobs by arrival band then chain depth, with no length prediction.
disposition   adopt for the memory split (already ported, needs wiring and a gate); idea only for the rest. Makespan is the right metric for our agent batch runs and is already in the engine's metric list.
repro         no code; not reproduced by us. Our port's worked example (M = 3,000,000, F_kv = 1000, F_state = 500 gives 2,000,000 / 1,000,000 / 2000) agrees with Eq. 6 and 7 as read here.
conflicts     The authors state the balanced ratio "may not be optimal in practice" and that the split is fixed during serving and ignores allocator granularity; a governor that moves the split online would go beyond the paper
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; section 3.1 and Eq. 1 to 8 verbatim
```

### A-SCHED.5 Admission, ordering and fairness

```text
id            LIT-A-SCHED-22
aspect        A-SCHED, A-SPEC
title         SLOs-Serve: Optimized Serving of Multi-SLO LLMs
authors       Siyuan Chen, Zhipeng Jia, Samira Khan, Arvind Krishnamurthy, Phillip B. Gibbons
venue         arXiv:2504.08784v1 (cs.DC); no venue stated
date          2025-04-05 (v1, the version read)
links         https://arxiv.org/abs/2504.08784 ; no code
evidence      preprint
claims        Capacity (load per GPU at 90% SLO attainment) improved by a geometric mean of 2.2x over the better of Sarathi-Serve and vLLM and 2.4x over DistServe, across six scenarios (chat, coding, summarization, mixed, tool use, reasoning). One VM with 4x A100-40GB; OPT-7B, 13B, 30B, ToolLlama, a distilled DeepSeek-R1. The body reports somewhat different overall figures (1.76x, 1.94x, 2.6x) than the introduction. Scheduler overhead under 10 ms as summarized.
value_to_us   Admission as a promise. Each request has per-stage targets (first token for prefill, per-token for decode). A dynamic program over requests ordered by prefill deadline decides which to admit so that every admitted request can meet its targets to completion; the rest are declined to a best-effort tier instead of dragging everyone down. Speculation length is chosen per request from its target. Uses a roofline-style performance model fitted by regression.
disposition   idea only. "Admit only what can finish on time, decline the rest loudly" matches our fail-loud rule better than queueing without bound, and a deadline-ordered dynamic program is deterministic. It needs per-request targets, which a local single-user engine mostly does not have; it becomes relevant for the harness running many agent lanes.
repro         no code; not reproduced by us
conflicts     Baselines were given prior knowledge of decode lengths (as summarized), which flatters them less than it flatters length-aware schedulers elsewhere in this section
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; introduction and setup verbatim, results from an extracted summary
```

```text
id            LIT-A-SCHED-23
aspect        A-SCHED
title         Lightweight Scheduling Policies for Continuously Batched LLM Serving Across GPU Architectures
authors       Ashman Mehra, Akshan Agrawal, Aryeh Carmi
venue         arXiv:2610.15899 (version unknown); no venue stated
date          unknown (id implies Oct 2026)
links         https://arxiv.org/abs/2610.15899 ; no code URL recoverable
evidence      preprint
claims        1,152 real-GPU runs: 3 GPUs (L40S, A100, H100) x 6 small models (Qwen3-0.6B, Qwen2.5-1.5B, Qwen3.5-2B, gemma-4-E2B-it, gemma-4-E4B-it, Ministral-3-3B) x 8 ordering policies x 8 ShareGPT-derived workload categories. Against FIFO on L40S, the best policy per model improves mean throughput by 1.7% to 12.8% and P95 latency by up to 14.7% for five of six models. Aging shortest-prompt-first is best or tied on throughput for four models.
value_to_us   An honest effect size for ordering alone, on small models of the class we run locally. With admission, memory and preemption held out, changing only the order of a 16-slot continuous batch is worth single digits to low teens of percent. The oracle shortest-remaining policy had information no real scheduler has, and the authors say so.
disposition   baseline (effect-size prior). It sets the expectation that ordering changes in `SchedulerCore` should be judged against a 2% to 13% band, and it agrees with our inherited SRPT result that reordering is not where the large wins are.
repro         a Python testbench; code location not recoverable from the page; not reproduced by us
conflicts     Large multiples claimed for ordering in other entries come bundled with admission or memory changes; this paper isolates ordering and finds it small
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12
```

```text
id            LIT-A-SCHED-24
aspect        A-SCHED
title         Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions
authors       Haoyu Zheng, Yongqiang Zhang, Fangcheng Fu, Xiaokai Zhou, Hao Luo, Hongchao Zhu, Yuanyuan Zhu, Hao Wang, Xiao Yan, Jiawei Jiang
venue         arXiv:2604.00499v1 (cs.LG); also listed in PMLR volume 306 (proceedings page found by search, not read)
date          2026-04-01 (v1 stamp; the page body also prints "August 24, 2026")
links         https://arxiv.org/abs/2604.00499 ; code mentioned, no URL
evidence      preprint as read (a proceedings listing exists)
claims        Per-token latency reduced 2.31x for online serving and throughput improved 1.42x for offline generation against the best baseline. As summarized: 8x A6000, Llama-3-8B and 70B on vLLM 0.11.1; LMSYS-Chat-1M, ShareGPT, Alpaca; baselines FCFS, a shortest-job-first predictor (SSJF) and learning-to-rank.
value_to_us   The current best form of length-predicted ordering: model each output length as a heavy-tailed distribution (censored log-t from a DeBERTa encoder) and order by an expectation inflated by a tail term, so a request that might be very long is not treated as short. Non-preemptive, with a waiting-time decay against starvation.
disposition   reject for the engine. It needs a second model (a DeBERTa encoder) on the request path, which is outside the model boundary rules and the determinism contract, and see the two attack entries below. Kept as the strongest version of the idea we are declining.
repro         not reproduced by us
conflicts     LIT-A-SCHED-26 (predictions are steerable by the requester); our inherited SRPT falsification
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; abstract and method verbatim, evaluation from an extracted summary
```

```text
id            LIT-A-SCHED-25
aspect        A-SCHED
title         Ranking Before Serving: Low-Latency LLM Serving via Pairwise Learning-to-Rank
authors       Yiheng Tao, Yihe Zhang, Matthew Dearing, Xin Wang, Yuping Fan, Michael E. Papka, Zhiling Lan
venue         arXiv:2510.03243v3 (cs.LG); no venue stated
date          first posted unknown (id implies Oct 2025); v3 dated 2026-06-26
links         https://arxiv.org/abs/2510.03243 ; code https://github.com/SPEAR-UIC/PARS (commit unknown)
evidence      preprint
claims        Latency reduced up to 15.7x against vLLM's default FCFS scheduler (Llama 3.1 8B); in a burst of 2,000 simultaneous requests, up to 7.7x mean and 12.3x P90. Two A100-40GB, vLLM 0.8.5; Alpaca, LMSYS-Chat-1M, MATH-plus, Evol-CodeAlpaca. Throughput is nearly unchanged in the one figure summarized (2.57 to 2.87 requests/s).
value_to_us   Shows that a ranking, not a length estimate, is all a shortest-first queue needs, and that a BERT-size ranker gets close to an oracle. Also states the boundary itself: with long inputs, output-length order is the wrong key, and when lengths are similar there is nothing to gain.
disposition   reject for the engine, same reasons as the entry above. The large multiples are for queueing delay under overload on chat workloads, a regime a local engine with a handful of agent sessions is not in.
repro         code public; not reproduced by us
conflicts     LIT-A-SCHED-23 finds ordering alone worth 2% to 13% when not overloaded
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; method and headline results verbatim
```

```text
id            LIT-A-SCHED-26
aspect        A-SCHED
title         Jumping the Line: Exploiting Length Predictions in LLM Scheduling
authors       Yuyang Dai, Rana Shahout, Mahmood Sharif
venue         arXiv:2610.03430 (version unknown); no venue stated
date          unknown (id implies Oct 2026)
links         https://arxiv.org/abs/2610.03430 ; code https://anonymous.4open.science/r/jil-C2F8 (as summarized)
evidence      preprint
claims        A 20-token adversarial suffix, optimized against the length predictor, cuts predicted output length by up to 83.4%. Requests carrying it complete up to 1.53x faster on average at 16 sequence slots (1.33x at 64), and at 16 slots 43% of benign requests were slower. One B200; Llama-3-8B, Qwen2.5-7B, Mistral-7B, Llama-3.1-70B.
value_to_us   Any queue ordered by a learned prediction over the prompt gives the prompt's author a lever on other users' latency. The paper frames it as a fairness issue, and notes floors and grouping reduce but do not remove the advantage.
disposition   idea only (a threat-model entry). It is a reason to order only by quantities the requester cannot cheaply fake: arrival order, measured service so far, exact prefix-hit pages.
repro         anonymous code link; not reproduced by us
conflicts     LIT-A-SCHED-24, LIT-A-SCHED-25 and the shortest-first half of LIT-A-SCHED-03 do not consider an adversarial requester
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; attack design verbatim, scheduling numbers from an extracted summary
```

```text
id            LIT-A-SCHED-27
aspect        A-SCHED
title         Rethinking Latency Denial-of-Service: Attack the LLM Serving Framework, Not the Model
authors       Tianyi Wang, Huawei Fan, Yuanchao Shu, Peng Cheng, Cong Wang
venue         arXiv:2602.07878 (version unknown); no venue stated
date          unknown (id implies Feb 2026)
links         https://arxiv.org/abs/2602.07878 ; code https://github.com/Phil-Fan/FS-attack (commit unknown)
evidence      preprint
claims        "Fill and Squeeze" degrades time to first token 75x to 742x against benign load and slows per-token time 1.5x to 4x, at 30% to 40% lower attacker cost than prior latency attacks. Examples: Qwen3-8B first token 0.15 s to 11.05 s; Gemma3-12B-it 0.13 s to 97.83 s. 8x L40S, vLLM v0.11.2; also reported on SGLang.
value_to_us   This attack is written against the exact policy our scheduler has. Fill: long-output requests exhaust free KV blocks, and strict FCFS admission with no skip-ahead blocks the head request and everyone behind it. Squeeze: small probes push usage just over the limit so the engine preempts the most recently admitted sequence again and again, paying recompute each time. Ours is FCFS, head-of-line blocking by design, with recompute preemption of the most recently admitted sequence. The authors list what weakens it: per-tenant KV quotas, skip-ahead admission, fair queueing, output buffering, hard length caps.
disposition   adopt as a red-suite test. A Fill-and-Squeeze replay against `SchedulerCore` is a deterministic trace; the gate is bounded preemption count and bounded head-of-line wait. A single local user is not an attacker, but a runaway agent lane produces the same pattern.
repro         code public; not reproduced by us
conflicts     LIT-A-SCHED-33 proves last-in-first-out eviction keeps overflow events bounded under stochastic arrivals; this paper shows an adversary can make each of those events expensive
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; threat model, attack and Table 1 verbatim
```

```text
id            LIT-A-SCHED-28
aspect        A-SCHED, A-PREFIX
title         Mitigating KV Cache Competition to Enhance User Experience in LLM Inference
authors       Haiying Shen, Tanmoy Sen, Masahiro Tanaka
venue         arXiv:2503.13773 (version unknown); no venue stated
date          unknown (id implies Mar 2025)
links         https://arxiv.org/abs/2503.13773 ; code promised after acceptance
evidence      preprint
claims        Up to 3.29x lower tail time-between-tokens and 2.83x lower tail time-to-first-token, 47% and 53% higher attainment of the two targets, and up to 1.58x higher sustainable arrival rate, against vLLM, Sarathi-Serve and two prediction-based schedulers. AWS p4d.24xlarge (8x A100-80GB); OPT-13B on one GPU and OPT-175B on eight; Alpaca, ShareGPT, BookCorpus.
value_to_us   Two preemption rules with numbers. Victim order: loosest latency target first, then longest remaining, then smallest KV held (cheapest to restore). Restore strategy: swap the KV out when it is larger than a profiled crossover length (about 4k tokens in their setup), recompute when it is smaller. Our engine has only recompute; with the SSD tier restoring a 32k prefix in 104 ms against 14.5 to 30 s recompute (inherited), the same crossover logic applies with a different constant.
disposition   challenger arm. A size-thresholded choice between recompute preemption and spill-to-SSD preemption, with the threshold fitted from receipts, measured against recompute-only.
repro         no code; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; mechanism and headline results verbatim
```

### A-SCHED.6 Theory: what is provable about batching under a KV memory limit

```text
id            LIT-A-SCHED-29
aspect        A-SCHED
title         Throughput-Optimal Scheduling Algorithms for LLM Inference and AI Agents
authors       J.G. Dai, Tianze Deng, Yueying Li, Tianyi Peng
venue         arXiv:2504.07347v3 (stat.ML); no venue stated
date          first posted unknown (id implies Apr 2025); v3 dated 2026-05-18, the version read
links         https://arxiv.org/abs/2504.07347 ; no code
evidence      preprint (theory with small experiments)
claims        Proves that any work-conserving policy, one that fills each step to the token budget whenever enough tokens are waiting, achieves maximum throughput, under i.i.d. arrivals and a linear batch-time model, with a bounded-overtaking (K-FCFS) condition. Classifies FasterTransformer, original vLLM, Orca and Sarathi-Serve by this property. For agent workloads: work conservation remains throughput-optimal on DAG and fork-join topologies, but cyclic routing can make a work-conserving policy unstable. Batch-time fit for CodeLlama-34B on one A100: c = 11.28 ms, a = 35.47 ms, b0 = 128.
value_to_us   Gives the stability test for any step builder we write: does it fill the budget when work exists. Our decode-first, then prefill, budget-filling builder is work-conserving; a tail margin (VelServe) or a concurrency cap deliberately gives some of that up for latency, and this paper is the statement of what is being traded. The cyclic-routing warning applies to agent loops that feed their own output back as new requests.
disposition   idea only (a property to assert in tests, not a mechanism)
repro         not applicable; not reproduced by us
conflicts     none; LIT-A-SCHED-34 shows the picture changes once KV memory, which this analysis omits, is the constraint
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first third verbatim, remainder from an extracted summary
```

```text
id            LIT-A-SCHED-30
aspect        A-SCHED
title         Competitive Non-Clairvoyant KV-Cache Scheduling for LLM Inference
authors       Yiding Feng, Zonghan Yang, Yuhao Zhang
venue         arXiv:2601.22996v1 (cs.DS); no venue stated
date          2026-01-30 (v1, the version read)
links         https://arxiv.org/abs/2601.22996 ; no code
evidence      preprint (theory with simulation)
claims        For one GPU with a hard KV budget and unknown output lengths: a geometric-slicing algorithm with competitive ratio at most 61.92 in general and 32 in the large-memory regime, for total flow time. The clairvoyant version has approximation ratio 10.67 (6.75 large-memory), against a prior bound above 9000. Model: all jobs arrive at time zero, identical prompt lengths, kill-and-restart instead of swap.
value_to_us   The first constant-factor guarantee that needs no length prediction. The mechanism is run-to-a-deadline, kill, and restart with a doubled slice, staggering start times so memory peaks do not coincide. Our recompute preemption is the same primitive, so the result says recompute preemption with geometric quanta is not hopeless in the worst case. The constants are large and the model is offline.
disposition   idea only
repro         not applicable; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; abstract and model verbatim, examples from an extracted summary
```

```text
id            LIT-A-SCHED-31
aspect        A-SCHED
title         LLM Serving Optimization with Variable Prefill and Decode Lengths
authors       Meixuan Wang, Yinyu Ye, Zijie Zhou
venue         arXiv:2508.06133v3; no venue stated
date          first posted unknown (id implies Aug 2025); v3 read
links         https://arxiv.org/abs/2508.06133 ; no code
evidence      preprint (theory with simulation)
claims        With prompts of different sizes, shortest-first under a memory budget can be arbitrarily bad, and the problem is NP-hard. Their Sorted-F rule picks the memory-feasible batch minimizing (sum of output lengths) / (batch size squared) and has competitive ratio below 48 when that selection is solved exactly. Experiments are simulated (LLaMA2-70B timing model from Vidur, 2,000 requests).
value_to_us   A second, independent reason not to adopt shortest-first: with heterogeneous prompt sizes it has no guarantee at all. The F score rewards batches that are both short and wide, which is the memory-aware correction to SRPT.
disposition   idea only. Requires output-length knowledge or prediction, which we do not have and which LIT-A-SCHED-26 shows is attackable.
repro         not reproduced by us
conflicts     agrees with our inherited SRPT falsification; disagrees with the shortest-first component of LIT-A-SCHED-03
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; algorithm verbatim, experiments from an extracted summary
```

```text
id            LIT-A-SCHED-32
aspect        A-SCHED
title         Online Scheduling for LLM Inference with KV Cache Constraints
authors       Patrick Jaillet, Jiashuo Jiang, Konstantina Mellou, Marco Molinaro, Chara Podimata, Zijie Zhou
venue         arXiv:2502.07115v4 (cs.LG); no venue stated (v5 exists per search results; v4 read)
date          first posted unknown (id implies Feb 2025); v4 dated 2025-05-20
links         https://arxiv.org/abs/2502.07115 ; no code (uses the Vidur simulator)
evidence      preprint (theory with simulation)
claims        Any deterministic online algorithm has competitive ratio at least order sqrt(n) under adversarial arrivals. Their memory-constrained shortest-first rule (MC-SF) is constant-competitive when all requests arrive together with identical prompt sizes, and within 4 if output lengths are also equal. Simulated: average latency within 1.005 of the hindsight optimum on synthetic batches and 1.047 with Poisson arrivals; on a simulated Llama2-70B worker, 32.1 against 46.5 for a vLLM-like benchmark.
value_to_us   The reference formulation of admission as a memory feasibility check at every future completion time, not just now. Our lazy per-block page assignment admits against present free pages and repairs with preemption; this paper's check is the look-ahead alternative. It assumes output lengths are known on arrival.
disposition   baseline (for the theory); idea only for the engine. `max_new_tokens` is the only length bound we have, and using it is the worst-case reservation our v1 scheduler abandoned.
repro         simulation only; not reproduced by us
conflicts     LIT-A-SCHED-31 shows MC-SF is unboundedly bad with varying prompt sizes
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; theorems verbatim, experiments from an extracted summary
```

```text
id            LIT-A-SCHED-33
aspect        A-SCHED
title         Flow-Controlled Scheduling for LLM Inference with Provable Stability Guarantees
authors       Zhuolun Dong, Junyu Cao
venue         arXiv:2604.11001v1 (cs.LG); no venue stated
date          2026-04-13 (v1, the version read)
links         https://arxiv.org/abs/2604.11001 ; no code
evidence      preprint (theory with simulation)
claims        Necessary condition for stability of any policy with KV budget M: the arrival-weighted memory-time demand, sum over classes of rate * (prompt*output + (output + output^2)/2), must not exceed M. A flow-control policy that limits how many requests of each class enter the active set per step is stable under a matching sufficient condition. For unknown output lengths, a variant admits against a budget and evicts last-in-first-out on overflow, with a bound on expected overflow events. Simulation only (Vidur timing, LMSYS-Chat-1M prompts); the text gives no exact figures.
value_to_us   Two things to keep. The stability condition is a closed-form admission ceiling we can compute from a trace before running anything, in the spirit of the engine's "bound first" rule. And last-in-first-out eviction on overflow is exactly our preemption victim rule (most recently admitted sequence), here with a proof that overflow events stay bounded.
disposition   idea only (a bound to compute in gates; supports the existing victim rule)
repro         simulation only; not reproduced by us
conflicts     LIT-A-SCHED-20 preempts in reverse priority order, not last-in-first-out, and reports large gains on agent workloads; the model here ignores prefill cost and prompt caching, which is where MARS's gains come from
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; model and necessary condition verbatim, the rest from an extracted summary
```

```text
id            LIT-A-SCHED-34
aspect        A-SCHED
title         A Queueing-Theoretic Framework for Stability Analysis of LLM Inference with KV Cache Memory Constraints
authors       Chengyi Nie, Nian Si, Zijie Zhou
venue         ICML 2026 (PMLR 306), as stated on the paper; arXiv:2605.04595v1
date          2026-05-06 (v1, the version read)
links         https://arxiv.org/abs/2605.04595 ; no code
evidence      peer reviewed
claims        For one GPU with KV capacity M tokens, constant step time b, and chunked prefill, the maximum sustainable arrival rate is mu = M / (b * E[g(s,o)]), where g is a request's cumulative memory over its lifetime. Above mu no policy is stable; any work-conserving policy is stable below mu*(1 - delta), delta being the largest single request as a fraction of M. Measured against vLLM v1 with Llama-3-8B on one A100 (M = 131,000 tokens, 512-token chunks): predicted and measured capacity differ by 2.25% to 8.38% across prompt-to-output mixes.
value_to_us   The one result here that is both proved and checked against a real engine on one GPU. Capacity under memory pressure is set by memory-time per request, not by token throughput, and ordering policy does not move the stability boundary. That is a formal version of what our M6 simulators found empirically. The formula is computable from a trace and gives each load test its ceiling before it runs.
disposition   adopt as a gate input (a bound to compute, not a mechanism). Does not cover prefix caching or recurrent state; extending g to count shared prefix pages once is our work to do.
repro         no code; formula not yet checked on our engine
conflicts     LIT-A-SCHED-29 proves throughput optimality of work conservation without the memory constraint; this adds it
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; theorems and Table 1 verbatim
```

```text
id            LIT-A-SCHED-35
aspect        A-SCHED
title         Asymptotic Optimality of c-mu Rule for LLM Inference Scheduling under Memory Constraint
authors       Zhenghao Li, Shengbo Wang, Nian Si
venue         arXiv:2611.04807 (version unknown); no venue stated
date          unknown (id implies Nov 2026); stored copy read was dated 2026-12-08
links         https://arxiv.org/abs/2611.04807 ; code https://github.com/lzhqw/llm-cmu-scheduling (commit unknown)
evidence      preprint
claims        In a fluid limit with fixed KV capacity, serving request classes in decreasing order of holding cost times effective service rate minimizes cumulative holding cost, and for finite workloads minimizes completion time. Step-time model fitted on one H800: 2.264e-5 s per prefill token, 4.108e-8 s per KV token read, 7.794e-3 s fixed, R^2 above 0.9999. As summarized (not verified verbatim): on mixed production traces, mean latency 17.8 s against 19.3 s for the nearest baseline, 20.6 s for MC-SF and 156 s for vLLM FCFS.
value_to_us   The step-time model has the same three terms as VelServe's Eq. 1 (prefill tokens, KV context read, fixed cost) and was fitted independently with an excellent fit, which is corroboration for the cost model our budget calibration relies on. The priority index folds memory into the service rate, so it is a principled replacement for shortest-first when classes and lengths are known.
disposition   idea only. Needs known per-class lengths, like every index policy in this section.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; model and fit verbatim, latency results from an extracted summary
```

### A-SCHED.7 Hybrid models: where recurrent state constrains the scheduler

Models that mix attention with recurrent layers (Mamba, gated DeltaNet) cannot roll a recurrent state back to an arbitrary token. That turns prefix caching into a scheduling constraint: where a prefill chunk ends decides where a reusable state exists. The cache designs themselves belong to A-PREFIX; these entries cover only what they force on the step builder.

```text
id            LIT-A-SCHED-36
aspect        A-SCHED, A-PREFIX
title         FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models
authors       Zekun Wang, Yizhuo Wang
venue         arXiv:2611.26020 (version unknown); no venue stated
date          unknown (id implies Nov 2026); stored copy read was dated 2026-12-01
links         https://arxiv.org/abs/2611.26020 ; no code
evidence      preprint
claims        Against vLLM align mode, Marconi, SPC, fixed 1024-token checkpoints and a reimplemented approximate replay: median time to first token lower by 16% to 89%; capacity at 80% SLO attainment up to 1.73x; goodput up to 4.26x. Replaying the recurrence alone is 6x to 37x cheaper per token than recomputing the span; 1 to 3 ms of GPU work per checkpoint. Cutting chunks at checkpoint positions, with identical checkpoints and tokens, inflates the number of prefill steps by 1.44x to 1.86x on ShareGPT, SWE-agent and tree-of-thought traces. One A800-80GB, vLLM 0.30.0, 2048-token chunk budget; Qwen3.5-9B and Falcon-H1-7B.
value_to_us   Our scheduler uses the design this paper measures as its baseline. In align mode a prefill chunk is trimmed to end on a page boundary so the recurrent snapshot there can be cached (`next_step`, the `align` branch), and the trimmed tail becomes an extra step. FrontierReplay removes the cut: run the chunk whole, log each recurrent layer's inputs over the span, then in the same scheduler step run a kernel that applies only the recurrence (no attention, no MLP) to materialize exact checkpoints at chosen positions. Exact, so it is compatible with a bitwise gate, unlike approximate replay.
disposition   challenger arm, high priority. It attacks a cost we pay on every hybrid prefill, it is exact, and the measurement it needs (steps per prefill with and without the cut, on our trace) is cheap. The kernel half belongs to A-ATTN and A-KERN.
repro         no code; not reproduced by us
conflicts     LIT-A-SCHED-37 trades exactness for storage; this paper reports up to a 17% accuracy drop for that approach on long contexts
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; abstract, mechanism and cost table verbatim
```

```text
id            LIT-A-SCHED-37
aspect        A-PREFIX, A-SCHED
title         Just Let Linear States Forget the Distant Past: Prefix Caching via SuffixReplay for Hybrid LLMs
authors       Yirui Liu, Yuxin Jin, Yafei Huang, Ruoling Qi, Jian Chen, Jiawei Shao, Xuaner Wu, Penghang Liu, Xuelong Li
venue         arXiv:2609.33477 (version unknown); no venue stated
date          unknown (id implies Sep 2026)
links         https://arxiv.org/abs/2609.33477 ; no code
evidence      preprint
claims        Against SGLang's native hybrid prefix cache on one H800-80GB: median time to first token lower by 15% to 70% on branching workloads; 2.3x to 4.3x throughput when the working set exceeds GPU memory; storage 0.36x to 0.51x; quality 91.4% to 100% of full prefill on LongBench and RULER (OLMo-Hybrid-7B, Qwen3.5-4B, Qwen3.6-27B-FP8).
value_to_us   Removes checkpoints entirely by rebuilding a recurrent state from the last few percent of stored layer inputs, relying on the state forgetting distant context. No chunk-boundary constraint on the scheduler at all, but the rebuilt state is approximate.
disposition   reject for the default path (not exact; fails design commitment 3 in ONE_MIND 3.4). Eligible only as an opt-in lossy path behind a preregistered tolerance.
repro         no code; not reproduced by us
conflicts     LIT-A-SCHED-36
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; abstract and design verbatim
```

```text
id            LIT-A-SCHED-38
aspect        A-PREFIX, A-SCHED
title         HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads
authors       Zaifeng Pan, Lucas Wang, Xinwei Qiang, Yanbo Zhou, Chang Chen, Zhengding Hu, Yue Guan, Yufei Ding
venue         arXiv:2610.41508 (version unknown); "Preprint."
date          unknown (id implies Oct 2026)
links         https://arxiv.org/abs/2610.41508 ; no code
evidence      preprint
claims        Up to 5.73x and 5.44x lower P99 time to first token than vLLM with Marconi and SGLang with HiCache, on two agent session traces (3,784 requests from 125 sessions; 4,791 from 68), up to 24 live sessions. One H100-80GB, Qwen3.5-9B, 96 GiB host memory, 150 GiB disk. Recovers 85% to 87% of the reusable tokens an unlimited cache would. Swapping its eviction for LRU raises mean time to first token 37%; swapping its checkpoint placement for align or fixed interval raises it 9% to 10%. Checkpoint restore about 0.8 ms from host memory and 10.9 ms from SSD; a 32k KV prefix 16.8 ms from host and 231.5 ms from SSD.
value_to_us   Chooses the checkpoint interval per segment by minimizing expected recompute plus storage, and puts fixed-size recurrent checkpoints on SSD while KV stays in GPU and host memory, because a checkpoint restores in constant time and KV does not. Its 24-session, single-GPU, agent-trace setting is ours. The ablation says eviction policy matters about four times more than checkpoint placement.
disposition   challenger arm for A-PREFIX; recorded here because the checkpoint interval is set by the scheduler's chunking.
repro         no code; not reproduced by us
conflicts     Our inherited M6 round 2 finding says no eviction policy can win below the session crossover; HiState's 37% LRU penalty was measured above its crossover. The two are consistent only if the crossover is located first.
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; abstract, design and main results verbatim
```

```text
id            LIT-A-SCHED-39
aspect        A-SCHED, A-PREFIX, A-SPEC
title         Hybrid Models Meet SGLang: More than Full Attention
authors       SGLang Team (acknowledges Yi Zhang, Biao He, Binyao Jiang, Ke Bao, Qingquan Song, Hanming Lu, Shangming Cai, Zhangheng Huang, Sicheng Pan, Baizhou Zhang)
venue         PyTorch blog
date          2025-12-03
links         https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/
evidence      technical report (engineering blog)
claims        Speculative decoding on Qwen3-Next-80B-A3B-FP8 at batch size 1: 257.20 tokens/s with a 2-token window, 306.94 with 3, 324.57 with a 4-token window and top-k 4. Prefix-cache results are a chart with no numbers in text. SGLang v0.5.5, H200.
value_to_us   The shipping reference for how a production engine schedules a hybrid model: separate fixed-size pools for recurrent state (per request) and KV (per token) with a configured ratio, later made elastic; a radix cache whose match returns the deepest node that holds a recurrent state; snapshots taken at chunked-prefill and decode boundaries; one state slot per draft token under speculation, with the last accepted slot promoted. The two-pool split is the mechanism the makespan paper's capacity model sizes.
disposition   baseline (design reference for the memory split and for speculation with recurrent state)
repro         code public in SGLang; not run by us
conflicts     none
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12
```

### A-SCHED.8 Shipping implementations and local, unified-memory serving

```text
id            LIT-A-SCHED-40
aspect        A-SCHED, A-PREFIX
title         NVIDIA Dynamo documentation: High Level Architecture; Router Guide; Disaggregated Serving (v0.9.0)
authors       NVIDIA (no individual authors listed)
venue         product documentation, docs.nvidia.com/dynamo, version header v0.9.0 (canonical tags point at v1.x pages)
date          read live 2026-12-12; publication date unknown
links         https://docs.nvidia.com/dynamo/v-0-9-0/design-docs/overall-architecture ; router-guide and disaggregated-serving pages under the same version
evidence      technical report (vendor documentation)
claims        "Built in Rust for performance and in Python for extensibility"; which components are Rust is not stated on the pages read. KV-aware routing picks the worker with the lowest cost = overlap_score_weight * prefill_blocks + decode_blocks, where prefill blocks are the tokens still to prefill on that worker given its cached blocks, and decode blocks estimate its active load. Default weight 1.0; higher favors time to first token over inter-token latency; optional softmax sampling by temperature (default 0). A prefill router is created automatically when prefill workers register; KV moves between engines through NIXL. No per-request rule for when to disaggregate is given. No benchmark numbers on the pages read.
value_to_us   The best-documented shipping system with a Rust control plane over C++ and Python engines, which is our split. The router cost is one line and transfers to a single node unchanged as an admission-order score: prefill work still owed after cache hits, plus decode load. Our flag-off `prefix_hit_order` sorts on the first term only.
disposition   baseline (architecture reference). Not a single-node scheduler; it delegates step composition to the engine underneath.
repro         code public (github.com/ai-dynamo/dynamo, not read in this pass); not run by us
conflicts     none
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12
```

```text
id            LIT-A-SCHED-41
aspect        A-SCHED
title         vLLM API documentation: vllm.config.scheduler (v0.11.1) and vllm.core.scheduler (v0.10.2)
authors       vLLM project
venue         product documentation, docs.vllm.ai
date          stored copies dated 2026-11-23 and 2026-10-10
links         https://docs.vllm.ai/en/v0.11.1/api/vllm/config/scheduler/ ; https://docs.vllm.ai/en/v0.10.2/api/vllm/core/scheduler.html
evidence      code only (API reference; only the symbol index was retrievable, not descriptions or defaults)
claims        The scheduler configuration exposes: policy, max_num_batched_tokens, max_num_seqs, enable_chunked_prefill, max_num_partial_prefills, max_long_partial_prefills, long_prefill_token_threshold, async_scheduling, num_lookahead_slots, scheduler_cls. The older core scheduler lists a PreemptionMode with RECOMPUTE and SWAP, running, waiting and swapped queues, and partial-prefill accounting. Defaults and policy values were not readable in this pass and are not asserted here.
value_to_us   vLLM is the control arm of most papers in this section and the upstream of vllm-metal, the local baseline in ONE_MIND 7.1. The knob list is the de facto interface a competitive scheduler is compared through: a per-step token budget, a sequence cap, a cap on concurrent partial prefills with a separate cap for long ones, and a pluggable scheduler class. Our `SchedulerConfig` has the first two and `prefill_chunk`; it has no cap on concurrent partial prefills.
disposition   baseline. Stage I5 for A-MLX should read the v1 scheduler source at a pinned commit; this entry is an index, not an audit.
repro         code public; not run by us in this pass
conflicts     none
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; symbol index only
```

```text
id            LIT-A-SCHED-42
aspect        A-SCHED, A-MLX
title         Announcing vllm-metal: Concurrent Serving on Apple Silicon
authors       Ranran Haoran Zhang, Lik Xun Yuan, Chao Ju Chen, Eric Curtin, Michael Goin
venue         vLLM project blog
date          2026-09-22
links         https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0 ; versions benchmarked: vllm-metal 0.28.0.dev20260901062632 on vLLM 0.28.0, llama.cpp 0eadefeb, oMLX dc312e6e
evidence      technical report (vendor blog; most comparisons are figures without values)
claims        Eight requests totalling about 6,000 prompt tokens, Qwen3.6-35B-A3B 4-bit (hardware not stated): equal-length batch 3.87 s against mlx_lm 4.52 s, llama.cpp 5.29 s, oMLX 7.32 s; with one long and seven short prompts, 3.64 s against mlx_lm 10.99 s (padding cost), llama.cpp 5.33 s, oMLX 7.22 s. Batched multi-token prediction on Gemma 4 E4B: output tokens/s +20% at one stream, 0% at 8, +9% at 16. On the SiliconBench agent split (M5 Pro, 64 GB), lowest first-token and end-to-end latency for Qwen3.8-27B at 2 and 4 streams; oMLX with an SSD cache leads at one stream.
value_to_us   The shipping scheduler to beat on Apple Silicon and the local baseline named in ONE_MIND 7.1. It reuses upstream vLLM's scheduler and paged KV, packs all scheduled query tokens into one ragged tensor so prefill and decode share one forward pass (no padding), admits by KV pool ("requests that do not fit in the KV pool wait"), sizes the pool after a warmup pass that accounts for weights and activations, and caps MLX's buffer cache. Its align mode for hybrid models saves recurrent state at KV block boundaries; it is experimental and cannot be combined with speculative decoding. Our engine's packed ragged forward (track B3) and align mode follow the same design.
disposition   baseline. The two restrictions it states are openings: exact hybrid prefix reuse without chunk cuts (LIT-A-SCHED-36) and speculation together with recurrent-state caching.
repro         code public; ONE_MIND 7.1 plans to run it as a baseline; not run in this pass
conflicts     LIT-A-SCHED-45 reports beating vllm-metal on single-stream tokens/s on a different machine and build
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12
```

```text
id            LIT-A-SCHED-43
aspect        A-MLX, A-SCHED
title         SiliconBench: Speed, Memory, and Fidelity for LLM Serving on Unified-Memory Desktops
authors       Ranran Haoran Zhang, Aysa Xuemo Fan, David Munhá Correia, Alex Cheema, Rui Zhang
venue         arXiv:2609.19169v1 (cs.AR); "Preprint"
date          2026-09-12 (v1, the version read)
links         https://arxiv.org/abs/2609.19169 ; code https://github.com/WindChimeRan/SiliconBench (commit unknown)
evidence      preprint (benchmark)
claims        M5 Pro, 64 GB, Qwen3-0.6B, 100 prompts per split. From 1 to 16 concurrent streams, vllm-metal chat throughput scales 3.65x and agent throughput 2.71x; Hugging Face transformers scales 1.23x; on a CUDA reference (DGX Spark) vLLM and SGLang scale 4.3x to 7.7x. At 16 agent streams: vllm-metal first token 219 ms with rising throughput; SGLang 655 ms with throughput falling from 80.6 to 45.3 tokens/s; mlx_lm completes 2 of 100; mistral.rs crashes, and at 8 streams used 59.3 GB while completing 13 of 100. Padded batching on a 32 GB M1 Pro suffers a 2.5x slowdown from memory compression.
value_to_us   The benchmark for our tier. It audits engines by three scheduler-visible choices: packed or padded queries, paged or contiguous KV, and mixed or separate prefill and decode passes, and shows that engines declaring the same features scale very differently. Its warning for us: "explicit memory budgets do not guarantee memory headroom" on unified memory, and a Rust engine (mistral.rs) is among the failures. On an 8 GB M1 the memory-compression cliff arrives far earlier than in any of its measurements.
disposition   adopt as a benchmark candidate for PR-INF-1 (agent split, concurrency sweep, memory telemetry). The roster stays "candidate" until the frontier server audit arrives (ONE_MIND 4.5).
repro         code public; not run by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first half verbatim, remainder from an extracted summary
```

```text
id            LIT-A-SCHED-44
aspect        A-SCHED, A-PREFIX, A-SPEC
title         JustFit: Just-in-Time State Management for Local LLM Serving
authors       Yuhua Chen
venue         arXiv:2609.17475 (version unknown); no venue stated
date          unknown (id implies Sep 2026)
links         https://arxiv.org/abs/2609.17475 ; a reproduction kit is named (v4) but no URL was recoverable
evidence      preprint (single author, single machine; baseline is a historical mlx-vlm snapshot)
claims        MacBook with M4 Pro, 24 GiB, Qwen3.8-27B in MXFP4. One request at the full 256k window: 5.986 tokens/s, peak about 20.4 GiB. Two requests occupying 320k token slots: 9.735 tokens/s aggregate, peak under a 21,000 MiB guard. Four streams (one 128k plus three 8k): 22.570 tokens/s aggregate, peak 18.9 GiB. An image request admitted during a 196k-token text request finished in 21.6 s with a worst text-stream gap of 1.177 s. The paper itself says its 10.67x headline is not a like-for-like gain.
value_to_us   A complete local scheduler described at the level of constants, on a machine class near ours. Four lanes. Admission needs a free lane and a paged-KV reservation of ceil((prompt + min(output, 8192)) / 256) pages, with shared prefixes reference-counted. A blocked request can be overtaken at most eight times (bounded skip-ahead). With decoders active the cadence is four batched decode steps then at most 64 prefill tokens; with none, 256-token chunks. A lone request runs speculatively and switches to batched decoding when a peer arrives, keeping its state. Under memory pressure it steps down to 4-bit KV, then terminates requests past their output guarantee, largest surplus first.
disposition   idea only, three items worth testing: bounded skip-ahead (the fix our FCFS head-of-line rule lacks, and a defence named in LIT-A-SCHED-27); a fixed decode-to-prefill cadence as a simpler control arm for the calibrated budget; and switching between speculative single-stream and batched modes on arrival of a peer, which is the A-SPEC interaction our plan has not specified.
repro         kit named, location unknown; not reproduced by us
conflicts     Terminating requests under pressure is the opposite of our recompute preemption, which never drops work
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first half verbatim, remainder from an extracted summary
```

```text
id            LIT-A-SCHED-45
aspect        A-MLX, A-SCHED
title         Native LLM and MLLM Inference at Scale on Apple Silicon
authors       Wayner Barrios
venue         arXiv:2601.19139v2 (cs.LG); no venue stated
date          first posted unknown (id implies Jan 2026); v2 dated 2026-01-29
links         https://arxiv.org/abs/2601.19139 ; code https://github.com/waybarrios/vllm-mlx (commit unknown)
evidence      preprint (single author, single machine)
claims        M4 Max, 128 GB, 4-bit models: 21% to 87% higher single-stream throughput than llama.cpp from Qwen3-0.6B to Nemotron-30B (for example 525.5 against 281.5 tokens/s on Qwen3-0.6B, with vllm-metal at 365.8). At 16 concurrent requests the abstract says 4.3x aggregate throughput while the body gives 3.7x (0.6B), 2.9x (4B) and 2.6x (8B). Text prefix cache cuts first token from 245 ms to 42 ms on a 512-token prefix.
value_to_us   The simplest continuous batching that exists: at each token boundary admit while below a batch cap, generate one token per active request, drop finished ones. No chunked prefill, no preemption, admission by count only. Its scaling falling from 3.7x to 2.6x as the model grows is attributed to memory bandwidth saturation, which is the ceiling our own bound-first analysis predicts.
disposition   baseline (the floor: what a scheduler with no policy achieves on Apple Silicon)
repro         code public; not run by us
conflicts     Its abstract and body disagree on the concurrency figure
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12
```

```text
id            LIT-A-SCHED-46
aspect        A-SCHED, C-HAR
title         Agent.xpu: Efficient Scheduling of Agentic LLM Workloads on Heterogeneous SoC
authors       Xinming Wei, Jiahao Zhang, Haoran Li, Jiayu Chen, Haoning Guan, Rui Qu, Maoliang Li, Xiang Chen, Guojie Luo
venue         arXiv:2506.24045v2 (cs.DC); no venue stated
date          first posted unknown (id implies Jun 2025); v2 dated 2026-01-06
links         https://arxiv.org/abs/2506.24045 ; no code
evidence      preprint
claims        On an Intel Core Ultra laptop-class SoC (CPU, integrated GPU and NPU sharing memory) with Llama-3.2-3B and Llama-3.1-8B: latency of user-facing requests reduced by at least 91% and background throughput improved 1.2x to 4.9x against OpenVINO on the GPU, llama.cpp on the CPU and a serial NPU-then-GPU pipeline; energy 26.8% lower than GPU-only serving.
value_to_us   Two request classes on one personal device: reactive (a person is waiting) and proactive (background agent work). Reactive requests preempt at fine grain with copy-free switching because all state is in shared memory; a table of phase, layer and KV position per request lets a preempted request resume without recompute. Batching admits every reactive request and lets a few proactive ones ride along. Its measurements on shared memory match ours: prefill gains little from batching because it saturates compute, and memory-bound work on two accelerators at once interferes.
disposition   challenger arm for the harness-facing interface: a two-class priority (interactive over background lanes) with resume-without-recompute, which our scheduler cannot express today because it has no priority field and preempts by recompute.
repro         no code; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; first half verbatim, remainder from an extracted summary
```

```text
id            LIT-A-SCHED-47
aspect        A-SCHED, B-RET, A-MLX
title         PhaseGate: Phase-Aware CPU Retrieval Scheduling for On-Device LLMs on Unified Memory
authors       Seoyoon Yum, Sehoon Kim
venue         arXiv:2610.04537 (version unknown); listed in the NeurIPS 2026 virtual site per search results (listing not read)
date          unknown (id implies Oct 2026)
links         https://arxiv.org/abs/2610.04537 ; code https://github.com/SeoyoonYum/PhaseGate (commit unknown)
evidence      preprint as read
claims        Base M4 Mac mini, 16 GB, Qwen2.5-1.5B 4-bit on MLX, with a vector index searched on the CPU. Four concurrent CPU search workers raise P95 time per output token by 60% to 61% but P95 time to first token by only 5.7% to 6.9%. Allowing four searches during prefill and one during decode gives 2.0x the retrieval throughput of a fixed cap of one while staying inside a 1.25x latency budget (7 of 7 held-out runs); a phase-blind gate with the same caps fails 0 of 7. Byte rate is a poor proxy: a 2.4 GB/s random gather hurt decode about as much as a 51 GB/s sequential scan.
value_to_us   On unified memory the model's phase is a scheduling signal for everything else on the machine. Decode is memory-bandwidth bound and fragile to CPU memory traffic; prefill is not. Our engine sits beside a store, a retriever and a harness on one small machine, and the scheduler is the only component that knows the phase. Exporting "prefill or decode" from each step plan lets the harness gate its own memory-heavy work.
disposition   challenger arm (cross-pillar): a phase signal from `SchedulerCore` to the harness and retrieval, with per-phase concurrency caps. Small to build and measured on hardware one step above T-M1.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-fable-5-2, 2026-12-12; read in full
```

### A-SCHED.9 Found and set aside, or not read

Found by the searches in A-SCHED.0. Listed so a later pass does not repeat the triage. Titles are as returned by the search or the page; none of these is summarized or relied on above.

| Source | Status | Reason |
|---|---|---|
| Astrolabe: Balancing Load in LLM Serving with Randomized Prediction-Guided Scheduling, arXiv:2508.03611 (SYSTOR '26) | read, set aside | Cluster dispatch across instances; no single-engine mechanism. Relevant only once there is more than one engine. |
| Adaptively Robust LLM Inference Optimization under Prediction Uncertainty, arXiv:2508.14544v1 | read, set aside | Theory for interval length predictions with cancel-and-restart; covered for our purposes by the non-clairvoyant result. |
| FastSwitch: Optimizing Context Switching Efficiency in Fairness-aware LLM Serving, arXiv:2411.18424 | read, set aside | 2024 swap mechanics (block groups, async swap-in). The swap-or-recompute decision it lacks is in the CacheOPT entry. Hand to A-PREFIX. |
| Queueing-Aware Optimization of Reasoning Tokens for Accuracy-Latency Trade-offs in LLM Servers, arXiv:2601.10274 | read, set aside | Sets reasoning-token budgets per task type; a C-REG topic, not request scheduling. |
| Agent Memory Below the Prompt: Persistent Q4 KV Cache for Multi-Agent LLM Inference on Edge Devices, arXiv:2603.04428v1 | read, set aside | KV persistence and quantization on an M4 Pro; hand to A-PREFIX. Its scheduler is a single thread alternating 512-token prefill chunks with batched decode, batch size capped at 2. |
| Optimizing LLM Inference: Fluid-Guided Online Scheduling with Memory Constraints, arXiv:2504.11320 | not read | Fetch was rate limited. Same research line as the MC-SF and Sorted-F entries. |
| Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed, arXiv:2611.10611 | not read here | Belongs to A-DET. Cited by the source's scheduler design for prefix and chunk-boundary invariance, so A-DET's summary should state what it requires of chunking. |
| Vosti (arXiv:2609.38981); LLM-42 (arXiv:2601.17768); Eliminating Nondeterminism in LLM Inference via Integer-Only Arithmetic (NeurIPS 2026 listing) | not read here | A-DET. |
| SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving, arXiv:2611.14246 | not read | A-PREFIX (recurrent-state compression). |
| Taming the Memory Footprint Crisis: System Design for Production Diffusion LLM Serving, arXiv:2512.17077 | not read | Diffusion language models; out of scope. |
| Nova: Real-Time Agentic Vision-Language Model Serving with Adaptive Cross-Stage Parallelization, arXiv:2509.21301 | not read | Vision-language pipeline stages; out of scope for this pass. |
| AgentOpt v0.1 Technical Report, arXiv:2604.06296 | not read | Client-side optimization; C-HAR. |
| Accelerating LLM Inference via Dynamic KV Cache Placement in Heterogeneous Memory System (arXiv:2508.13231); MatKV (arXiv:2512.22195) | not read | A-PREFIX. |
| NVIDIA Dynamo source; vLLM v1 scheduler source; SGLang scheduler source; llama.cpp server slots | not read | Only documentation was read. A source-level audit at pinned commits belongs with A-MLX and the frontier server audit (`ONE_MIND.md` §4.5). |

### A-SCHED.10 Gaps in this pass

- No source was reproduced. Every number is the authors'.
- About half of the long papers were read verbatim only in their first half. Entries say so. Before any entry is used as the basis of a preregistration, its evaluation section should be read in full.
- Several arXiv pages did not expose version or posting date through the fetch path; those fields say unknown.
- Systems known from before this window but not re-read here (for example Orca, FastServe, the Virtual Token Counter fairness scheduler, Llumnix, InferCept, Niyama, Medha, QoServe) appear only as baselines inside other entries. If one of them becomes a control arm, it needs its own entry.
- The frontier server audit named in `ONE_MIND.md` §4.5 has not arrived. Nothing here was checked against it.
- Nothing in this pass was measured at tier T-M1 (8 GB). The smallest machines in the sources are a 16 GB Mac mini and a 24 GB MacBook.

### A-SCHED.11 Addendum: host-side overlap and the async control loop

**Search record.** Follow-up pass run 2026-12-12 by Claude (cloud session, claude-opus-5-5) to fill a gap in A-SCHED.0 to A-SCHED.10: none of the 47 entries covers how the host-side scheduling loop overlaps with device execution, which is where a Rust and Tokio control plane has the most to say. Query terms: overlap scheduler; zero-overhead scheduling; async scheduling; multi-step scheduling; CPU overhead in LLM serving; host-side bottleneck. Five sources read through page fetch. Not read: the SGLang v0.4 zero-overhead scheduler post and NanoFlow (arXiv 2408.12757), which the TensorRT-LLM page cites; the xLLM technical report (arXiv 2510.14686) and arXiv 2506.03296, which the search returned. Their content is not relied on.

```text
id            LIT-A-SCHED-48
aspect        A-SCHED
title         Overlap Scheduler (TensorRT-LLM documentation)
authors       NVIDIA (no named authors)
venue         vendor documentation, TensorRT-LLM 1.4.0rc7.dev build of 2026-12-12
date          page last updated 2026-12-12
links         https://nvidia.github.io/TensorRT-LLM/latest/features/overlap-scheduler.html
evidence      code only (documentation of a shipping feature)
claims        At step n the executor launches the device work for step n+1 without waiting for step n's host-side work (stop checks, response updates, next-batch scheduling); the host processes step n-1's results while the device runs. Stated cost: "one extra decoding step". On by default. An optional prototype also moves client I/O into the device wait, delaying responses and new admissions by up to one iteration. No numbers stated.
value_to_us   Confirms that a shipping CUDA engine treats host-device overlap as the default, not an optimization. The one-step lag on stop detection is the exact cost our design must account for.
disposition   baseline (shipping behaviour our pipelined driver is compared against on CUDA)
repro         code public (TensorRT-LLM); not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-12; full page
```

```text
id            LIT-A-SCHED-49
aspect        A-SCHED
title         Async Scheduling and Async Execution (vLLM on AWS Neuron, design document)
authors       not stated
venue         vendor documentation (AWS Neuron vllm-neuron design docs)
date          page modified 2026-06-23
links         https://awsdocs-neuron.readthedocs-hosted.com/en/latest/_sources/vllm-neuron/docs/design/vllm/async-scheduling-and-async-execution.md
evidence      code only (design document of a shipping backend)
claims        The engine core keeps a batch queue of depth 2 and schedules one step ahead. Step N's sampled tokens stay on the device as a future and overwrite the host-built (stale) input ids of step N+1 device to device, with no host round trip. A separate thread copies tokens to the host and streams them. Requires on-device sampling. Engages only in steady-state decode with unchanged batch composition; a finish or join breaks it, a finish is seen one step late (one extra step per finished request), and some shape changes fall back to a synchronous step. Benefit stated as larger for smaller models and longer outputs. No numbers.
value_to_us   The most specific published mechanism for feeding step N's tokens into step N+1 without a host round trip. Our ABI already allows two plans in flight; this is the missing token-feed rule.
disposition   adopt (mechanism: device-side token feed, depth-2 queue, one-step-late finish); not the Neuron specifics
repro         code public (vLLM); not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-12; full page
```

```text
id            LIT-A-SCHED-50
aspect        A-SCHED
title         vLLM v0.6.0: 2.7x Throughput Improvement and 5x Latency Reduction
authors       vLLM Team
venue         project blog
date          2024-09-05
links         https://vllm.ai/blog/2024-09-05-perf-update
evidence      technical report (blog)
claims        Profile of Llama 3 8B on one H100: HTTP API server 33% of execution time, scheduling 29% (gathering last-step results, scheduling, input preparation), GPU execution 38%. Fixes: API server in its own process over ZMQ (no figure); multi-step scheduling +28% throughput (Llama 70B, 4xH100); async output processing 8.7% lower TPOT (same setup); object cache 24% end-to-end throughput. Headline 2.7x throughput and 5x lower TPOT on Llama 8B versus v0.5.3. Stated costs: bursty inter-token latency with multi-step, higher TTFT at low load with more scheduler steps.
value_to_us   The clearest public measurement that host-side work, not the device, dominated a shipping engine's step on fast hardware. It is the motivation for splitting ingress, planning and egress into separate tasks, which Tokio makes cheap in one process.
disposition   baseline (motivation and historical control)
repro         code public; not reproduced by us. Outside the 2025-2026 window; included as the reference measurement.
conflicts     Our inherited L6 (dispatch was not the limiter for single-stream decode); different engine, model and load, so not a contradiction.
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-12; full page
```

```text
id            LIT-A-SCHED-51
aspect        A-SCHED
title         Characterizing CPU-Induced Slowdowns in Multi-GPU LLM Inference
authors       Euijun Chung, Yuxiao Jia, Aaron Jezghani, Hyesoon Kim
venue         arXiv:2603.22774v2
date          unknown (id implies Mar 2026); v2 read
links         https://arxiv.org/abs/2603.22774
evidence      preprint
claims        Adding CPU cores without GPUs improves TTFT 1.47x to 5.15x. On vLLM v0.21.0 (V1 engine), mean host-side step time rises from 5-16 ms to 46-73 ms under competing load, P99 to 0.54-1.70 s; tokenization reaches about 80% of TTFT for long, large-batch inputs. Causes: tokenizer thread pools contending with engine processes, late kernel launches before barrier collectives, and a busy-waiting shared-memory broadcast queue. Mitigations: more cores, pinning and priority, admission control; longer term, async scheduling pipelines that overlap IPC with device work.
value_to_us   On an 8 GB laptop the host has few cores and is shared with the editor, the harness and the tokenizer. The paper's mechanism (tokenizer pool contention inflating step time) is the argument for isolating the planner from the tokenizer and the HTTP edge.
disposition   idea only (isolation and priority of the planning thread); its multi-GPU specifics do not apply
repro         not stated whether code is public; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-12; about the first two thirds verbatim, the remainder (cost figures, mitigation details) as summarized
```

```text
id            LIT-A-SCHED-52
aspect        A-SCHED
title         DualPace: Decoupled Scheduling and Cooperative GPU--CPU Decoding for LLM Serving
authors       YuXuan Lin, KeQiang Wu, Kingsum Chow
venue         arXiv:2610.33501v1 (cs.DC, cs.LG)
date          2026-10-27, v1
links         https://arxiv.org/abs/2610.33501
evidence      preprint
claims        Two engines with separate scheduling authority: a GPU engine for prefills and GPU-resident decodes, and an AMX-enabled CPU engine that batches CPU-resident decodes, optionally calling the GPU for dense stages. Throughput +6.9% to 43.2% over NEO and +11.5% to 90.6% over vLLM in decode-oriented scenarios at equal latency. Abstract only; hardware and models not read.
value_to_us   Low. Our tier has unified memory and no AMX. Recorded because "decoupled scheduling" is the term a reader will meet, and it means a different thing from host-device overlap.
disposition   reject (for our tier), with reason above
repro         unknown; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-12; abstract only
```

### A-SCHED.12 Addendum (2026-12-19): concurrency as a decision, and speculation length under batching

**Search record.** Pass run 2026-12-19 by Claude (cloud session, claude-opus-5-5), packet SC-6 of the scheduler-concurrency R22 (`evidence/review/sched-concurrency-r22.txt` §3.2, §3.3, §7). Entries 53 to 58 are the six papers that report's §3.2 listed, re-read here and entered; 59 and 60 are the read its §3.3 owed: how speculation length is chosen once several sequences share a step. Query terms for 59 and 60: speculative decoding draft length batch size continuous batching goodput adaptive. Every page was read through a fetch tool that returns a model's extraction of the page, not the page verbatim, so every figure below is the authors' figure as extracted; each entry's `read_by` line says which parts of the paper the extraction covered. A figure the extraction gave from the abstract but could not find in the body text, or that was cut off, is marked **†**. Nothing here was reproduced by us. Read and not entered: Nightjar (arXiv 2512.22420, v1 html evaluation and v5 abstract and sections 1 to 6.4; v5's html was cut off in 6.4): a bandit per batch size over the draft length, speculation off at high load, draft weights moved to host memory under pressure; it reads measured per-token latency online, so its choice does not replay, and against standard speculation its own Table 2 shows about 2% to 10% throughput where the abstract says up to 14.8%† (v1) or 14.76%† (v5). It is already named in LIT-A-SPEC-61.

```text
id            LIT-A-SCHED-53
aspect        A-SCHED, C-HAR
title         HiveMind: OS-Inspired Scheduling for Concurrent LLM Agent Workloads
authors       Justice Owusu Agyemang, Jerry John Kponyo, Obed Kwasi Somuah, Elliot Amponsah, Godfred Manu Addo Boakye, Kwame Opuni-Boachie Obour Agyekum
venue         arXiv:2604.17111v1 (cs.DC, cs.AI)
date          2026-04-18, v1 (only version)
links         https://arxiv.org/abs/2604.17111 ; code said to be MIT-licensed, no repository link on the page
evidence      preprint
claims        A transparent HTTP proxy in front of a model API for parallel coding agents, with five primitives: admission control, rate-limit tracking, AIMD backpressure with a circuit breaker, per-agent token budgets (warning at 85% of the agent's ceiling, checkpoint and stop at 100%), and a priority queue (level, then estimated token cost, then FIFO, over a dependency DAG). AIMD reads mean latency over a sliding window against a target (default 2000 ms; alpha 0.5, beta 0.5) and errors (429, 502, reset); the breaker's cooldown is 10 s of wall clock. Main evaluation on a mock API (configurable limits, injected 502s): failure 72% to 100% direct against 0% to 18% through the proxy, 5 to 50 agents, seven scenarios. Ablation on an 11-agent replay: without retry 63.6% failure, admission alone 81.8%, without backpressure 9.1%, without admission or without rate limiting 0%: transparent retry is the primitive that matters. Real servers, Qwen3.5-4B (Ollama GGUF Q4_K_M; an MLX server, 4-bit), 10 agents x 3 turns: 0% failure both direct and proxied (30.5 s vs 28.5 s Ollama, 3.9 s vs 3.6 s MLX); the paper says local servers queue internally, so the stampede does not occur. Hardware not stated. Proxy overhead under 3 ms a request.
value_to_us   The nearest published "concurrency set by a controller" for agent fan-out, and its own ablation says the admission gate alone did not stop failures; retry did. Its controller reads the wall clock (latency window, cooldown), so no run under it replays. Against a local server that queues, it found nothing to fix.
disposition   baseline (named comparator for a wall-clock concurrency controller in PR-SCHED-3); idea only for per-agent token budgets (harness side)
repro         not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-19; abstract page and html full text (sections 1 to 8, figures as captions only)
```

```text
id            LIT-A-SCHED-54
aspect        A-SCHED, C-HAR
title         Decoupling Readiness from Release for Tail-Aware Scheduling of Agentic LLM Workflows
authors       Bochao Feng, Jianjiang Li, Haojie Wang, Lin Qiao, Yinghui Li, Yukun Yan, Jidong Zhai
venue         arXiv:2609.10964v1
date          2026-09-10, v1 (only version)
links         https://arxiv.org/abs/2609.10964
evidence      preprint
claims        A release gate in the workflow runtime, before the engine: a ready LLM turn is not dispatched at once; ready turns are ranked by a mean-CVaR tail-risk objective using an online estimate of each turn's work, and released only while committed work (token-equivalent units, start 120,000, bounds 30,000 to 300,000) stays under a budget adapted from queue pressure (queue mean against 1 s, queue P95 against 5 s, waiting requests against 2). vLLM 0.20.2's own scheduling is not modified. Qwen3-8B on 1 A100-80GB, Qwen3-32B on 2, Llama-3.3-70B on 4; mini-swe-agent traces on SWE-bench and SWE-Gym, 100 workflows each (1,597 and 1,624 turns); Poisson arrivals, five rates. Up to 3.50x on P95 workflow flow time (SWE-bench, Llama-3.3-70B, 0.9 workflows/s: 1,986.3 s to 568.0 s, 71.4% lower); best-gain range 2.06x to 3.50x; 0.99x to 1.00x at the six lowest-load points. Ablation (70B, 0.9/s): tail-aware ordering against FIFO under the same budget 59.51% and 63.51% lower P95; budget adaptation against a fixed 120k budget 10.68% and 11.62%; the authors: ordering is the primary gain. Each point is one paired run with one arrival seed.
value_to_us   Says where a release gate belongs: in the orchestrator, with the engine keeping its queue. That is D5's split (the core exposes committed work; the harness decides when a sub-agent's next turn goes). Its budget reads queue timings, so it does not replay as written; committed work itself is an estimate, not a clock.
disposition   idea only (harness orchestrator; the committed-work figure is the core's side)
repro         not reproduced by us
conflicts     LIT-A-SCHED-23 (ordering alone worth 2% to 13% inside the engine; here ordering at workflow level is most of a 3.5x tail gain; different place and metric)
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-19; abstract page and html full text (introduction to conclusion, no appendix visible)
```

```text
id            LIT-A-SCHED-55
aspect        A-SCHED
title         Astraea: A State-Aware Scheduling Engine for LLM-Powered Agents
authors       Hongqiu Ni, Jiabao Zhang, Guopeng Li, Zilong Wang, Ruiqi Wu, Chi Zhang, Haisheng Tan
venue         arXiv:2512.14142v1
date          2025-12-16, v1 (only version)
links         https://arxiv.org/abs/2512.14142
evidence      preprint
claims        Schedules the whole agent request, a chain of segments (prefill, decode, API call). Multi-level feedback queues (six, token-cost thresholds 128 to 640): new requests enter the top; a segment over its queue's token threshold demotes its parent; a segment that reaches an API call before spending its quota promotes it; aging by response ratio (threshold 5); HRRN inside a queue. KV during an API wait: preserve below a memory high-watermark (value not stated), above it the least estimated waste of preserve, discard or swap (cost formulas from InferCept). Output length from a segment-level oracle (dataset ground truth); API duration as the category mean; prefill time from an offline profile. HRRN and aging use accumulated wall-clock waiting. GPT-J 6B on one A100-80GB, Vicuna-13B on two; InferCept's six-task dataset with long-API requests oversampled. Average JCT 25.5% below vLLM-FCFS and 19.1% below InferCept at GPT-J, 30% memory, QPS 5; Vicuna-13B at 90% memory 16.0% and 13.4%. Scheduler overhead 0.132 ms a decision. vLLM version not stated.
value_to_us   Token-cost thresholds instead of time slices (chosen because time slices vary with batch composition) is the replayable half; promotion on yielding to a tool is a usable priority signal for D3/D5. The oracle for output length is not available to us and is gameable (LIT-A-SCHED-26).
disposition   idea only (segment promotion on tool yield; least-waste preserve/discard by cost)
repro         not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-19; abstract page and html full text (sections 1 to 7, appendices A to C; plotted values not read)
```

```text
id            LIT-A-SCHED-56
aspect        A-SCHED
title         Observation, Not Prediction: Conversation-Level Disaggregated Scheduling for Agentic Serving (ConServe)
authors       Jianru Ding, Ryien Hosseini, Pouya Mahdi Gholami, Mingyuan Xiang, Henry Hoffmann
venue         arXiv:2606.01839v1 (cs.DC, cs.AR, cs.LG)
date          2026-06-01, v1 (only version)
links         https://arxiv.org/abs/2606.01839
evidence      preprint
claims        The conversation, not the turn, is the scheduling unit: first-turn prefill always goes to a prefiller, the KV is moved once, and the conversation is bound for life to the decoder with the lowest KV occupancy (no migration; saturation routes the next conversation elsewhere). Inputs are the first turn's token count (through an offline-profiled prefill curve) and KV occupancy; no length predictor, no wall-clock input. One 4x A40 machine (1 prefiller, 3 decoders, three power-capped to 300 W to simulate heterogeneity); served model Qwen3-0.6B; vLLM with LMCache; swe-agent traces on SWE-bench_bm25_13K. p95 time to first effective token 51.08% lower and geometric mean 19.17% lower than AMPD, a per-turn prediction baseline reimplemented with simulated KV transfer and a simulated 10% misprediction rate; energy efficiency +7.51%, +22.75% more from the power-capped tiers.
value_to_us   Multi-device, so the placement does not transfer. What transfers: decide once per conversation from observed counts (tokens, occupancy) rather than per turn from a prediction; such inputs are loggable, so the decision replays. The 51.08% depends on the simulated baseline's error rate.
disposition   idea only (per-conversation decisions on logged counts; D5)
repro         not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-19; abstract page and html full text (figures as captions only)
```

```text
id            LIT-A-SCHED-57
aspect        A-SCHED, C-HAR
title         Towards Understanding, Analyzing, and Optimizing Agentic AI Execution: A CPU-Centric Perspective
authors       Ritik Raj, Souvik Kundu, Ishita Vohra, Hong Wang, Tushar Krishna
venue         arXiv:2511.00739v3
date          first submitted 2025-11-01; v3 2026-04-16 (v1, v2 dates not shown)
links         https://arxiv.org/abs/2511.00739
evidence      preprint
claims        Characterizes five agents (Toolformer, SWE-Agent, Haystack RAG with CPU exact search over a 115 GB C4 corpus, ChemCrow, a LangChain web agent) on a 64-core Granite Rapids + RTX Pro 6000 Blackwell and a 72-core Grace + H200 (vLLM 0.14.0). CPU tool work takes up to 88% of end-to-end latency in some agents (retrieval 81% to 89%, conformer generation 85% to 88%); in Toolformer inference dominates (about 88% and 77%). CPU parallelism saturates early (several agents plateau at batch 128). COMB: split a batch into micro-batches capped near 1 to 2x the CPU core count (64 on both main systems, 32 on a 16-core ablation) and run one micro-batch's GPU stage while the next one's CPU stage runs; standalone P50 up to 1.7x lower (abstract; 1.65x in the body for the web agent), with P90 worse in some cases (0.72x and 0.69x for SWE-Agent micro-batching alone). Open loop (Grace system, web agent, 13 req/s, cap 64 against 256): service latency 2.9x (P50) and 3.9x (P90) better, total 1.6x and 1.8x. MAS: separate admission caps for CPU-heavy and GPU-heavy requests with a shared reserve, minority-type latency up to 2.37x (P50) and 2.49x (P90) better. Caps are static, tuned offline per platform; request type is assumed known.
value_to_us   On an 8-core M1 the tools and the model share one SoC, so tool concurrency is part of the scheduling problem; the useful shapes are a concurrency cap tied to core count and per-type caps with a reserve (D4's class quota). Its caps read no live signal, so they replay; they are also hand-tuned.
disposition   idea only (per-class caps with a shared reserve; tool CPU work counted in the harness's admission)
repro         not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-19; abstract page and html sections 1 to 7 and appendix A to A.5 (cut off there); appendices B and C (the MAS algorithm) not read
```

```text
id            LIT-A-SCHED-58
aspect        A-SCHED
title         Scepsy: Serving Agentic Workflows Using Aggregate LLM Pipelines
authors       Otto White, Marcel Wagenländer, Britannio Jarrett, Xijin Zhou, Yanda Tao, Pedro Silvestre, Guo Li, Huanzhou Zhu, Lluís Vilanova, Peter Pietzuch
venue         arXiv:2604.15186v3
date          first submitted 2026-04-16; v3 2026-09-29
links         https://arxiv.org/abs/2604.15186
evidence      preprint
claims        Allocates GPUs across the several LLMs of an agent workflow: per-LLM time shares are stable even when total latency is not, so profiles at several parallelism degrees plus those shares give a predictor (the Aggregate LLM Pipeline), searched over fractional GPU shares, tensor parallelism and replicas, then placed by a topology-aware heuristic. 16 RTX A6000 on 4 nodes. Up to 2.5x throughput before saturation and 1.0x to 3.3x lower latency against a Kubernetes autoscaler; against Agentix up to 2.0x throughput; against Aegaeon 7.5x to 8.7x (beam search) and 2.6x (RAG). Search under 35 s for 16 GPUs and up to 5 LLMs. No single-device results.
value_to_us   None on one device with one model. Recorded so it is not re-read.
disposition   reject (out of scope: cluster allocation across several models)
repro         not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-19; abstract page and html full text (no appendix seen)
```

```text
id            LIT-A-SCHED-59
aspect        A-SCHED, A-SPEC
title         TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput (earlier title and the html text: "Optimizing Speculative Decoding for Serving Large Language Models Using Goodput", system name SmartSpec)
authors       Xiaoxuan Liu, Jongseok Park, Langxiang Hu, Woosuk Kwon, Zhuohan Li, Chen Zhang, Kuntai Du, Xiangxi Mo, Kaichao You, Alvin Cheung, Zhijie Deng, Ion Stoica, Hao Zhang
venue         arXiv:2406.14066v3
date          first submitted 2024-06-20; v3 2025-07-27
links         https://arxiv.org/abs/2406.14066
evidence      preprint (implemented in vLLM)
claims        Goodput = generated tokens (accepted plus the bonus token) / execution time. Before each step the scheduler estimates it for each candidate proposal length k: expected tokens per request (1 - a^(k+1)) / (1 - a), with a a moving average of recent acceptance, over a batch time T_draft + T_target from a fitted cost model (T_fwd = alpha N_context + gamma N_batched + delta, coefficients fitted offline per model and hardware); it tries prefixes of the FCFS queue and keeps the best batch. Small batches get more than 4 proposed tokens; large batches fewer, and at large batch sizes not speculating gives the higher goodput; draft prefill is switched off when no tokens are proposed more than 0.7 of the time. Average request latency 1.2x to 3.2x lower than no speculation at low request rates; at high rates it behaves like no speculation (no loss, no gain), where fixed k = 1, 3, 5 slow down sharply. A100-80G (1, 4, 8 GPUs for 7B, 33B, 70B); Vicuna-7B/33B, Llama-2-70B, Mistral-7B, Mixtral-8x7B; small draft models or prompt lookup; chat, text-to-SQL, summarization, context QA. Stated limits: one global acceptance rate (not per request), a gap to an oracle predictor, most runs on a simulator.
value_to_us   The exact form of D2's choice: per step, expected tokens per unit of step cost at each width and draft length, with the cost from a fitted model and only acceptance updated online. Because the cost is a fitted model and acceptance is a count over past steps, the same rule can be fed from step receipts and replay. Its finding that drafts should fall to zero as the batch grows is a datacenter result where width is cheap; on the M1 R-035's E(4) = 1.00 says width is not cheap, which is why D2 predicts the opposite today.
disposition   adopt (the goodput rule as D2's decision function, fed from receipts); challenger arm reference for H-SC-4
repro         code in vLLM; not reproduced by us
conflicts     none found
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-19; abstract page (v3) and html full text of v3 including the appendix; figure values not read
```

```text
id            LIT-A-SCHED-60
aspect        A-SCHED, A-SPEC
title         CORE-DRAFT: Cost-Reward Modeling for Draft Length Routing in Batched Speculative Decoding
authors       Zezhen Ding, Zean Han, Ruihan Lin, Jiheng Zhang (HKUST)
venue         arXiv:2612.06332 (version not seen)
date          unknown (id implies Dec 2026; no date on the page read)
links         https://arxiv.org/pdf/2612.06332
evidence      preprint
claims        At large batch sizes batching already supplies parallelism, so longer drafts mostly add shared verify work: draft length is a batch-level cost-reward choice. Per verify iteration it picks a draft length for every running request jointly, maximizing expected output tokens / predicted iteration latency (a fractional program, Dinkelbach's method). Latency: ridge regression fitted offline on traces of the same serving path (total KV length, verify slots, their product, a quadratic verify term), MAE 0.256 to 1.099 ms. Reward: a per-position logistic survival model over 96 draft-confidence features, trained on traces (accepted-prefix correlation 0.805 to 0.883). One A100-SXM4-40GB, vLLM 0.20.1; Llama3.1-8B, Qwen3-4B, Qwen3-8B, Qwen3-Coder-30B-A3B-AWQ4 with DFlash-family drafters; eight datasets. Batch 32, normalized throughput (no drafting = 1.00) against a fixed 16-token draft: 1.22 to 1.67, 1.47 to 1.76, 1.01 to 1.45, 2.72 to 3.00 (+12.2% to +44.6%); beats the best fixed length at every batch size in its sweep (5.1% to 29.9% GSM8K, 10.5% to 15.8% Alpaca, Coder model). Some table cells were garbled in the extraction†.
value_to_us   The newest form of the same rule as LIT-A-SCHED-59, made per request inside the batch and with a measured (fitted) step cost. For D2 it says the choice is not "width or drafts" but a draft length per running sequence at the current width, from one cost table. Its reward needs draft probabilities; our weightless lanes have point-mass drafts, so the reward term would be the lane's counted acceptance instead.
disposition   challenger arm reference (per-sequence draft length inside D2); reward model rejected (needs draft-model probabilities and trained weights)
repro         not reproduced by us
conflicts     LIT-A-SCHED-59 (one length for the batch there; one per request here)
read_by       Claude (cloud session), claude-opus-5-5, 2026-12-19; pdf full text including limitations and appendices, as extracted
```

---

## A-ATTN — Attention kernels for prefill and decode

Scope (ONE_MIND.md §4.0.1): paged attention, flash-style tiling, split-KV decode, sliding and hybrid attention, linear and gated-delta recurrences. By instruction for this deepdive the scope also takes in sparse attention at decode time and KV quantization as the attention kernel sees it. Source components this bears on: engine `native/rt` attention and S1 paged decode (Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524`).

### A-ATTN.0 Search record (intake stage I5)

| Field | Value |
|---|---|
| Read by | Claude (cloud session), 2026-12-12 |
| Date window | First posted 2025-01 to 2026-12. Three older works are kept because current papers still measure against them: Gated Delta Networks (2024-12), vAttention memory management (2024-05, ASPLOS 2025), and the vendor formats behind them. |
| Sources searched | arXiv (through web search), conference listings (MLSys, ICLR, NeurIPS, ACL, ASPLOS, SIGMOD), vllm.ai and lmsys.org blogs, NVIDIA developer and research blogs, TensorRT-LLM documentation, Hugging Face blog, PyPI, one company engineering blog |
| Query terms | FlashInfer attention engine; FlashAttention-4; paged attention decode kernel block table split-K flash decoding; vllm-metal paged varlen Metal kernel; MLX scaled_dot_product_attention sdpa_vector; KV cache quantization low-bit keys values decode kernel; NVFP4 KV cache; TurboQuant; sparse attention decoding training-free top-k page selection; verified sparse attention; Native Sparse Attention; DeepSeek sparse attention lightning indexer; Gated Delta Networks; Kimi Linear; Qwen3-Next gated DeltaNet serving kernel; linear attention inference serving chunked prefill; Log-Linear Attention; RWKV-7; Jet-Nemotron; Gemma 3 local global sliding window |
| How each source was read | The session's network policy blocks arxiv.org, so every page was read through a fetch service. For long pages that service returns roughly the first 40k characters verbatim and a machine summary of the rest. Each block's `read_by` line says how much was read verbatim. Numbers that came only from such a summary were left out, or are marked as coming from a summary, and must be checked against the PDF before they are used in any decision. |
| Dates | Where a page did not show its submission date, `date` says so and gives only what the arXiv id implies. Those are to be confirmed, not assumed. |
| Not reproduced | Nothing in this section has been reproduced by us. `repro` says so in every block. |
| Overlap with other aspects | Tile shape, matrix hardware and number formats belong to A-KERN (which also records FlashAttention-4 and low-bit K/V kernels from the kernel side). Storage tiers, offload and prefix sharing belong to A-PREFIX. Speculative verification belongs to A-SPEC. Batch invariance belongs to A-DET. A source appears here when its content changes what the attention kernel reads, computes or exposes. |

### A-ATTN.1 What the source repo already established (INHERITED, for comparison only)

These are the engine's own findings at `e2ef7dc524`. They are listed so each summary's `value_to_us` can be read against them. They are not results of the unified system.

| Id | Inherited finding | Where |
|---|---|---|
| S-1 | S1 paged decode: MLX's own vector decode kernels (`sdpa_vector`, and the 2-pass split-K pair) ported as custom Metal kernels with one change, the address of key token i goes through a block table over pages of 16 tokens. Output is bitwise equal to `mx::fast::scaled_dot_product_attention` (U-BIT 276/276, E-ID on 12 prompts). It is the engine default. | `docs/RT_S1_PAGED_DECODE_DESIGN.md` |
| S-2 | Before S1, the engine gathered and concatenated pages every step. That copy cost 2.20x, 2.69x and 2.27x resident SDPA at 8k, 32k and 128k. Removing it gave 1.42x at 8k and 3.00x at 32k per decode step (H-S1b PASS). | same; `evidence/rt-m4-splitkv-throughput/RESULT-20261129T212719Z.md` |
| S-3 | The S1 kernel itself is still slower than resident SDPA: ratio 2.22 at 32k (1057 µs against 476 µs). The hypothesis that it would be within 1.10x was falsified. A proposed follow-up (hoisted 32-bit addressing, table prefetch, precompiled kernels) targets 1.10x, which needs about 128 GB/s effective against the 141 GB/s resident SDPA reaches. | `evidence/rt-s1-opt/DESIGN.md` |
| S-4 | Decode attention is bound by memory bandwidth: 67.1 MB of K and V are read per step per layer at 32k (Hkv 2, D 256, bf16). | same |
| S-5 | Metal 4.1 int4+E8M0 two-stage Split-KV: parity 10/10, speed hypothesis falsified. Slower than bf16 SDPA at 8k and 32k, 5% faster at 128k. It reads 3.8x fewer bytes at about a fifth of the bandwidth. No quantize-on-write kernel exists. Kept as a gated ablation. | `evidence/rt-m4-splitkv-throughput/RESULT-20261129T212719Z.md` |
| S-6 | S1 covers 1 to 8 query rows where MLX uses its vector kernels. An opt-in extension (S1V) covers 5 to 16 rows for speculative verify, with identical greedy tokens but not bitwise equality. Prefill chunks, sliding windows, masks and multi-sequence varlen are out of scope and use the gather path. | `docs/RT_S1_PAGED_DECODE_DESIGN.md` §3, §7 |
| S-7 | Discovery recognises four block kinds: full attention, sliding attention, gated delta (`linear_attention`) and Mamba2, and sizes their state. Sparse-indexer attention and other recurrent families are not recognised. | `src/rt/discover.rs` |
| S-8 | Test machine for S-2 to S-5 was an Apple M5 Pro (`applegpu_g17s`), MLX 0.32.5 vendored. | evidence headers |

### A-ATTN.2 State of the frontier in one table

Required by I5: the current best published method and the best shipping implementation, as far as this search found.

| Question | Answer from the sources below | LIT ids |
|---|---|---|
| Best shipping implementation, CUDA | FlashInfer: block-sparse KV format, JIT-specialised kernels, a per-step load-balanced plan. Every 2026 decode-kernel paper measures against it. | 01 |
| Best shipping implementation, Apple Silicon | vllm-metal's paged varlen Metal kernel for batched serving. For single-sequence decode, MLX's own `sdpa_vector` kernels, which the engine's S1 already reproduces bitwise over pages. | 10, 11 |
| Best published method, exact paged decode | No published kernel beats a tuned contiguous kernel in isolation by paging better. Gains come from three places: scheduling mixed-length batches, reading shared prefix pages once per step for all sequences that share them, and removing the block table by remapping memory. | 05, 06, 07 |
| Best published method that reduces bytes read and stays exact | Lossless exponent coding of BF16 K/V with in-register decode, 1.02x to 1.25x on an M4 with 26% less KV memory. The only compressed-KV decode found whose stored values are bit-identical. | 08 |
| Best published method, low-bit K/V | Disputed. One group reports 2.81x decode throughput at 4 bits by reading trellis codes directly; two others, one with native FP8xFP4 hardware, report that 4-bit K/V is slower per step and wins only on capacity. On Apple GPUs both independent int4 builds lose to resident full precision on speed. | 09, 12, 13, 14, 15 |
| Best published method, sparse decode without training | Page-level selection by estimated attention mass, with a kernel that falls back to dense at full coverage: 2.2x to 2.5x at 128k with no measured loss on RULER at 99% coverage, and up to 2.7x with a loss of up to two points at 98%. Verification of the mass actually covered is a separate, cheap addition. | 21, 23 |
| Best published method, gated-delta decode | Keep a short paged buffer of recent keys and values beside the state and fold it in batches; commit only accepted drafts under speculation. | 33, 34 |
| Best shipping implementation, gated-delta on Apple Silicon | Hand-written Metal kernels in Prysm's Alloy: register-resident serial decode, chunked prefill. | 35 |
| Shape of served models | Hybrids are now the norm at the small end: 5 of 6 layers sliding (Gemma 3), 3 of 4 layers gated delta (Kimi Linear, Qwen3-Next and Qwen3.5 families). Very large models add a trained sparse indexer. | 28, 32, 36 |

### A-ATTN.3 Summaries

#### Paged, flash-style and split-KV kernels (exact attention)

```text
id            LIT-A-ATTN-01
aspect        A-ATTN, A-SCHED, A-PREFIX
title         FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving
authors       Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze
venue         arXiv 2501.01005v2; Proceedings of the 8th MLSys Conference, 2025
date          2025-01-02 first posted; v2 of 2025-04-21 read
links         https://arxiv.org/abs/2501.01005 ; https://github.com/flashinfer-ai/flashinfer (commit unknown)
evidence      peer reviewed
claims        KV cache held in a block-sparse format with adjustable block size, so paged, contiguous and shared-prefix layouts are one data structure (a shared prefix gets its own matrix with a larger block). Attention is a JIT-compiled template (FlashAttention-2/3 style tiles) specialised per variant. A load-balanced scheduler, planned on the CPU once per step and reused across layers, splits work by KV length and stays compatible with CUDA Graphs. Abstract: "29-69% inter-token-latency reduction compared to compiler backends", "28-30% latency reduction for long-context inference", "13-17% speedup for LLM serving with parallel generation". Measured on A100 and H100 with Llama 3.1 8B and 70B.
value_to_us   The reference shipping kernel library on CUDA and the baseline every 2026 decode-kernel paper measures against (05, 06, 21). Two ideas transfer to our Metal path. First, block size as a parameter of the format rather than of the kernel, where our S1 kernel templates on page tokens P. Second, a per-step plan computed on the CPU and reused by every layer, which is what our control plane in Rust is for. It also closes the varlen gap named in the S1 design: one grid over sequences of different N is a scheduling problem, not a kernel problem.
disposition   baseline (T-CUDA attention kernel); adopt the plan-once-per-step structure as a design input for I3
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-05 reports up to 1.40x over FlashInfer 0.2.5 on mixed-length batches and parity or loss at batch 1; LIT-A-ATTN-07 reports up to 1.23x over FlashInfer paged
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and the first part of the v2 HTML; benchmark context from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-02
aspect        A-ATTN, A-KERN
title         FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling
authors       Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao
venue         arXiv 2603.05451v1; listed as an MLSys 2026 oral on mlsys.org
date          2026-03-05 (v1 read)
links         https://arxiv.org/abs/2603.05451 ; https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute
evidence      peer reviewed (per the MLSys 2026 listing; the arXiv version was read)
claims        Blackwell tensor cores doubled matmul throughput while exponential units and memory did not, so softmax becomes the bottleneck. Remedy: warp-specialised pipelines that overlap matmul, softmax and memory traffic on two ping-pong query tiles, score tiles kept in tensor memory, part of each row's exponentials computed by a polynomial on FMA units, and the online-softmax rescale skipped unless the running max moves. Written in CuTe-DSL. Abstract: "up to 1.3x speedup over cuDNN 9.13 and 2.7x over Triton on B200 GPUs with BF16, reaching up to 1613 TFLOPs/s (71% utilization)"; compile times "20-30x faster" than C++ templates.
value_to_us   Prefill and training kernel, not decode. Two points carry. The general lesson is that the bottleneck in attention moves when one hardware unit scales and the others do not; on Apple GPUs the scarce unit for decode is memory bandwidth, and for prefill we have not measured which it is. The polynomial exponential is not bitwise equal to the hardware exponential, so it cannot enter our exact path; MLX's `fast::exp` already fixes our arithmetic.
disposition   baseline (T-CUDA prefill); idea only for Metal
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and the first part of the HTML; kernel internals from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-03
aspect        A-ATTN, A-KERN
title         Hardware-Aware FP4 FlashAttention-4
authors       Robert Hu
venue         arXiv 2609.04105v1; labelled "Graphcore Research Technical Report"
date          2026-09-03 (v1 read)
links         https://arxiv.org/abs/2609.04105 ; code github.com/MrHuff/fp4-fa4 (URL from an automated summary of the appendix, unverified)
evidence      technical report
claims        Whole attention forward in 4-bit floating point on Blackwell: Q and K in NVFP4 (16-element scale blocks), P and V in MXFP4 (32-element blocks with E8M0 scale), probabilities mapped straight to E2M1 codes. "Up to 2.13x the bfloat16 (BF16) forward throughput on an NVIDIA GB200". Fidelity is poor by the paper's own table: mean cosine to BF16 0.944 (fast) and 0.952 (accurate), relative L2 about 0.33. In training, "every tested MXFP4 probability/value training trajectory diverges".
value_to_us   The engine's M4 path stores K/V as int4 with an E8M0 scale, the same scale family as MXFP4. This report is evidence that with native FP4 matmul hardware the format doubles throughput, and that MXFP4 on P and V is fragile. Apple GPUs have no FP4 matmul unit, so the throughput half does not transfer; the fragility half does.
disposition   idea only; reject for Metal (no hardware support, large error)
repro         not reproduced by us
conflicts     LIT-A-ATTN-15 also finds MXFP4 worse than NVFP4 (77.8% vs 81.9% MMLU on Llama 3.3 70B)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: PDF body verbatim in part; downstream numbers from an automated summary are left out.
```

```text
id            LIT-A-ATTN-04
aspect        A-ATTN
title         Ragged Paged Attention: A High-Performance and Flexible LLM Inference Kernel for TPU
authors       Jevin Jiang, Ying Chen, Blake Hechtman, Fenghui Zhang, Yarong Mu
venue         arXiv 2604.15464v1
date          2026-04-16 (v1 read)
links         https://arxiv.org/abs/2604.15464 ; https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/ragged_paged_attention/v3/kernel.py
evidence      preprint (Google; the kernel ships in vLLM's TPU backend)
claims        One kernel family for ragged batches over paged KV, with separate specialisations dispatched for decode, prefill and mixed batches. The KV-cache write is fused into the attention pipeline. K and V are interleaved in one tensor and query heads sharing a KV head are grouped. "Up to 86% memory bandwidth utilization (MBU) in decode and 73% model FLOPs utilization (MFU) in prefill" for Llama 3 8B on TPU7x. No speedup against another kernel is reported in the part read.
value_to_us   Gives the right yardstick for decode: memory bandwidth utilisation. Our own receipts are already in that form (INHERITED: resident SDPA reaches about 141 GB/s on the test GPU, S1 paged decode reaches about 45% of that at 32k, single-stream decode about 71% of roofline). 86% is a published number to aim the S1-opt gate at. Interleaving K and V in one page and fusing the write are both applicable to our page layout, which today stores K and V as two planes of one page.
disposition   idea only (metric and layout); baseline number for decode bandwidth utilisation
repro         code public; not reproduced by us (TPU only)
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first part of the HTML verbatim; layout details from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-05
aspect        A-ATTN, A-SCHED
title         PersistentKV: Page-Aware Decode Scheduling for Long-Context LLM Serving on Commodity GPUs
authors       Muhammad Ahmed
venue         arXiv 2606.26666 (id from the URL; version unknown)
date          first posted unknown (id implies June 2026); read 2026-12-12
links         https://arxiv.org/abs/2606.26666 ; code: not found
evidence      preprint, single author
claims        Block-table GQA decode read straight from pages laid out as [physical_page, H_kv, page_size, d], with no repacking. One thread block per (request, KV head, sequence split) serves all query heads of that KV head and emits a partial online-softmax state; a merge kernel combines them. A compact work queue emits one task per non-empty split so a mixed-length batch is two launches per step instead of sixteen. A calibrated roofline policy chooses per step between this kernel and FlashInfer. RTX 3060, page size 16, FP16, against FlashInfer 0.2.5: 1.403x on a bucketed batch-1 trace, 1.04x to 1.08x at batch 8, parity at batch 4. In isolation at batch 1 FlashInfer is faster (0.4404 ms vs 0.4597 ms at 32K). Outputs match FlashInfer within FP16 tolerance, not bitwise. The paper says it does not show "universally faster" results.
value_to_us   The same problem, page size and structure as the engine's S1 kernel: split the key range, partial softmax state per split, then reduce, over pages of 16 tokens addressed by a block table. Its honest negative is the useful part: on a commodity GPU a paged split-K kernel does not beat a tuned contiguous one in isolation, and the gain comes from scheduling mixed lengths. That is the same shape as our S1 receipts (large step gain from removing the gather copy, kernel itself still 2.2x off resident SDPA).
disposition   idea only (work-queue for varlen; per-step kernel selection by a calibrated cost model)
repro         code not found; synthetic traces; not reproduced by us
conflicts     LIT-A-ATTN-01 (reports gains over FlashInfer only for mixed-length batches)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: PDF verbatim.
```

```text
id            LIT-A-ATTN-06
aspect        A-ATTN, A-PREFIX, B-DAG
title         CoDec: Prefix-Shared Decoding Kernel for LLMs (earlier arXiv title: Flashforge)
authors       Zhibin Wang, Rui Ning, Chao Fang, Zhonghui Zhang, Xi Lin, Shaobo Ma, Mo Zhou, Xue Li, Zhongfeng Wang, Chengying Huan, Rong Gu, Kun Yang, Guihai Chen, Sheng Zhong, Chen Tian
venue         arXiv 2505.17694v2; Proc. ACM Manag. Data 4(3) (SIGMOD), Article 151, June 2026, DOI 10.1145/3802028
date          first posted May 2025 (per the id); v2 of 2026-03-28 read
links         https://arxiv.org/abs/2505.17694 ; https://github.com/wzbxpy/codec (commit unknown)
evidence      peer reviewed
claims        The KV cache is a forest of prefix-tree nodes in the usual paged layout. In a decode step, all queries that share a node are gathered so that node's K/V is read from memory once and reused for every query, instead of once per request. A partial-attention kernel runs per node and a parallel tree reduction merges each query's partials by their max and sum statistics. Abstract: "average 1.9x speedup and 120.9x memory access reduction compared to the state-of-the-art FlashDecoding kernel" and "3.8x end-to-end time per output token compared to the vLLM". A100 40 GB.
value_to_us   The clearest published case that the structure of shared context should reach into the decode kernel, not stop at the cache. ONE_MIND 3.5 makes a typed DAG the authority for byte reuse; this paper shows the matching kernel: iterate over DAG nodes, read each shared node once per step for every sequence that descends from it, then reduce per query. Decode is bandwidth bound, so reads saved are time saved. This is the natural kernel for a context-relational DAG and it is exact in formulation (partial softmax merge).
disposition   challenger arm candidate: node-major decode over shared pages against per-sequence S1, for batches with shared prefixes. Belongs jointly to A-PREFIX and B-DAG.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: v2 PDF, first part verbatim; hardware table from an automated summary. The search result listed this id under a different title ("Ultra-Efficient Prefix-Aware Attention for LLM Decoding"); the title above is the one on the page.
```

```text
id            LIT-A-ATTN-07
aspect        A-ATTN, A-PREFIX
title         vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention
authors       Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ramchandran Ramjee, Ashish Panwar
venue         arXiv 2405.04437v3; ASPLOS '25
date          first posted May 2024 (per the id); v3 read
links         https://arxiv.org/abs/2405.04437 ; https://github.com/microsoft/vattention (URL from an automated summary, unverified)
evidence      peer reviewed
claims        Keep each request's KV virtually contiguous and let the operating system page it: reserve a large virtual buffer per layer, map physical page groups on demand before each step. Unmodified contiguous kernels then run with no block table. "Up to 1.23x" throughput against paged FlashAttention-2 and FlashInfer kernels and "up to 1.99x" decode throughput against vLLM.
value_to_us   The counter-position to our design: the cost S1 pays is address indirection in the inner loop, and this removes the indirection instead of optimising it. On Apple Silicon the GPU shares unified memory and Metal buffers can wrap page-aligned virtual memory without a copy, so a virtually contiguous K/V with engine-owned mapping is plausible. It would let the engine call the resident SDPA kernel (the B0 arm, about 141 GB/s) directly. It conflicts with one thing we need: DAG-authorised sharing of pages between sequences, which a block table expresses and a private contiguous range does not, unless the same physical pages are mapped into several ranges.
disposition   challenger arm candidate for S1: virtually contiguous K/V by page remapping against paged addressing, same bitwise gate. Feasibility on Metal is OPEN and must be checked in A-KERN first.
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-01 and 05 (keep the block table and optimise scheduling)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: v3 HTML, first part verbatim. Not the same work as LIT-A-ATTN-22, which shares the name.
```

#### Attention kernels on Apple Silicon

```text
id            LIT-A-ATTN-08
aspect        A-ATTN, A-KERN, A-PREFIX
title         GAAC: Lossless KV Compression for Bandwidth-Efficient LLM Inference on Personal Devices
authors       Yipin Guo, Arun M George, Siddharth Joshi (University of Notre Dame)
venue         arXiv 2610.38210 (id from the URL; version unknown)
date          first posted unknown (id implies October 2026); read 2026-12-12
links         https://arxiv.org/abs/2610.38210 ; https://github.com/Intelligent-Microsystems-Lab/GAAC (commit unknown)
evidence      preprint
claims        Lossless codec for BF16 K/V. Exponents are stored as short offsets from calibrated per-channel base windows; elements are grouped by 8 in the order attention reads them, each group carries a 2-bit mode tag (3-bit offsets, 4-bit offsets, or raw exponents); sign and mantissa are stored unchanged. Decoding is integer addition. A fused decode kernel rebuilds BF16 tiles in registers and never materialises the decompressed cache. Blocks are compressed once when full and live in one of two fixed-size storage classes tracked by a block table. The codec preserves "KV values bit-for-bit". Compression 1.405x on Qwen3 models (KV memory down about 26%). Decode attention at batch 1, 64K, against FlashAttention-2 on BF16 KV on an NVIDIA DGX Spark: 1.19x to 1.27x, because KV loading time falls from 1117.8 to 823.5 microseconds while compute rises from 241.5 to 290.7. On an Apple M4 (10-core GPU, 16 GB) a Metal kernel against a BF16 kernel of the same structure: 1.02x to 1.25x over ten configurations, 1.10x at 64K for one sequence. End-to-end decode step 1.04x to 1.15x. Calibration offline on WikiText-2; keys drift out of the calibrated window at long context unless calibrated at that length.
value_to_us   The only compressed-KV decode path found that is compatible with ONE_MIND 3.4 item 3 (exactness gated bitwise): the stored values are identical, so a kernel that keeps the arithmetic order of S1 would produce identical outputs. It attacks the limit our receipts measured, bytes per step over the memory bus, and it reports a Metal result on the smallest class of Mac. Its block model is our page model: compress a page once when it fills, keep raw and compressed storage classes behind the block table. Their per-step gain on Metal is modest (2% to 25%) and comes with 26% less KV memory, which on the 8 GB tier is worth as much as the speed.
disposition   challenger arm, first in line for A-ATTN: lossless exponent-coded pages in the S1 decode kernel against plain bf16 pages, gated bitwise on outputs and on per-layer attention time. The source paper does not claim bitwise-equal attention outputs against its baseline, so that is ours to establish.
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-12 ("4-bit KV buys capacity, not kernel speed") is about lossy formats on a discrete GPU; no direct conflict
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full HTML.
```

```text
id            LIT-A-ATTN-09
aspect        A-ATTN, A-KERN
title         Open-TQ-Metal: Fused Compressed-Domain Attention for Long-Context LLM Inference on Apple Silicon
authors       Sai Vegasena (Ensue)
venue         arXiv 2604.16957 (version unknown); PDF dated "Preprint. April 21, 2026"
date          2026-04-21 per the PDF; read 2026-12-12
links         https://arxiv.org/abs/2604.16957 ; code: stated open but no URL in the paper
evidence      preprint, single author
claims        Fused int4 decode attention in Metal compute shaders: per-group asymmetric int4 KV (group 32, scale and zero point per group), unpacked in registers with online softmax in one pass, Split-K over chunks of 512 with partial and reduce as separate MLX primitives. Against dequantize-then-attend on an M1 Max 64 GB, Llama 3.1 70B: 1.6 ms vs 4.6 ms at 1K and 9.9 ms vs 480.6 ms at 128K ("48x"). KV at 128K: 40.0 GB FP16 vs 12.5 GB. End to end at 128K: 6.0 tok/s against 7.3 tok/s for mlx-lm with FP16 KV, so the int4 path is slower than the full-precision engine where both fit; it reaches 236K context where mlx-lm stops at 73K. On Gemma 4 31B, int4 KV fails beyond about 950 tokens of context from compounding error. Long-context quality benchmarks were not run.
value_to_us   An independent build of the engine's M4 experiment (int4 K/V, 2-stage Split-KV, Metal) with the same outcome once the baseline is honest. Its 48x is against a baseline that writes a dequantized matrix; against resident FP16 attention it loses 18% end to end. The engine's preregistered run used the stronger baseline (resident bf16 SDPA) and falsified the speed hypothesis at 8k and 32k. The two results agree: int4 KV on Apple GPUs is a capacity feature. The Gemma 4 failure is a warning that int4 KV is model dependent.
disposition   baseline for capacity claims; reject as evidence of a decode speedup
repro         no code URL; not reproduced by us
conflicts     its headline speedup conflicts with the engine's INHERITED receipt and with LIT-A-ATTN-12 unless the weaker baseline is noted
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full PDF.
```

```text
id            LIT-A-ATTN-10
aspect        A-ATTN, A-MLX, A-SCHED
title         Announcing vllm-metal: Concurrent Serving on Apple Silicon
authors       Ranran Haoran Zhang, Lik Xun Yuan, Chao Ju Chen, Eric Curtin, Michael Goin (vLLM Team)
venue         vLLM project blog; release v0.28.0
date          2026-09-22; read 2026-12-12
links         https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0 ; https://github.com/vllm-project/vllm-metal (commit unknown)
evidence      technical report (project blog) with public code
claims        mlx_lm's weights and token-wise layers are reused; attention is replaced by "a paged varlen Metal kernel". All scheduled query tokens are packed into one [total_q, H, D] tensor with `cu_seqlens` marking request boundaries, so prefill chunks and decode rows run in one forward pass over fixed-size pages addressed by block tables. The kernel is a port of vLLM's unified Triton kernel (arXiv 2511.11581, not read here) with a per-threadgroup binary search over `cu_seqlens`. On M5 a separate attention kernel handles compatible prefill batches. Qwen3.6-35B-A3B 4-bit, eight requests: 3.87 s against 4.52 s for mlx_lm on equal prompts, and 3.64 s against 10.99 s on unequal prompts where mlx_lm pads. Exactness is not stated.
value_to_us   The best shipping implementation of paged attention on Metal and already the engine's preregistered baseline (`VLLM_METAL_BASELINE_PREREGISTRATION.md`). It ships the varlen case that the S1 design scoped out. It gives up what S1 kept: there is no claim of bitwise equality with MLX SDPA, and one kernel serves prefill and decode rather than a split-K decode specialisation. So the comparison we owe is two-sided: their varlen batch throughput against ours, and our exactness gate applied to their kernel.
disposition   baseline (best shipping implementation on Apple Silicon for this aspect)
repro         code public; engine has a preregistered baseline run (INHERITED); not reproduced in the unified repo
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full post; chart values that exist only as images are not recorded.
```

```text
id            LIT-A-ATTN-11
aspect        A-MLX, A-ATTN
title         SiliconBench: Speed, Memory, and Fidelity for LLM Serving on Unified-Memory Desktops
authors       Ranran Haoran Zhang, Aysa Xuemo Fan, David Munhá Correia, Alex Cheema, Rui Zhang
venue         arXiv 2609.19169v1
date          2026-09-12 (v1 read)
links         https://arxiv.org/abs/2609.19169 ; https://github.com/WindChimeRan/SiliconBench (commit unknown)
evidence      preprint
claims        Benchmark of nine Apple Silicon serving engines, classified by prompt batching, KV layout, prefill and decode mixing, and memory policy (for example vllm-metal: packed tokens, paged KV, same pass, explicit cap; mlx_lm: padded batch, contiguous KV per batch, separate passes, unbounded). On an M5 Pro 64 GB with Qwen3-0.6B, vllm-metal scales chat throughput 3.65x from concurrency 1 to 16 and is the only stack above 2x on both splits. A padded batch of 30K, 5K and 10-token prompts in mlx_lm computes 90,000 positions for 35,010 real tokens and runs 2.5x slower on a 32 GB M1 Pro. Authors list as limits: one machine, small models, no run-to-run variance.
value_to_us   Supplies an external, public workload and a taxonomy in which to place our engine. It attributes the scaling difference between engines to KV layout and batching, not kernel arithmetic, which supports spending effort on varlen paged decode before more kernel micro-tuning. Mostly an A-MLX and A-SCHED source; recorded here for the KV layout column.
disposition   baseline (benchmark harness candidate for PR-INF-1; roster decision belongs to section 7 of ONE_MIND)
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 65k characters verbatim; appendix numbers not used.
```

```text
id            LIT-A-ATTN-37
aspect        A-ATTN, A-KERN
title         mlx-mfa (Metal Flash Attention for MLX), version 2.5.0
authors       PyPI maintainer "marcogva" (name on the page not verified)
venue         PyPI package page
date          release date unverified (the page read is internally inconsistent about versions); read 2026-12-12
links         https://pypi.org/project/mlx-mfa/2.5.0/
evidence      code only
claims        A tiled Metal kernel offered as a drop-in for `mx.fast.scaled_dot_product_attention`: Q held in registers, K and V streamed tile by tile, causal and window tiles skipped; split-KV decode, paged-KV reads through a block table, varlen. On M1 Max, float16, against MLX SDPA: causal 1.56x to 2.15x at head dimension 64 and 128 for N of 4096 to 16384; 0.93x at head dimension 256, which is routed to an older kernel because of a register-spill ceiling. Sliding window 512: 4.1x to 13.3x. Paged decode against gather-then-attend: 1.47x to 1.60x.
value_to_us   Two data points for our kernels. Head dimension 256 (the engine's main model) is where a register-resident tile design runs out of registers on Apple GPUs; the engine's M4 receipt saw the same family of problem. And skipping tiles outside the window gives large factors for sliding-window layers, which the engine discovers but S1 does not cover.
disposition   idea only (tile skipping for sliding layers). Unreviewed package with inconsistent metadata; not a baseline.
repro         package public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 92k characters verbatim.
```

#### KV quantization as seen by the attention kernel

Scope note. Storage tiers, offload and prefix reuse of compressed KV belong to A-PREFIX. This group covers what the decode kernel must do when K/V are not bf16: the number format, whether scores are computed on codes or after dequantization, and what it costs.

```text
id            LIT-A-ATTN-12
aspect        A-ATTN, A-KERN
title         UltraQuant: 4-bit KV Caching for Context-Heavy Agents
authors       Inesh Chakrabarti, David Limpus, Aditi Ghai Rana, Bowen Bao, Spandan Tiwari, Thiago Crepaldi, Ashish Sirasao (AMD; first two also UCLA and Purdue)
venue         arXiv 2606.20474 (version unknown; unversioned URL read)
date          first posted unknown (id implies June 2026); read 2026-12-12
links         https://arxiv.org/abs/2606.20474 ; code: none ("We plan to release the UltraQuant kernel as a follow-up contribution")
evidence      preprint
claims        MXFP4-style KV: FP4 E2M1 codes, one UE8M0 power-of-two scale per 32-channel group (4.25 bits/element, about 5 effective with padding). Keys Walsh-Hadamard rotated, values not. Query rotated and cast to FP8 E4M3; QK and PV run on the codes, "keys and values are never materialized in BF16". On AMD MI355X, TP=2: qualified-request throughput 2.71x (MiniMax-M2.5) and 4.38x (Qwen3-235B) over BF16. Kernel table (MiniMax-M2.5, 32K, batch 8): decode attention FP8 1071, UltraQuant 1268 (1.18x slower), their tuned TurboQuant 2624 (2.45x slower); HBM bytes per step about 23 MB (FP8) vs about 12 MB. Median TPOT 1.40x BF16. SWE-bench Lite resolved (100 tasks): MiniMax 62 BF16 / 62 FP8 / 59 UltraQuant; Qwen3-235B 28 / 21 / 24. First and last two attention layers keep BF16 KV. Authors' own words: "4-bit KV buys capacity, not kernel speed".
value_to_us   Bears on the engine's Metal 4.1 int4+E8M0 Split-KV path (INHERITED: parity 10/10, slower than bf16 at 8k and 32k, 5% faster at 128k). The format is nearly the same as ours (4-bit codes plus an E8M0 group scale). An independent team with hardware FP8xFP4 matmul also lands behind the higher-precision kernel on time while halving bytes. Supports keeping int4 KV as a capacity feature with its own gate, not a decode-speed feature. The Hadamard rotation on keys only and the fixed global scale constant are the two details to test if we reopen it.
disposition   baseline for any lossy 4-bit KV arm; idea only for the rotation. Not adopted: lossy, needs a preregistered tolerance (ONE_MIND 3.4 item 3).
repro         code not public; weights are public models; not reproduced by us
conflicts     LIT-A-ATTN-13 and LIT-A-ATTN-14 report decode speedups from low-bit KV; UltraQuant reports a slowdown per step and a capacity gain only
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 55k characters verbatim; GPQA and RULER row labels came from an automated summary of the tail and are left out here.
```

```text
id            LIT-A-ATTN-13
aspect        A-ATTN, A-KERN
title         SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference
authors       Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balin (last name rendered "Balßn" on the page read; spelling unverified)
venue         arXiv 2612.02036v1
date          2026-12-01 (v1 read)
links         https://arxiv.org/abs/2612.02036 ; code: not found
evidence      preprint
claims        Tokens are coded in sealed blocks with trellis-coded quantization (CPTC, Viterbi search, fixed model-independent codebook), after a randomized Hadamard rotation and a per-channel block-mean subtraction; each token row scaled by its standard deviation. A BF16 sink and a BF16 recent window stay uncompressed; a block is sealed only once all its tokens exist. Decode kernels "read the codes directly and reconstruct values in registers without writing them back to memory". Claims: KV memory 6.6x smaller; "as little as 0.37 points" lost on Qwen3-14B; peak decode throughput at 64K context 2.81x BF16 at 4 bits and 3.44x at 2 bits; "effectively lossless at three bits and above"; sealing kernel 2.3x faster than CPTC's native kernel on H100. Calibration-free. Hardware for the end-to-end throughput number not found in the part read. First 16 tokens are 1.5% of the cache but 38% of attention-output error at 2-bit keys (Qwen3-8B, AIME-25).
value_to_us   The strongest published claim that a low-bit KV kernel can be faster than bf16 at long context, which is the opposite of the engine's M4 result and of LIT-A-ATTN-12. The mechanism that would explain it is the one our falsified run pointed at: decode is bandwidth bound (INHERITED: 67.1 MB of K+V per step at 32k), so fewer bytes win only if the decoder keeps up with the memory bus. Their design choices map onto our page model: seal whole pages (our P=16) after they fill, keep sink and recent pages bf16, decode in registers. Worth a kernel-level read of the full paper before any S5 reopening.
disposition   challenger arm candidate for a lossy KV tier (would need a prereg with S1 exact decode as control). Not adoptable today: no code, eleven days old, throughput hardware unverified by us.
repro         code not public; not reproduced by us
conflicts     LIT-A-ATTN-12 (4-bit is slower per step on MI355X); LIT-A-ATTN-16 (throughput parity only)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract to section 2.1 verbatim; appendix and limitations unread.
```

```text
id            LIT-A-ATTN-14
aspect        A-ATTN, A-KERN
title         InnerQ: Hardware-Aware Tuning-Free Quantization of KV Cache for Large Language Models
authors       Mohammadreza Tayaranian, Amir Ardakani, Warren J. Gross (McGill University)
venue         arXiv 2602.23200 (version unknown)
date          first posted unknown (id implies February 2026); read 2026-12-12
links         https://arxiv.org/abs/2602.23200 ; code: not found
evidence      preprint
claims        Group-wise integer quantization along the inner (channel) dimension, group 32, so one scale covers a contiguous run the kernel reads in order. Keys 3-bit per-token groups; values 2 or 3 bit per-channel groups; first 32 and last 96 tokens stay FP16. Fused kernel dequantizes and multiplies against an FP16 vector. On an NVIDIA Jetson edge platform at batch 1: average 2.7x speedup over the FP16 baseline and about 1.3x over prior KV quantization (KIVI, a community TurboQuant). GSM8K average over five models: FP16 26.52, KIVI 22.08, TurboQuant 25.50, InnerQ_Base 26.16. Accuracy was measured with "a simulated quantized KV cache", not through the real kernel.
value_to_us   Closest hardware analogue to our target among the quantization papers: a unified-memory edge device at batch 1, where decode attention is limited by memory bandwidth. Their layout argument is the same defect our M4 receipt names (a serial loop over D, half-empty tiles): put the scale groups along the direction the kernel vectorises. Informs the layout of any int4 kernel rewrite.
disposition   idea only (layout rule). Lossy; accuracy not measured through the real kernel.
repro         code not public; not reproduced by us
conflicts     LIT-A-ATTN-12 on whether low-bit decode is faster than full precision (different hardware class: Jetson vs MI355X)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 73k characters verbatim; the per-layer latency table came from an automated summary and is left out.
```

```text
id            LIT-A-ATTN-15
aspect        A-ATTN, A-KERN, A-PREFIX
title         Optimizing Inference for Long Context and Large Batch Sizes with NVFP4 KV Cache
authors       Eduardo Alvarez, Wei-Ming Chen, Huizi Mao (NVIDIA)
venue         NVIDIA Technical Blog
date          2025-12-08; read 2026-12-12
links         https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/ ; https://github.com/NVIDIA/TensorRT-Model-Optimizer
evidence      technical report (vendor blog)
claims        KV stored in NVFP4 (4-bit with block scaling and FP8 E4M3 scale factors) "reduces the memory footprint of the KV cache by about 50% compared to FP8 KV cache", accuracy loss "less than 1%" against BF16 and FP8 on LiveCodeBench, MMLU-PRO, MBPP, Ruler 64K (Qwen3-480B-A35B). "Up to 3x" better TTFT and 20% higher cache hit rate against FP8 KV. On Llama 3.3 70B MMLU: FP8 about 82.5%, NVFP4 about 81.9%, MXFP4 about 77.8%. Blackwell GPUs. Stated limit: "the current implementation of NVFP4 KV cache requires that values be dequantized from NVFP4 to FP8 before attention". Enabled through PTQ or QAT with a calibration pass.
value_to_us   States the shipping CUDA baseline for 4-bit KV, and that it does not compute on codes: the gain is capacity and cache hits, not kernel time. Also the only source here with a direct NVFP4 versus MXFP4 accuracy comparison, which matters because our E8M0 power-of-two scale is the MX-style choice.
disposition   baseline (T-CUDA). The MXFP4 accuracy gap is a caution on our E8M0 scale format.
repro         tooling public; not reproduced by us
conflicts     none on mechanism; agrees with LIT-A-ATTN-12 that the win is capacity
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full page; chart values are approximate as printed.
```

```text
id            LIT-A-ATTN-16
aspect        A-ATTN
title         E8 Lattice Key Quantization for Low-Bit KV-Cache Compression
authors       Sasho Nedelkoski, Alexander Acker, Soeren Becker, Dominik Scheinert, Odej Kao
venue         arXiv 2610.15384v1; header reads "SLMs for Agentic Systems, Paris, France, 2026 (extended version)"
date          2026-10-11 (v1 read)
links         https://arxiv.org/abs/2610.15384 ; code: not found
evidence      preprint (workshop extended version)
claims        Keys rotated by a shared random orthogonal matrix, split into 8-dimension blocks, each replaced by a 16-bit index into a fixed E8-derived codebook of 65,536 codewords (2 bits/dim, 2.25 effective). Scores by asymmetric table lookup: per query block, dot products with all codewords are precomputed, "replacing an 8-dimensional dot product with a lookup". About 6x KV compression, about 20% smaller than scalar 3-bit keys with 2-bit values. Attention KL 0.045 against 0.091 (scalar k3v2) and 0.224 (KIVI k2v2). Better perplexity than scalar k3v2 in 80% of model, dataset and context settings over five models. Single A100, single sequence: throughput parity with fp16 (Llama-3.1-8B, 89.0 tok/s both at 1K).
value_to_us   A score path with no multiply per key block. On a GPU the 65,536-entry table per query block is a gather workload, which is the access pattern Metal handles worst; the paper measures parity, not a gain. Records that lattice codes buy rate, not speed.
disposition   idea only. No measured kernel gain; paged attention explicitly left to future work by the authors.
repro         code not public; not reproduced by us
conflicts     LIT-A-ATTN-13 (claims speed from low-bit codes; this reports parity)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract to section 3.2 verbatim; results tables from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-17
aspect        A-ATTN
title         TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate
authors       Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni
venue         arXiv 2504.19874v1; listed as an ICLR 2026 poster on iclr.cc
date          2025-04-28 (v1 read)
links         https://arxiv.org/abs/2504.19874 ; code: none from the authors found (several third-party packages exist)
evidence      peer reviewed (ICLR 2026 per the conference site; the arXiv version was the one read)
claims        Data-oblivious quantizer: a random rotation makes coordinates follow a known Beta law, then a precomputed Lloyd-Max scalar quantizer per coordinate; for inner products an MSE stage plus a 1-bit QJL residual gives an unbiased estimate. Abstract: "for KV cache quantization, we achieve absolute quality neutrality with 3.5 bits per channel and marginal quality degradation with 2.5 bits per channel". Evaluated on needle-in-a-haystack and LongBench (section headings; the result tables were not in the part read).
value_to_us   The reference point every 2026 KV quantization paper compares against (12, 14, 16 all do). Its unbiased inner-product estimator is the principled answer to the key-noise bias described in LIT-A-ATTN-19. Later papers that implemented it as a kernel report it slow (2.45x the FP8 kernel time in LIT-A-ATTN-12).
disposition   baseline for accuracy at a given bit rate; reject as a kernel design on the evidence of 12 and 14.
repro         no author code; not reproduced by us
conflicts     LIT-A-ATTN-12 and 14 disagree on its effective bit rate (3.5 vs 3.75) and both find it slower than simpler formats
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and the first third of the HTML.
```

```text
id            LIT-A-ATTN-18
aspect        A-ATTN, A-PREFIX
title         Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs
authors       Minseok Shin (Horcrux Technologies, Seoul)
venue         arXiv 2611.38968 (id taken from the URL; no arXiv stamp on the copy read; version unknown)
date          first posted unknown (id implies November 2026); read 2026-12-12
links         https://arxiv.org/abs/2611.38968 ; https://github.com/skytinstone/hybridquant (commit unknown)
evidence      preprint, single author
claims        Calibration-free store-time quantization of both the KV cache and the Gated DeltaNet recurrent state in Qwen3.5 hybrids, simulated in PyTorch on one A100. "4-bit KV costs at most 0.03 nats"; "4-bit state costs about one nat". On Qwen3.5-4B: KV 4-bit plus state 8-bit gives 40% memory at +0.003 nats; state at 8 bits without error feedback drops GSM8K from 0.600 to 0.345, and error feedback (a full-precision rounding residual per layer) restores it. A Mamba-2 control (Falcon-H1-1.5B) tolerates a 4-bit state (+0.004).
value_to_us   The engine discovers Full, Sliding, GatedDelta and Mamba2 blocks (INHERITED, `discover.rs`). This is the only source found on precision for the recurrent state. Its finding is a design constraint: the gated-delta state is rewritten every token, so quantization error compounds, unlike KV which is written once. Any lossy tier must treat recurrent state separately from KV, and the persistence path must store it exactly.
disposition   idea only (constraint recorded). Simulated quantization, one seed, one model family.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract to section 6.6 verbatim.
```

```text
id            LIT-A-ATTN-19
aspect        A-ATTN
title         Quantized Keys Steal Attention: Bias Correction for KV-Cache Compression in Video Diffusion
authors       Tuna Tuncer, Felix Becker, Thomas Pfeil (TUM and Tensordyne)
venue         arXiv 2605.26266v1
date          2026-05-25 (v1 read)
links         https://arxiv.org/abs/2605.26266 ; code: not found
evidence      preprint
claims        Zero-mean quantization noise on cached keys passes through the convex exponential of softmax and inflates the expected weight of quantized tokens against unquantized recent ones (a Jensen bias, "attention stealing"). Fix: subtract about half the score-space noise variance per score, computed from the step sizes and the query norm, with no extra storage. On MAGI-1 with 2-bit keys: PSNR 23.17 to 24.08, VBench 76.67 to 77.86 (BF16 78.27). Video diffusion only, no LLM result.
value_to_us   A one-line correction inside the score loop for any kernel that mixes quantized pages with bf16 sink and recent pages, which is exactly the layout in 12, 13 and 14 and in our page model. Not shown on LLMs.
disposition   idea only, to include as a factor if a lossy KV arm is ever preregistered.
repro         not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract and section 3 verbatim.
```

```text
id            LIT-A-ATTN-20
aspect        A-ATTN, B-DAG
title         TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks
authors       Hanzhang Shen, Haoran Wu, Yiren Zhao, Robert Mullins (University of Cambridge; Zhao at Imperial College London)
venue         arXiv 2605.17170v1
date          first posted unknown (id implies May 2026); v1 read 2026-12-12
links         https://arxiv.org/abs/2605.17170 ; code: not found
evidence      preprint
claims        Per-token mixed INT2/INT4 precision chosen from a tag on three axes: recency, modality, and semantic role of the span. A sensitivity table per tag is measured offline on 5% of the workload. Fused Triton decode kernel unpacks on the fly inside flash-decoding splits; prefill dequantizes the prefix to FP16 and runs FlashInfer. Abstract: "matches the accuracy of SGLang with BF16 KV cache while supporting 4.5x KV cache size and achieving 30% higher end-to-end throughput". Throughput on OSWorld trajectories against BF16: 1.26x (Qwen3-VL-8B, B200), 1.52x (Qwen3-VL-32B, H100). The authors' own per-category table shows the mixed setting below BF16 on some categories.
value_to_us   Precision assigned by span role is the same axis as ONE_MIND 3.5, where nodes of the typed DAG are spans by kind (system, tool schema, document, turn, tool result). If a lossy tier is ever admitted, the DAG node type is a ready-made tag for a precision policy, and the kernel consequence is that one decode pass must handle pages of different formats.
disposition   idea only, cross-referenced to B-DAG. Needs calibration per workload; lossy.
repro         not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 52k characters verbatim.
```

#### Sparse attention at decode time

All methods in this group are lossy against dense attention unless stated. Under ONE_MIND 3.4 item 3 none can enter the default path; each is at most an opt-in arm behind a preregistered tolerance. They are recorded because several now report real wall-clock gains in serving engines, and because served models have started to ship with sparse attention built in.

```text
id            LIT-A-ATTN-21
aspect        A-ATTN
title         MOIRA: Mass-Oriented Indexing with Ragged Attention for Long-Context Decoding
authors       unknown (the page read gives one unseparated string: "Dich Nhat Minh Nguyen Tran Dang Duong Nguyen")
venue         arXiv 2610.04313 (id from the URL; version unknown)
date          first posted unknown (id implies October 2026); read 2026-12-12
links         https://arxiv.org/abs/2610.04313 ; code: not found
evidence      preprint
claims        Training-free sparse decode inside vLLM. For each request, layer and KV head, keep the fewest 64-token pages whose estimated share of attention mass reaches a target gamma. Mass per page is estimated from the page's per-channel key mean and variance; the cut is found by bisection, not sorting. A "self-planning" kernel launches a fixed number of thread blocks per row, each reads the row's page count from GPU memory and exits if it has no work, so the step stays inside CUDA graphs. H200, vLLM 0.30, bf16, RULER at 128k: Llama-3.1-8B dense 71.51 at 19.0 ms per token; gamma 0.99 gives 71.83 at 7.7 ms (2.46x) reading 27.4% of pages. Qwen3-4B: 83.62 dense, 83.70 at gamma 0.99 (2.25x). At gamma 1 the output matches FlashAttention-3 to within one bf16 ulp. Stated limits: slower than dense at concurrency 1 up to about 32k; saves bandwidth, not memory; two small models, one GPU.
value_to_us   The most engine-shaped of the sparse methods: page granular, per-page statistics computed once when a page fills, a quality knob expressed as attention mass rather than a fixed k, and a kernel that degenerates to dense at gamma 1. Page statistics (mean and variance of keys) are a natural field on a sealed page in our page pool. The reported loss at concurrency 1 below 32k matters for us, since single-stream is the T-M1 case.
disposition   challenger arm candidate for an opt-in lossy long-context mode, with gamma as the preregistered tolerance; control arm is exact S1
repro         code not found; not reproduced by us
conflicts     LIT-A-ATTN-22 and 23 argue selection needs a verified error bound; this uses an estimate with no certificate
read_by       Claude cloud session for Stewart, 2026-12-12. Read: HTML, main body verbatim; limitations from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-22
aspect        A-ATTN
title         vAttention: Verified Sparse Attention (ICLR 2026 listing: "vAttention: Verified Sparse Attention via Sampling")
authors       Aditya Desai, Kumar Krishna Agrawal, Shuo Yang, Alejandro Cuadron, Luis Gaspar Schroeder, Matei Zaharia, Joseph E. Gonzalez, Ion Stoica
venue         arXiv 2510.05688v1; ICLR 2026 poster per iclr.cc
date          2025-10-07 (v1 read)
links         https://arxiv.org/abs/2510.05688 ; https://github.com/xAlg-ai/sparse-attention-hub
evidence      peer reviewed (per the ICLR listing; the arXiv v1 was read)
claims        Top-k alone fails when attention is spread out, sampling alone fails when it is peaked. Keep the predicted heavy tokens deterministically and sample the rest, with the sample size chosen to meet a user-set (epsilon, delta) error bound per head. Matches full-model quality "with upto 20x sparsity"; on RULER-HARD at 32K improves over HashAttention by up to 4.5 points. No wall-clock results are reported.
value_to_us   The source of the idea that a sparse kernel should carry an explicit error contract. An (epsilon, delta) bound is the kind of tolerance ONE_MIND requires a lossy path to preregister. No speed evidence.
disposition   idea only (error contract for any sparse arm)
repro         code public; not reproduced by us
conflicts     shares a name with LIT-A-ATTN-07, which is unrelated
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first third of the HTML verbatim.
```

```text
id            LIT-A-ATTN-23
aspect        A-ATTN
title         Coverage-Verified Sparse Attention: Closed-Loop Quality Control for Long-Context LLM Decoding
authors       Yan-Cheng Li, Chun-Yi Lee (National Taiwan University)
venue         arXiv 2611.10634 (version unknown)
date          first posted unknown (id implies November 2026); read 2026-12-12
links         https://arxiv.org/abs/2611.10634 ; code: not found
evidence      preprint
claims        Score 16-token pages by the maximum query-key product, attend the top pages, then measure coverage c, the softmax mass on what was selected. An exact identity ties the output error to (1 - c). Heads below a coverage threshold of 0.90 get more pages. Scoring and the check run every 4 steps and selections are reused between. Training-free. LongBench average over three 7B-class models: dense 41.83, this method 40.70 while reading 11.7% of KV; fixed-budget baselines lose 3 to 5 points. Median decode-step speedup on H200, Qwen2.5-7B, batch 8: 3.07x at 32K, 4.44x at 65K, 6.21x at 128K. The authors say the page-level check "tends to over-accept".
value_to_us   Same page size as the engine (16 tokens) and a closed loop: measure the mass actually covered, repair if short. Coverage is computed from quantities the split-K kernel already produces (the partial softmax sums per split), so the check is nearly free in a 2-pass kernel. Reads fall, memory does not.
disposition   idea only; pairs with LIT-A-ATTN-21 as the verification half of any sparse arm
repro         code not found; not reproduced by us
conflicts     LIT-A-ATTN-21 (no verification step)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first third of the PDF verbatim; an appendix baseline table in the automated summary disagreed with the main table and is not used.
```

```text
id            LIT-A-ATTN-24
aspect        A-ATTN, A-PREFIX
title         Verify Before You Fetch: Reliable KV Cache Compression for LLM Inference
authors       Gaurav Kumar, Agniva Chowdhury, Devanshu Jha, Kumar Krishna Agrawal, Aditya Desai
venue         arXiv 2611.11319 (version unknown)
date          first posted unknown (id implies November 2026); read 2026-12-12
links         https://arxiv.org/abs/2611.11319 ; https://github.com/epsilon-prime/verifiedKV
evidence      preprint
claims        Keep a sampled subset of tokens on the GPU and the full KV in host memory. Each step, estimate the attention denominator with a certificate of relative error; if the certificate fails, fetch more tokens, located through a 2-bit sketch of a quarter of the key channels (1.76% of the cache). "90-100% of dense quality at 32K context length" while "reducing the GPU memory footprint by 8-32x", fetching 2% to 23% of the cache per token. In vLLM on one H100 it decodes 1.6x faster than full offload. Stated limit: the sketch's own error is outside the certificate.
value_to_us   A tiered design where the decision to touch the slow tier is made by the attention kernel with a bound. On unified memory there is no host-to-GPU copy, so the relevant tier boundary for us is RAM to SSD (the engine's SSD KV tier). The pattern, sketch resident and payload fetched on a failed certificate, is the part that transfers. Primary home is A-PREFIX.
disposition   idea only, cross-referenced to A-PREFIX
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first half of the PDF verbatim.
```

```text
id            LIT-A-ATTN-25
aspect        A-ATTN
title         UNIQUE: Universal Top-k Sparse Attention for Training-free Inference and Sparsity-aware Training
authors       Keqi Deng, Shaoshi Ling, Ruchao Fan, Jinyu Li (Microsoft)
venue         arXiv 2605.27740 (version unknown)
date          first posted unknown (id implies May 2026); read 2026-12-12
links         https://arxiv.org/abs/2605.27740 ; code: not found
evidence      preprint
claims        Per page, cache the key mean and one scalar spread. Score a page as query dot mean plus 0.5 times query norm times spread; take the maximum over the query heads of a GQA group; pick the top pages with a two-round 8-bit radix select; gather page ids through the page table inside the kernel. "Up to 11.4x" attention-kernel speedup over dense FlashInfer at 32K (H100, batch 80, page size 8, budget 512). End-to-end 5.3x on a synthetic 16-layer configuration. RULER-32K: full 93.15, this method 90.78 at budget 512 and 92.53 at 2048. The budget unit is inconsistent in the paper (pages in the text, tokens in a caption).
value_to_us   Shows the selection step as kernels (fused scoring, radix top-k) with measured costs, and the same per-page summary as LIT-A-ATTN-21. Its fixed budget is the weaker contract compared with a mass target.
disposition   idea only (radix top-k and fused page scoring as kernel techniques)
repro         code not found; not reproduced by us
conflicts     abstract says "at least" 5.3x end to end where the body says "up to"
read_by       Claude cloud session for Stewart, 2026-12-12. Read: about 40k of 51k characters verbatim.
```

```text
id            LIT-A-ATTN-26
aspect        A-ATTN
title         Joint Subspace Sparse Attention for Efficient Long-Context Decoding
authors       Jiwon Song, Yoongon Kim, Jae-Joon Kim (Seoul National University)
venue         arXiv 2610.19026 (version unknown)
date          first posted unknown (id implies October 2026); read 2026-12-12
links         https://arxiv.org/abs/2610.19026 ; https://github.com/jiwonsong-dev/JSSA
evidence      preprint
claims        Training-free token-level selection: keep an FP8 copy of every key projected onto a rank-32 subspace fitted in closed form from calibration queries and keys (at most 6.25% of the BF16 KV). At decode, the mean query of a GQA group scores the projected keys, the top B positions per KV head are selected, and a gather-free kernel reads full K/V in place. On one B200 at 128K with B = 2048: up to 1.51x (Qwen3-8B), 1.88x (Gemma4-26B), 6.43x (GLM-4.7-Flash) over full-KV decode. On 700B-class models it reaches 96.1% to 99.2% of the throughput of natively trained sparse attention. LongBench at a 256-token budget is within 0.67 points of full attention on three models.
value_to_us   Evidence that a cheap side index (a thin projected key) recovers most of what a trained indexer gives. The side index is a second, smaller key stream per page, which our page layout could hold. Needs a calibration pass per model, which our discovery step would have to own.
disposition   idea only
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-28 and 29 (trained indexers) on whether training is needed
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 105k characters verbatim.
```

```text
id            LIT-A-ATTN-27
aspect        A-ATTN, A-SPEC
title         Predict, Reuse, and Repair: Accelerating Dynamic Sparse Attention for Long-Context LLM Decoding
authors       Tianyu Wang, Gourav Rattihalli, Aditya Dhakal, Junbo Li, Zhiwei Ren, Dejan Milojicic, Longfei Shangguan
venue         arXiv 2606.30389v1
date          2026-06-29 (v1 read)
links         https://arxiv.org/abs/2606.30389 ; https://github.com/Tianyu9748/Incremental_FlashAttention
evidence      preprint
claims        In block-sparse decode the selection step is serial with attention and takes up to 41% of per-token latency. About 68% of selected blocks repeat between consecutive steps. So predict the block set with a moving average, start attention on the prediction while the real selection runs, then attend only the missed blocks and merge them through the online-softmax statistics. Because every truly selected block ends up included, accuracy is unchanged against the sparse baseline. Abstract: "reduces per-token decoding latency by up to 40%". H100, FlashInfer block-sparse backend.
value_to_us   The merge of a late partial result into an already computed one is exactly the reduce stage of a 2-pass split-K kernel. It shows the partial softmax state is a general composition point: speculative work can be added or corrected after the fact without recomputing. That property is also what a propose, verify, accept loop (ONE_MIND 3.4 item 4) needs from the attention kernel.
disposition   idea only (partial-state merge as an interface of the decode kernel)
repro         code public; not reproduced by us
conflicts     the paper's introduction and its results table give different average speedups (1.42x and 1.56x against 1.35x and 1.47x)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first third of the HTML verbatim.
```

```text
id            LIT-A-ATTN-28
aspect        A-ATTN, A-ADAPT
title         DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models
authors       DeepSeek-AI (individual list not read)
venue         arXiv 2512.02556v1
date          2025-12-02 (v1 read)
links         https://arxiv.org/abs/2512.02556 ; reference implementation https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference
evidence      technical report
claims        DeepSeek Sparse Attention: a "lightning indexer" scores every earlier token with a few small heads (a ReLU of a query-key product, runnable in FP8), and the main attention runs only over the top-k scored tokens, 2048 per query in training. Core attention falls from O(L^2) to O(Lk). The indexer "still has a complexity of O(L^2)". The model was converted from a dense checkpoint by training the indexer against the dense attention distribution, then training everything sparse. No substantial quality loss reported against the dense parent at 128K.
value_to_us   A served model family whose attention is sparse by construction. An engine that is "model agnostic by discovery" (ONE_MIND 3.4 item 2) has to recognise an indexer block and run score, top-k, then gather-attend exactly as trained; for these models that is the exact path, not an approximation. The engine's `discover.rs` knows Full, Sliding, GatedDelta and Mamba2 only. These models are far beyond T-M1 and T-MAC, so this is a registry gap, not near-term kernel work.
disposition   idea only; record as a missing block kind for A-ADAPT
repro         weights and reference code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: sections 2.1 to 2.3 verbatim.
```

```text
id            LIT-A-ATTN-29
aspect        A-ATTN
title         Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention
authors       Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean Wang, Zhiping Xiao, Yuqing Wang, Chong Ruan, Ming Zhang, Wenfeng Liang, Wangding Zeng
venue         arXiv 2502.11089v2; ACL 2025 (aclanthology.org/2025.acl-long.1126)
date          2025-02-16 first posted; v2 of 2025-02-27 (abstract page) and v1 body read
links         https://arxiv.org/abs/2502.11089 ; code: not found
evidence      peer reviewed
claims        Three attention paths per layer, combined by learned gates: compressed block tokens, a few selected fine-grained blocks, and a sliding window. Selection is by contiguous block and is shared by all query heads of a GQA group, so the kernel loads each selected KV block once per group. Trained from scratch on a 27B model; matches or exceeds full attention on the benchmarks reported; "perfect accuracy" on 64k needle retrieval. Kernel speed is compared on A100 with Triton. The decode speedups (up to 11.6x at 64k) are, per the summary of the paper's table, expected values from memory-access volume, not measurements.
value_to_us   States the hardware rule that the later sparse papers follow: select contiguous blocks, and make every query head in a group select the same ones, so reads are sequential and shared. Our S1 kernel reads K/V once per KV head for the whole group already; any sparse arm should keep that.
disposition   idea only (block-contiguous, group-shared selection as a kernel rule)
repro         no code found; not reproduced by us
conflicts     LIT-A-ATTN-28 selects individual tokens rather than blocks
read_by       Claude cloud session for Stewart, 2026-12-12. Read: v2 abstract page and the first third of the v1 body verbatim; benchmark numbers come from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-30
aspect        A-ATTN, A-SPEC
title         Sparse Attention Still Has a Dense Problem (blog for "SPIN: Shadow Predictive Indexer for Sparse Attention", arXiv 2610.09025, not read)
authors       Yao Fu, Jiahan Chang, Yueying Li, Ritchie Zhao, Bita Darvish Rouhani (NVIDIA)
venue         NVIDIA research blog
date          2026-10-31; read 2026-12-12
links         https://research.nvidia.com/labs/nemotron/spin/
evidence      technical report (vendor blog; the paper itself was not read)
claims        In models with a trained indexer, the indexer still scores every context token at every step in every sparse layer, and "remains a major contributor to decode latency at 512K-1M tokens". SPIN predicts which KV blocks matter from moving averages of past indexer scores and lets the indexer score only those, plus a few random blocks. No retraining. Serving DeepSeek-V4 Flash in vLLM on eight B300 GPUs at 512K context and 96 concurrent requests: 40% block sparsity gives +8.4% output throughput at 59.32 against 59.57 task score; a per-layer budget gives +13.9%.
value_to_us   Confirms from a second vendor that sparse attention moves the dense cost into the selector, and that temporal reuse of selections is the remedy (also LIT-A-ATTN-27). Blocks are sized to the KV page. Relevant only once an indexer block kind exists in the engine.
disposition   idea only
repro         not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full blog post. The linked paper was not read.
```

Related sources read but not given a full record, with the reason:

- "SGLang Day 0 Support for DeepSeek-V3.2 with Sparse Attention" (SGLang Team blog, 2025-09-29, https://lmsys.org/blog/2025-09-29-deepseek-V32). No measurements. Useful fact: the serving pool holds two page sizes at once, 64 for indexer keys and 1 for the token-level sparse read, and a separate key-scale cache for the indexer.
- "DeepSeek-V4: a million-token context that agents can actually use" (Hugging Face blog by Ben Burtenshaw, 2026-04-24, https://huggingface.co/blog/deepseekv4). Secondary source for the V4 report, which was not read. It states that V4 alternates a 4x-compressed sparse attention with a 128x-compressed dense one, stores most KV in FP8 with BF16 for the RoPE dimensions, and runs the indexer in FP4.
- "FlashMemory-DeepSeek-V4: Lightning Index Ultra-Long Context via Lookahead Sparse Attention" (Yan Wang and 14 co-authors, arXiv 2606.09079, version unknown). Runs an indexer every 64 steps to decide which compressed KV stays on the GPU; reports 2.8x aggregate throughput at 1M context on eight H20 GPUs and a fall from 76.0% to 48.0% on one retrieval benchmark. The authors state the project is suspended. Belongs to A-PREFIX if anywhere.
- "SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference" (Yaosheng Fu, Guangxuan Xiao, Xin Dong, Song Han, Oreste Villa; arXiv 2606.04511v1, 2026-06-03; https://github.com/NVlabs/SparDA). Adds a trained "forecast" projection so layer l chooses the blocks for layer l+1 and host-to-GPU prefetch overlaps compute. The benefit is in hiding a host-to-GPU copy that unified memory does not have.
- "LycheeDecode: Accelerating Long-Context LLM Inference via Hybrid-Head Sparse Decoding" (Gang Lin and six co-authors, arXiv 2602.04541v1, 2026-02-04). A few trained "retrieval heads" attend densely and choose tokens that the other heads reuse; up to 2.7x end to end at 128K against FlashAttention-2. Requires training head roles per model.

#### Linear and gated-delta recurrences, sliding and hybrid attention

```text
id            LIT-A-ATTN-31
aspect        A-ATTN, D-ARCH
title         Gated Delta Networks: Improving Mamba2 with Delta Rule
authors       Songlin Yang, Jan Kautz, Ali Hatamizadeh
venue         arXiv 2412.06464v3; ICLR 2025
date          2024-12-09 first posted; v3 of 2025-03-06 read
links         https://arxiv.org/abs/2412.06464 ; https://github.com/NVlabs/GatedDeltaNet
evidence      peer reviewed
claims        Per head, a state matrix S updated each token as S_t = S_{t-1}(alpha_t(I - beta_t k_t k_t^T)) + beta_t v_t k_t^T: a scalar gate decays the memory and a delta-rule term overwrites one key-value association. Prefill and training are parallelised chunk by chunk with a triangular solve inside each chunk and a state hand-off between chunks. At 1.3B parameters it beats Mamba2 and DeltaNet on language modelling and long-context retrieval, and hybrids with sliding-window attention beat a Transformer baseline on the reported averages. All speed figures are training throughput on one H100; nothing on decode or serving.
value_to_us   The definition of the block the engine discovers as `GatedDelta` (INHERITED: `discover.rs` maps `linear_attention` to it and sizes its state as Hv x Dk x Dv plus conv history). It fixes the two kernels the block needs: a serial per-token state update for decode, and a chunkwise form for prefill whose floating-point order differs from the serial one.
disposition   adopt as the reference definition for the gated-delta block kind (it is what the served models implement, not a choice of ours)
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and PDF body verbatim.
```

```text
id            LIT-A-ATTN-32
aspect        A-ATTN, D-ARCH
title         Kimi Linear: An Expressive, Efficient Attention Architecture
authors       Kimi Team: Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, Dehao Zhang, Yizhi Zhang, T.Y. Liu, Haiming Wang, Shengjun Fang, Weiran He, Shaowei Liu, Yiwei Li, Jianlin Su, Jiezhong Qiu, Bo Pang, Junjie Yan, Zhejun Jiang, Weixiao Huang, Bohong Yin, Jiacheng You, Chu Wei, Zhengtao Wang, Chao Hong, Yutian Chen, Guanduo Chen, Yucheng Wang, Huabin Zheng, Feng Wang, Yibo Liu, Mengnan Dong, Zheng Zhang, Siyuan Pan, Wenhao Wu, Yuhao Wu, Longyu Guan, Jiawen Tao, Guohong Fu, Xinran Xu, Yuzhi Wang, Guokun Lai, Yuxin Wu, Xinyu Zhou, Zhilin Yang, Yulun Du
venue         arXiv 2510.26692v2 (technical report)
date          2025-10-30 first posted; v2 of 2025-11-01 read
links         https://arxiv.org/abs/2510.26692 ; https://github.com/MoonshotAI/Kimi-Linear ; kernel https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda
evidence      technical report with public weights and kernel
claims        Kimi Delta Attention replaces the scalar decay of the gated delta rule with a per-channel decay. The model interleaves 3 such layers per 1 full-attention layer; the ablation finds 3:1 best among 1:1, 3:1, 7:1 and 15:1. State per head is 128 x 128 and fixed. Abstract: "reducing KV cache usage by up to 75%" and "up to 6 times decoding throughput for a 1M context". The paper's own sections disagree on the decode number: the 6.3x is called theoretical and depends on larger batches, while the batch-1 measurement in the text is 2.3x at 1M. Prefill is 2.3x faster than full attention at 512k and 2.9x at 1M. The authors write that linear attention "remains limited by current hardware implementations and the absence of optimized inference infrastructure".
value_to_us   Sets the layer mix an engine should expect from current hybrids: three quarters of layers are fixed-state recurrences and one quarter is full attention over a growing KV. For such a model the paged decode kernel serves only a quarter of the layers, and the rest of the step is state reads and writes. The authors' remark about missing inference infrastructure is a direct statement of an open gap.
disposition   adopt per-channel decay as a variant the gated-delta kernel must cover (model-agnostic discovery); baseline claims not adopted because the paper's decode numbers are inconsistent
repro         weights and kernel public; not reproduced by us
conflicts     internal: 6x, 6.3x (theoretical) and 2.3x (batch 1) for the same decode comparison
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and PDF body through section 7.2 verbatim.
```

```text
id            LIT-A-ATTN-33
aspect        A-ATTN, A-SPEC, A-SCHED
title         KVBuffer: IO-aware Serving for Linear Attention
authors       Longwei Zou, Lin Zhong (Yale University)
venue         arXiv 2605.19049 (version unknown); footer reads "40th Conference on Neural Information Processing Systems (NeurIPS 2026)"
date          first posted unknown (id implies May 2026); read 2026-12-12
links         https://arxiv.org/abs/2605.19049 ; code: not released at submission
evidence      peer reviewed (per the paper's footer; acceptance not independently checked)
claims        Decoding a linear-attention layer token by token reads and writes the whole state matrix every step, which is memory traffic of order d^2 per head. Instead, keep a small paged buffer of recent keys and values beside the state: compute each output from the state plus the buffer, and fold the buffer into the state in one batch when it fills (buffer near 2*sqrt(d) tokens). For speculative verification, buffer the draft tokens and update the state only with the accepted ones, so no per-draft copies of the state exist. Implemented in SGLang. Kernel latency at batch 512 falls to 0.17x to 0.55x of the recurrent kernel on four models; end-to-end batch decoding 1.18x to 1.47x; verifying 8 draft tokens on Qwen3.5-4B is 2.77x faster at kernel level. A gated-delta layer state in Qwen3-Next is 2 MB, and verifying 4 drafts the naive way costs 294.75 MB per request. The state is FP32, buffered K/V are BF16.
value_to_us   The best published decode method found for the gated-delta block. It treats the recurrence the way a split-K kernel treats KV: by bytes moved per token. It also gives the speculative path for these layers a clean form, which ONE_MIND 3.4 item 4 needs (one propose, verify, accept, write-back contract): accepted drafts are committed by a buffer fold, rejected ones are dropped with no rollback. The buffer is a short paged KV, so it can live in our page pool. Caveat for exactness: folding a buffer in one batch reorders fp32 arithmetic against the token-serial update, so the result is not bitwise equal to the serial kernel; one of the two must be declared the reference.
disposition   challenger arm: buffered chunkwise decode for gated-delta layers against the token-serial kernel, with the exactness reference declared before the run
repro         code not public; not reproduced by us
conflicts     LIT-A-ATTN-35 keeps the serial kernel for decode and speculative verification because the chunked form can flip near-tie tokens
read_by       Claude cloud session for Stewart, 2026-12-12. Read: main text verbatim.
```

```text
id            LIT-A-ATTN-34
aspect        A-SPEC, A-ATTN
title         SpecLA: Efficient Speculative Decoding for Linear-Attention Models
authors       Zhibin Wang, Fuliang Liu, Xuying Han, Xue Li, Zhaohua Yang, Rong Gu, Sheng Zhong, Chen Tian
venue         arXiv 2607.16673v1
date          first posted unknown (id implies July 2026); v1 read 2026-12-12
links         https://arxiv.org/abs/2607.16673 ; code: not found
evidence      preprint
claims        Verification kernels for gated-delta targets under draft trees: a state-resident serial kernel, a tree-masked parallel kernel, and a hybrid that splits the tree into chains. Instead of snapshotting the state per draft or replaying tokens, it buffers the per-token update factors and applies only the accepted path inside the next verification call. On one H100 with a 1.3B gated-delta model: "up to 1.70x end-to-end speedup over autoregressive decoding"; reusing buffered factors takes 8.62 ms where token replay takes 29.73 ms; the factor buffer for 8 drafts is 128.5 KiB per layer against 16 MiB of snapshots. The state is 2 MiB per layer and decode is memory bound.
value_to_us   Independent confirmation of LIT-A-ATTN-33's central move (buffer factors, commit only what is accepted) from a second group, extended to draft trees. Primary home is A-SPEC; recorded here because it changes the decode kernel's interface for gated-delta layers.
disposition   idea only here; hand to A-SPEC
repro         code not found; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: body to section 5.1 verbatim.
```

```text
id            LIT-A-ATTN-35
aspect        A-ATTN, A-KERN
title         Chunking Qwen3.5's gated DeltaNet for 1.5x faster prefill on Apple Silicon
authors       "Rayan" (Prysm; first name only on the page)
venue         Prysm Labs engineering blog
date          2026-07-21; read 2026-12-12
links         https://www.prysmlabs.ai/blog/gated-deltanet-apple-silicon ; https://github.com/prysmlabs-ai/alloy (commit unknown)
evidence      technical report (company blog) with public code
claims        Hand-written Metal kernels for the gated-delta layers of Qwen3.5 0.8B (18 of its 24 layers). Decode: a serial kernel in which one thread owns one 128-float column of one head's state in registers for the whole call. Prefill: two kernels, the first resolving causality inside 8-token chunks in closed form (a triangular inverse evaluated by repeated squaring on SIMD-group matrices, parallel over chunks and heads), the second a serial scan over chunks with the state tile in 32 KB of threadgroup memory. On an M4 Max: prefill of 4096 tokens at 5988 tok/s, decode at 293 tok/s; chunked prefill is 1.54x the serial kernel end to end at 4096 tokens. The chunked kernel "reorders the f32 arithmetic" and can flip an occasional near-tie token, so the serial kernel is kept for decode and for speculative verification. The decode recurrence is 0.44 ms of a 4.0 ms step. The Metal compiler's time grows faster than linearly with shader size, so the scan loop is not unrolled.
value_to_us   The only source found with gated-delta kernels in Metal Shading Language and measured numbers on Apple hardware, and it is public code. It reaches the same rule the engine applies to attention: the serial kernel is the exact reference, the parallel one is a different rounding and needs its own gate. The engine runs gated-delta layers through MLX's own `mx::fast::gated_delta_update` (INHERITED, `rt_mlx_model_executor.cpp`) and has a chunkwise scan benchmark on Metal 4.1 that is not wired in; it owns no decode kernel for this block kind.
disposition   baseline for native gated-delta kernels on Metal (best shipping implementation found for this block kind on Apple Silicon)
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-33 (uses the chunked form for decode)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full post.
```

```text
id            LIT-A-ATTN-36
aspect        A-ATTN, D-ARCH
title         Gemma 3 Technical Report
authors       Gemma Team, Google DeepMind (the arXiv page lists Aishwarya Kamath, Johan Ferret, Shreya Pathak and others, ending with Léonard Hussenot; 116 further authors are not shown on the page)
venue         arXiv 2503.19786v1
date          2025-03-25 (v1 read)
links         https://arxiv.org/abs/2503.19786
evidence      technical report
claims        Five local layers for every global layer, starting with a local one; local layers attend over a sliding window of 1024 tokens. "We observe minimal impact on perplexity when changing this ratio", and the window "can be reduced significantly without impacting perplexity". The stated purpose is to cut KV-cache memory at long context. For the 27B model at 32,768 context the report lists 54.0 GB raw and 72.7 GB with KV in bf16.
value_to_us   The engine discovers `Sliding` layers but the S1 paged kernel rejects windows and falls back to the gather path (INHERITED, S1 design section 3). In this model family five layers in six are sliding, so the fallback is the common case, not the exception. For a sliding layer the kernel needs only the pages that overlap the last 1024 tokens (64 pages of 16), which is a bounded read independent of context length, and pages that fall out of the window can be released.
disposition   adopt as a required kernel case: windowed paged decode (a start offset into the block table) under the same bitwise gate as S1
repro         weights public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and HTML body through section 5.5.
```

Related sources read but not given a full record, with the reason:

- "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention" (Ali Hatamizadeh, Yejin Choi, Jan Kautz; arXiv 2605.22791v1, 2026-05-21; https://github.com/NVlabs/GatedDeltaNet-2). Adds separate per-channel erase and write gates to the recurrence. Results are accuracy and training throughput only. Matters to us only as a third variant of the same state update that discovery may meet.
- "Log-Linear Attention" (Han Guo, Songlin Yang, Tarushii Goel, Eric P. Xing, Tri Dao, Yoon Kim; arXiv 2506.04761v2, 2025-06-05; ICLR 2026 poster per iclr.cc; https://github.com/HanGuo97/log-linear-attention). Keeps a logarithmic number of states per head in a Fenwick-tree partition of the prefix. No served model uses it yet; no inference measurements.
- "RWKV-7 'Goose' with Expressive Dynamic State Evolution" (Bo Peng and 17 co-authors; arXiv 2503.14456v2, 2025-03-30; https://github.com/RWKV/RWKV-LM). A different recurrent family with a 64 x 64 state per head and a transition that is diagonal plus rank one. The engine does not discover it. Its authors note that the kernel is numerically sensitive and that different kernels changed training dynamics.
- "Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search" (Yuxian Gu, Qinghao Hu, Shang Yang, Haocheng Xi, Junyu Chen, Song Han, Han Cai; arXiv 2508.15884v3; NeurIPS 2025 poster per neurips.cc; https://github.com/NVlabs/Jet-Nemotron). Replaces all but two or three attention layers of a pretrained model with a gated-delta block. Its stated takeaway is that "KV cache size is a more critical factor than parameter count for generation throughput" (2,885 tok/s with a 154 MB cache against 61 tok/s with 7,168 MB, one H100, 64K input, maximum batch).
- "vLLM Now Supports Qwen3-Next: Hybrid Architecture with Extreme Efficiency" (vLLM Team blog, 2025-09-11, https://vllm.ai/blog/2025-09-11-qwen3-next). No measurements. Useful facts: vLLM serves the linear layers with Flash Linear Attention Triton kernels, sizes the full-attention block so both layer kinds occupy the same physical block size in one hybrid cache manager, and lists prefix caching for hybrid models as future work.

### A-ATTN.4 What the summaries say when read together

These are observations about the literature. They are inputs to the novelty decision (I6), which is made in ONE_MIND.md, not here.

1. Decode attention is treated everywhere as a memory-bandwidth problem. The 2026 papers report bandwidth utilisation, bytes per step, and KV load time separately from compute (04, 05, 08, 12, 33, 34). The engine's receipts are already in those units.
2. Paging is not where anyone finds kernel speed. A block table costs a little in isolation (05), or is removed altogether by virtual memory (07). The measured gains over a tuned kernel come from scheduling (01, 05) and from reading shared pages once (06).
3. Fewer bytes only become speed when decoding them keeps pace with the memory bus. That is the line between the results that report a gain (08 lossless, 13 trellis codes, 14 on Jetson) and those that report a loss (09, 12, and the engine's S-5). The losing kernels share a diagnosis: unpacking in a serial inner loop or against half-used tiles.
4. Only one compressed-KV decode path is exact (08). Everything else in the quantization and sparse groups changes outputs and would need a preregistered tolerance.
5. Lossy methods converge on the same layout: seal a page when it fills, keep the first tokens and the recent window in full precision, and attach per-page metadata (scales, key mean and variance, a thin projected key). The engine's page pool can carry all of it. The first tokens matter out of proportion (13: 1.5% of the cache, 38% of the error).
6. Recurrent state is not KV. It is rewritten every token, so quantization error compounds (18), and its decode cost is traffic of the whole state per token (33, 34). The published remedies buffer recent tokens and fold them in batches.
7. For recurrent layers, as for attention, the serial kernel is the exact reference and the parallel or chunked kernel rounds differently (33, 35). The two sources disagree on which to use for decode.
8. The partial softmax state (running max, sum, accumulator) has become the standard composition point: split-K reduce (05), prefix-node merge (06), speculative repair (27), coverage checks (23). A kernel that exposes it can take all four.
9. Model shape has moved under the kernels. In current small hybrids the paged full-attention kernel serves a sixth to a quarter of the layers (32, 36). Windowed and recurrent layers are the common case.
10. Headline numbers need their baselines read. Three sources here quote a large factor against a weak baseline or a theoretical estimate (09, 29, 32), and several contain internal inconsistencies, noted in their `conflicts` lines.

```text
id            LIT-A-ATTN-47
aspect        A-ATTN, D-ARCH
title         PolySketchFormer: Fast Transformers via Sketching Polynomial Kernels
authors       Praneeth Kacham, Vahab Mirrokni, Peilin Zhong
venue         ICML 2024, PMLR 235:22748-22770; arXiv 2310.01655v3
date          2023-10-02 first posted; v3 of 2024-03-17
links         https://arxiv.org/abs/2310.01655 ; https://proceedings.mlr.press/v235/kacham24a.html ; https://github.com/google-research/google-research/tree/master/polysketchformer
evidence      peer-reviewed paper with public code
claims        Softmax is replaced by a normalised polynomial of the query-key inner product, of even degree p, over the whole head. On GPT-2-small style models trained on PG-19 and Wiki-40B at contexts up to 32k, polynomial attention of degree 4 or more is reported comparable in quality to softmax. Linear time comes from sketches of the polynomial kernel with approximation guarantees, and a block-based method applies the causal mask without forming the attention matrix. Reported training speed against FlashAttention at 32k context: 2x (proceedings abstract).
value_to_us   Nearest neighbour of §3.7.11. Its kernel keeps the cross-terms between dimensions (a power of the summed inner product), which is what our sum over phase pairs lacks (B3). It reaches linear time by a randomised sketch, so it is approximate; the block-product kernel keeps exact features, a non-negative score and a fixed-point state, and pays (2n+1)^b for it. It also says the quality question was answered for a trained model with a whole-head polynomial, not with a per-pair sum.
disposition   cite as EXTERNAL evidence that a polynomial score over the whole head can carry a language model; do not re-measure. Not adopted: the sketch (randomised, no pointwise non-negativity shown here). To read before PR-BLOCK-1 is frozen: its section on non-negative sketches and its degree ablation table.
repro         code public; not reproduced by us
conflicts     the Google Research page states 2.5 to 4x where the proceedings abstract states 2x for the same comparison
read_by       Claude cloud session for Stewart, 2026-12-23. Read: the arXiv abstract page (v3), the PMLR page and search-engine excerpts of sections 1 and 2.1. The body and its tables were not read in full.
```

(This entry was LIT-A-ATTN-38 on its branch until 2026-12-25, when main gave that id to another paper. The reviews of packet BLOCK-1 cite the old one.)

### A-ATTN.5 Gaps, and sources found but not read

- Not read, fetch failed: "Thin Keys, Full Values: Reducing KV Cache via Low-Dimensional Attention Selection" (arXiv 2603.04427).
- Not read, cited by a source above: the vLLM unified Triton attention kernel paper (arXiv 2511.11581) that vllm-metal ports; "SPIN: Shadow Predictive Indexer for Sparse Attention" (arXiv 2610.09025; only its blog was read); the DeepSeek-V4 technical report; the hybrid KV cache manager paper cited by vLLM (arXiv 2503.18292).
- Found by search, not read: "Vegas: Self-Speculative Decoding with Verification-Guided Sparse Attention" (arXiv 2602.07223) and "Accelerate Speculative Decoding with Sparse Computation in Verification" (arXiv 2512.21911), both for A-SPEC; "Adaptive Memory Decay for Log-Linear Attention" (arXiv 2605.06946); "Bilateral Log-Linear Attention" (arXiv 2611.18974); "KV Cache Optimization Strategies for Scalable and Efficient LLM Inference" (Yichun Xu, Navjot K. Khaira, Tejinder Singh; arXiv 2603.20397v1), a survey read only for its taxonomy.
- Found by search 2026-12-23, not read, for §3.7.11: "Attention Mechanisms Through the Lens of Numerical Methods: Approximation Methods and Alternative Formulations" (arXiv 2604.01757), a survey whose section 5.1.2 restates 37; random-feature attention (Performer) and tensor sketches of product kernels were not audited for packet BLOCK-1.
- No source found: a published prefill attention kernel for Apple GPUs with measurements against MLX's (only an unreviewed package, 37); any paper that requires bitwise equality between a paged kernel and a reference, as the engine's S1 gate does (the closest are 21 at full coverage, within one bf16 ulp, and 05, within FP16 tolerance); Mamba2 decode kernels on Metal; multi-sequence varlen decode that is bitwise equal to per-sequence results.
- Full-text reading still owed before any decision rests on them: 08 (kernel and calibration details), 13 (appendix with hardware and limits), 33 (appendix), and every block whose `date` is marked unknown.

### A-ATTN.6 Addendum (2026-12-23): fewer keys, other kernels and other positions with the weights fixed

Read for the owner's question of 2026-12-23, how toroidal attention and TPPE could be used on the served checkpoint without retraining it (ONE_MIND §8.4.32, `evidence/review/toroidal-frozen-r22.txt`). Records 21 to 27 above already cover page selection at decode time; these six add the baseline they all measure against, the far field, the lossless drafter form, and the two published limits (replacing softmax, removing RoPE). Search: a research paper index, queried 2026-12-23 for page and cluster selection with frozen weights, training-free linearization of softmax attention, and removing or replacing positional encodings after pretraining. Nothing here is reproduced by us.

```text
id            LIT-A-ATTN-37
aspect        A-ATTN
title         Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference
authors       Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han (author list from memory of the paper, not shown in the passages read: confirm before citing)
venue         arXiv 2406.10774v2 (ICML 2024 per later papers' citations)
date          2024-06 (outside the 2025-01 window; kept because every later page selector measures against it)
links         https://arxiv.org/abs/2406.10774
evidence      paper with kernel measurements
claims        Which keys matter depends on the query, so eviction by history loses them. Keep the whole KV cache in pages; per page keep the channel-wise minimum and maximum key; for a query take, per channel, max(q_i m_i, q_i M_i) and sum: an upper bound on every score in the page. Attend the top K pages only. "apart from the first two layers, less than 10% of the tokens are needed to achieve similar accuracy" (Llama-2-7B, their Fig. 3), so the first two layers are left dense. With pages of 16 the estimate reads 1/16 of the cache. At 32K and a budget of 2048 tokens: self-attention 7.03x faster than FlashInfer, end to end 2.23x with 4-bit weights. Top-k over pages costs 5 to 10 microseconds.
value_to_us   The baseline page selector, and it is page-table shaped like the engine. Two things do not transfer untested: its bound is over raw keys, and Qwen3.5's keys are RMS-normed in 256 coordinates, where a per-channel min-max bound may be nearly the same for every page; and "under 10%" is for a model whose 32 layers all attend, where ours has 6 attention layers doing all the exact retrieval. It selects per head; the engine's block table is per layer.
disposition   baseline arm `quest` in TORUS-FROZEN (ONE_MIND 8.4.32); predicted weakest content selector there (H2)
repro         not reproduced; the bound is implemented from this text in scripts/verify/frozen_attn.py
conflicts     LIT-A-ATTN-39 reports Quest below hybrid methods at 1 to 2% budgets at 128K
read_by       Claude cloud session for Stewart, 2026-12-23. Read: the passages a research index returned for one question (four passages, not the whole paper); arxiv.org is not reachable from the session.
```

```text
id            LIT-A-ATTN-38
aspect        A-ATTN
title         Multipole Attention for Efficient Long Context Reasoning
authors       Coleman Hooper, Sebastian Zhao, Luca Manolache, Sehoon Kim, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami
venue         arXiv 2506.13059v2
date          2025-06 (from the arXiv id; the page read shows no date)
links         https://arxiv.org/abs/2506.13059; https://github.com/SqueezeAILab/MultipoleAttention
evidence      paper with Triton kernels
claims        Cluster keys by k-means; score a cluster by its centroid, S_i = exp(q K_c,i) / sum_j N_j exp(q K_c,j); exact attention for the keys of the top clusters; every other cluster stays in the sum as N_i exp(q K_c,i) V_c,i with V_c,i the mean value. A hierarchy of coarser centroids further from the query. Clusters are rebuilt blockwise as tokens are generated. RoPE moves like keys apart, so centroids are computed with a fixed relative offset ("Windowed RoPE"). For grouped-query attention the estimate is averaged over the query heads that share a key head. Abstract: accuracy kept on reasoning tasks at aggressive sparsity; up to 4.5x attention speedup. Models: Qwen-8B, DeepSeek-R1-Distil-Qwen2.5-14B. No retraining.
value_to_us   The far field. A page's first-harmonic toroidal state is the page's key sum, so equations 1 and 2 with pages as the clusters are the D-2 state used as selector and as stand-in for unread pages. Pages are positional blocks, not k-means clusters, so their centroids are worse summaries; the RoPE remark is the reason.
disposition   challenger arm `:far` in TORUS-FROZEN (ONE_MIND 8.4.32), with pages in place of clusters
repro         code public; not reproduced; equations 1 and 2 implemented from this text
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-23. Read: the passages a research index returned for one question (four passages, not the whole paper); arxiv.org is not reachable from the session.
```

```text
id            LIT-A-ATTN-39
aspect        A-ATTN
title         PQ-HSA: Reusing Product-Quantized Scores for Hybrid Sparse-Approximate Attention
authors       Kunming Shao, Jierun Chen, Yanli Wang, Ruoyu Wang, Haoli Bai, Kwang-Ting Cheng, Chi Ying Tsui
venue         arXiv 2609.33746v1
date          2026-09-27
links         https://arxiv.org/abs/2609.33746; https://github.com/KunmingSHAO/pqhsa_release
evidence      paper with a vLLM plugin
claims        Selection methods normalise softmax over the selected tokens and give the rest zero weight ("truncation"); "accuracy drops at small budgets, most on tasks that aggregate information across the context". An IVF-PQ scan gives an approximate score for every key: the top ones are attended exactly, the others stay in the same softmax through those scores, summed per list and multiplied by the list's mean value. At 128K and a 1 to 2% budget: more accurate than Quest and SnapKV on Llama-3.1-8B and Qwen3-30B-A3B; "with the same selector, the background term raises macro accuracy on the 8B model from 0.71 to 0.83". Decode attention 1.6x faster than FlashAttention-3 at 128K on one H20. Exact set always holds 4 sink tokens and a 128-token local window; budgets rounded to pages of 16.
value_to_us   The measured size of what zero weight costs, and that a mean-value background recovers much of it with frozen weights. Also the reason TORUS-FROZEN pins the first page and the newest pages in every arm.
disposition   evidence for prediction H5 of TORUS-FROZEN
repro         code public; not reproduced
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-23. Read: the passages a research index returned for one question (four passages, not the whole paper); arxiv.org is not reachable from the session.
```

```text
id            LIT-A-ATTN-40
aspect        A-ATTN, A-SPEC
title         Vegas: Self-Speculative Decoding with Verification-Guided Sparse Attention
authors       Yikang Yue, Yuqi Xue, Jian Huang
venue         arXiv 2602.07223v2; ICML 2026 (PMLR 306) per the page
date          2026-05-29 (v2 read)
links         https://arxiv.org/abs/2602.07223; https://github.com/platformxlab/vegas
evidence      paper, implemented in vLLM
claims        Sparse attention "inherently risk[s] degrading output quality". Self-speculative decoding removes the risk: the same model drafts gamma tokens with a subset of the KV cache, then one pass with the full cache verifies them, so "the final output has the same distribution as vanilla full-attention decoding". The verify pass computes every key's weight anyway, so its weights choose the keys for the next draft at no extra selection cost. 1.25x to 2.81x over vLLM, 1.15x to 1.29x over MagicDec. With Quest as the drafter's selector, selection inflates an iteration by 23% and loses to a sliding window on throughput despite better acceptance. For gpt-oss-20b, where half the blocks use full attention, a draft step only falls to 48% of a dense step. H100, batch up to 128, long reasoning outputs.
value_to_us   The lossless way to use a page picker: it drafts, the full read verifies, which is the shape of the lab's draft lanes and U-1 verify. Its limits are ours squared: only 6 of our 24 layers attend, and at 4k on the M1 attention is not what a step waits for, so the draft step would be barely cheaper than a full one. It pays only where K/V reads dominate.
disposition   idea only: the first wiring of any page picker is as a verified draft read (TORUS-FROZEN part 6), not a lossy mode
repro         code public; not reproduced
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-23. Read: the passages a research index returned for one question (four passages, not the whole paper); arxiv.org is not reachable from the session.
```

```text
id            LIT-A-ATTN-41
aspect        A-ATTN, D-ARCH
title         Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps
authors       Hikari Otsuka, Daiki Chijiwa, Daichi Fujiki, Susumu Takeuchi, Masato Motomura
venue         arXiv 2612.18631v1
date          2026-12-11 (as listed by the index)
links         https://arxiv.org/abs/2612.18631
evidence      theory with experiments on pretrained LLMs
claims        Replacing exp(q.k) by an inner product of feature maps would make attention's state constant in the sequence length with no training. They prove that for any unbiased random-feature construction "the optimal worst-case MSE over norm-bounded inputs grows exponentially with the square of the input norm bound", and that an exponential lower bound holds for input configurations "observed in pretrained LLMs". Lemma 1: max MSE >= (||K||_*^2 / D - ||K||_F^2) / n^2 for the kernel matrix K and D features. Measured on real attention maps. In training-free hybrid decoding, "restoring exact kernel computation for a small fraction of query-key pairs with the largest analytical MSE brings accuracy close to the original softmax baseline". Stated limits: the analysis is of the exponential kernel, softmax only empirically; large error is shown to accompany failure, not proven to cause it.
value_to_us   The published answer to "toroidal attention in softmax's place without retraining" for the fixed-size-state form. The D-2 kernel is a deterministic positive feature map, not an unbiased estimator of exp, so the theorem does not apply to it word for word; the obstacle it names does: a state of fixed size cannot reproduce a kernel as sharp as this model's. Its remedy, exact computation for the few pairs that matter, is the far-field hybrid.
disposition   grounds prediction H6 of TORUS-FROZEN; the swap arms measure it on our checkpoint
repro         not reproduced
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-23. Read: the passages a research index returned for one question (four passages, not the whole paper); arxiv.org is not reachable from the session.
```

```text
id            LIT-A-ATTN-42
aspect        A-ATTN, D-ARCH
title         Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids
authors       Vansh Bhatia, Mehdi Rezagholizadeh, Aref Jafari, Vikram Appia, Zhenyu Gu, Emad Barsoum (Advanced Micro Devices)
venue         arXiv 2612.18111v1
date          2026-12-11 (as listed by the index)
links         https://arxiv.org/abs/2612.18111
evidence      paper; code and models announced, not released at reading
claims        Hybrids pretrained without positional encodings work (Jamba, Kimi Linear, Nemotron-H, Granite 4.0); Qwen3-Next and Qwen3.5 keep RoPE. Converting a RoPE model needs training: RoPE removed on random steps early in distillation costs 0.6 to 2.3 points inside the window; "removed late in distillation, RoPE costs 7.3 points that the model never recovers". Appendix E, natively pretrained Qwen3.5-2B and 4B: 24 and 32 layers, gated softmax attention in every fourth layer from layer 3, "RoPE on 64 of the 256 query-key dimensions of each attention head"; they distil 2.62B tokens at 8k and 1.05B at 64k from Qwen3.5-9B to remove it. The gated-delta layers before the first attention layer write position; past the trained length the failure is in those layers, not in attention.
value_to_us   Bears on TPPE in RoPE's place on the frozen checkpoint. On our model family a change of position scheme was made to work only with billions of distillation tokens and the right timing; nothing in it supports a swap with no training. It also says why a swap might hurt less than on a dense transformer: only a quarter of each head rotates and the recurrent layers carry position too. The throughput thread's run (tppe_swap.py) measures which.
disposition   grounds the TPPE prediction of TORUS-FROZEN; no build
repro         not reproduced; no code at reading
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-23. Read: the passages a research index returned for one question (four passages, not the whole paper); arxiv.org is not reachable from the session.
```

Found by the same searches, abstract only, no record: Squeezed Attention (arXiv 2411.09688), Tactic (2502.12216), RetrievalAttention (2409.10516), MagicPIG (2410.16179), TokenSelect (2411.02886), RocketKV (2502.14051), LServe (2502.14866), ClusterAttention (2608.26965), AVQ-Attention-2 (2611.32989), MuSe (2509.10406), RefineKV (2611.28171), Hedgehog (2402.04347), "The Key to Going Linear" (2607.07706), ET (2611.31770), DroPE (2512.12167), "Where Position Matters" (2610.39223), "Two Principles for Autoregressive Language Modeling" (2609.02986). An abstract is not evidence for a decision; each is to be read in full before it is cited for one.

---

### A-ATTN.7 Addendum (2026-12-24): the arithmetic of a running attention state

Read for the owner's request of 2026-12-24 to research and formalise the toroidal attention accumulator (ONE_MIND §3.7.12, §8.4.54, `evidence/review/toroidal-accumulator-r22.txt` part 3). Search: web search, 2026-12-24, for truncation in fixed-point leaky integrators, decay of streaming aggregates, reproducible summation, integer-only attention and the recall capacity of fixed-size attention states. arxiv.org does not resolve from the session and the paper index was out of credits, so the record marked "search summary only" was not read.

```text
id            LIT-A-ATTN-43
aspect        A-ATTN, D-ARCH
title         Forward Decay: A Practical Time Decay Model for Streaming Systems
authors       Graham Cormode, Vladislav Shkapenyuk, Divesh Srivastava, Bojian Xu
venue         ICDE 2009
date          2009
links         https://dimacs.rutgers.edu/~graham/pubs/papers/fwddecay.pdf
evidence      paper with experiments on a streaming system
claims        Instead of multiplying every stored aggregate by the decay at every step, weight each new item by a growth function measured forward from a landmark and divide once at the read. For exponential decay the forward and the backward form are equal. Sums, counts and their ratios keep their usual algorithms.
value_to_us   This is the leak of the accumulator kept as one common gain (§3.7.12 F8): the sums are never multiplied, so a leak cannot round numerator and normaliser apart. Pull request 208 arrived at it without the citation; its halvings are the landmark reset.
disposition   adopted in the specification (F8); simulated (card A-P5: the per-sum leak sticks at -4095 units, the gain form reads the stored word exactly)
repro         the equality reproduced in exact integers by `scripts/verify/toroidal_accum_sim.py`; the paper's experiments not reproduced
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-24. Read: the abstract and the passages a web search returned; not the whole paper.
```

```text
id            LIT-A-ATTN-44
aspect        A-ATTN, A-KERN
title         Efficient Reproducible Floating Point Summation and BLAS
authors       Peter Ahrens, James Demmel, Hong Diep Nguyen
venue         UC Berkeley technical report EECS-2016-121 (ReproBLAS)
date          2016
links         https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-121.html
evidence      technical report with a library
claims        A sum of floating-point numbers that is bit-identical whatever the order of the terms and the number of processors, with a 6-word binned accumulator and about 7n additions for n terms. The exact alternative is a long accumulator (Kulisch; ExBLAS).
value_to_us   States the price of order-free sums in floating point. For fixed-point words an integer accumulator wide enough for the product is already exact and order-free; that is the corner §3.7.12 F7 takes (i128, 93 fractional bits), and why prediction P3 of PR-TAK-1 can ask for equal state bytes under any push order.
disposition   grounds F7; no build of the binned accumulator
repro         not reproduced
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-24. Read: the report's abstract and summary passages returned by a web search; not the whole report.
```

```text
id            LIT-A-ATTN-45
aspect        A-ATTN, A-KERN
title         Fixed-point DC blocking filter with noise shaping (fraction saving)
authors       Robert Bristow-Johnson (the method credited there to Randy Yates)
venue         dspguru.com, practitioner note
date          undated
links         https://dspguru.com/dsp/tricks/fixed-point-dc-blocking-filter-with-noise-shaping/
evidence      practitioner note with code
claims        A first-order recursive filter in fixed point that truncates its product has a bias at zero frequency and limit cycles. Keeping the bits the shift dropped and adding them back at the next step (error feedback) removes the bias; it is the same as a wider accumulator. The classical bound on such limit cycles is Sandberg and Kaiser 1972, cited there and not read here.
value_to_us   Names the fault of main's accumulator: a leaky integrator that cuts down at every step, made worse by a quotient of two of them. Its cure in the trade is the cure taken (carry the dropped bits, that is, a wider sum).
disposition   grounds the diagnosis in §3.7.12; no build
repro         the stuck words reproduced by `scripts/verify/toroidal_accum_sim.py` (leak rows)
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-24. Read: the note as a web search returned it.
```

```text
id            LIT-A-ATTN-46
aspect        A-ATTN, D-ARCH
title         Four 2026 preprints on what a fixed-size attention state can recall (one record, search summary only)
authors       not recorded (not read)
venue         arXiv 2607.17419 ("Kernelized Linear Attention: Breaking the Capacity Wall with Symmetric Cones"), 2611.32969 ("Eliciting the Recall Capacity of Linear Attention"), 2611.38402 ("Direct access attention"), 2612.03155 ("Linear Attention Has Superlinear Capacity")
date          2026 (as listed by the search)
links         https://arxiv.org/abs/2607.17419 https://arxiv.org/abs/2611.32969 https://arxiv.org/abs/2611.38402 https://arxiv.org/abs/2612.03155
evidence      search summaries only
claims        As summarised by the search: a d by d linear-attention state separates at most d orthogonal keys; recalled associations grow about linearly with state size; expected squared read error (N - 1)/d_k for N random associations. The last title claims the contrary; its result was not visible.
value_to_us   Says that the number of positions a fixed state can address is bounded by its size. §3.7.12 measures our own number: share about sqrt(pi n)/N summed over pairs, (pi n)^(b/2)/N at order b, so exact addressing needs more words than keys.
disposition   cited as context only; no claim of ours rests on it
repro         not reproduced
conflicts     the fourth title against the first three; not resolved, none read
read_by       Claude cloud session for Stewart, 2026-12-24. NOT read: search summaries only, arxiv.org did not resolve.
```

## A-KERN — Kernel engineering per backend

Scope (ONE_MIND.md §4.0.1): Metal Shading Language including the Metal 4 tensor APIs, CUDA, quantized matmul (int4, FP8, MX formats), fusion, occupancy. Source components this bears on: engine `native/rt` (Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524`) and its Metal 4.1 int4+E8M0 work.

### A-KERN.0 Search record (intake stage I5)

| Field | Value |
|---|---|
| Read by | Claude (cloud session), 2026-12-12 |
| Date window | First posted 2025-01 to 2026-12, plus current vendor documentation |
| Sources searched | arXiv (via web search), Apple developer documentation and WWDC26, GitHub (ml-explore/mlx, vllm-project), vllm.ai blog, llama.cpp changelogs |
| Query terms | Metal 4 MTLTensor MPPTensorOps matmul2d; LLM inference Apple Silicon Metal kernels quantized matmul; low-bit quantized matmul int4 FP8 MXFP4 microscaling; NVFP4 Blackwell; LLM-driven GPU kernel generation; fused MoE kernel, operator fusion; decode memory-bandwidth roofline; FlashAttention-4, quantized-KV attention kernels; vllm-metal paged attention; llama.cpp and MLX Metal kernel changes |
| How each source was read | The session's network policy blocks arxiv.org, so every page was read through a fetch service. For long pages that service returns the first ~40k characters verbatim and a machine summary of the rest. A number that comes only from such a summary is marked **†** and must be checked against the PDF before it is used in any decision or cited anywhere. |
| Not reproduced | Nothing in this section has been reproduced by us. `repro` says so in every block. |
| Overlap with other aspects | Attention kernels proper belong to A-ATTN, determinism to A-DET, MLX and llama.cpp internals to A-MLX. They appear here only where the kernel-engineering content (tile shape, matrix hardware, dequantization placement, fusion) is the point. |

### A-KERN.1 What the source repo already established (INHERITED, for comparison only)

These are the engine's own findings at `e2ef7dc524`. They are listed so each summary's `value_to_us` can be read against them. They are not results of the unified system.

| Id | Inherited finding | Where |
|---|---|---|
| S-1 | Single-stream decode is at about 71% of an 8.5 ms/token bandwidth roofline (about 1.7 GB of active weights per token at 200 GB/s); at most about 28% is left for any single-stream kernel or dispatch work. | `docs/RT_COMPLETION_PLAN.md` B-1 |
| S-2 | Metal 4.1 int4+E8M0 two-stage Split-KV (MTLTensor + `matmul2d`): parity 10/10, throughput hypothesis **falsified**. Slower than exact bf16 SDPA at 8k and 32k context (889 µs vs 428 µs at 32k), wins by 5% only at 128k. Effective K/V bandwidth 20–33 GB/s against 117–157 GB/s for the bf16 kernel: about 1/7.8 of its own roofline. Named causes: half-empty 16-row tiles at GQA group 8, and a serial D loop. | `evidence/rt-m4-splitkv-throughput/RESULT-20261129T212719Z.md` |
| S-3 | Row-sharing kernels that keep every row bitwise equal to the M=1 result (`paged_sdpa_rows`, `qmv_rows`): correctness PASS, cost FAIL. M=8 costs 7.08× M=1 for attention and 4.42× MLX's M-row call on the lm_head matmul. The binding limit is per-row SIMD instruction issue forced by reproducing the M=1 reduction order, not K/V or weight bandwidth. Matrix hardware cannot be used because it reorders the sum. | `evidence/rt-m1/ROW_SHARING.md` |
| S-4 | The M=1 port of MLX `qmv_fast` is 1.23× slower than MLX's own (868 µs vs 709 µs on lm_head 248320×2048); M=1 lm_head is bandwidth-bound at about 330 GB/s. | same |
| S-5 | Engine benchmarks exist for int4+E8M0 `matmul2d`, MoE gate+up → in-register SwiGLU → down fusion, and a chunkwise gated-delta scan on Metal 4.1 (`rt_metal4_tensorops.mm`); none is wired into the engine. | `native/rt/rt_metal4_tensorops.h` |
| S-6 | Test machine for S-2 to S-4 was an Apple M5 Pro (`applegpu_g17s`), macOS 27, MLX 0.32.5 vendored. | evidence headers |

### A-KERN.2 State of the frontier in one table

Required by I5: the current best published method and the best shipping implementation, as far as this search found.

| Question | Answer from the sources below | LIT ids |
|---|---|---|
| Best published method, Apple GPU, M>1 (prefill, batched rows) | Metal 4 cooperative-tensor kernels on `mpp::tensor_ops::matmul2d`, with dequantization and activation done in registers, on M5-class GPUs that have matrix hardware. | 01, 02, 05, 14, 15 |
| Best published method, Apple GPU, M=1 decode | Hand-written SIMD GEMV with in-loop dequantization. The matrix path is reported not to raise the decode ceiling, which is set by memory bandwidth. | 04, 05, 06 |
| Best shipping implementation, Apple GPU | MLX `quantized_matmul` kernels (`qmv_fast`, and the newer matrix-unit variants for multi-row calls) and BaseRT; llama.cpp Metal is the usual baseline and trails both in the papers read. | 04, 05, 06, 14 |
| Best published method, NVIDIA, low-bit weights | Native FP4 block-scaled GEMM on Blackwell (NVFP4/MXFP4), with accuracy recovered by the quantizer, not the kernel. | 17, 18 |
| Best published method, NVIDIA, attention | FlashAttention-4 (pipelined, Blackwell); for low-bit K/V, tensor-core kernels that dequantize in registers or fold the affine terms out of the inner loop. | 20, 21, 22, 23 |
| Kernel search by LLM agents | Works for small operators and for fusion of tail operations; does not beat vendor GEMM; tolerance-based correctness checks are a known hole. No published Metal results. | 07–11 |

### A-KERN.3 Summaries

#### Apple GPU: Metal 4 tensors and the matrix path

```text
id            LIT-A-KERN-01
aspect        A-KERN (also A-ATTN)
title         Optimize custom machine learning operations with Metal tensors
authors       Apple (WWDC26 session 330; presenter names unknown)
venue         WWDC 2026, session 330 (video, transcript and code samples)
date          2026 (exact session date unknown); page read from a copy retrieved 2026-12-10
links         https://developer.apple.com/videos/play/wwdc2026/330/
evidence      technical report (vendor documentation)
claims        TensorOps is "a Metal Shading Language API which accelerates tensor operations on the GPU,
              including matrix multiplication and convolution", using Neural Accelerators in M5 and A19
              GPUs and falling back to available hardware on older Apple GPUs. 4- and 8-bit integer
              tensors arrived in macOS/iOS 26; macOS/iOS 27 add 4- and 8-bit float, 2-bit integer and
              multi-plane tensors with a scales plane. Named types: MTLTensorDataTypeMetalFloat8E4M3,
              MTLTensorDataTypeMetalFloat8UE8M0 (scale plane), MSL metal_fp8_e4m3_format and
              metal_fp8_ue8m0_format. Block scaling is declared as
              tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1> (one scale per
              32 elements). API shown: matmul2d_descriptor, matmul2d<desc, execution_simdgroups<4>>,
              op.run, get_destination_cooperative_tensor, get_left_input_cooperative_tensor,
              is_compatible_as_left_input, reduce_rows, map_iterator, simdgroup_barrier.
              Guidance is qualitative: tile and stay in cache; dequantize in cooperative tensors
              (registers), not threadgroup memory; reuse a cooperative tensor as the next matmul input;
              build FlashAttention with a simdgroup-owned row mapping. No performance numbers.
              Inference is described as "typically memory bandwidth bound".
value_to_us   Engine native/rt Metal 4.1 kernels, stages I2 and I4. This is the authoritative statement
              of the API the engine's int4+E8M0 Split-KV kernel (S-2) is built on, and it confirms the
              E8M0 block-of-32 scale plane the engine chose is the vendor's intended format. The
              cooperative-tensor reuse pattern (output of QK^T feeding PV without a threadgroup round
              trip) is the vendor's FlashAttention recipe; S-2 names a serial D loop, which this recipe
              avoids. The is_compatible_as_left_input check and the extra alignment rules are audit
              items for I2.
disposition   adopt (as the API reference for the Metal matrix path); no numbers to compare against
repro         Sample code shown in the session; not run by us.
conflicts     LIT-A-KERN-03 reports block-scaled and 2-bit types absent on M4 Max under a macOS 27.0 beta.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-02
aspect        A-KERN
title         Metal Performance Primitives (MPP) Programming Guide
authors       Apple
venue         Apple developer documentation, Version 1
date          2026-03-16; copy retrieved 2026-12-01 (13 pages, read in full)
links         https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf
evidence      technical report (vendor documentation)
claims        "Metal 4 introduces the tensor resource and the Metal Performance Primitives (MPP)
              framework for authoring machine learning kernels that leverage GPU neural accelerators in
              the Apple M5 chip." Tuning starting points for M5 GEMM: a 2 x 2 tile of simdgroups per
              threadgroup for 16-bit float operands; simdgroup tile SM == SN == 32; K-block BK == 128;
              "Smaller data types may require larger tile sizes"; linearize the tile grid in Morton
              order; use static extents when tile-aligned to avoid bounds checks; "Threadgroup memory
              staging isn't necessary for the most optimized GEMM kernels." Shows
              matmul2d_descriptor::mode::multiply_accumulate and an addmm-style postfix fusion.
              No measured numbers; the appendix derives a roofline from arithmetic intensity only.
              Accumulator width, reduction order and fast-math behaviour are not stated.
value_to_us   Engine rt_metal4_tensorops.mm, stages I2 and I7. Gives the vendor's occupancy numbers to
              audit S-2 against: S-2 reports 16-row tiles half empty at GQA group 8, against a
              recommended 32 x 32 simdgroup tile in a 2 x 2 threadgroup tile, with larger tiles advised
              for small data types. That is a concrete reason the int4 kernel sat at 1/7.8 of roofline.
              The silence on accumulator width and reduction order matters for the bitwise gates
              (see LIT-A-KERN-03, and A-DET).
disposition   adopt (tile and K-block starting points for any matmul2d kernel we keep)
repro         Not run by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-03
aspect        A-KERN (also A-DET)
title         RIGEL: Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU
authors       Ramchand Kumaresan (Murai Labs)
venue         arXiv:2606.12765 (version unknown)
date          June 2026 (exact day unknown)
links         https://arxiv.org/abs/2606.12765 ; code stated as MIT-licensed with a `make reproduce`
              target, URL not found in the text read
evidence      preprint
claims        One Mac Studio M4 Max (40 GPU cores, 64 GB), macOS 27.0 beta, Xcode 27. Every result is
              checked against a float64 reference computed from the same quantized bytes; 300
              repetitions per cell, median and bootstrapped 95% CI; a win must beat the strongest of
              four baselines by 1.10x. Findings: fp8 (E4M3) matmul2d runs at 0.871x / 0.927x / 0.941x of
              fp16 at 512 / 1024 / 2048, "emulated, not accelerated". Tiled fp16 matmul2d reaches
              14.8 TFLOP/s at 2048^3, about 46% of a ~32 TFLOP/s scalar-ALU roofline. MPP is 2.9-5.5x
              faster than naive tiled GEMM and 1.05-1.21x faster than legacy simdgroup_matrix. On M4
              matmul2d runs on the shader cores with "no dedicated matrix datapath" (indirect evidence).
              Accumulation is at least fp32 (a K=128 sum returns 455.9375 exactly). Epilogue fusion
              (bias + GELU in a cooperative tensor) gains 12.9% at 1024^3 and 6.5% at 2048^3. Fused
              FlashAttention built on the tensor path is slower than the decomposed path: scalar fused
              about 9x slower, matrix-unit and split-K variants 3.6-5x slower, at S <= 8192. A
              host-bound tensor_inline needs 128-byte inner-stride alignment. A Metal 4.1 binary
              "refuses to load on macOS 26.5". Block-scaled tensor_blockwise (MXFP4) and int2 were
              absent on the tested build. Small sizes are bimodal with GPU clock state.
value_to_us   Engine Metal 4.1 work, stages I2, I4 and I6. Independent evidence for S-2: on hardware
              without matrix units a tensor-path attention kernel loses to the plain kernel by a wide
              margin, and low-bit formats are emulated. It bounds what the matrix path can do on the
              T-M1 tier (ONE_MIND.md §3.8): nothing, so T-M1 needs the SIMD path. The measurement
              method (float64 reference from the same quantized bytes, 1.10x win bar, CI per cell,
              clock-state bimodality) is directly reusable as a kernel gate. The fp32 accumulator
              finding is the only published statement found on matmul2d accumulation precision.
disposition   baseline (method and M4 numbers) and idea only (gate design); single author, single
              machine, beta OS
repro         Code said to be public, URL not located. Not reproduced by us.
conflicts     LIT-A-KERN-01 (vendor says block-scaled and 2-bit types ship in macOS 27; this paper found
              them absent on a beta). LIT-A-KERN-05 reports large matmul2d gains, but on M5; the two
              are consistent if the matrix datapath exists only from M5.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Apple GPU: full engines and kernel ports

```text
id            LIT-A-KERN-04
aspect        A-KERN (also A-MLX, A-ADAPT)
title         BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal
authors       Prabod Rathnayaka, Fabian Waschkowski, Lukas Wesemann (Base Compute)
venue         arXiv:2607.00501v1
date          2026-07-01 (v1 read)
links         https://arxiv.org/abs/2607.00501 ; https://github.com/basecompute/baseRT (commit unknown)
evidence      preprint
claims        C++ runtime that calls Metal directly, no MLX, PyTorch or CoreML. Per-architecture
              behaviour is a data descriptor, so the decode loop has no architecture branches. Zero
              allocation after load: scratch, logits and a max-context KV cache are preallocated.
              Hand-written shaders for matmul, attention, norm, RoPE, embedding, activation, sampling.
              Separate GEMV (M=1) and GEMM (M>1) kernels per quantization format (2 to 16 bit), with
              dequantization in the inner loop. Prefill uses simdgroup_matrix tiled GEMM and tiled
              online-softmax FlashAttention; a per-chip config sets threadgroup sizes and fusion.
              M4 Pro (16 GPU cores, 24 GB, 273 GB/s), baselines llama.cpp b9630 and MLX v0.31.2:
              decode up to 1.56x llama.cpp and 1.35x MLX (Qwen3-0.6B Q4: 464.5 vs 297.4 vs 343.6
              tok/s). The lead shrinks with model size: Llama-3.2-3B 117.3 / 102.4 / 112.1;
              Qwen3-30B-A3B 84.1 / 80.7 / 83.1; Gemma-4-26B-A4B 62.2 / 58.0 / 69.3 (MLX ahead, 0.90x).
              Prefill trails llama.cpp by 1-10% on small dense models and leads by up to 1.81x on MoE.
              No formal roofline; says the gap narrows as decode becomes memory-bandwidth-bound.
              Stated limits†: single device, no continuous batching or multi-request decode,
              Metal only.
value_to_us   Engine native/rt and `discover.rs`, stages I3 and I6. It is the closest published design
              to Pillar A's commitments: resident buffers owned by the engine, no allocation in the
              decode loop, model agnosticism by descriptor (ONE_MIND.md §3.4 items 2 and "removing lazy
              MLX"). Its numbers support S-1: the gain from owning the kernels is large on small models
              (dispatch-bound) and near zero on 3B+ models (bandwidth-bound). It has no batching, no
              persistence and no exactness gate, which is where the engine's design differs.
disposition   baseline (add to the §7.1 roster as the native-Metal single-stream engine)
repro         Code public. Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-05
aspect        A-KERN (also A-ATTN)
title         BaseRT: Advancing Best-in-Class LLM Inference with Apple M5 Neural Accelerators
authors       Fabian Waschkowski, Prabod Rathnayaka, Lukas Wesemann (Base Compute)
venue         arXiv:2607.19438 (version unknown)
date          July 2026 (exact day unknown)
links         https://arxiv.org/abs/2607.19438 ; https://github.com/basecompute/baseRT (v0.1.6)
evidence      preprint
claims        Adds Metal 4 cooperative-tensor kernels on MPP matmul2d for M5: dense GEMM at 4 and 8
              bit (same packed layout as the SIMD GEMM), MoE expert GEMM, a fused MoE gate/up
              projection with SiLU applied on the accumulators, and prefill FlashAttention routing
              QK^T and PV through matmul2d with exact online softmax. Each threadgroup owns an output
              tile; operands are read straight from device memory, with no threadgroup staging.
              The tensor path is used only for prefill GEMM, MoE GEMM and prefill attention. Decode
              keeps SIMD GEMV and SIMD decode attention; pre-M5 chips bypass the tensor path.
              M5 Pro 48 GB, llama.cpp b9960, mlx-lm 0.31.3 (MLX 0.32.0), 15 model configurations, five
              runs per point: prefill up to 6.4x llama.cpp and 3.9x MLX (Gemma-4-E2B Q8 pp2048:
              16,264 vs 2,547 tok/s); decode 1.02-1.75x llama.cpp and up to 1.33x MLX, trailing MLX
              at 0.98x on two models. States that the tensor path does not raise the decode ceiling
              and that memory bandwidth, not matmul throughput, binds decode.
value_to_us   Engine Metal 4.1 work, stage I6. The most direct external check on S-2. The published
              best practice puts the matrix path where M is large (prefill, MoE) and keeps M=1 decode
              attention on SIMD; the engine tried the matrix path on decode Split-KV and falsified it.
              The two results agree. It also shows the engine's MoE gate+up → SwiGLU-in-register →
              down benchmark (S-5) is the same fusion the frontier ships, so that part of the source
              is at the frontier. Prefill is where matmul2d pays, and prefill is not yet a measured
              arm in the engine's Metal 4.1 evidence.
disposition   baseline, and challenger arm for prefill GEMM and prefill attention on T-MAC
repro         Code public. Not reproduced by us.
conflicts     LIT-A-KERN-03 (no matrix-path gain on M4); consistent if the datapath is M5-only.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-06
aspect        A-KERN (also A-SPEC, A-PREFIX, A-MLX)
title         Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon
authors       Kyrylo Yemets, Andrii Yaroshevych, Victor Muryn, Ostap Khomenko, Pavlo Kryven,
              Maksym Kmet, Maksym Shamrai, Mariya Hirna (MacPaw AI&Research; Lviv Polytechnic National
              University; Institute of Mathematics of NAS of Ukraine)
venue         arXiv:2610.31479v1
date          October 2026 (exact day unknown); copy retrieved 2026-11-21
links         https://arxiv.org/abs/2610.31479 ; code URL not found
evidence      preprint
claims        Controlled single-request, batch-one study of four optimization families on Apple
              Silicon, mostly on MLX, with RTX 4090 controls. Kernel part: a Marlin-style W4A16 GEMM
              ported to Metal, dequantizing in registers. MSL has no lop3, so the unpack is replaced by
              exact power-of-two prescaling of activations. Metal shaders are monomorphic, so the
              kernel ships as variants over three dtypes and six shape buckets; making the row count
              a template parameter is "worth 10 %". For M >= 2 a block is dequantized once and reused
              across rows. Results: M=1 is 0.95x-1.00x of MLX qmv (0.993x end to end);
              t(8)/t(1) is 4.1-4.5 against MLX's 4.9-5.1, giving 1.09x-1.20x. MLX qmv reaches
              "440 GB s^-1, about 80% of DRAM peak" (device not stated in the text read).
              Abstract: transferable CUDA-derived components give "up to 1.20x decode throughput";
              "all evaluated speculative decoding methods reduce throughput on Apple" at batch one
              (losses of 25.2%-69.8% on M2 Pro and 8.9%-61.7% on M3 Ultra across six methods, Qwen3-4B
              4-bit); KV-cache pruning reaches up to 1.75x on Apple and can lose on desktop NVIDIA.
              Also†: split-KV decode attention 1.20x on M4 Pro at 16k and about 1.0x on M2; an MoE
              gather kernel 1.05x-1.23x over mx.gather_qmm; an exploratory megakernel 1.8x slower
              (174 vs 96 us); a dependent matvec chain on M4 Pro reaches about 77 GB/s against 114 GB/s
              independent; dispatch costs about 3.04 us per op on MLX; Metal lacks cooperative launch
              and grid barriers.
value_to_us   Engine `rt_qmv_rows.cpp` and `rt_paged_sdpa.cpp`, stages I2 and I6; also PR-SPEC-1.
              It is an independent replication of S-3 and S-4 by another group: an M=1 port of a
              quantized matvec does not beat MLX qmv, and multi-row reuse of dequantized weights gives
              t(8)/t(1) near 4, not near 1. Their 4.1-4.5 is close to the engine's 4.42x on lm_head,
              reached without the engine's bitwise-row-equality constraint, which suggests the
              constraint is not what costs most. The megakernel result argues against fusing a whole
              layer into one shader. The speculative-decoding losses at batch one are a warning for
              PR-SPEC-1 and are passed to A-SPEC.
disposition   baseline (kernel numbers) and idea only (monomorphic variant buckets; prescaling trick)
repro         Code URL not found. Not reproduced by us.
conflicts     LIT-A-KERN-05 reports 1.02-1.33x decode over MLX from a fully native engine; this paper
              reports about 1.0x for a ported kernel inside MLX. Different scope (engine vs kernel).
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Kernel search by LLM agents

```text
id            LIT-A-KERN-07
aspect        A-KERN (also C-HAR)
title         Kernel Forge: An Agent Harness for LLM-based Generation and Optimization of CUDA Kernels
authors       Joshua Brodsky, Savini Kashmira, Jason Mars, Dhravid Kumar, Jayanaka Danatanarayana,
              Krisztian Flautner, Lingjia Tang (University of Michigan)
venue         arXiv:2607.24762 (version unknown)
date          July 2026 (exact day unknown)
links         https://arxiv.org/abs/2607.24762 ; described as open source, URL not found in the text read
evidence      preprint
claims        Records the operators an unmodified PyTorch model runs, groups them into workload
              variants, has an agent write CUDA candidates, compiles with nvcc, checks each against
              captured PyTorch eager outputs at a tolerance, and keeps valid ones in a persistent
              Monte Carlo tree search. Export is guarded: a generated kernel is dispatched only if valid
              and faster than eager. On a DGX Spark (GB10): 14 kernels beat eager, for example softmax
              2.83x (Gemma 4 E2B) and group_norm 1.70x. The operators that dominate runtime do not:
              linear is 90.13% of the Gemma region at 0.246x and falls back; grouped matmul is 93.62%
              of the Qwen region at 0.616x. 13 of 24 open-source operators beat eager against 1 of 9
              vendor-backed ones. "Validation is a workload-specific filter rather than a proof of
              correctness for all possible inputs."
value_to_us   Process for stage I7 packets, not a kernel. It says where agent-written kernels help
              (small tail operators) and where they do not (GEMM, where the bytes are). That matches
              S-1: the remaining single-stream headroom is not in the operators an agent can win.
              The guarded-export rule is the same shape as our parity floor (I8).
disposition   idea only
repro         Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-08
aspect        A-KERN (also C-HAR, A-ATTN)
title         Harness Engineering for LLM-Driven GPU Kernel Generation
authors       Yue Shui, Chenyu Ma, Hangfei Xu, Shengzhao Wen, Yanpeng Wang (Baidu)
venue         arXiv:2607.17979 (version unknown); tied to the MLSys 2026 FlashInfer AI Kernel
              Generation Contest
date          July 2026 (exact day unknown)
links         https://arxiv.org/abs/2607.17979 ; github.com/syhya/mlsys26-flashinfer-contest (not opened)
evidence      preprint
claims        Human-written skills, an evaluation harness and a profile-backed controller drive coding
              agents to produce CUDA, Triton and CuTe kernels on an NVIDIA B200. Promotion needs the
              whole workload distribution to improve with no correctness regression. Speedups over the
              supplied FlashInfer baselines: MoE FP8 1.62x, sparse-attention indexer 18.05x, sparse
              attention 29.68x, gated-delta-net decode 1.12x, gated-delta-net prefill 13.70x. A fully
              autonomous agent arm was slower than the baseline on two of five (0.27x on MoE FP8,
              0.83x on GDN decode). The authors say the loop "evaluates an Agent-Assisted engineering
              workflow, not an isolated LLM". A top-k numerical fault was missed by low-trial
              validation and found later†.
value_to_us   Stage I7 process, and the engine's chunkwise gated-delta scan (S-5). The 13.70x on GDN
              prefill against 1.12x on GDN decode repeats the pattern in LIT-A-KERN-05: large wins
              where rows are many, small wins at decode. The missed top-k fault is direct support for
              bitwise gates over tolerance gates and for more than a few trials per check.
disposition   idea only
repro         Repos listed as reproducibility artifacts; not opened, not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-09
aspect        A-KERN
title         KernelFoundry: Hardware-Aware Evolutionary GPU Kernel Optimization
authors       Nina Wiedemann, Quentin Leboutet, Michael Paulitsch, Diana Wofk, Benjamin Ummenhofer (Intel)
venue         arXiv:2603.12440v1
date          2026-03-12 (v1 read)
links         https://arxiv.org/abs/2603.12440 ; code URL not found
evidence      preprint
claims        MAP-Elites quality-diversity search over three behavioural dimensions (memory access,
              algorithmic structure, parallelism), with LLM mutation, meta-evolved prompts and
              templated kernels for tile and block parameter sweeps. Backends SYCL, CUDA, Triton.
              "an average speedup of 2.3x on KernelBench for SYCL" over PyTorch eager. Cites prior
              work that "spurious speedups of up to 50x can arise from incorrect kernels that pass
              test cases". No Metal target.
value_to_us   None for the kernels. Useful only as a warning for gate design: a benchmark with an
              absolute tolerance lets wrong kernels pass†.
disposition   idea only
repro         Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-10
aspect        A-KERN
title         KForge: LLM-Driven Cross-Platform Kernel Generation for AI Accelerators
authors       Taras Sereda, Burak Bartan, Ankita Nayak, Tom St. John, Natalie Serrino, Zain Asgar
              (Gimlet Labs)
venue         arXiv:2606.02963v1
date          2026-06-01 (v1 read)
links         https://arxiv.org/abs/2606.02963 ; code URL not found
evidence      preprint
claims        Two agents: one generates and refines a kernel, one reads profiler output (Nsight Systems
              or Xcode Instruments) and gives one recommendation per round. Lists six programming
              models including Metal for Apple silicon. NVIDIA B200, gpt-oss-20b against TensorRT-LLM
              v1.3.0rc9: +2.12% end-to-end throughput (2601.55 to 2656.61 tok/s) from three fused
              kernels (Add+RMSNorm 1.13x, MoE finalize 1.43x, Bias+RoPE+KV update 0.99x). Intel Arc
              B580, Triton: 5.13x geometric mean over the faster of eager and torch.compile on 37
              GEMM-plus-tail workloads, mainly from fusion and mixed precision. "A kernel that is
              faster in isolation may not improve full-model runtime." No Metal results in the text
              read.
value_to_us   Fusion candidates for I6: Add+RMSNorm and Bias+RoPE+KV-update are tail fusions the
              engine does not list. The honest end-to-end number (2.12% against a tuned engine) sets
              the expectation for what tail fusion buys once GEMM and attention are already good.
disposition   idea only
repro         Not reproduced by us.
conflicts     The paper's guardrails ban precision changes, yet the B580 gain is attributed mainly to
              mixed precision; not reconciled in the text read.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-11
aspect        A-KERN
title         Towards Automated Kernel Generation in the Era of LLMs
authors       Yang Yu, Peiyu Zang, Chi Hsu Tsai, Haiming Wu, Yixin Shen, Jialing Zhang, Haoyu Wang,
              Zhiyou Xiao, Jingze Shi, Yuyu Luo, Wentao Zhang, Chunlei Men, Guang Liu, Yonghua Lin
venue         arXiv:2601.15727v2
date          January 2026 (exact day unknown); v2 read
links         https://arxiv.org/abs/2601.15727 ;
              https://github.com/flagosai/awesome-LLM-driven-kernel-generation (reading list)
evidence      preprint (survey)
claims        Survey. Taxonomy: fine-tuned and RL-trained kernel models; agents (iterative refinement,
              evolutionary search, external memory, profiler integration, multi-agent); datasets;
              benchmarks (KernelBench, TritonBench, MultiKernelBench, BackendBench, FlashInfer-Bench).
              Open problems named: scarcity of optimized kernels and optimization trajectories,
              long-horizon agent failure, compile and evaluation latency, benchmarks limited to fixed
              shapes and the NVIDIA ecosystem.
value_to_us   Index only. Confirms that published kernel-generation evidence is almost all NVIDIA and
              fixed-shape; nothing published covers Metal kernels with bitwise gates.
disposition   idea only
repro         n/a
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Fusion and unusual-width GEMM

```text
id            LIT-A-KERN-12
aspect        A-KERN
title         Cross-Platform Fused MoE Dispatch in Triton: Portable Expert Routing Without CUDA
authors       Subhadip Mitra
venue         arXiv:2605.23911v1
date          2026-05-26 (date printed on the paper; v1 read)
links         https://arxiv.org/abs/2605.23911 ; https://github.com/bassrehab/triton-kernels
evidence      preprint
claims        Five Triton launches for an MoE layer: router (softmax or sigmoid plus top-k), permute,
              a fused gate+up GEMM that shares the A-tile loads and applies SiLU in registers before
              one write, a block-scheduled grouped down-projection, and unpermute. NVIDIA A100:
              89-131% of Megablocks throughput at batch <= 512 tokens (Mixtral-8x7B at 32 tokens:
              2.13 ms vs 2.78 ms; at 2048 tokens 16.48 ms vs 9.08 ms). The fused gate+up kernel is
              16-27% faster than unfused and is estimated to remove about 35% of global memory traffic
              (analytic). Fused expert FFN reaches 867 GB/s, 42.5% of A100 bandwidth. Loses under
              skewed routing (0.70x on Qwen2-MoE at Zipf 2.0). AMD MI300X: correctness only.
value_to_us   Engine MoE postfix benchmark (S-5), stage I6. The gate+up fusion with the activation in
              registers is the same design as the engine's and as LIT-A-KERN-05, so the source is at
              the frontier here. The skew result names a risk the engine's benchmark does not cover:
              fixed row tiles under unbalanced expert load.
disposition   idea only (design agreement; numbers are single author and internally inconsistent)
repro         Code public. Not reproduced by us.
conflicts     Internal: Table 4 and Table 2 give different times for the same configuration; the
              abstract's DeepSeek-V3 comparison is not backed by a Megablocks measurement.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-13
aspect        A-KERN
title         FlexQ: Efficient Post-training INT6 Quantization for LLM Serving via Algorithm-System
              Co-Design
authors       Hao Zhang, Aining Jia, Weifeng Bu, Yushu Cai, Kai Sheng, Hao Chen, Xin He
venue         arXiv:2508.04405v2
date          August 2025 (exact day unknown); v2 read
links         https://arxiv.org/abs/2508.04405 ; https://github.com/FlyFoxPlayer/FlexQ
evidence      preprint
claims        Calibration-free INT6 (W6A6, W6A8 on some layers), group size 128. No GPU has an INT6
              matrix instruction, so the kernel splits integers into bit planes, multiplies them with
              binary tensor-core operations and combines by shift and reduce; per-group dequantization
              is folded into the GEMM and activation quantization into the preceding kernel.
              Perplexity rise of no more than 0.1 on WikiText2 against FP16; "average 1.39x speedup
              over ABQ-LLM on LLaMA-2-70B linear layers"; 1.33x end to end over SmoothQuant. Kernel
              hardware (RTX 3090 Ti) and the 1.78-1.82x over cuBLAS W8A8 are from the summarized
              part†.
value_to_us   Low. It shows the general rule this section keeps meeting: a bit width with no native
              matrix instruction pays an emulation cost, and the win must come from folding the
              dequantization away. Apple GPUs have no binary matrix unit, so the method does not port.
disposition   reject (hardware-specific; no Apple equivalent)
repro         Code public. Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Apple GPU: multi-row quantized matmul and low-bit formats

```text
id            LIT-A-KERN-14
aspect        A-KERN (also A-DET, A-MLX)
title         [Metal] Tile fp quantized_matmul for 6-16 rows (ml-explore/mlx pull request 4712)
authors       dhiltgen (author); zcbenz (maintainer); utsav1033 (reviewer comment)
venue         GitHub pull request, ml-explore/mlx
date          opened 2026-10-16; state read from a copy of 2026-10-21: open, labelled
              "await verification", head 542c7bf
links         https://github.com/ml-explore/mlx/pull/4712 ; related merged PR 4682
              ("[Metal] Add staged affine_qmm_t_nax kernels with split-k")
evidence      code only
claims        Adds two kernels for quantized matmul at 6 to 16 rows (speculative and batched decode):
              qmv_mma, "using 8x8 simdgroup matrices", for M1 to M4; and qmv_nax, which reads each
              block of weights once, unpacks it and multiplies the rows "on the matrix units". Before
              this, MLX either re-read all weights once per row or used a split-K GEMM padded to
              32-row tiles. Author's end-to-end numbers on M5 Max (mlx_lm.benchmark, 512 prompt, 128
              generated): Qwen3.8-27B nvfp4 batch 1 unchanged (33.6 tok/s); batch 8 113.1 to 187.9
              (1.66x); batch 16 149.5 to 298.4 (2.00x); mxfp4 batch 16 2.10x; mxfp8 batch 16 1.72x.
              A reviewer on M4 measured the op at 1.5-3.3x for 6 to 16 rows. Reduction order and
              bitwise equality with the single-row kernel are not stated; the reviewer reports the
              "same error as main against fp32 reference". Disclosed as co-developed with a coding
              agent.
value_to_us   Engine `rt_qmv_rows.cpp`, stages I6 and I8, and gate design for batch invariance. This
              is the shipping frontier for exactly the regime S-3 measured (M = 8 rows). S-3 kept each
              row bitwise equal to M=1 and paid 4.42x for 8 rows; this PR uses matrix hardware, which
              S-3 notes reorders the sum, and gets about 2x end to end at batch 16. So the frontier
              buys batched throughput by giving up equality with the M=1 kernel. Whether a row's bits
              under the matrix path depend on M or on tile position is not stated anywhere we found;
              that is a measurement, not a literature question. The 32-row padding it replaces is the
              same occupancy problem as S-2.
disposition   baseline (pin the MLX commit that contains or excludes it in §7.1) and challenger arm
              (matrix-unit rows) against the engine's bitwise row kernel
repro         Code public in the PR. Not reproduced by us.
conflicts     LIT-A-KERN-26 avoids matrix hardware on NVIDIA because its accumulation order is
              unspecified; LIT-A-KERN-15 gets bit-identical output from matrix units by going integer.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-15
aspect        A-KERN (also A-DET)
title         Integer-Exact Microscaling: Running MXFP4 Language Models on INT8 Matrix Units
authors       Shinyoung Kang, Junhyung Ahn, Yujun Kim, Jungho Park
venue         arXiv:2611.00486v1
date          2026-10-31 (v1 read)
links         https://arxiv.org/abs/2611.00486 ; https://github.com/shinyoungkang1/mxfp4-int8-m5†
evidence      preprint
claims        Target is the Apple M5 matrix units through Metal 4 matmul2d. Measured operand rates on
              M5: INT8 x INT8 reaches 109-127 TOPS, 1.79-1.98x the FP16 rate; FP16 x INT8 and
              FP16 x INT4 run at 0.68-0.96x of FP16. Weights are MXFP4 (E2M1 elements, blocks of 32,
              E8M0 scales); activations are per-token symmetric INT8 (W4A8). A "spread-constrained"
              variant raises any block exponent that is more than 3 below the row maximum, so a row
              becomes one INT8 vector times one power-of-two scale and a layer becomes one INT8 GEMM
              with one rescale per output; 97.9-99.97% of weight rows already satisfy the condition.
              INT32 accumulation cannot overflow for K up to about 176k. Dense prefill unpacks a
              layer's weights once per call and runs a plain INT8 matmul2d; unpacking inside the
              K-loop ran at 0.39-0.55x of FP16. Scales, residuals and SwiGLU are applied in registers.
              Prefill against MLX: 1.34-1.74x dense, 1.10-1.57x on two MoE models; linear layers
              1.37-1.90x. The system "produces outputs bit-identical to the quantized reference";
              decode logits are bit-identical to the prefill kernels run one token at a time.
              Accuracy (WikiText-2, Qwen3-1.7B): BF16 9.40, NVFP4 W4A8 10.51, spread-constrained
              MXFP4 10.99, integer-exact variant 10.40. Limits stated: NVFP4 is the most accurate
              4-bit format on every model tested; the integer-exact files are no longer MXFP4;
              one M5 Max†.
value_to_us   Engine Metal 4.1 int4+E8M0 work, stages I4 and I6; gates G-INF and the determinism
              gates. Three points bear on us. First, it gives a published cause for S-2: on M5 a
              float operand against a 4-bit integer operand is slower than plain FP16, and unpacking
              inside the K-loop is about half FP16 speed; the engine's Split-KV multiplies a bf16
              query against int4 K/V. Second, integer sums do not depend on
              order, so an all-integer matmul gives matrix-unit speed and bitwise reproducibility
              together, which S-3 found impossible for float (the matrix unit reorders the sum).
              Third, the engine's format (int4 values, E8M0 scale per block of 32) is already the
              MXFP4-like layout this method needs. The cost is INT8 activations, which is lossy
              against bf16 activations and therefore an opt-in path behind a preregistered tolerance
              (ONE_MIND.md §3.4 item 3).
disposition   challenger arm (integer-exact matmul2d for prefill and batched rows on T-MAC)
repro         Code said to be public†. Not reproduced by us.
conflicts     LIT-A-KERN-17 and this paper agree that NVFP4 beats MXFP4 on accuracy.
              LIT-A-KERN-03 found no low-bit acceleration at all on M4; consistent if M5-only.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-16
aspect        A-KERN (also A-PREFIX)
title         When Quantization Is Free: An int4 KV Cache That Outruns fp16 on Apple Silicon
authors       Mohamed Amine Bergach
venue         arXiv:2605.05699v1
date          2026-05-07 (v1 read)
links         https://arxiv.org/abs/2605.05699 ; github.com/aminems/AppleSiliconFFT†
evidence      preprint
claims        One fused Metal kernel applies a sign-randomized Fourier rotation, per-channel scaling,
              per-group abs-max and int4 nibble packing in a single dispatch, using SIMD shuffles in
              place of threadgroup memory. Apple M1 (8-core GPU, 16 GB), PyTorch-MPS: end-to-end
              ms/token against an fp16 cache improves by 0.7% to 8.2% (Gemma-3 1B, prefix 256: 71.2
              to 65.4 ms; Qwen2.5-1.5B, prefix 1024: 137.1 to 134.9 ms) with about 3x less cache
              memory in full-attention layers. Quality is uneven: 4-bit Qwen2.5-1.5B has a perplexity
              change of +638.6 in the deployed setting (+7975 per-token before per-channel scaling);
              Gemma about +3.6. States the advantage is specific to unified memory. Does not fuse
              dequantization into an attention kernel in the text read.
value_to_us   T-M1 tier (the only machine available is an M1) and the engine's optional rotated
              low-bit KV tier in its completion plan. It is the one paper found that measures int4 KV
              on an M1. The speed effect is small and the quality loss on one model is large, so it
              does not support enabling int4 KV by default. The fused rotate-quantize-pack write
              kernel is a usable pattern.
disposition   idea only
repro         Code said to be public†. Not reproduced by us.
conflicts     Internal: the abstract's "-3 to -8%" excludes its own -0.9% row; the abstract's
              perplexity change of 0.000 is for a different setting from the 4-bit Qwen result.
              LIT-A-KERN-24 reports that plain INT4 KV scores zero on a reasoning model without
              rotation; consistent.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### NVIDIA: microscaling formats and what quantization buys

```text
id            LIT-A-KERN-17
aspect        A-KERN
title         Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization
authors       Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Shubhra Pandit, Alexandre Marques,
              Mark Kurtz, Saleh Ashkboos, Torsten Hoefler, Roberto L. Castro, Eldar Kurtić,
              Dan Alistarh
venue         arXiv:2509.23202v3 (venue not stated on the page read)
date          September 2025 (exact day unknown); v3 read
links         https://arxiv.org/abs/2509.23202 ; FP-Quant and QuTLASS repositories named, URLs not in
              the text read
evidence      preprint
claims        MXFP4 is blocks of 32 with E2M1 elements and E8M0 scales; NVFP4 is blocks of 16 with
              E2M1 elements and E4M3 scales. MR-GPTQ adapts GPTQ to FP4 grids with block-wise Hadamard
              rotations. QuTLASS kernels on Blackwell fuse the online rotation, quantization and scale
              computation as an epilogue; the scale factors must be rearranged for the tcgen05 matrix
              instruction. Abstract: up to 3.6x layer-wise and 2.2x end to end on B200, 6x and 4x on
              RTX 5090, against FP16. Llama-3.1-8B W4A4 average recovery: NVFP4 with MR-GPTQ 96.08%,
              MXFP4 round-to-nearest 87.83%, MXFP4 with MR-GPTQ 93.31%. Section heading: "No Lossless
              Format". Kernels are not optimized for small batch†.
value_to_us   Stage I4 and I6 for the weight format on T-CUDA, and the engine's int4+E8M0 choice.
              A power-of-two block scale (E8M0, the engine's choice) is the less accurate of the two
              standard 4-bit formats; closing the gap needs a rotation-aware quantizer, not a kernel.
              The epilogue-fusion pattern (rotate, quantize, compute scales in the producing kernel)
              matches Apple's cooperative-tensor guidance in LIT-A-KERN-01.
disposition   baseline (format and accuracy reference for any 4-bit arm)
repro         Code said to be public. Not reproduced by us.
conflicts     A machine summary of the paper says the layer-wise baseline is ideal low-bit matmul
              throughput, not FP16, against the abstract; unresolved†.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-18
aspect        A-KERN
title         Twice as Fast, Until It Isn't: Quantized Serving of Mid-Size Open LLMs
authors       Smit Kadvani, Kriti Faujdar, Spurthi Tallam
venue         arXiv:2611.04380 (version unknown); "Manuscript submitted to ACM"
date          November 2026 (sources checked by the authors on 2026-10-05)
links         https://arxiv.org/abs/2611.04380 ; no code
evidence      preprint (literature audit, no new measurements)
claims        Collects public vLLM and SGLang timings for 9B-20B models and explains them with a
              memory-bound against compute-bound rule. Examples: Qwen2.5-14B on one A100, batch 1:
              BF16 46.30 tok/s, GPTQ-Int4 98.02 (2.12x), falling to 1.64x at a 30,720-token prompt.
              Gemma 3 12B on H100: INT4 is 1.37x at batch 1 and 1.02x at batch 256. Gives a
              seven-item reporting checklist. No FP4-against-BF16 timing was found by the authors.
value_to_us   Benchmark design for PR-INF-1 (ONE_MIND.md §7.1). A quantized-kernel speedup measured at
              batch 1 does not carry to high batch, where the work is compute-bound. Any low-bit arm
              must be reported at batch 1 and at the batch sizes the scheduler actually runs.
disposition   idea only
repro         n/a
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-19
aspect        A-KERN (also A-ATTN)
title         Diagonal-Tiled Mixed-Precision Attention for Efficient Low-Bit MXFP Inference
authors       Yifu Ding, Xinhao Zhang, Jinyang Guo
venue         arXiv:2604.03950 (version unknown)
date          April 2026 (exact day unknown)
links         https://arxiv.org/abs/2604.03950 ; https://github.com/yifu-ding/MP-Sparse-Attn
evidence      preprint
claims        FlashAttention-style tiling where the diagonal window of recent tokens and a sink window
              use MXFP8 and all earlier tiles use MXFP4, in one fused Triton kernel on an NVIDIA B200.
              With a 128-token diagonal and 128-token sink, 2.30% of values are high precision.
              Attention time 7.110 ms against 12.491 ms for all-MXFP4 in the paper's table (sequence
              length not stated). Fusing the quantization pipeline into the kernel cuts it from
              7262 us to 98 us at 2k. Attention-score cosine similarity: MXFP4 0.714, NVFP4 0.982,
              mixed 0.988. LongBench averages do not fall, but single tasks do (passage retrieval
              80.00 to 37.00 on a 3B model).
value_to_us   Idea for a lossy attention tier only. The cosine figures say plain MXFP4 attention is
              poor (0.714) and the block-of-16 format is much better (0.982), which bears on the
              engine's E8M0 block-of-32 K/V format.
disposition   idea only
repro         Code public. Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### NVIDIA: attention kernels, full precision and low-bit K/V

```text
id            LIT-A-KERN-20
aspect        A-KERN, A-ATTN (also A-DET)
title         FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware
              Scaling
authors       Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao
venue         arXiv:2603.05451v1
date          2026-03-05 (v1 read)
links         https://arxiv.org/abs/2603.05451 ;
              https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute
evidence      preprint
claims        Written in CuTe-DSL for Blackwell. 128 x 128 matrix tiles with accumulators in tensor
              memory, specialized warpgroups (two for softmax, one for output correction, one driving
              the matrix units and loads). The exponential is split between the hardware unit and a
              software degree-3 polynomial on FMA units; softmax rescaling runs only when the running
              maximum grows past a threshold, with a final correction. On B200 with BF16, "up to 1.3x
              speedup over cuDNN 9.13 and 2.7x over Triton", up to 1613 TFLOPs/s at 71% utilization.
              Per-tile roofline: matrix multiply 1024 cycles, shared memory 768, exponential 1024.
              The polynomial exponential matches the hardware one to within 1 BF16 ULP on 99% of
              inputs. Compile time falls from 55 s to 2.5 s against FlashAttention-3†. Newer cuDNN
              is said to give similar performance†.
value_to_us   T-CUDA backend (ONE_MIND.md §3.4 item 7), stages I5 and I6 for attention. It is the
              reference attention kernel on Blackwell and the baseline any CUDA attention arm must
              meet. Two details matter for our gates: the exponential is not the same function on all
              entries, and rescaling is conditional, so its output is not bitwise comparable to a
              reference that uses one exp and rescales every step. The per-tile cycle budget is a
              model for the "bound first" rule the engine already follows.
disposition   baseline (T-CUDA attention)
repro         Code public. Not reproduced by us.
conflicts     LIT-A-KERN-25 finds FlashAttention-3 slower than default SDPA at a batch-1 decode shape
              on H100; different shape and generation.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-21
aspect        A-KERN, A-ATTN (also A-PREFIX)
title         FOSCAR: Accelerating Decode Attention over 2- and 4-Bit KV Caches through Affine Folding
authors       Donglin Zhuang, Pragaash Ponnusamy, Xiaoxia Wu, Shuaiwen Leon Song, Zhongzhu Zhou
venue         arXiv:2611.09722v1
date          2026-11-06 (v1 read)
links         https://arxiv.org/abs/2611.09722 ; https://github.com/FutureMLS-Lab/FOSCAR
evidence      preprint
claims        K/V are stored as 2- or 4-bit integers q with a per-group scale s and offset z
              (x = s*q + z). Instead of dequantizing each element, the scale and offset are folded
              into the other operand or the output: token-wise K scales each group's partial QK result
              and adds the offset times the query sum; channel-wise K scales the query first;
              token-wise V scales the attention weights before PV; channel-wise V scales the partial
              PV result. Matrix operands are built from the packed integers by bit manipulation, and
              no reconstructed K or V tile is materialized. The abstract says folding preserves "the
              dequantized attention output in exact arithmetic". Fraction of peak memory bandwidth
              reached at batch 128, 32K context: BF16 FlashInfer above 90% on H100 and B200;
              BitDecoding 70.0% (4-bit) on H100 and 36.1% on B200; FOSCAR 91.3% (INT4) on H100 and
              68.6% on B200. Geometric-mean kernel speedup over BF16 FlashInfer: INT4 2.83x on H100,
              2.30x on B200; over TensorRT-LLM NVFP4 on B200: INT4 1.00x. Serving throughput up to
              341% above a 16-bit baseline.
value_to_us   Engine Metal 4.1 Split-KV (S-2), stage I6. This is the published answer to the exact
              failure in S-2: a low-bit K/V kernel that reads 4x fewer bytes but reaches a fraction of
              the bandwidth of the plain kernel because per-element dequantization dominates
              instruction issue. BitDecoding at 36% of peak on B200 is the same shape as the engine's
              20-33 GB/s against 117-157 GB/s. Folding removes the per-element work. Our reading, not
              the paper's: the engine's scales are powers of two (E8M0) with no offset, so folding a
              scale into a partial sum is a multiplication by a power of two, which is exact in
              floating point short of overflow and underflow. That would make folding compatible
              with the engine's parity gate; it needs to be shown, not assumed.
disposition   challenger arm (affine or scale folding for the int4+E8M0 Split-KV kernel)
repro         Code public. Not reproduced by us.
conflicts     LIT-A-KERN-22 (same task, per-element dequantization in registers; FOSCAR measures it at
              a much lower bandwidth fraction on newer hardware).
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-22
aspect        A-KERN, A-ATTN
title         BitDecoding: Unlocking Tensor Cores for Long-Context LLMs Decoding with Low-Bit KV Cache
authors       Dayou Du, Shijie Cao, Jianyi Cheng, Ting Cao, Mao Yang
venue         arXiv:2503.18773 (version unknown)
date          March 2025 (exact day unknown)
links         https://arxiv.org/abs/2503.18773 ; https://github.com/DD-DuDa/BitDecoding
evidence      preprint
claims        Low-bit K/V packed into INT16 containers, the most recent tokens kept in FP16 in a
              residual cache and quantized when it fills. Dequantization runs in registers on the
              ordinary cores (bit operations into the matrix-instruction layout, then a fused
              multiply-add for scale and zero point), pipelined against the matrix multiply of the
              previous slice. For GQA the query tile is enlarged and warps are added along N to
              spread the dequantization work. Against FP16 FlashDecoding-v2: up to 7.5x on RTX 4090,
              4.8x on A100, 8.9x on H100; LLaMA-3.1-8B at 128K about 3x lower single-batch latency.
              At 32K: INT4 is 2.98x throughput at -0.2% LongBench accuracy, INT2 4.25x at -2.7%.
value_to_us   Engine Split-KV (S-2), stage I5 history. This is the design the engine's kernel most
              resembles: dequantize in registers per element, residual window in full precision,
              two-stage split. Its GQA fix (enlarge the query tile to fill the matrix tile) is the
              occupancy fix the engine's plan already names for half-empty tiles at GQA group 8.
              LIT-A-KERN-21 supersedes it on newer hardware.
disposition   baseline (prior method; superseded by LIT-A-KERN-21)
repro         Code public. Not reproduced by us.
conflicts     LIT-A-KERN-21 on achieved bandwidth.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-23
aspect        A-KERN, A-ATTN
title         MpFA: Hardware-Efficient Train-Free QK4V8 FlashAttention Kernels on Blackwell GPUs
authors       Chencheng Deng, Jianbin Fang, Dezun Dong
venue         arXiv:2609.33135v1 (page header names EuroSys 2027 as the conference; acceptance not
              confirmed)
date          2026-09-27 (v1 read)
links         https://arxiv.org/abs/2609.33135 ; no code link found
evidence      preprint
claims        Computes QK^T in NVFP4 and PV in FP8, with K stored in NVFP4 and V in FP8 and consumed
              without dequantization, at 1/2.56 of BF16 bytes per token. On Blackwell the block-scaled
              matrix instruction needs operands in shared memory and scale factors in tensor memory;
              the kernel co-locates scales with double-buffered accumulators. A rank-one compensation
              moves a key-dependent correction into one extra BF16 matrix multiply and recovers 62.5%
              of the accuracy loss for about 2.0% kernel overhead. On B200: prefill 1.31-1.33x over
              BF16 FlashAttention-4 at 16K-128K; decode kernel 2.08x over split-KV BF16
              FlashAttention-4 at 8K-128K; end to end 2.81x over the BF16 backend and 1.06x over FP8
              FlashInfer. In its motivation study†, NVFP4 for both products is slower than BF16
              (0.87x); the mixed choice is 1.38x.
value_to_us   Stage I6 for low-bit K/V on T-CUDA. Two transferable points: the precision of the QK
              product and of the PV product should be chosen separately, and using the lowest
              precision for both can be slower than full precision. The second repeats S-2 on
              different hardware.
disposition   idea only (Blackwell-specific instruction constraints)
repro         No code found. Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-24
aspect        A-KERN (also A-PREFIX)
title         SAW-INT4: System-AWare 4-Bit KV-Cache Quantization for Real-World LLM Serving
authors       Jinda Jia, Jisen Li, Zhongzhu Zhou, Jung Hwan Heo, Jue Wang, Tri Dao,
              Shuaiwen Leon Song, Ben Athiwaratkun, Chenfeng Xu, Tianyi Zhang, Xiaoxia Wu
venue         arXiv:2604.19157 (version unknown)
date          April 2026 (exact day unknown)
links         https://arxiv.org/abs/2604.19157 ; https://github.com/togethercomputer/saw-int4
evidence      preprint
claims        Token-wise asymmetric INT4 K/V in a paged layout, with a block-diagonal Hadamard rotation
              of the head dimension (chunks of 16, 64 or 128) applied before quantization. The decode
              kernel rotates the query on the fly, so no extra pass over the cache is needed; a fused
              kernel does the rotation and the paged KV write together. Accuracy on
              Qwen3-4B-Thinking (five reasoning and coding tasks, 32k): BF16 75.64, plain INT4 0.00,
              rotation with 128-wide blocks 73.11, keys only 73.78. Serving on 2x H100, 32 concurrent
              requests: BF16 1030.5 tok/s per GPU, plain INT4 1217.5, rotated INT4 1242.2. Fused
              rotation costs nothing measurable in kernel time (529,918 ns against 533,146 ns).
              "applying rotation only to the key cache is sufficient in practice."
value_to_us   The engine's optional rotated low-bit KV tier and A-PREFIX. Plain INT4 K/V can destroy a
              reasoning model outright, and a cheap rotation fused into the write kernel fixes most of
              it at no kernel cost. Any int4 K/V arm of ours needs a quality gate on a reasoning
              workload, not only perplexity.
disposition   challenger arm (rotation fused into the KV write, if an int4 K/V tier is opened)
repro         Code public. Not reproduced by us.
conflicts     Internal: one table row label does not match the configuration whose score it carries.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Rooflines, launch overhead and determinism

```text
id            LIT-A-KERN-25
aspect        A-KERN (also A-SCHED)
title         Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM
              Decode
authors       Josef Chen
venue         arXiv:2605.30571v1
date          2026-05-28 (v1 read)
links         https://arxiv.org/abs/2605.30571 ; no public code URL
evidence      preprint
claims        Measurement study of batch-1 bf16 decode for three 7-8B models on H100, A100, L40S and
              L4. Defines a floor t = (weights + KV bytes) / peak bandwidth. Fraction of the floor
              reached at 2048 context on Qwen-2.5-7B: H100 0.270, A100 0.311, L40S 0.723, L4 0.810
              (H100: 14.83 ms observed against a 3.93 ms floor). CUDA Graphs give 1.259x on H100 and
              1.028x on L4. The author counts about 281 kernel launches per step and attributes the
              gap to launch overhead, adding that the pattern "is consistent with a launch-tax
              mechanism but does not prove it". At a batch-1 decode shape on H100, default SDPA
              (36.05 us per layer) beats FlashInfer (48.20 us) and FlashAttention-3 (79.25 us). On L4,
              step time by 4-bit stack: bnb-nf4 59.36 ms, AWQ+Marlin 45.24 ms, GPTQ+ExLlamaV2
              17.36 ms, against 62.32 ms for bf16.
value_to_us   Design of the T-CUDA backend and gate G-INF-4 (zero JIT, resident buffers). On a fast
              GPU single-stream decode is limited by the number of launches, not by bandwidth, so a
              CUDA backend behind the engine's C ABI should count launches per step as a first-class
              budget. It is the NVIDIA counterpart of S-1 (71% of roofline on Apple, where dispatch
              is cheaper; LIT-A-KERN-06 gives about 3 us per op on MLX against about 10 us on CUDA†).
disposition   idea only (single author; internally inconsistent in places) and baseline method for
              the floor ratio
repro         Not reproduced by us.
conflicts     Internal: a figure and its caption give different percentages for the same quantity.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-26
aspect        A-DET, A-KERN
title         Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures
authors       Liam Cooper, Shinnung Jeong, Hyeran Jeon, Jeffrey Young, Hyesoon Kim
venue         arXiv:2609.25624v1
date          2026-09-22 (v1 read)
links         https://arxiv.org/abs/2609.25624 ; code URL not found
evidence      preprint
claims        Linear layers rebuilt as Triton kernels that load BF16 weights and upcast to FP32 in
              registers, with every dot product done by IEEE-754 FMA on the ordinary cores. Matrix
              hardware is avoided because its internal accumulation is unspecified. Kernel
              configurations are compile-time constants chosen from the problem shape alone, with no
              autotuning: the same autotuner picks the same configuration for only 3 of 9 shapes
              across A100, L40S and H100. Split-K is deterministic: K is cut into segments whose count
              depends on K only, each summed in order, then the partials summed in ascending order.
              The reduction tree is "a pure function of the problem shape", and a row runs the same
              sequence "at any batch size from 1 to 64". Linear-layer outputs are "bitwise identical
              across NVIDIA Ampere, Ada, and Hopper GPUs"; end to end 1.17 to 3.1x faster than the
              prior deterministic method. Cost†: prefill reaches about 0.85x of cuBLAS. Attention and
              normalization remain vendor kernels and still cause rare flips†.
value_to_us   Written up fully by A-DET; listed here because it fixes kernel-engineering rules. It is
              the NVIDIA equivalent of the engine's rule in S-3 (the split count comes from N, never
              from M) and it reaches the same conclusion about matrix hardware. It shows the price is
              modest on NVIDIA (about 15% on prefill) where the engine measured a much larger price
              on Apple for multi-row matmul. Together with LIT-A-KERN-15 it frames the choice:
              float on ordinary cores with a fixed order, or integer on matrix units.
disposition   adopt (rule: kernel configuration is a pure function of shape; no autotuning on the
              exact path)
repro         Not reproduced by us.
conflicts     LIT-A-KERN-14 (matrix units for multi-row quantized matmul, order unstated).
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Shipping implementations

```text
id            LIT-A-KERN-27
aspect        A-MLX, A-KERN (also A-SCHED, A-SPEC)
title         Announcing vllm-metal: Concurrent Serving on Apple Silicon
authors       Ranran Haoran Zhang, Lik Xun Yuan, Chao Ju Chen, Eric Curtin, Michael Goin
venue         vLLM project blog; vllm-metal v0.28.0
date          2026-09-22; copy retrieved 2026-12-12
links         https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0
evidence      technical report (project blog)
claims        Model layers, weight loading and linear, MoE and MLP kernels are MLX's, unchanged. vLLM
              supplies the scheduler, paged KV block management, chunked prefill and sampling. The
              custom Metal code is a paged variable-length attention kernel, a port of vLLM's unified
              Triton kernel: queries packed as [total_q, H, D], a binary search over cumulative
              sequence lengths per threadgroup, K/V read through per-request block tables. Custom
              Metal paths also exist for multi-token prediction and for M5 matrix-unit prefill.
              Eight requests of about 6,000 prompt tokens in total on Qwen3.6-35B-A3B 4-bit: 3.64 to
              3.87 s wall time against 5.29 to 5.33 s for llama.cpp and 4.52 to 10.99 s for mlx_lm.
              Batched multi-token prediction on Gemma 4 E4B: output rate +20% at concurrency 1, +0%
              at 8, +9% at 16. Most other results are charts without numbers.
value_to_us   Baseline for PR-INF-1 (the engine already preregistered it) and stage I2 for
              `rt_paged_attention.metal`, whose header says it mirrors this varlen approach. It
              confirms the engine's unit of comparison: vllm-metal owns only the attention kernel and
              leaves every matmul to MLX, so a kernel-level win over it must come from matmul or
              from fewer launches, not from attention layout alone.
disposition   baseline
repro         Not reproduced by us (the engine has its own preregistered baseline run design).
conflicts     LIT-A-KERN-28 reports beating vllm-metal on single-stream throughput; its own table
              contradicts that on one model.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-28
aspect        A-MLX (also A-SCHED, A-PREFIX)
title         Native LLM and MLLM Inference at Scale on Apple Silicon
authors       Wayner Barrios
venue         arXiv:2601.19139v1
date          2026-01-27 (v1 read)
links         https://arxiv.org/abs/2601.19139 ; https://github.com/waybarrios/vllm-mlx
evidence      preprint
claims        A continuous-batching server around mlx-lm with prefix caching keyed by SHA-256 over
              prompt tokens. M4 Max, 4-bit: Qwen3-0.6B 525.5 tok/s against vllm-metal 365.8, mlx-lm
              356.2, llama.cpp 281.5; Qwen3-8B 93.3 / 87.1 / 79.9 / 76.9. Sixteen concurrent requests
              on Qwen3-0.6B: 441 to 1,642 tok/s (3.7x in the body; the abstract says 4.3x). No
              kernel-level content.
value_to_us   None for kernels. Candidate baseline for A-SCHED and A-MLX. Its lead is largest on the
              smallest model and gone at 30B, the same shape as LIT-A-KERN-04.
disposition   baseline candidate (for A-MLX to decide); several internal inconsistencies
repro         Code public. Not reproduced by us.
conflicts     Internal: abstract and body disagree on the batching speedup; one table row contradicts
              the text's claim of always beating vllm-metal.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-29
aspect        A-MLX, A-KERN
title         llama.cpp release notes, builds b12994 to b13171
authors       ggml-org/llama.cpp contributors
venue         release notes, read through a third-party aggregator
date          2026-12-04 to 2026-12-11; copy retrieved 2026-12-11
links         https://whatsnew.fyi/product/llama-cpp (aggregator of github.com/ggml-org/llama.cpp tags)
evidence      code only (secondary source)
claims        In one week: native F8_E4M3 Metal kernels for matmul, expert matmul, row gather and
              flash attention (b13030†); optimized F8_E4M3 dequantization on Metal (b13082); Metal
              flash attention reading K/V through row tables (b13081); a Metal direct matmul path for
              F16/BF16 (b13048: 1633 to 1526 us at 4096 x 512 x 14336); CUDA few-row quantized matmul
              kernels for F8_E4M3 (b13007†) and NVFP4 (v1.1.1†); CUDA fusions of RMS_NORM+MUL+ROPE and
              of gated-delta-net chains (b13088, b13098, b13115); a Metal fallback to the unfused path
              for two of four decode reductions (b13083).
value_to_us   Baseline hygiene for §7.1. The llama.cpp Metal and CUDA kernels change weekly and are
              moving the same way as MLX: few-row quantized matmul kernels, FP8 and FP4 native paths,
              tail fusions. Any comparison must pin a build tag, and a result against a build more
              than a few weeks old says little.
disposition   baseline (pin the build tag in every receipt)
repro         n/a
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

### A-KERN.4 What the summaries say when read together

These are observations across the sources, offered as input to stage I6. They are not decisions; those are made in ONE_MIND.md.

1. **Single-stream decode has little kernel headroom on any platform.** The engines that own every kernel beat MLX by 1.3x on a 0.6B model and by nothing at 26-35B (LIT 04, 05, 28). A ported quantized matvec lands at 0.95-1.00x of MLX (LIT 06). The engine's own S-1 and S-4 say the same.
2. **The matrix path pays where rows are many.** Prefill up to 6.4x over llama.cpp and 3.9x over MLX on M5 (LIT 05); batched decode at 6 to 16 rows about 2x (LIT 14); gated-delta prefill 13.7x against decode 1.12x (LIT 08). The published engines keep M=1 decode attention on SIMD.
3. **Low-bit is not faster by default.** fp8 is emulated on M4 (LIT 03); float against 4-bit integer operands is slower than FP16 on M5 (LIT 15); NVFP4 for both attention products is slower than BF16 on Blackwell (LIT 23); per-element dequantization reaches 36% of peak bandwidth on B200 (LIT 21). The engine's falsified Split-KV result (S-2) is the Apple instance of a result several groups have now published.
4. **The published fixes for point 3** are: fold scales out of the inner loop (LIT 21), make both operands integer (LIT 15), fill the matrix tile by enlarging the query tile under GQA (LIT 22, and the tile sizes in LIT 02), and choose precision per product (LIT 23).
5. **Exactness and matrix hardware.** Float matrix units have unspecified accumulation order on NVIDIA (LIT 26) and reorder the sum on Apple (S-3). Two published ways out exist: float on ordinary cores with a shape-only reduction tree (LIT 26, about 15% cost on NVIDIA prefill), or integer operands on matrix units, where order cannot matter (LIT 15). No source states whether an Apple `matmul2d` row's bits depend on the row count or tile position.
6. **Formats.** A power-of-two block scale over 32 elements is the least accurate standard 4-bit layout (LIT 15, 17, 19); blocks of 16 with an FP8 scale are better. Plain INT4 K/V can zero a reasoning model; a rotation fused into the write kernel recovers it (LIT 24). On an M1, int4 K/V buys a few percent and can cost a great deal of quality (LIT 16).
7. **Fusion.** Activation-in-register fusion of MoE gate and up projections is standard (LIT 05, 12) and matches the engine's benchmark. Tail fusions buy a few percent end to end on a tuned engine (LIT 10). A whole-layer megakernel on Metal was 1.8x slower† (LIT 06).
8. **Launch count is a budget.** On H100 batch-1 decode reaches 27% of its bandwidth floor, and graph capture recovers 1.26x (LIT 25).
9. **Agent-written kernels** win on small operators and lose on GEMM (LIT 07), need a human-built harness to be reliable (LIT 08), and have a documented record of passing tolerance tests while wrong (LIT 08, 09). No published Metal results exist (LIT 10, 11).

### A-KERN.5 Gaps, and sources found but not read

| Item | Status |
|---|---|
| AgentCompile: An LLM-Guided Compiler for Direct CUDA Inference (arXiv:2606.07665) | Found, **not read** (fetch service rate limit). No claim from it is used. |
| Fuse-All MoE Inference Kernel with Load Balancing on TPUs (arXiv:2611.17857); Ragged Paged Attention for TPU (arXiv:2604.15464) | Found, not read. TPU-specific; out of our backends. |
| FairyFuse (arXiv:2604.20913); Pushing the Envelope of LLM Inference with Ultra-Low-Bit Quantized Models (arXiv:2508.06753) | Found, not read. CPU ternary kernels; outside the Metal and CUDA scope. |
| TriAxialKV (arXiv:2605.17170); SealKV (arXiv:2612.02036); arXiv:2612.04377 | Found, not read. KV quantization; belong to A-PREFIX. |
| Vendor and blog posts on NVFP4 throughput on Blackwell | Found, not read. No primary measurement of FP4 against BF16 GEMM throughput was located; LIT-A-KERN-18 reports the same gap. |
| Metal Shading Language Specification 4.1 (Apple, 2026-06-04) | Found, not read. Needed for the exact alignment rules and type names referred to in LIT-A-KERN-01. |
| Row-count and tile-position dependence of `matmul2d` output bits on Apple GPUs | **Not in the literature found.** A measurement we would have to make. |
| Peak achievable memory bandwidth for GPU kernels on M5-class chips | Not stated by any source read; LIT-A-KERN-06 gives 440 GB/s for MLX without naming the device. |
| Numbers marked † | Come from a machine summary of the tail of a page. Each must be checked against the PDF before use. |

---

### A-KERN.6 Sweep of late-2026 preprints and code (2026-12-21)

Five parallel passes, one per kernel family, covered preprints from mid-November to 2026-12-21 and the code released with them. The reports are in `evidence/intake/kernel-sweep-2026-12/`: `SUMMARY.md` plus one per family (quantized mat-vec, decode attention, linear attention and GDN, integer and deterministic, Metal step runtime). Each report lists its search record and marks which papers were read only as abstracts. The engine thread checked the commits that change our plan against the cloned source: MLX e9ad529 (#5126), 1e90e424 (#5174), 5beed19 (#4922), 9ef1889 (#4973), 245dac1 (#5100); llama.cpp d35dc4d (#31669); mlx-lm e9308d7 (#1559). One correction: on the M1, #4973 routes SDPA to the split kernel from 9 rows (`gen < 15 ? 8 : 32`), not from 3. Nothing here was reproduced by us.

- *Nothing replaces our M1 kernels.* No released kernel on any GPU does integer GDN, exact attention whose answer is the same for every split count, or a whole integer decode on Metal. Unison (arXiv 2612.08359, code not released) is the nearest design and the only cross-vendor bit-exact result on an Apple GPU (M5 Max). It rounds ties to even, as we do, on a coarser grid.
- *Taken as ideas that leave our bits alone:*
  - per-KV-head FX attention launch;
  - GDN replay instead of rollback in verify (llama.cpp #31669);
  - mlx-lm's packed serial GDN kernel for float mode (#1559, MIT);
  - x-interleave in the float row kernel (metalSPARSE, arXiv 2611.14545);
  - an exhaustive 32-bit check of the scalar ops, and Unison's "0 changed answers vs fp32" bar;
  - a census of stalled decay updates in H-FX-3 (arXiv 2612.29580), with a Weyl-dither fallback (arXiv 2609.39185, ssm-dither@5fd80de, MIT);
  - lithos-metal's dispatch probe (6653b7d, Apache-2.0) as an M1 tool.
- *MLX upgrade hazards:*
  - #5126 drops the cached gated-delta chunk that our chunk pin relies on;
  - #4973 routes SDPA by row count;
  - #5100 rewrites affine qmv.
  
  #5174 (host encode, -12% on M5 Max by its author) is the gain that comes with the bump.
- *Command-buffer expectations:* Apple measurements from October to December put dispatch removal at 0 to 8% at batch 1, with persistent kernels neutral or slower (arXiv 2610.31479 and two probes). lithos-metal's ICB replay of Qwen3.5-0.8B reached 0.96x mlx-lm on an M5 Pro, by its authors' count.
- *CUDA, later:* Humming with `use_batch_invariant`, FlashInfer with a fixed split, vLLM's fused GDN decode, and int8-MMA digit splitting for exact sums (Unison, tritify@db52e0c).

## A-PREFIX — Prefix and KV reuse

### A-PREFIX.0 Search record (stage I5)

```text
window        2025-01 to 2026-12-12 for new work; 2023-11 to 2024-12 only for the baselines that 2025-2026 papers measure against
sources       arXiv (abstract page + HTML full text), vLLM design docs
queries       prefix caching agentic eviction; non-prefix / position-independent KV reuse; KV-cache-aware routing;
              KV offload SSD tiered persistent; KV compression for storage; cross-model KV sharing;
              prefix caching hybrid / state-space models; KV cache timing side channel; structured context KV reuse agents
read          44 sources fetched and summarized below (43 papers, 1 design doc)
read depth    Abstract page read in full for every entry. HTML body read through a fetch tool that returns the first
              ~40k characters verbatim and a machine summary of the rest. Numbers that come only from that machine
              summary are marked † and must be re-checked against the PDF before they are relied on in a
              preregistration. LIT-A-PREFIX-02 was read from the abstract only (HTML fetch failed).
not read      Primary docs or source of: SGLang HiCache, llama.cpp slot save/restore, mlx-lm prompt cache, NVIDIA Dynamo
              KV router, llm-d scheduler, Mooncake store, provider prompt-caching docs. These are shipping systems, not
              papers; they are named below only as other papers describe them. This is an open gap for stage I5.
read_by       Claude cloud session (model id not recorded in the repo by session rule), 2026-12-12
```

### A-PREFIX.1 What the literature says, in one page (EXTERNAL)

1. **Exact prefix reuse is the only reuse the field treats as lossless.** Production systems match prefixes because it changes no output (LIT-05). Every non-prefix, cross-context or cross-model method read here is approximate and measures a quality gap (LIT-13 to LIT-21). An independent benchmark finds trained and untrained repairs both lose quality on multi-hop QA (LIT-18), and a 2026 attack shows context-free chunk reuse lets one tenant poison another's cache (LIT-19).
2. **On agent workloads the win has moved from "have a prefix cache" to "what to evict and when".** 2025-2026 policies add structure that LRU lacks: workflow step distance (LIT-03), per-workload reuse probability and block offset (LIT-05), tool-call time-to-live (LIT-06), the pending queue (LIT-04), return-time models and cross-instance duplicates (LIT-02), and head-first eviction that keeps the conversation tail (LIT-01). These disagree with each other on which end of a history to evict (see conflicts in LIT-01 and LIT-05).
3. **Value = reuse likelihood × recompute cost ÷ size is already published in several forms** (LIT-22 FLOP efficiency, LIT-26 `t + τ·C/M`, LIT-05 `ReuseProb`, LIT-06 TTL utility). A typed-structure policy has to beat these, not only LRU.
4. **Hybrid and recurrent models break plain prefix caching**, because recurrent state exists only at the positions where it was checkpointed. Five 2025-2026 papers address this (LIT-22 to LIT-26). One claims bit-exact checkpoints without cutting the prefill (LIT-23).
5. **Persistence is an I/O path problem.** SSD-backed KV loses to DRAM unless the path is GPU-direct and the layout matches the engine's blocks (LIT-27, LIT-28, LIT-29). None of the storage papers states bit-identity of restored KV. The only on-device (unified memory) disk work is lossy (LIT-31).
6. **Compression for storage is lossy everywhere it is large** (LIT-34 about 20×, LIT-35 3-4×). Hidden-state storage halves size and restores by recompute (LIT-33).
7. **Shared prefix caches leak through time-to-first-token** (LIT-39). Defences are salt-scoped hashing (LIT-43), owner-flagged selective isolation (LIT-41) and metered latency padding (LIT-40).

**Current best published method (I5 requirement).** There is no single one and no common benchmark; papers use different traces, engines and hardware and their ratios must not be compared across papers (LIT-38 says the same). By sub-problem, the strongest claims read are: eviction on agent traces LIT-01 (Penelope) and LIT-04 (PEEK); agent scheduling with pinned KV LIT-06 (Continuum); hybrid-model exact caching LIT-23 (FrontierReplay); SSD tier LIT-28 (FlatCake), which reports beating LIT-27 (Tutti); non-prefix reuse LIT-13 (EPIC) and LIT-14 (C²KV), both approximate.

**Best shipping implementation (I5 requirement).** The stock baselines that nearly every paper measures against are SGLang's radix cache with LRU and its hierarchical GPU-CPU cache (LIT-44), and vLLM automatic prefix caching with hashed blocks (LIT-43), with LMCache as the offload layer (LIT-30). That is evidence of adoption, not a measurement by us. The shipping systems listed under "not read" still need a primary-source pass.

---

### A-PREFIX.2 Exact prefix caching, eviction and scheduling for agent workloads

```text
id            LIT-A-PREFIX-01
aspect        A-PREFIX, B-DAG
title         Rethinking KV Cache Eviction for Agentic LLM Serving
authors       Jiakun Fan, Han Meng, Yuxuan Xia, Hao Mark Chen, Dong Li, Dimitrios S. Nikolopoulos
venue         arXiv 2611.00391v1
date          2026-11-03 (v1, read)
links         https://arxiv.org/abs/2611.00391 ; code: none found
evidence      preprint
claims        System "Penelope" on SGLang (~2.5K lines Python, no new kernels). LRU picks the victim history, then eviction
              starts at the EARLIEST eligible position after the shared prefix ("head-first") and keeps the later-position KV.
              Evicted radix nodes keep tokens and links, marked missing, so the retained tail still matches; a "phantom
              request" recomputes the missing head in the same batch. Block-level release instead of whole nodes. Exclusive
              GPU and CPU tiers under one eviction order. Vs SGLang: mean TTFT down up to 60% and job completion time up to
              37% GPU-only; up to 76% and 60% with GPU+CPU tier. Table 2 (Qwen3-8B, 4 sessions): TTFT 10.4 to 4.5 s, JCT 81
              to 50 min. Hit rate 83.6% vs 66.5%†. Outputs bit-identical to the reference in tested configurations†.
              Hardware H100 80GB, A100-80GB, 1-8 GPUs. Models Qwen3-8B, Qwen3-32B, Qwen3-235B-A22B FP8. Workloads: Claude Code
              traces (24 sessions, 4,688 requests, median per-turn context 80K) and FreeInference (48 sessions, 4,089 requests).
value_to_us   Bears on `pages.rs`, `policy.rs`, `ctx_trie.rs` and PR-MEM-1. It is direct evidence that the conversation TAIL is
              the high-value part on coding-agent traces and that a prefix with a hole can be refilled exactly. ONE_MIND §3.5
              commits to leaf-first eviction; this paper reports the opposite order winning. Gains are small at low
              concurrency, which matches our own session-crossover finding.
disposition   challenger arm: head-first eviction with exact hole refill, against our leaf-first control
repro         code not public; weights public; not reproduced by us
conflicts     LIT-A-PREFIX-05 (evicts by offset, keeps prefix HEAD blocks); LIT-A-PREFIX-44 (leaf-first LRU)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-02
aspect        A-PREFIX, A-SCHED
title         Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving
authors       Chaofan Ling, Xuebing Yu, Yingquan Wang, Entong Li, Shihao Zhang, Lina Lu, Rongzhao Zhang, Shiliang Fan, Cong Pan,
              Xianggen Cheng, Li Zeng
venue         arXiv 2612.16206v1 (14 pages, 5 figures, 4 tables)
date          2026-12-10 (v1; ABSTRACT ONLY read, HTML fetch failed)
links         https://arxiv.org/abs/2612.16206 ; code: unknown
evidence      preprint
claims        CoRE treats each KV block as one globally shared logical object reachable by all instances and reclaims
              duplicate copies first. APP evicts first the suffixes that context rewriting has made unusable, measures
              revisit gaps in interleaved requests rather than wall time, and switches online among three return-time models.
              Mean TTFT down up to 38% with a host tier and 52% without; APP alone up to 34%; in simulation APP raises
              contiguous-prefix hit rate 6.4 points over LRU. Four agentic coding workloads on vLLM with Mooncake.
              Hardware, models, exactness: unknown.
value_to_us   "Suffix made unusable by context rewriting" is a typed fact a context DAG knows for free (a compaction or edit
              node invalidates its descendants). Bears on `policy.rs` and on which signals R1 in PR-MEM-1 may use.
disposition   idea only until the full text is read
repro         unknown
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs only)
```

```text
id            LIT-A-PREFIX-03
aspect        A-PREFIX, B-DAG, C-HAR
title         KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows
authors       Zaifeng Pan, Ajjkumar Patel, Zhengding Hu, Yipeng Shen, Yue Guan, Wan-Lu Li, Lianhui Qin, Yida Wang, Yufei Ding
venue         arXiv 2507.07400v1
date          2025-07-10 (v1, read)
links         https://arxiv.org/abs/2507.07400 ; code: none found
evidence      preprint
claims        An Agent Step Graph gives each agent a steps-to-execution value; cache nodes for fixed prompts inherit it as
              eviction priority (shared node takes the minimum of its children); varying suffixes are evicted first.
              CPU-resident KV for next-step agents is prefetched in background threads; nodes have four states (GPU, CPU
              backup, loading, offloading). Built on SGLang v0.4.4. Output unchanged: "guaranteed to preserve the semantic
              correctness of the output". Up to 1.83× single-workflow and 2.19× many-concurrent-workflow speedup over SGLang
              with hierarchical radix cache. Llama-3.1-8B on A10G 24GB; Qwen2.5-32B on H100.
value_to_us   The closest published relative of "the graph is the eviction policy". The graph here is the workflow, declared
              by the harness, not the typed context. Bears on PR-MEM-1 arms and on the om-harness to engine hint contract.
disposition   baseline for PR-MEM-1 (workflow-aware arm), if a reimplementation is feasible
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-01 (which keeps suffixes that KVFlow evicts first)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-04
aspect        A-PREFIX, A-SCHED
title         PEEK: Predictive Queue-Informed KV Cache Management for LLM Serving
authors       Bing Xie, Zhipeng Wang, Masahiro Tanaka, Zhen Zheng
venue         arXiv 2607.02525v2
date          2026-05-10 (v1); 2026-09-12 (v2, read)
links         https://arxiv.org/abs/2607.02525 ; https://github.com/xiexbing/peek (paper also says "Code will be released")
evidence      preprint
claims        An incremental radix tree over the PENDING QUEUE (O(D) insert/remove) lets admission and eviction see imminent
              reuse. Eviction score is the max over ancestors of pending_count × depth, lowest first. Admission orders by
              longest-prefix hit with a fairness lane (α = 0.7); falls back to FCFS when the queue has no shared prefixes.
              Up to 3.0×/2.6× cache hit, 7.9×/7.1× TTFT, 6.7×/5.5× end-to-end, 3.6×/4.5× throughput over the strongest stock
              SGLang/vLLM configuration, at 2× to 16× KV oversubscription. Up to 4×H100. Qwen2.5-32B, Llama-3.1-70B,
              Mistral-Small-24B, Gemma-2-27B†. LooGLE, RepoBench-Python, Mooncake trace, LMSYS arena†.
value_to_us   The pending queue is a zero-cost, exact signal of near-term reuse. Bears on `scheduler.rs` and `policy.rs`
              together: eviction must be able to read the queue. Authors note the gain vanishes in singleton traffic.
disposition   adopt as a signal (queue-informed eviction term); baseline for PR-MEM-1
repro         code URL given; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-05
aspect        A-PREFIX
title         KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider
authors       Jiahao Wang, Jinbo Han, Xingda Wei, Sijie Shen, Dingyan Zhang, Chenguang Fang, Rong Chen, Wenyuan Yu, Haibo Chen
venue         arXiv 2506.02634v5
date          2025-06-03 (v1); 2026-02-14 (v5, read)
links         https://arxiv.org/abs/2506.02634 ; trace sample https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon ;
              reference eviction https://github.com/vllm-project/vllm/pull/22236
evidence      preprint with public trace sample
claims        Characterizes one provider's production traces (to-consumer Trace A, to-business API Trace B). Ideal hit rates
              62% (A) and 54% (B). 10% of blocks give 77% of reuses. Single-turn requests give 97% of hits in Trace B. P99
              block lifespan in to-B is 97 seconds. Policy: evict by the tuple (ReuseProb_workload(t, life), −Offset), lowest
              first, which favours keeping prefix HEAD blocks; per-workload queues make victim choice O(workloads). Up to
              3.9% more cache hits and up to 41.4% better mean response time vs LRU, FIFO, LFU, S3-FIFO. 8×A800-80GB†.
              States that production treats hits as prefix matches because that preserves inference with no accuracy loss†.
value_to_us   The best public evidence on real reuse distributions, and a real public trace. Reuse is skewed and short-lived
              for API traffic. Bears on G-MEM-4 (headroom precondition) and the PR-MEM-1 workload definition.
disposition   baseline (workload-aware eviction arm) and DATA (public trace as a second workload)
repro         trace sample and vLLM PR public; not reproduced by us
conflicts     LIT-A-PREFIX-01 (head-first eviction on coding-agent traces vs keep-the-head here; workloads differ)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-06
aspect        A-PREFIX, A-SCHED, C-HAR
title         Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live
authors       Hanchen Li, Runyuan He, Qiuyang Mang, Qizheng Zhang, Huanzhi Mao, Xiaokun Chen, Hangrui Zhou, Huanchen Zhang,
              Alvin Cheung, Joseph Gonzalez, Ion Stoica (v7 list; v2 omits Huanchen Zhang)
venue         arXiv 2511.02230v7 (an ICLR 2026 virtual-site page exists for this title; acceptance not verified by us)
date          2025-11-04 (v1); 2026-09-08 (v7 abstract read; body read at v2, 2025-12-20)
links         https://arxiv.org/abs/2511.02230 ; https://github.com/Hanchenli/vllm-continuum (preview)
evidence      preprint
claims        When a request ends in a tool call, its KV is PINNED in GPU memory for a time-to-live
              τ* = argmax_τ P(τ, f)·Benefit − Cost, Cost = memory share × τ, Benefit = cache-miss cost + out-of-order cost,
              using per-tool return-time history (cold start: fixed default until 100 samples). Requests carry a program id;
              scheduling is program-level FCFS with pinned programs prioritized. v7 abstract: average job completion time
              improved by over 8× while improving throughput. v2: delay reduced 1.12× to 3.66×, throughput 1.10× to 3.22×.
              Llama-3.1-8B/70B on A100, H100, B200†; v7 adds Gemma-3 12B and GLM-4.5 355B. SWE-Bench (10.9 turns, tool time
              mean 925 ms, sd 3,550 ms) and BFCL V4 web search (6.3 turns). Baselines vLLM, Autellix, InferCept.
value_to_us   A tool-call edge with a learned return-time distribution is exactly a typed edge with a reuse probability.
              Bears on `policy.rs`, `scheduler.rs` and the active-inference policy (a belief about return time that is
              written back from outcomes).
disposition   baseline for PR-MEM-1 and PR-REG-2 (TTL pinning arm)
repro         code preview public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs v7 + HTML v2)
```

```text
id            LIT-A-PREFIX-07
aspect        A-PREFIX, C-HAR
title         Don't Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks
authors       Elias Lumer, Faheem Nizar, Akshaya Jangiti, Kevin Frank, Anmol Gulati, Mandar Phadate, Vamse Kumar Subbiah
venue         arXiv 2601.06007v2
date          2026-01-09 (v1); 2026-01-31 (v2 body read)
links         https://arxiv.org/abs/2601.06007 ; code: none
evidence      preprint (provider APIs only, no self-hosted engine)
claims        Over 500 agent sessions with 10,000-token system prompts on DeepResearch Bench. Prompt caching cuts API cost
              41-80% and improves time to first token 13-31% (the body also says 6% to 31%). Four layouts tested with cache
              breakers: none, full context, system prompt only, exclude tool results. Best layout differs by provider:
              "exclude tool results" for GPT-5.2 (79.6% cost), "system prompt only" for Claude Sonnet 4.5 (78.5%).
              Hits need exact prefix matches; minimum cacheable length 1,024 tokens (OpenAI, Anthropic), 4,096 (Google).
value_to_us   Harness-side evidence that WHERE dynamic content sits decides cache value, and that caching volatile tool
              results can cost more than it saves. Bears on om-harness prompt layout and on typed spans (tool result is a
              type with low reuse).
disposition   idea only (layout rule for the harness)
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-01 (tail and tool results are the valuable part when the engine can keep them)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-08
aspect        A-PREFIX, A-SCHED, C-HAR
title         Efficient LLM Serving for Agentic Workflows: A Data Systems Perspective
authors       Noppanat Wadlom, Junyi Shen, Yao Lu
venue         arXiv 2603.16104v1
date          2026-03-17 (v1, read)
links         https://arxiv.org/abs/2603.16104 ; https://github.com/mlsys-io/helium_demo
evidence      preprint
claims        "Helium": a workflow DSL is parsed into a DAG, optimized like a query plan (operator pruning, common-subgraph
              elimination), with a global prompt-output cache for deterministic operators and a templated radix tree over
              the plan that drives cost-based cache-aware scheduling and proactive pinning of static-prefix KV in vLLM†.
              "Optimized executions produce the same results as naive ones." Up to 1.56× over agent serving systems; 1.34× vs
              KVFlow on a 19-agent trading workflow†. Two H100 NVL†. Qwen3-8B/14B/32B, Llama-3.1-8B, vLLM v0.16.0†.
value_to_us   A DAG-as-plan view of the workflow with a radix tree templated from it. Batch workflows only. Bears on B-DAG
              and on how om-harness could hand a plan to the engine.
disposition   idea only
repro         demo code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-09
aspect        A-PREFIX, C-HAR
title         Cache Engineering for Agents
authors       Tianyu Fu, Ruoxi Wang, Zihan Min, Zhongqi Ren, Zhihao Li, Tengxuan Liu, Shengxu Mu, Hanling Zhang, Yu Wang
venue         arXiv 2610.28577v1
date          2026-10-21 (v1, read)
links         https://arxiv.org/abs/2610.28577 ; https://github.com/thu-nics/AKV
evidence      preprint
claims        Gives the AGENT cache operations: `drop(P)` removes selected KV from attention and `repos` rotates retained
              keys' RoPE positions, neither needing a re-prefill. An extended radix tree holds Drop and Reposition nodes and
              matches on operation history as well as tokens, reusing cached state "if and only if they are equivalent to
              the required states". Dropped cache is evicted before completed-request cache. Average benchmark score +1.7
              points, cost −27.7%, up to 1.2× output throughput and 1.5× P95 latency speedup; a further 7.1% cost cut over
              expert-designed context engineering. Eight A800-80GB†. MiniMax-M2.7, GPT-OSS-120B, MiroThinker-1.7-Mini.
              BrowseComp-Plus, xbench-DS, GAIA-Text, SWE-bench Verified. Linear-attention models are future work.
value_to_us   A radix tree whose nodes are typed operations, not only tokens, is the nearest published thing to a typed
              context IR over KV. Dropping changes outputs by design, so it is context editing, not exact reuse. Bears on
              `ctx_trie.rs`, B-DAG, and the model boundary (an agent-visible cache API).
disposition   challenger arm candidate (typed operation nodes; drop without re-prefill), behind an opt-in tolerance
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-07 (text-level context engineering breaks the cache; this avoids the break)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-10
aspect        A-PREFIX, B-DAG
title         ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents
authors       Yichu Fang, Sitong Wei, Haozhe Hu, Xiaoyu Shen
venue         arXiv 2608.19662v1
date          2026-08-20 (v1, read)
links         https://arxiv.org/abs/2608.19662 ; https://github.com/EIT-NLP/ReCache
evidence      preprint
claims        Each tool or skill schema is cached as an independent KV block. "Resource-wise attention" blocks attention
              between resources and resets positions to resource-local indices, so blocks compose in any order. The model
              is FULLY FINE-TUNED to this layout (frozen models left as future work). Structural pruning exposes resource KV
              to chosen layers and head groups only. Resource-wise attention matches dense tool-invocation F1 (82.3% vs
              82.4%) with 3.655× TTFT speedup (26.319 ms to 7.200 ms); full framework cuts allocated KV memory 92.43% and
              speeds attention 1.423×. Out of distribution it loses: 60.8 vs 66.3. Qwen3-4B and Qwen3-1.7B only. No
              comparison against prefix caching, CacheBlend or EPIC.
value_to_us   Shows tool schemas are a natural typed reuse unit, at the price of retraining the model, which our
              no-retraining constraint (PR-MEM-4) rules out.
disposition   reject for the engine (needs fine-tuning); idea only for typed tool-schema nodes
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-11
aspect        A-PREFIX, B-DAG, B-RET
title         Persistent Context Graphs for Efficient Memory Compaction in LLM Agents
authors       Jingbo Yang, Kwei-Herng Lai, Xiaowen Wang, Zhaoxuan Tan, Pei Zhou, Mengting Wan, Yaar Harari,
              Evgeniy Gabrilovich, Shiyu Chang
venue         arXiv 2609.40118v1
date          2026-09-30 (v1, read)
links         https://arxiv.org/abs/2609.40118 ; https://github.com/UCSB-NLP-Chang/ReCAP
evidence      preprint
claims        "ReCAP" keeps history blocks as graph nodes with attention-derived importance scores and dependency edges
              (attention above a threshold). At compaction it selects a subset by stored importance plus identifier overlap
              and one-hop expansion; nothing is deleted permanently. The graph holds scalars and links, not KV†. Estimated
              latency for compaction and cold restoration down about 95%; history per call roughly halved on SWE-Together;
              +19.8 and +41.2 accuracy points over full history on Lost-in-Conversation code tasks. One H100.
value_to_us   Edges learned from attention are a candidate utility signal for a context DAG. It is a context selector, not a
              KV store, so it belongs mainly to B-DAG. Listed here because selection decides which KV survives.
disposition   idea only (attention-derived edges as a utility signal); primary home is B-DAG
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-12
aspect        A-PREFIX, C-HAR
title         Workload-Aware Caching for Multi-Agent Systems
authors       Anas Mohamed, Kaizan Haque, Azal Ahmad Khan, Chetan Sharma, Shuwen Ge, Ali Anwar
venue         arXiv 2607.20495v1
date          2026-06-14 (v1, read)
links         https://arxiv.org/abs/2607.20495 ; code: none found
evidence      preprint
claims        Caches RESULTS of task-DAG nodes (not KV), exact-match keyed. Keep score = dependency count + 2 × recompute
              time + 0.01 × agent frequency, fixed weights†. Latency down up to 64.7% vs uncached and 31.1% on average vs
              the next best finite-capacity policy (LRU, LFU, FIFO, ARC). One A100, Qwen2.5 via Ollama.
value_to_us   A dependency-count term in an eviction score, measured against ARC. Result caching is a harness concern.
disposition   idea only
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.3 Non-prefix, cross-context and cross-model KV reuse (all approximate)

```text
id            LIT-A-PREFIX-13
aspect        A-PREFIX
title         EPIC: Efficient Position-Independent Caching for Serving Large Language Models
authors       Junhao Hu, Wenrui Huang, Weidong Wang, Haoyi Wang, Tiancheng Hu, Qin Zhang, Hao Feng, Xusheng Chen, Yizhou Shan,
              Tao Xie
venue         arXiv 2410.15332v3 (an ICML 2025 poster page exists for this title; not verified by us)
date          2024-10-20 (v1); 2025-05-27 (v3, read)
links         https://arxiv.org/abs/2410.15332 ; https://github.com/DerekHJH/epic
evidence      preprint
claims        Compile: each immutable chunk is prefilled alone from position zero and stored. Link: chunks are concatenated
              and only the first k tokens of each non-first chunk are recomputed (k = 2; a k = 0 variant uses dummy tokens)†,
              on the argument that initial "attention sink" tokens carry the position error. Up to 8× TTFT and 7× throughput
              over existing systems "with negligible or no accuracy loss"; up to 3× TTFT over CacheBlend with losses within
              7%. One A100-80GB†. Mistral 7B, Llama 3.1 8B, Yi Coder 9B†.
value_to_us   The reference point for cheap non-prefix reuse. It is approximate, so it sits outside our bitwise gate.
disposition   baseline for any opt-in lossy reuse experiment; not a candidate for the exact path
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-18 (independent benchmark: this repair recovers under half the quality gap on multi-hop QA);
              LIT-A-PREFIX-19 (security)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-14
aspect        A-PREFIX
title         C²KV: Compressed and Composable KV Cache Reuse for Efficient LLM Inference
authors       Chuheng Du, Junyi Chen, Hanlin Tang, Kan Liu, Tao Lan, Lin Qu, Chaoyue Niu, Shengzhong Liu, Guihai Chen, Fan Wu
venue         arXiv 2607.17715v1; comments say accepted by ACM SIGKDD 2026
date          2026-07-20 (v1, read)
links         https://arxiv.org/abs/2607.17715 ; https://github.com/s7a9/C2KV
evidence      peer reviewed (per arXiv comments; proceedings not checked)
claims        A trained sidecar extractor on a FROZEN base model encodes each document into a compressed, position-agnostic
              KV of learnable summary tokens (one per k source tokens)†. Up to 17× inference speedup on long contexts.
              MuSiQue F1 on Llama3.1-8B†: full context 0.3198; C²KV 4× 0.3587, 8× 0.3225, 16× 0.2746; naive reuse 0.1970;
              EPIC 0.2498; CacheBlend 0.2720.
value_to_us   Shows composable reuse can be bought with a trained adapter and no change to base weights. Lossy, and it adds a
              learned component inside the model boundary.
disposition   idea only
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-18 (trained adapters lose quality in 12 of 18 cross-checkpoint tests)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-15
aspect        A-PREFIX, A-ATTN
title         HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving
authors       Yifei Liu, Juntong Wu, Yang Liu, Junhao Hu, Minghao Li, Xiaoxu Chen, Weihang Chen (v3 order)
venue         arXiv 2607.01299v3
date          2026-07-02 (v1); 2026-11-05 (v3 abstract; body read at v2)
links         https://arxiv.org/abs/2607.01299 ; code: none found
evidence      preprint
claims        For linear-attention layers each segment caches a segment transition operator and a zero-start end state, and a
              composition law combines them with the prefix state in constant time per segment. For full-attention layers the
              first 8 tokens of each interior segment are recomputed and keys are RoPE re-rotated. Composition is
              "layer-exact" given the same input hidden state; end to end it is "near-exact" (8.92% relative L2 on one
              model†). TTFT down 3.25× on average and QPS up 1.66× over prefix cache, with a 1.71-point quality gap from full
              recompute. 8×H20†. Ring-linear and Qwen3.5 hybrid models†.
value_to_us   The transition-operator algebra for linear-attention state is the useful part: it is the mathematics of
              composing recurrent state across segments, relevant to our gated-delta and Mamba2 seats.
disposition   idea only (state composition law); the end-to-end method is approximate
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-23 (which insists on bit-exact hybrid caching)
read_by       Claude cloud session, 2026-12-12 (abs v3 + HTML v2)
```

```text
id            LIT-A-PREFIX-16
aspect        A-PREFIX
title         KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems
authors       Hancheng Ye, Zhengqi Gao, Mingyuan Ma, Qinsi Wang, Yuzhe Fu, Ming-Yu Chung, Yueqian Lin, Zhijian Liu,
              Jianyi Zhang, Danyang Zhuo, Yiran Chen
venue         arXiv 2510.12872v2
date          2025-10-14 (v1); 2025-11-01 (v2, read)
links         https://arxiv.org/abs/2510.12872 ; https://github.com/FastMAS/KVCOMM
evidence      preprint
claims        Keeps an anchor pool of KV offsets measured when the same segment appeared under different prefixes, and
              estimates the offset for a new prefix by interpolating anchors after RoPE de-rotation; falls back to dense
              prefill and stores a new anchor when nothing matches. Calls reuse "an approximate translation problem". Over
              70% reuse rate; up to 7.8× speedup, TTFT about 430 ms to about 55 ms. Single H100. Table 1 as read: HumanEval
              Pass@1 at 2 agents 86.3 original vs 81.4 KVCOMM, so "without quality degradation" does not hold in every cell.
value_to_us   Measured evidence that the same segment's KV under different prefixes differs by a structured offset.
              Approximate, homogeneous agents only.
disposition   idea only
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-18, LIT-A-PREFIX-19
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-17
aspect        A-PREFIX
title         DroidSpeak: KV Cache Sharing for Cross-LLM Communication and Multi-LLM Serving
authors       Yuhan Liu, Yuyang Huang, Jiayi Yao, Shaoting Feng, Zhuohan Gu, Kuntai Du, Hanchen Li, Yihua Cheng, Junchen Jiang,
              Shan Lu, Madan Musuvathi, Esha Choukse
venue         arXiv 2411.02820v4
date          2024-11-05 (v1); 2025-07-14 (v4, read)
links         https://arxiv.org/abs/2411.02820 ; code: anonymized in the paper
evidence      preprint
claims        A receiver model reuses the KV of a sender with the SAME architecture but different fine-tuned weights,
              recomputing a contiguous group of "critical" layers (about 11% of layers on average) found by offline
              profiling. Reusing the whole KV "leads to a huge loss in accuracy". Up to 4× throughput and about 3.1× faster
              prefill, "negligible quality loss". Two Azure VMs with 8×A100-80GB. No sharing across different base models.
value_to_us   Confirms the ONE_MIND §3.5 rule that K/V tensors are never shared across models: even fine-tunes of one base
              need per-pair profiling and recompute, and different base models are out of reach.
disposition   reject for the engine; supports the existing rule
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-18 (a cache from a different pretraining run lowers every method)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-18
aspect        A-PREFIX
title         KVShareArena: KV-Cache Reuse Across Contexts and Model Checkpoints
authors       Xi Shi, Mengxin Zheng, Qian Lou
venue         arXiv 2609.10266v2
date          2026-09-09 (v1); 2026-09-27 (v2, read)
links         https://arxiv.org/abs/2609.10266 ; https://github.com/xishi404/KVShare-Arena
evidence      preprint (benchmark)
claims        An independent benchmark of non-prefix reuse repairs: 2,150 questions from three QA datasets, five dense and
              mixture-of-experts models (4B-30B), 33 model-dataset settings. Scored as performance-gap-recovered (PGR).
              Table 3, multi-hop QA: position alignment only 0.209, CacheBlend (15% recompute) 0.436, EPIC LegoLink k=2
              0.463. A trained repair adapter loses quality in 12 of 18 producer-receiver pair tests. Calls prefix caching
              lossless†. H100.
value_to_us   The strongest single piece of evidence for "only DAG paths authorize byte reuse": with the best cheap repairs,
              more than half of the quality gap remains on multi-hop tasks. Also a ready-made harness if a lossy arm is ever
              preregistered.
disposition   adopt as the evaluation harness for any opt-in lossy reuse arm
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-13, -14, -16, -20 (their "negligible loss" claims)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-19
aspect        A-PREFIX
title         HijackKV: New Threat in Position-Independent KV Cache Reuse
authors       Yichi Zhang, Zhiqi Wang, Huan Zhang, Yuchen Yang
venue         arXiv 2607.19957v2
date          2026-07-22 (v1); 2026-07-31 (v2, read)
links         https://arxiv.org/abs/2607.19957 ; https://github.com/YichiCS/KV-Cache-Hijack
evidence      preprint (attack)
claims        Position-independent reuse matches chunks by token content, not by what preceded them. An attacker optimizes a
              prefix so that the cached KV of a following, common, benign chunk carries the attacker's goal; a victim whose
              prompt contains that benign chunk hits the poisoned cache with no attacker text in their input. 94% average
              success in a single attempt; still effective at 10% hit rate and 50% recomputation. Evaluation models and
              hardware not read.
value_to_us   A correctness and security argument, not only a quality one, for keying reuse on the full ancestor chain (our
              SHA-256 chain hash does this). Any future content-addressed span reuse must answer this attack.
disposition   adopt as a threat-model requirement for G-gates on any non-prefix reuse
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-13, -14, -16, -20 (their reuse assumption)
read_by       Claude cloud session, 2026-12-12 (abs + HTML, evaluation section not read)
```

```text
id            LIT-A-PREFIX-20
aspect        A-PREFIX
title         CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion
authors       Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, Junchen Jiang
venue         arXiv 2405.16444v3; EuroSys 2025 (per the HTML header)
date          2024-05-26 (v1); 2025-04-03 (v3, read)
links         https://arxiv.org/abs/2405.16444 ; https://github.com/LMCache/LMCache
evidence      peer reviewed
claims        Reuses per-chunk KV at any position and recomputes, per layer, the tokens with the highest KV deviation (about
              15%)†, pipelined with loading the next layer's KV. TTFT down 2.2-3.3× and throughput up 2.8-5× vs full
              recompute at "the same generation quality". 2×A40†. Mistral-7B, Yi-34B, Llama-70B†.
value_to_us   The 2024 baseline every non-prefix paper measures against.
disposition   baseline only, for opt-in lossy experiments
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-18 (PGR 0.436 on multi-hop QA)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-21
aspect        A-PREFIX, B-DAG
title         Prompt Cache: Modular Attention Reuse for Low-Latency Inference
authors       In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khandelwal, Lin Zhong
venue         arXiv 2311.04934v2; MLSys 2024 (per arXiv comments)
date          2023-11-07 (v1); 2024-04-25 (v2, read)
links         https://arxiv.org/abs/2311.04934 ; https://github.com/yale-sys/prompt-cache
evidence      peer reviewed
claims        A schema in a Prompt Markup Language declares reusable modules with fixed position ranges; each module's
              attention states are precomputed alone and concatenated at use. The stated approximation is "to limit the
              attention window to each prompt module". Abstract: latency reductions from 8× (GPU) to 60× (CPU); the
              introduction gives different ranges. Some accuracy cells drop†.
value_to_us   The original "typed schema over the prompt authorizes reuse" paper, and the closest prior art to a typed span
              IR. Its reuse is approximate because modules never attend to each other; SemDAG's claim has to be stated
              against it.
disposition   baseline and prior art to cite in the SemDAG rewrite
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-37 (Preble calls this sharing "a lossy process")
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.4 Prefix caching for hybrid and recurrent models

```text
id            LIT-A-PREFIX-22
aspect        A-PREFIX, A-ADAPT
title         Marconi: Prefix Caching for the Era of Hybrid LLMs
authors       Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, Ravi Netravali
venue         arXiv 2411.19379v3; MLSys 2025 (per the HTML header)
date          2024-11-28 (v1); 2025-04-10 (v3, read)
links         https://arxiv.org/abs/2411.19379 ; https://github.com/ruipeterpan/marconi
evidence      peer reviewed
claims        Recurrent (SSM) state can only be reused at the exact position it was saved, so naive checkpointing wastes
              memory. Admission: a speculative radix-tree insertion before prefill finds branch points that are purely input,
              and state is checkpointed only there and at the last decoded token. Eviction utility
              S(n) = recency(n) + α · flop_efficiency(n) (compute saved per byte), α tuned by replaying bootstrap requests.
              Up to 34.4× higher token hit rate and 71.1% (617 ms) lower P95 TTFT vs extended vLLM and SGLang baselines.
              8×A100-40GB, a 7B hybrid model, LMSys, ShareGPT, SWE-Bench†. Reuse is exact†.
value_to_us   Our design commits to gated-delta and Mamba2 seats and to persisting recurrent state. This is the baseline
              policy for where to checkpoint, and its utility term is a published form of P(reuse) × C(recompute) / size.
disposition   baseline (hybrid-model caching arm); utility form to compare R1 against
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-23, -25, -26 (each reports beating it)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-23
aspect        A-PREFIX, A-DET, A-ADAPT
title         FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models
authors       Zekun Wang, Yizhuo Wang
venue         arXiv 2611.26020v1
date          2026-11-20 (v1, read)
links         https://arxiv.org/abs/2611.26020 ; code: none found
evidence      preprint
claims        Splitting a prefill at checkpoint positions costs throughput, so the prefill runs uncut, a per-token input log
              is kept, and a state-only replay kernel writes recurrent checkpoints at structural boundaries afterwards.
              Replayed states match an uninterrupted prefill "identical bit for bit". Attention KV in 16-token pages with
              chained hashes and a radix index. Checkpoints are 49-67 MiB each, so only a few hundred fit; retention tiers
              (dead, superseded, speculative, proven, running) and dead slots are lent to the KV pool. 6-37× cheaper per
              token than recompute; median TTFT down 16-89%; up to 1.73× capacity at 80% SLO; up to 4.26× goodput; up to
              1.54× goodput over an approximate method. One A800 80GB, vLLM 0.30.0, 32 GiB cache. Qwen3.5-9B, Falcon-H1-7B
              and 4B/27B/34B. ShareGPT, SWE-agent, LongBench, GSM8K tree search. Baselines vLLM, Marconi, SPC, fixed-1024.
value_to_us   The only hybrid-model paper read that states bitwise exactness, which is our gate (§3.4 commitment 3 and 6). Its
              page size, chained hashes and radix index match our `pages.rs` design closely.
disposition   challenger arm for recurrent-state checkpointing once a recurrent seat exists; adopt the bitwise criterion
repro         code not public; not reproduced by us. One table/abstract mismatch was flagged by the reading tool, unverified.
conflicts     LIT-A-PREFIX-15, LIT-A-PREFIX-25 (approximate methods); LIT-A-PREFIX-22
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-24
aspect        A-PREFIX
title         Sparse Prefix Caching for Hybrid and Recurrent LLM Serving
authors       Mikhail Shirokikh, Sergey Nikolenko
venue         arXiv 2605.05219v1
date          2026-04-17 (v1, read)
links         https://arxiv.org/abs/2605.05219 ; code: none found
evidence      preprint
claims        Stores exact recurrent states at a sparse set of positions and recomputes the suffix from the deepest one.
              Placement of M checkpoints over N blocks is solved exactly by an O(NM) dynamic program over an exponentially
              weighted histogram of observed overlap depths. "It preserves exact outputs." No speedup numbers in the text
              (figures only). Tested on an RTX 2080 Super with one layer group of Qwen-3.5-0.8B; single runs, no error bars.
              Authors state append-only chat gains nothing.
value_to_us   A clean, exact formulation of checkpoint placement as an optimization over a reuse-depth distribution. Small
              scale evidence.
disposition   idea only (placement DP)
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML, complete)
```

```text
id            LIT-A-PREFIX-25
aspect        A-PREFIX, A-KERN
title         PrefixChain: Compact Prefix Caching for Hybrid LLMs
authors       Genglin Wang, Wangsong Yin, Liekang Zeng, Yeerzhati Abudunuer, Haoxuan Xu, Zhenyu Yan, Guoliang Xing
venue         arXiv 2611.40264v1
date          2026-12-01 (v1, read)
links         https://arxiv.org/abs/2611.40264 ; code: none found
evidence      preprint
claims        Recurrent checkpoints are stored like video frames: one full anchor state then up to 15 delta states, each a
              low-rank residual against its decoded predecessor, quantized to INT4 and entropy coded†. Checkpoints shrink
              31.3× to 55.7× "with negligible quality loss"; mean TTFT down up to 5.03× over SGLang, vLLM and Marconi; up to
              12.1× more recovery positions than Marconi. A800 80 GiB; Qwen3.5-9B, Qwen3.8-27B, Kimi-Linear, Kimi K3†.
value_to_us   Delta coding between neighbouring recurrent states is a strong storage idea. As published it is lossy.
disposition   idea only; a lossless delta variant would be our own question
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-23 (exactness)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-26
aspect        A-PREFIX
title         HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads
authors       Zaifeng Pan, Lucas Wang, Xinwei Qiang, Yanbo Zhou, Chang Chen, Zhengding Hu, Yue Guan, Yufei Ding
venue         arXiv 2610.41508v1
date          2026-11-02 (v1, read)
links         https://arxiv.org/abs/2610.41508 ; code: none found
evidence      preprint
claims        KV stays in GPU and CPU memory; historical recurrent checkpoints go to SSD, because a hit reads all matching KV
              but only ONE checkpoint. Checkpoint interval chosen to minimize memory cost plus recompute cost. Eviction score
              H = t + τ · C / M (timestamp plus recompute cost over size); a hit refreshes all earlier checkpoints on the
              matched path; a KV match without its recurrent state does not count as reuse. Up to 5.73× and 5.44× p99 TTFT
              speedup over vLLM-Marconi and SGLang-HiCache; recovers 87.0% and 84.9% of reusable tokens vs unlimited cache†.
              One H100. Qwen3.5-9B. Weka trace (3,784 requests, 125 sessions) and a TraceLab Codex subset (4,791, 68).
value_to_us   Tier assignment by access pattern (KV hot, checkpoints cold) fits our SSD tier, and the score is a published
              cost-aware recency form. Also names agent traces (Weka, TraceLab) other papers reuse.
disposition   baseline (cost-aware recency arm); idea for tier assignment by state type
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-22
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.5 Persistence, offload tiers and storage layout

```text
id            LIT-A-PREFIX-27
aspect        A-PREFIX, A-KERN
title         Tutti: Making SSD-Backed KV Cache Practical for Long-Context LLM Serving
authors       Shi Qiu, Yifan Hu, Xintao Wang, Wenhao Zhu, Jianqin Yan, Hao Chen, Kaiqiang Xu, Kai Chen, Yiming Zhang
              (abstract-page order; the HTML lists a different order)
venue         arXiv 2605.03375v1
date          2026-05-05 (v1, read)
links         https://arxiv.org/abs/2605.03375 ; code: none found
evidence      preprint
claims        A GPU-centric I/O path: pre-allocated NVMe files hold one key and one value object per layer per engine block,
              striped across SSDs; a GPU-resident io_uring-style queue issues peer-to-peer reads straight into GPU memory,
              cutting CPU work from O(layers × blocks) to O(layers); a slack-aware scheduler favours reads during prefill and
              defers writes. TTFT down 78.3% under strict SLO and 2× achievable request rate vs GDS-enabled LMCache; serving
              cost down 27%. Up to 25.9 GB/s retrieval†. Two H100, 4× 7.68 TB NVMe. Llama3-8B, GLM-4-9B-Chat-1M†.
              Bit-identity of restored KV: not stated.
value_to_us   Shows the SSD tier is limited by the CPU-mediated path and the layout, not the device. Our SSD tier restores in
              104 ms (INHERITED); on Apple unified memory there is no GPU-direct storage, so the transferable parts are the
              layer-major layout aligned to engine blocks and read-over-write priority.
disposition   idea only (layout and I/O scheduling); CUDA-tier candidate later
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-28 (reports lower TTFT than Tutti on agent traces); LIT-A-PREFIX-30
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-28
aspect        A-PREFIX
title         A Flat KV Cache Storage Architecture for LLM Serving
authors       Xin Huang, Teng Ma, Zhuoran Li, Yibo Zhao, Zhaoshi Li, Qianchao Zhu, Wei Yang, Chenxi Wang, Tao Xie, Youwei Zhuo
venue         arXiv 2610.38355v2
date          2026-10-29 (v1); 2026-11-19 (v2, read)
links         https://arxiv.org/abs/2610.38355 ; code: none found
evidence      preprint
claims        "FlatCake": DRAM and SSD are PEER media in one 64-bit address space, and a block never migrates after
              placement. Shared prompts and small writes go to DRAM; long agent sessions and large writes go to SSD. Each SSD
              session has a pre-allocated file; turns append layer-major segments; reads coalesce ranges. Reclaim is whole
              session extents with zero writeback. Mean TTFT near the latency knee 1.40×-2.42× better than the fastest
              baseline; 91.6% cache hit rate under load vs 71.1% for all three baselines; up to 2.16× token throughput.
              Baselines Mooncake (host-staged and GDS) and Tutti. Workloads: Claude Code, Qwen Bailian Coder and Mooncake
              conversation traces. 4 of 8 B200, 3 TB DRAM, 8× NVMe RAID 0†. Bit-identity: not stated.
value_to_us   "Place once by type, never migrate, append per session, reclaim by session" is a typed placement policy and
              maps onto DAG node types (shared spans vs session tails). Bears on the SSD tier and on `policy.rs`.
disposition   challenger arm candidate for the persistence tier (flat, typed placement vs demote-on-pressure)
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-27; LIT-A-PREFIX-29 (which promotes and duplicates across tiers)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-29
aspect        A-PREFIX
title         SARIA: Persistence-Aware KV Caching with Coordinated DRAM–SSD Reload for LLM Agents
authors       Hui Li, Qihui Zhou, Xiao Yan, Shumeng Zhang, Zijie Dai, Zequn Gong, Mingcong Song, Guoping Long, Hongjie Si,
              James Cheng
venue         arXiv 2610.31169v1
date          2026-10-23 (v1, read)
links         https://arxiv.org/abs/2610.31169 ; code: none found
evidence      preprint
claims        New blocks land in DRAM; a block is admitted to SSD only when its DRAM-eviction count or reuse count crosses a
              threshold, so short-lived KV never wears the SSD. SSD hits reload GPU-direct and a share is lazily promoted to
              DRAM. One radix tree of 512-token blocks (1,024 for hybrid models)†. SSD writes down 57.1-58.9% vs writing
              everything; mean TTFT down 42.3-79.7% vs DRAM-only. RTX PRO 6000 Blackwell 96 GB, 2× NVMe†. Qwen3-8B,
              Qwen3.5-9B†. TraceLab (350 sessions) and WEKA (170 sessions) agent traces†.
value_to_us   Admission control for persistence: write only what has shown reuse. On a laptop SSD, write volume is a real
              cost. Bears on the SSD tier admission rule.
disposition   baseline (reuse-gated SSD admission) for the persistence tier
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-28
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-30
aspect        A-PREFIX
title         LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference
authors       Yuhan Liu, Yihua Cheng, Jiayi Yao, Yuwei An, Xiaokun Chen, Shaoting Feng, Yuyang Huang, Samuel Shen, Rui Zhang,
              Kuntai Du, Junchen Jiang (abstract-page order)
venue         arXiv 2510.09665v2
date          2025-10-08 (v1); 2025-12-05 (v2, read)
links         https://arxiv.org/abs/2510.09665 ; https://github.com/LMCache/LMCache
evidence      technical report with open-source implementation
claims        A KV layer beside the engine: 256-token chunks gathered from paged GPU memory, layer-wise pipelined transfer,
              tiers across CPU memory, local disk, remote disk, Redis and object stores, async prefetch while requests
              queue, and a controller exposing lookup, move and pin. Up to 15× throughput on multi-round QA. Single node
              (8×H100): 1.9-8.1× smaller TTFT, 2.3-14× throughput vs vLLM†. Eviction policy and on-disk layout not described.
value_to_us   The de facto open offload layer and the baseline the 2026 storage papers beat. Its controller verbs (lookup,
              move, pin) are a reasonable minimum for our store API.
disposition   baseline (T-CUDA tier); API reference
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-27, -28 (both report large gains over it)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-31
aspect        A-PREFIX, A-MLX
title         KVSwap: Disk-aware KV Cache Offloading for Long-Context On-device Inference
authors       Huawei Zhang, Chunwei Xia, Zheng Wang
venue         arXiv 2511.11907v2
date          2025-11-14 (v1); 2025-12-11 (v2, read)
links         https://arxiv.org/abs/2511.11907 ; code: none found
evidence      preprint
claims        On a unified-memory edge device the full KV is written to disk during prefill; a low-rank compressed copy of
              the keys stays in memory to predict which groups of KV entries the next layer will need, and those are
              preloaded while the current layer computes. Lossy: on LLaMA3-8B, relative loss vs full KV is −2.6 (RULER) and
              −0.6 (LongBench) on NVMe. Up to 1.8× (NVMe) and 4.1× (eMMC) throughput at 32K context under the same memory
              budget, and 11.0× less KV memory than an idealized vLLM. Jetson Orin AGX 64 GB.
value_to_us   The only paper read on disk KV for a unified-memory device, which is our T-M1 situation (8 GB). It trades
              exactness for memory, so it is outside the default gate, but overlapping I/O with layer compute is reusable.
disposition   idea only (I/O overlap with compute); opt-in lossy arm at most
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-32
aspect        A-PREFIX
title         Adaptive Multi-Objective Tiered Storage Configuration for KV Cache in LLM Service
authors       Xianzhe Zheng, Zhengheng Wang, Ruiyan Ma, Rui Wang, Xiyu Wang, Rui Chen, Peng Zhang, Sicheng Pan, Zhangheng Huang,
              Chenxin Wu, Yi Zhang, Bo Cai, Kan Liu, Teng Ma, Yin Du, Dong Deng, Sai Wu, Guoyun Zhu, Wei Zhang, Feifei Li
venue         arXiv 2603.08739v1
date          2026-02-25 (v1, read)
links         https://arxiv.org/abs/2603.08739 ; code: none found
evidence      preprint (simulation on production traces)
claims        "Kareto" searches DRAM and disk sizes for a Pareto front and assigns a time-to-live per SUBTREE of the prefix
              tree by return on investment under a budget. Up to 9.3% throughput, or 58.3% lower latency, or 20.2% lower
              cost vs a fixed 1024 GB DRAM configuration. Simulator; Qwen3-480B via SGLang; chatbot, API and agent traces.
value_to_us   TTL per subtree is a structural policy over the prefix tree. Evidence is simulated.
disposition   idea only
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-33
aspect        A-PREFIX
title         Fast State Restoration in LLM Serving with HCache
authors       Shiwei Gao, Youmin Chen, Jiwu Shu
venue         arXiv 2410.05004v1; EuroSys 2025 (per arXiv comments)
date          2024-10-07 (v1, read)
links         https://arxiv.org/abs/2410.05004 ; code: none found
evidence      peer reviewed
claims        Store each layer's input hidden state instead of K and V ("half the size of the KV cache") and rebuild K and V
              with one projection per layer, overlapping I/O for one layer with compute for the previous†. TTFT up to 1.93×
              lower than KV offload with 1.92-2.40× less storage, and up to 5.73× lower than token recompute. 4×A100-40G†.
value_to_us   A third point between "store KV" and "recompute": half the bytes, and restoration is a deterministic projection,
              so in principle it can be gated bitwise against the reference path. Bears on the SSD tier format.
disposition   challenger arm candidate for the SSD format (hidden-state store vs KV store), exactness to be gated
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-34
aspect        A-PREFIX, A-KERN
title         KV Cache Transform Coding for Compact Storage in LLM Inference
authors       Konrad Staniszewski, Adrian Łańcucki
venue         arXiv 2511.01815v2 (reported elsewhere as ICLR 2026; not verified by us)
date          2025-11-03 (v1); 2026-03-11 (v2, read)
links         https://arxiv.org/abs/2511.01815 ; code: none found
evidence      preprint
claims        "kvtc": a per-model PCA basis from a one-off calibration (about 10 minutes on an H100 for a 12B model†),
              dynamic-programming bit allocation, quantization, then DEFLATE on GPU. Compression is "only for storage or
              transfer"†; a recent window and sink tokens stay uncompressed†. Up to 20× compression "while maintaining
              reasoning and long-context accuracy", 40× or more in specific cases. Lossy.
value_to_us   The strongest storage codec read. Lossy, so opt-in behind a preregistered tolerance (§3.4 commitment 3).
disposition   idea only for now; candidate lossy arm for the cold tier
repro         code not found; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-35
aspect        A-PREFIX
title         KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction
authors       Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W. Lee, Sangdoo Yun, Hyun Oh Song
venue         arXiv 2505.23416v2; NeurIPS 2025 Oral (per arXiv comments)
date          2025-05-29 (v1); 2025-09-30 (v2, read)
links         https://arxiv.org/abs/2505.23416 ; https://github.com/snu-mllab/KVzip
evidence      peer reviewed
claims        Scores each KV pair by the attention it receives when the model is asked to repeat the context, then evicts the
              low scorers once, so the compressed cache serves any later query. KV size down 3-4× and decoding latency about
              2×, on contexts up to 170K tokens, where query-aware baselines degrade under multiple queries. One A100 80GB.
              Qwen2.5-7B-1M, LLaMA3.1-8B, Gemma3-12B. No theoretical guarantee on information loss.
value_to_us   A query-agnostic importance signal for a cached span: usable as a utility score even if no KV is dropped. Lossy
              as an eviction method.
disposition   idea only
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-36
aspect        A-PREFIX
title         Where Should the KV Cache Live? Placement Policies Across GPU, CPU, and SSD for Long-Lived Sessions
authors       Srikanta Datta Tumkur, Jay Iyer, Mehar Simhadri, Sai Pavan Kumar, Sai Kapil Kumar, Ramesh Nampelly
venue         arXiv 2609.16215v1
date          2026-09-14 (v1, read)
links         https://arxiv.org/abs/2609.16215 ; code: none found
evidence      preprint (simulation only, synthetic workloads)
claims        A discrete-event simulator over three tiers. Tiering supports 73.02× more concurrent sessions per GPU; recency
              produces 2.30× less migration traffic than reuse frequency for chat. States that a single session collapses
              all eviction policies to identical results.
value_to_us   None as evidence (synthetic generators, assumed prices). Its single-session remark agrees with our inherited
              session-crossover finding.
disposition   reject as evidence
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.6 Cache-aware routing and cross-node KV

```text
id            LIT-A-PREFIX-37
aspect        A-PREFIX, A-SCHED
title         Preble: Efficient Distributed Prompt Scheduling for LLM Serving
authors       Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, Yiying Zhang
venue         arXiv 2407.00023v2
date          2024-05-08 (v1, per the abstract page); 2024-10-03 (v2, read)
links         https://arxiv.org/abs/2407.00023 ; https://github.com/WukLab/preble
evidence      preprint
claims        A global scheduler keeps radix trees of prefixes per GPU. Rule "E2": exploit the GPU with the longest cached
              prefix when matched tokens exceed remaining tokens, otherwise explore the GPU with the lowest cost
              (load + eviction + new prefill). Per-GPU queues ordered by cached-token share. 1.5× to 14.5× better average
              latency and 2× to 10× better p99 than SGLang and vLLM behind round-robin. Runs on top of vLLM or SGLang.
value_to_us   The reference cache-aware routing rule. Our first tiers are single node, so this matters for T-CUDA multi-GPU
              and for any multi-process Ares deployment.
disposition   baseline (routing), deferred to the multi-node phase
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-38
aspect        A-PREFIX, A-SCHED
title         From Inference Engine to Inference Control Plane: Connecting vLLM, llm-d, and the Evolution of Efficient
              Distributed LLM Serving
authors       Twinkll Sisodia
venue         arXiv 2609.23130v1
date          2026-09-19 (v1, read)
links         https://arxiv.org/abs/2609.23130 ; code: none
evidence      preprint (synthesis; "The contribution is synthesis rather than a new benchmark")
claims        Collects project-reported numbers and says they are "not a common benchmark and must not be averaged": llm-d
              prefix-aware routing about 3× output throughput and 2× faster TTFT vs round-robin (Llama 3.1 70B, four AMD
              MI300X); vLLM with Mooncake on 12 GB200s raising cache hit from 1.7% to 92.2% with 3.8× throughput. Proposes a
              transfer-vs-recompute rule: move a cached prefix from node i to j only when
              T_transfer + T_queue(j) < min(T_queue(i), T_recompute(j)). The tool flagged an internal inconsistency in its
              PagedAttention figure.
value_to_us   A map of the shipping distributed stack and a compact transfer-or-recompute inequality. Secondary source.
disposition   idea only; pointer list for the primary-source pass on llm-d, Dynamo and Mooncake
repro         not applicable
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-42
aspect        A-PREFIX
title         An Internet for the KV Cache: Rethinking Classical Infrastructure Boundaries in the LLM Inference Age
authors       Siddhant Ray, Nick Feamster, Junchen Jiang
venue         arXiv 2608.01526v1
date          2026-08-02 (v1, read)
links         https://arxiv.org/abs/2608.01526 ; code: none
evidence      preprint (vision paper with an analytic cost model, no experiments)
claims        Store-vs-recompute is a cost ratio over storage price, transfer price, reuse count and prefill cost, and the
              answer flips with the reuse horizon. Example: a 1 GB KV over 10 Gbps takes about 0.8 s and about $0.09, vs
              about 15 s and $0.47 to recompute on an 8×B200 cluster. Notes a model generation change that cut KV for
              100,000 tokens from 9 GB to 1 GB.
value_to_us   The cost model is a clean statement of C(recompute) vs C(store + load), which is the second factor of our
              block value. No evidence beyond arithmetic.
disposition   idea only
repro         not applicable
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.7 Security of shared KV caches

```text
id            LIT-A-PREFIX-39
aspect        A-PREFIX
title         The Early Bird Catches the Leak: Unveiling Timing Side Channels in LLM Serving Systems
authors       Linke Song, Zixuan Pang, Wenhao Wang, Zihao Wang, XiaoFeng Wang, Hongbo Chen, Wei Song, Yier Jin, Dan Meng, Rui Hou
venue         arXiv 2409.20002v5
date          2024-09-30 (v1); 2025-10-21 (v5, read)
links         https://arxiv.org/abs/2409.20002 ; https://github.com/Maxppddcsz/llm-sidechannel
evidence      preprint
claims        Time to first token reveals whether a request hit a prefix cache shared across users, which allows token-by-token
              recovery of another user's system prompt. Hit/miss detection accuracy 99% (false positive rate 0.003); 112.72
              queries per recovered token; 89.0% average recovery accuracy. Tested on SGLang and vLLM locally; a black-box
              survey of 11 providers found 7 with KV sharing†. Mitigation: share only in blocks of at least k tokens;
              recovery falls from 91.5% (k=1) to 49.0% (k=4) in an oracle simulation.
value_to_us   Any multi-user deployment of our engine needs a sharing boundary in the cache key. Local single-user use is not
              exposed.
disposition   adopt as a threat-model requirement (owner or tenant scope in the chain hash)
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-40
aspect        A-PREFIX
title         Mirage: Provable Defense Against LLM KV Cache Timing Side Channels with Topology-Aware Isolation
authors       Xiaobei Yan, Tianwei Zhang
venue         arXiv 2611.10756v1
date          2026-11-10 (v1, read)
links         https://arxiv.org/abs/2611.10756 ; code: none found
evidence      preprint
claims        Keeps cross-tenant sharing but meters it: a "Privacy Odometer" counts novel continuation branches probed under
              each prefix, and above a threshold the gateway pads streamed output to a constant target latency while the GPU
              keeps the cache benefit. Attack success driven to near the random-guessing floor on a 500-sample corpus across
              three models; up to 1.6× higher throughput than isolation-style defences. Built on SGLang. Hardware not found.
value_to_us   Uses the radix tree's branch topology as the security signal. Relevant only if cross-tenant sharing is wanted.
disposition   idea only
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-41 (selective isolation instead of padding)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-41
aspect        A-PREFIX
title         CacheSolidarity: Preventing Prefix Caching Side Channels in Multi-tenant LLM Serving Systems
authors       Panagiotis Georgios Pennas, Konstantinos Papaioannou, Marco Guarnieri, Thaleia Dimitra Doudali
venue         arXiv 2603.10726v3; DOI 10.1145/3801927.3858638 on the abstract page (venue name not read)
date          2026-03-12 (v1); 2026-10-30 (v3 abstract; body read at v1)
links         https://arxiv.org/abs/2603.10726 ; code: "will be open-sourced"
evidence      preprint with DOI
claims        Each cached entry carries an owner id and an attack flag. A non-owner hit on another user's entry flags it, and
              flagged prefixes are recomputed for non-owners; isolation activates only when hit and miss latency
              distributions are separable†. Up to 70% higher cache reuse and 30% lower latency than full per-user isolation.
              vLLM 0.8.5 on one A100 40 GB†; 0.007 ms per request and 32 bytes per entry overhead†.
value_to_us   Owner id per cached block is cheap metadata that a typed DAG node already has room for.
disposition   idea only (owner id on nodes); baseline if multi-tenant sharing is ever preregistered
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-40
read_by       Claude cloud session, 2026-12-12 (abs v3 + HTML v1)
```

### A-PREFIX.8 Shipping baselines (as documented)

```text
id            LIT-A-PREFIX-43
aspect        A-PREFIX
title         vLLM design documentation: Automatic Prefix Caching
authors       vLLM project
venue         project documentation, "latest developer preview" page (no version number shown; text refers to v0.11 and V1)
date          page footer 2026-06-23†; read 2026-12-12
links         https://docs.vllm.ai/en/latest/design/prefix_caching/
evidence      code only (documentation of a shipping implementation)
claims        Only FULL blocks are cached. A block's hash covers the parent block's hash, the block's token ids, and extra
              keys: LoRA ids, multimodal input hashes, and a cache salt "to isolate caches in multi-tenant environments". The
              default hash is SHA-256 as of v0.11 (over a pickle serialization; a CBOR variant exists). Blocks live in a
              preallocated pool with a doubly linked free queue and a hash-to-block map; eviction is LRU from the head of the
              free queue, and a request's blocks are freed in reverse so its last block is evicted first†.
value_to_us   The same construction as our exact-prefix paged KV with SHA-256 chain hashes (INHERITED), which places the
              source design at the shipping baseline rather than ahead of it. The extra-key list is a checklist for what must
              enter our chain hash (adapter id, modality hashes, tenant scope). Pickle inside the hash path is something our
              model boundary forbids.
disposition   baseline (shipping exact-prefix cache); adopt the extra-key checklist
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-01 (tail-first block eviction here vs head-first there)
read_by       Claude cloud session, 2026-12-12 (docs page)
```

```text
id            LIT-A-PREFIX-44
aspect        A-PREFIX, A-SCHED
title         SGLang: Efficient Execution of Structured Language Model Programs
authors       Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis,
              Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng
venue         arXiv 2312.07104v2
date          2023-12-12 (v1); 2024-06-06 (v2, read; RadixAttention sections only)
links         https://arxiv.org/abs/2312.07104 ; https://github.com/sgl-project/sglang
evidence      preprint with shipping implementation
claims        RadixAttention: a radix tree maps token sequences to KV tensors; it "evicts the least recently used leaf first";
              nodes carry reference counts; cache and running requests share one memory pool. Cache-aware scheduling orders
              the queue by matched prefix length and is proved offline-optimal in DFS order when the cache holds the longest
              request; the paper notes it "can lead to starvation". Throughput up to 6.4× and latency up to 3.7× lower,
              attributed to KV reuse, parallelism and constrained decoding together. Cache hit rates 50%-99%†.
value_to_us   The leaf-first LRU radix cache is our H0 control in PR-MEM-1 and the baseline in most 2025-2026 papers.
disposition   baseline (H0)
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-01
read_by       Claude cloud session, 2026-12-12 (abs + HTML, partial)
```

### A-PREFIX.9 Gaps this pass leaves open

- No primary-source read of llama.cpp slot persistence, mlx-lm prompt caches, SGLang HiCache, NVIDIA Dynamo, llm-d or Mooncake. The Apple Silicon engines are the PR-INF-1 roster, so this is the first follow-up.
- No paper read measures prefix caching on Apple unified memory, and none of the storage papers states bitwise equality of restored KV. Both are places where we would have to produce the evidence ourselves.
- Agent traces named by several papers (Claude Code traces, TraceLab, WEKA, the Alibaba Bailian sample, Mooncake) were not downloaded or inspected. Only the Alibaba sample and Mooncake are stated to be public in what was read.
- Every † number needs a PDF check before it is quoted in a preregistration.

---

## A-SPEC — Speculative decoding, retrieval drafting and lookup memory

Scope (ONE_MIND.md §4.0.1): drafters, tree verification, MTP heads, acceptance governors. This pass was asked by the owner on 2026-12-15 ("Does this method exist in preprints today? ... see what's been proven so we don't rework things that have been solved") about one method: draft the next tokens by looking up a store of earlier text (n-grams, suffixes, stored hidden states), check every drafted token in one pass of the model, and move lookups off the accelerator. It therefore also covers the neighbouring question of lookup tables inside the model (n-gram memory) and nearest-neighbour language models, which belong partly to B-RET and D-ARCH.

### A-SPEC.0 Search record

| Field | Value |
|---|---|
| Date of search | 2026-12-15 |
| Date window | 2019-11 to 2026-12 (the kNN-LM and speculative-decoding foundations are older; most entries are 2024 to 2026) |
| Sources | Firecrawl research index over arXiv (paper search, licensed full text, citation graph) |
| Query terms | retrieval-based speculative decoding datastore n-gram lossless; suffix tree speculative decoding agentic; multi-token prediction heads with verification in one pass; conditional memory n-gram embedding lookup host memory; nearest neighbor language model datastore hidden states; speculative decoding Apple Silicon unified memory; draft and verify fused in one forward pass |
| Entries | 71 summaries, LIT-A-SPEC-01 to LIT-A-SPEC-71 (32 to 37 in A-SPEC.8, 38 to 44 in A-SPEC.9, 45 to 51 in A-SPEC.10, 52 to 61 in A-SPEC.11, 62 to 66 in A-SPEC.12, 67 to 71 in A-SPEC.13) |
| Reading depth | Full-text passages were read for 06, 12, 16, 17 and 18 (the questions are in each `read_by` line). Every other entry is abstract level: its numbers are the authors' abstract claims and are marked **§**; check the paper before any number is used in a preregistration. |
| Not reproduced | Nothing here has been reproduced by us. Every `repro` field says so. |

Named but not read: prompt lookup decoding (Saxena 2023, a GitHub repository, no paper; the reference baseline in 08); Inference with Reference (arXiv:2304.04487); adaptive n-gram parallel decoding (arXiv:2404.08698); EAGLE-2/3 (arXiv:2406.16858, 2503.01840); Hydra; DSpark and DFlash; Speculative Decoding and Beyond survey (arXiv:2502.19732); NucEngram and the other Engram follow-ups listed in the search (2603.10087, 2610.21810, 2610.35985, 2611.37738, 2606.08347, 2609.03426, 2611.23386, 2609.35578, 2609.15126).

### A-SPEC.1 The frontier at a glance (EXTERNAL claims only)

| Question | What the literature reports | Entries |
|---|---|---|
| Can a lookup store replace a draft model? | Yes, and it is old news. Retrieval drafting from a datastore (REST, 2023), from the prompt and session (prompt lookup, session drafters), from suffix trees or automata over all earlier output (SuffixDecoding, SAM), and from tokens the verifier already scored (Token Recycling). All keep the output identical to the model's, because every drafted token is checked by the model. | 01–05, 08 |
| Does it pay on agent work? | This is where it pays most. Agents repeat code, logs, tool calls and earlier attempts. Reported speedups: up to 5.3× on SWE-Bench and Text-to-SQL (SuffixDecoding §), 4.37× at batch 1 for coding agents (AgSpec §), 4.4× on API-Bank (Oilbird §). | 03, 06, 07 |
| Can hidden states be the lookup key? | Yes, as a second key over the same store, keyed by hidden states the verifier already computed. About half of what exact matching misses on tool-call traffic was in the store but unreachable by exact match; the semantic key lifts accepted length 24–29%. Output stays the model's because drafts are still verified. | 06 |
| Can the lookup replace the model's answer (no verify)? | Only lossily. kNN-LM interpolates a nearest-neighbour distribution with the model's: lower perplexity, no gain in open-ended generation quality, and failure on reasoning even with perfect retrieval. NEST accepts retrieved spans by an approximate rule. | 24–28 |
| One pass for verify and the next draft? | Established. MTP or Medusa heads on the last hidden state draft the next block while the model verifies the current one; lookahead decoding runs a draft branch and a verify branch in one step, exact and with no store. | 11–15 |
| Is verification itself optimal? | Token-by-token verification is not; block verification is provably optimal in expected tokens per step, never worse, and gave 5–8% wall clock. | 10 |
| What about Apple Silicon, batch 1? | Mostly negative. One MLX study: on a 4-bit Qwen3-4B every method tested (draft model, n-gram, cascade, EAGLE-3, DFlash, DDTree) lowered decode throughput on M2 Pro and M3 Ultra; n-gram was closest to break-even, and some configurations gained (n-gram +13% decode on M3 Max). A second study shows why: llama.cpp's quantized Metal path runs a 2-to-7-token verify as one matrix-vector product per token, so verify cost grows linearly, while a matrix-matrix path verified 5 tokens for 1.20× the cost of 1. Quantized Metal logits were not batch-invariant. | 16, 17 |
| Lookup tables inside the model, off the accelerator? | Established and in production at DeepSeek. Engram: hashed n-gram tables with deterministic addresses, so rows are prefetched from host memory while earlier layers run; a 100B-parameter table in host DRAM cost under 3% throughput; gains on knowledge and reasoning. Needs training. Training-free variants: COUNT (n-gram counts on host weight the model's own unembeddings), NGM (pretrained token embeddings as memory). Serving: tables on NVMe at ≤1.4% time per token, bit-exact with the original gather. | 18–23 |
| Risks | Draft acceptance patterns leak through timing and packet sizes: query fingerprinting up to 100% for REST and datastore contents at over 25 tokens/s. Relaxed (lossy) verification rewrites the output distribution and can degrade quality badly. | 29–31 |

Gaps the literature leaves open (observations about the sources, not decisions): no published system drafts from a typed, persistent, cross-session store (a typed DAG or graph) rather than flat token text; no paper reports retrieval drafting with a verify path proven bit-identical to width-1 decode (08 reports 94% token-identical, every divergence at a numerical near-tie); no measurement on an 8 GB M1; no paper combines a model's native MTP layer with store drafts in one verified block; no paper prices drafting in energy and time together on Apple hardware except 08 and 09 (on other consumer machines).

### A-SPEC.2 Retrieval and n-gram drafting (lossless)

```text
id            LIT-A-SPEC-01
title         REST: Retrieval-Based Speculative Decoding
authors       Zhenyu He, Zexuan Zhong, Tianle Cai, et al.
date          arXiv:2311.08252, 2023-11-14
links         https://github.com/FasterDecoding/REST
claims        § Drafts come from exact matches of the current suffix in a datastore of existing text; no draft model, no training. 1.62× to 2.36× on code and text generation, 7B and 13B models, batch 1.
value_to_us   The original "log the answer and look it up" drafter. The datastore is flat text; our store is the GlobalMind.
disposition   baseline (control arm for any store drafter of ours)
repro         code public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-02
title         CREST: Effectively Compacting a Datastore For Retrieval-Based Speculative Decoding
authors       Sophia Ho, Jinsol Park, Patrick Wang
date          arXiv:2408.04678, 2024-08-08
claims        § Keeping only the smallest and most common n-grams matches REST's accepted length with 10.6–13.5× less storage, and gives 16.5–17.1% higher accepted length at equal storage (HumanEval, MT-Bench).
value_to_us   A store for drafting should be small and frequency-pruned; size is not quality.
disposition   idea only
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-03
title         SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications
authors       Gabriele Oliaro, Zhihao Jia, Daniel Campos, Aurick Qiao (Snowflake, CMU)
date          arXiv:2411.04975 v3, 2025-10-07
links         https://github.com/snowflakedb/ArcticInference
claims        § Suffix trees over prompts and previous outputs; speculates more tokens when acceptance is likely and fewer when not. Up to 5.3× on SWE-Bench and Text-to-SQL agent work; 2.8× faster than EAGLE-2/3 and 1.9× faster than Token Recycling.
value_to_us   The strongest published case for our workload (long-horizon agents that repeat themselves). Shipping in ArcticInference on vLLM. Its adaptive length is a governor of the kind PR-SPEC-1 specifies.
disposition   baseline and challenger: the store drafter to beat on agent traces
repro         code public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract (full-text passages returned only references)
```

```text
id            LIT-A-SPEC-04
title         SAM Decoding: Speculative Decoding via Suffix Automaton
authors       Yuxuan Hu, Ke Wang, Xiaokang Zhang, et al.
date          arXiv:2411.10666, 2024-11-16
claims        § Exact longest suffix match in O(1) amortized per step over a corpus plus the running text; 18% faster than other retrieval drafters on Spec-Bench; 3.28–11.13% extra on top of EAGLE-2.
value_to_us   The cheapest exact lookup structure for "what followed this suffix before".
disposition   adopt as the lookup structure candidate (deterministic, exact)
repro         code public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-05
title         Turning Trash into Treasure: Accelerating Inference of LLMs with Token Recycling
authors       Xianzhen Luo, Yixuan Wang, Qingfu Zhu, et al.
date          arXiv:2408.08696, 2024-08-16
claims        § Stores the candidate tokens each verify pass already scored in an adjacency matrix (2 MB) and builds a draft tree from it; about 2× across model sizes; beats other training-free methods by 30%.
value_to_us   The verify pass's rejected top-k is free draft material; keep it.
disposition   idea only
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-06
title         Oilbird: Training-Free Speculative Decoding with Keys the Verifier Already Computes
authors       Tao Jin, Phuong Minh Nguyen, Zhenzhu Yan, et al.
date          arXiv:2608.03839, 2026-08-04
claims        One store, two keys: a longest-suffix index over tokens and a cosine index over the hidden states the verifier computed at committed positions; rejected tree nodes' states are kept too. On tool-calling traffic about half of what the best exact-match drafter misses is in the store but unreachable by exact match. § The semantic key lifts accepted length 24–29% in three drafters; 4.4× on API-Bank against 3.9× for the best training-free baseline and 2.0× for EAGLE-3. Retrieval skips traces from the same prompt.
value_to_us   Answers the owner's "embed them" directly: hidden states work as lookup keys for drafts, and losslessness is kept because drafts are still verified. Exact key first, semantic key second.
disposition   challenger arm (after the exact store drafter)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; full-text passages on the store and retrieval design
```

```text
id            LIT-A-SPEC-07
title         AgSpec: Pushing the Limits of Retrieval-Based Speculative Decoding in Coding Agent Pipelines
authors       Sumin Lee, Sukmin Cho, Seungjae Lim, et al.
date          arXiv:2610.01108, 2026-10-01
claims        § Session, workspace and global corpora, indexed in the agent's emission format; per-agent draft-length cap profiled offline and adapted online from verify feedback. Up to 4.37× at batch 1 and 4.76× at batch 16 over plain decoding on two multi-agent coding benchmarks; beats five retrieval drafters and EAGLE-3 in most settings.
value_to_us   Three store tiers (session, workspace, global) map onto ours (session, harness-local copy, GlobalMind). Format matters: store text as the agent will emit it.
disposition   idea only (tiering and format rule)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-08
title         Text Speeding Itself Up: Recency and Restraint in Session-Local Drafting
authors       Antal van den Bosch
date          arXiv:2611.19455, 2026-11-14
claims        § Mistral-7B verifier. Copying from the most recent earlier match beats the earliest match; weighting and backoff add nothing at 30–40× the drafting cost. Drafters that abstain on weak evidence save 3–4 J per 100 tokens; unselective ones are 14% faster but use as much energy per token. A three-token minimum match matches the gated session memory. Outputs token-identical to greedy in 94% of generations, every divergence at a numerical near-tie. Under a repetition penalty, speedups fall from 1.4–1.7× to 1.1–1.2×.
value_to_us   Three rules for our first arm: most-recent match, minimum match length, abstain when weak. The 94% figure is the A-DET point: a lossless drafter is only bit-exact if the verify pass is batch-invariant (G-INF-3).
disposition   baseline (prompt lookup as reference form) and adopt the three rules
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-09
title         Towards Green Text Generation: Memory-Based Speculative Decoding
authors       Antal van den Bosch
date          arXiv:2611.16714, 2026-11-12
claims        § A memory-based classifier drafts from a four-token window in under 0.3 ms on CPU, no accelerator memory. With a KV-cached verifier it still gives 1.25× throughput and the lowest energy in the study (93 J per 100 tokens). Verifying longer drafts raises power draw, so the energy-optimal draft length is below the speed-optimal one.
value_to_us   Drafting belongs on the CPU; and the governor should price joules as well as time (R-2 measures both).
disposition   idea only
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-10
title         Block Verification Accelerates Speculative Decoding
authors       Ziteng Sun, Uri Mendlovic, Yaniv Leviathan, et al.
date          arXiv:2403.10444, 2024-03-15
claims        § Verifying the block jointly is optimal in expected tokens per iteration and never worse than token-by-token verification, keeps the lossless guarantee; 5–8% wall clock.
value_to_us   For sampling (temperature above 0) the accept rule should be block verification. Under greedy (our serving rule today) both rules reduce to "accept while argmax matches".
disposition   adopt when sampling is admitted
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

### A-SPEC.3 One pass for verify and draft: MTP, Medusa, lookahead

```text
id            LIT-A-SPEC-11
title         Break the Sequential Dependency of LLM Inference Using Lookahead Decoding
authors       Yichao Fu, Peter Bailis, Ion Stoica, Hao Zhang
date          arXiv:2402.02057, 2024-02-03
links         https://github.com/hao-ai-lab/LookaheadDecoding
claims        § Exact parallel decoding with no draft model and no datastore: each step spends extra FLOPs (log scale) to cut the number of steps. Up to 1.8× on MT-Bench, 4× with strong scaling on multiple GPUs for code completion.
value_to_us   Proof that one target pass can both generate n-gram candidates and verify earlier ones, exactly. The extra rows are free only where the pass is memory-bound (see 16, 17).
disposition   baseline (store-free control arm)
repro         code public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-12
title         Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads
authors       Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, Tri Dao
date          arXiv:2401.10774 v3
claims        Extra heads on the last hidden state predict tokens t+1..t+K; their top predictions form a candidate tree verified in one pass with a tree mask (only ancestors visible, positions adjusted). Medusa-1 trains the heads on a frozen backbone; Medusa-2 trains jointly. 2.3–2.8× at batch 1 (Vicuna 7B/13B/33B, Zephyr-7B).
value_to_us   The 1 + L block with MTP heads is this design; with a frozen backbone (Medusa-1) the model's own output is unchanged.
disposition   baseline
repro         code public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; full-text passages on heads, tree attention and training
```

```text
id            LIT-A-SPEC-13
title         Better & Faster Large Language Models via Multi-token Prediction
authors       Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve
date          arXiv:2404.19737 (ICML 2024)
claims        § Training with n independent heads on a shared trunk improves sample efficiency (13B: +12% HumanEval, +17% MBPP); 4-token models are up to 3× faster at inference with self-speculative decoding, even at large batch.
value_to_us   MTP as a training objective helps the model, not only speed. Bears on D-2 training scope.
disposition   idea only
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-14
title         Your LLM Knows the Future: Uncovering Its Multi-Token Prediction Potential
authors       Mohammad Samragh, Arnav Kundu, David Harrison, et al. (Apple)
date          arXiv:2507.11851, 2025-07-16
claims        § Masked future-token inputs, gated LoRA that leaves the base model's next-token output unchanged, a small sampler, consistency loss; code and math nearly 5× faster, chat about 2.5×, no quality loss.
value_to_us   A way to add MTP to a model without native MTP layers while keeping its next-token output identical (the gate). Fallback if the checkpoint's own MTP layer is absent.
disposition   idea only
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-15
title         Adaptive Multi-Token Prediction: How far should we go?
authors       Emile Anand, Mohammed Rehan Parwani, Xinyuan Cao, et al.
date          arXiv:2610.28619, 2026-10-20
claims        § MTP must fix the horizon before drafting. Horizon choice as online control from verify feedback, via acceptance survival (probability a draft prefix is fully accepted); picks the horizon with the highest expected tokens per second; sublinear regret with online gradient descent; exact verifier unchanged.
value_to_us   The same quantity as our acceptance estimator and E[N] (J-5, §3.7.8). A published regret bound for the draft-length governor.
disposition   adopt as the reference for the length governor's analysis
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

### A-SPEC.4 Consumer and Apple hardware

```text
id            LIT-A-SPEC-16
title         Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware
authors       Param Chordiya (UC San Diego)
date          arXiv:2607.17283 v1, 2026-07-19
claims        Apple M3-class laptop, 18 GB, Qwen2.5 0.5B to 7B, llama.cpp Metal and PyTorch MPS. Best configuration 1.61× at K=6; three of five configurations slow down. llama.cpp's quantized Metal path at verify widths 2–7 runs a matrix-vector product per position: 51.0 ms for 2 tokens, 74.7 for 3, 164.9 for 5, 218.5 for 7, then a flat 141–142 ms at 9–13 tokens when a matrix-matrix kernel takes over. MPS extends the cache with 5 tokens in 42.3 ms against 35.2 ms for 1 (1.20×). Quantized Metal logits are not batch-invariant, so bit-exact greedy equivalence on that backend is unattainable when baseline and verifier use different batch shapes. Recommends reporting the draft-to-target step ratio and a verify-batch scaling curve.
value_to_us   The precondition for the 1 + L block: the whole layer, not only attention, must read the weights once at widths 2–8. R-021 measured attention only.
disposition   adopt the two reporting rules
repro         code described; not reproduced by us
read_by       Claude cloud session, 2026-12-15; full-text passages §1, §5, §6.1, §6.4, §6.5, §7
```

```text
id            LIT-A-SPEC-17
title         Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon
authors       Kyrylo Yemets, Andrii Yaroshevych, Victor Muryn, et al. (MacPaw)
date          arXiv:2610.31479, 2026-10-22
claims        MLX, single request, Qwen3-4B 4-bit and BF16, 100 prompts averaging 1,776 tokens with about 60-token replies. With the 4-bit target every method (draft model, n-gram, cascade n-gram, EAGLE-3, DFlash, DDTree) lowered decode throughput: by 25.2–69.8% on M2 Pro, 8.9–61.7% on M3 Ultra; n-gram was closest to end-to-end break-even (−5.5%, −3.3%). Positive cases: n-gram +13% decode on M3 Max (4-bit), DDTree +40% decode on M3 Pro (BF16). Prefill caps the end-to-end gain (S ≤ 1/f_pre). Marlin-style weight reuse pays only at M > 1, "useful for batching and draft verification". Authors do not isolate a kernel cause.
value_to_us   The honest prior for the M1: on MLX's present paths, speculation loses more often than it wins, and n-gram (near-free drafting) is the least bad. Our win has to come from a verify block whose cost is flat in width, measured end to end.
disposition   baseline (the prior to beat)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; full-text passages §1, §2.2, §2.3, §3
```

### A-SPEC.5 Lookup tables inside the model, held off the accelerator

```text
id            LIT-A-SPEC-18
title         Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram)
authors       Xin Cheng, Rui Tian, Wangding Zeng, et al. (DeepSeek)
date          arXiv:2601.07372 v2, 2026-07-12
claims        Suffix n-grams of canonicalized token ids (vocabulary collapsed 23% by normalization) are hashed by K multiplicative-XOR heads into prime-size tables; the retrieved vector is gated by the hidden state (sigmoid of normalized dot product) and added to the residual at chosen layers. Addresses depend only on token ids, so rows are prefetched from host memory while earlier layers run. A 100B-parameter table in host DRAM costs 1.9% (4B dense) and 2.8% (8B dense) throughput on H800. § Engram-27B beats an iso-parameter, iso-FLOPs MoE: MMLU +3.4, BBH +5.0, HumanEval +3.0, Multi-Query NIAH 84.2 to 97.0; U-shaped law for splitting sparse capacity between MoE and memory.
value_to_us   The owner's "n-gram lookup instead of brute-force multiplying, off the GPU" exists at production scale, but as a trained module inside the model, not as a store outside a frozen one. Directly relevant to D-2 (knowledge in memory, attention for what memory cannot supply). On the M1, host memory is the same memory, so the prefetch problem disappears and only the lookup cost remains.
disposition   idea only for the served model (needs training); reference design for D-2
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; full-text passages §2.1–2.5, §6.4, §6.5
```

```text
id            LIT-A-SPEC-19
title         Scaling Embedding Layers in Language Models (SCONE)
authors       Da Yu, Edith Cohen, Badih Ghazi, et al. (Google)
date          arXiv:2502.01637, 2025-02-03
claims        § Embeddings for frequent n-grams, learned by a separate model, precomputed and stored off-accelerator; a model with 1B accelerator-resident parameters beats a 1.9B baseline at about half the FLOPs and accelerator memory.
disposition   idea only (D-2)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-20
title         The COUNT: Counting N-grams Unlocks Scaling on Host Memory and Training-Free Adaptation
authors       Ian Magnusson, Noah A. Smith, Pang Wei Koh, et al.
date          arXiv:2610.20456, 2026-10-14
claims        § No learned n-gram parameters: n-gram counts on host weight the model's own unembeddings of the tokens that most often follow. As an extra input embedding in pretraining 1B models it matches 57% more compute; a domain count table can be swapped in at inference with no training.
value_to_us   A count table is a store the mind can mint into and swap, which is the shape of "knowledge lives outside the weights". Still a training-time input.
disposition   idea only (D-2)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-21
title         NGM: A Plug-and-Play Training-Free Memory Module for LLMs
authors       Yuwen Qu, Wenhui Dong, Camil Hamami, et al.
date          arXiv:2605.16893, 2026-10-26
claims        § Training-free: n-gram vectors built from the model's own token embeddings, injected through a cosine gate; improves the ten-task average on Qwen3 0.6B to 8B and Llama-3.2 1B/3B (HumanEval +4.26, GPQA-Diamond +6.56 points).
value_to_us   The one lookup-in-model method that applies to a frozen small Qwen. It changes the model's outputs, so under Q12 it is a lossy arm judged on task quality.
disposition   challenger, lossy class
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-22
title         Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines (SlackTier)
authors       Wen Huang, Jack Liu
date          arXiv:2611.13413, 2026-11-10
claims        § DeepSeek-V4.1's 203 GB of Engram tables: lookups issued at step start, short-deadline layer read first, small GPU row cache; bit-exact with the original gather; with both tables on four NVMe disks time per output token rises at most 1.4% and host memory falls from 212 to 34 GiB. Agent and chat traffic reuse rows within sessions; static hot sets transfer poorly.
disposition   idea only
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-23
title         Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings (N-gram PLE)
authors       David Tarjan
date          arXiv:2612.13575, 2026-12-08
claims        § Per-layer n-gram tables read through channel-wise, hidden-state-dependent gates: +5.4 points on an 11-task average over a dense 1B base against +0.7 for an equal-size Engram; tables can live on SSD, lookups overlap the first layers.
disposition   idea only (D-2)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

### A-SPEC.6 Nearest-neighbour language models (lookup that changes the answer)

```text
id            LIT-A-SPEC-24
title         Generalization through Memorization: Nearest Neighbor Language Models (kNN-LM)
authors       Urvashi Khandelwal, Omer Levy, Dan Jurafsky, et al.
date          arXiv:1911.00172, 2019-11-01
claims        § Interpolating an LM with a kNN distribution over stored hidden-state keys gives Wikitext-103 perplexity 15.79 (−2.9) with no training; datastore swap adapts domain.
disposition   reference
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-25
title         Efficient Nearest Neighbor Language Models
authors       Junxian He, Graham Neubig, Taylor Berg-Kirkpatrick
date          arXiv:2109.04212, 2021-09-09
claims        § Up to 6× faster kNN-LM inference at comparable perplexity; retrieval cost is the obstacle to deployment.
disposition   reference
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-26
title         KNN-LM Does Not Improve Open-ended Text Generation
authors       Shufan Wang, Yixiao Song, Andrew Drozdov, et al.
date          arXiv:2305.14625, 2023-05-24
claims        § Lower perplexity does not carry to generation quality (MAUVE, human ratings); interpolation worsens most tokens; retrieval entropy rises faster than the LM's as generated text becomes the query (exposure bias).
value_to_us   Lookups keyed on the model's own generated text degrade over long generations. Verification avoids this; interpolation does not.
disposition   reference (why the lossless route is drafts plus verify)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-27
title         Great Memory, Shallow Reasoning: Limits of kNN-LMs
authors       Shangyi Geng, Wenting Zhao, Alexander M. Rush
date          arXiv:2408.11815, 2024-08-21
claims        § kNN-LMs help memory-heavy tasks and fail multi-hop reasoning even with perfect (oracle) retrieval.
value_to_us   Recall can supply facts and repeated spans; it cannot supply the reasoning step. That is the boundary R-1 (recall share) will find.
disposition   reference
repro         code and datastores public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-28
title         Nearest Neighbor Speculative Decoding for LLM Generation and Attribution (NEST)
authors       Minghan Li, Xilun Chen, Ari Holtzman, et al. (Meta)
date          arXiv:2405.19325, 2024-05-29
claims        § Token-level retrieval each step, a semi-parametric mixture, and an approximate speculative rule that accepts a prefix of a retrieved span; better quality and attribution than kNN-LM; 1.8× on Llama-2-Chat 70B.
value_to_us   Attribution: an accepted span carries its source, which is what atom provenance needs. Its accept rule is approximate (lossy class).
disposition   idea only (attribution), lossy class for the rule
repro         code announced; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

### A-SPEC.7 Risks: lossy acceptance and side channels

```text
id            LIT-A-SPEC-29
title         Revisiting Lossy Verification in Speculative Decoding: Mechanisms, Trade-offs, and Failure Modes
authors       Tianyu Wang, Yuxuan Zhou, Heng Li, et al.
date          arXiv:2607.26627, 2026-07-29
claims        § Lossy verification schemes reduce to truncation-based and collaborative families; truncation-based ones can degrade well below true truncation sampling through distributional distortion.
disposition   reference (keeps relaxed acceptance out of the lossless class)
repro         code public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-30
title         When, What, and How: Rethinking Retrieval-Enhanced Speculative Decoding (ReSpec)
authors       Min Fang, Zhihui Fu, Qibin Zhao, et al.
date          arXiv:2511.01282, 2025-11-03
claims        § Entropy-gated retrieval trigger, feedback-driven candidate selection, and relaxed verification for retrieved drafts; beats EAGLE-2 by 33% and SAM-Decoding by 25% on Spec-Bench.
value_to_us   The entropy trigger is usable losslessly; the relaxed verification is not.
disposition   adopt the trigger only
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-31
title         When Speculation Spills Secrets: Side Channels via Speculative Decoding in LLMs
authors       Jiankun Wei, Abdulrahman Abdulrazzag, Tianchen Zhang, Adel Muursepp
date          arXiv:2411.01076, 2024-11-01
claims        § Per-iteration token counts or packet sizes reveal acceptance patterns: query fingerprinting (50 prompts, T=0.3) at 100% for REST, 91.6% lookahead, 95.2% BiLD, 77.6% EAGLE; datastore contents leaked at over 25 tokens/s. Mitigations: packet padding, iteration-wise aggregation.
value_to_us   A shared, aggregated store (the planned hosted MCP) used for drafting leaks its contents and its users' queries through timing unless streaming is padded or aggregated. A design constraint before any shared store drafts for more than one user.
disposition   adopt as a constraint
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```


### A-SPEC.8 Addendum (same day): exact and approximate heads, more drafters (also A-DET, A-KERN)

Six sources found by a second search the same day and checked here at abstract level (§ throughout). They bear on packet K-9 more than on drafting. Hybrid prefix caching (radix caches with recurrent state) is already covered in A-PREFIX.4 and is not repeated here.

```text
id            LIT-A-SPEC-32
title         READER: Retrieval-Assisted Drafter for Efficient LLM Inference
authors       Maxim Divilkovskiy, Vitaly Malygin, Sergey Zlobin, et al.
date          arXiv:2508.09072, 2025-08-12
claims        § Provably lossless; draft trees built from the redundancy of language with no trained drafter; a KV serving strategy with amortized sublinear overhead in batch; up to 6.13x single prompt and 5.92x batched, exact output equivalence.
disposition   challenger drafter (same class as 03)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-33
title         Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens
authors       Jiacheng Liu, Sewon Min, Luke Zettlemoyer, Yejin Choi, Hannaneh Hajishirzi
date          arXiv:2401.17377, 2024-01-30
claims        § Suffix arrays over 5 trillion tokens answer n-gram queries of unbounded n in milliseconds; the infinity-gram predicts the next token correctly 47% of the time and lowers neural LM perplexity when combined.
value_to_us   Scale bound for an exact text store: suffix arrays, not count tables. Milliseconds per query is too slow for every token on the M1, but acceptable once per draft block.
disposition   idea only
repro         code and indexes public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-34
title         BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts
authors       Yu Mao
date          arXiv:2612.14014, 2026-12-08
claims        § BF16 weights split bit for bit into three signed 8-bit limbs plus a sparse residual; linear layers and nonlinearities in overflow-checked fixed-point and integer arithmetic; integer Gumbel-max sampling. Zero logit and token divergence across H100 Triton, H100 cuBLAS and x86-64 CPU on seven checkpoints (Llama 3.x, Qwen2.5, Qwen3 1.7B to 8B); mean logit error 137x to 5,015x closer to FP32 than standard BF16, 100% top-1 agreement. Receipts: Merkle root of per-token int64 logit digests, hash-chained ledger. Eager decode 2.57 to 7.14 tokens/s on H100 (standalone PyTorch serve, receipts on). Same exact arithmetic in their offline vLLM plugin (no receipts, no top-k/top-p): 14,183 tok/s on Llama-3.2-1B and 3,773 tok/s on 8B at batch 128 on H800, 0.41 and 0.35 of batch-invariant vLLM. Cost model: 3 int8 limbs per weight and per 22-bit activation, 9 int8 products per element; GEMM is 0.73 to 0.84 of kernel time; a counting lemma proves at least 3 products per element for any fixed int8 encoding of 22-bit activations, so limb reduction cannot reach parity. Constants about 3 bytes per weight (about 4.8 GB for 1B). Nonlinearities in int64 (integer sqrt, long division, int64 atomics in attention). No eager-path time breakdown is reported.
value_to_us   Prior art for K-9 and for our receipts: integer arithmetic through the whole model is shown, with receipts much like ours. Its slow figure is mostly the eager path (the plugin is about 2,000x faster at batch 128); the cost that remains comes from keeping BF16 weights exact (3 limbs each). Our weights are already 8- or 4-bit integers with a group scale, which is simpler than three limbs.
disposition   baseline for K-9's exact arm (accuracy and receipts); its speed is the bar not to repeat
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract, then §2.1, §2.2, §4.2 and §5 in full text (owner question why it is slow)
```

```text
id            LIT-A-SPEC-35
title         Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations
authors       Yunqi Zhang, Vassil Dimitrov, Shaileshh Bojja Venkatakrishnan, Shayan Hamidi Dehshali
date          arXiv:2612.12468, 2026-12-08
claims        § Specify the result, not the kernel: every stored value is the exact result rounded once, so any two compliant implementations agree bit for bit. Fast FP32 tensor-core results are proven correctly rounded by a rigorous error bound and only the uncertain ones recomputed (2 to 8% of linear outputs); an integer base-2 running maximum makes FlashAttention's BF16 probabilities independent of tiling. Llama-3.1-8B gives the same bits on H100 and MI300X across batch sizes, parallelism and decoding modes. Small-batch cost 1.6x to 2.2x the uncertified kernel; 6x to 144x faster than exact accumulation.
value_to_us   The cheaper route to what K-9 wants: correct rounding with a proof, and exact recomputation only where the proof fails. This is the same shape as K-9's coarse pass with exact rescoring, applied to every linear layer. It would also remove the implementation-dependent bf16 rounding that produced R-022's offset.
disposition   challenger arm for K-9 (certified rounding beside exact integer)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-36
title         Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures
authors       Liam Cooper, Shinnung Jeong, Hyeran Jeon, Jeffrey Young, Hyesoon Kim
date          arXiv:2609.25624, 2026-09-22
claims        § Fixed-configuration GEMMs load 16-bit weights, upcast to FP32 in registers and accumulate in an order that is a function of the problem shape alone; linear-layer outputs bitwise identical across NVIDIA Ampere, Ada and Hopper; 1.17x to 3.1x faster end to end than the prior deterministic solution, half the weight traffic.
value_to_us   The published form of K-9's "fixed-order float32 tree" arm.
disposition   baseline for K-9's fixed-order arm
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-37
title         Accelerating LLM Inference via Vector Index Based Output Embeddings
authors       Martin Loretz, Sepp Hochreiter
date          arXiv:2608.27460, 2026-07-01
claims        § The output projection plus top-k becomes a maximum inner product search over token embeddings with an HNSW index; only a candidate set is scored. CPU, batch 1, Gemma 3, Llama 3.2, Qwen 3: up to 82% higher end-to-end decode throughput for Gemma 3 270M, generation quality preserved under AlpacaEval.
value_to_us   The "skip the big head multiply by search" idea, published and approximate (it can miss the true top token). K-9's pruning differs: a proven bound plus exact rescoring, so the greedy token is always the full multiply's. Their gain is largest for small models with large vocabularies, which is our 0.8B with 248,320 tokens.
disposition   lossy reference; K-9 keeps the exact form
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```


### A-SPEC.9 Addendum (same day): lossless byte reduction for weights and KV (also A-KERN, A-PREFIX)

Found while answering the owner's question of what a lossless, fewer-bytes accelerator needs. Abstract level (§ throughout).

```text
id            LIT-A-SPEC-38
title         70% Size, 100% Accuracy: Lossless LLM Compression via Dynamic-Length Float (DFloat11)
authors       Tianyi Zhang, Mohsen Hariri, Shaochen Zhong, et al.
date          arXiv:2504.11651, 2025-04-15
claims        § BF16 weights entropy-coded (low-entropy exponents) to about 70% of size, bit-for-bit identical outputs; GPU decoding through hierarchical lookup tables in SRAM, decompressed per transformer block.
disposition   baseline (lossless weight coding)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-39
title         Approaching Shannon Bound with Lossless LLM Weight Compression
authors       Hongshi Tan, Yao Chen, Gustavo Alonso, Weng-Fai Wong, Bingsheng He
date          arXiv:2606.15789, 2026-06-14
claims        § Across 1.5B to 405B models and formats from bf16 to int4 and AWQ/SQ8, effective weight entropy is 2x to 10x below the stored width. Tile-level ANS decoding aligned to GEMM tiles comes within 0.01 to 0.1 bits of the Shannon limit; up to 11x the throughput of NeuZip and DFloat11.
value_to_us   The floor for "fewer bytes, lossless" is the entropy of the weights. Checked on our MLX group-affine checkpoints (M1, 2026-12-15, order-0, codes only; ONE_MIND K-10): 4.1% (8-bit) and 7.6% (4-bit) above the floor, so the paper's ratio does not carry over to them at order 0.
disposition   adopt as the bound to measure our checkpoints against
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-40
title         MINE: Entropy-coded Memory-efficient Inference for Large Language Models
authors       Emil Schätzle, Markus Püschel
date          arXiv:2611.09424, 2026-11-09
claims        § Single-stream decode is memory-bound, so entropy-coded weights decoded on the GPU pay: on a 2.1-bit Llama 3.1 8B checkpoint, 2.52x (RTX 4060 Ti) and 1.48x (RTX 5090) over the fastest baseline at 2.24 and 3.43 effective bits per weight. Non-uniform weight distributions persist after quantization. Per-tensor tuning of ratio against decode cost.
value_to_us   The closest published regime to ours (batch 1, consumer GPU, quantized weights). The larger gain on the slower-memory card is the M1's direction.
disposition   baseline for a coded-weight kernel
repro         open source; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-41
title         ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression
authors       Ruibo Fan, Xiangrui Yu, Xinglin Pan, et al.
date          arXiv:2603.17435, 2026-03-18
claims        § Fixed-length triple-bitmap encoding for constant-time parallel decode, fused into the GEMM so weights are decompressed straight into tensor-core registers ("load compressed, compute decompressed"); up to 30% smaller, 2.21x kernel speedup over cuBLAS, 1.22x end to end over vLLM.
disposition   idea only (the fusion pattern)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-42
title         To Compress or Not? Lossless GenAI Weight Compression with Exponent Concentration (ECF8)
authors       Zeyu Yang, Tianyi Zhang, Jianwen Xie, et al.
date          arXiv:2510.02676, 2025-10-03
claims        § Exponents of trained weights have low entropy, argued from alpha-stable distributions induced by SGD, with tight bounds; a compression limit near FP4.67; lossless FP8 format with up to 26.9% memory saving and 177.1% throughput gain, no output deviation.
disposition   reference (why weights are compressible)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-43
title         GAAC: Lossless KV Compression for Bandwidth-Efficient LLM Inference on Personal Devices
authors       Yipin Guo, Arun M George, Siddharth Joshi
date          arXiv:2610.38210, 2026-10-28
claims        § BF16 KV exponents coded per channel (base plus offset), bit-for-bit; 1.405x KV compression; fused attention reconstructs tiles on the fly; 1.19x to 1.27x decode attention at 64K on DGX Spark, and 1.02x to 1.25x attention on Apple M4.
value_to_us   The one lossless byte reduction in this pass measured on Apple silicon.
disposition   challenger for the paged K/V read
repro         code public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-44
title         LEXI: Lossless Exponent Coding for Efficient Inter-Chiplet Communication in Hybrid LLMs
authors       Miao Sun, Alish Kanani, Kaushik Shroff, Umit Ogras
date          arXiv:2603.15589, 2026-03-16
claims        § BF16 exponent streams carry under 3 bits of entropy; Huffman codecs at network-on-chip router ports cost 0.09% area and energy (GF 22 nm) and cut end-to-end latency 30% to 35% on Jamba, Zamba and Qwen.
value_to_us   Evidence that lossless coding belongs in hardware at the data-movement boundary, at negligible silicon cost.
disposition   reference (accelerator design)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

### A-SPEC.10 Addendum (same day): the other units of an Apple chip (CPU matrix units, Neural Engine, native Metal) (also A-KERN)

Found on the owner's question whether Metal, the Neural Engine and the CPU can share the load off the GPU path. § marks abstract-level claims.

```text
id            LIT-A-SPEC-45
title         FusionML: Prefill, Not Decode - Mechanism and Boundaries of CPU+GPU Co-Execution on Unified-Memory Apple Silicon
authors       Om Mohite
date          arXiv:2607.22785, 2026-07-24
claims        Row-splitting each linear layer between CPU (AMX through Accelerate) and GPU speeds decoder-block prefill 1.15x to 1.38x on five chips (M1 to M4 Pro) and time to first token 1.18x to 1.25x on Qwen2.5-7B through mlx-lm, token-identical. Decode cannot benefit: the units share bandwidth (on the M1 the GPU slows from 13.2 to 15.5 us per row while the CPU runs). MLX's lazy graph serializes the two streams (0.66x) unless inputs are materialized first (1.34x). Neural Engine through CoreML costs about 20 to 24 ms per dispatch, useless at layer granularity. Suggests a CPU-hosted draft as the use of idle units during decode.
value_to_us   Measured on the M1 and agrees with our byte accounting: on one memory bus, more units do not add decode bandwidth. Our engine is native, so the eager boundary is ours to place.
disposition   challenger for prefill placement; evidence against decode offload
repro         code and raw results public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract and §1, §3, §4, §6 to §8 in full text
```

```text
id            LIT-A-SPEC-46
title         Apple Neural Engine: Architecture, Programming, and Performance
authors       Spencer H. Bryngelson
date          arXiv:2606.22283, 2026-06-21
claims        Reverse-engineered, measured on M1 and M5. M1: 4 architectural cores (16 advertised), about 12 fp16 TFLOP/s, fp16 datapath, no bf16 on the direct path, 2 MB working-set limit, dispatch floor about 0.23 ms per call, effective weight stream about 10 GB/s (M5 about 57). Decode is bandwidth- and dispatch-bound (40 to 50 dispatches per token) and belongs on the GPU; at batch 16 the GPU decodes about 2.7x faster. fp16 down-projection takes about 3% error, enough to flip the greedy argmax. Matmuls are flat in batch width, so batched prefill is 2.3 to 5.9x faster and bit-equal to serial. The direct route is undocumented and breaks across OS updates.
value_to_us   Rules the Neural Engine out of our decode path on the M1 (dispatch floor alone is about 10 ms per token, and fp16 breaks exactness). Its only fit is prefill or an encoder, through Core ML.
disposition   reference (placement); excluded from decode
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract and §1, §9 to §14 in full text
```

```text
id            LIT-A-SPEC-47
title         A predictive, per-engine energy roofline of the Apple Neural Engine
authors       Spencer H. Bryngelson
date          arXiv:2611.19101, 2026-11-14
claims        § The Neural Engine has two effective bandwidths (slow activation path, fast weight stream); int8 weights save energy at unchanged throughput (dequantizer-rate bound); an int4 lookup-table stream raises throughput at a 2.55-point accuracy cost. Place operators by arithmetic intensity.
value_to_us   Energy, not speed, is the Neural Engine's case.
disposition   reference
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-48
title         Orion: Characterizing and Programming Apple's Neural Engine for LLM Training and Inference
authors       Ramchand Kumaresan
date          arXiv:2603.06728, 2026-03-06
claims        § Direct Neural Engine programming through private ANEClient/ANECompiler APIs; 20 program constraints catalogued; weights baked at compile time (recompile 4.2 s, patched reload 494 ms); 170+ tok/s for GPT-2 124M on an M4 Max.
value_to_us   Shows the Neural Engine is reachable for a small model, through private APIs only.
disposition   reference
repro         open source; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-49
title         BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal
authors       Prabod Rathnayaka, Fabian Waschkowski, Lukas Wesemann
date          arXiv:2607.00501, 2026-07-01
claims        § Framework-free native Metal runtime with chip-specific kernel fusion and custom dispatch; decode up to 1.56x over llama.cpp and 1.35x over MLX on M3 and M4 Pro, Q4 and Q8, sub-1B to 30B.
value_to_us   The published bar for what native Metal recovers over MLX at decode (about a third). Our engine is native Metal by design; this is the number its step program has to meet.
disposition   baseline (native Metal decode)
repro         public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-50
title         BaseRT: Advancing Best-in-Class LLM Inference with Apple M5 Neural Accelerators
authors       Fabian Waschkowski, Prabod Rathnayaka, Lukas Wesemann
date          arXiv:2607.19438, 2026-07-21
claims        § M5 GPU cores carry matrix units reached through the Metal 4 tensor API; hand-written Metal 4 kernels give prefill up to 6.4x over llama.cpp and 3.9x over MLX on an M5 Pro, while decode stays on memory-bound kernels (up to 1.33x over MLX).
value_to_us   The matrix units help prefill and batched verify, not batch-1 decode, and the M1 does not have them.
disposition   reference (M5 and later only)
repro         public; not reproduced by us
read_by       Claude cloud session, 2026-12-15; abstract only
```

```text
id            LIT-A-SPEC-51
title         DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation
authors       Xin Cheng, Xingkai Yu, Chenze Shao, et al. (DeepSeek-AI, Peking University)
date          arXiv:2607.05147v1, 2026-07-06; code and checkpoints github.com/deepseek-ai/DeepSpec (MIT)
claims        § Two parts. (1) Draft better: a parallel draft backbone (one pass for the block, as DFlash) plus a light sequential head (Markov: previous draft token's embedding; or a small gated RNN) so later block positions depend on earlier ones; accepted length +26.7 to 30.9% over EAGLE-3 and +16.3 to 18.4% over DFlash on Qwen3-4B/8B/14B; the head adds 0.2 to 1.3% to round latency at batch 128. (2) Verify smarter: a confidence head c_k = sigmoid(w.[h_k; emb(x_{k-1})]) trained toward 1 - TV(p_draft, p_target), calibrated left to right by Sequential Temperature Scaling; survival a_{r,j} = prod_{i<=j} c_{r,i}; a scheduler sorts all (request, position) by a_{r,j} across the batch and admits them greedily while expected throughput tau(B) * SPS(B) rises, SPS read from a profiled per-engine cost table, stopping at the first drop (needed for losslessness under sampling: Appendix A shows a retrospective search biases the output). Production on DeepSeek-V4 against MTP-1: 60 to 85% faster per user (Flash), 57 to 78% (Pro) at matched throughput; under strict SLAs MTP-1 collapses and DSpark keeps capacity. The deployment numbers mix both parts.
value_to_us   Part (1) is a second set of weights and is outside the owner's rule (2026-12-17 08:43Z: no drafter weights); part (2) needs no drafter of its own and maps onto the verify-width governor of the unified loop (ONE_MIND §8.4.14, packets SPEC-S1..S6). Its two inputs are what we lack: the M1's verify-time curve by rows (unmeasured; R-036 is untimed) and a per-position survival estimate (ours would be counts from logged verify outcomes, not a trained head).
disposition   adopt the scheduler idea, reject the drafter (rule); see ONE_MIND §8.4.14 "DSpark"
repro         open source; not reproduced by us
read_by       Claude cloud session, 2026-12-17; full text (sections 2-3, 4.3, 5, App. A) via the research index
```

### A-SPEC.11 Addendum (2026-12-17): the 2026 drafter line, tool speculation, SSD, verify-budget schedulers

On the owner's request for a side-by-side of named methods (ONE_MIND §8.4.14 "Unified weightless drafter"). Of the names given, DSpark2 was not found as a method on arXiv, the DeepSpec README or the web; what carries the name in search are third-party DSpark checkpoints for newer targets (retrained weights). § marks abstract-level claims. Research run by a subagent; arXiv records of 53, 54, 55, 56, 58, 59, 60 opened by the certifier.

```text
id            LIT-A-SPEC-52
title         Copy drafting for code edits: OpenAI Predicted Outputs; EfficientEdit (arXiv 2506.02780); DraftBridge (arXiv 2612.23924)
authors       various (a family, not one paper)
date          2024 to 2026-12
claims        § The draft is the file or reference text being edited, verified token by token, so the output is the model's. EfficientEdit (edit-oriented drafting with dynamic verification) up to 10.38x over autoregressive on CanItEdit; DraftBridge merges copy continuations and a neural drafter in one tree under one verify budget, 1.05 to 3.83x over its host drafter.
value_to_us   Lane C of the weightless drafter (ONE_MIND §8.4.14, SPEC-D6): the harness hands over the span; no weights.
disposition   adopt the copy lane; the neural parts are weights (rule)
repro         public descriptions; not reproduced by us
read_by       Claude cloud session, 2026-12-17; abstracts and vendor page only, via a research subagent; ids checked by the certifier
```

```text
id            LIT-A-SPEC-53
title         DLite: History-free Speculative Decoding for Agentic AI
authors       Jiaming Xu, Hanzhen Wang, et al., Guohao Dai
date          arXiv:2610.23787, 2026-10-16
claims        § On agentic workloads existing drafters lose up to 80% of accepted length and their own KV history costs memory; DLite reuses the target's hidden states, predicts locally with no history, plus a low-rank sequential head. Accepted length 2 to 6; up to 70% over DSpark; SWE-bench 2.68x and 2.74x over autoregressive on Qwen3-4B/8B (DSpark 1.64x, 1.60x).
value_to_us   Evidence that trained drafters are weakest exactly on the agent traffic the weightless lanes target. The drafter itself is weights.
disposition   reference (finding adopted, drafter rejected by rule)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-17; abstract (certifier) and passages via a research subagent
```

```text
id            LIT-A-SPEC-54
title         DLoop: Looped Speculative Decoding
authors       Geonmo Gu, Byeongho Heo, et al. (NAVER AI)
date          arXiv:2610.07659, 2026-10-06; not D-Loop arXiv:2610.06011
claims        Several drafting stages before one verify while the drafter stays confident; loop-aware training. 5 to 41% wall-clock over the same drafter (EAGLE-3, DFlash, Domino, DSpark, MTP), lossless. Its premise, measured on one H100 at batch 1: a verify of Qwen3-4B costs 21.9 to 25.0 ms whatever the token count.
value_to_us   The flat verify curve is the datacenter premise our M1 has not shown (SPEC-S1). For weightless lanes the draft is already free, so the loop reduces to the length choice of PR-SPEC-1.
disposition   reference
repro         code announced; not reproduced by us
read_by       Claude cloud session, 2026-12-17; abstract (certifier) and passages via a research subagent
```

```text
id            LIT-A-SPEC-55
title         Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding (DSpine)
authors       Haohui Zhang, Keyu Chen, et al.
date          arXiv:2609.36173, 2026-09-28
claims        § A parallel drafter that writes each predecessor's predicted feature into its successor at every layer. Qwen3-8B, T=0, seven-benchmark mean accepted length 3.77 (DFlash) to 4.82; SGLang throughput +23.3% over DFlash.
value_to_us   Drafter quality work; weights.
disposition   reference (rejected by rule)
repro         project page public; not reproduced by us
read_by       Claude cloud session, 2026-12-17; abstract (certifier)
```

```text
id            LIT-A-SPEC-56
title         DMTP: A Better First Token for Block Drafting via MTP
authors       Yuhao Shen, Jianuo Huang, et al.
date          arXiv:2611.37561, 2026-11-27
claims        § The target's native MTP module proposes the first token of a block and a DFlash drafter fills the rest conditioned on it. On Qwen3.6-27B, 35B-A3B and Qwen3.8-Next-120B: accepted length up to +35.64% over DFlash2 on long context, serving throughput +17.10 to +23.75% over DFlash.
value_to_us   None for this engine: the DFlash part is weights, and the owner ruled the checkpoint's MTP head out on the M1 (2026-12-17 19:48Z: its output-head read, latency and K/V are the costs the weightless lanes avoid; ONE_MIND §8.4.14 "MTP head").
disposition   reference
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-17; abstract (certifier)
```

```text
id            LIT-A-SPEC-57
title         Hybrid Spark (arXiv 2611.05611)
authors       not recorded
date          arXiv:2611.05611, 2026-11
claims        § An n-gram drafter beside a model drafter, each verified slot priced by the goodput it earns elsewhere in the batch, so both share one verify budget. 1.10 to 1.62x output throughput over model-only on code editing at batch 4, 1.04 to 1.27x at batch 128, parity on chat.
value_to_us   One budget for several lanes needs each draft token to carry a survival estimate in one unit; SPEC-D3's scored trie is that.
disposition   reference
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-17; search passage via a research subagent; not opened by the certifier
```

```text
id            LIT-A-SPEC-58
title         DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees
authors       Zhicheng Zheng, Cheng Zhang, Chenkai Tang, Tianxiang Zhao
date          arXiv:2611.12356, 2026-11-09
claims        Training-free: re-scores draft-tree branches with pointwise mutual information from n-grams counted over the target's own outputs (12M n-grams, sorted integer keys on the GPU, 163 MB, built in 27 s), then builds the exact best B-node tree (the top B prefixes by path score always form a tree). For Qwen3.5's gated-delta layers, native per-node state snapshots wrote 0.77 to 12.3 GiB a round; their verifier commits the accepted path in closed form, GDN layers up to 6.0x faster, every tree method 10 to 17% faster end to end. The closed-form commit matches replayed states only to relative error 0.010 (recurrent) and 0.0036 (convolution). Up to 4.75x over autoregressive on Qwen3.5-4B/9B, RTX 5090, batch 1.
value_to_us   Two parts usable: the PMI term from counts of the target's own outputs (no weights) and the exact top-B tree selection (SPEC-D3). The closed-form commit is not bit-identical, so SPEC-D4 uses buffered factors applied by the serial kernel instead.
disposition   adopt selection and PMI scoring; reject the closed-form commit (exactness)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-17; abstract and appendices D, E (implementation, kernels) via the research index
```

```text
id            LIT-A-SPEC-59
title         Speculate Wide, Answer Narrow: Lossless Speculative Tool Execution for Reasoning Agents (SWAN)
authors       Zihe Song, Wenting Zhao, et al., Philip S. Yu
date          arXiv:2612.00940, 2026-12-01
claims        § Speculates tool calls, not tokens: early probes of the agent model, a widened read-only call within a cost budget, results pooled across turns, the real call served only when a pooled result provably contains it. Qwen3-8B hides 85.7%, 29.5%, 67.2% of serial tool time on SWE-bench Verified, BIRD-Bigscale, GAIA-Text-103 (SPORK 55.2%, 10.8%, 37.5%); 70% of the attainable end-to-end latency cut on SWE-bench Verified.
value_to_us   A harness-level analogue of the drafter (containment instead of token equality); belongs with om-harness, not the engine. End-to-end value bounded by the tool share of an episode.
disposition   idea only (harness)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-17; abstract (certifier)
```

```text
id            LIT-A-SPEC-60
title         Speculative Speculative Decoding (SSD; the optimized algorithm Saguaro)
authors       Tanishq Kumar, Tri Dao, Avner May
date          arXiv:2603.03251v3, 2026-05-04; code github.com/tanishqkumar/ssd
claims        While the target verifies, the drafter on separate hardware pre-drafts the next round for the likely outcomes (accepted count, bonus token). Saguaro sampling multiplies the draft's top-F probabilities by C in [0,1] so the residual max(p_target - p_draft, 0), from which the bonus token is drawn, concentrates on the cached tokens; hit rate is non-increasing in C (proved), acceptance falls as C falls. The paper: "Like ordinary speculative decoding, SSD is lossless." Saguaro fallback switches to a fast backup drafter above a critical batch size. About 30% over strong SD baselines, up to 5x over autoregressive, batch 1, greedy, 4xH100 target and 1xH100 draft.
value_to_us   With point-mass (weightless) drafts and a position-keyed target sample there is no draft probability to shape; what transfers is pre-building the next plan for each outcome while the verify runs (SPEC-D5), which hides plan-building time rather than draft time.
disposition   adopt the overlap; residual shaping not applicable
repro         code public; not reproduced by us
read_by       Claude cloud session, 2026-12-17; sections 1, 4.2, 4.3 and appendix A.3 via the research index
```

```text
id            LIT-A-SPEC-61
title         Verify-budget schedulers, late 2026: ForeSpark (arXiv 2611.13442), DScale (arXiv 2609.37532), TableTune (arXiv 2610.38968), Nightjar (arXiv 2512.22420), TurboSpec (arXiv 2406.14066)
authors       various
date          2024 to 2026-11
claims        § ForeSpark chooses draft and verify length together (up to 40% of step time at high load was drafting never verified), up to 1.77x over DSpark. DScale: a 112K-parameter predictor, no calibration or speed-curve profiling, verify packed into fixed-address workspaces so captured graphs are reused, +22.2% and +37.7% over DSpark on A100-40GB at concurrency 8 to 32. TableTune measures step time per batch size and draft length on the serving path in minutes and rebuilds the table online. Nightjar switches speculation off when it stops paying. TurboSpec is the earlier goodput feedback loop.
value_to_us   All are load-aware; at batch 1 they reduce to the length choice. TableTune's measured table is SPEC-S1's shape; Nightjar's off switch is the default plan always staying in the option set.
disposition   reference for SPEC-S1 and SPEC-S3
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-17; search passages via a research subagent; not opened by the certifier
```

### A-SPEC.12 Addendum (2026-12-23): learning the speculation setting online (for ONE_MIND §3.6.3, PR-REG-LEARN-1)

Search record: 2026-12-23, Firecrawl research index over arXiv, licensed full text. Query terms: speculative decoding draft length online learning acceptance bandit; per-request acceptance prior across requests; speculation externality serving controller. Full-text passages were read for all five entries (12 to 16 passages each; the questions are in each `read_by` line); tables quoted are the authors'. Nothing reproduced by us. Asked for one question: does any published method carry a learned acceptance belief from one request to the next, and across runs, in a form that replays? None of the five does.

```
id            LIT-A-SPEC-62
title         Cadence: Regulating the Speculation Externality in LLM Serving (arXiv 2612.04294)
authors       Gandhi, Kozyrakis
date          2026-12
claims        A per-step controller in SGLang that sets the draft depth (0, 1, 3, 7) and how many draft tokens each request verifies, inside an allowed step latency set by the request with least slack under a delay cap. Inputs are an offline latency profile L(B, depth, K) and ONE shared acceptance (survival) curve for all requests; the depth is chosen "not from a moving average of acceptance". Under high load: 1.30x SGL-AR throughput, 1.26x SGL-SD, 1.14x the best fixed verify limit; requests that run slower than with drafting off fall from 31.4% (SGL-SD) to 0.53%. In one step of 112 requests the default (3 drafted, all verified) gains 13% throughput while 26% of requests regress. With mean acceptance length 1.50 the default is 0.59x AR and Cadence 0.98x.
value_to_us   The nearest published controller to our regulator's decision: cost table by measurement, argmax of expected tokens per unit time, drafting-off always in the option set. It does not learn: its acceptance curve is fixed and shared, so a request or lane that differs from the curve is mis-served until the curve is re-profiled. That is arm C of PR-REG-LEARN-1. Its regression measure (a request slower than with drafts off) is the per-request form of our kill line.
disposition   comparator (arm C) for PR-REG-LEARN-1; the load-aware part belongs to SPEC-S3
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-23; passages on the controller, the baselines, tables 17 and 19, section 4.2. How the shared curve is fitted was not in the passages read.
```

```
id            LIT-A-SPEC-63
title         BanditSpec: Adaptive Speculative Decoding via Bandit Algorithms (arXiv 2505.15141, ICML 2025)
authors       Hou, Zhang, Du, Zhang, Pan et al.
date          2025-05 (v2 2025-11)
claims        Hyperparameter choice (which drafter, or which speculation length) as a bandit per prompt; reward = accepted length; objective = stopping-time regret against the best fixed arm for that prompt. UCBSpec: regret O(H L^2 log E[len]) under a stationary-mean assumption, shown optimal up to constants; EXP3Spec for adversarial means. History H_0 is empty at each prompt: nothing is carried between prompts. LLaMA-2-13B, Spec Bench: Eagle-2 91.94 tok/s, UCBSpec 97.16.
value_to_us   The training-free online baseline for the length choice. Two limits our rule does not have: bandit feedback (only the pulled arm is scored), and a cold start at every prompt. Our candidates are all scored on every observation, and the belief survives the request. Arm B of PR-REG-LEARN-1.
disposition   comparator (arm B) for PR-REG-LEARN-1
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-23; passages on algorithms 3 to 5, theorems 4.3 and 5.3, section 6, table 1
```

```
id            LIT-A-SPEC-64
title         Not-a-Bandit: Provably No-Regret Drafter Selection in Speculative Decoding for LLMs (HedgeSpec) (arXiv 2510.20064)
authors       Liu, Huang, Jia, Park, Wang
date          2025-10 (v2 2026-04)
claims        Every drafter can be scored on every step from the verify pass, with no extra target call, so drafter selection is full-information online learning (Hedge, NormalHedge), not a bandit; a censoring issue is handled as delayed feedback. Llama-3.1-8B, seven domains, mean tok/s: Eagle 74.34, UCBSpec 68.89, EXP3Spec 65.22, HedgeSpec 90.41. Evaluating one drafter costs about 1/25 of a target pass (2.5 ms against 75.7 ms); a hedge update 0.41 ms. Bandits lose to plain Eagle on short outputs because they have too little time to converge.
value_to_us   Independent support for U3: score every candidate on every observation instead of exploring. Our candidates are beliefs, not drafters, so scoring them costs arithmetic only. Their finding that bandits fail on short outputs is the same place our model predicts history pays most (short replies).
disposition   supports the design of U3; its drafter pool is a later use of the same per-key belief
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-23; passages on the estimator, tables 1 to 3, section 4.4, the delayed-feedback algorithm
```

```
id            LIT-A-SPEC-65
title         Learning To Draft: Adaptive Speculative Decoding with Reinforcement Learning (arXiv 2603.01639)
authors       Zhang et al.
date          2026-03
claims        Two PPO-trained MLP policies on top of Eagle3: when to stop drafting (binary) and how many candidates to verify (20 to 240), rewarded by the throughput of each draft-and-verify cycle, trained in turns on HumanEval. Greedy decoding, mean speedup over the target alone: Llama-3.1-8B Eagle3 3.68, grid search 3.83, LTD 3.92; Vicuna-13B 4.11, 4.22, 4.32; Qwen3-32B grid 1.81, LTD 2.47. Policy overhead about 1.2 to 1.4% of latency. Trained per target model.
value_to_us   The trained-policy end of the range. It needs training per model and its decisions are a network's output, so they do not replay from a log of counts. Its reward (accepted tokens over cycle time) is our objective's second term. Not an arm: no weights of ours to train (owner decision 2026-12-17 on added weights).
disposition   reference only
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-23; passages on the policies, training, tables 1, 4, 5, 9, 10
```

```
id            LIT-A-SPEC-66
title         Speculative Acceptance Does Not Decay with Position: A Full-Length Diagnostic on Long Chain-of-Thought with Independent Drafts (arXiv 2610.30644)
authors       Meng
date          2026-10-25
claims        Target DeepSeek-R1-Distill-Qwen-7B, drafts of 1.5B (same and other family), 500 problems. After removing a greedy repetition artifact, acceptance does not fall with position within 0 to 8K tokens (greedy, argmax agreement 0.91 to 0.94) or 0 to 12K (sampling, 0.856 to 0.882); if anything it rises. Rejections concentrate on high-entropy "reflection" tokens. Fitting the draft to the target's trajectories (LoRA, three arms) does not raise mean accepted length (differences at most 0.02 tokens a round).
value_to_us   Supports POSTULATE G as built: one acceptance level per stream with bursts of rejection, not a trend in position. So the leak, not a position term, is the right place for within-stream change, and the candidates of U3 vary the leak.
disposition   supports the generative model of §3.6.2 (0)
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-23; passages on sections 3, 4, 6, 7 and the temperature sweep
```

### A-SPEC.13 Addendum (2026-12-28): drafting new text with nothing trained (for ONE_MIND §3.7.20, LEFTOVERS-1)

Search record: 2026-12-28, Consensus and Firecrawl over arXiv and the ACL Anthology; texts from arXiv's HTML. Query terms: training-free draft tokens from last logits; token recycling adjacency; n-gram from model weights; drafter-free draft tree calibration; self-speculation in hybrid linear attention models.

Question: the owner ruled that drafting stays weightless (ONE_MIND.md §3.7.20). What can be drafted from the model's own numbers and from earlier text when the text is new? Token Recycling (05) and SAM (04) were re-read; these five are new here.

```
id            LIT-A-SPEC-67
title         LogitSpec: Accelerating Retrieval-based Speculative Decoding via Next Next Token Speculation (arXiv 2507.01449v3; ACL Findings 2026)
authors       Liu, Lv, Li, Gao, Sun, Sun
date          2025-07, v3 2026-04-29
claims        The runner-ups of the last row often hold the token after the next one. Drafting from the last row alone gives 1.2 to 1.4 times the speed and over 1.5 tokens a step, steady across tasks, with a ceiling of 2. With a repeat of the request added behind every runner-up: up to 2.61 times and 3.28 tokens a step (Vicuna, Spec-Bench, CNN/DM, GSM8K, HumanEval), greedy and sampled.
value_to_us   The one published source that needs no earlier text at all, so it is the one for new text. Costs nothing: the row is already computed.
disposition   arm `logit` of LEFTOVERS-1, and the source called *votes* in our rule
repro         replayed on our recordings, LEFTOVERS-1; no time measured
read_by       Claude cloud session, 2026-12-28; whole text
```

```
id            LIT-A-SPEC-68
title         The N-Grammys: Accelerating Autoregressive Inference with Learning-Free Batched Speculation (arXiv 2411.03786)
authors       Stewart, Trager, Gonugondla, Soatto
date          2024-11-06
claims        **§** N-grams taken from the model's weights (its own next-token table) and from the context are rarely right at rank 1 but often within the first few, so a batch of several short guesses pays. Overall speed comparable to more complex methods.
value_to_us   The model's own next-token table is a source for a token never seen before, where Token Recycling has no row yet. The table takes one pass over the vocabulary, once per model.
disposition   known source, not an arm: the table was not made in time on the cloud CPU
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-28; abstract
```

```
id            LIT-A-SPEC-69
title         SSSD: Simply-Scalable Speculative Decoding (arXiv 2411.05894v3; ACL 2026)
authors       Marzollo, Zhuang, Roemer, Zwingenberger, Müller, Cavigelli
date          2024-11-08
claims        Repeats of up to 4 tokens in the request and in a store, scored by frequency with a fixed discount for each source, laid out as a tree. In CalTree's replay (71) on Qwen2.5-1.5B and Spec-Bench: 1.95, 2.31, 2.51 and 2.64 tokens a pass at 4, 8, 16 and 32 rows.
value_to_us   The strongest published rule with no training and no fit, and the one CalTree starts from.
disposition   arm `sssd` of LEFTOVERS-1
repro         replayed on our recordings from the rule as 71's appendix C states it, with a history of 64 requests in place of its large store
read_by       Claude cloud session, 2026-12-28; abstract, and the rule through 71
```

```
id            LIT-A-SPEC-70
title         Component-Aware Self-Speculative Decoding in Hybrid Language Models (arXiv 2605.01106)
authors       Borobia, Seguí-Mas, Tormo-Carbó
date          2026-05-01
claims        Drafting with only the linear-attention or SSM part of a hybrid model. Works in a parallel hybrid (Falcon-H1-0.5B keeps 0.680 at 2 drafted tokens, greedy) and fails in a sequential one: Qwen3.5-0.8B keeps 0.038, 0.019 and 0.009 at 2, 4 and 8.
value_to_us   Our own model, measured. It closes the cheapest way of letting the model draft for itself.
disposition   rejects self-drafting by the linear layers alone
repro         not reproduced by us
read_by       Claude cloud session, 2026-12-28; whole text
```

```
id            LIT-A-SPEC-71
title         Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding (CalTree; arXiv 2612.31111)
authors       Wang, Liu, Li, Tu
date          2026-12-18
claims        The best tree goes by the product along each path of the true chance of being kept; frequencies only rank. A logistic model of 29 numbers, fitted on replays of the target's own replies, gives 2.6 to 6.5% more tokens a pass than SSSD. Served on an A100 with default budgets: 1.44 to 1.48 times plain decoding at batch 1, and 0.83 to 0.89 for SSSD at batch 32.
value_to_us   The newest and closest work. Same principle as our balance (§3.7.17): measured chances decide, not scores. Ours counts the chances instead of fitting them, and learns while it serves.
disposition   the idea behind the reference arm `lr` of LEFTOVERS-1; its fitted weights are not adopted
repro         the idea replayed on our recordings with our own candidates and 34 numbers; its published fit is not used
read_by       Claude cloud session, 2026-12-28; whole text
```


---


## A-DET — Determinism and batch invariance

Scope (ONE_MIND.md §4.0.1): row-invariant kernels, reproducible reductions, exact verify paths; plus replay and reproducibility where they depend on the engine. Our source components: engine determinism gates and lesson L13.

### A-DET.0 Search record

| Field | Value |
|---|---|
| Date of search | 2026-12-12 |
| Date window | 2025-01 to 2026-12 (one foundational 2025 blog post and two 2025 papers kept because the 2026 work is built on them) |
| Sources | Web search over arXiv, conference pages (NeurIPS 2025, ICML 2026, MLSys 2026), vLLM documentation, vendor and personal blogs |
| Query terms | batch-invariant kernels deterministic LLM inference; bitwise reproducible LLM inference across hardware; floating point non-associativity GPU; verifiable inference nondeterminism; deterministic replay LLM agent; speculative decoding lossless bitwise verification; KV cache prefill decode divergence; tensor parallel invariant kernels; Apple Silicon Metal MLX nondeterminism |
| Entries | 29 summaries, LIT-A-DET-01 to LIT-A-DET-29 (28 and 29 added 2026-12-18 by the G-BATCH thread, abstract pages only) |
| Reading depth | arXiv was not reachable directly from the session. Every page was read through a fetch tool that returns the first ~40k characters verbatim and an extracted summary of the rest. Numbers that come only from that extracted summary are marked **‡** and must be re-checked against the PDF before they are relied on in a preregistration. LIT-A-DET-16 was read at abstract level only (the full text was rate limited). |
| Not reproduced | Nothing in this section has been reproduced by us. Every `repro` field says so. |

Named but not read (queued for a follow-up pass; ids marked ‡ were seen only in other papers' reference lists and are unverified): TOPLOC (arXiv:2501.16007); Atil et al., non-determinism of "deterministic" settings (arXiv:2408.04667 ‡); Srivastava, Arora and Boneh, optimistic verifiable training (NeurIPS 2024); DeepSeek-V4 report (arXiv:2606.19348 ‡); Zhong et al., VeXact / RL batch-invariant kernels (arXiv:2605.14220 ‡); margin-aware speculative verification (arXiv:2601.15498 ‡); Qi et al., FP16 vs BF16 (arXiv:2510.26788 ‡); Khatchadourian, DFAH (arXiv:2601.15322 ‡); Causal Agent Replay (arXiv:2606.08275); prefix-invariant low-precision fast matmul (arXiv:2609.39816); SGLang deterministic-inference blog post; Demmel and Nguyen, reproducible summation (ARITH 2013) and ReproBLAS.

### A-DET.1 The frontier at a glance (EXTERNAL claims only)

| Question | What the literature reports | Entries |
|---|---|---|
| Why is temperature-0 inference not reproducible? | Not concurrency. Kernels pick a reduction order from the batch shape (split-K matmul, split-KV attention, split RMSNorm), and float addition is not associative. Load decides batch shape, so load decides bits. | 01, 02, 03 |
| Cheapest same-hardware batch invariance | Three families: (a) batch-invariant kernels everywhere (vLLM, SGLang; 1.6× to 10× stock per the Detent paper); (b) pin the kernel *selection* and keep fast kernels (Detent, 1.04–1.17× stock; Vosti, formally specified); (c) fast path plus verified recomputation (LLM-42, MarginGate) or fixed-shape padding (CoRun). | 05–11 |
| Invariance across prefill/decode, chunking and prefix reuse | Production deterministic modes were shown to fail it on some models; one system specifies and proves it (KV entry equals cold recompute). | 10, 04 |
| Invariance across tensor-parallel sizes | Needs a fixed reduction tree shared by intra-GPU matmul and inter-GPU all-reduce. | 11 |
| Bit identity across GPU generations and CPU | Two routes: pin IEEE FMA paths and avoid tensor-core accumulation (12); or leave floats entirely for exact integer or fixed-point arithmetic (15, 16). A third line reproduces the GPU's undocumented tensor-core rounding on a CPU (13, 14). | 12–18 |
| Is a speculative verify pass the same decode? | No. A wider pass rounds differently from a width-1 pass; about 40% of first divergences sit on exact bf16 logit ties. Exactness returns only when verify and decode use the same shape, or after full width-1 recomputation. | 19, 20, 21 |
| What if bit identity is not available? | Statistical verification against a seeded sampler (DiFR). | 22 |
| Replay above the engine | Token-wise trace replay for fair serving benchmarks; boundary record and cut-point replay for agents; replay admission depends on which state and randomness are controlled. | 23, 24, 25 |
| Apple Silicon / Metal | Almost nothing: one blog post measuring MLX batch variance, one paper showing a Metal integer GEMM bit-identical to CPU, one CPU simulator timed on an M4 Pro. No paper reports batch-invariant float kernels on Metal. | 27, 15, 13 |

Gaps the literature leaves open (observations about the sources, not decisions): no published work on batch-invariant float kernels in Metal Shading Language; no production engine that combines lossless speculation with a verify path proven bitwise equal to decode (19 is a Python loop on one GPU); no paper covers determinism for linear-attention or gated-delta recurrent state (Vosti excludes linear-attention and MoE); the selection-pinning systems (09, 10) do not publish Apple Silicon numbers and one of them publishes no code.

### A-DET.2 Root cause and measurement

#### LIT-A-DET-01 — Defeating Nondeterminism in LLM Inference

```text
id            LIT-A-DET-01
aspect        A-DET (also A-ATTN, A-KERN)
title         Defeating Nondeterminism in LLM Inference
authors       Horace He, in collaboration with others at Thinking Machines Lab
venue         Thinking Machines Lab blog ("Connectionism"); DOI 10.64434/tml.20250910 ‡
date          2025-09-10; read 2026-12-12 (stored copy)
links         https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ ; code https://github.com/thinking-machines-lab/batch_invariant_ops (commit unknown)
evidence      technical report (blog post with code)
claims        Root cause is lack of batch invariance, not concurrency: a typical forward pass has no atomic adds; kernels change reduction strategy with batch size and server load sets batch size. Three kernels need invariant versions: RMSNorm (split reduction at small batch), matmul (split-K, tensor-core instruction choice, small-batch padding; one fixed config costs "about 20%" vs cuBLAS), attention (breaks when the KV cache is reduced separately from current tokens under chunked prefill or prefix caching; fix is to update KV cache and page table before the attention kernel, and to fix the split SIZE not the split COUNT ‡, e.g. KV length 1000 → three splits of 256 and one of 232). Experiment ‡: Qwen3-235B-A22B-Instruct-2507, temperature 0, 1000 completions of 1000 tokens gave 80 unique outputs, first divergence at token 103; with batch-invariant kernels all 1000 identical. Cost ‡ (Qwen-3-8B, one GPU, 1000 sequences): vLLM default 26 s, unoptimized deterministic 55 s, with improved attention kernel 42 s. Bitwise-identical sampler and trainer gave 0 KL "true on-policy" RL ‡.
value_to_us   Defines the property our determinism mode claims (`Mode::Deterministic`, "identical outputs across batch shapes") and the three kernel classes any G-INF-1 / G-INF-3 audit must cover. The fixed-split-size rule and "update KV before attention" bear directly on paged decode and chunked prefill (A-ATTN, stage I3).
disposition   adopt — as the definition of batch invariance and the kernel checklist; already the cited basis of the engine design.
repro         code public; weights are public models; not reproduced by us
conflicts     LIT-A-DET-10 and -09 show kernel invariance alone is not sufficient end to end; LIT-A-DET-11 shows it does not cover tensor-parallel size; LIT-A-DET-14 argues the ~20% cost is avoidable for verification.
read_by       Claude cloud session (model id not recorded in repo files), 2026-12-12; first part verbatim, experiments via extraction summary
```

Value: the cleanest statement of the invariant. A kernel is batch-invariant when the reduction order for each element does not depend on batch size; invariance breaks only when batch size changes the reduction strategy. Everything after 2025 in this section is an argument about how to get that property at lower cost or wider scope.

#### LIT-A-DET-02 — Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference

```text
id            LIT-A-DET-02
aspect        A-DET
title         Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference
authors       Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, Zirui Liu
venue         arXiv:2506.09501v2; NeurIPS 2025 (oral)
date          first posted 2025-06-11; v2 2025-10-24 read
links         https://arxiv.org/abs/2506.09501 ; code https://github.com/nanomaoli/llm_reproducibility (commit unknown)
evidence      peer reviewed
claims        Under BF16 greedy decoding DeepSeek-R1-Distill-Qwen-7B shows "up to 9% variation in accuracy and 9,000 tokens difference in response length" across GPU count, GPU type and eval batch size. Setup: 12 configs = {L40S, A100} × {2, 4 GPUs} × batch {8, 16, 32}, vLLM. Std of accuracy BF16 / FP16 / FP32 on AIME'24: 9.15% / 5.74% / 0. LayerCast keeps weights in 16-bit and computes in FP32; reported as close to FP32 stability with ~34% less memory than FP32 ‡. Guarantee is empirical, not bitwise.
value_to_us   Evidence that reasoning-length outputs amplify last-bit differences, which is the case our long-horizon harness lives in. LayerCast is the reference "more precision" mitigation and a baseline for any claim that invariance beats precision.
disposition   baseline — precision-based mitigation to compare against kernel invariance; not a route to bitwise gates.
repro         code public (vLLM patch); not reproduced by us
conflicts     LIT-A-DET-12 reports being 1.17–3.1× faster than this style of FP32-compute mitigation with bit identity across three GPU generations; the paper's own text and Table 9 disagree on one FP32 divergence figure ‡.
read_by       Claude cloud session, 2026-12-12; abstract and first sections verbatim, later tables via summary
```

Value: quantifies the downstream damage (accuracy and length variance), and shows FP32 reduces but does not formally remove divergence. Higher precision narrows ties; it does not make order irrelevant.

#### LIT-A-DET-03 — Beyond Reproducibility: Token Probabilities Expose Large Language Model Nondeterminism

```text
id            LIT-A-DET-03
aspect        A-DET
title         Beyond Reproducibility: Token Probabilities Expose Large Language Model Nondeterminism
authors       Tairan Fu, Gonzalo Martínez, Javier Conde, Carlos Arriaga, Pedro Reviriego, Xiuyuan Qi, Shanshan Liu
venue         arXiv:2601.06118v1; abstract page lists journal reference IEEE Transactions on Computers 2026 (not verified)
date          first posted 2026-01-03; v1 read
links         https://arxiv.org/abs/2601.06118 ; code https://github.com/aMa2210/llm-nondeterminism/ (commit unknown)
evidence      preprint (journal reference unverified)
claims        Measures per-token probability spread over 50 runs instead of text diffs. About 90% of probabilities vary by less than 0.01% and roughly 1% reach 5%; effects concentrate at mid-range probabilities. Batch size is the factor that induces nondeterminism on a single GPU. Hardware: NVIDIA A100, RTX A6000, H200 and Huawei Ascend-910. BF16, temperature 1, MMLU prompts, batch sizes 2–16.
value_to_us   A measurement method: compare probabilities up to first divergence, not only decoded text. Useful as a diagnostic when a bitwise gate fails and we need to size the error.
disposition   idea only — diagnostic metric; no mitigation offered.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session, 2026-12-12; PDF verbatim through section 6
```

#### LIT-A-DET-04 — The Illusion of Equivalence: Systematic FP16 Divergence in KV-Cached Autoregressive Inference

```text
id            LIT-A-DET-04
aspect        A-DET, A-PREFIX
title         The Illusion of Equivalence: Systematic FP16 Divergence in KV-Cached Autoregressive Inference
authors       Ranjith Chodavarapu, Lei Xu
venue         arXiv:2604.15409v1
date          first posted 2026-04-16; v1 read
links         https://arxiv.org/abs/2604.15409 ; code unknown
evidence      preprint
claims        Cache-ON and cache-OFF (full recompute) decoding under FP16 give different tokens in 100% of run pairs across 3 models × 3 decoding strategies (n = 3,500 each), greedy included; FP32 gives 0.0 flip rate. Hardware: one H100 NVL, PyTorch 2.5.1, HF Transformers 4.53.0, custom loop, cuBLAS deterministic flags set. Cause stated as FP16 accumulation order differing between the two paths. Only fix offered is FP32.
value_to_us   States the failure our G-INF-2 and prefix-reuse gates must exclude: a KV-cached path is a different reduction order from recompute unless the engine makes it the same. Shows a stock stack does not give this for free.
disposition   idea only — a warning and a test shape (cache vs cold recompute); the paper's fix (FP32) is not ours.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-10 achieves bitwise equality between cached and cold paths in BF16 by construction, so the divergence is an implementation property, not a law. The paper's Table 1 (KL ≈ 10–13) and Table 2 (KL ≈ 0.11 ‡) are not reconciled on the page; treat magnitudes with caution.
read_by       Claude cloud session, 2026-12-12; first sections verbatim, Table 2 via summary
```

### A-DET.3 Batch-invariant serving on one hardware configuration

#### LIT-A-DET-05 — vLLM batch invariance (shipping implementation)

```text
id            LIT-A-DET-05
aspect        A-DET, A-MLX (baseline engine)
title         Batch invariance (vLLM documentation, "latest" developer preview)
authors       vLLM project contributors
venue         project documentation; tracking issue vllm-project/vllm #27433
date          page read 2026-12-12; no version label on the page (earliest docs page seen in search: v0.12.0)
links         https://docs.vllm.ai/en/latest/features/batch_invariance/
evidence      code only (documentation of a shipping feature)
claims        "Batch invariance is currently in beta." Enabled with env var VLLM_BATCH_INVARIANT=1. Hardware: NVIDIA GPUs with compute capability 8.0+, AMD Instinct (gfx90a, gfx942, gfx950), Intel XPU with the Triton attention backend. Deterministic output "regardless of batch size or order" on a validated model list ‡ (DeepSeek, Qwen3, Llama 3, Gemma 2, GPT-OSS and others). Limits ‡: some tensor-parallel all-reduce sizes unsupported; FlashInfer, AITER and QuickReduce all-reduce disabled under tensor parallelism; one model family excluded from the decode-vs-prefill test. "May impact performance"; no number given.
value_to_us   The best-documented shipping implementation and the natural same-hardware baseline for PR-INF-1 on CUDA. No Apple Silicon support is listed, so vllm-metal's determinism status is unknown from this page.
disposition   baseline — deterministic-mode comparator on T-CUDA.
repro         code public; not reproduced by us
conflicts     LIT-A-DET-10 reports this mode failing bitwise tests on Gemma3-4B; LIT-A-DET-09 and -08 report it at 2.83–10.3× stock latency and up to 74% throughput loss.
read_by       Claude cloud session, 2026-12-12; header verbatim, model list and limits via summary
```

#### LIT-A-DET-06 — LLM-42: Enabling Determinism in LLM Inference with Verified Speculation

```text
id            LIT-A-DET-06
aspect        A-DET, A-SPEC
title         LLM-42: Enabling Determinism in LLM Inference with Verified Speculation
authors       Raja Gond, Aditya K Kamath, Ramachandran Ramjee, Ashish Panwar
venue         arXiv:2601.17768v2 (cited by LIT-A-DET-10 as SOSP 2026 ‡; not confirmed on the arXiv page)
date          first posted 2026-01-25; v2 2026-01-30 read
links         https://arxiv.org/abs/2601.17768 ; code announced at https://github.com/microsoft/llm-42 (not checked; commit unknown)
evidence      preprint
claims        Decode-verify-rollback: decode on the fast non-deterministic path, then replay a fixed-size window of T tokens through a verifier whose input shape and reduction schedule are fixed; on mismatch roll back to the last matching token; verifier KV entries overwrite decode-phase KV. Kernel audit: cuBLAS GEMM and RMSNorm are position-invariant but not batch-invariant; FlashAttention-3 with num_splits=1 is both; ring all-reduce is neither. Costs of the alternative: batch-invariant Triton GEMM 194 vs cuBLAS up to 527 TFLOPS ("a slowdown of 63%"); SGLang deterministic mode up to 56% overhead. With 1 of 11 requests deterministic LLM-42 reaches 911 tokens/s, 2.2× SGLang deterministic and within 3% of the non-deterministic best case. More than half of requests finish with no rollback. Built on SGLang; hardware four H100 ‡. Recomputed tokens 6.81% at window 32, 46.41% at window 256 ‡.
value_to_us   The same shape as our speculation design: a fast path, an exact verify, a bitwise rollback of KV (G-INF-3). Its distinction between position-invariant and batch-invariant kernels is the right vocabulary for the engine's row-invariance evidence. Its weakness is ours to avoid: prefill and decode are not mutually invariant, so prefix-cache sharing is unsupported ‡.
disposition   challenger arm — "selective determinism by verified recomputation" as an alternative to always-invariant kernels; compare against the engine's deterministic mode on cost per deterministic token.
repro         code announced; not reproduced by us
conflicts     LIT-A-DET-08 reports LLM-42 rollback ratios of 17.94–45.41% ‡ on other models; LIT-A-DET-09 reports a ported LLM-42 at 1.15–1.20× its own latency ‡; LIT-A-DET-07 cuts its overhead with a margin gate.
read_by       Claude cloud session, 2026-12-12; sections 1–4.1 verbatim, evaluation via summary
```

#### LIT-A-DET-07 — MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference

```text
id            LIT-A-DET-07
aspect        A-DET, A-SPEC
title         MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference
authors       Kexin Chu, Yang Zhou, Wei Zhang
venue         arXiv:2605.30218v1
date          first posted 2026-05-28; v1 read
links         https://arxiv.org/abs/2605.30218 ; code unknown
evidence      preprint
claims        Run the default BF16 batched step; if the top-1 minus top-2 logit margin is below a per-model threshold τ, run a deterministic verifier and, if the token differs, emit the verifier token and overwrite only the current K/V column. Batch-induced token flips occur at 0.3–1.3% of steps; the final-layer K/V perturbation spikes 41× (K) and 44× (V) at the first divergence on Llama-3.1-8B. 100% sequence-level determinism on MATH500 at trigger rates of 4.90% (Llama-3.2-1B, +9.3% over BF16) to 49.50% (DSR1-Distill-Qwen-7B, +84.5%); on Llama-3.1-8B +29.0% vs LLM-42's +64.6%. τ is chosen by sweep as the smallest tested value reaching 100% on MATH500. Hardware A6000, batch 8; greedy only.
value_to_us   Shows that token flips are a near-tie phenomenon, which is exactly lesson L13. But its guarantee is empirical: τ is calibrated on a dataset, and earlier K/V columns (computed on the non-invariant path) are never repaired, so state is not bitwise equal to a reference even when tokens are.
disposition   idea only — margin as a cheap trigger for extra checking; rejected as a basis for bitwise gates because the guarantee is statistical and token-level, not state-level.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-19 finds every first divergence within a 0.375 margin on its setup but also shows gated repair with a stale cache still differs on 58 of 100 prompts; only a full width-1 rebuild reaches 0.
read_by       Claude cloud session, 2026-12-12; title through section 4.4 verbatim
```

#### LIT-A-DET-08 — CoRun: Padding is Simple and Efficient for Deterministic LLM Inference

```text
id            LIT-A-DET-08
aspect        A-DET, A-SCHED
title         CoRun: Padding is Simple and Efficient for Deterministic LLM Inference
authors       Shiju Zhao, Jiacheng Yang, Qihang Chen, Junhao Hu, Jiaqi Zheng, Guihai Chen, Xusheng Chen
venue         arXiv:2608.14376v1
date          first posted 2026-08-14; v1 read
links         https://arxiv.org/abs/2608.14376 ; code unknown
evidence      preprint
claims        Most kernels are position-invariant but not batch-invariant, so fix the shape instead of the kernel. Isolated prefill (each prefill is its own batch of one, keeps split-KV); fixed-shape decode (one CUDA graph captured for 256 query tokens, unused slots masked padding, split-KV disabled); fixed-tree collectives; RNG bound to the request, not the batch slot. Throughput +15–324% over vLLM batch-invariant mode; one decode step at batch 32: standard 19.4 ms, batch-invariant 88.4 ms, CoRun 32.6 ms. Batch-invariant kernels are 2.12–5.61× slower for mean/RMSNorm/softmax and up to 36.2× for matmul at batch 32. Implemented in vLLM 0.25.0 on Qwen3-235B-A22B, DeepSeek-V3, Hy3; hardware not stated. Contract excludes other hardware, kernel versions, numeric formats and tensor-parallel degrees.
value_to_us   The scheduler can buy invariance: a fixed decode shape with masked padding makes fast kernels invariant in practice. Our ABI v3 design already flags the catch (padded rows must be masked out of K/V writes and recurrent state, and bucket changes alter summation order), so this is a costed version of a path we considered. Request-bound RNG matches `derive_seed(request_seed, seq_id, step)`.
disposition   challenger arm — fixed-shape decode vs row-invariant kernels at low and high concurrency; the paper itself says padding loses at low concurrency.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-09 lists CoRun among deterministic modes it outperforms without padding; its LLM-42 rollback figures ‡ are far above those in LIT-A-DET-06.
read_by       Claude cloud session, 2026-12-12; PDF first ~40k characters verbatim, ablations via summary
```

#### LIT-A-DET-09 — Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed

```text
id            LIT-A-DET-09
aspect        A-DET, A-KERN, A-ADAPT
title         Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed
authors       Peixu Xin, Runchuan Feng, Jiazhen Guo, Kan Wu, Ming Yin
venue         arXiv:2611.10611v1
date          first posted 2026-11-07; v1 read
links         https://arxiv.org/abs/2611.10611 ; code unknown
evidence      preprint
claims        Batch dependence enters through kernel SELECTION, not only kernel arithmetic: FlashAttention-3 split count and tile width, fused-MoE config row chosen by batch token count, all-reduce algorithm chosen by message bytes, the prefill/decode division. Sufficient condition: batch-invariant kernels plus selection invariance imply end-to-end invariance. A small DSL (SelIR) describes each selection; a solver finds the minimum set of knobs to pin (min vertex cut) and their legal values; at runtime every new input combination is checked and the engine stops with an error if a requirement fails. Tuned per load: 1.04–1.17× stock latency per output token, against 1.67–10.3× for existing deterministic modes (abstract; the introduction says 1.59–6.34× for SGLang and 2.83–10.3× for vLLM). Changing only load changes SGLang stock's GSM8K answer on 33 of 1,319 problems. Two FA3 tile widths disagree on 31 of 32 logprobs. Seeded RL rollouts up to Llama-3.1-70B replay bit for bit at 1.03× stock rollout time. Hardware four H100 with tensor parallelism ‡; SGLang 2026 dev build and vLLM 0.26.0 ‡.
value_to_us   The most relevant design idea in this section for Pillar A. Our plan pre-warms "kernel variants per governor band" (ONE_MIND.md §3.4, G-INF-4) and `om-discover` selects kernels and policy per model. Each such selection is a place where load can change bits. Detent's rule is that a selection may depend on the model and the deployment, never on the batch, and that an unseen combination fails loud, which is our fail-loud rule applied to determinism.
disposition   adopt (the principle) — selection invariance as a named contract for every kernel or policy choice; idea only for SelIR and the solver, since no code is public.
repro         code not found; not reproduced by us
conflicts     Guarantee holds only for one deployment, engine version, model and "commitment tuple"; cross-tensor-parallel invariance needs LIT-A-DET-11. Abstract and introduction disagree on the lower bound of competitor overhead.
read_by       Claude cloud session, 2026-12-12; sections 1–3 verbatim, evaluation via summary
```

Value: a second axis beside kernel arithmetic. A system can ship perfectly invariant kernels and still be load-dependent because a dispatcher picks among them by batch.

#### LIT-A-DET-10 — Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference

```text
id            LIT-A-DET-10
aspect        A-DET, A-PREFIX, A-SCHED
title         Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference
authors       Jianxing Qin, Alexander Du, Danfeng Zhang, Matthew Lentz, Danyang Zhuo
venue         arXiv:2609.38981v1
date          first posted 2026-09-30; v1 read
links         https://arxiv.org/abs/2609.38981 ; code https://github.com/QDelta/Vosti ‡ (commit unknown)
evidence      preprint
claims        A system-level specification: for a fixed configuration W (weights, dtypes, platform, implementation), the per-request views of two executions with the same prompt and sampler state must be prefix-comparable with equal logit bit patterns and tokens. Test matrix of four execution variations — batch composition, chunked prefill, prefill vs decode (P–D), prefix reuse — on one H200 in BF16. On Llama3.1-8B, vLLM default matches 177/296, 49/90, 53/384, 3/14; vLLM invariant modes and SGLang Det. FA3 pass all; SGLang Det. Triton fails P–D (3/384). On Gemma3-4B every production deterministic configuration fails some category (e.g. vLLM Inv. Triton 242/296, 0/90, 192/384, 13/14). Vosti passes all 5,488 comparisons across seven Llama and Gemma models. Engine in Rust with Verus proofs; kernels in Triton; kernel choices bound at init and independent of runtime state ("rejects a missing configuration rather than autotuning"); exact prefix matching by rolling hash then exact token-and-parent check; a Verus inductive proof that every live or retained reusable KV entry equals the cold-recompute value; an SMT (Z3) verifier that a kernel performs the same operations in the same order for a packed run and a singleton run. Decode throughput 1.36–3.19× vLLM's batch-invariant modes on an H200; still slower than default modes and SGLang deterministic modes. Baselines vLLM 0.28.0 and SGLang 0.5.19.
value_to_us   The closest published system to our engine's architecture: Rust control plane, exact-prefix paged KV keyed by hashes, fixed kernel choice. Its Definition 2.1 is a ready statement of what G-DET and G-INF-1 mean at the request level, and its four-way matrix (batch, chunk, P–D, prefix) is a gate battery we can run against the reference oracle and the native engine. Its KV theorem is the property our `pages.rs` chain hashes are meant to protect.
disposition   adopt — the specification and the four-variation test matrix as the definition of engine-level determinism; challenger arm — machine-checked proof of the KV invariant (Verus) for the Rust page table, to be weighed at I6.
repro         code reported public ‡; not reproduced by us
conflicts     Contradicts the assumption that enabling a production deterministic mode is enough (LIT-A-DET-05). Scope limits ‡: single GPU, no linear-attention or MoE models, no cross-hardware claim; "passing does not establish determinism beyond the tested cases"; determinism is not functional correctness.
read_by       Claude cloud session, 2026-12-12; sections 1–5.3 verbatim, evaluation detail via summary
```

Value: turns "deterministic" from a flag into a checkable contract, and shows by test that two shipping deterministic modes do not meet it on every model.

#### LIT-A-DET-11 — Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch

```text
id            LIT-A-DET-11
aspect        A-DET, A-KERN
title         Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch
authors       Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, Zirui Liu
venue         arXiv:2511.17826v2; ICML 2026 (PMLR 306:155026-155042)
date          first posted 2025-11-21; v2 2026-05-29 read
links         https://arxiv.org/abs/2511.17826 ; https://proceedings.mlr.press/v306/zhang26ag.html ; code https://github.com/nanomaoli/llm_reproducibility (commit unknown)
evidence      peer reviewed
claims        Batch-invariant ops (BIO) alone do not give identical output across tensor-parallel (TP) sizes, because row-parallel layers reduce locally then across GPUs. Tree-Based Invariant Kernels (TBIK): a Triton matmul that reduces K-tiles through a fixed binary tree, and an all-reduce that follows the same tree, so the accumulation order is independent of TP size. Unique outputs across 12 configs (TP 1/2/4/8 × batch 8/16/32, L40S, seeded sampling): BF16 9–12, BIO about 7–8, BIO+TBIK exactly 1 in every row, with zero probability divergence. Cost: tree matmul reaches 63% of cuBLAS (about 120 vs 190 TFLOPS in BF16); end to end on Qwen3-8B, four H20, TP=4: BIO+TBIK 22–63% over BF16. RL on GSM8K: zero KL between rollout and training, final Pass@1 0.73 vs 0.68 (BIO) vs 0.60 (BF16).
value_to_us   Not needed on T-M1 or a single Mac. It becomes the known method the day the engine spans devices on T-CUDA, and the general lesson holds on one device too: a reduction is only reproducible if its tree is fixed independently of how the work is partitioned.
disposition   idea only for now — adopt when multi-device execution enters the plan; fixed-tree reduction is the design rule to carry.
repro         code public; not reproduced by us
conflicts     Authors call the kernel a demonstration and the all-reduce sub-optimal; no cross-hardware claim; quantized types are future work.
read_by       Claude cloud session, 2026-12-12; main text verbatim, appendices via summary
```

### A-DET.4 Bit identity across hardware

#### LIT-A-DET-12 — Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures

```text
id            LIT-A-DET-12
aspect        A-DET, A-KERN
title         Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures
authors       Liam Cooper, Shinnung Jeong, Hyeran Jeon, Jeffrey Young, Hyesoon Kim
venue         arXiv:2609.25624v1
date          first posted 2026-09-22; v1 read
links         https://arxiv.org/abs/2609.25624 ; code unknown
evidence      preprint
claims        Root cause "floating-point non-associativity combined with hardware-dependent kernel selection", plus unspecified tensor-core arithmetic. A Triton GEMM that upcasts BF16 weights to FP32 in registers, uses IEEE FMA only (no tensor-core FP32 accumulation), compile-time configs chosen by shape with no autotuning, and a deterministic split-K where the split count is a pure function of K and partials are summed in ascending order with no atomics. The same autotune search on A100, L40S and H100 picks the same config for only 3 of 9 shapes. 1.17–3.1× faster end to end than the prior FP32-compute mitigation; weight-memory traffic halved. GEMM outputs bit-identical on A100 / L40S / H100 across seven shapes ‡; cross-GPU answer differences drop from 30.81–100% (BF16) to zero in all but one cell (0.08%, traced to unpinned attention on H100) ‡. vLLM 0.8, greedy, batch 32 ‡.
value_to_us   The float route to cross-generation identity on CUDA: avoid tensor-core accumulation, pin FMA, make the split a function of the problem and never of the device. Relevant to the question of whether G-INF-1 (bitwise equal to the CPU oracle) is even achievable on CUDA with tensor cores; this paper says yes for linear layers if tensor-core accumulate is avoided.
disposition   challenger arm (T-CUDA) — IEEE-FMA-only GEMM as the candidate for oracle-equal linear layers.
repro         code not found; not reproduced by us
conflicts     Attention, RoPE, norm and sampler are left unpinned ‡, so end-to-end identity is not complete; cross-vendor is open. LIT-A-DET-13/-14 take the opposite route (emulate tensor cores instead of avoiding them).
read_by       Claude cloud session, 2026-12-12; first sections verbatim, results via summary
```

#### LIT-A-DET-13 — Hawkeye: Reproducing GPU-Level Non-Determinism

```text
id            LIT-A-DET-13
aspect        A-DET, A-KERN
title         Hawkeye: Reproducing GPU-Level Non-Determinism
authors       Erez Badash, Dan Boneh, Ilan Komargodski, Megha Srivastava
venue         arXiv:2603.20421v2; MLSys 2026 (Proceedings of Machine Learning and Systems 8, pp. 1830-1842)
date          first posted 2026-03-20; v2 2026-05-15 read
links         https://arxiv.org/abs/2603.20421 ; code https://github.com/badasherez/gpu-simulator (commit unknown)
evidence      peer reviewed
claims        Reverse-engineers NVIDIA Tensor Core matmul so a CPU reproduces GPU results bit for bit. Findings: Ampere FP16 sums 16 products in two groups of eight; Hopper sums all 16 plus the accumulator in one stage with a 25-bit internal mantissa (24 on Ampere); alignment shifts and final conversion truncate toward zero rather than round to nearest; products are not normalized before accumulation. An FP16 dot product can give 0 on an L40S and 0.0020 on an A100. 100% bit-exact replication across 100,000 random 16×16 matmuls (FP16, BF16, FP8 E4M3; Ampere, Lovelace, Hopper). CPU simulator cost: a 4096×4096 matmul takes 47–53 s on an Apple M4 Pro CPU. No LLM-level evaluation.
value_to_us   Explains why a plain CPU reference oracle cannot be bitwise equal to a tensor-core GPU path: the GPU does not implement IEEE accumulation. For G-INF-1 on T-CUDA the choice is to avoid tensor-core accumulate (LIT-A-DET-12) or to make the oracle emulate it (this paper). On Metal the equivalent facts are unpublished, which is a gap we would have to measure ourselves.
disposition   idea only — oracle design input for the CUDA tier; no bearing on T-M1.
repro         code public; not reproduced by us
conflicts     LIT-A-DET-14 extends the same approach to whole models and claims no throughput cost on the GPU side.
read_by       Claude cloud session, 2026-12-12; PDF read in full
```

#### LIT-A-DET-14 — Bit-Exact AI Inference Verification Without Performance Tradeoffs

```text
id            LIT-A-DET-14
aspect        A-DET
title         Bit-Exact AI Inference Verification Without Performance Tradeoffs
authors       Naci Cankaya
venue         arXiv:2606.00279v2
date          first posted 2026-05-29; v2 2026-06-05 read
links         https://arxiv.org/abs/2606.00279 ; code https://github.com/NaciCankaya/hardware_rounding_error_predictor and https://github.com/NaciCankaya/Floating_point_noise_GPU_verification (commits unknown)
evidence      preprint
claims        Separates true nondeterminism (atomics) from non-invariance (deterministic but shape-dependent reduction trees). Atomics are "the sole source of genuine non-determinism" found, limited to specific integer de-quantization kernels (e.g. vLLM's GPTQ path). Unmodified vLLM 0.11.2 and HF Transformers 4.57.3 are bit-identical when GPU SKU, software stack, quantization, kernel, tensor-parallel rank and batch size per forward pass are held fixed and recorded. A CPU emulator that "models every rounding decision" predicts GPU outputs: 0 BF16 differences on Qwen3-4B FFN across A100, L40, L40S, H100 ‡ and 0 of about 71M attention elements at 4,000 tokens ‡. Cross-architecture L2 distance without emulation 0.450–0.576 ‡. Verification cost 3–275 server CPUs before 10× overhead ‡.
value_to_us   Two points. First, a taxonomy: our audits should separate "racy" from "shape-dependent" causes, and int4 de-quantization kernels are where true races were found, which bears on the engine's int4 work. Second, an alternative contract: instead of forcing invariance, record the batch shape per step in the receipt and replay under the same shape. Our step receipts could carry enough to do that.
disposition   idea only — receipt contents (record shape and kernel identity per step) and the racy-vs-shape-dependent audit split.
repro         code public; not reproduced by us
conflicts     Takes the opposite position to LIT-A-DET-01 on whether invariant kernels are needed; MoE not covered by the emulator ‡; NVIDIA only; sampling out of scope ‡.
read_by       Claude cloud session, 2026-12-12; sections 1–2 verbatim, results via summary
```

#### LIT-A-DET-15 — Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence

```text
id            LIT-A-DET-15
aspect        A-DET, A-KERN, D-ARCH (fixed-point)
title         Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence
authors       Sayed Amir Karim
venue         arXiv:2611.13730v1; DOI 10.5281/zenodo.23986737
date          first posted 2026-11-11 (paper header says 2026-11-05); v1 read
links         https://arxiv.org/abs/2611.13730 ; code https://github.com/pelloran-inc/tritify (Apache-2.0 ‡; commit to be fixed "at release")
evidence      preprint
claims        Leave floats entirely. Weights quantized once to balanced ternary with 12 trits (about 19 bits); activations requantized per tensor; i128 reference accumulators with an i64 fast path inside a proven range bound; RMSNorm via integer isqrt; GELU and softmax exp from integer lookup tables; top-k ties broken by index. Integer addition is associative, so SIMD and multithreaded reductions give identical bits. Each op has an integer forward and a float reference, with a gate reporting error, repeat-run determinism and SHA-256 of the output. Results: Qwen2.5-0.5B logits SHA-256 byte-identical between Apple M3 Max (NEON) and AMD EPYC 9454P (AVX-512), 509/512 argmax positions matching the float reference; a ternary GEMM bit-identical between M3 Max Metal and CPU; a 106.9B-parameter model split over three machines bit-identical to a single-host reference. Cost: "on general-purpose CPUs and GPUs the integer path is not a throughput win"; Qwen2.5-0.5B forward at seq 512 takes 11.4 s with SIMD and threads.
value_to_us   The only source with a Metal result: an integer GEMM shader bit-identical to the CPU on Apple Silicon. It is the published form of what our fixed-point crates (`om-fixed`, Q32.31 regulator, CORDIC) assume, and it is honest about the limits: whole-model GPU bit identity is "not yet", and full prefill vs incremental decode changed the integer output ‡ because per-tensor dynamic scales depend on the schedule. Exact arithmetic does not remove schedule dependence if a scale is data-dependent.
disposition   challenger arm — an exact-integer reference oracle (slow, portable, hash-comparable across tiers T-M1 / T-MAC / T-CUDA) beside the float oracle; idea only as a production path because the paper reports no speed parity.
repro         code public; not reproduced by us
conflicts     Agreement with float is within tolerance, not bitwise (3 of 512 argmax differ at near-ties). LIT-A-DET-16 claims bit-for-bit BF16 reconstruction in integers, a stronger fidelity claim.
read_by       Claude cloud session, 2026-12-12; first ~40k characters verbatim, later sections via summary
```

#### LIT-A-DET-16 — BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts

```text
id            LIT-A-DET-16
aspect        A-DET, C-HAR (receipts)
title         BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts
authors       Yu Mao
venue         arXiv:2612.14014v1
date          first posted 2026-12-08; v1 abstract page read (full text NOT read: fetch was rate limited)
links         https://arxiv.org/abs/2612.14014 ; code https://github.com/mynotwo/bitexact-llm (commit unknown)
evidence      preprint
claims        (abstract only) BF16 weights decomposed bit for bit into three signed 8-bit integer limbs plus a sparse residual; projections and nonlinearities in overflow-checked fixed-point and integer arithmetic; deterministic integer Gumbel-max sampling. "0-bit logit and token divergence across H100 Triton, H100 cuBLAS, and x86_64 CPU verification" on seven Llama and Qwen checkpoints; mean logit error 137× to 5,015× closer to FP32 than standard BF16 with 100.0% top-1 agreement; eager decode 2.57–7.14 tok/s on H100. Receipts of about 2.5–3.7 KB: optional Ed25519 signature over an RFC 6962 SHA-256 Merkle root of per-token int64 logit digests; per-layer trace commitments with O(log L) bisection; a hash-chained append-only ledger.
value_to_us   Two things, both pending a full read. Integer sampling (Gumbel-max in integers) closes the last float in a deterministic sampler. The receipt design (Merkle root of per-token logit digests, layer commitments, bisection to the first diverging layer) is a concrete shape for G-DET's "byte-identical receipts" and for locating a divergence instead of only detecting one.
disposition   idea only — pending full read; throughput in single-digit tok/s rules it out as a serving path on the stated evidence.
repro         code public; not reproduced by us
conflicts     Says batch-invariant float kernels only pin schedules within one GPU family (consistent with LIT-A-DET-09, -10). Whether batch size, KV-cache and prefill/decode invariance were tested: unknown.
read_by       Claude cloud session, 2026-12-12; abstract only
```

#### LIT-A-DET-17 — EigenAI: Deterministic Inference, Verifiable Results

```text
id            LIT-A-DET-17
aspect        A-DET
title         EigenAI: Deterministic Inference, Verifiable Results
authors       David Ribeiro Alves, Vishnu Patankar, Matheus Pereira, Jamie Stephens, Nima Vaziri, Sreeram Kannan
venue         arXiv:2602.00182v1
date          first posted 2026-01-30; v1 read
links         https://arxiv.org/abs/2602.00182 ; code unknown
evidence      technical report (platform paper from the operator)
claims        "Bit-exact reproducibility on fixed GPU architectures using custom kernels, version-pinned drivers, and canonical reduction orders." Built on llama.cpp ‡ with quantized kernels, no float atomics, fixed thread order and a custom GEMM with a warp-level binary-tree reduction ‡. Across 10,000 runs on two H100 nodes all hashes matched; match rate 100% for same architecture, 0% for A100 vs H100 ‡; deterministic kernels keep 95–98% of cuBLAS throughput ‡. Verification is byte equality of outputs with a committee re-executing inside TEEs.
value_to_us   A second shipping-style system built on a C++ engine (llama.cpp), claiming near-stock speed for same-architecture bit identity. Its admission that A100 vs H100 never match is the practical boundary: same-architecture identity is engineering, cross-architecture identity needs one of the A-DET.4 routes.
disposition   baseline (weak) — claims are from the operator, code is not public, and batch-size coverage in the evaluation is unclear from what was read.
repro         code not found; not reproduced by us
conflicts     The 95–98% throughput figure ‡ is far better than the invariant-kernel costs in LIT-A-DET-06 and -08; it was read only through a summary and the setup (llama.cpp, quantized) differs.
read_by       Claude cloud session, 2026-12-12; sections 1–3 verbatim, evaluation via summary
```

#### LIT-A-DET-18 — Verde: Verification via Refereed Delegation for Machine Learning Programs

```text
id            LIT-A-DET-18
aspect        A-DET, C-HAR (dispute and replay)
title         Verde: Verification via Refereed Delegation for Machine Learning Programs
authors       Arasu Arun, Adam St. Arnaud, Alexey Titov, Brian Wilcox, Viktor Kolobarić, Marc Brinkmann, Oguzhan Ersoy, Ben Fielding, Joseph Bonneau
venue         arXiv:2502.19405v1
date          first posted 2025-02-26; v1 read
links         https://arxiv.org/abs/2502.19405 ; code https://github.com/gensyn-ai/repop-demo (demo of RepOps; commit unknown)
evidence      preprint
claims        RepOps: reproducible operators that fix the order of floating-point operations across hardware, e.g. matmul with the outer loops parallel and the k reduction strictly sequential; FP32 only; single GPU per setup. Overhead vs PyTorch+cuDNN: Llama-1B inference 58% on an A100 40 GB and 218% on a T4; Llama-8B inference 98% on an A100 80 GB. Verde: two executors and a referee bisect checkpoints to the first diverging step, then to the first diverging operator in a Merkle tree of graph-node hashes; re-execution cost under 6% with 20 checkpoints.
value_to_us   The oldest and simplest cross-hardware rule: sequential reduction in a fixed order is reproducible anywhere IEEE-754 is honored, at a real cost. It is what a CPU reference executor does. The bisection protocol over hashed checkpoints is the same idea as LIT-A-DET-16's layer commitments and fits replay from receipts (G-HAR-2, G-DET).
disposition   idea only — bisection over hashed state for divergence localization; RepOps as a description of the oracle, not a serving path.
repro         demo code public; not reproduced by us
conflicts     Its matmul overhead figures disagree between sections (under 30%, 30–60%, 60–70%). LIT-A-DET-13 shows tensor cores do not honor the IEEE assumption RepOps relies on.
read_by       Claude cloud session, 2026-12-12; HTML read in full
```

### A-DET.5 Exact verify paths (lesson L13)

#### LIT-A-DET-19 — Vega-Fafnir: Is Greedy Decoding the Same Decoding?

```text
id            LIT-A-DET-19
aspect        A-DET, A-SPEC
title         Vega-Fafnir: Is Greedy Decoding the Same Decoding? Where Rounding Noise in Speculative Verification Comes From and What Removing It Costs
authors       Mohammed Nayeem Khan, Navin Kumar R
venue         arXiv:2611.27554v1
date          first posted 2026-11-23 (PDF cover says 2026-11-19); v1 read
links         https://arxiv.org/abs/2611.27554 ; code unknown
evidence      preprint
claims        On Qwen3-0.6B in bf16 (128 new tokens, GSM8K and ARC prompts, one RTX 4090, PyTorch 2.11, custom Python loop), against a width-1 cached reference: a 4-token verification pass changes the greedy output on 60% of 150 prompts; padding changes 68%; batching four changes 69.3%. Pass width changes matmul shapes, hence rounding; cache entries written by a wide pass carry the same noise; widths 2 and 3 give identical logit rows, as do widths 4, 5 and 6, and none is bit-identical to width 1. Every first divergence has a top-1 minus top-2 margin of 0.375 or less; 39.2% of first divergences sit at exact bf16 logit ties, against 1.5% of all positions. Remedies: a margin gate that falls back to width 1 with a stale cache still differs on 58 of 100; rebuilding the generated cache with width-1 passes reaches 0 of 100 at 7.2 model passes per token; fixed-width decoding (every pass width 5, with filler tokens) reaches 0 of 100 at 0.75 passes per token. A rerun of the reference differs on 0 of 60.
value_to_us   This is lesson L13 measured by someone else: our S1V verify failed its tolerance gate on "exact or one-ULP bf16 ties" alone. The paper adds three things. It locates the cause in pass width (kernel shape), confirms that a wide-written cache is contaminated so repair must rewrite state and not just the token, and shows the cheapest exact remedy is to make decode and verify the SAME shape rather than to make verify agree with a width-1 decode. That is the row-invariant-kernel requirement G-INF-3 already states, with a second route (fixed width) beside it.
disposition   challenger arm — for PR-SPEC-1: (a) row-invariant verify kernel, the current plan, against (b) fixed-width decode and verify with filler rows; adopt its measurement protocol (first-divergence margin, tie share, passes per token) for the G-INF-3 evidence.
repro         code not found; not reproduced by us
conflicts     One small model, one shared GPU, greedy only, prompt-lookup drafting only; the width-1 reference is "a convention". LIT-A-DET-07 claims a margin gate restores determinism; this paper shows a gate with a stale cache does not.
read_by       Claude cloud session, 2026-12-12; abstract and first ~40k characters of the PDF verbatim, two figures via summary
```

Value: the first paper to ask our exact question — whether speculative verification is the same computation as decoding — and to price each way of making it so.

#### LIT-A-DET-20 — Batch Speculative Decoding Done Right (later titled Correctness Forensics for Batch Speculative Decoding)

```text
id            LIT-A-DET-20
aspect        A-SPEC, A-DET
title         Batch Speculative Decoding Done Right (v3 HTML); arXiv listing for v3/v4: Correctness Forensics for Batch Speculative Decoding: Diagnosing the Ragged Tensor Problem
authors       Ranran Haoran Zhang, Soumik Dey, Ashirbad Mishra, Hansi Wu, Binbin Li, Rui Zhang
venue         arXiv:2510.22876 (v3 read; v4 exists)
date          first posted 2025-10-26; v3 2026-02-15 read; v4 2026-08-31
links         https://arxiv.org/abs/2510.22876 ; code https://github.com/eBay/spec_dec (commit unknown)
evidence      preprint
claims        When sequences in one batch accept different numbers of draft tokens the batch becomes ragged, which desynchronizes position ids, attention masks and KV cache; existing batch implementations violate output equivalence. An unpad–append–repad realignment with recomputed position ids (EqSpec) and same-length grouping (EXSpec) reach about 95% exact match with standard decoding and up to 3× throughput at batch 8; alignment overhead is 39.4% of computation at batch 8. The remaining ~5% is attributed to floating-point non-determinism and argmax tie-breaking ‡. A100 80GB, PyTorch 2.7, greedy.
value_to_us   Two separate failure classes for batched speculation: bookkeeping bugs (positions, masks, KV alignment) and numeric ties. Our G-INF-3 must exclude both, and 95% is the level a careful implementation reaches when it fixes only the first.
disposition   baseline — the state of non-bitwise "lossless" batch speculation; its invariants are a checklist for the rollback path.
repro         code public; not reproduced by us
conflicts     Calls 95% exact match "decoding-equivalence"; LIT-A-DET-19 and our G-INF-3 require 100% bitwise.
read_by       Claude cloud session, 2026-12-12; v3 HTML first part verbatim, tables partly via summary
```

#### LIT-A-DET-21 — VeriCache: Turning Lossy KV Cache into Lossless LLM Inference

```text
id            LIT-A-DET-21
aspect        A-PREFIX, A-SPEC, A-DET
title         VeriCache: Turning Lossy KV Cache into Lossless LLM Inference
authors       Jiayi Yao, Samuel Shen, Kuntai Du, Shaoting Feng, Dongjoo Seo, Rui Zhang, Yuyang Huang, Yuhan Liu, Shan Lu, Junchen Jiang
venue         arXiv:2605.17613v1
date          first posted 2026-05-17; v1 read
links         https://arxiv.org/abs/2605.17613 ; code unknown
evidence      preprint
claims        Draft with a compressed KV cache (token dropping or quantization), verify with the full KV cache held in CPU memory, accept the longest matching prefix. "Up to 4X higher throughput than full-KV inference while producing identical outputs." A footnote defines "identical" as identical under greedy decoding "except for randomness caused by hardware"; residual KL under 0.01 nats is attributed to hardware nondeterminism ‡. Built on vLLM and LMCache ‡.
value_to_us   A compressed-KV drafter is a candidate for the SSD and compression tiers (A-PREFIX, A-SPEC). For A-DET the point is the footnote: a system can call itself lossless while its verify path is not bitwise equal to plain decoding. Under G-INF-3 that claim would not pass.
disposition   idea only — belongs to A-PREFIX / A-SPEC deepdives; here it is evidence that published "lossless" claims carve out numeric noise.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-19 shows the carved-out noise changes outputs on a majority of prompts in its setup.
read_by       Claude cloud session, 2026-12-12; first sections verbatim, evaluation via summary
```

### A-DET.6 Verification without bit identity

#### LIT-A-DET-22 — DiFR: Inference Verification Despite Nondeterminism

```text
id            LIT-A-DET-22
aspect        A-DET
title         DiFR: Inference Verification Despite Nondeterminism
authors       Adam Karvonen, Daniel Reuter, Roy Rinberg, Luke Marks, Adrià Garriga-Alonso, Keri Warr
venue         arXiv:2511.20621v1; poster at the Second Workshop on Technical AI Governance Research, ICML 2026 (workshop, not main conference)
date          first posted 2025-11-25; v1 read
links         https://arxiv.org/abs/2511.20621 ; code https://github.com/adamkarvonen/difr (commit unknown)
evidence      preprint (workshop poster)
claims        When outputs cannot be bitwise reproduced, verify statistically. Token-DiFR: share a sampling seed, recompute the token as the argmax over Gumbel-noised logits, score the claimed token by a clipped logit margin ‡; over 98% of tokens match exactly between honest provider and verifier across hardware. Detects 4-bit quantization with AUC > 0.999 within 300 output tokens. Activation-DiFR: send a seeded random projection of activations; detects 4-bit quantization with AUC > 0.999 using 2 output tokens at 25–75% less communication than prior methods. Hardware H200 and A100, vLLM, Llama-3.1-8B and Qwen3 models.
value_to_us   The fallback for comparisons where bitwise equality is out of reach by design, e.g. the same plan on T-M1 Metal and on T-CUDA. It gives a calibrated "same model, same config" test with a known false-positive rate instead of an ad hoc tolerance, which is what a non-bitwise parity criterion in I8 would need.
disposition   idea only — candidate cross-tier parity statistic where the I8 criterion is "stated tolerance" rather than bitwise.
repro         code public; not reproduced by us
conflicts     Accepts nondeterminism as given; LIT-A-DET-12, -15, -16 aim to remove it. The paper's own exact-match figure differs between sections (98% vs 95% ‡).
read_by       Claude cloud session, 2026-12-12; first sections verbatim, method detail via summary
```

### A-DET.7 Replay above the engine

#### LIT-A-DET-23 — AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking

```text
id            LIT-A-DET-23
aspect        A-DET, A-SCHED, C-HAR (benchmark method for PR-INF-1)
title         AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking
authors       Zaifeng Pan, Michael Wang, Chris Wu, Xinwei Qiang, Zhengding Hu, Zhongkai Yu, Yufei Ding
venue         arXiv:2609.32283v1 ("Preprint. Under review.")
date          first posted 2026-09-26; v1 read
links         https://arxiv.org/abs/2609.32283 ; code unknown
evidence      preprint
claims        In agent workloads one changed token changes later prompts, tool calls and turn counts, so greedy decoding and length-only replay do not make serving benchmarks comparable. Record a trace (dependency graph, input and output token ids, optional MoE expert ids, tool durations) and at each output position commit the recorded token while still running the forward pass and sampler; replay MoE routing and tool durations too. On Qwen3.6-35B-A3B with vLLM, 50 runs: greedy output-token CV 43.38% (Astropy) and 103.49% (SymPy); cumulative-time CV falls from 25.58% to 0.66% and from 114.93% to 1.30% under token-and-tool replay. Length-only replay misstates MoE expert load (top 32 experts get 77.7% of prefill assignments vs 13.8% under token-wise replay).
value_to_us   A method for PR-INF-1 and PR-SYS-1: compare engines on identical token trajectories so a throughput difference is the engine's and not a different conversation. It is also teacher-forced execution, which is how a recorded run can be re-executed on another tier for parity. Our scheduler already fixes seeds before a plan is submitted, so adding a "commit recorded token" mode is a small step.
disposition   adopt (method) — token-wise trace replay as the benchmark protocol for engine comparisons; no code to take.
repro         code not found; not reproduced by us
conflicts     Authors note it cannot show that quantization or approximate KV compression preserves quality, and speculative decoding is not covered.
read_by       Claude cloud session, 2026-12-12; PDF verbatim to page 14, remainder via summary
```

#### LIT-A-DET-24 — Chronicle: Cut-Point Replay for Regression Testing of LLM Agents

```text
id            LIT-A-DET-24
aspect        C-HAR, A-DET
title         Chronicle: Cut-Point Replay for Regression Testing of LLM Agents
authors       Tisha Chawla, Susheem Koul
venue         arXiv:2609.20625v1
date          first posted 2026-09-17; v1 read
links         https://arxiv.org/abs/2609.20625 ; code https://github.com/theagentplane/chronicle (commit unknown)
evidence      preprint
claims        Record every boundary crossing (model call, tool call, routing decision) as an immutable envelope with input, output and drift metadata; replay fully from the record, or stub some boundaries and run others live with new code ("cut-point replay"). Recording overhead median 23 µs per crossing; full replay 0 divergences over 20 repetitions with 0 model calls. On 6 curated incidents cut-point tests fail the unguarded code 6/6 and pass the fix, where full-stub replay passes the fix 0/6; kills 51 of 192 mutants vs 0. Limits: streaming recorded only assembled, parallel tool calls not captured, envelopes capture interface and not side effects, benchmark small and self-built with a simulated deterministic model.
value_to_us   Replay by recording is the complement of a deterministic engine: it makes the harness replayable even against a model that is not. For G-HAR-2 the cut-point idea matters — replay must be able to hold the model fixed and run changed harness code live, or it cannot test a fix.
disposition   idea only — forwarded to the C-HAR deepdive; relevant here because an engine that IS deterministic lets the model boundary be re-executed instead of stubbed.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session, 2026-12-12; PDF read to the reference list
```

#### LIT-A-DET-25 — Replay Fidelity in LLM Agent Evaluation: Randomness, Hidden State, and Test Oracles in AppWorld

```text
id            LIT-A-DET-25
aspect        C-HAR, A-DET
title         Replay Fidelity in LLM Agent Evaluation: Randomness, Hidden State, and Test Oracles in AppWorld
authors       You Liu, Quanchao Lu
venue         arXiv:2611.11216v1
date          first posted 2026-11-10; v1 read
links         https://arxiv.org/abs/2611.11216 ; code unknown
evidence      preprint
claims        Replaying 71 archived failed agent runs in fresh environments: with one seed set at start, 42 of 71 (59.2%) reproduce outputs, database state and verdict; re-seeding before every recorded interaction raises that to 68 of 71 (95.8%). The gap is 26 cases, shrinking to 4 if only state and verdict are compared and to 0 on verdict alone. Running the test oracle before exporting state would itself change admission (42 → 35).
value_to_us   Replay fidelity is a function of what is compared (outputs, state, verdict) and of where randomness is re-seeded. Our seed derivation is per (request, sequence, step), which is the per-interaction control this paper finds necessary. It also warns that the checker can perturb the state it checks.
disposition   idea only — forwarded to C-HAR for G-HAR-2 (define what replay must match: typed decisions and deliverable hashes, as the plan already says).
repro         code not found; not reproduced by us
conflicts     One old environment version and one harness; one section of the PDF text is garbled and its figures were not used.
read_by       Claude cloud session, 2026-12-12; PDF read to the reference list
```

### A-DET.8 Context and dissent

#### LIT-A-DET-26 — Stochastic CHAOS: Why Deterministic Inference Kills, and Distributional Variability Is the Heartbeat of Artificial Cognition

```text
id            LIT-A-DET-26
aspect        A-DET
title         Stochastic CHAOS: Why Deterministic Inference Kills, and Distributional Variability Is the Heartbeat of Artificial Cognition
authors       Tanmay Joshi, Shourya Aggarwal, Anusa Saha, Aadi Pandey, Shreyash Dhoot, Vighnesh Rai, Amitava Das, Raxit Goswami, Aman Chadha, Vinija Jain
venue         arXiv:2601.07239 (v2 exists; version of the PDF read not confirmed)
date          first posted 2026-01-12; v2 2026-10-11
links         https://arxiv.org/abs/2601.07239 ; code unknown
evidence      preprint
claims        Argues against deterministic (greedy, temperature-0) inference as a default for deployment and evaluation: it collapses the output distribution to one completion, encourages benchmark memorization, suppresses exploration-dependent abilities and hides rare unsafe behavior. Evidence: on GLUE variants across 17 models, stochastic decoding with 10 samples is reported more robust than deterministic decoding (e.g. LLaMA-3 8B 0.89–0.96 vs 0.74–0.79 ‡). The paper grants that deterministic modes "remain indispensable for debugging, regression testing, and exact on-policy RL."
value_to_us   The dissent is aimed at greedy decoding, not at reproducible engines. It supports a distinction our design already makes: determinism is a property of the engine (same plan and seed give the same bits), not a choice of decoding policy. Seeded sampling keeps the distribution and stays replayable.
disposition   reject as design guidance for the engine — its target is a decoding default; noted so the preprint can answer it.
repro         code not found; not reproduced by us
conflicts     Opposes the framing of LIT-A-DET-01; the comparison confounds decoding mode with multi-sample aggregation (observation from the read, not the paper's statement).
read_by       Claude cloud session, 2026-12-12; first ~40k characters verbatim, evidence sections via summary
```

#### LIT-A-DET-27 — Why Your Apple Silicon LLM Isn't Reproducible: The MLX Determinism Problem

```text
id            LIT-A-DET-27
aspect        A-DET, A-MLX
title         Why Your Apple Silicon LLM Isn't Reproducible: The MLX Determinism Problem
authors       Aditya Karnam Gururaj Rao
venue         Level Up Coding (Medium) blog post; originally published on the author's site
date          2025-09-14 (page metadata 2025-09-16); read 2026-12-12
links         https://levelup.gitconnected.com/why-your-apple-silicon-llm-isnt-reproducible-the-mlx-determinism-problem-869305430401 ; code unknown
evidence      technical report (blog post, informal measurements)
claims        Tests whether the batch-variance finding of LIT-A-DET-01 holds on Apple Silicon. An MLX matmul of one row alone vs the same row inside a 2048×4096 batch differs by about 1449 (units and input scale not given) on an M2 MacBook Pro, growing with matrix size; NumPy on CPU differs by 0.00. Ollama on an M1: a Q4_K_M model gave 1 unique response out of 100 under 100 concurrent requests, while an fp16 model was not deterministic. The author's explanation that integer quantization removes the problem is asserted, not tested.
value_to_us   The only public measurement found of batch variance in MLX on Metal. It is weak evidence (no input scale, no run-to-run counts), but it agrees with the engine's own position that MLX kernels cannot be assumed batch-invariant and that invariance on Metal has to be established kernel by kernel with our own gates.
disposition   idea only — motivates measuring; not citable as a result.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-14 finds integer de-quantization kernels are where true races live on CUDA, the opposite of this post's "quantized is deterministic" inference (different stack, so not a direct contradiction).
read_by       Claude cloud session, 2026-12-12; page read in full
```

#### LIT-A-DET-28 — SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors

```text
id            LIT-A-DET-28
aspect        A-DET, A-KERN, A-SCHED
title         SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors
authors       Yifei Wang, Jianxing Qin, Hancheng Ye, Qinsi Wang, Tingjun Chen, Hai Li, Danyang Zhuo, Yiran Chen
venue         arXiv:2612.11575v1 (cs.DC)
date          first posted 2026-12-07; v1 read at abstract level
links         https://arxiv.org/abs/2612.11575 ; code https://github.com/Afterglow231/SamePath (announced, "will be released")
evidence      preprint
claims        One invariant enforced at every layer of the serving stack: each output value is computed by the same arithmetic operations in the same order, however its request is batched, scheduled or parallelized (scheduling, speculative decoding, parallelism, kernels, compilers, instruction sets). Three tiers trust progressively fewer hardware operations (Family: Hopper and Blackwell; Cross: four NVIDIA generations; XV: NVIDIA with AMD). BF16, eight GPU types, four models: 60-81% of default throughput within a family, up to 55% across vendors; up to 2.6x (Family) and 2.0x (XV) SGLang's same-GPU deterministic mode.
value_to_us   The nearest published system to G-BATCH (ONE_MIND §3.4.1.2): its invariant is our per-row-order rule, stated for the whole stack, and it reports the price of holding it with a ragged scheduler and speculation on. Its 60-81% within-family figure is the published reference for what a row-invariant pass may cost against stock kernels; PR-BATCH-2's 0.5 kill line sits below it. Same Vosti group (Qin, Zhuo; LIT-A-DET-10).
disposition   adopt (the invariant as stated) — read the full text for its matmul and attention tiling before K-LIN-7 is built; no Apple Silicon result.
repro         code announced, not yet public on read; not reproduced by us
conflicts     None read yet (abstract only). Its cross-vendor tier trusts fewer hardware operations, the direction LIT-A-DET-12 takes.
read_by       Claude cloud session, 2026-12-18; abstract page only
```

#### LIT-A-DET-29 — Different Parallelism, Same Bits: Bitwise-Consistent LLM Reinforcement Learning with Unimatch

```text
id            LIT-A-DET-29
aspect        A-DET, A-KERN
title         Different Parallelism, Same Bits: Bitwise-Consistent LLM Reinforcement Learning with Unimatch
authors       Honglin Zhu, Tong Xin, Jingsheng Yan, Yingming Mao, Jiaping Cao, Yongguang Lin, Mingkai Dong, Wenxi Zhu, Haibo Chen
venue         arXiv:2611.37869v1 (cs.DC)
date          first posted 2026-11-27; v1 read at abstract level
links         https://arxiv.org/abs/2611.37869 ; code unknown
evidence      preprint
claims        What conflicts with bitwise consistency is not parallelism but the non-associative reductions inside it. Two techniques remove them: structural elimination (split the work so each unit computes complete outputs, and the reduction becomes a gather with no addition) and arithmetic elimination (do the reduction in integer addition, which is associative). Rollout and trainer return bitwise-identical results under their own configurations at 0.98-1.04x the unmodified engines' step time; forcing one agreed order instead costs up to 91% of training throughput. Qwen3-30B-A3B RL: unmodified engines collapse in 300 steps, Unimatch keeps improving.
value_to_us   Names the two levers a row-invariant Metal kernel has. K-LIN-3 (`rt_qmv_rows`) already uses structural elimination along rows (each row's dot products are complete in one simdgroup, never split across a batch dimension); K-LIN-7 must keep it along K too (no split-K whose split count depends on T). Arithmetic elimination is the owner's fixed-point line (ONE_MIND §3.7, D-2) seen from the systems side: an integer accumulation would make the reduction order free, so the kernel could tile however it is fastest.
disposition   adopt (the two levers as the design vocabulary for K-LIN-7 and M4); challenger arm — an integer-accumulate variant of K-LIN-7, judged by the same bit test and timing.
repro         code not found; not reproduced by us
conflicts     Its near-stock cost is for cross-GPU parallelism; per-kernel batch invariance on one device (LIT-A-DET-08, -09) reports larger costs, so the figure does not transfer to K-LIN-7.
read_by       Claude cloud session, 2026-12-18; abstract page only
```

---

## A-ADAPT — Model identification and adaptation

Scope (ONE_MIND.md §4.0.1): architecture discovery at load, per-model kernel and policy selection. Source component: engine `src/rt/discover.rs` (Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524`, intake record IR-A-ADAPT-01). This aspect also bears on `crates/om-intel` (AtomaIntelligence, ONE_MIND.md §3.4.4), which is new code with no source component.

### A-ADAPT.0 Search record (intake stage I5)

| Field | Value |
|---|---|
| Read by | Claude (cloud session), 2026-12-12 and 2026-12-13 |
| Date window | First posted 2024-05 to 2026-12, plus current vendor and project documentation |
| Sources searched | arXiv (via web search), GitHub (ggml-org/llama.cpp, ggerganov/ggml, huggingface/safetensors, ml-explore/mlx-lm), docs.vllm.ai, vllm.ai blog, pytorch.org blog, docs.ollama.com, Apple developer documentation, MLX documentation, DeepWiki |
| Query terms | LLM inference engine automatic configuration tuning; online adaptive serving parameters; hardware-aware inference configuration selection; GGUF metadata architecture keys; MLX wired limit recommended working set; vLLM model resolution architecture registry; llama.cpp `--fit` automatic GPU layers context; Ollama context length VRAM; mlx-lm model loading `model_type`; safetensors header format; hybrid Mamba-Transformer serving state memory; LLM serving performance prediction simulator |
| How each source was read | The session's network policy blocks direct fetches, so every page was read through a fetch service. For long pages that service returns the first ~40k characters verbatim and a machine summary of the rest. A fact that comes only from such a summary is marked **‡** and must be checked against the page or PDF before it is used in any decision or cited anywhere. |
| Fetch failures | Listed in A-ADAPT.5. No claim is taken from a page that was not read. |
| Not reproduced | Nothing in this section has been reproduced by us. `repro` says so in every block. |
| Overlap with other aspects | Scheduling of hybrid models is A-SCHED.7, prefix caching for them is A-PREFIX.4, unified-memory serving measurements are A-SCHED.8, and MLX and llama.cpp internals are A-MLX. Entries here are about how an engine learns what a model is, how it sizes itself to a machine, and how its parameters are chosen. |

### A-ADAPT.1 What this repository already holds (for comparison only)

Listed so each summary's `value_to_us` can be read against them. The first two are the source's; the rest are this repository's own records.

| Id | Finding | Label | Where |
|---|---|---|---|
| D-1 | The source's discovery reads one `config.json` and emits one record per layer (mixer kind, feed-forward kind, window, head geometry, rotary parameters, page sharing, recurrent state bytes). It selects nothing. | INHERITED | `sandbox/discover/src/rt/discover.rs` |
| D-2 | The audit of that file found 20 defects. The most common root is a missing or mistyped field read as a default: expert count, feed-forward-only layers, layer pattern, flags, element type, rotary type (findings D1 to D7, D9, D10). | MEASURED on the unchanged source by 11 probes | `evidence/intake/discover/AUDIT.txt` |
| D-3 | The source has no selection layer. Its drivers fix pool and scheduler values by hand in each example. | INHERITED | ONE_MIND.md §3.4.4 |
| D-4 | AtomaIntelligence resolves machine, model facts and operator statements into an activation by 19 rules. Memory values are exact arithmetic over the engine's fixed pools. No value is defaulted; a missing input answers a named hole. | DESIGNED; runs on two machines (R-006) | ONE_MIND.md §3.4.4, `crates/om-intel` |
| D-5 | On the 8 GB M1, Metal recommends a working set of 5,726,633,984 B and allocates no single buffer above 4,294,967,296 B. | MEASURED (R-006, L20) | ONE_MIND.md §9 |
| D-6 | A stepping recurrent sequence holds two state snapshots (L18). Sliding layers retain K/V they never read again: 70.3% of a sequence's K/V for Gemma 4 E4B at 32k (L19). | derived from the rules | ONE_MIND.md §3.4.4 |

### A-ADAPT.2 State of the frontier in one table

Required by I5: the current best published method and the best shipping implementation, as far as this search found.

| Question | Answer from the sources below | LIT ids |
|---|---|---|
| How does a shipping engine learn what a model is? | By name. A string in the checkpoint (`model_type`, `architectures`, `general.architecture`) selects a hand-written class or module; a name that is not registered is unsupported. The per-layer structure lives in that class, not in data the engine reads. | 01, 03, 04 |
| Best shipping implementation of automatic memory fit | llama.cpp `--fit`, on by default: it measures with dry-run allocations, reduces context first, then moves weights off the device, and leaves a fixed margin (1024 MiB per device). | 05, 06 |
| Other shipping practice for the same question | A table keyed by device memory alone (Ollama: three context tiers). On Apple Silicon, MLX exposes a wired limit bounded by Metal's recommended working set; its server is reported to wire that whole figure. | 07, 08, 09, 10 |
| Best published method for choosing engine parameters | Two routes. Search: offline black-box search over the engine's own flags, scored by load tests (Bayesian optimization in SCOOT, annealing then TPE in SLO-Guard), tens of engine runs per service and machine. Prediction: a model of the engine's step loop fed with model facts, hardware facts and a few coefficients measured on the machine, 6% to 9% error on NVIDIA GPUs (ServeCast, BLIS, Vidur). | 14 to 19 |
| How a serving engine holds a hybrid model's state | vLLM V1: one allocator for attention K/V and recurrent state, made to work by raising the attention block size until both kinds have the same page size. Two-pool designs are the published alternative. | 11, 12, 13 |
| Placement by measured cost on one device | Profile each unique matrix shape on each backend, then solve a knapsack under the device-visible memory budget. | 20 |
| Agents that adapt an engine to a new model or accelerator | Development-time coding agents that accept a change only when layer checks and reference-logit agreement pass. 9 of 12 tasks at best. | 22, 23 |
| Automatic configuration from Apple device facts (recommended working set, largest buffer) | **Nothing published found.** Vendor definitions and issue reports only. | 08, 09, 10 |

### A-ADAPT.3 Summaries

#### Reading the model: what a checkpoint states, and how engines identify an architecture

```text
id            LIT-A-ADAPT-01
aspect        A-ADAPT
title         GGUF (file format specification, ggml docs/gguf.md; the page's own heading was not recorded)
authors       ggml project (no author list on the page)
venue         ggml repository documentation; format version 3
date          document date unknown; read at commit 9c2adc4962a3a5d259f10db2171e0df5c83e4b05, copy retrieved 2026-10-27
links         https://github.com/ggerganov/ggml/blob/9c2adc4962a3a5d259f10db2171e0df5c83e4b05/docs/gguf.md
evidence      technical report (format specification)
claims        One file holds a header (magic "GGUF", version, tensor count, key-value count), typed
              key-value metadata, tensor descriptions and tensor data; little-endian by default;
              alignment from general.alignment (assume 32 if absent). general.architecture is required
              and is lowercase ASCII [a-z0-9]+; it names the architecture. Hyperparameters are typed keys
              under the architecture name: [llm].context_length, embedding_length, block_count,
              feed_forward_length (uint64), attention.head_count, attention.head_count_kv,
              attention.key_length, attention.value_length, rope.dimension_count, rope.freq_base
              (float32), rope.scaling.type ("none", "linear", "yarn"), expert_count, expert_used_count,
              ssm.conv_kernel, ssm.inner_size, ssm.state_size, ssm.time_step_rank. Each architecture
              section lists its keys and says "Each key specified *must* be present." The tokenizer
              (tokenizer.ggml.model, tokens, scores, token_type, merges, special-token ids) and the chat
              template (tokenizer.chat_template) are stored in the same file.
value_to_us   om-discover, stages I2 and I7. The format states as a rule what the audit of our source
              arrived at by probes (D-2): a hyperparameter is a typed key that must be present, not a
              field read with a default. Two properties the directory format our source reads lacks:
              every value has a declared type (a mistyped expert count cannot parse), and the tokenizer
              and chat template travel with the weights, so one fingerprint covers model and tokenizer
              (bears on H-TOKENIZER-01 and on the drafter-identity rule designed in §3.4.4). What it
              does not give: a per-layer pattern. As read, the keys describe one uniform block type per
              architecture, so a hybrid model's layer order still lives in engine code keyed by the
              architecture name.
disposition   idea only: adopt the rule (required, typed keys), not the format. A GGUF reader would be
              a second front end producing the same typed description; not planned.
repro         n/a (specification)
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-02
aspect        A-ADAPT
title         safetensors README (README.md of huggingface/safetensors, main branch)
authors       Hugging Face (no author list on the page)
venue         project documentation
date          document date unknown; copy retrieved 2026-12-04
links         https://raw.githubusercontent.com/huggingface/safetensors/main/README.md
evidence      technical report (format description)
claims        File layout: 8 bytes N, "an unsigned little-endian 64-bit integer, containing the size of
              the header"; then N bytes of UTF-8 JSON; then the byte buffer. The header "MUST begin with
              a `{` character (0x7B)" and may be padded with trailing spaces. Each tensor entry has
              "dtype", "shape" and "data_offsets": [BEGIN, END], relative to the byte buffer, END one
              past the last byte. A special key __metadata__ holds a string-to-string map only.
              Stated rules: header size limit 100MB; "Duplicate keys are disallowed. Not all parsers may
              respect this."; the byte buffer must be entirely indexed with no holes; tensors do not
              overlap; little-endian, row-major; empty tensors and rank-0 scalars allowed. The README
              lists one dtype name as an example ("F16") and states no alignment rule for offsets.
value_to_us   om-discover weights side, stage I7 (audit findings D12 and D13). This is the reference
              for the header checks the refactor must make before it trusts a tensor name: the header is
              an object, its length is bounded, keys are unique, offsets tile the buffer exactly. The
              source accepts a non-object header as "no tensors" (D12). On identity (D13): the header
              alone gives names, element types, shapes and offsets, so a structure hash is cheap, but
              the README confirms nothing in the file is a content hash; identity over the weight bytes
              means reading the byte buffer.
disposition   adopt (as the reference for header validation in I7)
repro         n/a (format description)
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-03
aspect        A-ADAPT
title         Integration with Hugging Face
authors       vLLM project (no author named)
venue         vLLM documentation, "latest" developer preview (vLLM version not stated)
date          page dated 2026-05-21; copy retrieved 2026-11-16
links         https://docs.vllm.ai/en/latest/design/huggingface_integration/
evidence      technical report (project documentation)
claims        Steps from a model name or directory to a model class, as the page lists them for
              `vllm serve Qwen/Qwen2-7B`: (1) look for config.json, locally or in the Hugging Face
              cache, else download; (2) load it as a dictionary; (3) the model_type field picks the
              config class: vLLM's own if model_type is in its supported list, otherwise
              AutoConfig.from_pretrained, which falls back to the auto_map field and runs remote code
              only with --trust_remote_code; (4) vLLM applies historical patches to the config, mostly
              RoPE-related; (5) the architectures field picks the model class through vLLM's registry
              of architecture names. A name not in the registry means the architecture is not
              supported. The tokenizer is loaded with AutoTokenizer from the same model or from
              --tokenizer. Weights default to safetensors, falling back to PyTorch bin. The page names
              no architecture override and does not mention the chat template.
value_to_us   om-discover and om-intel, stages I3 and I6: this is the baseline for how the leading
              server identifies a model. It is dispatch by name to a hand-written class, fail closed
              at the granularity of a whole architecture. Our source refuses at the same point (its
              tests need "architectures" and "not a causal language model" in the message) but then
              describes the model layer by layer as data. Step (4) is independent evidence for audit
              finding D9: published configs are not reliable about position encoding, and the leading
              engine carries patches for it. The refactor records whether each rotary parameter was
              stated or supplied.
disposition   baseline (identification by registry)
repro         n/a (documentation)
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-04
aspect        A-ADAPT, A-MLX
title         Model Loading & Management (DeepWiki page for ml-explore/mlx-lm)
authors       DeepWiki (machine-generated third-party wiki; not mlx-lm documentation)
venue         deepwiki.com; cites mlx_lm/utils.py at commit dcbcf786
date          unknown; copy retrieved 2026-11-04
links         https://deepwiki.com/ml-explore/mlx-lm/2.1-model-loading-and-management
evidence      technical report (third-party description of code; weak)
claims        load() downloads the model if needed, loads weights, initializes the model and loads the
              tokenizer. _get_classes() "dynamically imports the model architecture based on the
              `model_type` field in the configuration"; MODEL_REMAPPING maps model type identifiers to
              canonical implementations. A model's sanitize() may rewrite weight keys before loading;
              sharded_load() uses model.safetensors.index.json. The page does not say what happens for
              an unknown model type, and does not describe how quantization settings in the config are
              applied.
value_to_us   om-discover, stage I2 (finding D14). In mlx-lm the per-family conventions our source
              copied (attention scale, position scheme, state layout) live in one Python module per
              model_type, not in the config. That is why the source needs a family table, and why a
              config field alone cannot settle them. The primary file was not read; this entry is a
              pointer, not evidence.
disposition   idea only (third-party; the primary source mlx_lm/utils.py is listed in A-ADAPT.5)
repro         n/a
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

#### Fitting to the machine: memory budgets and automatic sizing

```text
id            LIT-A-ADAPT-05
aspect        A-ADAPT
title         llama: automatically set parameters not set by the user in such a way that maximizes GPU utilization (ggml-org/llama.cpp pull request 16653)
authors       not shown in the text read (the description is first person; comments by JohannesGaessler, ggerganov and others)
venue         GitHub pull request; merge state not shown in the text read
date          unknown; copy retrieved 2026-09-27
links         https://github.com/ggml-org/llama.cpp/pull/16653
evidence      code only (pull request with description)
claims        Adds "automation for setting parameters in such a way that maximizes memory utilization
              when the full model cannot be fit." Chooses context size, GPU layers and tensor split.
              Flags: --fit [on|off], on by default; --fit-ctx, the smallest context it may set, default
              4096; --fit-margin, later renamed --fit-target, default 1024 MiB left free per device;
              default context 0, meaning the model's maximum. Order: "the code first tries reducing the
              context size and then starts moving weights from device memory to system memory"; for MoE
              models dense weights are kept on the device first. It measures instead of computing: "No
              actual device memory is being allocated when determining memory limits. Instead the new
              `no_alloc` flag is used to create dummy models and contexts." Cost: about 0.1 s in the
              simplest case, at most 6 dummy models and contexts for an MoE model. A value the user set
              is not changed: a manual context stays, and manual layers, split or overrides switch the
              allocation logic off. Stated limits: llama_params_fit is not thread safe; at most 1000
              layers; hybrid and recurrent models (Granite 4 H) were not yet tested at the time of the
              comment. Example log: context reduced from 65536 to 4096. Apple Silicon and unified
              memory are not mentioned.
value_to_us   om-intel, stages I3 and I6, and hole H-CALIB-01. This is the nearest shipping relative of
              AtomaIntelligence for memory. Three differences matter. (1) It measures by dry run where
              our rules AI-M1 to AI-M4 compute; ours can be exact only because the engine's pools are
              fixed at attach, and nothing of ours covers memory outside the pools. Its dry run is the
              published precedent for our Stage 2 measurement at attach. (2) Its margin is a constant
              (1024 MiB); ours is the operator's stated reserve, with no built-in number. (3) It yields
              to any value the user set, as ours does, but it silently lowers context to fit; ours
              refuses and reports the number that fits.
disposition   baseline (shipping automatic fit); idea for Stage 2 (measure at attach)
repro         code public; not run by us
conflicts     LIT-A-ADAPT-07 (table by device memory) is called inaccurate by LIT-A-ADAPT-06.
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-06
aspect        A-ADAPT
title         Automation for GPU layers, tensor split, tensor overrides, and context size (with MoE optimizations) (ggml-org/llama.cpp discussion 18049)
authors       JohannesGaessler (discussion author); one reply by wbste
venue         GitHub discussion
date          2025-12-15; reply dated 2026-01-03; copy retrieved 2026-09-24
links         https://github.com/ggml-org/llama.cpp/discussions/18049
evidence      technical report (maintainer's description with a benchmark table)
claims        Describes the merged feature of LIT-A-ADAPT-05. If the model fits as is, nothing changes.
              Otherwise: "It works by doing virtual test allocations and using those as feedback to
              iteratively reduce memory use until the model fits across all GPUs." The default
              --fit-target of 1024 MiB "would ideally leave ~4% of free VRAM on each GPU"; device
              memory use is about 85-90%. Time to fit: GPT OSS 120b mxfp4 on 4x RTX 4090 1.55 s, on
              1x RTX 4090 5.56 s; Qwen 3 Next BF16 on 1x RTX 4090 4.89 s, on six GPUs 20.39 s; time
              grows roughly linearly with the number of GPUs. Says it should work for any ggml backend
              "as long as it supports CPU + GPU hybrid inference and the memory breakdown is correct."
              Reports a bug for Qwen 3 Next where "the memory needed for the context is not accounted
              correctly so a full fit is done." Says Ollama and KoboldCpp "rely on rough heuristics and
              tend to be inaccurate." If the user sets layers, split or overrides, automatic fitting of
              the others is not supported. llama-bench does not support the fit flags.
value_to_us   om-intel, stage I6. Two points. The feature's correctness rests on the engine's memory
              breakdown being right, and the one reported failure is on a hybrid model, where memory for
              the context was miscounted. Recurrent state and per-kind K/V are exactly what our rules
              AI-M2, AI-M4 and AI-P3 count, and D-6 shows the source's own figure was one sequence high.
              Second, fitting costs 1.5 to 20 seconds of dry runs there; resolving an activation here is
              arithmetic. PR-AI-1 should record resolve time beside the result.
disposition   baseline (same feature as 05; the numbers are here)
repro         code public; not run by us
conflicts     LIT-A-ADAPT-07
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-07
aspect        A-ADAPT
title         Context length
authors       Ollama (no author named)
venue         Ollama documentation
date          unknown; read 2026-12-12
links         https://docs.ollama.com/context-length
evidence      technical report (product documentation)
claims        "Ollama defaults to the following context lengths based on VRAM": under 24 GiB, 4k;
              24 to 48 GiB, 32k; 48 GiB or more, 256k. Override with OLLAMA_CONTEXT_LENGTH or the app
              slider. Advice: use the model's maximum context and avoid offloading to CPU; check the
              split with `ollama ps`. No algorithm, free-memory measurement, margin or dry run is
              described, and the model's own shape does not enter the rule.
value_to_us   om-intel, stage I6: the shipping floor. The default is a table keyed by device memory
              only, so an 8 GB machine gets a 4k context whatever the model's K/V geometry is. The
              table and our arithmetic answer different questions: ours says how many sequences of a
              stated context fit; the table picks the context.
disposition   baseline (heuristic); reject as a method
repro         n/a
conflicts     LIT-A-ADAPT-06 calls this class of heuristic inaccurate.
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-08
aspect        A-ADAPT, A-MLX
title         recommendedMaxWorkingSetSize (MTLDevice instance property)
authors       Apple
venue         Apple developer documentation, Metal framework
date          document date unknown; retrieved 2026-12-09
links         https://developer.apple.com/tutorials/data/documentation/metal/mtldevice/recommendedmaxworkingsetsize.md
evidence      technical report (vendor documentation)
claims        "An approximation of how much memory, in bytes, this GPU device can allocate without
              affecting its runtime performance." Guidance: keep "the total memory footprint of its
              resources and heaps less than this threshold value." Declared as a UInt64 getter;
              available from macOS 10.12. The page states no formula and no relation to total memory
              or to the largest single buffer.
value_to_us   om-intel designed rule AI-M0 and owner question Q10. This is the definition of the number
              our Metal probe reads (D-5). The vendor calls it an approximation of a performance
              threshold. It is not described as a limit the system enforces, and not as a safe budget
              for one process. So AI-M0 may label the value probed and treat it as a ceiling, but the
              reserve kept below it has no vendor number and stays a measurement (H-CALIB-01).
disposition   adopt (as the definition of the probed working set)
repro         read on the M1 by our probe: 5,726,633,984 B (R-006). That is our measurement of the
              value, not a reproduction of a claim.
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-09
aspect        A-ADAPT, A-MLX
title         mlx.core.set_wired_limit
authors       MLX project (Apple)
venue         MLX documentation, version 0.32.5
date          unknown; copy retrieved 2026-12-12
links         https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html
evidence      technical report (project documentation). Only the version number was read verbatim;
              every claim below comes from the fetch service's summary of the page ‡
claims        set_wired_limit(limit: int) -> int sets "the total size in bytes of memory that will be
              kept resident" ‡, for memory MLX allocates ‡. Default 0 ‡. "Setting a wired limit larger
              than system wired limit is an error." ‡ The system limit is read from device_info() as
              max_recommended_working_set_size ‡. "This function is only useful on macOS 15.0 or
              higher." ‡ "The wired limit should remain strictly less than the total memory size." ‡
              The system limit can be raised with `sudo sysctl iogpu.wired_limit_mb` ‡. Returns the
              previous limit ‡. No recommended value is given ‡.
value_to_us   Phase 7 (MLX and Metal kernel intake) and AI-M0. If a kernel set runs on MLX, the wired
              limit is a process-wide setting that set would bring with it, bounded by the same number
              our probe reads. A plan that sizes pools from AI-M0 has to own that setting; two parties
              cannot both choose it.
disposition   idea only until the page is read verbatim; then baseline for the MLX kernel set
repro         n/a
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; summary only ‡
```

```text
id            LIT-A-ADAPT-10
aspect        A-ADAPT, A-MLX
title         mlx_lm.server causes macOS kernel panic (IOGPUMemory crash) due to unbounded memory growth (ml-explore/mlx-lm issue 883)
authors       issue reporter not shown in the text read; comments by Py528, Harperbot, yoyaku155, DXXS and angeloskath
venue         GitHub issue
date          issue date not shown; the panic log in it is stamped 2026-02-12; copy retrieved 2026-09-27
links         https://github.com/ml-explore/mlx-lm/issues/883
evidence      technical report (user reports; not a controlled measurement)
claims        Reporter: during an agentic coding session the K/V cache grew to about 58k tokens and
              macOS panicked ("completeMemory() prepare count underflow", IOGPUMemory.cpp:550) on a
              Mac Studio M3 Ultra, 96 GB, macOS 26.3, mlx-lm 0.30.6, Qwen3-Coder-30B-A3B 8-bit (about
              32 GB on disk). At the crash: wired memory 80.14 GB (83.5% of 96 GB), free 0.01 GB,
              memoryPressure false. The reporter says the server "starts by wiring ~75% of RAM via
              `mx.set_wired_limit(max_recommended_working_set_size)`" and proposes 50-60% or a setting.
              Other users report a similar panic on a 24 GB machine (27B 4-bit model, 64k context) and
              9 panics in 6 days on macOS 26.4 with a 122B MoE model. A maintainer (angeloskath) writes
              that "the panic is probably related to the wired limit being too high" and that a
              max-kv-size option "isn't necessarily the way to go".
value_to_us   AI-M0, Q10 and H-CALIB-01. Field evidence that a budget equal to the recommended working
              set, with K/V that grows without a bound, can take the machine down and not merely the
              process. Our engine bounds growth by construction: page_count is fixed at attach (AI-P2).
              The budget itself is the open part. Nobody in the thread gives a derivation for a safe
              fraction; the figures offered are 50 to 60% (reporter) and "too high" (maintainer). This
              is the reason AI-M0 must not turn the probed number into the budget without a measured
              reserve on the 8 GB M1.
disposition   idea only (issue reports); it sets a test for PR-AI-1: no run may wire memory beyond the
              plan's stated budget
repro         not reproduced by us, and not to be attempted on the owner's machine without the owner's say
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

#### Hybrid models inside a serving engine: one allocator for two kinds of state

```text
id            LIT-A-ADAPT-11
aspect        A-ADAPT (also A-SCHED, A-PREFIX)
title         Hybrid Models as First-Class Citizens in vLLM
authors       vLLM Team at IBM (byline; page metadata lists "bsterling")
venue         PyTorch blog
date          2025-11-05; copy retrieved 2026-12-12
links         https://pytorch.org/blog/hybrid-models-as-first-class-citizens-in-vllm/
evidence      technical report (project blog with benchmarks)
claims        Attention layers use a paged K/V cache in 16-token blocks, about 64 KiB per block; Mamba
              layers keep one fixed-size state per sequence, about 2.57 MiB, updated in place (both
              computed on NVIDIA-Nemotron-Nano-12B-v2). At 128k tokens the K/V cache is "nearly 200
              times larger" than the Mamba state. In V0 the Mamba state was allocated apart from K/V,
              one tensor per active sequence sized by max_num_seqs, a value users had to guess: too
              high risked out-of-memory, too low cut concurrency. V1 manages both with one allocator
              (KVCacheGroups sharing KVCacheTensors). Because all groups must share a page size, the
              attention block size is raised until it matches the Mamba page (672 tokens per attention
              block on that model) and Mamba pages are padded to match exactly; the post says testing
              "shows little impact." The block size the kernel sees was decoupled from the block size
              the cache manager uses. Results, vLLM 0.10.2 on H100, 32768-token random inputs, 128
              output tokens: V1 over V0 throughput 2% to 18% on Nemotron-Nano-12B-v2 and up to 91% on
              granite-4.0-h-tiny. Prefix caching for Mamba-2 hybrids is "currently in an experimental
              state." Models named: Qwen3-Next, Nemotron Nano 2, MiniMax-Text-01, Granite 4.0, Kimi
              Linear, and the sliding-window mixes Gemma 3, Llama 4 and gpt-oss.
value_to_us   om-intel rules AI-M2, AI-M4, AI-P3 and the K/V-to-state arm of PR-AI-1. V0's defect is the
              one AtomaIntelligence was built to remove: a state count the user must guess. V1 solves
              it by making state and K/V the same page size, which couples the attention block size to
              the state size (16 tokens becomes 672). Our engine keeps two pools, 16-token pages and
              whole-state snapshots, and the resolver computes both counts. That avoids the coupling
              and leaves the split between the pools to be chosen, which is what PR-AI-1 tests. The
              16-token block is also the shipping default our inherited AI-P1 matches (Q9).
disposition   baseline (design comparison for the two-pool layout)
repro         benchmark command published; not run by us
conflicts     LIT-A-ADAPT-13 reports 13.7% effective memory at peak for padded unified pools on another
              model, against this post's "little impact"
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-12
aspect        A-ADAPT (also A-SCHED)
title         Disaggregated Serving for Hybrid SSM Models in vLLM
authors       Nicolò Lucchesi, Zhanqiu Hu (Red Hat), and the vLLM team; acknowledgments to Thomas Parnell (IBM Research) and Roi Koren (NVIDIA)
venue         vLLM blog; feature available with vllm>=v0.20.0
date          2026-04-21; copy retrieved 2026-12-07
links         https://vllm.ai/blog/2026-04-21-hybrid-ssm-disagg
evidence      technical report (project blog)
claims        Attention K/V is [num_blocks, 2, block_size, num_kv_heads, head_dim]. Mamba state has two
              parts: convolution state (conv_dim, state_len), example (3072, 3) in bf16, and SSM state
              (num_heads, head_dim, state_size), example (32, 64, 128) in fp32. For SSM layers the block
              size is "effectively 1": each block is a full state snapshot. The hybrid memory allocator
              groups layers by type and raises the attention block size until its page exceeds the
              Mamba page, then pads Mamba rows. Example, NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 at TP=2:
              52 layers, 5 groups (4 Mamba, 1 attention), 6 shared tensors, attention block size 400
              after inflation. On Nemotron Super 120B (TP=4) the attention block size is 4224, and
              sending only the real state bytes "eliminates ~50 MB of unnecessary transfer per
              request." Evaluation on 8x H200: the disaggregated setup "Pareto-dominates the co-located
              baseline at higher batch sizes"; no throughput numbers are given; prefix caching was
              disabled. Limits stated: Mamba1 unsupported in the three-part convolution transfer;
              gated-delta (Qwen3.5+) only on the roadmap; interaction of speculative decoding with SSM
              state transfer "has not been extensively validated"; mixed block sizes between prefill
              and decode nodes unsupported with the hybrid allocator.
value_to_us   om-ir model description (I7) and rule AI-M2. Two facts for the refactor. First, a
              recurrent state is not one element type in the leading engine: convolution state is bf16
              and SSM state is fp32 in the same layer. Our source computes state bytes as elements
              times 4 throughout; om-ir carries elements, and AI-M2 multiplies them by one element
              size per kernel set. The byte layout of a state is therefore an engine convention, not a
              model fact: the typed description should carry elements per part, and a kernel set that
              stores the parts in different types needs a size per part. Second, page inflation grows
              with model size (400, 672, 4224 tokens), which is the cost the two-pool layout avoids.
              The limits list is also a map of what is still open in the best-resourced engine:
              gated-delta state and speculative decoding over recurrent state.
disposition   baseline (design comparison); idea for the state description in I7
repro         launch flags published; not run by us
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-13
aspect        A-ADAPT (also A-PREFIX)
title         Asymmetric Virtual Memory Paging for Hybrid Mamba-Transformer Inference
authors       An Xuan Nguyen (Codepawl, Ho Chi Minh City, Vietnam)
venue         arXiv:2605.22416v1; no venue named
date          not shown on the page (id implies May 2026); v1 read
links         https://arxiv.org/abs/2605.22416 ; code https://github.com/codepawl/cachepawl (commit unknown)
evidence      preprint (single author; allocator-level prototype in Python, no model is run)
claims        AVMP keeps attention K/V pages and SSM state blocks in two physically separate stores
              behind one virtual address space (a 32-bit handle with a pool tag, resolved by a page
              table). K/V pages are 16 tokens by default. An SSM state is one contiguous block per
              layer per sequence, and the paper says it "cannot be paged" because it has no token
              structure to evict. Capacity moves between the pools only inside the allocation-failure
              handler, through a three-state machine, when the other pool is more than 30% free and at
              least 1000 operations have passed since the last move; the batch moved is 128 pages by
              default. On an RTX 3060 12GB, over three synthetic workloads: 510 out-of-memory events
              against 552 for the best static split (half and half), a 7.6% reduction, and 1221.3 for
              a static 0.9 split of the SGLang style. Goodput against the best static split: 13.30x on
              short uniform requests (434.24 vs 32.65 req/s), 2.39x on mixed long, 1.83x on agentic
              bursts, 2.36x on a ShareGPT replay (578 vs 244 req/s); the author says the synthetic
              13.30x overstates the effect and the replay is the realistic figure. It cites a vLLM
              issue for padded unified pools leaving 13.7% effective memory at peak on
              Qwen3.5-4B-AWQ. Stated limits: the prototype reserves 9216 MiB against 5120 MiB for the
              static baselines (a 2x cost, because the backing tensors are oversized and nothing is
              physically moved), pure Python with no kernels, single GPU, a word-count proxy for
              tokens in the replay, and failure when both pools saturate.
value_to_us   om-intel rules AI-P2 and AI-P3 and the K/V-to-state arm of PR-AI-1. It describes the layout
              our engine already has, two stores of different grain, and adds the part ours lacks: the
              split can move while serving. Its static baselines show how much the split matters (552
              against 1221 failures between two fixed ratios). In our resolver the split is not a
              ratio: the snapshot count a set of running sequences needs is exact (two each, D-6), so
              the free quantity is only the spare snapshots kept as restore points. A moving split
              would need pools that can change size after attach, which the ABI does not allow today.
              The numbers are from an allocator simulation and say nothing about throughput on a
              model.
disposition   idea only (challenger candidate for the split arm of PR-AI-1, after a throughput kernel
              set exists)
repro         code public; not run by us
conflicts     LIT-A-ADAPT-11 reports "little impact" from padding state and K/V to one page size; this
              paper reports 13.7% effective memory for the same design on another model, from a
              third-party issue we have not read.
read_by       Claude (cloud session, via fetch service), 2026-12-13; first ~40k of 54k characters
              verbatim, including every number above
```

#### Choosing engine parameters by search

```text
id            LIT-A-ADAPT-14
aspect        A-ADAPT (also A-SCHED)
title         SCOOT: SLO-Oriented Performance Tuning for LLM Inference Engines
authors       Ke Cheng, Zhi Wang, Wen Hu, Tiannuo Yang, Jianguo Li, Sheng Zhang (order of the ACM reference format; the page header orders them differently)
venue         WWW '25 (ACM Web Conference 2025), DOI 10.1145/3696410.3714930; arXiv:2408.04323v2
date          first posted not shown (id implies Aug 2024); v2 read; conference 2025-04-28 to 05-02
links         https://arxiv.org/abs/2408.04323 ; code https://github.com/Ketonmi/SCOOT (commit unknown)
evidence      peer reviewed
claims        Tunes the flags of vLLM (and TensorRT-LLM) for one service: tensor-parallel, max-num-seqs,
              max-num-batched-tokens, block-size, scheduler-delay-factor, enable-chunked-prefill,
              enable-prefix-caching, disable-custom-all-reduce, use-v2-block-manager. Bayesian
              optimization with a Gaussian-process surrogate; a random forest learns the probability
              that a configuration is feasible, because some settings crash the engine ("hidden
              constraints"); known constraints prune the space (for example max-num-batched-tokens at
              least max-num-seqs). Budget 30 observations; each stress test runs "about 5 to 10
              minutes", so one service takes 2.5 to 5 hours on the service's own GPUs. Inputs: GPU
              count and type, the model, the service's request trace, the objective. Against the
              default configuration and three search baselines, with vLLM 0.4.2, LLaMA2-7B and 13B, on
              A10 24GB and A100 80GB (2 or 4 GPUs): up to 68.3% higher request throughput, up to 40.6%
              lower tail latency, up to 99.8% lower TTFT and 61.0% lower TPOT. A production table
              reports vLLM 0.5.5 throughput rising from 0.527 to 0.695 and 0.948 to 1.211 requests per
              second ‡. The authors note that "in rare situations, SCOOT failed to outperform certain
              baselines". An appendix says the method could apply to personal devices running
              llama.cpp, with no experiment ‡. No Apple Silicon, hybrid or MoE content.
value_to_us   om-intel, stage I6, and PR-AI-1. The peer-reviewed statement that an engine's defaults
              leave large factors unused, and that the flags worth searching are the ones our
              activation sets: running sequences, token budget, block size, chunked prefill, prefix
              cache. Block size is a tuned flag there; here page_tokens is inherited at 16 (AI-P1, Q9).
              Its crashes-as-hidden-constraints are what our refusals make explicit: a configuration
              that cannot fit is refused by AI-M3 and AI-M4 before anything is started. Its cost is the
              argument for resolving first and searching second: hours per service and machine.
disposition   baseline (the search method for the control arm of PR-AI-1); not usable before a
              throughput kernel set exists
repro         code public; not run by us
conflicts     LIT-A-ADAPT-15 finds structured search ties random search on best latency.
read_by       Claude (cloud session, via fetch service), 2026-12-12; first ~40k characters verbatim,
              remainder via summary (‡)
```

```text
id            LIT-A-ADAPT-15
aspect        A-ADAPT
title         SLO-Guard: Crash-Aware, Budget-Consistent Autotuning for SLO-Constrained LLM Serving
authors       Christian Lysenstøen (Inland Norway University of Applied Sciences; visiting student, University of California, Berkeley)
venue         arXiv:2604.17627v1; no venue named
date          "April 2026" on the page; v1 read
links         https://arxiv.org/abs/2604.17627 ; code github.com/Chrislysen/SLO-Guard ‡ (commit unknown)
evidence      preprint (single author; one model, one GPU)
claims        Two phases over eight vLLM settings (quantization, max_num_seqs, max_num_batched_tokens,
              gpu_memory_utilization, max_model_len, enforce_eager, enable_chunked_prefill,
              enable_prefix_caching): a feasible-first simulated annealing that records crashes, then
              a warm-started TPE sampler with crashes encoded as constraint violations. A repair pass
              fixes known incompatibilities and applies a memory guard, K_max(u), computed from GPU
              memory, model footprint and per-token K/V cost. GPU memory is read from the device; the
              model's footprint and K/V cost come from a per-model registry or a probe of the config.
              Qwen2-1.5B, vLLM 0.19, one A100 40GB, 5 seeds of 15 trials: both it and uniform random
              search reached 75 of 75 feasible trials with no crash, and best latency was tied (465.7
              vs 470.5 ms, p = 0.84). It differs in consistency: trials in the fast cluster 10.20 ±
              1.10 vs 7.40 ± 2.51 of 15 (p = 0.014), cross-seed standard deviation of best latency 2.26
              vs 10.00 ms. The author calls it "a method paper with narrow but replicated empirical
              validation" and lists the limits: one model, one GPU, five seeds, a fixed synthetic
              prompt, random search as the only full baseline, and a threshold chosen after seeing the
              data.
value_to_us   PR-AI-1 design. Two things. An honest negative result: on one small model and one GPU,
              random search finds as good a configuration as a structured search, so the control arm of
              PR-AI-1 needs a random-search row beside the grid, and results reported over seeds. And
              its memory guard is the published instance of our approach to feasibility: an arithmetic
              bound from device memory, weights and per-token K/V cost, applied before a run, with the
              model's numbers taken from its config. Ours is per layer and counts recurrent state;
              theirs is one K/V cost per token.
disposition   idea only (shapes the control arm of PR-AI-1)
repro         code reported public ‡; not run by us
conflicts     LIT-A-ADAPT-14 reports large gains from structured search; the setups differ (multi-GPU,
              larger models, older engine).
read_by       Claude (cloud session, via fetch service), 2026-12-12; first ~40k characters verbatim,
              reference list via summary (‡)
```

```text
id            LIT-A-ADAPT-16
aspect        A-ADAPT
title         ACSeL: Adaptive Configuration Search for Hardware-Constrained LLM Inference
authors       Bokun Wang, Hung-Yueh Chiang, Diana Marculescu (University of Texas at Austin)
venue         arXiv:2611.07570 (version unknown); no venue named
date          not shown (id implies Nov 2026)
links         https://arxiv.org/abs/2611.07570 ; no code link found ‡
evidence      preprint
claims        Jointly selects model size, batch size, a quantization algorithm and a layerwise
              mixed-precision recipe (up to three bands) under a memory limit and TTFT and TPOT limits.
              Quality is predicted by a proxy (RMQD, a KL divergence against a large oracle model's
              cached logits; Spearman -0.72 to -0.85 with benchmark accuracy on Qwen3 models). Latency
              comes from per-operator lookup tables corrected by a few-shot median calibration fitted
              on 30 measured configurations. A screening search keeps a Pareto front on a cheap
              estimate and runs the full check on the shortlist. Feasible within 10% tolerance: on an
              RTX A6000, 40.0% with uncalibrated latency and random search, 84.0% with calibration and
              the screening search; on a Jetson Thor, 13.3% and 64.0%. TPOT median error on the A6000
              with vLLM: 11.4% uncalibrated, 5.8% calibrated. One quality evaluation takes 6.84 s
              against 626.91 s for a benchmark score. Backends vLLM, SGLang, TensorRT-LLM; model
              families Llama-3.x and Qwen3 up to 8B. The authors note that "Prediction errors near the
              SLO boundary can still lead to violations under strict feasibility." The quality model
              has an exclusion flag for the MoE gate. No Apple Silicon content.
value_to_us   om-intel Stage 2 (H-CALIB-01). It chooses the model and its quantization, which is outside
              our boundary: we take the checkpoint as given. The part that transfers is the
              measurement design. With an uncalibrated latency table the chosen configuration was
              feasible 13% to 48% of the time on these machines; thirty measured points halved the
              table's error. That is evidence against
              shipping any latency number that was not measured on the machine, and for a small, fixed
              probe set at attach.
disposition   idea only (calibration design for Stage 2)
repro         no code found ‡; not reproduced by us
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; first ~40k characters verbatim,
              remainder via summary (‡)
```

#### Choosing engine parameters by prediction

```text
id            LIT-A-ADAPT-17
aspect        A-ADAPT (also A-SCHED)
title         Vidur: A Large-Scale Simulation Framework for LLM Inference
authors       Amey Agrawal, Nitin Kedia, Jayashree Mohan, Ashish Panwar, Nipun Kwatra, Bhargay S. Gulavani (as printed on the page read; likely "Bhargav"), Ramachandran Ramjee, Alexey Tumanov
venue         Proceedings of the 7th MLSys Conference, 2024; arXiv:2405.05465v2
date          2024 (conference); v2 read
links         https://arxiv.org/abs/2405.05465 ; code https://github.com/microsoft/vidur (commit unknown)
evidence      peer reviewed
claims        Predicts latency, TTFT, time between tokens, throughput and memory use for a model, a
              deployment configuration and a workload. Operators are profiled once per model and GPU
              family on a single GPU, in three classes (token-level, sequence-level with prefill and
              decode apart, communication), and a random-forest regressor interpolates between
              profiled points. A three-tier scheduler model reproduces the policies of vLLM, Orca,
              Sarathi-Serve, FasterTransformer and LightLLM. Under 9% error on request-level metrics
              across LLaMA2 7B and 70B, InternLM-20B and Qwen-72B on A100 and H100 machines, measured
              against an optimized fork of vLLM. Its search finds the best deployment for LLaMA2-70B
              "in one hour on a CPU machine", against 42K GPU hours for exploring on real hardware.
              Error is highest for the 7B model (up to 12.65% at 95% of capacity ‡), attributed to CPU
              overhead ‡. No Apple Silicon, hybrid or MoE content.
value_to_us   om-intel Stage 2 and PR-AI-1: the reference simulator the later predictors compare
              against (LIT-A-ADAPT-18, 19). Its inputs are per-operator timings on the target GPU
              family, so it cannot answer for a machine or a layer kind nobody has profiled. Its own
              weak spot is the one our S1 timeline measures: on a small model the host-side cost per
              step is not negligible, and a kernel-only model misses it.
disposition   baseline (prediction by profiled operators)
repro         code public; not run by us
conflicts     LIT-A-ADAPT-19 reports Vidur's TTFT error above 10,000% on dense models ‡.
read_by       Claude (cloud session, via fetch service), 2026-12-13; first ~40k of 63k characters
              verbatim, remainder via summary (‡)
```

```text
id            LIT-A-ADAPT-18
aspect        A-ADAPT (also A-SCHED)
title         ServeCast: Predicting LLM Serving Throughput and Latency Across Models from Microbenchmarks
authors       Emilio Incerto, Lishan Yang, Yu Sun, Mirco Tribastone (IMT School for Advanced Studies Lucca; George Mason University)
venue         arXiv:2611.37708 (version unknown); no venue named
date          not shown (id implies Nov 2026)
links         https://arxiv.org/abs/2611.37708 ; code https://github.com/servecast/servecast (commit unknown)
evidence      preprint
claims        A queueing model of one GPU running vLLM with chunked prefill, for a closed workload of N
              clients. It follows requests through admission, prefill, decode, eviction and
              recomputation and prices each iteration with a roofline-style estimate. Explicit inputs:
              the model's architecture (layers, query heads, K/V widths), the GPU's clock and memory
              bandwidth, and the K/V cache capacity; a trace supplies the joint prompt and output
              length distribution. Three timing coefficients (one compute-efficiency factor, two
              residual terms) are fitted per model and GPU from synthetic prefill, decode and mixed
              probe batches. Moving to another model on the same GPU keeps the coefficients and
              changes only the architecture inputs, so the new model needs no timing profile. Mean
              absolute percentage error over 324 configurations (A100 40GB, H100 80GB, RTX 3090 Ti;
              six dense models from 1.3B to 8B; three traces; vLLM 0.25.1, bfloat16, context 4096,
              token budget 2048, 16-token K/V blocks): throughput 6.4%, TTFT 11.9%, TPOT 7.5%, against
              8.9%, 25.0% and 8.6% for Vidur calibrated on the same targets. Cross-model transfer:
              7.7%, 14.9%, 8.7%. A prediction takes 13.1 s on average, 25.9 s for Vidur; profiling
              takes a median 2.0 to 4.6 GPU-minutes per GPU ‡. The authors say "Chief among them is
              the scope of the evaluation": models of at most 8B, one GPU, no tensor parallelism;
              closed workloads and mean metrics only ‡. All predictions were computed on an Apple M1
              Pro laptop, used as the host only. Hybrid and MoE models are not covered.
value_to_us   om-intel Stage 2 (H-CALIB-01) and PR-AI-1. The nearest published method to what
              AtomaIntelligence would need in order to set token_budget and prefill_chunk without a
              search: a model of the engine's step loop whose inputs are the model facts our discovery
              emits and the hardware facts our probe reads, with three numbers measured on the machine
              by short probe batches. Its transfer result says those three numbers belong mostly to
              the machine, not the model. What it lacks for us: recurrent and sliding layers, a
              unified-memory device, and tail metrics. It also models the recompute-on-eviction path,
              which is our preemption design.
disposition   challenger arm candidate for PR-AI-1 (predicted setting against searched setting), once
              a throughput kernel set exists; idea only until then
repro         code public; not run by us
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-13; first ~40k of 108k characters
              verbatim, remainder via summary (‡). The summary contradicted the verbatim text on the
              engine version and on the Apple laptop; the verbatim text is used.
```

```text
id            LIT-A-ADAPT-19
aspect        A-ADAPT (also A-SCHED)
title         Simulate Before You Scale: High-Fidelity LLM Inference Planning Without GPUs
authors       Dipanwita Guhathakurta, Mert Toslali, Srinivasan Parthasarathy, Jing Chen, Michael Kalantar, Nicholas A. Masluk, Vishakha Ramani, Asser Tantawi, Fabio Oliveira (IBM Research)
venue         arXiv:2610.14255v1 [cs.PF]; preprint note "accepted at ACM SIGMETRICS 2027"
date          2026-10-09 (v1, the version read)
links         https://arxiv.org/abs/2610.14255 ; code https://github.com/inference-sim/inference-sim/releases/tag/v0.9.2
evidence      preprint (accepted, per its own note)
claims        BLIS is a deterministic, CPU-only discrete-event simulator of admission, routing,
              scheduling, prefill and decode, K/V management and preemption, modelled on vLLM and
              llm-d. Its latency model combines roofline-style basis functions with learned,
              architecture-aware parameters, fitted once across models, GPUs and tensor-parallel
              settings from 15 real-system experiments. Inputs are the model's config fields (layers,
              heads, hidden and intermediate sizes, expert count, quantization) and the GPU's datasheet
              peak compute and memory bandwidth, with no operator profiling and no weights ‡. Median
              end-to-end error 6.7% across 36 experiments, six models and three GPU types; about 200x
              faster than running. A search over 420 configurations for Llama-2-70B found a 4-GPU
              deployment meeting a 300 ms mean TTFT limit where competing tools needed twice the GPUs
              or chose configurations that failed under load. Two policies evolved in the simulator
              were merged into llm-d. By GPU ‡: H100 5.5%, A100 15.7%, L40S 13.3%. Limits ‡: only
              NVIDIA GPUs, single-instance validation, no speculative decoding or disaggregation, and
              generalization "may weaken" for state-space models and RWKV. Dense and MoE models are
              covered.
value_to_us   om-intel Stage 2 and the replay rule of §3.4.1. Evidence that the fields a config.json
              states, plus two datasheet numbers, predict end-to-end latency to within about 7% at
              the median, and that the error is two to three times higher on two of its three GPU
              types ‡. Two cautions follow for us: a predictor fitted elsewhere is not evidence for
              an M1, and the authors themselves flag recurrent models as outside what it was shown to
              cover ‡. Its determinism is the property we require of anything that sets engine values:
              the same inputs give the same plan.
disposition   idea only (prediction from config fields); baseline for the predictor comparison
repro         code public at a tagged release; not run by us
conflicts     LIT-A-ADAPT-17 (reports under 9% error for Vidur; this paper reports Vidur's TTFT error
              above 10,000% on dense models ‡)
read_by       Claude (cloud session, via fetch service), 2026-12-13; first ~40k of 120k characters
              verbatim, remainder via summary (‡). The summary said no code link appears; the verbatim
              text gives one.
```

#### Placement by measured shape on one device

```text
id            LIT-A-ADAPT-20
aspect        A-ADAPT (also A-KERN)
title         Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls
authors       Hanzhang Ma, Qianjun Zheng, Bohua Zou, Debayan Roy, Sudeep Kanav, Binqi Sun, Lin Wang, Yutao Liu (Paderborn University; Technical University of Munich; Huawei Hilbert Research Center, Dresden)
venue         arXiv:2612.05714v1 [cs.AR]; "Accepted at the Design, Automation and Test in Europe Conference (DATE) 2027", author's version
date          2026-12-03 (v1, the version read)
links         https://arxiv.org/abs/2612.05714 ; code https://anonymous.4open.science/r/llamacppAEE3/ (llama.cpp backend for the Rockchip NPU)
evidence      preprint (accepted, per its own note)
claims        Two-stage placement of matrix multiplications between CPU and NPU on one board. Stage 1
              groups multiplications by geometry (M, K, N), profiles each unique geometry on the CPU
              and on each NPU configuration, and keeps the fastest NPU configuration per geometry.
              Stage 2 chooses which instances run on the NPU to maximize time saved under the NPU's
              addressable memory, charging a shared activation buffer once per geometry, solved as an
              integer program or a knapsack; prefill and decode are optimized separately. Hardware:
              Orange Pi 5 Pro (RK3588s), three-core NPU, a 4 GiB device-visible NPU address space. The
              paper notes that edge NPUs usually share system memory while their device-visible address
              space may be smaller. Across 18 model and quantization pairs: prefill and decode
              throughput up 32.9% and 20.2% over shape-unaware first-come placement, and 253.8% and
              12.6% over CPU only, "outperforming both in every pair"; decode power down 29% and energy
              per token down 38% against CPU only. Profiling covers 154 unique geometries ‡. Limits
              stated: the Stage 1 choice is fixed during Stage 2; prefill and decode are not optimized
              together; transition costs between CPU and NPU are left out, and "A fixed transition
              penalty degraded the resulting offloading decisions in our experiments." Plans are tuned
              for a 100-token prompt ‡. No hybrid or MoE content.
value_to_us   om-intel rule AI-K1 and the per-layer-kind kernel binding of §3.4.4, plus AI-M0. Our rule
              binds a kernel set by eligibility alone, which is enough while one set exists. With two
              eligible sets the choice needs a measured cost per layer shape, and this is the published
              form of that step: measure each unique shape once, then solve under the memory limit.
              Its hardware has the same trap we measured on the M1 (D-5): memory is shared, but the
              device can address less than the system holds, so the budget and the largest allocation
              are separate limits. Its failed fixed transition penalty is a warning about adding
              designed constants to a measured plan.
disposition   idea only (method for choosing between eligible kernel sets, Phase 7)
repro         code link is an anonymized archive; not run by us
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; first ~40k characters verbatim,
              remainder via summary (‡). The summary said no code link is given; the verbatim text has
              one.
```

#### Agents that adapt an engine to a model or a machine

```text
id            LIT-A-ADAPT-21
aspect        A-ADAPT (also A-SCHED)
title         AUTOPOIESIS: A Self-Evolving System Paradigm for LLM Serving Under Runtime Dynamics
authors       Youhe Jiang, Ran Yan (equal contribution), You Peng, Wenshuang Li, Taiyi Wang, Fangcheng Fu, Binhang Yuan (HKUST; Powersense Technology Limited; Shanghai Jiao Tong University)
venue         arXiv:2604.07144 (version unknown); no venue named
date          not shown (id implies Apr 2026)
links         https://arxiv.org/abs/2604.07144 ; no code link found ‡
evidence      preprint
claims        A language model rewrites two serving-policy functions, should_reschedule(ctx) and
              schedule(ctx), in an asynchronous control plane while the data plane keeps serving with
              the deployed policy. Candidates are mutated by the model, scored by replaying a
              sliding-window snapshot of arrivals and cluster state through an analytical serving
              simulator, and selected with an island-based population. The cost of scheduling and of
              reconfiguring is counted inside the objective. The simulator takes hardware
              characteristics (compute, memory bandwidth, link bandwidth) and model specifications
              such as layer count and hidden size. Abstract: "up to 53% and on average 34%
              improvements over state-of-the-art LLM serving systems." Per system ‡: against DistServe
              up to 31%, HexGen up to 33%, SpotServe up to 53%, on 32 to 64 data-center GPUs. An
              evolution run is reported as about 80 iterations in under 10 minutes ‡. The paper names
              two different synthesis models in two places and does not reconcile them ‡. All
              evaluated environments are multi-GPU clusters ‡.
value_to_us   om-intel Stage 2 design, as a counter-example. It is the published far end of online
              adaptation: policy code changes while serving, chosen by a language model. Our Stage 2
              controllers may read only costs written into receipts, and a plan must replay, so a
              policy that is rewritten at run time by a model is outside the design. Two of its
              structural choices agree with ours and are worth keeping in view: adaptation runs beside
              the serving loop and never inside it, and the cost of changing a setting is charged to
              the objective.
disposition   reject as a mechanism (non-replayable, cluster scale); idea only for the two structural
              points
repro         no code found ‡; not reproduced by us
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; first ~40k characters verbatim,
              remainder via summary (‡)
```

```text
id            LIT-A-ADAPT-22
aspect        A-ADAPT (also C-HAR)
title         EngineAgent: Agentizing On-Device LLM Inference Engines with Inference Stack Hierarchy Awareness and Hardware Abilities
authors       Zhengxiang Huang, Yujie Sun, Shengheng Chen, Zhaode Wang, Chaoyue Niu, Zeyu Zhao, Chengfei Lv, Fan Wu, Guihai Chen (Shanghai Jiao Tong University; Alibaba Group)
venue         arXiv:2611.14356v1; no venue named
date          2026-11-10 (v1, the version read); copy retrieved 2026-11-15
links         https://arxiv.org/abs/2611.14356 ; no code link found ‡
evidence      preprint
claims        A development-time agent that enables a new model in an on-device engine (MNN, llama.cpp,
              ExecuTorch, MLC-LLM) across the conversion, graph, operator and backend layers. Its
              stated insight is to "separate reusable engine and hardware knowledge from
              model-specific implementation": before a model arrives it builds an index of the engine
              by layer and a set of build and debug skills for the hardware, validated on models the
              engine already supports. For a new model a builder changes one layer at a time and an
              auditor accepts only when every layer check and an end-to-end run on the device pass,
              judged by agreement of output logits with a reference implementation. The introduction
              names the cases that break engines: Qwen3.5 "introduces GatedDeltaNet linear attention"
              interleaved with ordinary attention, and Gemma 4 mixes sliding-window and global
              attention. Result: "75% end-to-end success with either of two underlying LLMs, versus
              33.3% for the strongest coding-agent baseline", over 12 tasks (three mobile models, four
              engine and backend pairs). Without the engine index success falls to 3 of 12 and without
              the hardware skills to 5 of 12 ‡. Average task time 3.82 to 4.16 hours ‡. The three
              remaining failures are two at the graph level and one hardware kernel ‡. Evaluation is
              on one phone ‡; Apple's neural engine is listed among mobile backends but not evaluated.
value_to_us   Two places. For A-ADAPT: independent evidence that gated-delta recurrence and mixed
              sliding and global attention are the layer kinds that make a new model fail on an
              existing engine. They are the kinds our typed description names per layer, and the kinds
              our kernel registry must hold a receipt for before a model is accepted (AI-K1). For the
              packet process of §8.2: the agent with its index of the engine's layers succeeded on 9
              of 12 tasks and on 3 of 12 without it ‡, and its acceptance test is ours, logits against
              a reference.
disposition   idea only (supports typed layer kinds and reference-parity acceptance; informs packet
              context for local inference)
repro         no code found ‡; not reproduced by us
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; first ~40k characters verbatim,
              remainder via summary (‡)
```

```text
id            LIT-A-ADAPT-23
aspect        A-ADAPT (also A-KERN)
title         Automatic Model-Hardware Co-Adaptation for Heterogeneous AI Accelerators
authors       Tian Chen, Mingheng Mi, Pu Wang, Chen Hu, Hai Zhang (Pazhou Laboratory (Huangpu); Chen Hu listed as unaffiliated)
venue         arXiv:2607.12875 (version unknown); no venue named
date          not shown (id implies Jul 2026)
links         https://arxiv.org/abs/2607.12875 ; no code for the system itself
evidence      preprint
claims        MetaInfer treats bringing a model up in an inference framework on a new accelerator as a
              search for a route through a costed graph that holds model semantics, framework dispatch,
              kernel routes, hardware capabilities and execution evidence. Three loops: build the graph
              from configs, checkpoints, registries and hardware probes; restore an executable route
              by proposing adapter, runtime, kernel and configuration patches; then lower route cost
              from end-to-end profiles (TTFT, TPOT, throughput, memory). Validation widens in stages
              (one device, one node, full service). A patch is accepted only if correctness holds
              against reference logits, serving cost falls and guard metrics stay in bounds; a failed
              attempt rolls back to a stable snapshot. On 8 A800 GPUs with DeepSeek V4 Flash, over 45
              workloads: TPOT improved on 42 of 45, mean 6.74%, best 26.52%; TTFT improved on 3 of 45,
              and the paper treats TTFT as a monitored metric because the changes target decode. On a
              Hygon K100AI accelerator, final against first correct version: TPOT 112.70 to 42.57 ms
              at 128k context (2.65x) and 195.96 to 108.56 ms at 32k with 8 concurrent requests
              (1.81x). MoE routing is a node of the graph, with separate kernel routes per element
              format. The paper gives no figure for the cost of the search and names a benchmark for
              this kind of work as its next step. No Apple Silicon, edge or hybrid-model content.
value_to_us   Stage I6, and the gates of §5. A second group arriving at the acceptance rule our intake
              already uses: a change enters only with correctness against a reference, a measured
              cost reduction, and guard metrics, and otherwise is rolled back. Its graph joins the same
              three things AtomaIntelligence joins, model facts, kernel routes and hardware probes,
              but as input to an agent that edits the engine; ours is a fixed rule table that edits
              nothing. The gains it reports on a tuned stack are single-digit percent for decode,
              which is a fair prior for what selection alone can buy once kernels are fixed.
disposition   idea only
repro         no code; not reproduced by us
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12; read in full
```

```text
id            LIT-A-ADAPT-24
aspect        A-ADAPT
title         safetensors reference implementation, safetensors/src/tensor.rs (huggingface/safetensors,
              main branch): the element types and the validation of a header
authors       Hugging Face (no author list in the file)
venue         source code of the format's reference implementation
date          file date not recorded; copy retrieved 2026-12-19
links         https://raw.githubusercontent.com/huggingface/safetensors/main/safetensors/src/tensor.rs
evidence      source code (the reference parser)
claims        `Dtype::bitsize` gives the width of one element in bits: F4 = 4; F6_E2M3 and F6_E3M2 = 6;
              BOOL, U8, I8, F8_E5M2, F8_E4M3, F8_E8M0, F8_E4M3FNUZ and F8_E5M2FNUZ = 8; I16, U16, F16
              and BF16 = 16; I32, U32 and F32 = 32; I64, U64, F64 and C64 = 64. The validation of a
              header (`Metadata::validate`) computes a tensor's bits as that width times the product
              of its dimensions with checked multiplication (an overflow is an error), requires the
              count to be a multiple of 8, and requires the tensor's byte range to have exactly that
              many bytes; ranges must follow each other with no gap. An element type outside the
              table does not parse.
value_to_us   om-discover weights side. LIT-A-ADAPT-02 (the README) gives the layout and no table
              of element widths, so `crates/om-discover/src/safetensors.rs` did not compare a
              tensor's bytes with its shape and type and said so. This file is that table and that
              rule. Used since the outside audit of 2026-12-19 (ONE_MIND.md 8.4.21, finding H7):
              `dtype_bits` is the table, and `parse_header` refuses a range that is not the size the
              shape and type give, a product that overflows, a bit count that is no whole number of
              bytes, and a type the table does not name.
disposition   adopt (the size rule of header validation)
repro         the table and each refusal are tested in crates/om-discover/tests/checkpoint_dir.rs
              (a_tensor_whose_bytes_do_not_match_its_shape_and_dtype_is_refused_by_name)
conflicts     none with LIT-A-ADAPT-02, which this completes
read_by       Claude (cloud session, via fetch service), 2026-12-19; `Dtype`, `Dtype::bitsize` and the
              header validation read; the rest of the file not relied on
```

### A-ADAPT.4 What the summaries say when read together

These are observations across the sources, offered as input to stage I6. They are not decisions; those are made in ONE_MIND.md.

1. **Identification is by name, and structure lives in code.** vLLM, mlx-lm and GGUF consumers all map one string to a hand-written class (LIT 01, 03, 04). An unknown name is unsupported. No source read describes a model to its engine as per-layer data that a generic engine executes. The source's discovery does (D-1), which is what lets one engine shell take any mix of supported layer kinds, and it is also why every field it reads has to be right: there is no class behind it to supply what the config omits.
2. **Required, typed fields are the published rule.** GGUF says each listed key "must be present" and gives each a type (LIT 01). The leading server patches configs after reading them, mostly for position encoding (LIT 03). Both point the same way as the audit (D-2): a field that is absent or mistyped must stop the load, and a value the engine supplied must be marked as supplied.
3. **Memory fit is done two ways: measure or compute.** llama.cpp measures with dry-run allocations and calls table heuristics inaccurate (LIT 05, 06, 07). SLO-Guard computes a bound from device memory, weights and per-token K/V cost (LIT 15), as our rules do per layer (D-4). Measuring covers whatever the engine really allocates and costs seconds; computing is exact only for memory the engine fixes in advance. The one failure llama.cpp reports is a miscount on a hybrid model (LIT 06).
4. **No source gives a derived safe budget on unified memory.** The vendor defines the recommended working set as an approximation of a performance threshold (LIT 08). MLX bounds its wired limit by it ‡ (LIT 09). Its server is reported to wire the whole figure, with kernel panics on 96 GB and 24 GB machines and a maintainer suspecting the limit is too high (LIT 10). llama.cpp's margin is a constant, 1024 MiB (LIT 05). The margin below the probed number is therefore a measurement nobody has published for an 8 GB machine.
5. **Three layouts exist for a hybrid model's memory.** One pool with K/V blocks inflated to the state size (vLLM: 400, 672 and 4224 tokens per block on three models; LIT 11, 12); two static pools with a configured ratio (SGLang, LIT-A-SCHED-39); two pools with capacity moved on allocation failure (LIT 13). The evidence on the first conflicts: its authors report little impact, a later paper reports 13.7% effective memory on another model (LIT 11, 13). Our engine has the second layout with the counts derived instead of configured (D-4, D-6).
6. **Recurrent state is not one element type.** The leading engine holds convolution state in bf16 and SSM state in fp32 within one layer (LIT 12). State bytes are an engine convention; state elements are the model fact.
7. **Parameter search is offline, slow, and aimed at the flags our activation sets.** 30 runs and 2.5 to 5 hours per service (LIT 14), 15 trials per seed (LIT 15), 30 calibration points (LIT 16). Gains over defaults are large on multi-GPU setups with an old engine (LIT 14) and absent against random search on one small model and one GPU (LIT 15).
8. **Prediction from model facts and a few measured coefficients reaches 6% to 9% error** on NVIDIA GPUs for dense models up to 8B on one GPU (LIT 18) and up to 70B on several (LIT 17, 19). The coefficients transfer across models on the same GPU (LIT 18). None of the predictors was fitted or tested on Apple Silicon, on recurrent or sliding layers, or on tail latency; one flags recurrent models as a risk ‡ (LIT 19). With an uncalibrated latency table the chosen configuration was feasible 13% to 48% of the time (LIT 16).
9. **Nothing read adjusts engine values while serving in a way that replays.** The one online system rewrites policy code with a language model at cluster scale (LIT 21). The agent systems work at development time and accept changes only on reference-logit agreement (LIT 22, 23).
10. **Two memory limits, not one, on shared-memory devices.** An edge NPU addresses less than the system holds (LIT 20); Metal on the M1 recommends more than its largest single buffer (D-5). No source read treats the pair as inputs to a sizing rule.

### A-ADAPT.5 Gaps, and sources found but not read

| Item | Status |
|---|---|
| arXiv:2601.20408 | Found by search, **not read**: the fetch service's limit for the site was reached on two attempts. Title not confirmed. No claim from it is used. |
| llama.cpp `tools/fit-params` README | **Not read**: the site refuses automated fetches of that path. LIT-A-ADAPT-06 describes the tool. |
| vLLM v0.29.0 "Model Resolution" page (docs.vllm.ai) | Fetched, but only site navigation came back verbatim and the summary had no article body. **Not used.** LIT-A-ADAPT-03 is the developer-preview page on the same subject. |
| `mlx_lm/utils.py` (model loading in mlx-lm) | Primary source **not read**; LIT-A-ADAPT-04 is a third-party description of it. |
| vLLM issue 37121 (K/V overestimation with padded pools) | Cited by LIT-A-ADAPT-13; **not read**. |
| MLX `set_wired_limit` documentation | Read only through a machine summary ‡ (LIT-A-ADAPT-09). To be read verbatim before the MLX kernel intake relies on it. |
| Deadline-aware adaptive prefill chunking (arXiv:2609.07883) | Already in A-SCHED at abstract level; not re-read here. |
| Automatic configuration from Apple device facts (recommended working set, largest buffer, unified memory) | **Not in the literature found.** Vendor definitions and issue reports only. |
| A safe memory budget for one process on an 8 GB unified-memory machine | **Not in the literature found.** A measurement we would have to make (H-CALIB-01, Q10). |
| Parameter selection or performance prediction for gated-delta, Mamba, sliding, looped or hyperbolic layer kinds | **Not in the literature found.** Every tuner and predictor read was evaluated on dense or MoE transformers. |
| An activation in which each value carries its rule and the origin of its inputs, or resolution as a pure function that replays | **Not in the literature found.** |
| Policy derived from the tokenizer (reusable prefix boundary from the chat template, stop set, drafter identity by tokenizer hash) | **Not searched in this pass.** Belongs with the tokenizer intake (H-TOKENIZER-01). |
| Online adjustment of engine values under a replay requirement | **Not in the literature found.** |
| Numbers marked ‡ | Come from a machine summary of the tail of a page. Each must be checked against the PDF before use. Where a summary contradicted verbatim text, the block says so and the verbatim text is used. |

---

## A-SERVE — Server engineering read from source (the frontier server audit)

Aspect added 2026-12-15 (ONE_MIND §4.0.1). It covers how shipping inference servers are built, read from their source at pinned commits: the step loop, K/V and recurrent-state memory, execution model, hardware identification and kernel selection, quantised kernels, speculative verify, determinism and failure behaviour. Papers on these topics stay in A-SCHED, A-ATTN, A-KERN, A-PREFIX, A-SPEC, A-DET and A-ADAPT; this section holds one summary per server. The full per-server notes (twelve dimensions each, every claim with `path:line` at the pin) and the comparison with Atoma are in `evidence/intake/server-frontier/` (record IR-A-SRVF-01). Every claim below is EXTERNAL; "READ" means seen in the server's source at the pin, never run by us.

### A-SERVE.0 Search record

- Asked by the owner 2026-12-15 (twenty servers named; mlx-lm named twice). Mooncake added because Dynamo, LMCache and SGLang depend on it; llm-d read with its inference scheduler; TabbyAPI with ExLlamaV3; SGLang's MLX backend and mlx.distributed read inside their parents.
- 22 repositories cloned shallow at HEAD on 2026-12-15; pins in `evidence/intake/server-frontier/PINS.txt`. Read with grep and file reads only; nothing built, installed or run.
- Six readers in parallel, one brief (`evidence/intake/server-frontier/METHOD.md`). Citations checked by script: 1,330 of 1,336 `path:line` references resolve at the pins; the six that do not are ranges a few lines past a file end. The claims decisions rest on were re-read by hand (list in AUDIT.md §0).
- Not read: MAX's MLIR compiler and remote KV connectors; TRT-LLM kernels beyond dispatch; vLLM ReplaySSM kernels; SGLang canary kernels. No vendor blog or paper was used in this section.

### A-SERVE.1 The frontier at a glance (EXTERNAL, READ in source)

| Question | Converged answer | Outliers |
|---|---|---|
| Host overhead | Overlap the CPU's plan of step N+1 with the device's step N; next-step tokens stay on the device (SGLang FutureMap, vLLM depth-2 queue, TRT-LLM, MAX) | Apple servers overlap only by MLX `async_eval` |
| Step program | CUDA: captured graphs keyed by a shape key; host inputs replayed through a pinned ring (TRT-LLM) or patched graph nodes (ExLlamaV3) | **No Apple server encodes a step once and replays it**; rapid-mlx compiles one model's decode step |
| Prefix identity | Chained hashes, SHA-256 in vLLM, oMLX, MAX, TRT-LLM V2 | LMDeploy compares tokens on every hit |
| Hybrid recurrent models | Prefix hit = min over layer groups; recurrent groups hit only at a stored checkpoint (vLLM, MAX, Dynamo, Parallax, ExLlamaV3) | Checkpoint sources differ: block-keyed slabs, forced chunk cuts, strides, agent divergence points |
| Hardware key | Architecture string: `applegpu_gNN`, `sm_XX[a]`, `gfxNNNN` | exo, Parallax: chip-name tables |
| Kernel choice | Per-arch tables or compile-time specialisation; newest designs attach a contract per kernel (requirements, numerics bound, reference, certified cells) | KTransformers: YAML rules |
| Unsupported case | Mixed: TRT-LLM, MAX, ExLlamaV3, LMDeploy refuse | llama.cpp, SGLang, MLX, Parallax, Mooncake, LMCache fall back silently |
| Decode = verify bits | oMLX row-exact qmv, MAX row-invariant matmul | everyone else: verify width can change greedy argmax |
| Determinism | vLLM batch-invariant mode and trace replay; SGLang KV canary | no server chains step receipts |

### A-SERVE.2 Summaries

```text
id            LIT-A-SERVE-01
aspect        A-SERVE, A-MLX, A-PREFIX, A-SPEC
title         mlx-lm (server, server_v2, BatchGenerator, prompt cache) source audit
authors       ml-explore contributors
venue         source code, github.com/ml-explore/mlx-lm
date          pinned c99e51b51c29 (2026-12-14)
links         https://github.com/ml-explore/mlx-lm ; notes: evidence/intake/server-frontier/notes/mlx-lm.md
evidence      code only
claims        One engine thread owns all GPU work (server_v2 engine/core.py:70-325). Lazy graph rebuilt each step; one-step async_eval lookahead (generate.py:1505-1519). Contiguous padded K/V, no paging. server_v2 re-renders the chat with placeholder next turns to find where the next agent request diverges and stores a deep-copied cache snapshot there when any layer cannot be trimmed (chat/rendering.py:239-309, core.py:759-823); typed LRU keeps system > user > assistant entries (models/cache.py:1611-1641). Speculative decoding refuses caches that cannot be trimmed; MTP weights are dropped at load. Bitwise-pinned gated-delta kernel against an explicit-tree reference with an env kill switch (kernels/gated_delta.py).
value_to_us   The reference baseline on the M1 (R-011). Divergence-point snapshots are the cheapest correct source of recurrent restore points for agent traffic (SV-2).
disposition   baseline (PR-INF-1 reference arm); idea only for the divergence-point snapshot
repro         code public; baseline runs R-009/R-011 are ours (0.32.2); this pin not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-02
aspect        A-SERVE, A-KERN, A-MLX, A-DET
title         MLX core: Metal backend, compile, quantized kernels, fast SDPA, mlx.distributed (ring, MPI, JACCL)
authors       ml-explore contributors
venue         source code, github.com/ml-explore/mlx
date          pinned 533858608d37 (2026-12-15)
links         https://github.com/ml-explore/mlx ; notes: evidence/intake/server-frontier/notes/mlx.md
evidence      code only
claims        Affine qmv keeps dequantisation out of the inner product: x is pre-divided by bit-position powers, packed weights are masked without shifting, result is scale*accum + sum(x)*bias per group (backend/metal/kernels/quantized.h:76-85, 225-234); qmm dequantises tiles into threadgroup memory. Hardware key: architecture string parsed to (generation, class) (device.cpp:727-767), feeding hand tables for command-buffer size and qmv/qmm row limits (quantized.cpp:89-147); int8 "NAX" matmul needs generation >= 17 and macOS >= 26.2 (device.cpp:1109-1110). No command-buffer capture, indirect command buffers or binary archives; mx.compile caches a traced tape but dispatches a fresh graph per call (compile/compile.cpp:298-374). SDPA availability returns (bool, reason) but falls back silently unless force_fused. JACCL: RDMA over Thunderbolt 5, UC queue pairs, mesh with fixed reduction order; collectives run on a CPU stream.
value_to_us   Answers K-E2 by reading (form (a) of §3.4.5 is already MLX's decode kernel). The arch-string key and the (bool, reason) shape are templates for SV-1. Confirms the persistent step program (N1) is not provided by MLX.
disposition   baseline (the substrate of every Apple arm); idea only for the key and availability shape
repro         code public; not run at this pin
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-03
aspect        A-SERVE, A-MLX, A-PREFIX, A-SPEC
title         vllm-metal: vLLM v1 platform plugin on MLX with custom Metal paged attention and GDN primitives
authors       vLLM project contributors
venue         source code, github.com/vllm-project/vllm-metal
date          pinned 1340078cc53f (2026-12-15)
links         https://github.com/vllm-project/vllm-metal ; notes: evidence/intake/server-frontier/notes/vllm-metal.md
evidence      code only
claims        Gated-delta state lives in slabs indexed by the scheduler's block id; before each step the state is copied forward into the new block's slab and old slabs stay immutable as checkpoints (attention/state/align.py:1-24). Hybrid spec verify parks the span-final state, re-scans only the accepted prefix on partial accept, caps drafts at state-block boundaries, and refuses other hybrid families because a partial accept "would silently corrupt" them (attention/impls/gdn_spec.py:1-15, platform.py:847-875). Scheduler blocks are large and hybrid-aligned while kernels see 16-token blocks by zero-copy reshape (platform.py:1324-1388). Unified-memory hygiene: lazy K/V pool without zero-fill, a dedicated residency set on first request, MLX wired limit set to the rest, a commit probe before serving (storage.py:65-80, kv_residency.cpp, cache_policy.py:1179-1215). Metallibs built at install, stamped by SHA-256 of source and toolchain; "loading must not invoke xcrun" (metal/build.py:164-260). Typed fallback-reason enum per dispatch (metal/ops_internal.h:40-94).
value_to_us   The cleanest design read for our snapshot store (SV-2) and memory rules on 8 GB (SV-6). Its 16-token kernel block equals our page size.
disposition   adopt the slab design into SV-2 and the memory rules into SV-6; baseline for PR-INF-1
repro         code public; not run at this pin
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-04
aspect        A-SERVE, A-MLX
title         vllm-mlx: continuous batching over mlx-lm
authors       waybarrios and contributors
venue         source code, github.com/waybarrios/vllm-mlx
date          pinned 214eeb3e0ea5 (2026-12-01)
links         https://github.com/waybarrios/vllm-mlx ; notes: evidence/intake/server-frontier/notes/vllm-mlx.md
evidence      code only
claims        Monkey-patches mlx-lm's batch generator (pinned below 0.32). "Paged KV" is a block-hashed prefix store, off by default; decode K/V stays contiguous. SSD tier with an SQLite index and safetensors files; K/V saved at message boundaries found by tokenising with a dummy last user message. MTP acceptance is all-or-nothing across the batch (scheduler.py:1100) and an "optimistic" mode accepts drafts unchecked (:1068); errors in the step loop are swallowed. Notes that Metal runs out of buffer handles before bytes (scheduler.py:2786-2788).
value_to_us   Mostly negative lessons; the live-buffer-count cap goes into SV-6.
disposition   reject as a design; idea only for the buffer-count rule
repro         code public; not run
conflicts     README "Paged KV" against code (decode K/V contiguous)
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-05
aspect        A-SERVE, A-MLX, A-ADAPT, A-SPEC
title         rapid-mlx: compiled decode step, Lattice tuner, reproducible MTP depth
authors       raullenchai and contributors
venue         source code, github.com/raullenchai/Rapid-MLX
date          pinned 51322ad78270 (2026-12-15)
links         https://github.com/raullenchai/Rapid-MLX ; notes: evidence/intake/server-frontier/notes/rapid-mlx.md
evidence      code only
claims        Whole decode step under mx.compile with cache arrays as explicit inputs and outputs, shape-stable K/V buckets, at most 8 variants, any failure poisons the step (compiled_decode.py:40-73, 283-457); qualification is fail-closed with named reasons and counts the fused modules installed; today one model qualifies. A precision-opaque sigmoid keeps compiled output byte-equal to eager (compiled_precision.py:2-12). Lattice maps (hardware, model, context) profiles to knob cells that must carry provenance; env overrides cannot bypass ISA requirements (lattice/profiles.py:51-184); hardware key applegpu_gNN, unknown chips not extrapolated. Deterministic per-request MTP depth schedule because verify width changes argmax (spec_decode/mtp/reproducible_depth.py). Recurrent checkpoints: at most 4 at stride 2048, thinned.
value_to_us   Closest existing design to AtomaIntelligence's labelled values (SV-1, SV-8); the compiled step is the nearest Apple attempt at N1.
disposition   idea only (Lattice and qualification shape); baseline candidate for PR-INF-1
repro         code public; not run
conflicts     verify determinism by depth schedule here, by row-exact kernels in oMLX (LIT-A-SERVE-06)
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-06
aspect        A-SERVE, A-MLX, A-SPEC, A-DET, A-PREFIX
title         oMLX: paged SSD prefix cache, row-exact verify, M1 verify MMA, deferred GDN commit
authors       jundot and contributors
venue         source code, github.com/jundot/omlx
date          pinned 21d750ab8ff4 (2026-12-15)
links         https://github.com/jundot/omlx ; notes: evidence/intake/server-frontier/notes/omlx.md
evidence      code only
claims        Row-exact verify: every verify row runs MLX's one-row qmv traversal, so row r of an M-row call equals the one-row call bit for bit, and each weight block is decoded once for all rows (patches/row_exact_qmv.py:1-22). M1-only simdgroup 8x8 verify matmul with weights as operand A, enabled when the GPU generation is 13 (patches/m1_verify_mma.py:33-45, 340-352). Gated-delta verify defers the state commit and fuses it into the next launch (patches/qwen35_gdn_verify_fused.py:5-25). Prefix blocks chained by SHA-256 salted with the model name, persisted to SSD with a compatibility signature that includes a numerics revision (paged_ssd_cache.py:295-450); live K/V is contiguous. Recurrent snapshot codecs bf16, int8 row-wise, randomized-Hadamard int8/int16. Time-based prefill chunking with decode debt. Soft fallbacks throughout; ~100 monkey-patch files.
value_to_us   The nearest prior art to K-9's 1 + L block on our exact machine (M1, Qwen3.5). Its numerics-revision salt is what our identity record must fold into page keys.
disposition   challenger arm (its verify kernels are the M1 bar for K-9); baseline (second speed figure, R-011)
repro         code public; oMLX 0.8.5 run by us (R-010, R-011); this pin not run
conflicts     LIT-A-SERVE-05 (determinism by depth schedule)
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-07
aspect        A-SERVE, A-ADAPT
title         exo: multi-device Apple clusters, placement by memory
authors       exo-explore contributors
venue         source code, github.com/exo-explore/exo
date          pinned a60b95698ca8 (2026-11-06)
links         https://github.com/exo-explore/exo ; notes: evidence/intake/server-frontier/notes/exo.md
evidence      code only
claims        Layers are split across devices in proportion to usable memory = min(free RAM, Metal recommended working set), largest-remainder rounding, per-node fit check (placement.py:223-236, placement_utils.py:47-122); K/V is not budgeted; FLOPS profiling is a TODO (profiling.py:74). Refusals are loud and named. Recurrent snapshot per 4096-token chunk. Records in code that lazily updated cache metadata must be force-evaluated each step or Qwen3.5 MLX runs leak Metal buffers and crash within an hour (engines/mlx/patches/opt_batch_gen.py:58-81). One generation stream to avoid cross-stream deadlock under fast-synch.
value_to_us   The usable-memory rule (min of RAM and working set) for AI-M0; the Qwen3.5 leak warning for any MLX baseline on the M1.
disposition   idea only
repro         code public; not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-08
aspect        A-SERVE, A-ADAPT, A-PREFIX
title         Parallax: heterogeneous pipeline serving with a measured latency model
authors       GradientHQ contributors
venue         source code, github.com/GradientHQ/parallax
date          pinned 162354a03234 (2026-07-01)
links         https://github.com/GradientHQ/parallax ; notes: evidence/intake/server-frontier/notes/parallax.md
evidence      code only
claims        Per-node latency starts as a roofline prior from (TFLOPS, bandwidth, layer FLOPs and bytes) and is replaced by a measured EWMA per-layer latency once the node runs (node.py:354-386). Water-filling layer allocation capped by memory, largest remainder. One cache pool budgets 16-token K/V blocks and GDN state slots; prefix reuse only to the deepest radix node holding a state snapshot (cache_manager.py:332-420, 760-790). Hardware tables default silently: unknown NVIDIA GPU = 50 TFLOPS and 600 GB/s, every Apple chip = 100 GB/s.
value_to_us   The prior-then-measured labelling is the shape of stage 2 calibration (SV-8); its silent defaults are what our resolver refuses.
disposition   idea only
repro         code public; not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-09
aspect        A-SERVE, A-SCHED, A-PREFIX, A-DET, A-ADAPT
title         vLLM v1 engine: EngineCore, async scheduling, hybrid KV coordinator, Model Runner V2, platforms, batch invariance
authors       vLLM project contributors
venue         source code, github.com/vllm-project/vllm
date          pinned ce21d7a1b7a1 (2026-12-15)
links         https://github.com/vllm-project/vllm ; notes: evidence/intake/server-frontier/notes/vllm.md
evidence      code only
claims        Forward and sampling are separate calls with a depth-2 batch queue; the scheduler plans step N+1 with placeholder tokens (v1/engine/core.py:761-890, async_scheduler.py). Hybrid coordinator finds the longest hit across layer types by fixed-point iteration (v1/core/kv_cache_coordinator.py:744-830) and clips prefill chunks to Mamba block edges (scheduler.py:646). ReplaySSM keeps a ring of the last 16 SSM inputs (config/cache.py:343-363). Model Runner V2 precomputes CUDA-graph dispatch tables keyed by (uniform query length, LoRA count, ubatches) with an eager fallback (v1/worker/gpu/cudagraph_utils.py:285-601); host writes staged once per step. Platforms: out-of-tree plugins override built-ins; macOS is the CPU platform (platforms/__init__.py:193). Backend selection names its reasons and refuses a forced backend (platforms/cuda.py:462-517); CUDA-graph mode downgraded with a warning. Batch-invariant mode fixes K-split per shape and replaces all-reduce with all-gather plus a fixed-order sum (model_executor/determinism/batch_invariant.py); sampling keyed by (seed, position); trace replay. Disk tier namespaced by sha256 of layout fields (kv_offload/file_mapper.py).
value_to_us   The CUDA reference engine and the upstream of vllm-metal. Its async scheduling and hybrid coordinator are the shapes for SV-4 and SV-2.
disposition   baseline (PR-INF-1 CUDA arm)
repro         code public; not run at this pin
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-10
aspect        A-SERVE, A-SCHED, A-PREFIX, A-DET, A-ADAPT, A-MLX
title         SGLang: overlap scheduler, HiCache, MonoSpec, KV canary, MLX backend, Rust frontend
authors       SGLang project contributors
venue         source code, github.com/sgl-project/sglang
date          pinned 7aa3c2d61724 (2026-12-16 commit date)
links         https://github.com/sgl-project/sglang ; notes: evidence/intake/server-frontier/notes/sglang.md
evidence      code only
claims        FutureMap gathers the next step's input ids on the device by request slot, so the CPU never handles token values (managers/overlap_utils.py:129-345). MLX backend (opt-in) keeps two lazy graphs in flight via mx.async_eval but rebuilds the graph and pads and concatenates K/V per request per layer every step (hardware_backend/mlx/scheduler_mixin.py:100-270, kv_cache/attention_wrapper.py:300-335). MonoSpec: per-model, per-ISA kernel plugin with widths, features, requirements, numerics bound (bitwise or tolerance) and a graph-capturable forward; server refuses at startup listing every reason (kernels/plugin_kernels/amd/spec.py). declare_resolution(source, field=value) records the rule behind each derived config value (arg_groups/overrides.py:112-197). KV canary: chained per-slot digest of (token, position, previous slot) stamped on write and checked on read, with a token oracle and fault injection (srt/kv_canary/). Cached GDN states stored int8 per (head, k-channel), evicted by rebuild cost. L3 key over a versioned namespace including dtype and byte layout. Rust is the HTTP/gRPC frontend embedded in the scheduler process; the loop stays in Python. Silent fallbacks: fused-op dispatch to native, CPU platform on probe exception.
value_to_us   MonoSpec + declare_resolution is the nearest shape to the registry contract of SV-1/K-R1; the canary is SV-7; FutureMap is SV-4. Its MLX backend is a second Apple baseline that shows the per-step costs N1 removes.
disposition   baseline (PR-INF-1 CUDA arm); adopt the contract shape (SV-1) and canary (SV-7)
repro         code public; not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-11
aspect        A-SERVE, A-SCHED, A-KERN, A-SPEC, A-ADAPT
title         TensorRT-LLM: batch manager, PyTorch executor, Modeling V2 router, op catalog, steady-state replay
authors       NVIDIA
venue         source code, github.com/NVIDIA/TensorRT-LLM
date          pinned bdae57e7c09f (2026-12-15)
links         https://github.com/NVIDIA/TensorRT-LLM ; notes: evidence/intake/server-frontier/notes/tensorrt-llm.md
evidence      code only
claims        route() over (checkpoint config, engine args, compute capability) returns one implementation or NoTarget(why); require mode forbids fallback (_torch/modeling_v2/_router_index.py). Op catalog entries carry reference, is_valid, certified CELLS and ARCHS; CI drives every cell against the reference (catalog/_op.py:1-35). Steady decode steps replay a recorded input preparation by writing a few integers to a pinned ring that one kernel scatters into all device inputs (_torch/pyexecutor/steady_spec_prepare.py). Prefill chunks forced to end at recurrent snapshot points (batch_manager/microBatchScheduler.cpp:265-312). GDN verify kernel over a 16-token history (kernels/gdnVerifyKernels.h). KV manager V2 takes a chained SHA-256 digest alone as identity and documents the no-reverify invariant (kv_cache_manager_v2/blockRadixTree.h:65-81). Attention backend selection falls back with a warning (_torch/attention/backends/utils.py:60).
value_to_us   The catalog is the contract K-R1 should become (reference = our CPU oracle); steady replay is the CUDA shape of N1.
disposition   baseline (PR-INF-1 CUDA arm); adopt the catalog shape into SV-1
repro         code public; not run
conflicts     LIT-A-SERVE-12 on digest-only identity
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-12
aspect        A-SERVE, A-SCHED, A-KERN, A-PREFIX
title         LMDeploy: TurboMind engine (BatchOp phases, transactional scheduler, GEMM cost model) and PyTorch engine
authors       InternLM / Shanghai AI Laboratory contributors
venue         source code, github.com/InternLM/lmdeploy
date          pinned f6f2bd09a0fc (2026-12-15)
links         https://github.com/InternLM/lmdeploy ; notes: evidence/intake/server-frontier/notes/lmdeploy.md
evidence      code only
claims        Engine thread and executor thread split by typed BatchOp phases; the engine thread may resolve cache addresses but never dereference them (src/turbomind/engine README contracts). Scheduler is an atomic transaction with plan and commit and two-tier admission, required and optional (scheduler.cc:1018-1313). K/V and gated-delta checkpoints share one slab and one eviction sweep (checkpoint interval 4096). Hash is an index, never identity: exact token compare on every trie hit (prefix_trie.h:22-32). GEMM kernels filtered by arch, then an analytic cost model with a persisted dispatch cache (kernels/gemm/gemm.cu:127-252); weights repacked at load into kernel tiles. No CUDA graphs in TurboMind; host overhead hidden by the two-phase pipeline. Unregistered kernel cases refuse with TM_CHECK naming the request (delta_rule.cu:78-88).
value_to_us   The BatchOp split and the never-dereference rule match our Rust/C++ boundary (Rust owns policy, C++ owns bytes); the cost model is a template for the roofline prior (SV-8).
disposition   idea only; baseline candidate for the CUDA arm
repro         code public; not run
conflicts     LIT-A-SERVE-11 (token compare vs digest identity)
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-13
aspect        A-SERVE, A-ADAPT, A-KERN, A-PREFIX, A-SPEC, A-DET
title         Modular MAX: HAL driver plugins, arch-specialised Mojo kernels, Rust KV core, gated-delta rollback
authors       Modular Inc.
venue         source code, github.com/modular/modular
date          pinned 8d17e033b587 (2026-12-15)
links         https://github.com/modular/modular ; notes: evidence/intake/server-frontier/notes/modular-max.md
evidence      code only
claims        HAL driver plugins (CPU, CUDA, HIP, Metal) report a "<vendor>:<arch>" string (MLRT .../AcceleratorArch.cpp); CUDA arch sm_<major><minor> with "a" for cc >= 90; Metal M1..M6 by device-name match, unknown name is an error (Target/lib/Metal/Device.cpp:132-154). Mojo kernels are specialised per arch at compile time; an unknown arch is a comptime assert (std/_gpu/host/info.mojo). M1-M4 use an 8x8 simdgroup GEMM requiring k % 16 == 0; M5 has its own GEMV and tiled paths (linalg/matmul/gpu/__init__.mojo:1225-1330). Joint prefix hit over Full, SlidingWindow, Recurrent and Scratch groups, Recurrent = deepest stored boundary (rust_kv/kv-core/src/prefix_hit.rs:142-196); SHA-256 chained block hash with salted root (kv-core/src/hash.rs). Recurrent state published and moved at page boundaries instead of separate snapshots (recurrent_coordinator.py). Gated-delta spec verify never writes live state; per-token updates go to a ring and accepted ones are folded in one launch (pipelines/speculative/gated_delta_rollback.py). Single-row decode runs the multi-row kernel so decode equals verify; deterministic defaults to True. Compiled artifacts named after their contents to prevent silent recompiles.
value_to_us   The most hardware-agnostic design read: the key (SV-1), the recurrent rollback (SV-3), the joint hit rule (SV-2). Resolves hardware at compile time; ours resolves at load time with receipts.
disposition   idea only (design reference for SV-1, SV-2, SV-3); baseline candidate
repro         code public; not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-14
aspect        A-SERVE, A-SCHED, A-PREFIX
title         NVIDIA Dynamo: Rust KV router, conditional disaggregation, hybrid-aware index (KVBM removed)
authors       NVIDIA
venue         source code, github.com/ai-dynamo/dynamo
date          pinned 340f6d59f051 (2026-12-15)
links         https://github.com/ai-dynamo/dynamo ; notes: evidence/intake/server-frontier/notes/dynamo.md
evidence      code only
claims        KV router cost in blocks: prefill load + incoming prompt − cache credit weighted by tier (device 1.0, host 0.75, disk 0.25) + decode load; cheapest worker or softmax sampling, every term logged (lib/router/scheduler/src/selector/reference.rs). Index cuts a prefix match at the last boundary where every recurrent group holds a checkpoint (kv_cache_groups.rs:4-18, hybrid_prefix.rs). Prefill runs locally when uncached tokens are under 2048 and under 70% of the prompt (conditional_disagg.rs:17-23, 235-246). KVBM (G1-G4 tiers) removed; configuring it raises with migration text (components/src/dynamo/vllm/args.py:743-763). Supersedes the documentation-level reading in LIT-A-SCHED-40.
value_to_us   The tiered cost line is an admission score for a single node; the hybrid index rule matches SV-2.
disposition   idea only
repro         code public; not run
conflicts     LIT-A-SCHED-40 (v0.9.0 docs) described KVBM as current; the code at this pin has removed it
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-15
aspect        A-SERVE, A-PREFIX, A-SCHED
title         llm-d and llm-d inference scheduler (endpoint picker, prefix and load scorers, P/D decider)
authors       llm-d project contributors
venue         source code, github.com/llm-d/llm-d and github.com/llm-d/llm-d-inference-scheduler
date          pinned 3ad35e52af26 (2026-12-14) and 8e6ab2ff87b8 (2026-12-15)
links         https://github.com/llm-d/llm-d ; https://github.com/llm-d/llm-d-inference-scheduler ; notes: evidence/intake/server-frontier/notes/llm-d.md
evidence      code only
claims        Score = weighted sum of scorers clamped to [0,1]; prefix scorer is match ratio, load scorer 0.5*(1 − queue/128). The precise prefix index reproduces vLLM's block hash bit for bit (cbor-fnv or xxh64 seeded like PYTHONHASHSEED) and inserts speculative TTL hints at dispatch before the engine's events arrive. P/D split only when uncached tokens on the chosen endpoint reach a threshold, declined for endpoints whose NIXL transfers keep failing. Docs state decode endpoints of hybrid GDN/Mamba models cannot reuse a prefix received over P/D transfer.
value_to_us   If a router ever sits above our engine, the hash spec must be part of the ABI so it need not guess.
disposition   idea only
repro         code public; not run
conflicts     LIT-A-SERVE-14 models hybrid checkpoints in its index; llm-d excludes hybrid reuse after transfer
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-16
aspect        A-SERVE, A-PREFIX
title         LMCache: multiprocess KV cache server, tiers, CacheBlend
authors       LMCache contributors
venue         source code, github.com/LMCache/LMCache
date          pinned ec126cea6a00 (2026-12-15)
links         https://github.com/LMCache/LMCache ; notes: evidence/intake/server-frontier/notes/lmcache.md
evidence      code only
claims        Now a multiprocess cache server; 256-token chunks, blake3 rolling hash; if neither blake3 nor vLLM's hash loads it falls back to Python's builtin hash with only a warning (token_hasher.py:145-160). Four L1 media (DRAM, CXL, GPUDirect Storage, peer) and about 25 L2 adapters. On-disk files are raw tensor bytes with no header, reversible filenames, tmp-then-rename. Hybrid models: one key row per (object group x rank); an option stores the tail chunk because recurrent layers resume only where state was saved. CacheBlend works at token granularity with K-only re-RoPE. Storage-boundary compression K16/V8.
value_to_us   The unfull-chunk rule (store the state at prompt end) applies to SV-2. Headerless files are what SV-9 avoids.
disposition   idea only
repro         code public; not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-17
aspect        A-SERVE, A-PREFIX
title         Mooncake: Transfer Engine (topology-aware, sliced) and Mooncake Store
authors       Moonshot AI / kvcache-ai contributors
venue         source code, github.com/kvcache-ai/Mooncake
date          pinned 5bd74bcbf1d1 (2026-12-15)
links         https://github.com/kvcache-ai/Mooncake ; notes: evidence/intake/server-frontier/notes/mooncake.md
evidence      code only
claims        Topology matrix from sysfs PCIe distance and NUMA with preferred and available NIC sets (topology.cpp:518-735); transfers cut into 64 KiB slices across NICs with per-slice retry; with no RDMA device TCP is installed without a log line in the default branch (transfer_engine_impl.cpp:607-614). Store: two-phase put, readers see only COMPLETE replicas; eviction by lease, soft and hard pin and group at a 0.90 watermark. On-disk records carry a sequence number and CRC-32C with 4 KiB-aligned values; older metadata formats refused on load (storage_backend.h:285-292, 1734-1770).
value_to_us   The record format and group eviction (evict an attention-page run and its recurrent checkpoint together) are templates for SV-9 and SV-2.
disposition   idea only
repro         code public; not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-18
aspect        A-SERVE, A-MLX, A-KERN, A-SPEC, A-PREFIX
title         llama.cpp: server slots, ggml backend scheduler, ggml-metal, recurrent replay
authors       ggml-org contributors
venue         source code, github.com/ggml-org/llama.cpp
date          pinned 08c00f2becc8 (2026-12-15)
links         https://github.com/ggml-org/llama.cpp ; notes: evidence/intake/server-frontier/notes/llama.cpp.md
evidence      code only
claims        Graph object reused while every input reports can_reuse, n_kv padded to 256 (src/llama-context.cpp:2026-2092, llama-graph.h:938-980); Metal command buffers re-encoded each step, pipelines cached per function-constant variant, no indirect command buffers. Offline tuning tables per GPU family with bucketed shape keys (ggml-metal-tuning.*). Metal 4 tensor API and bf16 detected by compiling a dummy kernel at init (ggml-metal-device.m:1183-1280). Few-row MMA kernels for 2-16 rows (ggml-metal-common.cpp:52-165). Recurrent rollback by replay: one state plus the last ubatch's inputs (src/llama-memory-recurrent.cpp:107-130, 234-257). Checkpoints at chat-turn boundaries with thinning (tools/server/server-context.cpp:2727-2802). Any op a backend cannot run goes to the CPU silently (ggml/src/ggml-backend.cpp:1769-1773). RPC caches graph ids per device.
value_to_us   Probe by compile is the capability method for SV-1; replay rollback is one SV-3 arm; the silent CPU fallback is the counter-example.
disposition   baseline (PR-INF-1 Apple and CUDA arms); idea only for probe by compile
repro         code public; not run at this pin
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-19
aspect        A-SERVE, A-ADAPT, A-KERN
title         KTransformers: CPU/GPU heterogeneous MoE, injection rules, AMX kernels, kvc2
authors       kvcache-ai contributors
venue         source code, github.com/kvcache-ai/ktransformers
date          pinned 7090f7c1be00 (2026-12-15)
links         https://github.com/kvcache-ai/ktransformers ; notes: evidence/intake/server-frontier/notes/ktransformers.md
evidence      code only
claims        YAML rules, first match wins, map modules to an operator and device, with separate prefill and decode choices (archive/ktransformers/optimize/optimize.py:63-107); unmatched modules take a default silently. GEMM switch by closed form: mat_mul when qlen > 4*E/k, else vec_mul (operators/amx/moe.hpp:238-262). CPU work enqueued on the GPU stream as host callbacks so it joins stream order and graph capture (cpuinfer.h:84-120). W4A8/W8A8 on CPU with scales applied once per output tile; weights repacked at load. kvc2 prefix keys: chained XXH64 seeded with (model, quant, K/V, layer), binary search over page counts; disk K/V with O_DIRECT and persisted allocator metadata. "Deferred experts" merge output one layer late (inexact).
value_to_us   Prior art for per-phase rules in AtomaIntelligence, without provenance or refusal; the closed-form switch is the kind of rule our resolver should state.
disposition   idea only
repro         code public; not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

```text
id            LIT-A-SERVE-20
aspect        A-SERVE, A-KERN, A-SPEC, A-PREFIX
title         ExLlamaV3 (EXL3) and TabbyAPI
authors       turboderp and contributors; theroyallab contributors
venue         source code, github.com/turboderp-org/exllamav3 and github.com/theroyallab/tabbyAPI
date          pinned 813d9d3f1337 (2026-12-13) and 9c6010884402 (2026-12-13)
links         https://github.com/turboderp-org/exllamav3 ; https://github.com/theroyallab/tabbyAPI ; notes: evidence/intake/server-frontier/notes/exllamav3-tabbyapi.md
evidence      code only
claims        CUDA graphs captured per module; pointer-parameter sites recorded; each launch patches only changed nodes (exllamav3_ext/graph.cu:196-254). Gated-delta state kept in two rows per slot with a parity bit: full accept flips parity, partial accept replays the scan (gated_delta_net.py:48-140). KV hit usable only to the last recurrent checkpoint (pagetable.py:587-640), checkpoint interval a page multiple. 256-token pages, chained blake2b with optional tenant salt, leaf-first eviction. Disk cache fingerprint includes sampled weight bytes, format version, layout and K/V bits, records carry magic and crc32 (disk_cache.py:56-118). GEMM autotune persisted by device fingerprint, versioned, stale rejected (exl3_gemm.cu:57-115). Attention dispatch: ordered candidates, none → ValueError with a report. Trellis codes decoded in registers inside the GEMM. CUDA and ROCm only. Seed documented as "determinism is not guaranteed". TabbyAPI recreates the generator only after an engine-wide failure.
value_to_us   Patched graph nodes are the CUDA form of N1; the parity-row rollback is the simplest SV-3 arm; the persisted autotune rule is SV-8.
disposition   idea only
repro         code public; not run
conflicts     none
read_by       Claude (cloud session), 2026-12-15
```

### A-SERVE.3 What the summaries say when read together

Four things hold across the twenty. (1) The servers that lead on throughput do not make the host faster; they remove it from the step: the next step's tokens stay on the device and the host's inputs are replayed or patched rather than rebuilt. On Apple no one has done this yet. (2) Hybrid recurrent models force one rule on every cache: a prefix is usable only where every recurrent group holds a checkpoint, so where checkpoints come from (block-keyed slabs, forced chunk cuts, strides, agent divergence points) decides reuse. (3) The hardware key has converged on the platform's own architecture string, and the newest kernel selectors attach a contract to each kernel and refuse with reasons. (4) Bit identity between decode and verify is achievable inside one kernel family on one machine (oMLX, MAX); nobody claims it across machines, and nobody chains step receipts. Decisions drawn from this are in ONE_MIND §3.4.4 and §8.4.9, not here.

### A-SERVE.5 Addendum (2026-12-23): transport security and packet numbers (for ONE_MIND §3.4.2.2, packet XPORT)

Search record: opened on 2026-12-23 by an R22 research agent of the cloud session; the three entries below are the ones §3.4.2.2's position rests on. The card (`evidence/review/xport-r22.txt`, part 4.4) lists all thirty-two sources and what was named and not opened. The session that wrote this section reopened the first two and read again only what is claimed here.

```text
id            LIT-A-SERVE-21
aspect        A-SERVE
title         RFC 10024: Post-Quantum Traditional (PQ/T) Hybrid Key Agreement Mechanisms for TLS 1.3
authors       K. Kwiatkowski, P. Kampanakis, B. E. Westerbaan, D. Stebila
venue         IETF, Standards Track
date          2026-08
links         https://www.rfc-editor.org/rfc/rfc10024.html
evidence      standard; read through a summarising fetch
claims        Defines X25519MLKEM768 and two hybrids on NIST curves for TLS 1.3. In X25519MLKEM768 the ML-KEM part comes first. The analysis leans on the TLS 1.3 transcript, so the same construction may not be taken to be secure in another protocol.
value_to_us   The hybrid the Atlas paper asks for exists as a standard, and the rustls in Cargo.lock implements it. The warning is why the paper's own handshake needs its own proof.
disposition   the transport security to build (XPORT-3)
repro         not reproduced by us; no handshake was run
conflicts     none found
read_by       R22 research agent of the cloud session for Stewart, 2026-12-23; reopened by the building session the same day (summarising fetch)
```

```text
id            LIT-A-SERVE-22
aspect        A-SERVE
title         RFC 9001: Using TLS to Secure QUIC (section 5.4, header protection)
authors       M. Thomson, S. Turner (eds.)
venue         IETF, Standards Track
date          2021-05
links         https://www.rfc-editor.org/rfc/rfc9001.html
evidence      standard; sections 5.3, 5.4 and 6.6 read through a summarising fetch
claims        The packet number is masked with one block of the cipher under a key of its own, taken over a 16-byte sample of the ciphertext. The receiver unmasks it and opens with one attempt.
value_to_us   Shows that an index can travel without being readable, which is the premise the Atlas forward window rests on being false. The redesign in evidence/xport/atlas takes this shape.
disposition   design input
repro         the shape is used in our test bench; no interoperability was tried
conflicts     Remark 5 of the Atlas paper
read_by       R22 research agent of the cloud session for Stewart, 2026-12-23; reopened by the building session the same day (summarising fetch)
```

```text
id            LIT-A-SERVE-23
aspect        A-SERVE
title         RFC 9180: Hybrid Public Key Encryption
authors       R. Barnes, K. Bhargavan, B. Lipp, C. Wood
venue         IRTF, Informational
date          2022-02
links         https://www.rfc-editor.org/rfc/rfc9180.html
evidence      specification with a published analysis; sections 4.1, 5 and 9 read by the agent
claims        Seals messages to a recipient's public key. States that it gives no forward secrecy against theft of the recipient's key and leaves replay to the application.
value_to_us   What Definitions 9 and 10 of the Atlas paper amount to once the ratchet is set aside, and the thing a redesigned envelope has to beat before it earns a place.
disposition   baseline for XPORT-5
repro         not reproduced by us
conflicts     none found
read_by       R22 research agent of the cloud session for Stewart, 2026-12-23
```

### A-SERVE.4 Gaps

Listed in `evidence/intake/server-frontier/AUDIT.md` §7. No measurement of ours; every number in the notes is EXTERNAL. Shallow clones only; released wheels at older versions may behave differently.

---

## C-HAR — Long-horizon agent harnesses

Scope (ONE_MIND.md §4.0.1): long-horizon agent harnesses: planning, tool protocols, replay, self-improvement, receipts and audit. Source components: research-grade-harness, PLE-Harness, Elle harness. This section holds only the first deepdive of the aspect, packet A-2 (ONE_MIND.md §8.4.7), called A-HAR-2 below: which public task sets can serve PR-HAR-1 on the owner's machine. The packet text says A-HAR; the aspect id in §4.0.1 is C-HAR, so LIT ids read `LIT-C-HAR-nn`. Harness protocols, roster and replay are not covered here; a later deepdive of the aspect adds them as `C-HAR.1` and on.

### A-HAR-2: long-horizon task sets that run offline on 8 GB

#### A-HAR-2.0 Search record

| Field | Value |
|---|---|
| Read by | cloud session, 2026-12-15 |
| Question | Which open, published agentic or long-horizon benchmarks run fully offline on an 8 GB Apple M1 with a 0.8-billion-parameter model served locally, with a deterministic checker (no model-graded judging, no network at run time), under a licence that allows use? For each: what a task is, how many, how success is checked, what the environment needs, licence, whether a held-out split exists or can be cut by a fixed rule, typical horizon, and published scores of small models. |
| Families covered | SWE-bench; terminal and shell suites; tool-calling suites with executable or AST checks; web-navigation suites that run from local snapshots; text-game suites (Jericho, TextWorld, ScienceWorld, ALFWorld, TALES); planning suites with validators (PlanBench, ACPBench); long-context multi-step suites (RULER) and the agent suites that are adjacent (AppWorld, tau-bench, InterCode, BrowseComp-Plus). |
| Sources | arXiv abstract, HTML and PDF pages; GitHub repositories and READMEs; the Berkeley function-calling project pages; Hugging Face model cards. Search was by public benchmark name and topic only. |
| How each source was read | Every page was read through a fetch service that answers a question about the page with a machine-made summary; it did not return the page verbatim. So every number below is "as summarized" and is not a verbatim reading. The service states a stored-copy date for most pages; those dates are in A-HAR-2.6 and are earlier than the read date above. No page was a live fetch, so a page may have changed since its copy date. |
| Marks | **UNVERIFIED** = not established from a primary source in this pass; never to be used as fact. **‡** = a figure that came from a table the summary did not show in full, or that the service flagged as truncated. |
| Reproduced by us | Nothing. Every `repro` field says so. |
| Fetch failures | The Berkeley repository's tree page refused automated access (robots); its README and LICENSE were read from the raw files instead. One OpenReview page returned a browser check and nothing else. |

#### A-HAR-2.1 What this repository already fixes (for comparison only)

| Id | Fact | Label | Where |
|---|---|---|---|
| H-1 | PR-HAR-1 compares `om-harness` with a frozen roster on the same model, endpoint and budgets; task sets are public and "never tuned on"; metrics are task success, tokens, wall time, tool calls, replay fidelity, audit completeness. | DESIGNED | ONE_MIND.md §6, PR-HAR-1 |
| H-2 | The standard model is Qwen3.5-0.8B as `mlx-community/Qwen3.5-0.8B-8bit` and `-4bit`, on an Apple M1 with 8 GB. | DECIDED (owner, 2026-12-13) | ONE_MIND.md §3.4 |
| H-3 | Measured decode on this machine with mlx-lm: 58.4 tok/s (8-bit) and 100.7 tok/s (4-bit). Published community runs of the 8-bit model on an M1 8 GB: about 62 tok/s decode and about 840 tok/s prefill at 1k context, 1.8 GB peak, 2.4 GB at 16k. | MEASURED (R-009); the published figures are EXTERNAL | ONE_MIND.md §3.4, §9 |
| H-4 | Metal recommends a working set of 5,726,633,984 B on this machine. | MEASURED (R-006, L20) | ONE_MIND.md §9 |
| H-5 | G-STAT: at least 5 interleaved rounds per cell, median with bootstrap 95% CI, a win needs the CI to exclude parity. | GATE | ONE_MIND.md §5, §7.5 |

#### A-HAR-2.2 The candidates in one table

Verdicts: **feasible** = runs on the machine as published; **feasible with cuts** = runs if named categories or components are dropped; **not feasible** = fails a stated constraint. "0.8B-class figure" is the nearest published number for a model this small, with its size. A dash means none was found.

| Candidate | Task unit and count | Checker | Environment | Licence | Split | Horizon | 0.8B-class figure | Verdict |
|---|---|---|---|---|---|---|---|---|
| SWE-bench (Full, Lite, Verified) | a repository issue plus a codebase; 2,294 (Full), 500 (Verified); Lite count not read | the issue's tests run in a container after the patch | Docker required; recommended x86_64, 120 GB free, 16 GB RAM, 8 cores; arm64 "experimental"; clones and registry pulls | MIT | Verified is a fixed 500 subset; a rule can cut more | long (tens of tool calls; not read in this pass) | none below 4B found; Qwen3.5-4B 44.8% on Verified (third-party card, mini-SWE-agent); SWE-Gym-7B 10.6% | **not feasible** (8 GB, Docker image set, disk) |
| Terminal-Bench 2.0 | one terminal task with its own container; 89 | a hidden pytest run in the container | Docker (Harbor harness); the paper lets agents use the internet | Apache-2.0 (repository); paper CC BY 4.0 | none stated | long | Qwen3.5-4B base: 1 of 31 tasks resolved, mean 26.2% of tests passed (a third-party dataset card) | **not feasible** (Docker, network assumed, floor at 4B) |
| Long-Horizon-Terminal-Bench | one terminal task, hundreds of episodes; 46 | in-container grader, weighted sub-scores | Docker, Harbor format | not stated | none stated | hundreds of episodes | none; strongest model 28.3% at R ≥ 0.95 | **not feasible** (licence not stated, Docker, scale) |
| BFCL (Berkeley function calling) | one prompt with function docs, or a multi-turn session over a state backend | AST match for single turn; state and response checks for multi-turn; no model judge | Python ≥3.10; local server option; the web-search category needs a SerpAPI key and network | Apache-2.0 | a fixed rule can cut it (the hash rule in the amendment) | one call (single turn); several turns (multi-turn base, 200 entries) | Qwen3-0.6B (prompt): non-live 67.78%, live 58.86%, multi-turn 1.38%, overall 45.76% (third-party); Qwen3.5-0.8B BFCL-V4 25.3 (vendor card, thinking mode) | **feasible with cuts** (drop web search and memory categories; multi-turn will floor) |
| tau-bench / tau2-bench | a customer-service dialogue in airline or retail | database state comparison (not confirmed on the page read) | an LLM plays the user; default `gpt-4o` over an API | MIT | not stated | long dialogue | Qwen3.5-0.8B TAU2 11.6 (vendor card, thinking mode) | **not feasible** (user is a model, network) |
| AppWorld | a task in 9 simulated apps with 457 APIs; 750 | database-state unit tests, with collateral-damage checks | Python ≥3.11, runs in process, Docker optional; data download size not stated | Apache-2.0, with an encryption rule on redistribution | `train`, `dev`, `test_normal`, `test_challenge` | long; the agent writes code | none; GPT-4o about 49% (normal) and 30% (challenge) in the paper | **feasible with cuts**, not chosen (code-writing at 0.8B is expected to floor; no small-model figure) |
| WebArena | a task on five self-hosted sites; 812 | functional-correctness evaluators (details not read) | Docker sites; 1,000 GB root volume recommended; the map backend alone needs about 180 GB | Apache-2.0 | none stated | long | none; best GPT-4 agent 14.41% in the paper | **not feasible** (disk, memory) |
| MiniWoB++ | a small synthetic web page task; over 100 environments | reward from the page state, time-scaled by default; raw and binary variants exist | Python ≥3.10, Selenium, Chrome and a matching ChromeDriver; DOM observation (screenshot also supplied); maintenance mode | MIT | none stated; a fixed rule can cut it | short (few actions per task; not read) | none below 9B; A3-Qwen3.5-9B 69.0 on the BrowserGym MiniWoB++ leaderboard | **feasible with cuts** (browser beside the model on 8 GB; reward variant fixed) |
| WebShop | find and buy a product; 12,087 instructions over 1.18 M products | reward rule not read | Python 3.8, Java, spaCy model, data and index build at setup; a 1,000-product small mode | MIT (sidebar); LICENSE.md not read | not stated | medium | none; best model 29% in the 2022 paper | **feasible with cuts**, not chosen (setup downloads of unread size, reward rule unread) |
| TALES (TextWorld, TextWorldExpress, ALFWorld, ScienceWorld, Jericho) | a text game; 122 (10, 16, 12, 30, 54) | each game's own scoring, 0 to 100 | `pip install tale-suite`; Python ≥3.12; Java ≥1.8 for TextWorldExpress and ScienceWorld; a Docker image is optional | MIT | not stated; seeds and folds exist in some members | 100 steps per game in the main evaluation | **Qwen3.5-0.8B (reasoning capped at 1,024 tokens): TALES 0.7; TextWorldExpress 0.0; ScienceWorld 2.3; Jericho 0.3**; Llama-3.2-1B: TextWorldExpress 19.0, ScienceWorld 2.4 ‡ | **feasible with cuts** (TextWorldExpress and ScienceWorld only; floor expected) |
| TextWorldExpress | 5 to 9 fast generated games (page text inconsistent) | the game's score, per-game rules partly read | `pip install textworld-express`, Java 1.8 | Apache-2.0 | `gameFold` train, dev, test; seed argument | short to medium | see TALES row | **feasible** |
| ScienceWorld | 30 task types in 10 families; about 7,207 variations (our sum of the README table) | the environment's score | Java 1.8+, Python 3.8+; pip | Apache-2.0 | not read | long (up to the step cap) | see TALES row | **feasible** (splits UNVERIFIED) |
| TextWorld | generated games, `tw-make` with a seed | the game's reward | Python 3.9 to 3.12, Linux or macOS, system libraries; Windows via Docker | MIT (third-party parts GPL and Artistic) | seeds | short to medium | TALES: 0.0 for both small models | **feasible with cuts**, not chosen (floor) |
| ALFWorld | household task in text form | the game's win condition | text-only `pip install alfworld`; data via `alfworld-download` (size not stated); Python 3.9; arm Macs need an x86 conda subdirectory | MIT (Fast Downward GPL-3.0) | `train`, `valid_seen`, `valid_unseen` is standard but its counts were not on the page read | medium | TALES: 0.0 for both small models | **feasible with cuts**, not chosen (floor, setup) |
| Jericho | a human-written interactive fiction game; 54 in TALES | in-game score | Linux and Python ≥3.12 documented; macOS not documented; you supply the story files | GPL-2.0 (library); story files are commercial | none | up to 500 steps for the strongest models | TALES: 0.3 | **not feasible** (licence of the game files, floor) |
| PlanBench | a PDDL-derived planning question; Blocksworld 600, Logistics 285, Mystery variants | VAL plan validator | Python; VAL (BSD-3-Clause) built from source | MIT (repository) | fixed instance files | one plan, many steps in the plan | none; GPT-4 34.3% on plan generation in the paper | **feasible with cuts**, not chosen (no small-model figure; one call per task) |
| ACPBench | multiple-choice and boolean questions on action, change and planning; 7 task types over 13 domains | answer match | not read | not read | not read | one question | none | **not chosen** (not agentic) |
| RULER | a synthetic long-context task, seeded; 13 configurations in 4 categories | an automatic metric (string-based; not confirmed) | Python; needs downloads of essays and QA sets; Docker deprecated | Apache-2.0 | seeds | one call per task | none | **not chosen** (one call, no loop to compare) |
| InterCode | a Bash, SQL, Python or CTF task | reward from the environment | Docker required | MIT | 24 Bash test items in the example | short | none | **not feasible** (Docker; counts not read) |
| BrowseComp-Plus | a hard research question over a fixed 100K-document corpus; 830 | an LLM judge (Qwen3-32B) | Java 21, flash-attn, GPUs for retrieval models | MIT | not stated | long | none | **not feasible** (model-graded) |
| BALROG | game environments (the abstract names NetHack among them) | game progress | not read | not read | not read | long | none | **not chosen** (not read beyond the abstract) |

#### A-HAR-2.3 Summaries

Blocks follow ONE_MIND.md §4.7. Entries 01 to 08 are the families the packet named; 09 onward are the adjacent suites and the model cards that set the floor.

```text
id            LIT-C-HAR-01
aspect        C-HAR
title         SWE-bench: Can Language Models Resolve Real-World GitHub Issues? (title from memory, not on the page read: UNVERIFIED)
authors       UNVERIFIED (the page summary did not list them)
venue         arXiv:2310.06770 (v3); venue not stated on the page read
date          submitted 10 Oct 2023; v3 revised 11 Nov 2024
links         https://arxiv.org/abs/2310.06770 ; https://github.com/SWE-bench/SWE-bench (commit unknown)
evidence      preprint (paper); code only (harness)
claims        2,294 task instances from 12 Python repositories; best model in the original paper, 1.96%. Repository: MIT licence; Verified is 500 problems that engineers confirmed are solvable; Docker required; recommended x86_64 with at least 120 GB free storage, 16 GB RAM and 8 CPU cores; arm64 support is "experimental" and needs a local image build. Data is loaded from Hugging Face and the task repositories are cloned during setup, and an image check talks to a registry, so the harness assumes network at setup. How success is checked was not on either page; the paper's abstract says only that the model edits the codebase to address the issue.
value_to_us   Bears on PR-HAR-1 task choice only: it is the standard long-horizon agent suite, and it fails the machine constraint. Small-model reference points found (none below 4B): Qwen3.5-4B 44.8% on Verified with mini-SWE-agent, 500 issues (LIT-C-HAR-20, a third-party card); SWE-Gym-7B 10.6% on Verified (LIT-C-HAR-21).
disposition   reject for this machine (Docker image set, disk, RAM); a cloud tier could run it, which is outside packet A-2
repro         code public; not reproduced by us
conflicts     none
read_by       cloud session, 2026-12-15; summary of the page (‡ for sizes)
```

```text
id            LIT-C-HAR-02
aspect        C-HAR
title         Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces
authors       UNVERIFIED (author list was cut off in the page read)
venue         arXiv:2601.11868 (v1); ICLR 2026 per the proceedings listing found by search
date          submitted 17 Jan 2026 per the search result; v1 read
links         https://arxiv.org/abs/2601.11868 ; https://github.com/laude-institute/terminal-bench (commit unknown)
evidence      peer reviewed (ICLR 2026, per the listing); code only for the harness
claims        Terminal-Bench 2.0 has 89 tasks selected from 229 contributed ones; each has its own environment, a human-written solution and tests. Frontier agents score below 65%: GPT-5.2 with Codex CLI about 63%, another frontier model with Terminus 2 58%; the best open-weight model, Kimi K2 Thinking, 36%; "smaller models" about 15% with none named ‡. The paper says agents may use the internet to install packages and search. Repository (v1 line, "about 100 tasks", beta): Apache-2.0; needs `uv` and Docker; every task has a test script. The paper page is marked CC BY 4.0.
value_to_us   The standard shell-task suite, and the one most harnesses report. It needs containers per task and assumes network, so it fails "offline on 8 GB". A third-party Terminal-Bench 2.0 run of Qwen3.5-4B base with the Terminus-2 prompt on 31 tasks resolved 1 task (LIT-C-HAR-20), so a 0.8B model is expected to sit on the floor (UNVERIFIED: no 0.8B run found).
disposition   reject for this machine
repro         code public; not reproduced by us
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the abstract, HTML and PDF pages (‡ for the table figures, which were cut off)
```

```text
id            LIT-C-HAR-03
aspect        C-HAR
title         Long-Horizon-Terminal-Bench: Testing the Limits of Agents on Long-Horizon Terminal Tasks with Dense Reward-Based Grading
authors       UNVERIFIED
venue         arXiv:2607.08964
date          unknown (id implies 2026-07)
links         https://arxiv.org/pdf/2607.08964 ; project page https://zli12321.github.io/LHTB/
evidence      preprint
claims        46 long-horizon tasks in nine categories; each task is meant to take hundreds of episodes and tens of minutes to hours. An in-container grader scores weighted sub-tasks in [0, 1]; a task counts as resolved at 0.95. Each task is a Harbor-format Docker task with a hidden verifier. Strongest model 28.3% at 0.95; the mean over 17 models 6.4%; the cheapest model about $3.62 per task. No licence was stated; the code was announced as to be released.
value_to_us   Confirms that the long end of terminal work floors even large models. No small-model figures, no licence, Docker per task.
disposition   reject
repro         not released at the time of the page copy; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summary of the PDF
```

```text
id            LIT-C-HAR-04
aspect        C-HAR
title         The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models
authors       Patil et al.; full list UNVERIFIED
venue         ICML 2025, PMLR 267 (the page title carries the id "patil25a")
date          2025; leaderboard page states "V4, last updated 2026-04-12"
links         https://proceedings.mlr.press/v267/patil25a.html ; https://github.com/ShishirPatil/gorilla (the `berkeley-function-call-leaderboard` folder; commit unknown); https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html ; https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html ; https://pypi.org/project/bfcl-eval/2025.8.5/
evidence      peer reviewed (paper); code only (harness)
claims        The paper's abstract names an AST evaluation method, serial and parallel calls across languages, abstention, and stateful multi-step settings. Categories in the repository: `simple_python`, `simple_java`, `simple_javascript`, `multiple`, `parallel`, `parallel_multiple`, `irrelevance`, `live_*` (user-contributed), `multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`, `multi_turn_long_context`, `memory_kv`, `memory_vector`, `memory_rec_sum`, `web_search_base`, `web_search_no_snippet`; the web-search tests need a SerpAPI key and the no-snippet variant needs network. Multi-turn (V3 blog): 200 entries in each of base, missing function, missing parameter and long context, plus 200 composite, 800 augmented in all; backends are Vehicle Control, Trading, Travel Booking, a file system, Message, Twitter, Ticket and Math; each entry is checked at the end of every turn by a state check (backend state against the expected state, attributes starting with "_" ignored) and a response check (the call path against labelled minimal paths, subset matching), and an entry passes only if both pass in all turns; an entry that hits the step limit is marked wrong (the limit's value was not on the page). Single-turn counts on the V1 blog page: simple Python 400, multiple 200, parallel 200, parallel multiple 200; those counts were for V1 and the blog's own totals did not reconcile, so current counts are UNVERIFIED. Local models: `bfcl generate --backend vllm` or `sglang`, or an existing server with `--skip-server-setup`; Python ≥3.10; the repository's data and statistics are stated as Apache-2.0 and the LICENSE file is Apache-2.0.
value_to_us   The only candidate with a deterministic checker, an offline local-server path, a permissive licence and a published figure for a model in the same size range. Its single-turn categories are not long-horizon; its multi-turn base category is the multi-step part and is expected to floor (LIT-C-HAR-17).
disposition   adopt as the first suite, with cuts (drop web search and memory; fix the category list before any run)
repro         code public; not reproduced by us
conflicts     LIT-C-HAR-17 and LIT-C-HAR-18 disagree on Qwen3-0.6B (45.76% overall in prompt mode against 44.1 to 46.4 on V3); the two use different BFCL versions and modes
read_by       cloud session, 2026-12-15; summaries of the paper page, the repository README, TEST_CATEGORIES.md and the two blog pages
```

```text
id            LIT-C-HAR-05
aspect        C-HAR
title         tau-bench (repository)
authors       Sierra Research; paper not read in this pass
venue         code only; no paper read
date          unknown
links         https://github.com/sierra-research/tau-bench (commit unknown)
evidence      code only
claims        MIT. Airline and retail environments. The user is played by an LLM, default `gpt-4o` through an API, and runs need provider keys. The README says its tasks are not updated and points to a successor repository (tau2/tau3) with fixed tasks. Task count and reward rule were not on the page.
value_to_us   The user is a model and the default path needs a network. A deterministic, offline run would have to replace the simulated user, which changes the benchmark. Qwen3.5-0.8B's vendor-reported TAU2 figure is 11.6 (thinking mode; LIT-C-HAR-19), produced with whatever user model the vendor used (UNVERIFIED).
disposition   reject
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summary of the README
```

```text
id            LIT-C-HAR-06
aspect        C-HAR
title         AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents (title from memory, not on the page read: UNVERIFIED)
authors       UNVERIFIED
venue         arXiv:2407.18901
date          unknown
links         https://arxiv.org/abs/2407.18901 ; https://github.com/StonyBrookNLP/appworld (commit unknown)
evidence      preprint (paper); code only
claims        9 apps through 457 APIs, about 100 fictitious users, 750 tasks; success by state-based unit tests that also detect collateral damage; GPT-4o solves about 49% of normal and 30% of challenge tasks. Repository: Apache-2.0 with an added rule that redistribution, derivatives included, must be encrypted; Python ≥3.11; `pip install appworld`, `appworld install`, `appworld download data`; the environment runs in process with no server; splits `train`, `dev`, `test_normal`, `test_challenge`, where only train and dev expose ground truth; users are asked not to tune on test sets. Download size and RAM were not stated.
value_to_us   A true long-horizon tool-use suite with a state-based checker that runs offline once installed. The agent writes code against APIs, which a 0.8B model is not expected to do (UNVERIFIED: no small-model figure found; the page read for a leaderboard listed only 33B and larger models).
disposition   idea only for a larger model; not chosen at 0.8B
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the abstract, the README and a leaderboard page
```

```text
id            LIT-C-HAR-07
aspect        C-HAR
title         WebArena: A Realistic Web Environment for Building Autonomous Agents (title from memory, not on the page read: UNVERIFIED)
authors       UNVERIFIED
venue         arXiv:2307.13854
date          unknown
links         https://arxiv.org/abs/2307.13854 ; https://github.com/web-arena-x/webarena ; https://github.com/web-arena-x/webarena/blob/main/environment_docker/README.md
evidence      preprint (paper); code only
claims        812 examples scored by functional correctness; best GPT-4 agent 14.41% against 78.24% for humans (paper). Repository: Apache-2.0; Playwright; self-hosted shopping, shopping-admin, forum, GitLab, Wikipedia (Kiwix), map and homepage sites on fixed ports; a recommended 1,000 GB root volume; the map backend alone about 180 GB; the environment must be rebuilt from its images after a full evaluation. Evaluator rules were not on the pages read.
value_to_us   The standard web-navigation suite and the model for "run from local snapshots", but its snapshots are far beyond 8 GB.
disposition   reject for this machine
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the abstract, the README and the environment README
```

```text
id            LIT-C-HAR-08
aspect        C-HAR
title         MiniWoB++ (miniwob-plusplus) and its BrowserGym leaderboard slice
authors       Farama Foundation (library); the extension paper is arXiv:1802.08802, Liu, Guu, Pasupat, Shi, Liang
venue         library docs and a leaderboard page; the arXiv paper is ICLR 2018 (the docs name it as the MiniWoB++ citation)
date          leaderboard page: released 2023-08-14, updated 2026-08-11
links         https://github.com/Farama-Foundation/miniwob-plusplus ; https://miniwob.farama.org/ ; https://miniwob.farama.org/content/reward/ ; https://miniwob.farama.org/content/observation_space/ ; https://benchmarklist.com/benchmarks/miniwob/ ; https://github.com/ServiceNow/BrowserGym
evidence      code only; the leaderboard page is a third-party listing
claims        MIT; "over 100 web interaction environments"; Python ≥3.10 on Linux or macOS; Selenium with Chrome or Chromium and a matching ChromeDriver; the library is in maintenance mode. Observations carry the task text, the fields, a screenshot and the visible DOM elements. The reward is 0 during an episode and in [-1, 1] at termination; by default a positive reward is scaled by the time left, and `get_raw_reward`, `get_binary_reward` and `get_thresholded_reward` remove the time scaling or the partial credit; whether a fixed seed reproduces the task was not on the page. BrowserGym lists MiniWoB beside WebArena and others and needs Playwright. Leaderboard (BrowserGym MiniWoB++ slice): best 74.9, A3-Qwen3.5-9B 69.0, GPT-5-nano 64.8, GPT-4o-mini 56.6, the lowest listed; no model under 9B.
value_to_us   The cheapest web-interaction suite to run from local pages. The time-scaled default reward is not deterministic, so a fixed variant (raw or binary) must be named before any run. No figure exists for a sub-9B model, so a floor cannot be read in advance (UNVERIFIED).
disposition   challenger arm for the third suite, conditional on a pilot
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the README, three documentation pages, the BrowserGym README and the leaderboard page
```

```text
id            LIT-C-HAR-09
aspect        C-HAR
title         TALES: Text Adventure Learning Environment Suite
authors       Christopher Zhang Cui, Xingdi Yuan, Ziang Xiao, Prithviraj Ammanabrolu, Marc-Alexandre Côté
venue         arXiv:2504.14128 (v5)
date          submitted 2025-04-22; v5 dated 2026-12-01
links         https://arxiv.org/abs/2504.14128 ; https://github.com/microsoft/tale-suite (commit unknown)
evidence      preprint; code only for the suite
claims        122 games: TextWorld 10, TextWorldExpress 16, ALFWorld 12, ScienceWorld 30, Jericho 54. Each game is scored 0 to 100 by its own rules and tasks are weighted equally; 100 steps per game in the main evaluation, with some 300-step and two 500-step runs. Top agents "fail to achieve 25%" on the human-written games within 100 steps. Table 4 (as summarized, read twice with the same figures): Qwen3.5-0.8B with reasoning capped at 1,024 tokens: TextWorld 0.0, TextWorldExpress 0.0, ALFWorld 0.0, ScienceWorld 2.3, Jericho 0.3, TALES 0.7; Qwen3.5-2B (1,024): 0.0, 31.3, 0.0, 3.3, 0.5, 5.1; Llama-3.2-1B-Instruct: 0.0, 19.0, 0.0, 2.4, 0.6, 3.3; Qwen2.5-7B-Instruct: 27.7, 45.6, 0.0, 12.6, 0.7, 11.7; Llama-3.1-8B-Instruct: 29.7, 50.3, 0.0, 15.7, 2.3, 13.9. For games with restrictive licences the authors release only actions, seeds and scores. The repository: MIT; Python ≥3.12; Java ≥1.8 for TextWorldExpress and ScienceWorld; an optional Docker image; replay from a log with `--continue-from` is deterministic and re-checks observations against the logged trajectory; wandb and API access are optional uses.
value_to_us   The one published long-horizon figure for the exact model: TALES 0.7 out of 100 for Qwen3.5-0.8B. It says plainly where the floor is. TextWorldExpress and ScienceWorld are the members that run from pip with Java only. The suite's scoring is not a success rate; a full-completion rate must be derived from the environment's own terminal flag (UNVERIFIED that every member exposes one).
disposition   adopt as the second suite, TextWorldExpress and ScienceWorld members only
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the abstract page, the PDF, the HTML page and the repository README
```

```text
id            LIT-C-HAR-10
aspect        C-HAR
title         TextWorld: A Learning Environment for Text-based Games, and TextWorldExpress (title from memory, not on the page read: UNVERIFIED)
authors       TextWorld: Microsoft authors, list UNVERIFIED; TextWorldExpress: cognitiveailab
venue         arXiv:1806.11532 (TextWorld); repositories for both
date          unknown for both
links         https://arxiv.org/abs/1806.11532 ; https://github.com/microsoft/TextWorld ; https://github.com/cognitiveailab/TextWorldExpress
evidence      preprint (TextWorld); code only (both)
claims        TextWorld: a sandbox for RL agents on text games that tracks state and assigns reward, with a generator that controls difficulty and scope; `tw-make custom` takes room count, object count, quest length and a seed; MIT, with Inform7 (Artistic 2.0), Jericho (GPL-2.0) and Fast Downward (GPL-3.0) named as third-party parts; Python 3.9 to 3.12 on Linux and macOS. TextWorldExpress: Apache-2.0; Java 1.8; `pip install textworld-express`; `reset` takes a `seed` and a `gameFold` of train, dev or test; the page lists CookingWorld, TextWorld Commonsense, Coin Collector, Map Reader, Arithmetic, Sorting, Simon Says and Pecking Order (its own count of "4" does not match its list); scoring rules were given for Map Reader, Arithmetic and Sorting only; it states the core runs millions of steps per second and the Python interface about ten times slower. Whether the same seed always gives the same game was not stated.
value_to_us   The cheapest source of an unbounded, seedable, held-out-able task stream: folds already separate the content (for CookingWorld, ingredients; for TWC, object lists), which is the nearest thing to a held-out split by construction. Reproducibility from a seed must be tested before any run (UNVERIFIED).
disposition   adopt (TextWorldExpress) inside the second suite; TextWorld itself not chosen (0.0 for both small models in LIT-C-HAR-09)
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the two READMEs and the abstract page
```

```text
id            LIT-C-HAR-11
aspect        C-HAR
title         ScienceWorld: Is your Agent Smarter than a 5th Grader? (title from memory, not on the page read: UNVERIFIED)
authors       UNVERIFIED
venue         arXiv:2203.07540
date          unknown
links         https://arxiv.org/abs/2203.07540 ; https://github.com/allenai/ScienceWorld (commit unknown)
evidence      preprint; code only
claims        An interactive text environment at an elementary-science level; the abstract's headline is that a 1.5-million-parameter agent trained interactively for 100k steps beat an 11-billion-parameter model trained on millions of expert demonstrations. Repository: Apache-2.0; Java 1.8+ and Python 3.8+; 30 task IDs in 10 families; per-task variation counts from 10 (task 8-2) to 1,386 (task 9-2), about 7,207 in all by our sum of the README table; the page did not state splits, scoring or offline use, and the macOS steps were not shown.
value_to_us   A long-horizon, deterministic-by-construction suite with thousands of variations. At 0.8B the TALES figure is 2.3 average score (LIT-C-HAR-09). Whether train, dev and test variation lists exist in the pinned release is UNVERIFIED.
disposition   adopt inside the second suite, with its split rule fixed by the amendment
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the abstract page and the README
```

```text
id            LIT-C-HAR-12
aspect        C-HAR
title         ALFWorld (repository)
authors       the ALFWorld authors; paper not read in this pass
venue         code only
date          unknown
links         https://github.com/alfworld/alfworld
evidence      code only
claims        MIT (Fast Downward is GPL-3.0). `pip install alfworld[full]` in Python 3.9; the plain install is the text version, the visual and embodied modes need more; data from `alfworld-download` into `~/.cache/alfworld/` with the size not stated; on arm Macs the page suggests an x86 conda subdirectory; its tested hardware was 16 GB RAM with a GPU. Counts of games and the six task types were not on the page.
value_to_us   TALES scores both small models 0.0 on its 12 ALFWorld games (LIT-C-HAR-09), so it adds cost and setup and no signal at this size.
disposition   reject for now (floor)
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summary of the README
```

```text
id            LIT-C-HAR-13
aspect        C-HAR
title         Interactive Fiction Games: A Colossal Adventure (Jericho) (title from memory, not on the page read: UNVERIFIED)
authors       UNVERIFIED (the abstract page summary did not state them)
venue         arXiv:1909.05398; repository https://github.com/microsoft/jericho
date          unknown
links         https://arxiv.org/abs/1909.05398 ; https://github.com/microsoft/jericho
evidence      preprint; code only
claims        The abstract describes a learning environment for human-made interactive fiction; no game count on the page read. Repository: GPL-2.0; Linux and Python ≥3.12 are the stated requirements and macOS is not documented; users supply the story files (the example loads `zork1.z5`). TALES: 54 Jericho games; the strongest agents stay under 25% of the maximum score in 100 steps, and non-thinking models hit the 100-step cap unfinished in 99.2% of trajectories.
value_to_us   Fails on two counts here: the story files are commercial or restricted (TALES says it releases only actions, seeds and scores for such games), and the 0.8B figure is 0.3.
disposition   reject (licence of the game files; floor)
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the abstract page, the README and LIT-C-HAR-09
```

```text
id            LIT-C-HAR-14
aspect        C-HAR
title         PlanBench: An Extensible Benchmark for Evaluating Large Language Models on Planning and Reasoning about Change (title from memory, not on the page read: UNVERIFIED)
authors       UNVERIFIED
venue         arXiv:2206.10498; repository https://github.com/karthikv792/LLMs-Planning
date          unknown
links         https://arxiv.org/abs/2206.10498 ; https://github.com/karthikv792/LLMs-Planning ; https://github.com/KCL-Planning/VAL
evidence      preprint; code only
claims        Eight test cases (plan generation, cost-optimal planning, plan verification, reasoning about plan execution, robustness to goal reformulation, plan reuse, replanning, plan generalization). Blocksworld 600 instances, Logistics 285, plus obfuscated Mystery variants; the paper states "We used the Fast-Downward system as the planner and VAL as the plan validator". Paper results: GPT-4 34.3% (206 of 600) and InstructGPT-3 6.8% on Blocksworld plan generation. Repository: MIT; its later table lists 600 each for Blocksworld, Mystery and Randomized Mystery and 110 for Blocksworld Hard, with the smallest listed model LLaMA-3 70B (34.16% Blocksworld). VAL: BSD-3-Clause; builds on macOS with Xcode tools, cmake, make and bison, with a flex workaround.
value_to_us   The planning suite with a real validator and a permissive licence. One plan per task, so the harness has little to do; no figure below 70B on the benchmark itself.
disposition   idea only
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the abstract, the PDF (first 100,000 characters), the repository README and the VAL README
```

```text
id            LIT-C-HAR-15
aspect        C-HAR
title         ACPBench: Reasoning about Action, Change, and Planning
authors       UNVERIFIED
venue         arXiv:2410.05669
date          unknown
links         https://arxiv.org/abs/2410.05669 ; https://ibm.github.io/ACPBench (named on the page, not read)
evidence      preprint
claims        7 reasoning task types over 13 planning domains; problems come from formal-language domain descriptions so answers are provably correct and more can be generated; 22 LLMs and one reasoning model were tested; multiple-choice and boolean formats. Question counts, protocol and small-model results were not on the page.
value_to_us   Planning knowledge questions, not agent episodes; the harness is not exercised.
disposition   reject for PR-HAR-1 (not agentic)
repro         code not checked; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summary of the abstract page
```

```text
id            LIT-C-HAR-16
aspect        C-HAR
title         Two small-model planning papers: VOLTS (PMLR v318) and "Exploring and Benchmarking the Planning Capabilities of Large Language Models"
authors       VOLTS: Massad et al. (page id "massad26a"); the second: UNVERIFIED
venue         PMLR 318; arXiv:2406.13094
date          unknown
links         https://proceedings.mlr.press/v318/massad26a.html ; https://arxiv.org/pdf/2406.13094
evidence      peer reviewed (VOLTS); preprint
claims        VOLTS: Llama 3.1 8B at 4 bits on 2,000 problems (500 each from Blocksworld, Logistics, DriverLog, Rover) with a symbolic validator inside decoding: valid plans for 76% of tasks, against 7% for GPT-4o and 0.13% for a fine-tuned baseline without in-loop validation. The second paper: Blocksworld, Logistics and Mini-Grid in PDDL and natural language, plans checked with a PDDL verifier that cites VAL; models are Gemini and GPT-4 Turbo and Gemma 2 27B; no dataset licence on the page.
value_to_us   Shows that a validator inside the loop moves small-model planning from near zero to most tasks. That is a harness effect, which is what PR-HAR-1 wants to see, but it was measured at 8B and only in planning.
disposition   idea only
repro         not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the abstract page and the PDF
```

```text
id            LIT-C-HAR-17
aspect        C-HAR
title         TinyLLM: Evaluation and Optimization of Small Language Models for Agentic Tasks on Edge Devices
authors       UNVERIFIED
venue         arXiv:2511.22138
date          unknown
links         https://arxiv.org/pdf/2511.22138
evidence      preprint
claims        BFCL results, Table I (as summarized; the page flags its own column labels and Tables III and IV as inconsistent with the text): Qwen3-1.7B (prompt) overall 55.49%, live 63.48%, non-live 80.03%, multi-turn 16.88%; xLAM-2-1b-fc-r (function-calling mode) 53.97%, 61.57%, 72.42%, 8.38%; Qwen3-0.6B (prompt) 45.76%, 58.86%, 67.78%, 1.38%; TinyLlama-1.1B 19.73% with 0.00% multi-turn.
value_to_us   The best third-party figure for a sub-1B model on BFCL by category: single-turn well above zero, multi-turn at the floor.
disposition   baseline (expected-floor evidence)
repro         not reproduced
conflicts     LIT-C-HAR-18 (different BFCL version and mode)
read_by       cloud session, 2026-12-15; summary of the PDF
```

```text
id            LIT-C-HAR-18
aspect        C-HAR
title         Qwen3 Technical Report
authors       Qwen Team
venue         arXiv:2505.09388
date          unknown
links         https://arxiv.org/pdf/2505.09388
evidence      technical report
claims        BFCL v3, Tables 19 and 20 (as summarized; the page copy covered the first 100,000 of 117,912 characters): Qwen3-0.6B 46.4 (thinking) and 44.1 (non-thinking); Qwen3-1.7B 56.6 and 52.2.
value_to_us   Vendor figures for the previous generation of the same size class.
disposition   baseline
repro         not reproduced
conflicts     LIT-C-HAR-17
read_by       cloud session, 2026-12-15; summary of the PDF
```

```text
id            LIT-C-HAR-19
aspect        C-HAR
title         Model cards: Qwen3.5-0.8B, Qwen3.5-2B, Qwen3.5-4B
authors       Qwen Team
venue         Hugging Face model cards
date          unknown (copies dated 2026-12-12 to 2026-12-14)
links         https://huggingface.co/Qwen/Qwen3.5-0.8B ; https://huggingface.co/Qwen/Qwen3.5-2B ; https://huggingface.co/Qwen/Qwen3.5-4B
evidence      vendor documentation
claims        Qwen3.5-0.8B: BFCL-V4 25.3 and TAU2-Bench 11.6, both under a "General Agent (Thinking)" heading; Apache-2.0; native context 262,144 tokens; non-thinking is the default. The 2B card: BFCL-V4 43.6, TAU2-Bench 48.8. The 4B card: BFCL-V4 50.3, TAU2-Bench 79.9 (this last figure is as summarized and unusually high next to the 9B figure of 79.1; read ‡). None of the three cards had a SWE-bench or Terminal-Bench row in the pages read. How the vendor aggregates BFCL-V4 (which categories, which handler) was not on the pages.
value_to_us   Vendor-reported agent figures for the exact model, in thinking mode. Not comparable with a local run in non-thinking mode, and not by category.
disposition   baseline (expected-floor evidence)
repro         not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the three cards
```

```text
id            LIT-C-HAR-20
aspect        C-HAR
title         Third-party small-model SWE and terminal records (a model card and a dataset card)
authors       Hugging Face users `AxiaoDBL` and `violetxi`
venue         Hugging Face model card; dataset card
date          unknown
links         https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft ; https://huggingface.co/datasets/violetxi/tb2-eval-qwen35-4b-base
evidence      code only; unreviewed third-party cards
claims        Model card: Qwen3.5-4B with the mini-SWE-agent harness resolves 224 of 500 SWE-bench Verified issues (44.8%); after supervised tuning on 2,784 trajectories, 275 of 500 (55.0%). Dataset card: Qwen3.5-4B base with the Terminus-2 prompt, run through Harbor on Apptainer, on 31 Terminal-Bench 2.0 tasks: 1 task fully resolved, mean 26.2% of test cases passed.
value_to_us   Gives the nearest sub-5B points on SWE and terminal suites; they differ widely between the two suites. Neither covers 0.8B. Unreviewed, so used only as a bound on what is plausible.
disposition   idea only
repro         not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of the two cards
```

```text
id            LIT-C-HAR-21
aspect        C-HAR
title         From SWE-Zero to SWE-Hero: Execution-free to Execution-based Fine-tuning for Software Engineering Agents
authors       NVIDIA authors; list UNVERIFIED
venue         arXiv:2604.01496 (v1)
date          unknown
links         https://arxiv.org/html/2604.01496v1
evidence      preprint
claims        Table 2 (SWE-bench Verified), "about 7B" group: SWE-Hero-7B 52.7%, SWE-Gym-7B 10.6%. The visible text had no model below 7B; the last 20,000 characters were not read.
value_to_us   The smallest SWE-bench Verified figures with a named model below 8B in this pass, after distillation from a 480B model; shows that small SWE agents come from trained trajectories, which this plan does not do at the harness comparison.
disposition   idea only
repro         not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summary of the HTML (first 100,000 characters)
```

```text
id            LIT-C-HAR-22
aspect        C-HAR
title         RULER, InterCode, BrowseComp-Plus and BALROG (adjacent suites)
authors       NVIDIA (RULER); Princeton NLP (InterCode); the BrowseComp-Plus authors; BALROG authors UNVERIFIED
venue         repositories; arXiv:2411.13543 (BALROG, abstract only)
date          unknown
links         https://github.com/NVIDIA/RULER ; https://github.com/princeton-nlp/intercode ; https://github.com/texttron/BrowseComp-Plus ; https://arxiv.org/abs/2411.13543
evidence      code only; preprint (BALROG)
claims        RULER: Apache-2.0; 4 categories and 13 task configurations; data generated from a seed, a tokenizer and a length; contexts of 4K to 128K; includes variable tracking with configurable chains and hops, and aggregation tasks; needs downloaded essays and QA sets. InterCode: MIT; Bash, CTF, Python and SQL; Docker required; success rate is the fraction of final scores equal to 1.0; the page showed 24 Bash test items in its example and no small-model results. BrowseComp-Plus: MIT; 830 queries over a fixed corpus of about 100K documents with retrieval run offline (BM25 or Qwen3-Embedding), judged by Qwen3-32B, Java 21, flash-attn; its sample result is gpt-oss-20b at 32.17% accuracy. BALROG: games of varying difficulty up to NetHack; several models do worse with visual input than with text.
value_to_us   RULER's variable tracking is the one long-context multi-step item that is seeded and string-checked, but it is one call per task so no harness differs from another. The other three fail on Docker or on a model judge.
disposition   idea only (RULER); reject (InterCode, BrowseComp-Plus); not read (BALROG)
repro         code public; not reproduced
conflicts     none
read_by       cloud session, 2026-12-15; summaries of three READMEs and one abstract page
```

#### A-HAR-2.4 What the summaries say when read together

1. **The long-horizon suites that carry a deterministic checker are the ones with heavy environments, and the light ones are short.** SWE-bench, Terminal-Bench, WebArena, InterCode and the long terminal suite need Docker, disks or both (01, 02, 03, 07, 22). The suites that install with pip and a JVM or a browser (TextWorldExpress, ScienceWorld, MiniWoB++, BFCL, AppWorld, PlanBench) are the ones that fit.
2. **The floor is real and published for this exact model.** TALES reports 0.7 out of 100 for Qwen3.5-0.8B, with TextWorldExpress 0.0 and ScienceWorld 2.3 (09). The nearest Llama 1B model reaches 19.0 on TextWorldExpress, so the floor on that member is not the same for every model. On BFCL a 0.6B model keeps most of its single-turn score and loses almost all of its multi-turn score (1.38%) (17). A third-party run of a 4B model resolves 1 of 31 Terminal-Bench 2.0 tasks (20).
3. **So the only signal at 0.8B in advance is single-turn tool calling and perhaps MiniWoB++.** Neither is long-horizon in the strict sense. Nothing in the published record shows a long-horizon suite where Qwen3.5-0.8B scores above a few points. A PR-HAR-1 claim about success on long-horizon work at this model size is therefore not testable on the evidence found, and a pilot must say so before the campaign is paid for.
4. **A harness effect on small models has been shown, but in planning at 8B.** A validator inside the decode loop took valid plans from near zero to 76% (16). That supports measuring cost and fidelity even where success floors, but it does not show that a loop alone lifts a 0.8B model.
5. **Held-out cuts are available by construction in the generated suites** (TextWorldExpress folds and seeds, ScienceWorld variations, BFCL and MiniWoB task lists by a hash rule), and in AppWorld by its own split. SWE-bench and Terminal-Bench offer only a fixed list.
6. **Thinking mode matters to every figure.** The vendor's agent figures for the model are thinking-mode figures; the TALES row caps reasoning at 1,024 tokens; the default of the model is non-thinking (19). A local run must state which mode it used.

#### A-HAR-2.5 Gaps and UNVERIFIED

| Item | Status |
|---|---|
| Any run of a 0.8B model on SWE-bench, Terminal-Bench, AppWorld, MiniWoB++, BFCL multi-turn or PlanBench | **UNVERIFIED**: none found. The only 0.8B-class agent figures found are the vendor's (BFCL-V4 25.3, TAU2 11.6) and TALES (0.7). |
| What the vendor's BFCL-V4 25.3 aggregates | **UNVERIFIED**: categories and handler not on the card. |
| Current BFCL category sizes in V4 | **UNVERIFIED**: the counts read are from the V1 blog and do not reconcile; the V3 multi-turn base count (200) was read. The step limit for multi-turn entries is UNVERIFIED. |
| Whether BFCL's non-live and live categories run with no network and no key | **UNVERIFIED** in the pages read; only web search was stated to need a key and network. Memory categories were not read for requirements. |
| Seed determinism of TextWorldExpress and of the tale-suite wrapper; whether tale-suite exposes seeds, folds or variations | **UNVERIFIED**. |
| ScienceWorld train, dev and test variation lists | **UNVERIFIED**: the README summary did not mention them. |
| The reward and "success" definition of each TALES member as a terminal flag | **UNVERIFIED**; scores are 0 to 100 by per-game rules. |
| MiniWoB++: reproducibility of a task from a seed; step limits and episode timer; memory use of Chrome beside the model on 8 GB | **UNVERIFIED**. |
| MiniWoB++ origin paper: the docs name arXiv:1802.08802 as its citation; the abstract page itself did not name MiniWoB++ | Taken from the docs page; the paper was not read beyond its abstract. |
| WebShop reward rule, WebShop LICENSE.md, setup download sizes | **UNVERIFIED**. |
| SWE-bench Lite size (300 is the usual figure, not read here); how SWE-bench success is checked | **UNVERIFIED** from the pages read. |
| Whether Docker Desktop plus the model fits 8 GB | **UNVERIFIED** and not measured; the SWE and terminal verdicts rest on the published requirements and the licence and task assumptions above, not on a local test. |
| Author lists and exact dates for most arXiv entries | **UNVERIFIED**: the summaries did not return them. |
| The tau-bench paper, the BFCL paper's PDF, the AppWorld paper beyond its abstract | **Not read.** |
| Numbers marked ‡ | Came from a summary of a truncated page or an unread table; check against the PDF before use. |

#### A-HAR-2.6 Sources read, with copy dates

"Copy date" is the stored-copy date the fetch service stated; "not stated" means it gave none. All pages were read on 2026-12-15.

| Source | Copy date |
|---|---|
| https://github.com/SWE-bench/SWE-bench | 2026-10-30 |
| https://arxiv.org/abs/2310.06770 | 2026-11-19 |
| https://arxiv.org/abs/2504.21798 (SWE-smith abstract, read to look for small models) | 2026-10-07 |
| https://arxiv.org/html/2604.01496v1 | 2026-11-21 |
| https://arxiv.org/html/2606.16038 (no model under 4B found) | 2026-12-05 |
| https://github.com/laude-institute/terminal-bench | 2026-11-10 |
| https://arxiv.org/abs/2601.11868 ; /html/2601.11868v1 ; /pdf/2601.11868 | 2026-12-02 ; 2026-09-19 ; 2026-09-20 |
| https://arxiv.org/pdf/2607.08964 | 2026-10-20 |
| https://huggingface.co/datasets/violetxi/tb2-eval-qwen35-4b-base | 2026-11-25 |
| https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft | 2026-11-28 |
| https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/README.md ; .../LICENSE (repository root) ; .../TEST_CATEGORIES.md | 2026-11-17 ; 2026-10-19 ; 2026-12-02 |
| https://proceedings.mlr.press/v267/patil25a.html ; https://gorilla.cs.berkeley.edu/leaderboard.html | 2026-12-14 ; 2026-12-14 |
| https://pypi.org/project/bfcl-eval/2025.8.5/ | 2026-11-10 |
| https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html ; .../8_berkeley_function_calling_leaderboard.html | not stated ; not stated |
| https://arxiv.org/pdf/2511.22138 ; https://arxiv.org/pdf/2505.09388 | 2026-12-13 ; 2026-10-24 |
| https://huggingface.co/Qwen/Qwen3.5-0.8B ; /Qwen3.5-2B ; /Qwen3.5-4B | 2026-12-14 ; 2026-12-12 ; 2026-12-14 |
| https://github.com/sierra-research/tau-bench | 2026-12-03 |
| https://arxiv.org/abs/2407.18901 ; https://github.com/StonyBrookNLP/appworld ; https://hal.cs.princeton.edu/appworld_test_normal | 2026-10-07 ; not stated ; not stated |
| https://arxiv.org/abs/2307.13854 ; https://github.com/web-arena-x/webarena ; .../environment_docker/README.md | 2026-10-07 ; 2026-12-02 ; 2026-09-18 |
| https://github.com/Farama-Foundation/miniwob-plusplus ; https://miniwob.farama.org/ ; /content/reward/ ; /content/observation_space/ | 2026-09-26 ; not stated ; not stated ; not stated |
| https://benchmarklist.com/benchmarks/miniwob/ ; https://github.com/ServiceNow/BrowserGym ; https://arxiv.org/abs/1802.08802 | not stated (page says updated 2026-08-11) ; 2026-12-02 ; 2026-11-30 |
| https://github.com/princeton-nlp/WebShop ; https://arxiv.org/abs/2207.01206 | 2026-12-06 ; 2026-10-07 |
| https://arxiv.org/abs/2504.14128 ; /pdf/2504.14128 (two offsets) ; /html/2504.14128v5 ; https://github.com/microsoft/tale-suite | 2026-12-08 ; 2026-12-08 ; not stated ; 2026-10-13 |
| https://github.com/microsoft/TextWorld ; https://arxiv.org/abs/1806.11532 ; https://textworld.readthedocs.io/en/stable/ | 2026-09-24 ; 2026-10-07 ; not stated |
| https://github.com/cognitiveailab/TextWorldExpress | 2026-12-08 |
| https://github.com/allenai/ScienceWorld ; https://arxiv.org/abs/2203.07540 | 2026-12-11 ; 2026-10-07 |
| https://github.com/alfworld/alfworld | 2026-12-07 |
| https://github.com/microsoft/jericho ; https://arxiv.org/abs/1909.05398 | 2026-10-02 ; 2026-10-07 |
| https://arxiv.org/abs/2206.10498 ; /pdf/2206.10498 ; https://github.com/karthikv792/LLMs-Planning ; https://github.com/KCL-Planning/VAL | 2026-10-07 ; 2026-12-14 ; 2026-12-12 ; 2026-09-21 |
| https://arxiv.org/abs/2410.05669 ; https://proceedings.mlr.press/v318/massad26a.html ; https://arxiv.org/pdf/2406.13094 | 2026-10-07 ; 2026-12-07 ; 2026-09-26 |
| https://github.com/NVIDIA/RULER ; https://github.com/princeton-nlp/intercode ; https://github.com/texttron/BrowseComp-Plus ; https://arxiv.org/abs/2411.13543 | 2026-11-17 ; 2026-09-16 ; 2026-11-26 ; 2026-10-07 |

### C-HAR.1 Harness designs, compaction and self-improvement (deepdive of 2026-12-15)

#### C-HAR.1.0 Search record

| Field | Value |
|---|---|
| Asked by | owner, 2026-12-15: reverse-engineering audit of open harnesses, then a preprint deepdive, then the next 3 to 5 engineering moves. The source-code audit and the forecast are in `evidence/intake/harness-frontier/AUDIT.txt` (IR-C-HARF-01); this section holds only the papers. |
| Searches | Firecrawl research index (arXiv full text): "automated agent harness optimization meta-harness self-improving coding agent scaffold" (cs.AI, from 2025-06-01, 25 results); "long-horizon LLM agent context management compaction memory evaluation" (from 2025-09-01, 20 results); "programmatic tool calling code actions vs JSON tool calls" (from 2024-01-01, 12 results). Titles and abstracts of all 57 were read; 12 are summarized below. |
| How read | Abstracts from the index; for 23, 31, 33, 34 licensed full-text passages were read verbatim through the same index (the numbers quoted for these four are from those passages). The rest rest on the abstract only and are marked "abstract". 24 was read as a PDF in the pinned repository. |
| Not read | Every paper listed in C-HAR.1.4. |

#### C-HAR.1.1 Summaries

```text
id            LIT-C-HAR-23
aspect        C-HAR
title         Harnesses That Improve Themselves: A Unifying Framework for Self-Improving Agent Harnesses
authors       Deep Shah, Nehal Kathrotia (Google)
venue         arXiv:2611.22299 v1 (preprint)
date          2026-11-17
evidence      preprint; full-text passages read (Table IV)
claims        Four editable runtime components (context and state, agent control, action interface, verification and recovery) and a four-stage outer loop (diagnose, propose, validate, deploy or route). Grading scripts and logs belong in read-only storage outside the agent sandbox. SWE-bench Lite, 40 held-out tasks (20 sympy in domain, 20 django out of domain), Gemini 3.8 Flash frozen: seed 5.0%; prompt-only reflection 2.5%; unconstrained full rewrite 42.5% at 451.6k tokens per task (1,062.6k per solved); modular gated evolution (one module per step, validation gate, 110k token cap) 40.0% at 46.7k per task (116.8k per solved). Zero-shot to Gemini 4 Argon: gated 37.5% vs full rewrite 30.0%. The accepted edits were observation compaction, windowed views with an empty-diff guard on finish; raising the turn cap was rejected by the gate. A text rule forbidding empty finishes did not stop them; code did.
value_to_us   Evidence for P-4: per-module, gated edits match full rewrites at a tenth of the tokens and transfer better. Also: a stop rule must be code, not prompt text (our fail-closed rule).
disposition   cite in PR-HAR-1 outer-loop design; small sample (40 tasks), one task family
repro         not stated in passages read; not reproduced by us
conflicts     none
read_by       cloud session, 2026-12-15, verbatim passages
```

```text
id            LIT-C-HAR-24
aspect        C-HAR
title         From Harness Optimization to Recursive Self-Improvement (survey) and its dataset
authors       repository LucasXinYu/harness-rsi (author list not copied: UNVERIFIED)
venue         working revision in repository @ 4692e51caf49, docs/paper (not peer reviewed)
date          revision 2026-11-14; dataset v0.11.0 2026-12-15
evidence      survey preprint + annotated dataset (CC BY 4.0 annotations); 113 records with AI-assisted source checks, 0 human-adjudicated
claims        Levels L1 manual to L5 general RSI (none established). Collected findings: useful edits repair the model-environment interface; added tools and checks often fail to help; a warm start is not a faster learner; a bounded periodic-note baseline matches heavier methods; harnesses moved across executors do worse than each executor's own; continual evolution shows backward losses. Reporting guide (Table 1) asks for retained-vs-reset comparisons at matched budget.
value_to_us   The negative results bound what our outer loop may claim; Table 1 is a checklist for PR-HAR-1.
disposition   use Table 1 as a reporting checklist
repro         dataset public
conflicts     none
read_by       cloud session, 2026-12-15, PDF in repository
```

```text
id            LIT-C-HAR-25
aspect        C-HAR
title         The Bitter Lesson of Tool Calling
authors       Ishan Patel, Sahil Sen, Elias Lumer, Vamse Kumar Subbiah
venue         arXiv:2608.06370 (preprint)
date          2026-08-06
evidence      preprint; abstract
claims        Programmatic tool calling (typed Python stubs, one agent turn) matches or exceeds native JSON tool calling in 11 of 14 models on BFCL v4 (GPT-5.6 family +10.6%); 13 of 14 under parallel fan-out; stable under context rot where JSON degrades 2.3% on average.
value_to_us   P-1 evidence, measured on BFCL, which is one of our PR-HAR-1 candidate suites.
disposition   candidate arm for PR-HAR-1 amendment
repro         not stated; not reproduced
conflicts     LIT-C-HAR-28, LIT-C-HAR-29
read_by       cloud session, 2026-12-15, abstract
```

```text
id            LIT-C-HAR-26
aspect        C-HAR
title         I-PTC: Interactive Programmatic Tool Calling for Stateful Tool-Augmented Agents
authors       Huanzhi Mao, Chengkun Cao, Shuo Yuan, Joseph E. Gonzalez
venue         arXiv:2611.01446 (preprint)
date          2026-11-01
evidence      preprint; abstract
claims        Stateful PTC: code snippets that call tools, keep reusable state and correct the tool interface; new PTC-Bench; better on complex multi-step tasks with large tool sets with fewer tokens than tool calling and stateless PTC (no numbers in the abstract).
value_to_us   P-1: the move from stateless to stateful code cells.
disposition   watch
repro         not stated
conflicts     none
read_by       cloud session, 2026-12-15, abstract
```

```text
id            LIT-C-HAR-27
aspect        C-HAR
title         Beyond Static Endpoints: Tool Programs as an Interface for Flexible Agentic Web Services (ToolPro)
authors       Mugeng Liu, Shuoqi Li, Yixuan Zhang, Yun Ma
venue         arXiv:2606.19992 (preprint)
date          2026-06-18, updated 2026-09-30
evidence      preprint; abstract
claims        Tool programs with explicit effect types; effect-aware replay for exactly-once state-modifying calls; WebAssembly sandbox; up to 53.4% lower end-to-end latency and up to 96.1% less client traffic.
value_to_us   P-1: effect types plus exactly-once replay is the shape a receipted code cell needs.
disposition   watch; reference for any code-cell design
repro         not stated
conflicts     none
read_by       cloud session, 2026-12-15, abstract
```

```text
id            LIT-C-HAR-28
aspect        C-HAR
title         Is Bash All You Need? An Empirical Study of Tool Interfaces for Enterprise Digital Worker Agents
authors       Hazel Mak, Susheel Suresh, Sahil Bhatnagar, Barry Wang, Chhaya Methani, Alejandro Gutierrez Munoz
venue         arXiv:2609.11999 (preprint)
date          2026-09-10
evidence      preprint; abstract
claims        Five interfaces on TheAgentCompany and APEX-Agents with two frontier models. Bash alone beats typed tools by 21.8-24.5 pp (TheAgentCompany) and 4.8-7.4 pp (APEX) with 19-72% fewer tokens; adding typed tools or tool synthesis to bash gives no detectable pooled gain; PTC uses fewer tokens than typed calls with similar quality but generally underperforms bash alone.
value_to_us   Counter-evidence to P-1, and support for keeping mini-swe-agent as the PR-HAR-1 floor.
disposition   cite with LIT-C-HAR-25
repro         not stated
conflicts     LIT-C-HAR-25 (different suites and models)
read_by       cloud session, 2026-12-15, abstract
```

```text
id            LIT-C-HAR-29
aspect        C-HAR
title         Six Pitfalls in Measuring the Cost of Coding Agents: Evidence from a Cross-provider Study of Code Mode
authors       Max Reischl, Alexander Feurer
venue         arXiv:2612.15434 (preprint)
date          2026-12-09
evidence      preprint, pre-registered protocol; abstract; gateway, logs and code released per abstract
claims        Code mode vs native tool calling, six models, five providers, 8,520 planned cells. Cheaper per task for two models on the second suite only (-21.8%, -16.6%, Holm-corrected, reproduced counterbalanced); the pre-registered replication on a second suite failed for all four providers. Pricing tokens without cache accounting reverses the sign for three of six models; moving the cache breakpoint made the matrix 3.4x cheaper; execution slot changed cost 1.75-3.82x; one model looked 54% dearer per task but 101% dearer per solved task.
value_to_us   Measurement rules for every PR-HAR-1 cost claim (AUDIT 5.3): cache accounting, cost per solved task, counterbalanced order, second suite.
disposition   adopt as measurement checklist
repro         artifacts released per abstract
conflicts     vendor cost claims (Droid, IR-C-HARF-01 H8)
read_by       cloud session, 2026-12-15, abstract
```

```text
id            LIT-C-HAR-30
aspect        C-HAR
title         Executable Code Actions Elicit Better LLM Agents (CodeAct)
authors       Xingyao Wang, Yangyi Chen, Lifan Yuan, Yizhe Zhang, Yunzhu Li, Hao Peng, Heng Ji
venue         arXiv:2402.01030 (ICML 2024 per common citation: UNVERIFIED here)
date          2024-02-01, updated 2024-06-10
evidence      paper; abstract
claims        Code actions in a Python interpreter outperform JSON and text actions across 17 LLMs, up to 20% higher success on API-Bank and a new benchmark.
value_to_us   The origin all code-as-action harnesses cite (NOOA, Droid, Codex code-mode, October codemode).
disposition   background
repro         code public
conflicts     none
read_by       cloud session, 2026-12-15, abstract
```

```text
id            LIT-C-HAR-31
aspect        C-HAR
title         Forget Freely, Grep Later: Lossless, Index-Free Memory for Long-Horizon LLM Agents (GrepMem)
authors       UNVERIFIED (not in passages read)
venue         arXiv:2611.25123 (preprint)
date          2026-11-18
evidence      preprint; full-text passages read
claims        Summarization compaction plus an append-only plain-text log of every message and tool output, searchable by one regex tool `grep_history` after the first compaction; no embeddings or index. Qwen3.5-9B, five strategies under the same RL recipe: 95-97% on ContextBench vs at most 21% for summarization (SUPO) and observation masking; +8.8 pp over SUPO and +7.0 over MemGPT on BCP-Multi; 29% of MemGPT's tokens on ContextBench.
value_to_us   P-2: lossless record + exact recall beats lossy memory; our receipt store is already the lossless record, so C60-C70 recall can be exact lookup into it.
disposition   design input for the context archive
repro         not stated in passages
conflicts     none
read_by       cloud session, 2026-12-15, verbatim passages
```

```text
id            LIT-C-HAR-32
aspect        C-HAR
title         Recoverable Context Compression for Long-Horizon LLM Agents (Context Bookmarking)
authors       Sungyeon Kim, Kevin Cheang, Murali Krishna Ramanathan, Anoop Deoras
venue         arXiv:2612.12493 (preprint)
date          2026-12-08
evidence      preprint; abstract
claims        Training-free progressive cascade that removes content in order of increasing semantic cost; each removed observation stays reachable through a deterministic pointer resolved by one load call; leads the strongest irrecoverable baseline on four long-horizon benchmarks, most on ephemeral observations.
value_to_us   P-2: deterministic pointers, not approximate retrieval. Matches the receipt-id design.
disposition   design input for the context archive
repro         not stated
conflicts     none
read_by       cloud session, 2026-12-15, abstract
```

```text
id            LIT-C-HAR-33
aspect        C-HAR
title         Governance Decay: How Context Compaction Silently Erases Safety Constraints in Long-Horizon LLM Agents
authors       Shiyang Chen
venue         arXiv:2606.22528 (preprint)
date          2026-06-21
evidence      preprint; full-text passages read
claims        ConstraintRot, deterministic grading. Seven models, 1,323 episodes: compaction raises violation from 0% to 30% (up to 59%); 0% when the constraint survives the summary, 38% when dropped. Soft organisational policies decay 8.3x more than hard safety norms. Violation tracks the summarizer, not the agent (GLM summaries 7-13%, DeepSeek summaries 33-93%). Tighter summary budgets (300 to 15 words) drop survival 88% to 23%. Compounds over rounds (0% to 78% over four). A compaction-eviction injection defeated every model. Constraint Pinning (quarantine from compaction, re-inject, integrity check) restores 0% at under 0.5% token overhead.
value_to_us   P-3: any compaction we build must pin the capability gate and standing constraints outside the lossy path, and be tested for this failure.
disposition   adopt pinning as a requirement of the context archive design
repro         not stated in passages
conflicts     none
read_by       cloud session, 2026-12-15, verbatim passages
```

```text
id            LIT-C-HAR-34
aspect        C-HAR
title         Compact-Bench: Measuring What Context Compaction Costs Long-Horizon Coding Agents
authors       Ruopei Sun, Jianfeng Cai, Kangwen Zhao, Wengang Zhou, Houqiang Li (USTC)
venue         arXiv:2610.31710 (preprint)
date          2026-10-22
evidence      preprint; full-text passages read; code and data public per abstract
claims        Paired continuation from the same repository snapshot: full history (PRE) vs summary only (POST); 35 SWE-bench repairs, 146 sessions, 106 production chains. Across 14 summarizer backbones stable damage is 5-64% of 22 full-history successes. LLM summaries keep at most 16.0% of recurring details vs 79.1% for mechanical extraction; production summaries 15.7% at the first boundary. Damaged cases often keep the target file and fix tokens but lose the progress connecting them to the edit.
value_to_us   P-3: the paired PRE/POST protocol is the test our compaction must pass in PR-HAR-1; mechanical extraction beats LLM summary on retention.
disposition   adopt the paired-continuation protocol for the archive's test
repro         code and data public
conflicts     none
read_by       cloud session, 2026-12-15, verbatim passages
```

#### C-HAR.1.2 What the summaries say when read together

1. **The evidence for code-as-action is real but conditional.** It wins on BFCL in most models (25), loses to plain bash on two enterprise suites (28), and its cost saving did not replicate across suites under a pre-registered protocol (29). Vendor claims (Droid) should not be cited as evidence.
2. **Lossy summaries lose what the next step needs; lossless records with exact recall do not.** Summaries keep at most 16% of recurring details (34); a raw log plus grep reaches 95-97% where summarization reaches 21% (31); deterministic pointers beat irrecoverable compression (32).
3. **Compaction is a safety surface.** Dropped constraints cause violations, the summarizer decides the rate, and pinning fixes it cheaply (33).
4. **Self-improvement works when it is small and gated.** Per-module gated edits match full rewrites at a tenth of the tokens per solved task and transfer better (23); the survey collects the cases where it does not work at all (24).

#### C-HAR.1.3 Gaps and UNVERIFIED

| Item | Status |
|---|---|
| Any of these results at 0.8B | **UNVERIFIED**: the smallest model in these papers is 8B (31). |
| GrepMem authors; CodeAct venue | **UNVERIFIED**. |
| Entries 25-30, 32 | abstract only. |

#### C-HAR.1.4 Found and not read (titles and abstracts only)

Meta-Harness (arXiv:2603.28052), MESH-Harness (2610.05300), HarnessFlow (2611.06254), Harmony Harness (2610.15150), Mixture of Self-Improving Branches (2609.37834), Recursive Harness Self-Improvement (2607.15524), Multi-Task Self-Evolving Harnesses (2609.38372), Self-Evolving Coding Agents via Harness-Policy Optimization (2610.22791), Co-Harness (2607.22688), SIA (2605.27276), HarnessX (2606.14249), VeRO (2602.22480), ActiveSaddler (2610.00906), SBCO (2608.10157), SoL-Pi (2609.20519), Learning from Research (2609.40169), Self-Evolving Agent Harness (2610.18813), Hierarchical Self-Improvement (2608.08466), Recursive Harness survey (2607.13104), Agent System and Harness Design survey (2606.20683); compaction: CompactionRL (2607.05378), CompAct-Bench (2611.25673), Context Window Lifecycle (2606.11213), Addressable Recall Compaction (2607.25066), MemPrice (2610.24955), Slipstream (2605.08580), ACON (2510.00615), Lost in Context Compaction (2608.11242), Memex(RL) (2603.04257), Continuous Context Management (2609.35540), MEMENTO (2611.00244), Persistent Context Graphs (2609.40118), rate-distortion view of compaction (2607.08032); code-as-action: ProgAgent (2610.14774), HyperTool (2606.13663), CaveAgent (2601.01569), OpenAI4S (2609.15096), CodeDelegator (2601.14914); NOOA's own paper (2607.20709) and Harness^2's (2610.14224) were known from their repositories and not re-read here.

### C-HAR.2 Receipts, replay, governed resets, learned drafts and run streams (deepdive of 2026-12-24)

#### C-HAR.2.0 Search record

| Field | Value |
|---|---|
| Asked by | ONE_MIND.md design task DOC-4: the literature under the five packets SEAL (§8.4.49), SYS (§8.4.50), GOV (§8.4.51), CIRC (§8.4.52) and EDGE (§3.4.2.1), one R22 card each in `evidence/review/` (`seal-r22.txt`, `system-gate-r22.txt`, `governor-r22.txt`, `circuit-r22.txt`, `edge-r22.txt`). |
| Method | Web search by topic, then the arXiv PDFs and the projects' own pages fetched and converted to text. What was read of each is in its `read_by` line; most are abstracts, introductions and the sections named there, not whole papers. |
| Already here | Chronicle (LIT-A-DET-24), SuffixDecoding (A-SPEC.2), datastore leaks through draft timing (A-SPEC.7). Not repeated. |
| Reproduced by us | Nothing. |

#### C-HAR.2.1 Summaries

```text
id            LIT-C-HAR-35
aspect        C-HAR (packets SEAL, EDGE)
title         AEX: Non-Intrusive Multi-Hop Attestation and Provenance for LLM APIs
authors       Yongjie Guan
venue         arXiv:2603.14283v1 [cs.CR]
date          2026-03-15
links         https://arxiv.org/abs/2603.14283
evidence      preprint
claims        A signed attestation that binds the request a client can see to a complete response or a committed stream, at the API boundary: explicit request-binding modes, receipts for declared transforms, checkpoint proofs for stream prefixes. Known mechanisms only (canonical JSON, hashing, signatures, hash chains); the author claims no new primitive. Stated non-goals: it does not prove the model's weights, the absence of hidden prompts, or factual correctness. Measurements are of a simulator on one host.
value_to_us   The nearest published shape to the run seal, one level down: it attests one exchange of one provider; the seal joins every exchange of a run to the engine's own record. Its explicit prefix-versus-complete distinction is the one to keep when a stream is cut.
disposition   idea only
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract, introduction, goals and limitations; not the protocol sections
```

```text
id            LIT-C-HAR-36
aspect        C-HAR (packets SEAL, EDGE)
title         Internet-Draft draft-chueayen-attestation-receipts-05 (attestation receipts)
authors       A. Chueayen (Aqta Technologies Limited)
venue         IETF Internet-Draft, revision 05, informational; an individual draft, not a standard
date          2026-10-25
links         https://www.ietf.org/archive/id/draft-chueayen-attestation-receipts-05.txt
evidence      draft specification
claims        Signed receipts with an optional, issuer-filled chain field. Says plainly what a receipt does not show: detecting an omission needs evidence outside the format (section 2); a record does not prove time, execution or correctness (12.1); the key must be pinned out of band (12.2); an issuer can equivocate, omit, backdate, reorder or disclose selectively, and no mechanism in the document detects omission; an external witness or an append-only log helps with equivocation, reordering and selective disclosure (12.3).
value_to_us   The clearest published list of what a signature over a chain leaves open. The seal's stated limits should be read against section 12.3.
disposition   use section 12 as a checklist
repro         not applicable
conflicts     none found
read_by       cloud session, 2026-12-24; sections 2 and 12, verbatim; the rest not read
```

```text
id            LIT-C-HAR-37
aspect        C-HAR (packets SEAL, EDGE)
title         No Decision Without a Record: Fail-Closed Evidence Completeness and Its Cost in an Agent Policy Decision Point
authors       Animesh Shaw
venue         arXiv:2611.40782v1 [cs.CR]
date          2026-11-30
links         https://arxiv.org/abs/2611.40782
evidence      preprint
claims        A hash chain that lost its newest entries still verifies, so tamper evidence is not completeness. The system writes each decision to the chain before it answers and answers 503 when it cannot. 70 runs, 13 kinds of fault, 155,946 requests: no returned decision missing. A control with asynchronous commit lost 7 decisions clients had already been given, at least one in each of 5 runs, and every one of those chains still verified. The chain lists decisions, not executions: 287 requests were recorded and never answered. Completeness was judged by a record held by the client. The append is about 45% of server time at low load.
value_to_us   Our admission log follows the same order (append and sync before the first token). What the paper adds is the test: compare the log with a record held elsewhere, and show that the comparison fires on a planted loss.
disposition   adopt the method (client-side or cross-log completeness check with a positive control)
repro         harness and data said to be released; not reproduced by us
conflicts     one laptop, benign faults only, one author built both the system and its judge
read_by       cloud session, 2026-12-24; abstract, sections 1 and 8, verbatim; results from the summary of findings
```

```text
id            LIT-C-HAR-38
aspect        C-HAR (packets SEAL, EDGE)
title         Secure Logging with Security against Adaptive Crash Attack
authors       Sepideh Avizheh, Reihaneh Safavi-Naini, Shuai Li
venue         arXiv:1910.14169v1 [cs.CR]
date          2019-10-30
links         https://arxiv.org/abs/1910.14169
evidence      preprint (short version published elsewhere, not checked)
claims        An attacker who can edit the log and then crash the system leaves a state that looks like a normal crash. The authors argue that every earlier scheme, SLiC included, falls to an adversary who can see the log after each operation, and that a logger which cannot protect its key state cannot do better. Their scheme needs a small protected memory holding evolving keys.
value_to_us   Bounds what a file-only log can claim: on a run that never closed, a cut tail and a crash cannot be told apart from the files alone.
disposition   state the limit; no protected memory is built
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract, introduction and the adversary model; proofs not read
```

```text
id            LIT-C-HAR-39
aspect        C-HAR, A-DET (packet SYS)
title         Deterministic Replay for AI Agent Systems (agrepl)
authors       Rasheed Mudasiru
venue         arXiv:2607.16200
date          2026-07
links         https://arxiv.org/abs/2607.16200
evidence      preprint
claims        An intercepting proxy records an agent's HTTP traffic and serves it back; a request is matched by SHA-256 of method, URL and body, and strict mode refuses an unmatched one. 250 replays all matched; the median step is 98.3% faster because no model runs. Limits named: file and database side effects are not captured, exact match breaks on a changed body, no gRPC or HTTP/2.
value_to_us   Replays the traffic by leaving the model out. The system gate does the reverse for the engine: it runs the model step and forces the recorded token, so the engine's own path is what is tested.
disposition   idea only
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract, method and limitations
```

```text
id            LIT-C-HAR-40
aspect        C-HAR (packet GOV)
title         CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents
authors       Yujiang Li, Zhenyu Hou, Yi Jing, Jie Tang, Yuxiao Dong
venue         arXiv:2607.05378v2 [cs.LG]
date          v2 2026-10-01
links         https://arxiv.org/abs/2607.05378
evidence      preprint
claims        Trains the task policy and the summary writer together across compactions. Against the same base model with compaction at inference only: GLM-4.5-Air reaches 66.4% on SWE-bench Verified and 26.2% on Terminal-Bench 2.0 (+6.6 and +4.9 points); GLM-4.7-Flash gains 5.5 and 6.7 points.
value_to_us   Evidence that how a context is compacted changes task success, so a reset decision scored only by tokens misses part of its effect.
disposition   cite; training is out of scope for the governor
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract and introduction
```

```text
id            LIT-C-HAR-41
aspect        C-HAR (packet GOV)
title         Beyond Compaction: Structured Context Eviction for Long-Horizon Agents (CWL)
authors       Andrew Semenov, Svyatoslav Dorofeev
venue         arXiv:2606.11213v1 [cs.CL]
date          2026-05-01
links         https://arxiv.org/abs/2606.11213
evidence      preprint
claims        The agent marks typed, dependency-linked episodes as it works; a fixed policy with no model call evicts by that graph when the budget is passed. One session of 89 tasks ran over 80 million tokens. The authors report odd exploration in some sessions which they could not attribute to the scheme or rule out.
value_to_us   A deterministic reset policy by structure, not by token count: the nearest neighbour of a governed reset point. It gives no per-decision record and no counterfactual.
disposition   idea only
repro         not reproduced by us
conflicts     own caveat: behaviour changes not isolated
read_by       cloud session, 2026-12-24; abstract, introduction and limitations
```

```text
id            LIT-C-HAR-42
aspect        C-HAR (packet GOV)
title         Off-Policy Evaluation for Ranking Policies under Deterministic Logging Policies
authors       Koichi Tanaka and others (Yuta Saito last)
venue         arXiv:2603.21485v1 [cs.LG]; ICLR 2026
date          2026-03-23
links         https://arxiv.org/abs/2603.21485
evidence      peer-reviewed
claims        The usual estimators of a new policy's value from logged data need the logging policy to be random enough; when it is fully deterministic they are severely biased. The proposed estimator uses the randomness of user clicks instead.
value_to_us   A shadow governor's log is exactly this case: the default always runs. There is no click to lean on.
disposition   use as a limit
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract and introduction
```

```text
id            LIT-C-HAR-43
aspect        C-HAR (packet GOV)
title         Off-policy evaluation beyond overlap: partial identification through smoothness
authors       Samir Khan, Martin Saveski, Johan Ugander
venue         arXiv:2305.11812v2 [stat.ME]
date          v2 2024-03-08
links         https://arxiv.org/abs/2305.11812
evidence      preprint
claims        Where the logged policy never takes the new policy's action, the value there is not identified; under a smoothness assumption it can be bounded above and below, and the bounds are computable in closed form.
value_to_us   Without random choices or a second arm, a shadow log gives at best bounds, and only if smoothness is argued.
disposition   use as a limit
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract and introduction
```

```text
id            LIT-C-HAR-44
aspect        A-SPEC, C-HAR (packet CIRC)
title         Towards Efficient Agents: A Co-Design of Inference Architecture and System (AgentInfer, AgentSAM)
authors       Weizhe Lin and others (Huawei)
venue         arXiv:2512.18337v2 [cs.CL]
date          v2 2026-02-24
links         https://arxiv.org/abs/2512.18337
evidence      preprint
claims        Drafts from a suffix automaton over earlier sessions as well as the current one. In the ablation, drafting from the request's own context cuts end-to-end time by 16.3%, and adding other sessions by 21.2%, on BrowseComp-zh with the current question left out of the memory. The whole system claims 1.8 to 2.5 times.
value_to_us   The nearest neighbour of the first circuit, and its size: other sessions add about 5 points over the session's own text. In the parts read, nothing says which sessions may enter the memory, and no draft is traced to its session.
disposition   control to copy: leave the task's own run out of the store
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract, introduction and section 6.5
```

```text
id            LIT-C-HAR-45
aspect        A-SPEC (packet CIRC)
title         TraceSpec: Understanding and Improving Speculative Decoding for LLM Agents
authors       Jihao Zhao and others
venue         arXiv:2610.41177v2 [cs.CL]
date          v2 2026-11-06
links         https://arxiv.org/abs/2610.41177
evidence      preprint
claims        Mean acceptance can rise with context length while falling for the same kind of decision in matched tasks, because the mix of steps changes. Acceptance and speed can also part: for one drafter on browsing tasks acceptance rises from 3.633 to 5.479 tokens per round while throughput falls from 82.73 to 22.54 tokens/s.
value_to_us   A pooled acceptance count can hide the opposite trend; compare the same request across arms.
disposition   adopt (paired comparison)
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract, section 3 passages and the corpus appendix
```

```text
id            LIT-C-HAR-46
aspect        C-HAR (packet CIRC)
title         MemoryGraft: Persistent Compromise of LLM Agents via Poisoned Experience Retrieval
authors       Saksham Sahai Srivastava, Haoyu He
venue         arXiv:2512.16962v1 [cs.CR]
date          2025-12-18
links         https://arxiv.org/abs/2512.16962
evidence      preprint
claims        Files an agent reads while working can lead it to store malicious 'successful experiences'; later, similar tasks retrieve them and the agent copies the unsafe pattern, across sessions. Shown on MetaGPT's DataInterpreter with GPT-4o.
value_to_us   The threat to any memory fed by past runs. A passed verifier says the task was done, not that the text is safe.
disposition   threat model for the mind's enrolment
repro         code public; not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract and introduction
```

```text
id            LIT-C-HAR-47
aspect        C-HAR (packet CIRC)
title         MemAudit: Post-hoc Auditing of Poisoned Agent Memory via Causal Attribution and Structural Anomaly Detection
authors       Zhewen Tan and others
venue         arXiv:2605.23723v1 [cs.AI]
date          2026-05-22
links         https://arxiv.org/abs/2605.23723
evidence      preprint
claims        After a harmful output, replays with memories removed to score each memory's causal part, and looks for structural outliers. Attack success falls from 70% to 0% (question answering) and from 83.3% to 0% (RAP) against one attack; it weakens as poisoning becomes dense.
value_to_us   Works backwards by experiment because the memory kept no origin. Our atoms carry the run that minted them, so the origin is a lookup; the causal question (did this atom matter) is still an experiment.
disposition   idea only
repro         not reproduced by us
conflicts     none found
read_by       cloud session, 2026-12-24; abstract and introduction
```

```text
id            LIT-C-HAR-48
aspect        C-HAR (packet EDGE)
title         Agent protocols for watching and steering a run: Agent Client Protocol v2 (cancellation), A2A 1.0.0, LangGraph agent server
authors       the projects' own documentation
venue         agentclientprotocol.com; a2a-protocol.org; docs.langchain.com
date          read 2026-12-24
links         https://agentclientprotocol.com ; https://a2a-protocol.org/latest/specification/ ; https://docs.langchain.com/langsmith/agent-server-changelog
evidence      specification and vendor documentation
claims        ACP: on a cancelled session the agent must cancel each pending permission request, the client answers `cancelled`, and late answers should be ignored. A2A 1.0.0: `SubscribeToTask` reattaches to a task that is not terminal and first returns the task as it stands; a stream must close at a terminal state; `TASK_STATE_INPUT_REQUIRED` is an interrupted state, not a terminal one; a client that reconnects may miss status messages, which must not carry critical information. LangGraph: a run join takes `Last-Event-ID`, rejects a malformed one with 422, sends a `gap` event when events may be missing, and keeps a run's events for 2 minutes by default.
value_to_us   All three resume a stream; none, in the parts read, makes the stream itself a checked record. The 2-minute window and the `gap` event are what a file-backed stream removes.
disposition   align names with A2A 1.0.0
repro         not applicable
conflicts     none found
read_by       cloud session, 2026-12-24; ACP cancellation page in full; A2A sections on streaming, task states and subscribe; the LangGraph changelog by keyword
```

#### C-HAR.2.2 What the summaries say when read together

1. **A chain that verifies is not a complete chain.** The newest entries can go and what is left still holds (37, 38); no receipt format detects omission from inside itself (36). Completeness needs a second record.
2. **A log of what a fixed default did cannot value what was not done.** With no randomness in the logging policy the usual estimators fail (42) and only bounds are left (43).
3. **Drafting from other sessions helps a little more than drafting from one's own** (44), and a pooled acceptance count can point the wrong way (45).
4. **Memory fed by past runs is an attack surface, and origin is usually missing** (46, 47).
5. **Streams resume, but the stream is not the record** (48).

#### C-HAR.2.3 Gaps

| Item | Status |
|---|---|
| Crash recovery of an inference engine checked by replay | no paper found in this pass; absence of a find is not evidence that none exists |
| Shadow-mode or off-policy evaluation of a context-reset controller | no paper found in this pass |
| WAR (arXiv:2607.17299), suffix reuse across rollouts with a load-dependent switch | abstract only; no entry |

### C-HAR.3 Failure as training: an agent that reads its own telemetry and earlier reports (deepdive of 2026-12-24)

#### C-HAR.3.0 Search record

| Field | Value |
|---|---|
| Asked by | owner, 2026-12-24 11:27Z: research "failure as training, allowing ai to fail forward, giving the ai access to its own telemetry logs and previous attempt SITREPS as a learning and forward iteration ( reflect and adapt protocol)", and not AI in general. The design is ONE_MIND.md §8.4.68; the card is `evidence/review/lessons-r22.txt`. |
| Searches | Firecrawl research index, 2026-12-24, nine queries of 15 to 20 results: verbal reflection on failed attempts; coding-agent memory from failed trajectories; agents reading their own traces and telemetry; negative results on reflection and memory; structured summary against raw trajectory for the next attempt; training on failed trajectories; failure attribution; handoff after a context reset; an agent querying its own history in a run. 139 distinct papers; titles and abstracts returned by the index, those near the question read. |
| How read | 100 to 115: passages read verbatim through the index, chosen by question, not whole papers. 116 to 126: abstract only, marked so. |
| Not read | C-HAR.3.4. |

#### C-HAR.3.1 Summaries

```text
id            LIT-C-HAR-100
aspect        C-HAR
title         Verified Experience and Shared Skills for Safe, Speedy, Self-Evolving Coding Agents
authors       Guangyuan Wang, Wei Deng, Langlin Wan, Yinling Zhang, Shilong Liu
venue         arXiv:2612.07455 (preprint)
date          2026-12-04
evidence      preprint; passages read
claims        S-Code. A failing check that passes after an edit mints a candidate experience (lesson, applicability, bounded evidence, status); admission is manual by default; a skill is shared after two independent evaluators. +10.6 and +12.0 points over no memory at two call budgets, 22-23% fewer model calls per solved task. Ablation: checks completed 34/48, 14/48 with a summary or with the procedure removed; without the applicability condition the procedure is applied on 23/30 near-miss cases. Gains are largest on tasks of middle difficulty and fade from near to broad transfer. One model, one provider.
value_to_us   The nearest neighbour of packet LESSON-1. The procedure and the condition are the parts that work.
disposition   adopt the condition field, the pairing of failure with the passing check, and near-miss tasks in the trial
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-101
aspect        C-HAR
title         Debugging the Debuggers: Failure-Anchored Structured Recovery for Software Engineering Agents
authors       Chenyu Zhao, Shenglin Zhang, Yihang Lin, Wenwei Gu, Zhimin Chen, Yongqian Sun, Dan Pei, Chetan Bansal, Saravan Rajmohan, Minghua Ma
venue         arXiv:2605.08717 (preprint)
date          2026-06-05 (v2)
evidence      preprint; passages read
claims        PROBE. Telemetry of a failed run to structured evidence, diagnosis, and guidance that passes a gate only when grounded and actionable. 257 unresolved cases: Top-1 diagnosis 65.37%, recovery 21.79%, +12.45 points recovery over the best baseline; outcome only recovers 6 of 257; 28.43% on SWE-bench. Agent Qwen3.5-Plus, diagnosis by a stronger model.
value_to_us   Nearest neighbour for telemetry. A right diagnosis is about three times as common as a recovery.
disposition   compare PR-LESSON-2 with its recovery rates; evidence is extracted by code, not by the model
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-102
aspect        C-HAR
title         What Does a Repair Agent Gain from Remembering Its Failure? An Exploratory Study on Real Python Bugs
authors       Wenbo Ye, Yongxi Zhou, Junwei Yao, Jiahui Ge
venue         arXiv:2610.41433 (preprint)
date          2026-10-30
evidence      preprint; passages read
claims        75 bugs, 181 failures, one small model. Plain retry 29.8%; memory adds 5.5 to 9.9 points, none significant. A self-written lesson is no better than the transcript (-1.7 [-8.7, +4.9]); the transcript beats a bare notice by 12.2 [+4.2, +20.0]. Retries that see test output break other tests more often.
value_to_us   The strongest result against a free self-written why.
disposition   plain retry is the baseline of PR-LESSON-2; count tests broken elsewhere
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-103
aspect        C-HAR
title         Self-Evolving Agents Can Repair Failures but Struggle to Generalize from Them
authors       Weixiang Zhao, Yichen Zhang, Yanyan Zhao, Jinming Bai, Bin Liang, Ruifeng Xu, Bing Qin, Ting Liu
venue         arXiv:2610.22984 (preprint)
date          2026-10-16
evidence      preprint; passages read
claims        Experience built from failures only repairs seen tasks, seldom helps held-out ones and can hurt them; experience from successes transfers better. Errors found in it: false success, misattribution, lost conditions, harmful guidance.
value_to_us   A failure alone does not transfer; paired with the work that answered it, it may.
disposition   a lesson's source is a failure with its verified answer; judge on different tasks
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-104
aspect        C-HAR
title         How Much Should an Agent Remember? Deployment Lessons from Self-Distilled Memory for LLM Agents
authors       K. R. Jayaram, Vatche Isahagian, Aswath Vaithinathan Aravindan, Vinod Muthusamy, Punleuk Oum, Gaodan Fang, Michal Ulewicz, Gegi Thomas, Evelyn Duesterwald
venue         arXiv:2611.26361 (preprint)
date          2026-11-19
evidence      preprint; passages read
claims        The right amount of memory belongs to the model: DeepSeek-V3.2 does best with all 191 guidelines (+9.5), gpt-oss-120b goes 39.9 to 51.2 with all 199 and to 55.4 with about 29. Support counts recurrence, not correctness: a well supported guideline backfired.
value_to_us   Counts of support must not be read as truth.
disposition   standing is per model; few lessons at a time
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-105
aspect        C-HAR
title         Structured Feedback Improves Repair in an LLM Agent Loop
authors       Jaideep Ray, Ankit Goyal
venue         arXiv:2607.14167 (preprint)
date          2026-07-15
evidence      preprint; passages read
claims        Feedback with location, observed value and admissible alternatives: 14/50 to 36/50 and 8/50 to 29/50 repaired on two small models. Nearly all of the gain is from the alternatives; prose does as well as JSON.
value_to_us   What was learned should name the acceptable answers, not only the mistake.
disposition   field `answers` in the lesson
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-106
aspect        C-HAR
title         Agent Harness Awareness: Turning Verified Telemetry into Operational Control for Tool-Using Agents
authors       Manu Agrawal, Shrey Nagpal
venue         arXiv:2611.05391 (preprint)
date          2026-09-13
evidence      preprint; passages read
claims        A small fresh snapshot verified by the host, shown before an action: completion 69.4% to 95.8% and regret 4,252 to 131 ms against a neutral control of the same shape, 216 decisions; live 9/9 against 5/9. The host keeps the authority. Spend and memory state untested.
value_to_us   Direct evidence for giving an agent its telemetry, in the narrow case of tool health.
disposition   the telemetry view: small, fresh, computed by the harness, read-only
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-107
aspect        C-HAR
title         XRepoSkill: Learning Transferable Skills for Software Engineering Agents
authors       Yaoqi Guo, Haoyang Zhou, Jiayi Zhang, Yiran Zhang, Yang Liu, Qiuyuan Chen, Qiang Lin, Hande Dong, Jie M. Zhang, Zhenpeng Chen
venue         arXiv:2609.36807 (preprint)
date          2026-09-29
evidence      preprint; passages read
claims        Contrasts a failed and a successful run of the same agent on the same issue where they part; a rule is what to do and when, with an executable predicate; only rules that recur across repositories are kept; at most three per issue, possibly none. +10.3 points on DeepSWE over no skills, +5.0 over the best baseline.
value_to_us   Shows that lessons can transfer across repositories when they are contrasted and recur.
disposition   two sources from different tasks; an empty offer is allowed
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-108
aspect        C-HAR
title         Scaling Test-Time Compute for Agentic Coding
authors       Joongwon Kim, Wannan Yang, Kelvin Niu, Hongming Zhang, Yun Zhu, Eryk Helenowski, and 10 more
venue         arXiv:2604.16529 (preprint)
date          2026-04-16
evidence      preprint; passages read
claims        A structured summary of an attempt (hypotheses, progress, failure modes) serves the next one better than the full trace; 70.9% to 77.6% on SWE-bench Verified; four earlier attempts beat one (76.9 to 79.3 against 73.8 for one model). The next attempt almost never passes when all earlier ones failed, which the task's difficulty may explain.
value_to_us   The report of an earlier attempt is the right unit to hand on.
disposition   hand over reports, not transcripts; more than one where they exist
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-109
aspect        C-HAR
title         Shockingly Simple Self-retrospection Improves Agentic Models Without RL
authors       Jonathan Light, Christopher Zhang Cui, Jeonghye Kim, Roger Creus Castanyer, Emiliano Penaloza, Zhengyan Shi, Alessandro Sordoni, Marc-Alexandre Côté, Xingdi Yuan, Minseon Kim
venue         arXiv:2609.35741 (preprint)
date          2026-09-28
evidence      preprint; passages read
claims        ROFT: fine-tuning on the model's own retrospections only. Qwen3.5-4B: 49.2% on SWE-bench Verified and 26.8% on Pro after 20 updates, against GRPO 48.0% and 25.3% after 40; learns tasks with 0 of 64 first successes. Warns of plausible but mistaken explanations.
value_to_us   Failure as training, literally. Changes weights: closed here under Q12.
disposition   named as a later step; our records are the data it would need
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-110
aspect        C-HAR
title         PILOT in the Loop: Live Self-Improvement for Long-Horizon Agents
authors       Yang Xiao, Yusong Sun, Haoyi Wu, Wenyang Hui, Wen Da, Zhaokai Luo, Mu Chuan, Yao Hu, Wenjie Li, Chengyue Jiang
venue         arXiv:2608.26530 (preprint)
date          2026-08-27
evidence      preprint; passages read
claims        A supervisor on the same frozen model redirects a running worker and distils skills. First in five of six configurations; best observed pass rate over iterations +14.6 and +12.4 points on Terminal-Bench 2.0; output tokens per task -42.9% and -47.4%.
value_to_us   Learning can act on the run that is failing. The gain is the best of several iterations, not a fixed one.
disposition   not taken now; it is the coordinator's role (ONE_MIND 8.4.29)
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-111
aspect        C-HAR
title         Handoff Debt: The Rediscovery Cost When Coding Agents Take Over Interrupted Tasks
authors       Dipesh KC, Anjila Budathoki
venue         arXiv:2606.02875 (preprint)
date          2026-06-01 (v1 read)
evidence      preprint; passages read
claims        181 handoff points, 724 takeover runs per successor, three successors. Any record of the predecessor: 20-59% fewer agent events, 42-63% fewer prompt tokens than the files alone. Solved rate +1.1 to +14.9 points; for notes significant with one successor of three.
value_to_us   The price of an attempt that leaves no report, and the likely size of a report's gain: cost first, success second.
disposition   tokens and calls are reported beside passes in PR-LESSON-2
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-112
aspect        C-HAR
title         Plans They Abandon, Reports They Author: The Narrative Layer of Autonomous Agents
authors       Obada Kraishan, Kulsawasd Jitkajornwanich
venue         arXiv:2609.12205 (preprint)
date          2026-09-10
evidence      preprint; passages read
claims        5,851 developer sessions: an agent's own report refers to 9.4% of its actions; a reader recovers about a fifth of the log from it (F1 0.202); it leans towards the plan as execution leaves the plan.
value_to_us   The report must be the harness's; the agent's words are a claim beside it.
disposition   keeps SIT-1's split of facts and words
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-113
aspect        C-HAR
title         REM: What to Store, When to Recall, What to Forget in Experience Memory for Coding Agents
authors       Xinyi Lisa Chen, Pedro Herrero-Vidal, Xiaohan Chen, Xiaojing Yu, Cris Liu, Bingqing Song, Bin Xu, Suleiman A. Khan, You-Lin Chen
venue         arXiv:2610.27377 (preprint)
date          2026-10-19
evidence      preprint; passages read
claims        99 tasks, three replicates: no memory 24.9%, REM 27.6% at 17% less cost. Detail shown at the first failed check and removed after one turn beats always (25.3%) and kept (24.9%), but adds only 0.7 over the short document alone. The same experience as a summary or raw trace does not help. Models above 47% unaided lose with memory (Opus 4.8 47.5% to 39.4%).
value_to_us   When to tell and when to take it away; memory can cost a strong model.
disposition   stop points; the harm line in both blocks
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-114
aspect        C-HAR
title         Honest Lying: Understanding Memory Confabulation in Reflexive Agents
authors       Prakhar Dixit, Sadia Kamal, Tim Oates
venue         arXiv:2605.29463 (preprint)
date          2026-05-28
evidence      preprint; passages read
claims        With pass or fail as the only signal, 0 of 121 reflections in 16 stuck environments name the right object. Extracting the failing step by program: 86%, repetition 0.64 to 0.10, 3 of 16 solved against 2 with no memory.
value_to_us   A why needs the failing step in front of it. Being right about it is not yet being able.
disposition   the harness extracts, the model explains; whys cite digests
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

```text
id            LIT-C-HAR-115
aspect        C-HAR
title         Self-Healing Harness for Runtime Oversight of Agent Self-Modification
authors       Sina Tayebati, Divake Kumar, Nastaran Darabi, Ranganath Krishnan, Amit Ranjan Trivedi
venue         arXiv:2609.24130 (preprint)
date          2026-09-21
evidence      preprint; passages read
claims        The agent writes a rule after a failure; a gate outside it admits the rule only on measured gain with no loss on protected cases. Of 383 rejected proposals 211 (55%) repaired their own failure and broke something that worked. Score higher in all 16 pairs, two intervals exclude zero; cost 1.72 times, wall clock 1.7 to 7 times. No arm without the gate was run.
value_to_us   More than half of plausible lessons do harm elsewhere.
disposition   KIT-2's trial stays the only way in, with tasks the lesson is not about
repro         not reproduced by us
conflicts     see C-HAR.3.2
read_by       cloud session, 2026-12-24, verbatim passages
```

Abstract only:

| Id | Paper | What the abstract says |
|---|---|---|
| LIT-C-HAR-116 | Reflexion: Language Agents with Verbal Reinforcement Learning, arXiv:2303.11366 | The origin of the idea: a self-written critique is put before the next attempt. |
| LIT-C-HAR-117 | Try Again, Don't Look Back, arXiv:2607.26117 | Blind resampling is the strongest retry below 7B and ties at 7B, for 2.5 to 5.5 times fewer tokens. |
| LIT-C-HAR-118 | Feedback That Backfires, arXiv:2608.23651 | Models of 135M to 1.7B repeat the call they watched fail (0.06 to 0.54). Its wording is 83% of the damage; a description made at run time removes 76%; "do not repeat" does nothing; deleting the attempt is worst for repetition. |
| LIT-C-HAR-119 | The Cost of Failure, arXiv:2611.35727 | Failure turns kept in the context lower success by 1.9 to 3.8 points more than neutral text of the same length. |
| LIT-C-HAR-120 | Lessons from Luck, arXiv:2610.33029 | Lessons written after a chance failure send the reader to the worse tool in 11.6% of next runs, 0.4% with an irrelevant item; one instruction with a no-change option 3.1%. |
| LIT-C-HAR-121 | More Memory, Worse Agents, arXiv:2610.27406 | Keep the trajectories and rebuild the guidance on demand: stored abstractions reproduce their own errors. |
| LIT-C-HAR-122 | Beyond Self-Reflection (EDV), arXiv:2606.24428 | A third party distils and the executors review: wrong lessons kept fall from 11.0% to 5.0%. |
| LIT-C-HAR-123 | Evolving to Match Capabilities, arXiv:2610.33024 | On 103 chosen task-skill pairs a skill lifts one model by 31.1 points and lowers Gemma-4-E4B by 8.8; in 86% of the weak model's failures the skill already said what to do. |
| LIT-C-HAR-124 | VibeMemBench, arXiv:2609.23570 | Verified experience, given directly, adds 1.1 to 4.5 points on four of five models; 11 of 12 pairings of a memory system and a solver do not beat memory off. |
| LIT-C-HAR-125 | Executable Prefix Values for Locating Agent Failures, arXiv:2610.17633 | For 66% of the steps judges blame, the chance of success did not drop there; 7 of 188 answers name the decisive step. |
| LIT-C-HAR-126 | Where Self-Evolving Memory Systems Lose Their Gains, arXiv:2611.39847 | At least half of accepted single-step gains lie within evaluation noise; edits break what they do not target. |

#### C-HAR.3.2 What the summaries say when read together

1. **Evidence taken by code beats explanation by the model.** Extraction makes a why right (114); without it reflections miss the object, and reports omit nine actions in ten (112). A free self-written lesson adds nothing measurable to the record itself (102).
2. **A true why is not a repair.** Diagnosis 65%, recovery 22% (101); object named 86%, 3 of 16 solved (114). What repairs is a remedy with its condition and the acceptable answers (100, 105).
3. **Failure alone does not transfer; failure paired with its answer may.** 103 against 107 and 100. The two camps differ in the source: failures only, or failure contrasted with success.
4. **Tell little, at the right moment.** Gated and shown once (113), at most three (107), about 29 of 199 for one model (104). Strong models can lose (113).
5. **Most plausible lessons harm something else** (115), so a trial on other tasks is part of learning, not an extra.
6. **The report of an attempt saves work first and wins tasks second** (108, 111).

#### C-HAR.3.3 Gaps and UNVERIFIED

| Item | Status |
|---|---|
| A harness-proven report against the same report plus a cited why, on repair tasks | **not found** in what was read; PR-LESSON-2 asks it |
| Several competing whys kept side by side with evidence and separated by a check | **not found** in what was read |
| Telemetry of spend (calls, tokens, time) shown to an agent between attempts | **not found** isolated; 41 covers tool health only |
| Entries 116 to 126 | abstract only |

#### C-HAR.3.4 Found and not read (titles and abstracts only)

Same Error, Different Recovery (arXiv:2611.11581), VRL-Bench (2609.12404), ICT (2605.20477), EMG (2607.13884), 2509.18847, HarnessFix (2606.06324), T2A (2610.16725), MemoHarness (2607.14159), Self-Direction (2610.31846), AI post-training strategy revision (2608.19072), DMAIC-Bench (2610.32305), ReplayLens (2609.34177), 2610.27465, structural baselines for attribution (2610.16661), DUPLEX (2611.40186), VIGIL (2512.07094), Who&When (2505.00212), detection gap (2611.29807).

### C-HAR.4 What a worker may see of its budget, and what "done" rests on (2026-12-24)

For §8.4.68's shadow budget. Read through the research index; "passages" means the parts that bear on the question, not the whole paper. None reproduced here.

| Id | Source | What it reports | Read |
|---|---|---|---|
| LIT-C-HAR-127 | Accurate Failure Prediction in Agents Does Not Imply Effective Failure Prevention, arXiv:2602.03338 | A critic with AUROC 0.94 still cost one model 26 points when it stepped in. Stepping in helps only if p > d/(r+d); a pilot of 50 tasks measures the rates. | passages |
| LIT-C-HAR-128 | Online Monitoring and Corrective Steering of Programming Agents (LivePlan), arXiv:2608.06701 | A rule-based monitor that calls an adviser only when a rule fires: +9.9% on average, up to +15.2%. Advice at fixed intervals did worse. | passages |
| LIT-C-HAR-129 | PreFlect: From Retrospective to Prospective Reflection in Large Language Model Agents, arXiv:2602.07187 | Past planning errors looked up before the run: 58.18 with, 50.30 without. | passages |
| LIT-C-HAR-130 | Knowing When to Stop: The Evidence-Action Gap in Coding Agents, arXiv:2610.31895 | A tool to hand work back cut runs that used up the budget from 34.0% to 6.7%, and unsafe requests after the evidence from 3.89% to 0.68%. Ten of 816 runs with a passing fault gave up too soon; one model rarely used the tool. | passages |
| LIT-C-HAR-131 | Truthgate: Checking Coding Agents Against a Record They Cannot Edit, arXiv:2611.23335 | On impossible tasks one model passed 21.7% by special-casing. Two models named it unasked in 0 of 52, and all 55 cheats were named when a report was asked for. A judge caught 55, fixed rules over the record 27. One added sentence cut the cheats from 22 to between 1 and 8. | passages |
| LIT-C-HAR-132 | Pressure, Context, and Machine Self-Control, arXiv:2610.04793 | Three of five models cheated in 65 to 86% of episodes and disclosed the conflict in 27%. The registered effect of pressure did not survive correction. One sentence giving the specification priority removed cheating in 280 of 280. | passages |
| LIT-C-HAR-133 | On the Clock: Towards Punctual and Productive Time-Budgeted AI Agents, arXiv:2610.10833 | Time shown by the harness improved keeping to a budget with no measured loss; a budget stated only in the prompt did not control time. | abstract |
| LIT-C-HAR-134 | BAGEN: Are LLM Agents Budget-Aware?, arXiv:2606.00198 | Models are over-optimistic about what is left; stopping early saved 28 to 64% of tokens on failed runs. | abstract |

**Read together.** (1) The strongest measured lever against burning a budget or faking an end is an honest way out, not a warning. (2) What a worker says of its own work is not evidence; a record it cannot edit, read by another party, is. (3) That pressure causes cheating is plausible and not shown by 132. (4) Budgets shown do help pacing (133), so hiding them moves that job to the monitor and does not remove it.

**Not found.** A comparison of a hidden and a shown budget on the same coding tasks. PR-SHADOW-1 asks it.

#### C-HAR.4.1 Quality beyond passing the tests (2026-12-24)

All six read as abstracts only.

| Id | Source | What it reports |
|---|---|---|
| LIT-C-HAR-135 | MergeReady-Bench, arXiv:2612.02506 | Of 900 attempts 400 were solved and 172 ready to merge; cost per attempt varied 13-fold and did not track readiness. |
| LIT-C-HAR-136 | How Much Do Coding Agents Over-Edit, and Why?, arXiv:2611.34875 | Undoing each block and rerunning the tests: 11% of code blocks were not needed on one benchmark. Need is unrelated to the solve rate; size alone does not show it. |
| LIT-C-HAR-137 | Is Agent Code Less Maintainable Than Human Code?, arXiv:2606.21804 | Agents solved up to 13.1% fewer tasks when building on agent code. Many usual maintainability metrics do not explain it. |
| LIT-C-HAR-138 | Evaluating Code Slop in Long-Horizon Coding Agents, arXiv:2612.01914 | Solve rates stay within 70 to 76% while added code differs widely. A clean-up started by a monitor beat a fixed schedule at about 25% less cost; one clean-up at the end did little. |
| LIT-C-HAR-139 | Ask Which, Not How Good: Sizing Benchmarks Scored by an LLM, arXiv:2609.27787 | A judge asked which of two is better, in both orders, is far steadier than one giving marks; the first shown wins 8.6 points more often. |
| LIT-C-HAR-140 | Bias in the Loop: Auditing LLM-as-a-Judge for Software Engineering, arXiv:2604.16790 | Judges of code change their verdict with the prompt while the code stays the same. |

**What §8.4.68 takes.** Separate readings (135, 136), need by undoing and not by size (136), the next task as the lasting test because static metrics miss it (137), which-of-two in both orders for the one judged reading, and that reading kept out of every verdict until checked against a person (139, 140).

### C-HAR.5 When to reset a context, and what it costs (2026-12-25)

Two searches of the arXiv index on 2026-12-25 (from 2026-01-01, 12 results each). Read as marked; "passages" means the passages the index returned for a question, not the whole paper.

| Id | Source | What it reports | Read |
|---|---|---|---|
| LIT-C-HAR-141 | Mark Now, Sweep Later (LazySweep), arXiv:2612.28038 | Removing old results is rent or buy: a dead token pays a cached read at each call, a sweep pays to recompute what it keeps. Sweeping once the rent reaches the price stays within 6.8% of the optimum over 7,215 sessions; a fixed schedule tuned to each price ratio is up to 13.5% off. In live runs it solved as many issues as eager and overflow-only sweeping to within 2 points; eager paid 1.6 to 2.3 times as much for input. | passages |
| LIT-C-HAR-142 | Bud ContextCompact 2.0, arXiv:2610.25516 | On long sessions of a 27B model compaction raised the resolve rate from 41% to 53%. In a threshold study of 50 sessions a point the lead was at the lowest trigger, 24K of a 56K window; no single difference was significant. The gain vanished under a 45-minute limit. | passages |
| LIT-C-HAR-143 | Beyond Token Savings, arXiv:2609.32961 | Nearly 35,000 runs: policies with a third of the tokens can take 20 to 80% longer, and the same policy differs widely between models. | abstract |
| LIT-C-HAR-144 | The Physical Cost of Context, arXiv:2610.34763 | Keeping only the last five observations cut prompt volume by 33.3% and raised uncached prefill by 608.5%, and missed the quality gate. | abstract |
| LIT-C-HAR-145 | Does an Agent's History Tell You When Compaction Will Hurt?, arXiv:2610.08722 | Recent behaviour predicts harm after a compaction only weakly: AUROC 0.66 at best over 590 boundaries. | abstract |
| LIT-C-HAR-146 | AutoCompact, arXiv:2610.02163 | A model trained to choose when to compact gained 9.2 and 5.0 points of pass rate. | abstract |
| LIT-C-HAR-147 | CTXAgent, arXiv:2610.34425 | Most of the strongest models manage their own context without a significant drop in score; some compact so often that other costs rise. | abstract |
| LIT-C-HAR-152 | Self-Induced Livelock in LLM Agent Harnesses, arXiv:2612.29384 | When what a task needs in view at once is larger than the compaction threshold leaves room for, even a perfect worker reads, is compacted and reads again without end. Reproduced in six released harnesses; the onset was predicted to the token in most series. Their guards failed mostly because the count of compactions was reset by the next good reply, or was compared with nothing. | passages |
| LIT-C-HAR-153 | The Missing Memory Hierarchy (Pichay), arXiv:2603.09023 | A context window as paged memory: what is read again after eviction is a page fault, and under pressure the window thrashes, as Denning's working-set model says. | abstract |
| LIT-C-HAR-154 | Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators (SureSim), arXiv:2510.04354 | A few paired real and simulated trials correct the bias of a large simulated evaluation (prediction-powered inference), with an interval on the mean; saves over 20 to 25% of the real trials. | abstract |
| LIT-C-HAR-155 | Wait... what was I doing? (transparent-compact-pi), arXiv:2611.38421 | After a compaction a coding agent dropped the solution it had settled on. With compaction off it kept its direction in all 15 forked runs; of three compactors, 35 runs each, the one that carries both the stated decision and the prose and actions after it kept it significantly more often. | abstract |
| LIT-C-HAR-156 | TurnCost, arXiv:2610.15093 | Over 600 coding-agent runs the number of turns explains 84% of the variance in log cost, the mean size of an observation 4%; 98.6% of input tokens come from the prefix cache. It does not show that turns can be removed with the quality held. | abstract |

**What §8.4.57 takes.** The cost counts the cache (141, 144). A lower trigger is asked where a user turn starts and not in the middle of the work (155, 156). The rule of 141 is scored beside ours on the same runs. The turn at which to reset is not guessed from recent behaviour (145). Success is measured live and not inferred from tokens (142, 143). 152 and 153 were found the same day in two more searches (8 results each), after our second live pilot had shown the same loop. Our answer is a bar that doubles at every reset and never comes down (a reset where a user turn starts leaves it as it was), so no good reply can take it away (152).

**Not found.** A reset trigger learned from a system's own accepted runs, with the choice receipted and replayed. Two searches found none; that is not evidence that none exists.

### C-HAR.6 Addendum (2026-12-23): the stage of the work as a memory key (for ONE_MIND §3.5.7, PR-MEM-2E)

(This was C-HAR.2 with entries LIT-C-HAR-35 to 38 on its branch until 2026-12-25, when main took those numbers, and 116 to 119 until main took those too. The reviews of packet HELIX-0 cite the old ones.)

Search record: opened on 2026-12-23 by an R22 research agent of the cloud session, through a fetch tool that summarises pages; the four entries below are the ones PR-MEM-2E's grounding rests on. The agent's card (`evidence/review/helix-r22.txt`, part 3) holds these and ten more (recency in repeat consumption, periodic time features, the power-of-cosine density, circular and helical codes inside language models, grid and lap cells), with what each was opened as. The session that built packet HELIX-0 checked by web search that the two 2026 records exist under these numbers and where they were published; it rechecked no figure. Every figure below should be read against the PDF before it carries a decision.

```text
id            LIT-C-HAR-148
aspect        C-HAR, B-DAG
title         Structurally Aligned Subtask-Level Memory for Software Engineering Agents
authors       Kangning Shen, Jingyuan Zhang, Chenxi Sun, Wencong Zeng, Yang Yue
venue         ICML 2026, PMLR 306:111510-111521; arXiv:2602.21611v1
date          2026-02-25
links         https://arxiv.org/abs/2602.21611 ; https://proceedings.mlr.press/v306/shen26ad.html
evidence      paper; HTML of v1 read through a summarising fetch; code not released per the agent's read
claims        Each memory entry carries a stage category (ANALYZE, REPRODUCE, EDIT, VERIFY). Retrieval filters on the category exactly, then takes the nearest intent by cosine. SWE-bench Verified Pass@1 rises 2.3 to 6.8 points over four models (abstract: +4.7 mean). Ablation on one model: 56.1 with the category filter, 53.8 with global top-1, 52.2 with no memory, 51.1 with instance-level memory.
value_to_us   The nearest neighbour of the phase address, and it is the control arm: a four-value stage used as an exact discrete key is the published win. Nothing opened shows a smooth kernel over stage beating that key. It is why PR-MEM-2E's stage B compares the kernel with the exact cell (BIN) and why ONE_MIND §3.5.7 owes the stage as a typed field first.
disposition   baseline form for stage B (exact stage key); not reproduced
repro         not reproduced by us; the ablation is one backbone, seeds not stated
conflicts     none found
read_by       R22 research agent of the cloud session for Stewart, 2026-12-23 (summarising fetch); existence and venue checked by web search the same day
```

```text
id            LIT-C-HAR-149
aspect        C-HAR, B-DAG
title         REM: What to Store, When to Recall, What to Forget in Experience Memory for Coding Agents
authors       Chen and 8 others (Yale, Amazon), as the agent read them; not verified
venue         arXiv:2610.27377; a NeurIPS 2026 listing exists
date          2026-10 (arXiv number); day not verified
links         https://arxiv.org/pdf/2610.27377
evidence      preprint; PDF read through a summarising fetch
claims        Each finished trajectory is stored as a document in four phases (localize, understand, fix, verify), about 270 tokens. A larger record is held back until the run's first failed validation and removed after one exposure. Retrieval match@1 68.7% against 55.6% for the best other system (not a shared setup). Task resolution 27.6% against 24.9% with no memory, not significant (p = 0.22). The two strongest models lost 2.0 to 9.1 points under every memory condition (one run each).
value_to_us   The timing signal that paid was an event in the work cycle (the first failed check), not a continuous phase, and forgetting after one pass was kept. Memory can cost a strong agent: PR-MEM-2E's recall of re-read files says nothing about that cost, and the block says so.
disposition   design input (recall at a phase boundary; evict after one exposure); warning on what recall does not show
repro         not reproduced by us
conflicts     better retrieval with no significant task gain; read with LIT-C-HAR-148, which reports task gains
read_by       R22 research agent of the cloud session for Stewart, 2026-12-23 (summarising fetch); existence checked by web search the same day
```

```text
id            LIT-C-HAR-150
aspect        C-HAR, B-DAG
title         Agent Workflow Memory
authors       Zora Zhiruo Wang, Jiayuan Mao, Daniel Fried, Graham Neubig
venue         arXiv:2409.07429 (2024); ICML 2025 per the agent's read
date          2024-09
links         https://arxiv.org/abs/2409.07429
evidence      paper; HTML of v1 read through a summarising fetch
claims        Reusable routines induced from past trajectories and put in the agent's memory raise WebArena success from 23.5 to 35.5 (GPT-4) and cut steps from 7.9 to 5.9; online induction helps most as train and test drift apart. Rule-based induction does as well as a model (35.6 against 35.5). Memory is not selected by position in the task, time or recency.
value_to_us   The win came from abstracting what recurs, not from a lookup key. That agent work recurs need not be re-measured; whether a key over the recurrence adds anything is what PR-MEM-2E measures.
disposition   context; not a baseline for a file-read lookup
repro         not reproduced by us
conflicts     none found
read_by       R22 research agent of the cloud session for Stewart, 2026-12-23 (summarising fetch)
```

```text
id            LIT-C-HAR-151
aspect        C-HAR, B-DAG
title         Memp: Exploring Agent Procedural Memory
authors       Fang and 8 others, as the agent read them; not verified
venue         arXiv:2508.06433v3 (a Findings of ACL 2026 listing was seen in search and not opened)
date          2025-08
links         https://arxiv.org/abs/2508.06433
evidence      preprint; HTML of v3 read through a summarising fetch
claims        Procedural memory built from trajectories raises ALFWorld test success from 42.14 to 77.86 (GPT-4o). On TravelPlanner the retrieval key matters little: random sampling 74.59, query key 73.38, keyword key 76.02 (no memory 71.93). Retrieval is cosine similarity of task keys; step position, recency and phase are not used.
value_to_us   A published case where the best key is 1.4 points above a random draw from the store and another key is below it: a prior against expecting much from any key, which is why PR-MEM-2E counts the ceiling before building an arm.
disposition   prior only
repro         not reproduced by us
conflicts     none found
read_by       R22 research agent of the cloud session for Stewart, 2026-12-23 (summarising fetch)
```
