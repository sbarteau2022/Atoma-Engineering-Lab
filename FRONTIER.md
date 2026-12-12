# FRONTIER — frontier literature document

This file holds the stage I5 deepdive output defined in `ONE_MIND.md` §4.0 and §4.7: summaries of other people's work, grouped by aspect id (§4.0.1), each with a metadata block. Every claim here is **EXTERNAL**: reported by others, never a result of this system, and never cited in `ONE_MIND.md` §9. Decisions drawn from it are made in `ONE_MIND.md` (§4.6 and §6), not here.

One section per aspect. Each aspect section is written by its own deepdive and may be revised only by a later deepdive of the same aspect.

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
