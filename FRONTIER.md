# FRONTIER.md

Frontier literature document (ONE_MIND.md §4.7). Summaries of other people's work, grouped by aspect id (§4.0.1), each with a metadata block. Every claim here is **EXTERNAL**: reported by others, never a result of this system, never cited in ONE_MIND §9. Decisions drawn from this file are made in ONE_MIND.md (§4.6, §6), not here.

Each aspect section is written by its own deepdive session. Keep sections in §4.0.1 order and do not edit another aspect's section.

---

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
