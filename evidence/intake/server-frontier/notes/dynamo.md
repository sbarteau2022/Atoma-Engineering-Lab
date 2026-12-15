# Dynamo — pinned 340f6d59f05112a24fd393404ad75441fa796411 (2026-12-15), repo https://github.com/ai-dynamo/dynamo
Scope read: Cargo.toml workspace members; lib/router/{scheduler/src/selector/reference.rs (cost function, ~450 lines),
worker-selection/src/{selection_config.rs, softmax_picker.rs, conditional_disagg.rs}, kv-hashing/src/{routing.rs, salt.rs},
kv-indexer/src/{README.md, kv_cache_groups.rs, hybrid_prefix.rs, approximate_lru.rs, pruning.rs header}, kv-events/src/{residency.rs,
zmq_wire/mod.rs}, host/src/prefill_router/{mod.rs, handoff.rs}, state-sync/src/lib.rs, kv-router/src/plugins/hint_policy/kv_fetch.rs};
lib/memory/src/{lib.rs, nixl.rs}; lib/runtime/src/{transports.rs, pipeline/network/*, egress/push_router.rs}; lib/backends/{common/src/engine.rs,
vllm/src/{lib.rs, client.rs}}; components/src/dynamo/{vllm/args.py, trtllm/args.py, planner/core/{throughput_scaling.py,
load/predictors.py, perf_model/engine_query.py}}; docs/fern/.../kv-offload/{overview.md, integrations/overview.md}. Roughly 4k lines.

Key context: Dynamo is a layer ABOVE the engine (vLLM/SGLang/TRT-LLM). The engine owns the step loop, KV pages and kernels.
Dynamo owns frontend, tokenization, KV-aware routing, P/D orchestration, planner. **KVBM (the G1-G4 block manager) is removed at
this pin**: DOC docs/fern/pages/developer-guide/knowledge-base/kv-offload/overview.md ("KVBM was removed in v1.8.0"); READ
components/src/dynamo/vllm/args.py:743-763 (`_reject_dynamo_connector` raises if `DynamoConnector` appears, including nested in
MultiConnector), components/src/dynamo/trtllm/args.py:78-82. No kvbm crate exists in Cargo.toml workspace members (READ Cargo.toml:4-60).

## D1 Process/thread topology and the step loop
- Rust workspace: frontend (lib/frontend/{llm,preprocessor,protocols}), http-server, runtime, router (~20 crates under lib/router),
  tokens, memory, mocker, planner-adjacent crates (READ Cargo.toml:4-60). Planner, profiler and Python worker wrappers are Python
  (components/src/dynamo/*).
- Engine step loop is not Dynamo's: Rust vLLM backend proxies to an out-of-process vLLM over vLLM's native gRPC API
  (READ lib/backends/vllm/src/lib.rs:6-11, client.rs uses tonic `GrpcChannelPool`). `LLMEngine` trait is the Rust engine
  boundary taking `PreprocessedRequest` / emitting `LLMEngineOutput` (READ lib/backends/common/src/engine.rs:4-11).
- IPC: request plane over TCP (and QUIC/velo response variants) with Json or Msgpack payload codec (READ
  lib/runtime/src/pipeline/network.rs:154, lib/runtime/src/pipeline/network/{tcp,quic_response.rs,velo_response.rs});
  discovery/coordination via etcd; event plane over NATS or ZMQ (READ lib/runtime/src/transports.rs:9-13,
  transports/event_plane/{nats_transport.rs,zmq_transport.rs}).
- Router scoring runs in a `SchedulerQueueActor` tokio task (comment READ reference.rs:307-312).

## D2 Scheduler (router-level, not engine batching)
- Router modes: RoundRobin, Random, KV, Direct, LeastLoaded; PowerOfTwoChoices kept decodable only, "building a router with it
  fails" (READ lib/runtime/src/pipeline/network/egress/push_router.rs:117-127).
- **KV-aware cost function** (READ lib/router/scheduler/src/selector/reference.rs:206-346), lower is better, in units of blocks:
  - `overlap_credit_blocks = credit*decay * device_overlap + host_w * host_overlap + disk_w * disk_overlap + shared_mult * shared_beyond_local` (:251-254)
  - `raw_prefill_blocks = (active_prefill_tokens + isl) / block_size` (:290-301); `adjusted = max(0, raw - overlap_credit)` (:302)
  - `logit = prefill_load_scale * adjusted + decode_cost_blocks + decode_active_request_weight * active_requests` (:303-304)
  - Decay: `1/(1 + overlap_score_credit_decay * excess_prefill_blocks/request_blocks)` relative to least-loaded eligible worker (:235-249) —
    trades cache locality for prefill balance.
  - Decode-pool branch: `max(0, decode_blocks - overlap_credit) + active_cost` (:263-285).
  - Taint multiplier applied multiplicatively afterwards (:350-361).
- Defaults (READ lib/router/worker-selection/src/selection_config.rs:68-115): overlap_score_credit 1.0, decay 0.0, prefill_load_scale
  1.0, decode_active_request_weight 0.0, host_cache_hit_weight 0.75, disk_cache_hit_weight 0.25, router_temperature 0.0;
  shared_cache_multiplier 0.5 when shared_cache_type=hicache else 0 (reference.rs:141-146).
- Picker: temperature 0 = argmin with uniform random tie-break; T>0 = range-normalized softmax `exp(-(c-min)/(span*T))`
  (READ softmax_picker.rs:15-16, 37-102, 147-148).
- Session affinity, admission, LoRA demand routing are separate crates (lib/router/{session-affinity,admission},
  lib/router/host/src/lora_routing.rs) — not read in depth (UNREAD).

## D3 KV memory (router's model of it)
- Block identity: `LocalBlockHash = xxh3_64(token_ids_le_bytes, seed)` (READ lib/router/kv-hashing/src/routing.rs:20-25, 56-75);
  seed derived from cache namespace + LoRA name (READ kv-hashing/src/salt.rs:12-19, 56-68). Sequence hash chains:
  `seq[i] = hash(seq[i-1] || local[i])` (DOC lib/router/kv-indexer/src/README.md:59). Optional `lookahead_tokens` (1 = Eagle window)
  folds following tokens into a block hash (READ routing.rs:39-49).
- Router accepts engine-provided sequence hashes as opaque ids; RadixTree navigates by LocalBlockHash so it does not need to
  reproduce engine hashing (DOC README.md:61-73).
- Indexers: single-threaded RadixTree, ConcurrentRadixTreeCompressed, PositionalIndexer (DashMap keyed (pos,hash)), thread-pool
  wrapper with sticky writes (DOC README.md:9-27). EXTERNAL claim: ">10M events+requests/s, p99 <10µs" (README.md:5).
- **Hybrid (recurrent) models**: `KvCacheGroupResidency` tracks which worker holds which recurrent-state checkpoint per tier; an
  attention-only prefix match overestimates reusable prefix because a hybrid engine can resume only at a boundary where every
  recurrent group has state (READ lib/router/kv-indexer/src/kv_cache_groups.rs:4-18). `hybrid_prefix.rs` cuts the match at the
  last complete checkpoint (READ hybrid_prefix.rs:22-40, `Checkpoint{position,hash}`, `resume_cap`). Worker joins per-group
  engine events into one tagged event per complete checkpoint (`ZmqEventNormalizer`, same comment).
- Approximate mode (no engine events): router predicts residency with a capacity/LRU model and TTL expiry in 100 ms buckets
  (READ approximate_lru.rs:4-17, pruning.rs EXPIRY_BUCKET).

## D4 KV tiers and persistence
- Router indexes tiers `Device | HostPinned | Disk | External` (READ lib/router/kv-events/src/residency.rs:14-20) and credits them with
  separate weights (D2). Engines report per-tier differently: vLLM OffloadingConnector per tier, SGLang HiCache per tier, TRT-LLM
  cached/not only (DOC kv-offload/overview.md "What the Router Sees per Engine").
- Tier storage is delegated: engine-native (vLLM OffloadingConnector, SGLang HiCache) or external managers (LMCache via
  `LMCacheMPConnector`, Mooncake as HiCache backend, FlexKV, KVCR) (DOC kv-offload/integrations/overview.md).
- KVCR (KV Cache Runner) = worker-to-worker block fetch directed by router hints; router sends `kv.fetch@1.0` action only when
  fetch adds >= `min_additional_blocks`, skips unreachable sources (READ lib/router/kv-router/src/plugins/hint_policy/kv_fetch.rs:3-15).
  KVCR implementation itself is not in this repo ("build your own image", DOC integrations/overview.md).
- `dynamo-memory` crate: storage kinds System/Pinned/Device(id)/Disk(mmap) with RAII NIXL registration (READ lib/memory/src/lib.rs:4-10,
  94-106; nixl.rs:23-40). At this pin only the multimodal preprocessor depends on it (READ lib/frontend/preprocessor/Cargo.toml:54,
  src/media/rdma.rs) — it is not a KV tier manager anymore.
- Persistence across restart: router recovery via worker-side `LocalKvIndexer` with circular event buffer (DOC README.md:18) and
  state-sync "recovery" (READ lib/router/state-sync/src/lib.rs:9-11). KV bytes themselves: no Dynamo-owned persistent format
  (absent; searched kvbm, DiskStorage users).

## D5 Execution model
Not applicable (layer above the engine). Rust frontend tokenizes and preprocesses so engines receive token ids.

## D6 Hardware identification and kernel selection
Not applicable for kernels. Topology-aware peer selection for KV transfer exists (DOC
docs/.../router/topology-aware-kv-transfer.md referenced from overview.md; UNREAD in code).

## D7 Quantization
Not applicable (engine-owned).

## D8 Speculative decoding
Router hash supports Eagle lookahead window (routing.rs:39-49). Planner decode sizing takes `accept_length` (READ
planner/core/throughput_scaling.py:566, perf_model/ais_adapter.py:785). No draft logic in Dynamo.

## D9 Multi-device and distributed
- **Disaggregated P/D decision ("conditional disagg")** (READ lib/router/worker-selection/src/conditional_disagg.rs):
  `net_new = prompt - min(decode_chosen_cached, prompt)` (:145-149). Policy `isl_bounding` (default) bypasses remote prefill
  (runs prefill locally on the decode worker) iff `net_new < 2048` AND `net_new/prompt < 0.7` (:17-23, 235-246). `prefill_load`
  bypasses when the chosen prefill worker is over a busy threshold; `isl_or_load` ORs both (:27-35, 337-338). Call site
  lib/router/host/src/prefill_router/conditional_bypass.rs:145.
- Two handoff shapes (READ prefill_router/mod.rs:135-151): `Bootstrap` (SGLang: decode starts concurrently, gets bootstrap
  host/port/room and prefill DP rank) and `Completed` (vLLM/TRT: prefill returns `disaggregated_params`/kv_transfer_params, then
  decode). Staged KV on the prefill worker is freed only by the decode worker's transfer-complete path, so prefill is not aborted
  on client disconnect (READ handoff.rs:34-37, mod.rs:153-158). Decode drain bound 5 s (handoff.rs:32).
- KV transfer itself is engine-side: vLLM `NixlConnector` configured via `--kv-transfer-config` (READ vllm/args.py:722-740,
  766-784); NIXL default for legacy `--connector` was dropped ("default is no longer nixl", args.py:387).
- **Planner (SLA autoscaling)**, Python: per-pool replicas = `ceil(demand_rps / (engine_rps * target_utilization))` (READ
  planner/core/throughput_scaling.py:594-595); engine_rps found by searching batch sizes against TTFT SLA (prefill) or ITL SLA
  (decode) on a perf model, with KV hit rate reducing effective prefill ISL (READ perf_model/engine_query.py:527-560,
  throughput_scaling.py:448-566). Load forecasting: Constant, ARIMA (pmdarima), Prophet, Kalman (READ load/predictors.py:26-28,
  115-366). Kubernetes and virtual connectors apply decisions (planner/connectors/{kubernetes.py,virtual.py}).
- Router replicas sync active-sequence state and load (READ state-sync/src/lib.rs:9-16).

## D10 Determinism and reproducibility
Seeded picker: when deterministic, candidates are sorted by (worker_id, dp_rank) before offering so "seeded picks replay only over
a fixed candidate order" (READ reference.rs:424-434; softmax_picker.rs:185-187 `with_seed`). Mocker engines (lib/mocker) and
offline replay bench (lib/bench/offline_replay_bench.rs) support trace replay of routing (READ file list; contents UNREAD).

## D11 Failure behaviour and observability
- Loud refusals: removed KVBM configs raise with migration text rather than silently disabling (READ vllm/args.py:834-839,
  trtllm/args.py:78-82 "must fail rather than silently disabling it"); removed router mode decodes but fails on build
  (push_router.rs:121-124); invalid weights rejected (selection_config.rs:47-66).
- Documented lossy spots: approximate-mode LRU not rolled back on failed synthetic event (approximate_lru.rs:15-17);
  multiplicative taint "assumes a non-negative score" with a known sign sensitivity (reference.rs:355-357); hybrid
  residency signatures use 64-bit XOR fingerprint equality, ~2^-64 collision accepted (kv_cache_groups.rs:41-46).
- Every cost row is logged with its full arithmetic at DEBUG, stamped with request_id/worker_type (reference.rs:274-343).
- Metric `dynamo_component_kv_cache_events_applied` confirms event ingestion (DOC overview.md).

## D12 What is distinctive and worth taking
1. **Cost in units of blocks with explicit tier weights** (reference.rs:251-304; defaults selection_config.rs:68-115). One
   linear formula, every term named and logged. Fits our "value labelled with the rule that produced it". READ.
2. **Hybrid checkpoint-aware prefix matching** (kv_cache_groups.rs:4-18, hybrid_prefix.rs). For Qwen3.5 (18 gated-delta layers) a
   prefix hit is only usable at a boundary where recurrent state was snapshotted; our snapshot store must publish checkpoint
   positions, and prefix lookup must cap at the last checkpoint, not the last matched page. READ.
3. **Conditional disagg as a two-threshold rule** on net-new tokens after cache hit (conditional_disagg.rs:17-23, 235-246): cheap,
   explainable, and the same "effective ISL" idea applies to local decisions (e.g., when to chunk prefill). READ.
4. **Salted chained xxh3 block identity** including LoRA/namespace and Eagle lookahead (routing.rs, salt.rs). Our SHA-256 chain
   should likewise fold adapter/namespace/model-version into the root seed. READ.
5. **Fail-loud removal of features** with migration messages (vllm/args.py:743-763). Matches our refuse-with-named-hole rule. READ.
6. **Seeded, order-fixed selection for replay** (reference.rs:424-434). READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-dynamo
- aspect: distributed serving control plane (routing, P/D, planner)
- title: NVIDIA Dynamo source audit
- authors: NVIDIA (ai-dynamo)
- venue: GitHub
- date: 2026-12-15 (pin)
- links: https://github.com/ai-dynamo/dynamo
- evidence: code (pinned 340f6d59f05112a24fd393404ad75441fa796411)
- claims: KV router cost = prefill blocks minus tier-weighted overlap + decode blocks; conditional disagg by net-new ISL thresholds;
  hybrid-model checkpoint-aware prefix index; KVBM removed in v1.8.0, tiers delegated to engines / LMCache / Mooncake / KVCR.
- value_to_us: high for control-plane design (Rust/Tokio router, labelled cost terms, hybrid checkpoint matching); none for kernels.
- disposition: take ideas 1-6; do not adopt as dependency.
- repro: not run (read-only audit).
- conflicts: Many public docs/blogs still describe KVBM G1-G4 tiers; code at this pin rejects KVBM.
- read_by: Claude (cloud session, subagent), 2026-12-15
