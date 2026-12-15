# llm-d + llm-d-inference-scheduler — pinned llm-d 3ad35e52af262ba05dab97df876749fda8905ec3 (2026-12-14), llm-d-inference-scheduler 8e6ab2ff87b86aecb32f3432090bd32a5289413f (2026-12-15); repos https://github.com/llm-d/llm-d , https://github.com/llm-d/llm-d-inference-scheduler
Scope read: llm-d-inference-scheduler (Go module `github.com/llm-d/llm-d-router`, go.mod:1; builds on
sigs.k8s.io/gateway-api-inference-extension v1.6.2, go.mod:65): pkg/epp/scheduling/scheduler_profile.go (score accumulation),
pkg/epp/framework/plugins/scheduling/scorer/{prefix/plugin.go (full), loadaware/load_aware.go, kvcacheutilization/kvcache_utilization.go},
profilehandler/disagg/{README.md, prefix_based_pd_decider.go, nixl_health_pd_decider.go header},
requesthandling/dataproducer/{approximateprefix/{README.md, plugin.go}, prefixhash/hashing.go, p2psource/producer.go header},
pkg/kvcache/{README.md, backend.go, speculative.go header, kvblock/{README.md, token_processor.go, index.go, hma.go}},
pkg/kvevents/{README.md, replay.go header}, pkg/coordinator/connectors/kv/nixl.go, pkg/epp/flowcontrol/README.md.
llm-d: COMPONENTS.md, guides/{tiered-prefix-cache, p2p-kv-cache-sharing}/README.md heads. ~3k lines.

Key context: llm-d is a Kubernetes distribution (guides, Helm values, well-lit paths) around vLLM/SGLang; it contains no engine
code (llm-d tree: docs, guides, helpers, patches; READ `ls`). The code is the scheduler repo: an Envoy ext-proc "Endpoint Picker"
(EPP) plus a P/D routing sidecar ("coordinator", cmd/{epp,pd-sidecar,coordinator}). Everything is a layer above the engine.

## D1 Process/thread topology and the step loop
- EPP is a Go service plugged into Envoy/Gateway API Inference Extension; request flow: parsers (OpenAI, Anthropic, vLLM HTTP/gRPC,
  SGLang HTTP/gRPC; READ dir list pkg/epp/framework/plugins/requesthandling/parsers/*) -> data producers (tokenize, prefix match,
  inflight load) -> screeners/admitters -> flow control -> scheduling profiles (filters -> scorers -> picker) -> PreRequest hooks.
- P/D sidecar (cmd/pd-sidecar, pkg/coordinator) runs beside the decode pod: sends prefill leg, then decode leg with kv_transfer_params
  (READ pkg/coordinator/connectors/kv/nixl.go:28-80).
- Engine step loop: not applicable (vLLM/SGLang own it).

## D2 Scheduler (endpoint picker)
- Profile score = sum over scorers of `clamp01(score) * weight` (READ pkg/epp/scheduling/scheduler_profile.go:288-303, clamp at
  :541-549). Pickers: max-score, random, weighted-random (dir pkg/epp/framework/plugins/scheduling/picker/*).
- **Prefix scorer** (READ scorer/prefix/plugin.go:135-197): `score = w*min(1, matchBlocks*blockSize/8192)^2 + (1-w)*matchBlocks/totalBlocks`,
  default w = 0 so only match ratio counts (:64-69, 171-180). Missing match info => 0 with a log line (:148-152, 182-185).
- **Load scorers**: load-aware `0.5*(1 - min(waiting, 128)/128)`, 0.5 when queue empty (READ loadaware/load_aware.go:35-36, 101-120);
  kv-cache-utilization `1 - KVCacheUsagePercent` (READ kvcacheutilization/kvcache_utilization.go:93). Others present by name:
  queuedepth, runningrequests, activerequest, tokenload, latency (predicted), contextlengthaware, loraaffinity/residency,
  sessionaffinity, nohitlru (dir list; bodies UNREAD).
- Flow control: priority bands, fairness policies, queuing under saturation and displacement of lower-priority queued items
  (DOC pkg/epp/flowcontrol/README.md:17-21). Agent awareness: request-header plugins `agentlineage`, `agentidentity`, `qoscontract`,
  and a guide `turn-priority-fairness` (dir names; UNREAD in code).

## D3 KV memory (router's model of engine KV)
Two producers write `PrefixCacheMatchInfo`:
- **Approximate** (`approx-prefix-cache-producer`): router hashes prompt tokens into blocks and remembers which endpoint it sent them
  to; per-pod LRU index; default block 64 tokens, floor 64 (READ approximateprefix/plugin.go:55-63, 244-250), per-pod capacity
  31250 entries or auto-tuned from engine metrics, tiers `[hbm,cpu]` compared not added, match cap 131072 tokens (DOC
  approximateprefix/README.md "Parameters"). Hash: xxhash64 chain over (content hash, previous block hash, multimodal features), block
  0 seeded by model + cache salt (READ prefixhash/hashing.go:105-110, 157). Entries a request inserted are removed if the response shows
  the request never ran (DOC README.md:7).
- **Precise** (`precise-prefix-cache-producer` + pkg/kvcache): fed by engine KV events. Token processor must reproduce vLLM's block
  hash: default `cbor-fnv` (FNV-64a over canonical CBOR `[parent, tokens, extra]`) or `xxh64`, seed aligned with vLLM
  `PYTHONHASHSEED`/NONE_HASH, default block 16 (READ kvblock/token_processor.go:35-75, 149-160, 197-231). Extra keys (multimodal,
  cache salt) use SHA-256 (READ kvblock/extra_keys.go:20,53).
- Index backends: in-memory LRU, cost-aware memory, Redis (shared across EPP replicas) (READ kvblock/index.go:58-83).
- Match = longest run of consecutive hits from block 0 per pod, weighted per tier (DOC pkg/kvcache/README.md "Matching").
- **Speculative index**: a routing decision is inserted as a TTL hint so a request moments later with the same prefix matches that pod
  before engine events arrive; two-generation expiry, no scan (READ pkg/kvcache/speculative.go:17-28).
- **Hybrid/HMA**: `GroupCatalog` tracks vLLM KV-cache groups per pod; eviction reference-counted at group level (READ kvblock/hma.go;
  DOC kvblock/README.md "Grouped (HMA) Entries"). For hybrid Mamba/GDN models under P/D, `excludeDecodeWhenDisaggregated` records the
  prompt on the prefill endpoint only, because decode endpoints "cannot serve a prefix hit from KV received over the P/D transfer"
  (DOC approximateprefix/README.md, parameter list).

## D4 KV tiers and persistence
- Router tier weights (precise path): gpu 1.0, cpu 0.8, cpu_pinned 0.8, storage/disk 0.6, shared_storage/external 0.4,
  object_store 0.2 (READ pkg/kvcache/backend.go:46-56). `TailOnly` tiers score only past the longest in-memory chain any pod holds, so
  storage hits steer only otherwise-cold requests (READ backend.go:33-39; DOC kvcache/README.md "Tail-only tiers").
- Tier storage is the engine's or a plugin's: guides use vLLM `OffloadingConnector` (CPU in /dev/shm, optional shared FS via
  `TieringOffloadingSpec`), SGLang HiCache, LMCache connector, or MooncakeStore (DOC llm-d guides/tiered-prefix-cache/README.md:12-20).
- **P2P KV sharing**: `p2p-source-producer` picks a peer within one block of the most-cached prefix and writes
  `kv_transfer_params.remote_kv_source` plus a header; engine pulls from the peer's CPU tier instead of recomputing; pull only when the
  source holds >= `minCachedTokenDelta` more tokens (READ p2psource/producer.go:17-22; DOC guides/p2p-kv-cache-sharing/README.md:10-20).
  Peers must share block size, PYTHONHASHSEED and TP layout (same DOC).
- Router-state persistence: Redis index backend; cross-replica sync of a recent window of prompt hashes (not a full restore), with
  `crossReplicaStateTTL` to survive an in-place EPP restart (DOC approximateprefix/README.md). Event recording/replay to a
  length-delimited file: `u32be len | uvarint topic | u64be seq | uvarint source | payload` (READ pkg/kvevents/replay.go:17-33).
- KV bytes persistence: absent in these repos (engine/LMCache/Mooncake concern).

## D5 Execution model
Not applicable (layer above the engine).

## D6 Hardware identification and kernel selection
Not applicable. Router reads DCGM and engine metrics (datalayer/source/{dcgm,metrics}); topology affinity scorer/filter (dir names).

## D7 Quantization
Not applicable.

## D8 Speculative decoding
Not applicable (no draft logic). "Speculative" in pkg/kvcache refers to routing hints (D3).

## D9 Multi-device and distributed
- **P/D decision**: `DisaggProfileHandler` always runs decode profile, then prefill profile only if the prefill decider approves
  (DOC profilehandler/disagg/README.md "How It Works"). `prefix-based-pd-decider`: remote prefill iff
  `inputTokens - hitPrefixTokens >= nonCachedTokens` on the chosen decode endpoint; nonCachedTokens=0 disables (READ
  prefix_based_pd_decider.go:45-46, 134-135, 264-301). Also always-disagg, kv-compat (decline when prefill/decode KV layouts differ)
  and **NIXL-health decider**: declines remote prefill for a decode endpoint whose engine reports failed NIXL transfers above a
  threshold within a window, with escalating decline durations (READ nixl_health_pd_decider.go:50-70, 122-126).
- Transfer protocol in sidecar (NIXL): prefill request sends `do_remote_decode=true`; decode forwards prefill's `kv_transfer_params`
  plus `do_remote_prefill` only if `remote_block_ids` is non-empty, because otherwise "do_remote_prefill fails a vLLM assertion that
  exits the engine" (READ pkg/coordinator/connectors/kv/nixl.go:28-75). Other connectors: sglang, offloading, shared_storage
  (dir pkg/coordinator/connectors/kv).
- KV events: ZMQ SUB per engine endpoint, decoded by engine adapter, fanned to a sharded worker pool keyed so one block's events stay
  ordered; refcount dedup forwards a removal only when no announcement still references the block; "partial-block anchors" let an
  engine with smaller pages (SGLang page 1) continue a canonical-block chain (DOC pkg/kvevents/README.md:9-48).
- E/P/D (encode disaggregation) supported by the same profile handler (DOC disagg/README.md).

## D10 Determinism and reproducibility
Wire-event recording and replay through the same pool so dedup and parent resolution re-run identically (READ kvevents/replay.go:17-24).
Decision history capture (pkg/epp/scheduling/{decisionhistory,capture}; collector call READ scheduler_profile.go:294-296).
Seeds for pickers: UNREAD.

## D11 Failure behaviour and observability
- Mixed. Silent-ish: invalid load-aware threshold replaced by default with an info log (load_aware.go:59-63); block size below 64
  overridden with a WARNING (approximateprefix/plugin.go:244-250); missing prefix info scores 0 (prefix/plugin.go:148-152).
- Loud: invalid matchLengthWeight rejected at config (prefix/plugin.go:85-92); negative nonCachedTokens rejected
  (prefix_based_pd_decider.go:59-61); unknown hash algorithm rejected (token_processor.go:149-153).
- OpenTelemetry spans per scorer and match walk (`llm_d.kv_cache.prefix_match` attrs: key_count, walked, longest_chain; DOC
  kvcache/README.md "Tracing"); Prometheus metrics for dedup suppressed/forwarded removals.
- Config surface: very large (≈25 scorers, ≈10 filters, ≈15 producers, flow control); each plugin documented in a README.

## D12 What is distinctive and worth taking
1. **Router must reproduce engine block hashing bit-for-bit** (token_processor.go cbor-fnv/xxh64, PYTHONHASHSEED). If our engine exposes
   prefix hashes to a Rust control plane, publish the hash spec (SHA-256 chain, page size, seed derivation) as part of the C ABI so
   routers need not guess. READ.
2. **Speculative routing hints with TTL** (speculative.go:17-28): bridge the gap between dispatch and the engine's "stored" event —
   applicable to our ticketed engine shell (ticket issued => provisional prefix ownership). READ.
3. **TailOnly tier scoring** (backend.go:33-39): slow tiers only break ties for requests no fast tier can serve. Cheap rule for an
   SSD snapshot tier. READ.
4. **Hybrid-model caveat in P/D**: decode side cannot reuse KV received over transfer for GDN/Mamba prefixes (approximateprefix
   README, `excludeDecodeWhenDisaggregated`). Confirms that recurrent snapshot state must be first-class in any transfer/prefix
   design for Qwen3.5-style models. DOC.
5. **Refcounted removal dedup + partial-block anchors** for engines with different page sizes (kvevents README:30-48). Relevant if our
   16-token pages must map onto a router's larger canonical block. DOC.
6. **Health-gated disaggregation** (nixl_health_pd_decider.go): failing transport demotes to local prefill with backoff. READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-llm-d
- aspect: Kubernetes-native routing layer (endpoint picker, prefix/load scoring, P/D)
- title: llm-d and llm-d inference scheduler (llm-d-router) source audit
- authors: llm-d project (Red Hat, Google, IBM et al. per MAINTAINERS)
- venue: GitHub
- date: 2026-12-14 / 2026-12-15 (pins)
- links: https://github.com/llm-d/llm-d , https://github.com/llm-d/llm-d-inference-scheduler
- evidence: code (pinned llm-d 3ad35e52af262ba05dab97df876749fda8905ec3; scheduler 8e6ab2ff87b86aecb32f3432090bd32a5289413f)
- claims: weighted-sum scorer pipeline; approximate vs precise (KV-event) prefix index; per-tier weights with tail-only tiers;
  prefix-based P/D decider on non-cached tokens; NIXL-health gating; speculative routing hints.
- value_to_us: medium; ideas for exposing prefix state to a control plane; nothing for kernels.
- disposition: take ideas 1-6.
- repro: not run (read-only audit).
- conflicts: README of approximate producer says hybrid decode cannot reuse transferred KV; Dynamo instead models hybrid checkpoints
  explicitly in its index (see dynamo.md D3).
- read_by: Claude (cloud session, subagent), 2026-12-15
