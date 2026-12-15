# LMCache — pinned ec126cea6a003d2f3de7ab4d4d1221f2ce309a5a (2026-12-15), repo https://github.com/LMCache/LMCache
Scope read: lmcache/v1/common/token_hasher.py (hash paths, ~350 lines); lmcache/v1/multiprocess/config.py (chunk-size arg);
lmcache/v1/distributed/{config.py (EvictionConfig), key_codec.py (FS names), l2_adapters/fs_l2_adapter.py (header, class, O_DIRECT,
atomic write), serde/asym_k16_v8.py header}; lmcache/v1/platform/_device_detect.py:321-370; lmcache/integration/vllm/lmcache_mp_connector.py
(connector class and hooks); lmcache/integration/sglang/unified_lmcache_mp_connector.py header; design docs under docs/design/v1/
(cache-identity.md, object-key-identity.md, distributed/storage_manager.md, distributed/l1_manager/l1-manager-types.md,
distributed/l2_adapters/{overall.md, p2p_l2_adapter.md}, multiprocess/{multi_chunk_size.md, unfull_chunk.md,
engine_driven_transfer_design.md, modules/blend.md}, mp_coordinator/{blend_index.md, persistence/README.md},
mp_observability/blend_observability.md); rust/{core,raw_block}/README.md. ~2.5k lines code + ~1.5k lines design docs.

Key context: at this pin LMCache is a **multiprocess (MP) cache server** beside the engine, not an in-process library. The old
in-process `LMCacheEngine`/`LocalCPUBackend` classes are absent (searched `class LMCacheEngine`, `class LocalCPUBackend`: no hits).
Engines connect through thin adapters: vLLM `LMCacheMPConnector(KVConnectorBase_V1, SupportsHMA)` (READ
lmcache/integration/vllm/lmcache_mp_connector.py:630), SGLang unified radix-cache connector that "never constructs an in-process
LMCache engine" (READ integration/sglang/unified_lmcache_mp_connector.py:1-7), plus TensorRT-LLM and ATOM adapters (dir list).
A fleet-level "MP coordinator" holds a key directory over many MP servers (docs/design/v1/mp_coordinator).

## D1 Process/thread topology and the step loop
- Engine owns the step. Connector hooks: `get_num_new_matched_tokens` (scheduler side, :1530), `start_load_kv` (:1214),
  `save_kv_layer` per attention layer for async copy during forward (:1276-1304), `wait_for_save` at forward exit (:1306),
  `request_finished` / `request_finished_all_groups` (:1948, :2035) (READ lmcache_mp_connector.py).
- MP server (`MPCacheServerContext`) holds StorageManager, TokenHasher, SessionManager, EventBus, LayoutDescRegistry (DOC
  engine_driven_transfer_design.md §2.1). Store and prefetch controllers each run one background thread driven by `select.poll()` on
  three eventfds per L2 adapter (store/lookup/load) (DOC distributed/l2_adapters/overall.md).
- Two transfer modes between engine and server (DOC engine_driven_transfer_design.md §1-2.1): **lmcache-driven** = CUDA IPC handles,
  server reads/writes engine GPU memory directly with interprocess events; **engine-driven** = engine gathers/scatters KV into CPU
  chunks (inline or POSIX shm) and commits bytes, for CPU/XPU/HPU and other non-CUDA devices. RPC transport is gRPC
  (lmcache/v1/multiprocess/transport/grpc_impl; generator lmcache/v1/transport/grpc/_proto_gen).

## D2 Scheduler
Not applicable (engine schedules). LMCache contributes lookup results (hit tokens) that the engine scheduler uses, and an optional
`CB_REORDER_PLAN` that suggests a prompt reorder within a time budget, never applied by the server (DOC modules/blend.md "Wire contract").

## D3 KV memory (chunking and hashing)
- **Chunk size**: server minimum `--chunk-size` default 256 tokens (READ lmcache/v1/multiprocess/config.py:457-463); effective chunk =
  max(server min, client min) rounded up to the model's required alignment; per `(model_name, world_size)` registration key so one server
  can serve several chunk sizes (DOC multiprocess/multi_chunk_size.md "Terminology").
- **Hash**: rolling prefix hash per complete chunk, `h_i = H(h_{i-1}, chunk_i)` starting from NONE_HASH; partial chunks discarded by
  default (READ token_hasher.py:307-346). Default algorithm blake3 over `prefix_hash || packed token bytes`, 32-byte digest (READ
  token_hasher.py:38-59, 89). Alternatively vLLM's `sha256_cbor` loaded from vLLM with NONE_HASH taken from vLLM (:116-135, 186-214).
  If neither loads, **falls back to Python builtin `hash` with a warning**, and warns again if PYTHONHASHSEED is unset (:145-160).
  Client-computed hashes are accepted only when the server also uses blake3 (:283-305).
- **Object identity**: `ObjectKeyIdentity` = chunk hash, model, packed KV rank, object group, cache salt, plus sorted immutable tags
  (DOC object-key-identity.md; cache-identity.md). Persistent name `<model>@<rank>@<group>@<hash>[@<salt>][@x1-<base64url json tags>]`
  (DOC cache-identity.md). A Rust PyO3 extension exports the same identity type (DOC rust/core/README.md).
- **Hybrid models**: each chunk stored as one object per (object group × KV rank); groups are full attention, sliding window, recurrent
  state, aux. Prefetch result is one bitmap per row; policy `prefix` takes the longest prefix every row can serve under its window
  (DOC distributed/storage_manager.md "Why grouped keys", "Public types"). **Unfull chunk** (off by default): store the trailing
  partial chunk too, because for hybrid models vLLM block size forces chunks of ~400-1152 tokens and "a Mamba/GDN layer can only
  resume where its state was saved" (DOC multiprocess/unfull_chunk.md "Summary").
- Eviction policies: LRU, ARC, IsolatedLRU, noop, FIFO; trigger watermark 0.8, eviction ratio 0.2 (READ
  lmcache/v1/distributed/config.py:572-583).

## D4 KV tiers and persistence
- **L1** (one medium per manager): pinned host DRAM, Device-DAX (CXL), NVMe slab via GPUDirect Storage, and "shadow" (borrowed views of
  a peer's bytes) (DOC distributed/l1_manager/l1-manager-types.md table; files lmcache/v1/distributed/l1_manager/{dram,devdax,gds,shadow}.py).
- **L2 adapters** (READ dir lmcache/v1/distributed/l2_adapters): fs, fs_native, raw_block (Rust pread/pwrite or io_uring on a raw device,
  DOC rust/raw_block/README.md), S3, Valkey/RESP (incl. RDMA), Aerospike, Bigtable, HF3FS, HF bucket, SageMaker HyperPod, DAX, NIXL
  (native/store), Mooncake Store, GDR peer, P2P (a peer server's L1 as an L2 tier, pulled over RDMA or read in place on shared CXL;
  DOC l2_adapters/p2p_l2_adapter.md), plugin adapters, fault-injection.
- Prefetch contract: `submit_prefetch_task` makes retained objects resident in L1, planned in one step over the union of L1 and L2,
  with read locks and TTL; results split into l1_hit_cells / l2_hit_cells (DOC storage_manager.md "Contract").
- **On-disk format (fs L2)**: one `.data` file per ObjectKey holding **only raw tensor bytes, no header**; filename encodes all key fields
  so it is reversible on startup; names over the FS limit become `l-<sha256>.data` and are then not reversible (READ
  fs_l2_adapter.py:1-8, 239-252; key_codec.py:104-120). Writes go to a tmp path then `os.replace` (READ fs_l2_adapter.py:533, 684);
  optional O_DIRECT with fallback to buffered I/O when the FS refuses it (READ :60-100, 549-632).
- **Serde** between L1 and L2 (dir lmcache/v1/distributed/serde): fp8, asymmetric K16/V8 (V quantized to FP8 with header carrying V's
  scale; or "split-tier" where K stays in L1 and only V goes to L2) (READ serde/asym_k16_v8.py:1-30), turboquant, AES-GCM encryption.
- **Survive restart**: L2 bytes survive (files/remote stores); fs names are reversible. Coordinator state is persisted as components:
  KeyDirectory, CacheUsageManager, EventGate stream cursors (fencing a restarted server's stale L1), LRU order, pins, quotas; each
  restores its own section, order-independent, refusing a double load; CHECKPOINT vs METADATA persistence types (DOC
  mp_coordinator/persistence/README.md).

## D5 Execution model
Not applicable (layer beside the engine). One relevant point: CacheBlend retrieve is a single flat native plan (int64 work tables,
invariant specs cached per GPU context) enqueued in one `cuda_ops` call, with no fallback path (DOC modules/blend.md "Retrieve").

## D6 Hardware identification and kernel selection
Device registry with external entry-point specs (READ _device_detect.py:55-153). Order: explicit backend env -> `RuntimeError` if not
available (loud, :252-277); `DEVICE_TYPE` env -> **warning and fall back to auto-detect** if unavailable (:340-351); else first registered
available device; else CPU stub (:353-363). Devices: cpu, cuda, rocm, xpu, hpu, npu, mlu, musa, gcu, neuron, rbln, supa (dir
lmcache/v1/platform/devices). No Apple MPS/Metal device (absent; searched devices dir), though Apple Silicon CPU wheels bundle the Rust
core (DOC rust/core/README.md).

## D7 Quantization
KV quant only at the storage boundary: FP8, K16/V8, turboquant serde (D4). Weights: not applicable.

## D8 Speculative decoding
Not applicable (absent; searched dir names).

## D9 Multi-device and distributed
- Transfer channels: NIXL and Mooncake Transfer Engine implementations (READ dir lmcache/v1/distributed/transfer_channel/impl/
  {nixl_impl.py, mooncake_te_impl.py}).
- P2P between servers via the P2P L2 adapter; P2P receiver issues one prefetch row per (object group, kv rank) with policy `full`
  restricted to local DRAM L1 (DOC storage_manager.md "Callers").
- Fleet coordinator keeps a key directory fed by one cache-event stream; serves prefix lookup and (opt-in) blend lookup over the fleet
  (DOC mp_coordinator/blend_index.md).
- **CacheBlend (non-prefix reuse)**: lookup has a prefix leg (contiguous chain from 0 over attention + recurrent groups) and a sparse leg
  (chunks matched anywhere over attention + aux groups; recurrent never read) (DOC modules/blend.md table "The two legs").
  Matching is by 64-bit polynomial content fingerprint at token stride 1, verified against stored tokens (DOC blend_index.md
  "Identity and scope"; blend_observability.md §2.1). Retrieve: H2D from L1, K-only re-RoPE of shifted tokens, per-token scatter into
  paged KV (`slot = block_id[pos//bs]*bs + pos%bs`) (DOC blend.md "Retrieve"; blend_observability.md §2.1). Selective recompute runs in a
  separate vLLM plugin: full recompute layers 0..cl-1, check at layer cl (importance count, recomp_ratio), partial recompute after
  (DOC blend_observability.md:55-57; operator.rst:1160, 1307-1309). Any plan failure => client degrades request to full recompute.

## D10 Determinism and reproducibility
Hash determinism depends on algorithm: blake3/sha256_cbor deterministic; builtin-hash fallback is not across processes without
PYTHONHASHSEED (READ token_hasher.py:145-160). Canonical tag encoding, decoders reject noncanonical names (DOC cache-identity.md).
Re-RoPE of shifted chunks means CacheBlend output is not bit-identical to full prefill (inherent in the technique).

## D11 Failure behaviour and observability
- Silent/soft fallbacks: builtin hash fallback (warning only); DEVICE_TYPE fallback; O_DIRECT -> buffered (logged once per pattern);
  CacheBlend `no_object_keys` -> "silent full recompute" (DOC blend.md:234).
- Loud: explicit backend missing -> RuntimeError; invalid tags reject the RPC "instead of being dropped or leaving the client waiting"
  (DOC cache-identity.md); prefetch spec validation raises ValueError (DOC storage_manager.md "Contract"); wire-shape changes require a new
  RPC name (DOC blend.md).
- OpenTelemetry span tree for blend with per-span attrs (DOC blend_observability.md); event bus; METRICS.md, EVENTS.md.
- Config surface: very large (≈25 L2 adapters, 4 L1 media, 5 eviction policies, serde chain).

## D12 What is distinctive and worth taking
1. **Grouped rows per (object group × rank) with per-row windows** for hybrid models (storage_manager.md). Our snapshot store for
   gated-delta state and our attention pages should be addressed the same way: one key namespace, one row per group, prefix = min over
   rows. DOC.
2. **Unfull-chunk storage for hybrid models** (unfull_chunk.md): a recurrent layer can resume only where state was saved, so the tail
   state at prompt end must be stored. Directly applicable to Qwen3.5 (18 GDN layers). DOC.
3. **Headerless raw-byte files + reversible filenames + tmp-then-rename** (fs_l2_adapter.py:1-8, 684; key_codec.py:104-120). Simple
   persistence that survives restart; but layout lives only in registration, so we should add a small versioned header or a manifest
   (our SHA-256 chain + model facts) to refuse mismatched restores loudly. READ.
4. **Engine-driven vs server-driven transfer** (engine_driven_transfer_design.md): a device-agnostic path through CPU/shm chunks for
   non-CUDA devices; on Apple unified memory the "engine-driven" path is the natural one. DOC.
5. **Storage-boundary KV compression (K16/V8)** (serde/asym_k16_v8.py): quantize only what goes to slower tiers; consumer view unchanged.
   Fewer bytes per persisted token. READ.
6. **Durable components with order-independent restore** (persistence/README.md). Good pattern for our Rust control plane state. DOC.
7. Counter-example: builtin-hash fallback (token_hasher.py:145-160) is the silent-fallback class our fail-loud rule forbids. READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-lmcache
- aspect: KV cache tiers, persistence, non-prefix reuse
- title: LMCache (multiprocess server) source audit
- authors: LMCache project (TensorMesh / UChicago origin per README)
- venue: GitHub
- date: 2026-12-15 (pin)
- links: https://github.com/LMCache/LMCache
- evidence: code (pinned ec126cea6a003d2f3de7ab4d4d1221f2ce309a5a)
- claims: 256-token default chunks with blake3 rolling hash; L1 (DRAM/CXL/GDS/shadow) + ~25 L2 adapters; headerless reversible-name
  files; grouped per-object-group keys for hybrid models; unfull-chunk support; CacheBlend token-granular non-prefix reuse with K re-RoPE.
- value_to_us: high for D4 design (tiering, persistence, hybrid grouping); low for kernels.
- disposition: take ideas 1-6; avoid 7.
- repro: not run (read-only audit).
- conflicts: Older public docs describe an in-process LMCacheEngine with LocalCPUBackend; absent at this pin.
- read_by: Claude (cloud session, subagent), 2026-12-15
