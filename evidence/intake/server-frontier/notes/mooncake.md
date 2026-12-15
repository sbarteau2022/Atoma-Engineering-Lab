# Mooncake — pinned 5bd74bcbf1d1f709100702f56001a4da7194cd0e (2026-12-15), repo https://github.com/kvcache-ai/Mooncake
Scope read: mooncake-transfer-engine/{include/{transfer_engine.h, topology.h, config.h}, src/{topology.cpp (discover, PCI distance,
selectDevice, resolve), multi_transport.cpp (selectTransport), transfer_engine_impl.cpp (transport install), transfer_engine.cpp
(P2PHANDSHAKE), transfer_metadata_plugin.cpp (etcd/redis/http), transport/rdma_transport/rdma_transport.cpp (slicing)}};
mooncake-store/{include/{replica.h, types.h, storage_backend.h, placement/replica_allocator.h, eviction/{policy.h,evictor.h,coordinator.h}},
src/{master_service.cpp (EvictionThreadFunc, PutStart/PutEnd/GetReplicaList entry points), client_service.cpp (Put flow)}};
mooncake-conductor/include/conductor/prefixindex/{hybrid_index.h, hash_strategy.h}; mooncake-wheel/mooncake/{README.md,
mooncake_connector_v1.py}; mooncake-integration/store/store_py.cpp (API names); docs/source/design/hicache-design.md;
mooncake-store-rs/README.md. ~3k lines read out of a large C++ tree (master_service.cpp alone is 12.5k lines).

Key context: Mooncake is two things. (1) **Transfer Engine (TE)**: a C++ library that moves bytes between registered memory
segments over many transports. (2) **Mooncake Store**: a distributed KV object store (master + clients) whose data path is TE.
Neither runs a model. They plug into vLLM as a KV connector and into SGLang as the HiCache L3 backend; LMCache and Dynamo/llm-d use
them as transfer channel / storage tier. Also present: mooncake-conductor (fleet prefix index), mooncake-ep / -pg (expert-parallel and
process-group comms), mooncake-store-rs (optional Rust reimplementation of Store, DOC mooncake-store-rs/README.md:3-10).

## D1 Process/thread topology and the step loop
- Not an engine. TE runs worker threads per RDMA context (`workers_per_ctx = 2`, READ include/config.h:91) polling CQs; RPC/handshake
  listener on port 12001 (config.h:90). Store: a master process (metadata, allocation, eviction thread) and per-node clients that
  mount memory segments and do data I/O directly via TE (READ src/master_service.cpp:1326 MountSegment, :9937 EvictionThreadFunc;
  src/client_service.cpp:2283-2430 Put flow).

## D2 Scheduler
Not applicable (layer below the engine scheduler). HiCache prefetch policy (in SGLang, DOC hicache-design.md "Prefetch from L3"):
prefetch triggers when L3 hit > 256 tokens; termination strategies best_effort / wait_complete / timeout with
`prefetch_timeout_base + prefetch_timeout_per_ki_token`.

## D3 KV memory
- Store objects are opaque keyed values; Mooncake does not define KV page layout. Keys come from the engine (SGLang HiCache page hashes,
  LMCache object keys). Allocation in mounted segments via offset allocator / cachelib allocator (dirs src/offset_allocator,
  src/cachelib_memory_allocator).
- Replica lifecycle: UNDEFINED -> INITIALIZED (space allocated) -> PROCESSING (write) -> COMPLETE -> REMOVED / FAILED (READ
  include/replica.h:58-65). Replica types MEMORY, DISK, LOCAL_DISK (replica.h:41-43).
- Conductor prefix index understands **hybrid engine groups**: `GroupMutation{context, prefixes, group, part, tier, owner, ...}` where
  `part=nullopt` means "one atomic engine group" (READ mooncake-conductor/include/conductor/prefixindex/hybrid_index.h:10-21).
  Block hashing is per-engine strategy: "SGLang strategies include their final partial block; vLLM keeps its complete-block rule";
  lazy hash chain computed on demand (READ hash_strategy.h:25-41).

## D4 KV tiers and persistence
- Store tiers: distributed DRAM pool (segments contributed by clients), local SSD, DFS, NVMe-oF (`nof`), shared NVMe KV, plus
  offload-on-evict (READ replica.h:112-117 `replica_num, nof_replica_num, dfs_replica_num, shared_nvme_kv_replica_num`; dirs src/local_ssd,
  src/nof, src/nvme_kv; master_service.cpp:9965-9971 async offload-on-evict branch).
- **Eviction** (READ master_service.cpp:9937-10000): background thread; triggers when used ratio > high watermark (default 0.90) or an
  allocation failed; evicts target `max(eviction_ratio, used - hwm + eviction_ratio)` with default eviction_ratio 0.05 (types.h:104-105).
  The evictor never touches hard-pinned objects or objects whose **lease** has not run out (default KV lease TTL 10 s, types.h:97-98);
  soft-pinned objects (default 30 min TTL) are deferred and taken only if the run falls short (READ include/eviction/policy.h:3-10,
  types.h:99-103); walks objects "preferring older lease age bands", per namespace/tenant share (READ eviction/evictor.h:3-22). Group
  IDs make keys evict all-or-none (replica.h:131-135).
- **Replication/placement**: `ReplicateConfig{replica_num=1, preferred_segments, prefer_alloc_in_same_node, with_hard_pin, ...}`
  (READ replica.h:112-135); placement policies Random, FreeRatioFirst, PreferredOnly (no fallback), SsdFreeRatioFirst (READ
  placement/replica_allocator.h policies; :108-109 "No segment or kind fallback"). Dynamic replication controller exists
  (src/dynamic_replication_controller.cpp; UNREAD).
- **On-disk formats** (READ include/storage_backend.h): backends FilePerKey, Bucket, OffsetAllocator, Distributed, NvmeKv (:255-261).
  OffsetAllocator data file `kv_cache.data` with per-record header `[u32 key_len][u32 value_len][u64 seq][u32 flags][u32 crc32]` (24 B),
  optional CRC-32C over header+key+value, value region 4 KiB aligned for DMA/GDS writers; persisted metadata version 3, **older metadata
  rejected on load (fresh start)** (:285-292, 1734-1770). Bucket backend has read guards and scan pins to order eviction against
  re-registration after rescan (:129-202).
- **Survive restart**: SSD/bucket data rescanned and re-registered with master (`ScanMeta -> NotifyOffloadSuccess`, storage_backend.h:188-196).
  Master metadata HA: oplog (ordered writer, batch codec, standby reader/applier), fork-based snapshots, leader election via etcd or
  Kubernetes lease, hot standby (dirs src/ha/{oplog,snapshot,leadership}, include/ha/snapshot/snapshot_logger.h:10-22; UNREAD in depth).

## D5 Execution model
Not applicable (no model execution). Transfer is batch-oriented: `allocateBatchID` / `submitTransfer(batch, requests)` /
`getTransferStatus`, plus sync batch writes from Python (READ include/transfer_engine.h:215; mooncake_connector_v1.py:682).

## D6 Hardware identification and kernel selection (transport/NIC selection)
- **Topology discovery** (READ src/topology.cpp): enumerate IB/RoCE devices and their NUMA node from sysfs (:211-324); per CPU NUMA node,
  NICs on that node are preferred (:518-590); per GPU, NICs with **minimum PCIe distance** are preferred, distance = number of path
  components after the common prefix of the two devices' sysfs realpaths (:597-625, 715-735). Result is a matrix
  `storage_type -> {preferred_hca, avail_hca}` (include/topology.h:40-62).
- `selectDevice`: first try picks randomly (or round-robin) among preferred NICs, else available; retries walk preferred then available
  deterministically by retry index (READ topology.cpp:1019-1060).
- `resolve()` sorts storage types before numbering devices because peers index the published NIC/rkey arrays by their own numbering;
  unsorted iteration "silently hands transfers to a NIC other than the preferred one" (READ topology.cpp:1066-1078).
- **Transport selection**: compile flags (USE_EFA, USE_MNNVL, USE_INTRA_NVLINK, USE_HIP, USE_MUSA, USE_ASCEND, ...) plus discovery: if
  HCAs found (and not MC_FORCE_TCP) install the auto-discovered RDMA-class transport, **else install TCP** (READ
  transfer_engine_impl.cpp:583-614); MC_FORCE_TCP short-circuits (:319-335); custom topology JSON via MC_CUSTOM_TOPO_JSON with a WARNING
  fallback to auto-detect if unreadable (:403-421). Multi-protocol segments route each request by the buffer that covers the target
  address, with a fixed priority hylink 5 > hip/maca/musa/shm 4 > cxl 3 > rdma 2 > tcp 1, and skip GPU-IPC protocols for cross-host
  targets (READ multi_transport.cpp:1385-1416).
- Transports present: rdma (+two-sided), tcp, shm, cxl, nvlink (+intranode), nvmeof, efa, cxi, hip, musa, maca, ascend, kunpeng, nccl,
  flagcx, barex, hylink, sunrise (dir src/transport). No Apple/Metal transport (absent; searched dir list).

## D7 Quantization
Not applicable (bytes are opaque).

## D8 Speculative decoding
Not applicable.

## D9 Multi-device and distributed
- **RDMA data path**: requests split into slices of `slice_size = 65536` bytes, bucketed by selected device and posted per device
  (multi-NIC striping); per-slice retry up to `retry_cnt = 9`, re-selecting device by retry index (READ config.h:92-93;
  rdma_transport.cpp:1887-1900, 2038-2062).
- Metadata/discovery for segments: etcd, redis, or HTTP metadata server, or `P2PHANDSHAKE` (no central metadata; peers exchange descriptors
  directly) (READ transfer_metadata_plugin.cpp:824-861; transfer_engine.cpp:694-712).
- **vLLM P/D connector** (`MooncakeConnector(KVConnectorBase_V1, SupportsHMA)`, READ mooncake_connector_v1.py:121): prefill side pushes
  KV to decode with `batch_transfer_sync_write`; contiguous local/remote block runs are coalesced into one (src, dst, len) per layer;
  on partial prefix hit at decode only the uncomputed tail blocks are sent (READ :640-690). Supported vLLM 0.10.1-0.12.0; later vLLM has
  it in-tree (DOC mooncake-wheel/mooncake/README.md:1-8).
- **Store data path**: `PutStart` (master allocates replicas in mounted segments) -> client writes via TE -> `PutEnd` marks COMPLETE;
  `GetReplicaList` -> client reads via TE; zero-copy Python APIs `put_from/get_into/batch_put_from/batch_get_into` on registered buffers
  (READ client_service.cpp:2283-2300, 2427; master_service.cpp:5008, 5710, 6014; store_py.cpp:3609-3868).
- SGLang HiCache: GPU L1 / host L2 private per instance, Mooncake L3 shared; HiRadixTree does not mirror L3 metadata and queries it on
  demand; prefix-only reuse (fetched part is a contiguous prefix, recompute a contiguous suffix) (DOC hicache-design.md).
- Store publishes KV events (include/kv_event/kv_event_publisher.h:21) consumed by conductor/routers.

## D10 Determinism and reproducibility
NIC numbering made order-independent (topology.cpp:1066-1078). Random NIC choice on first attempt unless round-robin (topology.cpp:1036-1043).
CRC-32C optional per record on disk (storage_backend.h:1746-1747). No replay facility found (absent; searched replay/record in TE src).

## D11 Failure behaviour and observability
- Silent or soft fallbacks: no HCA -> TCP with no warning in the default branch (transfer_engine_impl.cpp:607-614); rpc_communicator
  "Falling back to TCP mode" WARNING (src/transport/rpc_communicator/rpc_communicator.cpp:105-115); custom topology unreadable -> WARNING
  and auto-detect (transfer_engine_impl.cpp:418-421).
- Loud: device filter matching no HCA -> ERR_DEVICE_NOT_FOUND (:409-416); missing compiled transport -> error and return -1 (:592-603);
  PreferredOnly placement has "no segment or kind fallback" (replica_allocator.h:108-109); old on-disk metadata rejected
  (storage_backend.h:290-291); handshake connect timeout to avoid minutes-long SYN stalls (config.h:96-100).
- Config surface: large, mostly `MC_*` environment variables (MC_FORCE_TCP, MC_FORCE_HCA, MC_CUSTOM_TOPO_JSON, MC_DISABLE_HIP,
  MC_RDMA_SIGNAL_INTERVAL, MC_HANDSHAKE_CONNECT_TIMEOUT, ...). Metrics: transfer_engine_metrics, rail_metrics, master/client metric managers.

## D12 What is distinctive and worth taking
1. **Topology matrix with preferred/available sets** from sysfs PCIe distance and NUMA (topology.cpp:518-735, 1019-1060). A small, explicit,
   serializable "probed hardware -> preferred resource" table, the same shape as our AtomaIntelligence resolver output; each choice could
   carry the rule that produced it. READ.
2. **Order-independent numbering of shared identifiers** (topology.cpp:1066-1078): peers must derive indexes from content, not iteration
   order. Applies to our C ABI kernel-set IDs and page/segment IDs exchanged between processes. READ.
3. **Lease + soft pin + hard pin + group eviction** (types.h:97-105; policy.h; replica.h:121-135): a reader holds a lease so eviction cannot
   pull bytes mid-read; groups evict all-or-none. Group eviction maps to our need to evict an attention-page run and its gated-delta snapshot
   together. READ.
4. **Self-describing on-disk record with seq + CRC + 4 KiB aligned value** and versioned metadata that refuses old formats
   (storage_backend.h:285-292, 1734-1770). Good template for our persistent KV/snapshot store on SSD. READ.
5. **Two-phase put (PutStart/PutEnd) with replica states** (replica.h:58-65): readers only see COMPLETE replicas. Matches our ticketed shell.
   READ.
6. **Per-engine hash strategy incl. partial final block** in conductor (hash_strategy.h:25-41): routers must know the engine's partial-block
   rule. READ.
7. Counter-example: silent TCP install when no NIC is found (transfer_engine_impl.cpp:607-614) — under our rules this would be a named
   refusal or an explicitly labelled rule ("no RDMA device: tcp"). READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-mooncake
- aspect: KV transfer engine and distributed KV store
- title: Mooncake Transfer Engine and Mooncake Store source audit
- authors: kvcache-ai (Moonshot AI, Tsinghua et al.)
- venue: GitHub (FAST'25 paper referenced in repo, FAST25-release dir)
- date: 2026-12-15 (pin)
- links: https://github.com/kvcache-ai/Mooncake
- evidence: code (pinned 5bd74bcbf1d1f709100702f56001a4da7194cd0e)
- claims: PCIe-distance/NUMA topology matrix for NIC choice; 64 KiB slices striped across NICs with per-slice retry; multi-protocol
  segments with fixed transport priority; store with lease/pin/group eviction at 0.90 watermark; CRC'd 4 KiB-aligned on-disk records;
  two-phase put; HiCache L3 backend; vLLM push-mode P/D connector.
- value_to_us: medium (single-box M1 has no NICs; ideas 1-6 apply to persistence and IPC identity); low for kernels.
- disposition: take ideas 1-6, avoid 7; no dependency.
- repro: not run (read-only audit).
- conflicts: none found with other audits; LMCache and Dynamo list Mooncake as a tier/channel, consistent with code here.
- read_by: Claude (cloud session, subagent), 2026-12-15
