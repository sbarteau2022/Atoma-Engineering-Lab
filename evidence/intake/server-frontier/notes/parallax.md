# Parallax — pinned 162354a03234a28cf6e2946e2e0b2203da7c3721 (2026-07-01), repo https://github.com/GradientHQ/parallax
Scope read: src/scheduling/{node,layer_allocation,request_routing,scheduler}.py (node.py fully; water-filling and DP allocator; DP router; dispatch), scheduling/README.md, src/parallax/server/server_info.py (full), server/scheduler.py (full), server/cache_manager.py (init, sizing, prefix linear slots), server/block_radix_cache.py (match/insert/evict), server/executor/{base_executor (run_loop), mlx_executor (process_batch, batch prep), factory}.py, models/qwen3_5.py (GatedDeltaNet), parallax_extensions/ops.py (paged attention dispatch), kernels list, p2p/{server,message_util}.py (RTT, tensor wire), utils/{utils,shared_state}.py. About 3k lines read.

## D1 Process/thread topology and the step loop
- Per node: launcher starts the P2P server (lattica DHT/RPC) and the executor as `multiprocessing.Process`es; executor and HTTP/P2P sides talk over ZeroMQ ipc:// sockets in temp files (READ src/parallax/launch.py:103-114, 174, 269). A Rust frontend feeds requests to the executor ("Receive requests from the Rust frontend") (READ server/executor/base_executor.py:643-645).
- A central scheduler process (backend) holds the cluster `Scheduler` with event and dispatch loops polling every 50 ms (READ src/scheduling/scheduler.py:416, 486-509).
- Executor run_loop (single thread): receive HTTP and peer requests → maybe refit weights → abort fan-out → if the scheduler changed this node's layer allocation, stop and reload (READ base_executor.py:661-671) → admit → time out stale requests (default 600 s) → form batch → prepare inputs → `process_batch` → measure per-layer latency → hand hidden states to the next peer (protobuf over ZMQ) or loop locally if single node (READ base_executor.py:634-769).
- Errors in a batch: log, release and evict every request in it, send ERROR finish (READ base_executor.py:759-769).

## D2 Scheduler
Two schedulers.
- Cluster (phase 1 allocation, phase 2 routing): see D6/D9.
- Node-local continuous batching (READ server/scheduler.py:1-20): FIFO wait queue → running set up to max_batch_size (default 16); admission allocates KV blocks and does prefix match, and stops admitting on first allocation failure (READ scheduler.py:251-300). Batch = prefills first (admission order) then ready decodes, capped by micro_batch_size = max_batch_size // micro_batch_ratio (default 2) and max_num_tokens_per_batch (16384); prefill cost = min(prompt_len, chunked_prefill_size) (READ scheduler.py:332-392). Decodes are only "ready" when the hidden state returns around the pipeline (ready_for_next_step) so micro-batches alternate through stages (READ scheduler.py:137-152).
- Prefill and decode are processed as separate forwards ("We will process prefill and decode batches separately for now") (READ base_executor.py:706).
- No preemption ("TODO: ... support preemption") (READ scheduler.py:275). No priority or session awareness beyond `prefill_priority` config (READ factory.py:28; semantics UNREAD).

## D3 KV memory
- Paged KV, block_size default 16 (READ server/cache_manager.py:37). BlockAllocator over num_gpu_blocks; KV written in-place by a `reshape_and_cache` Metal kernel; attention via custom paged_attention Metal kernels (READ cache_manager.py:105-108; mlx_executor.py:414-435; parallax_extensions/ops.py:370, 462-594).
- Hybrid models: per-layer types (attention / linear / MLA / index); linear-attention layers get a SlotAllocator of `max_num_seqs` active state slots plus a separate pool of prefix slots (READ cache_manager.py:89-114). Qwen3.5 GatedDeltaNet reads conv_state and recurrent state from `state_slot_mapping` and writes them back each forward; with no prefix it starts from zeros (READ models/qwen3_5.py:18-92).
- Sizing: free = Metal max_recommended_working_set_size − mx.get_active_memory(); budget = free × cache_memory_fraction; linear active slots reserved first; prefix linear slots get a share = available × slot_bytes / (chunk_bytes + slot_bytes) (one state per prefill chunk worth of KV), or 10% without chunked prefill; rest becomes KV blocks (READ cache_manager.py:332-420).
- Prefix cache `BlockRadixCache`: radix tree of full 16-token blocks, children keyed by the block's first token, node equality checked by full token list (no hash) (READ block_radix_cache.py:11-48, 74-129). For hybrid models a matched prefix is reusable only up to the deepest node that carries a linear-state slot (READ block_radix_cache.py:120-122). The linear state is copied into a prefix slot only when the context length is block-aligned at registration (READ cache_manager.py:760-790). LRU eviction of leaves with lock_ref; evicting a node frees its block and zeroes its linear slot (READ block_radix_cache.py:252-300; cache_manager.py:158-169).

## D4 KV tiers and persistence
- Absent: no CPU/SSD tier, no persistence (searched: offload, ssd, disk, swap in server/). KV never moves between nodes; only hidden states move (D9).

## D5 Execution model
- MLX lazy graph per forward, `mx.eval(hidden_states)` then `materialize_linear_caches()` (READ mlx_executor.py:425-438). Per-step host work is Python: building padded block tables, slot_mapping and state_slot_mapping arrays per request each step (READ mlx_executor.py:562-744, 751-819).
- Sampler is `mx.compile`d with mx.random.state as input/output (READ server/sampling/sampler.py:94). No compiled model step found (searched mx.compile in models/, executor/).
- On CUDA the executor delegates to sglang or vLLM model runners (READ executor/factory.py:91-101).

## D6 Hardware identification and kernel selection
- Device: `get_current_device()` returns "cuda" if available, then overridden to "mlx" if Metal available, else "cpu" (READ parallax/utils/utils.py:43-53); "cpu" is refused by the factory with "Unsupported device type" (READ factory.py:103-105).
- Hardware facts: Apple: RAM from psutil (or `sysctl hw.memsize`), chip from `sysctl machdep.cpu.brand_string`, FP16 TFLOPS from a hard-coded table M1 4.58 … M5 Ultra 74.98 ("From cpu-monkey.com"); unknown chip raises RuntimeError "Please add it to the _APPLE_PEAK_FP16 dictionary" (READ server/server_info.py:59-108). Apple memory bandwidth is a constant 100 GB/s for every chip (READ server_info.py:208-218). NVIDIA: torch device name substring match against a 6-entry table (A100 40/80, RTX 4090/5090); unknown GPU silently gets 50 TFLOPS / 600 GB/s (READ server_info.py:122-145); VRAM from torch props. Non-CUDA non-Apple: 50 TFLOPS / 16 GB / 100 GB/s defaults (READ server_info.py:184-196). All numbers EXTERNAL (repo table).
- Layer capacity per node = floor(num_gpus × memory_gb × param_mem_ratio(0.5) − embedding/lm-head bytes) / (decoder layer bytes × mlx_bit_factor on MLX) (READ scheduling/node.py:274-307). KV budget per layer = memory × kvcache_mem_ratio(0.3) / layers; max concurrent requests derived from it (READ node.py:180-246, 309-324).
- Partition: water-filling inside a pipeline — find λ with Σ min(cap_i, λ·F_i) = L by bisection, F = TFLOPS (or bandwidth), floor + largest remainder within caps, embedding on first node, LM head on last; raises if Σcap < L (READ layer_allocation.py:278-400). Across pipelines: Greedy or DP allocator; DP minimises total stages s*(k) for k pipelines and picks k maximising k²/s*(k) (READ layer_allocation.py:758-960). The docstring promises Z(k) = k^α / (T_comp + stages/k·RTT) with alpha, but `self.alpha` is stored and unused; code scores k·k/s* (READ layer_allocation.py:789, 801, 934).
- Per-node latency model: roofline = max(compute, io) per layer, quantization speedup 2/bytes_per_elem × 0.8 for <2 bytes (READ node.py:58-161, 354-375); replaced by a measured EWMA of per-layer decode latency (elapsed / shard layers, throttled) broadcast by the node (READ base_executor.py:715-730; utils/shared_state.py:102-109; backend/server/rpc_connection_handler.py:206-207); +0.05 × load fraction; overloaded → ∞ (READ node.py:377-386).
- Routing: shard-level DP over nodes whose ranges chain exactly (end==start), vertex cost = layer_latency_ms, edge cost = RTT; no full cover → ([], inf) (READ request_routing.py:286-383). RTT from lattica peer RTT every 60 s; failure → 100 ms default with warning (READ p2p/server.py:887-919).
- Kernel selection: model files call `paged_attention_v1`; the wrapper dispatches to partitioned v2 when effective length > 8192 and no sinks; v2 with sinks and max_seq_len > 512 raises NotImplementedError (READ parallax_extensions/ops.py:70, 462-520). MLA, DSA, MSA variants are separate kernels (READ kernels/*). GatedDelta uses mlx-lm's `gated_delta_update(use_kernel=True)` (READ models/qwen3_5.py:78-89). No autotune (searched: autotune, tune).

## D7 Quantization
- Weights: MLX checkpoints as given; `mlx_bit_factor` scales layer bytes for MLX quantized weights in capacity and roofline (READ node.py:295-303; scheduling/model_info.py:78-79). Dequant inside MLX quantized matmul (UNREAD beyond that).
- KV: dtype-sized blocks; a float8.metal helper exists in kernels/common (READ file list); KV quant path not traced (UNREAD).

## D8 Speculative decoding / MTP
- Absent (searched: spec, draft, eagle in server_args.py and server/).

## D9 Multi-device and distributed
- Heterogeneous pipeline parallel across machines; each hop sends hidden states inside a protobuf IntermediateRequest, tensor serialized as safetensors bytes (torch or mx), so CUDA and MLX nodes can be in one pipeline (READ p2p/message_util.py:18-48, 202-234). Transport: lattica (DHT + RPC, libp2p-style) (READ p2p/server.py:23, 360-398).
- Dynamic membership: join/leave queues, heartbeats, global rebalance when layer-load coefficient of variation exceeds rebalance_threshold (default 0.25); leftover nodes replicate the lightest layers (READ scheduling/scheduler.py:235-345; layer_allocation.py:104, 193-276).
- Intra-node TP/DP on CUDA via sglang/vLLM args (tp_size, dp_size, nccl_port) (READ factory.py:38-42).

## D10 Determinism and reproducibility
- Sampling uses the global `mx.random.state` threaded through a compiled sampler; no per-request seed found (READ sampler.py:94-117; searched seed in server/sampling). No batch-invariance work.

## D11 Failure behaviour and observability
- Loud: unknown Apple chip; unsupported device; capacity below layers; non-positive node capacity; v2 kernel with sinks (all raise) (READ server_info.py:100-106; factory.py:103-105; layer_allocation.py:326-336; ops.py:493-496).
- Silent or warning-only: unknown NVIDIA GPU → 50 TFLOPS/600 GB/s; unknown platform → 16 GB/100 GB/s; Apple bandwidth fixed at 100 GB/s; RTT failure → 100 ms; KV sizing failure → "Defaulting to 16 blocks"; no prefix linear slot → skip with warning (READ server_info.py:144-145, 186-196, 210; p2p/server.py:918; cache_manager.py:400-403, 775-781).
- Metrics: current_requests and EWMA layer latency in shared state, broadcast to scheduler (READ shared_state.py:81-110). Config surface: CLI args (~40 in factory config) (READ factory.py:17-54).

## D12 What is distinctive and worth taking
1. Two-stage latency model: roofline prior from (TFLOPS, bandwidth, layer FLOPs/bytes) replaced by a measured EWMA per-layer latency once the node runs (node.py:354-386; base_executor.py:715-730). For our resolver: each engine value labelled "rule: roofline-prior" until measured, then "rule: measured-ewma". READ.
2. Water-filling layer split capped by per-node memory capacity with largest-remainder integerization (layer_allocation.py:338-383). Better than exo's memory-only split. READ.
3. Hybrid cache manager that budgets attention blocks and recurrent-state slots from one memory pool, and sizes prefix state slots proportional to one state per prefill chunk (cache_manager.py:332-420). Matches our 18 GDN + 6 attention layout. READ.
4. Prefix reuse for hybrid models only up to the deepest radix node holding a recurrent-state snapshot, captured at block-aligned boundaries (block_radix_cache.py:120-122; cache_manager.py:760-790). Same correctness rule our snapshot store needs; we hash pages (SHA-256 chain) where they compare token lists keyed by first token. READ.
5. Slot-mapped GDN state read/write (`cache.read_states(state_slot_mapping)` / `write_states`) so a batch's recurrent states live in one preallocated tensor indexed by slot (models/qwen3_5.py:41-90). Good shape for a persistent step program. READ.
6. Paged attention v1→v2 dispatch at length 8192 with explicit NotImplementedError for an unsupported combination (ops.py:70, 462-520): an example of fail-loud kernel selection. READ.
7. Negative lessons: hardware tables with silent defaults (unknown NVIDIA = 50 TFLOPS; every Apple chip = 100 GB/s) and an unused objective parameter (alpha). Our resolver must refuse with a named hole instead. READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-parallax
- aspect: heterogeneous pipeline serving, layer allocation scheduler, hybrid paged KV on Metal
- title: Parallax source audit (water-filling allocation, roofline+EWMA routing, hybrid block/slot cache)
- authors: GradientHQ
- venue: GitHub source
- date: 2026-07-01 (pinned commit)
- links: https://github.com/GradientHQ/parallax
- evidence: code (pinned 162354a03234a28cf6e2946e2e0b2203da7c3721)
- claims: DP + water-filling layer allocation across heterogeneous nodes; minimum-latency route DP with RTT; MLX paged attention kernels; hybrid linear-state prefix cache
- value_to_us: high for hybrid cache layout (D3) and labelled latency-model idea; medium for allocation math; low for hardware probe (tables with silent defaults)
- disposition: take items 1-6; reject silent hardware defaults
- repro: not run (read-only audit)
- conflicts: DP allocator docstring objective (alpha, RTT term) differs from code (k²/s*) (layer_allocation.py:789 vs 934)
- read_by: Claude (cloud session, subagent), 2026-12-15
