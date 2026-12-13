# P2-21 — Intake stages I1 to I4: the MLX model executor

Record: **IR-A-MLX-01** (proposed; to be added to §4.6 on closure of I4).

Component: the real-weight MLX executor used for throughput:
`native/rt/rt_mlx_model_executor.cpp`, `native/rt/rt_mlx_model_executor.h`,
`native/rt/rt_mlx_executor.cpp`, `native/rt/rt_mlx_executor.h`, together with
`native/rt/rt_paged_sdpa.*` (S1) and the MLX custom kernels defined inline in
`rt_mlx_model_executor.cpp`. Source repo
`sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245bcd00abdec78bacff4f7a006b8f55`.
This is the component that would close `H-KERNEL-01` (§8.6) for dense and
MoE models and is the file that unlocks our own throughput number.

Audited 2026-12-13 in a cloud session (reading only; no compile, no run, no
measurement). The component needs MLX and Metal and cannot be
built on the cloud host (the sandboxed files state no minimum macOS version;
the MLX version question is in §8). The author of this audit is the same agent that writes
the eventual refactor, so R15 independent review is owed for every line
below (packet P2-17 style).

## 0. What this is and is not

It is a read of the source. Nothing was compiled or run. Three labels are used
throughout and on every finding:

- **READ**: in the code at the line given.
- **DERIVED**: arithmetic or logic on read facts.
- **HYPOTHESIS**: a cause this audit proposes and has not measured.

No throughput number is claimed here; the source's own admitted baseline
(R-009) is cited as context only. This is audit input, not a model result,
and it does not advance §9.

The §3.4.5 requirements that this audit is judged against are K-R3 (choice
is a pure function of (band, request), never a transient shape or wall
clock, and the kernel id is written into the step receipt), K-R4 (every
variant in use is built and warm before serving; zero compiles and zero
graph builds in a 1,000-step replay), K-R6 (a band with no registered
variant is a refusal that names the hole; no silent drop to a generic
kernel). R-rules referenced are those of `native/rt`.

## 1. I1 — Sandbox intake

Files copied unchanged to `sandbox/mlx-executor/` (paths shown relative to
that folder):

- `native/rt/rt_mlx_model_executor.cpp` — 1565 lines
- `native/rt/rt_mlx_model_executor.h` — 25 lines
- `native/rt/rt_mlx_executor.cpp` — 361 lines
- `native/rt/rt_mlx_executor.h` — 38 lines

Manifest: `sandbox/mlx-executor/MANIFEST.sha256`, verified with
`shasum -a 256 -c` (all four OK on 2026-12-13):

- `507476116471e296b5b873a498b0db3fbe0d445b69768b3af76f6ac32db3ec65  native/rt/rt_mlx_executor.cpp`
- `2ea4ba895ba2eb202743ebd60a4ba2997d46e3b1692d612e50d61dbbbbd6c437  native/rt/rt_mlx_executor.h`
- `dc8b44bb82a09b02d22135638ef5eb5848864df159f75c555f1a4103b87b4553  native/rt/rt_mlx_model_executor.cpp`
- `0b15bbbc75a8fc98b9e6422430656edaebecb63c95f1f297517b793d3c50ec1d  native/rt/rt_mlx_model_executor.h`

Ancillary source not sandboxed here (cited by line, lives in the same commit):
`native/rt/rt_paged_sdpa.cpp/.h` (S1 selection and the paged kernel,
≈ 720 lines). It is a dependency of the above and is the subject of the
metal-4 / S1 intake (P2-27). This audit names it where it affects a
finding but does not claim I1 for it.

Out of scope here: `docs/RT_MOE_E2E_DESIGN.md`, `docs/RT_S1_PAGED_DECODE_DESIGN.md`,
and the checkpoint / tokenizer. `rt_mlx_executor.cpp` (the toy hashed
executor, `make_mlx_executor`) is included because it shares the MLX path
shape, but `H-KERNEL-01` is closed by the real-weight
`rt_mlx_model_executor.cpp`.

## 2. I2 — Code audit

Source tests: there are none for `MlxModelExecutor`. `native/rt/tests/test_mlx_executor.cpp`
and `run_mlx_tests.sh` exercise only the hashed toy executor
(`make_mlx_executor`), which uses synthetic hash weights, not the real
checkpoint loader. The real-weight executor is compiled only inside the Rust
crate path (`rt-engine rt-mlx`) and has no sandbox test entry. That is itself
finding F1 below.

Severity: **S1** loses information or hides a wrong result; **S2** makes a
failure hard to act on; **S3** hygiene. Disposition: **OPEN** (carried to the
refactor), **FIXED** (in this audit, none — audit only), **ACCEPTED** (with
reason).

Each finding carries its label from §0 at the start of its text.

| # | Sev | Disp | Finding |
|---|---|---|---|
| F1 | S1 | OPEN | **[READ (sandbox) and INHERITED (source gates)]** `MlxModelExecutor` has no unit test and no test in this sandbox: nothing under `native/rt/tests` names it, and only `MlxExecutor` (hashed toy) is covered by `test_mlx_executor.cpp` (`run_mlx_tests.sh`). The source does drive it end to end through the Rust gate programs `rt_s1_gates.rs`, `rt_b1_gates.rs`, `rt_moe_gates.rs` and `rt_v3_gates.rs`, with admitted gates under `evidence/rt-s1-opt` and `evidence/rt-b2` (the comment at line 1516 cites U-BIT, E-ID and H-S1b as passed). Those gates are INHERITED: not sandboxed, not reproduced here. They are the parity reference for I8. Until they are reproduced, the loader, the shape-dependent branches, the writeback paths and the 3 custom kernels have no parity receipt in this repository. Blocks `H-KERNEL-01` closure. |
| F2 | S1 | OPEN | **[READ]** A full MLX lazy graph is rebuilt on **every** `run_seq` call and evaluated once (`mx::eval(outs)`, line 958), even though the weights and the compiled subgraphs are already resident. Violates K-R4 by construction ("zero graph builds in a 1,000-step replay"). `profile_` + `rt_count_graph_nodes` (lines 36-61, 942-957) exists only to count this, which is itself an admission of the cost. |
| F3 | S1 | OPEN | **[READ]** Kernel choice is a function of transient shape and environment, not of (band, request). See §5 table (`foscar_layer`, `s1_layer`, `s1v_layer`, `paged_dec`, `moe_decode`, host-writeback gate). Violates K-R3. None of these choices is written into a step receipt as a kernel id; the only record is a profile line on stderr (line 1211). |
| F4 | S1 | OPEN | **[READ]** No refusal for an unsupported band. When `paged_sdpa_select` returns `kUnsupported`, the code silently calls `paged_sdpa_grouped` (line 713); when foscar is unavailable it falls to S1/gather; when host writeback is ineligible it falls to the graph `slice_update` path. Violates K-R6. |
| F5 | S1 | OPEN | **[READ]** `execute()` catches `Failure` and `std::exception` (lines 1544-1554) and stores only `so.status`, discarding `e.status`'s message and the std::exception text. A step that dies inside the real-weight executor surfaces as a bare status, as in engine-core F1 before it was fixed. |
| F6 | S2 | OPEN | **[READ]** Silent tensor skipping in `load()` (lines 335-339): names not starting with `prefix_` (vision tower), names containing `"mtp."` and (by construction) any non-prefixed tower are dropped with no log. For a loader that claims "Fail closed: every tensor the forward reads exists" (line 414), the inverse — tensors present but ignored — is invisible. |
| F7 | S2 | OPEN | **[READ; the consequence in the last sentence is DERIVED]** HF layout is detected by scanning for a `conv1d.weight` whose last dim != 1 (lines 343-345) and that tensor is rewritten in place via `mx::swapaxes` (line 350), with `+1` added to five "shifted" norm families (lines 356-361). The detection is a heuristic on one tensor's shape; a checkpoint whose conv weight is already `[cd, K, 1]` is silently treated as the non-HF layout, flipping norm semantics. |
| F8 | S2 | OPEN | **[READ; the readiness consequence in the last sentence is DERIVED]** FOSCAR decode is an opt-in mode gated by an env string (`RT_MLX_KV_MODE=foscar_qdot`, line 1519) and requires `D <= 256 && (D % 8) == 0` (line 858). FOSCAR slots are resized lazily against `pages.page_count()` on the first run where `foscar_kv_.size() != layout_.slots.size()` (lines 796-811), and `foscar_ready_` is set `(ctx == 0)` (line 810). On a continuing (ctx > 0) first request foscar is disabled until a zero-ctx prefill primes it — ordering-dependent, undocumented readiness, no error. |
| F9 | S2 | OPEN | **[READ]** `use_paged_verify_` defaults to false (line 1515); S1V is reachable only with `RT_MLX_PAGED_VERIFY=1` **and** `RT_MLX_PAGED_METAL=1` (amendment A2). A request with L in [5, 16] that would benefit is, by default, routed to the gather path. The default is a tuning knob reachable only by env, not a registered band. |
| F10 | S2 | OPEN | **[READ]** Host writeback is disabled by an env flag with no observable consequence stamp except `host_wb_flags` printed only when `profile_` (line 1211) and `RT_MLX_PROFILE=1`. A call with `RT_HOST_WRITEBACK_OFF` set produces a different GPU graph with no entry in the step receipt; replay of the same request with/without the flag is not bit-identical at the graph level. |
| F11 | S2 | OPEN | **[READ]** `profile_` is read once in a member initialiser (line 1505) from `getenv`; `RT_MLX_PROFILE` set after construction is ignored. Inconsistent with FFD/other knobs that are also init-time; harmless but undocumented. |
| F12 | S3 | OPEN | **[READ]** `moe()` mixes a fast path (`moe_decode`, line 608, 924) with a general path that sorts when `L * k >= 64` (line 617). The sort threshold is a transient-shape choice that changes the reduction order and the number of MLX primitives; both paths are asserted value-identical but only by comment (line 578). No test named in the source. |
| F13 | S3 | OPEN | **[READ]** `c_moe_comb_` is compiled with `mx::compile(..., false)` (line 1271) while every other subgraph passes `true`; the reason is not stated and the compile-caching behaviour differs. |
| F14 | S3 | OPEN | **[READ]** Topology facts are re-derived per request: `arch_` (line 1507), `gd_rms_eps_`, and the `index_consts_` cache key includes every dimension (lines 556-575), so a new shape allocates and `mx::eval`s a new constant array at line 571. |
| F15 | S3 | OPEN | **[READ]** Custom Metal kernels (`c_kv_pack_int4_`, `c_foscar_qdot_splitk_`, `c_foscar_reduce_`) are built in `init_compiled()` with inlined MSL source strings (lines 1288-1496) and are compiled by MLX on first use, not at construction; plus they depend on a fixed `D / 8` word width (line 1319, 1326) which assumes 4-bit packing and `D` divisible by 8. |

Code audit totals: 15 findings, 15 OPEN, 0 FIXED, 0 ACCEPTED
(F6/F7 may be accepted as intentional vision-tower/MTP scoping at I6, but that
decision is not in this audit). No source code was changed.

## 3. I3 — Structure and systems audit

### 3.1 Contract (inputs / outputs / invariants)

- **Entry point**: `MlxModelExecutor::execute(plan, pages, snapshots, embeds, out)`
  (`rt_mlx_model_executor.cpp` 1524-1557), constructing via
  `make_mlx_model_executor(model, weights, page_tokens)`.
- **Inputs**: `rt_model_desc` + `rt_weights_desc` (validated in
  `validate_model`/`validate_weights`, lines 187-238), an `OwnedPlan`, a
  `PagePool`, a `SnapshotStore`, an `EmbedPool`.
- **Output**: `ExecOutput` with per-sequence `SeqOutput` (tokens, accepted
  drafts, logits, status). `out.gpu_ns = 0` (line 1535): no GPU timestamps in
  this slice.
- **Concurrency**: sequences run one at a time in plan order (comment at
  header line 15; loop at 1537-1545). GCD fork-join is used only inside host
  writeback (`rt_parallel_for`, lines 1025, 1171).
- **Determinism modes**: `RT_MODE_DETERMINISTIC | RT_MODE_FAST` (line 291).
- **Numerics**: activations are bfloat16 internally, embeddings cast from the
  embed pool (line 841), recurrent state f32 widened where needed (lines
  353, 909, 915). Thresholds: norm eps from weights (line 529).
- **Paging**: 2 planes (K, V) per page, `page_floats = 2 * P * Hkv * D`
  (`layout_`, line 255), host-addressed rows validated before use.
- **Recurrent state**: `snapshot_floats_ = recurrent_state_bytes / 4` (line
  256), layout `state_off_[layer]` (lines 257-261): per gated-delta layer in
  layer order, `[state Hv*Dv*Dk | conv (K-1)*(2*Hk*Dk + Hv*Dv)]` (header).
- **Weights**: quantized affine (`quantized_matmul`, group 32/64/128, bits
  2/3/4/5/6/8) for all linears; `mx::gather_qmm` for MoE experts.

### 3.2 Data flow (one step, one sequence)

1. `embed(tokens)` (537-545) dequantizes token rows and reshapes.
2. Embed-pool spans overwrite selected ranges (835-848).
3. Per layer (849-926): RMS norm, attention or gated-delta, residual, then MoE
   with shared expert (gate sig_mul folded by `c_moe_tail_`/`c_sig_mul_`).
4. Final norm slice on the last query position (928), logits via
   `linear(last, lm_head or embed_tokens)` (929).
5. `mx::argmax` / f32 cast on the GPU, then `mx::eval(outs)` at 958.
6. Write-back K/V and recurrent state via host path (preferred, lines
   1018-1049, 1159-1183) or graph path (1050-1129, 1184-1205).
7. Profiling footer on stderr when `RT_MLX_PROFILE=1` (1209-1219).

### 3.3 Ownership and concurrency model

- Weight arrays live in `ResolvedWeights` held by `unique_ptr<ResolvedWeights>
  w_` (line 1234) and stay resident for the executor's lifetime; `t_` keeps
  the raw loaded tensors (line 1233) referenced by `QLinear` (they are
  non-owning aliases after `resolve_weights`).
- `mx::Stream s_` is created lazily on the worker thread on first
  `execute()` (lines 1526-1529); compiled functions are bound to it in
  `init_compiled()`.
- Pages and snapshots are **not** owned by the executor: `execute()` takes them
  by reference and mutates them in place. Host writeback calls
  `pages.host_row`/`snapshots.host_row` (UMA pointer); graph writeback calls
  `pages.take_device_array()` / `snapshots.take_device_array()` (lines
  1051, 1185) and restores via `set_device_array`.
- Multi-sequence plans loop serially (1537); no batching across sequences inside
  the executor — the packed ragged loop is outside it.

### 3.4 Determinism and coupling

- Deterministic in the sense that the MLX stream, the compiled kernels and the
  weight buffers are reused, but **not** bitwise against the reference
  executor: softmax/matmul accumulation order differs (noted in
  `rt_mlx_executor.h`). The toy executor claims parity only "within a stated
  tolerance".
- Coupled to `rt_paged_sdpa` for selection (line 705) and to `rt_sampling.h`
  for decode sampling (`sample_token`, line 974).
- Coupled to the source's `OwnedPlan`/`PagePool`/`SnapshotStore` ABI shapes;
  the Rust shell (`rt_engine.cpp`) drives it.
- `HostInterfaces`: MLX buffer cache cleared in the destructor (lines
  282-289) so a following engine starts clean — a deliberate cross-test
  hygiene that tells us about session reuse expectations.

### 3.5 Failure modes (relevant to §3.4.3)

- Construction can throw `Failure(RT_UNSUPPORTED/RT_INVALID_ARGUMENT)` from
  `validate_model`, `validate_weights`, `load`, `check_tensors`,
  `resolve_weights`; none of these is retried.
- `execute()` catches and converts (F5).
- Page/snapshot size mismatch throws `RT_INVALID_ARGUMENT` per sequence.
- OOM / MLX errors surface as `std::exception` → `RT_INTERNAL` with no text.
- `host_wb_kv` throws on page index out of range (`host_row` validation at
  line 1024, parallel bodies must not throw — documented).

## 4. I4 — Language certification

| Part | Language now | Decision and reason |
|---|---|---|
| ABI shell, plan validation, executor subclass | C++20 | Stay C++. The MLX public API is C++; a Rust FFI layer here would only re-wrap `mx::array`. Engine-core decision IR-A-ENG-01: portable core stays C++. |
| Weight loading, tensor validation, quantization handling | C++20 + MLX | Stay C++. `mx::load_safetensors`, `mx::quantized_matmul`, `mx::gather_qmm` are C++ APIs; re-implementing them is not on the table. |
| Compiled subgraphs (`c_*`) | C++ (`mx::compile`) | Stay. They are lambdas over MLX primitives; rewriting as Rust would only move the same ops. |
| Custom kernels (`c_kv_pack_int4_`, `c_foscar_*`) | Metal Shading Language, embedded as C++ raw strings (lines 1288-1496) | Stay MSL. They compile through MLX's `fast::metal_kernel`; the kernel body is the only hot code that could be a hand-written `.metal` file, and the question "is a hand-written unpack faster" is K-E6 / P2-27, not this packet. |
| Paged SDPA selection + kernel | MSL/C++ | Stay with S1 intake (P2-27). |
| Typed IR, kernel registry, band selection, step receipt | Rust (future) | **Move this part to Rust.** K-R3 requires the kernel id in the step receipt and K-R1 requires a registry; both belong in `om-ir`/`om-intel`, not in C++. The C++ side becomes a thin execution backend invoked with a chosen variant id. |
| Host writeback | C++ | Stay (UMA pointer arithmetic, bfloat↔f32 conversion is in the hot path). |

Alternative considered and rejected: replacing MLX with a Rust crate (`mlx-rs` etc.). That would keep the same lazy model and add an FFI cost for no gain; it would not address lazy builds or shape-dependent choice. Python/MLX-Python is out of bounds by §3.2 (no Python or JSON inside the model boundary). A Rust-first kernel network is the §3.4.5 route (B, own the Metal side for decode/verify, keep MLX as a named kernel set for prefill) and is post-intake work.

## 5. Lazy graph builds and `mx::eval` inventory

Every site that materialises or builds a graph. Lines are in `rt_mlx_model_executor.cpp`
unless marked (small) = `rt_mlx_executor.cpp`.

### 5.1 Construction time (once per executor / per cached shape)

| Site | Line | What it does |
|---|---|---|
| `mx::load_safetensors` per shard | 330 | Eager file load into `t_`; CPU stream. |
| `mx::eval(pending)` weight batches | 368, 372 | Evaluates converted weights in batches of 256 during `load()`. Size of weight set is input-dependent; not a per-step cost, but it is a build before serving. |
| `mx::swapaxes`, `mx::astype`, `mx::add(..., 1.0f)` | 350-361 | Layout/quant fixes materialised only via the evals above. |
| `index_const` cache miss | 571 (`mx::eval(a)`) | New constant array allocated and evaluated when a shape is first seen; shape string is the cache key (lines 558-560). |
| `init_compiled()` | 1238-1502, called at 1528 | Builds 8 `mx::compile` subgraphs (`c_silu_`, `c_swiglu_`, `c_sig_mul_`, `c_moe_tail_`, `c_div_`, `c_moe_comb_`, `c_scale_`, `c_gd_gates_`) and 3 `mx::fast::metal_kernel` objects (`c_kv_pack_int4_`, `c_foscar_qdot_splitk_`, `c_foscar_reduce_`). Runs on the first `execute()`, not at construction (line 1526 gates on `if (!s_)`). Violates K-R4 warm-before-serving. |
| `mx::array(ids...)`, `mx::take`, `mx::dequantize` (embedding) | 539-544 | Per token-class but array construction; evaluated only via 958. |
| build_logit_weights (small) | 105, 115 | `mx::eval(*attn_weight_)`, `mx::eval(*state_weight_)` at construction (toy executor only). |
| attention forward (small) | 286 | `mx::eval(o)` per layer, per sequence (toy executor). |
| logits (small) | 333, 337 | `mx::eval(lg)` per sequence (toy executor). |

### 5.2 Per-step (every `run_seq`, hot path)

| Site | Line | What is rebuilt / re-evaluated |
|---|---|---|
| Whole forward graph (matmuls, norms, attention or gated-delta, MoE, logits) | 849-935 | Every layer builds new lazy arrays from the resident weights; nothing is reused across steps except `w_`/`t_` and the `c_*` compiled functions. |
| `mx::eval(outs)` + `mx::synchronize` | 958-959 | The single materialisation point for the step. `outs` = head_out + every K/V pair + every conv/state pair. |
| `rt_count_graph_nodes` | 947 | Only when `profile_`; walks the whole graph on the CPU (clocked 956-957) before eval. |
| Host-writeback graph path | 1050-1129 | `mx::eval(wb)` at 1122 (wb includes pool + foscar slots). |
| Host writeback staging eval | 1167 (`mx::eval(pend)`) | Evaluates pending K/V/state arrays before host copy. |
| State writeback graph path | 1198 (`mx::eval(snap_pool)`) | Materialises recurrent state slice-update. |
| FOSCAR slot allocation | 796-811 | Lazy allocation/resize of `foscar_kv_` on first run with a page-count mismatch; `mx::zeros` (806-807) + graph only evaluated via 1122. |

### 5.3 Per-step dispatch amplifiers (not graph builds, but `mx::eval` triggers)

- Every op in `run_seq` is an MLX lazy op on stream `*s_`; the count reported by `rt_count_graph_nodes` (printed only under `profile_`, line 947; no value was recorded for this audit, which ran nothing) is an upper bound on GPU dispatches for the step. The audit counts 8 `mx::compile` subgraphs that fuse some elementwise ops, but linear attention, MoE gather-qmm and SDPA are **not** fused into the compiled subgraphs (lines 524-526 call `mx::quantized_matmul`/`mx::fast::rms_norm` directly).
- `c_moe_comb_` and `c_moe_tail_` are the only reductions folded into compiled closures; `gated_delta_update` (758) and `paged_sdpa` (712, 713) are black-box kernels.

### 5.4 Conclusion on lazy builds

K-R4 ("zero compiles and zero graph builds in a 1,000-step replay") is **unmet** by construction: at minimum one `mx::eval` per sequence (line 958) and up to four more in writeback (1122, 1167, 1198, plus foscar) occur on every step. This audit does not measure how much of step time is graph build versus kernel; that is experiment K-E3 (§3.4.5) and PR-SCHED-1 gate, and must be measured before any rebuild (PR-SCHED-1 forbids building before the reading).

## 6. Silent fallbacks

| # | Env / condition | Primary | Fallback | Site | Fail-loud? |
|---|---|---|---|---|---|
| S1 | `RT_HOST_WRITEBACK_OFF` set | host writeback into PagePool/SnapshotStore rows (UMA bit copy) | graph `slice_update` writeback | 1016, 1156 | **No** — only `host_wb_flags` bit, profile-only |
| S2 | `RT_MLX_PAGED_METAL=0` | S1 paged decode kernel | gather from page pool + `scaled_dot_product_attention` | 1518, 700-727 | **No** — comparison arm by env |
| S3 | `RT_MLX_KV_MODE=foscar_qdot` set, and a layer fails `D <= 256 && D % 8 == 0` or FOSCAR is not ready | FOSCAR int4 split-K (the opt-in) | S1 paged / gather path | 1519, 812, 858, 681 | **No** |
| S4 | `pages.is_bf16() == false` | paged decode (`can_paged_decode`, 813) | gather path casts bf16, or host writeback `float` path | 1017, 1043-1047, 1158 | **No** |
| S5 | `paged_sdpa_select(...) == kUnsupported` (D not in {64,96,128,256}, L>8, N rules, arch empty, `L*gqa>32`) | S1 vector kernel | `paged_sdpa_grouped` general grouped kernel | 711-713, rt_paged_sdpa.cpp 27-76 | **No** |
| S6 | `use_paged_verify_ == false` (default) | S1V verify path (L 5-16) | gather or S1 vector path | 863-865 | **No** — env opt-in |
| S7 | `RT_MOE_GENERAL` set | `moe_decode` fast path (L==1) | general `moe` with optional sort | 608, 924 | **No** |
| S8 | tensor name not prefixed by `prefix_` or contains `mtp.` in `load()` | checked at `check_tensors` | silent skip | 336-337 | **No** |
| S11 | `kv_mode_foscar_qdot_ && foscar_kv_.size() != layout_.slots.size()` | reuse slots | reallocate + `mx::zeros` | 796-811 | **No** |
| S12 | `ffd_delta_ > 0` (`RT_MLX_FFD_DELTA`) | full score loop | skips sub-threshold splits (line 1421 `continue`) | 1421 | **No** — heuristic with no refusal; a regulated trim, per §3.4.5 item 4 |
| S13 | `host_wb_kv` type gate: requires `o.k.dtype()==bfloat16 && o.v.dtype()==bfloat16` (line 1017) | host writeback | graph writeback | 1016-1017 | **No** |
| S14 | bf16 pool assumption in host writeback: `rt_scatter_kv_rows` copy path for `uint16_t` vs `float` (lines 88-97) | bit copy if `sd==1` | elementwise convert | 88-97 | **No** |

Twelve silent fallbacks: S1 to S8 and S11 to S14. The numbers S9 and S10 are
not used in the table. They named two design switches, which are not
fallbacks: `cfg_.moe_shared_intermediate == 0` skips the shared-expert branch
(lines 593-601, 633-637), and `cfg_.attn_output_gate` / `attn_qk_norm` select
optional branches (lines 656-669).

Also worth noting: `moe_decode` is chosen automatically whenever `x.shape(1) == 1` (line 608), and the MoE sort is chosen when `L * k >= 64` (line 617) — both are silent, shape-driven dataflow changes with no profile bit (only `attn_*` counters are printed, line 1212-1214).

## 7. Shape-dependent kernel choices (K-R3 violations)

| Choice | Depends on | Site | Comment |
|---|---|---|---|
| `foscar_layer` | `can_foscar_decode` (L==1, ctx>0, env, ready) **and** `D <= 256 && D % 8 == 0` | 858 | D and D%8 are model constants per layer, but ctx>0 and L==1 are per request. |
| `s1_layer` | `!foscar_layer && can_paged_decode` (pages bf16, env) **and** `paged_sdpa_select(arch, ctx+L, Hq, Hkv, L, D).kind != kUnsupported` | 859-862 | Depends on ctx+L and L (1-8) and D band. |
| `s1v_layer` | `!foscar && !s1 && can_paged && use_paged_verify_ && L ∈ [5,16] && group_rows(Hq,Hkv) > 0` | 863-865 | The `[5,16]` window is a transient-shape rule. |
| `paged_layer` | `s1_layer || s1v_layer` | 866 | |
| `paged_dec` | `L == 1` (and !foscar && kv_pool && block_table) | 672 | Reshapes q to `[Hq,1,D]` only on the decode path; changes view layout and the paged-kernel contract. |
| `moe_decode` vs `moe` | `x.shape(1) == 1` (and no `RT_MOE_GENERAL`) | 608, 924 | Decode vs prefill graph. |
| MoE sort | `L * k >= 64` | 617 | Changes operand order and reductions. |
| Host writeback eligibility | `o.k.dtype()==bfloat16 && o.v.dtype()==bfloat16` (and non-foscar, env) | 1016-1017 | dtype is fixed per model, but it is checked per step and silently reroutes. |
| `index_const` cache | exact shape tuple (any change allocates) | 556-575 | Not a kernel choice but it makes graph-node counts shape-dependent. |
| `rt_kv_pack_int4` threadgroup width | `D` compiled in as `threads_per_threadgroup.x`, with `D >> 3` word packing | 1296-1332 | Assumes D divisible by 8 and 4-bit; no guard at call site beyond `D%8==0` in the foscar branch. |

K-R3 wants the choice written into the step receipt. Here, the only
per-step kernel-mode record is the `RT_PROFILE` stderr line with
`attn_paged`, `attn_gather`, `attn_foscar`, `attn_paged_verify`
counters (line 1212-1214, 888-891). Those are counts, not ids, and only
appear under `RT_MLX_PROFILE=1`. **K-R3 is unmet.**

## 8. Additional code-audit observations

- **Quantization**: MLX `quantized_matmul` is called with mode `"affine"` and
  `transpose=true` (line 525). Whether MLX already factors the scale out of
  the inner product (K-E2, form (a) in §3.4.5) is **not** stated by this
  source and is **not** resolved here; P2-20 owns that read against MLX
  v0.32.5. This audit flags it as unresolved rather than guessing MLX
  internals (per handoff pitfall).
- **Fast paths**: `linear()` always goes through `quantized_matmul`; there is
  no dequant-once scratch for prefill despite §3.4.5 suggesting it for large M.
  `embed()` calls `mx::dequantize` per sequence (line 543).
- **Sampling**: GPU `argmax` when greedy (`gpu_greedy`, 930); otherwise the
  whole logits tensor is copied to host as f32 (lines 931-934). No top-k/p
  on the GPU.
- **Logit head**: `linear(last, lm_head ? *lm_head : embed_tokens)` (929)
  reuses embedding weights when tied — a real, load-bearing alias that a
  refactor must preserve.
- **FFD (`ffd_delta_`)**: trades accuracy for speed inside the foscar kernel
  (lines 1421-1423) with no refusal or receipt beyond the env flag; §3.4.5
  item 4 says this is not a throughput feature but a regulated trade. Here
  it is an unregulated env knob.
- **Allocation hygiene**: `pages.take_device_array()` (1051) /
  `snapshots.take_device_array()` (1185) move ownership into locals and
  restore at the end (1128, 1204); exception paths restore (1125, 1201).
  Review these in I7.

## 9. §4.6 record row (proposed text)

The row is filed in ONE_MIND.md §4.6; the plan's copy is the one that counts. As filed:

```
| IR-A-MLX-01 | MLX model executor (real-weight): rt_mlx_model_executor.cpp/.h, rt_mlx_executor.cpp/.h (4 files; rt_paged_sdpa.* is not in this sandbox); Rust-TS-Tokio-Inference-Engine @ e2ef7dc524. A-MLX, A-ATTN, A-KERN | 2026-12-13, sandbox/mlx-executor/MANIFEST.sha256 | 2026-12-13, evidence/intake/mlx-executor/AUDIT.md (F1-F15) | 2026-12-13, same file §3 (contract, residency, determinism, coupling) | 2026-12-13, same file §4 (C++20 + MLX + MSL; registry/bands in Rust) | (I5 cloud) | (I6 pending) | - | - | open: K-E2 unresolved (P2-20); K-E3/E4/E5/E6 not run |
```

Stages I5-I9 are not in scope for P2-21; I5 needs the cloud deepdive, I6 the
novelty decision (strong candidate: **pursue** a persistent step program with
pre-warmed compiled graphs, because K-R4 is unmet today), I7 the refactor,
I8 parity, I9 certification. Nothing here closes a gate.

## 10. What this audit does not cover (explicit)

- The numerical accuracy of the real-weight executor against mlx-lm or the
  reference executor. No test exists in the source for it; that is F1 and is a
  Phase 7 gate, not this packet.
- Whether K-E2 (MLX `quantized_matmul` scale factoring) holds — P2-20.
- Whether K-E3/K-E4/K-E5/K-E6 measurements support a rebuild — §3.4.5.
- The `rt_paged_sdpa` kernels themselves (S1) — P2-27.
- The MSL in `rt_metal4_tensorops.mm` (int4+ E8M0 split-KV) — P2-27.
- `rt_qmv_rows` row invariance and throughput — P2-20 (K-E4).
- Any claim about throughput of this executor. It is unbuilt, unmeasured,
  unaudited-by-test here.

## 11. Follow-up questions for the owner / coordinator

1. Does the existing `IR-A-ENG-01` record absorb this executor as an extension,
   or is a separate `IR-A-MLX-01` row preferred (§4.6)?
2. Is vision-tower and MTP skipping (F6) intentional scope or a refusal
   waiting to be made loud?
3. For I7, is the refactor expected to keep MLX compiled graphs per (model,
   band) in C++, or to move band selection to Rust first? This audit
   recommends moving the registry (K-R1/K-R3) to Rust and keeping MLX as a
   named backend.
4. Which of the env knobs in §6 should become registry fields (K-R1) versus
   be deleted? At minimum, `RT_MLX_PAGED_METAL`, `RT_MLX_KV_MODE`, and
   `RT_HOST_WRITEBACK_OFF` cannot survive as ambient env once K-R3 holds.

---

*Audit read by an agent session, 2026-12-13, from the pinned commit; no
compilation, no execution, no measurement performed. R15 independent review
owed.*

## 12. Corrections applied after review

2026-12-13. The seven corrections of `evidence/review/mlx-executor-R15.txt`
(C1 to C7) were applied to this file by the reviewer, on the owner's
instruction, each checked against the sandboxed source first. So the
corrected passages are the reviewer's text and are not independently reviewed.

- C1: the figure 47 for `rt_count_graph_nodes` removed (§5.3); it had no source.
- C2: F1 reworded: no unit test and none in the sandbox; the source's
  end-to-end gate programs exist and are INHERITED.
- C3: totals now 15 OPEN, matching the table.
- C4: every finding carries a label; F7 and F8 mark their DERIVED part.
- C5: row S3 put the right way round with its lines (the cited "701-699" was
  not a range); S9 and S10 moved out of the table; twelve silent fallbacks.
- C6: "macOS 13+" removed (uncited); the safetensors load is line 330.
- C7: the §9 row lists the four sandboxed files and this file's path.

