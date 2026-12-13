---
title: "rt v3 Forward-Pass Policy: Model-Agnostic Mixers, MoE, and Native bfloat16 Execution"
document_type: "architecture"
version: "1.0.0"
date: "2026-11-28"
status: "ACTIVE"
related_documents: ["RT_ABI_V3_DESIGN.md", "RT_MOE_E2E_DESIGN.md", "RT_SCHEDULER_DESIGN.md", "RT_STORES_INTEGRATION_DESIGN.md"]
---

# 1. Model-Agnostic Contract

The C++ execution engine (`native/rt/rt_mlx_model_executor.cpp`) contains **zero model-family branches** and **zero JSON parsing**. Every forward pass is driven solely by typed C ABI v3 descriptors populated by Rust discovery (`src/rt/discover.rs`) over `RT_TENSORS_SAFETENSORS_V1`:

* **Mixers (`rt_layer_desc::kind`):**
  * `RT_LAYER_FULL_ATTENTION` — GQA/MQA attention with optional `attn_output_gate`, optional `q_norm`/`k_norm`, partial half-split RoPE, and paged KV lookup in `PagePool`.
  * `RT_LAYER_SLIDING_ATTENTION` — Bounded-window attention (`window_size` passed to `mx::fast::scaled_dot_product_attention`).
  * `RT_LAYER_GATED_DELTA` — Linear-attention recurrence with depthwise `conv1d`, L2-normalized `q`/`k`, decay `g = exp(-exp(A_log) * softplus(a + dt_bias))`, `mx::fast::gated_delta_update`, and gated RMSNorm.
  * `RT_LAYER_MAMBA2` — Upcoming SSM mixer using the same `SnapshotStore` recurrent slot contract.
* **MLPs (`rt_layer_desc::mlp_kind`):**
  * `RT_MLP_MOE` — Router `gate` → softmax → top-$k$ (`argpartition`) → optional renormalization (`moe_norm_topk_prob`) → `gather_qmm` over `switch_mlp` (`gate_proj`, `up_proj`, `down_proj`, sorted when $L \cdot k \ge 64$) + optional `shared_expert` with `shared_expert_gate`.
  * `RT_MLP_DENSE` / `RT_MLP_NONE` — Standard SwiGLU MLP or mixer-only layer.

# 2. Native Precision & Compilation Policy

1. **Native `bfloat16` (`RT_MODE_FAST` default):**
   * Quantized weights stay packed `uint32`; `scales`, `biases`, norm weights, `conv1d.weight`, embeddings, and all mixer/MoE activations run natively in `bfloat16`.
   * GPU-resident `PagePool` and `SnapshotStore` allocate `bfloat16` buffers for real-weight engines, eliminating per-step `f32 <-> bf16` casts and halving KV/state bandwidth.
   * **Targeted `float32` exceptions:** `A_log`, `dt_bias`, and the gated-delta decay math `g` stay in `float32` before casting `g` back to `bfloat16` for `gated_delta_update` to prevent cumulative state drift over long contexts.
2. **Compiled Kernel Fusion (`mx::compile`, `shapeless=true`):**
   * Hot elementwise/activation chains (`silu`, `swiglu`, `sig_mul`, and gated-delta `g`/`beta` gate computation) are compiled once on the worker GPU stream so prefill and decode share fused Metal kernels without per-shape recompilation.
3. **Zero-Logit Greedy Decode:**
   * When `!emit_logits && sample.kind == RT_SAMPLE_GREEDY`, `mx::argmax` runs on-GPU and copies only 4 bytes (`uint32_t` token ID) per step to the host.
4. **Weight Pre-Resolution:**
   * All `QLinear` handles and layer weight `mx::array` references are resolved once at load time into `ResolvedWeights` (`t_` cleared), eliminating per-step string concatenation and hash-map lookups.

# 3. Hyperbolic & Persistent Boundary

* **Rust / SurrealDB (`Q32.31` fixed-point CORDIC):** $H^3 \times T^2$ `LorentzVector` addressing (`src/cordic.rs::q32_31`), context-trie prefix matching (`src/rt/ctx_trie.rs`), eviction policy (`src/rt/policy.rs`), and `DiskSurrealSink` persistence (`src/rt/store/`) remain exact fixed-point integer math in Rust.
* **MLX / Metal (`bfloat16`):** Tensor forward passes execute in `bfloat16` on Metal hardware `simdgroup_matrix` units. `PagePool::read_floats` / `write_floats` and `SnapshotStore::read_floats` / `write_floats` handle `bf16 <-> f32` conversion transparently at the persistence boundary.

# 4. Active Inference, FEP & Anti-Reward-Hacking Forward-Pass Policy

Per `ACTIVE-INFERENCE-RESOURCE-POLICY-DESIGN.md`, `ATTENTION-ECONOMICS-FEP.md`, `AttentionEconomicsAndActiveInference-Spec.md` (2026-11-02 correction), `UNIVERSAL-DECODER-DESIGN.md`, and HOLA ([arXiv:2607.02303](https://arxiv.org/abs/2607.02303)):

1. **Exact Attention Parity (`RT_LAYER_FULL_ATTENTION`):**
   * Full attention and Arm C paged Metal decode (`rt_paged_decode_bf16`) attend to **all** eligible causal/windowed keys in `PagePool`. Geometric top-$k$ or approximate eviction is never silently mixed into exact attention; any bounded-cache experiment runs as an explicitly gated ablation.
2. **Hippocampal Surprise Memory on Linear/Recurrent Layers (HOLA Pattern):**
   * `RT_LAYER_GATED_DELTA` already computes the delta-rule prediction residual $e_t = v_t - \alpha_t k_t^\top S_{t-1}$ and write strength $\beta_t \in [0, 1]$. The intrinsic surprise score $m_t = \beta_t \cdot \|e_t\|$ identifies high-innovation tokens that a fixed-size recurrent state $S_t$ cannot absorb cleanly, enabling bounded exact-KV retention with a decoupled `RMSNorm-γ` read path as a separate gated ablation.
3. **Fail-Closed `Q32.31` Resource Selector & Anti-Reward-Hacking (`src/rt/active_inference.rs`):**
   * Unconstrained ratio optimization $Q / (H + cN)$ is vulnerable to reward hacking (a cheap low-quality shortcut $(0.2, 1)$ beating $(0.9, 3)$).
   * `select_action` therefore enforces a **hard quality floor** ($\Omega_{\min}$), a **hard resource budget** ($E_{\text{alloc}}$ in one declared `ResourceUnit`), and **exact `Q32.31` lexicographic selection** minimizing `(cost_upper_bound, -information_gain, -quality_lower_bound, id)`, failing closed (`NoAdmissibleCandidate`) rather than raising budgets or emitting low-quality shortcuts.
4. **Recall-vs-Recompute Law (`I-RECALL` & SoA DAG):**
   * `ConclusionDag` tracks producer-dependent cache entries in Structure-of-Arrays columns with exact downstream invalidation. `recall_vs_recompute` selects depth-0 `RecallCached` when an uninvalidated conclusion exists ($F_{\text{recall}}(0) < F_{\text{recompute}}$), `BoundedAttention` when $F_{\text{recall}}(k^*) < F_{\text{recompute}}$, and `FullRecompute` only on miss/staleness; `FepSessionBound` flags $> \text{mean} + 2\sigma$ spikes for re-grounding.

# 5. Reference Checkpoint Findings (Qwen3.6Cyber, 40L Hybrid MoE)

On the reference checkpoint (`~/models/Qwen3.6Cyber`, 30 `RT_LAYER_GATED_DELTA` + 10 `RT_LAYER_FULL_ATTENTION`, 256 experts top-8, 4-bit affine, MLX `0.32.5`):
* **Baseline (`0.32.4` `f32`, CPU argmax):** load `5.4s`, E2E 32-tok `3.87s` (`8.27 tok/s`), `host_bytes_out=993,280`, `L=200` prefill `1634.8 ms`, `L=4019` prefill `4237.6 ms`.
* **`0.32.5` `bfloat16` + `mx::compile` + GPU argmax:** load `2.3s`, E2E 32-tok `2.04s` (`15.69 tok/s`), `host_bytes_out=4`, `sample_ms=0.001 ms`, `L=200` prefill `505.0 ms`, `L=4019` prefill `1180.9 ms`.
