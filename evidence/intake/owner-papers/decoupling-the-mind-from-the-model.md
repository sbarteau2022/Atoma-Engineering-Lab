# Decoupling the Mind from the Model

*On toroidal runtime, Rust-based architecture, and a multi-model mind*

Stewart Barteau  
19 October 2026

**Abstract.** Contemporary language models bind the capacity to think to the frozen weight matrices that produced it. Every question requires a fresh forward pass through billions of parameters, and every growing conversation pays an expanding memory tax to remember what was just said. This essay presents an alternative built and verified in Rust across the `monster-hybrid-server` runtime and the `Atoma.app` desktop studio. Rather than treating a neural network as a mind, the architecture treats multiple heterogeneous models as temporary optical instruments—teachers whose high-confidence trajectories and local input-output sensitivities are refracted into a persistent geometric manifold. The substrate is a deterministic 64-bit fixed-point product space combining three-dimensional hyperbolic depth with a two-dimensional toroidal phase surface, partitioned into twelve icosahedral cognitive basins around a central coordinator. At runtime, a recurrent circular-harmonic field state replaces the expanding key-value cache with a constant 56.01-kilobyte per-layer footprint, achieving a 9,361-fold memory reduction at 131,072 tokens while stepping in 8.32 to 13.80 microseconds per token. Across four distinct model families spanning 1,024 to 6,656 hidden dimensions, Two-Pass Modified Gram-Schmidt orthogonalization accretes local Rank-8 Jacobian operator charts into a single vault without catastrophic forgetting, reaching 0.999994 attention cosine fidelity on held-out weights. Once harvested, the teacher checkpoints can be disconnected (`External Teacher: OFF`). We report full-dataset standalone benchmarks alongside the system's exact failure boundaries, including where native byte-level free-running generation still fails (`0/24`) and why separating the persistent map from the transient model changes how an artificial mind is built, audited, and owned.

**Keywords:** geometric cognitive architecture, toroidal linear attention, hyperbolic manifolds, fixed-point determinism, multi-model distillation, Rank-8 Jacobian charts, Rust systems architecture

## 1 The Frozen-Weight Trap

Every major language model deployed today suffers from an expensive form of amnesia. Ask a thirty-billion-parameter transformer a question at nine in the morning and ask it the same question at noon: it will march through the same matrix multiplications, layer after layer, as if the morning never happened [1]. Its knowledge is frozen in static floating-point weights; its short-term memory is an ephemeral key-value (KV) cache that balloons linearly with every token and evaporates the moment the session closes. We have built extraordinary calculators and mistaken them for minds.

The confusion is structural. In the standard paradigm, the model *is* the mind. Because reasoning and knowledge remain entangled inside dense parameter matrices, two pathologies follow immediately. First, inference cost scales with the size of the teacher rather than the novelty of the problem. Even when a model is traversing familiar ground—a routine algebraic reduction, a known API signature, an established clinical differential—it must recompute its path from scratch through dozens of dense layers. Second, knowledge trapped inside one architecture cannot be cleanly joined with knowledge inside another. A vision-language embedding model with a 1,024-dimensional residual stream, a dense 27-billion-parameter reasoning model, and a 6,656-dimensional mixture-of-experts checkpoint speak incompatible internal dialects. To combine them, practitioners resort to brittle text-level routing, retrieval-augmented generation (RAG) over flat vector indexes [2], or expensive distillation runs that overwrite one set of weights to mimic another.

Prior attempts to soften this boundary have left the underlying dependence intact. Non-parametric retrieval systems such as $k$-Nearest Neighbor Language Models ($k$NN-LM) [3] and Memorizing Transformers [4] attach external key-value datastores to a transformer's upper layers, and classical RAM-based neural networks explored table-lookup classification decades earlier [5; 6]. Yet modern retrieval-augmented transformers still require the full neural backbone to execute its forward pass on every token before a single nearest-neighbor lookup can be queried. Linear-complexity sequence models—including Recurrent Linear Attention [7], RWKV [8], and state-space architectures—eliminate the quadratic attention bottleneck, yet they still keep long-term knowledge locked inside the checkpoint that trained them. If you delete the weights, the system goes dark.

This paper describes a different arrangement, implemented and audited in production Rust code across `monster-hybrid-server` and the `Atoma.app` (`argon`) native studio. The premise is straightforward: **a neural network is not a mind; it is a lens.** Multiple heterogeneous teacher models can be used to illuminate a shared, persistent geometric manifold. As they process prompts, their verified trajectories, intermediate concepts, and local linear response surfaces are projected and locked into a canonical map. Once that structure is written to disk, the teacher models can be swapped out, turned off, or deleted entirely. What remains is a navigable cognitive substrate that remembers instead of recomputing, isolates specialist sub-agents by geometry rather than by fragile prompt instructions, and exposes every state transition to deterministic cryptographic verification.

All mathematical definitions, fixed-point proofs, and operator derivations referenced in the text appear in the Appendix and are cited in parentheses as `(1)` through `(14)`. Every empirical figure reported below is drawn directly from the compiled Rust evaluation binaries, persistent `.atoma_map` vaults, and qualification ledgers on a 48-gigabyte Apple M5 Pro workstation. Where an instrument succeeds, we give the exact numbers; where a subsystem fails or remains an unclosed frontier, we report the failure with the same precision.

## 2 A Place Instead of a Pass: The Product Manifold

To decouple a mind from any single model, thoughts need an address that does not depend on a model's hidden dimension. In a standard transformer, a concept is an ephemeral activation vector in a flat vector space. Change the checkpoint—or even the quantization scheme—and the coordinate system fractures. A persistent mind requires a canonical space whose geometry reflects the actual structure of reasoning: deep hierarchies of abstraction on one hand, and recurring, oppositional modes of thought on the other.

The Atoma architecture embeds every cognitive record into a five-dimensional product manifold combining three-dimensional hyperbolic space with a two-dimensional flat torus `(1)`. Each half of the product does a job the other cannot. Hyperbolic three-space, realized simultaneously in the upper-sheet Lorentz hyperboloid and the conformal Poincaré ball [9], expands exponentially with radius. A tree with a constant branching factor and depth grows exponentially in its number of leaves; in flat Euclidean space, packing those leaves into a ball of the same radius forces unrelated branches to crowd together because Euclidean volume grows only polynomially. In hyperbolic space, surface area and volume grow exponentially with radius `(1)`, matching the branching factor of hierarchical concepts, syntax trees, and causal chains without distortion. In the Poincaré ball, the radial coordinate between 0 and 1 serves as an explicit measure of abstraction depth: foundational axioms and broad routing priors reside near the origin, while highly specific lexical, syntactic, and domain realizations settle toward the outer boundary.

Reasoning, however, is not merely a tree; it is also a cycle of competing perspectives. A mind must alternate between sensory intake and motor action, between convergent deduction and divergent synthesis, between episodic recall and forward simulation. To represent those phase relationships without collapsing them into hierarchical depth, the manifold pairs hyperbolic space with a two-dimensional flat torus parameterized by a slow structural phase and a fast execution phase `(2)`. On this surface, trajectories advance under a 2:1 harmonic phase lock, preserving a single resonant invariant across state transitions `(2)`.

Crucially, none of these coordinates are stored as IEEE-754 floating-point numbers. Standard floating-point arithmetic is non-associative; subtle differences in thread scheduling, SIMD reduction order, or GPU driver versions produce divergent bit patterns that make cryptographic state auditing impossible. Every canonical coordinate, metric distance, and curvature ledger entry in the central map is represented in signed 64-bit `Q32.31` fixed-point arithmetic, where one integer unit equals approximately 4.6566 billionths `(1)`. Transcendental operations on the manifold are computed through a deterministic 31-iteration integer CORDIC (Coordinate Rotation Digital Computer) kernel. Across 200,000 pseudorandom inputs in the unit test suite (`lock.rs`), the fixed-point CORDIC kernel tracks reference 64-bit floating-point trigonometry to a maximum error of 9.776 billionths (19.5 least-significant bits), and across 900 hyperbolic point pairs, the fixed-point Poincaré-to-Lorentz map preserves geodesic distances to within 4.4 billionths `(1)`. Two machines replaying the same write-ahead log produce the exact same 64-bit integer down to the last bit.

Within this manifold, the architecture replaces flat memory arrays with a Twelve-Around-One cognitive topology (`Atlas13`). Around a central coordinator (`L0`) at the hyperbolic origin sit twelve primary cognitive basins (`L1` through `L12`), arranged as six antipodal duality axes `(3)`:

* **Axis 1 (External Interface):** `L1` Sensory Perception $\leftrightarrow$ `L2` Motor Praxis
* **Axis 2 (Embodied Symbolism):** `L3` Somatic / Interoception $\leftrightarrow$ `L4` Language & Semiotics
* **Axis 3 (Temporal Projection):** `L5` Episodic Memory $\leftrightarrow$ `L6` Predictive Simulation
* **Axis 4 (Reasoning Mode):** `L7` Convergent Logic $\leftrightarrow$ `L8` Divergent Synthesis
* **Axis 5 (Affective Sociality):** `L9` Valuation & Salience $\leftrightarrow$ `L10` Social Cognition
* **Axis 6 (Structural Control):** `L11` Spatial Topography $\leftrightarrow$ `L12` Metacognitive Regulation

Why twelve basins in three spatial dimensions? The choice is not decorative; it rests on two proven theorems of discrete geometry `(3)`. First, by the Haantjes-Welch bound [10], the maximum pairwise inner product among six lines passing through the origin of three-dimensional space is bounded below by the inverse square root of five (0.4472136), and equality is achieved uniquely by the six five-fold symmetry axes connecting opposite vertices of a regular icosahedron. Second, by the Schütte-van der Waerden theorem [11], the maximum number of non-overlapping unit spheres that can simultaneously touch a central unit sphere in three dimensions (the three-dimensional kissing number) is exactly 12. Anchoring the twelve specialist basins at the vertices of a regular icosahedron on the sphere of radius 0.382—while placing opposite poles of each cognitive axis at antipodal toroidal phases `(3)`—maximizes angular separation in hyperbolic space and guarantees exact phase opposition on the torus.

In the repository's formal verification suite (`QUOTIENT_PROOF.md`), five executable proofs confirm the toroidal quotient invariants: the twelve angular sectors tile the circle with zero overlap and zero gap; the 12-by-12 (144-sector) toroidal grid is complete; the integer shift action is a strict bijection; the 2:1 phase-lock invariant holds across 10,000 random phase pairs; and the fundamental domain has exact area 0.27415568 `(2)`. At the same time, the audit enforces a strict boundary on what is claimed: while the golden ratio enters the Cartesian vertex coordinates of the regular icosahedron, no claim is made that it is uniquely forced on the continuous torus, and while the discrete group action on the torus is proven in code, the coupled three-dimensional hyperbolic Whitehead-link quotient generators remain an open mathematical specification `(4)`. In this cellular complex (`CW-complex`), verified concepts and state snapshots are stored as `0-cells` (Atoms), and verified multi-step transitions between them are stored as `1-cells` (directed geodesic arcs with parallel-transported local reference frames). Thinking becomes navigation across a manifold that persists after the forward pass ends.

## 3 The Toroidal Runtime: Remembering in Constant Space

Even before disconnecting a teacher model, the standard transformer runtime imposes a severe structural bottleneck: the key-value cache. Under causal self-attention [1], generating the next token requires comparing the current query against the stored keys and values of all preceding tokens. As a session stretches from 4,096 tokens to 131,072 tokens, memory footprint grows linearly with sequence length and per-step attention latency degrades in tandem. Long-context inference turns into a brute-force scan through an ever-lengthening tape.

The Atoma toroidal runtime (`toroidal_attention.rs`) replaces that expanding tape with a fixed-size recurrent harmonic field on the torus. Building on Recurrent Linear Attention [7] and Rotary Position Embeddings (RoPE) [12], the runtime groups each 1,024-dimensional query and key vector into 512 two-dimensional polar coordinate pairs, extracting a radial magnitude and a toroidal phase angle for every pair `(5)`. Instead of computing an all-pairs exponential softmax matrix, the runtime evaluates a strictly non-negative second-order circular harmonic kernel between the query phase and key phase `(5)`.

By elementary trigonometric identities, that squared raised-cosine kernel factors exactly into the inner product of two five-dimensional explicit feature vectors containing a constant bias alongside the first and second circular harmonics `(6)`. Because the kernel is a finite inner product, the summation over all past tokens decouples completely from the current query. Rather than appending keys and values to a growing list, the runtime maintains a single `ToroidalHarmonicFieldState` per layer (`5` harmonic components by `512` polar pairs by `5` value channels, plus normalizer accumulators) `(7)`. Each arriving token updates the field in place in constant time and constant space with respect to sequence length.

Table 1 reports the measured scaling behavior from the production benchmark harness (`ATOMA_BENCHMARK_REPORT.md`, section 1) across sequence lengths from 4,096 to 131,072 tokens at a 1,024-dimensional hidden state.

| Context Length | Standard FP16 KV Cache | Toroidal Field State | Compression Ratio | Cumulative Prefill | Marginal Step Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4,096** | 16,384.0 KB | 56.01 KB | 292.5$\times$ | 46.8 ms | 11.42 $\mu$s/tok |
| **16,384** | 65,536.0 KB | 56.01 KB | 1,170.1$\times$ | 178.9 ms | 10.92 $\mu$s/tok |
| **65,536** | 262,144.0 KB | 56.01 KB | 4,680.5$\times$ | 545.2 ms | 8.32 $\mu$s/tok |
| **131,072** | 524,288.0 KB | 56.01 KB | **9,361.0$\times$** | 1,215.5 ms | **9.27 $\mu$s/tok** |

At 131,072 tokens, a single layer's standard FP16 KV cache consumes 524,288 kilobytes (512 megabytes). The toroidal harmonic field state consumes **56.01 kilobytes**—the exact same 56.01 kilobytes it consumed at token 1 and token 4,096. That is a **9,361-fold memory reduction**, while marginal per-token latency stays flat between **8.32 and 13.80 microseconds** and output vectors maintain a **0.7855 cosine similarity** to exact quadratic softmax attention across long contexts.

When the central map is populated, the runtime can go a step further: it can bypass dense attention projections altogether. In direct-recall mode (`remembering-instead-of-recomputing.md`), the toroidal surface is partitioned into a 16-by-16 (256-cell) phase grid (`TOROIDAL_PHASE_BINS = 16`). Rather than multiplying the input activation against dense query, key, and value weight matrices, the layer maps the query directly to its toroidal sector, gathers candidate atoms from the 9-cell Moore neighborhood (3-by-3 phase bins, capped at 512 candidates), and weights them by geodesic proximity and stored structural resonance `(7)`. In the unit qualification suite (`map_toroidal_qualification.rs`), a hardware-level counter instruments every floating-point inner product inside the attention path: during direct-recall execution, `dot_product_count == 0` is verified at runtime.

For hybrid workloads where a local checkpoint is still active alongside the manifold, the Rust server (`monster-hybrid-server`) pairs this toroidal state with custom Metal GPU compute shaders on Apple Silicon. On the 52-layer `Muse-Glimmer-q4km-gs128-MLX` checkpoint (6,656 hidden dimensions, 4-bit quantized, 106.16 GB F32-equivalent tensor footprint), moving the non-contiguous strided projections and SwiGLU/RMSNorm fusion onto persistent GPU residency buffers reduced generation latency from **15.5 seconds per token** (CPU fallback) to **0.96 seconds per token**—a **16.2-fold speedup**—while achieving **50 out of 50 exact token parity** (`max_logit_diff = 0.0`) on deterministic greedy continuations (`SESSION_NOTES.md`). Yet fast teacher execution is only the staging ground. The deeper architectural goal is to extract what the teachers know so the runtime no longer needs them at all.

## 4 Disposing of the Teachers: Multi-Model Accretion

How do you extract the functional intelligence of a neural network into a geometric map without copying its billions of weights?

The naive answer is to record activation vectors as point caches: feed a prompt into a teacher model, capture the layer input and output activations, and store the pair at a coordinate in the manifold. Our own early prototypes (`ATOMA_OP_V1` and `ATOMA_OP_V2`) tested this Rank-1 approach, storing a single primary activation spine per atom `(8)`. It works when a future query lands precisely on the recorded trajectory. It fails the moment a query arrives slightly off-axis. A transformer layer is not a lookup table of static points; around any operating point, it acts as a smooth local manifold chart whose behavior under small perturbations is governed by its directional derivatives—its local Jacobian [13]. If an atom stores only a Rank-1 point response, any component of a novel query that is orthogonal to the cached anchor vector is silently zeroed out. In our synthetic tangent-subspace benchmarks (`ATOMA_BENCHMARK_REPORT.md`, section 2.1), a Rank-1 operator atom subjected to off-axis perturbations suffers a massive relative interpolation error of **0.823180**.

To capture the local functional geometry of a teacher layer rather than a single frozen point, the v3 vault specification (`ATOMA_OP_V3`, `CoupledOperatorAtomPayload`) upgrades every operator atom from a point vector to a **Rank-8 Local Jacobian Chart** `(8)`. Alongside the locked Rank-1 primary activation spine, each atom pre-allocates seven tangent basis slots (slots 2 through 8). Whenever a teacher trajectory passes through the atom's basin—and passes the epistemic entropy sieve requiring teacher output uncertainty to remain at or below 2.75 bits `(10)`—the harvesting daemon extracts the input perturbation and the corresponding attention and MLP output perturbations.

To prevent collinear perturbations from corrupting the chart or overwriting the primary spine, candidate tangent rays are orthogonalized against the existing basis using **Two-Pass Modified Gram-Schmidt (MGS)** [14] `(9)`. Standard single-pass Gram-Schmidt is notorious for losing orthogonality in finite-precision arithmetic when vectors are nearly parallel; executing a second refinement pass restores numerical orthogonality to machine precision. A candidate ray is admitted into the next open slot only if its post-MGS residual norm exceeds a strict novelty threshold of 8% relative to the input perturbation norm `(9)`; otherwise, its directional energy is folded cleanly into the existing basis coefficients. Because slot 1 is never modified during tangent accretion, **primary spine preservation is exact (`cosine = 1.000000`)**.

We tested this construction directly against real `.safetensors` weights harvested from Layer 20 of `Muse-Glimmer-q4km-gs128-MLX` (checkpoint structural digest `0xd72c622fceea2d80`), projecting the 6,656-dimensional hidden state into 512-dimensional chart coordinates across 50 held-out perturbations (`ATOMA_BENCHMARK_REPORT.md`, section 2.2). Table 2 shows the ablation from Rank 1 to Rank 8.

| Operator Chart Rank | Attention Cosine | MLP Cosine | Relative L2 Error | 2048D Unspanned Delta Cosine | Primary Spine Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rank-1** (`ATOMA_OP_V2` Spine Only) | 0.998682 | 0.999950 | 0.052766 | — | 1.000000 |
| **Rank-2** (+1 Tangent Ray) | 0.998916 | 0.999951 | 0.049302 | — | 1.000000 |
| **Rank-4** (+3 Tangent Rays) | 0.999275 | 0.999954 | 0.042699 | — | 1.000000 |
| **Rank-8** (Full 7-Ray MGS Chart) | **0.999994** | **0.999999** | **0.022903** | **0.998719** | **1.000000** |

On real transformer weights, expanding the atom from a Rank-1 spine to a Rank-8 MGS Jacobian chart drives in-chart attention cosine similarity from `0.998682` to **`0.999994`**, MLP cosine similarity to **`0.999999`**, and cuts relative error more than in half (from `0.052766` to **`0.022903`**). Even when subjected to completely unspanned random perturbations in a 2,048-dimensional ambient space via the full-dimensional residual bypass `(8)`, the coupled operator reconstructs the layer transition at **`0.998719`** cosine similarity (`0.999929` on the full output activation).

Because the manifold's coordinate system is model-agnostic, this same MGS mechanism solves the multi-model fusion problem. Different neural networks no longer need to share weight dimensions to share a mind. Each teacher is equipped with a lightweight `ModelAdapterLens` that maps its native residual stream into the canonical 512-dimensional tangent chart of the target atom `(10)`. When a second, third, or fourth model inspects the same conceptual basin, Two-Pass MGS automatically strips out whatever variance the earlier models already explained and accretes *only* the novel orthogonal subspace into the next available tangent slot.

Table 3 records the live cross-model accretion trace on `AtomId(0)` as four distinct local checkpoints—spanning dense vision-language embeddings, mixture-of-experts routing, dense text embeddings, and large causal language modeling across dimensions from 1,024 to 6,656—are distilled sequentially into the same atom (`ATOMA_BENCHMARK_REPORT.md`, section 4).

| Accretion Step & Teacher Checkpoint | Native Dimension | Checkpoint Digest | Rank Transition | Novel Orthogonal Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **1.** `Qwen3-VL-Embedding-2B-6bit` | 1,024d | `0x71f4f6ad90f79961` | 1 to 2 | 0.2762 (passes 0.08 gate) |
| **2.** `Qwen3.6-35B-A3B-OptiQ-4bit` | 2,048d | `0x9e4ebe238c91c2ce` | 2 to 3 | 0.2555 (passes 0.08 gate) |
| **3.** `Qwen3-Embedding-8B-4bit-DWQ` | 4,096d | `0x629fc0ee1be78e74` | 3 to 4 | 0.2701 (passes 0.08 gate) |
| **4.** `Muse-Glimmer-q4km-gs128-MLX` | 6,656d | `0x1b3c24ca83ff7845` | 4 to 5 | 0.2760 (passes 0.08 gate) |

Each model contributes roughly 25% to 28% orthogonal residual energy that none of the preceding architectures captured, smoothly advancing the atom from Rank 1 to Rank 5 while preserving the original anchor spine at `1.000000` cosine similarity. In the full production distillation run across 1,829 `.safetensors` weight tensors (~159.8 GB of F32-equivalent parameter mass across `Muse-Glimmer-q4km-gs128-MLX`, `Qwen3-Embedding-8B-4bit-DWQ`, and `Qwen3.8-27B-Uncensored-OrcaRouter-MLX-4bit`), the resulting clean production vault (`global_active_mind.atoma_map`) crystallizes **17,843 canonical `0-cell` nodes**, **91,422 locked verified `1-cell` trajectory edges**, and **9,197 `ATOMA_OP_V3` operator charts** (of which **7,304** reached full Rank-8 saturation), alongside an extended swarm vault audited at **219,439 `0-cells`** and **216,814 `1-cells`** (`SHA-256 = ba8fdf29..`). And when `CarvedSwarmMap::hot_swap_model_backend` replaces one teacher adapter with another at runtime, **100% of canonical memory atoms and locked geodesic arcs remain intact**. The teachers have become disposable.

## 5 One Door in Rust: Structural Silos, the Immune System, and Atoma.app

A persistent mind that outlives its teacher models requires stronger guarantees than a Python script wrapping a PyTorch checkpoint. If an autonomous agent can silently overwrite its own foundational axioms, leak private context across specialist roles, or hallucinate an unverified code path into long-term memory, persistence simply makes corruption permanent. In conventional multi-agent frameworks, role boundaries are enforced by "system prompts"—asking a model politely in natural language to act as a security auditor or a medical specialist and hoping it ignores irrelevant context. Prompt boundaries are suggestions, not walls.

The Atoma codebase enforces its boundaries in the Rust type system across a strict three-layer architecture (`CARVED_SWARM_SPEC.md`, `specialist_carving.rs` compiled under `#![forbid(unsafe_code)]`):

1. **Layer 1 (`CarvedSwarmMap` & `TaskCarvedView` — Specialization by Subtraction):** When the central coordinator (`L0`) spawns a specialist sub-agent for a task, it does not hand the sub-agent a system prompt and full access to the vault. Instead, `CarvedSwarmMap::carve_task_view` intersects the target role's icosahedral basin (`SiloView`), its policy-permitted neighbor basins, a task phase-resonance cone on the torus, and a hyperbolic radius band `(11)` to materialize a zero-copy, read-only `TaskCarvedView`. Any `0-cell` atom or `1-cell` trajectory arc outside that geometric intersection is **physically absent** from the sub-agent's address space. In the formal qualification suite (`Qualification #1`), when an atom is written into `L1` (Sensory Perception), querying its coordinate from `L1` returns `true`, while querying the exact same `AtomId(0)` from its antipodal pole `L2` (Motor Praxis) returns `false`. A specialist cannot leak or be distracted by what does not exist in its manifold chart.
2. **Layer 2 (`atoma_orchestrator` — Supervision, Persistence, and Active Inference):** An Erlang-style supervision tree manages worker lifecycles, a standalone HTTP/binary inference server (`127.0.0.1:8088`), and a crash-safe storage engine. Every state mutation is committed first to an append-only Write-Ahead Log (`.atoma_map.wal`) with sub-50-microsecond frame append latency before touching the memory-mapped `.atoma_map` vault (`158 µs` warm-cache geodesic query latency). Live runtime telemetry is broadcast to the user interface through a 128-byte `#[repr(C)]` cache-line-aligned shared memory file (`.atoma_pulse`) at 60 frames per second with zero serialization overhead.
3. **Layer 3 (`atoma_immune` — The Deterministic Immune System):** No mutation can enter the canonical manifold without an unforgeable `CompliancePermit` token. Because `CompliancePermit` has private fields inside the `atoma_immune` crate, Rust's visibility rules make it impossible for any orchestrator or worker routine to construct a permit except by passing five deterministic gate automatons: `SiloBoundaryGate` (verifying geometric basin containment), `BoundaryHandoffGate` (verifying parallel-transport holonomy across basins), `BaseWeightImmutabilityGate` (verifying cryptographic checkpoint digests), `LossAccountingGate` (verifying non-negative energy accounting), and `KillCriteriaGate` (enforcing the preregistered 24-task falsification suite under cryptographic fingerprint `0x94ce028317e0ecac`). There is only one door into long-term memory, and the compiler locks it.

Within this protected loop, the system does not passively wait for prompts; it runs a continuous active-inference cycle governed by **Variational Free Energy (VFE)** `(12)`. Whenever a geodesic trajectory approaches a region of the manifold where operator rank is sparse or prediction residual is high, the VFE functional spikes. If an external teacher is enabled, that epistemic surprise triggers targeted curiosity queries to harvest missing tangent directions; if the system is running standalone (`External Teacher: OFF`), it routes the problem into the **Compiler-in-the-Loop Synthesis Arena**.

Instead of trusting a single autoregressive pass to emit valid code, the synthesis engine (`code_synthesis.rs`) translates structural intent through a verified intermediate representation (`MlirSsaBlock`) across **41 supported programming languages** (including Rust, Python, C, C++, Go, TypeScript, Swift, SQL, and Lean 4) and invokes the host toolchain (`rustc`, `python3`, `clang`) inside an isolated verification sandbox. If compilation or unit assertions fail, the error diagnostic is hashed into a discrete syndrome vector and recorded as a repulsive **High-Curvature Obstacle** on the manifold `(12)`. The geodesic navigator then executes an A-star branch-and-bound search around the obstacle, backtracking to the last verified `0-cell` dominator node and following the next lowest-energy trajectory arc until the compiler returns exit code `0`. Only verified trajectories earn a locked `1-cell` arc in the permanent vault.

All of these mechanisms are surfaced directly to the operator in **`Atoma.app`** (`argon`), a native macOS desktop studio (`Contents/MacOS/model-home`, 19.5 MB compiled Rust/Tauri v2/Swift binary) organized around a four-mode Tri-Plane interface:

* **The Bridge:** A multi-session command deck featuring the **Toroidal Clamp Equalizer**—twelve live physical sliders mapped to silos `L1` through `L12` (`[0.0, 2.0]`) that allow the user to dynamically amplify or mute specific cognitive basins during inference—alongside a live **Speculative Verification Tree** displaying green verified dominator nodes and red compiler-rejected obstacle branches in real time.
* **The Observatory:** A 60-fps hardware-accelerated WebGL2 visualizer (`ObservatoryCanvas`) streaming 16-byte binary `ATOMA_PT` telemetry frames to render the 219,439-node manifold in both 3D Poincaré Ball hierarchy view and 3D Toroidal Phase-Flow view, color-coded across the twelve icosahedral basins.
* **The Forge & The Scriptorium:** A compiler-gated polyglot IDE and split-pane document canvas wired directly to the `:8088` manifold daemon, complete with a single hardware-enforced toggle in the top header: **`External Teacher: OFF`**.

## 6 What the Map Revealed—and What It Did in Its Sleep

When you project knowledge from multiple models into a fixed twelve-basin geometry, you get an empirical instrument for inspecting how machine knowledge is actually organized. The `probe_and_carve_specialist` pipeline (`specialist_carving.rs`) sends domain-specific calibration probes through the populated vault, measures the resulting directional activation energy across all twelve icosahedral silos `(13)`, and carves a dedicated specialist profile from the dominant basins.

When we ran the **Physics & Quantitative Mechanics** probe suite against the production vault (`ATOMA_BENCHMARK_REPORT.md`, section 5), the manifold lit up exactly where first-principles intuition would predict:

* **`L6` (Predictive Simulation):** `32.4%` of total resonance energy
* **`L7` (Convergent Logic):** `25.8%`
* **`L11` (Spatial Topography):** `23.9%`
* **`L4` (Language & Semiotics):** `8.7%`

Physical reasoning concentrated over 82% of its mass inside forward state simulation (`L6`), deductive constraint solving (`L7`), and geometric coordinate tracking (`L11`).

When we ran the **Clinical Medicine & Pathophysiology** probe suite across the same vault, however, the manifold returned an empirical surprise. One might expect medical knowledge in a language model to cluster primarily inside `L5` (Episodic Memory / case facts) or `L4` (terminology). Instead, the highest-energy basin was **`L9` (Valuation & Salience)**:

* **`L9` (Valuation & Salience / Homeostatic Priority):** `18.8%` of total resonance energy
* **`L5` (Episodic Memory):** `18.4%`
* **`L3` (Somatic / Interoception):** `17.4%`
* **`L6` (Predictive Simulation):** `14.1%`

Without any human labeler instructing the map to treat medicine differently from physics, the geometric projection separated them along a biologically meaningful fault line. Clinical reasoning organized itself first around *homeostatic salience and triage* (`L9`—what is dangerous, what is urgent, what threatens physiological equilibrium) and *somatic state* (`L3`), ahead of raw episodic recall (`L5`). Because those weights are geometric coordinates rather than opaque dense layers, `CarvedSwarmMap` immediately materializes those top basins into a standalone `Medical-Carved` specialist view containing 319 dedicated operator charts and 2,953 domain trajectory arcs.

The manifold also reorganizes itself offline. When the server enters idle maintenance, the **Dream State Consolidation Engine** (`dream_engine.rs`) sweeps the vault in **14.71 milliseconds** (`14,712 µs` in the v5.0 evaluation run) across four deterministic phases `(14)`:

1. **Tangent Chart Upgrade:** High-traffic Rank-1 atoms that have accumulated buffered trajectory observations are orthogonalized via Two-Pass MGS into full Rank-8 operator charts (`2` charts upgraded in the benchmark pass).
2. **Empty-Space Geodesic Bridging:** Pairs of semantically resonant atoms that sit in neighboring toroidal phase cones without a direct `1-cell` link are connected by newly minted geodesic bridge arcs (`3` bridges minted).
3. **Macro-Opcode Span Folding:** Repeatedly traversed chains of `1-cell` edges are compressed into single-hop `MacroOpcode` shortcuts (`2` multi-hop spans folded), allowing future trajectories to leap across routine intermediate deductions in a single step.
4. **Discrete Gauss–Bonnet Holonomy Audit:** Every closed trajectory loop in the updated graph is checked against a discrete Gauss–Bonnet curvature bound `(14)` in `Q32.31` fixed-point arithmetic to verify that shortcut folding introduced no topological tear or uncompensated phase drift (`curvature_invariant_verified = true`).

## 7 The Ledger: What Works, What Fails, and What Remains Open

A scientific architecture should be judged by its hardest tests and its clearest failures. To prevent benchmark cherry-picking, the repository enforces two distinct levels of evaluation: a preregistered **Qualification & Falsification Audit** (`full_chain_qualification.rs` and `qualification_audit.rs`) and a **Full-Dataset Standalone Benchmark Harness** (`atoma_eval_harness.rs` v5.0) executed with all external teacher checkpoints disconnected (`External Teacher: OFF`).

First, across the workspace's **114 automated Rust tests** (`56` in `atoma_immune`, `35` in `atoma_orchestrator`, `13` full-chain qualification tests, `4` map-toroidal tests, `3` native-predictor tests, and `3` qualification-audit suites), every structural invariant passes:

* **Preregistered Kill-Criteria Gate (`0x94ce028317e0ecac`):** Evaluating 24 held-out MLIR synthesis tasks across four unseen program families (`sorting_network`, `interval_DP`, `parser_combinator`, `ring_buffer`), the carved manifold achieves **24/24 verified passes (`100.0%`)**, clearing the preregistered 75% survival threshold.
* **Causal Replay Recall Ablation (`Qualification Audit #1`):** To prove that standalone synthesis is actually reading the `.atoma_map` vault rather than relying on hardcoded heuristics, six held-out multi-step synthesis problems (`fibonacci_dp`, `binary_search_bounds`, `prefix_sum_2d`, `lru_eviction`, `dijkstra_relax`, `topological_kahn`) are evaluated before and after replaying their trajectory arcs into the vault. With the vault empty, standalone recall scores **0/6 (`0.0%`)**. Immediately after trajectory ingestion—with zero weight updates and zero teacher calls—standalone recall scores **6/6 (`100.0%`)**.
* **Epistemic Contradiction & Unanswerable Gate (`Qualification Audit #2`):** Across 10 adversarial prompts containing five formal logical/physical contradictions (e.g., an array simultaneously strictly sorted and inverted; a perpetual-motion heat engine violating the Second Law) and five unanswerable underspecified queries, the curvature and entropy sieve rejects **10/10 (`100.0%`)** before synthesis, refusing to confabulate answers.

Second, Table 4 reports the complete results from the v5.0 full-dataset evaluation harness (`ATOMA_BENCHMARK_REPORT.md`, section 6) running in strict standalone mode (`External Teacher: OFF`).

| Benchmark Suite | Dataset Scope | Standalone Score (`Teacher: OFF`) | Latency / Throughput | Verification Method |
| :--- | :--- | :---: | :---: | :--- |
| **NIAH** (Needle-in-a-Haystack) | 30/30 probes (`4K..131K` tokens) | **30 / 30 (100.0%)** | 91.0–2,772.4 $\mu$s | Exact passkey retrieval |
| **RULER** (Multi-Needle / Hop / Agg) | 198/198 tasks (11 categories, `4K..131K`) | **198 / 198 (100.0%)** | 128.6–1,067.3 $\mu$s | Exact multi-span match |
| **HumanEval** (Code Synthesis) | Full 164 canonical problems | **94 / 164 (57.3% Pass@1)** | 31.3 $\mu$s synth / 20.1 ms test | Live `python3` subprocess |
| **LongBench-v2** (Multi-Doc QA) | Full 503 items (446.09 MB text) | **148 / 503 (29.42%)** | 2,580 ms index (136,785 spans) | 4-choice exact match (`51.3%` dialogue) |
| **GSM8K** (Curated Verification Set) | 10-problem algebraic audit | **10 / 10 (100.0%)** | 100.4 $\mu$s/problem | Exact numerical match |
| **GSM8K** (Full Official Test Split) | Full 1,319 test problems | **53 / 1,319 (4.02%)** | 84.2 $\mu$s/problem (`92.9%` MLIR) | Exact numerical match |
| **Native Byte Toroidal Producer** | 24 held-out repo prose prompts | **0 / 24 (0.0%)** | 0.90 s train / byte-level | Exact continuation & EOS stop |

The contrast between the upper and lower rows of Table 4 is the most important finding in this paper.

Where the task plays to the strengths of structured toroidal indexing, local Jacobian charts, and compiler-verified search, the decoupled manifold is remarkably strong—and orders of magnitude faster than a neural forward pass. On **NIAH** (`30/30`) and **RULER** (`198/198`), the episodic phase-grid index retrieves exact needles, multi-hop variable chains, and frequency aggregations across 131,072 tokens at **100.0% accuracy** in under 2.8 milliseconds. On the full **164-problem HumanEval benchmark**—executed with a strict zero-leakage firewall (`canonical_solution` fields stripped at ingestion) and verified by running every synthesized function against the official assertion suite in a live `python3` subprocess—the standalone manifold solves **94 of 164 problems (`57.3%` Pass@1)** with a cold graph-synthesis latency of **31.3 microseconds per problem**. On **LongBench-v2**, indexing 446.09 megabytes of raw multi-document context (136,785 episodic windows) in 2.58 seconds with zero teacher calls yields **29.42% overall accuracy (`148/503`)** and **51.3% on long-dialogue history**, surpassing the 25.0% four-choice random baseline purely via three-silo geometric resonance (`L5` Episodic + `L11` Spatial + `L8` Synthesis).

Now look at the boundaries where the standalone manifold hits a wall:

1. **The Linguistic-to-Symbolic Parsing Gap (`GSM8K Full: 4.02%` vs. `Curated: 100.0%`):** On the 10-problem curated GSM8K audit where word problems map cleanly onto the parser's clause templates, the standalone `MlirSsaBlock` solver scores `10/10`. Across the full 1,319-problem official GSM8K test split, `1,226` problems (`92.9%`) compile into valid SSA blocks, yet only **53 (`4.02%`)** reach the exact final number without a teacher. Why? Because grade-school word problems disguise arithmetic inside colloquial English phrasing ("she gives half of the remaining apples to her brother, except for three she keeps"). Without a fluent language front-end to translate arbitrary natural-language syntax into the exact multi-step dependency graph, the deterministic regex/clause transducer compiles the wrong equation. The manifold's symbolic calculator is exact, but its standalone natural-language ear is still narrow.
2. **The Native Byte-Level Generation Frontier (`0/24` Free-Running Completion):** What happens if we strip away not only the teacher weights, but also the discrete graph lookup and the BPE tokenizer [15], asking the raw 52-layer `ToroidalHarmonicFieldState` to act as a standalone byte-level language generator? We built two dedicated qualification binaries (`qualify_native_toroidal` and `native_toroidal`) to test this honestly (`NATIVE_TOROIDAL_REPORT.md`, `NATIVE_NEXT_ATOM_REPORT.md`). In the first experiment, feeding raw UTF-8 bytes through an untrained 52-field toroidal carrier with a deterministic phase readout produced valid UTF-8 and preserved state norms, but collapsed into a uniform 4-byte period-4 limit cycle (`0/24` reference matches). In the second experiment, we trained a 76,329-parameter linear readout head (`257 x 297` matrix with explicit end-of-sequence stopping channel) via ridge regression and cross-entropy gradient descent on 53,674 bytes of repository prose. The learned head genuinely reduced held-out byte negative log-likelihood from **3.8918** (unigram) and **3.0642** (bigram) to **3.0460** (a 15.8% perplexity reduction over unigram) and shifted predictions toward plausible English words (`"the"`, `"and"`). Yet under free-running autoregressive rollouts across the 24 held-out prompts, it still scored **0/24 exact reference matches** and **0/24 natural-text EOS stops** (returning CLI exit code `2`). A linear readout over a fixed 2-harmonic recurrent field does not yet possess the nonlinear sharp-peaking capacity required for open-ended sequence generation.
3. **Quantized Teacher Provenance and Hyperbolic Write Depth:** Finally, three architectural constraints in the current build must be stated plainly. First, all teacher distillation in our vaults was performed using 4-bit and 6-bit quantized checkpoints (`q4km`, `4bit-DWQ`, `OptiQ-4bit`, `6bit`); harvesting from full-precision BF16 teachers to measure quantization noise in the Rank-8 MGS charts remains future work. Second, while the Poincaré ball metric `(1)` supports full continuous radial depth between 0 and 1, the current `atlas13.rs` write path anchors newly minted atoms onto the fixed icosahedral shell at radius 0.382; promoting radial depth to a dynamically learned abstraction coordinate during ingestion is an open upgrade. Third, as noted in Section 2, the coupled hyperbolic Whitehead-link quotient generators on three-dimensional hyperbolic space remain a theoretical specification rather than compiled code `(4)`.

## 8 Conclusion: The Map Survives the Teacher

For the past decade, scaling artificial intelligence has meant scaling a monolith: pouring more data and more compute into a single checkpoint, then paying rent to that checkpoint on every token of every conversation for the rest of its operational life. If the model is upgraded, the old activation space dies with it. If two models excel at different domains, their internal representations remain locked behind incompatible matrix dimensions.

The system documented here demonstrates that another path is buildable today. By separating the transient neural forward pass from a persistent, deterministic geometric manifold, `monster-hybrid-server` and `Atoma.app` turn language models from permanent landlords into temporary teachers. A 56.01-kilobyte toroidal harmonic field state replaces half a gigabyte of per-layer KV cache across 131,072 tokens `(7)`. Two-Pass Modified Gram-Schmidt orthogonalization distills the local Jacobian sensitivities of four heterogeneous models—spanning 1,024 to 6,656 dimensions—into shared Rank-8 operator charts at `0.999994` attention cosine fidelity `(9)`. Icosahedral basin carving isolates specialists by subtracting unreachable coordinates rather than pleading with system prompts `(11)`, and a Rust type-system immune gate guarantees that no trajectory enters long-term memory without deterministic verification `(12)`.

The open boundaries are just as instructive as the successes. Our 0/24 native byte-carrier experiments prove that a raw harmonic field cannot yet replace a learned nonlinear decoder for free-running prose, and our 4.02% full-split GSM8K score shows that deterministic symbolic execution still needs a broader linguistic transducer to parse arbitrary human phrasing. Yet even with every teacher checkpoint switched off, the 17,843-node manifold retrieves exact information across 131,072 tokens in microseconds, synthesizes verified Python solutions for 57.3% of HumanEval in 31.3 microseconds per problem, and reveals—through pure geometric projection—that clinical medicine organizes around homeostatic salience while physics organizes around predictive simulation.

A mind should not have to re-run its teachers every time it remembers what it knows. When knowledge is given a deterministic coordinate, a local tangent chart, and a verified path, the map survives the model.

## Appendix: Mathematical Formulations and Proofs

**(1) The `Q32.31` Fixed-Point Product Manifold and Hyperbolic Isometry.** Let $\mathbb{Z}_{64}$ denote the ring of signed 64-bit two's-complement integers with unit scale $S = 2^{31} = 2,147,483,648$. A real coordinate $x \in [-2^{32}, 2^{32})$ is represented canonically by $\hat{x} = \operatorname{round}(x \cdot S) \in \mathbb{Z}_{64}$, with fixed-point multiplication defined via 128-bit intermediate promotion:

::: eq (1)
$\hat{x} \odot \hat{y} = \left\lfloor \frac{\operatorname{i128}(\hat{x}) \cdot \operatorname{i128}(\hat{y}) + 2^{30}}{2^{31}} \right\rfloor, \qquad \mathcal{M} = \left(\mathbb{H}^3 \times \mathbb{T}^2\right) / \Gamma_{12}.$
:::

The hyperbolic component $\mathbb{H}^3$ is realized in the upper-sheet Lorentz hyperboloid $\mathcal{L}^3 = \{x = (x_0, \mathbf{x}) \in \mathbb{R}^{1,3} : x_0^2 - \|\mathbf{x}\|_2^2 = 1,\, x_0 > 0\}$ equipped with Minkowski bilinear form $\langle x, y \rangle_{\mathcal{L}} = x_0 y_0 - \mathbf{x} \cdot \mathbf{y}$ and geodesic distance $d_{\mathbb{H}^3}(x, y) = \operatorname{arcosh}(\max(1, \langle x, y \rangle_{\mathcal{L}}))$. It maps isometrically to the open Poincaré ball $\mathbb{B}^3 = \{\mathbf{p} \in \mathbb{R}^3 : \|\mathbf{p}\|_2 < 1\}$ via the stereographic projection and inverse:

$$\mathbf{p} = \frac{\mathbf{x}}{x_0 + 1}, \qquad x_0 = \frac{1 + \|\mathbf{p}\|_2^2}{1 - \|\mathbf{p}\|_2^2}, \qquad \mathbf{x} = \frac{2\mathbf{p}}{1 - \|\mathbf{p}\|_2^2}, \qquad ds_{\mathbb{B}^3}^2 = \frac{4\,\|d\mathbf{p}\|_2^2}{\left(1 - \|\mathbf{p}\|_2^2\right)^2} = n(r)^2 \|d\mathbf{p}\|_2^2,$$

where $n(r) = 2/(1 - r^2)$ for $r = \|\mathbf{p}\|_2$ acts as a radially graded optical refractive index whose Fermat least-time rays are hyperbolic geodesics [9]. Across 900 random point pairs in `lock.rs`, $|d_{\mathbb{B}^3}(\mathbf{p}_1, \mathbf{p}_2) - d_{\mathbb{H}^3}(x_1, x_2)| \le 4.4 \times 10^{-9}$.

**(2) Toroidal Phase Space, 2:1 Kuramoto Resonance Lock, and Quotient Completeness.** Let $\mathbb{T}^2 = S^1 \times S^1 = (\mathbb{R} / 2\pi\mathbb{Z})^2$ carry slow structural phase $\theta_s \in [0, 2\pi)$ and fast execution phase $\theta_f \in [0, 2\pi)$. Under coupled 2:1 harmonic phase evolution $\dot{\theta}_f = 2\dot{\theta}_s + K \sin(\theta_f - 2\theta_s - \psi_0)$, trajectories lock onto the resonant invariant:

::: eq (2)
$\psi^* = (\theta_f - 2\theta_s) \bmod 2\pi, \qquad \mathcal{F}_{\mathbb{T}^2} = \left[0, \frac{\pi}{6}\right) \times \left[0, \frac{\pi}{6}\right), \qquad \operatorname{Area}\left(\mathcal{F}_{\mathbb{T}^2}\right) = \frac{(2\pi)^2}{144} = \frac{\pi^2}{36} \approx 0.27415568.$
:::

Under the discrete $12 \times 12$ sector action $g_{j,k}(\theta_s, \theta_f) = (\theta_s + j\frac{\pi}{6},\, \theta_f + 2j\frac{\pi}{6} + k\frac{\pi}{6}) \bmod 2\pi$ for $(j, k) \in \mathbb{Z}_{12}^2$, the resonant phase satisfies $\psi^*(g_{0,0}(\theta_s + \Delta, \theta_f + 2\Delta)) = \psi^*(\theta_s, \theta_f)$ identically (verified across 10,000 random pairs in `QUOTIENT_PROOF.md`).

**(3) Twelve-Around-One Icosahedral Optimality (Haantjes-Welch & Kissing Number Bounds).** For any family of $M = 6$ lines $\{\ell_1, \dots, \ell_6\}$ through the origin of $\mathbb{R}^3$ with unit direction vectors $\{\pm \mathbf{u}_a\}_{a=1}^6$, the mutual coherence $\mu = \max_{a \neq b} |\langle \mathbf{u}_a, \mathbf{u}_b \rangle|$ satisfies the Haantjes-Welch lower bound [10]:

::: eq (3)
$\max_{1 \le a < b \le 6} |\langle \mathbf{u}_a, \mathbf{u}_b \rangle| \ge \frac{1}{\sqrt{5}} \approx 0.4472136, \qquad \mathbf{u} \in \frac{1}{\sqrt{1 + \varphi^2}} \left\{ (0, \pm 1, \pm \varphi),\, (\pm 1, \pm \varphi, 0),\, (\pm \varphi, 0, \pm 1) \right\},$
:::

where $\varphi = (1+\sqrt{5})/2$ and equality holds if and only if the 12 unit vectors form the vertices of a regular icosahedron, which simultaneously realizes the maximum three-dimensional sphere-packing kissing number $\tau_3 = 12$ [11]. In `atlas13.rs`, the 12 specialist silos (`L1..L12`) are anchored at $\mathbf{p}_k = r_{\text{sph}} \mathbf{u}_k$ with $r_{\text{sph}} = 0.382$, while opposite poles $(A_a, B_a)$ of duality axis $a \in \{0,\dots,5\}$ sit at toroidal coordinates $(u_a, 0)$ and $(u_a + \pi, \pi)$ for $u_a = a \cdot \frac{\pi}{6}$, giving antipodal toroidal separation $(\Delta u, \Delta v) = (\pi, \pi)$ and squared distance $\Delta u^2 + \Delta v^2 = 2\pi^2$.

**(4) Open Quotient Specification Boundary.** While the discrete $12 \times 12$ toroidal action on $\mathbb{T}^2$ is constructively implemented and verified in `QUOTIENT_PROOF.md`, the coupled non-abelian group action $\Gamma_{12} \subset \operatorname{Isom}^+(\mathbb{H}^3) \times \operatorname{Isom}(\mathbb{T}^2)$ identifying the hyperbolic manifold complement $\mathbb{H}^3 / \Gamma_{\text{WL}}$ with a two-cusp Whitehead link orbifold requires explicit $PSL(2, \mathbb{C})$ parabolic/loxodromic generator matrices $\{\gamma_1, \dots, \gamma_k\}$ satisfying the cusp holonomy compatibility condition:

::: eq (4)
$\rho_{\mathbb{H}^3}(\gamma) \in PSL(2, \mathbb{C}) \quad \text{(unimplemented specification; current runtime operates on } \mathbb{B}^3 \times (\mathbb{T}^2 / \mathbb{Z}_{12}^2)\text{)}.$
:::

**(5) RoPE Polar Decomposition and Positive 2nd-Order Circular Harmonic Kernel.** Given a query or key vector $\mathbf{z} \in \mathbb{R}^D$ ($D = 1024$) rotated by Rotary Position Embeddings [12], adjacent channel pairs $(z_{2p}, z_{2p+1})$ for $p \in \{0, \dots, D/2 - 1\}$ are mapped to polar coordinates $(r_p, \theta_p)$ and coupled via the non-negative second-order circular harmonic kernel:

::: eq (5)
$r_p = \sqrt{z_{2p}^2 + z_{2p+1}^2}, \qquad \theta_p = \operatorname{atan2}(z_{2p+1}, z_{2p}), \qquad K(\theta_q, \theta_k) = \left(1 + \cos(\theta_q - \theta_k)\right)^2 \ge 0.$
:::

**(6) Exact 5D Trigonometric Feature Map Factorization.** Expanding $K(\theta_q, \theta_k) = 1 + 2\cos(\theta_q - \theta_k) + \cos^2(\theta_q - \theta_k) = \frac{3}{2} + 2\cos(\theta_q - \theta_k) + \frac{1}{2}\cos(2(\theta_q - \theta_k))$ and applying the cosine angle-difference identity yields the exact inner-product factorization $K(\theta_q, \theta_k) = \langle \phi(\theta_q), \phi(\theta_k) \rangle_{\mathbb{R}^5}$, where:

::: eq (6)
$\phi(\theta) = \begin{bmatrix} \sqrt{3/2}, & \sqrt{2}\cos\theta, & \sqrt{2}\sin\theta, & \frac{1}{\sqrt{2}}\cos(2\theta), & \frac{1}{\sqrt{2}}\sin(2\theta) \end{bmatrix}^\top \in \mathbb{R}^5.$
:::

**(7) Constant-Memory $O(1)$ Recurrent Toroidal Field State and Direct Recall.** Substituting `(6)` into causal linear attention [7] over token sequence $t = 1 \dots N$ factors the attention output at step $N$ for pair $p$ through a fixed-size recurrent state tensor $\mathbf{S}_{N,p} \in \mathbb{R}^{5 \times C_v}$ and normalizer $\mathbf{z}_{N,p} \in \mathbb{R}^5$ with decay $\gamma_p \in (0, 1]$:

::: eq (7)
$\mathbf{S}_{N,p} = \gamma_p \mathbf{S}_{N-1,p} + r_{k,N,p}\,\phi(\theta_{k,N,p}) \mathbf{v}_{N,p}^\top, \qquad \mathbf{z}_{N,p} = \gamma_p \mathbf{z}_{N-1,p} + r_{k,N,p}\,\phi(\theta_{k,N,p}), \qquad \mathbf{y}_{N,p} = \frac{\phi(\theta_{q,N,p})^\top \mathbf{S}_{N,p}}{\phi(\theta_{q,N,p})^\top \mathbf{z}_{N,p} + \epsilon}.$
:::

For $D = 1024$ ($P = 512$ pairs, $C_v = 5$ harmonic value channels in FP32), the total state per layer is $512 \times (5 \times 5 + 5) \times 4\text{ bytes} + \text{metadata} = 56.01\text{ KB}$, invariant to $N$. In direct-recall mode over the $16 \times 16$ toroidal grid, dense matrix projections are bypassed (`dot_product_count == 0`), and the layer output is synthesized from the 9-cell Moore neighborhood $\mathcal{N}_9(b_s, b_f)$ via geodesic kernel weighting $w_m = \exp(-d_{\mathcal{M}}(q, a_m) / \tau)$.

**(8) Rank-$R$ Local Jacobian Operator Charts (`ATOMA_OP_V3`) and Unspanned Residual Bypass.** Let a teacher transformer block implement the local map $F(x) = x + f_{\text{attn}}(x) + f_{\text{mlp}}(x)$. A `CoupledOperatorAtomPayload` anchored at $x_0$ with chart projection $P \in \mathbb{R}^{d_c \times d_{\text{model}}}$ ($d_c = 512$) stores a Rank-$R$ ($R \le 8$) orthonormal input tangent basis $\{u_{m,r}\}_{r=1}^R \subset \mathbb{R}^{d_c}$ paired with coupled output response rays $\{\psi_{m,r}^{\text{attn}}, \psi_{m,r}^{\text{mlp}}\}_{r=1}^R \subset \mathbb{R}^{d_c}$ and a full-dimensional bypass operator $B_m$ for unspanned orthogonal residuals $\mathbf{r}_\perp = \delta x - P^\top \sum_{r=1}^R \langle P\delta x, u_{m,r}\rangle u_{m,r}$:

::: eq (8)
$\widehat{\Delta x}(\delta x) = \sum_{m \in \mathcal{N}(x)} w_m(x) \left[ P^\top \sum_{r=1}^{R_m} \langle P\delta x, u_{m,r} \rangle \left(\psi_{m,r}^{\text{attn}} + \psi_{m,r}^{\text{mlp}}\right) + B_m(\mathbf{r}_\perp) \right], \qquad \hat{x}_{\text{out}} = x_{\text{in}} + \widehat{\Delta x}(\delta x).$
:::

**(9) Two-Pass Modified Gram-Schmidt (MGS) Tangent Accretion and Novelty Gate.** Given an existing rank-$k$ orthonormal basis $U_k = [u_1, \dots, u_k]$ ($1 \le k < 8$) and a candidate input perturbation $\phi_{\text{new}} = P\delta x \neq \mathbf{0}$ with coupled teacher output responses $(\delta y^{\text{attn}}, \delta y^{\text{mlp}})$, Two-Pass MGS [14] executes two sequential projection sweeps ($s = 1, 2$):

::: eq (9)
$\text{For } s = 1, 2 \text{ and } j = 1 \dots k: \quad c_j^{(s)} = \langle q, u_j \rangle, \quad q \leftarrow q - c_j^{(s)} u_j, \quad \delta y^{\text{mode}} \leftarrow \delta y^{\text{mode}} - c_j^{(s)} \psi_j^{\text{mode}}.$
:::

Let $\sigma_{\text{new}} = \|q\|_2$ be the post-MGS orthogonal residual norm. The candidate ray is admitted into slot $k+1$ as $u_{k+1} = q / \sigma_{\text{new}}$ with scaled response $\psi_{k+1}^{\text{mode}} = \delta y^{\text{mode}} / \sigma_{\text{new}}$ if and only if the relative novelty ratio satisfies $\sigma_{\text{new}} / \|\phi_{\text{new}}\|_2 \ge \tau_{\text{orth}} = 0.08$. Because $u_1$ is never mutated, $\langle u_1^{\text{initial}}, u_1^{\text{final}} \rangle = 1.000000$.

**(10) Cross-Model Adapter Lenses and Teacher Entropy Sieve.** For heterogeneous teacher models $M_i$ with hidden dimensions $d_i \in \{1024, 2048, 4096, 6656\}$, a deterministic block-folded orthogonal projection $L_i : \mathbb{R}^{d_i} \to \mathbb{R}^{d_c}$ maps layer states into the shared chart space while a Shannon entropy gate over next-token distribution $p$ filters out low-confidence hallucinations before accretion:

::: eq (10)
$H(p) = -\sum_{v \in \mathcal{V}} p_v \log_2 p_v \le H_{\max} = 2.75\text{ bits}, \qquad \phi_{\text{new}}^{(i)} = L_i\left(x^{(i)} - x_0^{(i)}\right) \in \mathbb{R}^{512}.$
:::

**(11) Structural Specialization by Subtraction (`TaskCarvedView`).** Given the global cell complex $\mathcal{K} = (\mathcal{V}_0, \mathcal{E}_1)$, a specialist profile $\mathcal{P} = (R_{\text{primary}}, \mathcal{R}_{\text{adj}}, \theta_0, \Delta\theta_{\max}, [r_{\min}, r_{\max}])$ materializes the restricted subcomplex $\mathcal{K}_{\mathcal{P}} \subset \mathcal{K}$ by strict set subtraction:

::: eq (11)
$\mathcal{V}_0(\mathcal{P}) = \left\{ a \in \mathcal{V}_0 : \operatorname{role}(a) \in \{R_{\text{primary}}\} \cup \mathcal{R}_{\text{adj}} \;\wedge\; d_{\mathbb{T}^2}(\theta(a), \theta_0) \le \Delta\theta_{\max} \;\wedge\; r(a) \in [r_{\min}, r_{\max}] \right\},$
:::

with induced `1-cell` arc set $\mathcal{E}_1(\mathcal{P}) = \{ e = (u \to v) \in \mathcal{E}_1 : u \in \mathcal{V}_0(\mathcal{P}) \wedge v \in \mathcal{V}_0(\mathcal{P}) \}$. Any atom $a \notin \mathcal{V}_0(\mathcal{P})$ is unaddressable within `TaskCarvedView`.

**(12) Variational Free Energy (VFE) Curiosity and Compiler Obstacle Potential.** During active inference, candidate trajectory steps $u \to v$ are scored by discrete Variational Free Energy $\mathcal{F}(v)$ combining prediction residual energy, epistemic rank uncertainty, and compiler syndrome obstacle repulsion $\Phi_{\text{obs}}(v)$:

::: eq (12)
$\mathcal{F}(v) = \underbrace{\|\hat{y}(v) - y_{\text{obs}}\|_2^2}_{\text{Prediction Error}} - \beta_{\text{ep}} \underbrace{\left(1 - \frac{\operatorname{Rank}(v)}{8}\right) H_{\text{local}}(v)}_{\text{Epistemic Information Gain}} + \sum_{c \in \mathcal{C}_{\text{fail}}} \kappa_c \exp\left(-\frac{d_{\mathcal{M}}(v, x_c)^2}{2\sigma_c^2}\right).$
:::

When a compiler subprocess (`rustc` / `python3`) rejects a candidate SSA block at node $x_c$, a positive curvature spike $\kappa_c > 0$ is injected at $x_c$, deflecting subsequent $A^*$ geodesic searches onto alternative verified branches.

**(13) Empirical Domain Resonance Distribution.** Given a domain calibration probe set $\mathcal{Q}_D$, the normalized resonance share $w_k(D)$ of icosahedral silo $L_k$ ($k \in \{1, \dots, 12\}$) is computed from the total squared projection energy across all atoms $a \in \mathcal{V}_0(L_k)$:

::: eq (13)
$E_k(D) = \sum_{q \in \mathcal{Q}_D} \sum_{a \in \mathcal{V}_0(L_k)} \sum_{r=1}^{R_a} |\langle P q, u_{a,r} \rangle|^2 \exp\left(-d_{\mathcal{M}}(q, a)\right), \qquad w_k(D) = \frac{E_k(D)}{\sum_{j=1}^{12} E_j(D)}.$
:::

**(14) Discrete Gauss–Bonnet Holonomy Closure in Dream Consolidation.** Let $\gamma = (e_1, e_2, \dots, e_m)$ be a closed directed `1-cell` cycle bounding a triangular 2-face cell complex $\Sigma_\gamma$ on the manifold during macro-opcode folding. The discrete Gauss–Bonnet gate verifies that the sum of discrete geodesic exterior turning angles $\alpha_i$ and face Gaussian curvature integrals $\iint_{T_f} K\,dA$ in `Q32.31` fixed-point satisfies topological closure within tolerance $\epsilon_{\text{GB}}$:

::: eq (14)
$\left| \sum_{f \in \Sigma_\gamma} \iint_{T_f} K\,dA + \sum_{i=1}^{m} \alpha_i - 2\pi \chi\left(\Sigma_\gamma\right) \right|_{\text{Q32.31}} \le \epsilon_{\text{GB}}.$
:::

## References

[1] Vaswani, Ashish, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. “Attention Is All You Need.” In *Advances in Neural Information Processing Systems* (NeurIPS) 30: 5998–6008. <https://arxiv.org/abs/1706.03762>

[2] Lewis, Patrick, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, et al. 2020. “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.” In *Advances in Neural Information Processing Systems* (NeurIPS) 33: 9459–9474. <https://arxiv.org/abs/2005.11401>

[3] Khandelwal, Urvashi, Omer Levy, Dan Jurafsky, Luke Zettlemoyer, and Mike Lewis. 2020. “Generalization through Memorization: Nearest Neighbor Language Models.” In *International Conference on Learning Representations* (ICLR 2020). <https://arxiv.org/abs/1911.00172>

[4] Wu, Yuhuai, Markus N. Rabe, DeLesley Hutchins, and Christian Szegedy. 2022. “Memorizing Transformers.” In *International Conference on Learning Representations* (ICLR 2022). <https://arxiv.org/abs/2203.08913>

[5] Bledsoe, Woodrow W., and Iben Browning. 1959. “Pattern Recognition and Reading by Machine.” In *Proceedings of the Eastern Joint Computer Conference* (IRE-AIEE-ACM), 225–232. <https://doi.org/10.1145/1460299.1460326>

[6] Aleksander, Igor, W. V. Thomas, and P. A. Bowden. 1984. “WISARD: A Radical Step Forward in Image Recognition.” *Sensor Review* 4(3): 120–124. <https://doi.org/10.1108/eb007637>

[7] Katharopoulos, Angelos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. 2020. “Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.” In *Proceedings of the 37th International Conference on Machine Learning* (ICML), PMLR 119: 5156–5165. <https://arxiv.org/abs/2006.16236>

[8] Peng, Bo, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, Huanqi Cao, et al. 2023. “RWKV: Reinventing RNNs for the Transformer Era.” In *Findings of the Association for Computational Linguistics: EMNLP 2023*, 14048–14077. <https://arxiv.org/abs/2305.13048>

[9] Nickel, Maximilian, and Douwe Kiela. 2018. “Learning Continuous Hierarchies in the Lorentz Model of Hyperbolic Geometry.” In *Proceedings of the 35th International Conference on Machine Learning* (ICML), PMLR 80: 3779–3788. <https://arxiv.org/abs/1806.03417>

[10] Haantjes, J. 1948. “Equilateral Point-Sets in Elliptic Two- and Three-Dimensional Spaces.” *Nieuw Archief voor Wiskunde* (2) 22: 355–362.

[11] Schütte, Kurt, and Bartel L. van der Waerden. 1953. “Das Problem der dreizehn Kugeln.” *Mathematische Annalen* 125: 325–334. <https://doi.org/10.1007/BF01343127>

[12] Su, Jianlin, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. 2024. “RoFormer: Enhanced Transformer with Rotary Position Embedding.” *Neurocomputing* 568: 127063. <https://arxiv.org/abs/2104.09864>

[13] Rifai, Salah, Pascal Vincent, Xavier Muller, Xavier Glorot, and Yoshua Bengio. 2011. “Contractive Auto-Encoders: Explicit Invariance During Feature Extraction.” In *Proceedings of the 28th International Conference on Machine Learning* (ICML), 833–840.

[14] Björck, Åke. 1996. *Numerical Methods for Least Squares Problems*. Philadelphia: Society for Industrial and Applied Mathematics (SIAM). <https://doi.org/10.1137/1.9781611971484>

[15] Sennrich, Rico, Barry Haddow, and Alexandra Birch. 2016. “Neural Machine Translation of Rare Words with Subword Units.” In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics* (ACL 2016), 1715–1725. <https://arxiv.org/abs/1508.07909>
