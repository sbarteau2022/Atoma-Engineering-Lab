/* Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_abi.h.
 * Intake IR-A-ENG-01 (ONE_MIND.md 4.6). ABI v3 is unchanged; additions are marked below. */
/*
 * rt_abi.h — the only contract between the Rust/tokio scheduler and the C++
 * execution engine (docs/RUNTIME_SPLIT_DESIGN.md). Evidence label: PROPOSED.
 *
 * Rules every implementation must keep:
 *  - Plain C. Fixed-width integers only. No implicit padding: every struct size
 *    is pinned below and mirrored by static assertions in src/rt/abi.rs.
 *  - Rust owns scheduling and page *policy*; C++ owns every GPU byte. C++ sees
 *    page and snapshot references only, never policy state.
 *  - rt_submit copies the plan; caller buffers are reusable on return.
 *  - A reference with a stale generation is rejected (RT_STALE_REF), never read.
 *    Generation 0 is never valid.
 *  - Pages and snapshots named by an in-flight plan are pinned; freeing,
 *    spilling, or copying from or into them returns RT_BUSY.
 *  - ABI v1 executors may reject draft_count > 0 with RT_UNSUPPORTED; the
 *    validator still checks draft bounds.
 *
 * Settled rules (ABI v1, enforced identically by the C++ validator and the
 * Rust plan builder):
 *  - context_len + query_len must fit in u32 (positions are u32).
 *  - Tokens and draft tokens must be < vocab_size. At most kMaxDrafts per
 *    sequence, so at most kMaxSeqsPerPlan * kMaxDrafts draft tokens per plan.
 *  - Written-page conflicts and snapshot_out uniqueness/aliasing compare slot
 *    *index*, not (index, generation). Two sequences never share block-table
 *    *ranges*; they may share read-only page refs.
 *  - A "none" snapshot ref is {index 0, generation 0}.
 *  - Greedy sampling ignores temperature/top_p/top_k. Seeded sampling needs a
 *    finite temperature > 0 and 0 < top_p <= 1 (top_p == 1 means no filter).
 *  - A plan with seq_count == 0 is valid and completes with no outputs.
 *
 * Completion and collect semantics:
 *  - The engine marks a ticket done before it fires rt_complete_fn, so
 *    rt_collect from any thread after the callback never sees RT_NOT_READY.
 *  - A plan that failed still completes: rt_collect returns RT_OK, consumes
 *    the ticket, and reports the failure in out->status (the first failing
 *    sequence's status in plan order; per-sequence statuses in out->seqs).
 *  - A capacity error (RT_INVALID_ARGUMENT) does not consume the ticket.
 *  - logits_capacity and logits_count are counted in floats; each sequence
 *    with emit_logits contributes exactly vocab_size floats (vocab_size +
 *    hidden_size when it is 2, vocab_size + (1 + 2 * layer_count) *
 *    hidden_size when it is 3), in plan order;
 *    with drafts, (1 + draft_count) * vocab_size, one row a position, the
 *    rows after the first rejected draft included.
 *  - in_flight counts a ticket from submit until it is collected.
 *  - rt_complete_fn runs on the engine's completion thread. It must not block
 *    and must not call any rt_* function. It only signals the waiting task.
 *    (One Mind addition: which thread that is, is the completion mode; see
 *    rt_engine_completion_set below. The default is the v3 behaviour.)
 *  - Every function that takes rt_error* accepts NULL. On failure, status is
 *    also written to err->status and a NUL-terminated message to err->message.
 */
#ifndef RT_ABI_H
#define RT_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 4 since packet FX-5a (ONE_MIND.md 3.4.5.5): rt_mlx_settings gained `math`
 * and `reserved` (32 -> 40 bytes), because RT_MATH_FIXED sizes the pools and
 * must be known when the engine is created. Every other struct is the v3
 * one; the "stays 3" notes below were true when written. */
#define RT_ABI_VERSION 4u

/* Status codes (int32_t). */
#define RT_OK 0
#define RT_INVALID_ARGUMENT 1
#define RT_STALE_REF 2
#define RT_OUT_OF_PAGES 3
#define RT_BUSY 4
#define RT_NOT_READY 5
#define RT_UNSUPPORTED 6
#define RT_INTERNAL 7
#define RT_SHUTDOWN 8
#define RT_UNKNOWN_TICKET 9

/* Layer kinds (mixer), discovered from the checkpoint config by Rust. */
#define RT_LAYER_FULL_ATTENTION 1u
#define RT_LAYER_GATED_DELTA 2u        /* linear-attention recurrence: state, no KV pages */
#define RT_LAYER_SLIDING_ATTENTION 3u
#define RT_LAYER_MAMBA2 4u             /* selective SSM: state, no KV pages */
#define RT_LAYER_MLP_ONLY 5u           /* no mixer */

#define RT_MLP_DENSE 1u
#define RT_MLP_MOE 2u
#define RT_MLP_NONE 3u                 /* mixer-only block */

/* Per-layer position schemes (attention kinds only). */
#define RT_POS_NONE 0u                 /* NoPE */
#define RT_POS_ROPE 1u
#define RT_POS_TPPE 2u                 /* toroidal phase positional encoder; needs model.tppe */

#define RT_ROPE_HALF_SPLIT 1u          /* pair i = (i, i + rope_split) */
#define RT_ROPE_INTERLEAVED 2u         /* pair i = (2i, 2i + 1); rope_split must be 0 */

#define RT_TPPE_MULTISCALE_SPIRAL_V3 1u
#define RT_TPPE_TWO_ANGLE_V2 2u
#define RT_TPPE_LINEAR_LOG_V1 1u
#define RT_TPPE_LOG_V1 2u

#define RT_DTYPE_F32 1u
#define RT_DTYPE_BF16 2u
#define RT_DTYPE_F16 3u

#define RT_EXECUTOR_REFERENCE 1u /* deterministic CPU toy model; tests only */
#define RT_EXECUTOR_MLX 2u       /* MLX/Metal; not implemented in the first draft */

/* Determinism modes (bitmask in caps, single value in a plan). */
#define RT_MODE_DETERMINISTIC 1u
#define RT_MODE_FAST 2u

#define RT_SAMPLE_GREEDY 0u
#define RT_SAMPLE_SEEDED 1u

typedef struct rt_engine rt_engine; /* opaque */

typedef struct rt_error {
    int32_t status;
    char message[256];
} rt_error; /* 260 bytes */

/*
 * ABI v2: all attention/position geometry is per layer (docs/RT_ABI_V2_DESIGN.md).
 * Attention kinds (FULL, SLIDING): q_heads, kv_heads, head_dim > 0,
 *   q_heads % kv_heads == 0, attn_scale finite > 0, window > 0 iff SLIDING,
 *   state_bytes == 0. Position NONE: every rope_* field 0. ROPE/TPPE:
 *   rope_dims even and > 0; HALF_SPLIT: rope_split >= rope_dims/2 and
 *   rope_split + rope_dims/2 <= head_dim; INTERLEAVED: rope_split == 0 and
 *   rope_dims <= head_dim; rope_freq_dims > 0; ROPE needs rope_theta finite > 0.
 *   kv_source == -1, or the index of an earlier attention layer with
 *   kv_source == -1 and the same kind, window, kv_heads and head_dim (that
 *   layer's pages are read; this layer writes none).
 * GATED_DELTA / MAMBA2: state_bytes > 0 and a multiple of 4; every attention
 *   and rope field 0; kv_source == -1.
 * MLP_ONLY: mlp_kind DENSE or MOE; every other field 0; kv_source == -1.
 */
typedef struct rt_layer_desc {
    uint32_t kind;            /* RT_LAYER_* */
    uint32_t mlp_kind;        /* RT_MLP_* */
    uint32_t window;          /* sliding window in tokens; 0 otherwise */
    uint32_t position_scheme; /* RT_POS_* */
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t rope_dims;       /* rotated dims (even) */
    uint32_t rope_split;      /* HALF_SPLIT pair offset */
    uint32_t rope_freq_dims;  /* angle = pos * theta^(-2i / rope_freq_dims) */
    uint32_t rope_layout;     /* RT_ROPE_* */
    int32_t kv_source;        /* -1 or an earlier attention layer index */
    float rope_theta;
    float attn_scale;
    uint64_t state_bytes;     /* recurrent state per sequence (GATED_DELTA, MAMBA2) */
} rt_layer_desc; /* 64 bytes */

/* TPPE configuration shared by every RT_POS_TPPE layer (spec: hackathon repo
 * MasterDesignDocument/C06-Frontier-Push/TorodialPhasePositionalEncoder-Spec.md,
 * radial ruling C12-Server-Inference-Engine/TPPE-RADIUS-RULING.md). One step
 * of the phase recurrence per absolute position, from the origin. */
typedef struct rt_tppe_desc {
    uint32_t arm;        /* RT_TPPE_MULTISCALE_SPIRAL_V3 / RT_TPPE_TWO_ANGLE_V2 */
    uint32_t radial_law; /* RT_TPPE_LINEAR_LOG_V1 / RT_TPPE_LOG_V1 */
    double omega_fast;
    double omega_slow;
    double coupling_fast;
    double coupling_slow;
    double drive_fast;   /* constant per-position drives (positional-only TPPE) */
    double drive_slow;
    double radial_start; /* hyperbolic radius u at the origin, >= 0 */
    double radial_span;  /* > 0 */
    double radial_gain;  /* rotated components scaled by 1 + radial_gain * rho, >= 0 */
    double multiscale_base; /* > 1 */
} rt_tppe_desc; /* 88 bytes */

#define RT_INJECT_INPUT 0u
#define RT_INJECT_AFTER_LAYER 1u

typedef struct rt_injection {
    uint32_t site;     /* RT_INJECT_* */
    uint32_t layer;    /* target layer index for RT_INJECT_AFTER_LAYER; 0 for RT_INJECT_INPUT */
    uint32_t level;    /* feature level < feature_levels */
    uint32_t reserved; /* must be 0 */
} rt_injection; /* 16 bytes */

typedef struct rt_model_desc {
    uint32_t abi_version; /* RT_ABI_VERSION */
    uint32_t layer_count;
    const rt_layer_desc* layers; /* layer_count entries */
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint64_t recurrent_state_bytes; /* == sum of layers[i].state_bytes */
    uint32_t dtype;                 /* RT_DTYPE_* for KV pages */
    uint32_t reserved0;             /* must be 0 */
    const char* weights_manifest;   /* NUL-terminated path; NULL for the reference executor */
    const rt_tppe_desc* tppe;       /* required iff some layer uses RT_POS_TPPE, else NULL */
    uint8_t weights_sha256[32];
    const rt_injection* injections; /* injection_count entries (ABI v3) */
    uint32_t injection_count;
    uint32_t feature_levels;        /* 0 = text-only; > 0 enables continuous feature injections */
} rt_model_desc; /* 104 bytes */

typedef struct rt_pool_desc {
    uint32_t page_tokens;     /* tokens per KV page; power of two, >= 1 */
    uint32_t page_count;      /* device-resident pages */
    uint32_t host_page_count; /* host spill slots */
    uint32_t snapshot_count;  /* recurrent-state snapshot slots */
    uint32_t max_in_flight;   /* 1..3; default 2 */
    uint32_t executor;        /* RT_EXECUTOR_* */
} rt_pool_desc; /* 24 bytes */

typedef struct rt_engine_caps {
    uint32_t abi_version;
    uint32_t layer_count;
    uint32_t attention_layers;
    uint32_t recurrent_layers;
    uint32_t max_kv_heads;      /* max over attention layers */
    uint32_t max_head_dim;      /* max over attention layers */
    uint32_t page_tokens;
    uint32_t page_count;
    uint32_t snapshot_count;
    uint32_t determinism_modes; /* bitmask of RT_MODE_* */
    uint32_t max_in_flight;
    uint32_t executor;
    uint64_t page_bytes;     /* K+V bytes for one page across all attention layers, in page_dtype */
    uint64_t snapshot_bytes; /* bytes for one recurrent snapshot, in snapshot_dtype */
    uint32_t page_dtype;     /* RT_DTYPE_* of the pool's KV elements (RT_DTYPE_BF16 or RT_DTYPE_F32); B1, additive */
    uint32_t snapshot_dtype; /* RT_DTYPE_* of the pool's recurrent-state elements; B1, additive */
} rt_engine_caps; /* 72 bytes */

typedef struct rt_page_ref {
    uint32_t index;
    uint32_t generation; /* 0 = invalid */
} rt_page_ref; /* 8 bytes */

typedef struct rt_snapshot_ref {
    uint32_t index;
    uint32_t generation; /* 0 = none */
} rt_snapshot_ref; /* 8 bytes */

typedef struct rt_host_ref {
    uint32_t slot;
    uint32_t generation;
} rt_host_ref; /* 8 bytes */

typedef struct rt_embed_ref {
    uint32_t index;
    uint32_t generation; /* 0 = invalid */
} rt_embed_ref; /* 8 bytes */

/* Continuous input rows for part of a query. Part of the plan's layout only: a plan holds none. */
typedef struct rt_embed_span {
    uint32_t query_offset; /* first query row, 0-based within this step's query */
    uint32_t rows;         /* rows taken from the embed buffer instead of token_table */
    rt_embed_ref embed;    /* live, pinned for the step */
    uint32_t embed_row;    /* first row inside the embed slot */
    uint32_t reserved;     /* must be 0 */
} rt_embed_span; /* 24 bytes */

typedef struct rt_sample_spec {
    uint32_t kind; /* RT_SAMPLE_* */
    float temperature;
    float top_p;
    uint32_t top_k;
    uint64_t seed; /* used only by RT_SAMPLE_SEEDED */
} rt_sample_spec; /* 24 bytes */

/*
 * One sequence's work in a step. Its query tokens are
 * plan.tokens[plan.cu_seqlens[i] .. plan.cu_seqlens[i+1]).
 * Invariants checked by the C++ validator:
 *   query_len == cu_seqlens[i+1] - cu_seqlens[i] >= 1
 *   first_position == context_len (exact-prefix identity; no relocation)
 *   block_count == ceil((context_len + query_len) / page_tokens)
 *   snapshot_in.generation == 0  iff  context_len == 0  (when recurrent layers exist)
 *   snapshot_out.generation != 0 when recurrent layers exist
 *   draft_count <= 16; drafts lie inside plan.draft_tokens
 *   seq_id unique within the plan; block-table pages not shared by two
 *   sequences unless both only read them (context-only pages)
 * Write rule (every executor; not checked by the validator): a step writes K/V
 * only at positions [context_len, context_len + query_len + draft_count) of each
 * sequence, so only the pages holding those positions, and no other page.
 */
/*
 * One Mind addition (packet ASYNC-1, ONE_MIND.md §3.4.3, 2026-12-18): the
 * token relay of the depth-2 step loop (S2, SV-4). A sequence with
 * RT_SEQ_RELAY in `flags` names its one query token as "the token this
 * engine sampled for the same seq_id in the step it ran immediately before
 * this one". Its slot in plan.tokens must be 0 (a placeholder), query_len 1,
 * draft_count 0, context_len > 0. When the step starts, the
 * engine takes the token from the previous step's output, requires that step
 * to have ended the sequence at exactly this context_len with status RT_OK,
 * writes it into its copy of the plan and clears the flag. The receipt hashes
 * that resolved plan, so a relayed step and the same step planned with the
 * token in hand have the same receipt. A relay that cannot be resolved fails
 * that sequence alone (RT_INVALID_ARGUMENT, with the reason); its row is
 * computed on the placeholder into its own pages and discarded, and the
 * sequence is ending. No other flag bit exists. Added without a struct
 * change, so RT_ABI_VERSION stays 3.
 */
#define RT_SEQ_RELAY 1u

typedef struct rt_seq_plan {
    uint64_t seq_id;
    uint32_t query_len;
    uint32_t context_len;
    uint32_t first_position;
    uint32_t block_offset; /* into plan.block_table */
    uint32_t block_count;
    uint32_t flags;        /* 0, or RT_SEQ_RELAY (One Mind addition) */
    rt_snapshot_ref snapshot_in;
    rt_snapshot_ref snapshot_out;
    rt_sample_spec sample;
    uint32_t draft_offset; /* into plan.draft_tokens */
    uint32_t draft_count;
    uint32_t emit_logits;  /* 0, 1, 2 or 3. 1: copy final-row logits (with drafts, every row's) into the result.
                              2 (One Mind addition): the final-row logits followed by that row's hidden state
                              after the final norm, widened to float32: vocab_size + hidden_size floats. Refused
                              with drafts and with RT_SEQ_RELAY.
                              3 (One Mind addition, packet TC-1): what 2 returns, then for each layer in order the
                              final row's feed-forward input (after the post-attention norm) and output (before
                              the residual add), float32: vocab_size + (1 + 2 * layer_count) * hidden_size
                              floats. Refused as 2 is, and for a model with a layer whose feed-forward is not
                              dense. */
    uint32_t reserved;     /* must be 0 */
    uint32_t embed_offset; /* must be 0 */
    uint32_t embed_count;  /* must be 0 */
} rt_seq_plan; /* 96 bytes */

typedef struct rt_step_plan {
    uint32_t abi_version;
    uint32_t mode; /* exactly one RT_MODE_* */
    uint64_t plan_id;
    const rt_seq_plan* seqs;
    uint32_t seq_count;
    uint32_t token_count; /* == cu_seqlens[seq_count] */
    const uint32_t* tokens;
    const uint32_t* cu_seqlens; /* seq_count + 1 entries, cu_seqlens[0] == 0, non-decreasing */
    const rt_page_ref* block_table;
    uint32_t block_table_len;
    uint32_t draft_token_count;
    const uint32_t* draft_tokens;
    const rt_embed_span* embed_spans; /* not read */
    uint32_t embed_span_count; /* must be 0 */
    uint32_t reserved_v3;             /* must be 0 */
} rt_step_plan; /* 88 bytes */

typedef struct rt_seq_result {
    uint64_t seq_id;
    uint32_t token_offset; /* into result.tokens */
    uint32_t token_count;  /* accepted drafts + 1 */
    uint32_t accepted_drafts;
    int32_t status;        /* RT_* for this sequence */
    rt_snapshot_ref snapshot_out;
} rt_seq_result; /* 32 bytes */

/* Caller provides every buffer; rt_collect fills them. */
typedef struct rt_step_result {
    uint64_t plan_id;
    int32_t status;
    uint32_t seq_count;
    rt_seq_result* seqs;
    uint32_t seq_capacity;
    uint32_t token_capacity;
    uint32_t* tokens;
    uint32_t token_count;
    uint32_t reserved;
    float* logits; /* optional; NULL when no sequence set emit_logits */
    uint64_t logits_capacity;
    uint64_t logits_count;
    uint64_t encode_ns;
    uint64_t gpu_ns;
    /* SHA-256 over: ABI version, weights_sha256, canonical plan bytes,
       input page/snapshot generations, output tokens. */
    uint8_t receipt_sha256[32];
} rt_step_result; /* 120 bytes */

typedef struct rt_engine_stats {
    uint32_t in_flight;
    uint32_t pages_free;
    uint32_t pages_used;
    uint32_t pages_pinned;
    uint32_t host_slots_free;
    uint32_t snapshots_free;
    uint64_t submitted;
    uint64_t completed;
    uint64_t rejected;
} rt_engine_stats; /* 48 bytes */

typedef void (*rt_complete_fn)(void* ctx, uint64_t ticket);

uint32_t rt_abi_version(void);
const char* rt_version(void);

rt_engine* rt_engine_create(const rt_model_desc* model, const rt_pool_desc* pool,
                            rt_complete_fn on_complete, void* ctx, rt_error* err);
/* Drains in-flight work. Uncollected tickets are dropped. Safe on NULL. */
void rt_engine_destroy(rt_engine* engine);
int32_t rt_engine_describe(const rt_engine* engine, rt_engine_caps* out, rt_error* err);
int32_t rt_engine_stats_get(const rt_engine* engine, rt_engine_stats* out, rt_error* err);

/* RT_BUSY when max_in_flight plans are already in flight. */
int32_t rt_submit(rt_engine* engine, const rt_step_plan* plan, uint64_t* ticket, rt_error* err);
/* RT_NOT_READY before completion. A successful collect consumes the ticket. */
int32_t rt_collect(rt_engine* engine, uint64_t ticket, rt_step_result* out, rt_error* err);

int32_t rt_page_alloc(rt_engine* engine, uint32_t count, rt_page_ref* out, rt_error* err);
int32_t rt_page_free(rt_engine* engine, const rt_page_ref* pages, uint32_t count, rt_error* err);
/* Copy-on-write support: dst must be allocated and unpinned. */
int32_t rt_page_copy(rt_engine* engine, rt_page_ref src, rt_page_ref dst, rt_error* err);
/* Moves a page to a host slot; the device ref becomes stale. */
int32_t rt_page_spill(rt_engine* engine, rt_page_ref page, rt_host_ref* out, rt_error* err);
/* Moves a host slot back to a fresh device page; the host ref becomes stale. */
int32_t rt_page_restore(rt_engine* engine, rt_host_ref host, rt_page_ref* out, rt_error* err);

int32_t rt_snapshot_alloc(rt_engine* engine, uint32_t count, rt_snapshot_ref* out, rt_error* err);
int32_t rt_snapshot_free(rt_engine* engine, const rt_snapshot_ref* snaps, uint32_t count, rt_error* err);

/* ---- State export/import (ABI v2, additive; stores slice 1) -------------
 * Byte-exact copies of one page or one snapshot in the engine's own float32
 * layout, so the host can persist them (SurrealDB transformer_kv_page) and
 * write them back after a restart.
 *
 * Page layout: KV slot s (one per KV-owning attention layer, in model-layer
 * order; KV-sharing layers own no slot) starts at float slot.base_float.
 * Inside a slot, element (kv, t, h, d) with kv in {0 = K, 1 = V}, t the token
 * slot in the page, h the KV head and d the head-dim index is at
 *   base_float + ((kv * page_tokens + t) * kv_heads + h) * head_dim + d.
 * Snapshot layout: opaque to the host; persisted and restored whole.
 *
 * `floats` must equal the element count: caps.page_bytes / sizeof(caps.page_dtype) (pages) or
 * caps.snapshot_bytes / sizeof(caps.snapshot_dtype) (snapshots), else RT_INVALID_ARGUMENT. The ref must be live (RT_STALE_REF)
 * and unpinned (RT_BUSY): a pinned ref may be written by an in-flight plan.
 * Neither call changes a generation. */
typedef struct rt_kv_slot_desc {
    uint64_t base_float;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t model_layer; /* the layer that owns (writes) this slot */
    uint32_t reserved0;
} rt_kv_slot_desc; /* 24 bytes */

uint32_t rt_kv_slot_count(const rt_engine* engine);
int32_t rt_kv_slot_get(const rt_engine* engine, uint32_t index, rt_kv_slot_desc* out, rt_error* err);
int32_t rt_page_read(rt_engine* engine, rt_page_ref page, float* out, uint64_t floats, rt_error* err);
int32_t rt_page_write(rt_engine* engine, rt_page_ref page, const float* in, uint64_t floats, rt_error* err);
int32_t rt_snapshot_read(rt_engine* engine, rt_snapshot_ref snap, float* out, uint64_t floats, rt_error* err);
int32_t rt_snapshot_write(rt_engine* engine, rt_snapshot_ref snap, const float* in, uint64_t floats, rt_error* err);

/* Native-dtype copies (B1 SSD KV tier, additive): the pool's own bytes, no conversion. `bytes` must equal
 * caps.page_bytes (pages) or caps.snapshot_bytes (snapshots), i.e. elements x sizeof(caps.page_dtype /
 * caps.snapshot_dtype). Same liveness / unpinned rules as the float calls. */
int32_t rt_page_read_raw(rt_engine* engine, rt_page_ref page, void* out, uint64_t bytes, rt_error* err);
/* Packet STATE-ADD, ONE_MIND.md 8.4.25. The bytes one token adds to a page: its K and then its V of every KV slot, in
 * slot order. rt_page_row_bytes is how many, 0 when the engine does not say (NULL, or RT_MATH_FIXED, whose rows are
 * laid out otherwise). rt_page_row copies those of token slot `row` out of the live page, under rt_page_read_raw's
 * rules, or, with `copy` not NULL, out of a copy of a whole page that the caller holds; `page` is then not read. `bytes`
 * must equal rt_page_row_bytes, and `row` be less than caps.page_tokens. Added without a struct change. */
uint64_t rt_page_row_bytes(const rt_engine* engine);
int32_t rt_page_row(rt_engine* engine, rt_page_ref page, const void* copy, uint32_t row, void* out, uint64_t bytes,
                    rt_error* err);
int32_t rt_page_write_raw(rt_engine* engine, rt_page_ref page, const void* in, uint64_t bytes, rt_error* err);
int32_t rt_snapshot_read_raw(rt_engine* engine, rt_snapshot_ref snap, void* out, uint64_t bytes, rt_error* err);
int32_t rt_snapshot_write_raw(rt_engine* engine, rt_snapshot_ref snap, const void* in, uint64_t bytes, rt_error* err);

/* ---- Real weights (ABI v2, additive; docs/RT_MOE_E2E_DESIGN.md) ---------
 * Typed per-model facts a real-weight executor needs beyond rt_layer_desc.
 * Rust discovery fills them from config.json and the safetensors index; the
 * engine never parses JSON. Every pointer is read during
 * rt_engine_create_mlx only (strings and arrays are copied).
 *
 * tensor_naming RT_TENSORS_SAFETENSORS_V1: standard HuggingFace/Safetensors
 * hybrid-MoE tensor layout under `prefix` (e.g. "language_model."):
 * model.embed_tokens, model.layers.N.{input_layernorm,
 * post_attention_layernorm, self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm,
 * linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,conv1d,dt_bias,A_log,
 * norm,out_proj}, mlp.{gate,switch_mlp.{gate,up,down}_proj,
 * shared_expert.{gate,up,down}_proj,shared_expert_gate}}, model.norm, lm_head.
 * Quantized linears are affine: .weight .scales .biases.
 * Rules: quant bits in {2,3,4,5,6,8}, group in {32,64,128}; every geometry
 * field > 0 when the corresponding layer kind / mlp kind is present. */
#define RT_TENSORS_SAFETENSORS_V1 1u

typedef struct rt_quant_rule {
    const char* module; /* full module path without .weight, e.g. "language_model.model.layers.0.mlp.gate" */
    uint32_t group_size;
    uint32_t bits;
} rt_quant_rule; /* 16 bytes */

typedef struct rt_weights_desc {
    uint32_t abi_version;      /* RT_ABI_VERSION */
    uint32_t tensor_naming;    /* RT_TENSORS_* */
    uint32_t shard_count;
    uint32_t quant_rule_count;
    const char* const* shards; /* shard_count absolute .safetensors paths */
    const rt_quant_rule* quant_rules;
    const char* prefix;        /* tensor-name prefix, e.g. "language_model." */
    uint32_t quant_group_size; /* default for modules without a rule */
    uint32_t quant_bits;
    float norm_eps;
    uint32_t attn_output_gate; /* 0/1: q_proj also yields a per-head sigmoid gate */
    uint32_t attn_qk_norm;     /* 0/1: RMSNorm on q and k per head */
    uint32_t moe_experts;
    uint32_t moe_top_k;
    uint32_t moe_intermediate;
    uint32_t moe_shared_intermediate; /* 0 = no shared expert */
    uint32_t moe_norm_topk_prob;      /* 0/1 */
    uint32_t gd_key_heads;
    uint32_t gd_value_heads;
    uint32_t gd_key_dim;
    uint32_t gd_value_dim;
    uint32_t gd_conv_kernel;
    uint32_t tie_embeddings;          /* 0/1 */
} rt_weights_desc; /* 104 bytes */

/* Real weights are opened by rt_engine_create_mlx_conv, which states the
 * executor's settings and the weight conventions (rt_engine_create_mlx,
 * which states no conventions, is refused since packet MC-1). The older rt_engine_create_weighted, which stated none
 * and was always refused, was removed (DEL-4). */

/* ---- MLX executor settings (additive to ABI v3; intake IR-A-MLX-01) -----
 * What the source of the MLX executor switched by environment variable. The
 * executor reads no environment; these fields are the only switches. Every
 * pointer is read during rt_engine_create_mlx only (strings are copied). */
#define RT_MLX_ATTN_GATHER_SDPA 1u  /* gather the pages, MLX's own attention; every step shape */
#define RT_MLX_ATTN_PAGED_DECODE 2u /* single-token steps with context read the pages through the paged
                                     * kernel; multi-token steps gather. A single-token shape the kernel
                                     * does not have is RT_UNSUPPORTED naming it. */
#define RT_MLX_MOE_DECODE_FAST 1u   /* MoE layers: single-token steps take the view-free path */
#define RT_MLX_MOE_GENERAL 2u       /* MoE layers: every step takes the general path */

#define RT_MLX_ARM_NONE 0u
/* 1 was K-11 arm (a), the overlapped step. It is rt_engine_set_overlap now
 * (packet S-7b), and 1 is refused here. */
/* 2 and 3 were K-10's condense test, and 256 + p K-11 arm (b), the CPU head
 * share; both were rejected by their own measurements (R-032, R-031) and
 * removed (DEL-2). Those values are refused here. */
/* Packet U-1's gate, PR-VERIFY-M-1: the only setting under which draft tokens
 * run. A plan of one sequence, one query token with context and 1, 3, 7 or 15
 * drafts goes through the model in one pass; everything else is as with NONE.
 * The gate was passed (R-036), and a server that drafts attaches with this
 * setting (packet DRAFT-M1); no other setting accepts a draft. */
#define RT_MLX_ARM_VERIFY 4u

/* The gated-delta update of a call of one token (packet GDN-ONE): every decode
 * step, every row of a pass, every row of a verify pass and its replay. */
#define RT_MLX_GD_LIBRARY 0u   /* MLX's own kernel, as for a prompt's tokens */
#define RT_MLX_GD_ONE_TOKEN 1u /* rt_gdn_one.h: Metal and the library, pinned or exact math only; other
                                * bits than LIBRARY, the same at every number of rows */

typedef struct rt_mlx_settings {
    uint32_t abi_version;          /* RT_ABI_VERSION */
    uint32_t attn_read;            /* RT_MLX_ATTN_* */
    uint32_t moe_path;             /* RT_MLX_MOE_*; read only when the model has MoE layers */
    uint32_t profile;              /* 0/1: one timing line per sequence step on stderr */
    uint32_t ignored_prefix_count;
    uint32_t test_arm;             /* RT_MLX_ARM_*; 0 outside packet U-1's arm */
    /* RT_MATH_* (ABI v4, packet FX-5a). The math the engine is created with.
     * RT_MATH_FIXED is only taken here: its K/V rows and recurrent state are
     * block fixed point, so the page and snapshot sizes depend on it. LIBRARY,
     * PINNED and EXACT may still be changed by rt_engine_set_math. */
    uint32_t math;
    uint32_t gd_token;             /* RT_MLX_GD_*; the word was reserved and 0 before packet GDN-ONE */
    /* Tensor-name prefixes of towers this executor does not run (a vision
     * tower, for example). A tensor outside weights.prefix and under none of
     * these is RT_INVALID_ARGUMENT naming it. */
    const char* const* ignored_prefixes;
} rt_mlx_settings; /* 40 bytes */

/* Always refused (RT_UNSUPPORTED, after the model and pool descriptors are
 * checked; the weights and settings are only required non-NULL) since
 * packet MC-1: this call states no weight conventions and the engine assumes
 * none. Real weights are opened by rt_engine_create_mlx_conv, which takes the
 * rules below. The symbol stays because ABI v3 has it.
 *
 * Like rt_engine_create, with real weights and the executor's settings
 * stated. Requires pool.executor == RT_EXECUTOR_MLX, model.weights_manifest
 * != NULL and an engine built with rt-mlx (else RT_UNSUPPORTED). Loads and
 * checks every tensor before returning; a missing or mis-shaped tensor is
 * RT_INVALID_ARGUMENT naming it.
 *
 * Refused by name (RT_UNSUPPORTED) until a preregistered parity run covers
 * it: a model with MoE layers (at this call), and a sequence step with draft
 * tokens or seeded sampling (in that sequence's result). */
rt_engine* rt_engine_create_mlx(const rt_model_desc* model, const rt_weights_desc* weights,
                                const rt_mlx_settings* settings, const rt_pool_desc* pool,
                                rt_complete_fn on_complete, void* ctx, rt_error* err);

/* ---- Weight conventions (additive to ABI v3; packet MC-1) ---------------
 * Facts of a model family's reference code that the checkpoint's
 * configuration does not carry and the executor used to hold as literals:
 * which norm weights are stored zero-centred (and so take +1 at load), how a
 * gated-delta conv1d weight is laid out, the gated-delta q/k L2-norm epsilon,
 * and the activation of each part. Rust discovery (om-discover) forms them
 * from the family's reference code and the checkpoint's own tensor shapes and
 * names its source in the attach report; the engine holds no model fact.
 *
 * rt_engine_create_mlx states none of these and is refused (RT_UNSUPPORTED)
 * since this entry exists; real weights are opened here. Every value is
 * checked before the executor is built (RT_INVALID_ARGUMENT naming the field):
 * the gated-delta fields are 0 exactly when weights.gd_key_heads is 0, codes
 * are from the lists below, eps and offsets are finite, eps > 0. Every code
 * in the activation list has a kernel today, so an unknown code is always
 * RT_INVALID_ARGUMENT; the executor's own RT_UNSUPPORTED check is reached only
 * if a code is listed here before its kernel exists. */
#define RT_ACT_SILU 1u                      /* x * sigmoid(x) */
#define RT_CONV_LAYOUT_CHANNEL_KERNEL 1u    /* conv1d.weight stored [channels, kernel, 1]: read as stored */
#define RT_CONV_LAYOUT_CHANNEL_ONE_KERNEL 2u /* stored [channels, 1, kernel]: axis 2 moved to 1 at load */

/* Norm roles, by tensor name under RT_TENSORS_SAFETENSORS_V1. */
#define RT_NORM_ROLE_INPUT 0u          /* model.layers.N.input_layernorm */
#define RT_NORM_ROLE_POST_ATTENTION 1u /* model.layers.N.post_attention_layernorm */
#define RT_NORM_ROLE_FINAL 2u          /* model.norm */
#define RT_NORM_ROLE_Q 3u              /* model.layers.N.self_attn.q_norm */
#define RT_NORM_ROLE_K 4u              /* model.layers.N.self_attn.k_norm */
#define RT_NORM_ROLE_GATED 5u          /* model.layers.N.linear_attn.norm */
#define RT_NORM_ROLE_COUNT 6u

typedef struct rt_weight_conventions {
    uint32_t abi_version;        /* RT_ABI_VERSION */
    uint32_t ffn_activation;     /* RT_ACT_*: f in down(f(gate(x)) * up(x)) */
    uint32_t gd_conv_activation; /* RT_ACT_*: after the gated-delta conv1d; 0 iff no gated-delta layer */
    uint32_t gd_gate_activation; /* RT_ACT_*: f in norm(o) * f(z) of the gated-delta output; 0 iff none */
    uint32_t gd_conv_layout;     /* RT_CONV_LAYOUT_*; 0 iff none */
    float gd_l2_eps;             /* added to sum(x^2) of the q and k L2 norm; 0 iff none */
    /* Added in float32 to the stored weight of the role once at load, before
     * the bfloat16 rounding; 0 leaves the stored bytes as they are. A role
     * tensor that is not one-dimensional while its offset is not 0 is
     * RT_INVALID_ARGUMENT naming it. */
    float norm_offset[6];              /* indexed by RT_NORM_ROLE_*; 6 == RT_NORM_ROLE_COUNT */
} rt_weight_conventions; /* 48 bytes */

/* Like rt_engine_create_mlx, with the weight conventions stated. */
rt_engine* rt_engine_create_mlx_conv(const rt_model_desc* model, const rt_weights_desc* weights,
                                     const rt_weight_conventions* conventions,
                                     const rt_mlx_settings* settings, const rt_pool_desc* pool,
                                     rt_complete_fn on_complete, void* ctx, rt_error* err);

/* ---- One Mind additions (intake IR-A-ENG-01), additive to ABI v3 ---------
 * Nothing above this line changed: every v3 struct keeps its size and every
 * v3 function its meaning. These calls exist so that (a) a failed step says
 * why, in words, and (b) throughput can be judged from the engine's own
 * step timeline instead of from a stopwatch around it.
 *
 * Clock: every *_ns stamp is nanoseconds on one monotonic clock whose zero is
 * the engine's creation. Durations are differences on that clock.
 *
 * Step timeline, in order:
 *   submit_ns    rt_submit accepted the plan (validated, pinned, queued)
 *   start_ns     the worker took the ticket and called the executor
 *   exec_end_ns  the executor returned
 *   done_ns      receipt hashed, pins released, ticket marked done
 *   collect_ns   this collect call
 * gap_ns is start_ns minus the previous ticket's done_ns: the time the
 * execution thread sat with nothing to run between two consecutive steps.
 * On a decode loop that is the host turnaround (callback, wake, collect,
 * plan, submit), which is what ONE_MIND 3.4.1 S1 asks to be measured.
 * prev_callback_ns is the share of that gap the execution thread spent inside
 * rt_complete_fn. In RT_COMPLETION_INLINE that is the previous ticket's
 * callback. In RT_COMPLETION_DETACHED the execution thread never runs a
 * callback, so the field is 0 by construction there (the one exception is a
 * callback the execution thread delivers itself after the engine faulted on
 * the hand-over, see below), and callback time is read from
 * rt_engine_completion_get (and rt_engine_timing.callback_ns).
 * gap_ns is 0 when prev_ticket is 0 (first ticket). For every later ticket it
 * is start_ns minus the previous done_ns, also when this ticket was already
 * queued before the previous one finished: then the execution thread was not
 * waiting for work, and the gap is the engine's own turnaround between two
 * steps (in RT_COMPLETION_INLINE, chiefly the previous callback, so
 * prev_callback_ns <= gap_ns always holds). */
#define RT_EXT_STEP_DETAIL 1u
#define RT_EXT_ENGINE_TIMING 2u
#define RT_EXT_FAULT 4u
#define RT_EXT_SUBSTRATE 8u
#define RT_EXT_ACCEL 16u
#define RT_EXT_COMPLETION 32u
/* Bitmask of the RT_EXT_* additions this build provides. */
uint32_t rt_abi_extensions(void);

typedef struct rt_step_detail {
    uint64_t ticket;
    uint64_t prev_ticket; /* ticket the worker ran immediately before; 0 = none */
    uint64_t submit_ns;
    uint64_t start_ns;
    uint64_t exec_end_ns;
    uint64_t done_ns;
    uint64_t collect_ns;
    uint64_t gap_ns;
    uint64_t prev_callback_ns;
    uint64_t submit_cost_ns; /* time inside rt_submit: copy, validate, pin */
    uint64_t receipt_ns;     /* time hashing the step receipt */
    uint64_t gpu_ns;         /* as rt_step_result.gpu_ns; 0 for CPU executors */
    /* Packet SV-7, ONE_MIND.md §8.4.9. Nanoseconds spent recomputing page and
     * snapshot content digests during this step. 0 unless the plan mode is
     * RT_MODE_DETERMINISTIC (fast mode does not check). */
    uint64_t digest_check_ns;
    uint32_t seq_count;
    uint32_t failed_seqs;    /* sequences whose status != RT_OK */
    uint32_t tokens_out;
    uint32_t queue_depth;    /* tickets ahead of this one when it was queued */
    /* Why the plan failed. status == plan status. RT_OK with an empty message
       when every sequence succeeded. For a per-sequence failure the message
       names the first failing sequence in plan order. */
    rt_error failure;
    uint32_t reserved;
} rt_step_detail; /* 384 bytes */

/* rt_collect plus the step timeline and the failure text. `detail` may be
 * NULL (then identical to rt_collect). Same consume rule as rt_collect. */
int32_t rt_collect_detail(rt_engine* engine, uint64_t ticket, rt_step_result* out,
                          rt_step_detail* detail, rt_error* err);

/* Running totals since engine creation. tokens_out / (now_ns - first submit)
 * is wall throughput; exec_ns, gap_ns, receipt_ns and queue_wait_ns say where
 * the wall time went. */
typedef struct rt_engine_timing {
    uint64_t now_ns;
    uint64_t first_submit_ns; /* 0 until the first accepted submit */
    uint64_t steps;           /* tickets completed */
    uint64_t steps_failed;    /* completed with status != RT_OK */
    uint64_t tokens_out;
    uint64_t exec_ns;
    uint64_t gpu_ns;
    uint64_t receipt_ns;
    uint64_t gap_ns;
    uint64_t queue_wait_ns;   /* sum of start_ns - submit_ns */
    uint64_t callback_ns;     /* sum of time inside rt_complete_fn, either mode */
    uint64_t submit_cost_ns;
    uint64_t collect_wait_ns; /* sum of collect_ns - done_ns */
    /* Packet SV-7, ONE_MIND.md §8.4.9. Sum of rt_step_detail.digest_check_ns. */
    uint64_t digest_check_ns;
} rt_engine_timing; /* 112 bytes */

int32_t rt_engine_timing_get(const rt_engine* engine, rt_engine_timing* out, rt_error* err);

/* Sticky engine fault. An internal invariant that breaks (a queued ticket
 * that vanished, an unpin that failed) is not survivable: the engine records
 * the first one, every later rt_submit fails RT_INTERNAL with that text, and
 * this call returns it. out->status is RT_OK with an empty message on a
 * healthy engine. Collect still works so in-flight tickets can be drained.
 * A later fault does not replace the first; its text is written to stderr
 * ("rt_engine: a later fault was not latched ..."), and a step whose own
 * unpin failed carries its own text in the failure of that step. */
int32_t rt_engine_fault_get(const rt_engine* engine, rt_error* out);

/* Completion mode: which thread calls rt_complete_fn.
 *
 * RT_COMPLETION_INLINE (the default, and the ABI v3 behaviour): the
 * execution thread calls it after each step, before it takes the next
 * ticket. A callback that is slow or blocks delays the next step by exactly
 * the time it takes; that time is prev_callback_ns of the next step.
 *
 * RT_COMPLETION_DETACHED: a second engine thread calls it. The execution
 * thread hands the finished ticket over and takes the next one at once, so
 * no callback, however slow, delays a step. Callbacks are still delivered
 * one at a time, in the order the steps finished, and a ticket is still
 * marked done before its callback fires. The engine then runs two threads,
 * and a caller that plans its thread budget must count both.
 *
 * If the execution thread cannot allocate the hand-over (out of host memory),
 * the callback is still owed: the engine latches the sticky fault
 * ("worker: could not queue the completion callback ...") and that thread
 * delivers the callback itself, after the completion thread has finished every
 * callback it already holds, so callbacks stay one at a time and in order.
 *
 * The mode can be set only before the first plan is submitted (RT_BUSY
 * afterwards), and DETACHED needs an engine created with a callback
 * (RT_INVALID_ARGUMENT otherwise). rt_engine_destroy delivers every owed
 * callback before it returns, in both modes.
 *
 * In both modes the contract on the callback is unchanged: it must not call
 * any rt_* function, and it must not throw. A callback that throws has
 * broken the contract; the engine does not unwind through itself: it latches
 * the sticky fault ("completion: rt_complete_fn threw") and counts the
 * callback as delivered. */
#define RT_COMPLETION_INLINE 0u
#define RT_COMPLETION_DETACHED 1u

typedef struct rt_completion_stats {
    uint32_t mode;             /* RT_COMPLETION_* */
    uint32_t pending;          /* steps done whose callback has not returned yet */
    uint32_t pending_max;      /* largest `pending` seen; the backlog is reported, not bounded */
    uint32_t reserved;
    uint64_t delivered;        /* callbacks that returned (or threw) */
    uint64_t callback_ns;      /* sum of time inside rt_complete_fn; == rt_engine_timing.callback_ns */
    uint64_t callback_max_ns;  /* longest single callback */
    uint64_t last_ticket;      /* ticket of the most recent delivered callback; 0 = none */
    uint64_t last_callback_ns; /* time that callback took */
    uint64_t delivery_wait_ns; /* sum over callbacks of (callback entry - the step's done_ns) */
} rt_completion_stats; /* 64 bytes */

int32_t rt_engine_completion_set(rt_engine* engine, uint32_t mode, rt_error* err);

/* Packet SV-7, ONE_MIND.md §8.4.9. Content digests of pages and snapshots:
 * on = 1 digests every allocated slot now and every later write, and a
 * RT_MODE_DETERMINISTIC step then checks each slot it reads against its
 * digest and refuses a mismatch by name. on = 0 (the default) computes and
 * checks nothing. Only before the first rt_submit; RT_BUSY after. The digest
 * is a keyed AES-256-GCM tag in four blocks (packet SV-7b) under a key this
 * engine draws when it is created and never shows; step receipts stay
 * SHA-256. The MLX executor's read of past K/V by the GPU is not checked.
 * Added without a struct change, so RT_ABI_VERSION stays 3. */
int32_t rt_engine_set_content_check(rt_engine* engine, uint32_t on, rt_error* err);

/* Packet S-7b, ONE_MIND.md §8.4.7, under finding F2 of
 * evidence/review/k10-k11-arms-R15.txt. on = 1: after a plan whose sequences
 * all have one token, greedy and without logits, and run in one pass, the
 * executor enqueues the next step of each before it has read this one's
 * tokens. The next plan uses them if each of its sequences names the length,
 * token, pages and snapshot of the step held for it, and else discards them
 * all. The plan must have the same sequences: a pass is used whole or not at
 * all, because the kernels it ran depend on how many it had. Freeing, copying
 * or writing any page or snapshot through this interface discards what is
 * held too. What a step enqueued ahead computes stays in arrays of its own
 * until a plan uses it: no page, snapshot or receipt shows it. Only
 * before the first rt_submit, RT_BUSY after. Excludes
 * rt_engine_set_content_check(1), in either order. RT_UNSUPPORTED on an
 * executor that has none. Added without a struct change to an existing
 * struct, so RT_ABI_VERSION stays 3. */
int32_t rt_engine_set_overlap(rt_engine* engine, uint32_t on, rt_error* err);

/* Optional MLX prefill pipeline. Enable before submitting anything. Active
 * only under overlap on eligible independent prompts. At most two graphs
 * may be live. The count is prompts submitted behind a preceding graph. */
int32_t rt_engine_enable_prefill_pipeline(rt_engine* engine, rt_error* err);
int32_t rt_engine_prefill_pipelined(const rt_engine* engine, uint64_t* count, rt_error* err);

/* The sequence takes no more steps, whatever the cause. A pass enqueued ahead
 * with it is discarded whole. The device may still be reading its pages on
 * return; what it reads goes nowhere, so the caller may reuse them at once.
 * RT_BUSY while a step that names
 * this sequence is queued or running (packet ASYNC-1: a step in flight for
 * other sequences no longer refuses it, since the depth-2 loop ends a
 * sequence while the next step runs). Does nothing for a sequence with no
 * step ahead. */
int32_t rt_engine_end_sequence(rt_engine* engine, uint64_t seq_id, rt_error* err);

/* RT_OK when every submitted step has completed, collected or not, its
 * callback has returned, and the device has done with whatever was enqueued ahead; RT_NOT_READY until then.
 * Never waits. rt_engine_destroy does wait for all of it, so a caller that
 * must come back asks this first. Added without a struct change,
 * RT_ABI_VERSION stays. */
int32_t rt_engine_idle(const rt_engine* engine, rt_error* err);

typedef struct rt_overlap_stats {
    uint32_t on;
    uint32_t held;     /* steps enqueued ahead now, one a sequence */
    uint64_t enqueued; /* == used + dropped + held */
    uint64_t used;
    uint64_t dropped;
} rt_overlap_stats; /* 32 bytes */

/* Packet RES, ONE_MIND.md 8.4.25. on = 1 (the default): a snapshot slot a step
 * wrote holds the step's own output arrays, and its pool row is written only
 * when something needs the row. on = 0: the row is written at the end of every
 * step. No byte any call returns differs. Only before the first rt_submit,
 * RT_BUSY after. An executor that writes rows itself holds nothing either way. */
int32_t rt_engine_set_state_residency(rt_engine* engine, uint32_t on, rt_error* err);
/* held: slots holding arrays now. kept: states put in a slot as arrays.
 * settled: of those, the ones whose row was written after all. leased: leases
 * given out. */
int32_t rt_engine_state_get(const rt_engine* engine, uint64_t* held, uint64_t* kept, uint64_t* settled,
                            uint64_t* leased, rt_error* err);

/* A counted reference to the arrays an unpinned snapshot holds. *out is NULL,
 * with RT_OK, when its contents are its pool row: read them with
 * rt_snapshot_read_raw. The arrays keep their bytes until the lease is freed,
 * whatever happens to the slot or the engine. *parts is how many there are. */
typedef struct rt_state_lease rt_state_lease;
int32_t rt_snapshot_lease(rt_engine* engine, rt_snapshot_ref snap, rt_state_lease** out, uint32_t* parts,
                          rt_error* err);
/* The snapshot's bytes as `count` == *parts pieces: end to end they are what
 * rt_snapshot_read_raw gives. The pointers live as long as the lease. Any
 * thread, one at a time for one lease. */
int32_t rt_state_lease_read(rt_state_lease* lease, const void** data, uint64_t* bytes, uint32_t count, rt_error* err);
void rt_state_lease_free(rt_state_lease* lease); /* NULL does nothing; any thread */
/* Packet STATE-ADD, ONE_MIND.md 8.4.25. What the last step that wrote an
 * unpinned snapshot added to the state: the bytes the executor computed the
 * state after the step from, besides the state before it. *out is NULL, with
 * RT_OK, when that is not known: the snapshot's last write was not a step of
 * one query token and no drafts, or the executor does not say. Read and freed
 * as any lease; its parts together are the update, whose length is the
 * executor's and not the snapshot's. Added without a struct change, so
 * RT_ABI_VERSION stays 3. */
int32_t rt_snapshot_update_lease(rt_engine* engine, rt_snapshot_ref snap, rt_state_lease** out, uint32_t* parts,
                                 rt_error* err);

int32_t rt_engine_overlap_get(const rt_engine* engine, rt_overlap_stats* out, rt_error* err);

/* Packet ASYNC-1, ONE_MIND.md §3.4.3 (2026-12-18). Step capture: with on = 1,
 * the worker copies, at the end of every step and before it unpins anything,
 * the bytes of each page the step may have written (per sequence, the pages
 * holding positions [context_len, context_len + query_len + draft_count), the
 * write rule of rt_executor.h) and of each non-zero snapshot_out, whatever
 * the step's status. rt_collect keeps them under the ticket until
 * rt_capture_release. This is how a caller with two steps in flight reads
 * what one step left in its pages: a live read would see the next step's
 * rows, or be refused (RT_BUSY) because the next step pins the page. Only
 * before the first rt_submit, RT_BUSY after. While on, rt_submit refuses
 * (RT_BUSY) when RT_CAPTURE_MAX_HELD collected tickets are not released.
 * Added without a struct change, so RT_ABI_VERSION stays 3. */
#define RT_CAPTURE_PAGE 1u
#define RT_CAPTURE_SNAPSHOT 2u
#define RT_CAPTURE_MAX_HELD 8u
int32_t rt_engine_set_capture(rt_engine* engine, uint32_t on, rt_error* err);
/* Copies the captured bytes of one page (kind RT_CAPTURE_PAGE) or snapshot
 * (RT_CAPTURE_SNAPSHOT) of a collected ticket. bytes must be the page or
 * snapshot size of rt_engine_caps. RT_UNKNOWN_TICKET when the ticket holds no
 * capture (not collected yet, released, or capture off); RT_INVALID_ARGUMENT
 * when the step did not capture that ref. */
int32_t rt_capture_read(rt_engine* engine, uint64_t ticket, uint32_t kind, uint32_t index,
                        uint32_t generation, void* out, uint64_t bytes, rt_error* err);
/* rt_snapshot_update_lease for a snapshot_out of a collected ticket, as the
 * step left it. RT_UNKNOWN_TICKET and RT_INVALID_ARGUMENT as rt_capture_read. */
int32_t rt_capture_update_lease(rt_engine* engine, uint64_t ticket, rt_snapshot_ref snap, rt_state_lease** out,
                                uint32_t* parts, rt_error* err);
/* Drops a collected ticket's capture. RT_UNKNOWN_TICKET when it holds none. */
int32_t rt_capture_release(rt_engine* engine, uint64_t ticket, rt_error* err);

/* Packet S-2, hole H-KERNEL-PIN-01. SHA-256 over what the executor's first
 * recurrent layer gives, with the loaded weights, for two fixed inputs of 1
 * and 13 tokens (its output, convolution tail and state, every bit). Taken
 * once when the engine is created, after its warm-up. MLX chooses a kernel of
 * that layer by rules it does not document, and the kernels differ in bits;
 * a caller that serves compares this with the value pinned for the checkpoint.
 * RT_UNSUPPORTED for an executor or a model without such a layer. Added
 * without a struct change, so RT_ABI_VERSION stays 3. */
int32_t rt_engine_kernel_answer(const rt_engine* engine, uint8_t out[32], rt_error* err);

/* Packet S-7c. The MLX executor computes a plan's single-token steps together,
 * each with the bits it has alone. `passes` counts the passes that computed
 * two or more sequences, `rows` the sequences' steps in them, since the engine
 * was created; 0 and 0 for an executor without such a pass. Added without a
 * struct change, so RT_ABI_VERSION stays 3. */
int32_t rt_engine_rows_get(const rt_engine* engine, uint64_t* passes, uint64_t* rows, rt_error* err);

/* Packet T-S1a (ONE_MIND.md 3.4.5.2): the persistent step program. With
 * RT_STEP_PROGRAM_COMPILED the MLX executor runs a single-token greedy step of
 * one sequence as a traced program, built once per key (whether the state is
 * read from a snapshot, the attention read, and for the paged read the block
 * table's band and the kernel's selection) and replayed for every later step
 * with that key: the position, block table, snapshot row and pools are its
 * inputs, the weights are held in it. Every other step is built as before.
 * Set before the first plan is submitted (RT_BUSY after), refused with the
 * overlapped step on (RT_BUSY: nothing has measured the two together), and
 * RT_UNSUPPORTED from an executor that has none. Added without a struct
 * change, so RT_ABI_VERSION stays 3. */
#define RT_STEP_PROGRAM_OFF 0u
#define RT_STEP_PROGRAM_COMPILED 1u
/* COMPILED, and each layer's projections that read one input (q|k|v,
 * gate|up, the gated-delta input projections) stacked into one weight so a
 * single-sequence step computes them in one launch each. The stacking is done
 * once, here, and is not undone; the separate projections become views of the
 * stacked weight, so no memory is added. */
#define RT_STEP_PROGRAM_FUSED 2u
int32_t rt_engine_set_step_program(rt_engine* engine, uint32_t mode, rt_error* err);
/* `programs` is the number of keys traced so far, `steps` the steps that ran
 * through a program and `traces` the traces MLX made for them (a trace past
 * the first of a key means an input changed shape: the pool grew). `stacked`
 * is the number of projection groups RT_STEP_PROGRAM_FUSED stacked (0 before
 * FUSED is first set, or for a checkpoint whose groups differ in quantization). */
int32_t rt_engine_step_program_get(const rt_engine* engine, uint32_t* mode, uint64_t* programs, uint64_t* steps,
                                   uint64_t* traces, uint64_t* stacked, rt_error* err);

/* Packet T-S1c (ONE_MIND.md 3.4.5.3): pinned math. With RT_MATH_PINNED the
 * MLX executor computes silu, swiglu, x * sigmoid(gate) and the gated-delta
 * gates of its bfloat16 graphs with rt_pmath's functions (rt_pmath_mlx.h):
 * built from IEEE add, multiply and fma alone, the same code on the CPU and
 * on the GPU, and not fused by a compiled step, so the bits of those ops do
 * not depend on the host's libm, the device or whether the step was
 * compiled. RT_MATH_LIBRARY keeps MLX's own ops. Set before the first plan is
 * submitted (RT_BUSY after); RT_UNSUPPORTED from an executor that has none.
 * Added without a struct change, so RT_ABI_VERSION stays 3. */
#define RT_MATH_LIBRARY 0u
#define RT_MATH_PINNED 1u
/* Packet T-S1d (ONE_MIND.md 3.4.5.4): RT_MATH_EXACT is RT_MATH_PINNED plus the
 * exact quantized matrix-vector product (rt_exact_qmv.h) in every quantized
 * product of the step: integer sums, so a vector's result is the same on
 * every device, alone or batched. RT_UNSUPPORTED, naming the matrix, for a
 * checkpoint with a matrix the exact kernel cannot take. */
#define RT_MATH_EXACT 2u
/* Packet FX-5a (ONE_MIND.md 3.4.5.5): the whole served step in block fixed
 * point (rt_fx_*.h): integer sums and one defined rounding per op, so the
 * token ids and the K/V and state bytes are the same on any device that
 * runs the twins' arithmetic. Chosen at creation only (rt_mlx_settings.math);
 * rt_engine_set_math(RT_MATH_FIXED) on an engine created otherwise is
 * RT_INVALID_ARGUMENT, and an engine created with it refuses every other mode
 * (RT_UNSUPPORTED). Under it the K/V pages and snapshots hold FX words, not
 * bfloat16 or float32: rt_page_read/write, rt_snapshot_read/write and
 * rt_kv_slot_get are RT_UNSUPPORTED (the raw calls copy the bytes as they
 * are). FX-5a serves one sequence at a time, token by token, greedy only; a
 * draft, emit_logits, an MoE layer, the step program and the
 * overlapped step are RT_UNSUPPORTED by name. */
#define RT_MATH_FIXED 3u
int32_t rt_engine_set_math(rt_engine* engine, uint32_t mode, rt_error* err);
/* `pinned_nodes` counts the pinned ops the executor has put in its graphs
 * (a compiled step's ops count once, when traced). */
int32_t rt_engine_math_get(const rt_engine* engine, uint32_t* mode, uint64_t* pinned_nodes, rt_error* err);

/* Packet GDN-REPLAY (ONE_MIND.md 3.4.5.6): how a verify pass (draft_count > 0)
 * keeps the gated-delta state of its rows. RT_GDN_VERIFY_KEEP keeps the state
 * after every row and commits the accepted row's (U-1). RT_GDN_VERIFY_REPLAY
 * keeps no row's state: it keeps the state before the pass and each row's
 * update inputs, and at commit runs the same single-step updates over the
 * accepted rows only (the replay of llama.cpp d35dc4d, #31669). Both commit
 * the same bits; REPLAY holds one state a layer during the pass instead of
 * one a row, and runs accepted + 1 more updates. Settable whenever no step is
 * in flight (RT_BUSY otherwise); RT_UNSUPPORTED from an executor with no
 * verify pass. Added without a struct change, so RT_ABI_VERSION stays 3. */
#define RT_GDN_VERIFY_KEEP 0u
#define RT_GDN_VERIFY_REPLAY 1u
int32_t rt_engine_set_gdn_verify(rt_engine* engine, uint32_t mode, rt_error* err);
/* `replays` counts the verify passes committed by replay, `replayed_rows` the
 * row updates those replays ran (accepted + 1 a pass). */
int32_t rt_engine_gdn_verify_get(const rt_engine* engine, uint32_t* mode, uint64_t* replays, uint64_t* replayed_rows,
                                 rt_error* err);

/* Packet DRAFT-M1 (ONE_MIND.md 3.7.21): what the model ranked next, for a
 * caller that drafts from it. With `on`, a greedily sampled sequence leaves
 * with a step's result, for every token it returns, the RT_TOP_IDS likeliest
 * tokens of the row that token was picked from (the token itself first, the
 * lower id first on a tie) and, for its last token, the RT_TOP_LAST likeliest
 * and how unlikely each was: minus the log-probability in 1/1000, at most
 * 65,535.
 * The step's tokens, K/V and states are the ones it has without. Changed only
 * between steps, RT_BUSY while one is in flight; a step enqueued ahead under
 * the other setting is dropped. RT_UNSUPPORTED from an executor whose
 * rows are not logits it can rank, and for a vocabulary under RT_TOP_LAST.
 * Added without a struct change, so RT_ABI_VERSION stays 4. */
#define RT_TOP_IDS 8u
#define RT_TOP_LAST 64u
int32_t rt_engine_set_tops(rt_engine* engine, uint32_t on, rt_error* err);
/* The ranks of sequence `seq_id` in the ticket collected last: RT_TOP_IDS ids
 * a token into `ids` (`ids_capacity` entries), and the last token's
 * RT_TOP_LAST ids and numbers into `last` and `odds`. `tokens` is how many
 * tokens that is, 0 for a sequence that was not sampled greedily or whose
 * status is not RT_OK; `last` and `odds` are then left as they were. RT_UNKNOWN_TICKET when
 * `ticket` is not the one collected last or ranks are off. */
int32_t rt_engine_tops_get(const rt_engine* engine, uint64_t ticket, uint64_t seq_id, uint32_t* ids,
                           uint64_t ids_capacity, uint32_t last[RT_TOP_LAST], uint32_t odds[RT_TOP_LAST],
                           uint64_t* tokens, rt_error* err);
/* Packet DRAFT-M1. While on, no step is enqueued ahead of the caller
 * (rt_engine_set_overlap): a caller about to send a verify pass would have it
 * thrown away. A step already enqueued is still used. Changes when work is
 * done and no result. Settable whenever no step is in flight (RT_BUSY
 * otherwise); an executor that enqueues nothing ahead takes it and does
 * nothing. */
int32_t rt_engine_hold_ahead(rt_engine* engine, uint32_t on, rt_error* err);

/* Packet GDB, ONE_MIND.md 8.4.26. How many of the passes above, those built
 * ahead and discarded included, had to copy their sequences' recurrent states
 * side by side, because they were not the states one pass left in the same
 * order. Added without a struct change, so RT_ABI_VERSION stays 3. */
int32_t rt_engine_rows_joined_get(const rt_engine* engine, uint64_t* joined, rt_error* err);

/* Packet MEM-1, ONE_MIND.md 8.4.22. What MLX's allocator holds. MLX has one
 * allocator per process, so every field is the PROCESS's, not this engine's:
 * two engines in one process read the same numbers. `cache_bytes` is memory no
 * array uses, kept for reuse; the process's GPU footprint is active + cache.
 * `cache_limit_bytes` is the bound this engine library has set, the sum over
 * the live engines that stated one; 0 when none has, and then MLX's default
 * stands (its memory limit, 1.5 times the device's working set), which on a
 * machine whose memory is the GPU's is no bound at all. RT_UNSUPPORTED for an
 * executor that does not allocate through MLX. Added without a change to an
 * existing struct, so RT_ABI_VERSION stays 3. */
typedef struct rt_memory_stats {
    uint64_t active_bytes;
    uint64_t cache_bytes;
    uint64_t peak_active_bytes; /* since the process started */
    uint64_t cache_limit_bytes;
} rt_memory_stats; /* 32 bytes */

int32_t rt_engine_memory_get(const rt_engine* engine, rt_memory_stats* out, rt_error* err);

/* Packet MEM-1. Bounds the freed buffers MLX keeps for reuse on this engine's
 * behalf. Only before the first rt_submit, RT_BUSY after. bytes must be at
 * least 1 (RT_INVALID_ARGUMENT): MLX reads 0 as "keep nothing", which is
 * another design and not one a caller reaches by leaving a field unset. The
 * bound ends with the engine; when the last engine that stated one is
 * destroyed, MLX's own limit is restored. MLX's CPU library waits for every
 * CPU stream of the process here, another engine's hung step included, and
 * keeps the last bound. It changes which memory is reused, never a value.
 * RT_UNSUPPORTED for an executor that does not allocate through MLX. Added without a struct change, so RT_ABI_VERSION stays 3. */
int32_t rt_engine_set_cache_limit(rt_engine* engine, uint64_t bytes, rt_error* err);

int32_t rt_engine_completion_get(const rt_engine* engine, rt_completion_stats* out, rt_error* err);

/* What the engine is running on. Read once at attach time and stored next to
 * every throughput number: a tokens-per-second figure without its machine is
 * not reproducible. Fields the platform cannot report are 0 (and say so via
 * the known mask), never guessed. */
#define RT_OS_UNKNOWN 0u
#define RT_OS_LINUX 1u
#define RT_OS_MACOS 2u
#define RT_ARCH_UNKNOWN 0u
#define RT_ARCH_X86_64 1u
#define RT_ARCH_ARM64 2u
#define RT_BACKEND_REFERENCE 1u /* CPU reference oracle */
#define RT_BACKEND_MLX 2u       /* MLX executor compiled in */
#define RT_SUBSTRATE_KNOWN_CORES 1u
#define RT_SUBSTRATE_KNOWN_PERF_CORES 2u
#define RT_SUBSTRATE_KNOWN_MEMORY 4u
#define RT_SUBSTRATE_KNOWN_CPU_NAME 8u

typedef struct rt_substrate {
    uint32_t os;             /* RT_OS_* */
    uint32_t arch;           /* RT_ARCH_* */
    uint32_t logical_cores;
    uint32_t perf_cores;     /* performance cores (Apple silicon); 0 if not reported */
    uint64_t memory_bytes;   /* physical memory */
    uint32_t page_bytes;     /* VM page size */
    uint32_t backends;       /* RT_BACKEND_* compiled into this build */
    uint32_t known;          /* RT_SUBSTRATE_KNOWN_* */
    uint32_t reserved;
    char cpu_name[96];       /* NUL-terminated; empty if not reported */
} rt_substrate; /* 136 bytes */

int32_t rt_substrate_describe(rt_substrate* out, rt_error* err);

/* The accelerator the engine could run on: the second half of hardware
 * identification (ONE_MIND.md 3.4.4, packet P2-15).
 *   RT_OK, kind RT_ACCEL_METAL: the platform's default Metal device.
 *   RT_OK, kind RT_ACCEL_NONE:  the platform was asked and reported no device.
 *   RT_UNSUPPORTED: this build has no accelerator probe for the platform
 *     (today everything but macOS). That is a hole, not "no accelerator".
 * A value the platform does not report is 0 with its known bit clear. */
#define RT_ACCEL_NONE 0u
#define RT_ACCEL_METAL 1u
/* PORT-1 (2026-12-22): a non-Apple build holding the MLX executor states the
 * device it was compiled for (rt_accel_mlx.cpp): MLX's CPU backend, or its
 * CUDA backend. Additions; no struct changed, RT_ABI_VERSION stays. */
#define RT_ACCEL_MLX_CPU 2u
#define RT_ACCEL_CUDA 3u
#define RT_ACCEL_KNOWN_NAME 1u
#define RT_ACCEL_KNOWN_WORKING_SET 2u
#define RT_ACCEL_KNOWN_MAX_BUFFER 4u

typedef struct rt_accel {
    uint32_t kind;              /* RT_ACCEL_* */
    uint32_t unified_memory;    /* 1 if the device shares memory with the CPU */
    uint64_t working_set_bytes; /* Metal: recommendedMaxWorkingSetSize */
    uint64_t max_buffer_bytes;  /* Metal: maxBufferLength */
    uint32_t known;             /* RT_ACCEL_KNOWN_* */
    uint32_t reserved;
    char name[96];              /* NUL-terminated device name; empty if not reported */
} rt_accel; /* 128 bytes */

int32_t rt_accel_describe(rt_accel* out, rt_error* err);

/* The accelerator's architecture, its GPU families and what its shader
 * compiler accepts: the certification half of hardware identification
 * (ONE_MIND.md 3.4.4 "Hardware-agnostic identification", packet SV-1,
 * record IR-A-SRVF-01). Added beside rt_accel; no existing struct changed,
 * so RT_ABI_VERSION stays 3 (an addition, stated here and in ONE_MIND 8.4.9).
 *   arch_id: the device's own architecture string (Metal: MTLDevice
 *     .architecture.name, e.g. "applegpu_g13s"); the key kernels are certified
 *     against. Empty with RT_ACCEL_ARCH_KNOWN_ID clear when not reported.
 *   families_asked / families: RT_GPU_FAMILY_* bits this build asked about,
 *     and those the device answered yes to.
 *   features_probed / features: RT_ACCEL_FEATURE_* bits for which a probe
 *     kernel was compiled into a pipeline, and those whose probe succeeded.
 *     A feature not probed is neither present nor absent.
 *   note: the first probe failure as the compiler stated it, truncated; empty
 *     when every probe that ran succeeded.
 * Return codes follow rt_accel_describe: RT_UNSUPPORTED on a platform with no
 * probe (a hole, H-ACCEL-01), RT_OK with kind RT_ACCEL_NONE when there is no
 * device. */
#define RT_ACCEL_ARCH_KNOWN_ID 1u
#define RT_GPU_FAMILY_APPLE7 1u
#define RT_GPU_FAMILY_APPLE8 2u
#define RT_GPU_FAMILY_APPLE9 4u
#define RT_GPU_FAMILY_APPLE10 8u
#define RT_GPU_FAMILY_METAL3 16u
#define RT_GPU_FAMILY_METAL4 32u
#define RT_ACCEL_FEATURE_SIMDGROUP_MATRIX 1u
#define RT_ACCEL_FEATURE_BF16 2u
#define RT_ACCEL_FEATURE_TENSOR_OPS 4u

typedef struct rt_accel_arch {
    uint32_t kind;            /* RT_ACCEL_* */
    uint32_t known;           /* RT_ACCEL_ARCH_KNOWN_* */
    uint32_t families_asked;  /* RT_GPU_FAMILY_* */
    uint32_t families;        /* RT_GPU_FAMILY_*, a subset of families_asked */
    uint32_t features_probed; /* RT_ACCEL_FEATURE_* */
    uint32_t features;        /* RT_ACCEL_FEATURE_*, a subset of features_probed */
    char arch_id[64];         /* NUL-terminated; empty if not reported */
    char note[128];           /* NUL-terminated first probe failure; empty if none */
} rt_accel_arch; /* 216 bytes */

int32_t rt_accel_arch_describe(rt_accel_arch* out, rt_error* err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#ifdef __cplusplus
#define RT_STATIC_ASSERT(c, m) static_assert(c, m)
#else
#define RT_STATIC_ASSERT(c, m) _Static_assert(c, m)
#endif
RT_STATIC_ASSERT(sizeof(rt_error) == 260, "rt_error layout");
RT_STATIC_ASSERT(sizeof(rt_layer_desc) == 64, "rt_layer_desc layout");
RT_STATIC_ASSERT(sizeof(rt_tppe_desc) == 88, "rt_tppe_desc layout");
RT_STATIC_ASSERT(sizeof(rt_injection) == 16, "rt_injection layout");
RT_STATIC_ASSERT(sizeof(rt_model_desc) == 104, "rt_model_desc layout");
RT_STATIC_ASSERT(sizeof(rt_pool_desc) == 24, "rt_pool_desc layout");
RT_STATIC_ASSERT(sizeof(rt_engine_caps) == 72, "rt_engine_caps layout");
RT_STATIC_ASSERT(sizeof(rt_page_ref) == 8, "rt_page_ref layout");
RT_STATIC_ASSERT(sizeof(rt_kv_slot_desc) == 24, "rt_kv_slot_desc layout");
RT_STATIC_ASSERT(sizeof(rt_snapshot_ref) == 8, "rt_snapshot_ref layout");
RT_STATIC_ASSERT(sizeof(rt_host_ref) == 8, "rt_host_ref layout");
RT_STATIC_ASSERT(sizeof(rt_embed_ref) == 8, "rt_embed_ref layout");
RT_STATIC_ASSERT(sizeof(rt_embed_span) == 24, "rt_embed_span layout");
RT_STATIC_ASSERT(sizeof(rt_sample_spec) == 24, "rt_sample_spec layout");
RT_STATIC_ASSERT(sizeof(rt_seq_plan) == 96, "rt_seq_plan layout");
RT_STATIC_ASSERT(sizeof(rt_step_plan) == 88, "rt_step_plan layout");
RT_STATIC_ASSERT(sizeof(rt_seq_result) == 32, "rt_seq_result layout");
RT_STATIC_ASSERT(sizeof(rt_step_result) == 120, "rt_step_result layout");
RT_STATIC_ASSERT(sizeof(rt_engine_stats) == 48, "rt_engine_stats layout");
RT_STATIC_ASSERT(sizeof(rt_quant_rule) == 16, "rt_quant_rule layout");
RT_STATIC_ASSERT(sizeof(rt_weights_desc) == 104, "rt_weights_desc layout");
RT_STATIC_ASSERT(sizeof(rt_weight_conventions) == 48, "rt_weight_conventions layout");
RT_STATIC_ASSERT(RT_NORM_ROLE_COUNT == 6u, "rt_weight_conventions.norm_offset holds one entry per norm role");
RT_STATIC_ASSERT(sizeof(rt_mlx_settings) == 40, "rt_mlx_settings layout");
RT_STATIC_ASSERT(sizeof(rt_overlap_stats) == 32, "rt_overlap_stats layout");
RT_STATIC_ASSERT(sizeof(rt_memory_stats) == 32, "rt_memory_stats layout");
RT_STATIC_ASSERT(sizeof(rt_step_detail) == 384, "rt_step_detail layout");
RT_STATIC_ASSERT(sizeof(rt_engine_timing) == 112, "rt_engine_timing layout");
RT_STATIC_ASSERT(sizeof(rt_completion_stats) == 64, "rt_completion_stats layout");
RT_STATIC_ASSERT(sizeof(rt_substrate) == 136, "rt_substrate layout");
RT_STATIC_ASSERT(sizeof(rt_accel) == 128, "rt_accel layout");
RT_STATIC_ASSERT(sizeof(rt_accel_arch) == 216, "rt_accel_arch layout");

#endif /* RT_ABI_H */
