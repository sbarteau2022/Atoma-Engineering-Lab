//! The types a step plan and a step result are made of, field for field as in
//! `native/rt/rt_abi.h` (ABI v4; the step plan and result structs are those
//! of v3), and the validated builder of a plan.
//!
//! # Correspondence with the C ABI
//!
//! The scheduler hands the engine a plan and takes back a result. Both are
//! typed Rust values here whose fields are the fields of the C structs of the
//! same name, in the same order, with the same names:
//!
//! | C struct | Rust | Fields |
//! |---|---|---|
//! | `rt_page_ref`, `rt_snapshot_ref`, `rt_embed_ref` | [`PageRef`], [`SnapRef`], [`EmbedRef`] | all |
//! | `rt_sample_spec` | [`Sample`] | all |
//! | `rt_embed_span` | [`EmbedSpan`] | all |
//! | `rt_seq_plan` | [`SeqPlan`] | all |
//! | `rt_step_plan` | [`StepPlan`] | every pointer is a `Vec`; its count field is the `Vec`'s length |
//! | `rt_seq_result` | [`SeqResult`] | all |
//! | `rt_step_result` | [`StepResult`] | see [`STEP_RESULT_FIELDS`] for the six fields that are not carried |
//!
//! `StepPlan` has the fields of `rt_step_plan`. `om-drive` (module `map`)
//! maps it onto `om_engine_sys::engine::StepPlan` and refuses by name what
//! that binding does not carry; `om-engine-sys` builds the C struct.
//! The correspondence is not asserted by this documentation. The test
//! `abi_header` reads `native/rt/rt_abi.h` and `native/rt/rt_internal.h` as
//! text when it runs (and fails loudly if either is absent) and compares, to
//! the header, every status and mode constant, every limit, the field names
//! and C types of each struct above in order, and the byte size each struct
//! comment states, computed from the field types by the C layout rules. The
//! comparison does not depend on Rust's layout: no Rust struct here is
//! `repr(C)` and none is sent across an ABI by this crate.
//!
//! Provenance: `StepPlan::build` is the source's `StepPlan::build`
//! (`sandbox/scheduler/src/rt/plan.rs:145-420` at commit e2ef7dc524) with its
//! `HashMap` and `HashSet` replaced by ordered sets (so the order of the
//! checks does not depend on a hasher) and its raw view (`as_raw`, which needs
//! `unsafe` pointers) left out.

use crate::determinism::Mode;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// `RT_ABI_VERSION` (4 since packet FX-5a: `rt_mlx_settings` gained `math`).
pub const RT_ABI_VERSION: u32 = 4;
/// The versions recorded runs were made in, newest first. A plan's digest
/// covers its version, so a replay writes plans in the version of the record.
/// Version 4 changed no field of a plan. A later version that does change one
/// needs the older encoding kept, or this list cut and the loss recorded.
pub const RECORDED_ABI_VERSIONS: [u32; 2] = [RT_ABI_VERSION, 3];

/// `RT_OK`.
pub const RT_OK: i32 = 0;
/// `RT_INVALID_ARGUMENT`.
pub const RT_INVALID_ARGUMENT: i32 = 1;
/// `RT_STALE_REF`.
pub const RT_STALE_REF: i32 = 2;
/// `RT_OUT_OF_PAGES`.
pub const RT_OUT_OF_PAGES: i32 = 3;
/// `RT_BUSY`.
pub const RT_BUSY: i32 = 4;
/// `RT_NOT_READY`.
pub const RT_NOT_READY: i32 = 5;
/// `RT_UNSUPPORTED`.
pub const RT_UNSUPPORTED: i32 = 6;
/// `RT_INTERNAL`.
pub const RT_INTERNAL: i32 = 7;
/// `RT_SHUTDOWN`.
pub const RT_SHUTDOWN: i32 = 8;
/// `RT_UNKNOWN_TICKET`.
pub const RT_UNKNOWN_TICKET: i32 = 9;

/// `RT_MODE_DETERMINISTIC`.
pub const RT_MODE_DETERMINISTIC: u32 = 1;
/// `RT_MODE_FAST`.
pub const RT_MODE_FAST: u32 = 2;

/// `RT_SAMPLE_GREEDY`.
pub const RT_SAMPLE_GREEDY: u32 = 0;
/// `RT_SAMPLE_SEEDED`.
pub const RT_SAMPLE_SEEDED: u32 = 1;

/// `kMaxSeqsPerPlan` of `rt_internal.h`.
pub const MAX_SEQS_PER_PLAN: usize = 256;
/// `kMaxTokensPerPlan` of `rt_internal.h`.
pub const MAX_TOKENS_PER_PLAN: u64 = 1 << 20;
/// `kMaxBlockTableLen` of `rt_internal.h`.
pub const MAX_BLOCK_TABLE_LEN: u64 = 1 << 22;
/// `kMaxDrafts` of `rt_internal.h`.
pub const MAX_DRAFTS: usize = 16;
/// `RT_SEQ_RELAY` (packet ASYNC-1, a One Mind addition to `rt_abi.h`): the
/// sequence's one query token is the token the engine's step run just before
/// this one produced for it. The plan carries the placeholder 0 in its slot.
pub const RT_SEQ_RELAY: u32 = 1;

/// One field of a C struct as the header declares it: its name and its C type
/// (`uint32_t`, `const rt_page_ref*`, ...).
pub type CField = (&'static str, &'static str);

macro_rules! abi_struct {
    (
        $(#[$meta:meta])*
        $name:ident = $ctype:literal {
            $( $(#[$fmeta:meta])* $field:ident : $ty:ty = $cty:literal ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Default)]
        pub struct $name {
            $( $(#[$fmeta])* pub $field: $ty, )*
        }
        impl $name {
            /// The C struct this type mirrors.
            pub const C_TYPE: &'static str = $ctype;
            /// The fields of the C struct, in order, as `(name, C type)`. The
            /// struct above is generated from this very list.
            pub const FIELDS: &'static [CField] = &[ $( (stringify!($field), $cty) ),* ];
        }
    };
}

abi_struct! {
    /// `rt_page_ref`: an engine page and its generation. Generation 0 is invalid.
    PageRef = "rt_page_ref" {
        index: u32 = "uint32_t",
        generation: u32 = "uint32_t",
    }
}

abi_struct! {
    /// `rt_snapshot_ref`: a recurrent-state slot. `{0, 0}` is "none".
    SnapRef = "rt_snapshot_ref" {
        index: u32 = "uint32_t",
        generation: u32 = "uint32_t",
    }
}

abi_struct! {
    /// `rt_embed_ref`: a continuous-input slot. Generation 0 is invalid.
    EmbedRef = "rt_embed_ref" {
        index: u32 = "uint32_t",
        generation: u32 = "uint32_t",
    }
}

// Integer-only records: equality is total. (`Sample` holds floats and has none.)
impl Eq for PageRef {}
impl Eq for SnapRef {}
impl Eq for EmbedRef {}

impl SnapRef {
    /// The "none" reference of the ABI, `{index 0, generation 0}`.
    pub const NONE: SnapRef = SnapRef {
        index: 0,
        generation: 0,
    };
}

abi_struct! {
    /// `rt_sample_spec`. Greedy has `temperature`, `top_p`, `top_k`, `seed` all
    /// zero; seeded has a finite `temperature` > 0 and `0 < top_p <= 1`.
    Sample = "rt_sample_spec" {
        kind: u32 = "uint32_t",
        temperature: f32 = "float",
        top_p: f32 = "float",
        top_k: u32 = "uint32_t",
        seed: u64 = "uint64_t",
    }
}

abi_struct! {
    /// `rt_embed_span`: continuous input rows for part of one query.
    EmbedSpan = "rt_embed_span" {
        query_offset: u32 = "uint32_t",
        rows: u32 = "uint32_t",
        embed: EmbedRef = "rt_embed_ref",
        embed_row: u32 = "uint32_t",
        reserved: u32 = "uint32_t",
    }
}

abi_struct! {
    /// `rt_seq_plan`: one sequence's work in a step.
    SeqPlan = "rt_seq_plan" {
        seq_id: u64 = "uint64_t",
        query_len: u32 = "uint32_t",
        context_len: u32 = "uint32_t",
        /// [`StepPlan::build`] sets it to `context_len`.
        first_position: u32 = "uint32_t",
        /// Start of this sequence's pages in the plan's block table.
        block_offset: u32 = "uint32_t",
        block_count: u32 = "uint32_t",
        /// 0, or [`RT_SEQ_RELAY`] ([`StepPlan::with_relay`]).
        flags: u32 = "uint32_t",
        snapshot_in: SnapRef = "rt_snapshot_ref",
        snapshot_out: SnapRef = "rt_snapshot_ref",
        sample: Sample = "rt_sample_spec",
        draft_offset: u32 = "uint32_t",
        draft_count: u32 = "uint32_t",
        emit_logits: u32 = "uint32_t",
        reserved: u32 = "uint32_t",
        /// The header says "must be 0" and the engine's validator refuses
        /// anything else (it takes token ids only). [`StepPlan::build`]
        /// packs a [`SeqStep`]'s spans here all the same, and `om-drive`
        /// (module `map`) refuses such a plan by name before it reaches the
        /// engine; the scheduler's machine plans none.
        embed_offset: u32 = "uint32_t",
        /// As `embed_offset`.
        embed_count: u32 = "uint32_t",
    }
}

abi_struct! {
    /// `rt_seq_result`: the engine's answer for one sequence of a step.
    SeqResult = "rt_seq_result" {
        seq_id: u64 = "uint64_t",
        /// Start of this row's slice of [`StepResult::tokens`].
        token_offset: u32 = "uint32_t",
        token_count: u32 = "uint32_t",
        accepted_drafts: u32 = "uint32_t",
        status: i32 = "int32_t",
        snapshot_out: SnapRef = "rt_snapshot_ref",
    }
}

impl Eq for SeqResult {}

/// `rt_step_plan`, as `(name, C type)` in header order. Every pointer is a
/// `Vec` in [`StepPlan`] and its count field is that `Vec`'s length:
/// `seq_count` = `seqs.len()`, `token_count` = `tokens.len()` (and
/// `cu_seqlens.len()` is `seq_count + 1`), `block_table_len` =
/// `block_table.len()`, `draft_token_count` = `draft_tokens.len()`,
/// `embed_span_count` = `embed_spans.len()`.
pub const STEP_PLAN_FIELDS: &[CField] = &[
    ("abi_version", "uint32_t"),
    ("mode", "uint32_t"),
    ("plan_id", "uint64_t"),
    ("seqs", "const rt_seq_plan*"),
    ("seq_count", "uint32_t"),
    ("token_count", "uint32_t"),
    ("tokens", "const uint32_t*"),
    ("cu_seqlens", "const uint32_t*"),
    ("block_table", "const rt_page_ref*"),
    ("block_table_len", "uint32_t"),
    ("draft_token_count", "uint32_t"),
    ("draft_tokens", "const uint32_t*"),
    ("embed_spans", "const rt_embed_span*"),
    ("embed_span_count", "uint32_t"),
    ("reserved_v3", "uint32_t"),
];

/// `rt_step_result`, as `(name, C type, not_carried)` in header order.
/// `not_carried` is `None` when [`StepResult`] represents the field (as a
/// field of that name, or, for a count, as the length of a `Vec`), or the
/// reason it does not. The scheduler's decisions read none of the omitted fields: they
/// are caller-provided buffer sizes (`seq_capacity`, `token_capacity`), the
/// logits buffer and its sizes (the driver hands logits to whoever asked for
/// them; they are not a scheduling input), and a reserved word.
pub const STEP_RESULT_FIELDS: &[(&str, &str, Option<&str>)] = &[
    ("plan_id", "uint64_t", None),
    ("status", "int32_t", None),
    ("seq_count", "uint32_t", None),
    ("seqs", "rt_seq_result*", None),
    (
        "seq_capacity",
        "uint32_t",
        Some("a caller buffer size, not a result"),
    ),
    (
        "token_capacity",
        "uint32_t",
        Some("a caller buffer size, not a result"),
    ),
    ("tokens", "uint32_t*", None),
    ("token_count", "uint32_t", None),
    ("reserved", "uint32_t", Some("reserved, must be 0")),
    (
        "logits",
        "float*",
        Some("logits are not a scheduling input; the driver keeps them"),
    ),
    (
        "logits_capacity",
        "uint64_t",
        Some("belongs to the logits buffer"),
    ),
    (
        "logits_count",
        "uint64_t",
        Some("belongs to the logits buffer"),
    ),
    ("encode_ns", "uint64_t", None),
    ("gpu_ns", "uint64_t", None),
    ("receipt_sha256", "uint8_t[32]", None),
];

/// A step plan: the fields of `rt_step_plan`, validated by [`StepPlan::build`].
/// The fields are private so that a plan that broke a rule cannot exist; read
/// them through the accessors.
#[derive(Clone, Debug, PartialEq)]
pub struct StepPlan {
    abi_version: u32,
    mode: u32,
    plan_id: u64,
    seqs: Vec<SeqPlan>,
    tokens: Vec<u32>,
    cu_seqlens: Vec<u32>,
    block_table: Vec<PageRef>,
    draft_tokens: Vec<u32>,
    embed_spans: Vec<EmbedSpan>,
    reserved_v3: u32,
}

impl StepPlan {
    /// `rt_step_plan::abi_version`.
    pub fn abi_version(&self) -> u32 {
        self.abi_version
    }
    /// `rt_step_plan::mode`, one `RT_MODE_*`.
    pub fn mode(&self) -> u32 {
        self.mode
    }
    /// `rt_step_plan::plan_id`.
    pub fn plan_id(&self) -> u64 {
        self.plan_id
    }
    /// `rt_step_plan::seqs` (`seq_count` is its length).
    pub fn seqs(&self) -> &[SeqPlan] {
        &self.seqs
    }
    /// `rt_step_plan::tokens`: every sequence's query tokens, concatenated
    /// (`token_count` is its length).
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    /// `rt_step_plan::cu_seqlens`: `seq_count + 1` offsets into `tokens`.
    pub fn cu_seqlens(&self) -> &[u32] {
        &self.cu_seqlens
    }
    /// `rt_step_plan::block_table` (`block_table_len` is its length).
    pub fn block_table(&self) -> &[PageRef] {
        &self.block_table
    }
    /// `rt_step_plan::draft_tokens` (`draft_token_count` is its length).
    pub fn draft_tokens(&self) -> &[u32] {
        &self.draft_tokens
    }
    /// `rt_step_plan::embed_spans` (`embed_span_count` is its length).
    pub fn embed_spans(&self) -> &[EmbedSpan] {
        &self.embed_spans
    }
    /// `rt_step_plan::reserved_v3`, always 0.
    pub fn reserved_v3(&self) -> u32 {
        self.reserved_v3
    }
    /// The query tokens of sequence `i` of the plan.
    pub fn query_tokens(&self, i: usize) -> Option<&[u32]> {
        let lo = *self.cu_seqlens.get(i)? as usize;
        let hi = *self.cu_seqlens.get(i + 1)? as usize;
        self.tokens.get(lo..hi)
    }
    /// The block table of sequence `i` of the plan.
    pub fn pages_of(&self, i: usize) -> Option<&[PageRef]> {
        let s = self.seqs.get(i)?;
        let lo = s.block_offset as usize;
        self.block_table.get(lo..lo + s.block_count as usize)
    }
    /// The drafts of sequence `i` of the plan (`draft_offset`,
    /// `draft_count` into `draft_tokens`).
    pub fn drafts_of(&self, i: usize) -> Option<&[u32]> {
        let s = self.seqs.get(i)?;
        let lo = s.draft_offset as usize;
        self.draft_tokens.get(lo..lo + s.draft_count as usize)
    }
    /// Sequence ids in plan order.
    pub fn seq_ids(&self) -> Vec<u64> {
        self.seqs.iter().map(|s| s.seq_id).collect()
    }
}

/// What the engine answered for a whole step: the fields of `rt_step_result`
/// that a scheduling decision or a replay needs ([`STEP_RESULT_FIELDS`] names
/// the rest). `encode_ns`, `gpu_ns` and `receipt_sha256` are measured values
/// and the engine's receipt: they are logged with the result so that a
/// controller can read them from the log, and the default policy reads none of
/// them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepResult {
    pub plan_id: u64,
    /// The plan status: the first failing sequence's status in plan order, or
    /// `RT_OK`.
    pub status: i32,
    /// One entry per sequence of the plan, in any order.
    pub seqs: Vec<SeqResult>,
    /// Sampled tokens of all sequences; a row names its slice.
    pub tokens: Vec<u32>,
    /// The executor's wall time in nanoseconds (the ABI's name for it).
    pub encode_ns: u64,
    /// The engine's GPU time in nanoseconds; 0 on a CPU executor.
    pub gpu_ns: u64,
    /// SHA-256 receipt of the engine step (`receipt_sha256`).
    pub receipt_sha256: [u8; 32],
}

impl StepResult {
    /// Builds the flat layout of `rt_step_result` from per-sequence answers
    /// given as `(seq_id, status, tokens)`. The plan status is the first
    /// non-`RT_OK` status in the order given, as the engine sets it. Timing
    /// and receipt are zero: they are measurements, and this constructor
    /// measures nothing.
    pub fn from_answers(plan_id: u64, answers: &[(u64, i32, Vec<u32>)]) -> StepResult {
        let mut seqs = Vec::with_capacity(answers.len());
        let mut tokens = Vec::new();
        let mut status = RT_OK;
        for (seq_id, st, toks) in answers {
            if status == RT_OK && *st != RT_OK {
                status = *st;
            }
            seqs.push(SeqResult {
                seq_id: *seq_id,
                token_offset: tokens.len() as u32,
                token_count: toks.len() as u32,
                accepted_drafts: toks.len().saturating_sub(1) as u32,
                status: *st,
                snapshot_out: SnapRef::NONE,
            });
            tokens.extend_from_slice(toks);
        }
        StepResult {
            plan_id,
            status,
            seqs,
            tokens,
            encode_ns: 0,
            gpu_ns: 0,
            receipt_sha256: [0; 32],
        }
    }

    /// The tokens a row names, or `None` if the row points outside `tokens`.
    pub fn tokens_of(&self, row: &SeqResult) -> Option<&[u32]> {
        let lo = row.token_offset as usize;
        let hi = lo.checked_add(row.token_count as usize)?;
        self.tokens.get(lo..hi)
    }
}

/// `ceil((context_len + query_len) / page_tokens)` computed in u64
/// (source `pages.rs:33`). Saturates at `u32::MAX`; `page_tokens == 0` returns
/// `u32::MAX`, a count no pool can satisfy.
pub fn pages_needed(context_len: u32, query_len: u32, page_tokens: u32) -> u32 {
    if page_tokens == 0 {
        return u32::MAX;
    }
    let span = u64::from(context_len) + u64::from(query_len);
    let pt = u64::from(page_tokens);
    let n = span / pt + u64::from(span % pt != 0);
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// How a sequence samples in one step, as the scheduler decided it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampling {
    /// Argmax: `RT_SAMPLE_GREEDY` with every other field zero.
    Greedy,
    /// Seeded; `seed` is normally `determinism::derive_seed(..)`.
    Seeded {
        seed: u64,
        /// Finite and above 0.
        temperature: f32,
        /// In (0, 1].
        top_p: f32,
        top_k: u32,
    },
}

impl Sampling {
    fn to_sample(self) -> Sample {
        match self {
            Sampling::Greedy => Sample {
                kind: RT_SAMPLE_GREEDY,
                temperature: 0.0,
                top_p: 0.0,
                top_k: 0,
                seed: 0,
            },
            Sampling::Seeded {
                seed,
                temperature,
                top_p,
                top_k,
            } => Sample {
                kind: RT_SAMPLE_SEEDED,
                temperature,
                top_p,
                top_k,
                seed,
            },
        }
    }
}

/// One sequence's work in a step before packing (source `plan.rs:94`).
#[derive(Clone, Debug, PartialEq)]
pub struct SeqStep {
    pub seq_id: u64,
    /// Query tokens processed this step, at least 1.
    pub tokens: Vec<u32>,
    /// Tokens already resident in `pages` before this step.
    pub context_len: u32,
    /// Exactly `ceil((context_len + tokens.len() + drafts.len()) / page_tokens)` pages.
    pub pages: Vec<PageRef>,
    /// Required with recurrent layers once `context_len` is above 0; refused
    /// otherwise.
    pub snapshot_in: Option<SnapRef>,
    /// Required with recurrent layers, in a slot no other sequence writes and
    /// none reads in this plan; refused without them.
    pub snapshot_out: Option<SnapRef>,
    pub sample: Sampling,
    /// Speculative draft tokens, at most 16. The core plans them only when
    /// its policy has a draft rule (packet B1-LANE), and none otherwise.
    pub drafts: Vec<u32>,
    pub emit_logits: bool,
    /// Non-empty, non-overlapping ranges of the query. `om-drive` refuses a
    /// plan that carries any.
    pub embed_spans: Vec<EmbedSpan>,
}

/// The engine shape a plan is checked against (source `plan.rs:115`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanLimits {
    /// Tokens in a page, at least 1.
    pub page_tokens: u32,
    /// Every page index is below it.
    pub page_count: u32,
    /// Every snapshot slot is below it.
    pub snapshot_count: u32,
    /// Every query and draft token is below it.
    pub vocab_size: u32,
    /// Whether snapshots are required (true) or refused (false).
    pub has_recurrent: bool,
}

/// A rejected plan: which sequence (None = the whole plan), which field, why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanError {
    /// The sequence's index in plan order.
    pub seq: Option<usize>,
    pub field: &'static str,
    pub message: String,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.seq {
            Some(i) => write!(f, "sched.plan: {} ({}, seq={i})", self.message, self.field),
            None => write!(f, "sched.plan: {} ({})", self.message, self.field),
        }
    }
}

impl std::error::Error for PlanError {}

fn bad(seq: Option<usize>, field: &'static str, message: impl Into<String>) -> PlanError {
    PlanError {
        seq,
        field,
        message: message.into(),
    }
}

fn check_snapshot(
    at: Option<usize>,
    field: &'static str,
    r: Option<SnapRef>,
    limits: &PlanLimits,
) -> Result<(), PlanError> {
    if let Some(r) = r {
        if r.index >= limits.snapshot_count {
            return Err(bad(
                at,
                field,
                format!(
                    "slot {} is outside the {} snapshot slots",
                    r.index, limits.snapshot_count
                ),
            ));
        }
        if r.generation == 0 {
            return Err(bad(at, field, "generation is 0"));
        }
    }
    Ok(())
}

impl StepPlan {
    /// Validates `seqs` against `limits` and packs them in the order given.
    /// The checks are the C++ `validate_plan`'s (source `plan.rs:149-420`);
    /// the first violation is returned.
    pub fn build(
        plan_id: u64,
        mode: Mode,
        seqs: Vec<SeqStep>,
        limits: &PlanLimits,
    ) -> Result<StepPlan, PlanError> {
        Self::validate_header(&seqs, limits)?;
        let (page_uses, snapshot_in_slots) = Self::collect_uses(&seqs);
        let (total_tokens, total_blocks) =
            Self::validate_sequences(&seqs, limits, &page_uses, &snapshot_in_slots)?;
        Ok(Self::pack(plan_id, mode, seqs, total_tokens, total_blocks))
    }

    fn validate_header(seqs: &[SeqStep], limits: &PlanLimits) -> Result<(), PlanError> {
        if limits.page_tokens == 0 {
            return Err(bad(None, "page_tokens", "page_tokens must be >= 1"));
        }
        if seqs.is_empty() {
            return Err(bad(None, "seqs", "plan has no sequences"));
        }
        if seqs.len() > MAX_SEQS_PER_PLAN {
            return Err(bad(
                None,
                "seqs",
                format!(
                    "{} sequences exceeds the limit of {MAX_SEQS_PER_PLAN}",
                    seqs.len()
                ),
            ));
        }
        Ok(())
    }

    fn collect_uses(seqs: &[SeqStep]) -> (BTreeMap<u32, Vec<usize>>, BTreeSet<u32>) {
        // Every page slot occurrence (sequence index) and every snapshot_in
        // slot, so a per-sequence check can see the whole plan.
        let mut page_uses: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut snapshot_in_slots: BTreeSet<u32> = BTreeSet::new();
        for (i, s) in seqs.iter().enumerate() {
            for p in &s.pages {
                page_uses.entry(p.index).or_default().push(i);
            }
            if let Some(r) = s.snapshot_in {
                snapshot_in_slots.insert(r.index);
            }
        }
        (page_uses, snapshot_in_slots)
    }

    fn validate_sequences(
        seqs: &[SeqStep],
        limits: &PlanLimits,
        page_uses: &BTreeMap<u32, Vec<usize>>,
        snapshot_in_slots: &BTreeSet<u32>,
    ) -> Result<(u64, u64), PlanError> {
        let mut seen_ids: BTreeSet<u64> = BTreeSet::new();
        let mut snapshot_out_slots: BTreeSet<u32> = BTreeSet::new();
        let mut total_tokens: u64 = 0;
        let mut total_blocks: u64 = 0;

        for (i, s) in seqs.iter().enumerate() {
            Self::validate_sequence(
                i,
                s,
                limits,
                page_uses,
                snapshot_in_slots,
                &mut seen_ids,
                &mut snapshot_out_slots,
                &mut total_tokens,
                &mut total_blocks,
            )?;
        }
        Ok((total_tokens, total_blocks))
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_sequence(
        i: usize,
        s: &SeqStep,
        limits: &PlanLimits,
        page_uses: &BTreeMap<u32, Vec<usize>>,
        snapshot_in_slots: &BTreeSet<u32>,
        seen_ids: &mut BTreeSet<u64>,
        snapshot_out_slots: &mut BTreeSet<u32>,
        total_tokens: &mut u64,
        total_blocks: &mut u64,
    ) -> Result<(), PlanError> {
        let at = Some(i);
        if !seen_ids.insert(s.seq_id) {
            return Err(bad(at, "seq_id", format!("duplicate seq_id {}", s.seq_id)));
        }
        Self::check_seq_tokens_and_pages(s, i, limits, page_uses, total_tokens, total_blocks)?;
        Self::check_seq_snapshots(at, s, limits, snapshot_in_slots, snapshot_out_slots)?;
        Self::check_seq_drafts(at, s, limits)?;
        Self::check_seq_sample(at, s)?;
        Self::check_seq_embeds(at, s)?;
        Ok(())
    }

    fn check_seq_tokens_and_pages(
        s: &SeqStep,
        i: usize,
        limits: &PlanLimits,
        page_uses: &BTreeMap<u32, Vec<usize>>,
        total_tokens: &mut u64,
        total_blocks: &mut u64,
    ) -> Result<(), PlanError> {
        let at = Some(i);
        let page_tokens = u64::from(limits.page_tokens);
        if s.tokens.is_empty() {
            return Err(bad(at, "tokens", "query_len must be >= 1"));
        }
        *total_tokens += s.tokens.len() as u64;
        if *total_tokens > MAX_TOKENS_PER_PLAN {
            return Err(bad(
                at,
                "tokens",
                format!("plan token count exceeds the limit of {MAX_TOKENS_PER_PLAN}"),
            ));
        }
        if let Some((k, t)) = s
            .tokens
            .iter()
            .enumerate()
            .find(|(_, &t)| t >= limits.vocab_size)
        {
            return Err(bad(
                at,
                "tokens",
                format!("token[{k}] = {t} >= vocab_size {}", limits.vocab_size),
            ));
        }
        let span = u64::from(s.context_len) + s.tokens.len() as u64;
        if span > u64::from(u32::MAX) {
            return Err(bad(
                at,
                "context_len",
                format!(
                    "context_len {} + query_len {} exceeds u32 positions",
                    s.context_len,
                    s.tokens.len()
                ),
            ));
        }
        let needed = (span + s.drafts.len() as u64).div_ceil(page_tokens);
        if s.pages.len() as u64 != needed {
            return Err(bad(
                at,
                "pages",
                format!(
                    "{} pages given, ceil(({} + {} + {} drafts) / {}) = {needed} required",
                    s.pages.len(),
                    s.context_len,
                    s.tokens.len(),
                    s.drafts.len(),
                    limits.page_tokens
                ),
            ));
        }
        *total_blocks += needed;
        if *total_blocks > MAX_BLOCK_TABLE_LEN {
            return Err(bad(
                at,
                "pages",
                format!("block table length exceeds the limit of {MAX_BLOCK_TABLE_LEN}"),
            ));
        }
        for (k, p) in s.pages.iter().enumerate() {
            if p.index >= limits.page_count {
                return Err(bad(
                    at,
                    "pages",
                    format!(
                        "pages[{k}].index {} >= page_count {}",
                        p.index, limits.page_count
                    ),
                ));
            }
            if p.generation == 0 {
                return Err(bad(at, "pages", format!("pages[{k}].generation is 0")));
            }
        }
        let first_written = u64::from(s.context_len) / page_tokens;
        for (k, p) in s.pages.iter().enumerate() {
            if (k as u64) < first_written {
                continue;
            }
            let uses = page_uses.get(&p.index).map(Vec::as_slice).unwrap_or(&[]);
            if let Some(&other) = uses.iter().find(|&&j| j != i) {
                return Err(bad(
                    at,
                    "pages",
                    format!("written page {} is also used by seq {other}", p.index),
                ));
            }
            if uses.len() > 1 {
                return Err(bad(
                    at,
                    "pages",
                    format!(
                        "written page {} appears more than once in this sequence",
                        p.index
                    ),
                ));
            }
        }
        Ok(())
    }

    fn check_seq_snapshots(
        at: Option<usize>,
        s: &SeqStep,
        limits: &PlanLimits,
        snapshot_in_slots: &BTreeSet<u32>,
        snapshot_out_slots: &mut BTreeSet<u32>,
    ) -> Result<(), PlanError> {
        check_snapshot(at, "snapshot_in", s.snapshot_in, limits)?;
        check_snapshot(at, "snapshot_out", s.snapshot_out, limits)?;
        if limits.has_recurrent {
            match (s.context_len == 0, s.snapshot_in.is_some()) {
                (true, true) => {
                    return Err(bad(at, "snapshot_in", "must be None when context_len == 0"))
                }
                (false, false) => {
                    return Err(bad(at, "snapshot_in", "required when context_len > 0"))
                }
                _ => {}
            }
            let out = match s.snapshot_out {
                Some(r) => r,
                None => {
                    return Err(bad(
                        at,
                        "snapshot_out",
                        "required when the model has recurrent layers",
                    ))
                }
            };
            if !snapshot_out_slots.insert(out.index) {
                return Err(bad(
                    at,
                    "snapshot_out",
                    format!(
                        "snapshot slot {} is the snapshot_out of another sequence",
                        out.index
                    ),
                ));
            }
            if snapshot_in_slots.contains(&out.index) {
                return Err(bad(
                    at,
                    "snapshot_out",
                    format!(
                        "snapshot slot {} is also a snapshot_in in this plan",
                        out.index
                    ),
                ));
            }
        } else {
            if s.snapshot_in.is_some() {
                return Err(bad(
                    at,
                    "snapshot_in",
                    "must be None without recurrent layers",
                ));
            }
            if s.snapshot_out.is_some() {
                return Err(bad(
                    at,
                    "snapshot_out",
                    "must be None without recurrent layers",
                ));
            }
        }
        Ok(())
    }

    fn check_seq_drafts(
        at: Option<usize>,
        s: &SeqStep,
        limits: &PlanLimits,
    ) -> Result<(), PlanError> {
        if s.drafts.len() > MAX_DRAFTS {
            return Err(bad(
                at,
                "drafts",
                format!(
                    "{} drafts exceeds the limit of {MAX_DRAFTS}",
                    s.drafts.len()
                ),
            ));
        }
        if let Some((k, t)) = s
            .drafts
            .iter()
            .enumerate()
            .find(|(_, &t)| t >= limits.vocab_size)
        {
            return Err(bad(
                at,
                "drafts",
                format!("drafts[{k}] = {t} >= vocab_size {}", limits.vocab_size),
            ));
        }
        Ok(())
    }

    fn check_seq_sample(at: Option<usize>, s: &SeqStep) -> Result<(), PlanError> {
        if let Sampling::Seeded {
            temperature, top_p, ..
        } = s.sample
        {
            if !(temperature.is_finite() && temperature > 0.0) {
                return Err(bad(
                    at,
                    "sample",
                    format!("temperature {temperature} must be finite and > 0"),
                ));
            }
            if !(top_p > 0.0 && top_p <= 1.0) {
                return Err(bad(
                    at,
                    "sample",
                    format!("top_p {top_p} must be in (0, 1]"),
                ));
            }
        }
        Ok(())
    }

    fn check_seq_embeds(at: Option<usize>, s: &SeqStep) -> Result<(), PlanError> {
        if !s.embed_spans.is_empty() {
            let qlen = s.tokens.len() as u64;
            let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(s.embed_spans.len());
            for (k, sp) in s.embed_spans.iter().enumerate() {
                if sp.rows == 0 {
                    return Err(bad(
                        at,
                        "embed_spans",
                        format!("embed_spans[{k}].rows must be >= 1"),
                    ));
                }
                if u64::from(sp.query_offset) + u64::from(sp.rows) > qlen {
                    return Err(bad(
                        at,
                        "embed_spans",
                        format!("embed_spans[{k}] range exceeds query_len {qlen}"),
                    ));
                }
                if sp.embed.generation == 0 {
                    return Err(bad(
                        at,
                        "embed_spans",
                        format!("embed_spans[{k}].embed.generation is 0"),
                    ));
                }
                intervals.push((sp.query_offset, sp.query_offset + sp.rows));
            }
            intervals.sort_unstable();
            for w in intervals.windows(2) {
                if w[1].0 < w[0].1 {
                    return Err(bad(at, "embed_spans", "overlapping query ranges"));
                }
            }
        }
        Ok(())
    }

    fn pack(
        plan_id: u64,
        mode: Mode,
        seqs: Vec<SeqStep>,
        total_tokens: u64,
        total_blocks: u64,
    ) -> StepPlan {
        // Pack. Every count was bounded above, so the u32 casts are lossless.
        let mut plan = StepPlan {
            abi_version: RT_ABI_VERSION,
            mode: mode.raw(),
            plan_id,
            seqs: Vec::with_capacity(seqs.len()),
            tokens: Vec::with_capacity(total_tokens as usize),
            cu_seqlens: Vec::with_capacity(seqs.len() + 1),
            block_table: Vec::with_capacity(total_blocks as usize),
            draft_tokens: Vec::new(),
            embed_spans: Vec::new(),
            reserved_v3: 0,
        };
        plan.cu_seqlens.push(0);
        for s in seqs {
            let row = SeqPlan {
                seq_id: s.seq_id,
                query_len: s.tokens.len() as u32,
                context_len: s.context_len,
                first_position: s.context_len,
                block_offset: plan.block_table.len() as u32,
                block_count: s.pages.len() as u32,
                flags: 0,
                snapshot_in: s.snapshot_in.unwrap_or_default(),
                snapshot_out: s.snapshot_out.unwrap_or_default(),
                sample: s.sample.to_sample(),
                draft_offset: plan.draft_tokens.len() as u32,
                draft_count: s.drafts.len() as u32,
                emit_logits: u32::from(s.emit_logits),
                reserved: 0,
                embed_offset: plan.embed_spans.len() as u32,
                embed_count: s.embed_spans.len() as u32,
            };
            plan.tokens.extend_from_slice(&s.tokens);
            plan.cu_seqlens.push(plan.tokens.len() as u32);
            plan.block_table.extend_from_slice(&s.pages);
            plan.draft_tokens.extend_from_slice(&s.drafts);
            for sp in s.embed_spans {
                plan.embed_spans.push(EmbedSpan { reserved: 0, ..sp });
            }
            plan.seqs.push(row);
        }
        plan
    }

    /// The same plan as the build of ABI version `v` wrote it.
    pub(crate) fn in_version(self, v: u32) -> StepPlan {
        StepPlan {
            abi_version: v,
            ..self
        }
    }

    /// Packet ASYNC-1. Marks the named sequences `RT_SEQ_RELAY`: each must
    /// be a decode of the one placeholder token 0 after a context, with no
    /// drafts and no embedded rows, the shape the engine's validator accepts
    /// for a relay. The checks run before the first change.
    pub fn with_relay(mut self, seq_ids: &[u64]) -> Result<StepPlan, PlanError> {
        let mut marked = BTreeSet::new();
        let mut rows = Vec::with_capacity(seq_ids.len());
        for &id in seq_ids {
            let Some(i) = self.seqs.iter().position(|s| s.seq_id == id) else {
                return Err(bad(
                    None,
                    "flags",
                    format!("relay names seq {id}, not in the plan"),
                ));
            };
            if !marked.insert(id) {
                return Err(bad(Some(i), "flags", format!("relay names seq {id} twice")));
            }
            let s = &self.seqs[i];
            if s.query_len != 1 || s.draft_count != 0 || s.embed_count != 0 || s.context_len == 0 {
                return Err(bad(
                    Some(i),
                    "flags",
                    format!(
                        "a relay needs query_len 1, no drafts, no embedded rows and a context \
                         (query_len {}, drafts {}, embeds {}, context_len {})",
                        s.query_len, s.draft_count, s.embed_count, s.context_len
                    ),
                ));
            }
            let at = self.cu_seqlens[i] as usize;
            if self.tokens[at] != 0 {
                return Err(bad(
                    Some(i),
                    "tokens",
                    format!("a relay carries the placeholder 0, not {}", self.tokens[at]),
                ));
            }
            rows.push(i);
        }
        for i in rows {
            self.seqs[i].flags = RT_SEQ_RELAY;
        }
        Ok(self)
    }

    /// Packet ASYNC-1. The plan as the engine runs it: each relay's
    /// placeholder replaced by the token `relayed` names for its sequence
    /// (the token the step run just before produced) and its flag cleared.
    /// A relay with no token there keeps the placeholder 0, flag cleared:
    /// the engine failed that sequence, and its row is not recorded.
    pub fn resolve_relays(&self, relayed: &BTreeMap<u64, u32>) -> StepPlan {
        let mut out = self.clone();
        for i in 0..out.seqs.len() {
            if out.seqs[i].flags & RT_SEQ_RELAY == 0 {
                continue;
            }
            out.seqs[i].flags &= !RT_SEQ_RELAY;
            if let Some(&t) = relayed.get(&out.seqs[i].seq_id) {
                let at = out.cu_seqlens[i] as usize;
                out.tokens[at] = t;
            }
        }
        out
    }

    /// Packet ASYNC-1. Whether any sequence is a relay.
    pub fn has_relay(&self) -> bool {
        self.seqs.iter().any(|s| s.flags & RT_SEQ_RELAY != 0)
    }

    /// Packet ASYNC-1. Whether `seqs()[i]` is a relay.
    pub fn is_relay(&self, i: usize) -> bool {
        self.seqs
            .get(i)
            .is_some_and(|s| s.flags & RT_SEQ_RELAY != 0)
    }
}
