//! Step-plan builder: packs scheduler decisions into the `rt_step_plan` ABI.
//! Evidence label: PROPOSED (first-draft structure; nothing qualified).
//!
//! `StepPlan::build` checks the same invariants as the C++ `rt::validate_plan`
//! (`native/rt/rt_plan_validator.h`, `rt_abi.h` on `rt_seq_plan`, limits in
//! `rt_internal.h`) so a plan rejected by the engine is a scheduler bug, not a
//! routine event. The engine still validates independently; Rust-side checks
//! never replace C++-side checks.
//!
//! Layout produced (sequences packed in the order given):
//! - `tokens`: all query tokens concatenated; `cu_seqlens[i]..cu_seqlens[i+1]`
//!   is sequence `i`, `cu_seqlens[0] == 0`, `cu_seqlens.len() == seq_count + 1`.
//! - `block_table`: each sequence's pages concatenated; `block_offset` is the
//!   running sum of earlier sequences' `block_count`.
//! - `draft_tokens`: each sequence's drafts concatenated; `draft_offset` is the
//!   running sum of earlier sequences' `draft_count`.
//!
//! Page and snapshot conflict checks key on the slot index (not index plus
//! generation): two refs naming the same physical slot conflict whatever their
//! generations, since at most one of them can be live.

use super::abi;
use super::determinism::Mode;
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Upper bounds mirrored from `rt_internal.h` (ABI v1).
const MAX_SEQS_PER_PLAN: usize = 256;
const MAX_TOKENS_PER_PLAN: u64 = 1 << 20;
const MAX_BLOCK_TABLE_LEN: u64 = 1 << 22;
const MAX_DRAFTS: usize = 16;

/// Sampling decision for one sequence, fixed by the scheduler before submit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampling {
    /// Argmax; maps to `RT_SAMPLE_GREEDY` with every other field zero.
    Greedy,
    /// Seeded sampling; `seed` is normally `determinism::derive_seed(..)`.
    Seeded { seed: u64, temperature: f32, top_p: f32, top_k: u32 },
}

impl Sampling {
    fn to_raw(self) -> abi::rt_sample_spec {
        match self {
            Sampling::Greedy => abi::rt_sample_spec {
                kind: abi::RT_SAMPLE_GREEDY,
                temperature: 0.0,
                top_p: 0.0,
                top_k: 0,
                seed: 0,
            },
            Sampling::Seeded { seed, temperature, top_p, top_k } => abi::rt_sample_spec {
                kind: abi::RT_SAMPLE_SEEDED,
                temperature,
                top_p,
                top_k,
                seed,
            },
        }
    }
}

/// Continuous embedding span replacing query rows `[query_offset, query_offset + rows)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedSpan {
    pub query_offset: u32,
    pub rows: u32,
    pub embed: abi::rt_embed_ref,
    pub embed_row: u32,
}

/// One sequence's work in a step, as decided by the scheduler.
#[derive(Clone, Debug, PartialEq)]
pub struct SeqStep {
    pub seq_id: u64,
    /// Query tokens processed this step (>= 1).
    pub tokens: Vec<u32>,
    /// Tokens already resident in `pages` before this step.
    pub context_len: u32,
    /// Exactly `ceil((context_len + tokens.len()) / page_tokens)` pages.
    pub pages: Vec<abi::rt_page_ref>,
    pub snapshot_in: Option<abi::rt_snapshot_ref>,
    pub snapshot_out: Option<abi::rt_snapshot_ref>,
    pub sample: Sampling,
    /// Speculative draft tokens (<= 16).
    pub drafts: Vec<u32>,
    pub emit_logits: bool,
    /// Optional continuous embedding spans (ABI v3; empty for text-only).
    pub embed_spans: Vec<EmbedSpan>,
}

/// Engine shape the plan is checked against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanLimits {
    pub page_tokens: u32,
    pub page_count: u32,
    pub snapshot_count: u32,
    pub vocab_size: u32,
    pub has_recurrent: bool,
}

/// A rejected plan: which sequence (None = whole plan), which field, why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanError {
    pub seq: Option<usize>,
    pub field: &'static str,
    pub message: String,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.seq {
            Some(i) => write!(f, "invalid plan: seq {i}: {}: {}", self.field, self.message),
            None => write!(f, "invalid plan: {}: {}", self.field, self.message),
        }
    }
}

impl std::error::Error for PlanError {}

fn err(seq: Option<usize>, field: &'static str, message: impl Into<String>) -> PlanError {
    PlanError { seq, field, message: message.into() }
}

/// A validated, packed step plan. Immutable after `build`.
#[derive(Clone, Debug)]
pub struct StepPlan {
    plan_id: u64,
    mode: Mode,
    seqs: Vec<abi::rt_seq_plan>,
    tokens: Vec<u32>,
    cu_seqlens: Vec<u32>,
    block_table: Vec<abi::rt_page_ref>,
    draft_tokens: Vec<u32>,
    embed_spans: Vec<abi::rt_embed_span>,
}

fn ptr_or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() {
        std::ptr::null()
    } else {
        v.as_ptr()
    }
}

impl StepPlan {
    /// Validate `seqs` against `limits` and pack them in the given order.
    /// Checks mirror C++ `validate_plan`; the first violation is returned.
    pub fn build(
        plan_id: u64,
        mode: Mode,
        seqs: Vec<SeqStep>,
        limits: &PlanLimits,
    ) -> Result<StepPlan, PlanError> {
        if limits.page_tokens == 0 {
            return Err(err(None, "page_tokens", "page_tokens must be >= 1"));
        }
        if seqs.is_empty() {
            return Err(err(None, "seqs", "plan has no sequences"));
        }
        if seqs.len() > MAX_SEQS_PER_PLAN {
            return Err(err(
                None,
                "seqs",
                format!("{} sequences exceeds the limit of {MAX_SEQS_PER_PLAN}", seqs.len()),
            ));
        }
        let page_tokens = u64::from(limits.page_tokens);

        // Pre-pass: every page slot occurrence (seq, written?) and every
        // snapshot_in slot, so per-sequence checks can see the whole plan.
        let mut page_uses: HashMap<u32, Vec<(usize, bool)>> = HashMap::new();
        let mut snapshot_in_slots: HashSet<u32> = HashSet::new();
        for (i, s) in seqs.iter().enumerate() {
            let first_written = u64::from(s.context_len) / page_tokens;
            for (slot, p) in s.pages.iter().enumerate() {
                let written = slot as u64 >= first_written;
                page_uses.entry(p.index).or_default().push((i, written));
            }
            if let Some(r) = s.snapshot_in {
                snapshot_in_slots.insert(r.index);
            }
        }

        let mut seen_ids: HashSet<u64> = HashSet::new();
        let mut snapshot_out_slots: HashSet<u32> = HashSet::new();
        let mut total_tokens: u64 = 0;
        let mut total_blocks: u64 = 0;

        for (i, s) in seqs.iter().enumerate() {
            let at = Some(i);

            // seq_id
            if !seen_ids.insert(s.seq_id) {
                return Err(err(at, "seq_id", format!("duplicate seq_id {}", s.seq_id)));
            }

            // tokens
            if s.tokens.is_empty() {
                return Err(err(at, "tokens", "query_len must be >= 1"));
            }
            total_tokens += s.tokens.len() as u64;
            if total_tokens > MAX_TOKENS_PER_PLAN {
                return Err(err(
                    at,
                    "tokens",
                    format!("plan token count exceeds the limit of {MAX_TOKENS_PER_PLAN}"),
                ));
            }
            if let Some((k, t)) = s.tokens.iter().enumerate().find(|(_, &t)| t >= limits.vocab_size) {
                return Err(err(
                    at,
                    "tokens",
                    format!("token[{k}] = {t} >= vocab_size {}", limits.vocab_size),
                ));
            }

            // positions: every query position must fit the u32 position space.
            let span = u64::from(s.context_len) + s.tokens.len() as u64;
            if span > u64::from(u32::MAX) {
                return Err(err(
                    at,
                    "context_len",
                    format!("context_len {} + query_len {} exceeds u32 positions", s.context_len, s.tokens.len()),
                ));
            }

            // pages: count. Accepted drafts commit K/V after the query tokens, so the pages must cover
            // context + query + drafts (the executor writes up to context + query + accepted).
            let needed = (span + s.drafts.len() as u64).div_ceil(page_tokens);
            if s.pages.len() as u64 != needed {
                return Err(err(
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
            total_blocks += needed;
            if total_blocks > MAX_BLOCK_TABLE_LEN {
                return Err(err(
                    at,
                    "pages",
                    format!("block table length exceeds the limit of {MAX_BLOCK_TABLE_LEN}"),
                ));
            }
            // pages: refs
            for (k, p) in s.pages.iter().enumerate() {
                if p.index >= limits.page_count {
                    return Err(err(
                        at,
                        "pages",
                        format!("pages[{k}].index {} >= page_count {}", p.index, limits.page_count),
                    ));
                }
                if p.generation == 0 {
                    return Err(err(at, "pages", format!("pages[{k}].generation is 0")));
                }
            }
            // pages: ownership of written pages
            let first_written = u64::from(s.context_len) / page_tokens;
            for (k, p) in s.pages.iter().enumerate() {
                if (k as u64) < first_written {
                    continue;
                }
                let uses = page_uses.get(&p.index).map(Vec::as_slice).unwrap_or(&[]);
                if let Some(&(other, _)) = uses.iter().find(|(j, _)| *j != i) {
                    return Err(err(
                        at,
                        "pages",
                        format!("written page {} is also used by seq {other}", p.index),
                    ));
                }
                if uses.len() > 1 {
                    return Err(err(
                        at,
                        "pages",
                        format!("written page {} appears more than once in this sequence", p.index),
                    ));
                }
            }

            // snapshots
            check_snapshot(at, "snapshot_in", s.snapshot_in, limits)?;
            check_snapshot(at, "snapshot_out", s.snapshot_out, limits)?;
            if limits.has_recurrent {
                match (s.context_len == 0, s.snapshot_in.is_some()) {
                    (true, true) => {
                        return Err(err(at, "snapshot_in", "must be None when context_len == 0"))
                    }
                    (false, false) => {
                        return Err(err(at, "snapshot_in", "required when context_len > 0"))
                    }
                    _ => {}
                }
                let out = match s.snapshot_out {
                    Some(r) => r,
                    None => {
                        return Err(err(at, "snapshot_out", "required when the model has recurrent layers"))
                    }
                };
                if !snapshot_out_slots.insert(out.index) {
                    return Err(err(
                        at,
                        "snapshot_out",
                        format!("snapshot slot {} is the snapshot_out of another sequence", out.index),
                    ));
                }
                if snapshot_in_slots.contains(&out.index) {
                    return Err(err(
                        at,
                        "snapshot_out",
                        format!("snapshot slot {} is also a snapshot_in in this plan", out.index),
                    ));
                }
            } else {
                if s.snapshot_in.is_some() {
                    return Err(err(at, "snapshot_in", "must be None without recurrent layers"));
                }
                if s.snapshot_out.is_some() {
                    return Err(err(at, "snapshot_out", "must be None without recurrent layers"));
                }
            }

            // drafts
            if s.drafts.len() > MAX_DRAFTS {
                return Err(err(
                    at,
                    "drafts",
                    format!("{} drafts exceeds the limit of {MAX_DRAFTS}", s.drafts.len()),
                ));
            }
            if let Some((k, t)) = s.drafts.iter().enumerate().find(|(_, &t)| t >= limits.vocab_size) {
                return Err(err(
                    at,
                    "drafts",
                    format!("drafts[{k}] = {t} >= vocab_size {}", limits.vocab_size),
                ));
            }

            // sampling
            if let Sampling::Seeded { temperature, top_p, .. } = s.sample {
                if !(temperature.is_finite() && temperature > 0.0) {
                    return Err(err(at, "sample", format!("temperature {temperature} must be finite and > 0")));
                }
                if !(top_p > 0.0 && top_p <= 1.0) {
                    return Err(err(at, "sample", format!("top_p {top_p} must be in (0, 1]")));
                }
            }

            // embed spans (ABI v3)
            if !s.embed_spans.is_empty() {
                let qlen = s.tokens.len() as u64;
                let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(s.embed_spans.len());
                for (k, sp) in s.embed_spans.iter().enumerate() {
                    if sp.rows == 0 {
                        return Err(err(at, "embed_spans", format!("embed_spans[{k}].rows must be >= 1")));
                    }
                    if u64::from(sp.query_offset) + u64::from(sp.rows) > qlen {
                        return Err(err(
                            at,
                            "embed_spans",
                            format!("embed_spans[{k}] range exceeds query_len {qlen}"),
                        ));
                    }
                    if sp.embed.generation == 0 {
                        return Err(err(at, "embed_spans", format!("embed_spans[{k}].embed.generation is 0")));
                    }
                    intervals.push((sp.query_offset, sp.query_offset + sp.rows));
                }
                intervals.sort_unstable();
                for w in intervals.windows(2) {
                    if w[1].0 < w[0].1 {
                        return Err(err(at, "embed_spans", "overlapping query ranges"));
                    }
                }
            }
        }

        // Pack. All counts were bounded above, so the u32 casts are lossless.
        let mut plan = StepPlan {
            plan_id,
            mode,
            seqs: Vec::with_capacity(seqs.len()),
            tokens: Vec::with_capacity(total_tokens as usize),
            cu_seqlens: Vec::with_capacity(seqs.len() + 1),
            block_table: Vec::with_capacity(total_blocks as usize),
            draft_tokens: Vec::new(),
            embed_spans: Vec::new(),
        };
        plan.cu_seqlens.push(0);
        for s in seqs {
            let row = abi::rt_seq_plan {
                seq_id: s.seq_id,
                query_len: s.tokens.len() as u32,
                context_len: s.context_len,
                first_position: s.context_len,
                block_offset: plan.block_table.len() as u32,
                block_count: s.pages.len() as u32,
                flags: 0,
                snapshot_in: s.snapshot_in.unwrap_or_default(),
                snapshot_out: s.snapshot_out.unwrap_or_default(),
                sample: s.sample.to_raw(),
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
                plan.embed_spans.push(abi::rt_embed_span {
                    query_offset: sp.query_offset,
                    rows: sp.rows,
                    embed: sp.embed,
                    embed_row: sp.embed_row,
                    reserved: 0,
                });
            }
            plan.seqs.push(row);
        }
        Ok(plan)
    }

    /// Raw ABI view of this plan for `rt_submit`.
    ///
    /// The pointers borrow `self`: the returned value is valid only while
    /// `self` is alive and neither moved nor mutated (`StepPlan` exposes no
    /// mutation after `build`). `rt_submit` deep-copies the plan, so the view
    /// need not outlive that call. A pointer is null exactly when its vector
    /// is empty, in which case its count is 0 (only `draft_tokens` and
    /// `embed_spans` can be empty for a built plan).
    pub fn as_raw(&self) -> abi::rt_step_plan {
        abi::rt_step_plan {
            abi_version: abi::RT_ABI_VERSION,
            mode: self.mode.raw(),
            plan_id: self.plan_id,
            seqs: ptr_or_null(&self.seqs),
            seq_count: self.seqs.len() as u32,
            token_count: self.tokens.len() as u32,
            tokens: ptr_or_null(&self.tokens),
            cu_seqlens: ptr_or_null(&self.cu_seqlens),
            block_table: ptr_or_null(&self.block_table),
            block_table_len: self.block_table.len() as u32,
            draft_token_count: self.draft_tokens.len() as u32,
            draft_tokens: ptr_or_null(&self.draft_tokens),
            embed_spans: ptr_or_null(&self.embed_spans),
            embed_span_count: self.embed_spans.len() as u32,
            reserved_v3: 0,
        }
    }

    pub fn plan_id(&self) -> u64 {
        self.plan_id
    }

    pub fn seq_count(&self) -> usize {
        self.seqs.len()
    }

    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn seq_ids(&self) -> Vec<u64> {
        self.seqs.iter().map(|s| s.seq_id).collect()
    }

    /// Upper bound on sampled tokens: `sum(draft_count + 1)`.
    pub fn max_output_tokens(&self) -> usize {
        self.seqs.iter().map(|s| s.draft_count as usize + 1).sum()
    }

    /// Number of sequences with `emit_logits` set.
    pub fn logits_rows(&self) -> usize {
        self.seqs.iter().filter(|s| s.emit_logits != 0).count()
    }

    /// Packed per-sequence rows, in plan order (read-only view).
    pub fn seqs(&self) -> &[abi::rt_seq_plan] {
        &self.seqs
    }

    /// Packed query tokens; sequence `i` owns `tokens()[cu_seqlens()[i]..cu_seqlens()[i + 1]]`.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn cu_seqlens(&self) -> &[u32] {
        &self.cu_seqlens
    }

    pub fn block_table(&self) -> &[abi::rt_page_ref] {
        &self.block_table
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }
}

fn check_snapshot(
    at: Option<usize>,
    field: &'static str,
    r: Option<abi::rt_snapshot_ref>,
    limits: &PlanLimits,
) -> Result<(), PlanError> {
    if let Some(r) = r {
        if r.generation == 0 {
            return Err(err(at, field, "generation is 0 (use None for no snapshot)"));
        }
        if r.index >= limits.snapshot_count {
            return Err(err(
                at,
                field,
                format!("index {} >= snapshot_count {}", r.index, limits.snapshot_count),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pg(index: u32) -> abi::rt_page_ref {
        abi::rt_page_ref { index, generation: 1 }
    }

    fn snap(index: u32) -> abi::rt_snapshot_ref {
        abi::rt_snapshot_ref { index, generation: 1 }
    }

    fn limits() -> PlanLimits {
        PlanLimits { page_tokens: 4, page_count: 64, snapshot_count: 16, vocab_size: 100, has_recurrent: false }
    }

    fn rec_limits() -> PlanLimits {
        PlanLimits { has_recurrent: true, ..limits() }
    }

    /// A prefill of `n` tokens on pages starting at `first_page`.
    fn seq(seq_id: u64, n: usize, first_page: u32) -> SeqStep {
        let pages = (0..(n as u32).div_ceil(4)).map(|k| pg(first_page + k)).collect();
        SeqStep {
            seq_id,
            tokens: (0..n as u32).map(|t| t % 100).collect(),
            context_len: 0,
            pages,
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: Vec::new(),
            emit_logits: false,
            embed_spans: Vec::new(),
        }
    }

    fn build(seqs: Vec<SeqStep>, l: &PlanLimits) -> Result<StepPlan, PlanError> {
        StepPlan::build(7, Mode::Deterministic, seqs, l)
    }

    fn rejects(seqs: Vec<SeqStep>, l: &PlanLimits, seq: Option<usize>, field: &str) {
        match build(seqs, l) {
            Ok(_) => panic!("expected rejection on {field}"),
            Err(e) => {
                assert_eq!(e.field, field, "{e}");
                assert_eq!(e.seq, seq, "{e}");
            }
        }
    }

    #[test]
    fn accepts_basic_plan_and_packs_layout() {
        let mut a = seq(10, 5, 0); // pages 0,1
        a.drafts = vec![1, 2];
        a.emit_logits = true;
        let b = seq(11, 3, 2); // page 2
        let mut c = seq(12, 9, 3); // pages 3,4,5
        c.drafts = vec![9];
        let p = build(vec![a, b, c], &limits()).expect("valid");
        assert_eq!(p.plan_id(), 7);
        assert_eq!(p.seq_count(), 3);
        assert_eq!(p.token_count(), 17);
        assert_eq!(p.seq_ids(), vec![10, 11, 12]);
        assert_eq!(p.cu_seqlens, vec![0, 5, 8, 17]);
        let offs: Vec<(u32, u32)> = p.seqs.iter().map(|s| (s.block_offset, s.block_count)).collect();
        assert_eq!(offs, vec![(0, 2), (2, 1), (3, 3)]);
        let drafts: Vec<(u32, u32)> = p.seqs.iter().map(|s| (s.draft_offset, s.draft_count)).collect();
        assert_eq!(drafts, vec![(0, 2), (2, 0), (2, 1)]);
        assert_eq!(p.draft_tokens, vec![1, 2, 9]);
        assert_eq!(p.max_output_tokens(), 3 + 1 + 2);
        assert_eq!(p.logits_rows(), 1);
        for s in &p.seqs {
            assert_eq!(s.first_position, s.context_len);
            assert_eq!(s.flags, 0);
            assert_eq!(s.reserved, 0);
        }
    }

    #[test]
    fn as_raw_counts_and_pointers_consistent() {
        let mut a = seq(1, 6, 0);
        a.drafts = vec![3];
        let p = build(vec![a, seq(2, 2, 2)], &limits()).expect("valid");
        let r = p.as_raw();
        assert_eq!(r.abi_version, abi::RT_ABI_VERSION);
        assert_eq!(r.mode, abi::RT_MODE_DETERMINISTIC);
        assert_eq!(r.plan_id, 7);
        assert_eq!(r.seq_count as usize, p.seqs.len());
        assert_eq!(r.token_count as usize, p.tokens.len());
        assert_eq!(r.block_table_len as usize, p.block_table.len());
        assert_eq!(r.draft_token_count, 1);
        assert_eq!(r.seqs, p.seqs.as_ptr());
        assert_eq!(r.tokens, p.tokens.as_ptr());
        assert_eq!(r.cu_seqlens, p.cu_seqlens.as_ptr());
        assert_eq!(r.block_table, p.block_table.as_ptr());
        assert_eq!(r.draft_tokens, p.draft_tokens.as_ptr());
        assert_eq!(p.cu_seqlens[p.seqs.len()], r.token_count);

        let q = StepPlan::build(1, Mode::Fast, vec![seq(1, 1, 0)], &limits()).expect("valid");
        let r = q.as_raw();
        assert_eq!(r.mode, abi::RT_MODE_FAST);
        assert_eq!(r.draft_token_count, 0);
        assert!(r.draft_tokens.is_null());
    }

    #[test]
    fn sampling_maps_to_raw() {
        let mut a = seq(1, 1, 0);
        a.sample = Sampling::Seeded { seed: 99, temperature: 0.7, top_p: 0.9, top_k: 40 };
        let p = build(vec![a, seq(2, 1, 1)], &limits()).expect("valid");
        let s = p.seqs[0].sample;
        assert_eq!((s.kind, s.temperature, s.top_p, s.top_k, s.seed), (abi::RT_SAMPLE_SEEDED, 0.7, 0.9, 40, 99));
        assert_eq!(p.seqs[1].sample, abi::rt_sample_spec::default());
        assert_eq!(p.seqs[1].sample.kind, abi::RT_SAMPLE_GREEDY);
    }

    #[test]
    fn rejects_zero_page_tokens() {
        let l = PlanLimits { page_tokens: 0, ..limits() };
        rejects(vec![seq(1, 1, 0)], &l, None, "page_tokens");
    }

    #[test]
    fn plan_size_rule() {
        rejects(vec![], &limits(), None, "seqs");
        let l = PlanLimits { page_count: 1024, ..limits() };
        let ok: Vec<SeqStep> = (0..256).map(|i| seq(i, 1, i as u32)).collect();
        assert!(build(ok, &l).is_ok());
        let over: Vec<SeqStep> = (0..257).map(|i| seq(i, 1, i as u32)).collect();
        rejects(over, &l, None, "seqs");
    }

    #[test]
    fn empty_tokens_rejected() {
        let mut a = seq(1, 1, 0);
        a.tokens.clear();
        a.pages.clear();
        rejects(vec![a], &limits(), Some(0), "tokens");
    }

    #[test]
    fn token_total_rule() {
        let l = PlanLimits { page_tokens: 1 << 20, page_count: 4, ..limits() };
        let mk = |id: u64, n: usize, page: u32| SeqStep {
            tokens: vec![0; n],
            pages: vec![pg(page)],
            ..seq(id, 1, page)
        };
        assert!(build(vec![mk(1, 1 << 20, 0)], &l).is_ok());
        rejects(vec![mk(1, (1 << 20) - 1, 0), mk(2, 2, 1)], &l, Some(1), "tokens");
    }

    #[test]
    fn vocab_rule() {
        let mut a = seq(1, 2, 0);
        a.tokens = vec![0, 99];
        assert!(build(vec![a.clone()], &limits()).is_ok());
        a.tokens = vec![0, 100];
        rejects(vec![a], &limits(), Some(0), "tokens");
    }

    #[test]
    fn unique_seq_id_rule() {
        rejects(vec![seq(5, 1, 0), seq(5, 1, 1)], &limits(), Some(1), "seq_id");
    }

    #[test]
    fn page_count_rule() {
        // context 4 + query 1 = 5 tokens -> 2 pages of 4.
        let mut a = seq(1, 1, 0);
        a.context_len = 4;
        a.pages = vec![pg(0), pg(1)];
        assert!(build(vec![a.clone()], &limits()).is_ok());
        a.pages = vec![pg(0)];
        rejects(vec![a.clone()], &limits(), Some(0), "pages");
        a.pages = vec![pg(0), pg(1), pg(2)];
        rejects(vec![a], &limits(), Some(0), "pages");
        // u64 math: context_len near u32::MAX does not overflow.
        let mut b = seq(2, 1, 0);
        b.context_len = u32::MAX - 1;
        rejects(vec![b], &limits(), Some(0), "pages");
    }

    #[test]
    fn position_overflow_rejected() {
        // With huge pages the page-count rule alone would accept this.
        let l = PlanLimits { page_tokens: 1 << 31, ..limits() };
        let mut a = seq(1, 1, 0);
        a.pages = vec![pg(0), pg(1)];
        // span = u32::MAX: 2 pages of 2^31, last position fits.
        a.context_len = u32::MAX - 1;
        assert!(build(vec![a.clone()], &l).is_ok());
        // span = 2^32: still 2 pages, but the last position does not fit.
        a.context_len = u32::MAX;
        rejects(vec![a], &l, Some(0), "context_len");
    }

    #[test]
    fn page_ref_rules() {
        let mut a = seq(1, 1, 0);
        a.pages = vec![pg(63)];
        assert!(build(vec![a.clone()], &limits()).is_ok());
        a.pages = vec![pg(64)];
        rejects(vec![a.clone()], &limits(), Some(0), "pages");
        a.pages = vec![abi::rt_page_ref { index: 3, generation: 0 }];
        rejects(vec![a], &limits(), Some(0), "pages");
    }

    #[test]
    fn shared_read_only_prefix_pages_accepted() {
        // Both sequences read full prefix pages 0,1 (context 8) and write their own page.
        let mk = |id: u64, own: u32| SeqStep {
            context_len: 8,
            pages: vec![pg(0), pg(1), pg(own)],
            ..seq(id, 1, own)
        };
        assert!(build(vec![mk(1, 2), mk(2, 3)], &limits()).is_ok());
    }

    #[test]
    fn written_page_shared_rejected() {
        // Seq 1 writes page 1 (context 6 -> block 1 partially filled) which seq 0 reads.
        let a = SeqStep { context_len: 8, pages: vec![pg(0), pg(1), pg(2)], ..seq(1, 1, 2) };
        let b = SeqStep { context_len: 6, pages: vec![pg(0), pg(1)], ..seq(2, 1, 1) };
        rejects(vec![a, b], &limits(), Some(1), "pages");
        // Two sequences writing the same fresh page.
        rejects(vec![seq(1, 1, 5), seq(2, 1, 5)], &limits(), Some(0), "pages");
    }

    #[test]
    fn written_page_twice_in_own_table_rejected() {
        let mut a = seq(1, 8, 0);
        a.pages = vec![pg(4), pg(4)];
        rejects(vec![a], &limits(), Some(0), "pages");
        // Read-only page also appearing as this sequence's written page.
        let b = SeqStep { context_len: 4, pages: vec![pg(4), pg(4)], ..seq(2, 1, 4) };
        rejects(vec![b], &limits(), Some(0), "pages");
    }

    #[test]
    fn recurrent_rules() {
        let l = rec_limits();
        let mut a = seq(1, 1, 0);
        a.snapshot_out = Some(snap(0));
        assert!(build(vec![a.clone()], &l).is_ok());
        // snapshot_out required.
        let mut b = a.clone();
        b.snapshot_out = None;
        rejects(vec![b], &l, Some(0), "snapshot_out");
        // snapshot_in must be None when context_len == 0.
        let mut c = a.clone();
        c.snapshot_in = Some(snap(1));
        rejects(vec![c], &l, Some(0), "snapshot_in");
        // snapshot_in required when context_len > 0.
        let mut d = SeqStep { context_len: 4, pages: vec![pg(0), pg(1)], ..a.clone() };
        rejects(vec![d.clone()], &l, Some(0), "snapshot_in");
        d.snapshot_in = Some(snap(1));
        assert!(build(vec![d], &l).is_ok());
        // Without recurrent layers both must be None.
        rejects(vec![a.clone()], &limits(), Some(0), "snapshot_out");
        let mut e = seq(1, 1, 0);
        e.snapshot_in = Some(snap(0));
        rejects(vec![e], &limits(), Some(0), "snapshot_in");
    }

    #[test]
    fn snapshot_ref_rules() {
        let l = rec_limits();
        let mut a = seq(1, 1, 0);
        a.snapshot_out = Some(snap(15));
        assert!(build(vec![a.clone()], &l).is_ok());
        a.snapshot_out = Some(snap(16));
        rejects(vec![a.clone()], &l, Some(0), "snapshot_out");
        a.snapshot_out = Some(abi::rt_snapshot_ref { index: 2, generation: 0 });
        rejects(vec![a], &l, Some(0), "snapshot_out");
    }

    #[test]
    fn snapshot_out_unique_and_not_an_input() {
        let l = rec_limits();
        let mut a = seq(1, 1, 0);
        a.snapshot_out = Some(snap(3));
        let mut b = seq(2, 1, 1);
        b.snapshot_out = Some(snap(3));
        rejects(vec![a.clone(), b], &l, Some(1), "snapshot_out");
        // Seq 1 reads slot 3 which seq 0 writes.
        let c = SeqStep {
            context_len: 4,
            pages: vec![pg(2), pg(3)],
            snapshot_in: Some(snap(3)),
            snapshot_out: Some(snap(4)),
            ..seq(2, 1, 2)
        };
        rejects(vec![a, c.clone()], &l, Some(0), "snapshot_out");
        // In-place (in == out) is also rejected.
        let mut d = c;
        d.snapshot_out = Some(snap(3));
        rejects(vec![d], &l, Some(0), "snapshot_out");
    }

    #[test]
    fn draft_rules() {
        let mut a = seq(1, 1, 0);
        a.drafts = vec![1; 16];
        // Pages must cover context + query + drafts (accepted drafts commit K/V).
        a.pages = (0..(1u32 + 16).div_ceil(4)).map(pg).collect();
        assert!(build(vec![a.clone()], &limits()).is_ok());
        let mut short = a.clone();
        short.pages.pop();
        rejects(vec![short], &limits(), Some(0), "pages");
        a.drafts = vec![1; 17];
        rejects(vec![a.clone()], &limits(), Some(0), "drafts");
        a.drafts = vec![100];
        a.pages = (0..(1u32 + 1).div_ceil(4)).map(pg).collect();
        rejects(vec![a], &limits(), Some(0), "drafts");
    }

    #[test]
    fn seeded_sampling_rules() {
        let with = |temperature: f32, top_p: f32| SeqStep {
            sample: Sampling::Seeded { seed: 1, temperature, top_p, top_k: 0 },
            ..seq(1, 1, 0)
        };
        assert!(build(vec![with(1.0, 1.0)], &limits()).is_ok());
        assert!(build(vec![with(0.01, 0.001)], &limits()).is_ok());
        for (t, p) in [
            (0.0, 1.0),
            (-1.0, 1.0),
            (f32::NAN, 1.0),
            (f32::INFINITY, 1.0),
            (1.0, 0.0),
            (1.0, 1.0001),
            (1.0, f32::NAN),
            (1.0, -0.5),
        ] {
            rejects(vec![with(t, p)], &limits(), Some(0), "sample");
        }
    }

    #[test]
    fn embed_span_rules() {
        let mut a = seq(1, 4, 0);
        let er = abi::rt_embed_ref { index: 0, generation: 1 };
        a.embed_spans = vec![
            EmbedSpan { query_offset: 0, rows: 2, embed: er, embed_row: 0 },
            EmbedSpan { query_offset: 2, rows: 2, embed: er, embed_row: 2 },
        ];
        let p = build(vec![a.clone()], &limits()).expect("valid non-overlapping spans");
        let raw = p.as_raw();
        assert_eq!(raw.embed_span_count, 2);
        assert_eq!(p.seqs()[0].embed_count, 2);

        let mut b = seq(1, 4, 0);
        b.embed_spans = vec![EmbedSpan { query_offset: 0, rows: 0, embed: er, embed_row: 0 }];
        rejects(vec![b], &limits(), Some(0), "embed_spans");

        let mut c = seq(1, 4, 0);
        c.embed_spans = vec![EmbedSpan { query_offset: 3, rows: 2, embed: er, embed_row: 0 }];
        rejects(vec![c], &limits(), Some(0), "embed_spans");

        let mut d = seq(1, 4, 0);
        d.embed_spans = vec![EmbedSpan { query_offset: 0, rows: 1, embed: abi::rt_embed_ref { index: 0, generation: 0 }, embed_row: 0 }];
        rejects(vec![d], &limits(), Some(0), "embed_spans");

        let mut e = seq(1, 4, 0);
        e.embed_spans = vec![
            EmbedSpan { query_offset: 0, rows: 2, embed: er, embed_row: 0 },
            EmbedSpan { query_offset: 1, rows: 2, embed: er, embed_row: 0 },
        ];
        rejects(vec![e], &limits(), Some(0), "embed_spans");
    }
}
