//! Direct engine plans (no scheduler) shared by gate harnesses. Included with
//! `#[path = "common/direct.rs"] mod direct;`.
#![allow(dead_code)]

use rust_server::rt::abi;
use rust_server::rt::determinism::Mode;
use rust_server::rt::discover::ModelDesc;
use rust_server::rt::engine::Engine;
use rust_server::rt::pages::pages_needed;
use rust_server::rt::plan::{PlanLimits, Sampling, SeqStep, StepPlan};
use std::error::Error;

pub type Res<T> = Result<T, Box<dyn Error>>;

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub struct Seq {
    pub id: u64,
    pub ctx: u32,
    pub pages: Vec<abi::rt_page_ref>,
    pub snaps: [abi::rt_snapshot_ref; 2],
    pub cur: Option<usize>,
}

pub struct StepResult {
    pub tokens: Vec<Vec<u32>>,
    pub logits: Vec<Option<Vec<f32>>>,
    pub receipt: [u8; 32],
}

pub struct Direct<'a> {
    pub e: &'a Engine,
    pub limits: PlanLimits,
    pub plan_id: u64,
    pub page_tokens: u32,
}

impl<'a> Direct<'a> {
    pub fn new(e: &'a Engine, model: &ModelDesc) -> Self {
        let c = e.caps();
        let limits = PlanLimits {
            page_tokens: c.page_tokens,
            page_count: c.page_count,
            snapshot_count: c.snapshot_count,
            vocab_size: model.vocab_size,
            has_recurrent: model.has_recurrent(),
        };
        Direct { e, limits, plan_id: 0, page_tokens: c.page_tokens }
    }

    pub fn open(&self, id: u64) -> Res<Seq> {
        let s = self.e.alloc_snapshots(2)?;
        Ok(Seq { id, ctx: 0, pages: Vec::new(), snaps: [s[0], s[1]], cur: None })
    }

    pub fn close(&self, s: Seq) -> Res<()> {
        self.e.free_pages(&s.pages)?;
        self.e.free_snapshots(&s.snaps)?;
        Ok(())
    }

    /// One plan: `work[i]` query tokens for `seqs[i]`.
    pub async fn step(&mut self, seqs: &mut [&mut Seq], work: &[Vec<u32>], emit: bool) -> Res<StepResult> {
        let mut steps = Vec::new();
        for (s, toks) in seqs.iter_mut().zip(work) {
            let need = pages_needed(s.ctx, toks.len() as u32, self.page_tokens) as usize;
            if need > s.pages.len() {
                let extra = self.e.alloc_pages((need - s.pages.len()) as u32)?;
                s.pages.extend(extra);
            }
            let out = s.cur.map_or(0, |i| 1 - i);
            steps.push(SeqStep {
                seq_id: s.id,
                tokens: toks.clone(),
                context_len: s.ctx,
                pages: s.pages.clone(),
                snapshot_in: s.cur.map(|i| s.snaps[i]),
                snapshot_out: Some(s.snaps[out]),
                sample: Sampling::Greedy,
                drafts: Vec::new(),
                emit_logits: emit,
                embed_spans: Vec::new(),
            });
        }
        self.plan_id += 1;
        let plan = StepPlan::build(self.plan_id, Mode::Deterministic, steps, &self.limits).map_err(|e| format!("{e:?}"))?;
        let out = self.e.run(&plan).await?;
        let mut res = StepResult { tokens: Vec::new(), logits: Vec::new(), receipt: out.receipt };
        for (s, toks) in seqs.iter_mut().zip(work) {
            let o = out.seqs.iter().find(|o| o.seq_id == s.id).ok_or("missing seq result")?;
            if o.status != abi::RT_OK {
                return Err(format!("seq {} status {}", s.id, o.status).into());
            }
            let slot = s.cur.map_or(0, |i| 1 - i);
            s.snaps[slot] = o.snapshot_out;
            s.cur = Some(slot);
            s.ctx += toks.len() as u32;
            res.tokens.push(o.tokens.clone());
            res.logits.push(o.logits.clone());
        }
        Ok(res)
    }
}

#[allow(dead_code)]
impl<'a> Direct<'a> {
    /// One single-sequence plan with speculative drafts: query `toks`, verify `drafts`. Context
    /// advances by `toks.len()` + accepted drafts. Returns (accepted drafts + bonus token,
    /// accepted count, final-row logits when `emit`).
    pub async fn step_drafts(&mut self, s: &mut Seq, toks: &[u32], drafts: &[u32], emit: bool)
        -> Res<(Vec<u32>, u32, Option<Vec<f32>>)> {
        let need = pages_needed(s.ctx, (toks.len() + drafts.len()) as u32, self.page_tokens) as usize;
        if need > s.pages.len() {
            let extra = self.e.alloc_pages((need - s.pages.len()) as u32)?;
            s.pages.extend(extra);
        }
        let out = s.cur.map_or(0, |i| 1 - i);
        let step = SeqStep {
            seq_id: s.id,
            tokens: toks.to_vec(),
            context_len: s.ctx,
            pages: s.pages.clone(),
            snapshot_in: s.cur.map(|i| s.snaps[i]),
            snapshot_out: Some(s.snaps[out]),
            sample: Sampling::Greedy,
            drafts: drafts.to_vec(),
            emit_logits: emit,
            embed_spans: Vec::new(),
        };
        self.plan_id += 1;
        let plan = StepPlan::build(self.plan_id, Mode::Deterministic, vec![step], &self.limits).map_err(|e| format!("{e:?}"))?;
        let r = self.e.run(&plan).await?;
        let o = r.seqs.iter().find(|o| o.seq_id == s.id).ok_or("missing seq result")?;
        if o.status != abi::RT_OK {
            return Err(format!("seq {} status {}", s.id, o.status).into());
        }
        s.snaps[out] = o.snapshot_out;
        s.cur = Some(out);
        s.ctx += toks.len() as u32 + o.accepted_drafts;
        Ok((o.tokens.clone(), o.accepted_drafts, o.logits.clone()))
    }
}
