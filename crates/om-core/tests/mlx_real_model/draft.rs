//! Packet DRAFT-M1 (ONE_MIND.md 3.7.21) on the real checkpoints: a server that
//! drafts attaches under [`TestArm::Verify`], asks for ranks, and mixes verify
//! passes with single steps, some of them enqueued ahead. Whatever is drafted,
//! right or wrong, the tokens, the pages, the recurrent state and the ranks are
//! those of an engine that never drafts.
//!
//! On the CPU build the K/V are gathered and the products are MLX's own: the
//! Metal kernels are not what this checks there; on Metal the same test runs them.
//!
//! Provenance: written in this repository (2026-12-28, packet DRAFT-M1).

use super::residency::prompt;
use super::{mlx_engine, real, served_read, settings, Real};
use om_engine_ir::model::Mixer;
use om_engine_sys::engine::{
    Engine, MlxSettings, PageId, PoolConfig, Sample, SeqPlan, SnapshotId, StepPlan, TestArm,
    TOP_IDS,
};

const PAGE: usize = 16;
const PROMPT: usize = 27;
const NEW: usize = 34;
const POOL: PoolConfig = PoolConfig {
    page_tokens: PAGE as u32,
    page_count: 6,
    snapshot_count: 2,
    max_in_flight: 1,
};

/// One pass after another: how many tokens are drafted, how many of the first
/// of them are right, and whether the step after it is held back.
const PASSES: [(usize, usize, bool); 14] = [
    (0, 0, false),
    (0, 0, true),
    (3, 3, false),
    (1, 1, true),
    (1, 0, false),
    (0, 0, false),
    // Sent although a step was enqueued ahead: that one is discarded.
    (7, 5, false),
    (3, 0, true),
    (7, 7, true),
    (3, 1, false),
    (0, 0, true),
    (1, 1, false),
    (0, 0, false),
    (0, 0, false),
];

fn open(real: &Real, test_arm: TestArm, ranks: bool) -> Engine {
    let settings = MlxSettings {
        test_arm,
        ..settings(served_read())
    };
    let mut e = mlx_engine(&real.identity, real.checkpoint(), &settings, POOL)
        .unwrap_or_else(|e| panic!("{e}"));
    e.set_overlap(true).unwrap();
    e.set_state_residency(true).unwrap();
    e.set_tops(ranks).unwrap();
    e
}

/// The likeliest tokens of one row and, for the last row of a step, their odds.
type Ranked = ([u32; TOP_IDS], Option<Vec<(u32, u32)>>);

struct Text {
    engine: Engine,
    /// Bytes of one head's keys, or values, in a page: `PAGE` positions.
    head: usize,
    pages: Vec<PageId>,
    snaps: Vec<SnapshotId>,
    steps: usize,
    /// The prompt and what was generated.
    tokens: Vec<u32>,
    ranks: Vec<Ranked>,
    /// (length of the text, state, pages) after each step.
    left: Vec<(usize, Vec<u8>, Vec<Vec<u8>>)>,
}

impl Text {
    fn new(real: &Real, test_arm: TestArm, ranks: bool) -> Text {
        let mut engine = open(real, test_arm, ranks);
        let layers = &real.ck.description.layers;
        let dim = layers.iter().find_map(|l| match &l.mixer {
            Mixer::Attention(a) => Some(a.head_dim as usize),
            _ => None,
        });
        let pages = engine.alloc_pages(POOL.page_count).unwrap();
        let snaps = engine.alloc_snapshots(2).unwrap();
        let mut t = Text {
            engine,
            head: PAGE * dim.unwrap() * size_of::<u16>(),
            pages,
            snaps,
            steps: 0,
            tokens: prompt(0, PROMPT),
            ranks: Vec::new(),
            left: Vec::new(),
        };
        t.step(0, PAGE, &[]);
        t.step(PAGE, PROMPT - PAGE, &[]);
        t
    }

    /// Runs `rows` tokens of the text from `at` with `drafts` after them.
    /// The first chunk of a prompt gives a token nobody reads.
    fn step(&mut self, at: usize, rows: usize, drafts: &[u32]) -> u32 {
        let end = at + rows + drafts.len();
        let plan = StepPlan {
            plan_id: self.steps as u64 + 1,
            seqs: vec![SeqPlan {
                seq_id: 1,
                context_len: at as u32,
                tokens: self.tokens[at..at + rows].to_vec(),
                pages: self.pages[..end.div_ceil(PAGE)].to_vec(),
                snapshot_in: (self.steps > 0).then(|| self.snaps[(self.steps + 1) % 2]),
                snapshot_out: Some(self.snaps[self.steps % 2]),
                sample: Sample::Greedy,
                emit_logits: false,
            }],
        };
        let got = self.engine.run_drafted(&plan, drafts).unwrap();
        assert_eq!(got.status, 0, "{}", got.failure);
        let snap = self.snaps[self.steps % 2];
        self.steps += 1;
        if at + rows < self.tokens.len() {
            return 0;
        }
        self.tokens.extend(&got.seqs[0].tokens);
        if let Some(t) = got.tops.first() {
            let last = t.rows.len() - 1;
            let odds = |i| (i == last).then(|| t.last.clone());
            self.ranks
                .extend(t.rows.iter().enumerate().map(|(i, r)| (*r, odds(i))));
        }
        // The pool holds the text but for its last token.
        let held = self.tokens.len() - 1;
        let state = self.engine.read_snapshot(snap).unwrap();
        // What is behind the text a rejected draft may have written.
        let mut read = Vec::new();
        for (b, p) in self.pages[..held.div_ceil(PAGE)].iter().enumerate() {
            let kept = (held - b * PAGE).min(PAGE) * self.head / PAGE;
            let bytes = self.engine.read_page(*p).unwrap();
            let heads = bytes.chunks_exact(self.head);
            read.push(heads.flat_map(|h| &h[..kept]).copied().collect());
        }
        self.left.push((held, state, read));
        got.seqs[0].accepted_drafts
    }
}

fn a_drafted_run_leaves_what_single_steps_leave(variable: &str) {
    let Some(real) = real(variable) else { return };
    let clock = std::time::Instant::now();
    let mut solo = Text::new(&real, TestArm::Off, true);
    while solo.tokens.len() < PROMPT + NEW {
        let at = solo.tokens.len() - 1;
        solo.step(at, 1, &[]);
    }
    // Ranks changed between steps, each time with a step enqueued ahead.
    let ranked = |k: usize| k % 3 == 2;
    let bare = {
        let mut t = Text::new(&real, TestArm::Off, false);
        for k in 0..8 {
            t.engine.set_tops(ranked(k)).unwrap();
            let at = t.tokens.len() - 1;
            t.step(at, 1, &[]);
        }
        t
    };
    let some = (0..8)
        .filter(|k| ranked(*k))
        .map(|k| solo.ranks[k + 1].clone());
    assert_eq!(bare.ranks, some.collect::<Vec<_>>());
    assert_eq!(bare.tokens, solo.tokens[..bare.tokens.len()]);
    assert_eq!(bare.left, solo.left[..bare.left.len()]);

    let mut t = Text::new(&real, TestArm::Verify, true);
    for (k, (drafts, right, hold)) in PASSES.into_iter().enumerate() {
        t.engine.hold_ahead(hold).unwrap();
        let at = t.tokens.len() - 1;
        let mut guess = solo.tokens[at + 1..][..drafts].to_vec();
        if let Some(wrong) = guess.get_mut(right) {
            *wrong ^= 1;
        }
        assert_eq!(t.step(at, 1, &guess), right as u32, "pass {k}");
    }
    let n = t.tokens.len();
    assert_eq!(t.tokens, solo.tokens[..n]);
    for (held, state, pages) in &t.left {
        let (_, s, p) = solo.left.iter().find(|l| l.0 == *held).unwrap();
        assert!(state == s, "state at {held}");
        assert!(pages == p, "pages at {held}");
    }
    for (i, (ids, odds)) in t.ranks.iter().enumerate() {
        assert_eq!(*ids, solo.ranks[i].0, "ranks of token {i}");
        if odds.is_some() {
            assert_eq!(*odds, solo.ranks[i].1, "odds of token {i}");
        }
    }
    let ahead = t.engine.overlap_stats().unwrap();
    println!(
        "{variable}: {n} tokens, {ahead:?}, in {:?}",
        clock.elapsed()
    );
    assert!(ahead.used > 0 && ahead.enqueued > ahead.used, "{ahead:?}");
}

#[test]
fn drafting_leaves_what_single_steps_leave_8bit() {
    a_drafted_run_leaves_what_single_steps_leave("OM_MLX_MODEL_8BIT");
}

#[test]
fn drafting_leaves_what_single_steps_leave_4bit() {
    a_drafted_run_leaves_what_single_steps_leave("OM_MLX_MODEL_4BIT");
}
