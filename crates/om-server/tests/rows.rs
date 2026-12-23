//! Packet S-7c's gate, on real weights (`mlx` feature; ONE_MIND.md §8.4.7):
//! batch equals solo, bit for bit.
//!
//! `OM_MLX_MODEL_8BIT` and `OM_MLX_MODEL_4BIT` name the two Qwen3.5-0.8B
//! folders of R-030. With a variable unset its test prints `not run` and
//! checks nothing.
//!
//! The same sequences are stepped on two engines: on one, every plan holds one
//! sequence; on the other, the plans hold several, in groups that change from
//! step to step, once with another sequence's prompt in the same plan. After
//! every step the tokens and the logits must be the same bits, and at the end
//! every byte of every page and snapshot.
//!
//! Provenance: written in this repository (2026-12-16, packet S-7c).

#[path = "common/device.rs"]
mod device;

use om_drive::{regulator_policy, unit_weights, DriveConfig, Driver};
use om_engine_sys::engine::{Engine, PageId, Sample, SeqPlan, SnapshotId, StepPlan};
use om_regulator::ir::regulator::Mode;
use om_server::mlx::{attach_checkpoint, plan_sourced, MlxConfig};
use std::path::{Path, PathBuf};

/// Prompt lengths: one token, either side of a page's end, and either side of
/// the 1,024 keys at which MLX's attention changes kernel. Nine sequences are
/// one more than a pass takes.
const PROMPTS: [usize; 9] = [1, 13, 63, 64, 65, 130, 257, 1015, 1030];
/// The sequence whose prompt ends inside a plan with the others' steps, and
/// the step it does so at.
const LATE: usize = 1;
const LATE_AT: usize = 5;
const STEPS: usize = 24;
const CONTEXT: u32 = 1088;

/// `n` tokens of two committed PR-MLX-3 texts, one after the other.
fn passage(at: usize, n: usize) -> Vec<u32> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/mlx3/held-out");
    let mut all = Vec::new();
    for name in ["held-c.u32", "held-d.u32"] {
        let path = dir.join(name);
        let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        all.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b)),
        );
    }
    all[at..at + n].to_vec()
}

/// One engine and where each sequence stands on it.
struct Run {
    driver: Driver,
    /// Tokens not yet fed.
    next: Vec<Vec<u32>>,
    context: Vec<u32>,
    steps: Vec<u32>,
    plans: u64,
    /// The attached page size (`MlxFacts::page_tokens`, packet B1-FACTS).
    page: u32,
}

impl Run {
    fn seq(&self, i: usize, take: usize, emit_logits: bool) -> SeqPlan {
        let tokens = self.next[i][..take].to_vec();
        let per = CONTEXT.div_ceil(self.page);
        let pages = (self.context[i] + take as u32).div_ceil(self.page);
        // The driver allocates both pools once, so every slot is of generation 1.
        let snap = |step: u32| SnapshotId {
            index: 2 * i as u32 + step % 2,
            generation: 1,
        };
        SeqPlan {
            seq_id: 1 + i as u64,
            context_len: self.context[i],
            tokens,
            pages: (0..pages)
                .map(|p| PageId {
                    index: i as u32 * per + p,
                    generation: 1,
                })
                .collect(),
            snapshot_in: (self.context[i] > 0).then(|| snap(self.steps[i] + 1)),
            snapshot_out: Some(snap(self.steps[i])),
            sample: Sample::Greedy,
            emit_logits,
        }
    }

    /// Runs one plan of these sequences, `take[k]` tokens each. Returns each
    /// one's token, and the logits of the sequence that asked for them.
    fn step(&mut self, who: &[(usize, usize)], logits_of: Option<usize>) -> (Vec<u32>, Vec<u32>) {
        self.plans += 1;
        let plan = StepPlan {
            plan_id: self.plans,
            seqs: who
                .iter()
                .map(|&(i, take)| self.seq(i, take, logits_of == Some(i)))
                .collect(),
        };
        let out = self.engine().run(&plan).unwrap();
        let mut tokens = Vec::new();
        for (&(i, take), s) in who.iter().zip(&out.seqs) {
            assert_eq!((s.seq_id, s.status, s.tokens.len()), (1 + i as u64, 0, 1));
            self.next[i].drain(..take);
            if self.next[i].is_empty() {
                self.next[i].push(s.tokens[0]);
            }
            self.context[i] += take as u32;
            self.steps[i] += 1;
            tokens.push(s.tokens[0]);
        }
        (tokens, out.logits.iter().map(|v| v.to_bits()).collect())
    }

    fn engine(&mut self) -> &mut Engine {
        self.driver.engine_mut()
    }

    /// Feeds a prompt alone, in the server's pieces, but for its last `keep` tokens.
    fn prefill(&mut self, i: usize, keep: usize) {
        while self.next[i].len() > keep {
            let take = (self.next[i].len() - keep).min(self.page as usize);
            let more = self.next[i].len() > take;
            self.step(&[(i, take)], None);
            if !more {
                break;
            }
        }
    }
}

/// The groups the batched engine steps at step `t`.
fn groups(t: usize, seqs: &[usize]) -> Vec<Vec<usize>> {
    let sizes: &[usize] = match t % 4 {
        0 => &[9],
        1 => &[2, 7],
        2 => &[3, 1, 5],
        _ => &[4, 5],
    };
    let mut left = seqs.to_vec();
    if t % 2 == 1 {
        left.reverse();
    }
    let mut out = Vec::new();
    for &n in sizes {
        let n = n.min(left.len());
        if n > 0 {
            out.push(left.drain(..n).collect());
        }
    }
    out
}

fn batch_equals_solo(variable: &str) {
    let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
        println!("not run ({variable} unset)");
        return;
    };
    let attached = attach_checkpoint(&dir).unwrap();
    let cfg = MlxConfig {
        context_tokens: CONTEXT,
        max_running: Some(PROMPTS.len() as u32),
        ..MlxConfig::default()
    };
    let sched = plan_sourced(
        &attached.spec.model.facts(),
        &attached.facts,
        attached.weights_bytes,
        Some(&device::stated(8 << 30)),
        &cfg,
    )
    .unwrap()
    .sched;
    assert!(sched.page_count >= PROMPTS.len() as u32 * CONTEXT.div_ceil(sched.page_tokens));
    assert!(sched.snapshot_count >= 2 * PROMPTS.len() as u32);
    let open = || {
        let cfg = DriveConfig {
            regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap())
                .unwrap(),
            sched: sched.clone(),
            ms_per_tick: 1,
            pipeline_depth: 1,
            length_history: om_drive::LengthHistory::Withheld,
            sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
            step_cost: om_drive::StepCost::Reported,
            width_seeds: None,
            activation: None,
        };
        let mut run = Run {
            driver: Driver::open(cfg, &attached.spec, attached.identity.clone()).unwrap(),
            next: (0..PROMPTS.len())
                .map(|i| passage(20 * i, PROMPTS[i]))
                .collect(),
            context: vec![0; PROMPTS.len()],
            steps: vec![0; PROMPTS.len()],
            plans: 0,
            page: sched.page_tokens,
        };
        for i in 0..PROMPTS.len() {
            run.prefill(i, if i == LATE { PROMPTS[LATE] } else { 0 });
        }
        run
    };
    let (mut solo, mut batch) = (open(), open());
    assert_eq!(batch.engine().rows_in_one_pass().unwrap(), (0, 0));

    let (mut passes, mut rows) = (0, 0);
    for t in 0..STEPS {
        // Who steps, and who shows its logits: each in turn.
        let running: Vec<usize> = (0..PROMPTS.len())
            .filter(|&i| i != LATE || t >= LATE_AT)
            .collect();
        let shown = running[t % running.len()];
        let mut alone = vec![(0, Vec::new()); PROMPTS.len()];
        for &i in &running {
            let take = solo.next[i].len();
            let (tokens, logits) = solo.step(&[(i, take)], (i == shown).then_some(i));
            alone[i] = (tokens[0], logits);
        }
        for group in groups(t, &running) {
            let who: Vec<(usize, usize)> =
                group.iter().map(|&i| (i, batch.next[i].len())).collect();
            let logits_of = group.contains(&shown).then_some(shown);
            let single = who.iter().filter(|w| w.1 == 1).count() as u64;
            // A pass takes eight rows; a ninth, left over, runs alone.
            let together = single.min(8);
            if together > 1 {
                passes += 1;
                rows += together;
            }
            let (tokens, logits) = batch.step(&who, logits_of);
            for (&i, &token) in group.iter().zip(&tokens) {
                assert_eq!(token, alone[i].0, "{variable} step {t} sequence {i}: token");
            }
            if logits_of.is_some() {
                assert!(!logits.is_empty());
                let differ = logits.iter().zip(&alone[shown].1).filter(|(a, b)| a != b);
                assert_eq!(
                    (logits.len(), differ.count()),
                    (alone[shown].1.len(), 0),
                    "{variable} step {t} sequence {shown} in {group:?}: logits that differ"
                );
            }
        }
    }
    assert_eq!(solo.engine().rows_in_one_pass().unwrap(), (0, 0));
    assert_eq!(batch.engine().rows_in_one_pass().unwrap(), (passes, rows));
    assert_eq!(solo.context, batch.context);
    for index in 0..sched.page_count {
        let page = PageId {
            index,
            generation: 1,
        };
        assert!(
            solo.engine().read_page(page).unwrap() == batch.engine().read_page(page).unwrap(),
            "{variable}: page {index} differs"
        );
    }
    for index in 0..sched.snapshot_count {
        let snap = SnapshotId {
            index,
            generation: 1,
        };
        assert!(
            solo.engine().read_snapshot(snap).unwrap()
                == batch.engine().read_snapshot(snap).unwrap(),
            "{variable}: snapshot {index} differs"
        );
    }
    println!("{variable}: {rows} sequence steps in {passes} passes equal the same steps alone");
}

#[test]
fn at_8bit_a_pass_of_several_sequences_gives_each_the_bits_it_has_alone() {
    batch_equals_solo("OM_MLX_MODEL_8BIT");
}

#[test]
fn at_4bit_a_pass_of_several_sequences_gives_each_the_bits_it_has_alone() {
    batch_equals_solo("OM_MLX_MODEL_4BIT");
}
