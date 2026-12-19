//! AUD1-M3 (ONE_MIND.md 8.4.21): a NaN in a K/V page, then a greedy step whose token the GPU picks, alone and in a
//! rows pass. Pass: that sequence fails RT_INTERNAL naming the row, the neighbour's tokens are the clean run's.
//! On the pattern of crates/om-server/tests/rows.rs. Usage: aud1-m3 <checkpoint dir>
use om_drive::{regulator_policy, unit_weights, DriveConfig, Driver};
use om_engine_sys::abi;
use om_engine_sys::engine::{PageId, Sample, SeqPlan, SnapshotId, StepPlan, StepReport};
use om_ir::regulator::Mode;
use om_server::mlx::{attach_checkpoint, plan, MlxConfig};

const CONTEXT: u32 = 256;
const PROMPT: usize = 100;
const STEPS: usize = 4;

struct Run { d: Driver, page: u32, plans: u64, ctx: [u32; 2], n: [u32; 2], next: [Vec<u32>; 2] }
impl Run {
    fn step(&mut self, who: &[(usize, usize)]) -> StepReport {
        self.plans += 1;
        let per = CONTEXT.div_ceil(self.page);
        let seqs = who.iter().map(|&(i, take)| {
            let snap = |k: u32| SnapshotId { index: 2 * i as u32 + k % 2, generation: 1 };
            SeqPlan {
                seq_id: 1 + i as u64,
                context_len: self.ctx[i],
                tokens: self.next[i][..take].to_vec(),
                pages: (0..(self.ctx[i] + take as u32).div_ceil(self.page)).map(|p| PageId { index: i as u32 * per + p, generation: 1 }).collect(),
                snapshot_in: (self.ctx[i] > 0).then(|| snap(self.n[i] + 1)),
                snapshot_out: Some(snap(self.n[i])),
                sample: Sample::Greedy,
                emit_logits: false, // the GPU picks the token
            }
        }).collect();
        let r = self.d.engine_mut().run_detailed(&StepPlan { plan_id: self.plans, seqs })
            .unwrap_or_else(|_| panic!("the engine refused the plan"));
        for (&(i, take), s) in who.iter().zip(&r.seqs) {
            if s.status == abi::RT_OK {
                self.next[i].drain(..take);
                if self.next[i].is_empty() { self.next[i].push(s.tokens[0]); }
                self.ctx[i] += take as u32;
                self.n[i] += 1;
            }
        }
        r
    }
}

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("checkpoint dir"));
    let at = attach_checkpoint(&dir).unwrap();
    let cfg = MlxConfig { context_tokens: CONTEXT, max_running: Some(2), ..MlxConfig::default() };
    let sched = plan(&at.spec.model.facts(), &at.facts, at.weights_bytes, Some(8 << 30), &cfg).unwrap();
    let mut bad = 0;
    let mut check = |name: &str, ok: bool, detail: String| { println!("{} {name}: {detail}", if ok { "ok  " } else { "FAIL" }); if !ok { bad += 1; } };
    // case: None = clean; Some(order) = NaN into sequence 0, stepped in that order
    let mut clean: Vec<Vec<u32>> = Vec::new();
    for (name, nan, who) in [("clean pass", false, vec![0usize, 1]), ("NaN alone", true, vec![0]), ("NaN first in the pass", true, vec![0, 1]), ("NaN second in the pass", true, vec![1, 0])] {
        let c = DriveConfig { regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
            sched: sched.clone(), ms_per_tick: 1, pipeline_depth: 1, length_history: om_drive::LengthHistory::Withheld };
        let mut r = Run { d: Driver::open(c, &at.spec, at.identity.clone()).unwrap(), page: sched.page_tokens, plans: 0, ctx: [0; 2], n: [0; 2],
            next: [(0..PROMPT as u32).map(|k| 1000 + 37 * k).collect(), (0..PROMPT as u32).map(|k| 2000 + 53 * k).collect()] };
        for i in 0..2 {
            for take in [r.page as usize, PROMPT - r.page as usize] {
                let rep = r.step(&[(i, take)]);
                assert_eq!(rep.status, abi::RT_OK, "prefill: {}", rep.failure);
            }
        }
        let page0 = PageId { index: 0, generation: 1 };
        let kept = r.d.engine_mut().read_page(page0).unwrap();
        if nan {
            let mut b = kept.clone();
            b[..2].copy_from_slice(&0x7fc0u16.to_le_bytes()); // bf16 NaN, first K value of token 0
            r.d.engine_mut().write_page(page0, &b).unwrap();
        }
        let plan: Vec<(usize, usize)> = who.iter().map(|&i| (i, 1)).collect();
        let mut got = vec![Vec::new(); 2];
        for t in 0..STEPS {
            let rep = r.step(&plan);
            for s in &rep.seqs {
                let i = s.seq_id as usize - 1;
                if nan && i == 0 {
                    if t == 0 { println!("     status={} failure={:?} tokens={:?}", s.status, rep.failure, s.tokens); }
                    check(name, s.status == abi::RT_INTERNAL && s.tokens.is_empty() && rep.failure.contains("seq_id=1") && rep.failure.contains("row=0"),
                        format!("step {t}, the sequence with the NaN is refused RT_INTERNAL, naming the row"));
                } else {
                    check(name, s.status == abi::RT_OK, format!("step {t}, sequence {i} status {}", s.status));
                    got[i].extend(&s.tokens);
                }
            }
        }
        let passes = r.d.engine_mut().rows_in_one_pass().unwrap();
        println!("     rows passes {passes:?}, tokens {got:?}");
        check(name, (passes.0 > 0) == (who.len() > 1), "ran as a rows pass exactly when two sequences step".into());
        if !nan { clean = got; continue; }
        if who.len() > 1 { check(name, got[1] == clean[1], "the neighbour's tokens are the clean run's".into()); }
        // With the clean bytes back, the refused sequence goes on as if nothing had happened.
        r.d.engine_mut().write_page(page0, &kept).unwrap();
        let mut after = Vec::new();
        for _ in 0..STEPS { let rep = r.step(&[(0, 1)]); check(name, rep.status == abi::RT_OK, format!("after the page is restored, status {}", rep.status)); after.extend(rep.seqs[0].tokens.clone()); }
        check(name, after == clean[0], format!("restored tokens {after:?} are the clean run's"));
    }
    println!("{}", if bad == 0 { "AUD1-M3 PASS" } else { "AUD1-M3 FAIL" });
    std::process::exit((bad != 0) as i32);
}
