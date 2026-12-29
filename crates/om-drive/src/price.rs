//! What a pass that checks a draft costs on this machine, measured by the
//! driver when it opens (packet DRAFT-ON, `ONE_MIND.md` §3.7.23).
//!
//! Provenance: written in this repository for packet DRAFT-ON, 2026-12-28,
//! after the offline measurement (`sandbox/mlx-executor/parity`,
//! `verify_time.rs`), whose cells it runs on the engine that then serves.
//!
//! The counted lane drafts where its counts and these prices find it worth
//! it, so it needs the price of a pass of 2, 4, 8 and 16 rows beside a plain
//! step, and what a plain step costs more when none was queued behind the one
//! before it. All are ratios of times read here, so they are of this chip,
//! this model and this day. The contexts are short: 128, 512 and 1,024 tokens
//! gave the same ratios (`evidence/metal4/draft-m1/stage2.txt`).
//!
//! One round runs, each from the state the prompt left: plain steps, then per
//! width one pass whose draft is right and the step after it. Every run ends
//! in a step with nothing queued behind it, so no cell starts on a busy
//! device. A first round is not counted. The least of each time is read, over
//! up to [`ROUNDS`] rounds: another program only ever adds to a time.
//!
//! The measurement writes the pages it uses back to zeros, as the pool
//! starts: the record digests whole pages, and a replay takes the prices from
//! the record and does not measure. A recurrent slot is written whole before
//! anything reads it, so the two it uses are left.

use crate::lane::{CountedLane, MLX_DRAFTS};
use crate::policy::refuse;
use om_engine_sys::engine::{Engine, PageId, Sample, SeqPlan, SnapshotId, StepPlan};
use om_ir::OmError;
use om_regulator::ir::chance::Price;
use std::time::{Duration, Instant};

/// Tokens before the first timed step.
const PROMPT: u32 = 64;
/// The longest draft a pass checks.
const MOST: u32 = MLX_DRAFTS[0] as u32;
/// Counted rounds: this many, or as many as start within the budget.
const ROUNDS: u32 = 3;
const BUDGET: Duration = Duration::from_secs(2);
/// Plain steps timed in a round.
const PLAIN: usize = 4;

struct Bench<'a> {
    engine: &'a mut Engine,
    pages: Vec<PageId>,
    /// The two recurrent slots, none for a model without recurrent layers.
    snaps: Option<[SnapshotId; 2]>,
    /// The slot the next step reads.
    at: usize,
    page_tokens: u32,
    seq: u64,
    plan: u64,
    /// The token the prompt gave and the ones after it.
    text: Vec<u32>,
    /// The state the prompt left.
    start: Vec<u8>,
}

impl Bench<'_> {
    /// One step of `tokens` after `context`, `drafts` checked in the same
    /// pass; with `last`, nothing is queued behind it.
    fn step(
        &mut self,
        context: u32,
        tokens: &[u32],
        drafts: &[u32],
        last: bool,
    ) -> Result<(Vec<u32>, Duration), OmError> {
        self.engine.hold_ahead(last)?;
        let rows = context + (tokens.len() + drafts.len()) as u32;
        self.plan += 1;
        let plan = StepPlan {
            plan_id: self.plan,
            seqs: vec![SeqPlan {
                seq_id: self.seq,
                context_len: context,
                tokens: tokens.to_vec(),
                pages: self.pages[..rows.div_ceil(self.page_tokens) as usize].to_vec(),
                snapshot_in: self.snaps.filter(|_| context > 0).map(|s| s[self.at]),
                snapshot_out: self.snaps.map(|s| s[1 - self.at]),
                sample: Sample::Greedy,
                emit_logits: false,
            }],
        };
        let clock = Instant::now();
        let report = self.engine.run_drafted(&plan, drafts);
        let took = clock.elapsed();
        let mut report = report.map_err(|e| fault("the engine ran no step", e.to_string()))?;
        if report.status != 0 || report.seqs.len() != 1 || report.seqs[0].tokens.is_empty() {
            return Err(fault(
                "a step failed",
                format!("status={}, message={:?}", report.status, report.failure),
            ));
        }
        self.at = 1 - self.at;
        Ok((std::mem::take(&mut report.seqs[0].tokens), took))
    }

    /// Back to the state the prompt left, as a new sequence.
    fn again(&mut self) -> Result<(), OmError> {
        self.engine.end_sequence(self.seq)?;
        self.seq += 1;
        self.at = 0;
        match self.snaps {
            Some(s) => self.engine.write_snapshot(s[0], &self.start),
            None => Ok(()),
        }
    }

    /// The step that takes token `i` of the text, `drafts` of the next ones
    /// checked with it: its time. Refuses other tokens than the text's, which
    /// single steps wrote.
    fn cell(&mut self, i: usize, drafts: usize, last: bool) -> Result<Duration, OmError> {
        let take = self.text[i..=i + drafts].to_vec();
        let (got, took) = self.step(PROMPT + i as u32, &take[..1], &take[1..], last)?;
        if got != self.text[i + 1..=i + 1 + drafts] {
            return Err(fault(
                "a pass that checks a draft gave other tokens than single steps; serve without drafts (--draft off)",
                format!("draft={drafts}, at={i}"),
            ));
        }
        Ok(took)
    }
}

fn fault(what: &str, detail: String) -> OmError {
    refuse("drive.price", what, detail)
}

/// The least times seen: of a plain step, and per width of the pass and of
/// the step after it.
struct Least {
    plain: Duration,
    pass: [Duration; MLX_DRAFTS.len()],
    after: Duration,
}

impl Least {
    fn new() -> Least {
        Least {
            plain: Duration::MAX,
            pass: [Duration::MAX; MLX_DRAFTS.len()],
            after: Duration::MAX,
        }
    }

    fn round(&mut self, b: &mut Bench<'_>) -> Result<(), OmError> {
        b.again()?;
        // Nothing was queued before the first of them.
        b.cell(0, 0, false)?;
        for i in 1..=PLAIN {
            self.plain = self.plain.min(b.cell(i, 0, false)?);
        }
        b.cell(PLAIN + 1, 0, true)?;
        for (least, &n) in self.pass.iter_mut().zip(&MLX_DRAFTS) {
            let n = usize::from(n);
            b.again()?;
            *least = (*least).min(b.cell(0, n, false)?);
            self.after = self.after.min(b.cell(n + 1, 0, false)?);
            b.cell(n + 2, 0, true)?;
        }
        Ok(())
    }

    /// The lane at these times: every length whose pass costs less than the
    /// plain steps it can save. `Err` says why there is none: no length is, or
    /// checking three drafts costs more than `dear` hundredths of a step.
    fn lane(&self, dear: Option<u32>) -> Result<CountedLane, String> {
        // 100 t / plain in nanoseconds, a half rounded up, at most 1e9. A plain
        // step of no time prices every pass out.
        let plain = self.plain.as_nanos();
        let hundredths = |t: Duration| {
            (200 * t.as_nanos() + plain)
                .checked_div(2 * plain)
                .map_or(1_000_000_000, |h| h.min(1_000_000_000) as u32)
        };
        let all = MLX_DRAFTS.iter().zip(self.pass).map(|(&length, t)| Price {
            length,
            hundredths: hundredths(t).max(100),
        });
        let prices: Vec<Price> = all
            .clone()
            .filter(|p| p.hundredths < 100 * (1 + u32::from(p.length)))
            .collect();
        let over = |most: &u32| all.clone().any(|p| p.length == 3 && p.hundredths > *most);
        let why = match dear.filter(over) {
            _ if prices.is_empty() => {
                "no pass costs less than the steps it can save".to_owned()
            }
            Some(most) => format!(
                "checking 3 drafts costs more than {most} hundredths of a plain step; --draft counted drafts all the same"
            ),
            None => {
                return Ok(CountedLane {
                    prices,
                    after: hundredths(self.after).saturating_sub(100).min(99),
                })
            }
        };
        let each: Vec<String> = all
            .map(|p| format!("{}={}", p.length, p.hundredths))
            .collect();
        Err(format!(
            "measured when the engine opened: {why} ({})",
            each.join(",")
        ))
    }
}

/// The counted lane at the prices `engine` has now, or none, and where that
/// came from in words. `engine` must have run nothing yet and rank its
/// tokens, `pages` and `snaps` be its pools, all free; `dear` as the lane has
/// it ([`crate::DraftSource::CountedAtOpen`]).
pub(crate) fn measure(
    engine: &mut Engine,
    pages: &[PageId],
    snaps: &[SnapshotId],
    page_tokens: u32,
    dear: Option<u32>,
) -> Result<(Option<CountedLane>, String), OmError> {
    // The longest run: the prompt, a token, the longest draft and two steps.
    let need = (PROMPT + MOST + 3).div_ceil(page_tokens) as usize;
    let recurrent = engine.caps().recurrent_layers > 0;
    let slots = snaps.first_chunk::<2>().filter(|_| recurrent).copied();
    let vocab = engine.vocab();
    if pages.len() < need || recurrent != slots.is_some() || vocab < 2 {
        return Ok((
            None,
            format!(
                "not measured: the pools hold {} pages of {need} needed and {} recurrent slots",
                pages.len(),
                snaps.len()
            ),
        ));
    }
    let mut b = Bench {
        engine,
        pages: pages[..need].to_vec(),
        snaps: slots,
        at: 1,
        page_tokens,
        seq: 1,
        plan: 0,
        text: Vec::new(),
        start: Vec::new(),
    };
    // Which tokens they are changes no step's cost.
    let prompt: Vec<u32> = (0..PROMPT).map(|i| 1 + i % (vocab - 1)).collect();
    b.text = b.step(0, &prompt, &[], true)?.0;
    if let Some(s) = slots {
        b.start = b.engine.read_snapshot(s[0])?;
    }
    let steps = MOST + 3;
    for i in 0..steps {
        let (next, _) = b.step(PROMPT + i, &[b.text[i as usize]], &[], i + 1 == steps)?;
        b.text.extend(next);
    }
    Least::new().round(&mut b)?;
    let mut least = Least::new();
    let clock = Instant::now();
    for round in 0..ROUNDS {
        if round > 0 && clock.elapsed() >= BUDGET {
            break;
        }
        least.round(&mut b)?;
    }
    b.engine.end_sequence(b.seq)?;
    b.engine.hold_ahead(false)?;
    for p in &b.pages {
        let bytes = b.engine.read_page(*p)?.len();
        b.engine.write_page(*p, &vec![0; bytes])?;
    }
    Ok(match least.lane(dear) {
        Ok(lane) => (Some(lane), "measured when the engine opened".to_owned()),
        Err(why) => (None, why),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane::DEAR;

    /// The lane at these milliseconds: a plain step, the passes of 16, 8, 4
    /// and 2 rows, and the step after one.
    fn lane(plain: u64, pass: [u64; 4], after: u64, dear: Option<u32>) -> Result<String, String> {
        let least = Least {
            plain: Duration::from_millis(plain),
            pass: pass.map(Duration::from_millis),
            after: Duration::from_millis(after),
        };
        least.lane(dear).map(|l| l.to_string())
    }

    #[test]
    fn a_length_is_priced_where_its_pass_costs_less_than_the_steps_it_can_save() {
        // The hosted M1's medians, both checkpoints: at 4 bit two rows cost
        // more than two steps.
        assert_eq!(
            lane(200, [1162, 646, 450, 362], 288, None).unwrap(),
            "15=581,7=323,3=225,1=181,after=44"
        );
        assert_eq!(
            lane(200, [1754, 974, 600, 410], 306, None).unwrap(),
            "15=877,7=487,3=300,after=53"
        );
        // A pass is never cheaper than a step, and the step after one costs
        // at most twice a step.
        assert_eq!(
            lane(100, [90, 799, 400, 200], 250, None).unwrap(),
            "15=100,7=799,after=99"
        );
        assert_eq!(
            lane(100, [1599, 800, 400, 200], 90, None).unwrap(),
            "15=1599,after=0"
        );
        let none = lane(100, [1600, 800, 400, 200], 100, None).unwrap_err();
        assert!(none.ends_with("(15=1600,7=800,3=400,1=200)"), "{none}");
        assert!(lane(0, [1, 1, 1, 1], 1, None).is_err());
    }

    #[test]
    fn unasked_there_is_no_lane_where_checking_three_drafts_is_dear() {
        // The same medians: 2.25 plain steps at 8 bit is not above the line,
        // one hundredth more is, and so are the 3.00 of 4 bit.
        let pass = |rows4| [1162, 646, rows4, 362];
        assert!(lane(200, pass(450), 288, Some(DEAR)).is_ok());
        let none = lane(200, pass(452), 288, Some(DEAR)).unwrap_err();
        assert!(none.contains("more than 225 hundredths"), "{none}");
        assert!(none.ends_with("(15=581,7=323,3=226,1=181)"), "{none}");
        assert!(lane(200, [1754, 974, 600, 410], 306, Some(DEAR)).is_err());
    }
}
