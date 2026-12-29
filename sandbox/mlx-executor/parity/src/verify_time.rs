//! The runner of PR-SPEC-S1 (ONE_MIND.md §6, packet SPEC-S1): what one verify
//! pass of M rows costs beside single steps on the served MLX executor, and
//! what a rejected draft adds. One process is one checkpoint. It judges
//! nothing; `scripts/bench/spec_s1_read.py` does, from the record.
//!
//! Provenance: written in this repository for packet SPEC-S1, 2026-12-19, on
//! the pattern of `verify_m.rs` (PR-VERIFY-M-1) and `decode_loop.rs` (the
//! clock). No source file is carried.
//! Consumers: scripts/bench/spec_s1.sh, scripts/bench/spec_s1_read.py.
//!
//! Usage:
//!   parity verify-time <checkpoint dir> <weights digest hex> <u32le ids file>
//!          <out file> <label> <commit hex> <rounds|dry> [ignored prefix ...]
//!
//! `dry` runs one round of every cell, checks every id and accepted length,
//! and writes `-` where a time would be: nothing of the block's numbers is
//! seen before the block is frozen.
//!
//! Every pass is run as served: no logits asked for, the GPU picks the id,
//! the overlapped step on. A pass starts from the bytes the prefill left,
//! written into freshly allocated pages and a fresh snapshot (as
//! PR-VERIFY-M-1's arms do); the writing is not timed. The draft is the solo
//! run's own next ids (`full`), or those with index k replaced so that
//! exactly k are accepted. A pass that gives other ids or another accepted
//! length than the solo run stops the process: only correct passes are timed.
//!
//! The record (written whole at the end):
//!
//!   PR-SPEC-S1 <run|dry>
//!   <head lines>
//!   solo <verify|off> <P> <round> <i> <ns>            step i after the start
//!   pass <P> <round> <M> <full|k> <ns> next <ns>      one pass, then one step
//!   end <number of pass lines>
//!
//! Round 0 is the warm-up; the reader drops it. `solo verify` is timed on the
//! engine that runs the passes (test arm Verify); `solo off` on a second
//! engine with no test arm, after the first is dropped, so the reader can say
//! whether the table carries over to the served path. The clock is
//! CLOCK_UPTIME_RAW.
//!
//! With `--gdn-verify both` among the trailing arguments (it cannot be a
//! prefix: prefixes never start with `-`), the record is PR-GDN-REPLAY-1's
//! (packet GDN-REPLAY, ONE_MIND.md 3.4.5.6): the header says
//! `gdn_verify both`, and every pass cell runs twice in the round, once with
//! the gated-delta state of every row kept (`keep`, U-1) and once replayed
//! at commit (`replay`), in an order that alternates by round. Each pass line
//! then carries the mode, the MLX peak memory of the pass (bytes, the peak
//! reset before it) and the whole SHA-256 (64 hex) of the committed
//! snapshot; a cell whose two modes commit different snapshot bytes stops
//! the process. Both modes' ids and accepted length are checked against
//! the single steps above, so the record need not carry them. Pass lines read
//!
//!   pass <P> <round> <M> <full|k> <keep|replay> <ns> next <ns> peak <bytes> snap <hex64>
//!
//! Exit status: 0 when the record is written, 2 on any refusal.

use super::{hex, mlx2, stop, Runner, Seq, PAGE_TOKENS};
use om_discover::discover;
use om_engine_sys::engine::{
    AttnRead, Engine, GdnVerify, MlxSettings, MoePath, PoolConfig, StepPlan, TestArm,
};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::Path;

/// Context lengths at the start of a pass. With 16 rows the last position is
/// 1,039, inside the 1,056 tokens PR-VERIFY-M-1 was passed on.
const CONTEXTS: [usize; 3] = [128, 512, 1024];
const WIDTHS: [usize; 4] = [2, 4, 8, 16];
/// Single steps timed after each start, and ids the drafts are cut from.
const SOLO: usize = 17;

#[cfg(target_os = "macos")]
extern "C" {
    fn clock_gettime_nsec_np(clock: u32) -> u64;
}

#[cfg(target_os = "macos")]
fn now_ns() -> u64 {
    // SAFETY: a libc call with no pointers; 8 is CLOCK_UPTIME_RAW on macOS.
    unsafe { clock_gettime_nsec_np(8) }
}

/// Off macOS (packet PORT-0): a monotonic clock from the first call. Only
/// differences of it are read.
#[cfg(not(target_os = "macos"))]
fn now_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
}

/// The bytes a prefill left: its pages, its snapshot, and the ids that follow.
struct Start {
    ctx: usize,
    pages: Vec<Vec<u8>>,
    snapshot: Vec<u8>,
    /// `chosen[i]` is the id single step `i` consumes; `chosen[0]` is the
    /// prefill's.
    chosen: Vec<u32>,
}

/// The arms of one width: the full accept, then a rejection at 0 and at the
/// middle. For M = 2 the middle is 0 and is not repeated.
fn arms(m: usize) -> Vec<Option<usize>> {
    let mid = (m - 1) / 2;
    let mut a = vec![None, Some(0)];
    if mid > 0 {
        a.push(Some(mid));
    }
    a
}

struct Bench {
    run: Runner,
    dry: bool,
    text: String,
    passes: usize,
    /// PR-GDN-REPLAY-1: run every cell in both modes and compare commits.
    both: bool,
    /// The committed snapshot digest of the cell's first mode this round.
    first_snap: Option<(String, String)>,
}

impl Bench {
    fn time(&self, ns: u64) -> String {
        if self.dry {
            "-".into()
        } else {
            ns.to_string()
        }
    }

    fn restored(&mut self, start: &Start) -> Seq {
        let mut seq = self.run.new_seq(start.ctx + SOLO + 1);
        let e = &mut self.run.engine;
        for (page, bytes) in seq.pages.iter().zip(&start.pages) {
            e.write_page(*page, bytes)
                .unwrap_or_else(|e| stop(&e.to_string()));
        }
        e.write_snapshot(seq.snaps[0], &start.snapshot)
            .unwrap_or_else(|e| stop(&e.to_string()));
        seq.ctx = start.ctx as u32;
        seq.has_state = true;
        seq
    }

    fn end(&mut self, seq: Seq) {
        self.run
            .engine
            .end_sequence(seq.id)
            .unwrap_or_else(|e| stop(&e.to_string()));
        seq.free(&mut self.run.engine);
    }

    /// The prompt in the server's pieces, then `SOLO` single steps, untimed.
    fn prefill(&mut self, ids: &[u32]) -> Start {
        let mut seq = self.run.new_seq(ids.len() + SOLO + 1);
        let pieces: Vec<&[u32]> = ids.chunks(PAGE_TOKENS as usize).collect();
        let (last, before) = pieces
            .split_last()
            .unwrap_or_else(|| stop("the prompt holds no ids"));
        for piece in before {
            self.run.feed(&mut seq, piece).unwrap_or_else(|e| stop(&e));
        }
        let first = self
            .run
            .step_tokens(&mut seq, last)
            .unwrap_or_else(|e| stop(&e));
        let e = &mut self.run.engine;
        let pages = seq.pages[..ids.len().div_ceil(PAGE_TOKENS as usize)]
            .iter()
            .map(|p| e.read_page(*p).unwrap_or_else(|e| stop(&e.to_string())))
            .collect();
        let snapshot = e
            .read_snapshot(seq.snaps[seq.flip])
            .unwrap_or_else(|e| stop(&e.to_string()));
        let mut chosen = vec![first];
        for i in 0..SOLO {
            let id = self
                .run
                .step_token(&mut seq, chosen[i])
                .unwrap_or_else(|e| stop(&e));
            chosen.push(id);
        }
        self.end(seq);
        Start {
            ctx: ids.len(),
            pages,
            snapshot,
            chosen,
        }
    }

    /// `SOLO - 1` timed single steps from the start; each must give the id
    /// the untimed run gave.
    fn solo(&mut self, arm: &str, start: &Start, round: usize) {
        let mut seq = self.restored(start);
        for i in 0..SOLO - 1 {
            let t0 = now_ns();
            let id = self
                .run
                .step_token(&mut seq, start.chosen[i])
                .unwrap_or_else(|e| stop(&e));
            let ns = now_ns() - t0;
            if id != start.chosen[i + 1] {
                stop(&format!(
                    "a single step gave another id than the first run (P={}, round={round}, i={i})",
                    start.ctx
                ));
            }
            let ns = self.time(ns);
            let _ = writeln!(self.text, "solo {arm} {} {round} {i} {ns}", start.ctx);
        }
        self.end(seq);
    }

    /// One timed pass of `m` rows, then one timed single step.
    fn pass(
        &mut self,
        start: &Start,
        round: usize,
        m: usize,
        k: Option<usize>,
        mode: Option<GdnVerify>,
    ) {
        if let Some(mode) = mode {
            self.run
                .engine
                .set_gdn_verify(mode)
                .unwrap_or_else(|e| stop(&e.to_string()));
            mlx2::reset_peak_memory();
        }
        let vocab = self.run.vocab as u32;
        let chosen = &start.chosen;
        let mut draft = chosen[1..m].to_vec();
        if let Some(k) = k {
            draft[k] = (draft[k] + 1) % vocab;
        }
        let mut seq = self.restored(start);
        let ctx = seq.ctx as usize;
        self.run.plan_id += 1;
        let mut s_plan = seq.plan(&[chosen[0]]);
        s_plan.pages = seq.pages[..(ctx + m).div_ceil(PAGE_TOKENS as usize)].to_vec();
        s_plan.emit_logits = false;
        let plan = StepPlan {
            plan_id: self.run.plan_id,
            seqs: vec![s_plan],
        };
        let t0 = now_ns();
        let report = self.run.engine.run_drafted(&plan, &draft);
        let ns = now_ns() - t0;
        let report = report.unwrap_or_else(|e| stop(&e.to_string()));
        let what = k.map_or("full".to_string(), |k| k.to_string());
        let site = format!("P={ctx} round={round} M={m} arm={what}");
        if report.status != 0 || report.seqs.len() != 1 {
            stop(&format!(
                "the engine failed a verify pass ({site}, status={}, message={:?})",
                report.status, report.failure
            ));
        }
        let got = &report.seqs[0];
        let want = k.unwrap_or(m - 1);
        if got.accepted_drafts as usize != want || got.tokens[..] != chosen[1..want + 2] {
            stop(&format!(
                "a verify pass is not the single steps ({site}, accepted={}, ids={:?})",
                got.accepted_drafts, got.tokens
            ));
        }
        seq.advance(got.tokens.len());
        let peak = mlx2::peak_memory();
        let snap = mode.map(|_| {
            let bytes = self
                .run
                .engine
                .read_snapshot(seq.snaps[seq.flip])
                .unwrap_or_else(|e| stop(&e.to_string()));
            hex(&Sha256::digest(&bytes))
        });
        let next = want + 1;
        let t0 = now_ns();
        let id = self
            .run
            .step_token(&mut seq, chosen[next])
            .unwrap_or_else(|e| stop(&e));
        let after = now_ns() - t0;
        if id != chosen[next + 1] {
            stop(&format!("the step after a pass gave another id ({site})"));
        }
        self.passes += 1;
        let (ns, after) = (self.time(ns), self.time(after));
        match (mode, snap) {
            (Some(mode), Some(snap)) => {
                let name = match mode {
                    GdnVerify::Keep => "keep",
                    GdnVerify::Replay => "replay",
                };
                match self.first_snap.take() {
                    None => self.first_snap = Some((name.to_string(), snap.clone())),
                    Some((other, want)) if want != snap => stop(&format!(
                        "the two verify modes committed different snapshot bytes ({site}, {other}={want}, {name}={snap})"
                    )),
                    Some(_) => {}
                }
                let peak = if self.dry {
                    "-".to_string()
                } else {
                    peak.to_string()
                };
                let _ = writeln!(
                    self.text,
                    "pass {ctx} {round} {m} {what} {name} {ns} next {after} peak {peak} snap {snap}"
                );
            }
            _ => {
                let _ = writeln!(self.text, "pass {ctx} {round} {m} {what} {ns} next {after}");
            }
        }
        self.end(seq);
    }
}

pub fn main(args: &[String]) -> ! {
    if args.len() < 7 {
        stop(
            "usage: parity verify-time <checkpoint dir> <weights digest hex> <u32le ids file> \
             <out file> <label> <commit hex> <rounds|dry> [ignored prefix ...]",
        );
    }
    let mut rest: Vec<String> = args[7..].to_vec();
    let both = match rest.iter().position(|a| a == "--gdn-verify") {
        None => false,
        Some(i) => {
            if rest.get(i + 1).map(String::as_str) != Some("both") {
                stop("--gdn-verify takes `both` (PR-GDN-REPLAY-1 runs every cell in keep and replay)");
            }
            rest.drain(i..i + 2);
            true
        }
    };
    let ignored = rest;
    if let Some(bad) = ignored
        .iter()
        .find(|p| p.is_empty() || p.starts_with('-') || p.contains(char::is_whitespace))
    {
        stop(&format!("not a tensor name prefix (got={bad:?})"));
    }
    let dir = Path::new(&args[0]);
    let raw = std::fs::read(&args[2]).unwrap_or_else(|e| stop(&format!("ids: {e}")));
    let longest = CONTEXTS[CONTEXTS.len() - 1];
    if !raw.len().is_multiple_of(4) || raw.len() < 4 * longest {
        stop(&format!(
            "the ids file does not hold {longest} ids (bytes={})",
            raw.len()
        ));
    }
    let ids: Vec<u32> = raw.as_chunks::<4>().0[..longest]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let out = Path::new(&args[3]);
    if out.exists() {
        stop(&format!("the out file exists ({})", out.display()));
    }
    let (label, commit) = (&args[4], &args[5]);
    if !matches!(commit.len(), 40 | 64) || !commit.bytes().all(|b| b"0123456789abcdef".contains(&b))
    {
        stop(&format!(
            "the commit is not a full lowercase hex id (got={commit})"
        ));
    }
    let dry = args[6] == "dry";
    let rounds: usize = if dry {
        0
    } else {
        match args[6].parse() {
            Ok(n) if n >= 1 => n,
            _ => stop(&format!("rounds is a count or `dry` (got={})", args[6])),
        }
    };
    let ck = discover(dir).unwrap_or_else(|e| stop(&e.to_string()));
    let weights = ck.weights().unwrap_or_else(|e| stop(&e.to_string()));
    let digest = ck.weights_digest().unwrap_or_else(|e| stop(&e.to_string()));
    if hex(&digest) != args[1] {
        stop(&format!(
            "the checkpoint is not the one named (weights_digest={})",
            hex(&digest)
        ));
    }
    let pool = PoolConfig {
        page_tokens: PAGE_TOKENS,
        page_count: ((longest + SOLO + 1) as u32).div_ceil(PAGE_TOKENS),
        snapshot_count: 2,
        max_in_flight: 1,
    };
    let make = |test_arm: TestArm| {
        let settings = MlxSettings {
            attn_read: AttnRead::PagedDecode,
            moe_path: MoePath::DecodeFast,
            profile: false,
            test_arm,
            recurrence: Default::default(),
            math: om_engine_sys::engine::Math::Library,
            ignored_prefixes: ignored.clone(),
        };
        let mut e = Engine::mlx(&ck.description, &weights, &settings, dir, digest, pool)
            .unwrap_or_else(|e| stop(&e.to_string()));
        e.set_overlap(true).unwrap_or_else(|e| stop(&e.to_string()));
        let answer = e.kernel_answer().unwrap_or_else(|e| stop(&e.to_string()));
        (e, hex(&answer))
    };
    let (engine, answer) = make(TestArm::Verify);
    let vocab = ck.description.vocab_size as usize;
    let mut text = String::new();
    let _ = write!(
        text,
        "{} {}\ncheckpoint_label {label}\nweights_digest {}\ncommit {commit}\n\
         ids_sha256 {}\nvocab {vocab}\narch {}\nattn_read paged-decode\noverlap on\n\
         ignored_prefixes {}\npage_tokens {PAGE_TOKENS}\nrounds {rounds}\nkernel_answer verify {answer}\n{}",
        if both { "PR-GDN-REPLAY-1" } else { "PR-SPEC-S1" },
        if dry { "dry" } else { "run" },
        hex(&digest),
        hex(&Sha256::digest(&raw[..4 * longest])),
        mlx2::gpu_architecture(),
        ignored.join(" "),
        if both { "gdn_verify both\n" } else { "" },
    );
    let mut bench = Bench {
        run: Runner {
            engine,
            vocab,
            plan_id: 0,
            seq_id: 0,
        },
        dry,
        text,
        passes: 0,
        both,
        first_snap: None,
    };
    let starts: Vec<Start> = CONTEXTS.iter().map(|&p| bench.prefill(&ids[..p])).collect();
    // (context index, width, arm) of every cell; each round visits all of
    // them once, starting one cell later than the round before.
    let cells: Vec<(usize, usize, Option<usize>)> = (0..CONTEXTS.len())
        .flat_map(|c| {
            WIDTHS
                .iter()
                .flat_map(move |&m| arms(m).into_iter().map(move |k| (c, m, k)))
        })
        .collect();
    for round in 0..=rounds {
        for start in &starts {
            bench.solo("verify", start, round);
        }
        for at in 0..cells.len() {
            let (c, m, k) = cells[(at + round) % cells.len()];
            if bench.both {
                // Both modes of the cell back to back, first mode alternating by round.
                let order = if round % 2 == 0 {
                    [GdnVerify::Keep, GdnVerify::Replay]
                } else {
                    [GdnVerify::Replay, GdnVerify::Keep]
                };
                for mode in order {
                    bench.pass(&starts[c], round, m, k, Some(mode));
                }
            } else {
                bench.pass(&starts[c], round, m, k, None);
            }
        }
        eprintln!("parity verify-time: round {round} of {rounds} done");
    }
    // The same single steps with no test arm, on an engine of its own. The
    // first engine is dropped before the second loads the weights.
    let Bench {
        run,
        dry,
        mut text,
        passes,
        ..
    } = bench;
    drop(run);
    let (engine, answer) = make(TestArm::Off);
    let _ = writeln!(text, "kernel_answer off {answer}");
    let mut bench = Bench {
        run: Runner {
            engine,
            vocab,
            plan_id: 0,
            seq_id: 0,
        },
        dry,
        text,
        passes,
        both: false,
        first_snap: None,
    };
    for round in 0..=rounds {
        for start in &starts {
            bench.solo("off", start, round);
        }
    }
    let n = bench.passes;
    let _ = writeln!(bench.text, "end {n}");
    std::fs::write(out, &bench.text).unwrap_or_else(|e| stop(&format!("{}: {e}", out.display())));
    println!("parity verify-time: wrote {}", out.display());
    std::process::exit(0)
}
