//! `om-reuse mem4-sched --corpus FILE [--budget-gb N] [--in-turn N] [--from-stride N]`: the scheduler itself over the corpus,
//! with few checkpoints kept and with all of them (packet MEM-4, F2 and F3 of
//! evidence/memory-audit/PREREG-MEM-4.txt).
//!
//! Provenance: written in this repository (packet MEM-4); no outside code.
//!
//! No model runs: the prompts, their spans and the lengths of the replies are
//! the corpus', the replies' ids are made up, and nothing here is a time.
//! Every session of a split (or of a group of `--in-turn`) sends its next prompt in each round, at most
//! [`RUNNING`] running at once. Pools are the MLX server's for that many.

use crate::corpus::{read, Corpus, Session, Split};
use crate::opt;
use om_ir::OmError;
use om_sched::abi::{PageRef, SnapRef};
use om_sched::determinism::Mode as DetMode;
use om_sched::types::{IoAction, Lane, SchedStats};
use om_sched::{
    FcfsLazyLru, InputEvent, Output, PrefixIndex, Refusal, Request, RequestSampling,
    SchedulerConfig, SchedulerCore, StepResult,
};
use std::path::Path;

const PAGE: u32 = 64;
/// Pages for each slot of a state.
const STRIDES: [u64; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
const RUNNING: u32 = 4;
/// Prompt tokens not computed. `prefix_hit_tokens` also counts what a
/// preempted request finds of its own work, so it can pass the prompts' sum;
/// this takes what was computed twice off again, and can be below zero.
fn resumed(prompt: usize, s: &SchedStats) -> i64 {
    prompt as i64 - s.prefill_tokens as i64
}

/// Bytes of one state and one page of Qwen3.5-0.8B (RESULTS.txt, "PACKET MEM-4").
const STATE_BYTES: u64 = 20_201_472;
const PAGE_BYTES: u64 = 786_432;

struct Arm {
    few: bool,
    stride: u32,
    snapshots: u32,
    pages: u32,
    spill: bool,
}

fn apply(core: &mut SchedulerCore, event: InputEvent) -> Result<Output, OmError> {
    let mut events = vec![event];
    let mut first = None;
    while let Some(event) = events.pop() {
        let applied = core.apply(event);
        if let Output::Refused(r) = applied.output {
            return Err(r.into());
        }
        for io in applied.io {
            match io {
                IoAction::SpillSnapshot { hash, .. } => events.push(InputEvent::Spilled { hash }),
                IoAction::SpillPage { hash, .. } => events.push(InputEvent::PageSpilled { hash }),
                _ => {}
            }
        }
        first.get_or_insert(applied.output);
    }
    first.ok_or_else(|| OmError::Refused("om-reuse mem4-sched: no answer".into()))
}

fn run(arm: &Arm, groups: &[&[&Session]]) -> Result<SchedStats, OmError> {
    let cfg = SchedulerConfig {
        page_tokens: PAGE,
        page_count: arm.pages,
        snapshot_count: arm.snapshots,
        vocab_size: 1 << 20,
        has_recurrent: true,
        mode: DetMode::Deterministic,
        max_running: RUNNING,
        max_seqs_per_step: RUNNING,
        token_budget: RUNNING * PAGE,
        prefill_chunk: PAGE,
        prefix_cache: true,
        max_waiting: 1024,
        persist: false,
        spill_snapshots: arm.spill,
        prefix_index: PrefixIndex::Dag,
        checkpoint_stride: Some(arm.stride),
        few_checkpoints: arm.few,
    };
    let refs = |n: u32| (0..n).map(|index| (index, 1));
    let pages = refs(arm.pages).map(|(index, generation)| PageRef { index, generation });
    let snaps = refs(arm.snapshots).map(|(index, generation)| SnapRef { index, generation });
    let (mut core, _) =
        SchedulerCore::open(cfg, pages.collect(), snaps.collect(), Box::new(FcfsLazyLru))
            .map_err(|r: Refusal| OmError::from(r))?;
    let mut id = 0u64;
    let rounds = groups.iter().flat_map(|g| {
        let n = g.iter().map(|s| s.requests.len()).max().unwrap_or(0);
        (0..n).map(move |round| g.iter().filter_map(move |s| s.requests.get(round)))
    });
    for round in rounds {
        for r in round {
            id += 1;
            let request = Request {
                id,
                prompt: r.ids.clone(),
                max_new_tokens: r.reply_len.max(1),
                sampling: RequestSampling::Greedy,
                stop_tokens: Vec::new(),
                cache_salt: Vec::new(),
                deadline: None,
                lane: Lane::interactive(),
            };
            let spans = r.spans.clone();
            apply(&mut core, InputEvent::SubmitTyped { request, spans })?;
        }
        loop {
            match apply(&mut core, InputEvent::RequestStep)? {
                Output::Plan { plan, .. } => {
                    let answers: Vec<(u64, i32, Vec<u32>)> = plan
                        .seqs()
                        .iter()
                        .map(|s| {
                            let at = s.seq_id * 131 + u64::from(s.context_len + s.query_len);
                            (s.seq_id, 0, vec![(1 << 19) + (at % (1 << 19)) as u32])
                        })
                        .collect();
                    let result = StepResult::from_answers(plan.plan_id(), &answers);
                    apply(&mut core, InputEvent::StepResult(result))?;
                }
                _ if core.is_idle() => break,
                _ => return Err(OmError::Refused("om-reuse mem4-sched: stalled".into())),
            }
        }
    }
    Ok(core.stats())
}

/// The same bytes for pages and states, one slot for every `each` pages beside
/// the two of each running sequence: plain strides, then the rule.
fn same_bytes(
    budget: u64,
    least: u64,
    prompt: usize,
    groups: &[&[&Session]],
) -> Result<(), OmError> {
    let arms = STRIDES
        .map(|each| (false, each))
        .into_iter()
        .chain(STRIDES.map(|each| (true, each)));
    for (few, each) in arms {
        if each < least {
            continue;
        }
        let running = u64::from(2 * RUNNING);
        let left = budget.saturating_sub(running * STATE_BYTES);
        let pages = left * each / (each * PAGE_BYTES + STATE_BYTES);
        let arm = Arm {
            few,
            stride: if few { 1 } else { each as u32 },
            snapshots: (running + pages / each) as u32,
            pages: pages as u32,
            spill: false,
        };
        let name = if few { "few" } else { "every" };
        let s = match run(&arm, groups) {
            Ok(s) => s,
            // A pool too small for one prompt of the corpus.
            Err(e) => {
                println!(
                    "  {budget} bytes, {name} (a slot for {each} pages): does not serve it: {e}"
                );
                continue;
            }
        };
        println!(
            "  {budget} bytes, {name} (a slot for {each} pages): pages {} slots {}: resumed {} preempted {}",
            arm.pages,
            arm.snapshots,
            resumed(prompt, &s),
            s.preemptions
        );
    }
    Ok(())
}

pub fn cmd(args: &[String]) -> Result<(), OmError> {
    let path = opt(args, "--corpus").unwrap_or_else(|| crate::usage("--corpus"));
    let text = String::from_utf8(read(Path::new(path))?)
        .map_err(|e| OmError::Refused(format!("om-reuse mem4-sched: not text ({e})")))?;
    let corpus = Corpus::parse(&text)?;
    // The context that holds the longest prompt and its reply.
    let longest = corpus.sessions.iter().flat_map(|s| &s.requests);
    let longest = longest.map(|r| r.ids.len() as u32 + r.reply_len).max();
    let context = (longest.unwrap_or(1) / PAGE + 1).next_multiple_of(16);
    let least: u64 = opt(args, "--from-stride")
        .and_then(|n| n.parse().ok())
        .unwrap_or(1);
    let turn: Option<usize> = opt(args, "--in-turn").and_then(|n| n.parse().ok());
    for split in [Split::Dev, Split::Held] {
        let of: Vec<&Session> = corpus
            .sessions
            .iter()
            .filter(|s| s.split == split)
            .collect();
        if of.is_empty() {
            continue;
        }
        let turn = turn.unwrap_or(of.len()).max(1);
        let groups: Vec<&[&Session]> = of.chunks(turn).collect();
        let prompt: usize = of
            .iter()
            .flat_map(|s| &s.requests)
            .map(|r| r.ids.len())
            .sum();
        println!(
            "{}: {} sessions, {turn} in turn, {prompt} prompt tokens, context of {context} pages, {RUNNING} running",
            split.name(),
            of.len()
        );
        if let Some(gb) = opt(args, "--budget-gb") {
            let gb: u64 = gb
                .parse()
                .map_err(|_| OmError::Refused("om-reuse mem4-sched: --budget-gb N".into()))?;
            same_bytes(gb * 1_000_000_000, least, prompt, &groups)?;
            continue;
        }
        for stride in [1, 2, 4, 8] {
            let snapshots = RUNNING * (2 + context.div_ceil(stride));
            for spill in [false, true] {
                for few in [false, true] {
                    // The rule needs no stride: it picks from every boundary.
                    let own = if few { 1 } else { stride };
                    let arm = Arm {
                        few,
                        stride: own,
                        snapshots,
                        pages: RUNNING * context,
                        spill,
                    };
                    let s = run(&arm, &groups)?;
                    println!(
                        "  slots {snapshots} pages {} spill {spill} {}: resumed {} states made {} evicted {} pages evicted {} preempted {}; written {} states {} pages {} MB; restored {} {}",
                        arm.pages,
                        if few { "few".to_string() } else { format!("every {stride}") },
                        resumed(prompt, &s),
                        s.cached_snapshots,
                        s.evicted_snapshots,
                        s.evicted_pages,
                        s.preemptions,
                        s.spilled_snapshots,
                        s.spilled_pages,
                        (s.spilled_snapshots * STATE_BYTES + s.spilled_pages * PAGE_BYTES) / 1_000_000,
                        s.restored_snapshots,
                        s.restored_pages,
                    );
                }
            }
        }
    }
    Ok(())
}
