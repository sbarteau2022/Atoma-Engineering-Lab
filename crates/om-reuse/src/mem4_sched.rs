//! `om-reuse mem4-sched --corpus FILE --budget-gb N [--in-turn N]
//! [--from-stride N] [--disk]`: what the scheduler resumes when pages and recurrent
//! states share N GB, for each distance between states (packet MEM-4,
//! evidence/memory-audit/PREREG-MEM-4.txt).
//!
//! Provenance: written in this repository (packet MEM-4); no outside code.
//!
//! No model runs: the prompts, their spans and the lengths of the replies are
//! the corpus', the replies' ids are made up, and nothing here is a time. The
//! sessions of a split, or `--in-turn` of them at a time, each send their next
//! prompt once a round, at most [`RUNNING`] running at once.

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

/// A folder of restore points: what it may hold and the bytes of a file.
#[derive(Clone, Copy)]
struct Disk {
    budget: u64,
    page: u64,
    state: u64,
}

struct Arm {
    stride: u32,
    snapshots: u32,
    pages: u32,
}

/// The scheduler and the files it asked for: `written` counts pages and states.
struct Alone {
    core: SchedulerCore,
    written: [u64; 2],
}

impl Alone {
    /// One input, and each file it asks for confirmed as written.
    fn apply(&mut self, event: InputEvent) -> Result<Output, OmError> {
        let applied = self.core.apply(event);
        for action in applied.io {
            let (kind, event) = match action {
                IoAction::SpillPage { hash, .. } => (0, InputEvent::PageSpilled { hash }),
                IoAction::SpillSnapshot { hash, .. } => (1, InputEvent::Spilled { hash }),
                _ => continue,
            };
            self.written[kind] += 1;
            self.apply(event)?;
        }
        match applied.output {
            Output::Refused(r) => Err(r.into()),
            output => Ok(output),
        }
    }
}

fn config(arm: &Arm, spill: bool) -> SchedulerConfig {
    SchedulerConfig {
        prompt_end_states: false,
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
        spill_snapshots: spill,
        prefix_index: PrefixIndex::Dag,
        checkpoint_stride: Some(arm.stride),
    }
}

fn run(
    arm: &Arm,
    disk: Option<Disk>,
    groups: &[&[&Session]],
) -> Result<(SchedStats, [u64; 2]), OmError> {
    let cfg = config(arm, disk.is_some());
    let refs = |n: u32| (0..n).map(|index| (index, 1));
    let pages = refs(arm.pages).map(|(index, generation)| PageRef { index, generation });
    let snaps = refs(arm.snapshots).map(|(index, generation)| SnapRef { index, generation });
    let (core, _) =
        SchedulerCore::open(cfg, pages.collect(), snaps.collect(), Box::new(FcfsLazyLru))
            .map_err(|r: Refusal| OmError::from(r))?;
    let mut alone = Alone {
        core,
        written: [0; 2],
    };
    if let Some(d) = disk {
        alone.apply(InputEvent::DiskBudget {
            bytes: d.budget,
            page_bytes: d.page,
            snapshot_bytes: d.state,
        })?;
    }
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
            alone.apply(InputEvent::SubmitTyped { request, spans })?;
        }
        loop {
            match alone.apply(InputEvent::RequestStep)? {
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
                    alone.apply(InputEvent::StepResult(result))?;
                }
                _ if alone.core.is_idle() => break,
                _ => return Err(OmError::Refused("om-reuse mem4-sched: stalled".into())),
            }
        }
    }
    Ok((alone.core.stats(), alone.written))
}

/// What `budget` bytes hold with a state every `each` pages: one slot for
/// each such run of pages, beside the two of each running sequence.
fn arm(budget: u64, each: u64) -> Arm {
    let running = u64::from(2 * RUNNING);
    let left = budget.saturating_sub(running * STATE_BYTES);
    let pages = left * each / (each * PAGE_BYTES + STATE_BYTES);
    Arm {
        stride: each as u32,
        snapshots: (running + pages / each) as u32,
        pages: pages as u32,
    }
}

fn same_bytes(budget: u64, least: u64, prompt: usize, groups: &[&[&Session]]) {
    for each in STRIDES.into_iter().filter(|s| *s >= least) {
        let arm = arm(budget, each);
        match run(&arm, None, groups) {
            Ok((s, _)) => println!(
                "  {budget} bytes, a state every {each} pages: pages {} slots {}: resumed {} preempted {}",
                arm.pages,
                arm.snapshots,
                resumed(prompt, &s),
                s.preemptions
            ),
            // A pool too small for one prompt of the corpus.
            Err(e) => println!("  {budget} bytes, a state every {each} pages: does not serve it: {e}"),
        }
    }
}

/// Packet MEM-3, prediction N5: the same pools with a folder of restore points
/// that holds a part of what is written with room for all, its files raw or
/// coded. A coded size is a number here: no byte is coded.
fn on_disk(budget: u64, each: u64, prompt: usize, groups: &[&[&Session]]) -> Result<(), OmError> {
    let arm = arm(budget, each);
    let raw = Disk {
        budget: u64::MAX / 4,
        page: PAGE_BYTES,
        state: STATE_BYTES,
    };
    let (s, [pages, states]) = run(&arm, Some(raw), groups)?;
    let all = pages * PAGE_BYTES + states * STATE_BYTES;
    println!(
        "  a state every {each} pages, room for all: {pages} pages and {states} states written, {all} bytes: resumed {}",
        resumed(prompt, &s)
    );
    for part in [5, 10, 20] {
        for (name, page, state) in [
            ("raw", PAGE_BYTES, STATE_BYTES),
            ("pages coded", PAGE_BYTES * 1000 / 1395, STATE_BYTES),
            (
                "both coded",
                PAGE_BYTES * 1000 / 1395,
                STATE_BYTES * 100 / 113,
            ),
        ] {
            let budget = all / part;
            let disk = Disk {
                budget,
                page,
                state,
            };
            let (s, _) = run(&arm, Some(disk), groups)?;
            println!(
                "    1/{part} of it, {name}: resumed {} preempted {}",
                resumed(prompt, &s),
                s.preemptions
            );
        }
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
    let gb = opt(args, "--budget-gb").and_then(|n| n.parse::<u64>().ok());
    let budget = gb.unwrap_or_else(|| crate::usage("--budget-gb")) * 1_000_000_000;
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
        if args.iter().any(|a| a == "--disk") {
            on_disk(budget, least, prompt, &groups)?;
        } else {
            same_bytes(budget, least, prompt, &groups);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::text::{Span, SpanKind};

    #[test]
    fn a_budget_is_spent_and_not_passed_and_holds_the_running_states() {
        for each in STRIDES {
            for budget in [2_000_000_000, 8_000_000_000] {
                let a = arm(budget, each);
                let bytes = |pages: u64, slots: u64| pages * PAGE_BYTES + slots * STATE_BYTES;
                let (pages, slots) = (u64::from(a.pages), u64::from(a.snapshots));
                assert_eq!(slots - pages / each, u64::from(2 * RUNNING));
                assert!(bytes(pages, slots) <= budget);
                assert!(bytes(pages + 1, slots + 1) > budget, "{each}: room left");
            }
        }
    }

    fn session(prompts: &[Vec<u32>]) -> Session {
        let request = |ids: &Vec<u32>| crate::corpus::Request {
            spans: vec![Span {
                kind: SpanKind::UserTurn,
                start: 0,
                end: ids.len() as u32,
            }],
            ids: ids.clone(),
            reply_len: 1,
            reply_tool: false,
            think_ms: 0,
            calls: Vec::new(),
        };
        Session {
            name: "s".into(),
            split: Split::Dev,
            run_head: String::new(),
            requests: prompts.iter().map(request).collect(),
        }
    }

    /// The second prompt repeats the first's 130 tokens: two pages are
    /// resumed, and what the scheduler calls hits is not what is read.
    #[test]
    fn resumed_is_what_was_not_computed() {
        let ids: Vec<u32> = (1..=130).collect();
        let s = session(&[ids.clone(), ids]);
        let a = Arm {
            stride: 1,
            snapshots: 12,
            pages: 20,
        };
        let (stats, _) = run(&a, None, &[&[&s]]).unwrap();
        assert_eq!(resumed(260, &stats), 128);
        let twice = SchedStats {
            prefill_tokens: 300,
            prefix_hit_tokens: 90,
            ..stats
        };
        assert_eq!(resumed(260, &twice), -40);
    }

    /// The figures are of the rule the servers run (packet MEM-6): with a
    /// state kept at each prompt's end they are those of packet MEM-4 again.
    #[test]
    fn no_state_is_kept_at_a_prompt_s_end() {
        let a = Arm {
            stride: 1,
            snapshots: 12,
            pages: 20,
        };
        assert!(!config(&a, false).prompt_end_states);
    }

    #[test]
    fn a_pool_too_small_is_an_error_and_no_row() {
        let s = session(&[(1..=130).collect()]);
        let a = Arm {
            stride: 1,
            snapshots: 12,
            pages: 2,
        };
        assert!(run(&a, None, &[&[&s]]).is_err());
    }
}
