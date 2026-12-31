//! `om-reuse mem4-sched --corpus FILE --budget-gb N [--in-turn N]
//! [--from-stride N] [--to-stride N] [--disk] [--replies] [--no-think]
//! [--decoded] [--piece N] [--valued] [--shared]`: what the scheduler resumes when pages and recurrent
//! states share N GB, for each distance between states (packet MEM-4,
//! evidence/memory-audit/PREREG-MEM-4.txt).
//!
//! Provenance: written in this repository (packet MEM-4); no outside code.
//!
//! No model runs: the prompts, their spans and the lengths of the replies are
//! the corpus', the replies' ids are made up, and nothing here is a time. With
//! `--replies` a reply is what the next prompt repeats after this one, where
//! it starts with this one; `--no-think` empties the thoughts of the prompts
//! ([`without_thoughts`]); `--decoded` caches the pages decoding wrote, the
//! rule before packet MEM-7 (evidence/memory-audit/PREREG-MEM-7.txt).
//! `--piece N` ends pieces at every N tokens and at spans, with a state at
//! each; a distance then only splits the bytes into pages and slots, as it
//! does under `--valued` (packet MEM-8, PREREG-MEM-8.txt), which allows a
//! state at every page and gives them up by what resumes from them. The
//! sessions of a split, or `--in-turn` of them at a time, each send their next
//! prompt once a round, at most [`RUNNING`] running at once.

use crate::corpus::{read, Corpus, Session, Split};
use crate::{number, opt};
use om_ir::OmError;
use om_sched::abi::{PageRef, SnapRef};
use om_sched::determinism::Mode as DetMode;
use om_sched::types::{IoAction, Lane, SchedStats};
use om_sched::{
    ByteBudget, FcfsLazyLru, InputEvent, Output, PrefixIndex, Refusal, Request, RequestSampling,
    SchedulerConfig, SchedulerCore, StepResult,
};
use std::collections::BTreeMap;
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

/// The replies are those the next prompts repeat; decoded pages are cached.
#[derive(Clone, Copy, Default)]
struct Rule {
    replies: bool,
    decoded: bool,
    piece: Option<u32>,
    /// Packet MEM-8: a state at every page, given up by what resumes from it.
    valued: bool,
    /// Packet MEM-8: one budget of bytes over both pools, with `valued`.
    shared: bool,
}

struct Arm {
    rule: Rule,
    stride: u32,
    snapshots: u32,
    pages: u32,
    /// The bytes both pools share, when they do.
    budget: Option<u64>,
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
        piece_tokens: arm.rule.piece,
        resume_value: arm.rule.valued,
        byte_budget: arm.budget.map(|bytes| ByteBudget {
            bytes,
            page_bytes: PAGE_BYTES,
            state_bytes: STATE_BYTES,
        }),
        page_tokens: PAGE,
        page_count: arm.pages,
        snapshot_count: arm.snapshots,
        vocab_size: 1 << 20,
        has_recurrent: true,
        mode: DetMode::Deterministic,
        max_running: RUNNING,
        max_seqs_per_step: RUNNING,
        token_budget: RUNNING * arm.rule.piece.unwrap_or(PAGE),
        prefill_chunk: PAGE,
        prefix_cache: true,
        max_waiting: 1024,
        spill_snapshots: spill,
        prefix_index: if arm.rule.decoded {
            PrefixIndex::DagDecoded
        } else {
            PrefixIndex::Dag
        },
        checkpoint_stride: Some(if arm.rule.piece.is_some() || arm.rule.valued {
            1
        } else {
            arm.stride
        }),
    }
}

/// The prompt with every thought replaced by the empty one, as if no reply had
/// thought. The empty one is the prompt's own last four ids (open, gap, close,
/// gap), which the template writes with thinking off.
fn without_thoughts(r: &crate::corpus::Request) -> crate::corpus::Request {
    let mut out = r.clone();
    let Some(&[open, gap, close, after]) = r.ids.last_chunk::<4>() else {
        return out;
    };
    let (mut ids, mut inside) = (Vec::with_capacity(r.ids.len()), false);
    // Where each id of the old prompt starts in the new one.
    let mut at = Vec::with_capacity(r.ids.len() + 1);
    for &id in &r.ids {
        at.push(ids.len() as u32);
        if id == open {
            inside = true;
            ids.extend([open, gap]);
        }
        if !inside {
            ids.push(id);
        }
        if inside && id == close {
            inside = false;
            ids.push(close);
        }
    }
    debug_assert_eq!(ids.last(), Some(&after));
    at.push(ids.len() as u32);
    for s in &mut out.spans {
        (s.start, s.end) = (at[s.start as usize], at[s.end as usize]);
    }
    out.spans.retain(|s| s.start < s.end);
    out.ids = ids;
    out
}

/// What `next` repeats after this prompt, no longer than its reply.
fn repeated<'a>(r: &crate::corpus::Request, next: Option<&'a crate::corpus::Request>) -> &'a [u32] {
    let after = next.and_then(|n| n.ids.strip_prefix(&r.ids[..]));
    let after = after.unwrap_or_default();
    &after[..after.len().min(r.reply_len as usize)]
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
        (0..n).map(move |round| {
            g.iter()
                .filter_map(move |s| Some((s.requests.get(round)?, s.requests.get(round + 1))))
        })
    });
    for round in rounds {
        let mut replies = BTreeMap::new();
        for (r, next) in round {
            id += 1;
            if arm.rule.replies {
                replies.insert(id, (r.ids.len(), repeated(r, next)));
            }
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
                            let end = s.context_len + s.query_len;
                            let known = replies.get(&s.seq_id).and_then(|(prompt, reply)| {
                                reply.get((end as usize).checked_sub(*prompt)?)
                            });
                            let at = s.seq_id * 131 + u64::from(end);
                            let made = (1 << 19) + (at % (1 << 19)) as u32;
                            (s.seq_id, 0, vec![known.copied().unwrap_or(made)])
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
fn arm(budget: u64, each: u64, rule: Rule) -> Arm {
    let running = u64::from(2 * RUNNING);
    let left = budget.saturating_sub(running * STATE_BYTES);
    if rule.shared {
        // Ceilings: either pool could take all the bytes.
        return Arm {
            rule,
            stride: 1,
            snapshots: (budget / STATE_BYTES) as u32,
            pages: (left / PAGE_BYTES) as u32,
            budget: Some(budget),
        };
    }
    let pages = left * each / (each * PAGE_BYTES + STATE_BYTES);
    Arm {
        rule,
        stride: each as u32,
        snapshots: (running + pages / each) as u32,
        pages: pages as u32,
        budget: None,
    }
}

fn same_bytes(
    budget: u64,
    [least, most]: [u64; 2],
    rule: Rule,
    prompt: usize,
    groups: &[&[&Session]],
) {
    for each in STRIDES.into_iter().filter(|s| (least..=most).contains(s)) {
        let arm = arm(budget, each, rule);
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

/// What that many pages and states take, raw.
fn written_bytes([pages, states]: [u64; 2]) -> u64 {
    pages * PAGE_BYTES + states * STATE_BYTES
}

/// The folders tried: a fifth, a tenth and a twentieth of `all` bytes, the
/// files raw, the pages coded 1.395 to 1, or the states coded 1.13 to 1 too.
fn folders(all: u64) -> impl Iterator<Item = (u64, &'static str, Disk)> {
    let pages = PAGE_BYTES * 1000 / 1395;
    [5, 10, 20].into_iter().flat_map(move |part| {
        [
            ("raw", PAGE_BYTES, STATE_BYTES),
            ("pages coded", pages, STATE_BYTES),
            ("both coded", pages, STATE_BYTES * 100 / 113),
        ]
        .map(|(name, page, state)| {
            let budget = all / part;
            let disk = Disk {
                budget,
                page,
                state,
            };
            (part, name, disk)
        })
    })
}

/// Packet MEM-3, prediction N5: the same pools with a folder of restore points
/// that holds a part of what is written with room for all, its files raw or
/// coded. A coded size is a number here: no byte is coded.
fn on_disk(
    budget: u64,
    each: u64,
    rule: Rule,
    prompt: usize,
    groups: &[&[&Session]],
) -> Result<(), OmError> {
    let arm = arm(budget, each, rule);
    let raw = Disk {
        budget: u64::MAX / 4,
        page: PAGE_BYTES,
        state: STATE_BYTES,
    };
    let (s, [pages, states]) = run(&arm, Some(raw), groups)?;
    let all = written_bytes([pages, states]);
    println!(
        "  a state every {each} pages, room for all: {pages} pages and {states} states written, {all} bytes: resumed {}",
        resumed(prompt, &s)
    );
    for (part, name, disk) in folders(all) {
        let (s, _) = run(&arm, Some(disk), groups)?;
        println!(
            "    1/{part} of it, {name}: resumed {} preempted {}",
            resumed(prompt, &s),
            s.preemptions
        );
    }
    Ok(())
}

const GB: u64 = 1_000_000_000;
/// The longest piece `--piece` takes, in tokens.
const MOST_PIECE: u64 = 1 << 24;

pub fn cmd(args: &[String]) -> Result<(), OmError> {
    let path = opt(args, "--corpus").unwrap_or_else(|| crate::usage("--corpus"));
    let text = String::from_utf8(read(Path::new(path))?)
        .map_err(|e| OmError::Refused(format!("om-reuse mem4-sched: not text ({e})")))?;
    let mut corpus = Corpus::parse(&text)?;
    if args.iter().any(|a| a == "--no-think") {
        let all = corpus.sessions.iter_mut().flat_map(|s| &mut s.requests);
        all.for_each(|r| *r = without_thoughts(r));
    }
    // The context that holds the longest prompt and its reply.
    let longest = corpus.sessions.iter().flat_map(|s| &s.requests);
    let longest = longest.map(|r| r.ids.len() as u32 + r.reply_len).max();
    let context = (longest.unwrap_or(1) / PAGE + 1).next_multiple_of(16);
    let gb = number(args, "--budget-gb", 0..=u64::MAX / GB)?;
    let budget = gb.unwrap_or_else(|| crate::usage("--budget-gb")) * GB;
    let least = number(args, "--from-stride", 0..=u64::MAX)?.unwrap_or(1);
    let most = number(args, "--to-stride", 0..=u64::MAX)?.unwrap_or(u64::MAX);
    let flag = |name: &str| args.iter().any(|a| a == name);
    let piece = number(args, "--piece", 0..=MOST_PIECE)?;
    let rule = Rule {
        replies: flag("--replies"),
        decoded: flag("--decoded"),
        piece: piece.and_then(|n| u32::try_from(n).ok()),
        valued: flag("--valued") || flag("--shared"),
        shared: flag("--shared"),
    };
    let turn = number(args, "--in-turn", 0..=u64::MAX)?.and_then(|n| usize::try_from(n).ok());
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
        if rule.replies {
            let pairs = of.iter().flat_map(|s| s.requests.windows(2));
            let all = pairs.clone().count();
            let known = pairs.filter(|p| !repeated(&p[0], Some(&p[1])).is_empty());
            println!(
                "  the reply is in the next prompt: {} of {all}",
                known.count()
            );
        }
        if flag("--disk") {
            on_disk(budget, least, rule, prompt, &groups)?;
        } else {
            same_bytes(budget, [least, most], rule, prompt, &groups);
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
                let a = arm(budget, each, Rule::default());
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
            rule: Rule::default(),
            stride: 1,
            snapshots: 12,
            pages: 20,
            budget: None,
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
            rule: Rule::default(),
            stride: 1,
            snapshots: 12,
            pages: 20,
            budget: None,
        };
        assert!(!config(&a, false).prompt_end_states);
    }

    #[test]
    fn a_thought_becomes_the_empty_one_the_prompt_ends_with() {
        let span = |start, end| Span {
            kind: SpanKind::AssistantTurn,
            start,
            end,
        };
        let mut r =
            session(&[vec![1, 2, 90, 7, 8, 9, 91, 71, 3, 4, 90, 70, 91, 71]]).requests[0].clone();
        r.spans = vec![span(0, 2), span(2, 9), span(9, 14)];
        let out = without_thoughts(&r);
        assert_eq!(out.ids, [1, 2, 90, 70, 91, 71, 3, 4, 90, 70, 91, 71]);
        assert_eq!(out.spans, [span(0, 2), span(2, 7), span(7, 12)]);
        assert_eq!(without_thoughts(&out), out);
        // A span wholly inside a thought is left with nothing, and is dropped.
        r.spans = vec![span(0, 2), span(3, 5), span(9, 14)];
        assert_eq!(without_thoughts(&r).spans, [span(0, 2), span(7, 12)]);
    }

    /// Packet MEM-7. Prompts of one session, each with the reply before it: a
    /// reply's decoded pages no longer keep the next prefill's out.
    #[test]
    fn a_third_turn_resumes_past_the_first_reply_unless_decoded_pages_are_cached() {
        let ids: Vec<u32> = (1..=700).collect();
        let mut s = session(&[ids[..200].into(), ids[..450].into(), ids.clone()]);
        for (k, r) in s.requests.iter_mut().enumerate() {
            r.reply_len = 150;
            let turns = [(0, 200), (200, 450), (450, 700)];
            r.spans = turns[..=k]
                .iter()
                .map(|&(start, end)| Span {
                    kind: SpanKind::UserTurn,
                    start,
                    end,
                })
                .collect();
        }
        let resumed_by = |replies, decoded, piece| {
            let a = Arm {
                rule: Rule {
                    replies,
                    decoded,
                    piece,
                    ..Rule::default()
                },
                stride: 1,
                snapshots: 60,
                pages: 60,
                budget: None,
            };
            resumed(1350, &run(&a, None, &[&[&s]]).unwrap().0)
        };
        assert_eq!(resumed_by(false, true, None), 192 + 448);
        assert_eq!(resumed_by(true, true, None), 192 + 192);
        assert_eq!(resumed_by(true, false, None), 192 + 448);
        // Pieces of 512 end at each prompt's last page edge too.
        assert_eq!(resumed_by(true, false, Some(512)), 192 + 448);
        // Packet MEM-8: the same under one budget of bytes, where no split
        // is chosen and the scheduler moves the bytes.
        let rule = Rule {
            replies: true,
            valued: true,
            shared: true,
            ..Rule::default()
        };
        let a = arm(60 * PAGE_BYTES + 60 * STATE_BYTES, 1, rule);
        assert!(a.budget.is_some());
        assert_eq!(
            resumed(1350, &run(&a, None, &[&[&s]]).unwrap().0),
            192 + 448
        );
    }

    #[test]
    fn a_pool_too_small_is_an_error_and_no_row() {
        let s = session(&[(1..=130).collect()]);
        let a = Arm {
            rule: Rule::default(),
            stride: 1,
            snapshots: 12,
            pages: 2,
            budget: None,
        };
        assert!(run(&a, None, &[&[&s]]).is_err());
    }

    /// 786,432 x 1000 / 1395 and 20,201,472 x 100 / 113, rounded down.
    #[test]
    fn the_folders_tried_by_hand() {
        let tried: Vec<_> = folders(1_000)
            .map(|(part, name, d)| (part, name, d.budget, d.page, d.state))
            .collect();
        assert_eq!(tried.len(), 9);
        assert_eq!(tried[0], (5, "raw", 200, 786_432, 20_201_472));
        assert_eq!(tried[4], (10, "pages coded", 100, 563_750, 20_201_472));
        assert_eq!(tried[8], (20, "both coded", 50, 563_750, 17_877_408));
    }

    /// Six prompts of eight pages each in a pool of twenty: pages and states
    /// are given up, and go to the folder.
    #[test]
    fn what_the_pools_give_up_is_written() {
        let sessions: Vec<Session> = (0..6u32)
            .map(|k| session(&[(k * 1_000..k * 1_000 + 500).collect()]))
            .collect();
        let each: Vec<[&Session; 1]> = sessions.iter().map(|s| [s]).collect();
        let groups: Vec<&[&Session]> = each.iter().map(|g| &g[..]).collect();
        let a = Arm {
            rule: Rule::default(),
            stride: 1,
            snapshots: 12,
            pages: 20,
            budget: None,
        };
        let room = Disk {
            budget: u64::MAX / 4,
            page: PAGE_BYTES,
            state: STATE_BYTES,
        };
        let (_, written) = run(&a, Some(room), &groups).unwrap();
        assert_eq!(written, [18, 12]);
        assert_eq!(written_bytes([2, 3]), 2 * 786_432 + 3 * 20_201_472);
    }
}
