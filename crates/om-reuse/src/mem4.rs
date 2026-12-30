//! `om-reuse mem4 --corpus FILE`: which recurrent states a sequence keeps
//! (packet MEM-4, evidence/memory-audit/PREREG-MEM-4.txt).
//!
//! Provenance: written in this repository (packet MEM-4); no outside code.
//!
//! Each session is one line of prompts. A prompt resumes from the deepest
//! state it holds at or before the end of what it shares with the prompt
//! before it, and computes the rest; only the boundaries it computed, and the
//! states it had kept and still shares, can be kept for the next one. K/V
//! pages are never short here, and the replies' own ids are not in the corpus,
//! so no arm has a state past the prompt's end.

use crate::corpus::{read, Corpus, Split};
use crate::opt;
use om_ir::text::{Span, SpanKind};
use om_ir::OmError;
use std::path::Path;

/// The server's page, in tokens.
const PAGE: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// A state at every page boundary: the ceiling.
    Every,
    /// The last boundary, then 64, 128, 256 ... tokens before it.
    Doubling,
    Even,
    Newest,
    /// The exact end of each prompt, on a boundary or not.
    Ends,
}

/// The positions kept, ascending, of those `have` offers (ascending, at most
/// `len`), for a sequence of `len` tokens.
fn keep(arm: Arm, k: usize, len: u32, have: &[u32]) -> Vec<u32> {
    let last = len / PAGE;
    let nearest = |back: u32| -> Option<u32> {
        let want = last.checked_sub(back)? * PAGE;
        have.iter().copied().min_by_key(|p| p.abs_diff(want))
    };
    let mut out: Vec<u32> = match arm {
        Arm::Every => have.to_vec(),
        Arm::Newest | Arm::Ends => have[have.len().saturating_sub(k)..].to_vec(),
        Arm::Doubling => (0..k)
            .filter_map(|i| nearest(if i == 0 { 0 } else { 1 << (i - 1) }))
            .collect(),
        Arm::Even => (0..k as u32)
            .filter_map(|i| nearest(last * i / k as u32))
            .collect(),
    };
    out.sort_unstable();
    out.dedup();
    out
}

/// What one line of prompts reuses: tokens resumed from a state, and the most
/// states held at once.
fn run(arm: Arm, k: usize, line: &[&[u32]]) -> (u64, usize) {
    let (mut kept, mut before): (Vec<u32>, &[u32]) = (Vec::new(), &[]);
    let (mut hits, mut most) = (0u64, 0);
    for ids in line {
        let len = ids.len() as u32;
        // The last token always runs: its logits are the answer.
        let shared = shared(before, ids).min(len.saturating_sub(1));
        kept.retain(|&p| p <= shared);
        let hit = kept.last().copied().unwrap_or(0);
        hits += u64::from(hit);
        if arm == Arm::Ends {
            kept.push(len);
        } else {
            kept.extend((hit / PAGE + 1..=len / PAGE).map(|p| p * PAGE));
        }
        kept = keep(arm, k, len, &kept);
        most = most.max(kept.len());
        before = ids;
    }
    (hits, most)
}

/// One more place for a state: the end of the pages found cached where no
/// state stood, or the last boundary in the leading spans of system and tools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum More {
    Nothing,
    Branch,
    Head,
}

/// The end of the leading spans of system and tools, 0 without any.
fn head(spans: &[Span]) -> u32 {
    let of = |s: &&Span| matches!(s.kind, SpanKind::System | SpanKind::ToolSchema);
    spans.iter().take_while(of).last().map_or(0, |s| s.end)
}

/// All prompts in one store: tokens resumed, and the states made. A prompt
/// resumes from the deepest state on what it shares with any earlier one.
/// `last` boundaries of each prompt keep a state (none: every boundary), and
/// so does the place `more` names. With each prompt comes the end of its head.
fn store(last: Option<u32>, more: More, prompts: &[(&[u32], u32)]) -> (u64, usize) {
    let mut held: Vec<(&[u32], Vec<u32>)> = Vec::new();
    let (mut hits, mut made) = (0u64, 0);
    for &(ids, head) in prompts {
        let len = ids.len() as u32;
        let (mut hit, mut pages) = (0, 0);
        for (before, states) in &held {
            let end = shared(before, ids).min(len.saturating_sub(1)) / PAGE * PAGE;
            pages = pages.max(end);
            let deepest = states.iter().copied().filter(|&p| p <= end).max();
            hit = hit.max(deepest.unwrap_or(0));
        }
        hits += u64::from(hit);
        let ends = len / PAGE;
        let first = last.map_or(1, |n| (ends + 1).saturating_sub(n).max(1));
        // Only a boundary this prompt computes can get a state.
        let mut new: Vec<u32> = (first.max(hit / PAGE + 1)..=ends)
            .map(|p| p * PAGE)
            .collect();
        let place = match more {
            More::Nothing => 0,
            More::Branch => pages,
            More::Head => head / PAGE * PAGE,
        };
        if place > hit && !new.contains(&place) {
            new.push(place);
        }
        made += new.len();
        held.push((ids, new));
    }
    (hits, made)
}

fn shared(a: &[u32], b: &[u32]) -> u32 {
    a.iter().zip(b).take_while(|(x, y)| x == y).count() as u32
}

pub fn cmd_mem4(args: &[String]) -> Result<(), OmError> {
    let path = opt(args, "--corpus").unwrap_or_else(|| crate::usage("--corpus"));
    let text = String::from_utf8(read(Path::new(path))?)
        .map_err(|e| OmError::Refused(format!("om-reuse mem4: the corpus is not text ({e})")))?;
    let corpus = Corpus::parse(&text)?;
    for split in [Split::Dev, Split::Held] {
        let lines: Vec<Vec<&[u32]>> = corpus
            .sessions
            .iter()
            .filter(|s| s.split == split)
            .map(|s| s.requests.iter().map(|r| r.ids.as_slice()).collect())
            .collect();
        let total = |arm, k| {
            lines.iter().fold((0, 0), |(h, m), l| {
                let (hits, most) = run(arm, k, l);
                (h + hits, m.max(most))
            })
        };
        if lines.is_empty() {
            continue;
        }
        if lines.iter().all(|l| l.len() < 2) {
            return Err(OmError::Refused(format!(
                "om-reuse mem4: no {} session has a second prompt",
                split.name()
            )));
        }
        let prompt: usize = lines.iter().flatten().map(|p| p.len()).sum();
        let (ceiling, most) = total(Arm::Every, 0);
        if ceiling == 0 {
            return Err(OmError::Refused(format!(
                "om-reuse mem4: no {} prompt repeats anything of the one before",
                split.name()
            )));
        }
        println!(
            "{}: {} sessions, {} prompts, {prompt} prompt tokens; a state at every page: {ceiling} hit tokens, at most {most} states",
            split.name(),
            lines.len(),
            lines.iter().map(Vec::len).sum::<usize>()
        );
        let mut back: Vec<u32> = lines
            .iter()
            .flat_map(|l| l.windows(2).map(|w| w[0].len() as u32 - shared(w[0], w[1])))
            .collect();
        back.sort_unstable();
        let within = |d: u32| back.partition_point(|&b| b <= d);
        println!(
            "  departs from the prompt before at most 0, 64, 128, 1024 tokens before its end: {}, {}, {}, {} of {}; median {}, most {}",
            within(0),
            within(64),
            within(128),
            within(1024),
            back.len(),
            back[back.len() / 2],
            back[back.len() - 1]
        );
        for arm in [Arm::Doubling, Arm::Even, Arm::Newest, Arm::Ends] {
            let row: Vec<String> = (1..=8)
                .map(|k| {
                    let (hits, most) = total(arm, k);
                    assert!(most <= k);
                    format!("{:.2}", (1.0 - hits as f64 / ceiling as f64) * 100.0)
                })
                .collect();
            println!(
                "  {arm:?}, % of those lost with K = 1..8: {}",
                row.join("  ")
            );
        }
        let all: Vec<(&[u32], u32)> = corpus
            .sessions
            .iter()
            .filter(|s| s.split == split)
            .flat_map(|s| &s.requests)
            .map(|r| (r.ids.as_slice(), head(&r.spans)))
            .collect();
        let (ceiling, made) = store(None, More::Nothing, &all);
        println!("  one store for all sessions; a state at every page: {ceiling} hit tokens, {made} states made");
        for (name, last, more) in [
            ("the last", 1, More::Nothing),
            ("the last two", 2, More::Nothing),
            ("the last and the branch", 1, More::Branch),
            ("the last two and the branch", 2, More::Branch),
            ("the last two and the head", 2, More::Head),
        ] {
            let (hits, made) = store(Some(last), more, &all);
            println!(
                "  {name}: {:.2} % lost, {made} states made",
                (1.0 - hits as f64 / ceiling as f64) * 100.0
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_double_from_the_last_boundary() {
        let have: Vec<u32> = (1..=40).map(|p| p * PAGE).collect();
        let pages = |v: Vec<u32>| v.iter().map(|p| p / PAGE).collect::<Vec<_>>();
        let len = 40 * PAGE + 5;
        assert_eq!(
            pages(keep(Arm::Doubling, 5, len, &have)),
            [32, 36, 38, 39, 40]
        );
        // Nothing stands 64 pages back in 40: fewer states, not another place.
        assert_eq!(pages(keep(Arm::Doubling, 8, len, &have)).len(), 7);
        assert_eq!(pages(keep(Arm::Even, 4, len, &have)), [10, 20, 30, 40]);
        assert_eq!(pages(keep(Arm::Newest, 2, len, &have)), [39, 40]);
    }

    /// A state on a span that was reused is there only if it was kept.
    #[test]
    fn a_state_that_was_not_kept_is_not_invented() {
        let a: Vec<u32> = (0..640).collect();
        let mut b = a.clone();
        b.extend(1000..1064);
        // The third prompt leaves the line at token 300.
        let mut c = a[..300].to_vec();
        c.extend(5000..5100);
        let line: [&[u32]; 3] = [&a, &b, &c];
        assert_eq!(run(Arm::Every, 0, &line).0, 640 + 256);
        // One state: at 640, then at 704; nothing is left at 300.
        assert_eq!(run(Arm::Newest, 1, &line), (640, 1));
        assert_eq!(run(Arm::Ends, 1, &line), (640, 1));
        // 10, 9, 8, 6, 2 pages kept, then 11, 10, 9, 8 (7 is gone), 2.
        assert_eq!(run(Arm::Doubling, 5, &line).0, 640 + 128);
    }

    /// A prompt asked again whole still computes its last token, so a state at
    /// its very end is of no use to it.
    #[test]
    fn the_last_token_always_runs() {
        let a: Vec<u32> = (0..128).collect();
        assert_eq!(run(Arm::Every, 0, &[&a, &a]).0, 64);
        assert_eq!(store(None, More::Nothing, &[(&a, 0), (&a, 0)]).0, 64);
    }

    #[test]
    fn the_head_is_system_and_tools_up_to_the_first_other_span() {
        let of = |kinds: &[SpanKind]| -> Vec<Span> {
            let at = |i: usize| i as u32 * 10;
            let span = |(i, k): (usize, &SpanKind)| Span {
                kind: *k,
                start: at(i),
                end: at(i + 1),
            };
            kinds.iter().enumerate().map(span).collect()
        };
        use SpanKind::{System, ToolSchema, UserTurn};
        assert_eq!(head(&of(&[System, ToolSchema, UserTurn, System])), 20);
        assert_eq!(head(&of(&[ToolSchema, System])), 20);
        assert_eq!(head(&of(&[UserTurn, System])), 0);
        assert_eq!(head(&[]), 0);
    }

    /// The second prompt that departs at token 300 leaves a state at 256; the
    /// third finds it.
    #[test]
    fn the_end_of_the_pages_found_gets_a_state_where_none_stood() {
        let head: Vec<u32> = (0..300).collect();
        let with = |n: u32| [&head[..], &(n..n + 200).collect::<Vec<_>>()].concat();
        let (a, b, c) = (with(1000), with(2000), with(3000));
        let all: [(&[u32], u32); 3] = [(&a, 200), (&b, 200), (&c, 200)];
        assert_eq!(store(None, More::Nothing, &all), (512, 7 + 3 + 3));
        assert_eq!(store(Some(2), More::Nothing, &all), (0, 6));
        assert_eq!(store(Some(2), More::Branch, &all), (256, 7));
        // The head ends at 200: its last boundary is 192, there for the second.
        assert_eq!(store(Some(2), More::Head, &all), (384, 7));
    }
}
