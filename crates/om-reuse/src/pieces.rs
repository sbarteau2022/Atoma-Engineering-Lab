//! `om-reuse pieces --corpus FILE --tokens N --ms L:MS,...`: where the pieces
//! of a prompt should end when later prompts resume from the states there
//! (PR-PIECE-PLAN, evidence/metal4/piece-plan/PREREG.txt).
//!
//! Provenance: written in this repository, 2026-12-26; no outside code.
//!
//! No model runs. `--ms` holds measured times of one prompt of `--tokens`
//! tokens read in pieces of `L`; a piece's time is fitted from them. A prompt
//! resumes at the deepest cut inside what it shares with an earlier prompt,
//! where both plans cut alike up to it, and no state is ever dropped.

use crate::corpus::{read, Corpus, Request, Split};
use crate::opt;
use om_ir::text::Span;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::path::Path;

const PAGE: u32 = 64;

/// Where a prompt's pieces end, short of its own end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    piece: u32,
    /// Also at the last page edge inside every span.
    turns: bool,
}

fn cuts(plan: Plan, len: u32, spans: &[Span]) -> Vec<u32> {
    let mut at: Vec<u32> = (1..=len / plan.piece).map(|i| i * plan.piece).collect();
    if plan.turns {
        let edge = |s: &Span| Some(s.end / PAGE * PAGE).filter(|&e| e > s.start);
        at.extend(spans.iter().filter_map(edge));
        at.sort_unstable();
        at.dedup();
    }
    at.retain(|&c| c < len);
    at
}

/// The least-squares time of a piece, ms: a constant and a cost per token.
fn fit(tokens: u32, ms: &[(u32, f64)]) -> (f64, f64) {
    let n = ms.len() as f64;
    let xs: Vec<f64> = ms
        .iter()
        .map(|&(piece, _)| f64::from(tokens.div_ceil(piece)))
        .collect();
    let (mx, my) = (
        xs.iter().sum::<f64>() / n,
        ms.iter().map(|m| m.1).sum::<f64>() / n,
    );
    let sxy: f64 = xs.iter().zip(ms).map(|(x, m)| (x - mx) * (m.1 - my)).sum();
    let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
    // Times that are exactly a time a piece can leave either number a hair
    // below 0 by rounding: that is nothing.
    let near = |v: f64, ms: f64| if v < 0.0 && ms > -1e-9 * my { 0.0 } else { v };
    let each = near(sxy / sxx, sxy / sxx * mx);
    let rest = my - each * mx;
    (each, near(rest, rest) / f64::from(tokens))
}

/// Tokens computed, pieces run and states made for all prompts in order.
fn run(plan: Plan, prompts: &[&Request]) -> (u64, u64, u64) {
    // A running hash over the pieces: equal at a cut only where the tokens
    // up to it are equal and were cut alike.
    let mut held: BTreeSet<[u8; 32]> = BTreeSet::new();
    let (mut tokens, mut pieces) = (0u64, 0u64);
    for r in prompts {
        let len = r.ids.len() as u32;
        let ends = cuts(plan, len, &r.spans);
        let mut keys = Vec::with_capacity(ends.len());
        let (mut before, mut from) = ([0u8; 32], 0usize);
        for &c in &ends {
            before = link(&before, &r.ids[from..c as usize]);
            from = c as usize;
            keys.push(before);
        }
        let known = keys.iter().take_while(|k| held.contains(*k)).count();
        let hit = if known == 0 { 0 } else { ends[known - 1] };
        tokens += u64::from(len - hit);
        pieces += (ends.len() - known) as u64 + 1;
        held.extend(keys);
    }
    (tokens, pieces, held.len() as u64)
}

fn link(before: &[u8; 32], ids: &[u32]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(before);
    for id in ids {
        h.update(id.to_le_bytes());
    }
    h.finalize().into()
}

pub fn cmd(args: &[String]) -> Result<(), OmError> {
    let need = |key: &str| opt(args, key).unwrap_or_else(|| crate::usage(key));
    let refused = |what: &str| OmError::Refused(format!("om-reuse pieces: {what}"));
    let text = String::from_utf8(read(Path::new(need("--corpus")))?)
        .map_err(|e| refused(&format!("the corpus is not text ({e})")))?;
    let corpus = Corpus::parse(&text)?;
    let tokens: u32 = need("--tokens")
        .parse()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| refused("--tokens is a count of tokens above 0"))?;
    let ms: Vec<(u32, f64)> = need("--ms")
        .split(',')
        .map(|p| {
            let (l, t) = p.split_once(':')?;
            let l = l.parse().ok().filter(|&l| l > 0)?;
            let t = t.parse().ok().filter(|t: &f64| t.is_finite() && *t > 0.0)?;
            Some((l, t))
        })
        .collect::<Option<_>>()
        .filter(|v: &Vec<_>| v.len() > 1)
        .ok_or_else(|| refused("--ms is L:MS,L:MS,..."))?;
    let (each, token) = fit(tokens, &ms);
    // Lengths that cut the prompt into as many pieces give no line to fit.
    if !(each.is_finite() && token.is_finite() && each >= 0.0 && token >= 0.0) {
        return Err(refused(&format!(
            "--ms fits {each:.2} ms a piece and {token:.4} ms a token: no time of a piece"
        )));
    }
    println!("a piece takes {each:.2} ms and {token:.4} ms a token");
    for &(piece, t) in &ms {
        let fitted = each * f64::from(tokens.div_ceil(piece)) + token * f64::from(tokens);
        println!(
            "  pieces of {piece}: {t:.1} ms measured, {:+.1} % fitted",
            (fitted / t - 1.0) * 100.0
        );
    }
    for split in [Split::Dev, Split::Held] {
        let of = corpus.sessions.iter().filter(|s| s.split == split);
        let prompts: Vec<&Request> = of.flat_map(|s| &s.requests).collect();
        if prompts.is_empty() {
            continue;
        }
        let all: usize = prompts.iter().map(|r| r.ids.len()).sum();
        println!(
            "{}: {} prompts of {all} tokens",
            split.name(),
            prompts.len()
        );
        let mut today = None;
        for turns in [false, true] {
            for piece in [64, 128, 256, 512, 1024] {
                let (computed, pieces, states) = run(Plan { piece, turns }, &prompts);
                let time = each * pieces as f64 + token * computed as f64;
                let base = *today.get_or_insert(time);
                println!(
                    "  {} {piece:4}: {computed:9} tokens computed, {pieces:6} pieces, {states:6} states made, {:9.1} s, {:.3} of today",
                    if turns { "turns" } else { "grid " },
                    time / 1000.0,
                    time / base
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::text::SpanKind;

    fn request(ends: &[u32], ids: Vec<u32>) -> Request {
        let mut start = 0;
        let spans = ends.iter().map(|&end| {
            let s = Span {
                kind: SpanKind::UserTurn,
                start,
                end,
            };
            start = end;
            s
        });
        Request {
            spans: spans.collect(),
            ids,
            reply_len: 1,
            reply_tool: false,
            think_ms: 0,
            calls: Vec::new(),
        }
    }

    #[test]
    fn a_cut_follows_from_what_is_before_it() {
        let r = request(&[10, 200, 700], (0..700).collect());
        let at = |piece, turns| cuts(Plan { piece, turns }, 700, &r.spans);
        assert_eq!(at(256, false), [256, 512]);
        // No page edge inside the first span; 192 in the second, 640 in the third.
        assert_eq!(at(256, true), [192, 256, 512, 640]);
        // A prompt that goes on after 700 keeps every cut of this one.
        let more = request(&[10, 200, 700, 900], (0..900).collect());
        let longer = cuts(
            Plan {
                piece: 256,
                turns: true,
            },
            900,
            &more.spans,
        );
        assert!(longer.starts_with(&at(256, true)));
    }

    #[test]
    fn a_prompt_resumes_only_where_both_were_cut_alike() {
        let one = request(&[200, 600], (0..600).collect());
        let two = request(&[200, 600, 800], (0..800).collect());
        let grid = Plan {
            piece: 256,
            turns: false,
        };
        assert_eq!(run(grid, &[&one, &two]), (600 + 288, 3 + 2, 3));
        let turns = Plan {
            piece: 256,
            turns: true,
        };
        // Cuts 192, 256, 512, 576; then 768 of the longer one.
        assert_eq!(run(turns, &[&one, &two]), (600 + 224, 5 + 2, 5));
        // The same tokens cut elsewhere before the shared part's end: only the start is taken.
        let other = request(&[300, 600, 800], (0..800).collect());
        assert_eq!(run(turns, &[&one, &other]).0, 600 + 800);
    }

    #[test]
    fn a_line_is_fitted_exactly() {
        let ms: Vec<(u32, f64)> = [64, 256, 512]
            .map(|l: u32| (l, 30.0 * f64::from(4028u32.div_ceil(l)) + 0.9 * 4028.0))
            .to_vec();
        let (each, token) = fit(4028, &ms);
        assert!((each - 30.0).abs() < 1e-9 && (token - 0.9).abs() < 1e-9);
    }

    #[test]
    fn a_prompt_that_ends_on_a_piece_edge_is_not_cut_there() {
        let grid = Plan {
            piece: 64,
            turns: false,
        };
        assert_eq!(cuts(grid, 512, &[]), [64, 128, 192, 256, 320, 384, 448]);
    }

    /// Times that fall a hair as the pieces grow in number: below 1e-9 of the
    /// mean time it is rounding and a piece costs nothing, past it it is not.
    #[test]
    fn only_a_hair_below_nothing_is_nothing() {
        let of = |slope: f64| {
            let ms =
                [64, 256, 512].map(|l: u32| (l, 4000.0 + slope * f64::from(4028u32.div_ceil(l))));
            fit(4028, &ms)
        };
        // The mean has 29 pieces (63, 16 and 8) and 4000 ms.
        assert_eq!(of(-1e-8).0, 0.0);
        assert!((of(-1e-6).0 + 1e-6).abs() < 1e-9);
    }
}
