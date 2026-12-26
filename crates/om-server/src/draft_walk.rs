//! `om-server relay-draft`: what recall stores and a request's own text would
//! have drafted of the replies a relay record holds (packet CIRC,
//! PR-CIRC-2 in ONE_MIND.md §6).
//!
//! Provenance: written in this repository, 2026-12-26. No source file is
//! carried.
//!
//! Each answered exchange is rendered by [`TextEdge::forced_reply`]: the
//! prompt's tokens, then the reply's. At reply position `i` a drafter sees
//! the prompt and the reply's first `i` tokens; its accepted tokens are the
//! longest common prefix of its draft and the rest of the reply. A walk
//! starts at position 0 and moves on by the accepted tokens plus one, as a
//! greedy verify step does, never past the reply's end.
//!
//! As a served request does, a reply ends with its first stop token and a
//! draft is cut before one. Both lanes draft as long as they do when served
//! at [`om_drive::DraftLength::MatchLength`]: at most 16 tokens, after a
//! match of at least three.
//!
//! Three drafters: `self`, lane S's read of the request and the reply so far
//! ([`om_drive::SessionRead`]); one recall store, lane R's read by
//! [`Rule::Freq`]; and `both`, at each step whichever of the two is accepted
//! for longer. `both` reads the answer to choose, so no server can do it; it
//! is not claimed to be the walk with the fewest steps.
//!
//! No model runs and no engine serves: a counterfactual on recorded text.

use crate::relay::verify;
use crate::text::TextEdge;
use om_drive::SessionRead;
use om_ir::digest::hex;
use om_torus::recall_store::{Rule, Store, Verdict};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// One drafter's offer at one reply position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Offer {
    pub drafted: u32,
    pub accepted: u32,
    /// The stream position a recalled draft was read from.
    pub from: Option<u32>,
}

/// What a walk over one reply counted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Walk {
    pub steps: u64,
    /// Steps at which something was drafted.
    pub drafts: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Reply positions the walk stood at with an accepted token.
    pub hits: Vec<usize>,
}

/// The offer a draft makes, cut before its first stop token.
fn offer(draft: &[u32], rest: &[u32], stop: &[u32], from: Option<u32>) -> Offer {
    let cut = draft.iter().position(|t| stop.contains(t));
    let draft = &draft[..cut.unwrap_or(draft.len())];
    Offer {
        drafted: draft.len() as u32,
        accepted: draft.iter().zip(rest).take_while(|(d, r)| d == r).count() as u32,
        from,
    }
}

/// A reply up to and with its first stop token.
pub fn ended<'a>(reply: &'a [u32], stop: &[u32]) -> &'a [u32] {
    let end = reply.iter().position(|t| stop.contains(t));
    &reply[..end.map_or(reply.len(), |i| i + 1)]
}

/// Lane S's offer at every reply position.
pub fn self_offers(prompt: &[u32], reply: &[u32], stop: &[u32]) -> Vec<Offer> {
    let mut read = SessionRead::new(prompt);
    let mut out = Vec::with_capacity(reply.len());
    for (i, &t) in reply.iter().enumerate() {
        out.push(offer(read.draft(), &reply[i..], stop, None));
        read.push(t);
    }
    out
}

/// Lane R's offer at every reply position, by [`Rule::Freq`].
pub fn store_offers(store: &Store, prompt: &[u32], reply: &[u32], stop: &[u32]) -> Vec<Offer> {
    let all = [prompt, reply].concat();
    (0..reply.len())
        .map(
            |i| match store.read(&all[..prompt.len() + i], Rule::Freq, None) {
                Verdict::Recall { tokens, from } => offer(&tokens, &reply[i..], stop, Some(from)),
                _ => Offer::default(),
            },
        )
        .collect()
}

/// At each position the offer accepted for longer; `a`'s on a tie.
pub fn longer(a: &[Offer], b: &[Offer]) -> Vec<Offer> {
    a.iter()
        .zip(b)
        .map(|(x, y)| if y.accepted > x.accepted { *y } else { *x })
        .collect()
}

/// Walks a reply of `offers.len()` tokens.
pub fn walk(offers: &[Offer]) -> Walk {
    let mut w = Walk::default();
    let mut i = 0;
    while i < offers.len() {
        let o = offers[i];
        w.steps += 1;
        w.drafts += u64::from(o.drafted > 0);
        w.drafted += u64::from(o.drafted);
        w.accepted += u64::from(o.accepted);
        if o.accepted > 0 {
            w.hits.push(i);
        }
        i += o.accepted as usize + 1;
    }
    w
}

fn line(out: &mut String, head: &str, w: &Walk) {
    let _ = writeln!(
        out,
        "{head} steps={} drafts={} drafted={} accepted={}",
        w.steps, w.drafts, w.drafted, w.accepted
    );
}

/// Reads the record in `dir` against each named store. One line for the
/// record, one a store, then for each exchange a `skip` line with its reason
/// or an `exchange` line, a `self` line and, a store, a `store` line, a
/// `both` line and one `source` line an atom with accepted tokens. Refused
/// when the record does not verify and when an accepted draft has no atom's
/// name.
pub fn report(dir: &Path, text: &TextEdge, stores: &[(String, Store)]) -> Result<String, String> {
    let record = verify(dir)?;
    let mut out = String::new();
    let _ = writeln!(out, "record head={}", hex(&record.head));
    for (name, s) in stores {
        let _ = writeln!(
            out,
            "with store={name} sha256={} atoms={} tokens={}",
            hex(&s.digest()),
            s.streams(),
            s.len()
        );
    }
    for x in &record.exchanges {
        let message = match &x.outcome {
            Err(fault) => Err(format!("fault:{fault}")),
            Ok(a) if a.status != 200 => Err(format!("status:{}", a.status)),
            Ok(a) => serde_json::from_slice::<serde_json::Value>(&a.body)
                .ok()
                .and_then(|v| v.get("choices")?.get(0)?.get("message").cloned())
                .ok_or_else(|| "no_message".to_string()),
        };
        let forced = message.and_then(|m| {
            text.forced_reply(&x.request, &m)
                .map_err(|e| format!("not_forceable:{e}"))
        });
        let f = match forced {
            Ok(f) => f,
            Err(why) => {
                let _ = writeln!(out, "skip seq={} why={why}", x.seq);
                continue;
            }
        };
        let stop = text.stop_tokens();
        let reply = ended(&f.reply, stop);
        let _ = writeln!(
            out,
            "exchange seq={} prompt={} reply={}",
            x.seq,
            f.prompt.len(),
            reply.len()
        );
        let own = self_offers(&f.prompt, reply, stop);
        line(&mut out, &format!("self seq={}", x.seq), &walk(&own));
        for (name, s) in stores {
            let offers = store_offers(s, &f.prompt, reply, stop);
            let w = walk(&offers);
            line(&mut out, &format!("store seq={} store={name}", x.seq), &w);
            line(
                &mut out,
                &format!("both seq={} store={name}", x.seq),
                &walk(&longer(&own, &offers)),
            );
            let mut atoms: BTreeMap<[u8; 32], u64> = BTreeMap::new();
            for &i in &w.hits {
                let atom = offers[i].from.and_then(|p| s.name_of(p)).ok_or_else(|| {
                    format!(
                        "store {name}: an accepted draft names no atom (seq={}, position={i})",
                        x.seq
                    )
                })?;
                *atoms.entry(atom).or_default() += u64::from(offers[i].accepted);
            }
            for (atom, n) in atoms {
                let _ = writeln!(
                    out,
                    "source seq={} store={name} atom={} accepted={n}",
                    x.seq,
                    hex(&atom)
                );
            }
        }
    }
    Ok(out)
}
