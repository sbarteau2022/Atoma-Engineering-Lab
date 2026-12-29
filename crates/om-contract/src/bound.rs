//! The bound judge: what a report of a limit leaves open and what is wrong
//! with it.
//!
//! Provenance: part of `lib.rs` of this crate (packet WHY-1), split off on
//! 2026-12-29; no source carried.

use crate::record::{Bound, BoundKind, Cause, Ends, Redesign, Standing, State};
use crate::text::sha256;
use crate::{
    LAW_REFUTED, MAX_EVIDENCE, MAX_FALSE_ALARM_PERCENT, MIN_POWER_PERCENT, MIN_WORDS, MIN_WORLDS,
};
use om_ir::digest::Digest32;
use std::collections::BTreeSet;

/// Reads a file's bytes by its repository path; `None` when there is none.
pub type ReadFile<'a> = &'a dyn Fn(&str) -> Option<Vec<u8>>;

/// The words of a text that have a letter in them.
pub(crate) fn words(s: &str) -> usize {
    s.split_whitespace()
        .filter(|w| w.chars().any(char::is_alphabetic))
        .count()
}

/// Letters alone, so that neither a full stop nor a count makes another text.
pub(crate) fn bare(s: &str) -> String {
    let kept = s.chars().filter(|c| c.is_alphabetic());
    kept.flat_map(char::to_lowercase).collect()
}

/// Letters and digits: `seeds 0-63` and `seeds 64-127` are different data.
fn exact(s: &str) -> String {
    let kept = s.chars().filter(|c| c.is_alphanumeric());
    kept.flat_map(char::to_lowercase).collect()
}

/// What a report leaves open, by the kind of its limit. An open point is where
/// the next attempt goes; no law stands over one.
pub fn open_points(b: &Bound) -> Vec<String> {
    let mut open = instrument_points(b);
    match b.kind {
        BoundKind::Frozen => {
            open.push("a preregistration judges one test; it never closes an idea".into());
        }
        BoundKind::Resource => open.push("a missing resource is a need, not a law".into()),
        BoundKind::Measured | BoundKind::Derived => {}
    }
    for (standing, text) in &b.assumptions {
        if *standing != Standing::Held {
            open.push(format!("it assumes, {}: {text}", standing.name()));
        }
    }
    open
}

/// What is wrong with the instrument of a measured limit.
fn instrument_points(b: &Bound) -> Vec<String> {
    let mut open: Vec<String> = Vec::new();
    if b.kind != BoundKind::Measured {
        return open;
    }
    match &b.null {
        None => open.push("the instrument was not tried where nothing is there".into()),
        Some(s) => {
            if s.worlds < MIN_WORLDS {
                open.push(format!("null has under {MIN_WORLDS} worlds"));
            }
            if u64::from(s.hits) * 100 > u64::from(s.worlds) * u64::from(MAX_FALSE_ALARM_PERCENT) {
                open.push(format!(
                    "its instrument cries in {} of {} worlds where nothing is there",
                    s.hits, s.worlds
                ));
            }
        }
    }
    match &b.power {
        None => open.push("the instrument was not tried on a planted effect".into()),
        Some(s) => {
            if s.worlds < MIN_WORLDS {
                open.push(format!("power has under {MIN_WORLDS} worlds"));
            }
            if u64::from(s.hits) * 100 < u64::from(s.worlds) * u64::from(MIN_POWER_PERCENT) {
                open.push(format!(
                    "it sees the planted effect in {} of {} worlds only",
                    s.hits, s.worlds
                ));
            }
        }
    }
    open
}

/// What is wrong with a bound report, every point of it, so that one round
/// answers them all. Empty: it stands. `read` gives the evidence files.
pub fn judge_bound(b: &Bound, read: ReadFile<'_>) -> Vec<String> {
    judge(b, &|p| read(p).map(|bytes| size_and_digest(&bytes)))
}

/// What of an evidence file is judged. One over the limit is not hashed.
pub(crate) type Weighed = (u64, Option<Digest32>);

pub(crate) fn size_and_digest(bytes: &[u8]) -> Weighed {
    let size = bytes.len() as u64;
    (size, (size <= MAX_EVIDENCE).then(|| sha256(bytes)))
}

pub(crate) fn judge(b: &Bound, evidence: &dyn Fn(&str) -> Option<Weighed>) -> Vec<String> {
    let mut wrong: Vec<String> = Vec::new();
    let mut say = |s: String| wrong.push(format!("bound {}: {s}", b.name));
    if b.evidence.is_empty() {
        say("it names no evidence".into());
    }
    let mut listed: BTreeSet<&str> = BTreeSet::new();
    for (path, digest) in &b.evidence {
        if !listed.insert(path) {
            say(format!("evidence {path} is named twice"));
            continue;
        }
        match evidence(path) {
            None => say(format!("evidence {path} is not a file of the tree")),
            Some((0, _)) => say(format!("evidence {path} is empty")),
            Some((_, None)) => say(format!("evidence {path} is over {MAX_EVIDENCE} bytes")),
            Some((_, Some(is))) if is != *digest => {
                say(format!("evidence {path} is not the file it names"));
            }
            Some(_) => {}
        }
    }
    let states = b.redesigns.iter().filter_map(|r| match &r.state {
        State::Proposed => None,
        State::Kept(e) | State::Refuted(e) => Some(e.as_str()),
    });
    let shares = [&b.null, &b.power].into_iter().flatten();
    for e in shares.map(|s| s.evidence.as_str()).chain(states) {
        if !listed.contains(e) {
            say(format!("it cites {e}, which is not among its evidence"));
        }
    }

    // Lines that have to say something, and do.
    let mut lines = vec![("goal", &b.goal), ("claim", &b.claim), ("why", &b.why)];
    lines.extend(b.assumptions.iter().map(|a| ("assume", &a.1)));
    lines.extend(b.applies.iter().map(|a| ("there", &a.1)));
    for r in &b.redesigns {
        lines.extend([
            ("approach", &r.approach),
            ("predicts", &r.predicts),
            ("fails-if", &r.fails_if),
        ]);
    }
    for (key, text) in lines {
        if words(text) < MIN_WORDS {
            say(format!("`{key} {text}` says nothing"));
        }
    }
    if bare(&b.why) == bare(&b.claim) {
        say("the why repeats the claim".into());
    }
    match b.applies.as_slice() {
        [] => say(
            "it does not say where else the reason applies, or `none-found` and where that was \
             looked for; that relation is what is kept"
                .into(),
        ),
        [_] => {}
        many if many.iter().any(|a| a.0 == "none-found") => {
            say("it applies elsewhere and also `none-found`".into());
        }
        _ => {}
    }

    // An instrument nobody can trust closes nothing, and opens nothing but
    // itself.
    let live = |r: &&Redesign| !matches!(r.state, State::Refuted(_));
    let at_it = b.causes.contains(&Cause::Instrument)
        && b.redesigns
            .iter()
            .filter(live)
            .any(|r| r.attacks == Cause::Instrument);
    if !at_it {
        for p in instrument_points(b) {
            say(format!(
                "{p}; so its cause is instrument, and a redesign goes at that first"
            ));
        }
    }
    if b.kind == BoundKind::Derived && b.assumptions.is_empty() {
        say("a derived bound lists what it assumes".into());
    }

    if b.redesigns.is_empty() {
        say("nothing was tried or proposed against it".into());
    }
    for (n, r) in b.redesigns.iter().enumerate() {
        let refuted = matches!(r.state, State::Refuted(_));
        if exact(&r.found_on) == exact(&r.judged_on) && !refuted {
            say(format!(
                "redesign {} is judged on what suggested it ({})",
                n + 1,
                r.found_on
            ));
        }
        if r.attacks == Cause::Law {
            say(format!(
                "redesign {} attacks a law and names no cause",
                n + 1
            ));
        }
    }
    let law = b.causes.contains(&Cause::Law);
    match &b.ends {
        Ends::Iterate(n) => {
            let next = (*n as usize)
                .checked_sub(1)
                .and_then(|n| b.redesigns.get(n));
            match next {
                None => say(format!(
                    "it goes on with redesign {n}, which it does not have"
                )),
                Some(r) if !live(&r) => {
                    say(format!("it goes on with redesign {n}, which was refuted"));
                }
                // The instrument first, unless a better one is in use already.
                Some(r) if r.attacks != Cause::Instrument && !instrument_points(b).is_empty() => {
                    let mended = b.redesigns.iter().any(|r| {
                        r.attacks == Cause::Instrument && matches!(r.state, State::Kept(_))
                    });
                    if !mended {
                        say(format!(
                            "its instrument is open and it goes on with redesign {n}, which does \
                             not go at that"
                        ));
                    }
                }
                Some(_) => {}
            }
        }
        Ends::Owner(q) => {
            if !q.ends_with('?') || words(q) < MIN_WORDS {
                say(format!("`ends owner {q}` asks the owner nothing"));
            }
            if !b.redesigns.iter().any(|r| live(&r)) {
                say("it asks the owner and has no redesign ready beside the question".into());
            }
        }
        Ends::Law => {
            if !law {
                let causes: Vec<&str> = b.causes.iter().map(|c| c.name()).collect();
                say(format!(
                    "it ends as a law and its cause is {}",
                    causes.join(" and ")
                ));
            }
            for o in open_points(b) {
                say(format!("it is not a law while this is open: {o}"));
            }
            // Against different causes, and each with evidence of its own.
            let refuted = |by: &dyn Fn(&Redesign, &str) -> String| {
                let found = b.redesigns.iter().filter_map(|r| match &r.state {
                    State::Refuted(e) => Some(by(r, e)),
                    _ => None,
                });
                found.collect::<BTreeSet<String>>().len()
            };
            // A copy of a file under another name is the same evidence.
            let digest = |path: &str| {
                let named = b.evidence.iter().find(|e| e.0 == path);
                named.map_or_else(|| path.to_string(), |e| e.1.to_string())
            };
            let causes = refuted(&|r, _| r.attacks.name().to_string());
            let had = causes.min(refuted(&|_, e| digest(e)));
            let need = if b.kind == BoundKind::Derived {
                1
            } else {
                LAW_REFUTED
            };
            if had < need {
                say(format!(
                    "a law here needs {need} redesigns refuted, against different causes and with \
                     different evidence; it has {had}"
                ));
            }
        }
    }
    if law && (b.ends != Ends::Law || b.causes.len() > 1) {
        say("its cause is law and it does not end as one, or has another cause".into());
    }
    wrong
}
