//! The handback judge: every answer held against the two trees.
//!
//! Provenance: part of `lib.rs` of this crate (packet WHY-1), split off on
//! 2026-12-29; no source carried.

use crate::bound::{bare, judge, size_and_digest, words, ReadFile, Weighed};
use crate::record::{Answer, Contract, Handback, Place, Side};
use crate::text::{legible, path_word};
use crate::{MIN_QUOTE, MIN_WORDS};
use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// What the orchestrator sees of the two trees by its own graphs, whatever the
/// handback says of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    /// Every symbol of the base tree whose code (body digest) is not the same
    /// in the submitted one, the innermost ones, removed ones included.
    pub moved: Vec<(String, String)>,
    /// Every symbol whose code is the same and whose text is not: a comment
    /// in it changed, or how its lines are broken.
    pub reworded: Vec<(String, String)>,
    /// Every file that differs in anything else, ascending: outside its
    /// symbols, by a symbol added, or because the graph does not hold it.
    pub also: Vec<String>,
}

/// What the check of a handback found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Verdict {
    /// Every point that is wrong. Empty: the handback is taken.
    pub wrong: Vec<String>,
    pub changed: usize,
    pub held: usize,
    pub unread: usize,
    /// How many different reasons the held places have.
    pub reasons: usize,
    /// What was to be touched and was not.
    pub untouched: Vec<(String, String)>,
    /// What was to be touched and differs in a comment or its line breaks
    /// alone: done, where the comment was the task, and nothing a program sees.
    pub reworded: Vec<(String, String)>,
}

/// A file of a tree: its bytes, and its lines once they are asked for.
struct Source {
    bytes: Vec<u8>,
    lines: OnceCell<Vec<String>>,
}

impl Source {
    fn lines(&self) -> &[String] {
        self.lines.get_or_init(|| lines_of(&self.bytes))
    }
}

/// A tree as one check reads it: each file once, however much rests on it.
struct Held<'a> {
    read: ReadFile<'a>,
    files: RefCell<BTreeMap<String, Option<Rc<Source>>>>,
    weighed: RefCell<BTreeMap<String, Option<Weighed>>>,
}

impl<'a> Held<'a> {
    fn new(read: ReadFile<'a>) -> Held<'a> {
        Held {
            read,
            files: RefCell::default(),
            weighed: RefCell::default(),
        }
    }

    /// The file of a place, which is kept.
    fn file(&self, path: &str) -> Option<Rc<Source>> {
        let read = || {
            let bytes = (self.read)(path)?;
            Some(Rc::new(Source {
                bytes,
                lines: OnceCell::new(),
            }))
        };
        let mut files = self.files.borrow_mut();
        files.entry(path.to_string()).or_insert_with(read).clone()
    }

    /// An evidence file, of which only its weight is kept. Asked once the
    /// places are judged, so that a file of one of them is at hand.
    fn weigh(&self, path: &str) -> Option<Weighed> {
        let weigh = || match self.files.borrow().get(path) {
            Some(held) => held.as_ref().map(|f| size_and_digest(&f.bytes)),
            None => (self.read)(path).map(|bytes| size_and_digest(&bytes)),
        };
        let mut weighed = self.weighed.borrow_mut();
        *weighed.entry(path.to_string()).or_insert_with(weigh)
    }
}

/// The whole lines that hold the bytes `start..end`, as [`lines_of`] has them.
fn lines_at(bytes: &[u8], start: usize, end: usize) -> Vec<String> {
    let from = bytes
        .get(..start)
        .and_then(|b| b.iter().rposition(|c| *c == b'\n'))
        .map_or(0, |n| n + 1);
    let to = bytes
        .get(end..)
        .and_then(|b| b.iter().position(|c| *c == b'\n'))
        .map_or(bytes.len(), |n| end + n);
    lines_of(bytes.get(from..to).unwrap_or_default())
}

/// Without the white space at their ends. What stands before a line is kept: a
/// `use` that went from the top into a module stands further in there.
fn lines_of(bytes: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(bytes);
    text.lines().map(|l| l.trim_end().to_string()).collect()
}

/// Whether a line writes `name` as a word of its own.
pub fn writes(line: &str, name: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let alone = |(at, n): (usize, &str)| {
        !line[..at].ends_with(word) && !line[at + n.len()..].starts_with(word)
    };
    !name.is_empty() && line.match_indices(name).any(alone)
}

/// Whether a line of one of the place's sites stands fewer times in the file
/// than it did, as far in as it stood: `use a::X;` in a test module does not
/// stand for the one that went from the top.
fn lines_went(p: &Place, before: &Source, after: Option<&Source>) -> bool {
    let (was, now) = (before.lines(), after.map_or(&[][..], Source::lines));
    let count = |of: &[String], l: &String| of.iter().filter(|x| *x == l).count();
    let sites = p.sites.iter();
    sites
        .flat_map(|s| lines_at(&before.bytes, s.start as usize, s.end as usize))
        .any(|l| count(now, &l) < count(was, &l))
}

/// Whether a line of one of the place's sites stands another number of times
/// in `one` than in `other`: two trees that both came from `base`, the tree
/// the sites are of.
pub fn site_lines_differ(p: &Place, base: &[u8], one: &[u8], other: &[u8]) -> bool {
    let (one, other) = (lines_of(one), lines_of(other));
    let count = |of: &[String], l: &String| of.iter().filter(|x| *x == l).count();
    let sites = p.sites.iter();
    sites
        .flat_map(|s| lines_at(base, s.start as usize, s.end as usize))
        .any(|l| count(&one, &l) != count(&other, &l))
}

/// Whether `text` says something: [`MIN_WORDS`] words with a letter in them.
pub fn is_a_reason(text: &str) -> bool {
    words(text) >= MIN_WORDS
}

/// What is wrong with the quotes of a place said to hold.
fn quotes_wrong(p: &Place, base: &Source, quotes: &[String]) -> Option<String> {
    let solid = |q: &str| q.chars().filter(|c| !c.is_whitespace()).count() >= MIN_QUOTE;
    if p.side == Side::Caller && !p.sites.is_empty() {
        if quotes.len() != p.sites.len() {
            return Some(format!(
                "it has {} sites and {} quotes",
                p.sites.len(),
                quotes.len()
            ));
        }
        for (s, q) in p.sites.iter().zip(quotes) {
            // A path over two lines is quoted by its first.
            let is = lines_at(&base.bytes, s.start as usize, s.end as usize);
            if is.first().map(|l| legible(l)) != Some(legible(q)) {
                return Some(format!("{q:?} is not the whole of line {}", s.line));
            }
        }
        return None;
    }
    let mut lines = match p.sites.first() {
        Some(s) => lines_at(&base.bytes, s.start as usize, s.end as usize),
        None => base.lines().to_vec(),
    };
    for l in &mut lines {
        *l = l.trim_start().to_string();
    }
    // The contract gives a definition's name, and a line like `pub struct X {`
    // is guessed from it: a line of code without the name, where there is one.
    let name = p.within.rsplit("::").next().unwrap_or(&p.within);
    let blind = |l: &String| {
        let code = !l.starts_with("//") && !l.starts_with("#[");
        code && l.chars().any(char::is_alphanumeric) && !l.contains(name)
    };
    if p.side == Side::Dependency && lines.iter().any(blind) {
        lines.retain(blind);
    }
    // A whole file: the line it was issued for, and not any line of it.
    let named = |l: &String| p.writes.iter().any(|n| writes(l, n));
    let used = |l: &String| named(l) && !l.starts_with("//");
    if p.sites.is_empty() && lines.iter().any(used) {
        lines.retain(used);
    } else if p.sites.is_empty() && lines.iter().any(named) {
        lines.retain(named);
    }
    let stands = |q: &str| lines.iter().any(|l| legible(l) == legible(q));
    match quotes {
        [q] if !stands(q) && !p.writes.is_empty() => Some(format!(
            "{q:?} is not a whole line of it that writes {}",
            p.writes.join(" or ")
        )),
        [q] if !stands(q) => Some(format!("{q:?} is not a whole line of it, or only names it")),
        [q] if !solid(q) && lines.iter().any(|l| solid(l)) => Some(format!(
            "{q:?} is a line of under {MIN_QUOTE} characters, and it has longer ones"
        )),
        [_] => None,
        _ => Some("one line of it is to be quoted".to_string()),
    }
}

/// The orchestrator's check of a handback against the contract it issued.
/// `base` and `sent` read a file of the base tree and of the submitted one;
/// `seen` is how the two differ, as the orchestrator's own graphs have it.
pub fn check_handback(
    c: &Contract,
    h: &Handback,
    base: ReadFile<'_>,
    sent: ReadFile<'_>,
    seen: &Seen,
) -> Verdict {
    let mut v = Verdict::default();
    if h.contract != c.digest() {
        v.wrong
            .push("it answers another contract than the one issued".into());
        return v;
    }
    let has = |list: &[(String, String)], path: &str, name: &str| {
        list.iter().any(|t| t.0 == path && t.1 == name)
    };
    // A symbol is touched through what is inside it, and the contract was
    // issued with the neighbourhood of all of that.
    let inside = |name: &str, of: &str| {
        name.strip_prefix(of)
            .is_some_and(|r| r.is_empty() || r.starts_with("::"))
    };
    let in_touched =
        |path: &str, name: &str| c.touched.iter().any(|t| t.0 == path && inside(name, &t.1));
    for (path, name) in &seen.moved {
        if !in_touched(path, name) {
            v.wrong.push(format!(
                "{path} {name} changed and is not in the contract, so its neighbourhood was never \
                 read; ask for the contract again with it"
            ));
        }
    }
    let among = |list: &[(String, String)], path: &str, name: &str| {
        list.iter().any(|m| m.0 == path && inside(&m.1, name))
    };
    // What was to be touched and was not, a comment in it included.
    let still = |t: &&(String, String)| {
        !among(&seen.moved, &t.0, &t.1) && !among(&seen.reworded, &t.0, &t.1)
    };
    v.untouched = c.touched.iter().filter(still).cloned().collect();
    let only = |t: &&(String, String)| {
        !among(&seen.moved, &t.0, &t.1) && among(&seen.reworded, &t.0, &t.1)
    };
    v.reworded = c.touched.iter().filter(only).cloned().collect();
    for (path, name) in &v.untouched {
        match h.untouched.iter().find(|u| u.0 == *path && u.1 == *name) {
            None => v.wrong.push(format!(
                "{} {name} was to be changed and was not; say why in an `untouched` line",
                path_word(path)
            )),
            Some(u) if words(&u.2) < MIN_WORDS => v
                .wrong
                .push(format!("untouched {path} {name}: `{}` is no reason", u.2)),
            Some(_) => {}
        }
    }
    for (path, name, _) in &h.untouched {
        if !has(&v.untouched, path, name) {
            v.wrong.push(format!(
                "untouched {path} {name}: it did change, or was not to be"
            ));
        }
    }
    let named: BTreeSet<_> = h.untouched.iter().map(|u| (&u.0, &u.1)).collect();
    if named.len() < h.untouched.len() {
        v.wrong.push("an `untouched` line is said twice".into());
    }
    // A contract that names nothing to change (packet GOVERN-2: a slice of
    // whole files before its first change) is answered by any change.
    let nothing = match c.touched.as_slice() {
        [] => seen.also.is_empty(),
        _ => v.untouched.len() == c.touched.len(),
    };
    if nothing && h.bounds.is_empty() {
        v.wrong
            .push("nothing that was to be changed was, and no bound says why".into());
    }
    if h.places.len() != c.places.len() {
        v.wrong.push(format!(
            "{} places were issued and {} answered",
            c.places.len(),
            h.places.len()
        ));
    }
    if h.context.len() != c.context.len() {
        v.wrong.push(format!(
            "{} context nodes were issued and {} answered",
            c.context.len(),
            h.context.len()
        ));
    }
    let (base, sent) = (Held::new(base), Held::new(sent));
    // A file of a place that the base tree does not give, said once.
    let mut absent: BTreeSet<&str> = BTreeSet::new();
    let mut reasons: Vec<(String, usize)> = Vec::new();
    for (n, (p, a)) in c.places.iter().zip(&h.places).enumerate() {
        let at = format!(
            "place {} ({} {} {})",
            n + 1,
            p.side.name(),
            p.path,
            p.within
        );
        let before = base.file(&p.path);
        let after = sent.file(&p.path);
        if before.is_none() && absent.insert(&p.path) {
            v.wrong.push(format!(
                "{}: the base tree does not give it, and a place of the contract is in it; the \
                 contract or that tree is at fault, not the handback",
                path_word(&p.path)
            ));
        }
        // Whether the place itself is another than it was. An innermost symbol
        // is seen by the graphs. Of a symbol that holds others, and outside
        // every symbol, the place is its own lines: a method that changed
        // does not change the header it stands under. Not known without the
        // file as it was.
        let whole = p.sites.is_empty();
        let moved = before.as_deref().map(|before| {
            let own_lines = || lines_went(p, before, after.as_deref());
            if whole {
                after.as_ref().map(|f| &f.bytes) != Some(&before.bytes)
            } else if p.within == "-" {
                own_lines()
            } else {
                has(&seen.moved, &p.path, &p.within)
                    || (among(&seen.moved, &p.path, &p.within) && own_lines())
            }
        });
        match a {
            Answer::Changed => {
                v.changed += 1;
                if moved == Some(false) {
                    v.wrong
                        .push(format!("{at} is said to be changed and it is not"));
                }
            }
            Answer::Unread { because } => {
                v.unread += 1;
                if words(because) < MIN_WORDS {
                    v.wrong.push(format!("{at}: `{because}` is no reason"));
                }
            }
            Answer::Holds { quotes, because } => {
                v.held += 1;
                if moved == Some(true) && !whole {
                    v.wrong
                        .push(format!("{at} is said to hold as it was and it changed"));
                }
                if let Some(before) = &before {
                    if whole {
                        let now = after.as_deref().map_or(&[][..], Source::lines);
                        let now: BTreeSet<String> = now.iter().map(|l| legible(l)).collect();
                        if quotes.iter().any(|q| !now.contains(&legible(q))) {
                            v.wrong
                                .push(format!("{at} is said to hold and its quote is gone"));
                        }
                    }
                    if let Some(why) = quotes_wrong(p, before, quotes) {
                        v.wrong.push(format!("{at}: {why}"));
                    }
                }
                // `as N` says openly that the reason is another place's.
                let as_of = because.strip_prefix("as ").and_then(|s| s.parse().ok());
                match as_of {
                    Some(m) if reasons.iter().any(|r| r.1 == m) => {}
                    Some(m) => v.wrong.push(format!(
                        "{at}: place {m} is not an earlier one with a reason of its own"
                    )),
                    None if words(because) < MIN_WORDS => {
                        v.wrong.push(format!("{at}: `{because}` is no reason"));
                    }
                    None => match reasons.iter().find(|r| r.0 == bare(because)) {
                        Some((_, m)) => v.wrong.push(format!(
                            "{at}: its reason is place {m}'s; say `because as {m}`"
                        )),
                        None => reasons.push((bare(because), n + 1)),
                    },
                }
            }
        }
    }
    v.reasons = reasons.len();
    for (n, (_, because)) in h.context.iter().enumerate() {
        if words(because) < MIN_WORDS {
            v.wrong
                .push(format!("context {}: `{because}` is no reason", n + 1));
        }
    }
    let said: Vec<&str> = h.also.iter().map(|a| a.0.as_str()).collect();
    let reworded = seen.reworded.iter().filter(|r| !in_touched(&r.0, &r.1));
    let also = seen.also.iter().map(String::as_str);
    let need: BTreeSet<&str> = also.chain(reworded.map(|r| r.0.as_str())).collect();
    let need: Vec<&str> = need.into_iter().collect();
    for p in need.iter().filter(|p| !said.contains(p)) {
        v.wrong.push(format!(
            "{} differs in more than the touched symbols; say what and why in an `also` line",
            path_word(p)
        ));
    }
    for p in said.iter().filter(|p| !need.contains(p)) {
        v.wrong.push(format!(
            "also {p}: nothing differs there but touched symbols"
        ));
    }
    if v.wrong.is_empty() && said != need {
        v.wrong
            .push("the `also` lines are not in the order of their paths".into());
    }
    for (p, because) in &h.also {
        if words(because) < MIN_WORDS {
            v.wrong.push(format!("also {p}: `{because}` is no reason"));
        }
    }
    if v.unread > c.may_leave as usize {
        v.wrong.push(format!(
            "{} places were left unread and {} may be",
            v.unread, c.may_leave
        ));
    }
    let evidence = |p: &str| sent.weigh(p);
    for b in &h.bounds {
        v.wrong.extend(judge(b, &evidence));
    }
    v
}
