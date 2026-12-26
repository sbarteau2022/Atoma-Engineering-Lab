//! The contract between an orchestrator and a subagent on a long piece of
//! engineering (packet WHY-1, ONE_MIND.md §3.6.5).
//!
//! Provenance: written in this repository (2026-12-23, packet WHY-1), from the
//! owner's words of that day quoted in §3.6.5. No source file is carried. The
//! module `coord::contract` of `om-harness` until 2026-12-24: when the
//! coordinator left for `om-coord` (§3.3.1, Result 5) nothing of it read these
//! records, and their two users need neither it nor the harness for them.
//!
//! Two records, both canonical text (one field a line, `parse` refuses any
//! text that `render` would not have written, so one record has one text and
//! one digest):
//!
//! - [`Contract`], down: the packet, the base commit, the digest of the code
//!   graph, the symbols to be touched, every **place** the graph ties to them
//!   (callers and dependencies) and every **context** node of the typed record
//!   the work must take account of (results, preregistrations, attempts).
//! - [`Handback`], up: an answer to every place and every context node, and a
//!   [`Bound`] for every limit the work met.
//!
//! [`check_handback`] is the orchestrator's side. It believes nothing the
//! subagent says about the two trees: the places come from the base tree's
//! graph, what moved comes from both ([`Seen`]), and every answer is held
//! against them.
//!
//! # What an answer proves, and what it does not (version 3)
//!
//! - `changed` is taken only where the place did change, and `holds` only
//!   where it did not: by its symbol, and for a symbol that holds others, or a
//!   place outside every symbol, by its own lines. A whole-file place may
//!   hold in a changed file, when every line quoted for it still stands.
//! - `holds` quotes the whole line of *every* site of a caller place, as the
//!   base tree has it (a dependency takes one line); for a place that is a
//!   whole file, a line that writes a name the file was issued for. The
//!   contract gives line numbers and names, never a line. Version 1 took a
//!   name the contract itself listed (review R15, F1), and version 2 took
//!   `#[cfg(test)]` for a whole file (second read, S5). A short line can
//!   still be guessed.
//! - Whatever differs between the trees and is not a touched symbol is named
//!   in an `also` line: a manifest, a script, a `use`, a macro's constants, a
//!   new `impl`. The graph cannot say what those touch, so somebody must.
//! - A symbol that was to be touched and was not has an `untouched` line that
//!   says why, and the check prints it. "It needed no change" is a reason. A
//!   handback in which *nothing* that was to be touched did change needs a
//!   bound besides.
//!
//! - A contract may name nothing to be touched: the work is given whole files,
//!   and is held to the contract issued again over what it changed (packet
//!   GOVERN-2). A handback of it in which nothing changed needs a bound.
//!
//! None of it proves that a reason is right, or that a line was understood. A
//! program that opens the files can still fetch every quote. The reason beside
//! the line is the reviewer's to judge (R15), who is also told how many
//! different reasons there are ([`Verdict::reasons`]).
//!
//! # A bound is a question ([`judge_bound`])
//!
//! A limit is not an end state, and there is no word for "blocked". A report
//! must say what kind of limit it is, why it holds, and what was or will be
//! tried against it:
//!
//! 1. *Measured* (a test read nothing): the instrument is shown on worlds with
//!    a known answer first. `null`: how often it cries where nothing is there;
//!    `power`: how often it sees what was planted. One that was not shown, or
//!    that cries in over [`MAX_FALSE_ALARM_PERCENT`] of them, or that sees
//!    under [`MIN_POWER_PERCENT`], is refused, whatever the report ends in,
//!    unless the instrument is named as a cause and a redesign goes at it.
//! 2. *Derived* (a proof or arithmetic): every assumption is listed and
//!    stands as held, broken or untested. One that is not held is where the
//!    next attempt goes; the limit is not closed over it.
//! 3. *Frozen* (a preregistration does not allow it): a preregistration says
//!    how one test is judged. It never says an idea may not be pursued. The
//!    frozen text is not touched; the redesign gets its own.
//! 4. *Resource* (time, memory, a tool, a grant): the need is named.
//!
//! What is open is listed for the reader whatever the end ([`open_points`]).
//! The judge reads the form. A redesign written to fill it ("some other way")
//! passes, and a reader sees that it does; no program here can.
//!
//! A redesign names what it attacks, what it predicts, what would refute it,
//! the data the idea was **found on** and the data it will be **judged on**.
//! The two differ, as texts: iterating on an idea is engineering, iterating on
//! the data that suggested it until it passes is not. One that failed even on
//! the data that suggested it may say so.
//!
//! A bound ends in one of three ways: `iterate N`; `owner` (a question only
//! the owner can answer, with a redesign ready or working beside it); or
//! `law`, which is allowed only when nothing listed above is open and
//! redesigns against different causes were refuted, each with evidence of its
//! own: [`LAW_REFUTED`] of them, or one where the limit is derived and every
//! premise is held. A law is a finding, and it is kept for its `applies`
//! lines: where else the reason holds, or `none-found` and where that was
//! looked for.

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// An instrument that cries on more than this share of empty worlds is broken.
pub const MAX_FALSE_ALARM_PERCENT: u32 = 10;
/// An instrument that sees less than this share of what was planted cannot
/// close anything.
pub const MIN_POWER_PERCENT: u32 = 50;
/// The least worlds either share may be read from.
pub const MIN_WORLDS: u32 = 20;
/// Redesigns refuted, against different causes, before a limit is a law.
pub const LAW_REFUTED: usize = 2;
/// The least characters, white space not counted, of a line quoted where the
/// contract does not say which line: a definition, or a whole file.
pub const MIN_QUOTE: usize = 8;
/// The least words of a line that has to say something.
pub const MIN_WORDS: usize = 3;
/// The largest evidence file, in bytes.
pub const MAX_EVIDENCE: u64 = 64 << 20;

fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

fn bad(line: usize, what: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.contract: {what} (line={line})"))
}

/// A closed set of words: its variants, their names and the parser.
macro_rules! words {
    ($(#[$m:meta])* $name:ident { $($(#[$v:meta])* $var:ident = $word:literal),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name { $($(#[$v])* $var),+ }
        impl $name {
            pub fn name(self) -> &'static str {
                match self { $($name::$var => $word),+ }
            }
            fn parse(s: &str, line: usize) -> Result<Self, OmError> {
                match s {
                    $($word => Ok($name::$var),)+
                    _ => Err(bad(line, format_args!(
                        "{s:?} is none of {}", [$($word),+].join(", ")
                    ))),
                }
            }
        }
    };
}

words! {
    /// Which way a place is tied to the touched symbols.
    Side {
        /// The place depends on a touched symbol.
        Caller = "caller",
        /// A touched symbol depends on the place.
        Dependency = "dependency",
    }
}

words! {
    /// What kind of limit was met.
    BoundKind {
        Measured = "measured",
        Derived = "derived",
        Frozen = "frozen",
        Resource = "resource",
    }
}

words! {
    /// Why the limit holds. The first six say where to push.
    Cause {
        /// The measuring tool answers wrongly.
        Instrument = "instrument",
        /// The tool answers rightly, to another question than the one meant.
        Question = "question",
        /// A premise of the derivation does not hold here.
        Assumption = "assumption",
        /// What is measured does not carry the thing looked for.
        Representation = "representation",
        /// Something already there says the same.
        Redundant = "redundant",
        /// Time, memory, a tool or a grant is missing.
        Resource = "resource",
        /// Nothing above: it holds as stated.
        Law = "law",
    }
}

words! {
    Standing { Held = "held", Broken = "broken", Untested = "untested" }
}

words! {
    /// How a context node was taken account of.
    Taken {
        Uses = "uses",
        /// It speaks against the work, and the reason says what was done.
        Meets = "meets",
        SetsAside = "sets-aside",
    }
}

/// One spot of a place: a line and the bytes of the site on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Site {
    pub line: u32,
    pub start: u32,
    pub end: u32,
}

/// Everything in one enclosing symbol of one file that is tied to the touched
/// symbols in one direction.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Place {
    pub side: Side,
    /// How the graph is sure of it (`use`, `hard`, `soft`, `abi`, `claimed`,
    /// `file`, or a link kind for a dependency).
    pub class: String,
    pub path: String,
    /// The enclosing symbol; `-` when the graph knows only the file, or when
    /// no symbol encloses the sites.
    pub within: String,
    /// Empty when the graph knows only the file.
    pub sites: Vec<Site>,
    /// For a whole file: which of the names it was issued for it writes.
    pub writes: Vec<String>,
}

/// What the orchestrator hands down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contract {
    pub packet: String,
    pub base: String,
    pub graph: Digest32,
    /// How many places may come back `unread`, each with its reason.
    pub may_leave: u32,
    /// What the graph could not tie, so that both sides see it: claimed links
    /// inside the touched symbols, and files that write a touched name and
    /// that no chain of links ties to it.
    pub unresolved: u32,
    pub untied: u32,
    /// Path and in-file symbol name, ascending.
    pub touched: Vec<(String, String)>,
    pub places: Vec<Place>,
    /// References of the typed record: `R-050`, `PR-MEM-2E`, `attempt:3`.
    pub context: Vec<String>,
}

/// The answer to one place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    /// This change edits it.
    Changed,
    /// It stays true as it is. One quote a site, in their order: the site's
    /// whole line. One quote for a definition or a file: a whole line of it,
    /// and for a definition a line of code that does not write its name.
    Holds {
        quotes: Vec<String>,
        because: String,
    },
    Unread {
        because: String,
    },
}

/// What the subagent hands up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handback {
    /// The digest of the contract it answers.
    pub contract: Digest32,
    /// One per place, in the contract's order.
    pub places: Vec<Answer>,
    /// One per context node, in the contract's order.
    pub context: Vec<(Taken, String)>,
    /// Files that differ in more than the touched symbols, ascending, each
    /// with what changed in it and why.
    pub also: Vec<(String, String)>,
    /// Path and name of every symbol that was to be touched and was not, each
    /// with why.
    pub untouched: Vec<(String, String, String)>,
    pub bounds: Vec<Bound>,
}

/// A share of worlds, and the evidence file it was read from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    pub hits: u32,
    pub worlds: u32,
    pub evidence: String,
}

impl Share {
    fn percent(&self) -> u32 {
        (u64::from(self.hits) * 100)
            .div_ceil(u64::from(self.worlds.max(1)))
            .try_into()
            .unwrap_or(u32::MAX)
    }
}

/// Where a redesign stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    Proposed,
    /// Tried, and it moved the goal. The evidence file.
    Kept(String),
    /// Tried, and it did not. The evidence file.
    Refuted(String),
}

/// One push against a limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Redesign {
    pub attacks: Cause,
    pub approach: String,
    pub predicts: String,
    pub fails_if: String,
    pub found_on: String,
    pub judged_on: String,
    pub state: State,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ends {
    /// Go on with this redesign (from 1).
    Iterate(u32),
    Law,
    Owner(String),
}

/// A limit the work met.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bound {
    pub name: String,
    pub kind: BoundKind,
    /// What was wanted.
    pub goal: String,
    /// What the limit says cannot be had.
    pub claim: String,
    pub null: Option<Share>,
    pub power: Option<Share>,
    pub assumptions: Vec<(Standing, String)>,
    /// One or more: an instrument can be broken and the question wrong too.
    pub causes: Vec<Cause>,
    pub why: String,
    /// Files and their SHA-256.
    pub evidence: Vec<(String, Digest32)>,
    /// Where else the reason holds, and what it says there.
    pub applies: Vec<(String, String)>,
    pub redesigns: Vec<Redesign>,
    pub ends: Ends,
}

// ------------------------------------------------------------------- text

/// The lines of a record, read in order.
struct Lines<'a> {
    lines: Vec<&'a str>,
    at: usize,
}

impl<'a> Lines<'a> {
    fn new(text: &'a str) -> Result<Lines<'a>, OmError> {
        let body = text
            .strip_suffix('\n')
            .ok_or_else(|| bad(0, "the text does not end in a line feed"))?;
        Ok(Lines {
            lines: body.split('\n').collect(),
            at: 0,
        })
    }

    fn key(&self) -> &'a str {
        let line = self.lines.get(self.at).copied().unwrap_or("");
        line.split_once(' ').map_or(line, |(k, _)| k)
    }

    /// The value of the next line, which must have this key.
    fn take(&mut self, key: &str) -> Result<&'a str, OmError> {
        let n = self.at + 1;
        let line = self
            .lines
            .get(self.at)
            .copied()
            .ok_or_else(|| bad(n, format_args!("the text ends where `{key}` is needed")))?;
        let value = line
            .strip_prefix(key)
            .and_then(|r| r.strip_prefix(' '))
            .ok_or_else(|| bad(n, format_args!("need `{key} ...`, found {line:?}")))?;
        // A quote is a line of the source, which may hold a tab.
        let odd = |c: char| unseen(c) && !(key == "quote" && c == '\t');
        if value.trim() != value || value.is_empty() || value.chars().any(odd) {
            return Err(bad(n, format_args!("`{key}` needs plain text on its line")));
        }
        self.at += 1;
        Ok(value)
    }

    fn maybe(&mut self, key: &str) -> Result<Option<&'a str>, OmError> {
        if self.key() == key {
            self.take(key).map(Some)
        } else {
            Ok(None)
        }
    }

    fn end(&mut self) -> Result<(), OmError> {
        if self.lines.get(self.at) != Some(&"end") || self.at + 1 != self.lines.len() {
            return Err(bad(self.at + 1, "need a last line `end`"));
        }
        self.at += 1;
        Ok(())
    }
}

/// A character that prints nothing or turns the line around: with one, two
/// texts that read alike differ.
fn unseen(c: char) -> bool {
    c.is_control()
        || matches!(c, '\u{ad}' | '\u{115f}' | '\u{1160}' | '\u{3164}' | '\u{ffa0}' | '\u{180e}' | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}' | '\u{feff}')
}

/// A source line as a quote is held against it: a tab is a space, and a
/// character nobody sees is not there.
fn legible(line: &str) -> String {
    let tab = |c| if c == '\t' { ' ' } else { c };
    let kept: String = line.chars().map(tab).filter(|c| !unseen(*c)).collect();
    kept.trim().to_string()
}

/// A path as the records and the findings write it: one word. A space, a `%`
/// and what cannot be seen stand as `%` and two hex digits a byte.
pub fn path_word(path: &str) -> String {
    let mut o = String::new();
    for c in path.chars() {
        if c == '%' || c.is_whitespace() || unseen(c) {
            for b in c.encode_utf8(&mut [0; 4]).bytes() {
                let _ = write!(o, "%{b:02X}");
            }
        } else {
            o.push(c);
        }
    }
    o
}

fn path_at(word: &str, line: usize) -> Result<String, OmError> {
    let wrong = || bad(line, format_args!("{word:?} holds a `%` that is no byte"));
    let mut parts = word.split('%');
    let mut out = parts.next().unwrap_or("").as_bytes().to_vec();
    for p in parts {
        let hex = p.get(..2).filter(|h| !h.starts_with('+'));
        let hex = hex.ok_or_else(wrong)?;
        out.push(u8::from_str_radix(hex, 16).map_err(|_| wrong())?);
        out.extend_from_slice(&p.as_bytes()[2..]);
    }
    String::from_utf8(out).map_err(|_| wrong())
}

fn number(s: &str, line: usize) -> Result<u32, OmError> {
    s.parse::<u32>()
        .ok()
        .filter(|n| n.to_string() == s)
        .ok_or_else(|| bad(line, format_args!("{s:?} is not a plain number")))
}

/// 64 lowercase hex characters.
pub fn digest_of(s: &str) -> Option<Digest32> {
    let hex = |b: u8| {
        char::from(b)
            .to_digit(16)
            .filter(|_| !b.is_ascii_uppercase())
    };
    let mut out = [0u8; 32];
    if s.len() != 64 {
        return None;
    }
    for (o, pair) in out.iter_mut().zip(s.as_bytes().chunks(2)) {
        *o = u8::try_from(hex(pair[0])? * 16 + hex(pair[1])?).ok()?;
    }
    Some(Digest32(out))
}

fn digest_at(s: &str, line: usize) -> Result<Digest32, OmError> {
    digest_of(s).ok_or_else(|| bad(line, "need 64 lowercase hex characters"))
}

fn split<'a>(v: &'a str, line: usize, what: &str) -> Result<(&'a str, &'a str), OmError> {
    v.split_once(' ')
        .ok_or_else(|| bad(line, format_args!("need `{what}`")))
}

/// Refuses a text its own record would not have written.
fn canonical(text: &str, again: &str) -> Result<(), OmError> {
    let differs = text
        .split('\n')
        .zip(again.split('\n'))
        .position(|(a, b)| a != b);
    match differs {
        None if text == again => Ok(()),
        n => Err(bad(
            n.map_or(0, |n| n + 1),
            "the text is not the canonical form of its record",
        )),
    }
}

fn named(domain: &str, text: &str) -> Digest32 {
    sha256(&[domain.as_bytes(), b"\0", text.as_bytes()].concat())
}

impl Contract {
    pub fn render(&self) -> String {
        let mut o = format!(
            "om-contract v3\npacket {}\nbase {}\ngraph {}\nmay-leave {}\nunresolved {}\nuntied {}\n",
            self.packet, self.base, self.graph, self.may_leave, self.unresolved, self.untied
        );
        for (path, name) in &self.touched {
            let _ = writeln!(o, "touch {} {name}", path_word(path));
        }
        for p in &self.places {
            let sites: Vec<String> = p
                .sites
                .iter()
                .map(|s| format!("{}:{}-{}", s.line, s.start, s.end))
                .collect();
            let sites = match (sites.as_slice(), p.writes.as_slice()) {
                ([], []) => "-".to_string(),
                ([], names) => format!("writes:{}", names.join(",")),
                _ => sites.join(","),
            };
            let _ = writeln!(
                o,
                "place {} {} {} {sites} {}",
                p.side.name(),
                p.class,
                path_word(&p.path),
                p.within
            );
        }
        for c in &self.context {
            let _ = writeln!(o, "context {c}");
        }
        o.push_str("end\n");
        o
    }

    pub fn parse(text: &str) -> Result<Contract, OmError> {
        let mut l = Lines::new(text)?;
        if l.take("om-contract")? != "v3" {
            return Err(bad(1, "unknown contract version"));
        }
        let packet = l.take("packet")?.to_string();
        let base = l.take("base")?.to_string();
        let graph = digest_at(l.take("graph")?, 4)?;
        let may_leave = number(l.take("may-leave")?, 5)?;
        let unresolved = number(l.take("unresolved")?, 6)?;
        let untied = number(l.take("untied")?, 7)?;
        let mut c = Contract {
            packet,
            base,
            graph,
            may_leave,
            unresolved,
            untied,
            touched: Vec::new(),
            places: Vec::new(),
            context: Vec::new(),
        };
        while let Some(v) = l.maybe("touch")? {
            let (path, name) = split(v, l.at, "touch PATH SYMBOL")?;
            c.touched.push((path_at(path, l.at)?, name.to_string()));
        }
        while let Some(v) = l.maybe("place")? {
            let form = "place SIDE CLASS PATH SITES WITHIN";
            let (side, v) = split(v, l.at, form)?;
            let (class, v) = split(v, l.at, form)?;
            let (path, v) = split(v, l.at, form)?;
            let (at, within) = split(v, l.at, form)?;
            let mut sites = Vec::new();
            let names = at.strip_prefix("writes:");
            let writes = names.map_or(Vec::new(), |n| n.split(',').map(str::to_string).collect());
            for s in at.split(',').filter(|_| at != "-" && names.is_none()) {
                let part = s
                    .split_once(':')
                    .and_then(|(line, r)| r.split_once('-').map(|(a, b)| (line, a, b)))
                    .ok_or_else(|| bad(l.at, "a site is LINE:START-END"))?;
                sites.push(Site {
                    line: number(part.0, l.at)?,
                    start: number(part.1, l.at)?,
                    end: number(part.2, l.at)?,
                });
            }
            c.places.push(Place {
                side: Side::parse(side, l.at)?,
                class: class.to_string(),
                path: path_at(path, l.at)?,
                within: within.to_string(),
                sites,
                writes,
            });
        }
        while let Some(v) = l.maybe("context")? {
            c.context.push(v.to_string());
        }
        l.end()?;
        canonical(text, &c.render())?;
        Ok(c)
    }

    /// The text the other side is given, once it was read back as this
    /// record: an issuer that writes what nobody can read stops there.
    pub fn issued_text(&self) -> Result<String, OmError> {
        let text = self.render();
        match Contract::parse(&text)? == *self {
            true => Ok(text),
            false => Err(bad(0, "the contract is another one when it is read back")),
        }
    }

    /// The domain label stayed `om-contract-v2` when the text became v3.
    /// The rendered text starts with `om-contract v3`, so v2 and v3 digests
    /// cannot collide; the label is kept so recorded v3 digests verify.
    pub fn digest(&self) -> Digest32 {
        named("om-contract-v2", &self.render())
    }
}

impl Bound {
    pub fn render(&self) -> String {
        let mut o = format!(
            "bound {}\nkind {}\ngoal {}\nclaim {}\n",
            self.name,
            self.kind.name(),
            self.goal,
            self.claim
        );
        for (key, share) in [("null", &self.null), ("power", &self.power)] {
            if let Some(s) = share {
                let _ = writeln!(o, "{key} {}/{} {}", s.hits, s.worlds, s.evidence);
            }
        }
        for (standing, text) in &self.assumptions {
            let _ = writeln!(o, "assume {} {text}", standing.name());
        }
        for c in &self.causes {
            let _ = writeln!(o, "cause {}", c.name());
        }
        let _ = writeln!(o, "why {}", self.why);
        for (path, digest) in &self.evidence {
            let _ = writeln!(o, "evidence {digest} {path}");
        }
        for (place, says) in &self.applies {
            let _ = writeln!(o, "applies {place}\nthere {says}");
        }
        for r in &self.redesigns {
            let state = match &r.state {
                State::Proposed => "proposed".to_string(),
                State::Kept(e) => format!("kept {e}"),
                State::Refuted(e) => format!("refuted {e}"),
            };
            let _ = writeln!(
                o,
                "redesign {}\napproach {}\npredicts {}\nfails-if {}\nfound-on {}\njudged-on {}\nstate {state}",
                r.attacks.name(),
                r.approach,
                r.predicts,
                r.fails_if,
                r.found_on,
                r.judged_on
            );
        }
        let _ = match &self.ends {
            Ends::Iterate(n) => writeln!(o, "ends iterate {n}"),
            Ends::Law => writeln!(o, "ends law"),
            Ends::Owner(q) => writeln!(o, "ends owner {q}"),
        };
        o
    }

    /// A bound report on its own: the text of [`Bound::render`] and `end`.
    pub fn parse(text: &str) -> Result<Bound, OmError> {
        let mut l = Lines::new(text)?;
        let b = Bound::read(&mut l)?;
        l.end()?;
        canonical(text, &format!("{}end\n", b.render()))?;
        Ok(b)
    }

    /// The name of the record. Its text is what a class X atom carries.
    pub fn digest(&self) -> Digest32 {
        named("om-bound-v2", &self.render())
    }

    fn read(l: &mut Lines<'_>) -> Result<Bound, OmError> {
        let name = l.take("bound")?.to_string();
        let kind = BoundKind::parse(l.take("kind")?, l.at)?;
        let goal = l.take("goal")?.to_string();
        let claim = l.take("claim")?.to_string();
        let share = |l: &mut Lines<'_>, key: &str| -> Result<Option<Share>, OmError> {
            let Some(v) = l.maybe(key)? else {
                return Ok(None);
            };
            let (counts, evidence) = split(v, l.at, "HITS/WORLDS EVIDENCE")?;
            let (hits, worlds) = counts
                .split_once('/')
                .ok_or_else(|| bad(l.at, "need HITS/WORLDS"))?;
            let (hits, worlds) = (number(hits, l.at)?, number(worlds, l.at)?);
            if worlds == 0 || hits > worlds {
                return Err(bad(l.at, "need 0 <= HITS <= WORLDS, WORLDS >= 1"));
            }
            Ok(Some(Share {
                hits,
                worlds,
                evidence: evidence.to_string(),
            }))
        };
        let null = share(l, "null")?;
        let power = share(l, "power")?;
        let mut assumptions = Vec::new();
        while let Some(v) = l.maybe("assume")? {
            let (s, text) = split(v, l.at, "assume STANDING TEXT")?;
            assumptions.push((Standing::parse(s, l.at)?, text.to_string()));
        }
        let mut causes = vec![Cause::parse(l.take("cause")?, l.at)?];
        while let Some(v) = l.maybe("cause")? {
            causes.push(Cause::parse(v, l.at)?);
        }
        let why = l.take("why")?.to_string();
        let mut evidence = Vec::new();
        while let Some(v) = l.maybe("evidence")? {
            let (d, path) = split(v, l.at, "evidence SHA256 PATH")?;
            evidence.push((path.to_string(), digest_at(d, l.at)?));
        }
        let mut applies = Vec::new();
        while let Some(v) = l.maybe("applies")? {
            applies.push((v.to_string(), l.take("there")?.to_string()));
        }
        let mut redesigns = Vec::new();
        while let Some(v) = l.maybe("redesign")? {
            let attacks = Cause::parse(v, l.at)?;
            let mut field = |key: &str| l.take(key).map(str::to_string);
            let (approach, predicts) = (field("approach")?, field("predicts")?);
            let (fails_if, found_on) = (field("fails-if")?, field("found-on")?);
            let judged_on = field("judged-on")?;
            let state = l.take("state")?;
            let state = match state.split_once(' ') {
                None if state == "proposed" => State::Proposed,
                Some(("kept", e)) => State::Kept(e.to_string()),
                Some(("refuted", e)) => State::Refuted(e.to_string()),
                _ => {
                    return Err(bad(
                        l.at,
                        "state is proposed, kept EVIDENCE or refuted EVIDENCE",
                    ))
                }
            };
            redesigns.push(Redesign {
                attacks,
                approach,
                predicts,
                fails_if,
                found_on,
                judged_on,
                state,
            });
        }
        let v = l.take("ends")?;
        let ends = match v.split_once(' ') {
            None if v == "law" => Ends::Law,
            Some(("iterate", n)) => Ends::Iterate(number(n, l.at)?),
            Some(("owner", q)) => Ends::Owner(q.to_string()),
            _ => {
                return Err(bad(
                    l.at,
                    "a bound ends `iterate N`, `law` or `owner QUESTION`; \
                     being blocked is not an end",
                ))
            }
        };
        Ok(Bound {
            name,
            kind,
            goal,
            claim,
            null,
            power,
            assumptions,
            causes,
            why,
            evidence,
            applies,
            redesigns,
            ends,
        })
    }
}

impl Handback {
    pub fn render(&self) -> String {
        let mut o = format!("om-handback v3\ncontract {}\n", self.contract);
        for (n, a) in self.places.iter().enumerate() {
            let n = n + 1;
            let _ = match a {
                Answer::Changed => writeln!(o, "place {n} changed"),
                Answer::Holds { quotes, because } => {
                    let _ = writeln!(o, "place {n} holds");
                    for q in quotes {
                        let _ = writeln!(o, "quote {q}");
                    }
                    writeln!(o, "because {because}")
                }
                Answer::Unread { because } => {
                    writeln!(o, "place {n} unread\nbecause {because}")
                }
            };
        }
        for (n, (taken, because)) in self.context.iter().enumerate() {
            let _ = writeln!(o, "context {} {}\nbecause {because}", n + 1, taken.name());
        }
        for (path, because) in &self.also {
            let _ = writeln!(o, "also {}\nbecause {because}", path_word(path));
        }
        for (path, name, because) in &self.untouched {
            let _ = writeln!(o, "untouched {} {name}\nbecause {because}", path_word(path));
        }
        for b in &self.bounds {
            o.push_str(&b.render());
        }
        o.push_str("end\n");
        o
    }

    pub fn parse(text: &str) -> Result<Handback, OmError> {
        let mut l = Lines::new(text)?;
        if l.take("om-handback")? != "v3" {
            return Err(bad(1, "unknown handback version"));
        }
        let mut h = Handback {
            contract: digest_at(l.take("contract")?, 2)?,
            places: Vec::new(),
            context: Vec::new(),
            also: Vec::new(),
            untouched: Vec::new(),
            bounds: Vec::new(),
        };
        while let Some(v) = l.maybe("place")? {
            let (_, word) = split(v, l.at, "place N ANSWER")?;
            h.places.push(match word {
                "changed" => Answer::Changed,
                "holds" => {
                    let mut quotes = vec![l.take("quote")?.to_string()];
                    while let Some(q) = l.maybe("quote")? {
                        quotes.push(q.to_string());
                    }
                    Answer::Holds {
                        quotes,
                        because: l.take("because")?.to_string(),
                    }
                }
                "unread" => Answer::Unread {
                    because: l.take("because")?.to_string(),
                },
                _ => return Err(bad(l.at, "an answer is changed, holds or unread")),
            });
        }
        while let Some(v) = l.maybe("context")? {
            let (_, word) = split(v, l.at, "context N TAKEN")?;
            let taken = Taken::parse(word, l.at)?;
            h.context.push((taken, l.take("because")?.to_string()));
        }
        while let Some(v) = l.maybe("also")? {
            let path = path_at(v, l.at)?;
            h.also.push((path, l.take("because")?.to_string()));
        }
        while let Some(v) = l.maybe("untouched")? {
            let (path, name) = split(v, l.at, "untouched PATH SYMBOL")?;
            let (path, name) = (path_at(path, l.at)?, name.to_string());
            h.untouched
                .push((path, name, l.take("because")?.to_string()));
        }
        while l.key() == "bound" {
            h.bounds.push(Bound::read(&mut l)?);
        }
        l.end()?;
        // Also refuses numbers out of order: `render` writes 1, 2, 3.
        canonical(text, &h.render())?;
        Ok(h)
    }
}

// ---------------------------------------------------------------- judging

/// Reads a file's bytes by its repository path; `None` when there is none.
pub type ReadFile<'a> = &'a dyn Fn(&str) -> Option<Vec<u8>>;

/// The words of a text that have a letter in them.
fn words(s: &str) -> usize {
    s.split_whitespace()
        .filter(|w| w.chars().any(char::is_alphabetic))
        .count()
}

/// Letters alone, so that neither a full stop nor a count makes another text.
fn bare(s: &str) -> String {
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
            if s.percent() > MAX_FALSE_ALARM_PERCENT {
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
type Weighed = (u64, Option<Digest32>);

fn size_and_digest(bytes: &[u8]) -> Weighed {
    let size = bytes.len() as u64;
    (size, (size <= MAX_EVIDENCE).then(|| sha256(bytes)))
}

fn judge(b: &Bound, evidence: &dyn Fn(&str) -> Option<Weighed>) -> Vec<String> {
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
            let had =
                refuted(&|r, _| r.attacks.name().to_string()).min(refuted(&|_, e| e.to_string()));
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

/// The whole lines, without the white space around them, that hold the bytes
/// `start..end`.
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

fn lines_of(bytes: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(bytes);
    text.lines().map(|l| l.trim().to_string()).collect()
}

/// Whether a line writes `name` as a word of its own.
pub fn writes(line: &str, name: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    line.match_indices(name)
        .any(|(at, n)| !line[..at].ends_with(word) && !line[at + n.len()..].starts_with(word))
}

/// Whether a line of one of the place's sites stands fewer times in the file
/// than it did: `use a::X;` in a test module does not stand for the one that
/// went from the top.
fn lines_went(p: &Place, before: &[u8], after: &[u8]) -> bool {
    let (was, now) = (lines_of(before), lines_of(after));
    let count = |of: &[String], l: &String| of.iter().filter(|x| *x == l).count();
    let sites = p.sites.iter();
    sites
        .flat_map(|s| lines_at(before, s.start as usize, s.end as usize))
        .any(|l| count(&now, &l) < count(&was, &l))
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
fn quotes_wrong(p: &Place, base: &[u8], quotes: &[String]) -> Option<String> {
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
            let is = lines_at(base, s.start as usize, s.end as usize);
            if is.first().map(|l| legible(l)) != Some(legible(q)) {
                return Some(format!("{q:?} is not the whole of line {}", s.line));
            }
        }
        return None;
    }
    let mut lines = match p.sites.first() {
        Some(s) => lines_at(base, s.start as usize, s.end as usize),
        None => lines_of(base),
    };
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
    if h.untouched.len() > v.untouched.len() {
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
    let mut reasons: Vec<(String, usize)> = Vec::new();
    for (n, (p, a)) in c.places.iter().zip(&h.places).enumerate() {
        let at = format!(
            "place {} ({} {} {})",
            n + 1,
            p.side.name(),
            p.path,
            p.within
        );
        let before = base(&p.path).unwrap_or_default();
        let after = sent(&p.path);
        // Whether the place itself is another than it was. An innermost symbol
        // is seen by the graphs. Of a symbol that holds others, and outside
        // every symbol, the place is its own lines: a method that changed
        // does not change the header it stands under.
        let own_lines = || lines_went(p, &before, after.as_deref().unwrap_or_default());
        let whole = p.sites.is_empty();
        let moved = if whole {
            after.as_deref() != Some(&before[..])
        } else if p.within == "-" {
            own_lines()
        } else {
            has(&seen.moved, &p.path, &p.within)
                || (among(&seen.moved, &p.path, &p.within) && own_lines())
        };
        match a {
            Answer::Changed => {
                v.changed += 1;
                if !moved {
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
                if moved && !whole {
                    v.wrong
                        .push(format!("{at} is said to hold as it was and it changed"));
                }
                if whole {
                    let now = lines_of(after.as_deref().unwrap_or_default());
                    let now: BTreeSet<String> = now.iter().map(|l| legible(l)).collect();
                    if quotes.iter().any(|q| !now.contains(&legible(q))) {
                        v.wrong
                            .push(format!("{at} is said to hold and its quote is gone"));
                    }
                }
                if let Some(why) = quotes_wrong(p, &before, quotes) {
                    v.wrong.push(format!("{at}: {why}"));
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
    let need: BTreeSet<&str> = seen.also.iter().map(String::as_str).collect();
    let need: Vec<&str> = need
        .into_iter()
        .chain(reworded.map(|r| r.0.as_str()))
        .collect::<BTreeSet<&str>>()
        .into_iter()
        .collect();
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
    // Each file once, however many bounds rest on it.
    let known: RefCell<BTreeMap<String, Option<Weighed>>> = RefCell::default();
    let evidence = |p: &str| {
        let mut known = known.borrow_mut();
        let read = || sent(p).map(|bytes| size_and_digest(&bytes));
        *known.entry(p.to_string()).or_insert_with(read)
    };
    for b in &h.bounds {
        v.wrong.extend(judge(b, &evidence));
    }
    v
}
