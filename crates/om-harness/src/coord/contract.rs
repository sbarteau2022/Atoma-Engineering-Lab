//! The contract between an orchestrator and a subagent on a long piece of
//! engineering (packet WHY-1, ONE_MIND.md §3.6.5).
//!
//! Provenance: written in this repository (2026-12-23, packet WHY-1), from the
//! owner's words of that day quoted in §3.6.5. No source file is carried.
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
//! subagent says about what it read: the places come from the graph, and an
//! answer must quote the line of the site, which no list handed down contains.
//!
//! # What a quote proves, and what it does not
//!
//! It proves the text of that line passed through whoever wrote the answer.
//! It does not prove the reason beside it is right: that is the reviewer's
//! (R15), who now has every reason beside its line.
//!
//! # A bound is a question ([`judge_bound`])
//!
//! A limit is not an end state. A report that says only "it cannot be done"
//! has no form here. It must say what kind of limit it is, why it holds, what
//! follows elsewhere, and what was or will be tried against it:
//!
//! 1. *Measured* (a test read nothing): the instrument is shown on worlds with
//!    a known answer first. `null`: how often it cries where nothing is there;
//!    `power`: how often it sees what was planted. An instrument over
//!    [`MAX_FALSE_ALARM_PERCENT`] is the cause, whatever else is.
//! 2. *Derived* (a proof or arithmetic): every assumption is listed and
//!    stands as held, broken or untested. One that is not held is where the
//!    next attempt goes; the limit is not closed over it.
//! 3. *Frozen* (a preregistration does not allow it): a preregistration says
//!    how one test is judged. It never says an idea may not be pursued. The
//!    frozen text is not touched; the redesign gets its own.
//! 4. *Resource* (time, memory, a tool, a grant): the need is named.
//!
//! A redesign names what it attacks, what it predicts, what would refute it,
//! the data the idea was **found on** and the data it will be **judged on**.
//! The two differ, always: iterating on an idea is engineering, iterating on
//! the data that suggested it until it passes is not.
//!
//! A bound ends in one of three ways: `iterate N`; `owner` (a decision only
//! the owner can take, with a redesign ready beside it); or `law`, which is
//! allowed only when nothing listed above is open and at least
//! [`LAW_REFUTED`] redesigns against different causes were refuted with
//! evidence. A law is a finding, and it is kept for its `applies` lines: where
//! else the reason holds.

use crate::digest::sha256;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;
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
/// The least characters of a quote, white space not counted.
pub const MIN_QUOTE: usize = 8;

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
    /// How the graph is sure of it (`use`, `hard`, `soft`, `abi`, `file`, or a
    /// link kind for a dependency).
    pub class: String,
    pub path: String,
    /// The enclosing symbol; `-` when the graph knows only the file.
    pub within: String,
    /// Empty when the graph knows only the file.
    pub sites: Vec<Site>,
}

/// What the orchestrator hands down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contract {
    pub packet: String,
    pub base: String,
    pub graph: Digest32,
    /// How many places may come back `unread`, each with its reason.
    pub may_leave: u32,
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
    /// It stays true as it is. The quote is of the site's own line.
    Holds {
        quote: String,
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
    pub cause: Cause,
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
        if value.trim() != value || value.is_empty() || value.chars().any(char::is_control) {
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
            "om-contract v1\npacket {}\nbase {}\ngraph {}\nmay-leave {}\n",
            self.packet, self.base, self.graph, self.may_leave
        );
        for (path, name) in &self.touched {
            let _ = writeln!(o, "touch {path} {name}");
        }
        for p in &self.places {
            let sites: Vec<String> = p
                .sites
                .iter()
                .map(|s| format!("{}:{}-{}", s.line, s.start, s.end))
                .collect();
            let sites = if sites.is_empty() {
                "-".to_string()
            } else {
                sites.join(",")
            };
            let _ = writeln!(
                o,
                "place {} {} {} {sites} {}",
                p.side.name(),
                p.class,
                p.path,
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
        if l.take("om-contract")? != "v1" {
            return Err(bad(1, "unknown contract version"));
        }
        let packet = l.take("packet")?.to_string();
        let base = l.take("base")?.to_string();
        let graph = digest_at(l.take("graph")?, 4)?;
        let may_leave = number(l.take("may-leave")?, 5)?;
        let mut c = Contract {
            packet,
            base,
            graph,
            may_leave,
            touched: Vec::new(),
            places: Vec::new(),
            context: Vec::new(),
        };
        while let Some(v) = l.maybe("touch")? {
            let (path, name) = split(v, l.at, "touch PATH SYMBOL")?;
            c.touched.push((path.to_string(), name.to_string()));
        }
        while let Some(v) = l.maybe("place")? {
            let form = "place SIDE CLASS PATH SITES WITHIN";
            let (side, v) = split(v, l.at, form)?;
            let (class, v) = split(v, l.at, form)?;
            let (path, v) = split(v, l.at, form)?;
            let (at, within) = split(v, l.at, form)?;
            let mut sites = Vec::new();
            for s in at.split(',').filter(|_| at != "-") {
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
                path: path.to_string(),
                within: within.to_string(),
                sites,
            });
        }
        while let Some(v) = l.maybe("context")? {
            c.context.push(v.to_string());
        }
        l.end()?;
        canonical(text, &c.render())?;
        Ok(c)
    }

    pub fn digest(&self) -> Digest32 {
        named("om-contract-v1", &self.render())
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
        let _ = writeln!(o, "cause {}\nwhy {}", self.cause.name(), self.why);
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
        named("om-bound-v1", &self.render())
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
        let cause = Cause::parse(l.take("cause")?, l.at)?;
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
            cause,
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
        let mut o = format!("om-handback v1\ncontract {}\n", self.contract);
        for (n, a) in self.places.iter().enumerate() {
            let n = n + 1;
            let _ = match a {
                Answer::Changed => writeln!(o, "place {n} changed"),
                Answer::Holds { quote, because } => {
                    writeln!(o, "place {n} holds\nquote {quote}\nbecause {because}")
                }
                Answer::Unread { because } => {
                    writeln!(o, "place {n} unread\nbecause {because}")
                }
            };
        }
        for (n, (taken, because)) in self.context.iter().enumerate() {
            let _ = writeln!(o, "context {} {}\nbecause {because}", n + 1, taken.name());
        }
        for b in &self.bounds {
            o.push_str(&b.render());
        }
        o.push_str("end\n");
        o
    }

    pub fn parse(text: &str) -> Result<Handback, OmError> {
        let mut l = Lines::new(text)?;
        if l.take("om-handback")? != "v1" {
            return Err(bad(1, "unknown handback version"));
        }
        let mut h = Handback {
            contract: digest_at(l.take("contract")?, 2)?,
            places: Vec::new(),
            context: Vec::new(),
            bounds: Vec::new(),
        };
        while let Some(v) = l.maybe("place")? {
            let (_, word) = split(v, l.at, "place N ANSWER")?;
            h.places.push(match word {
                "changed" => Answer::Changed,
                "holds" => Answer::Holds {
                    quote: l.take("quote")?.to_string(),
                    because: l.take("because")?.to_string(),
                },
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

/// What is wrong with a bound report, every point of it, so that one round
/// answers them all. Empty: it stands. `read` gives the evidence files.
pub fn judge_bound(b: &Bound, read: ReadFile<'_>) -> Vec<String> {
    let mut wrong: Vec<String> = Vec::new();
    let mut say = |s: String| wrong.push(format!("bound {}: {s}", b.name));
    if b.evidence.is_empty() {
        say("it names no evidence".into());
    }
    for (path, digest) in &b.evidence {
        match read(path) {
            None => say(format!("evidence {path} is not there")),
            Some(bytes) if sha256(&bytes) != *digest => {
                say(format!("evidence {path} is not the file it names"));
            }
            Some(_) => {}
        }
    }
    let listed: BTreeSet<&str> = b.evidence.iter().map(|e| e.0.as_str()).collect();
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
    if b.why == b.claim {
        say("the why repeats the claim".into());
    }
    if b.applies.is_empty() {
        say("it says nowhere else the reason applies; that relation is what is kept".into());
    }

    // What is still open, by the kind of limit.
    let mut open: Vec<String> = Vec::new();
    match b.kind {
        BoundKind::Measured => {
            let short = |s: &Share| s.worlds < MIN_WORLDS;
            match &b.null {
                None => open.push("the instrument was not tried where nothing is there".into()),
                Some(s) if short(s) => open.push(format!("null has under {MIN_WORLDS} worlds")),
                Some(s) if s.percent() > MAX_FALSE_ALARM_PERCENT => {
                    if b.cause != Cause::Instrument {
                        say(format!(
                            "its instrument cries in {} of {} empty worlds, so the cause is \
                             instrument, not {}",
                            s.hits,
                            s.worlds,
                            b.cause.name()
                        ));
                    }
                    open.push("the instrument cries where nothing is there".into());
                }
                Some(_) => {}
            }
            match &b.power {
                None => open.push("the instrument was not tried on a planted effect".into()),
                Some(s) if short(s) => open.push(format!("power has under {MIN_WORLDS} worlds")),
                Some(s) if s.hits * 100 < s.worlds * MIN_POWER_PERCENT => {
                    open.push(format!(
                        "it sees the planted effect in {} of {} worlds only",
                        s.hits, s.worlds
                    ));
                }
                Some(_) => {}
            }
        }
        BoundKind::Derived => {
            if b.assumptions.is_empty() {
                say("a derived bound lists what it assumes".into());
            }
        }
        BoundKind::Frozen => {
            open.push("a preregistration judges one test; it never closes an idea".into())
        }
        BoundKind::Resource => open.push("a missing resource is a need, not a law".into()),
    }
    for (standing, text) in &b.assumptions {
        if *standing != Standing::Held {
            open.push(format!("it assumes, {}: {text}", standing.name()));
        }
    }

    if b.redesigns.is_empty() {
        say("nothing was tried or proposed against it".into());
    }
    for (n, r) in b.redesigns.iter().enumerate() {
        if r.found_on == r.judged_on {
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
    match &b.ends {
        Ends::Iterate(n) => {
            let next = (*n as usize)
                .checked_sub(1)
                .and_then(|n| b.redesigns.get(n));
            match next {
                None => say(format!(
                    "it goes on with redesign {n}, which it does not have"
                )),
                Some(r) if matches!(r.state, State::Refuted(_)) => {
                    say(format!("it goes on with redesign {n}, which was refuted"));
                }
                Some(_) => {}
            }
        }
        Ends::Owner(_) => {
            let ready = b.redesigns.iter().any(|r| r.state == State::Proposed);
            if !ready {
                say("it asks the owner and has no redesign ready beside the question".into());
            }
        }
        Ends::Law => {
            if b.cause != Cause::Law {
                say(format!(
                    "it ends as a law and its cause is {}",
                    b.cause.name()
                ));
            }
            for o in &open {
                say(format!("it is not a law while this is open: {o}"));
            }
            let refuted: BTreeSet<Cause> = b
                .redesigns
                .iter()
                .filter(|r| matches!(r.state, State::Refuted(_)))
                .map(|r| r.attacks)
                .collect();
            if refuted.len() < LAW_REFUTED {
                say(format!(
                    "a law needs {LAW_REFUTED} redesigns against different causes refuted; it has {}",
                    refuted.len()
                ));
            }
        }
    }
    if b.cause == Cause::Law && b.ends != Ends::Law {
        say("its cause is law and it does not end as one".into());
    }
    wrong
}

/// What the check of a handback found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Verdict {
    /// Every point that is wrong. Empty: the handback is taken.
    pub wrong: Vec<String>,
    pub changed: usize,
    pub held: usize,
    pub unread: usize,
}

/// Whether `quote` stands on a line of one of the place's sites, or, for a
/// place the graph knows only as a file, anywhere in the file.
fn quoted(place: &Place, bytes: &[u8], quote: &str) -> bool {
    let holds = |hay: &[u8]| String::from_utf8_lossy(hay).contains(quote);
    if place.sites.is_empty() {
        return holds(bytes);
    }
    place.sites.iter().any(|s| {
        let (start, end) = (s.start as usize, s.end as usize);
        let from = bytes
            .get(..start)
            .and_then(|b| b.iter().rposition(|c| *c == b'\n'))
            .map_or(0, |n| n + 1);
        let to = bytes
            .get(end..)
            .and_then(|b| b.iter().position(|c| *c == b'\n'))
            .map_or(bytes.len(), |n| end + n);
        bytes.get(from..to).is_some_and(holds)
    })
}

/// The orchestrator's check of a handback against the contract it issued.
/// `base` and `sent` read a file of the base tree and of the submitted one;
/// `moved` is every symbol whose bytes differ between the two trees, as the
/// orchestrator's own graphs have it.
pub fn check_handback(
    c: &Contract,
    h: &Handback,
    base: ReadFile<'_>,
    sent: ReadFile<'_>,
    moved: &[(String, String)],
) -> Verdict {
    let mut v = Verdict::default();
    if h.contract != c.digest() {
        v.wrong
            .push("it answers another contract than the one issued".into());
        return v;
    }
    for (path, name) in moved {
        if !c.touched.iter().any(|t| t.0 == *path && t.1 == *name) {
            v.wrong.push(format!(
                "{path} {name} changed and is not in the contract, so its neighbourhood was never read"
            ));
        }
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
    for (n, (p, a)) in c.places.iter().zip(&h.places).enumerate() {
        let at = format!(
            "place {} ({} {} {})",
            n + 1,
            p.side.name(),
            p.path,
            p.within
        );
        match a {
            Answer::Changed => {
                v.changed += 1;
                if base(&p.path) == sent(&p.path) {
                    v.wrong
                        .push(format!("{at} is said to be changed and its file is not"));
                }
            }
            Answer::Unread { .. } => v.unread += 1,
            Answer::Holds { quote, .. } => {
                v.held += 1;
                let solid = quote.chars().filter(|c| !c.is_whitespace()).count();
                if solid < MIN_QUOTE {
                    v.wrong
                        .push(format!("{at}: a quote needs {MIN_QUOTE} characters"));
                } else if !base(&p.path).is_some_and(|b| quoted(p, &b, quote)) {
                    v.wrong.push(format!(
                        "{at}: the quote is not on the line of any of its sites"
                    ));
                }
            }
        }
    }
    if v.unread > c.may_leave as usize {
        v.wrong.push(format!(
            "{} places were left unread and {} may be",
            v.unread, c.may_leave
        ));
    }
    for b in &h.bounds {
        v.wrong.extend(judge_bound(b, sent));
    }
    v
}
