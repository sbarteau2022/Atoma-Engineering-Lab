//! The one text of each record: how it is written, how it is read, and the
//! digest that names it. What of a line nobody sees is settled here too.
//!
//! Provenance: part of `lib.rs` of this crate (packet WHY-1), split off on
//! 2026-12-29; no source carried.

use crate::record::{
    Answer, Bound, BoundKind, Cause, Contract, Ends, Handback, Place, Redesign, Share, Side, Site,
    Standing, State, Taken,
};
use om_ir::digest::{unhex, Digest32};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

pub(crate) fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

pub(crate) fn bad(line: usize, what: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.contract: {what} (line={line})"))
}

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
        // A quote is a line of the source, which may hold a tab, and an emoji
        // with the selector of how it is drawn.
        let kept = |c| key == "quote" && matches!(c, '\t' | '\u{fe0e}' | '\u{fe0f}');
        if let Some(c) = value.chars().find(|&c| unseen(c) && !kept(c)) {
            let c = u32::from(c);
            return Err(bad(
                n,
                format_args!("`{key}` needs plain text on its line, without U+{c:04X}"),
            ));
        }
        if value.trim() != value || value.is_empty() {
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

    fn end(&self) -> Result<(), OmError> {
        if self.lines.get(self.at) != Some(&"end") || self.at + 1 != self.lines.len() {
            return Err(bad(self.at + 1, "need a last line `end`"));
        }
        Ok(())
    }
}

/// A character that prints nothing or turns the line around: with one, two
/// texts that read alike differ. These are the controls, the line and the
/// paragraph separator, the empty Braille pattern, the marks of an annotation
/// between lines, and Default_Ignorable_Code_Point of Unicode 18.0.0
/// (`DerivedCoreProperties.txt`).
fn unseen(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{2028}' | '\u{2029}' | '\u{2800}' | '\u{fff9}'..='\u{fffb}'
            // Default_Ignorable_Code_Point from here on.
            | '\u{ad}' | '\u{34f}' | '\u{61c}' | '\u{115f}'..='\u{1160}'
            | '\u{17b4}'..='\u{17b5}' | '\u{180b}'..='\u{180f}' | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}' | '\u{feff}' | '\u{ffa0}' | '\u{fff0}'..='\u{fff8}'
            | '\u{1bca0}'..='\u{1bca3}' | '\u{1d173}'..='\u{1d17a}' | '\u{e0000}'..='\u{e0fff}'
        )
}

/// A source line as a quote is held against it: a tab is a space, and a
/// character nobody sees is not there.
pub(crate) fn legible(line: &str) -> String {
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
    unhex(s).map(Digest32)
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
    if text == again {
        return Ok(());
    }
    let mut lines = text.split('\n').zip(again.split('\n'));
    Err(bad(
        lines.position(|(a, b)| a != b).map_or(0, |n| n + 1),
        "the text is not the canonical form of its record",
    ))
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
            if writes.iter().any(String::is_empty) {
                return Err(bad(l.at, "a `writes:` list has no empty name"));
            }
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
