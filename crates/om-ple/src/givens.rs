//! The values the work rests on, and how each is certified before any
//! subagent gets it.
//!
//! Provenance: written in this repository (packet GIVENS-1, 2026-12-28). No
//! source file is carried. The rule is the owner's of that day (ONE_MIND.md
//! section 8.4.79): what the task's own instructions state may be out of date
//! or slightly wrong, on purpose, so the principal engineer validates it
//! before a subagent is given it.
//!
//! This module holds what is decided by rule: whether two readings are one
//! value, whether a quote holds it, and where a given then stands. What needs
//! the task's files and agents is [`crate::certify`].

use om_calc::Rat;
use om_json::Node;
use std::fmt::Write as _;
use std::sync::OnceLock;

/// The scope of the auditor's own reading of the givens.
pub const GIVENS: &str = "givens";
/// What stands for a document where a given has none.
pub const BRIEF: &str = "brief";
pub const CALC: &str = "calc";
pub const APPLICATION: &str = "application";
pub const STANDARD: &str = "standard";

/// Where a given stands. Only the harness sets it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Standing {
    /// Somebody says so. Nothing may be built on it.
    #[default]
    Claimed,
    /// The quote is in its document, and the auditor read the same.
    Confirmed,
    /// The same, and the task's instructions say this instead.
    Corrected(String),
    /// Only the task's instructions state it.
    BriefOnly,
    /// A line of the calculator that the auditor's reading reaches too.
    Worked,
    /// From a standard that is not among the files, as both recall it.
    Recalled,
    /// The same, and only the principal engineer recalls it: this is what the
    /// auditor said, who found no statement of it.
    Alone(String),
    /// Read differently twice and settled by the principal engineer: this is
    /// what the auditor read.
    Settled(String),
    /// The two readings differ: this is what the auditor read.
    Disputed(String),
}

impl Standing {
    /// Whether a package may rest on it.
    pub fn certified(&self) -> bool {
        !matches!(self, Standing::Claimed | Standing::Disputed(_))
    }

    /// Its name in the record.
    pub fn word(&self) -> &'static str {
        match self {
            Standing::Claimed => "claimed",
            Standing::Confirmed => "confirmed",
            Standing::Corrected(_) => "corrected",
            Standing::BriefOnly => "brief only",
            Standing::Worked => "worked",
            Standing::Recalled => "recalled",
            Standing::Alone(_) => "recalled by one",
            Standing::Settled(_) => "settled",
            Standing::Disputed(_) => "disputed",
        }
    }
}

/// A value the work rests on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Given {
    pub name: String,
    /// What it is, for one who has not seen the value.
    pub what: String,
    /// As its source writes it, the unit apart.
    pub value: String,
    pub unit: String,
    /// A path, or [`BRIEF`], [`CALC`], [`APPLICATION`] or [`STANDARD`].
    pub document: String,
    pub place: String,
    /// The words of the source that hold the value.
    pub quote: String,
    /// The claim of the brief it answers, by its number in the survey.
    pub claim: String,
    /// Why this value, where another is stated somewhere.
    pub because: String,
    pub standing: Standing,
}

pub(crate) fn field(node: &Node, key: &str) -> String {
    let text = node.get(key).and_then(|m| m.value.as_str()).unwrap_or("");
    text.trim().to_string()
}

/// A text that is shown again later on one line, as one line: a break in it
/// could pass for words of the harness.
pub(crate) fn line_field(node: &Node, key: &str) -> String {
    field(node, key)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// The source of a value, the task's instructions under their one name
/// however they are called. A name with a folder or an ending is a file. The
/// quote is looked for in the instructions, so a file taken for them is found
/// out.
pub(crate) fn source_field(node: &Node) -> String {
    let source = field(node, "document");
    let words = source.to_lowercase();
    let named = [
        BRIEF,
        "instruction",
        "user message",
        "prompt",
        "task statement",
        "problem statement",
        "task description",
    ];
    let theirs = words == "task" || named.iter().any(|n| words.contains(n));
    if theirs && !words.contains(['/', '.']) {
        return BRIEF.to_string();
    }
    source
}

/// A unit as given, or nothing where the giver writes that there is none.
fn unit_field(node: &Node) -> String {
    let unit = field(node, "unit");
    if ["-", "none", "n/a"].contains(&unit.to_lowercase().as_str()) {
        String::new()
    } else {
        unit
    }
}

/// Why a value with a unit does not read as one number, if it does not.
fn plain(value: &str, unit: &str) -> Result<(), String> {
    if unit.is_empty() || Rat::parse(value).is_ok() {
        return Ok(());
    }
    Err(format!(
        "has the value {value:?} in {unit}: write the number alone, and a range as two givens"
    ))
}

impl Given {
    pub fn read(node: &Node) -> Result<Given, String> {
        let given = Given {
            name: field(node, "name"),
            what: field(node, "what"),
            value: field(node, "value"),
            unit: unit_field(node),
            document: source_field(node),
            place: field(node, "place"),
            quote: field(node, "quote"),
            claim: field(node, "claim"),
            because: field(node, "because"),
            standing: Standing::Claimed,
        };
        if given.name.is_empty() {
            return Err("a given has no name".to_string());
        }
        let of = format!("the given {:?}", given.name);
        let mut faults: Vec<String> = [
            ("what", &given.what),
            ("value", &given.value),
            ("document", &given.document),
            ("place", &given.place),
        ]
        .iter()
        .filter(|(_, text)| text.is_empty())
        .map(|(key, _)| format!("{of} has no {key}"))
        .collect();
        if let Err(why) = plain(&given.value, &given.unit) {
            faults.push(format!("{of} {why}"));
        }
        if given.quote.is_empty() && !given.document.is_empty() && !given.unquoted() {
            faults.push(format!(
                "{of} has no quote: copy the words of {} that hold the value",
                given.document
            ));
        }
        if given.value.len() > 1 && holds(&given.what, &given.value) {
            faults.push(format!(
                "{of}: its what gives the value away; the auditor finds the value from it alone, so say only what is meant"
            ));
        }
        if !faults.is_empty() {
            return Err(faults.join("\n"));
        }
        Ok(given)
    }

    /// Whether its source is one that no words can be copied from.
    fn unquoted(&self) -> bool {
        [CALC, APPLICATION, STANDARD].contains(&self.document.as_str())
    }

    /// Whether its document is a file.
    pub fn file(&self) -> bool {
        self.document != BRIEF && !self.unquoted()
    }

    /// Whether the instructions it quotes say themselves that their value is to
    /// be used whatever a file says.
    fn outright(&self) -> bool {
        let quote = self.quote.to_lowercase();
        let said = ["whatever", "regardless", "notwithstanding"];
        let changed = quote.split_once("instead of");
        self.document == BRIEF
            && (said.iter().any(|w| quote.contains(w))
                || changed.is_some_and(|(new, _)| new.contains(&self.value.to_lowercase())))
    }

    /// Whether `other` says the same: then the work done on it still holds.
    pub fn same_value(&self, other: &Given) -> bool {
        (&self.value, &self.unit) == (&other.value, &other.unit)
    }

    /// Its value with the unit.
    pub fn amount(&self) -> String {
        amount(&self.value, &self.unit)
    }

    /// The line every reader of the work sees.
    pub fn render(&self) -> String {
        format!("{} = {}", self.name, self.said())
    }

    /// The same without its name.
    pub fn said(&self) -> String {
        let why = |what: String| {
            if self.because.is_empty() {
                what
            } else {
                format!("{what}, because {}", self.because)
            }
        };
        let stands = match &self.standing {
            Standing::Claimed => "claimed, not certified".to_string(),
            Standing::Confirmed => "confirmed".to_string(),
            Standing::Corrected(old) => {
                why(format!("corrected: the task's instructions say {old}"))
            }
            Standing::BriefOnly => why("only the task's instructions say so".to_string()),
            Standing::Worked => "worked in calc".to_string(),
            Standing::Recalled => {
                "from a standard that is not among the files, as two readers recall it".to_string()
            }
            Standing::Alone(other) => why(format!(
                "from a standard that is not among the files, as the principal engineer recalls it; the auditor read {other}"
            )),
            Standing::Settled(other) => why(format!(
                "settled by the principal engineer over a second reading of {other}"
            )),
            Standing::Disputed(other) => format!("DISPUTED: the auditor reads {other}"),
        };
        format!(
            "{} [{}, {}] ({stands}) — {} (quote {:?}, claim {:?})",
            self.amount(),
            self.document,
            self.place,
            self.what,
            self.quote,
            self.claim
        )
    }

    /// What the deliverable must say of it, if it does not rest on a document
    /// two readers agree on.
    pub fn openly(&self) -> Option<String> {
        let why = match &self.standing {
            Standing::BriefOnly => "only the task's instructions state it",
            Standing::Recalled | Standing::Alone(_) => {
                "it is recalled from a standard that is not among the files"
            }
            Standing::Settled(_) => "its sources can be read more than one way",
            Standing::Corrected(_) => "the task's instructions state another value",
            _ => return None,
        };
        Some(format!(
            "where a deliverable has room for words, it says that {} = {} is used and that {why}; where it has none, the engineer's report says it",
            self.name,
            self.amount()
        ))
    }
}

fn amount(value: &str, unit: &str) -> String {
    format!("{value} {unit}").trim_end().to_string()
}

/// What the auditor found for one given, without seeing its value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    pub name: String,
    /// Empty where it found none.
    pub value: String,
    pub unit: String,
    pub document: String,
    pub place: String,
    pub quote: String,
    pub doubts: String,
    /// Needed where no file was read: the value a document of the project
    /// states for the same thing, with that document, or "none".
    pub conflict: String,
}

impl Reading {
    pub fn read(node: &Node) -> Result<Reading, String> {
        let reading = Reading {
            name: field(node, "name"),
            value: field(node, "value"),
            unit: unit_field(node),
            document: source_field(node),
            place: field(node, "place"),
            quote: field(node, "quote"),
            doubts: field(node, "doubts"),
            conflict: field(node, "conflict"),
        };
        let of = format!("the reading of {:?}", reading.name);
        if reading.value.is_empty() {
            if reading.doubts.is_empty() {
                return Err(format!(
                    "{of} has no value: say in doubts what you looked for and where"
                ));
            }
            return Ok(reading);
        }
        plain(&reading.value, &reading.unit).map_err(|why| format!("{of} {why}"))?;
        if reading.document.is_empty() || reading.place.is_empty() {
            return Err(format!("{of} does not say where it was read"));
        }
        let bare = [CALC, APPLICATION, STANDARD].contains(&reading.document.as_str());
        if reading.quote.is_empty() && !bare {
            return Err(format!("{of} has no quote"));
        }
        Ok(reading)
    }

    /// What it says a document of the project states instead, if any.
    fn differs(&self) -> Option<&str> {
        let said = self.conflict.to_lowercase();
        let first = said.split(|c: char| !c.is_alphanumeric()).next();
        let none = ["", "n", "na", "no", "none", "not", "nothing"];
        first
            .filter(|w| !none.contains(w))
            .map(|_| self.conflict.as_str())
    }

    /// What is missing of a value that was read in no file: whether a document
    /// of the project states another.
    pub fn owes(&self) -> Option<String> {
        if self.value.is_empty() || self.file() || self.document == CALC {
            return None;
        }
        if self.conflict.is_empty() {
            return Some("you read this value in no file of the project: say in conflict what a project document states for the same thing, its value and the document, whichever you think governs, or none".to_string());
        }
        let theirs = numbers(self.differs()?).into_iter().next()?;
        (Rat::parse(&self.value).ok()? == theirs).then(|| {
            "conflict names the same value as yours: if a project document states it, read it there and name that document as its source; otherwise conflict is none".to_string()
        })
    }

    /// Whether it is a value read in a file.
    fn file(&self) -> bool {
        let bare = [BRIEF, CALC, APPLICATION, STANDARD];
        !self.value.is_empty() && !bare.contains(&self.document.as_str())
    }

    pub fn words(&self) -> String {
        let mut out = if self.value.is_empty() {
            "nothing".to_string()
        } else {
            format!(
                "{} [{}, {}]",
                amount(&self.value, &self.unit),
                self.document,
                self.place
            )
        };
        if let Some(other) = self.differs() {
            let _ = write!(out, " (a project document states otherwise: {other})");
        }
        if !self.doubts.is_empty() {
            let _ = write!(out, " (its doubts: {})", self.doubts);
        }
        out
    }
}

struct Unit {
    name: String,
    spellings: Vec<String>,
    si: Rat,
    /// What is added after the scale, for a temperature.
    zero: Option<Rat>,
}

/// The readers' table of units, the one table of spellings there is.
fn table() -> &'static [Unit] {
    static TABLE: OnceLock<Vec<Unit>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let node = om_json::parse(include_bytes!("../readers/om_read/units.json"));
        let node = node.expect("the table of units is JSON");
        let number = |row: &Node, key: &str| Rat::parse(&field(row, key)).ok();
        let rows = node.as_object().unwrap_or(&[]).iter();
        rows.filter_map(|m| {
            let more = m.value.get("as").and_then(|a| a.value.as_array());
            let more = more.unwrap_or(&[]).iter().filter_map(Node::as_str);
            Some(Unit {
                name: m.key.to_string(),
                spellings: std::iter::once(&*m.key)
                    .chain(more)
                    .map(str::to_string)
                    .collect(),
                si: number(&m.value, "si")?,
                zero: number(&m.value, "zero"),
            })
        })
        .collect()
    })
}

/// The table's row for a unit as printed.
fn known(unit: &str) -> Option<&'static Unit> {
    table()
        .iter()
        .find(|u| u.spellings.iter().any(|s| s == unit))
}

/// A unit as om-calc writes it: `kN/m²` as `kN/m^2`.
fn for_calc(unit: &str) -> String {
    let mut out = String::new();
    let mut letters = false;
    for c in unit.chars() {
        match c {
            '²' => out.push_str("^2"),
            '³' => out.push_str("^3"),
            '⁴' => out.push_str("^4"),
            '·' | '⋅' => out.push('*'),
            c if c.is_ascii_digit() && letters => {
                out.push('^');
                out.push(c);
            }
            c => out.push(c),
        }
        letters = c.is_alphabetic();
    }
    out
}

/// The one name of a unit, part by part where the whole is not in the table.
fn one_name(unit: &str) -> String {
    let unit = unit.trim();
    if let Some(row) = known(unit) {
        return row.name.clone();
    }
    let parts = unit.split('/').map(|p| {
        let p = p.trim();
        known(p).map_or_else(|| for_calc(p), |row| for_calc(&row.name))
    });
    parts.collect::<Vec<_>>().join("/")
}

/// A value in base units, and of what kind it is.
fn scaled(value: &str, unit: &str) -> Option<(Rat, String)> {
    let number = Rat::parse(value).ok()?;
    let name = one_name(unit);
    if let Some(Unit {
        si,
        zero: Some(zero),
        ..
    }) = known(&name)
    {
        let base = number.mul(si).ok()?.add(zero).ok()?;
        return Some((base, "temperature".to_string()));
    }
    Some(match om_calc::units::parse_unit(&for_calc(&name)) {
        Ok((scale, dims)) => (number.mul(&scale).ok()?, om_calc::units::dims_text(&dims)),
        Err(_) => (number, name),
    })
}

/// How far two values in different units may differ and still be one: the
/// rounding of a converted value. The readers allow the same.
fn rounding() -> Rat {
    Rat::ratio(1, 200)
}

/// How far a value worked twice may differ.
fn working() -> Rat {
    Rat::ratio(1, 100)
}

fn near(a: &Rat, b: &Rat, within: &Rat) -> bool {
    let most = a.abs().max(b.abs());
    match (a.sub(b), most.mul(within)) {
        (Ok(apart), Ok(allowed)) => apart.abs() <= allowed,
        _ => false,
    }
}

/// The words and numbers of a text, for comparing two statements.
fn tokens(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| if w == "revision" { "rev" } else { w }.to_string())
        .collect()
}

/// Whether two texts say one thing: the same words, or one with more words
/// that change nothing. A number or a "not" that only one has does.
fn one_text(a: &str, b: &str) -> bool {
    let (a, b) = (tokens(a), tokens(b));
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut rest = short.iter().peekable();
    let mut more = Vec::new();
    for word in &long {
        if rest.peek() == Some(&word) {
            rest.next();
        } else {
            more.push(word);
        }
    }
    let changes = |w: &&String| {
        w.chars().any(|c| c.is_ascii_digit())
            || ["not", "no", "non", "un", "without", "except"].contains(&w.as_str())
    };
    !short.is_empty() && rest.next().is_none() && !more.iter().any(changes)
}

/// Whether two statements of a value are one value. In one unit two numbers
/// must be equal; in two units they may differ by the rounding, and where
/// both were worked by the working.
pub fn agree(a: (&str, &str), b: (&str, &str), worked: bool) -> bool {
    match (scaled(a.0, a.1), scaled(b.0, b.1)) {
        (Some((x, kind)), Some((y, other))) => {
            let counted =
                a.1.trim().is_empty() && counts(b.1) || b.1.trim().is_empty() && counts(a.1);
            (kind == other || counted)
                && match (worked, one_name(a.1) == one_name(b.1)) {
                    (true, _) => near(&x, &y, &working()),
                    (_, true) => x == y,
                    _ => near(&x, &y, &rounding()),
                }
        }
        // "PN 16" may be filed as 16: with no unit, both are words.
        _ => {
            // And so may it be filed as 16 in PN.
            let class = |n: (&str, &str), whole: (&str, &str)| {
                let letters = !n.1.is_empty() && whole.1.is_empty();
                letters && tokens(&format!("{} {}", n.1, n.0)) == tokens(whole.0)
            };
            let same = one_text(a.0, b.0) && one_name(a.1) == one_name(b.1);
            same || class(a, b) || class(b, a)
        }
    }
}

/// Whether a unit is the name of what is counted ("8 anchors").
fn counts(unit: &str) -> bool {
    let unit = unit.trim();
    let words = unit.chars().all(|c| c.is_alphabetic() || c == ' ');
    // The calculator takes a word it does not know for a unit of its own.
    let own = om_calc::units::parse_unit(unit)
        .map_or(true, |(_, dims)| dims.keys().any(|d| d.starts_with('[')));
    words && unit.len() > 3 && known(unit).is_none() && own
}

/// Whether the commas of a text stand between the columns of a CSV file: two
/// or more with no space after them, not all of them in a number's thousands.
fn is_csv_row(text: &str) -> bool {
    let digits = |t: &str| t.chars().take_while(char::is_ascii_digit).count();
    let commas = text.match_indices(',').filter_map(|(at, _)| {
        let after = &text[at + 1..];
        let spaced = after.is_empty() || after.starts_with(char::is_whitespace);
        let before = text[..at].ends_with(|c: char| c.is_ascii_digit());
        (!spaced).then(|| before && digits(after) == 3)
    });
    let thousands: Vec<bool> = commas.collect();
    thousands.len() > 1 && thousands.contains(&false)
}

/// The numbers a text gives as a word ("six anchors") or with a space between
/// the thousands ("14 200 mm").
fn in_words_or_spaced(text: &str) -> Vec<Rat> {
    const WORDS: [&str; 11] = [
        "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    ];
    let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
    let mut out = Vec::new();
    let mut joined = String::new();
    for word in text.split_whitespace() {
        let bare = word.trim_matches(|c: char| !c.is_alphanumeric());
        let (whole, part) = bare.split_once('.').unwrap_or((bare, "0"));
        if !joined.is_empty() && whole.len() == 3 && digits(whole) && digits(part) {
            joined.push_str(whole);
            out.extend(Rat::parse(&format!("{joined}.{part}")));
        } else {
            joined.clear();
        }
        // A number goes on only where nothing ended it.
        let open = digits(word) && (word.len() <= 3 || !joined.is_empty());
        if !open {
            joined.clear();
        } else if joined.is_empty() {
            joined.push_str(word);
        }
        let named = WORDS.iter().position(|w| bare.eq_ignore_ascii_case(w));
        out.extend(named.and_then(|n| Rat::parse(&(n + 2).to_string()).ok()));
    }
    out
}

/// The text with each number as one run of digits: `.5` as `0.5`, and `1 1/2`,
/// `1-1/2` and `1½` as `1.5`. A point after a letter is none (`No.5`).
fn whole_numbers(text: &str) -> String {
    const PARTS: [(char, &str); 7] = [
        ('½', "1/2"),
        ('¼', "1/4"),
        ('¾', "3/4"),
        ('⅛', "1/8"),
        ('⅜', "3/8"),
        ('⅝', "5/8"),
        ('⅞', "7/8"),
    ];
    let mut plain = String::new();
    for c in text.chars() {
        match PARTS.iter().find(|(p, _)| *p == c) {
            Some((_, part)) => {
                if plain.ends_with(|c: char| c.is_ascii_digit()) {
                    plain.push(' ');
                }
                plain.push_str(part);
            }
            None => plain.push(c),
        }
    }
    let all: Vec<char> = plain.chars().collect();
    let digit = |at: usize| all.get(at).is_some_and(char::is_ascii_digit);
    let digits = |at: usize| (at..).take_while(|&i| digit(i)).count();
    let text_of = |at: usize, n: usize| all[at..at + n].iter().collect::<String>();
    let (mut out, mut at) = (String::new(), 0);
    while at < all.len() {
        let fresh = at == 0 || !(all[at - 1].is_alphanumeric() || ".,/".contains(all[at - 1]));
        let free = at == 0 || !(all[at - 1].is_alphanumeric() || all[at - 1] == '.');
        if all[at] == '.' && digit(at + 1) && free {
            out.push('0');
        }
        let n = if fresh { digits(at) } else { 0 };
        if n > 0 && matches!(all.get(at + n), Some(' ' | '-')) {
            let top = at + n + 1;
            let t = digits(top);
            let low = top + t + 1;
            let l = digits(low);
            let (over, under) = (
                text_of(top, t),
                if l > 0 {
                    text_of(low, l)
                } else {
                    String::new()
                },
            );
            let parts = (over.parse::<u32>(), under.parse::<u32>());
            if let (Some('/'), (Ok(o), Ok(u))) = (all.get(top + t), parts) {
                let ends = !all
                    .get(low + l)
                    .is_some_and(|c| c.is_alphanumeric() || *c == '/');
                if ends && o < u && [2, 4, 8, 16, 32, 64].contains(&u) {
                    // Each of these ends within six places.
                    let part = format!("{:06}", u64::from(o) * 1_000_000 / u64::from(u));
                    let whole = text_of(at, n);
                    let mixed = format!("{whole}.{}", part.trim_end_matches('0'));
                    // "Grade 50 3/8 in plate" is two numbers, and no rule tells.
                    if whole.parse::<u32>().is_ok_and(|w| w > 12) {
                        out.push_str(&format!("{whole} {over}/{under} "));
                    }
                    out.push_str(&mixed);
                    at = low + l;
                    continue;
                }
            }
        }
        out.push(all[at]);
        at += 1;
    }
    out
}

/// The unit a source writes right after a value, where it is one of the table
/// and none of the places that hold the value agrees with `unit`: then the
/// value was taken in a unit that is not the source's.
pub fn other_unit(quote: &str, value: &str, unit: &str) -> Option<String> {
    let number = Rat::parse(value).ok()?;
    let text = whole_numbers(quote);
    let mut clash = None;
    for (at, _) in text.char_indices() {
        let starts = text[at..].starts_with(|c: char| c.is_ascii_digit())
            && !text[..at].ends_with(|c: char| c.is_ascii_digit() || c == '.' || c == ',');
        if !starts {
            continue;
        }
        let n = text[at..]
            .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == ','))
            .unwrap_or(text.len() - at);
        let figure = text[at..at + n].trim_end_matches(['.', ',']);
        let same = |t: &str| Rat::parse(t).is_ok_and(|x| x == number || x.abs() == number.abs());
        if !same(figure) && !same(&figure.replace(',', "")) {
            continue;
        }
        let rest = text[at + figure.len()..].trim_start_matches([' ', '-']);
        let word: String = rest
            .chars()
            .take_while(|c| c.is_alphabetic() || "%°²³⁴/^·".contains(*c) || c.is_ascii_digit())
            .collect();
        let word = word.trim_end_matches('/');
        let table = !word.is_empty() && word.split('/').all(|p| known(p).is_some());
        if !table {
            // Nothing says another unit here.
            return None;
        }
        // Another kind of unit is no other scale of this one: the word may be
        // the first of several (kip-ft, lb per sq ft) or none (4 min.).
        match (scaled(value, word), scaled(value, unit)) {
            (Some((a, kind)), Some((b, other))) if kind == other && a != b => {}
            _ => return None,
        }
        clash = Some(word.to_string());
    }
    clash
}

/// Feet and inches written as words behind a number, as their marks:
/// "3 ft-6 in" is 3'-6".
fn marks(text: &str) -> String {
    const WORDS: [(&str, char); 6] = [
        ("feet", '\''),
        ("foot", '\''),
        ("ft", '\''),
        ("inches", '"'),
        ("inch", '"'),
        ("in", '"'),
    ];
    let (mut out, mut rest) = (String::new(), text);
    while let Some(c) = rest.chars().next() {
        let counted = out.trim_end_matches([' ', '-']);
        let word = WORDS.iter().find(|(word, _)| {
            counted.ends_with(|c: char| c.is_ascii_digit())
                && rest
                    .strip_prefix(word)
                    .is_some_and(|after| !after.starts_with(char::is_alphanumeric))
        });
        match word {
            Some((word, mark)) => {
                let kept = counted.len();
                out.truncate(kept);
                out.push(*mark);
                rest = &rest[word.len()..];
            }
            None => {
                out.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    out
}

/// Lengths in feet and inches, in feet: 12'-6" is 12.5.
fn feet_and_inches(text: &str) -> Vec<Rat> {
    let plain: String = marks(&whole_numbers(text))
        .chars()
        .map(|c| match c {
            '\u{2019}' | '\u{2032}' => '\'',
            '\u{201d}' | '\u{2033}' => '"',
            c => c,
        })
        .collect();
    let mut out = Vec::new();
    for (at, _) in plain.match_indices('\'') {
        let number = |c: char| c.is_ascii_digit() || c == '.';
        let feet = plain[..at].rsplit(|c| !number(c)).next().unwrap_or("");
        let rest = plain[at + 1..].trim_start_matches([' ', '-']);
        let inches: String = rest.chars().take_while(|c| number(*c)).collect();
        if !rest[inches.len()..].trim_start().starts_with(['"', '\'']) {
            continue;
        }
        if let (Ok(f), Ok(i)) = (Rat::parse(feet), Rat::parse(&inches)) {
            let part = i.mul(&Rat::ratio(1, 12));
            out.extend(part.and_then(|p| f.add(&p)).ok());
        }
    }
    out
}

/// The numbers written in a text.
fn numbers(text: &str) -> Vec<Rat> {
    // "2.1 × 10^11" and "2.1 x 10¹¹" are read as 2.1e11.
    const RAISED: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹";
    let mut flat: String = whole_numbers(text)
        .chars()
        .map(|c| match RAISED.chars().position(|r| r == c) {
            Some(n) => char::from(b'0' + n as u8),
            None if c == '⁻' || c == '−' => '-',
            None if c == '×' || c == '·' => 'x',
            None => c,
        })
        .collect();
    for power in [" x 10^", "x10^", " x 10", "x10"] {
        flat = flat.replace(power, "e");
    }
    let row = is_csv_row(&flat);
    let mut out = in_words_or_spaced(&flat);
    out.extend(feet_and_inches(text));
    let part = |c: char| c.is_ascii_digit() || ".,/eE+-".contains(c);
    for run in flat.split(|c: char| !part(c)) {
        let trim = |t: &str| t.trim_matches(|c: char| !c.is_ascii_digit()).to_string();
        // The whole run, then its pieces: "7-22" and "3/4" are both.
        let pieces = std::iter::once(run).chain(run.split(['-', '/', '+']));
        let cells = run.split(',').filter(|_| row);
        for piece in pieces.chain(cells) {
            let bare = trim(piece);
            let negative = piece.starts_with('-') && !bare.is_empty();
            out.extend(Rat::parse(&bare));
            if negative {
                out.extend(Rat::parse(&format!("-{bare}")));
            }
        }
    }
    if text.contains('\u{b1}') || text.contains("+/-") {
        let below: Vec<Rat> = out.iter().filter_map(|n| Rat::int(0).sub(n).ok()).collect();
        out.extend(below);
    }
    out
}

/// Whether the words of a source hold a value.
pub fn holds(quote: &str, value: &str) -> bool {
    match Rat::parse(value) {
        Ok(number) => numbers(quote).contains(&number),
        Err(_) => {
            let (words, all) = (tokens(value), tokens(quote));
            !words.is_empty() && all.windows(words.len()).any(|w| w == words)
        }
    }
}

/// The name in the words of a source that a number was taken out of (30 out
/// of "C30/37"), where the number stands nowhere there by itself.
pub fn named(quote: &str, value: &str) -> Option<String> {
    // Letters that do not make the number after them part of a name.
    const PLAIN: [&str; 10] = [
        "x", "\u{d8}", "\u{f8}", "\u{3a6}", "\u{3c6}", "r", "v", "rev", "ver", "no",
    ];
    let number = Rat::parse(value).ok()?;
    let all: Vec<char> = quote.chars().collect();
    let is = |at: usize, what: fn(&char) -> bool| all.get(at).is_some_and(what);
    let digit: fn(&char) -> bool = char::is_ascii_digit;
    let (mut names, mut rest, mut at) = (Vec::new(), String::new(), 0);
    while at < all.len() {
        let starts = at == 0 || !all[at - 1].is_alphanumeric();
        let letters = all[at..].iter().take_while(|c| c.is_alphabetic()).count();
        let word: String = all[at..at + letters].iter().collect();
        let mut end = at + letters.max(1);
        let name = starts
            && letters > 0
            && is(end, digit)
            && !PLAIN.contains(&word.to_lowercase().as_str());
        if name {
            while is(end, |c| c.is_alphanumeric())
                || is(end, |c| "./".contains(*c)) && is(end + 1, digit)
            {
                end += 1;
            }
            names.push(all[at..end].iter().collect::<String>());
            rest.push(' ');
        } else {
            rest.extend(&all[at..end]);
        }
        at = end;
    }
    if numbers(&rest).contains(&number) {
        return None;
    }
    names.into_iter().find(|n| numbers(n).contains(&number))
}

/// Whether a document has these words, spacing and the marks of a table
/// aside.
pub fn quoted_in(text: &str, quote: &str) -> bool {
    // What is left, and whether a gap stood before each character.
    let bare = |t: &str| -> Vec<(char, bool)> {
        let mut gap = true;
        let mut out = Vec::new();
        for c in t.chars() {
            let mark = c.is_whitespace() || "|*\"`".contains(c);
            if !mark {
                out.push((c, gap));
            }
            gap = mark;
        }
        out
    };
    let (text, quote) = (bare(text), bare(quote));
    let digit = |at: usize| text.get(at).is_some_and(|c| c.0.is_ascii_digit());
    let joined = |at: usize| text.get(at).is_some_and(|c| !c.1);
    let point = |at: usize| text.get(at).is_some_and(|c| c.0 == '.' || c.0 == ',');
    // Whether a number runs on across the place before `at`.
    let cut = |at: usize| {
        at > 0
            && joined(at)
            && (digit(at - 1) && digit(at)
                || digit(at - 1) && point(at) && joined(at + 1) && digit(at + 1)
                || at > 1 && digit(at - 2) && joined(at - 1) && point(at - 1) && digit(at))
    };
    let same = |w: &[(char, bool)]| w.iter().zip(&quote).all(|(a, b)| a.0 == b.0);
    !quote.is_empty()
        && text
            .windows(quote.len())
            .enumerate()
            .any(|(at, w)| same(w) && !cut(at) && !cut(at + quote.len()))
}

/// Whether `text` names `quote` as words of its own.
fn mentions(text: &str, quote: &str) -> bool {
    let part = |c: char| c.is_alphanumeric();
    text.match_indices(quote).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let after = &text[at + quote.len()..];
        let mut next = after.chars();
        let (first, second) = (next.next(), next.next());
        let decimal =
            matches!(first, Some('.' | ',')) && second.is_some_and(|c| c.is_ascii_digit());
        !before.is_some_and(|c| part(c) || c == '.' || c == ',')
            && !first.is_some_and(part)
            && !decimal
    })
}

/// One place where a project file states a value like a claim's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stated {
    pub value: String,
    pub unit: String,
    pub document: String,
    pub revision: String,
    pub place: String,
    pub text: String,
    /// No word ties it to the claim.
    pub loose: bool,
}

/// A value, date, revision or code edition the task's instructions state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    /// `C1`, `C2` and so on.
    pub id: String,
    pub quote: String,
    pub sentence: String,
    pub value: String,
    pub unit: String,
    pub same: Vec<Stated>,
    pub others: Vec<Stated>,
}

/// The claims of a survey the readers printed. `path` gives the path of a
/// document from the name the readers had it under.
pub fn claims(survey: &Node, json: &[u8], path: impl Fn(&str) -> String) -> Vec<Claim> {
    let list = |node: &Node, key: &str| -> Vec<Node> {
        let list = node.get(key).and_then(|m| m.value.as_array());
        list.unwrap_or(&[]).to_vec()
    };
    let stated = |node: &Node| Stated {
        value: field(node, "value"),
        unit: field(node, "unit"),
        document: path(&field(node, "document")),
        revision: field(node, "revision"),
        place: crate::documents::place(node, json),
        text: field(node, "text"),
        loose: node.get("loose").and_then(|m| m.value.as_bool()) == Some(true),
    };
    let found = list(survey, "claims");
    let claims = found.iter().enumerate().map(|(n, node)| Claim {
        id: format!("C{}", n + 1),
        quote: field(node, "quote"),
        sentence: field(node, "sentence"),
        value: field(node, "value"),
        unit: field(node, "unit"),
        same: list(node, "same").iter().map(stated).collect(),
        others: list(node, "others").iter().map(stated).collect(),
    });
    claims.collect()
}

impl Claim {
    /// Whether the project files say something else and none says the same.
    pub fn contradicted(&self) -> bool {
        self.same.is_empty() && self.others.iter().any(|s| !s.loose)
    }

    /// Whether it states the value of `given`. The instructions' "DN 400"
    /// claims no unit, so it does not speak against 400 mm.
    pub fn states(&self, given: &Given) -> bool {
        let unit = match (self.unit.is_empty(), Rat::parse(&self.value)) {
            (true, Ok(_)) => &given.unit,
            _ => &self.unit,
        };
        agree((&given.value, &given.unit), (&self.value, unit), false)
    }

    pub fn render(&self) -> String {
        let how = match (self.contradicted(), self.same.is_empty()) {
            (true, _) => "THE FILES SAY OTHERWISE",
            (_, false) => "found in the files",
            _ => "not found in the files",
        };
        let mut out = format!(
            "{} {:?}: {how}\n  said: {}\n",
            self.id, self.quote, self.sentence
        );
        for (word, list) in [("same", &self.same), ("other", &self.others)] {
            for s in list {
                let revision = if s.revision.is_empty() {
                    String::new()
                } else {
                    format!(", {}", s.revision)
                };
                let doubt = if s.loose {
                    " (perhaps another quantity)"
                } else {
                    ""
                };
                let text: String = s.text.chars().take(240).collect();
                let _ = writeln!(
                    out,
                    "  {word}: {} [{}{revision}, {}]{doubt}: {text}",
                    amount(&s.value, &s.unit),
                    s.document,
                    s.place,
                );
            }
        }
        out
    }
}

/// The claims the files speak against that no given answers.
pub fn unanswered<'c>(claims: &'c [Claim], givens: &[Given]) -> Vec<&'c Claim> {
    let answered = |c: &&Claim| !givens.iter().any(|g| g.claim == c.id);
    claims
        .iter()
        .filter(|c| c.contradicted())
        .filter(answered)
        .collect()
}

/// Why a package may not go out over the givens it names and the words it is
/// given out with, if it may not. `orders` are the texts of its requirements:
/// what is to be delivered is not a given.
pub fn may_rest(
    named: &[String],
    words: &[&str],
    orders: &[&str],
    givens: &[Given],
    claims: &[Claim],
) -> Result<(), String> {
    let mut mine = Vec::new();
    for name in named {
        let given = givens.iter().find(|g| g.name == *name).ok_or_else(|| {
            format!("rests on the given {name:?}, which the master report does not hold; establish it, file the report again, then give the packet out")
        })?;
        if !given.standing.certified() {
            return Err(format!(
                "rests on a given that is not certified: {}. Call certify_givens first; one that is disputed is settled from the documents, not passed on",
                given.render()
            ));
        }
        mine.push(given);
    }
    for claim in claims {
        if claim.quote.len() < 3 || !words.iter().any(|w| mentions(w, &claim.quote)) {
            continue;
        }
        let stated = (claim.value.as_str(), claim.unit.as_str());
        let answer = |g: &&&Given| g.claim == claim.id;
        if let Some(given) = mine.iter().find(answer) {
            if !agree((&given.value, &given.unit), stated, false) {
                return Err(format!(
                    "repeats {:?} from the task's instructions, which was corrected: {}. Write the certified value, or only the given's name",
                    claim.quote,
                    given.render()
                ));
            }
            continue;
        }
        let covered = mine
            .iter()
            .any(|g| agree((&g.value, &g.unit), stated, false));
        let ordered = !claim.contradicted() && orders.iter().any(|o| mentions(o, &claim.quote));
        if !covered && !ordered {
            return Err(format!(
                "states {:?}, a claim of the task's instructions ({}) that none of its certified givens covers. Certify it as a given and name it in the packet, or put it in the requirement it belongs to if it is an order and not a value",
                claim.quote, claim.id
            ));
        }
    }
    Ok(())
}

/// Where a given stands after the auditor's `readings` of it, the last one
/// last. `anew` is whether the principal engineer filed it again after that.
pub fn stands(given: &Given, readings: &[Reading], claim: Option<&Claim>, anew: bool) -> Standing {
    let Some(last) = readings.last() else {
        return Standing::Claimed;
    };
    let worked = given.document == CALC;
    let mine = (given.value.as_str(), given.unit.as_str());
    let agrees = |r: &&Reading| {
        !r.value.is_empty() && agree(mine, (&r.value, &r.unit), worked || r.document == CALC)
    };
    // The instructions' own value, wherever it is said to come from.
    let theirs = given.document == BRIEF || !given.file() && claim.is_some_and(|c| c.states(given));
    let met = |r: &&Reading| r.file() && agrees(r);
    if theirs && !given.outright() && !readings.iter().any(|r| met(&r)) {
        let other = |r: &&Reading| r.file() || r.differs().is_some();
        if let Some(reading) = readings.iter().rev().find(other) {
            return Standing::Disputed(reading.words());
        }
    }
    if let Some(reading) = readings.iter().rev().find(agrees) {
        let other = claim.filter(|c| !c.states(given));
        return match (other, given.document.as_str()) {
            (Some(c), _) => Standing::Corrected(amount(&c.value, &c.unit)),
            (_, CALC) => Standing::Worked,
            (_, STANDARD) => Standing::Recalled,
            (_, BRIEF) if !reading.file() => Standing::BriefOnly,
            _ => Standing::Confirmed,
        };
    }
    let blank = readings.iter().all(|r| r.value.is_empty());
    if blank && claim.is_none() && given.document == STANDARD {
        return Standing::Alone(last.words());
    }
    // The instructions against a document of the project is no matter of
    // opinion: only words of the instructions themselves can turn it.
    let ours = claim.is_some() && !given.file();
    let filed = readings.iter().any(Reading::file);
    let overruled = ours && filed && !given.outright();
    if readings.len() > 1 && anew && !given.because.is_empty() && !overruled {
        Standing::Settled(last.words())
    } else {
        Standing::Disputed(last.words())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(text: &str) -> Node {
        om_json::parse(text.as_bytes()).unwrap()
    }

    fn given(value: &str, unit: &str, document: &str) -> Given {
        Given {
            name: "q".to_string(),
            what: "roof load".to_string(),
            value: value.to_string(),
            unit: unit.to_string(),
            document: document.to_string(),
            place: "line 2".to_string(),
            quote: format!("{value} {unit}"),
            ..Given::default()
        }
    }

    fn reading(value: &str, unit: &str, document: &str) -> Reading {
        Reading {
            name: "q".to_string(),
            value: value.to_string(),
            unit: unit.to_string(),
            document: document.to_string(),
            place: "row 2".to_string(),
            ..Reading::default()
        }
    }

    fn claim(value: &str, unit: &str, others: usize) -> Claim {
        let other = Stated {
            value: "7".to_string(),
            unit: unit.to_string(),
            document: "/app/loads.csv".to_string(),
            revision: String::new(),
            place: "row=2".to_string(),
            text: String::new(),
            loose: false,
        };
        Claim {
            id: "C1".to_string(),
            quote: format!("{value} {unit}"),
            sentence: String::new(),
            value: value.to_string(),
            unit: unit.to_string(),
            same: Vec::new(),
            others: vec![other; others],
        }
    }

    /// Two tables hold the scale of a unit: the readers' and om-calc's.
    #[test]
    fn the_readers_units_have_the_calculators_scales() {
        let mut held = 0;
        // Degrees are the readers' only angle, so they need no scale there.
        let scaled = |u: &&Unit| u.zero.is_none() && u.name != "deg";
        for row in table().iter().filter(scaled) {
            let Ok((scale, dims)) = om_calc::units::parse_unit(&for_calc(&row.name)) else {
                continue;
            };
            if dims.keys().any(|d| d.starts_with('[')) {
                continue;
            }
            assert_eq!(scale, row.si, "{}", row.name);
            held += 1;
        }
        assert!(held > 40, "only {held} units are in both");
    }

    #[test]
    fn two_readings_are_one_value_only_if_a_wrong_digit_would_show() {
        for (a, b) in [
            (("1,250", "psf"), ("1250", "psf")),
            (("5", "kPa"), ("5", "kN/m²")),
            (("5", "kPa"), ("104.4", "psf")),
            (("3/4", "in"), ("0.75", "inches")),
            (("56", "°F"), ("56", "degF")),
            (("56", "°F"), ("13.33", "°C")),
            (("18", "kN/m3"), ("18", "kN/m^3")),
            (("ASCE 7-22", ""), ("ASCE/SEI 7-22", "")),
            (("Rev B", ""), ("revision B", "")),
        ] {
            assert!(agree(a, b, false), "{a:?} {b:?}");
        }
        for (a, b) in [
            (("1250", "psf"), ("1251", "psf")),
            (("46", "gpm"), ("460", "gpm")),
            (("5", "kPa"), ("5", "psf")),
            (("5", "kPa"), ("5", "kN")),
            (("5", "kPa"), ("5", "")),
            (("ASCE 7-22", ""), ("ASCE 7-16", "")),
            (("ASCE 7", ""), ("ASCE 7-16", "")),
            (("Rev B", ""), ("Rev C", "")),
            (("galvanised", ""), ("not galvanised", "")),
        ] {
            assert!(!agree(a, b, false), "{a:?} {b:?}");
        }
        // What was worked twice may differ in its last digits.
        assert!(agree(("100", "kN"), ("100.9", "kN"), true));
        assert!(!agree(("100", "kN"), ("102", "kN"), true));
    }

    #[test]
    fn a_quote_must_hold_the_value_and_stand_in_the_document() {
        for (quote, value) in [
            ("| Flow | 1,250 | gpm |", "1250"),
            ("slope of 3/4 in per ft", "3/4"),
            ("E = 2.1 × 10^11 Pa", "2.1e11"),
            ("ASCE 7-22", "22"),
            ("at -40 °C", "-40"),
            ("designed to ASCE/SEI 7-22 throughout", "ASCE/SEI 7-22"),
            ("Span between bearings 14 200 mm.", "14200"),
            ("a grid of 1\u{a0}200\u{a0}000.5 N", "1200000.5"),
            ("Each leg stands on six M30 anchors", "6"),
            // A line of a CSV file: these commas stand between columns.
            ("P-1,P-2,140,250,0.6,2.7", "140"),
            ("P-1,P-2,140,250,0.6,2.7", "250"),
            ("P-1,P-2,140,250,0.6,2.7", "0.6"),
            // Thousands set apart by a space, after a short word.
            ("a span of 14 200 mm", "14200"),
        ] {
            assert!(holds(quote, value), "{quote} {value}");
        }
        for (quote, value) in [
            ("12.5 kPa", "125"),
            ("1250", "250"),
            ("ASCE 7-16", "ASCE 7-22"),
            ("a load of 12,500 kN", "500"),
            ("1,234,500 kWh a year, as metered", "500"),
            ("3,5 m", "5"),
            ("bays of 14 20 m", "1420"),
            ("listed in tender 4", "10"),
            ("a depth of 5 m", "-5"),
        ] {
            assert!(!holds(quote, value), "{quote} {value}");
        }
        assert!(quoted_in("see no.5", "see no") && quoted_in("4. 5", "4"));
        assert!(!quoted_in("Flow 460.25 gpm", "25 gpm"));
        assert!(quoted_in("a\n| Flow  | 460 |\n", "Flow | 460"));
        assert!(!quoted_in("Flow 46", "Flow 460") && !quoted_in("x", " | "));
        // Part of a number is another number.
        for cut in ["Flow 46", "Flow 460.2", "60.25 gpm", "0.25 gpm"] {
            assert!(!quoted_in("Flow 460.25 gpm", cut), "{cut}");
        }
        assert!(quoted_in("| 46 | 0.5 |", "46") && quoted_in("Flow 46.\n", "Flow 46"));
        assert!(quoted_in("Flow 460, Flow 46", "Flow 46"));
        // A point that stands apart from the number before it ends nothing.
        assert!(quoted_in("4 .5", "5"));
        // Only three digits go on from a number before them.
        assert!(in_words_or_spaced("set 5 10 apart").is_empty());
        // And only digits begin one.
        assert!(in_words_or_spaced("run -5 200").is_empty());
    }

    #[test]
    fn a_given_that_cannot_be_checked_is_refused() {
        let good = r#"{"name":"q","what":"roof load","value":"5","unit":"kPa","document":"loads.csv","place":"line 2","quote":"roof,5"}"#;
        assert_eq!(
            Given::read(&node(good)).unwrap().standing,
            Standing::Claimed
        );
        for (from, to, says) in [
            ("\"roof load\"", "\" \"", "has no what"),
            ("loads.csv", "", "has no document"),
            ("line 2", "", "has no place"),
            ("roof,5", "", "has no quote"),
            ("\"5\"", "\"5 to 8\"", "a range as two givens"),
        ] {
            let why = Given::read(&node(&good.replace(from, to))).unwrap_err();
            assert!(why.contains(says), "{why}");
        }
        let told = good
            .replace("roof load", "the 250 load")
            .replace("\"5\"", "\"250\"");
        assert!(Given::read(&node(&told))
            .unwrap_err()
            .contains("gives the value away"));
        let recalled = good.replace("loads.csv", "standard").replace("roof,5", "");
        assert!(Given::read(&node(&recalled)).is_ok());
        let silent = r#"{"name":"q","value":""}"#;
        // A model names the task's instructions in its own words.
        for words in [
            "brief",
            "Brief",
            "the brief",
            "task instructions",
            "user message",
            "Task",
            "problem statement",
        ] {
            let given = Given::read(&node(&good.replace("loads.csv", words))).unwrap();
            assert_eq!(given.document, BRIEF, "{words}");
            assert!(!given.file());
        }
        for path in ["brief.md", "docs/instructions", "design brief.pdf"] {
            let given = Given::read(&node(&good.replace("loads.csv", path))).unwrap();
            assert_eq!(given.document, path);
        }
        assert!(Reading::read(&node(silent)).unwrap_err().contains("doubts"));
    }

    /// A number taken out of a name was worked out, not read.
    #[test]
    fn a_number_inside_a_name_is_not_the_value_a_document_states() {
        for (quote, value, name) in [
            ("cast in C30/37 in place of C25/30.", "30", "C30/37"),
            ("8 anchors M30 per leg", "30", "M30"),
            ("beam,GL24h,540", "24", "GL24h"),
            ("load 5 kN/m2", "2", "m2"),
        ] {
            assert_eq!(named(quote, value).as_deref(), Some(name), "{quote}");
        }
        for (quote, value) in [
            ("cast in C30/37", "C30/37"),
            ("C30/37 with f_ck = 30 MPa", "30"),
            ("8 anchors M30 per leg", "8"),
            ("duct \u{d8}630, E = 2.1 x10^5", "630"),
            ("duct \u{d8}630, E = 2.1 x10^5", "210000"),
            ("wall 8.1mm, Q=540 m3/h", "8.1"),
            ("wall 8.1mm, Q=540 m3/h", "540"),
            ("drawing S-1 Rev3", "3"),
            ("plate 540x45", "45"),
        ] {
            assert_eq!(named(quote, value), None, "{quote} {value}");
        }
    }

    /// "class PN 16" may be filed as 16 and as PN 16, and the instructions'
    /// "DN 400" as 400 mm: a number without a unit claims none.
    #[test]
    fn a_number_without_a_unit_is_met_by_its_name_and_by_its_unit() {
        let file = "/app/loads.csv";
        for (mine, other, met) in [
            ("16", "PN 16", true),
            ("PN 16", "16", true),
            ("16", "PN 10", false),
            ("16", "not 16", false),
            ("16", "PN 16 or 10", false),
        ] {
            let stood = stands(
                &given(mine, "", file),
                &[reading(other, "", file)],
                None,
                true,
            );
            assert_eq!(
                stood == Standing::Confirmed,
                met,
                "{mine} {other}: {stood:?}"
            );
        }
        let stand = |mine: (&str, &str), said: (&str, &str)| {
            let read = [reading(mine.0, mine.1, file)];
            stands(
                &given(mine.0, mine.1, file),
                &read,
                Some(&claim(said.0, said.1, 0)),
                true,
            )
        };
        // A class filed with its letters as the unit is the same class.
        let class = |mine: (&str, &str), other| agree(mine, (other, ""), false);
        assert!(class(("16", "PN"), "PN 16") && agree(("PN 16", ""), ("16", "PN"), false));
        assert!(!class(("16", "PN"), "PN 10") && !class(("16", "mm"), "PN 16"));
        assert_eq!(stand(("400", "mm"), ("400", "")), Standing::Confirmed);
        // What is counted is no unit, a unit left out is a doubt.
        let count = |mine: &str, theirs: &str| agree(("8", mine), ("8", theirs), false);
        assert!(count("anchors", "") && count("", "anchors per leg"));
        assert!(!count("anchors", "mm") && !count("mm", "") && !count("bolts", "anchors"));
        let differs = |s: Standing| matches!(s, Standing::Corrected(_));
        assert!(differs(stand(("400", "mm"), ("300", ""))));
        assert!(differs(stand(("540", "L/s"), ("540", "m3/h"))));
    }

    #[test]
    fn a_given_stands_only_where_two_readings_meet() {
        let (file, brief) = ("/app/loads.csv", BRIEF);
        let stand = |g: &Given, r: &[Reading], c: Option<&Claim>| stands(g, r, c, true);
        assert_eq!(
            stand(&given("5", "kPa", file), &[], None),
            Standing::Claimed
        );
        let same = [reading("5", "kPa", file)];
        assert_eq!(
            stand(&given("5", "kPa", file), &same, None),
            Standing::Confirmed
        );
        let old = claim("6", "kPa", 1);
        let corrected = stand(&given("5", "kPa", file), &same, Some(&old));
        assert_eq!(corrected, Standing::Corrected("6 kPa".to_string()));
        let only = [reading("5", "kPa", brief)];
        assert_eq!(
            stand(&given("5", "kPa", brief), &only, None),
            Standing::BriefOnly
        );
        assert_eq!(
            stand(&given("5", "kPa", STANDARD), &same, None),
            Standing::Recalled
        );
        // Nobody contradicts what the principal recalls of a standard, and
        // no file states it: it may be used, and that is said.
        let blank = Reading {
            doubts: "no file states it".to_string(),
            ..Reading::default()
        };
        let g = given("9.81", "m/s2", STANDARD);
        let alone = Standing::Alone("nothing (its doubts: no file states it)".to_string());
        assert!(alone.certified());
        assert_eq!(stand(&g, std::slice::from_ref(&blank), None), alone);
        let other = [reading("9.8", "m/s2", STANDARD), blank.clone()];
        assert!(matches!(stand(&g, &other, None), Standing::Disputed(_)));
        // A claim of the brief is not settled by memory.
        let said = claim("9.81", "m/s2", 0);
        assert!(matches!(
            stand(&g, &[blank], Some(&said)),
            Standing::Disputed(_)
        ));
        assert_eq!(
            stand(&given("5", "kPa", CALC), &same, None),
            Standing::Worked
        );
        // A reason settles nothing before the second reading, nor one the
        // auditor's last reading was not known for.
        let mut wrong = given("50", "kPa", file);
        wrong.because = "the note governs".to_string();
        let twice = [same.clone(), same.clone()].concat();
        assert!(matches!(stand(&wrong, &same, None), Standing::Disputed(_)));
        assert!(matches!(
            stands(&wrong, &twice, None, false),
            Standing::Disputed(_)
        ));
        assert!(matches!(stand(&wrong, &twice, None), Standing::Settled(_)));
        wrong.because.clear();
        assert!(matches!(stand(&wrong, &twice, None), Standing::Disputed(_)));
        let none = Reading {
            doubts: "not in any file".to_string(),
            ..Reading::default()
        };
        assert!(matches!(
            stand(&given("5", "kPa", file), &[none], None),
            Standing::Disputed(_)
        ));
    }

    /// A value the given puts to a standard is still the instructions' to
    /// answer for, when a claim of theirs names it: no reason settles it
    /// against a file.
    #[test]
    fn a_claim_of_the_brief_is_not_settled_away_from_a_file() {
        let read = reading("24", "h", "/app/requirements.docx");
        let twice = [read.clone(), read];
        let mut g = given("8", "h", STANDARD);
        g.because = "the sentence is an order".to_string();
        let said = claim("9", "h", 1);
        let got = stands(&g, &twice, Some(&said), true);
        assert!(matches!(got, Standing::Disputed(_)), "{got:?}");
        let got = stands(&g, &twice, None, true);
        assert!(matches!(got, Standing::Settled(_)), "{got:?}");
    }

    #[test]
    fn a_claim_says_whether_the_files_bear_it_out() {
        let stated = claim("8", "h", 1).others[0].clone();
        for (same, others, how) in [
            (0, 1, "THE FILES SAY OTHERWISE"),
            (1, 0, "found in the files"),
            (0, 0, "not found in the files"),
        ] {
            let mut said = claim("8", "h", others);
            said.same = vec![stated.clone(); same];
            let head = said.render();
            let head = head.lines().next().unwrap();
            assert!(head.ends_with(&format!(": {how}")), "{head}");
        }
    }

    /// A live run: "The tank has to last 8 h" stood against 24 h in the
    /// client's requirements, the auditor read 24 h twice, and the principal
    /// called the sentence an order and gave the 8 h out.
    #[test]
    fn no_reason_settles_the_brief_against_a_document_unless_the_brief_says_so_outright() {
        let read = reading("24", "h", "/app/requirements.docx");
        let twice = [read.clone(), read];
        let said = claim("8", "h", 1);
        let stand = |document: &str, quote: &str, readings: &[Reading]| {
            let mut g = given("8", "h", document);
            g.quote = quote.to_string();
            g.because = "the task's words are an order".to_string();
            stands(&g, readings, Some(&said), true)
        };
        let disputed = |s: Standing| matches!(s, Standing::Disputed(_));
        for document in [BRIEF, STANDARD] {
            assert!(disputed(stand(
                document,
                "The tank has to last 8 h.",
                &twice
            )));
        }
        for outright in [
            "Use 8 h whatever the files say.",
            "Size it for 8 h regardless of the requirements document.",
            "The client now asks for 8 h instead of 24 h.",
        ] {
            assert!(!disputed(stand(BRIEF, outright, &twice)), "{outright}");
        }
        // Words that turn it the other way do not count.
        assert!(disputed(stand(BRIEF, "24 h instead of 8 h", &twice)));
        // A document read once is not undone by a second look that found none.
        let blank = Reading {
            doubts: "no file states it".to_string(),
            ..Reading::default()
        };
        let once = [twice[0].clone(), blank.clone()];
        assert!(disputed(stand(BRIEF, "8 h", &once)));
        assert!(disputed(stand(CALC, "", &twice)));
        // Where the auditor read no document that says otherwise, or two
        // documents differ, a reason still counts.
        assert!(!disputed(stand(BRIEF, "8 h", &[blank.clone(), blank])));
        assert!(!disputed(stand("/app/letter.eml", "8 h", &twice)));
    }

    /// A live run: both read "The tank has to last 8 h" from the brief, the
    /// auditor wrote beside it that the client's document asks for 24 h, and
    /// the 8 h was certified because the two numbers met.
    #[test]
    fn two_readings_of_the_brief_do_not_meet_over_a_document_that_differs() {
        let said = claim("8", "h", 1);
        let mut g = given("8", "h", BRIEF);
        g.quote = "The tank has to last 8 h.".to_string();
        g.because = "the task's words are an order".to_string();
        let brief = |conflict: &str| Reading {
            conflict: conflict.to_string(),
            ..reading("8", "h", BRIEF)
        };
        let stand = |g: &Given, r: &[Reading]| stands(g, r, Some(&said), true);
        for none in ["none", "None found.", "no document states it", "n/a"] {
            assert_eq!(stand(&g, &[brief(none)]), Standing::BriefOnly, "{none}");
        }
        let differs = brief("24 h in /app/requirements.docx, table 1 row 2");
        let stood = stand(&g, &[differs.clone(), differs.clone()]);
        assert!(
            matches!(&stood, Standing::Disputed(s) if s.contains("24 h in /app")),
            "{stood:?}"
        );
        // Nor does a second look at the brief undo what a document was read to say.
        let filed = reading("24", "h", "/app/requirements.docx");
        let turned = stand(&g, &[filed, brief("none")]);
        assert!(matches!(turned, Standing::Disputed(_)), "{turned:?}");
        // The instructions may still say outright that their value is used,
        // and a document that says the same settles it.
        let mut outright = g.clone();
        outright.quote = "Use 8 h whatever the files say.".to_string();
        assert_eq!(
            stand(&outright, std::slice::from_ref(&differs)),
            Standing::BriefOnly
        );
        let same = reading("8", "h", "/app/letter.eml");
        assert_eq!(stand(&g, &[differs, same]), Standing::Confirmed);
        // What only the instructions state is not called confirmed, whatever
        // the auditor calls them.
        let mut called = brief("none");
        called.document = APPLICATION.to_string();
        assert_eq!(stand(&g, &[called]), Standing::BriefOnly);
    }

    #[test]
    fn a_package_gets_no_value_of_the_brief_that_is_not_certified() {
        let mut q = given("7", "kPa", "/app/loads.csv");
        q.claim = "C1".to_string();
        let claims = [claim("5", "kPa", 1)];
        let named = ["q".to_string()];
        let rest = |q: &Given, words: &str| {
            may_rest(&named, &[words], &[], std::slice::from_ref(q), &claims)
        };
        assert!(rest(&q, "size it").unwrap_err().contains("not certified"));
        q.standing = Standing::Disputed("5 kPa".to_string());
        assert!(rest(&q, "size it").unwrap_err().contains("DISPUTED"));
        q.standing = Standing::Corrected("5 kPa".to_string());
        assert!(rest(&q, "size it for q").is_ok());
        assert!(rest(&q, "size it for 5 kPa")
            .unwrap_err()
            .contains("was corrected"));
        assert!(rest(&q, "size it for 15 kPa or 5 kPag").is_ok());
        // Without the given the claim has no cover, and an order needs none.
        let bare = |claims: &[Claim], orders: &[&str]| {
            may_rest(
                &[],
                &["use 5 kPa"],
                orders,
                std::slice::from_ref(&q),
                claims,
            )
        };
        assert!(bare(&claims, &[])
            .unwrap_err()
            .contains("none of its certified givens"));
        assert!(bare(&claims, &["report at 5 kPa"]).is_err());
        assert!(bare(&[claim("5", "kPa", 0)], &["report at 5 kPa"]).is_ok());
        assert_eq!(unanswered(&claims, &[]).len(), 1);
        assert!(unanswered(&claims, &[q]).is_empty());
    }

    #[test]
    fn a_given_and_a_reading_are_refused_where_a_part_is_missing() {
        let given = |what: &str, value: &str, document: &str, quote: &str| {
            let json = format!(
                r#"{{"name": "q", "what": "{what}", "value": "{value}", "unit": "m",
                    "document": "{document}", "place": "p", "quote": "{quote}"}}"#
            );
            Given::read(&node(&json))
        };
        assert!(given("span of bay 4", "4", "brief", "4 m").is_ok());
        assert!(given("span of 14 m bay", "14", "brief", "14 m").is_err());
        assert!(given("span", "4", "a.md", "").is_err());
        assert!(given("span", "4", "standard", "").is_ok());

        let reading = |value: &str, document: &str, place: &str, quote: &str| {
            let json = format!(
                r#"{{"name": "q", "value": "{value}", "document": "{document}",
                    "place": "{place}", "quote": "{quote}"}}"#
            );
            Reading::read(&node(&json))
        };
        for (value, document, place, quote, taken) in [
            ("4", "a.md", "1", "4 m", true),
            ("4", "", "1", "4 m", false),
            ("4", "a.md", "", "4 m", false),
            ("4", "a.md", "1", "", false),
            ("4", "standard", "1", "", true),
        ] {
            let said = reading(value, document, place, quote);
            assert_eq!(said.is_ok(), taken, "{document:?} {place:?} {quote:?}");
        }
    }

    #[test]
    fn a_value_read_in_no_file_owes_what_a_file_states() {
        for (value, document, conflict, owed) in [
            ("", STANDARD, "", false),
            ("4", "a.md", "", false),
            ("4", CALC, "", false),
            ("4", STANDARD, "", true),
            ("4", BRIEF, "", true),
            ("4", BRIEF, "none", false),
            ("4", BRIEF, "5 m in a.md", false),
            ("4", BRIEF, "4 m in a.md", true),
        ] {
            let mut said = reading(value, "m", document);
            said.conflict = conflict.to_string();
            let said = said.owes();
            assert_eq!(
                said.is_some(),
                owed,
                "{value} {document} {conflict}: {said:?}"
            );
        }
    }

    #[test]
    fn a_standing_has_its_word_and_says_what_a_deliverable_owes() {
        let other = || "5 m".to_string();
        for (standing, word, openly) in [
            (Standing::Claimed, "claimed", None),
            (Standing::Confirmed, "confirmed", None),
            (
                Standing::Corrected(other()),
                "corrected",
                Some("another value"),
            ),
            (
                Standing::BriefOnly,
                "brief only",
                Some("instructions state it"),
            ),
            (Standing::Worked, "worked", None),
            (Standing::Recalled, "recalled", Some("recalled")),
            (
                Standing::Alone(other()),
                "recalled by one",
                Some("recalled"),
            ),
            (
                Standing::Settled(other()),
                "settled",
                Some("more than one way"),
            ),
            (Standing::Disputed(other()), "disputed", None),
        ] {
            assert_eq!(standing.word(), word);
            let mut held = given("4", "m", "a.md");
            held.standing = standing;
            let said = held.openly();
            assert_eq!(said.is_some(), openly.is_some(), "{word}");
            assert!(
                said.unwrap_or_default().contains(openly.unwrap_or("")),
                "{word}"
            );
        }
        let four = given("4", "m", "a.md");
        assert!(four.same_value(&given("4", "m", "b.md")));
        assert!(!four.same_value(&given("5", "m", "a.md")));
        assert!(!four.same_value(&given("4", "mm", "a.md")));
    }

    #[test]
    fn units_and_the_names_of_counted_things() {
        for (unit, written) in [("kN/m²", "kN/m^2"), ("m2", "m^2"), ("2m", "2m")] {
            assert_eq!(for_calc(unit), written);
        }
        for (unit, counted) in [
            ("anchors", true),
            ("anchor bolts", true),
            ("kPa", false),
            ("metres", false),
            ("kN/m", false),
            ("set", false),
        ] {
            assert_eq!(counts(unit), counted, "{unit}");
        }
        assert!(agree(("16", "PN"), ("PN 16", ""), false));
        assert!(!agree(("16", "PN"), ("PN 16", "bar"), false));
    }

    #[test]
    fn the_numbers_of_a_text_however_they_are_written() {
        for (text, value) in [
            ("2.1 × 10⁵ MPa", "210000"),
            ("1 × 10⁻³ m", "0.001"),
            ("−4 °C", "-4"),
            ("⁻4", "-4"),
            ("six anchors", "6"),
            ("14 200 mm", "14200"),
            ("1 234 567", "1234567"),
        ] {
            let value = Rat::parse(value).unwrap();
            assert!(numbers(text).contains(&value), "{text}: {value:?}");
        }
        // A word that is no number starts no number with spaced thousands.
        assert!(!numbers("M12 200 mm").contains(&Rat::int(12_200)));
        assert!(!numbers("a - b").iter().any(|n| *n != Rat::int(0)));
        assert_eq!(named("C30/37", "30").as_deref(), Some("C30/37"));
        assert_eq!(named("DN1.2/x", "1.2").as_deref(), Some("DN1.2"));
    }

    /// A quote is not found where it starts or ends inside a number.
    #[test]
    fn a_number_is_not_quoted_in_part() {
        for (text, quote, there) in [
            ("12 m", "2 m", false),
            ("12 m", "1", false),
            ("2.5 m", "5 m", false),
            ("2,5 m", "5 m", false),
            ("12.5 m", "5 m", false),
            ("2.5 m", "2", false),
            ("x = 2.5 m", "x = 2", false),
            ("2. 5 m", "5 m", true),
            ("2 .5 m", "2", true),
            ("see 2.x", "see 2", true),
            ("no.5 m", "5 m", true),
            (".5 m", "5 m", true),
            ("5 m", "5 m", true),
            ("DN400 mm", "400 mm", true),
            ("M 5, then", "5", true),
            ("5 m", "", false),
        ] {
            assert_eq!(quoted_in(text, quote), there, "{quote:?} in {text:?}");
        }
        for (text, named) in [
            ("use 5 m here", true),
            ("use 15 m here", false),
            ("use .5 m here", false),
            ("use ,5 m here", false),
            ("use 5 mm here", false),
        ] {
            assert_eq!(mentions(text, "5 m"), named, "{text}");
        }
    }

    #[test]
    fn a_claim_of_three_letters_must_be_covered_where_it_is_repeated() {
        let claim = |quote: &str| Claim {
            id: "C1".to_string(),
            quote: quote.to_string(),
            sentence: String::new(),
            value: "5".to_string(),
            unit: "m".to_string(),
            same: Vec::new(),
            others: Vec::new(),
        };
        let words = ["pour 5 m of it, at 5"];
        assert!(may_rest(&[], &words, &[], &[], &[claim("5 m")]).is_err());
        assert!(may_rest(&[], &words, &[], &[], &[claim("5")]).is_ok());
        assert!(may_rest(&[], &[], &[], &[], &[claim("5 m")]).is_ok());
        assert!(claim("5 m").render().contains("not found in the files"));
    }

    #[test]
    fn a_reading_from_the_calculator_agrees_as_worked_values_do() {
        let near = stands(
            &given("2.01", "m", "a.md"),
            &[reading("2", "m", CALC)],
            None,
            false,
        );
        assert_eq!(near, Standing::Confirmed);
        let far = stands(
            &given("2.01", "m", "a.md"),
            &[reading("2", "m", "b.md")],
            None,
            false,
        );
        assert!(matches!(far, Standing::Disputed(_)), "{far:?}");
        // What two readers recall otherwise, a reason may settle.
        let mut recalled = given("4", "m", STANDARD);
        recalled.because = "the edition in force".to_string();
        let two = [reading("5", "m", "a.md"), reading("5", "m", "a.md")];
        let said = stands(&recalled, &two, None, true);
        assert!(matches!(said, Standing::Settled(_)), "{said:?}");
    }

    #[test]
    fn a_number_is_read_as_it_is_written_and_in_its_unit() {
        for (quote, value, is) in [
            ("gap .5 in", "0.5", true),
            ("gap .5 in", "5", false),
            ("B,.0359", "0.0359", true),
            ("No.5 bar", "5", true),
            ("plate 1 1/2 in", "1.5", true),
            ("plate 1 1/2 in", "0.5", false),
            ("plate 1-1/2 in", "1.5", true),
            ("plate 2¼ in", "2.25", true),
            ("3/4 in bolt", "0.75", true),
            ("ASCE 7-22", "22", true),
            ("between 14 and 21 ft", "14", true),
            ("1,250 plf", "1250", true),
            ("-12.5 psf", "-12.5", true),
            ("Grade 50 3/8 in plate", "50", true),
            ("Grade 50 3/8 in plate", "0.375", true),
            ("span 12'-6\"", "12.5", true),
            ("The parapet is 3 ft-6 in high on all sides", "3.5", true),
            ("height 32 ft-0 in above the floor", "32", true),
            ("a run of 12 feet 9 inches", "12.75", true),
            ("3 fittings 6 in stock", "3.5", false),
            ("span 12\u{2032}-6 1/2\u{2033} clear", "12.5416666", false),
            ("GCpi \u{b1}0.55", "-0.55", true),
        ] {
            assert_eq!(
                holds(quote, value),
                is,
                "{quote} {value}: {:?}",
                numbers(quote)
            );
        }
        for (quote, value, unit, other) in [
            ("load 20 psf", "20", "kPa", Some("psf")),
            ("load 20 psf", "20", "psf", None),
            ("load 20 psf", "20", "", None),
            ("span 6.0 m", "6", "ft", Some("m")),
            ("row B,20,7", "20", "kPa", None),
            ("20 psf (20 as entered)", "20", "kPa", None),
            ("limit 5 %", "5", "pct", None),
            ("1,250 plf", "1250", "lb/ft", None),
            ("21 panels", "21", "ft", None),
            ("250 kip-ft", "250", "kip*ft", None),
            ("204 in.4", "204", "in^4", None),
            ("20 lb per sq ft", "20", "psf", None),
            ("4 min. cover", "4", "in", None),
            ("0.5 W/(m·K)", "0.5", "W/m/K", None),
            ("12 kip", "12", "lbf", Some("kip")),
        ] {
            let said = if unit.is_empty() {
                None
            } else {
                other_unit(quote, value, unit)
            };
            assert_eq!(said.as_deref(), other, "{quote} {value} {unit}");
        }
    }
}
