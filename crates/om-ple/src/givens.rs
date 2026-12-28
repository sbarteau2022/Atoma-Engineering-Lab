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

fn field(node: &Node, key: &str) -> String {
    let text = node.get(key).and_then(|m| m.value.as_str()).unwrap_or("");
    text.trim().to_string()
}

/// The source of a value, the task's instructions under their one name
/// however they are called. A name with a folder or an ending is a file. The
/// quote is looked for in the instructions, so a file taken for them is found
/// out.
fn source_field(node: &Node) -> String {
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
            Standing::Settled(other) => why(format!(
                "settled by the principal engineer over a second reading of {other}"
            )),
            Standing::Disputed(other) => format!("DISPUTED: the auditor reads {other}"),
        };
        format!(
            "{} [{}, {}] ({stands})",
            self.amount(),
            self.document,
            self.place
        )
    }

    /// What the deliverable must say of it, if it does not rest on a document
    /// two readers agree on.
    pub fn openly(&self) -> Option<String> {
        let why = match &self.standing {
            Standing::BriefOnly => "only the task's instructions state it",
            Standing::Recalled => "it is recalled from a standard that is not among the files",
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
            kind == other
                && match (worked, one_name(a.1) == one_name(b.1)) {
                    (true, _) => near(&x, &y, &working()),
                    (_, true) => x == y,
                    _ => near(&x, &y, &rounding()),
                }
        }
        (None, None) => one_text(a.0, b.0) && one_name(a.1) == one_name(b.1),
        _ => false,
    }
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

/// The numbers written in a text.
fn numbers(text: &str) -> Vec<Rat> {
    // "2.1 × 10^11" and "2.1 x 10¹¹" are read as 2.1e11.
    const RAISED: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹";
    let mut flat: String = text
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
    let part = |c: char| c.is_ascii_digit() || ".,/eE+-".contains(c);
    let mut out = Vec::new();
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
    if let Some(reading) = readings.iter().rev().find(agrees) {
        let other = claim.filter(|c| !agree(mine, (&c.value, &c.unit), false));
        return match (other, given.document.as_str()) {
            (Some(c), _) => Standing::Corrected(amount(&c.value, &c.unit)),
            (_, CALC) => Standing::Worked,
            (_, STANDARD) => Standing::Recalled,
            (_, BRIEF) if reading.document == BRIEF => Standing::BriefOnly,
            _ => Standing::Confirmed,
        };
    }
    if readings.len() > 1 && anew && !given.because.is_empty() {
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
            // A line of a CSV file: these commas stand between columns.
            ("P-1,P-2,140,250,0.6,2.7", "140"),
            ("P-1,P-2,140,250,0.6,2.7", "250"),
            ("P-1,P-2,140,250,0.6,2.7", "0.6"),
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
        ] {
            assert!(!holds(quote, value), "{quote} {value}");
        }
        assert!(quoted_in("a\n| Flow  | 460 |\n", "Flow | 460"));
        assert!(!quoted_in("Flow 46", "Flow 460") && !quoted_in("x", " | "));
        // Part of a number is another number.
        for cut in ["Flow 46", "Flow 460.2", "60.25 gpm", "0.25 gpm"] {
            assert!(!quoted_in("Flow 460.25 gpm", cut), "{cut}");
        }
        assert!(quoted_in("| 46 | 0.5 |", "46") && quoted_in("Flow 46.\n", "Flow 46"));
        assert!(quoted_in("Flow 460, Flow 46", "Flow 46"));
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
}
