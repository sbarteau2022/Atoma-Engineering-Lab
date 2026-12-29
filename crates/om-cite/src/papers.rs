//! The pinned paper library of a run, and the two calls that read it and
//! cite from it (packet CITE-1, ONE_MIND.md §8.4.85).
//!
//! `om-loop --papers DIR` offers a run the tools `paper` and `cite`. `paper`
//! shows lines of a text of the library. `cite` takes a text's id, a quote and
//! a statement, and records the statement only when the quote stands byte for
//! byte in one line of that text and every number of the statement stands in
//! the quote. Nothing here judges whether the quote supports the statement:
//! that is the judge's question (`om-harness-model::enrol`). What this module settles
//! is where the words came from.
//!
//! # The library
//!
//! A directory with `manifest.txt` and `texts/<sha256>.txt`. The manifest is
//! the library's identity: its SHA-256 is in the identity of the executor a
//! run's plan grants, so a run names the exact texts its model could read.
//!
//! ```text
//! om-papers 1
//! text ID SHA256 BYTES LINES LICENCE URL
//! title PAPER TITLE TO THE END OF THE LINE
//! held-out PAPER
//! ```
//!
//! `text` lines come first, strictly ascending by id; then `title` lines,
//! then `held-out` lines, each strictly ascending by paper. An id is
//! `PAPER/abstract` or `PAPER/full`. A text is UTF-8, every line ends with a
//! line feed, no line is empty and no other control character occurs: one
//! paragraph a line, so a quote sits inside one line. A text file is read
//! whole and its length, line count and SHA-256 are checked each time.
//!
//! A `full` text whose licence is not CC0 or CC BY is refused when the
//! library is opened (the rule of the corpus, ONE_MIND.md §8.4.85: full text
//! goes to a model only under a licence that allows it). A held-out paper is
//! in the manifest so that its digests are pinned, and is refused by both
//! calls.
//!
//! # Stated limits
//!
//! - The number rule reads ASCII digits only: a number written in words, or
//!   in superscript digits, is not seen.
//! - A quote found more than once is recorded at its first place.
//! - The library is read from disk at each call: a file changed under a run
//!   fails its digest and the call is refused, it is never read as it is.
//!
//! Provenance: written in this repository (2026-12-29). No source file is
//! carried. The corpus is built by `scripts/bench/preprint_corpus.py`.

use om_harness::ir::harness::{Capability, Digest32, ToolId};
use om_harness::ir::harness_loop::{ParamDecl, ParamType, ToolDecl, ToolOffer, ToolTarget};
use om_harness::tool::{tool_id, ToolTransport, TransportReply};
use om_harness::{sha256, CallLimits, Executor, ToolExecutor};
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The manifest's file name in a library.
pub const FILE_MANIFEST: &str = "manifest.txt";
/// The directory of a library's texts.
pub const DIR_TEXTS: &str = "texts";
/// The manifest's first line.
pub const FIRST_LINE: &str = "om-papers 1";
/// Hashed first in the transport's identity, before one 0x00 byte and the
/// manifest's digest.
pub const PAPERS_SCHEME: &str = "om-harness-model-papers-v1";

/// The tool that shows lines of a text.
pub const PAPER: &str = "paper";
/// The tool that records a sourced statement.
pub const CITE: &str = "cite";
/// What `paper` is given in place of an id to list the texts.
pub const INDEX: &str = "index";

/// The bounds of a quote, in bytes.
pub const MIN_QUOTE: usize = 40;
pub const MAX_QUOTE: usize = 1200;
/// The most bytes of a statement.
pub const MAX_STATEMENT: usize = 600;
/// The most bytes of a text's id.
pub const MAX_ID: usize = 96;
/// The most bytes one call's reply holds; a grant names it.
pub const MAX_OUTPUT: u64 = 12 << 10;
/// The wall of one call, in milliseconds. A call reads one file.
pub const WALL_MILLIS: u64 = 30_000;
/// The largest line number a call may name.
pub const MAX_LINE: i64 = 1_000_000;

const PAPER_SCHEMA: &str = "paper(first:int[1..1000000],last:int[1..1000000],paper:str[96])";
const CITE_SCHEMA: &str = "cite(paper:str[96],quote:str[1200],statement:str[600])";

const PAPER_ABOUT: &str = "Read the pinned paper library. `paper` is the id of a text, or `index` for the list of texts (id, lines, licence, title). `first` and `last` are the line numbers wanted, counted from 1; each line of a text is one paragraph. The first line of the reply names the text and the lines shown; the rest is the text, byte for byte.";
const CITE_ABOUT: &str = "Record one sourced statement. `paper` is the id of a text, `quote` is 40 to 1200 bytes copied byte for byte from one line of that text, and `statement` is one sentence of your own, at most 600 bytes, that the quote alone supports. Every number in the statement must stand in the quote as it is written there. A quote that is not in the text, or a number that is not in the quote, is refused and nothing is recorded. A second reader judges each recorded statement against its quote.";

/// One text of the library, as the manifest states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Text {
    /// `PAPER/abstract` or `PAPER/full`.
    pub id: String,
    pub sha256: Digest32,
    pub bytes: u64,
    pub lines: u64,
    pub licence: String,
    pub url: String,
}

impl Text {
    /// The paper this is a text of: the id before its last `/`.
    pub fn paper(&self) -> &str {
        self.id.rsplit_once('/').map_or("", |(p, _)| p)
    }
}

/// An opened library. Opening reads the manifest and nothing else.
#[derive(Clone, Debug)]
pub struct Library {
    dir: PathBuf,
    manifest: Digest32,
    texts: Vec<Text>,
    titles: BTreeMap<String, String>,
    held_out: BTreeSet<String>,
}

fn id_ok(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_ID
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:/-".contains(&b))
}

fn token_ok(t: &str, max: usize) -> bool {
    !t.is_empty() && t.len() <= max && t.bytes().all(|b| b.is_ascii_graphic())
}

/// Whether a full text under `licence` may be in a library: CC0 or CC BY of
/// any version, and no other Creative Commons licence (not NC, ND or SA).
pub fn full_text_allowed(licence: &str) -> bool {
    let version = |v: &str| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit() || b == b'.');
    licence.strip_prefix("CC0-").is_some_and(version)
        || licence.strip_prefix("CC-BY-").is_some_and(version)
}

impl Library {
    /// Opens the library in `dir`: reads and checks its manifest.
    pub fn open(dir: &Path) -> Result<Library, String> {
        let path = dir.join(FILE_MANIFEST);
        let bytes =
            std::fs::read(&path).map_err(|e| format!("{} cannot be read ({e})", path.display()))?;
        let bad = |line: usize, why: &str| {
            format!(
                "{} is not a paper manifest: line {line}: {why}",
                path.display()
            )
        };
        let text = std::str::from_utf8(&bytes).map_err(|_| bad(0, "the file is not UTF-8"))?;
        let Some(body) = text.strip_suffix('\n') else {
            return Err(bad(0, "the file does not end with a line feed"));
        };
        let mut lines = body.split('\n').enumerate().map(|(i, l)| (i + 1, l));
        if lines.next().map(|(_, l)| l) != Some(FIRST_LINE) {
            return Err(bad(1, "the first line is not \"om-papers 1\""));
        }
        let mut texts: Vec<Text> = Vec::new();
        let mut titles: BTreeMap<String, String> = BTreeMap::new();
        let mut held_out: BTreeSet<String> = BTreeSet::new();
        // 0 = texts, 1 = titles, 2 = held-out: the manifest has one order.
        let mut part = 0u8;
        for (n, line) in lines {
            let (word, rest) = line
                .split_once(' ')
                .ok_or_else(|| bad(n, "no space after the first word"))?;
            match word {
                "text" => {
                    if part > 0 {
                        return Err(bad(n, "a text line after a title or held-out line"));
                    }
                    let f: Vec<&str> = rest.split(' ').collect();
                    let [id, sha, len, count, licence, url] = f[..] else {
                        return Err(bad(n, "a text line has not six fields"));
                    };
                    let part_ok = id
                        .rsplit_once('/')
                        .is_some_and(|(p, k)| !p.is_empty() && (k == "abstract" || k == "full"));
                    if !id_ok(id) || !part_ok {
                        return Err(bad(n, "the id is not PAPER/abstract or PAPER/full"));
                    }
                    if texts.last().is_some_and(|t| t.id.as_str() >= id) {
                        return Err(bad(n, "text lines are not strictly ascending by id"));
                    }
                    let sha256 = om_ir::digest::unhex::<32>(sha)
                        .filter(|_| !sha.bytes().any(|b| b.is_ascii_uppercase()))
                        .map(Digest32)
                        .ok_or_else(|| bad(n, "the digest is not 64 lower-case hex digits"))?;
                    let number = |s: &str| {
                        s.parse::<u64>()
                            .ok()
                            .filter(|v| *v > 0 && s == v.to_string())
                    };
                    let size = number(len).ok_or_else(|| bad(n, "the length is not a count"))?;
                    let count =
                        number(count).ok_or_else(|| bad(n, "the line count is not a count"))?;
                    if !token_ok(licence, 32) || !token_ok(url, 512) || !url.starts_with("https://")
                    {
                        return Err(bad(n, "the licence or the URL is not a plain token"));
                    }
                    if id.ends_with("/full") && !full_text_allowed(licence) {
                        return Err(bad(
                            n,
                            "a full text under a licence that is not CC0 or CC BY",
                        ));
                    }
                    texts.push(Text {
                        id: id.to_string(),
                        sha256,
                        bytes: size,
                        lines: count,
                        licence: licence.to_string(),
                        url: url.to_string(),
                    });
                }
                "title" => {
                    if part > 1 {
                        return Err(bad(n, "a title line after a held-out line"));
                    }
                    part = 1;
                    let (paper, title) = rest
                        .split_once(' ')
                        .ok_or_else(|| bad(n, "a title line has no title"))?;
                    if title.is_empty() || title.len() > 300 || title.chars().any(char::is_control)
                    {
                        return Err(bad(n, "the title is empty, too long or holds a control"));
                    }
                    if titles
                        .keys()
                        .next_back()
                        .is_some_and(|p| p.as_str() >= paper)
                    {
                        return Err(bad(n, "title lines are not strictly ascending by paper"));
                    }
                    if !texts.iter().any(|t| t.paper() == paper) {
                        return Err(bad(n, "a title of a paper with no text"));
                    }
                    titles.insert(paper.to_string(), title.to_string());
                }
                "held-out" => {
                    part = 2;
                    if held_out
                        .iter()
                        .next_back()
                        .is_some_and(|p| p.as_str() >= rest)
                    {
                        return Err(bad(n, "held-out lines are not strictly ascending"));
                    }
                    if !texts.iter().any(|t| t.paper() == rest) {
                        return Err(bad(n, "a held-out paper with no text"));
                    }
                    held_out.insert(rest.to_string());
                }
                _ => return Err(bad(n, "the line is not text, title or held-out")),
            }
        }
        if texts.is_empty() {
            return Err(bad(1, "the manifest names no text"));
        }
        Ok(Library {
            dir: dir.to_path_buf(),
            manifest: sha256(&bytes),
            texts,
            titles,
            held_out,
        })
    }

    /// SHA-256 of the manifest's bytes: the library's identity.
    pub fn manifest(&self) -> Digest32 {
        self.manifest
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Every text of the manifest, ascending by id, held-out ones too.
    pub fn texts(&self) -> &[Text] {
        &self.texts
    }

    pub fn text(&self, id: &str) -> Option<&Text> {
        self.texts
            .binary_search_by(|t| t.id.as_str().cmp(id))
            .ok()
            .map(|at| &self.texts[at])
    }

    pub fn title(&self, paper: &str) -> Option<&str> {
        self.titles.get(paper).map(String::as_str)
    }

    /// Whether the paper of `text` is held out of every run.
    pub fn held_out(&self, text: &Text) -> bool {
        self.held_out.contains(text.paper())
    }

    /// The bytes of `text`, read from disk and checked against the manifest:
    /// length, SHA-256, line count and the text rules of the module docs.
    pub fn read(&self, text: &Text) -> Result<String, String> {
        let path = self
            .dir
            .join(DIR_TEXTS)
            .join(format!("{}.txt", text.sha256));
        let bytes =
            std::fs::read(&path).map_err(|e| format!("{} cannot be read ({e})", path.display()))?;
        let wrong = |why: String| format!("the text {} is not the manifest's: {why}", text.id);
        if bytes.len() as u64 != text.bytes {
            return Err(wrong(format!(
                "{} bytes, the manifest says {}",
                bytes.len(),
                text.bytes
            )));
        }
        let digest = sha256(&bytes);
        if digest != text.sha256 {
            return Err(wrong(format!("its SHA-256 is {digest}")));
        }
        let body = String::from_utf8(bytes).map_err(|_| wrong("it is not UTF-8".to_string()))?;
        if !body.ends_with('\n') {
            return Err(wrong("it does not end with a line feed".to_string()));
        }
        let mut count = 0u64;
        for line in body[..body.len() - 1].split('\n') {
            count += 1;
            if line.is_empty() || line.chars().any(char::is_control) {
                return Err(wrong(format!(
                    "line {count} is empty or holds a control character"
                )));
            }
        }
        if count != text.lines {
            return Err(wrong(format!(
                "{count} lines, the manifest says {}",
                text.lines
            )));
        }
        Ok(body)
    }

    /// Reads every text. The count of texts and of bytes read.
    pub fn check_all(&self) -> Result<(usize, u64), String> {
        let mut bytes = 0u64;
        for t in &self.texts {
            bytes += self.read(t)?.len() as u64;
        }
        Ok((self.texts.len(), bytes))
    }

    /// A text a call may read: in the manifest and not held out. The refusal
    /// is what the model is shown.
    fn open_text(&self, id: &str) -> Result<&Text, String> {
        let Some(text) = self.text(id) else {
            return Err(format!(
                "no text has the id {id:?}; call `{PAPER}` with paper \"{INDEX}\" for the ids"
            ));
        };
        if self.held_out(text) {
            return Err(format!("the paper of {id} is held out and is not read"));
        }
        Ok(text)
    }

    fn index_lines(&self) -> Vec<String> {
        self.texts
            .iter()
            .filter(|t| !self.held_out(t))
            .map(|t| {
                format!(
                    "{} | {} lines | {} | {}",
                    t.id,
                    t.lines,
                    t.licence,
                    self.title(t.paper()).unwrap_or("(no title)")
                )
            })
            .collect()
    }

    /// What `paper` answers: a first line that names what is shown, then the
    /// lines `first ..= last`, cut at whole lines to stay within `max` bytes.
    pub fn show(&self, paper: &str, first: i64, last: i64, max: u64) -> Result<String, String> {
        if first < 1 || last < first {
            return Err(format!(
                "first={first} and last={last} are not line numbers with first <= last, counted from 1"
            ));
        }
        let (name, tail, body);
        let lines: Vec<&str> = if paper == INDEX {
            name = format!("{INDEX} of {} texts", self.index_lines().len());
            tail = String::new();
            body = self.index_lines().join("\n");
            body.split('\n').filter(|l| !l.is_empty()).collect()
        } else {
            let text = self.open_text(paper)?;
            name = text.id.clone();
            tail = format!(" ({})", text.licence);
            body = self.read(text)?;
            body[..body.len() - 1].split('\n').collect()
        };
        let total = lines.len() as i64;
        if first > total {
            return Err(format!(
                "{name} has {total} lines; first={first} is past its end"
            ));
        }
        let last = last.min(total);
        let mut out = String::new();
        let mut shown = first - 1;
        for line in &lines[(first - 1) as usize..last as usize] {
            // The first line's room is kept: 200 bytes hold any header.
            if (out.len() + line.len() + 1 + 200) as u64 > max {
                break;
            }
            out.push_str(line);
            out.push('\n');
            shown += 1;
        }
        if shown < first {
            // One paragraph is longer than a reply: show what fits of it, on
            // a character boundary. A quote from the part shown is still in
            // the text.
            let line = lines[(first - 1) as usize];
            let mut cut = (max as usize).saturating_sub(300).min(line.len());
            while !line.is_char_boundary(cut) {
                cut -= 1;
            }
            return Ok(format!(
                "{name} line {first} of {total}{tail}, cut: {cut} bytes of {}\n{}\n",
                line.len(),
                &line[..cut]
            ));
        }
        let more = if shown < last {
            format!(", cut at the reply's size: ask for line {} on", shown + 1)
        } else {
            String::new()
        };
        Ok(format!(
            "{name} lines {first}-{shown} of {total}{tail}{more}\n{out}"
        ))
    }
}

/// A statement the library let through: where its quote stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Citation {
    /// The text's id.
    pub text: String,
    /// SHA-256 of the text's bytes.
    pub sha256: Digest32,
    /// The quote's bytes in the text: `start .. end`.
    pub start: u64,
    pub end: u64,
    pub licence: String,
    pub url: String,
}

impl Citation {
    /// What `cite` answers for it, and what a receipt says of it.
    pub fn line(&self) -> String {
        format!(
            "cited {} sha256 {} bytes {}-{} licence {}\n",
            self.text, self.sha256, self.start, self.end, self.licence
        )
    }
}

/// The numbers of `text` as written: a run of ASCII digits, then any groups
/// of a comma and exactly three digits (dropped: `1,024` is `1024`), then at
/// most one full stop and digits. `3,4` is two numbers; `2401.00001v2` is
/// `2401.00001` and `2`.
pub fn numbers(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let digits = |from: usize| b[from..].iter().take_while(|c| c.is_ascii_digit()).count();
    let mut out = Vec::new();
    let mut at = 0;
    while at < b.len() {
        if !b[at].is_ascii_digit() {
            at += 1;
            continue;
        }
        let mut n = digits(at);
        let mut number = text[at..at + n].to_string();
        at += n;
        while at < b.len() && b[at] == b',' && digits(at + 1) == 3 {
            number.push_str(&text[at + 1..at + 4]);
            at += 4;
        }
        if at < b.len() && b[at] == b'.' {
            n = digits(at + 1);
            if n > 0 {
                number.push_str(&text[at..at + 1 + n]);
                at += 1 + n;
            }
        }
        out.push(number);
    }
    out
}

/// The check of one `cite` call. `Err` is the refusal the model is shown.
pub fn cite(lib: &Library, paper: &str, quote: &str, statement: &str) -> Result<Citation, String> {
    let text = lib.open_text(paper)?;
    if quote.len() < MIN_QUOTE || quote.len() > MAX_QUOTE {
        return Err(format!(
            "the quote is {} bytes; it must be {MIN_QUOTE} to {MAX_QUOTE}",
            quote.len()
        ));
    }
    if quote.chars().any(char::is_control) {
        return Err(
            "the quote holds a line break or a control character; quote from one line".to_string(),
        );
    }
    let said = statement.trim();
    if said.is_empty() || statement.len() > MAX_STATEMENT || statement != said {
        return Err(format!(
            "the statement must be 1 to {MAX_STATEMENT} bytes with no space at its ends"
        ));
    }
    if statement.chars().any(char::is_control) {
        return Err("the statement holds a line break or a control character".to_string());
    }
    let body = lib.read(text)?;
    let Some(start) = body.find(quote) else {
        return Err(format!(
            "the quote is not in {} byte for byte; copy it from the text as `{PAPER}` shows it",
            text.id
        ));
    };
    let in_quote = numbers(quote);
    if let Some(missing) = numbers(statement).iter().find(|n| !in_quote.contains(n)) {
        return Err(format!(
            "the statement says {missing}, which the quote does not; quote the words that give the number, or leave it out"
        ));
    }
    Ok(Citation {
        text: text.id.clone(),
        sha256: text.sha256,
        start: start as u64,
        end: (start + quote.len()) as u64,
        licence: text.licence.clone(),
        url: text.url.clone(),
    })
}

/// The identity of the tool `paper`.
pub fn paper_tool() -> ToolId {
    tool_id(PAPER.as_bytes(), PAPER_SCHEMA.as_bytes())
}

/// The identity of the tool `cite`.
pub fn cite_tool() -> ToolId {
    tool_id(CITE.as_bytes(), CITE_SCHEMA.as_bytes())
}

/// The transport of the two calls over one library.
pub struct PapersTransport {
    lib: Library,
}

impl PapersTransport {
    pub fn new(lib: Library) -> PapersTransport {
        PapersTransport { lib }
    }
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.papers: {what} ({detail})"))
}

/// The members of a call's arguments: the loop sends the one canonical JSON
/// object of a call it has already checked against the tool's parameters.
fn args(arguments: &[u8]) -> Result<om_json::Node, OmError> {
    om_json::parse(arguments).map_err(|e| refuse("the arguments are not JSON", e))
}

fn text_arg<'a>(node: &'a om_json::Node, name: &str) -> Result<&'a str, OmError> {
    node.get(name)
        .and_then(|m| m.value.as_str())
        .ok_or_else(|| refuse("an argument is missing or is not a string", name))
}

fn int_arg(node: &om_json::Node, name: &str) -> Result<i64, OmError> {
    node.get(name)
        .and_then(|m| m.value.as_i64())
        .ok_or_else(|| refuse("an argument is missing or is not an integer", name))
}

impl ToolTransport for PapersTransport {
    fn identity(&self) -> Digest32 {
        let mut bytes = PAPERS_SCHEME.as_bytes().to_vec();
        bytes.push(0);
        bytes.extend_from_slice(&self.lib.manifest().0);
        sha256(&bytes)
    }

    fn tools(&self) -> Vec<ToolId> {
        vec![paper_tool(), cite_tool()]
    }

    fn call(
        &mut self,
        tool: &ToolId,
        arguments: &[u8],
        limits: &CallLimits,
    ) -> Result<TransportReply, OmError> {
        let node = args(arguments)?;
        let answer = if *tool == paper_tool() {
            self.lib.show(
                text_arg(&node, "paper")?,
                int_arg(&node, "first")?,
                int_arg(&node, "last")?,
                limits.max_output_bytes.min(MAX_OUTPUT),
            )
        } else if *tool == cite_tool() {
            cite(
                &self.lib,
                text_arg(&node, "paper")?,
                text_arg(&node, "quote")?,
                text_arg(&node, "statement")?,
            )
            .map(|c| c.line())
        } else {
            return Err(refuse("the library has no such tool", tool.name));
        };
        Ok(match answer {
            Ok(text) if text.len() as u64 > limits.max_output_bytes => TransportReply::OutputLimit,
            Ok(text) => TransportReply::Returned(text.into_bytes()),
            Err(why) => TransportReply::Failed(format!("refused: {why}\n").into_bytes()),
        })
    }
}

fn param(name: &str, ty: ParamType, about: &str) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: about.as_bytes().to_vec(),
        required: true,
        default: None,
        format: None,
    }
}

/// What a run's library adds to its plan and its engine.
pub struct Offered {
    pub decls: Vec<ToolDecl>,
    pub grants: Vec<Capability>,
    pub executor: ToolExecutor<PapersTransport>,
    /// The manifest's digest, for the run's record.
    pub manifest: Digest32,
}

/// The identity of the executor a plan grants for the library `lib`.
pub fn executor_identity(lib: &Library) -> Result<Digest32, String> {
    ToolExecutor::new(PapersTransport::new(lib.clone()))
        .map(|e| e.identity())
        .map_err(|e| e.to_string())
}

/// Offers `paper` and `cite` over `lib`, each granted `max_calls` calls.
pub fn offer(lib: Library, max_calls: u32) -> Result<Offered, String> {
    let manifest = lib.manifest();
    let executor = ToolExecutor::new(PapersTransport::new(lib)).map_err(|e| e.to_string())?;
    let line = |name: &str, about: &str| {
        param(
            name,
            ParamType::Int {
                lo: 1,
                hi: MAX_LINE,
            },
            about,
        )
    };
    let text = |name: &str, max: usize, about: &str| {
        param(
            name,
            ParamType::Str {
                max_bytes: max as u32,
            },
            about,
        )
    };
    let first = line("first", "The first line wanted, counted from 1.");
    let last = line(
        "last",
        "The last line wanted. Past the end means to the end.",
    );
    let decl = |name: &str, about: &str, params: Vec<ParamDecl>, id: ToolId| ToolDecl {
        offer: ToolOffer {
            name: name.as_bytes().to_vec(),
            description: about.as_bytes().to_vec(),
            params,
        },
        target: ToolTarget::Tool(id),
    };
    let grant = |tool: ToolId| Capability {
        executor: executor.identity(),
        tool,
        max_calls,
        max_wall_millis: WALL_MILLIS,
        max_output_bytes: MAX_OUTPUT,
    };
    Ok(Offered {
        decls: vec![
            decl(
                PAPER,
                PAPER_ABOUT,
                vec![
                    first,
                    last,
                    text("paper", MAX_ID, "A text's id, or `index`."),
                ],
                paper_tool(),
            ),
            decl(
                CITE,
                CITE_ABOUT,
                vec![
                    text("paper", MAX_ID, "The id of the text quoted."),
                    text(
                        "quote",
                        MAX_QUOTE,
                        "Bytes of one line of the text, as they stand.",
                    ),
                    text(
                        "statement",
                        MAX_STATEMENT,
                        "One sentence the quote supports.",
                    ),
                ],
                cite_tool(),
            ),
        ],
        grants: vec![grant(paper_tool()), grant(cite_tool())],
        executor,
        manifest,
    })
}

/// What the system message says of the two tools.
pub const SYSTEM: &str = "A pinned library of papers is open to you through two tools. `paper` shows lines of a text (start with paper \"index\"). `cite` records a statement of yours with the exact words of the text that support it: quote first, from what `paper` showed, then say only what the quote says. A refused `cite` records nothing; read the reason and correct the call.";

/// The file of a run folder that names its library.
pub const FILE_RUN_PAPERS: &str = "papers.txt";
const RUN_FIRST_LINE: &str = "om-run-papers 1";

/// Writes `RUN/papers.txt`: where the library is and which manifest it had.
pub fn write_run_file(run_dir: &Path, lib_dir: &Path, manifest: Digest32) -> Result<(), String> {
    let dir = std::fs::canonicalize(lib_dir)
        .map_err(|e| format!("{} cannot be resolved ({e})", lib_dir.display()))?;
    let dir = dir
        .to_str()
        .filter(|d| !d.contains('\n'))
        .ok_or_else(|| format!("{} is not a UTF-8 path of one line", dir.display()))?;
    let path = run_dir.join(FILE_RUN_PAPERS);
    std::fs::write(
        &path,
        format!("{RUN_FIRST_LINE}\ndir {dir}\nmanifest {manifest}\n"),
    )
    .map_err(|e| format!("{} cannot be written ({e})", path.display()))
}

/// Reads `RUN/papers.txt`: the library's directory and manifest digest, or
/// none when the run had no library.
pub fn read_run_file(run_dir: &Path) -> Result<Option<(PathBuf, Digest32)>, String> {
    let path = run_dir.join(FILE_RUN_PAPERS);
    let text = match std::fs::read(&path) {
        Ok(b) => String::from_utf8(b).map_err(|_| format!("{} is not UTF-8", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{} cannot be read ({e})", path.display())),
    };
    let bad = |why: &str| format!("{} is not a run's papers file: {why}", path.display());
    let mut lines = text.split('\n');
    if lines.next() != Some(RUN_FIRST_LINE) {
        return Err(bad("the first line is not \"om-run-papers 1\""));
    }
    let dir = lines
        .next()
        .and_then(|l| l.strip_prefix("dir "))
        .filter(|d| !d.is_empty())
        .ok_or_else(|| bad("no dir line"))?;
    let manifest = lines
        .next()
        .and_then(|l| l.strip_prefix("manifest "))
        .and_then(om_ir::digest::unhex::<32>)
        .map(Digest32)
        .ok_or_else(|| bad("no manifest line of 64 hex digits"))?;
    if lines.next() != Some("") || lines.next().is_some() {
        return Err(bad("bytes after the manifest line"));
    }
    Ok(Some((PathBuf::from(dir), manifest)))
}

/// Opens the library a run names and refuses one whose manifest has changed
/// since: what is cited is checked against the texts the run could read.
pub fn open_for_run(run_dir: &Path) -> Result<Option<Library>, String> {
    let Some((dir, manifest)) = read_run_file(run_dir)? else {
        return Ok(None);
    };
    let lib = Library::open(&dir)?;
    if lib.manifest() != manifest {
        return Err(format!(
            "the library {} has the manifest {}, the run was given {manifest}",
            dir.display(),
            lib.manifest()
        ));
    }
    Ok(Some(lib))
}

const USAGE: &str = "usage: om-loop papers check --dir DIR";

/// `om-loop papers check --dir DIR`: opens the library, reads every text
/// and holds it to the manifest. Prints the manifest's digest and the
/// counts, held-out papers apart.
pub fn papers_command(rest: &[String]) -> std::process::ExitCode {
    let check = || -> Result<String, String> {
        let [verb, flag, dir] = rest else {
            return Err(USAGE.to_string());
        };
        if verb != "check" || flag != "--dir" {
            return Err(USAGE.to_string());
        }
        let lib = Library::open(Path::new(dir))?;
        let (texts, bytes) = lib.check_all()?;
        let full = lib
            .texts()
            .iter()
            .filter(|t| t.id.ends_with("/full"))
            .count();
        let papers: BTreeSet<&str> = lib.texts().iter().map(Text::paper).collect();
        Ok(format!(
            "manifest {}\npapers {} held-out {}\ntexts {texts} full {full} bytes {bytes}",
            lib.manifest(),
            papers.len(),
            lib.held_out.len()
        ))
    };
    match check() {
        Ok(said) => {
            println!("{said}");
            std::process::ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-loop papers: {why}");
            std::process::ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    const ABSTRACT: &str = "We study rotary position codes in attention and measure them on 3 tasks.\nOn the long-range task the error falls from 12.5 to 9.1 percent with 1,024 positions.\n";
    const FULL: &str = "Section one. The method keeps a fixed-size state of 64 values per head, which no softmax needs.\n";

    static NEXT: AtomicU32 = AtomicU32::new(0);

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Temp {
            let dir = std::env::temp_dir().join(format!(
                "om-papers-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::SeqCst)
            ));
            std::fs::create_dir_all(dir.join(DIR_TEXTS)).unwrap();
            Temp(dir)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn put(dir: &Path, body: &str) -> (Digest32, usize, usize) {
        let digest = sha256(body.as_bytes());
        std::fs::write(dir.join(DIR_TEXTS).join(format!("{digest}.txt")), body).unwrap();
        (digest, body.len(), body.matches('\n').count())
    }

    /// A library of two papers: `a` with an abstract and a CC BY full text,
    /// `b` held out. `full_licence` is the licence line of a's full text.
    fn library(full_licence: &str) -> (Temp, Result<Library, String>) {
        let t = Temp::new();
        let (a, al, an) = put(&t.0, ABSTRACT);
        let (f, fl, fn_) = put(&t.0, FULL);
        let manifest = format!(
            "{FIRST_LINE}\n\
             text arxiv:2401.00001v2/abstract {a} {al} {an} CC0-1.0 https://arxiv.org/abs/2401.00001v2\n\
             text arxiv:2401.00001v2/full {f} {fl} {fn_} {full_licence} https://arxiv.org/abs/2401.00001v2\n\
             text arxiv:2402.00002v1/abstract {a} {al} {an} CC0-1.0 https://arxiv.org/abs/2402.00002v1\n\
             title arxiv:2401.00001v2 Rotary codes, measured\n\
             held-out arxiv:2402.00002v1\n"
        );
        std::fs::write(t.0.join(FILE_MANIFEST), manifest).unwrap();
        let lib = Library::open(&t.0);
        (t, lib)
    }

    const A: &str = "arxiv:2401.00001v2/abstract";
    const QUOTE: &str = "the error falls from 12.5 to 9.1 percent with 1,024 positions";

    #[test]
    fn a_quote_in_the_text_is_cited_at_its_bytes() {
        let (_t, lib) = library("CC-BY-4.0");
        let lib = lib.unwrap();
        let c = cite(
            &lib,
            A,
            QUOTE,
            "Error drops to 9.1 percent at 1024 positions.",
        )
        .unwrap();
        let at = ABSTRACT.find(QUOTE).unwrap() as u64;
        assert_eq!((c.start, c.end), (at, at + QUOTE.len() as u64));
        assert_eq!(c.sha256, sha256(ABSTRACT.as_bytes()));
        assert_eq!(
            c.line(),
            format!(
                "cited {A} sha256 {} bytes {}-{} licence CC0-1.0\n",
                c.sha256, c.start, c.end
            )
        );
    }

    #[test]
    fn a_quote_that_is_not_there_and_a_number_that_is_not_quoted_are_refused() {
        let (_t, lib) = library("CC-BY-4.0");
        let lib = lib.unwrap();
        let near = QUOTE.replace("12.5", "12.4");
        let e = cite(&lib, A, &near, "The error falls.").unwrap_err();
        assert!(
            e.contains("not in arxiv:2401.00001v2/abstract byte for byte"),
            "{e}"
        );
        let e = cite(&lib, A, QUOTE, "The error falls to 9.2 percent.").unwrap_err();
        assert!(
            e.starts_with("the statement says 9.2, which the quote does not"),
            "{e}"
        );
        let e = cite(&lib, A, "error falls", "The error falls.").unwrap_err();
        assert!(e.starts_with("the quote is 11 bytes"), "{e}");
        // A quote across two lines is not a quote from one line.
        let two = "measure them on 3 tasks.\nOn the long-range task the error falls";
        let e = cite(&lib, A, two, "It is measured.").unwrap_err();
        assert!(e.contains("quote from one line"), "{e}");
        let e = cite(&lib, A, QUOTE, " The error falls.").unwrap_err();
        assert!(e.contains("no space at its ends"), "{e}");
    }

    #[test]
    fn a_held_out_paper_and_an_unknown_id_are_refused_by_both_calls() {
        let (_t, lib) = library("CC-BY-4.0");
        let lib = lib.unwrap();
        let held = "arxiv:2402.00002v1/abstract";
        assert!(cite(&lib, held, QUOTE, "The error falls.")
            .unwrap_err()
            .contains("held out"));
        assert!(lib
            .show(held, 1, 2, MAX_OUTPUT)
            .unwrap_err()
            .contains("held out"));
        assert!(lib
            .show("arxiv:9999.00000v1/abstract", 1, 2, MAX_OUTPUT)
            .unwrap_err()
            .contains("no text has the id"));
        // The index does not list it either.
        let index = lib.show(INDEX, 1, 100, MAX_OUTPUT).unwrap();
        assert!(
            index.starts_with("index of 2 texts lines 1-2 of 2\n"),
            "{index}"
        );
        assert!(!index.contains("2402.00002"), "{index}");
        assert!(index.contains("| Rotary codes, measured\n"), "{index}");
    }

    #[test]
    fn a_full_text_needs_a_licence_that_allows_it() {
        for refused in [
            "CC-BY-NC-4.0",
            "CC-BY-SA-4.0",
            "CC-BY-ND-4.0",
            "arXiv-1.0",
            "CC-BY-",
        ] {
            let (_t, lib) = library(refused);
            let e = lib.unwrap_err();
            assert!(
                e.contains("a full text under a licence that is not CC0 or CC BY"),
                "{e}"
            );
        }
        for allowed in ["CC-BY-4.0", "CC-BY-3.0", "CC0-1.0"] {
            let (_t, lib) = library(allowed);
            lib.unwrap();
        }
    }

    #[test]
    fn a_changed_text_is_refused_not_read() {
        let (t, lib) = library("CC-BY-4.0");
        let lib = lib.unwrap();
        assert_eq!(lib.check_all().unwrap().0, 3);
        let text = lib.text(A).unwrap();
        let path = t.0.join(DIR_TEXTS).join(format!("{}.txt", text.sha256));
        std::fs::write(&path, ABSTRACT.replace("12.5", "12.4")).unwrap();
        let e = cite(&lib, A, QUOTE, "The error falls.").unwrap_err();
        assert!(e.contains("is not the manifest's: its SHA-256 is"), "{e}");
        assert!(lib.show(A, 1, 1, MAX_OUTPUT).is_err());
    }

    #[test]
    fn lines_are_shown_as_they_stand_and_cut_at_whole_lines() {
        let (_t, lib) = library("CC-BY-4.0");
        let lib = lib.unwrap();
        let all = lib.show(A, 1, 99, MAX_OUTPUT).unwrap();
        assert_eq!(all, format!("{A} lines 1-2 of 2 (CC0-1.0)\n{ABSTRACT}"));
        let second = lib.show(A, 2, 2, MAX_OUTPUT).unwrap();
        assert!(second.starts_with(&format!("{A} lines 2-2 of 2 (CC0-1.0)\nOn the long")));
        // Room for the first line only: the reply says where to go on.
        let one = lib.show(A, 1, 2, 300).unwrap();
        assert!(
            one.starts_with(&format!(
                "{A} lines 1-1 of 2 (CC0-1.0), cut at the reply's size: ask for line 2 on\n"
            )),
            "{one}"
        );
        assert!(lib
            .show(A, 3, 3, MAX_OUTPUT)
            .unwrap_err()
            .contains("past its end"));
        assert!(lib.show(A, 2, 1, MAX_OUTPUT).is_err());
    }

    #[test]
    fn numbers_are_read_as_written() {
        assert_eq!(
            numbers("from 12.5 to 9.1 with 1,024"),
            ["12.5", "9.1", "1024"]
        );
        assert_eq!(
            numbers("layers 3,4 and 2401.00001v2."),
            ["3", "4", "2401.00001", "2"]
        );
        assert_eq!(numbers("1,000,000 steps, 0.50"), ["1000000", "0.50"]);
        assert_eq!(numbers("none"), Vec::<String>::new());
    }

    #[test]
    fn the_transport_answers_the_loop_s_canonical_arguments() {
        let (_t, lib) = library("CC-BY-4.0");
        let lib = lib.unwrap();
        let offered = offer(lib.clone(), 8).unwrap();
        assert_eq!(
            offered.executor.identity(),
            executor_identity(&lib).unwrap()
        );
        assert_eq!(offered.grants.len(), 2);
        let mut t = PapersTransport::new(lib);
        let limits = CallLimits {
            wall_millis: WALL_MILLIS,
            max_output_bytes: MAX_OUTPUT,
        };
        let json = format!(
            "{{\"paper\":\"{A}\",\"quote\":\"{QUOTE}\",\"statement\":\"The error falls to 9.1 percent.\"}}"
        );
        let TransportReply::Returned(out) = t.call(&cite_tool(), json.as_bytes(), &limits).unwrap()
        else {
            panic!("the call was not answered");
        };
        assert!(out.starts_with(b"cited arxiv:2401.00001v2/abstract sha256 "));
        let bad = json.replace("9.1 percent.", "8.0 percent.");
        let TransportReply::Failed(out) = t.call(&cite_tool(), bad.as_bytes(), &limits).unwrap()
        else {
            panic!("a number the quote lacks was not refused");
        };
        assert!(out.starts_with(b"refused: the statement says 8.0"));
        let shown = t
            .call(
                &paper_tool(),
                b"{\"first\":1,\"last\":1,\"paper\":\"index\"}",
                &limits,
            )
            .unwrap();
        assert!(matches!(shown, TransportReply::Returned(_)));
    }

    #[test]
    fn a_run_names_its_library_and_a_changed_manifest_is_refused() {
        let (t, lib) = library("CC-BY-4.0");
        let lib = lib.unwrap();
        let run = Temp::new();
        assert!(open_for_run(&run.0).unwrap().is_none());
        write_run_file(&run.0, &t.0, lib.manifest()).unwrap();
        assert_eq!(
            open_for_run(&run.0).unwrap().unwrap().manifest(),
            lib.manifest()
        );
        let path = t.0.join(FILE_MANIFEST);
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace("Rotary codes", "Rotary code")).unwrap();
        let e = open_for_run(&run.0).unwrap_err();
        assert!(e.contains("the run was given"), "{e}");
    }
}
