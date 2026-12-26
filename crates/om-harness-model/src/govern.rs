//! `om-loop govern` (packet GOVERN-1, ONE_MIND.md §8.4.36): governed work.
//! The owner's audit of 2026-12-23, Priority 2: predictions recorded and
//! frozen before a run, a challenge by someone who did not build the work,
//! no self-approval, and the reviewer's findings and their disposition in
//! the evidence chain. This module makes those acceptance conditions a
//! record the harness checks, separate from "the child finished and its
//! verifier passed".
//!
//! ```text
//! om-loop govern check --root DIR ID
//! om-loop dispatch ... --prereg ID --prereg-root DIR --author NAME
//! om-loop govern show OUT
//! om-loop govern review OUT FILE
//! om-loop govern integrate OUT --into DIR
//! om-loop govern rollback OUT FILE --into DIR
//! om-loop govern verify OUT [--root DIR]
//! ```
//!
//! `show` prints each slice's handback beside its contract and the points
//! an accept has to rule on. After `review` and `integrate` the dispatch's
//! report is compiled again ([`crate::aggregate::after_govern`]).
//!
//! # The four stages
//!
//! 1. **Predict.** A governed dispatch names a preregistration block of
//!    ONE_MIND.md (`<!-- PREREG:ID:BEGIN -->` .. `END`) that has a line in
//!    `preregistrations.freeze` whose SHA-256 is the block's, and whose
//!    text has the governed shape ([`parse_governed_block`]): a
//!    `**Design.**` paragraph and a `**Predictions.**` table with a
//!    `Falsified if` column. A dispatch whose block is missing, not frozen,
//!    changed since it was frozen, or not of that shape is refused before
//!    anything is written. Otherwise the first entry of OUT/govern's record
//!    (the claim) is written before any copy or child: the block's digest,
//!    each prediction's row digest, the author, the children's models and
//!    slice agents, and the digest of the contract each slice is issued
//!    (packet GOVERN-2, [`crate::handback`]).
//! 2. **Build.** The dispatch runs; each child's `finish` is its handback.
//!    The dispatch's head and outcome, every handback taken, the points they
//!    leave to rule on and the bounds that go on are the record's second
//!    entry.
//! 3. **Challenge.** `govern review` takes a review file written by the
//!    challenger ([`parse_review`]): a verdict, one outcome per prediction,
//!    at least one attempt to break the work, and findings with their
//!    disposition, and a ruling on points (`settled` or `open`), each line
//!    citing an evidence file. The reviewer may not
//!    be an author: not the dispatch's `--author`, not a slice agent
//!    (`slice:NAME`), and its model may not be a model the template gave
//!    the children. An `accept` needs every prediction decided (held or
//!    failed, not untested), an attempt, no blocking finding left open,
//!    every point ruled settled, and a dispatch that merged. The review file
//!    and every evidence file are
//!    copied into OUT/govern by content digest and bound in the entry.
//! 4. **Integrate.** `govern integrate` is the only path from OUT/merged
//!    into a workspace: it needs the latest review to be an independent
//!    `accept` of the recorded dispatch head, and the live directory to be
//!    the dispatch's base. It writes an `integrating` entry, applies the
//!    merge (the files that differ, the files removed), checks the live
//!    manifest is the merged one, and writes `integrated`. Killed between
//!    the two, a second call finds the intent and finishes it. The
//!    `integrated` entry names the bounds that go on.
//! 5. **Roll back** (packet DEC-2). `govern rollback OUT FILE --into DIR`
//!    undoes an integration. FILE says who (`by`), why in one word
//!    (`cause`: regression, finding, owner or other) and cites an evidence
//!    file; both are copied in by digest. DIR must still be the integrated
//!    tree, or nothing is written. A `rolling-back` entry, the base written
//!    back from OUT/base, the base checked, and a `rolled-back` entry;
//!    killed between, a second call finishes it. It ends the record: work
//!    rolled back is dispatched again, not integrated again.
//!
//! # The record
//!
//! `govern/govern.record`, `govern/govern.head`, in the dispatch record's
//! layout with its own header and domain:
//!
//! ```text
//! record = "om-govern record v2" LF entry+
//! entry  = "entry " n " " prev-hex " " len LF body LF
//! digest = SHA-256("om-govern-entry-v2" 0 n:u32le prev:32 len:u32le body)
//! ```
//!
//! A `v1` record (packet GOVERN-1, no contracts) is refused by name.
//!
//! Each write replaces the file through a synced temporary file and a
//! rename, and syncs the directory. An entry is written into the record
//! first and named by the head after it, so a run stopped between the two
//! leaves a whole record whose head names the entry before the last. That
//! state is read as what it is: `govern verify` says it, and the next
//! `review`, `integrate` or `rollback` sets the head right, whether it goes
//! on or refuses (no entry follows a `rolled-back` one, so the next entry
//! alone would not do it). A head that names anything else is refused.
//! `govern verify` proves the chain, the
//! stored block and its shape, the dispatch (the whole of `dispatch
//! verify`) against the recorded head, every handback again from the trees
//! against its stored contract, every stored review and evidence file by
//! digest, the review rules again, and an integration's digests; with
//! `--root`, that the block is still frozen there with the same digest. A
//! record that ends at its claim is reported as a dispatch not finished.
//!
//! # The frontier, read 2026-12-23, and what is taken
//!
//! - GitHub protected branches, "Require approval of the most recent
//!   reviewable push"
//!   (<https://docs.github.com/en/enterprise-server@3.20/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches>):
//!   the last push must be approved by someone other than its pusher, and a
//!   merge commit pushed by hand is refused unless it is exactly the
//!   reviewed merge. Taken: the approver is not an author, and integration
//!   writes exactly the reviewed merge (the head the review names) or
//!   nothing.
//! - Separation of duties (NIST SP 800-53 control AC-5) and registered
//!   reports (predictions and analysis fixed before the data): taken as the
//!   two other halves, the challenge authority apart from the builder, and
//!   predictions frozen by digest before the run.
//!
//! Left out, and stated: identities are declared names, not
//! authenticated (no keys). The record makes a self-approval visible and
//! refuses the declared one; it cannot stop an author who lies about its
//! name. A review's evidence is checked to exist and to be bound by
//! digest, not to prove what it says.
//!
//! Provenance: written in this repository (packet GOVERN-1, 2026-12-23).
//! No code from other repositories.

use crate::dispatch::{digest_from_hex, entry_digest_in, landing, parse_template, Landing};
use crate::handback::{self, HeldTree, Next, Point, Taken};
use om_contract::{is_a_reason, Answer, Contract};
use om_harness::agent::slice::Decomposition;
use om_harness::sha256;
use om_ir::digest::Digest32;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The first line of a governed record.
pub const RECORD_HEADER: &str = "om-govern record v2";
/// The first line of a record of packet GOVERN-1, which binds no contract:
/// refused by name (packet GOVERN-2).
const RECORD_HEADER_V1: &str = "om-govern record v1";
const ENTRY_DOMAIN: &[u8] = b"om-govern-entry-v2";
/// The first line of a review file.
pub const REVIEW_HEADER: &str = "om-govern review v1";
/// The directory under a dispatch's OUT.
pub const DIR: &str = "govern";
/// At most this many predictions in one block.
pub const MAX_PREDICTIONS: usize = 64;
/// A review file and each evidence file are at most this many bytes.
pub const MAX_FILE: u64 = 16 << 20;

// ---------------------------------------------------------------- the block

/// One row of a governed block's prediction table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prediction {
    pub id: String,
    pub prediction: String,
    pub falsified_if: String,
}

impl Prediction {
    /// The digest a claim binds: id, prediction and falsifier, each with
    /// its length.
    pub fn digest(&self) -> Digest32 {
        let mut b = Vec::new();
        for f in [&self.id, &self.prediction, &self.falsified_if] {
            b.extend_from_slice(&(f.len() as u32).to_le_bytes());
            b.extend_from_slice(f.as_bytes());
        }
        sha256(&b)
    }
}

/// What a governed block says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Governed {
    pub design: String,
    pub predictions: Vec<Prediction>,
}

fn cells(line: &str) -> Option<Vec<String>> {
    let t = line.trim();
    let inner = t.strip_prefix('|')?.strip_suffix('|')?;
    Some(inner.split('|').map(|c| c.trim().to_string()).collect())
}

fn prediction_id(id: &str) -> bool {
    let Some(n) = id.strip_prefix('P') else {
        return false;
    };
    (1..=3).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_digit()) && !n.starts_with('0')
}

/// The governed shape of a preregistration block (ONE_MIND.md §8.4.36):
/// a line that starts `**Design.** ` followed by text; a line
/// `**Predictions.**`; then, after blank lines only, the table
///
/// ```text
/// | Id | Prediction | Falsified if |
/// |---|---|---|
/// | P1 | ... | ... |
/// ```
///
/// with 1 to 64 rows, ids `P1`, `P2`, ... (no leading zero, each once) and
/// no empty cell. The table ends at the first line that is not a row. Every
/// refusal names what is missing.
pub fn parse_governed_block(block: &str) -> Result<Governed, String> {
    let lines: Vec<&str> = block.lines().collect();
    let design = lines
        .iter()
        .filter_map(|l| l.strip_prefix("**Design.**"))
        .collect::<Vec<_>>();
    let design = match design.as_slice() {
        [d] if !d.trim().is_empty() => d.trim().to_string(),
        [_] => return Err("the block's **Design.** line has no text".to_string()),
        [] => return Err("the block has no line starting **Design.**".to_string()),
        _ => return Err("the block has two **Design.** lines".to_string()),
    };
    let heads: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.trim() == "**Predictions.**")
        .map(|(i, _)| i)
        .collect();
    let at = match heads.as_slice() {
        [i] => *i,
        [] => return Err("the block has no **Predictions.** line".to_string()),
        _ => return Err("the block has two **Predictions.** lines".to_string()),
    };
    let mut rest = lines[at + 1..].iter().skip_while(|l| l.trim().is_empty());
    let header = rest.next().and_then(|l| cells(l));
    if header.as_deref()
        != Some(&[
            "Id".to_string(),
            "Prediction".to_string(),
            "Falsified if".to_string(),
        ])
    {
        return Err(
            "the **Predictions.** table must start `| Id | Prediction | Falsified if |`"
                .to_string(),
        );
    }
    let rule = rest.next().and_then(|l| cells(l));
    let ruled = rule.as_ref().is_some_and(|c| {
        c.len() == 3
            && c.iter().all(|x| {
                !x.is_empty() && x.bytes().all(|b| matches!(b, b'-' | b':')) && x.contains('-')
            })
    });
    if !ruled {
        return Err("the **Predictions.** table has no `|---|---|---|` line".to_string());
    }
    let mut predictions: Vec<Prediction> = Vec::new();
    for line in rest {
        let Some(c) = cells(line) else { break };
        let [id, prediction, falsified_if] = c.as_slice() else {
            return Err(format!(
                "the prediction row {line:?} does not have three cells"
            ));
        };
        if !prediction_id(id) {
            return Err(format!(
                "the prediction id {id:?} is not P followed by 1 to 3 digits"
            ));
        }
        if predictions.iter().any(|p| &p.id == id) {
            return Err(format!("the prediction {id} is listed twice"));
        }
        if prediction.is_empty() {
            return Err(format!("the prediction {id} has no text"));
        }
        if falsified_if.is_empty() {
            return Err(format!("the prediction {id} says nothing would falsify it"));
        }
        predictions.push(Prediction {
            id: id.clone(),
            prediction: prediction.clone(),
            falsified_if: falsified_if.clone(),
        });
    }
    if predictions.is_empty() {
        return Err("the **Predictions.** table has no row".to_string());
    }
    if predictions.len() > MAX_PREDICTIONS {
        return Err(format!(
            "the block has {} predictions, more than {MAX_PREDICTIONS}",
            predictions.len()
        ));
    }
    Ok(Governed {
        design,
        predictions,
    })
}

/// The block of `id` in `root`'s ONE_MIND.md, checked: frozen in
/// `root`'s preregistrations.freeze with the block's digest, and of the
/// governed shape. Returns the block's bytes and what it says. This checks
/// the files as they stand; the freeze commit and the history of the
/// freeze file are `om-freeze verify`'s (the repository's gate).
pub fn frozen_block(root: &Path, id: &str) -> Result<(String, Governed), String> {
    let doc = fs::read_to_string(root.join(om_prereg::DOCUMENT)).map_err(|e| {
        format!(
            "cannot read {}: {e}",
            root.join(om_prereg::DOCUMENT).display()
        )
    })?;
    let freeze = fs::read_to_string(root.join(om_prereg::FREEZE_FILE)).map_err(|e| {
        format!(
            "cannot read {}: {e}",
            root.join(om_prereg::FREEZE_FILE).display()
        )
    })?;
    let entries = om_prereg::parse_freeze(&freeze)?;
    let block = om_prereg::block(&doc, id)?;
    let Some(entry) = entries.iter().find(|e| e.id == id) else {
        return Err(format!(
            "the preregistration {id} is not frozen: {} has no line for it; freeze it before the run",
            om_prereg::FREEZE_FILE
        ));
    };
    let got = sha256(block.as_bytes()).to_string();
    if got != entry.sha256 {
        return Err(format!(
            "the preregistration {id} changed after it was frozen: recorded {} now {got}",
            entry.sha256
        ));
    }
    let governed =
        parse_governed_block(block).map_err(|e| format!("the preregistration {id}: {e}"))?;
    Ok((block.to_string(), governed))
}

// ---------------------------------------------------------------- names

fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@' | b':'))
}

pub(crate) fn check_name(what: &str, name: &str) -> Result<(), String> {
    if valid_name(name) {
        Ok(())
    } else {
        Err(format!(
            "{what} {name:?} is not 1 to 64 bytes of [A-Za-z0-9._@:-]"
        ))
    }
}

// ---------------------------------------------------------------- the record

/// The record's text and head from its bodies (public so a test can forge
/// a record whole, which only the checks behind the chain can refuse).
pub fn record_text(bodies: &[String]) -> (String, Digest32) {
    record_text_in(RECORD_HEADER, ENTRY_DOMAIN, bodies)
}

/// Reads a governed record and proves its chain.
pub fn parse_record(text: &[u8]) -> Result<(Vec<String>, Digest32), String> {
    if text.starts_with(format!("{RECORD_HEADER_V1}\n").as_bytes()) {
        return Err(format!(
            "the governed record is `{RECORD_HEADER_V1}`, from before packet GOVERN-2: its subagents were given no contract and handed nothing back, so nobody answered for what the work touches; dispatch it again, and this program issues the contracts"
        ));
    }
    parse_record_in(RECORD_HEADER, ENTRY_DOMAIN, "the governed record", text)
}

/// A record of this layout under its own header line and digest domain
/// (`om-loop kit` keeps its ledger in it too).
pub(crate) fn record_text_in(header: &str, domain: &[u8], bodies: &[String]) -> (String, Digest32) {
    let mut text = format!("{header}\n");
    let mut prev = Digest32([0; 32]);
    for (i, body) in bodies.iter().enumerate() {
        let n = i as u32 + 1;
        text.push_str(&format!("entry {n} {prev} {}\n{body}\n", body.len()));
        prev = entry_digest_in(domain, n, prev, body.as_bytes());
    }
    (text, prev)
}

/// Reads a record of this layout and proves its chain; `what` names it in
/// a refusal.
pub(crate) fn parse_record_in(
    header: &str,
    domain: &[u8],
    what: &str,
    text: &[u8],
) -> Result<(Vec<String>, Digest32), String> {
    let fault = |why: &str, at: usize| format!("{what}: {why} (offset={at})");
    let header = format!("{header}\n");
    if !text.starts_with(header.as_bytes()) {
        return Err(fault("it does not begin with its header line", 0));
    }
    let mut at = header.len();
    let mut prev = Digest32([0; 32]);
    let mut bodies = Vec::new();
    while at < text.len() {
        let n = bodies.len() as u32 + 1;
        let Some(len) = text[at..].iter().position(|b| *b == b'\n') else {
            return Err(fault("an entry line does not end in a line feed", at));
        };
        let line = std::str::from_utf8(&text[at..at + len])
            .map_err(|_| fault("an entry line is not UTF-8", at))?;
        let parts: Vec<&str> = line.split(' ').collect();
        let ["entry", k, p, l] = parts.as_slice() else {
            return Err(fault("a line is not `entry N PREV LEN`", at));
        };
        if *k != n.to_string() {
            return Err(fault(&format!("entry {n} is not numbered {n}"), at));
        }
        if digest_from_hex(p) != Some(prev) {
            return Err(fault(
                &format!("entry {n} does not name the digest of the entry before it"),
                at,
            ));
        }
        let Ok(l) = l.parse::<usize>() else {
            return Err(fault(&format!("entry {n}'s length is not a decimal"), at));
        };
        let start = at + len + 1;
        let end = start.saturating_add(l);
        if end >= text.len() || text[end] != b'\n' {
            return Err(fault(
                &format!("entry {n}'s body is cut short or not followed by a line feed"),
                start,
            ));
        }
        let body = std::str::from_utf8(&text[start..end])
            .map_err(|_| fault(&format!("entry {n}'s body is not UTF-8"), start))?;
        prev = entry_digest_in(domain, n, prev, body.as_bytes());
        bodies.push(body.to_string());
        at = end + 1;
    }
    if bodies.is_empty() {
        return Err(fault("it holds no entry", at));
    }
    Ok((bodies, prev))
}

/// What the head file beside a record says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeadFile {
    /// It names the record's last entry.
    Last,
    /// It names the entry before the last, or is missing beside a first
    /// entry: what a run stopped after the record and before the head
    /// leaves.
    Behind,
}

/// The line `verify` adds when the head file is [`HeadFile::Behind`].
pub(crate) const HEAD_BEHIND: &str =
    "the head file is one entry behind the record: a command was stopped between the two";

/// The head file beside a record of this layout, if it is one its writer
/// leaves (`head` is the digest of the record's last entry). Nothing is
/// hidden by reading a [`HeadFile::Behind`]: the entry is whole and chained,
/// and whoever can write one can write the head.
pub(crate) fn head_file(
    domain: &[u8],
    bodies: &[String],
    head: Digest32,
    file: &Path,
) -> std::io::Result<Option<HeadFile>> {
    let before = &bodies[..bodies.len().saturating_sub(1)];
    let text = match fs::read_to_string(file) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && before.is_empty() => {
            return Ok(Some(HeadFile::Behind))
        }
        read => read?,
    };
    let named = digest_from_hex(text.trim());
    Ok(if named == Some(head) {
        Some(HeadFile::Last)
    } else if !before.is_empty() && named == Some(record_text_in("", domain, before).1) {
        Some(HeadFile::Behind)
    } else {
        None
    })
}

/// Writes `bytes` to `path` through a synced temporary file and a rename,
/// then syncs the directory.
pub(crate) fn write_durable(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let dir = path
        .parent()
        .ok_or_else(|| format!("{} has no directory", path.display()))?;
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let name = path
        .file_name()
        .ok_or_else(|| format!("{} has no file name", path.display()))?;
    let tmp = dir.join(format!(".tmp-{}", name.to_string_lossy()));
    let mut f =
        fs::File::create(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    f.write_all(bytes)
        .and_then(|()| f.sync_all())
        .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("cannot rename onto {}: {e}", path.display()))?;
    fs::File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|e| format!("cannot sync {}: {e}", dir.display()))
}

fn gdir(out: &Path) -> PathBuf {
    out.join(DIR)
}

pub(crate) fn read_bodies(out: &Path) -> Result<Vec<String>, String> {
    read_record(out).map(|(bodies, _, _)| bodies)
}

/// The entries for a command that may write: a head file one entry behind is
/// set right first, so it is right also when the command then refuses.
fn read_to_write(out: &Path) -> Result<Vec<String>, String> {
    let (bodies, head, file) = read_record(out)?;
    if file == HeadFile::Behind {
        write_durable(
            &gdir(out).join("govern.head"),
            format!("{head}\n").as_bytes(),
        )?;
    }
    Ok(bodies)
}

/// The entries, the last one's digest, and what the head file says.
fn read_record(out: &Path) -> Result<(Vec<String>, Digest32, HeadFile), String> {
    let g = gdir(out);
    let text = fs::read(g.join("govern.record")).map_err(|e| {
        format!(
            "{} is not a governed dispatch: cannot read {DIR}/govern.record: {e}",
            out.display()
        )
    })?;
    let (bodies, head) = parse_record(&text)?;
    let file = head_file(ENTRY_DOMAIN, &bodies, head, &g.join("govern.head"))
        .map_err(|e| format!("cannot read {DIR}/govern.head: {e}"))?
        .ok_or_else(|| {
            format!("the governed record's head {head} is not the one {DIR}/govern.head holds")
        })?;
    Ok((bodies, head, file))
}

/// Appends one entry: the record is written, then its head.
fn append(out: &Path, body: String) -> Result<Digest32, String> {
    let g = gdir(out);
    let mut bodies = if g.join("govern.record").exists() {
        read_bodies(out)?
    } else {
        Vec::new()
    };
    bodies.push(body);
    let (text, head) = record_text(&bodies);
    write_durable(&g.join("govern.record"), text.as_bytes())?;
    write_durable(&g.join("govern.head"), format!("{head}\n").as_bytes())?;
    Ok(head)
}

/// The `key value` lines of a body.
fn lines<'a>(body: &'a str, key: &str) -> Vec<&'a str> {
    body.lines()
        .filter_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix(' ')))
        .collect()
}

fn one<'a>(body: &'a str, key: &str) -> Result<&'a str, String> {
    match lines(body, key).as_slice() {
        [v] => Ok(v),
        [] => Err(format!("a governed entry holds no `{key}` line")),
        _ => Err(format!("a governed entry holds two `{key}` lines")),
    }
}

fn kind(body: &str) -> Result<&str, String> {
    one(body, "kind")
}

// ---------------------------------------------------------------- the claim

/// A governed dispatch's claim: what the first entry says, and the block it
/// binds.
#[derive(Clone, Debug)]
pub struct Claim {
    pub id: String,
    /// The preregistration block's own text.
    pub block: String,
    pub governed: Governed,
    pub author: String,
    /// The template's `--model` values, each once: the models that built the
    /// work, which no reviewer may run on.
    pub models: Vec<String>,
    /// `slice:NAME` for each slice; none of them may review.
    pub agents: Vec<String>,
    /// Each slice with the digest of the contract it was issued (packet
    /// GOVERN-2), by name.
    pub contracts: Vec<(String, Digest32)>,
}

impl Claim {
    fn body(&self) -> String {
        let mut b = format!(
            "kind claim\nprereg {}\nblock {}\ndesign {}\n",
            self.id,
            sha256(self.block.as_bytes()),
            sha256(self.governed.design.as_bytes())
        );
        for p in &self.governed.predictions {
            b.push_str(&format!("prediction {} {}\n", p.id, p.digest()));
        }
        b.push_str(&format!("author {}\n", self.author));
        for m in &self.models {
            b.push_str(&format!("implementer-model {m}\n"));
        }
        for a in &self.agents {
            b.push_str(&format!("implementer-agent {a}\n"));
        }
        for (n, d) in &self.contracts {
            b.push_str(&format!("contract {n} {d}\n"));
        }
        b.pop();
        b
    }

    /// Everyone who built the work: the author and each slice's agent.
    fn authors(&self) -> Vec<String> {
        let mut v = vec![self.author.clone()];
        v.extend(self.agents.iter().cloned());
        v
    }
}

/// The claim of a governed dispatch, refused when the block is not frozen
/// or not of the governed shape, or a name is not valid. The children's
/// models are the template's `--model` values; their agents are
/// `slice:NAME` for each slice of the decomposition.
pub fn claim_for(
    id: &str,
    root: &Path,
    author: &str,
    template: &[u8],
    decomposition: &[u8],
) -> Result<Claim, String> {
    check_name("the author", author)?;
    if author.starts_with("slice:") {
        return Err("the author may not be a slice agent's name".to_string());
    }
    let (block, governed) = frozen_block(root, id)?;
    let t = parse_template(template)?;
    let mut models: Vec<String> = t
        .args
        .windows(2)
        .filter(|w| w[0] == "--model")
        .map(|w| w[1].clone())
        .collect();
    models.sort();
    models.dedup();
    for m in &models {
        check_name("the template's model", m)?;
    }
    let d = Decomposition::parse(decomposition).map_err(|e| e.to_string())?;
    let mut agents: Vec<String> = d
        .slices
        .iter()
        .map(|s| format!("slice:{}", String::from_utf8_lossy(&s.name)))
        .collect();
    agents.sort();
    Ok(Claim {
        id: id.to_string(),
        block,
        governed,
        author: author.to_string(),
        models,
        agents,
        contracts: Vec::new(),
    })
}

/// Entry 1, written in an empty OUT before any copy or child: the block
/// itself (`govern/prereg.txt`), the contracts by digest, and the claim.
pub fn open_record(out: &Path, claim: &Claim, issued: &[(String, Contract)]) -> Result<(), String> {
    if gdir(out).join("govern.record").exists() {
        return Err(format!("{} already holds a governed record", out.display()));
    }
    write_durable(&gdir(out).join("prereg.txt"), claim.block.as_bytes())?;
    for (_, c) in issued {
        let at = gdir(out).join("contracts").join(c.digest().to_string());
        write_durable(&at, c.render().as_bytes())?;
    }
    append(out, claim.body()).map(|_| ())
}

/// The contract the claim binds for a slice, read back by its digest.
fn issued_to(out: &Path, claim: &Claim, slice: &str) -> Result<Contract, String> {
    let (_, d) = claim
        .contracts
        .iter()
        .find(|(n, _)| n == slice)
        .ok_or_else(|| format!("the claim binds no contract for the slice {slice}"))?;
    let bytes = read_bounded(&gdir(out).join("contracts").join(d.to_string()))?;
    let text = String::from_utf8(bytes).map_err(|_| format!("the contract {d} is not UTF-8"))?;
    let c = Contract::parse(&text).map_err(|e| e.to_string())?;
    if c.digest() != *d {
        return Err(format!(
            "the stored contract of {slice} is not the one the claim binds"
        ));
    }
    Ok(c)
}

/// The contract a slice was issued in the earlier attempt it is carried from.
/// Refused when that attempt was not governed, or by another block: the slice
/// was then built before this was predicted.
pub(crate) fn issued_before(prev: &Path, claim: &Claim, slice: &str) -> Result<Contract, String> {
    let again = "give the whole work a first governed attempt instead of --retry-failed";
    if !gdir(prev).join("govern.record").exists() {
        return Err(format!(
            "it is carried from an attempt that was not governed, so it was built before anything was predicted and nobody answered for what it touches; {again}"
        ));
    }
    let was = stored_claim(prev, &read_bodies(prev)?[0])?;
    if was.id != claim.id || was.block != claim.block {
        return Err(format!(
            "it is carried from an attempt under {}, and this one is under {}; {again}",
            was.id, claim.id
        ));
    }
    issued_to(prev, &was, slice)
}

/// Every handback of a dispatch, checked again from the trees and from what
/// each child's sealed log holds (packet GOVERN-2).
struct Answers {
    slices: Vec<(String, Taken)>,
    /// What an accept has to rule on. Empty when nothing merged.
    points: Vec<Point>,
    /// The bounds that go on after the work lands.
    next: Vec<Next>,
}

impl Answers {
    /// The lines of the dispatched entry that bind them.
    fn lines(&self) -> String {
        let mut b = String::new();
        for (n, t) in &self.slices {
            b.push_str(&format!(
                "handback {n} {} {}\n",
                t.contract.digest(),
                sha256(t.handback.render().as_bytes())
            ));
        }
        b.push_str(&next_lines(&self.next));
        for p in &self.points {
            b.push_str(&format!("point {} {}\n", p.id, p.text));
        }
        b
    }
}

fn next_lines(next: &[Next]) -> String {
    let line = |n: &Next| format!("next {} {} {}\n", n.slice, n.bound, n.text);
    next.iter().map(line).collect()
}

fn answers(out: &Path, claim: &Claim, l: &Landing) -> Result<Answers, String> {
    let base = HeldTree::open(&out.join("base"), l.base.clone())?;
    let merged = match &l.merged {
        None => None,
        Some(m) => Some(HeldTree::open(&out.join("merged"), m.clone())?),
    };
    let mut a = Answers {
        slices: Vec::new(),
        points: Vec::new(),
        next: Vec::new(),
    };
    for (name, manifest, dir) in &l.trees {
        let at = |why: String| format!("slice {name}: {why}");
        let issued = issued_to(out, claim, name)?;
        let own = HeldTree::open(dir, manifest.clone()).map_err(at)?;
        let run = dir.parent().unwrap_or(dir);
        let taken = handback::take(&base, &issued, &own, run).map_err(at)?;
        if let Some(m) = &merged {
            a.points
                .extend(handback::points(name, &taken, &base, &own, m).map_err(at)?);
        }
        a.next.extend(handback::next(name, &taken.handback));
        a.slices.push((name.clone(), taken));
    }
    if let Some(m) = &merged {
        a.points.extend(handback::without_graph(&base, m));
        let more = handback::untaken(&claim.id, &claim.governed.predictions, &a.slices);
        a.points.extend(more);
    }
    Ok(a)
}

fn dispatched_body(l: &Landing, a: &Answers) -> String {
    let merged = match &l.merged {
        Some(m) => m.digest().to_string(),
        None => "none".to_string(),
    };
    let mut b = format!(
        "kind dispatched\ndispatch-head {}\nmerge {}\nmerged {merged}\n{}",
        l.head,
        l.merge,
        a.lines()
    );
    b.pop();
    b
}

/// Entry 2: the dispatch's head and outcome, every handback it took, and what
/// they leave to rule on, after the dispatch wrote its record. The dispatch is
/// verified first, and the record must still end at the claim it began with: a
/// child ran since. Answers what the summary says of it.
pub fn record_dispatched(out: &Path, claim: &Claim) -> Result<String, String> {
    let bodies = read_bodies(out)?;
    if bodies.len() != 1 || bodies[0] != claim.body() {
        return Err(
            "the governed record is not the claim this dispatch began with; something wrote it while the children ran"
                .to_string(),
        );
    }
    let l = landing(out)?;
    let a = answers(out, claim, &l)?;
    append(out, dispatched_body(&l, &a))?;
    let mut s = format!(
        "governed: {} handbacks taken, {} points for the review to rule on, {} bounds that go on\n",
        a.slices.len(),
        a.points.len(),
        a.next.len()
    );
    for p in &a.points {
        s.push_str(&format!("point {}: {}\n", p.id, p.text));
    }
    Ok(s)
}

/// Rebuilds the claim from its stored block and its entry, refusing a block
/// that is not the bound one.
fn stored_claim(out: &Path, body: &str) -> Result<Claim, String> {
    if kind(body)? != "claim" {
        return Err("the governed record's first entry is not the claim".to_string());
    }
    let block = fs::read_to_string(gdir(out).join("prereg.txt"))
        .map_err(|e| format!("cannot read {DIR}/prereg.txt: {e}"))?;
    let governed = parse_governed_block(&block)?;
    let claim = Claim {
        id: one(body, "prereg")?.to_string(),
        block,
        governed,
        author: one(body, "author")?.to_string(),
        models: lines(body, "implementer-model")
            .into_iter()
            .map(str::to_string)
            .collect(),
        agents: lines(body, "implementer-agent")
            .into_iter()
            .map(str::to_string)
            .collect(),
        contracts: lines(body, "contract")
            .into_iter()
            .filter_map(|l| l.split_once(' '))
            .filter_map(|(n, d)| Some((n.to_string(), digest_from_hex(d)?)))
            .collect(),
    };
    if claim.body() != body {
        return Err(format!(
            "{DIR}/prereg.txt is not the block the claim binds (or the claim is malformed)"
        ));
    }
    Ok(claim)
}

// ---------------------------------------------------------------- reviews

/// An outcome of one prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Held,
    Failed,
    Untested,
}

impl Outcome {
    fn parse(s: &str) -> Option<Outcome> {
        match s {
            "held" => Some(Outcome::Held),
            "failed" => Some(Outcome::Failed),
            "untested" => Some(Outcome::Untested),
            _ => None,
        }
    }

    pub(crate) fn word(self) -> &'static str {
        match self {
            Outcome::Held => "held",
            Outcome::Failed => "failed",
            Outcome::Untested => "untested",
        }
    }
}

/// A review file, parsed. Paths are as written, relative to the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Review {
    pub reviewer: String,
    pub reviewer_model: Option<String>,
    pub dispatch_head: Digest32,
    pub accept: bool,
    /// id, outcome, evidence path.
    pub predictions: Vec<(String, Outcome, String)>,
    /// evidence path, what was tried.
    pub attempts: Vec<(String, String)>,
    /// id, blocking, disposition, evidence path, text.
    pub findings: Vec<(String, bool, String, String, String)>,
    /// id, settled, evidence path, why (packet GOVERN-2).
    pub points: Vec<(String, bool, String, String)>,
}

const DISPOSITIONS: [&str; 4] = ["open", "fixed", "accepted", "declined"];

fn evidence_path(p: &str) -> Result<(), String> {
    let path = Path::new(p);
    if p.is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        return Err(format!(
            "the evidence path {p:?} is not a relative path of plain names"
        ));
    }
    Ok(())
}

/// The review file:
///
/// ```text
/// om-govern review v1
/// reviewer NAME
/// reviewer-model MODEL | none
/// dispatch-head HEX
/// verdict accept | reject
/// prediction ID held|failed|untested EVIDENCE     one per prediction
/// attempt EVIDENCE TEXT                           what was tried to break it
/// finding ID blocking|minor open|fixed|accepted|declined EVIDENCE TEXT
/// point ID settled|open EVIDENCE WHY              what a handback left open
/// ```
///
/// Lines in that order of kind; LF only. EVIDENCE is a path relative to the
/// review file, plain names only. Every refusal names the line.
pub fn parse_review(text: &str) -> Result<Review, String> {
    if text.contains('\r') || !text.ends_with('\n') {
        return Err("a review file uses LF line endings and ends with one".to_string());
    }
    if text.lines().next() != Some(REVIEW_HEADER) {
        return Err(format!("a review file starts with `{REVIEW_HEADER}`"));
    }
    let mut it = text.lines().enumerate().skip(1);
    let mut next = |key: &str| -> Result<String, String> {
        match it.next() {
            Some((_, l)) => l
                .strip_prefix(key)
                .and_then(|r| r.strip_prefix(' '))
                .map(str::to_string)
                .ok_or_else(|| format!("the review's line {l:?} should be `{key} ...`")),
            None => Err(format!("the review ends before its `{key}` line")),
        }
    };
    let reviewer = next("reviewer")?;
    check_name("the reviewer", &reviewer)?;
    let model = next("reviewer-model")?;
    let reviewer_model = if model == "none" {
        None
    } else {
        check_name("the reviewer's model", &model)?;
        Some(model)
    };
    let head = next("dispatch-head")?;
    let dispatch_head = digest_from_hex(&head)
        .ok_or_else(|| format!("the review's dispatch-head {head:?} is not a digest"))?;
    let accept = match next("verdict")?.as_str() {
        "accept" => true,
        "reject" => false,
        v => {
            return Err(format!(
                "the review's verdict {v:?} is not accept or reject"
            ))
        }
    };
    let mut predictions = Vec::new();
    let mut attempts = Vec::new();
    let mut findings: Vec<(String, bool, String, String, String)> = Vec::new();
    let mut points: Vec<(String, bool, String, String)> = Vec::new();
    let mut stage = 0;
    for (n, line) in it {
        let at = |why: String| format!("the review's line {}: {why}", n + 1);
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        let order = match key {
            "prediction" => 0,
            "attempt" => 1,
            "finding" => 2,
            "point" => 3,
            _ => {
                return Err(at(format!(
                    "{key:?} is not prediction, attempt, finding or point"
                )))
            }
        };
        if order < stage {
            return Err(at(
                "predictions, then attempts, then findings, then points".to_string()
            ));
        }
        stage = order;
        match key {
            "prediction" => {
                let [id, outcome, path] = rest.split(' ').collect::<Vec<_>>()[..] else {
                    return Err(at("`prediction ID OUTCOME EVIDENCE`".to_string()));
                };
                let o = Outcome::parse(outcome)
                    .ok_or_else(|| at(format!("{outcome:?} is not held, failed or untested")))?;
                evidence_path(path).map_err(at)?;
                if predictions.iter().any(|(p, _, _)| p == id) {
                    return Err(at(format!("the prediction {id} is decided twice")));
                }
                predictions.push((id.to_string(), o, path.to_string()));
            }
            "attempt" => {
                let Some((path, what)) = rest.split_once(' ') else {
                    return Err(at("`attempt EVIDENCE TEXT`".to_string()));
                };
                evidence_path(path).map_err(at)?;
                if what.trim().is_empty() {
                    return Err(at("an attempt says what was tried".to_string()));
                }
                attempts.push((path.to_string(), what.to_string()));
            }
            "point" => {
                let [id, ruling, path, why] = rest.splitn(4, ' ').collect::<Vec<_>>()[..] else {
                    return Err(at("`point ID settled|open EVIDENCE WHY`".to_string()));
                };
                let settled = match ruling {
                    "settled" => true,
                    "open" => false,
                    s => return Err(at(format!("{s:?} is not settled or open"))),
                };
                evidence_path(path).map_err(at)?;
                if !is_a_reason(why) {
                    return Err(at(format!("{why:?} does not say why {id} is {ruling}")));
                }
                if points.iter().any(|p| p.0 == id) {
                    return Err(at(format!("the point {id} is ruled on twice")));
                }
                points.push((id.to_string(), settled, path.to_string(), why.to_string()));
            }
            _ => {
                let parts: Vec<&str> = rest.splitn(5, ' ').collect();
                let [id, severity, disposition, path, what] = parts[..] else {
                    return Err(at(
                        "`finding ID SEVERITY DISPOSITION EVIDENCE TEXT`".to_string()
                    ));
                };
                check_name("the finding id", id).map_err(at)?;
                let blocking = match severity {
                    "blocking" => true,
                    "minor" => false,
                    s => return Err(at(format!("{s:?} is not blocking or minor"))),
                };
                if !DISPOSITIONS.contains(&disposition) {
                    return Err(at(format!(
                        "{disposition:?} is not open, fixed, accepted or declined"
                    )));
                }
                evidence_path(path).map_err(at)?;
                if what.trim().is_empty() {
                    return Err(at("a finding says what it found".to_string()));
                }
                if findings.iter().any(|f| f.0 == id) {
                    return Err(at(format!("the finding {id} is listed twice")));
                }
                findings.push((
                    id.to_string(),
                    blocking,
                    disposition.to_string(),
                    path.to_string(),
                    what.to_string(),
                ));
            }
        }
    }
    Ok(Review {
        reviewer,
        reviewer_model,
        dispatch_head,
        accept,
        predictions,
        attempts,
        findings,
        points,
    })
}

/// The rules a review is held to against its claim and the dispatch:
/// independence, coverage of the predictions, and what an accept needs, a
/// ruling on every point the handbacks leave among it.
fn judge(
    review: &Review,
    claim: &Claim,
    head: Digest32,
    merge: &str,
    points: &[Point],
) -> Result<(), String> {
    if review.dispatch_head != head {
        return Err(format!(
            "the review is of the dispatch {}, and this dispatch's head is {head}",
            review.dispatch_head
        ));
    }
    if claim.authors().contains(&review.reviewer) {
        return Err(format!(
            "self-approval refused: the reviewer {} is an author of this work ({})",
            review.reviewer,
            claim.authors().join(", ")
        ));
    }
    if let Some(m) = &review.reviewer_model {
        if claim.models.contains(m) {
            return Err(format!(
                "self-approval refused: the reviewer's model {m} is a model that built this work"
            ));
        }
    }
    for p in &claim.governed.predictions {
        if !review.predictions.iter().any(|(id, _, _)| id == &p.id) {
            return Err(format!(
                "the review does not decide the prediction {}",
                p.id
            ));
        }
    }
    for (id, _, _) in &review.predictions {
        if !claim.governed.predictions.iter().any(|p| &p.id == id) {
            return Err(format!(
                "the review decides {id}, which the preregistration does not predict"
            ));
        }
    }
    for (id, _, _, _) in &review.points {
        if !points.iter().any(|p| &p.id == id) {
            return Err(format!(
                "the review rules on {id}, which no handback of this dispatch leaves open"
            ));
        }
    }
    if review.accept {
        if merge != "merged" {
            return Err(format!(
                "an accept needs a dispatch that merged; this one's merge is {merge}"
            ));
        }
        if let Some((id, _, _)) = review
            .predictions
            .iter()
            .find(|(_, o, _)| *o == Outcome::Untested)
        {
            return Err(format!(
                "an accept needs every prediction decided; {id} is untested"
            ));
        }
        if review.attempts.is_empty() {
            return Err("an accept needs at least one attempt to break the work".to_string());
        }
        if let Some(f) = review.findings.iter().find(|f| f.1 && f.2 == "open") {
            return Err(format!(
                "an accept with the blocking finding {} still open",
                f.0
            ));
        }
        for p in points {
            match review.points.iter().find(|r| r.0 == p.id) {
                Some((_, true, _, _)) => {}
                Some(_) => return Err(format!("an accept with the point {} still open", p.id)),
                None => {
                    return Err(format!(
                    "an accept rules on every point the handbacks leave; {} is not ruled on: {}",
                    p.id, p.text
                ))
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn read_bounded(path: &Path) -> Result<Vec<u8>, String> {
    let meta =
        fs::symlink_metadata(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    if meta.len() > MAX_FILE {
        return Err(format!(
            "{} is {} bytes, more than {MAX_FILE}",
            path.display(),
            meta.len()
        ));
    }
    fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

fn review_body(review: &Review, file: Digest32, evidence: &[(String, Digest32)]) -> String {
    let ev = |p: &str| {
        evidence
            .iter()
            .find(|(q, _)| q == p)
            .map(|(_, d)| *d)
            .unwrap_or(Digest32([0; 32]))
    };
    let mut b = format!(
        "kind review\nreviewer {}\nreviewer-model {}\ndispatch-head {}\nverdict {}\nreview-file {file}\n",
        review.reviewer,
        review.reviewer_model.as_deref().unwrap_or("none"),
        review.dispatch_head,
        if review.accept { "accept" } else { "reject" }
    );
    for (id, o, p) in &review.predictions {
        b.push_str(&format!("prediction {id} {} {}\n", o.word(), ev(p)));
    }
    for (p, _) in &review.attempts {
        b.push_str(&format!("attempt {}\n", ev(p)));
    }
    for (id, blocking, d, p, _) in &review.findings {
        b.push_str(&format!(
            "finding {id} {} {d} {}\n",
            if *blocking { "blocking" } else { "minor" },
            ev(p)
        ));
    }
    for (id, settled, p, _) in &review.points {
        b.push_str(&format!(
            "point {id} {} {}\n",
            if *settled { "settled" } else { "open" },
            ev(p)
        ));
    }
    b.pop();
    b
}

pub(crate) fn evidence_paths(r: &Review) -> Vec<&str> {
    let mut v: Vec<&str> = r
        .predictions
        .iter()
        .map(|(_, _, p)| p.as_str())
        .chain(r.attempts.iter().map(|(p, _)| p.as_str()))
        .chain(r.findings.iter().map(|f| f.3.as_str()))
        .chain(r.points.iter().map(|p| p.2.as_str()))
        .collect();
    v.sort();
    v.dedup();
    v
}

/// A governed dispatch proven again: its claim, its landing and its answers.
struct Work {
    claim: Claim,
    landing: Landing,
    answers: Answers,
}

impl Work {
    fn judge(&self, review: &Review) -> Result<(), String> {
        let l = &self.landing;
        judge(review, &self.claim, l.head, &l.merge, &self.answers.points)
    }
}

/// The record's claim and dispatched entries, checked against OUT: the
/// dispatch as `dispatch verify` does, and every handback from the trees. The
/// entry must be the one all of that gives.
fn claim_and_dispatch(out: &Path, bodies: &[String]) -> Result<Work, String> {
    let claim = stored_claim(out, &bodies[0])?;
    let Some(d) = bodies.get(1) else {
        return Err(
            "the governed dispatch did not finish: the record ends at its claim".to_string(),
        );
    };
    if kind(d)? != "dispatched" {
        return Err("the governed record's second entry is not the dispatch".to_string());
    }
    let head = digest_from_hex(one(d, "dispatch-head")?)
        .ok_or_else(|| "the dispatched entry's head is not a digest".to_string())?;
    let l = landing(out)?;
    if l.head != head {
        return Err(format!(
            "the dispatch's head is {}, and the governed record names {head}",
            l.head
        ));
    }
    let merge = one(d, "merge")?.to_string();
    if merge != l.merge {
        return Err(format!(
            "the dispatch's merge is {}, and the governed record says {merge}",
            l.merge
        ));
    }
    let a = answers(out, &claim, &l)?;
    let again = dispatched_body(&l, &a);
    if again != *d {
        let line = again
            .lines()
            .find(|l| !d.lines().any(|m| m == *l))
            .or_else(|| d.lines().find(|l| !again.lines().any(|m| m == *l)));
        return Err(format!(
            "the governed record's dispatched entry is not what the dispatch and its handbacks give again (at {:?})",
            line.unwrap_or("their order")
        ));
    }
    Ok(Work {
        claim,
        landing: l,
        answers: a,
    })
}

/// `govern review OUT FILE`: the challenge, held to the review rules, recorded
/// with the review file and its evidence copied in by digest.
pub fn review(out: &Path, file: &Path) -> Result<String, String> {
    let bodies = read_to_write(out)?;
    let work = claim_and_dispatch(out, &bodies)?;
    if bodies[2..]
        .iter()
        .any(|b| kind(b).is_ok_and(|k| k != "review"))
    {
        return Err("the work is already integrated; a review now changes nothing".to_string());
    }
    let bytes = read_bounded(file)?;
    let text =
        String::from_utf8(bytes.clone()).map_err(|_| format!("{} is not UTF-8", file.display()))?;
    let r = parse_review(&text)?;
    work.judge(&r)?;
    let base = file.parent().unwrap_or(Path::new("."));
    let mut evidence = Vec::new();
    for p in evidence_paths(&r) {
        let b = read_bounded(&base.join(p)).map_err(|e| format!("the evidence {p}: {e}"))?;
        let d = sha256(&b);
        write_durable(&gdir(out).join("evidence").join(d.to_string()), &b)?;
        evidence.push((p.to_string(), d));
    }
    let fd = sha256(&bytes);
    write_durable(&gdir(out).join("reviews").join(fd.to_string()), &bytes)?;
    let n = bodies.len() + 1;
    let gh = append(out, review_body(&r, fd, &evidence))?;
    Ok(format!(
        "review recorded: entry {n}, {} by {}, governed head {gh}\n",
        if r.accept { "accept" } else { "reject" },
        r.reviewer
    ))
}

/// Re-reads a recorded review: its stored file and evidence, by digest.
fn stored_review(out: &Path, body: &str) -> Result<Review, String> {
    let fd = digest_from_hex(one(body, "review-file")?)
        .ok_or_else(|| "a review entry's review-file is not a digest".to_string())?;
    let bytes = read_bounded(&gdir(out).join("reviews").join(fd.to_string()))?;
    if sha256(&bytes) != fd {
        return Err(format!(
            "the stored review {fd} is not the bytes it is named by"
        ));
    }
    let text =
        String::from_utf8(bytes).map_err(|_| format!("the stored review {fd} is not UTF-8"))?;
    let r = parse_review(&text)?;
    let mut evidence = Vec::new();
    for p in evidence_paths(&r) {
        // The entry binds each evidence file's digest; find it by path.
        evidence.push((p.to_string(), Digest32([0; 32])));
    }
    // Rebuild the body with each path's digest read from the entry.
    let lines_ev: Vec<Digest32> = body
        .lines()
        .filter(|l| {
            let of = |key: &str| l.starts_with(key);
            of("prediction ") || of("attempt ") || of("finding ") || of("point ")
        })
        .map(|l| digest_from_hex(l.rsplit(' ').next().unwrap_or("")).unwrap_or(Digest32([0; 32])))
        .collect();
    let mut i = 0;
    let mut bind = |p: &str, d: Digest32| {
        if let Some(e) = evidence.iter_mut().find(|(q, _)| q == p) {
            e.1 = d;
        }
    };
    for (_, _, p) in &r.predictions {
        bind(p, lines_ev.get(i).copied().unwrap_or(Digest32([0; 32])));
        i += 1;
    }
    for (p, _) in &r.attempts {
        bind(p, lines_ev.get(i).copied().unwrap_or(Digest32([0; 32])));
        i += 1;
    }
    for f in &r.findings {
        bind(&f.3, lines_ev.get(i).copied().unwrap_or(Digest32([0; 32])));
        i += 1;
    }
    for p in &r.points {
        bind(&p.2, lines_ev.get(i).copied().unwrap_or(Digest32([0; 32])));
        i += 1;
    }
    if review_body(&r, fd, &evidence) != body {
        return Err(format!(
            "the review entry is not the stored review {fd} (or the same evidence path is bound to two digests)"
        ));
    }
    for (p, d) in &evidence {
        let b = read_bounded(&gdir(out).join("evidence").join(d.to_string()))
            .map_err(|e| format!("the evidence {p}: {e}"))?;
        if sha256(&b) != *d {
            return Err(format!(
                "the stored evidence {p} ({d}) is not the bytes it is named by"
            ));
        }
    }
    Ok(r)
}

// ---------------------------------------------------------------- integrate

/// The accepted review an integration rests on: the last review entry
/// before any integration entry, which must be an accept.
fn authorizing(out: &Path, bodies: &[String], work: &Work) -> Result<usize, String> {
    let reviews: Vec<usize> = (2..bodies.len())
        .filter(|&i| kind(&bodies[i]).is_ok_and(|k| k == "review"))
        .collect();
    let Some(&last) = reviews.last() else {
        return Err(
            "no independent review is recorded: integration needs an accept from a reviewer who is not an author (om-loop govern review)"
                .to_string(),
        );
    };
    let r = stored_review(out, &bodies[last])?;
    work.judge(&r)?;
    if !r.accept {
        return Err(format!(
            "the latest review (entry {}) by {} rejects the work",
            last + 1,
            r.reviewer
        ));
    }
    Ok(last)
}

/// Writes `into` from tree `base` to tree `merged`, the bytes taken from
/// `source`, which holds `merged` (OUT/merged to integrate, OUT/base to roll
/// back, packet DEC-2).
fn apply(
    source: &Path,
    into: &Path,
    base: &om_harness::agent::slice::Manifest,
    merged: &om_harness::agent::slice::Manifest,
) -> Result<(), String> {
    use std::os::unix::ffi::OsStrExt;
    let rel = |p: &[u8]| PathBuf::from(std::ffi::OsStr::from_bytes(p));
    for e in &base.entries {
        if merged.get(&e.path).is_none() {
            let t = into.join(rel(&e.path));
            match fs::remove_file(&t) {
                Ok(()) => {}
                // Removed by an integration that was interrupted.
                Err(x) if x.kind() == std::io::ErrorKind::NotFound => {}
                Err(x) => return Err(format!("cannot remove {}: {x}", t.display())),
            }
        }
    }
    for e in &merged.entries {
        if base.get(&e.path).map(|b| b.key) == Some(e.key) {
            continue;
        }
        let from = source.join(rel(&e.path));
        let to = into.join(rel(&e.path));
        if let Some(parent) = to.parent() {
            fs::create_dir_all(parent)
                .map_err(|x| format!("cannot create {}: {x}", parent.display()))?;
        }
        let bytes = fs::read(&from).map_err(|x| format!("cannot read {}: {x}", from.display()))?;
        if sha256(&bytes) != e.content {
            return Err(format!(
                "{} is not the bytes its tree names",
                from.display()
            ));
        }
        fs::write(&to, &bytes).map_err(|x| format!("cannot write {}: {x}", to.display()))?;
        let mode = fs::metadata(&from)
            .map_err(|x| format!("cannot read {}: {x}", from.display()))?
            .permissions();
        fs::set_permissions(&to, mode)
            .map_err(|x| format!("cannot set the permissions of {}: {x}", to.display()))?;
    }
    Ok(())
}

/// Whether `live` is a partial application of `base` -> `merged`: each of
/// its paths is in one of them with that tree's bytes, and each path both
/// trees hold is still there.
fn between(
    live: &om_harness::agent::slice::Manifest,
    base: &om_harness::agent::slice::Manifest,
    merged: &om_harness::agent::slice::Manifest,
) -> bool {
    let known = live.entries.iter().all(|e| {
        base.get(&e.path).map(|b| b.key) == Some(e.key)
            || merged.get(&e.path).map(|m| m.key) == Some(e.key)
    });
    let kept = base
        .entries
        .iter()
        .filter(|b| merged.get(&b.path).is_some())
        .all(|b| live.get(&b.path).is_some());
    known && kept
}

/// `govern integrate OUT --into DIR`: the reviewed merge, written into DIR
/// only on an independent accept of the recorded head, and only onto the
/// dispatch's base.
pub fn integrate(out: &Path, into: &Path) -> Result<String, String> {
    let bodies = read_to_write(out)?;
    let work = claim_and_dispatch(out, &bodies)?;
    if bodies
        .last()
        .is_some_and(|b| kind(b).is_ok_and(|k| k == "integrated"))
    {
        return Err("this work is already integrated".to_string());
    }
    if bodies
        .iter()
        .any(|b| kind(b).is_ok_and(|k| k == "rolling-back" || k == "rolled-back"))
    {
        return Err(
            "this work was rolled back; it is dispatched again, not integrated again".to_string(),
        );
    }
    let l = &work.landing;
    let merged = l
        .merged
        .as_ref()
        .ok_or_else(|| format!("the dispatch did not merge ({})", l.merge))?;
    let pending = bodies
        .last()
        .is_some_and(|b| kind(b).is_ok_and(|k| k == "integrating"));
    let review_at = if pending {
        let b = bodies.last().map(String::as_str).unwrap_or("");
        let n: usize = one(b, "review")?
            .parse()
            .map_err(|_| "the integrating entry's review is not a number".to_string())?;
        if authorizing(out, &bodies[..bodies.len() - 1], &work)? + 1 != n {
            return Err(
                "the integrating entry does not name the latest accepted review".to_string(),
            );
        }
        n - 1
    } else {
        authorizing(out, &bodies, &work)?
    };
    let live = l.live(into)?;
    let resumed = if pending && between(&live, &l.base, merged) {
        // An interrupted integration: every file is its base or its merged
        // version, so finishing the same writes is safe.
        apply(&out.join("merged"), into, &l.base, merged)?;
        true
    } else if live.digest() == l.base.digest() {
        if !pending {
            append(
                out,
                format!(
                    "kind integrating\nreview {}\nbase {}\nmerged {}",
                    review_at + 1,
                    l.base.digest(),
                    merged.digest()
                ),
            )?;
        }
        apply(&out.join("merged"), into, &l.base, merged)?;
        false
    } else {
        return Err(format!(
            "{} is not the dispatch's base (its manifest is {}, the base {}){}; nothing was written",
            into.display(),
            live.digest(),
            l.base.digest(),
            if pending { ", nor the merge" } else { "" }
        ));
    };
    let after = l.live(into)?;
    if after.digest() != merged.digest() {
        return Err(format!(
            "after integration {} is {}, not the merge {}",
            into.display(),
            after.digest(),
            merged.digest()
        ));
    }
    let next = next_lines(&work.answers.next);
    let mut body = format!(
        "kind integrated\nreview {}\ntree {}\n{next}",
        review_at + 1,
        after.digest()
    );
    body.pop();
    let gh = append(out, body)?;
    Ok(format!(
        "integrated{}: {} is the merge {}, on the accept in entry {}; governed head {gh}\n{next}",
        if resumed {
            " (finished an interrupted integration)"
        } else {
            ""
        },
        into.display(),
        after.digest(),
        review_at + 1
    ))
}

// --------------------------------------------------------------- rollback

/// The first line of a rollback file (packet DEC-2).
pub const ROLLBACK_HEADER: &str = "om-govern rollback v1";
/// Why a rollback was made: one word, so the decision log says why without
/// any text of the work.
pub const CAUSES: [&str; 4] = ["regression", "finding", "owner", "other"];

/// A rollback file: who undid the integration, why in one word, and the
/// evidence file that shows it.
///
/// ```text
/// om-govern rollback v1
/// by NAME
/// cause regression|finding|owner|other
/// evidence PATH
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rollback {
    pub by: String,
    pub cause: String,
    pub evidence: String,
}

/// Reads a rollback file, naming the first line that is not its form.
pub fn parse_rollback(text: &str) -> Result<Rollback, String> {
    let lines: Vec<&str> = text.lines().collect();
    let [head, by, cause, evidence] = lines.as_slice() else {
        return Err(format!(
            "a rollback file has four lines ({ROLLBACK_HEADER}, by, cause, evidence); this one has {}",
            lines.len()
        ));
    };
    if *head != ROLLBACK_HEADER {
        return Err(format!(
            "the rollback file does not start {ROLLBACK_HEADER:?}"
        ));
    }
    let value = |line: &str, key: &str| -> Result<String, String> {
        match line.strip_prefix(key).and_then(|v| v.strip_prefix(' ')) {
            Some(v) if !v.trim().is_empty() && v.trim() == v => Ok(v.to_string()),
            _ => Err(format!(
                "the rollback's line {line:?} should be `{key} ...`"
            )),
        }
    };
    let r = Rollback {
        by: value(by, "by")?,
        cause: value(cause, "cause")?,
        evidence: value(evidence, "evidence")?,
    };
    if !CAUSES.contains(&r.cause.as_str()) {
        return Err(format!(
            "{:?} is not a cause of a rollback ({})",
            r.cause,
            CAUSES.join(", ")
        ));
    }
    evidence_path(&r.evidence)?;
    Ok(r)
}

fn rolling_back_body(
    integrated: usize,
    file: Digest32,
    evidence: Digest32,
    l: &Landing,
    merged: &om_harness::agent::slice::Manifest,
) -> String {
    format!(
        "kind rolling-back\nintegrated {integrated}\nrollback-file {file}\nevidence {evidence}\nmerged {}\nbase {}",
        merged.digest(),
        l.base.digest()
    )
}

/// Re-reads a recorded rollback: its stored file and evidence, by digest,
/// and that the entry is the one they give.
fn stored_rollback(out: &Path, body: &str, l: &Landing) -> Result<Rollback, String> {
    let digest = |key: &str| {
        digest_from_hex(one(body, key)?)
            .ok_or_else(|| format!("a rolling-back entry's {key} is not a digest"))
    };
    let (fd, ed) = (digest("rollback-file")?, digest("evidence")?);
    let bytes = read_bounded(&gdir(out).join("rollbacks").join(fd.to_string()))?;
    if sha256(&bytes) != fd {
        return Err(format!(
            "the stored rollback {fd} is not the bytes it is named by"
        ));
    }
    let text =
        String::from_utf8(bytes).map_err(|_| format!("the stored rollback {fd} is not UTF-8"))?;
    let r = parse_rollback(&text)?;
    let ev = read_bounded(&gdir(out).join("evidence").join(ed.to_string()))?;
    if sha256(&ev) != ed {
        return Err(format!(
            "the stored evidence {ed} is not the bytes it is named by"
        ));
    }
    let merged = l
        .merged
        .as_ref()
        .ok_or_else(|| "a rollback is recorded for a dispatch that did not merge".to_string())?;
    let n: usize = one(body, "integrated")?
        .parse()
        .map_err(|_| "the rolling-back entry's integrated is not a number".to_string())?;
    if rolling_back_body(n, fd, ed, l, merged) != body {
        return Err(
            "the rolling-back entry is not what its stored file and the dispatch give again"
                .to_string(),
        );
    }
    Ok(r)
}

/// `govern rollback OUT FILE --into DIR` (packet DEC-2): undoes an
/// integration. DIR must still be the integrated tree (or, after a killed
/// rollback, between it and the base); the base is written back from
/// OUT/base and checked, between a `rolling-back` entry that binds the
/// rollback file and its evidence and a `rolled-back` entry. It ends the
/// record: work rolled back is dispatched again, not integrated again.
pub fn rollback(out: &Path, file: &Path, into: &Path) -> Result<String, String> {
    let bodies = read_to_write(out)?;
    let work = claim_and_dispatch(out, &bodies)?;
    let l = &work.landing;
    let last = bodies.last().map(|b| kind(b)).transpose()?.unwrap_or("");
    let merged = l.merged.as_ref().ok_or_else(|| {
        format!(
            "the dispatch did not merge ({}); nothing was integrated",
            l.merge
        )
    })?;
    let live = l.live(into)?;
    let resumed = match last {
        "integrated" => {
            let bytes = read_bounded(file)?;
            let text = String::from_utf8(bytes.clone())
                .map_err(|_| format!("{} is not UTF-8", file.display()))?;
            let r = parse_rollback(&text)?;
            if live.digest() != merged.digest() {
                return Err(format!(
                    "{} is not the integrated tree (its manifest is {}, the merge {}); it changed since the integration, so nothing was written",
                    into.display(),
                    live.digest(),
                    merged.digest()
                ));
            }
            let base = file.parent().unwrap_or(Path::new("."));
            let ev = read_bounded(&base.join(&r.evidence))
                .map_err(|e| format!("the evidence {}: {e}", r.evidence))?;
            let ed = sha256(&ev);
            write_durable(&gdir(out).join("evidence").join(ed.to_string()), &ev)?;
            let fd = sha256(&bytes);
            write_durable(&gdir(out).join("rollbacks").join(fd.to_string()), &bytes)?;
            append(out, rolling_back_body(bodies.len(), fd, ed, l, merged))?;
            false
        }
        "rolling-back" => {
            stored_rollback(out, bodies.last().map(String::as_str).unwrap_or(""), l)?;
            if !between(&live, merged, &l.base) {
                return Err(format!(
                    "{} is neither the integrated tree, the base, nor between them (its manifest is {}); nothing was written",
                    into.display(),
                    live.digest()
                ));
            }
            true
        }
        "rolled-back" => return Err("this work is already rolled back".to_string()),
        _ => return Err(
            "nothing is integrated, so there is nothing to roll back (om-loop govern integrate)"
                .to_string(),
        ),
    };
    apply(&out.join("base"), into, merged, &l.base)?;
    let after = l.live(into)?;
    if after.digest() != l.base.digest() {
        return Err(format!(
            "after the rollback {} is {}, not the base {}",
            into.display(),
            after.digest(),
            l.base.digest()
        ));
    }
    let n = read_bodies(out)?.len();
    let gh = append(
        out,
        format!(
            "kind rolled-back\nrolling-back {n}\ntree {}",
            after.digest()
        ),
    )?;
    Ok(format!(
        "rolled back{}: {} is the base {} again, on the rollback in entry {n}; governed head {gh}\n",
        if resumed {
            " (finished an interrupted rollback)"
        } else {
            ""
        },
        into.display(),
        after.digest()
    ))
}

// ---------------------------------------------------------------- verify

/// What `govern verify` found.
#[derive(Clone, Debug)]
pub struct Verified {
    pub head: Digest32,
    /// The head file names the entry before the last (module docs).
    pub head_behind: bool,
    pub prereg: String,
    pub predictions: usize,
    /// False when the record ends at its claim: the dispatch did not finish.
    pub dispatched: bool,
    /// Handbacks taken again from the trees, and what they leave to rule on.
    pub handbacks: usize,
    pub points: Vec<Point>,
    /// Each review's reviewer and whether it accepts, in record order.
    pub reviews: Vec<(String, bool)>,
    pub integrated: bool,
    /// The claimed predictions' ids, in the block's order (packet DEC-1:
    /// the report's decision log).
    pub claimed: Vec<String>,
    /// Each recorded review whole, held to the rules again, in order.
    pub reviewed: Vec<Review>,
    /// The rollback of the integration, if one is recorded (packet DEC-2).
    pub rollback: Option<RolledBack>,
}

/// A recorded rollback, as `govern verify` proved it.
#[derive(Clone, Debug)]
pub struct RolledBack {
    /// The entry (from 1) that started it.
    pub entry: usize,
    pub file: Rollback,
    /// Whether the `rolled-back` entry that ends it is written.
    pub finished: bool,
}

/// Proves a governed dispatch again (module docs). With `root`, the block is
/// also still frozen there with the claimed digest.
pub fn verify_governed(out: &Path, root: Option<&Path>) -> Result<Verified, String> {
    let (bodies, head, file) = read_record(out)?;
    let claim = stored_claim(out, &bodies[0])?;
    if let Some(root) = root {
        let (block, _) = frozen_block(root, &claim.id)?;
        if block != claim.block {
            return Err(format!(
                "the preregistration {} at {} is not the block this run claimed",
                claim.id,
                root.display()
            ));
        }
    }
    let mut v = Verified {
        head,
        head_behind: file == HeadFile::Behind,
        prereg: claim.id.clone(),
        predictions: claim.governed.predictions.len(),
        dispatched: false,
        handbacks: 0,
        points: Vec::new(),
        reviews: Vec::new(),
        integrated: false,
        claimed: claim
            .governed
            .predictions
            .iter()
            .map(|p| p.id.clone())
            .collect(),
        reviewed: Vec::new(),
        rollback: None,
    };
    if bodies.len() == 1 {
        return Ok(v);
    }
    let work = claim_and_dispatch(out, &bodies)?;
    v.dispatched = true;
    v.handbacks = work.answers.slices.len();
    v.points = work.answers.points.clone();
    let mut i = 2;
    while i < bodies.len() {
        let k = kind(&bodies[i])?;
        match k {
            "review" => {
                let r = stored_review(out, &bodies[i])
                    .map_err(|e| format!("entry {}: {e}", i + 1))?;
                work.judge(&r).map_err(|e| format!("entry {}: {e}", i + 1))?;
                v.reviews.push((r.reviewer.clone(), r.accept));
                v.reviewed.push(r);
            }
            "integrating" => {
                let n: usize = one(&bodies[i], "review")?
                    .parse()
                    .map_err(|_| format!("entry {}: its review is not a number", i + 1))?;
                if authorizing(out, &bodies[..i], &work)? + 1 != n {
                    return Err(format!(
                        "entry {}: the integration does not rest on the latest accepted review",
                        i + 1
                    ));
                }
                let next = bodies.get(i + 1);
                if let Some(b) = next {
                    if kind(b)? != "integrated" || one(b, "review")? != n.to_string() {
                        return Err(format!(
                            "entry {}: an integrating entry is followed by something other than its integrated entry",
                            i + 1
                        ));
                    }
                    let next = next_lines(&work.answers.next);
                    if !next.lines().eq(b.lines().filter(|l| l.starts_with("next "))) {
                        return Err(format!(
                            "entry {}: it does not name the bounds that go on",
                            i + 2
                        ));
                    }
                    let l = &work.landing;
                    let merged = l.merged.as_ref().map(|m| m.digest().to_string());
                    if Some(one(b, "tree")?.to_string()) != merged {
                        return Err(format!("entry {}: the integrated tree is not the merge", i + 2));
                    }
                    v.integrated = true;
                    i += 1;
                    if let Some(b) = bodies.get(i + 1) {
                        // Packet DEC-2: only a rollback may follow.
                        if kind(b)? != "rolling-back" || one(b, "integrated")? != (i + 1).to_string()
                        {
                            return Err(
                                "the governed record goes on after the integration with something other than its rollback"
                                    .to_string(),
                            );
                        }
                        let file = stored_rollback(out, b, &work.landing)
                            .map_err(|e| format!("entry {}: {e}", i + 2))?;
                        let mut r = RolledBack {
                            entry: i + 2,
                            file,
                            finished: false,
                        };
                        if let Some(c) = bodies.get(i + 2) {
                            if kind(c)? != "rolled-back"
                                || one(c, "rolling-back")? != (i + 2).to_string()
                                || one(c, "tree")? != work.landing.base.digest().to_string()
                            {
                                return Err(format!(
                                    "entry {}: a rolling-back entry is followed by something other than its rolled-back entry to the base",
                                    i + 3
                                ));
                            }
                            r.finished = true;
                            v.integrated = false;
                        }
                        if bodies.len() != i + 2 + usize::from(r.finished) {
                            return Err("the governed record goes on after the rollback".to_string());
                        }
                        v.rollback = Some(r);
                        i = bodies.len();
                    }
                }
            }
            other => {
                return Err(format!(
                    "entry {}: the governed record holds a {other} entry where a review or an integration belongs",
                    i + 1
                ))
            }
        }
        i += 1;
    }
    Ok(v)
}

// ------------------------------------------------------------------ show

/// `govern show OUT`: what the reviewer reads. Every slice's handback beside
/// its contract, reasons first, and a line for every point to rule on.
pub fn show(out: &Path) -> Result<String, String> {
    let bodies = read_bodies(out)?;
    let work = claim_and_dispatch(out, &bodies)?;
    let mut s = format!(
        "prereg {} dispatch-head {} merge {}\n",
        work.claim.id, work.landing.head, work.landing.merge
    );
    for (name, t) in &work.answers.slices {
        s.push_str(&format!(
            "\nslice {name}: contract {}\n",
            t.contract.digest()
        ));
        for (path, symbol) in &t.contract.touched {
            s.push_str(&format!("  to change: {path} {symbol}\n"));
        }
        for (n, (p, a)) in t.contract.places.iter().zip(&t.handback.places).enumerate() {
            let said = match a {
                Answer::Changed => "changed".to_string(),
                Answer::Holds { because, .. } => format!("holds: {because}"),
                Answer::Unread { because } => format!("unread: {because}"),
            };
            s.push_str(&format!(
                "  place {} {} {} {}: {said}\n",
                n + 1,
                p.side.name(),
                p.path,
                p.within
            ));
        }
        for (r, (how, because)) in t.contract.context.iter().zip(&t.handback.context) {
            s.push_str(&format!("  context {r} {}: {because}\n", how.name()));
        }
        for (path, because) in &t.handback.also {
            s.push_str(&format!("  also {path}: {because}\n"));
        }
    }
    s.push_str(&format!(
        "\n{} points an accept rules on:\n",
        work.answers.points.len()
    ));
    for p in &work.answers.points {
        s.push_str(&format!("  {}: {}\n", p.id, p.text));
    }
    for p in &work.answers.points {
        s.push_str(&format!("point {} settled|open EVIDENCE WHY\n", p.id));
    }
    Ok(s)
}

// ---------------------------------------------------------------- command

fn usage(why: &str) -> ExitCode {
    eprintln!("om-loop govern: {why}");
    eprintln!(
        "usage: om-loop govern check --root DIR ID\n       om-loop govern show OUT\n       om-loop govern review OUT FILE\n       om-loop govern integrate OUT --into DIR\n       om-loop govern rollback OUT FILE --into DIR\n       om-loop govern verify OUT [--root DIR]"
    );
    ExitCode::from(2)
}

fn finish(r: Result<String, String>, what: &str) -> ExitCode {
    match r {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-loop govern {what}: {why}");
            ExitCode::from(crate::aggregate::exit_code(&why))
        }
    }
}

/// `om-loop govern ...`.
pub fn govern_command(args: &[String]) -> ExitCode {
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["check", "--root", root, id] => finish(
            frozen_block(Path::new(root), id).map(|(block, g)| {
                let mut s = format!(
                    "{id} is frozen and governed: block {}, {} predictions\n",
                    sha256(block.as_bytes()),
                    g.predictions.len()
                );
                for p in &g.predictions {
                    s.push_str(&format!(
                        "{} {} | falsified if {}\n",
                        p.id, p.prediction, p.falsified_if
                    ));
                }
                s
            }),
            "check",
        ),
        ["show", out] => finish(show(Path::new(out)), "show"),
        // Packet DEC-1: a review or an integration adds to the governed
        // record after the dispatch closed, so its report is compiled again,
        // into a folder of its own (crate::aggregate::after_govern).
        ["review", out, file] => finish(
            review(Path::new(out), Path::new(file))
                .and_then(|t| crate::aggregate::after_govern(Path::new(out), t)),
            "review",
        ),
        ["integrate", out, "--into", dir] => finish(
            integrate(Path::new(out), Path::new(dir))
                .and_then(|t| crate::aggregate::after_govern(Path::new(out), t)),
            "integrate",
        ),
        ["rollback", out, file, "--into", dir] => finish(
            rollback(Path::new(out), Path::new(file), Path::new(dir))
                .and_then(|t| crate::aggregate::after_govern(Path::new(out), t)),
            "rollback",
        ),
        ["verify", out] | ["verify", out, "--root", _] => {
            let root = a.get(3).map(Path::new);
            finish(
                verify_governed(Path::new(out), root).map(|v| {
                    let mut s = format!(
                        "governed record verified: head {} prereg {} ({} predictions)\n",
                        v.head, v.prereg, v.predictions
                    );
                    if v.head_behind {
                        s.push_str(HEAD_BEHIND);
                        s.push_str("; the next review, integrate or rollback sets it right\n");
                    }
                    s.push_str(if v.dispatched {
                        "dispatch: verified against the recorded head\n"
                    } else {
                        "dispatch: not finished (the record ends at its claim)\n"
                    });
                    if v.dispatched {
                        s.push_str(&format!(
                            "handbacks: {} taken again from the trees, {} points left to rule on\n",
                            v.handbacks,
                            v.points.len()
                        ));
                    }
                    for (who, accept) in &v.reviews {
                        s.push_str(&format!(
                            "review: {} by {who}\n",
                            if *accept { "accept" } else { "reject" }
                        ));
                    }
                    s.push_str(if v.integrated {
                        "integrated: yes\n"
                    } else {
                        "integrated: no\n"
                    });
                    if let Some(r) = &v.rollback {
                        s.push_str(&format!(
                            "rollback: entry {} by {} ({}){}\n",
                            r.entry,
                            r.file.by,
                            r.file.cause,
                            if r.finished { "" } else { ", not finished" }
                        ));
                    }
                    s
                }),
                "verify",
            )
        }
        _ => usage("unknown form"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: &str = "\n**Design.** Two slices raise a() and b().\n\n**Predictions.**\n\n| Id | Prediction | Falsified if |\n|---|---|---|\n| P1 | a() returns 10 | a() returns anything else |\n| P2 | b() returns 20 | b() returns anything else |\n\nText after the table.\n";

    /// A run stopped after the record and before its head leaves a folder
    /// that is still read, whole, and that the next entry sets right. Every
    /// other head is refused: two entries behind, ahead of a record that was
    /// cut, missing, or no digest.
    #[test]
    fn a_stop_between_the_record_and_its_head_is_read_and_repaired() {
        let d = std::env::temp_dir().join(format!("om-govern-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        let head = gdir(&d).join("govern.head");
        let text_of = |bodies: &[String]| record_text(bodies);
        let mut bodies = Vec::new();
        for n in 1..=3 {
            let before = bodies.clone();
            let body = format!("kind test\nn {n}");
            bodies.push(body.clone());
            append(&d, body).unwrap();
            let (_, whole) = text_of(&bodies);
            assert_eq!(fs::read_to_string(&head).unwrap(), format!("{whole}\n"));
            // The same entry, stopped before its head was written.
            if before.is_empty() {
                fs::remove_file(&head).unwrap();
            } else {
                fs::write(&head, format!("{}\n", text_of(&before).1)).unwrap();
            }
            assert_eq!(read_bodies(&d).unwrap(), bodies, "entry {n}");
            // Reading leaves it; a command that may write sets it right.
            let behind = |d: &Path| read_record(d).unwrap().2 == HeadFile::Behind;
            assert!(behind(&d), "entry {n}");
            if n == 2 {
                assert_eq!(read_to_write(&d).unwrap(), bodies);
                assert!(!behind(&d));
                assert_eq!(fs::read_to_string(&head).unwrap(), format!("{whole}\n"));
            }
        }
        let one = text_of(&bodies[..1]).1.to_string();
        let zero = "0".repeat(64);
        for wrong in [one.as_str(), zero.as_str(), "", "no digest"] {
            fs::write(&head, wrong).unwrap();
            let why = read_bodies(&d).unwrap_err();
            assert!(
                why.contains("the governed record's head"),
                "{wrong:?}: {why}"
            );
            assert!(append(&d, "kind test\nn 4".into()).is_err(), "{wrong:?}");
        }
        fs::remove_file(&head).unwrap();
        assert!(read_bodies(&d).unwrap_err().contains("cannot read"));
        // The record lost its last entry: the head is ahead of it.
        fs::write(&head, format!("{}\n", text_of(&bodies).1)).unwrap();
        fs::write(gdir(&d).join("govern.record"), text_of(&bodies[..2]).0).unwrap();
        assert!(read_bodies(&d).is_err());
        // One entry, and a head that names nothing of it.
        fs::write(gdir(&d).join("govern.record"), text_of(&bodies[..1]).0).unwrap();
        for wrong in [zero.as_str(), ""] {
            fs::write(&head, wrong).unwrap();
            assert!(read_bodies(&d).is_err(), "{wrong:?}");
        }
        let _ = fs::remove_dir_all(&d);
    }

    /// Packet DEC-2: a rollback file has its four lines, a known cause and a
    /// plain relative evidence path; each other form is refused by name.
    #[test]
    fn a_rollback_file_is_read_and_each_wrong_line_is_named() {
        let ok = "om-govern rollback v1\nby owner\ncause finding\nevidence ev/why.txt\n";
        assert_eq!(
            parse_rollback(ok).unwrap(),
            Rollback {
                by: "owner".into(),
                cause: "finding".into(),
                evidence: "ev/why.txt".into()
            }
        );
        for (text, says) in [
            (
                "om-govern rollback v1\nby owner\ncause finding\n",
                "four lines",
            ),
            (&ok.replace("v1", "v2")[..], "does not start"),
            (&ok.replace("by owner", "by ")[..], "should be `by ...`"),
            (&ok.replace("finding", "whim")[..], "is not a cause"),
            (&ok.replace("ev/why.txt", "../why.txt")[..], "plain names"),
            (&ok.replace("ev/why.txt", "/why.txt")[..], "plain names"),
        ] {
            let e = parse_rollback(text).unwrap_err();
            assert!(e.contains(says), "{text:?}: {e}");
        }
    }

    #[test]
    fn a_governed_block_is_read_and_each_missing_part_is_named() {
        let g = parse_governed_block(BLOCK).unwrap();
        assert_eq!(g.design, "Two slices raise a() and b().");
        assert_eq!(g.predictions.len(), 2);
        assert_eq!(g.predictions[1].falsified_if, "b() returns anything else");
        let cases: [(&str, &str); 6] = [
            ("**Design.** Two", "no line starting **Design.**"),
            ("**Predictions.**", "no **Predictions.** line"),
            ("| Id | Prediction | Falsified if |", "must start"),
            ("|---|---|---|", "no `|---|---|---|` line"),
            ("| P2 | b() returns 20 | b() returns anything else |", "P2"),
            ("b() returns anything else |", "three cells"),
        ];
        for (cut, want) in cases {
            let broken = match cut {
                "| P2 | b() returns 20 | b() returns anything else |" => {
                    BLOCK.replace("| P2 |", "| P1 |")
                }
                "b() returns anything else |" => {
                    BLOCK.replace("| b() returns anything else |", "|")
                }
                c => BLOCK.replacen(c, "", 1),
            };
            let e = parse_governed_block(&broken).unwrap_err();
            assert!(
                e.contains(want) || (want == "P2" && e.contains("listed twice")),
                "cutting {cut:?}: {e}"
            );
        }
        let empty_falsifier = BLOCK.replace("| a() returns anything else |", "|  |");
        assert!(parse_governed_block(&empty_falsifier)
            .unwrap_err()
            .contains("nothing would falsify"));
    }

    fn review_text(reviewer: &str, verdict: &str, p2: &str) -> String {
        format!(
            "{REVIEW_HEADER}\nreviewer {reviewer}\nreviewer-model other-model\ndispatch-head {}\nverdict {verdict}\nprediction P1 held ev/p1.txt\nprediction P2 {p2} ev/p2.txt\nattempt ev/try.txt ran the tests on the merge\nfinding F1 blocking fixed ev/f1.txt the ledger line was missing\n",
            Digest32([7; 32])
        )
    }

    fn claim() -> Claim {
        Claim {
            id: "PR-X-1".into(),
            block: BLOCK.into(),
            governed: parse_governed_block(BLOCK).unwrap(),
            author: "builder".into(),
            models: vec!["peer-model".into()],
            agents: vec!["slice:packet-a".into()],
            contracts: vec![("packet-a".into(), Digest32([5; 32]))],
        }
    }

    #[test]
    fn the_review_rules_refuse_self_approval_and_an_unfinished_accept() {
        let head = Digest32([7; 32]);
        let ok = parse_review(&review_text("challenger", "accept", "failed")).unwrap();
        judge(&ok, &claim(), head, "merged", &[]).unwrap();
        for who in ["builder", "slice:packet-a"] {
            let r = parse_review(&review_text(who, "accept", "held")).unwrap();
            let e = judge(&r, &claim(), head, "merged", &[]).unwrap_err();
            assert!(e.starts_with("self-approval refused"), "{e}");
        }
        let same_model = parse_review(
            &review_text("challenger", "accept", "held").replace("other-model", "peer-model"),
        )
        .unwrap();
        assert!(judge(&same_model, &claim(), head, "merged", &[])
            .unwrap_err()
            .contains("model that built"));
        let untested = parse_review(&review_text("challenger", "accept", "untested")).unwrap();
        assert!(judge(&untested, &claim(), head, "merged", &[])
            .unwrap_err()
            .contains("P2 is untested"));
        // A reject may leave a prediction untested.
        let reject = parse_review(&review_text("challenger", "reject", "untested")).unwrap();
        judge(&reject, &claim(), head, "refused", &[]).unwrap();
        let open = parse_review(
            &review_text("challenger", "accept", "held").replace("blocking fixed", "blocking open"),
        )
        .unwrap();
        assert!(judge(&open, &claim(), head, "merged", &[])
            .unwrap_err()
            .contains("F1 still open"));
        let no_attempt = parse_review(
            &review_text("challenger", "accept", "held")
                .replace("attempt ev/try.txt ran the tests on the merge\n", ""),
        )
        .unwrap();
        assert!(judge(&no_attempt, &claim(), head, "merged", &[])
            .unwrap_err()
            .contains("attempt"));
        assert!(judge(&ok, &claim(), Digest32([8; 32]), "merged", &[])
            .unwrap_err()
            .contains("is of the dispatch"));
        assert!(judge(&ok, &claim(), head, "refused", &[])
            .unwrap_err()
            .contains("merged"));
        let missing = parse_review(
            &review_text("challenger", "reject", "held")
                .replace("prediction P2 held ev/p2.txt\n", ""),
        )
        .unwrap();
        assert!(judge(&missing, &claim(), head, "merged", &[])
            .unwrap_err()
            .contains("does not decide the prediction P2"));
    }

    #[test]
    fn a_review_file_is_parsed_strictly() {
        let good = review_text("challenger", "accept", "held");
        assert!(parse_review(&good).is_ok());
        for (from, to, want) in [
            ("ev/p1.txt", "../p1.txt", "plain names"),
            ("ev/p1.txt", "/etc/passwd", "plain names"),
            ("verdict accept", "verdict maybe", "accept or reject"),
            (
                "held ev/p1.txt",
                "sure ev/p1.txt",
                "held, failed or untested",
            ),
            ("blocking fixed", "blocking ignored", "open, fixed"),
        ] {
            let e = parse_review(&good.replace(from, to)).unwrap_err();
            assert!(e.contains(want), "{from}->{to}: {e}");
        }
        let swapped = good.replace(
            "attempt ev/try.txt ran the tests on the merge\nfinding F1 blocking fixed ev/f1.txt the ledger line was missing\n",
            "finding F1 blocking fixed ev/f1.txt the ledger line was missing\nattempt ev/try.txt ran the tests on the merge\n",
        );
        assert!(parse_review(&swapped)
            .unwrap_err()
            .contains("then attempts"));
    }

    #[test]
    fn an_accept_rules_on_every_point_and_on_nothing_else() {
        let head = Digest32([7; 32]);
        let left = |ids: &[&str]| -> Vec<Point> {
            let point = |id: &&str| Point {
                id: id.to_string(),
                text: "another slice changed the caller".into(),
            };
            ids.iter().map(point).collect()
        };
        let two = left(&["packet-a:crossing:1", "packet-b:bound:1"]);
        let with = |verdict: &str, lines: &str| {
            let text = review_text("challenger", verdict, "held") + lines;
            parse_review(&text).and_then(|r| judge(&r, &claim(), head, "merged", &two))
        };
        let a = "point packet-a:crossing:1 settled ev/p1.txt both sides were read together\n";
        let b = "point packet-b:bound:1 settled ev/p2.txt the redesign goes on after this\n";
        with("accept", &format!("{a}{b}")).unwrap();
        for (lines, want) in [
            (
                a.to_string(),
                "packet-b:bound:1 is not ruled on: another slice",
            ),
            (String::new(), "packet-a:crossing:1 is not ruled on"),
            (
                format!("{a}{}", b.replace("settled", "open")),
                "packet-b:bound:1 still open",
            ),
            (
                format!("{a}{b}{}", b.replace("b:bound:1", "c:bound:1")),
                "leaves open",
            ),
            (format!("{a}{a}"), "ruled on twice"),
            (
                a.replace("both sides were read together", "fine"),
                "does not say why",
            ),
            (a.replace("settled", "held"), "not settled or open"),
            (a.replace("ev/p1.txt", "../p1.txt"), "not a relative path"),
        ] {
            let e = with("accept", &lines).unwrap_err();
            assert!(e.contains(want), "{lines:?}: {e}");
        }
        // A reject may leave them, and may not invent one.
        with("reject", "").unwrap();
        with("reject", &b.replace("settled", "open")).unwrap();
        assert!(with("reject", &a.replace("a:crossing:1", "a:crossing:2")).is_err());
        // Points come last.
        let early =
            review_text("challenger", "accept", "held").replace("attempt", &format!("{a}attempt"));
        assert!(parse_review(&early).unwrap_err().contains("then points"));
    }

    #[test]
    fn a_record_without_contracts_is_refused_by_name() {
        let body = ["kind claim\nprereg PR-X-1".to_string()];
        let (old, _) = record_text_in(RECORD_HEADER_V1, b"om-govern-entry-v1", &body);
        let e = parse_record(old.as_bytes()).unwrap_err();
        assert!(
            e.contains("no contract") && e.contains("dispatch it again"),
            "{e}"
        );
        let (new, head) = record_text(&body);
        assert_eq!(parse_record(new.as_bytes()).unwrap().1, head);
    }

    #[test]
    fn a_claim_names_the_contract_of_each_slice() {
        let mut c = claim();
        let line = format!("contract packet-a {}", Digest32([5; 32]));
        assert!(c.body().ends_with(&line), "{}", c.body());
        let was = c.body();
        c.contracts[0].1 = Digest32([6; 32]);
        assert_ne!(c.body(), was);
    }
}
