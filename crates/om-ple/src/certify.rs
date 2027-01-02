//! The principal engineer's check of the givens, before any subagent gets one.
//!
//! Provenance: written in this repository (packet GIVENS-1, 2026-12-28). No
//! source file is carried. The rule is the owner's of that day (ONE_MIND.md
//! section 8.4.79): what the task's own instructions state may be out of date
//! or slightly wrong, on purpose, and is validated before it is trusted.
//!
//! - [`survey`] has the document readers set every value, date, revision and
//!   code edition of the instructions beside what the project's files say.
//! - The principal engineer files each given with the words of its source.
//! - [`certify`] looks for those words in that source, then has the auditor
//!   find each given again from the task and its files. The auditor is told
//!   what to find and not what was found. A script holds the two together
//!   ([`crate::givens::stands`]).
//! - `delegate` gives no package out that rests on a given which is not
//!   certified ([`crate::givens::may_rest`]).
//!
//! What this cannot find: a wrong value that looks right and stands in one
//! place only, which both read there; and a mistake both make.

use crate::board::LEAD;
use crate::coordinate::watched;
use crate::delegate::{green, list, readable, run, time, LEAST_TO_SIGN};
use crate::documents::SURVEY_WALL;
use crate::givens::{
    holds, named, quoted_in, stands, unanswered, Claim, Given, Reading, APPLICATION, BRIEF, CALC,
    GIVENS, STANDARD,
};
use crate::meter::Allocation;
use crate::packet::{absolute, clip, Packet, Role};
use crate::plan::Desk;
use crate::{team, workspace};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

/// The endings of files the readers take.
const READ: [&str; 14] = [
    "pdf", "xlsx", "xlsm", "docx", "pptx", "dxf", "fcstd", "csv", "eml", "ifc", "md", "markdown",
    "txt", "tsv",
];
/// The most files one survey reads, and their bytes together.
const SURVEY_FILES: usize = 60;
const SURVEY_BYTES: usize = 64 << 20;
/// The most of a survey the principal engineer is shown; the whole is a file.
const SURVEY_SHOWN: usize = 24_000;
const SURVEY_KEPT: &str = "/tmp/documents/survey.txt";
/// How often a given is read before the principal engineer must settle it.
const READINGS: usize = 2;

/// Reads the task's instructions against the files of the working directory
/// and those of `also`.
pub fn survey(desk: &Desk, also: &[String], deadline: Instant) -> Result<String, String> {
    let readers = desk.settings.readers.as_ref();
    let readers = readers.ok_or("the document readers are not installed")?;
    let workdir = absolute(&desk.task.workdir, "");
    let mut paths: Vec<String> = also.iter().map(|p| absolute(&workdir, p)).collect();
    if workdir != "/" {
        let there = workspace::files(&desk.session, &workdir, &[])?;
        let named = there.iter().filter(|p| p.starts_with('/'));
        paths.extend(named.map(|p| format!("{workdir}{p}")));
    }
    paths.dedup();
    let ends = |p: &String| {
        let (_, end) = p.rsplit_once('.').unwrap_or_default();
        READ.contains(&end.to_lowercase().as_str())
    };
    let made = desk.made(&paths)?;
    let (mut files, mut left, mut bytes) = (Vec::new(), Vec::new(), 0);
    for path in paths {
        if made.contains(&path) {
            continue;
        }
        if desk.deliverables.contains(&path) || files.iter().any(|(p, _)| *p == path) {
            continue;
        }
        if !ends(&path) || files.len() == SURVEY_FILES {
            left.push(path);
            continue;
        }
        match desk.session.read_whole(&path) {
            Ok(file) if !file.truncated && bytes + file.bytes.len() <= SURVEY_BYTES => {
                bytes += file.bytes.len();
                files.push((path, file.bytes));
            }
            _ => left.push(path),
        }
    }
    let number = desk.documents.fetch_add(1, Ordering::Relaxed);
    let dir = desk.records.join(format!("survey-{number}"));
    let claims = readers.survey(&dir, &desk.task.instruction, &files, deadline);
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        desk.session.log(&format!("om-ple: {}: {e}", dir.display()));
    }
    // The lead is not held up for good by a script that fails: the check of
    // each given still stands.
    let crate::documents::Survey { claims, limits } = match claims {
        Ok(claims) => claims,
        Err(why) => {
            desk.board.note("unsurveyed", &[("why", &why)])?;
            desk.board.survey(Vec::new(), paths_of(&files))?;
            return Ok(format!("The survey could not be made: {why}. Set each value, date, revision and edition of the task's instructions beside the files yourself, before you file the report."));
        }
    };
    let (against, rest): (Vec<&Claim>, Vec<&Claim>) = claims.iter().partition(|c| c.contradicted());
    let mut out = format!(
        "The task's instructions state {} values, dates, revisions and editions. The files speak against {} of them. A script set them side by side by their words: it can tie two things together that are not one, and it cannot read pictures. You decide which source governs.\n",
        claims.len(),
        against.len()
    );
    for claim in against {
        out.push_str(&claim.render());
    }
    if !limits.is_empty() {
        out.push_str("Candidate bounds only (bounded scan). Verify applicability, revision and units. Record L- keys in sitrep limit_reviews. Use graph context about limit-N.\n");
        for (n, limit) in limits.iter().take(6).enumerate() {
            let _ = writeln!(out, "limit-{} {}", n + 1, limit.render());
        }
        let _ = writeln!(out, "{} candidates in the graph.", limits.len());
    }
    for claim in rest {
        out.push_str(&claim.render());
    }
    let read = paths_of(&files);
    out.push_str(&list("Read", &read));
    out.push_str(&list("Not read by the survey", &left));
    out.push_str(&list("Written in this run, so no source", &made));
    desk.board.record_survey(claims, read, limits)?;
    desk.session
        .write_file(SURVEY_KEPT, out.as_bytes())
        .map_err(|e| e.to_string())?;
    Ok(format!(
        "The whole of this is in {SURVEY_KEPT}\n{}",
        clip(&out, SURVEY_SHOWN)
    ))
}

fn paths_of(files: &[(String, Vec<u8>)]) -> Vec<String> {
    files.iter().map(|(p, _)| p.clone()).collect()
}

/// Refuses where the survey is owed.
pub fn surveyed(desk: &Desk) -> Result<(), String> {
    if desk.settings.readers.is_some() && desk.board.claims().is_none() {
        return Err("the task's instructions were not set beside its files yet: call survey first, then file each given with its source and call certify_givens".to_string());
    }
    Ok(())
}

/// The documents read so far by path, each with the digest of the bytes it was
/// read from: a file that has changed is read anew.
pub(crate) type Texts =
    std::sync::Mutex<BTreeMap<String, (om_harness::ir::harness::Digest32, Arc<Source>)>>;

/// The text of a document, and whether that is all of it.
pub(crate) struct Source {
    text: String,
    whole: bool,
}

/// The documents of the task as text, each read once.
pub struct Sources<'d> {
    desk: &'d Desk,
    read: BTreeMap<String, Result<Arc<Source>, String>>,
}

impl<'d> Sources<'d> {
    pub fn new(desk: &'d Desk) -> Sources<'d> {
        Sources {
            desk,
            read: BTreeMap::new(),
        }
    }

    fn open(desk: &Desk, path: &str) -> Result<Arc<Source>, String> {
        let file = desk.session.read_whole(path).map_err(|e| e.to_string())?;
        let sum = om_harness::sha256(&file.bytes);
        let held = || desk.sources.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, source)) = held().get(path).filter(|(of, _)| *of == sum) {
            return Ok(source.clone());
        }
        let (source, read) = Self::text_of(desk, path, &file)?;
        let source = Arc::new(source);
        // A reader that failed or ran out of time is asked again.
        if read {
            held().insert(path.to_string(), (sum, source.clone()));
        }
        Ok(source)
    }

    fn text_of(
        desk: &Desk,
        path: &str,
        file: &crate::session::FileBytes,
    ) -> Result<(Source, bool), String> {
        let mut source = Source {
            text: String::new(),
            whole: !file.truncated,
        };
        let plain = std::str::from_utf8(&file.bytes).ok();
        if let Some(text) = plain.filter(|t| !t.contains('\0')) {
            source.text = text.to_string();
        }
        let Some(readers) = desk.settings.readers.as_ref().filter(|_| source.whole) else {
            source.whole &= !source.text.is_empty();
            return Ok((source, true));
        };
        let number = desk.documents.fetch_add(1, Ordering::Relaxed);
        let dir = desk.records.join(format!("source-{number}"));
        let name = path.rsplit('/').next().unwrap_or(path);
        let ends = desk
            .session
            .deadline
            .unwrap_or(Instant::now() + SURVEY_WALL);
        let read = readers.read(&dir, name, &file.bytes, ends);
        // Not there where the reader could not begin.
        let _ = std::fs::remove_dir_all(&dir);
        let opened = read.is_ok();
        match read {
            Ok(read) => {
                // The lines of a drawing are no words: its texts are all read.
                let drawing = name.to_lowercase().ends_with(".dxf");
                let has = |l: &str, all: &[&str]| all.iter().any(|w| l.contains(w));
                let shapes = |l: &str| {
                    // A dimension or a table in it has words the reader counts only.
                    drawing
                        && has(
                            l,
                            &["geometry entities", "not rendered", "linework rendered"],
                        )
                        && !has(l, &["DIMENSION", "TABLE", "IMAGE", "LEADER", "INSERT"])
                };
                let mut gaps = read.text.lines().filter(|l| l.starts_with("NOT READ: "));
                source.whole = (drawing || read.pictures.is_empty()) && gaps.all(shapes);
                // Once with the place before each line, as read_document
                // shows it, and once without.
                let _ = write!(source.text, "\n{}\n", read.text);
                for line in read.text.lines() {
                    let line = line.split_once('\t').map_or(line, |(_, l)| l);
                    source.text.push_str(line);
                    source.text.push('\n');
                }
                source.text.push_str(&read.rows);
            }
            Err(_) => source.whole = !source.text.is_empty(),
        }
        Ok((source, opened))
    }

    /// A machine-evaluated threshold needs an observable quotation even
    /// when the document reader could extract only part of a drawing.
    pub(crate) fn verify_limit(&mut self, g: &Given) -> Result<(), String> {
        self.show(&g.document, &g.quote, &g.value)?;
        if g.document == BRIEF {
            return Ok(());
        }
        let path = absolute(&self.desk.task.workdir, &g.document);
        if g.file()
            && matches!(self.read.get(&path),Some(Ok(source)) if quoted_in(&source.text,&g.quote))
        {
            Ok(())
        } else {
            Err(format!(
                "Cannot verify the quotation for {} in {}",
                g.name, g.document
            ))
        }
    }

    /// Why `quote` does not show `value` in `document`, if it does not. What
    /// the harness cannot look into (a picture, an application, a standard
    /// that is not there) is left to the two who read it.
    pub fn show(&mut self, document: &str, quote: &str, value: &str) -> Result<(), String> {
        if [CALC, APPLICATION, STANDARD].contains(&document) {
            return Ok(());
        }
        if !holds(quote, value) {
            return Err(unheld(quote, value));
        }
        if let Some(name) = named(quote, value) {
            return Err(format!(
                "{value:?} stands in the quote only inside {name:?}: give the value as it is written there, {name:?} with no unit. A number taken out of a name is worked out, not read"
            ));
        }
        self.stands(document, quote).map(|_| ())
    }

    /// Whether the words stand in the document: `false` where it could be read
    /// only in part and they are not in that part. `Err` where they do not, or
    /// it is no source.
    pub fn stands(&mut self, document: &str, quote: &str) -> Result<bool, String> {
        let missing =
            format!("the words {quote:?} are not in {document}: copy them as they stand there");
        if document == BRIEF {
            let there = quoted_in(&self.desk.task.instruction, quote);
            return if there { Ok(true) } else { Err(missing) };
        }
        let path = absolute(&self.desk.task.workdir, document);
        let desk = self.desk;
        if !self.read.contains_key(&path) && !desk.made(std::slice::from_ref(&path))?.is_empty() {
            return Err(format!("{document} was written in this run, so it is no source: name the project's own document it comes from, or {BRIEF}, {CALC}, {APPLICATION}, or {STANDARD} for what is common knowledge of the trade. What was in an archive of the project is taken out of it with its own date, as unzip and tar do"));
        }
        let source = self.read.entry(path);
        let source = source.or_insert_with_key(|path| Sources::open(desk, path));
        match source {
            Err(e) => Err(format!("{document} cannot be read: {e}. Name a file by its path, or write {BRIEF} for the task's instructions, {CALC}, {APPLICATION} or {STANDARD}")),
            Ok(s) if quoted_in(&s.text, quote) => Ok(true),
            Ok(s) if !s.whole => Ok(false),
            Ok(_) => Err(missing),
        }
    }
}

pub(crate) fn unheld(quote: &str, value: &str) -> String {
    format!("the quote {quote:?} does not hold the value {value:?}")
}

/// Why a given cannot go to the auditor yet, if it cannot.
fn prove(sources: &mut Sources, given: &Given, claims: &[Claim]) -> Result<(), String> {
    let claim = claims.iter().find(|c| c.id == given.claim);
    if claim.is_none() && !given.claim.is_empty() && !claims.is_empty() {
        return Err(format!("the survey has no claim {}", given.claim));
    }
    if let Some(claim) = claim.filter(|_| given.because.is_empty()) {
        if !claim.states(given) {
            return Err(format!(
                "it differs from what the task's instructions say ({:?}): say in because why its source governs",
                claim.quote
            ));
        }
        if claim.contradicted() {
            return Err("the files say otherwise: say in because why the task's instructions govern, or take the files' value".to_string());
        }
    }
    if given.document != CALC {
        return sources.show(&given.document, &given.quote, &given.value);
    }
    let books = sources.desk.board.books();
    let mut why = format!("no workbook of yours has the line {:?}", given.place);
    for ((_, path), text) in books.iter().filter(|((agent, _), _)| agent == LEAD) {
        let book = om_calc::Book::read(text).map_err(|e| format!("{path}: {e}"))?;
        if !book.names().contains(&given.place) {
            continue;
        }
        if let Some((_, open)) = book.open().into_iter().find(|(n, _)| *n == given.place) {
            return Err(format!(
                "the line {} may not be used yet: {open}",
                given.place
            ));
        }
        match book.value(&given.place, &given.unit) {
            Err(e) => why = e.to_string(),
            Ok(worked) => {
                let stated = om_calc::Rat::parse(&given.value).map_err(|e| e.to_string())?;
                // As it is written down, rounded to three figures or more.
                let apart = stated.sub(&worked).map_err(|e| e.to_string())?.abs();
                let most = worked.abs().mul(&om_calc::Rat::ratio(1, 200));
                if apart <= most.map_err(|e| e.to_string())? {
                    return Ok(());
                }
                why = format!("the line {} is not {}", given.place, given.amount());
            }
        }
    }
    Err(why)
}

/// Sets where each given that is not certified stands by what was read, and
/// gives those that still are not.
fn judge(desk: &Desk, claims: &[Claim]) -> Result<Vec<Given>, String> {
    let report = desk.board.sitrep().ok_or("there is no master report")?;
    let mut left = Vec::new();
    for given in report.givens {
        if given.standing.certified() {
            continue;
        }
        let (readings, anew) = desk.board.readings(&given.name);
        let claim = claims.iter().find(|c| c.id == given.claim);
        let standing = stands(&given, &readings, claim, anew);
        if standing != given.standing {
            desk.board.stand(&given.name, standing.clone())?;
        }
        if !standing.certified() {
            left.push(given);
        }
    }
    Ok(left)
}

/// Every given with its standing, and whether all are certified.
fn told(desk: &Desk, left: &[Given]) -> Result<String, String> {
    let report = desk.board.sitrep().ok_or("there is no master report")?;
    let lines: Vec<String> = report.givens.iter().map(Given::render).collect();
    let all = list("The givens", &lines);
    if left.is_empty() {
        return Ok(format!(
            "CERTIFIED: every given may be built on. A given you change is a claim again.\n{all}"
        ));
    }
    let mut out = format!("NOT CERTIFIED: {} of {} givens. Go back to the source of each before you do anything else: the auditor may be right.\n", left.len(), lines.len());
    for given in left {
        let (readings, _) = desk.board.readings(&given.name);
        let _ = writeln!(
            out,
            "- {} = {} [{}, {}]",
            given.name,
            given.amount(),
            given.document,
            given.place
        );
        for (n, reading) in readings.iter().enumerate() {
            let _ = writeln!(
                out,
                "  reading {} of the auditor: {}",
                n + 1,
                reading.words()
            );
        }
    }
    out.push_str("File the report again with the value the governing source gives, or make its what plainer if the auditor read another thing, and call certify_givens. After two readings, a given that you file again with because, naming the documents that settle it, is taken as settled and marked so. That does not hold for the instructions' own value against a document of the project that the auditor read or names: no reason of yours settles that, and calling the sentence an order does not either. File the document's value. Only where the instructions say in words that their value is to be used whatever the files say, quote those words. One that no document settles does not go to a package: put it in open, and have the deliverable say so.\n");
    Err(out + &all)
}

/// What the auditor is told: what to find, never what was found.
fn brief(desk: &Desk, round: u32, asked: &[Given]) -> String {
    let mut out = format!(
        "# The givens to read, reading {round}\n\nFind the value of each of these for the task below, from the project's own documents. Nothing of what others found is told you.\n\n## What to find\n"
    );
    for given in asked {
        let _ = writeln!(out, "- {}: {}", given.name, given.what);
        let (readings, _) = desk.board.readings(&given.name);
        if let Some(last) = readings.last() {
            // In an order that does not say whose is whose.
            let mut two = [
                last.words(),
                format!("{} [{}, {}]", given.amount(), given.document, given.place),
            ];
            two.sort();
            let _ = writeln!(out, "  Two readers differ on it: {}; and {}. Go to both places, and say which governs and why in doubts.", two[0], two[1]);
        }
    }
    let _ = writeln!(
        out,
        "\n## The task, as it was given\n{}",
        desk.task.instruction
    );
    out
}

/// What keeps the givens of the report from the auditor.
fn amiss(desk: &Desk, givens: &[Given], claims: &[Claim]) -> Vec<String> {
    let mut found: Vec<String> = unanswered(claims, givens)
        .iter()
        .map(|c| {
            format!(
                "no given answers claim {} (name it in the given's claim):\n{}",
                c.id,
                c.render()
            )
        })
        .collect();
    let mut sources = Sources::new(desk);
    for given in givens.iter().filter(|g| !g.standing.certified()) {
        if let Err(why) = prove(&mut sources, given, claims) {
            found.push(format!("{}: {why}", given.name));
        }
    }
    found
}

/// What a report just filed still owes before its givens can be certified,
/// in the words [`certify`] would refuse it with; nothing before the survey.
pub fn owed(desk: &Desk) -> Option<String> {
    let claims = desk.board.claims()?;
    let found = amiss(desk, &desk.board.sitrep()?.givens, &claims);
    (!found.is_empty()).then(|| {
        format!(
            "certify_givens will not take this report yet. Put these right first:\n- {}",
            found.join("\n- ")
        )
    })
}

/// Certifies the givens of the master report, or says what keeps them from it.
pub fn certify(desk: &Arc<Desk>, minutes: u64, ends: Instant) -> Result<String, String> {
    let report = desk.board.sitrep();
    let report = report.ok_or("there is no master report yet; file it with the sitrep tool")?;
    surveyed(desk)?;
    let claims = desk.board.claims().unwrap_or_default();
    let refused = amiss(desk, &report.givens, &claims);
    if !refused.is_empty() {
        return Err(format!(
            "Nothing was given to the auditor yet. Put these right in the report first:\n- {}",
            refused.join("\n- ")
        ));
    }
    let left = judge(desk, &claims)?;
    let asked: Vec<Given> = left
        .iter()
        .filter(|g| desk.board.readings(&g.name).0.len() < READINGS)
        .cloned()
        .collect();
    if asked.is_empty() {
        return told(desk, &left);
    }
    let time_left = ends.saturating_duration_since(Instant::now());
    if time_left < LEAST_TO_SIGN {
        return Err("too little time is left for the auditor to read the givens".to_string());
    }
    let limit = time(minutes, time_left);
    let round = desk.board.next_reading();
    let mut reads = desk.board.surveyed();
    let files = report.givens.iter().filter(|g| g.file());
    reads.extend(files.map(|g| absolute(&desk.task.workdir, &g.document)));
    reads.sort();
    reads.dedup();
    let mut packet = Packet {
        scope: GIVENS.to_string(),
        role: Role::Reader,
        round,
        brief: brief(desk, round, &asked),
        owns: Vec::new(),
        check: String::new(),
        root: Packet::root_of(&Packet::agent_of(GIVENS, Role::Reader)),
        apps: asked.iter().any(|g| g.document == APPLICATION),
        uid: desk.uid(),
        sums: String::new(),
        allocation: Allocation::default(),
    };
    // What this run wrote is no document of the project, and would tell the
    // auditor what was found.
    let mut there = reads.clone();
    if desk.task.workdir != "/" {
        there.push(absolute(&desk.task.workdir, ""));
    }
    let made = desk.made(&there)?;
    reads.retain(|path| !made.contains(path));
    workspace::prepare(desk, &packet, &reads, workspace::Base::Real)?;
    workspace::leave_out(&desk.session, &packet.root, &made)?;
    packet.brief.push_str(&readable(desk, &packet, &reads)?);
    green(desk, &packet)?;
    desk.board.ask(asked.into_iter().map(|g| g.name).collect());
    team::start(desk, GIVENS, &[], move |desk, _| {
        let said = watched(desk, &[packet.name()], |mut ends| {
            desk.meters.open(&packet, Instant::now() + limit);
            run(desk, &packet, limit, ends.pop())
        })?;
        let silent = !desk.board.asked().is_empty();
        desk.board.ask(Vec::new());
        if silent {
            let why = said.err().unwrap_or("it filed nothing".to_string());
            return Err(format!(
                "The auditor filed no reading: {}",
                clip(&why, 1_000)
            ));
        }
        let left = judge(desk, &claims)?;
        told(desk, &left)
    })
}

/// Files what the auditor read, all it was asked for in one call.
pub fn file(desk: &Desk, packet: &Packet, mut readings: Vec<Reading>) -> Result<String, String> {
    let asked = desk.board.asked();
    if asked.is_empty() {
        return Err("your readings are filed already; call finish".to_string());
    }
    let named = |name: &String| readings.iter().filter(|r| r.name == *name).count();
    let lost: Vec<String> = asked.iter().filter(|n| named(n) != 1).cloned().collect();
    if !lost.is_empty() || readings.len() != asked.len() {
        return Err(format!(
            "file each given you were asked for once, and no other: {}. Amiss: {}",
            asked.join(", "),
            if lost.is_empty() {
                "one that was not asked for".to_string()
            } else {
                lost.join(", ")
            }
        ));
    }
    let mut sources = Sources::new(desk);
    let mut refused = Vec::new();
    for r in readings.iter_mut().filter(|r| !r.value.is_empty()) {
        if ![BRIEF, CALC, APPLICATION, STANDARD].contains(&r.document.as_str()) {
            r.document = packet.named(&desk.task.workdir, &r.document);
        }
        if let Err(why) = sources.show(&r.document, &r.quote, &r.value) {
            refused.push(format!("{}: {why}", r.name));
        } else if let Some(why) = r.owes() {
            refused.push(format!("{}: {why}", r.name));
        }
    }
    if !refused.is_empty() {
        return Err(format!("nothing is filed yet:\n- {}", refused.join("\n- ")));
    }
    desk.board.read_givens(&packet.name(), readings)?;
    Ok("Your readings are filed. Call finish.".to_string())
}

/// Why the whole may not be signed over its givens, if it may not.
pub fn unsettled(desk: &Desk) -> Option<String> {
    let givens = desk.board.sitrep()?.givens;
    let packages = desk.board.packages();
    let used = |g: &&Given| packages.values().any(|p| p.givens.contains(&g.name));
    let left: Vec<String> = givens
        .iter()
        .filter(|g| !g.standing.certified() && used(g))
        .map(|g| g.name.clone())
        .collect();
    (!left.is_empty()).then(|| {
        format!(
            "packages rest on givens that are not certified: {}; call certify_givens first",
            left.join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::givens::{Standing, Stated};
    use crate::stand::{self, Stand};
    use crate::workspace::Opening;
    use std::os::unix::fs::PermissionsExt as _;
    use std::time::Duration;

    #[test]
    fn candidate_bounds_are_scoped_and_replaceable() {
        let mut lab = stand::desk("Gap must not exceed 5 mm.");
        stand::with_readers(&mut lab);
        let path = lab.file("release.md", b"Gap shall not exceed 4 mm.\n");
        let run = || survey(&lab.desk, &[], Instant::now() + Duration::from_secs(30)).unwrap();
        let result = run();
        assert!(
            result.contains("<= 5 mm") && result.contains("<= 4 mm"),
            "{result}"
        );
        let graph = crate::context::Graph::lead(&lab.desk);
        let hit = graph.about(&graph.slice(""), "limit-2");
        assert!(
            hit.contains(&path) && hit.contains("unverified limit") && hit.contains("line=1"),
            "{hit}"
        );
        assert!(lab.desk.board.sitrep().is_none());
        let key = lab.desk.board.limits()[1].key.clone();
        assert!(crate::gate::preflight(&lab.desk, &lab.desk.session).contains("2 unreviewed"));
        lab.report(&serde_json::json!({"objective":"Check","environment":"shop","open":["review"],"requirements":[{"id":"R","text":"Gap","check":"measure"}],
            "limit_reviews":[{"key":key,"status":"linked","requirement":"R","because":"released"}]}).to_string());
        let saved = lab.desk.board.sitrep().unwrap();
        assert!(lab
            .desk
            .board
            .limit_coverage()
            .unwrap()
            .contains("1 linked"));
        let graph = crate::context::Graph::lead(&lab.desk);
        assert!(graph.about(&graph.slice(""), "limit-2").contains("measure"));
        lab.file("release.md", b"Gap shall not exceed 4 mm.\nRevision C");
        run();
        assert!(lab
            .desk
            .board
            .limit_coverage()
            .unwrap()
            .contains("2 unreviewed"));
        assert!(lab.desk.board.report(saved).unwrap_err().contains("stale"));
        lab.file("release.md", b"Review manually.\n");
        run();
        assert_eq!(lab.desk.board.limits().len(), 1);
    }

    /// Readers that print `said` whatever they are given.
    fn readers(stand: &mut Stand, said: &str) {
        let python = stand.folder.join("reader.sh");
        std::fs::write(&python, format!("#!/bin/sh\necho '{said}'\n")).unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let folder = stand.folder.clone();
        stand.change().settings.readers = Some(crate::documents::Readers { python, folder });
    }

    fn given(json: &str) -> Given {
        let text = format!(r#"{{"name": "q", "what": "w", {json}}}"#);
        Given::read(&om_json::parse(text.as_bytes()).unwrap()).unwrap()
    }

    /// A workbook the lead keeps: the line q = 2 m, rechecked, and r = 2 m,
    /// with no second route.
    fn book(stand: &Stand, agent: &str) {
        let mut book = om_calc::Book::new();
        let mut text = String::new();
        for line in [
            r#"{"given":"a","value":"1","unit":"m","source":"brief"}"#,
            r#"{"line":"q","formula":"2*a","unit":"m"}"#,
            r#"{"recheck":"q","formula":"sqrt(2*a*2*a)"}"#,
            r#"{"line":"r","formula":"a + a","unit":"m"}"#,
        ] {
            let node = om_json::parse(line.as_bytes()).unwrap();
            let entry = om_calc::Entry::from_json(&node, line.as_bytes()).unwrap();
            let shown = book.add(&entry).unwrap();
            text.push_str(&entry.to_json(&shown));
            text.push('\n');
        }
        stand.desk.board.book(agent, "/app/calc", &text);
    }

    /// The survey reads the project's own files: none that was asked for, that
    /// this run wrote, that no reader takes, or that comes back cut.
    #[test]
    fn the_survey_reads_the_projects_files_and_names_the_rest() {
        let mut stand = stand::desk("Size it.");
        readers(&mut stand, "{}");
        let basis = stand.file("basis.md", b"2 m\n");
        let large = stand.file("table.csv", &[b'1'; 9_000]);
        let second = stand.file("zone.csv", &[b'2'; 9_000]);
        let photo = stand.file("photo.png", b"x");
        let cut = stand.file("cut-log.txt", b"x");
        let asked = stand.file("out.csv", b"x");
        let opening = Opening::read(&stand.desk.session, &stand.app()).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let written = stand.file("mine.txt", b"x");
        stand.change().opening = opening;
        stand.change().deliverables = vec![asked.clone()];
        let ends = Instant::now() + Duration::from_secs(60);
        let out = survey(&stand.desk, std::slice::from_ref(&basis), ends).unwrap();
        let under = |head: &str| {
            let (_, rest) = out.split_once(&format!("\n## {head}")).unwrap_or_default();
            rest.split("\n\n").next().unwrap_or_default().to_string()
        };
        let (read, left) = (under("Read"), under("Not read by the survey"));
        assert_eq!(read.matches(&basis).count(), 1, "{out}");
        assert!(read.contains(&large) && read.contains(&second), "{out}");
        assert!(left.contains(&photo) && left.contains(&cut), "{out}");
        assert!(!read.contains(&asked) && !left.contains(&asked), "{out}");
        assert!(!read.contains(&written) && under("Written").contains(&written));
        assert!(stand.desk.board.surveyed().contains(&basis));
    }

    #[test]
    fn a_survey_takes_sixty_files_and_names_the_others() {
        let mut stand = stand::desk("Size it.");
        readers(&mut stand, "{}");
        for n in 0..SURVEY_FILES + 1 {
            stand.file(&format!("f{n:02}.txt"), b"x");
        }
        let ends = Instant::now() + Duration::from_secs(60);
        survey(&stand.desk, &[], ends).unwrap();
        assert_eq!(stand.desk.board.surveyed().len(), SURVEY_FILES);
    }

    #[test]
    fn a_survey_takes_no_more_bytes_than_its_bound() {
        let mut stand = stand::desk("Size it.");
        readers(&mut stand, "{}");
        // A frame of the evaluator's carries at most 32 MiB.
        let part = vec![b'1'; SURVEY_BYTES / 4];
        for name in ["a.txt", "b.txt", "c.txt", "d.txt"] {
            stand.file(name, &part);
        }
        stand.file("e.txt", b"x");
        let ends = Instant::now() + Duration::from_secs(300);
        let out = survey(&stand.desk, &[], ends).unwrap();
        assert_eq!(stand.desk.board.surveyed().len(), 4, "{out}");
        assert!(out.contains("e.txt"), "{out}");
    }

    /// A quote is looked for in the document it names; only what cannot be
    /// looked into is left to those who read it.
    #[test]
    fn a_quote_that_is_not_in_its_document_is_refused() {
        let mut stand = stand::desk("Take 4 m.");
        stand.file("basis.md", b"depth 2 m\n");
        stand.file("empty.md", b"");
        stand.file("binary.dat", b"\xff\x00 depth");
        let opening = Opening::read(&stand.desk.session, &stand.app()).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        stand.file("mine.md", b"depth 3 m\n");
        stand.change().opening = opening;
        let cases = [
            ("basis.md", "depth 2 m", "2", true),
            ("basis.md", "depth 3 m", "3", false),
            ("basis.md", "depth 2 m", "5", false),
            ("empty.md", "depth 3 m", "3", true),
            ("binary.dat", "depth 3 m", "3", true),
            ("gone.md", "depth 3 m", "3", false),
            ("mine.md", "depth 3 m", "3", false),
            (BRIEF, "Take 4 m", "4", true),
            (BRIEF, "Take 5 m", "5", false),
            (STANDARD, "of 3", "3", true),
        ];
        let mut sources = Sources::new(&stand.desk);
        for (document, quote, value, shown) in cases {
            let said = sources.show(document, quote, value);
            assert_eq!(said.is_ok(), shown, "{document} {quote} {value}: {said:?}");
        }
        // A reader says whether what it gave is all of the file.
        for (said, whole) in [
            (r#"{"lines":[{"text":"depth 2 m"}]}"#, true),
            (
                r#"{"lines":[{"text":"depth 2 m"}],"unread":[{"reason":"a picture"}]}"#,
                false,
            ),
            ("not json", true),
        ] {
            readers(&mut stand, said);
            stand.change().sources = Texts::default();
            let mut sources = Sources::new(&stand.desk);
            assert_eq!(sources.show("basis.md", "depth 2 m", "2"), Ok(()), "{said}");
            let other = sources.show("basis.md", "depth 9 m", "9");
            assert_eq!(other.is_ok(), !whole, "{said}: {other:?}");
        }
    }

    /// What must hold before the auditor is given a value: it answers the
    /// claim it names, says why where it differs, and a value of the workbook
    /// is that line's, rechecked.
    #[test]
    fn a_given_that_does_not_hold_up_is_not_given_to_the_auditor() {
        let stand = stand::desk("Take 4 m.");
        book(&stand, LEAD);
        let claim = |id: &str, value: &str, against: bool| {
            let other = Stated {
                value: "9".to_string(),
                unit: "m".to_string(),
                document: "basis.md".to_string(),
                revision: String::new(),
                place: "1".to_string(),
                text: "9 m".to_string(),
                loose: false,
            };
            Claim {
                id: id.to_string(),
                quote: format!("{value} m"),
                sentence: String::new(),
                value: value.to_string(),
                unit: "m".to_string(),
                same: Vec::new(),
                others: if against { vec![other] } else { Vec::new() },
            }
        };
        let claims = [claim("C1", "4", false), claim("C2", "4", true)];
        let brief =
            r#""value": "4", "unit": "m", "document": "brief", "place": "1", "quote": "Take 4 m""#;
        let other =
            r#""value": "5", "unit": "m", "document": "standard", "place": "1", "quote": "5 m""#;
        let calc = |place: &str, value: &str| {
            format!(r#""value": "{value}", "unit": "m", "document": "calc", "place": "{place}""#)
        };
        for (json, claims, held) in [
            (brief.to_string(), &claims[..], true),
            (format!(r#"{brief}, "claim": "C1""#), &claims, true),
            (format!(r#"{brief}, "claim": "C7""#), &claims, false),
            (format!(r#"{brief}, "claim": "C7""#), &[], true),
            (format!(r#"{brief}, "claim": "C2""#), &claims, false),
            (
                format!(r#"{brief}, "claim": "C2", "because": "b""#),
                &claims,
                true,
            ),
            (format!(r#"{other}, "claim": "C1""#), &claims, false),
            (
                format!(r#"{other}, "claim": "C1", "because": "b""#),
                &claims,
                true,
            ),
            (calc("q", "2"), &[], true),
            // As written down: within half a part in a hundred of the line.
            (calc("q", "2.01"), &[], true),
            (calc("q", "2.02"), &[], false),
            (calc("r", "2"), &[], false),
            (calc("s", "2"), &[], false),
        ] {
            let given = given(&json);
            let said = prove(&mut Sources::new(&stand.desk), &given, claims);
            assert_eq!(said.is_ok(), held, "{json}: {said:?}");
        }
        let other = stand::desk("t");
        book(&other, "pumps");
        let given = given(&calc("q", "2"));
        assert!(prove(&mut Sources::new(&other.desk), &given, &[]).is_err());
    }

    const REPORT: &str = r#"{"objective": "o", "environment": "e",
        "requirements": [{"id": "R1", "text": "a", "check": "c"}],
        "givens": [{"name": "depth", "what": "w", "value": "2", "unit": "m",
                "document": "basis.md", "place": "1", "quote": "depth 2 m"},
            {"name": "load", "what": "w", "value": "5", "unit": "kPa", "document": "brief",
                "place": "1", "quote": "5 kPa"}]}"#;

    /// One call files every given that was asked for, each once, and each with
    /// a quote that is there.
    #[test]
    fn the_auditor_files_what_it_was_asked_and_nothing_else() {
        let stand = stand::desk("Take 5 kPa.");
        stand.file("basis.md", b"depth 2 m\n");
        let packet = stand.packet(GIVENS, Role::Reader, &[], "");
        let reading = |name: &str, value: &str, quote: &str, document: &str| Reading {
            name: name.to_string(),
            value: value.to_string(),
            unit: "m".to_string(),
            document: document.to_string(),
            place: "1".to_string(),
            quote: quote.to_string(),
            ..Reading::default()
        };
        let depth = reading("depth", "2", "depth 2 m", "basis.md");
        let load = reading("load", "", "", "");
        assert!(file(&stand.desk, &packet, vec![depth.clone()]).is_err());
        stand.desk.board.ask(vec!["depth".into(), "load".into()]);
        for refused in [
            vec![depth.clone()],
            vec![depth.clone(), depth.clone()],
            vec![depth.clone(), load.clone(), reading("x", "", "", "")],
            vec![reading("depth", "3", "depth 3 m", "basis.md"), load.clone()],
            // Read in no file, and nothing said of what a file states.
            vec![reading("depth", "2", "2", STANDARD), load.clone()],
        ] {
            assert!(
                file(&stand.desk, &packet, refused.clone()).is_err(),
                "{refused:?}"
            );
        }
        assert_eq!(stand.desk.board.asked().len(), 2);
        file(&stand.desk, &packet, vec![depth, load]).unwrap();
        assert!(stand.desk.board.asked().is_empty());
        assert_eq!(stand.desk.board.readings("depth").0.len(), 1);
    }

    #[test]
    fn packages_may_not_rest_on_a_given_that_is_not_certified() {
        let stand = stand::desk("t");
        assert_eq!(unsettled(&stand.desk), None);
        stand.report(REPORT);
        assert_eq!(unsettled(&stand.desk), None);
        stand.package(
            "p",
            &[],
            &["R1"],
            crate::board::State::Certified("s".into()),
        );
        let mut package = stand.desk.board.package("p").unwrap();
        package.givens = vec!["depth".to_string()];
        stand.desk.board.put("p", package).unwrap();
        assert!(unsettled(&stand.desk).unwrap().contains("depth"));
        stand
            .desk
            .board
            .stand("depth", Standing::Confirmed)
            .unwrap();
        assert_eq!(unsettled(&stand.desk), None);
    }

    /// The whole way: the auditor is asked, reads a copy that holds the
    /// project's files and none of this run's, and the givens stand or fall.
    #[test]
    fn the_auditor_reads_the_givens_and_they_stand_as_it_read_them() {
        let _one = stand::alone(GIVENS);
        let mut stand = stand::desk("Take 5 kPa. Size it.");
        stand.file("basis.md", b"depth 2 m\n");
        let outside = stand.folder.join("ref.md").display().to_string();
        std::fs::write(&outside, b"depth 2 m\n").unwrap();
        let opening = Opening::read(&stand.desk.session, &stand.app()).unwrap();
        stand.change().opening = opening;
        std::thread::sleep(Duration::from_millis(20));
        let notes = stand.file("notes.md", b"mine\n");
        stand.report(REPORT);
        // A file of another folder that the survey read is given to him too.
        readers(&mut stand, "{}");
        let first = Instant::now() + Duration::from_secs(60);
        survey(&stand.desk, std::slice::from_ref(&outside), first).unwrap();
        let readings = r#"{"readings": [
            {"name": "depth", "value": "2", "unit": "m", "document": "basis.md",
                "place": "1", "quote": "depth 2 m"},
            {"name": "load", "value": "2", "unit": "kPa", "document": "basis.md",
                "place": "1", "quote": "depth 2 m", "doubts": "d"}]}"#;
        let again = r#"{"readings": [{"name": "load", "value": "2", "unit": "kPa",
            "document": "basis.md", "place": "1", "quote": "depth 2 m", "doubts": "d"}]}"#;
        let asked = stand::model(&mut stand, move |n, _| match n {
            0 => ("file_givens", readings.to_string()),
            2 => ("file_givens", again.to_string()),
            _ => ("finish", stand::FINISH.to_string()),
        });
        let soon = Instant::now() + LEAST_TO_SIGN - Duration::from_secs(5);
        assert!(certify(&stand.desk, 5, soon).is_err());
        assert!(asked.lock().unwrap().is_empty());

        let ends = Instant::now() + LEAST_TO_SIGN * 4;
        let why = certify(&stand.desk, 5, ends);
        let why = why.unwrap_err();
        assert!(why.contains("NOT CERTIFIED: 1 of 2"), "{why}");
        assert!(why.contains("reading 1 of the auditor: 2"), "{why}");
        let givens = stand.desk.board.sitrep().unwrap().givens;
        assert_eq!(givens[0].standing, Standing::Confirmed);
        assert!(matches!(givens[1].standing, Standing::Disputed(_)));
        assert!(stand.desk.board.asked().is_empty());
        let root = Packet::root_of(&Packet::agent_of(GIVENS, Role::Reader));
        assert!(std::path::Path::new(&format!("{root}{}/basis.md", stand.app())).exists());
        assert!(!std::path::Path::new(&format!("{root}{notes}")).exists());
        assert!(std::path::Path::new(&format!("{root}{outside}")).exists());
        let _ = std::fs::remove_dir_all(root);
        // A given is read twice; after that the auditor is not asked again.
        for _ in 0..2 {
            let why = certify(&stand.desk, 5, ends).unwrap_err();
            assert!(why.contains("reading 2 of the auditor"), "{why}");
        }
        assert_eq!(asked.lock().unwrap().len(), 4);
        let root = Packet::root_of(&Packet::name_of(GIVENS, Role::Reader, 2));
        let _ = std::fs::remove_dir_all(root);
    }
}
