//! The whole answer worked again by one who saw nothing of the first.
//!
//! Provenance: written in this repository (packet BLIND-1, 2026-12-28). No
//! source file is carried. Cause: a recorded run of the practice task read a
//! water depth of 1.6 m where 2.15 m press on the wall, rechecked the thrust
//! by another formula from the same 1.6 m, and called it proved (ONE_MIND.md
//! section 8.4.80). A recheck in the calculator shares the inputs of the line
//! it checks, so it finds a slip in the working and never one in the reading.
//!
//! [`work`] starts one agent with a context of its own. It gets the task's
//! words and the project's files, writes the task's data files again in its
//! own workspace, and reports the inputs it used. It is not told that a first
//! answer says anything, and what this run wrote is not in its workspace.
//! Where the container allows it, those files are also closed to its programs
//! while it works. A script then sets the two answers side by side, value by
//! value under its name, and the lead settles what differs from the sources.
//! What still differs at the end is said in the final answer.
//!
//! What this cannot find: a mistake both make, which one model asked twice
//! does make, and anything handed in that is no JSON, CSV or Excel file and
//! no archive of these ([`values`]; the last three since 2026-12-30, gap G7).
//! For the rest the lead has the second's report and compares by eye.

use crate::coordinate::watched;
use crate::delegate::{green, list, readable, run};
use crate::deliverables::quoted;
use crate::meter::Allocation;
use crate::packet::{absolute, clip, within, Packet, Role};
use crate::plan::Desk;
use crate::session::Session;
use crate::workspace;
use om_calc::num::written;
use om_calc::Rat;
use om_json::{Node, Value};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

/// The agent's name, and that of its workspace.
pub const SECOND: &str = "second-route";
/// With less time than this left, no second route is asked for or started.
pub const LEAST: Duration = Duration::from_secs(15 * 60);
/// Two numbers agree when they differ by at most one part in this many.
const ONE_IN: i64 = 100;
/// The most values listed one by one, to the lead and in the final answer.
const LISTED: usize = 40;
/// The most of the second's report the lead is shown.
const REPORT_BYTES: usize = 12_000;
/// Longer texts, and those of several words, are prose and not results.
const WORD_BYTES: usize = 64;
/// Folders of the system, never a project's.
const SYSTEM: [&str; 12] = [
    "/", "/bin", "/dev", "/etc", "/home", "/lib", "/opt", "/proc", "/root", "/tmp", "/usr", "/var",
];
/// A whole task is more work than a package.
const ALLOCATION: Allocation = Allocation {
    replies: 300,
    output_tokens: 250_000,
    program_minutes: 60,
    program_seconds: 300,
};

/// What the second gave: each file's values, by the file's path.
#[derive(Clone, Debug, Default)]
pub struct Second {
    files: BTreeMap<String, Leaves>,
    /// Why it ended before its time, if it did.
    broke: Option<String>,
}

#[cfg(test)]
impl Second {
    /// A second route that gave `json` for the file `path`.
    pub(crate) fn of(path: &str, json: &str) -> Second {
        let files = BTreeMap::from([(path.to_string(), leaves(json.as_bytes()).unwrap())]);
        Second { files, broke: None }
    }
}

/// The results of a file by their place in it: numbers as written, texts
/// of one word, a number with its unit; `None` for a text of another kind,
/// which is not compared.
pub(crate) type Leaves = BTreeMap<String, Option<String>>;

/// Two answers side by side.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Compared {
    pub agree: usize,
    /// Name, the first's value, the second's.
    pub differ: Vec<(String, String, String)>,
    /// What the second did not give.
    pub alone: Vec<String>,
    /// What both gave, and no script can set side by side.
    pub unread: Vec<String>,
    /// What only the second gave.
    pub only_second: Vec<String>,
}

impl Compared {
    fn all(&self) -> usize {
        self.agree + self.differ.len() + self.alone.len()
    }
}

/// How an element of a list is called: by its own name where every element
/// has one and no two the same, or else by its number. Two who list the same
/// things in another order are then still compared thing by thing.
fn element_names(items: &[Node]) -> Vec<String> {
    for key in ["id", "name", "label", "tag", "mark", "case"] {
        let names: Vec<&str> = items
            .iter()
            .filter_map(|i| i.get(key)?.value.as_str())
            .collect();
        let mut once = names.clone();
        once.sort_unstable();
        once.dedup();
        if names.len() == items.len() && once.len() == names.len() {
            return names.into_iter().map(str::to_string).collect();
        }
    }
    (0..items.len()).map(|i| i.to_string()).collect()
}

fn gather(node: &Node, bytes: &[u8], at: &str, out: &mut Leaves) {
    let under = |name: &str| {
        if at.is_empty() {
            name.to_string()
        } else {
            format!("{at}.{name}")
        }
    };
    match &node.value {
        Value::Object(members) => {
            for m in members {
                gather(&m.value, bytes, &under(&m.key), out);
            }
        }
        Value::Array(items) => {
            for (item, name) in items.iter().zip(element_names(items)) {
                gather(item, bytes, &format!("{at}[{name}]"), out);
            }
        }
        Value::Str(text) => {
            out.insert(at.to_string(), word(text.trim()));
        }
        Value::Null | Value::Bool(_) | Value::Number { .. } => {
            let raw = String::from_utf8_lossy(node.bytes(bytes)).into_owned();
            out.insert(at.to_string(), Some(raw));
        }
    }
}

/// A text as it is compared: one word, or a number and its unit.
fn word(text: &str) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    match words[..] {
        _ if text.len() > WORD_BYTES => None,
        [] => Some(String::new()),
        [one] => Some(one.to_string()),
        [number, unit] if Rat::parse(number).is_ok() => Some(format!("{number} {unit}")),
        _ => None,
    }
}

fn leaves(bytes: &[u8]) -> Result<Leaves, String> {
    let node = om_json::parse(bytes).map_err(|e| e.to_string())?;
    let mut out = Leaves::new();
    gather(&node, bytes, "", &mut out);
    Ok(out)
}

/// Whether two values say the same: numbers within one part in [`ONE_IN`],
/// anything else word for word but for its capitals. Of two values with a
/// unit, which [`compare`] has found to be the same, the numbers are taken.
fn same(a: &str, b: &str) -> bool {
    let number = |v| str::split(v, ' ').next().unwrap_or(v);
    let (Ok(x), Ok(y)) = (Rat::parse(number(a)), Rat::parse(number(b))) else {
        return a.eq_ignore_ascii_case(b);
    };
    let near = || {
        let apart = x.sub(&y)?.abs().mul(&Rat::int(ONE_IN))?;
        Ok::<bool, om_calc::Refused>(apart <= x.abs().max(y.abs()))
    };
    near().unwrap_or(false)
}

fn compare(first: &Leaves, second: &Leaves) -> Compared {
    // Whether `name` holds further values in `file`.
    let group = |file: &Leaves, name: &str| {
        [".", "["].iter().any(|mark| {
            let under = format!("{name}{mark}");
            file.range(under.clone()..)
                .next()
                .is_some_and(|(k, _)| k.starts_with(&under))
        })
    };
    let unit = |v: &str| v.split_once(' ').map(|(_, unit)| unit.to_string());
    let mut out = Compared::default();
    for (name, value) in first {
        match (value, second.get(name)) {
            (_, None) if group(second, name) => out.unread.push(name.clone()),
            (_, None) => out.alone.push(name.clone()),
            (Some(value), Some(Some(other))) if unit(value) == unit(other) => {
                if same(value, other) {
                    out.agree += 1;
                } else {
                    out.differ
                        .push((name.clone(), value.clone(), other.clone()));
                }
            }
            _ => out.unread.push(name.clone()),
        }
    }
    let only = second
        .keys()
        .filter(|name| !first.contains_key(*name) && !group(first, name));
    out.only_second = only.cloned().collect();
    out
}

/// A number short enough to read, and any other value as it is.
fn shown(value: &str) -> String {
    Rat::parse(value).map_or_else(|_| value.to_string(), |v| written(&v, 9))
}

/// Whether a script can take the values of the file `path` ([`values`]).
pub(crate) fn comparable(desk: &Desk, path: &str) -> bool {
    let ending = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    ending == "json"
        || desk.settings.readers.is_some()
            && ["csv", "xlsx", "xlsm", "zip"].contains(&ending.as_str())
}

/// The values of a file handed in, each under its name: those of a JSON file,
/// of the tables of a CSV or Excel file, and of each such file in an archive.
pub(crate) fn values(desk: &Desk, path: &str, bytes: &[u8]) -> Result<Leaves, String> {
    read_fields(desk, path, bytes, false)
}

pub(crate) fn read_fields(
    desk: &Desk,
    path: &str,
    bytes: &[u8],
    trace: bool,
) -> Result<Leaves, String> {
    if path.to_ascii_lowercase().ends_with(".json") {
        return leaves(bytes);
    }
    let readers = desk.settings.readers.as_ref();
    let readers = readers.ok_or("the document readers are not installed")?;
    let number = desk
        .documents
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = desk.records.join(format!("values-{number}"));
    let name = path.rsplit('/').next().unwrap_or(path);
    let ends = desk.session.deadline.unwrap_or(Instant::now() + LEAST);
    let read = readers.values(&dir, name, bytes, ends, trace);
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        desk.session.log(&format!("om-ple: {}: {e}", dir.display()));
    }
    let read = read?.into_iter();
    Ok(read.map(|(name, text)| (name, word(text.trim()))).collect())
}

fn members<'a>(desk: &'a Desk, path: &str) -> Vec<&'a str> {
    if !path.to_ascii_lowercase().ends_with(".zip") {
        return Vec::new();
    }
    crate::delivery::required(&desk.task.instruction, path)
        .into_iter()
        .filter(|name| name.to_ascii_lowercase().ends_with(".json"))
        .collect()
}

/// Use the logical output name for inventory lookup in either workspace.
fn read_values(desk: &Desk, session: &Session, path: &str, place: &str) -> Result<Leaves, String> {
    if comparable(desk, path) {
        let file = session.read_whole(place).map_err(|e| e.to_string())?;
        if file.truncated {
            return Err("too long to compare".into());
        }
        return values(desk, path, &file.bytes);
    }
    let names = members(desk, path);
    if names.is_empty() {
        return Err("no explicit JSON inventory".into());
    }
    let mut cmd = format!(
        "python3 -I -S -c {} results {}",
        quoted(crate::delivery::CHECK),
        quoted(place)
    );
    for name in names {
        cmd.push(' ');
        cmd.push_str(&quoted(name));
    }
    let run = session.exec(&cmd, 30).map_err(|e| e.to_string())?;
    if run.timed_out || run.truncated || run.exit_code != 0 || !run.output.starts_with('{') {
        return Err("could not read complete ZIP results".into());
    }
    leaves(run.output.as_bytes())
}

/// Whether the entry has each answer worked again.
pub fn wanted(desk: &Desk) -> bool {
    desk.settings.blind_check && !desk.deliverables.is_empty()
}

pub(crate) fn adaptive(desk: &Desk) -> bool {
    desk.settings.risk_review
        && desk.settings.adaptive
        && desk.settings.subagents > 0
        && !desk.deliverables.is_empty()
}

/// A second solution is optional and distinct from mandatory blind mode.
/// Keep it out of routine tasks, ongoing teamwork and the closing interval.
pub(crate) fn risk_offer(desk: &Desk, left: Duration) -> bool {
    if !adaptive(desk)
        || left < LEAST
        || desk.brigade()
        || crate::team::at_work(desk).is_some()
        || desk
            .settings
            .token_limit
            .is_some_and(|cap| desk.session.reported() >= u64::from(cap))
        || desk
            .second
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    {
        return false;
    }
    desk.board.sitrep().is_some_and(|r| {
        !r.conflicts.is_empty()
            || r.evidence
                .iter()
                .any(|e| e.status != "met" || !e.rule.is_empty())
            || r.givens
                .iter()
                .any(|g| matches!(g.standing, crate::givens::Standing::Disputed(_)))
    })
}

fn kept(desk: &Desk) -> Option<Second> {
    desk.second
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// The files handed in as they are now, against what the second gave.
fn against(desk: &Desk, session: &Session, second: &Second) -> Result<Compared, String> {
    let mut out = Compared::default();
    for (path, theirs) in &second.files {
        let mine = read_values(desk, session, path, path).map_err(|e| format!("{path}: {e}"))?;
        let one = compare(&mine, theirs);
        // The file's name only where it tells two apart.
        let named = |name: String| match second.files.len() {
            1 => name,
            _ => format!("{} {name}", path.rsplit('/').next().unwrap_or(path)),
        };
        out.agree += one.agree;
        let differ = one.differ.into_iter();
        out.differ.extend(differ.map(|(n, a, b)| (named(n), a, b)));
        out.alone.extend(one.alone.into_iter().map(named));
        out.unread.extend(one.unread.into_iter().map(named));
        out.only_second
            .extend(one.only_second.into_iter().map(named));
    }
    desk.board.note(
        "compared",
        &[
            ("agree", &out.agree.to_string()),
            ("differ", &out.differ.len().to_string()),
            ("alone", &out.alone.len().to_string()),
            ("only_second", &out.only_second.len().to_string()),
        ],
    )?;
    Ok(out)
}

/// `lines`, the first of them, and how many more there are.
fn few(lines: impl ExactSizeIterator<Item = String>) -> String {
    let more = lines.len().saturating_sub(LISTED);
    let mut out: String = lines.take(LISTED).map(|l| format!("- {l}\n")).collect();
    if more > 0 {
        let _ = writeln!(out, "- and {more} more");
    }
    out
}

/// The absolute paths that the task's words name.
fn paths_in(instruction: &str) -> Vec<String> {
    let part = |c: char| c.is_alphanumeric() || "/._-+".contains(c);
    let mut out: Vec<String> = instruction
        .split(|c| !part(c))
        .filter(|w| w.starts_with('/'))
        .map(|w| absolute("/", w.trim_end_matches('.')))
        .filter(|p| !SYSTEM.contains(&p.as_str()))
        .collect();
    out.sort();
    out.dedup();
    out
}

fn brief(desk: &Desk, owns: &[String]) -> String {
    let files = if owns.is_empty() {
        "Write none of the files the task asks for. Give every result it asks for in your report instead, each by the name the task gives it, with its unit.".to_string()
    } else {
        format!("Of the files the task asks for write only: {}. Use exactly the names, units and form the task gives; a script reads them.", owns.join(", "))
    };
    format!(
        "# The task, to be worked from its beginning\n\n{files} No other file it asks for is needed from you.\n\n## The task, as it was given\n{}\n",
        desk.task.instruction
    )
}

/// Has the whole answer worked again, and sets the two side by side.
pub fn work(desk: &Arc<Desk>, minutes: u64, ends: Instant) -> Result<String, String> {
    if kept(desk).is_some() {
        return Err("the second route has been worked; its values are kept, and the files are compared with them again when you finish".to_string());
    }
    let left = ends.saturating_duration_since(Instant::now());
    if left < LEAST {
        return Err("too little time is left to work the task a second time".to_string());
    }
    // The lead needs time to settle what differs.
    let minutes = if wanted(desk) {
        minutes
    } else {
        minutes.min(15)
    };
    let limit = Duration::from_secs(minutes.saturating_mul(60)).min(left * 3 / 5);
    let session = &desk.session;
    let owns: Vec<String> = desk
        .standing()
        .into_iter()
        .filter(|p| comparable(desk, p) || !members(desk, p).is_empty())
        .collect();
    let mut packet = Packet {
        scope: SECOND.to_string(),
        role: Role::Second,
        round: 1,
        brief: brief(desk, &owns),
        owns,
        check: String::new(),
        root: Packet::root_of(SECOND),
        // They are shared, and hold what the lead did in them.
        apps: false,
        uid: desk.uid(),
        sums: String::new(),
        allocation: ALLOCATION,
    };
    let workdir = absolute(&desk.task.workdir, "");
    let elsewhere = |p: &String| workdir == "/" || !within(p, &workdir);
    let named: Vec<String> = paths_in(&desk.task.instruction)
        .into_iter()
        .filter(elsewhere)
        .collect();
    let mut there = named.clone();
    if workdir != "/" {
        there.push(workdir);
    }
    let made = desk.made(&there)?;
    let mut reads = workspace::present(session, &named)?;
    reads.retain(|path| !made.contains(path));
    workspace::prepare(desk, &packet, &reads, workspace::Base::Real)?;
    workspace::leave_out(session, &packet.root, &made)?;
    // One of the task's own files that this run wrote over is gone as it was.
    let lost = made.iter().filter(|path| {
        desk.opening.held(path) || (named.contains(path) && !desk.deliverables.contains(path))
    });
    let lost: String = lost
        .map(|path| format!("\n{path} was changed since the task began and is not shown as it was. Say what needs it.\n"))
        .collect();
    packet.brief.push_str(&lost);
    if !desk.task.mcp_servers.is_empty() {
        packet.brief.push_str("\nThe task's own applications cannot be reached from here. Say in your report which results need them.\n");
    }
    packet.brief.push_str(&readable(desk, &packet, &reads)?);
    green(desk, &packet)?;
    // Its programs are held by no path of the tools.
    let shut = match packet.uid {
        Some(_) => {
            let scripts = desk.made(&["/tmp".to_string()])?;
            Some(workspace::shut(session, &[made, scripts].concat())?)
        }
        None => None,
    };
    let said = watched(desk, &[packet.name()], |mut ends| {
        desk.meters.open(&packet, Instant::now() + limit);
        run(desk, &packet, limit, ends.pop())
    });
    let open = match &shut {
        Some(shut) => shut.open.clone(),
        None => vec!["every one".to_string()],
    };
    drop(shut);
    // Nobody is there to be told; a later team's news must not hold these.
    let _ = desk.meters.news();
    let (report, broke) = match said? {
        Ok(report) => (report, None),
        Err(e) => (format!("It did not finish: {e}\n"), Some(e)),
    };
    let mut second = Second {
        broke,
        ..Second::default()
    };
    for path in &packet.owns {
        let place = packet.place(path);
        match read_values(desk, session, path, &place) {
            Ok(values) => drop(second.files.insert(path.clone(), values)),
            // Its finish was taken with every one of them whole.
            Err(e) if second.broke.is_none() => return Err(format!("its {path}: {e}")),
            Err(_) => {}
        }
    }
    if let Some(e) = second.broke.as_ref().filter(|_| second.files.is_empty()) {
        return Err(format!("the second route left nothing to compare: {e}"));
    }
    let compared = against(desk, session, &second);
    *desk.second.lock().unwrap_or_else(PoisonError::into_inner) = Some(second);
    Ok(told(&packet, compared, &format!("{report}{lost}"), &open))
}

/// What the lead is told.
fn told(
    packet: &Packet,
    compared: Result<Compared, String>,
    report: &str,
    open: &[String],
) -> String {
    let mut out = String::from(
        "The task was worked again from its files by one who saw nothing of your work.",
    );
    if !open.is_empty() {
        let _ = write!(out, " Its workspace held none of your files, but this container could not keep a program of its from reading these in your folder: {}.", open.join(", "));
    }
    out.push('\n');
    match compared {
        _ if packet.owns.is_empty() => out.push_str("None of the files the task asks for is of a kind a script can compare, so nothing was compared for you. Compare each result in its report below with yours.\n"),
        Err(e) => {
            let _ = writeln!(out, "Your files could not be compared yet: {e}. They are compared when you finish.");
        }
        Ok(c) => {
            let _ = writeln!(
                out,
                "Of {} values {} agrees with yours within 1 %, {} differ, {} it did not give.",
                c.all(), c.agree, c.differ.len(), c.alone.len()
            );
            if !c.differ.is_empty() {
                out.push_str("\nThese differ:\n");
                let line = |(n, a, b): &(String, String, String)| {
                    format!("{n}: yours {}, the second {}", shown(a), shown(b))
                };
                out.push_str(&few(c.differ.iter().map(line)));
                out.push_str("\nNeither is right because it is yours, or because it is the later. Start with the first in the chain of the work: find the input, the formula or the step where the two part, open the source again and read its exact words, with the sentence before and after, and settle it there. Correct your files where they are wrong, and all that follows from it. Do not take a value over that you have not settled yourself.\n");
            }
            if !c.alone.is_empty() {
                out.push_str(&list("It did not give", &c.alone.iter().take(LISTED).cloned().collect::<Vec<_>>()));
            }
            if !c.unread.is_empty() {
                out.push_str("\nNot compared by the script, being texts it cannot read or in other units; look at these yourself:\n");
                out.push_str(&few(c.unread.iter().cloned()));
            }
            if !c.only_second.is_empty() {
                out.push_str("\nThe second gave these, and your files do not have them by these names. See whether the task asks for them:\n");
                out.push_str(&few(c.only_second.iter().cloned()));
            }
        }
    }
    let _ = write!(out, "\nIts report:\n{}", clip(report, REPORT_BYTES));
    out
}

/// Why the lead may not finish yet for want of a second route.
pub fn unworked(desk: &Desk) -> bool {
    wanted(desk) && kept(desk).is_none()
}

/// What of the files as they are now differs from the second route.
pub fn differs(desk: &Desk) -> Result<Option<String>, String> {
    let Some(second) = kept(desk) else {
        return Ok(None);
    };
    let c = against(desk, &desk.session, &second)?;
    let line = |(n, a, b): &(String, String, String)| {
        format!("{n}: yours {}, the second {}", shown(a), shown(b))
    };
    Ok((!c.differ.is_empty()).then(|| few(c.differ.iter().map(line))))
}

/// What the final answer says of it; empty where the entry does not ask for
/// it.
pub fn closing(desk: &Desk, session: &Session) -> String {
    let Some(second) = kept(desk) else {
        if !wanted(desk) {
            return String::new();
        }
        return "\n\nNo second route was worked for this answer: its numbers were checked only by the one who made them.\n".to_string();
    };
    if second.files.is_empty() {
        return "\n\nThe task was worked a second time from its files without sight of this answer; the two were not compared by a script.\n".to_string();
    }
    let c = match against(desk, session, &second) {
        Ok(c) => c,
        Err(e) => {
            return format!("\n\nThe task was worked a second time without sight of this answer, but the two could not be compared: {e}\n")
        }
    };
    let mut out = format!(
        "\n\nA second route, worked from the task's files without sight of this answer, agrees with {} of the {} values within 1 %.\n",
        c.agree,
        c.all()
    );
    if !c.differ.is_empty() {
        out.push_str("Not confirmed by it:\n");
        out.push_str(&few(c.differ.iter().map(|(n, a, b)| {
            format!("{n}: {} here, {} by the second route", shown(a), shown(b))
        })));
    }
    if !c.alone.is_empty() {
        let _ = writeln!(out, "It gave no value for {} of them.", c.alone.len());
    }
    if !c.unread.is_empty() {
        out.push_str("Not compared, being texts a script cannot read or in other units:\n");
        out.push_str(&few(c.unread.iter().cloned()));
    }
    if !c.only_second.is_empty() {
        out.push_str("It also gave these, which the files handed in do not hold:\n");
        out.push_str(&few(c.only_second.iter().cloned()));
    }
    if let Some(e) = &second.broke {
        let _ = writeln!(out, "It broke off before it was finished: {e}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::McpServer;
    use crate::stand;

    fn compared(a: &str, b: &str) -> Compared {
        compare(
            &leaves(a.as_bytes()).unwrap(),
            &leaves(b.as_bytes()).unwrap(),
        )
    }

    /// Values of the recorded run of 2026-12-28 against the reference program
    /// of the practice task.
    #[test]
    fn the_recorded_run_differs_where_it_was_wrong_and_nowhere_else() {
        let run = r#"{"frame_tendered": {"T1_s": 1.0507935108198982, "util_beams": 0.3157552830489471},
            "frame_chosen": {"beams": "H360x170"}, "basin": {"inflow_volume_m3": 6639.51,
            "chosen_orifice_m": 0.41, "tendered_peak_time_min": 130.0},
            "wall": {"active_thrust_kN_m": 83.485112, "water_thrust_kN_m": 12.557438}}"#;
        let reference = r#"{"frame_tendered": {"T1_s": 1.0507935108201436, "util_beams": 0.8045153028970764},
            "frame_chosen": {"beams": "H400x180"}, "basin": {"inflow_volume_m3": 6639.51,
            "chosen_orifice_m": 0.41, "tendered_peak_time_min": 124.73333333333333},
            "wall": {"active_thrust_kN_m": 98.34113269102554, "water_thrust_kN_m": 22.673362500000007}}"#;
        let c = compared(run, reference);
        assert_eq!((c.agree, c.alone.len()), (3, 0));
        let names: Vec<&str> = c.differ.iter().map(|(n, _, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "basin.tendered_peak_time_min",
                "frame_chosen.beams",
                "frame_tendered.util_beams",
                "wall.active_thrust_kN_m",
                "wall.water_thrust_kN_m"
            ]
        );
    }

    #[test]
    fn numbers_agree_within_one_part_in_a_hundred() {
        for (a, b, agree) in [
            ("100", "99", true),
            ("100", "98.9", false),
            ("-100", "100", false),
            ("0", "0.0", true),
            ("0", "1e-9", false),
            ("2.1e5", "210000", true),
            ("true", "false", false),
            ("H330x160", "h330X160", true),
            ("null", "3", false),
        ] {
            assert_eq!(same(a, b), agree, "{a} and {b}");
        }
    }

    #[test]
    fn a_list_in_another_order_is_compared_thing_by_thing() {
        let c = compared(
            r#"{"beams": [{"id": "B1", "kN": 10}, {"id": "B2", "kN": 20}], "x": [1, 2]}"#,
            r#"{"beams": [{"id": "B2", "kN": 20}, {"id": "B1", "kN": 11}], "x": [1]}"#,
        );
        let differ = [("beams[B1].kN".into(), "10".into(), "11".into())];
        assert_eq!(c.differ, differ);
        assert_eq!(c.alone, ["x[1]"]);
    }

    #[test]
    fn prose_is_no_result() {
        let c = compared(
            r#"{"note": "sized for wind", "kg": 1}"#,
            r#"{"note": "wind governs", "kg": 1}"#,
        );
        assert_eq!((c.agree, c.all()), (1, 1));
    }

    #[test]
    fn the_folders_a_task_names_are_found_and_the_systems_are_not() {
        assert_eq!(
            paths_in("Read `/data/site/a.csv` and /data/loads. Use /tmp for notes, and/or /usr."),
            ["/data/loads", "/data/site/a.csv"]
        );
    }

    #[test]
    fn a_value_only_the_second_gave_is_named_to_the_lead() {
        let c = compared(r#"{"a": 1}"#, r#"{"a": 1, "second_only": 3}"#);
        let packet = Packet {
            scope: SECOND.to_string(),
            role: Role::Second,
            round: 1,
            brief: String::new(),
            owns: vec!["/app/r.json".to_string()],
            check: String::new(),
            root: Packet::root_of(SECOND),
            apps: false,
            uid: None,
            sums: String::new(),
            allocation: ALLOCATION,
        };
        let said = told(&packet, Ok(c), "", &[]);
        assert!(said.contains("second_only"), "{said}");
    }

    #[test]
    fn a_text_is_compared_only_where_it_is_one_word_or_a_number_and_its_unit() {
        let longest = "x".repeat(WORD_BYTES);
        let longer = "x".repeat(WORD_BYTES + 1);
        for (text, word_) in [
            ("", Some("")),
            ("S355", Some("S355")),
            ("12.5 kN", Some("12.5 kN")),
            ("twelve kN", None),
            ("1 2 3", None),
            (longest.as_str(), Some(longest.as_str())),
            (longer.as_str(), None),
        ] {
            assert_eq!(word(text).as_deref(), word_, "{text:?}");
        }
        let mut stand = stand::desk("t");
        let taken = |s: &stand::Stand, path: &str| comparable(&s.desk, path);
        assert!(taken(&stand, "/app/a.JSON") && !taken(&stand, "/app/a.csv"));
        stand::with_readers(&mut stand);
        assert!(taken(&stand, "/app/a.csv") && !taken(&stand, "/app/a.pdf"));
        // Where one gives a value and the other parts of it, nothing is lost
        // and nothing is only the second's.
        let c = compared(r#"{"a": 1}"#, r#"{"a": {"b": 1}}"#);
        assert_eq!(
            (c.unread.len(), c.alone.len(), c.only_second.len()),
            (1, 0, 1)
        );
    }

    /// A table is set side by side by the names of its rows and columns, not
    /// by where they stand, and so is one that lies in an archive.
    #[test]
    fn tables_and_what_an_archive_holds_are_compared_by_name() {
        let mut stand = stand::desk("t");
        stand::with_readers(&mut stand);
        let mine: &[u8] = b"member,load_kN,grade\nB1,12.5,S275\nB2,40,S355\n";
        let theirs: &[u8] = b"member,grade,load_kN\nB2,S355,55.0\nB1,S275,12.46\n";
        let pack =
            |table| stand::archive(&[("out/loads.csv", table), ("out/a.json", b"{\"n\": 3}")]);
        for (path, first, second, agree) in [
            ("/x/loads.csv", mine.to_vec(), theirs.to_vec(), 3),
            ("/x/pack.zip", pack(mine), pack(theirs), 4),
        ] {
            let of = |bytes: &[u8]| values(&stand.desk, path, bytes).unwrap();
            let c = compare(&of(&first), &of(&second));
            assert_eq!((c.agree, c.differ.len(), c.alone.len()), (agree, 1, 0));
            let (name, a, b) = &c.differ[0];
            assert!(name.ends_with("B2.load_kN"), "{name}");
            assert_eq!((a.as_str(), b.as_str()), ("40", "55.0"));
        }
        let why = values(&stand.desk, "/x/cut.zip", b"PK").unwrap_err();
        assert!(why.contains("BadZipFile"), "{why}");
    }

    #[test]
    fn a_long_list_says_how_much_of_it_is_left_out() {
        for (lines, more) in [(0, None), (LISTED, None), (LISTED + 1, Some(1))] {
            let said = few((0..lines).map(|n| n.to_string()));
            assert_eq!(
                said.lines().count(),
                lines.min(LISTED) + usize::from(more.is_some())
            );
            assert_eq!(said.contains("more"), more.is_some(), "{said}");
        }
    }

    #[test]
    fn what_could_not_be_compared_is_said_only_where_there_is_some() {
        let mut stand = stand::desk("t");
        let mut packet = stand.packet(SECOND, Role::Second, &[], "");
        let said = told(&packet, Ok(Compared::default()), "r", &[]);
        assert!(said.contains("so nothing was compared"), "{said}");
        packet.owns = vec!["/app/a.json".to_string()];
        let said = told(&packet, Ok(Compared::default()), "r", &[]);
        assert!(!said.contains("It did not give"), "{said}");
        let alone = Compared {
            alone: vec!["kN".to_string()],
            ..Compared::default()
        };
        assert!(told(&packet, Ok(alone), "r", &[]).contains("It did not give"));

        let out = stand.file("out.json", br#"{"a": 1, "b": 2}"#);
        stand.change().deliverables = vec![out.clone()];
        stand.change().settings.blind_check = true;
        for (theirs, missing) in [(r#"{"a": 1, "b": 2}"#, false), (r#"{"a": 1}"#, true)] {
            *stand.desk.second.lock().unwrap() = Some(Second::of(&out, theirs));
            let said = closing(&stand.desk, &stand.desk.session);
            assert_eq!(said.contains("no value for 1"), missing, "{said}");
        }
    }

    /// The second is shown the project's files as they were and nothing that
    /// this run wrote, and is told what it cannot see.
    #[test]
    fn the_second_sees_the_projects_files_and_none_of_the_firsts() {
        let _one = stand::alone(SECOND);
        let mut stand = stand::desk("t");
        let basis = stand.file("basis.md", b"2 m\n");
        let outside = stand.folder.join("norm.txt").display().to_string();
        std::fs::write(&outside, "3 m\n").unwrap();
        let notes = format!("{}/lead-notes.md", stand.app());
        let out = format!("{}/out.json", stand.app());
        let other = format!("{}/drawing.dxf", stand.app());
        // Named by the task, and written by this run outside its folder.
        let late = stand.folder.join("late.txt").display().to_string();
        let opening = workspace::Opening::read(&stand.desk.session, &stand.app()).unwrap();
        let desk = stand.change();
        desk.opening = opening;
        desk.deliverables = vec![out.clone(), other.clone()];
        desk.settings.blind_check = true;
        desk.task.instruction =
            format!("Use {outside}, {late} and {notes}. Write {out} and {other}.");
        desk.task.mcp_servers = vec![McpServer {
            name: "plant".to_string(),
            url: "http://plant".to_string(),
        }];
        std::thread::sleep(Duration::from_millis(20));
        stand.file("lead-notes.md", b"the first answer\n");
        stand.file("out.json", br#"{"kN": 11}"#);
        std::fs::write(&basis, "changed\n").unwrap();
        std::fs::write(&late, "4 m\n").unwrap();

        let path = out.clone();
        let asked = stand::model(&mut stand, move |n, _| match n {
            0 => (
                "write_file",
                format!(r#"{{"path": "{path}", "content": "{{\"kN\": 10}}"}}"#),
            ),
            _ => ("finish", stand::FINISH.to_string()),
        });
        let soon = Instant::now() + LEAST - Duration::from_secs(1);
        assert!(work(&stand.desk, 5, soon).is_err());
        assert!(asked.lock().unwrap().is_empty());

        let said = work(&stand.desk, 5, Instant::now() + LEAST * 4);
        let said = said.unwrap();
        assert!(said.contains("yours 11, the second 10"), "{said}");
        let brief = asked.lock().unwrap()[0].clone();
        assert!(brief.contains(&format!("write only: {out}.")), "{brief}");
        assert!(brief.contains("applications cannot be reached"), "{brief}");
        assert!(brief.contains(&format!("{basis} was changed")), "{brief}");
        assert!(!brief.contains(&format!("{notes} was changed")), "{brief}");
        assert!(brief.contains(&format!("{late} was changed")), "{brief}");
        let root = Packet::root_of(SECOND);
        let there = |path: &str| std::path::Path::new(&format!("{root}{path}")).exists();
        assert!(there(&outside));
        assert!(!there(&notes) && !there(&basis));
        assert!(work(&stand.desk, 5, Instant::now() + LEAST * 4).is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    /// An agent that could not answer leaves nothing to compare with.
    #[test]
    fn a_second_that_broke_off_with_nothing_is_no_second() {
        let _one = stand::alone(SECOND);
        let mut stand = stand::desk("Write the file.");
        stand.change().opening =
            workspace::Opening::read(&stand.desk.session, &stand.app()).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let out = stand.file("out.json", br#"{"kN": 11}"#);
        stand.change().deliverables = vec![out];
        stand.change().settings.blind_check = true;
        // It says done and writes nothing, until its replies are spent.
        stand::model(&mut stand, |_, _| ("finish", stand::FINISH.to_string()));
        let why = work(&stand.desk, 1, Instant::now() + LEAST * 2).unwrap_err();
        assert!(why.contains("nothing to compare"), "{why}");
        assert!(stand.desk.second.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(Packet::root_of(SECOND));
    }

    #[test]
    fn valid_zip_with_a_wrong_motor_differs_from_blind_result() {
        let lab =
            crate::stand::desk("Required members of `design.zip`:\n- `result.json`\n- `basis.csv`");
        let path = format!("{}/design.zip", lab.app());
        let s = &lab.desk.session;
        let write = |power: &str| {
            let code = format!(
                r#"import zipfile,json
with zipfile.ZipFile('design.zip','w') as z:
    z.writestr('result.json',json.dumps(dict(motor_kW={power})))
    z.writestr('basis.csv','rev,C')"#
            );
            assert_eq!(
                s.exec(&format!("python3 -I -c {}", quoted(&code)), 10)
                    .unwrap()
                    .exit_code,
                0
            );
        };
        write("5.5");
        let mut second = Second::default();
        second.files.insert(
            path.clone(),
            read_values(&lab.desk, s, &path, &path).unwrap(),
        );
        write("4.0");
        let (bad, unknown) = crate::delivery::review(&lab.desk, s, &[path], true);
        assert!(bad.is_empty() && unknown.is_empty());
        let diff = against(&lab.desk, s, &second).unwrap();
        assert_eq!(diff.differ.len(), 1);
        assert_eq!(diff.differ[0].0, "result.json.motor_kW");
    }
}
