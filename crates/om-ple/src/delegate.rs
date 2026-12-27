//! The brigade: the lead of a task hands scoped packages to engineers, QA
//! signs each one, and an auditor reads the whole.
//!
//! Provenance: written in this repository (packets PLE-2, 2026-12-22, and
//! BRIGADE-PLE, 2026-12-27). No source file is carried. The rules are the
//! owner's of 2026-12-25 (ONE_MIND.md section 8.4.71).
//!
//! - Every agent is another run of the same loop, and none but the lead has a
//!   shell. An engineer reads the task's files and writes only what its
//!   package owns, in a workspace of its own ([`crate::workspace`]).
//! - The lead sets each package's check when it gives the package out. The
//!   harness runs it when the engineer hands in, and a package that fails is
//!   not handed in. Then QA, another run that sees the package and not the
//!   engineer's words, runs it again, reads the work and signs or returns it.
//! - Only the lead puts a package in the real folder, one at a time
//!   ([`crate::workspace::integrate`]).
//! - The auditor sees the task, the master report and the files, never what
//!   an engineer said of them.
//! - Before any agent starts, its workspace, its record and its end of the
//!   coordinator's bus are shown to work; if one does not, none starts.
//! - A subagent is told nothing of time or cost. One that was stopped before
//!   it finished has not done its package, whatever it says.

use crate::board::{texts, Board, Package, Sitrep, State};
use crate::coordinate::watched;
use crate::plan::{run_agent, Desk, Ended};
use crate::workspace;
use om_coord::SpoolEndpoint;
use om_json::Node;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The most packets of one call, whatever the settings say. The evaluator
/// serves eight requests at once.
pub const MAX_PACKETS: u32 = 4;
/// Under this no packet is given out: a child would only spend the time.
const LEAST_LEFT: Duration = Duration::from_secs(300);
/// Under this no audit is started, and the lead's finish does not ask for one.
pub const LEAST_FOR_AUDIT: Duration = Duration::from_secs(150);
/// The most of one child's report the lead is given.
const REPORT_BYTES: usize = 6_000;
/// Where the workspaces are.
const PACKETS: &str = "/tmp/packets";
/// The word an engineer's summary starts with when it hands the package back.
pub const BLOCKED: &str = "BLOCKED";
pub const AUDITOR: &str = "auditor";
/// The four kinds of case a package's brief must answer for.
pub const EDGES: [(&str, &str); 4] = [
    ("edge_acts_of_god", "Acts of God: extreme or outside events the work must stand (a missing input, an extreme load, an interruption), and what to do."),
    ("edge_code", "Code: what the governing standard or the program itself can get wrong at its limits, and what to do."),
    ("edge_environment", "Environment: units, formats, locale, coordinate systems, missing programs, and what to do."),
    ("edge_wear", "Wear: tolerance, rounding, degradation and repeated runs, and what to do."),
];

/// What an agent is to the task. The lead has no packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Engineer,
    Qa,
    Auditor,
}

/// One subagent's piece of work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// The package's name; [`AUDITOR`] for the audit.
    pub name: String,
    pub role: Role,
    /// Everything the agent is told.
    pub brief: String,
    /// Absolute paths, each a file or a directory with all it holds.
    pub owns: Vec<String>,
    /// The command that decides whether the package can be handed in.
    pub check: String,
    /// The package's workspace: a folder that mirrors `/`.
    pub root: String,
    /// Whether it may use the task's own applications.
    pub apps: bool,
}

impl Packet {
    pub fn root_of(name: &str) -> String {
        format!("{PACKETS}/{name}")
    }

    /// The agent's name on the coordinator's bus and in the log.
    pub fn agent(&self) -> String {
        match self.role {
            Role::Engineer | Role::Auditor => self.name.clone(),
            Role::Qa => format!("qa-{}", self.name),
        }
    }

    /// Where the agent may always write.
    pub fn scratch(&self) -> String {
        match self.role {
            Role::Engineer => format!("{}/scratch", self.root),
            Role::Qa | Role::Auditor => Packet::root_of(&self.agent()),
        }
    }

    fn owned(&self, path: &str) -> bool {
        self.owns.iter().any(|own| within(path, own))
    }

    pub fn may_write(&self, path: &str) -> bool {
        (self.role == Role::Engineer && self.owned(path)) || within(path, &self.scratch())
    }

    /// Where an absolute path is on the disk: what the package owns is in its
    /// workspace, everything else where it always was.
    pub fn place(&self, path: &str) -> String {
        if self.owned(path) {
            format!("{}{path}", self.root)
        } else {
            path.to_string()
        }
    }
}

/// `path` made absolute from `workdir`, with `.` and `..` worked out in the
/// text. A symbolic link is not followed.
pub fn absolute(workdir: &str, path: &str) -> String {
    let whole = if path.starts_with('/') {
        path.to_string()
    } else {
        format!("{workdir}/{path}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in whole.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    format!("/{}", parts.join("/"))
}

pub fn within(path: &str, own: &str) -> bool {
    path == own
        || path
            .strip_prefix(own)
            .is_some_and(|rest| rest.starts_with('/') || own == "/")
}

fn word<'n>(packet: &'n Node, key: &str) -> Option<&'n str> {
    packet
        .get(key)
        .and_then(|m| m.value.as_str())
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

/// The paths a packet owns, or why it may not own one.
fn owns(workdir: &str, name: &str, packet: &Node) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for entry in packet
        .get("owns")
        .and_then(|m| m.value.as_array())
        .into_iter()
        .flatten()
    {
        // A path that is not text is refused, not dropped: a dropped one
        // would leave the packet owning less than the lead gave it.
        let path = entry
            .as_str()
            .filter(|p| !p.trim().is_empty())
            .ok_or_else(|| format!("the packet {name:?} owns something that is not a path"))?;
        let path = absolute(workdir, path);
        if within(&absolute(workdir, ""), &path) {
            return Err(format!(
                "the packet {name:?} would own {path}, which holds the whole working directory; name the files it writes"
            ));
        }
        if within(&path, PACKETS) || within(PACKETS, &path) {
            return Err(format!(
                "the packet {name:?} would own {path}; {PACKETS} is where the workspaces are"
            ));
        }
        out.push(path);
    }
    Ok(out)
}

/// What the lead decided that this packet needs: the givens and requirements
/// it names, word for word from the master report.
fn share(report: &Sitrep, name: &str, packet: &Node) -> Result<String, String> {
    let mut out = String::new();
    let givens = texts(packet, "givens");
    if !givens.is_empty() {
        out.push_str("Givens, each with the source it was read from:\n");
    }
    for wanted in &givens {
        let given = report.givens.iter().find(|g| g.name == *wanted).ok_or_else(|| {
            format!("the packet {name:?} rests on the given {wanted:?}, which the master report does not hold; establish it, file the report again, then give the packet out")
        })?;
        let _ = writeln!(out, "- {} = {} [{}]", given.name, given.value, given.source);
    }
    let wanted = texts(packet, "requirements");
    if wanted.is_empty() {
        return Err(format!(
            "the packet {name:?} names no requirement of the master report"
        ));
    }
    out.push_str("Requirements it must meet:\n");
    for id in &wanted {
        let r = report.requirements.iter().find(|r| r.id == *id).ok_or_else(|| {
            format!("the packet {name:?} names the requirement {id:?}, which the master report does not hold")
        })?;
        let _ = writeln!(out, "- {}: {} (checked by: {})", r.id, r.text, r.check);
    }
    Ok(out)
}

/// The packets of a call with each one's role title, or why the group is
/// refused.
fn packets(
    workdir: &str,
    board: &Board,
    args: &Node,
    most: u32,
) -> Result<Vec<(Packet, String)>, String> {
    let report = board.sitrep().ok_or(
        "there is no master report yet; file it with the sitrep tool before you give work out",
    )?;
    let list = args
        .get("packets")
        .and_then(|m| m.value.as_array())
        .ok_or("the argument packets is missing")?;
    if list.is_empty() || list.len() > most as usize {
        return Err(format!(
            "give 1 to {most} packets; there were {}",
            list.len()
        ));
    }
    let mut out: Vec<(Packet, String)> = Vec::new();
    for packet in list {
        let name = word(packet, "name").ok_or("a packet has no name")?;
        let needed = |key: &str| {
            word(packet, key).ok_or_else(|| format!("the packet {name:?} has no {key}"))
        };
        let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
        if !name.chars().all(plain) || name.len() > 40 {
            return Err(format!(
                "the packet name {name:?} is over 40 characters or holds more than letters, digits, - and _"
            ));
        }
        if name.starts_with("qa-") || [AUDITOR, "coordinator"].contains(&name) {
            return Err(format!("the name {name:?} is kept for the harness"));
        }
        let owns = owns(workdir, name, packet)?;
        let check = word(packet, "check").unwrap_or("");
        if !owns.is_empty() && ["", ":", "true", "exit 0"].contains(&check) {
            return Err(format!(
                "the packet {name:?} writes files, so it needs a check: a command that fails when they are wrong"
            ));
        }
        if let Some(own) = owns.iter().find(|own| check.contains(own.as_str())) {
            return Err(format!(
                "the check of {name:?} names {own} by its whole path; it runs in the package's copy of the working directory, so name files relative to that directory"
            ));
        }
        for needs in texts(packet, "needs") {
            if board.package(&needs).map(|p| p.state) != Some(State::Integrated) {
                return Err(format!(
                    "the packet {name:?} needs {needs:?}, which is not integrated yet"
                ));
            }
        }
        for signed in board.waiting() {
            let theirs = board.package(&signed).map_or(Vec::new(), |p| p.owns);
            if signed != name && overlap(&owns, &theirs).is_some() {
                return Err(format!(
                    "the packet {name:?} would write a file of {signed:?}, which is certified and not integrated yet"
                ));
            }
        }
        for (other, _) in &out {
            if other.name == name {
                return Err(format!("two packets are named {name:?}"));
            }
            if let Some(path) = overlap(&owns, &other.owns) {
                return Err(format!(
                    "the packets {:?} and {name:?} would both write {path}; give each file one owner",
                    other.name
                ));
            }
        }
        let role = needed("role")?.to_string();
        let mut brief = format!(
            "Your package: {name}. Your role: {}.\n\nThe objective it serves: {}\nEnvironment: {}\n\nWhat to do:\n{}\n\n{}",
            role.replace('_', " "),
            report.objective,
            report.environment,
            needed("brief")?,
            share(&report, name, packet)?
        );
        brief.push_str("Edge cases to answer for:\n");
        for (key, _) in EDGES {
            let _ = writeln!(
                brief,
                "- {}: {}",
                key.trim_start_matches("edge_").replace('_', " "),
                needed(key)?
            );
        }
        if let Some(State::Returned(faults)) = board.package(name).map(|p| p.state) {
            brief.push_str("\nThis package was handed back. Your earlier files are still in your workspace. What was found:\n");
            for fault in faults {
                let _ = writeln!(brief, "- {fault}");
            }
        }
        let packet = Packet {
            name: name.to_string(),
            role: Role::Engineer,
            brief,
            owns,
            check: check.to_string(),
            root: Packet::root_of(name),
            apps: packet
                .get("uses_applications")
                .and_then(|m| m.value.as_bool())
                .unwrap_or(false),
        };
        out.push((packet, role));
    }
    Ok(out)
}

/// A path both would write.
fn overlap(a: &[String], b: &[String]) -> Option<String> {
    a.iter().find_map(|x| {
        b.iter()
            .find(|y| within(x, y) || within(y, x))
            .map(|y| if x.len() > y.len() { x } else { y }.clone())
    })
}

/// `text` cut to `most` bytes at a character, saying so.
pub fn clip(text: &str, most: usize) -> String {
    if text.len() <= most {
        return text.to_string();
    }
    let at = (0..=most)
        .rev()
        .find(|i| text.is_char_boundary(*i))
        .unwrap_or(0);
    format!("{}\n[cut: the whole is {} bytes]", &text[..at], text.len())
}

/// What a run of a subagent came to: its report, or why it has none. A run
/// that was stopped or gave up is not done, whatever it wrote.
fn report(ended: Result<Ended, String>) -> Result<String, String> {
    let ended = ended?;
    if !ended.finished {
        return Err(format!(
            "it was stopped before it finished ({}). Its last words: {}",
            ended.how, ended.summary
        ));
    }
    if ended.summary.trim_start().starts_with(BLOCKED) {
        return Err(ended.summary);
    }
    Ok(ended.summary)
}

/// One package through its engineer and QA. Gives what the lead is told; the
/// board holds where the package stands.
fn work(
    desk: &Arc<Desk>,
    packet: &Packet,
    limit: Duration,
    ends: Vec<SpoolEndpoint>,
) -> Result<String, String> {
    let (board, name) = (&desk.board, packet.name.as_str());
    let started = Instant::now();
    let mut ends = ends.into_iter();
    let engineer = if packet.owns.is_empty() {
        limit
    } else {
        limit * 3 / 4
    };
    let said = match report(run_agent(desk, Some(packet), engineer, ends.next())) {
        Ok(said) => said,
        Err(why) => {
            board.move_to(name, State::Unfinished(clip(&why, 1_000)))?;
            return Ok(format!("UNFINISHED: {why}"));
        }
    };
    board.move_to(name, State::Submitted)?;
    if packet.owns.is_empty() {
        return Ok(format!("reported:\n{said}"));
    }
    let qa = Packet {
        role: Role::Qa,
        brief: format!(
            "The package you check: {name}. It writes: {}\nIts check, which the lead set and nobody can change: {}\n\nWhat its engineer was told:\n---\n{}",
            packet.owns.join(", "),
            packet.check,
            packet.brief
        ),
        ..packet.clone()
    };
    let left = limit.saturating_sub(started.elapsed());
    let signed = report(run_agent(desk, Some(&qa), left, ends.next()));
    // QA signs or returns through its certify tool, not in words.
    let mut state = board.package(name).map(|p| p.state);
    if state == Some(State::Submitted) {
        let why = match signed {
            Ok(_) => "QA filed no verdict".to_string(),
            Err(why) => format!("QA reached no verdict: {}", clip(&why, 600)),
        };
        state = Some(State::Returned(vec![why]));
        board.move_to(name, state.clone().unwrap_or(State::Submitted))?;
    }
    Ok(match state {
        Some(State::Certified(_)) => format!(
            "CERTIFIED by QA; put it in the real folder with integrate.\nIts engineer's report:\n{said}"
        ),
        Some(State::Returned(faults)) => format!(
            "RETURNED, not certified:\n- {}\nIts engineer's report:\n{said}",
            faults.join("\n- ")
        ),
        other => format!("stands at {other:?}"),
    })
}

/// Gives out the packets of a call and waits for every one. `ends` is when
/// the lead's own work ends.
pub fn delegate(desk: &Arc<Desk>, args: &Node, ends: Instant) -> Result<String, String> {
    let workdir = &desk.task.workdir;
    let packets = packets(workdir, &desk.board, args, desk.settings.subagents)?;
    let left = ends.saturating_duration_since(Instant::now());
    if left < LEAST_LEFT {
        return Err("too little time is left to give work out; do it yourself".to_string());
    }
    let minutes = args
        .get("minutes")
        .and_then(|m| m.value.as_i64())
        .and_then(|m| u64::try_from(m).ok())
        .ok_or("the argument minutes is missing")?;
    // The lead keeps a third of the time to put the pieces together.
    let limit = Duration::from_secs(minutes * 60).min(left * 2 / 3);

    // The green check, before any agent starts.
    let mut out = String::new();
    for (packet, _) in &packets {
        let kept = matches!(
            desk.board.package(&packet.name).map(|p| p.state),
            Some(State::Returned(_) | State::Unfinished(_))
        );
        workspace::prepare(&desk.session, packet, workdir, kept).map_err(|e| {
            format!(
                "no agent was started: the workspace of {:?} is not ready: {e}",
                packet.name
            )
        })?;
        desk.board
            .note("green", &[("agent", &packet.name), ("root", &packet.root)])?;
    }
    for (packet, role) in &packets {
        desk.board.put(
            &packet.name,
            Package {
                role: role.clone(),
                owns: packet.owns.clone(),
                check: packet.check.clone(),
                state: State::Working,
            },
        )?;
    }
    let before = workspace::state(&desk.session, workdir)?;
    let agents: Vec<String> = packets
        .iter()
        .flat_map(|(p, _)| {
            let qa = (!p.owns.is_empty()).then(|| format!("qa-{}", p.name));
            [Some(p.name.clone()), qa]
        })
        .flatten()
        .collect();
    let ran = watched(desk, &agents, |ends| {
        let mut ends = ends.into_iter();
        std::thread::scope(|scope| {
            let children: Vec<_> = packets
                .iter()
                .map(|(p, _)| {
                    let count = if p.owns.is_empty() { 1 } else { 2 };
                    let mine: Vec<SpoolEndpoint> = ends.by_ref().take(count).collect();
                    (p, scope.spawn(move || work(desk, p, limit, mine)))
                })
                .collect();
            children
                .into_iter()
                .map(|(p, child)| {
                    let ended = child.join().unwrap_or_else(|_| {
                        Err("the run broke off (a defect in the harness)".to_string())
                    });
                    (p, ended)
                })
                .collect::<Vec<_>>()
        })
    });
    let ran = match ran {
        Ok(ran) => ran,
        Err(e) => {
            for (packet, _) in &packets {
                desk.board
                    .move_to(&packet.name, State::Unfinished(e.clone()))?;
            }
            return Err(format!("no agent was started: {e}"));
        }
    };
    let _ = writeln!(
        out,
        "Before the start every workspace, record and bus end was checked: green ({}).\n",
        agents.join(", ")
    );
    let mut good = false;
    for (packet, ended) in ran {
        let said = match ended {
            Ok(said) => said,
            Err(why) => {
                desk.board
                    .move_to(&packet.name, State::Unfinished(why.clone()))?;
                format!("UNFINISHED: {why}")
            }
        };
        good |= !said.starts_with("UNFINISHED");
        let _ = writeln!(
            out,
            "== {} ==\n{}\n",
            packet.name,
            clip(&said, REPORT_BYTES)
        );
    }
    // Said, not judged: a program the lead left running may be the one.
    let strays = match workspace::state(&desk.session, workdir) {
        Ok(after) => workspace::changed(&before, &after).join("\n- "),
        Err(e) => format!("(the folder could not be read: {e})"),
    };
    if !strays.is_empty() {
        desk.board.note("stray", &[("files", &strays)])?;
        let _ = writeln!(
            out,
            "WARNING: these files changed in the real folder while the packages were worked, and no package may do that. Put them right before you go on:\n- {}\n",
            clip(&strays, REPORT_BYTES)
        );
    }
    out.push_str("A report is a claim. Check the numbers you build on. Integrate certified packages one at a time; give a returned one out again under the same name, or replace it.");
    if good {
        Ok(out)
    } else {
        Err(out)
    }
}

/// The files the audit reads: those the task asks for and those that came
/// from packages.
pub fn audited_files(desk: &Desk) -> Vec<String> {
    let mut files = desk.deliverables.clone();
    files.extend(desk.board.integrated());
    files.sort();
    files.dedup();
    files
}

/// Has an independent agent read the result against the task.
pub fn audit(desk: &Arc<Desk>, args: &Node, ends: Instant) -> Result<String, String> {
    if desk.board.sitrep().is_none() {
        return Err(
            "there is no master report yet; file it with the sitrep tool first".to_string(),
        );
    }
    let waiting = desk.board.waiting();
    if !waiting.is_empty() {
        return Err(format!(
            "integrate what is certified first: {}",
            waiting.join(", ")
        ));
    }
    let left = ends.saturating_duration_since(Instant::now());
    if left < LEAST_FOR_AUDIT {
        return Err("too little time is left for an audit; check the result yourself".to_string());
    }
    let minutes = args
        .get("minutes")
        .and_then(|m| m.value.as_i64())
        .and_then(|m| u64::try_from(m).ok())
        .ok_or("the argument minutes is missing")?;
    let limit = Duration::from_secs(minutes * 60).min(left * 2 / 3);
    let files = audited_files(desk);
    let sums = workspace::sums(&desk.session, "", &files)?;
    if sums.is_empty() {
        return Err("none of the files the task asks for exists yet".to_string());
    }
    let packet = Packet {
        name: AUDITOR.to_string(),
        role: Role::Auditor,
        brief: format!(
            "The files to audit:\n{sums}\n\nThe lead's master report. Its findings, if any, are yours of an earlier audit:\n---\n{}\n---\nThe task, as it was given:\n\n{}",
            desk.board.render(),
            desk.task.instruction
        ),
        owns: Vec::new(),
        check: String::new(),
        root: Packet::root_of(AUDITOR),
        apps: false,
    };
    workspace::prepare(&desk.session, &packet, &desk.task.workdir, true)
        .map_err(|e| format!("no audit was started: {e}"))?;
    desk.board.note("green", &[("agent", AUDITOR)])?;
    let ended = watched(desk, &[AUDITOR.to_string()], |ends| {
        report(run_agent(
            desk,
            Some(&packet),
            limit,
            ends.into_iter().next(),
        ))
    })?;
    if !desk.board.audited(&sums) {
        return Err(match ended {
            Ok(_) => "the auditor filed nothing".to_string(),
            Err(why) => format!("the audit reached no result: {}", clip(&why, 1_000)),
        });
    }
    let findings = desk.board.findings();
    if findings.is_empty() {
        return Ok("The auditor read the files against the task and found nothing.".to_string());
    }
    let mut out = String::from("The auditor's findings:\n");
    for finding in &findings {
        let _ = writeln!(out, "- {}", finding.render());
    }
    out.push_str("Check each against the sources. Fix what is right, then call audit again: the same auditor's findings are read again and closed or kept. The task does not end over an open blocking or major finding.");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board(name: &str) -> Board {
        let board = Board::new(
            std::env::temp_dir()
                .join(format!("om-ple-delegate-{}-{name}", std::process::id()))
                .join("board.jsonl"),
        );
        let args = r#"{"objective":"o","environment":"e","givens":[{"name":"q","value":"5 kPa","source":"s"}],"requirements":[{"id":"R1","text":"t","check":"c"}]}"#;
        let report = Sitrep::read(&om_json::parse(args.as_bytes()).unwrap()).unwrap();
        board.report(report).unwrap();
        board
    }

    /// One packet with `fields` over a good one's.
    fn packet(name: &str, owns: &str, extra: &str) -> String {
        format!(
            r#"{{"name":"{name}","role":"software_engineer","brief":"b","owns":{owns},"check":"test -s t.csv","requirements":["R1"],"edge_acts_of_god":"g","edge_code":"c","edge_environment":"v","edge_wear":"w"{extra}}}"#
        )
    }

    fn read(board: &Board, list: &[String]) -> Result<Vec<Packet>, String> {
        let args = format!("{{\"minutes\":5,\"packets\":[{}]}}", list.join(","));
        packets("/app", board, &om_json::parse(args.as_bytes()).unwrap(), 3)
            .map(|l| l.into_iter().map(|(p, _)| p).collect())
    }

    #[test]
    fn a_path_is_made_absolute_and_kept_inside_its_owner() {
        assert_eq!(absolute("/app", "out/../a//b/./c"), "/app/a/b/c");
        assert_eq!(absolute("/app", "/x/../../y"), "/y");
        assert!(within("/app/a/b", "/app/a"));
        assert!(!within("/app/ab", "/app/a"));
        let mut p = read(&board("owner"), &[packet("loads", r#"["loads"]"#, "")])
            .unwrap()
            .remove(0);
        assert!(p.may_write("/app/loads/a.csv"));
        assert!(p.may_write("/tmp/packets/loads/scratch/x.py"));
        assert!(!p.may_write("/app/report.md"));
        assert_eq!(
            p.place("/app/loads/a.csv"),
            "/tmp/packets/loads/app/loads/a.csv"
        );
        assert_eq!(p.place("/app/in.csv"), "/app/in.csv");
        // QA reads the same files and may write none of them.
        p.role = Role::Qa;
        assert!(!p.may_write("/app/loads/a.csv") && !p.may_write("/tmp/packets/loads/scratch/x"));
        assert!(p.may_write("/tmp/packets/qa-loads/book.jsonl"));
    }

    #[test]
    fn packets_that_would_write_the_same_file_are_refused() {
        let board = board("same");
        let why = read(
            &board,
            &[
                packet("a", r#"["out"]"#, ""),
                packet("b", r#"["/app/out/t.csv"]"#, ""),
            ],
        )
        .unwrap_err();
        assert!(why.contains("/app/out/t.csv"), "{why}");
        let good = read(
            &board,
            &[packet("a", r#"["out/a"]"#, ""), packet("b", "[]", "")],
        )
        .unwrap();
        assert_eq!(good[0].owns, ["/app/out/a"]);
        assert!(good[1].owns.is_empty());
        for (bad, says) in [
            (packet("a b", "[]", ""), "letters"),
            (packet("qa-a", "[]", ""), "kept for the harness"),
            (packet("auditor", "[]", ""), "kept for the harness"),
            (packet("a", r#"["out",7]"#, ""), "not a path"),
            (packet("a", r#"[""]"#, ""), "not a path"),
            (packet("a", r#"["."]"#, ""), "whole working directory"),
            (packet("a", r#"["/"]"#, ""), "whole working directory"),
            (packet("a", r#"["/tmp"]"#, ""), "workspaces"),
            (packet("a", r#"["/tmp/packets/b/x"]"#, ""), "workspaces"),
        ] {
            let why = read(&board, &[bad]).unwrap_err();
            assert!(why.contains(says), "{why}");
        }
        assert!(read(&board, &[]).is_err());
    }

    #[test]
    fn a_packet_rests_only_on_what_the_master_report_holds() {
        let board = board("rests");
        let good = read(&board, &[packet("a", "[]", r#","givens":["q"]"#)]).unwrap();
        assert!(good[0].brief.contains("q = 5 kPa [s]"));
        let why = read(&board, &[packet("a", "[]", r#","givens":["wind"]"#)]).unwrap_err();
        assert!(why.contains("\"wind\""), "{why}");
        let why = read(&board, &[packet("a", "[]", r#","needs":["b"]"#)]).unwrap_err();
        assert!(why.contains("not integrated"), "{why}");
        let bare = packet("a", r#"["t.csv"]"#, "").replace("test -s t.csv", "true");
        assert!(read(&board, &[bare]).unwrap_err().contains("needs a check"));
        let whole = packet("a", r#"["t.csv"]"#, "").replace("-s t.csv", "-s /app/t.csv");
        assert!(read(&board, &[whole]).unwrap_err().contains("relative"));
        let edgeless = packet("a", "[]", "").replace(r#""edge_wear":"w""#, r#""edge_wear":" ""#);
        assert!(read(&board, &[edgeless]).unwrap_err().contains("edge_wear"));
    }

    #[test]
    fn a_long_report_is_cut_at_a_character() {
        assert_eq!(clip("short", 10), "short");
        assert!(clip("ééé", 3).starts_with("é\n[cut"));
    }
}
