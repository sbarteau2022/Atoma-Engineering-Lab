//! One agent's piece of work: who it is, what it may write, and where its
//! paths are on the disk. And how the lead's `delegate` call is read into
//! packages ([`read`]).
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-27).
//! No source file is carried. The rules are the owner's of that day (ONE_MIND.md
//! section 8.4.78): every subagent is in an isolated workspace and may work
//! only in it.
//!
//! A workspace is a folder that mirrors the root. Its agent names files by the
//! paths they have in the task (`/app/x.csv`), and every path it gives is
//! placed under the workspace ([`Packet::place`]), so there is no path that
//! means a file outside it. The other half, that a link inside may not lead
//! out, is kept where a path is used ([`crate::workspace::inside`]).

use crate::board::{texts, Board, Package, Seat, State, LEAD, RESULT};
use crate::givens::{may_rest, unanswered, GIVENS};
use crate::meter::Allocation;
use crate::second::SECOND;
use om_json::Node;

/// Where the workspaces are.
pub const PACKETS: &str = "/tmp/packets";
/// The word an agent's summary starts with when it hands its work back.
pub const BLOCKED: &str = "BLOCKED";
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
    /// Reads one package, or the whole result, and signs it or does not.
    Signer(Seat),
    /// The auditor at the start: finds the givens again, without being told
    /// what was found.
    Reader,
    /// Works the whole task again, and is shown nothing of the first answer
    /// ([`crate::second`]).
    Second,
}

/// One subagent's piece of work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// The package's name, [`RESULT`] for the whole, or [`GIVENS`].
    pub scope: String,
    pub role: Role,
    pub round: u32,
    /// Everything the agent is told.
    pub brief: String,
    /// The paths the package writes: files, or folders with all they hold.
    pub owns: Vec<String>,
    /// The command that decides whether the package can be handed in.
    pub check: String,
    /// The workspace.
    pub root: String,
    /// Whether it may use the task's own applications.
    pub apps: bool,
    /// The user its check runs as, who can write the workspace and nothing
    /// of the real folder. `None` where that wall cannot be had.
    pub uid: Option<u32>,
    /// What a signer signs: the digests of the files, taken by the harness.
    pub sums: String,
    /// What the lead lets it use. The agent is not told, save how long one
    /// program may take when one was cut.
    pub allocation: Allocation,
}

impl Packet {
    /// The workspace of `agent`.
    pub fn root_of(agent: &str) -> String {
        format!("{PACKETS}/{agent}")
    }

    /// Who it is in every round: the package's name for its engineer.
    pub fn agent_of(scope: &str, role: Role) -> String {
        match role {
            Role::Engineer | Role::Second => scope.to_string(),
            Role::Signer(seat) => format!("{}-{scope}", seat.prefix()),
            Role::Reader => format!("{}-{scope}", Seat::Auditor.prefix()),
        }
    }

    /// The agent's name on the coordinator's bus and in the log.
    pub fn name_of(scope: &str, role: Role, round: u32) -> String {
        let agent = Packet::agent_of(scope, role);
        if round < 2 {
            agent
        } else {
            format!("{agent}-r{round}")
        }
    }

    pub fn agent(&self) -> String {
        Packet::agent_of(&self.scope, self.role)
    }

    pub fn name(&self) -> String {
        Packet::name_of(&self.scope, self.role, self.round)
    }

    /// Whether an agent's path is one the package writes.
    pub fn owned(&self, path: &str) -> bool {
        self.owns.iter().any(|own| within(path, own))
    }

    /// Whether the agent may write what it calls `path`.
    pub fn may_write(&self, path: &str) -> bool {
        (matches!(self.role, Role::Engineer | Role::Second) && self.owned(path))
            || within(path, "/scratch")
    }

    /// An agent's path in the workspace: `path` made absolute, and without
    /// the workspace's own folder where it was given with it.
    pub fn named(&self, workdir: &str, path: &str) -> String {
        let whole = absolute(workdir, path);
        match whole.strip_prefix(&self.root) {
            Some("") => "/".to_string(),
            Some(rest) if rest.starts_with('/') => rest.to_string(),
            _ => whole,
        }
    }

    /// Where a path [`named`](Packet::named) gave is on the disk.
    pub fn place(&self, named: &str) -> String {
        format!("{}{}", self.root, named.trim_end_matches('/'))
    }

    /// What the agent may write, in words.
    pub fn writes(&self) -> String {
        match (self.role, self.owns.as_slice()) {
            (Role::Engineer | Role::Second, owns) if !owns.is_empty() => {
                format!("{} and the folder /scratch", owns.join(", "))
            }
            _ => "only the folder /scratch".to_string(),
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

/// A path both would write.
fn overlap(a: &[String], b: &[String]) -> Option<String> {
    a.iter().find_map(|x| {
        b.iter()
            .find(|y| within(x, y) || within(y, x))
            .map(|y| if x.len() > y.len() { x } else { y }.clone())
    })
}

/// `command` with every path of the folder `workdir` led into the workspace
/// `root`, where the package's own copy of that folder stands.
pub fn led_into(root: &str, workdir: &str, command: &str) -> String {
    let folder = workdir.trim_end_matches('/');
    if folder.is_empty() {
        return command.to_string();
    }
    let part = |c: char| c.is_alphanumeric() || "/._-".contains(c);
    let mut out = String::new();
    let mut rest = command;
    while let Some(at) = rest.find(folder) {
        let (before, after) = (&rest[..at], &rest[at + folder.len()..]);
        out.push_str(before);
        let ends = !after.starts_with(|c: char| part(c) && c != '/');
        if ends && !out.ends_with(part) {
            out.push_str(root);
        }
        out.push_str(folder);
        rest = after;
    }
    out + rest
}

/// The Python programs that `command` gives on the command line (`python3 -c
/// PROGRAM`), each as the shell would hand it over. One the shell fills in
/// first (`$`, a backquote) is left out.
pub fn programs(command: &str) -> Vec<String> {
    // Words, with `None` where a command ends.
    let mut words: Vec<Option<(String, bool)>> = Vec::new();
    let (mut word, mut open, mut filled) = (String::new(), false, false);
    let mut chars = command.chars();
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                open = true;
                word.extend(chars.by_ref().take_while(|c| *c != '\''));
            }
            '"' => {
                open = true;
                while let Some(c) = chars.next() {
                    match c {
                        '"' => break,
                        '\\' => match chars.next() {
                            Some('\n') | None => {}
                            Some(c) if "\\\"$`".contains(c) => word.push(c),
                            Some(c) => word.extend(['\\', c]),
                        },
                        c => {
                            filled |= c == '$' || c == '`';
                            word.push(c);
                        }
                    }
                }
            }
            '\\' => {
                open = true;
                word.extend(chars.next().filter(|c| *c != '\n'));
            }
            c if c.is_whitespace() || ";&|()<>".contains(c) => {
                if open {
                    words.push(Some((std::mem::take(&mut word), filled)));
                    (open, filled) = (false, false);
                }
                if c == '\n' || !c.is_whitespace() {
                    words.push(None);
                }
            }
            c => {
                open = true;
                filled |= c == '$' || c == '`';
                word.push(c);
            }
        }
    }
    if open {
        words.push(Some((word, filled)));
    }
    let mut out = Vec::new();
    for one in words.split(Option::is_none) {
        let one: Vec<&(String, bool)> = one.iter().flatten().collect();
        let python = one.iter().position(|(w, _)| {
            let name = w.rsplit('/').next().unwrap_or("");
            name == "python" || name.starts_with("python3")
        });
        let Some(at) = python else { continue };
        // Options come before the program; the first other word ends them.
        let rest = &one[at + 1..];
        let flag = rest.iter().take_while(|(w, _)| w.starts_with('-'));
        let flag = flag.into_iter().position(|(w, _)| w == "-c");
        if let Some((program, false)) = flag.and_then(|f| rest.get(f + 1)) {
            out.push(program.clone());
        }
    }
    out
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

fn word<'n>(packet: &'n Node, key: &str) -> Option<&'n str> {
    packet
        .get(key)
        .and_then(|m| m.value.as_str())
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

/// The absolute paths of a packet's list `key`. A path that is not text is
/// refused, not dropped: a dropped one would leave the packet with less than
/// the lead gave it.
fn paths(workdir: &str, name: &str, packet: &Node, key: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    let list = packet.get(key).and_then(|m| m.value.as_array());
    for entry in list.into_iter().flatten() {
        let path = entry
            .as_str()
            .filter(|p| !p.trim().is_empty())
            .ok_or_else(|| {
                format!("the packet {name:?}: {key} holds something that is not a path")
            })?;
        let path = absolute(workdir, path);
        if within(&path, PACKETS) || within(PACKETS, &path) || within(&path, "/scratch") {
            return Err(format!(
                "the packet {name:?}: {key} names {path}; {PACKETS} and /scratch are the workspaces'"
            ));
        }
        if !out.contains(&path) {
            out.push(path);
        }
    }
    Ok(out)
}

/// Whether the harness gives names like this itself.
fn kept(name: &str) -> bool {
    let round = name
        .rsplit_once("-r")
        .is_some_and(|(_, n)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
    round
        || [RESULT, GIVENS, SECOND, "coordinator", LEAD].contains(&name)
        || Seat::ALL.iter().any(|s| {
            name.strip_prefix(s.prefix())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
        })
}

/// The seats a packet names, or the auditor and QA. Leaving one of those two
/// out needs a reason.
fn seats(name: &str, packet: &Node, writes: bool) -> Result<(Vec<Seat>, String), String> {
    if !writes {
        return Ok((Vec::new(), String::new()));
    }
    let named = texts(packet, "signoffs");
    if named.is_empty() {
        return Ok((vec![Seat::Auditor, Seat::Qa], String::new()));
    }
    let mut seats = Vec::new();
    for word in &named {
        let seat = Seat::of(word)
            .ok_or_else(|| format!("the packet {name:?}: nobody signs as {word:?}"))?;
        if !seats.contains(&seat) {
            seats.push(seat);
        }
    }
    let why = word(packet, "signoffs_why").unwrap_or("").to_string();
    let left_out = [Seat::Auditor, Seat::Qa].iter().any(|s| !seats.contains(s));
    if left_out && why.is_empty() {
        return Err(format!(
            "the packet {name:?} leaves out the adversarial auditor or QA; say why in signoffs_why, or name both in signoffs"
        ));
    }
    Ok((seats, why))
}

/// The packages of a `delegate` call by name, each as its next round, or why
/// the group is refused. With `survey` the task's instructions must have been
/// set beside its files first.
pub fn read(
    workdir: &str,
    board: &Board,
    args: &Node,
    most: u32,
    survey: bool,
) -> Result<Vec<(String, Package)>, String> {
    let report = board.sitrep().ok_or(
        "there is no master report yet; file it with the sitrep tool before you give work out",
    )?;
    let claims = board.claims();
    if survey && claims.is_none() {
        return Err("the task's instructions were not set beside its files yet: call survey, file each given with its source, then call certify_givens".to_string());
    }
    let claims = claims.unwrap_or_default();
    let open = unanswered(&claims, &report.givens);
    if !open.is_empty() {
        let open: Vec<String> = open.iter().map(|c| c.render()).collect();
        return Err(format!(
            "the files speak against what the task's instructions state here, and no given of the master report answers it. File one for each, naming the claim, and call certify_givens:\n{}",
            open.concat()
        ));
    }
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
    let mut out: Vec<(String, Package)> = Vec::new();
    for packet in list {
        let name = word(packet, "name").ok_or("a packet has no name")?;
        let needed = |key: &str| {
            word(packet, key)
                .map(str::to_string)
                .ok_or_else(|| format!("the packet {name:?} has no {key}"))
        };
        let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
        if !name.chars().all(plain) || name.len() > 40 {
            return Err(format!(
                "the packet name {name:?} is over 40 characters or holds more than letters, digits, - and _"
            ));
        }
        if kept(name) {
            return Err(format!("the name {name:?} is kept for the harness"));
        }
        let owns = paths(workdir, name, packet, "owns")?;
        if let Some(own) = owns.iter().find(|own| within(&absolute(workdir, ""), own)) {
            return Err(format!(
                "the packet {name:?} would own {own}, which holds the whole working directory; name the files it writes"
            ));
        }
        let check = word(packet, "check").unwrap_or("").to_string();
        if !owns.is_empty() && ["", ":", "true", "exit 0"].contains(&check.as_str()) {
            return Err(format!(
                "the packet {name:?} writes files, so it needs a check: a command that fails when they are wrong"
            ));
        }
        if check.contains("chr(") {
            return Err(format!(
                "the check of {name:?} spells a path in character codes; write it plainly, as relative/path or {workdir}/path: both mean the package's copy"
            ));
        }
        let requirements = texts(packet, "requirements");
        if requirements.is_empty() {
            return Err(format!(
                "the packet {name:?} names no requirement of the master report"
            ));
        }
        for id in &requirements {
            if !report.requirements.iter().any(|r| r.id == *id) {
                return Err(format!("the packet {name:?} names the requirement {id:?}, which the master report does not hold"));
            }
        }
        let gates = texts(packet, "quality_gates");
        let mut said: Vec<&str> = gates.iter().map(String::as_str).collect();
        said.extend(word(packet, "brief"));
        said.extend(EDGES.iter().filter_map(|(key, _)| word(packet, key)));
        let of = report.requirements.iter();
        let of = of.filter(|r| requirements.contains(&r.id));
        let orders: Vec<&str> = of
            .flat_map(|r| [r.text.as_str(), r.check.as_str()])
            .collect();
        let mut givens = texts(packet, "givens");
        for r in report
            .requirements
            .iter()
            .filter(|r| requirements.contains(&r.id))
        {
            for limit in crate::quantity::dependencies(&r.check).into_iter().chain(
                report
                    .evidence
                    .iter()
                    .filter(|e| e.requirement == r.id)
                    .flat_map(|e| e.dependencies()),
            ) {
                if !givens.contains(&limit) {
                    givens.push(limit);
                }
            }
        }
        may_rest(&givens, &said, &orders, &report.givens, &claims)
            .map_err(|why| format!("the packet {name:?} {why}"))?;
        let needs = texts(packet, "needs");
        for before in &needs {
            if before == name {
                return Err(format!("the packet {name:?} cannot depend on itself"));
            }
            let done = board.package(before).is_some_and(|p| match p.state {
                State::Integrated(_) => true,
                // Work that only reports has nothing to integrate.
                State::Submitted(_) => p.owns.is_empty(),
                _ => false,
            });
            if !done {
                return Err(format!(
                    "the packet {name:?} needs {before:?}, which is not integrated yet"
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
        for (other, theirs) in &out {
            if other == name {
                return Err(format!("two packets are named {name:?}"));
            }
            if let Some(path) = overlap(&owns, &theirs.owns) {
                return Err(format!(
                    "the packets {other:?} and {name:?} would both write {path}; give each file one owner"
                ));
            }
        }
        let (seats, excused) = seats(name, packet, !owns.is_empty())?;
        let package = Package {
            role: needed("role")?,
            task: needed("brief")?,
            reads: paths(workdir, name, packet, "reads")?,
            givens,
            requirements,
            needs,
            gates,
            edges: EDGES
                .iter()
                .map(|(key, _)| {
                    let kind = key.trim_start_matches("edge_").replace('_', " ");
                    Ok((kind, needed(key)?))
                })
                .collect::<Result<_, String>>()?,
            check,
            seats,
            excused,
            allocation: Allocation::read(
                packet.get("allocation").map(|m| &m.value),
                Allocation::default(),
            )
            .map_err(|why| format!("the packet {name:?}: {why}"))?,
            apps: packet
                .get("uses_applications")
                .and_then(|m| m.value.as_bool())
                .unwrap_or(false),
            round: board.package(name).map_or(1, |p| p.round + 1),
            owns,
            state: State::Working,
        };
        // A copied output is a dependency even if its producer owns a directory.
        for (producer, prior) in board.packages() {
            if producer == name {
                continue;
            }
            if let Some(path) = overlap(&prior.owns, &package.reads) {
                if !matches!(prior.state, State::Integrated(_))
                    || !package.needs.contains(&producer)
                {
                    return Err(format!("{name} reads {path} from {producer}. Integrate {producer} first and include it in needs."));
                }
            }
        }
        for (other, theirs) in &out {
            if let Some(path) = overlap(&package.owns, &theirs.reads)
                .or_else(|| overlap(&theirs.owns, &package.reads))
            {
                return Err(format!("{name} and {other} would read and write {path} concurrently. Integrate the producer first and declare it in needs."));
            }
            if package.needs.contains(other) || theirs.needs.iter().any(|n| n == name) {
                return Err(format!("{name} and {other} depend on work being revised in this batch. Dispatch them in dependency order."));
            }
        }
        out.push((name.to_string(), package));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Sitrep;
    use crate::givens::{Claim, Standing, Stated};

    fn board(name: &str) -> Board {
        let board = Board::new(
            std::env::temp_dir()
                .join(format!("om-ple-packet-{}-{name}", std::process::id()))
                .join("board.jsonl"),
        );
        let args = r#"{"objective":"o","environment":"e","givens":[{"name":"q","what":"the load","value":"5","unit":"kPa","document":"brief","place":"p","quote":"5 kPa"}],"requirements":[{"id":"R1","text":"t","check":"c"}]}"#;
        let report = Sitrep::read(&om_json::parse(args.as_bytes()).unwrap()).unwrap();
        board.report(report).unwrap();
        board.stand("q", Standing::BriefOnly).unwrap();
        board
    }

    /// One packet with `extra` after a good one's fields.
    fn packet(name: &str, owns: &str, extra: &str) -> String {
        format!(
            r#"{{"name":"{name}","role":"software_engineer","brief":"b","owns":{owns},"check":"test -s t.csv","requirements":["R1"],"edge_acts_of_god":"g","edge_code":"c","edge_environment":"v","edge_wear":"w"{extra}}}"#
        )
    }

    fn list(board: &Board, list: &[String]) -> Result<Vec<Package>, String> {
        let args = format!("{{\"minutes\":5,\"packets\":[{}]}}", list.join(","));
        read(
            "/app",
            board,
            &om_json::parse(args.as_bytes()).unwrap(),
            3,
            false,
        )
        .map(|l| l.into_iter().map(|(_, p)| p).collect())
    }

    fn engineer(role: Role) -> Packet {
        Packet {
            scope: "loads".to_string(),
            role,
            round: 1,
            brief: String::new(),
            owns: vec!["/app/loads".to_string()],
            check: String::new(),
            root: "/tmp/packets/loads".to_string(),
            apps: false,
            uid: None,
            sums: String::new(),
            allocation: Allocation::default(),
        }
    }

    #[test]
    fn every_path_an_agent_names_is_in_its_workspace() {
        assert_eq!(absolute("/app", "out/../a//b/./c"), "/app/a/b/c");
        assert!(within("/app/a/b", "/app/a") && !within("/app/ab", "/app/a"));
        let p = engineer(Role::Engineer);
        for (path, at) in [
            ("loads/a.csv", "/tmp/packets/loads/app/loads/a.csv"),
            ("/app/in.csv", "/tmp/packets/loads/app/in.csv"),
            ("/etc/passwd", "/tmp/packets/loads/etc/passwd"),
            ("../../../../x", "/tmp/packets/loads/x"),
            (
                "/tmp/packets/other/app/x",
                "/tmp/packets/loads/tmp/packets/other/app/x",
            ),
            (
                "/tmp/packets/loads/scratch/a",
                "/tmp/packets/loads/scratch/a",
            ),
            ("/tmp/packets/loads", "/tmp/packets/loads"),
            (
                "/tmp/packets/loads-2/x",
                "/tmp/packets/loads/tmp/packets/loads-2/x",
            ),
        ] {
            assert_eq!(p.place(&p.named("/app", path)), at, "{path}");
        }
        assert!(p.may_write("/app/loads/a.csv") && p.may_write("/scratch/x.py"));
        assert!(!p.may_write("/app/report.md") && !p.may_write("/SITREP.md"));
        // A signer reads the same files and may write none of them.
        let qa = engineer(Role::Signer(Seat::Qa));
        assert!(!qa.may_write("/app/loads/a.csv") && qa.may_write("/scratch/book.jsonl"));
        assert_eq!(Packet::name_of("loads", qa.role, 1), "qa-loads");
        assert_eq!(Packet::name_of("loads", Role::Engineer, 2), "loads-r2");
    }

    #[test]
    fn a_check_that_names_the_real_folder_means_the_packages_copy() {
        let to = |command: &str| led_into("/tmp/packets/a", "/app", command);
        assert_eq!(
            to("python3 /app/x.py \"/app/in/a.csv\" && cd /app"),
            "python3 /tmp/packets/a/app/x.py \"/tmp/packets/a/app/in/a.csv\" && cd /tmp/packets/a/app"
        );
        for other in ["ls /apples /opt/app/x", "cat app/x /tmp/packets/a/app/x"] {
            assert_eq!(to(other), other);
        }
        assert_eq!(led_into("/tmp/packets/a", "/", "cat /x"), "cat /x");
    }

    #[test]
    fn the_programs_in_a_check_are_read_as_the_shell_would() {
        let one = |command: &str| programs(command);
        assert_eq!(
            one("cd /app && python3 -c 'print(open('/app/x.json'))' && test -s y"),
            ["print(open(/app/x.json))"]
        );
        assert_eq!(
            one(
                r#"python3 a.py; /usr/bin/python3 -I -c "print(\"a b\", 'c')" x|python -c 'import json'"#
            ),
            [r#"print("a b", 'c')"#, "import json"]
        );
        // The shell fills these in: they cannot be read before.
        for unknown in [
            r#"python3 -c "print($HOME)""#,
            "python3 -c \"`date`\"",
            "echo -c x",
        ] {
            assert!(one(unknown).is_empty(), "{unknown}");
        }
    }

    #[test]
    fn a_copied_output_requires_a_dependency_edge() {
        let board = board("copy");
        let mut producer = list(&board, &[packet("source", r#"["out"]"#, "")])
            .unwrap()
            .remove(0);
        producer.state = State::Integrated("a".into());
        board.put("source", producer).unwrap();
        assert!(
            list(&board, &[packet("sink", "[]", r#","reads":["out/t.csv"]"#)])
                .unwrap_err()
                .contains("needs")
        );
        let sink = packet("sink", "[]", r#","reads":["out/t.csv"],"needs":["source"]"#);
        assert!(list(&board, &[sink]).is_ok());
    }

    #[test]
    fn parallel_reads_require_stable_inputs() {
        let board = board("inputs");
        let reader = packet("reader", "[]", r#","reads":["out/t.csv"]"#);
        let writer = packet("writer", r#"["out"]"#, "");
        for batch in [[reader.clone(), writer.clone()], [writer, reader.clone()]] {
            assert!(list(&board, &batch).unwrap_err().contains("concurrently"));
        }
        assert!(list(
            &board,
            &[reader, packet("another", "[]", r#","reads":["out"]"#)]
        )
        .is_ok());
    }

    #[test]
    fn packets_that_would_write_the_same_file_are_refused() {
        let board = board("same");
        let why = list(
            &board,
            &[
                packet("a", r#"["out"]"#, ""),
                packet("b", r#"["/app/out/t.csv"]"#, ""),
            ],
        )
        .unwrap_err();
        assert!(why.contains("/app/out/t.csv"), "{why}");
        let good = list(
            &board,
            &[packet("a", r#"["out/a"]"#, ""), packet("b", "[]", "")],
        )
        .unwrap();
        assert_eq!(good[0].owns, ["/app/out/a"]);
        assert!(good[1].owns.is_empty() && good[1].seats.is_empty());
        for (bad, says) in [
            (packet("a b", "[]", ""), "letters"),
            (packet("qa-a", "[]", ""), "kept for the harness"),
            (packet("auditor", "[]", ""), "kept for the harness"),
            (packet("result", "[]", ""), "kept for the harness"),
            (packet("a-r2", "[]", ""), "kept for the harness"),
            (packet("givens", "[]", ""), "kept for the harness"),
            (packet("a", r#"["out",7]"#, ""), "not a path"),
            (packet("a", r#"[""]"#, ""), "not a path"),
            (packet("a", r#"["."]"#, ""), "whole working directory"),
            (packet("a", r#"["/"]"#, ""), "workspaces"),
            (packet("a", r#"["/tmp"]"#, ""), "workspaces"),
            (packet("a", r#"["/scratch/x"]"#, ""), "workspaces"),
            (packet("a", r#"["/tmp/packets/b/x"]"#, ""), "workspaces"),
        ] {
            let why = list(&board, &[bad]).unwrap_err();
            assert!(why.contains(says), "{why}");
        }
        assert!(list(&board, &[]).is_err());
        assert!(!kept("quality-room") && !kept("a-roof") && kept("staff-x"));
    }

    #[test]
    fn a_packet_rests_only_on_what_the_master_report_holds() {
        let board = board("rests");
        list(&board, &[packet("a", "[]", r#","givens":["q"]"#)]).unwrap();
        for (bad, says) in [
            (packet("a", "[]", r#","givens":["wind"]"#), "\"wind\""),
            (packet("a", "[]", r#","needs":["b"]"#), "not integrated"),
            (
                packet("a", r#"["t.csv"]"#, "").replace("test -s t.csv", "true"),
                "needs a check",
            ),
            (
                packet("a", r#"["t.csv"]"#, "")
                    .replace("test -s t.csv", "python3 -c 'open(chr(47)+chr(97))'"),
                "spells",
            ),
            (
                packet("a", "[]", "").replace(r#""edge_wear":"w""#, r#""edge_wear":" ""#),
                "edge_wear",
            ),
        ] {
            let why = list(&board, &[bad]).unwrap_err();
            assert!(why.contains(says), "{why}");
        }
    }

    #[test]
    fn referenced_threshold_is_a_real_package_dependency() {
        let board = board("limit");
        let mut report = board.sitrep().unwrap();
        report.requirements[0].check = "pressure <- result <= $q kPa".into();
        board.report(report.clone()).unwrap();
        let request = packet("a", "[]", "");
        let mut package = list(&board, std::slice::from_ref(&request))
            .unwrap()
            .remove(0);
        assert_eq!(package.givens, ["q"]);
        package.state = State::Integrated("a".into());
        board.put("a", package).unwrap();
        report.givens[0].place = "revision B".into();
        board.report(report).unwrap();
        assert!(matches!(
            board.package("a").unwrap().state,
            State::Returned(_)
        ));
        assert!(list(&board, &[packet("b", "[]", "")])
            .unwrap_err()
            .contains("not certified"));
    }

    #[test]
    fn no_packet_goes_out_on_a_value_that_is_not_certified() {
        let board = board("certified");
        let on_q = packet("a", "[]", r#","givens":["q"]"#);
        list(&board, std::slice::from_ref(&on_q)).unwrap();
        for standing in [Standing::Claimed, Standing::Disputed("7 kPa".to_string())] {
            board.stand("q", standing).unwrap();
            let why = list(&board, std::slice::from_ref(&on_q)).unwrap_err();
            assert!(why.contains("not certified"), "{why}");
        }
        board.stand("q", Standing::Confirmed).unwrap();
        // The survey is owed where the readers are there.
        let args = format!("{{\"packets\":[{on_q}]}}");
        let args = om_json::parse(args.as_bytes()).unwrap();
        let why = read("/app", &board, &args, 3, true).unwrap_err();
        assert!(why.contains("call survey"), "{why}");
        // What the files speak against must be answered by a given.
        let claim = Claim {
            id: "C1".to_string(),
            quote: "12.5 m".to_string(),
            sentence: "The tank is 12.5 m wide.".to_string(),
            value: "12.5".to_string(),
            unit: "m".to_string(),
            same: Vec::new(),
            others: vec![Stated {
                value: "15.2".to_string(),
                unit: "m".to_string(),
                document: "/app/tank.csv".to_string(),
                revision: String::new(),
                place: "row=2".to_string(),
                text: "tank width,15.2".to_string(),
                loose: false,
            }],
        };
        board.survey(vec![claim.clone()], Vec::new()).unwrap();
        let why = read("/app", &board, &args, 3, true).unwrap_err();
        assert!(why.contains("12.5 m") && why.contains("15.2 m"), "{why}");
        // One nothing speaks against may not stand in a brief uncertified.
        let quiet = Claim {
            others: Vec::new(),
            ..claim
        };
        board.survey(vec![quiet], Vec::new()).unwrap();
        read("/app", &board, &args, 3, true).unwrap();
        let wide = on_q.replace(r#""brief":"b""#, r#""brief":"make it 12.5 m wide""#);
        let why = list(&board, &[wide]).unwrap_err();
        assert!(why.contains("C1"), "{why}");
    }

    #[test]
    fn the_auditor_and_qa_sign_unless_the_lead_says_why_not() {
        let board = board("seats");
        let one = |extra: &str| list(&board, &[packet("a", r#"["t"]"#, extra)]);
        assert_eq!(one("").unwrap()[0].seats, [Seat::Auditor, Seat::Qa]);
        let why = one(r#","signoffs":["qa_engineer"]"#).unwrap_err();
        assert!(why.contains("signoffs_why"), "{why}");
        let excused = one(r#","signoffs":["qa_engineer"],"signoffs_why":"a plain copy""#).unwrap();
        assert_eq!(excused[0].seats, [Seat::Qa]);
        assert_eq!(excused[0].excused, "a plain copy");
        let more = one(r#","signoffs":["adversarial_auditor","qa_engineer","staff_engineer"]"#);
        assert_eq!(more.unwrap()[0].seats.len(), 3);
    }

    #[test]
    fn a_long_report_is_cut_at_a_character() {
        assert_eq!(clip("short", 10), "short");
        assert!(clip("ééé", 3).starts_with("é\n[cut"));
    }

    #[test]
    fn an_agent_is_told_what_it_may_write() {
        for (role, owns, said) in [
            (Role::Engineer, true, "/app/loads and the folder /scratch"),
            (Role::Second, true, "/app/loads and the folder /scratch"),
            (Role::Engineer, false, "only the folder /scratch"),
            (Role::Signer(Seat::Qa), true, "only the folder /scratch"),
        ] {
            let mut p = engineer(role);
            if !owns {
                p.owns.clear();
            }
            assert_eq!(p.writes(), said, "{role:?}");
        }
        let paths = |list: &[&str]| list.iter().map(|p| p.to_string()).collect::<Vec<_>>();
        for (a, b, both) in [
            ("/a/b/c", "/a/b", Some("/a/b/c")),
            ("/a/b", "/a/b/c", Some("/a/b/c")),
            ("/a/b", "/a/c", None),
        ] {
            assert_eq!(overlap(&paths(&[a]), &paths(&[b])).as_deref(), both);
        }
    }

    #[test]
    fn the_shells_quoting_is_undone_before_a_program_is_read() {
        for (command, program) in [
            (r#"python3 -c "a\$b \"c\" \\ \d""#, Some(r#"a$b "c" \ \d"#)),
            ("python3 -c \"a\\\nb\"", Some("ab")),
            (r"python3 -c a\ b", Some("a b")),
            ("python3 -c a\\\nb", Some("ab")),
            ("python3 -c a$x", None),
            (r#"python3 -c "a`x`""#, None),
            (r#"python3 -c "a$x""#, None),
            ("python3 -c 'a$x'", Some("a$x")),
        ] {
            let found = programs(command);
            assert_eq!(found, Vec::from_iter(program), "{command:?}");
        }
    }

    #[test]
    fn packets_stay_within_their_number_their_names_and_one_owner() {
        let ok = |b: &Board, packets: &[String]| list(b, packets).is_ok();
        let b = board("bounds");
        let many = |n: usize| -> Vec<String> {
            (0..n)
                .map(|i| packet(&format!("p{i}"), &format!(r#"["o{i}.csv"]"#), ""))
                .collect()
        };
        assert!(ok(&b, &many(3)));
        assert!(!ok(&b, &many(4)) && !ok(&b, &[]));
        for (length, taken) in [(40, true), (41, false)] {
            let name = "n".repeat(length);
            assert_eq!(ok(&b, &[packet(&name, r#"["t.csv"]"#, "")]), taken);
        }

        // What another needs must be in, or be a report that was handed in.
        for (name, owns, state, met) in [
            ("in", "a.csv", State::Integrated("s".into()), true),
            ("report", "", State::Submitted("s".into()), true),
            ("handed", "b.csv", State::Submitted("s".into()), false),
            ("signed", "c.csv", State::Certified("s".into()), false),
        ] {
            let b = board(name);
            let before = if owns.is_empty() {
                "[]".to_string()
            } else {
                format!(r#"["{owns}"]"#)
            };
            let mut first = list(&b, &[packet(name, &before, "")]).unwrap().remove(0);
            first.state = state;
            b.put(name, first).unwrap();
            let after = packet("next", r#"["n.csv"]"#, &format!(r#","needs":["{name}"]"#));
            assert_eq!(ok(&b, &[after]), met, "{name}");
        }

        // A file that is signed and not yet in may be written only by its own
        // package, which then begins its next round.
        let b = board("signed-file");
        let mut first = list(&b, &[packet("p", r#"["t.csv"]"#, "")])
            .unwrap()
            .remove(0);
        assert_eq!(first.round, 1);
        first.state = State::Certified("s".into());
        b.put("p", first).unwrap();
        assert!(!ok(&b, &[packet("q", r#"["t.csv"]"#, "")]));
        assert!(ok(&b, &[packet("q", r#"["u.csv"]"#, "")]));
        let again = list(&b, &[packet("p", r#"["t.csv"]"#, "")]).unwrap();
        assert_eq!(again[0].round, 2);
    }
}
