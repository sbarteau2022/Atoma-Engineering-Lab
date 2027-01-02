//! The commands the harness itself runs in the task container for the
//! brigade: an agent's workspace, a package's fixed check, the digests of its
//! files and its way into the real folder. No agent writes any of them; only
//! the check is given, by the lead, and nobody can change it after.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-27).
//! No source file is carried.
//!
//! A workspace is a folder that mirrors the root and holds a real copy of the
//! working directory ([`prepare`]): what a package writes at `/app/x.csv` is
//! `/tmp/packets/NAME/app/x.csv` until the lead integrates it. An agent's
//! tools place every path in it ([`crate::packet::Packet::place`]) and refuse
//! one that a link takes out of it ([`inside`]).
//!
//! A check runs programs, and a program is not held by the tools' paths. Where
//! the container allows it, it runs as a user of its own who can write the
//! workspace and nothing of the real folder ([`wall`]). Where it does not, the
//! real folder is read before and after, and a check that changed it fails.

use crate::board::{Board, State};
use crate::deliverables::{missing, quoted};
use crate::meter::How;
use crate::packet::{led_into, programs, within, Packet};
use crate::plan::Desk;
use crate::session::Session;
use std::sync::PoisonError;
use std::time::Instant;

/// The most files an agent is told of.
const MOST_FILES: usize = 200;

const PREPARE: &str = include_str!("sh/prepare.sh");
const WALL: &str = include_str!("sh/wall.sh");
/// The most seconds a check may take.
const CHECK_SEC: u64 = 600;
/// The most of a check's output that is shown: its end.
const CHECK_BYTES: usize = 4_000;
/// The largest file of the working directory that is copied unasked.
const COPY_BYTES: u64 = 256 << 20;
/// Where a package is tried on the real folder's files before it goes in.
const STAGE: &str = "integration";

/// What a check gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    pub passed: bool,
    pub said: String,
}

fn tail(text: &str, most: usize) -> &str {
    let mut at = text.len().saturating_sub(most);
    while !text.is_char_boundary(at) {
        at += 1;
    }
    &text[at..]
}

/// Runs a harness command that must succeed and say all it has to say.
fn must(session: &Session, command: &str, longest: u64) -> Result<String, String> {
    let (output, cut) = ran(session, command, longest)?;
    if cut {
        return Err(
            "the container cut the output of a command of the harness's own; nothing is taken from it"
                .to_string(),
        );
    }
    Ok(output)
}

/// [`must`] for a command that lists files and may be run twice: a list too
/// long for one output is written to a file and read whole.
fn listed(session: &Session, command: &str, longest: u64) -> Result<String, String> {
    let (output, cut) = ran(session, command, longest)?;
    if !cut {
        return Ok(output);
    }
    let into = format!("t=$(mktemp) && {{ {command}; }} > \"$t\" && echo \"$t\"");
    let at = must(session, &into, longest)?.trim().to_string();
    let file = session.read_whole(&at).map_err(|e| e.to_string());
    must(session, &format!("rm -f -- {}", quoted(&at)), 60)?;
    let file = file?;
    if file.truncated {
        return Err(format!(
            "the list of files is {} bytes long and cannot be read whole; give fewer files",
            file.size
        ));
    }
    // The list may name the file it was being written to.
    Ok(String::from_utf8_lossy(&file.bytes)
        .split_inclusive('\n')
        .filter(|line| !line.contains(&at))
        .collect())
}

/// What a command that succeeded said, and whether that was cut.
fn ran(session: &Session, command: &str, longest: u64) -> Result<(String, bool), String> {
    let ran = session.exec(command, longest).map_err(|e| e.to_string())?;
    if ran.exit_code == 0 && !ran.timed_out {
        return Ok((ran.output, ran.truncated));
    }
    Err(format!(
        "exit_code={}: {}",
        ran.exit_code,
        tail(ran.output.trim(), 500)
    ))
}

fn words(paths: impl Iterator<Item = String>) -> String {
    paths.map(|p| quoted(&p)).collect::<Vec<_>>().join(" ")
}

/// Whether `uid` is a wall in this container; if not, why.
pub fn wall(session: &Session, workdir: &str, uid: u32) -> Result<(), String> {
    let command = format!("bash -c {} wall {} {uid}", quoted(WALL), quoted(workdir));
    let said = must(session, &command, 120)?;
    match said.trim() {
        "walled" => Ok(()),
        said => Err(said.trim_start_matches("open: ").to_string()),
    }
}

/// The digest and path of every file at or under `paths`, sorted; `root`
/// stands before them on the disk and is left out. A missing path has none.
pub fn sums(session: &Session, root: &str, paths: &[String]) -> Result<String, String> {
    if paths.is_empty() {
        return Ok(String::new());
    }
    let list = words(paths.iter().map(|p| format!("{root}{p}")));
    let out = listed(
        session,
        &format!("for f in {list}; do if [ -e \"$f\" ]; then find -L \"$f\" -type f -exec sha256sum {{}} + ; fi; done | LC_ALL=C sort"),
        120,
    )?;
    Ok(if root.is_empty() {
        out
    } else {
        out.replace(&format!("  {root}/"), "  /")
    })
}

/// Every file of the real folder with its size and time of change.
pub fn state(session: &Session, workdir: &str) -> Result<Vec<String>, String> {
    let command = format!(
        "find {} -path /tmp/packets -prune -o -type f -printf '%p\\t%s %T@\\n' | LC_ALL=C sort",
        quoted(workdir)
    );
    Ok(listed(session, &command, 120)?
        .lines()
        .map(str::to_string)
        .collect())
}

/// How the working directory stood before the first agent began.
#[derive(Clone, Debug, Default)]
pub struct Opening {
    /// The container's clock.
    at: String,
    files: Vec<String>,
}

impl Opening {
    pub(crate) fn paths(&self) -> impl Iterator<Item = &str> {
        self.files
            .iter()
            .filter_map(|line| line.split_once('\t').map(|(path, _)| path))
    }

    pub fn read(session: &Session, workdir: &str) -> Result<Opening, String> {
        let at = must(session, "date +%s.%N", 60)?.trim().to_string();
        if om_calc::Rat::parse(&at).is_err() {
            return Err(format!("the container's clock says {at:?}"));
        }
        let files = match workdir {
            "/" => Vec::new(),
            dir => state(session, dir)?,
        };
        Ok(Opening { at, files })
    }

    /// Where a document stands that is named from some folder below the working
    /// directory, as a brief names it from its own: the one file whose path
    /// ends so. `path` itself where it was there, or where none or several do.
    pub(crate) fn place(&self, workdir: &str, path: &str) -> String {
        if self.held(path) {
            return path.to_string();
        }
        let under = path.strip_prefix(workdir).unwrap_or(path);
        let end = format!("/{}", under.trim_start_matches('/'));
        let mut ending = self.paths().filter(|p| end.len() > 1 && p.ends_with(&end));
        match (ending.next(), ending.next()) {
            (Some(one), None) => one.to_string(),
            _ => path.to_string(),
        }
    }

    /// Whether the file was in the working directory then.
    pub fn held(&self, path: &str) -> bool {
        let mut names = self.files.iter().filter_map(|l| l.split('\t').next());
        names.any(|name| name == path)
    }

    /// The files at or under `paths` written since. One that carries an older
    /// date (taken out of an archive) is not among them, nor one that stands
    /// as it did, whatever its date.
    pub fn since(&self, session: &Session, paths: &[String]) -> Result<Vec<String>, String> {
        if self.at.is_empty() || paths.is_empty() {
            return Ok(Vec::new());
        }
        let list = words(paths.iter().cloned());
        let found = listed(
            session,
            &format!("for f in {list}; do if [ -e \"$f\" ]; then find -L \"$f\" -path /tmp/packets -prune -o -type f -newermt @{} -printf '%p\\t%s %T@\\n'; fi; done | LC_ALL=C sort -u", self.at),
            120,
        )?;
        let new = found.lines().filter(|l| !self.files.iter().any(|f| f == l));
        Ok(new
            .map(|l| l.split('\t').next().unwrap_or(l).to_string())
            .collect())
    }
}

/// `paths` in lots that a command line can hold.
fn lots(paths: &[String]) -> Vec<&[String]> {
    const LOT_BYTES: usize = 48 << 10;
    let mut out = Vec::new();
    let (mut from, mut size) = (0, 0);
    for (at, path) in paths.iter().enumerate() {
        if size + path.len() > LOT_BYTES && at > from {
            out.push(&paths[from..at]);
            (from, size) = (at, 0);
        }
        size += path.len() + 8;
    }
    if from < paths.len() {
        out.push(&paths[from..]);
    }
    out
}

/// Takes files of the real folder out of the workspace `root`.
pub fn leave_out(session: &Session, root: &str, paths: &[String]) -> Result<(), String> {
    for lot in lots(paths) {
        let list = words(lot.iter().map(|p| format!("{root}{p}")));
        must(session, &format!("rm -f -- {list}"), 120)?;
    }
    Ok(())
}

/// Those of `paths` that exist.
pub fn present(session: &Session, paths: &[String]) -> Result<Vec<String>, String> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let list = words(paths.iter().cloned());
    let command =
        format!("for f in {list}; do if [ -e \"$f\" ]; then printf '%s\\n' \"$f\"; fi; done");
    Ok(listed(session, &command, 60)?
        .lines()
        .map(str::to_string)
        .collect())
}

/// Those of `paths` that are files, and not folders.
pub fn files_among(session: &Session, paths: &[String]) -> Result<Vec<String>, String> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let list = words(paths.iter().cloned());
    let command =
        format!("for f in {list}; do if [ -f \"$f\" ]; then printf '%s\\n' \"$f\"; fi; done");
    Ok(listed(session, &command, 60)?
        .lines()
        .map(str::to_string)
        .collect())
}

/// Files that only the container's own user can read, until this is dropped.
pub struct Shut<'d> {
    session: &'d Session,
    /// The mode each had, and its path.
    modes: Vec<(String, String)>,
    /// Those that could not be closed.
    pub open: Vec<String>,
}

/// Closes files of the real folder to every other user, so that a program of
/// a workspace cannot read them by their whole path.
pub fn shut<'d>(session: &'d Session, paths: &[String]) -> Result<Shut<'d>, String> {
    let each = |lot: &[String], act: &str| {
        let list = words(lot.iter().cloned());
        let command = format!(
            "for f in {list}; do if [ -f \"$f\" ] && [ ! -L \"$f\" ]; then {act}; fi; done"
        );
        listed(session, &command, 120)
    };
    let mut shut = Shut {
        session,
        modes: Vec::new(),
        open: Vec::new(),
    };
    // Every mode is known before the first is changed.
    for lot in lots(paths) {
        let said = each(lot, "stat -c '%a %n' -- \"$f\"")?;
        let line = |l: &str| {
            l.split_once(' ')
                .map(|(m, p)| (m.to_string(), p.to_string()))
        };
        shut.modes.extend(said.lines().filter_map(line));
    }
    let known: Vec<String> = shut.modes.iter().map(|(_, path)| path.clone()).collect();
    for lot in lots(&known) {
        let said = each(
            lot,
            "chmod go-rwx -- \"$f\" 2>/dev/null || printf '%s\\n' \"$f\"",
        )?;
        shut.open.extend(said.lines().map(str::to_string));
    }
    Ok(shut)
}

impl Drop for Shut<'_> {
    fn drop(&mut self) {
        let mut by_mode: std::collections::BTreeMap<&str, Vec<String>> = Default::default();
        for (mode, path) in &self.modes {
            by_mode.entry(mode).or_default().push(path.clone());
        }
        for (mode, paths) in by_mode {
            for lot in lots(&paths) {
                let list = words(lot.iter().cloned());
                let command = format!(
                    "for f in {list}; do if [ -e \"$f\" ]; then chmod {mode} -- \"$f\"; fi; done"
                );
                if let Err(e) = must(self.session, &command, 120) {
                    let why = format!("om-ple: files were not opened again: {e}");
                    self.session.log(&why);
                }
            }
        }
    }
}

/// The files that differ between two readings of [`state`].
pub fn changed(before: &[String], after: &[String]) -> Vec<String> {
    let only = |a: &[String], b: &[String]| -> Vec<String> {
        let there: std::collections::HashSet<&String> = b.iter().collect();
        a.iter()
            .filter(|line| !there.contains(line))
            .map(|line| line.split('\t').next().unwrap_or(line).to_string())
            .collect()
    };
    let mut out = [only(before, after), only(after, before)].concat();
    out.sort();
    out.dedup();
    out
}

/// Whether the shell and Python can read `check` at all. One they cannot read
/// fails whatever the files hold, and no engineer can mend it.
pub fn readable(session: &Session, check: &str) -> Result<(), String> {
    let mut reads = format!("bash -n -c {}", quoted(check));
    for program in programs(check) {
        reads.push_str(&format!(
            " && {{ ! command -v python3 >/dev/null || python3 -c 'import ast, sys; ast.parse(sys.argv[1])' {}; }}",
            quoted(&program)
        ));
    }
    let ran = session
        .exec(&format!("{{ {reads}; }} 2>&1"), 60)
        .map_err(|e| e.to_string())?;
    if ran.exit_code == 0 || ran.timed_out {
        return Ok(());
    }
    Err(format!(
        "it can never pass, because it cannot be read: {}\nQuotes inside the same quotes end them. Give a longer program as a here-document, where nothing is escaped: python3 - <<'EOF', its lines, EOF on a line of its own.",
        tail(ran.output.trim_end(), 600)
    ))
}

/// Runs a packet's check in its workspace.
pub fn check(desk: &Desk, packet: &Packet) -> Result<Checked, String> {
    let what = format!("The check `{}`", packet.check);
    let command = led_into(&packet.root, &desk.task.workdir, &packet.check);
    run(desk, packet, &what, &command, None)
}

/// The most seconds between a program that is told to end and one that is
/// ended, and what the steps around it may take.
const KILL_AFTER: u64 = 5;
const AROUND: u64 = 60;

/// Ends every process of the workspace: those of its user, or where it has
/// none those that were started with its scratch folder as `$HOME`.
fn sweep(packet: &Packet) -> String {
    let own = match packet.uid {
        Some(uid) => format!("[ \"$(stat -c %u \"$p\" 2>/dev/null)\" = {uid} ]"),
        None => format!(
            "tr '\\0' '\\n' 2>/dev/null <\"$p/environ\" | grep -qxF {}",
            quoted(&format!("HOME={}/scratch", packet.root))
        ),
    };
    format!(
        "for p in /proc/[0-9]*; do if {own}; then kill -9 \"${{p#/proc/}}\" 2>/dev/null; fi; done"
    )
}

/// Runs `command` in the agent's copy of the working directory. `what` names
/// it in the answer. It gets the seconds the lead allows one program of this
/// package, or fewer when `asked` says so and why; then it is ended, and with
/// it all it started. What it left running ends with it in any case.
pub fn run(
    desk: &Desk,
    packet: &Packet,
    what: &str,
    command: &str,
    asked: Option<(u64, &str)>,
) -> Result<Checked, String> {
    let session = &desk.session;
    let root = &packet.root;
    let folder = quoted(&format!("{root}{}", desk.task.workdir));
    let scratch = format!("{root}/scratch");
    let env = format!(
        "env HOME={0} TMPDIR={0} PYTHONDONTWRITEBYTECODE=1",
        quoted(&scratch)
    );
    let meter = desk.meters.of(packet).filter(|m| m.running());
    let allowed = packet.allocation.program_seconds;
    let (longest, mut why) = match asked {
        Some((seconds, why)) if seconds < allowed => (seconds, why.to_string()),
        _ => (
            allowed,
            ": no program here may take longer, with all it starts. Make it faster or have it try fewer cases; if that cannot be, hand the work back as BLOCKED and say how long it needs".to_string(),
        ),
    };
    let own = desk.task.limits.exec_timeout_sec;
    let longest = longest.min(own.saturating_sub(AROUND).max(own / 2)).max(1);
    let longest = match &meter {
        None => longest,
        Some(meter) => {
            let left = meter.seconds(longest).ok_or("the agent was stopped")?;
            if left < longest {
                why.clear();
            }
            left
        }
    };
    let run = format!(
        "timeout -k {KILL_AFTER} {longest} bash -c {}",
        quoted(command)
    );
    let sweep = sweep(packet);
    // One at a time where a write outside is only seen: whose it was.
    let (command, turn) = match packet.uid {
        Some(uid) => (
            format!(
                "chown -hR {uid}:{uid} {root}; find {work} -path /tmp/packets -prune -o ! -type l -uid 0 -perm /022 -exec chmod go-w {{}} +; cd {folder} && {env} setpriv --reuid {uid} --regid {uid} --clear-groups --no-new-privs {run}; code=$?; {sweep}; exit $code",
                root = quoted(root),
                work = quoted(&desk.task.workdir),
            ),
            None,
        ),
        None => (
            format!("cd {folder} && {env} {run}; code=$?; {sweep}; exit $code"),
            Some(desk.checks.lock().unwrap_or_else(PoisonError::into_inner)),
        ),
    };
    let before = match &turn {
        Some(_) => state(session, &desk.task.workdir)?,
        None => Vec::new(),
    };
    let started = Instant::now();
    // The agent's own handle gives up the wait when the agent is stopped.
    let theirs = match &meter {
        Some(meter) => session.metered(meter.clone()),
        None => session.clone(),
    };
    let ran = match theirs.exec(&command, longest + AROUND) {
        Ok(ran) => ran,
        Err(e) => {
            must(session, &sweep, CHECK_SEC)?;
            return Err(e.to_string());
        }
    };
    let took = started.elapsed();
    let cut = ran.timed_out || (took.as_secs() >= longest && matches!(ran.exit_code, 124 | 137));
    let mut passed = ran.exit_code == 0 && !cut;
    let how = if cut {
        format!("was stopped after {longest} s{why}")
    } else {
        format!("ended with exit_code={}", ran.exit_code)
    };
    let mut said = format!(
        "{what} {how}. The end of its output:\n{}",
        tail(ran.output.trim_end(), CHECK_BYTES)
    );
    if turn.is_some() {
        let outside = changed(&before, &state(session, &desk.task.workdir)?);
        if !outside.is_empty() {
            passed = false;
            said.push_str(&format!(
                "\nIt fails: while it ran, files outside the workspace changed: {}",
                outside.join(", ")
            ));
        }
    }
    if let Some(meter) = &meter {
        let how = match (passed, cut) {
            (true, _) => How::Passed,
            (_, true) => How::Cut,
            _ => How::Failed,
        };
        meter.program(took, how, &said);
    }
    Ok(Checked { passed, said })
}

/// Where an agent's workspace comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base<'a> {
    /// The real folder as it stands.
    Real,
    /// What the package owns as this workspace holds it, on the real folder's
    /// other files.
    Workspace(&'a str),
    /// The same, from the agent's own workspace, whose scratch folder stays.
    Kept,
}

/// Makes an agent's workspace ready and shows that it can be written and read
/// back: the green check of one agent, before it starts. Gives what was left
/// out of the copy, one a line.
pub fn prepare(
    desk: &Desk,
    packet: &Packet,
    reads: &[String],
    base: Base,
) -> Result<String, String> {
    let (session, root) = (&desk.session, &packet.root);
    let (from, keep) = match base {
        Base::Real => ("", "no"),
        Base::Workspace(from) => (from, "no"),
        Base::Kept => (root.as_str(), "yes"),
    };
    let args = [
        root.clone(),
        desk.task.workdir.clone(),
        packet.uid.map_or(String::new(), |uid| uid.to_string()),
        from.to_string(),
        COPY_BYTES.to_string(),
        keep.to_string(),
    ];
    let args = args
        .into_iter()
        .chain(packet.owns.iter().cloned())
        .chain(["--".to_string()])
        .chain(reads.iter().cloned());
    let command = format!("bash -c {} prepare {}", quoted(PREPARE), words(args));
    let left_out = must(
        session,
        &command,
        CHECK_SEC.min(desk.task.limits.exec_timeout_sec),
    )?;
    let probe = format!("{root}/scratch/.green");
    let name = packet.name();
    session
        .write_file(&probe, name.as_bytes())
        .map_err(|e| e.to_string())?;
    let back = session.read_file(&probe).map_err(|e| e.to_string())?;
    if back.bytes != name.as_bytes() {
        return Err("what was written to the workspace does not read back".to_string());
    }
    must(session, &format!("rm -f {}", quoted(&probe)), 120)?;
    Ok(left_out)
}

/// The files in the workspace `root` by the names its agent gives them, those
/// at or under `first` before the rest, and how many are left out of the
/// list. The scratch folder and what Python compiled are not among them.
pub fn files(session: &Session, root: &str, first: &[String]) -> Result<Vec<String>, String> {
    let found = listed(
        session,
        &format!(
            "cd {} && find . \\( -path ./scratch -o -name __pycache__ -o -name .git \\) -prune -o \\( -type f -o -type l \\) -print | sort | cut -c2- | head -c 1000000",
            quoted(root)
        ),
        CHECK_SEC.min(120),
    )?;
    let named = |path: &str| first.iter().any(|own| within(path, own));
    let (mut out, rest): (Vec<String>, Vec<String>) =
        found.lines().map(str::to_string).partition(|p| named(p));
    out.extend(rest);
    let more = out.len().saturating_sub(MOST_FILES);
    out.truncate(MOST_FILES);
    if more > 0 {
        out.push(format!("and {more} more, which no input of yours names"));
    }
    Ok(out)
}

/// Refuses a path on the disk that a link takes out of the workspace `root`.
/// The tools write as the container's own user, whom no wall holds.
pub fn inside(session: &Session, root: &str, placed: &str) -> Result<(), String> {
    let command = format!(
        "r=$(readlink -m -- {}); p=$(readlink -m -- {}); case \"$p/\" in \"$r\"/*) echo in;; *) echo \"$p\";; esac",
        quoted(root),
        quoted(placed)
    );
    match must(session, &command, 30)?.trim() {
        "in" => Ok(()),
        out => Err(format!("the path leads out of your workspace, to {out}")),
    }
}

/// Why a package's own files cannot be handed in, if they cannot: those that
/// are missing, empty or links.
pub fn unfit(session: &Session, packet: &Packet) -> Result<Vec<String>, String> {
    let placed: Vec<String> = packet.owns.iter().map(|p| packet.place(p)).collect();
    let mut out: Vec<String> = missing(session, &placed)?
        .iter()
        .map(|p| {
            format!(
                "{} is missing or empty",
                p.strip_prefix(&packet.root).unwrap_or(p)
            )
        })
        .collect();
    if out.is_empty() {
        let links = listed(
            session,
            &format!("find {} -type l", words(placed.into_iter())),
            120,
        )?;
        out.extend(links.lines().map(|p| {
            format!(
                "{} is a link; a file is asked for",
                p.strip_prefix(&packet.root).unwrap_or(p)
            )
        }));
    }
    Ok(out)
}

/// Puts one certified package in the real folder. Its check runs first on a
/// fresh copy of that folder with the package in it, so the real one is
/// changed only by a package that passes there, and by nothing else.
pub fn integrate(desk: &Desk, name: &str) -> Result<String, String> {
    let (session, board): (&Session, &Board) = (&desk.session, &desk.board);
    let package = board
        .package(name)
        .ok_or_else(|| format!("there is no package {name:?}"))?;
    let State::Certified(signed) = &package.state else {
        return Err(format!(
            "the package {name:?} is not certified: everyone named for it must sign it first"
        ));
    };
    let root = Packet::root_of(name);
    let back = |why: String| -> Result<String, String> {
        board.move_to(name, State::Returned(vec![why.clone()]))?;
        Err(format!(
            "the package {name:?} is handed back and the real folder is as it was: {why}"
        ))
    };
    if sums(session, &root, &package.owns)? != *signed {
        return back("its files changed after they were signed".to_string());
    }
    let stage = Packet {
        scope: name.to_string(),
        role: crate::packet::Role::Engineer,
        round: package.round,
        brief: String::new(),
        owns: package.owns.clone(),
        check: package.check.clone(),
        root: Packet::root_of(&format!("{name}.{STAGE}")),
        apps: false,
        uid: desk.uid(),
        sums: signed.clone(),
        allocation: package.allocation,
    };
    prepare(desk, &stage, &package.reads, Base::Workspace(&root))?;
    let checked = check(desk, &stage)?;
    must(session, &format!("rm -rf {}", quoted(&stage.root)), 120)?;
    if !checked.passed {
        return back(format!(
            "on the real folder as it is now its check fails. {}",
            checked.said
        ));
    }
    let before = format!("{root}.before");
    let mut into = format!("set -e; rm -rf {}", quoted(&before));
    let mut undo = "set -e".to_string();
    for own in &package.owns {
        let real = quoted(own);
        let (new, old) = (
            quoted(&format!("{root}{own}")),
            quoted(&format!("{before}{own}")),
        );
        into.push_str(&format!(
            "; mkdir -p \"$(dirname {real})\" \"$(dirname {old})\"; if [ -e {real} ]; then mv {real} {old}; fi; cp -a {new} {real}; if [ \"$(id -u)\" = 0 ]; then chown -hR --reference=\"$(dirname {real})\" {real}; chmod -R u+rwX,go+rX {real}; fi"
        ));
        undo.push_str(&format!(
            "; rm -rf {real}; if [ -e {old} ]; then mv {old} {real}; fi"
        ));
    }
    let moved = must(session, &into, 120)
        .and_then(|_| sums(session, "", &package.owns))
        .and_then(|now| match now == *signed {
            true => Ok(()),
            false => Err("what arrived is not what was signed".to_string()),
        });
    if let Err(why) = moved {
        must(session, &undo, 120).map_err(|e| {
            format!("{why}; and what stood before could not be put back ({e}): it is in {before}")
        })?;
        return back(format!("it could not be copied: {why}"));
    }
    board.move_to(name, State::Integrated(signed.clone()))?;
    Ok(format!(
        "The package {name:?} is in the real folder: {}\nBefore it went in, on a copy of that folder: {}",
        package.owns.join(", "),
        checked.said
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meter::Allocation;
    use crate::packet::Role;
    use crate::stand::{self, Stand};
    use std::time::{Duration, Instant};

    #[test]
    fn a_tail_starts_on_a_whole_character() {
        for (text, most, end) in [("abc", 2, "bc"), ("abc", 9, "abc"), ("éé", 3, "é")] {
            assert_eq!(tail(text, most), end, "{text} {most}");
        }
    }

    #[test]
    fn paths_go_in_lots_a_command_line_can_hold() {
        const LOT: usize = 48 << 10;
        // Each path counts its length and 8 once it is in a lot.
        let cases: [(&[usize], &[usize]); 6] = [
            (&[], &[]),
            (&[100, 100, 100], &[3]),
            (&[1000, LOT - 1008], &[2]),
            (&[1000, LOT - 1007], &[1, 1]),
            (&[LOT + 1, 5], &[1, 1]),
            (&[5, LOT, 5], &[1, 1, 1]),
        ];
        for (lengths, sizes) in cases {
            let paths: Vec<String> = lengths.iter().map(|n| "p".repeat(*n)).collect();
            let got: Vec<usize> = lots(&paths).iter().map(|lot| lot.len()).collect();
            assert_eq!(got, sizes, "{lengths:?}");
        }
    }

    #[test]
    fn a_command_of_the_harness_that_fails_is_an_error() {
        let stand = stand::desk("x");
        let session = &stand.desk.session;
        assert_eq!(must(session, "echo ok", 60).unwrap(), "ok\n");
        let why = must(session, "echo no; exit 3", 60).unwrap_err();
        assert_eq!(why, "exit_code=3: no");
    }

    #[test]
    fn what_is_there_and_who_may_read_it() {
        use std::os::unix::fs::PermissionsExt;
        let stand = stand::desk("x");
        let session = &stand.desk.session;
        let file = stand.file("a.csv", b"1\n");
        let gone = format!("{}/none", stand.app());
        let both = [file.clone(), gone];
        assert_eq!(
            present(session, &both).unwrap(),
            std::slice::from_ref(&file)
        );
        let opening = Opening::default();
        assert_eq!(opening.since(session, &both).unwrap(), Vec::<String>::new());

        let mode = || std::fs::metadata(&file).unwrap().permissions().mode() & 0o777;
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
        let closed = shut(session, &both).unwrap();
        assert_eq!((mode(), closed.open.len()), (0o600, 0));
        drop(closed);
        assert_eq!(mode(), 0o644);
    }

    #[test]
    fn the_list_of_a_workspace_is_cut_at_its_bound() {
        let stand = stand::desk("x");
        for n in 0..MOST_FILES {
            stand.file(&format!("f{n:03}"), b"");
        }
        let list = || files(&stand.desk.session, &stand.app(), &[]).unwrap();
        assert_eq!(list().len(), MOST_FILES);
        assert!(!list().iter().any(|l| l.starts_with("and ")));
        stand.file("g1", b"");
        stand.file("g2", b"");
        let list = list();
        assert_eq!(list.len(), MOST_FILES + 1);
        assert_eq!(
            list.last().unwrap(),
            "and 2 more, which no input of yours names"
        );
    }

    fn ran(stand: &Stand, packet: &Packet, command: &str, asked: Option<(u64, &str)>) -> Checked {
        run(&stand.desk, packet, "It", command, asked).unwrap()
    }

    #[test]
    fn a_program_gets_the_seconds_it_is_allowed_and_no_more() {
        let mut stand = stand::desk("x");
        let mut packet = stand.packet("frame", Role::Engineer, &[], "true");
        let got = ran(&stand, &packet, "exit 124", None);
        assert!(
            got.said.starts_with("It ended with exit_code=124."),
            "{}",
            got.said
        );
        assert!(!got.passed);
        let got = ran(&stand, &packet, "sleep 3", Some((1, ": because X")));
        let said = "It was stopped after 1 s: because X. The end";
        assert!(got.said.starts_with(said), "{}", got.said);
        // Asked for no less than is allowed: the allowance is the reason.
        packet.allocation.program_seconds = 1;
        for asked in [None, Some((1, ": because X"))] {
            let got = ran(&stand, &packet, "sleep 3", asked);
            let said = "It was stopped after 1 s: no program here may take longer";
            assert!(got.said.starts_with(said), "{asked:?}: {}", got.said);
        }
        // A task with short commands: half of what one may take is left.
        stand.change().task.limits.exec_timeout_sec = 100;
        packet.allocation.program_seconds = 600;
        let got = ran(&stand, &packet, r"tr '\0' ' ' </proc/$PPID/cmdline", None);
        assert!(got.said.contains("timeout -k 5 50 bash -c"), "{}", got.said);
    }

    #[test]
    fn a_program_is_counted_as_it_ended_and_gets_what_time_is_left() {
        let stand = stand::desk("x");
        let mut packet = stand.packet("frame", Role::Engineer, &[], "true");
        packet.allocation = Allocation {
            program_minutes: 1,
            ..Allocation::default()
        };
        let meter = stand
            .desk
            .meters
            .open(&packet, Instant::now() + Duration::from_secs(600));
        let count = |part: &str| assert!(meter.render().contains(part), "{}", meter.render());
        ran(&stand, &packet, "true", None);
        count("(0 failed, 0 of them out of time)");
        ran(&stand, &packet, "false", None);
        count("(1 failed, 0 of them out of time)");
        // A few seconds of the minute are left: the reason asked with is not why.
        // Both commands above have already used real time, especially on busy CI.
        let remaining = meter.seconds(60).unwrap();
        meter.program(
            Duration::from_secs(remaining.saturating_sub(2)),
            How::Passed,
            "",
        );
        assert_eq!(meter.seconds(30), Some(2));
        let got = ran(&stand, &packet, "sleep 9", Some((30, ": because X")));
        assert!(
            got.said.starts_with("It was stopped after "),
            "{}",
            got.said
        );
        assert!(!got.said.contains("because X"), "{}", got.said);
        count("(2 failed, 1 of them out of time)");
    }

    #[test]
    fn a_check_that_cannot_be_read_is_told_apart_from_one_that_fails() {
        let stand = stand::desk("x");
        let session = &stand.desk.session;
        for (check, read) in [
            ("true", true),
            ("false", true),
            ("echo 'one", false),
            ("if true", false),
        ] {
            assert_eq!(readable(session, check).is_ok(), read, "{check}");
        }
    }

    /// The user that may write anywhere is no wall.
    #[test]
    fn root_is_no_wall() {
        let stand = stand::desk("x");
        assert!(wall(&stand.desk.session, &stand.app(), 0).is_err());
    }

    /// What a check left running is ended with it.
    #[test]
    fn a_check_leaves_no_process_behind() {
        let stand = stand::desk("x");
        let command = "sleep 600 >/dev/null 2>&1 & echo $! > pid";
        let packet = stand.packet("p", Role::Engineer, &[], command);
        check(&stand.desk, &packet).unwrap();
        let folder = format!("{}{}", packet.root, stand.desk.task.workdir);
        let pid = std::fs::read_to_string(format!("{folder}/pid")).unwrap();
        let stat = format!("/proc/{}/stat", pid.trim());
        // A process that was killed is gone, or waits for its parent as `Z`.
        let ended = || std::fs::read_to_string(&stat).map_or(true, |s| s.contains(") Z "));
        let until = Instant::now() + Duration::from_secs(30);
        while !ended() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(ended(), "{stat}");
    }
}
