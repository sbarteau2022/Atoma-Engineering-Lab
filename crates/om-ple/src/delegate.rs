//! The brigade: the lead of a task hands scoped packages to engineers, those
//! named for a package sign it before the lead gets it, and the auditor and QA
//! sign the whole.
//!
//! Provenance: written in this repository (packets PLE-2, 2026-12-22, and
//! BRIGADE-PLE, 2026-12-27). No source file is carried. The rules are the
//! owner's of 2026-12-25 (ONE_MIND.md section 8.4.71) and 2026-12-27 (section
//! 8.4.78).
//!
//! - Every agent is another run of the same loop, in a workspace of its own
//!   ([`crate::workspace`]), and none but the lead has a shell. It is sent out
//!   with a scoped report ([`crate::context::scoped`]), which also stands at
//!   `/SITREP.md` in its workspace.
//! - The lead sets each package's check when it gives the package out. The
//!   harness runs it when the engineer hands in, and a package that fails is
//!   not handed in. The harness then takes the digests of its files.
//! - Those the package names, and by default the adversarial auditor and QA,
//!   each read those files in a fresh workspace, at the same time, and sign the
//!   digests or file faults. None of them sees the engineer's words, scratch
//!   folder or the other's work. A fault sends the package back to its
//!   engineer for another round; only a package all of them signed is
//!   certified ([`work`]).
//! - Only the lead puts a package in the real folder, one at a time
//!   ([`crate::workspace::integrate`]). When the last is in, the auditor and QA
//!   read the whole and sign it ([`sign_off`]).
//! - Before any agent starts, its workspace, its record and its end of the
//!   coordinator's bus are shown to work; if one does not, none starts.
//! - A subagent is told how long it has, and nothing of tokens or cost. One
//!   that was stopped before it finished has nothing certified.

use crate::board::{Finding, Package, Seat, State, Unsigned, LEAD, RESULT};
use crate::code;
use crate::context::{scoped, Graph};
use crate::coordinate::watched;
use crate::meter::Allocation;
use crate::packet::{clip, within, Packet, Role, BLOCKED};
use crate::plan::{run_agent, Desk, Ended};
use crate::team::{self, Ending, Order, Post, MAX_RESTARTS, ORDERED};
use crate::workspace::{self, Base};
use om_coord::SpoolEndpoint;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The most packets of one call, whatever the settings say. The evaluator
/// serves eight requests at once.
pub const MAX_PACKETS: u32 = 4;
/// The most rounds of one package in one call.
const MAX_ROUNDS: u32 = 3;
/// Under this no packet is given out: a child would only spend the time.
pub const LEAST_LEFT: Duration = Duration::from_secs(300);
/// Under this a package does not go back to its engineer for another round.
const LEAST_ROUND: Duration = Duration::from_secs(240);
/// Under this nobody is asked to sign, and the lead's finish does not wait
/// for it.
pub const LEAST_TO_SIGN: Duration = Duration::from_secs(150);
/// Who signs the whole result, always.
pub const WHOLE: [Seat; 2] = [Seat::Auditor, Seat::Qa];
/// The ends of the coordinator's bus, by the name of their agent.
type Ends = HashMap<String, SpoolEndpoint>;
/// The most of one child's report the lead is given.
const REPORT_BYTES: usize = 6_000;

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

pub(crate) fn list(title: &str, lines: &[String]) -> String {
    if lines.is_empty() {
        String::new()
    } else {
        format!("\n## {title}\n- {}\n", lines.join("\n- "))
    }
}

/// Leaves the agent's report in its workspace too, and says it is green.
pub(crate) fn green(desk: &Desk, packet: &Packet) -> Result<(), String> {
    desk.session
        .write_file(&packet.place("/SITREP.md"), packet.brief.as_bytes())
        .map_err(|e| e.to_string())?;
    desk.board.note(
        "green",
        &[
            ("agent", &packet.name()),
            ("root", &packet.root),
            (
                "user",
                &packet.uid.map_or("shared".to_string(), |u| u.to_string()),
            ),
        ],
    )
}

/// Makes the engineer of one round of a package ready to start.
fn engineer(
    desk: &Desk,
    name: &str,
    package: &Package,
    base: Base,
    faults: &[String],
) -> Result<Packet, String> {
    let mut packet = Packet {
        scope: name.to_string(),
        role: Role::Engineer,
        round: package.round,
        brief: String::new(),
        owns: package.owns.clone(),
        check: package.check.clone(),
        root: Packet::root_of(name),
        apps: package.apps,
        uid: desk.uid(),
        sums: String::new(),
        allocation: package.allocation,
    };
    let left_out = workspace::prepare(desk, &packet, &package.reads, base)?;
    let touched = [package.reads.clone(), package.owns.clone()].concat();
    let code = code::graph(&desk.session, &packet.root, "", &touched);
    packet.brief = scoped(&desk.board, name, package, packet.role, faults, &code)?;
    let left_out: Vec<String> = left_out.lines().map(str::to_string).collect();
    packet.brief.push_str(&list(
        "In the real folder and not in your workspace",
        &left_out,
    ));
    packet.brief.push_str(&readable(desk, &packet, &touched)?);
    packet.brief.push_str("\n## Handing in\nA program you write must name files relative to the working directory. The package goes first to those who sign it, and to the principal engineer only when all of them have. If a given is not certified, or does not come out when you work it again from its source, do not build on it: hand the package back as BLOCKED and say which.\n");
    Ok(packet)
}

/// The list of every file the agent of `packet` can read: it has no search.
pub(crate) fn readable(desk: &Desk, packet: &Packet, first: &[String]) -> Result<String, String> {
    let files = workspace::files(&desk.session, &packet.root, first)?;
    Ok(list("Every file you may read", &files))
}

/// The workbooks a signer reads, by the path each has in its workspace, and
/// what in them may not be relied on yet.
fn workbooks(desk: &Desk, of: impl Fn(&str) -> bool) -> (Vec<(String, String)>, Vec<String>) {
    let (mut files, mut open) = (Vec::new(), Vec::new());
    for ((agent, path), text) in desk.board.books() {
        if !of(&agent) {
            continue;
        }
        let name = path.trim_start_matches('/').replace('/', "-");
        let at = format!("/workbook/{agent}-{name}");
        match om_calc::Book::read(&text) {
            Ok(book) => open.extend(
                book.open()
                    .into_iter()
                    .map(|(line, why)| format!("{at}, {line}: {why}")),
            ),
            Err(e) => open.push(format!("{at} does not read: {e}")),
        }
        files.push((at, text));
    }
    (files, open)
}

/// The calculator's books behind the work of `agent`, each with a name for its
/// sheet: an engineer's own, or for the lead its own and every engineer's. No
/// signer's reckoning is among them.
pub fn books_of(desk: &Desk, agent: &str) -> Result<Vec<(String, om_calc::Book)>, String> {
    let packages = desk.board.packages();
    let mut out = Vec::new();
    for ((of, path), text) in desk.board.books() {
        if of == agent || (agent == LEAD && packages.contains_key(&of)) {
            let book = om_calc::Book::read(&text).map_err(|e| format!("{of}, {path}: {e}"))?;
            out.push((sheet_name(&of, &path), book));
        }
    }
    Ok(out)
}

/// The name of the sheet of the book `agent` keeps at `path`.
pub fn sheet_name(agent: &str, path: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    let stem = file.strip_suffix(".jsonl").unwrap_or(file);
    format!("{agent} {stem}")
}

/// The books of `agent` as one spreadsheet, and its digest.
pub fn spreadsheet(desk: &Desk, agent: &str) -> Result<(Vec<u8>, String), String> {
    let books = books_of(desk, agent)?;
    if books.is_empty() {
        return Err("nothing was worked in the calculator yet".to_string());
    }
    let bytes = om_calc::xlsx(&books).map_err(|e| e.to_string())?;
    let sum = om_harness::sha256(&bytes).to_string();
    Ok((bytes, sum))
}

/// Whether a spreadsheet among `sums` is still what the calculator would
/// write: one line for each, and the paths of those that are not.
pub fn spreadsheets(desk: &Desk, sums: &str) -> Result<(Vec<String>, Vec<String>), String> {
    let exports = desk.board.exports();
    let (mut said, mut stale) = (Vec::new(), Vec::new());
    for (sum, path) in sums.lines().filter_map(|l| l.split_once("  ")) {
        match exports.get(path) {
            Some((agent, _)) if spreadsheet(desk, agent)?.1 == sum => said.push(format!(
                "{path} is what the calculator writes from the workbooks: its formulas and values are theirs"
            )),
            Some(_) => {
                said.push(format!(
                    "{path} was written by the calculator and is no longer what it writes: the file was changed, or the workbooks have more lines now"
                ));
                stale.push(path.to_string());
            }
            None if path.ends_with(".xlsx") || path.ends_with(".xlsm") || path.ends_with(".ods") => {
                said.push(format!(
                    "{path} is a spreadsheet the calculator did not write: hold each number in it against the workbooks"
                ));
            }
            None => {}
        }
    }
    Ok((said, stale))
}

/// What one group of signers reads.
struct Signing<'a> {
    scope: &'a str,
    round: u32,
    files: &'a [String],
    sums: &'a str,
    check: &'a str,
    reads: &'a [String],
    base: Base<'a>,
    seats: &'a [Seat],
    allocation: Allocation,
}

/// What a group of signers runs with.
struct Theirs<'a> {
    limit: Duration,
    ends: &'a mut Ends,
    /// Where the lead's orders for their package come in.
    post: Option<&'a Post>,
}

/// Has each seat read the same files in a fresh workspace of its own, all at
/// the same time, and gives what keeps them from being signed. `brief` makes
/// a seat's report from its earlier findings and its workspace.
fn sign(
    desk: &Arc<Desk>,
    signing: &Signing,
    theirs: Theirs,
    brief: impl Fn(Seat, &[String], &str) -> Result<String, String>,
) -> Result<Unsigned, String> {
    let of = |agent: &str| match signing.scope {
        RESULT => agent == LEAD || desk.board.package(agent).is_some(),
        scope => agent == scope,
    };
    let (books, open) = workbooks(desk, of);
    let (sheets, _) = spreadsheets(desk, signing.sums)?;
    let mut packets = Vec::new();
    for seat in signing.seats {
        let role = Role::Signer(*seat);
        let mut packet = Packet {
            scope: signing.scope.to_string(),
            role,
            round: signing.round,
            brief: String::new(),
            owns: signing.files.to_vec(),
            check: signing.check.to_string(),
            root: Packet::root_of(&Packet::agent_of(signing.scope, role)),
            apps: false,
            uid: desk.uid(),
            sums: signing.sums.to_string(),
            allocation: signing.allocation,
        };
        workspace::prepare(desk, &packet, signing.reads, signing.base)?;
        if workspace::sums(&desk.session, &packet.root, signing.files)? != signing.sums {
            return Err(
                "the files changed while they were being given to their signers".to_string(),
            );
        }
        for (at, text) in &books {
            desk.session
                .write_file(&packet.place(at), text.as_bytes())
                .map_err(|e| e.to_string())?;
        }
        let earlier: Vec<String> = desk
            .board
            .filed(signing.scope, *seat)
            .iter()
            .flat_map(|f| f.findings.iter().map(Finding::render))
            .collect();
        packet.brief = brief(*seat, &earlier, &packet.root)?;
        let files: Vec<String> = signing.sums.lines().map(str::to_string).collect();
        packet
            .brief
            .push_str(&list("The files you sign, by their digest", &files));
        let named: Vec<String> = books.iter().map(|(at, _)| at.clone()).collect();
        packet
            .brief
            .push_str(&list("The workbooks behind them, which calc shows", &named));
        packet
            .brief
            .push_str(&list("The spreadsheets among them", &sheets));
        packet.brief.push_str(&list(
            "Lines of the workbooks that no second route has reached: what rests on one is a fault",
            &open,
        ));
        if books.is_empty() {
            packet.brief.push_str(&list("A quality gate that is not met", &["No line of the calculator is behind these files. If they hold a quantity, that is a major fault to file, however right the number looks; if they hold none, it is not.".to_string()]));
        }
        let first = [signing.files, signing.reads].concat();
        packet.brief.push_str(&readable(desk, &packet, &first)?);
        green(desk, &packet)?;
        packets.push(packet);
    }
    let limit = theirs.limit;
    for packet in &packets {
        desk.meters.open(packet, Instant::now() + limit);
    }
    if theirs.post.is_some_and(Post::waiting) {
        desk.meters.halt(signing.scope, ORDERED);
    }
    let reports = std::thread::scope(|scope| {
        let runs: Vec<_> = packets
            .iter()
            .map(|p| {
                let end = theirs.ends.remove(&p.name());
                scope.spawn(move || run(desk, p, limit, end))
            })
            .collect();
        runs.into_iter()
            .map(|run| {
                run.join().unwrap_or_else(|_| {
                    Err("the run broke off (a defect in the harness)".to_string())
                })
            })
            .collect::<Vec<_>>()
    });
    // They sign through their tools; what they say decides nothing.
    let left = desk
        .board
        .unsigned(signing.scope, signing.seats, signing.sums);
    for (packet, said) in packets.iter().zip(reports) {
        if let Err(why) = said {
            let (name, why) = (packet.name(), clip(&why, 1_000));
            desk.board
                .note("unsigned", &[("agent", &name), ("why", &why)])?;
        }
    }
    Ok(left)
}

/// The findings filed on `scope` that do not stop it.
fn minor(desk: &Desk, scope: &str, seats: &[Seat]) -> Vec<String> {
    seats
        .iter()
        .filter_map(|s| Some((s, desk.board.filed(scope, *s)?)))
        .flat_map(|(s, filed)| {
            let open = filed.findings.into_iter().filter(|f| f.open && !f.blocks());
            open.map(|f| format!("{}: {}", s.word(), f.render()))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Runs an agent whose meter is open, closes the meter and says what it used.
pub(crate) fn run(
    desk: &Arc<Desk>,
    packet: &Packet,
    limit: Duration,
    end: Option<SpoolEndpoint>,
) -> Result<String, String> {
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_agent(desk, Some(packet), limit, end)
    }))
    .unwrap_or_else(|_| Err("the run broke off (a defect in the harness)".to_string()));
    let ran = report(ran);
    let Some(meter) = desk.meters.of(packet) else {
        return ran;
    };
    let used = meter.close();
    let used: Vec<(&str, &str)> = used.iter().map(|(k, v)| (*k, v.as_str())).collect();
    desk.board.note("meter", &used)?;
    match (ran, meter.why()) {
        (Err(_), Some(why)) => Err(format!("it {why}")),
        (ran, _) => ran,
    }
}

/// What a package is marked with when its agent was stopped: its next
/// engineer reads it, who is told nothing of what may be used.
const STOPPED: &str = "the last engineer was stopped before it finished; look at what it left in the workspace and choose another way where that one did not work";

/// One package through its rounds, with the orders the lead gives at `post`
/// while it runs. Gives what the lead is told; the board holds where the
/// package stands.
fn work(
    desk: &Arc<Desk>,
    first: &Packet,
    limit: Duration,
    mut ends: Ends,
    post: &Post,
) -> Result<String, String> {
    let (board, name) = (&desk.board, first.scope.as_str());
    let until = Instant::now() + limit;
    let left = || until.saturating_duration_since(Instant::now());
    let mut packet = first.clone();
    let mut returned = 0;
    // The next round, of the engineer who is told `faults`.
    let next = |package: Package, allocation, faults: &[String]| -> Result<Packet, String> {
        let next = Package {
            round: package.round + 1,
            state: State::Working,
            allocation,
            ..package
        };
        board.put(name, next.clone())?;
        let packet = engineer(desk, name, &next, Base::Kept, faults)?;
        green(desk, &packet)?;
        Ok(packet)
    };
    loop {
        let package = board
            .package(name)
            .ok_or_else(|| format!("there is no package {name:?}"))?;
        let seats = package.seats.clone();
        let time = if seats.is_empty() {
            left()
        } else {
            left() * 3 / 5
        };
        let meter = desk.meters.open(&packet, Instant::now() + time);
        if post.waiting() {
            meter.halt(ORDERED, true);
        }
        let ran = run(desk, &packet, time, ends.remove(&packet.name()));
        // An order comes before whatever the agent came to.
        let order = match post.take() {
            None if ran.is_err() && meter.stopped() => Some(post.hold(until)),
            order => order,
        };
        match order {
            Some(Order::Restart {
                instruction,
                allocation,
            }) if left() >= LEAST_ROUND => {
                packet = next(package, allocation, &[instruction])?;
                continue;
            }
            Some(_) => {
                board.move_to(name, State::Unfinished(STOPPED.to_string()))?;
                let why = ran.err().unwrap_or_else(|| ORDERED.to_string());
                return Ok(format!("UNFINISHED: {why}"));
            }
            None => {}
        }
        let said = match ran {
            Ok(said) => said,
            Err(why) => {
                board.move_to(name, State::Unfinished(clip(&why, 1_000)))?;
                return Ok(format!("UNFINISHED: {why}"));
            }
        };
        let sums = workspace::sums(&desk.session, &packet.root, &package.owns)?;
        board.move_to(name, State::Submitted(sums.clone()))?;
        if seats.is_empty() {
            return Ok(if package.owns.is_empty() {
                format!("reported:\n{said}")
            } else {
                "handed in with nobody to sign it".to_string()
            });
        }
        let rest = left();
        let time = if rest > LEAST_ROUND * 2 {
            rest * 2 / 3
        } else {
            rest
        };
        let signing = Signing {
            scope: name,
            round: package.round,
            files: &package.owns,
            sums: &sums,
            check: &package.check,
            reads: &package.reads,
            base: Base::Workspace(&packet.root),
            seats: &seats,
            allocation: package.allocation,
        };
        let theirs = Theirs {
            limit: time,
            ends: &mut ends,
            post: Some(post),
        };
        let unsigned = sign(desk, &signing, theirs, |seat, earlier, root| {
            let touched = [package.reads.clone(), package.owns.clone()].concat();
            let code = code::graph(&desk.session, root, "", &touched);
            let package = board.package(name).ok_or("the package is gone")?;
            scoped(board, name, &package, Role::Signer(seat), earlier, &code)
        })?;
        let stopped = desk.meters.stopped(name, package.round);
        let order = match post.take() {
            None if !unsigned.none() && !stopped.is_empty() => Some(post.hold(until)),
            order => order,
        };
        let stop = match order {
            Some(Order::Restart {
                instruction,
                allocation,
            }) if left() >= LEAST_ROUND => {
                board.move_to(name, State::Returned(unsigned.words()))?;
                let faults = [vec![instruction], unsigned.faults].concat();
                packet = next(package, allocation, &faults)?;
                continue;
            }
            order => order.is_some(),
        };
        if unsigned.none() {
            board.move_to(name, State::Certified(sums))?;
            let signed: Vec<&str> = seats.iter().map(|s| s.word()).collect();
            return Ok(format!(
                "CERTIFIED in round {}, signed by {}; put it in the real folder with integrate.\n{}Its engineer's report:\n{said}",
                package.round,
                signed.join(" and "),
                list("Minor findings left", &minor(desk, name, &seats))
            ));
        }
        board.move_to(name, State::Returned(unsigned.words()))?;
        returned += 1;
        // One who filed nothing is not the engineer's to put right.
        let done = returned >= MAX_ROUNDS;
        if done || stop || !unsigned.silent.is_empty() || left() < LEAST_ROUND {
            return Ok(format!(
                "RETURNED in round {}, not certified:\n- {}\nIts engineer's report:\n{said}",
                package.round,
                unsigned.words().join("\n- ")
            ));
        }
        let allocation = package.allocation;
        packet = next(package, allocation, &unsigned.faults)?;
    }
}

/// How long the agents of a call get: what the lead asked for, but the lead
/// keeps a third of the time to put the pieces together.
pub(crate) fn time(minutes: u64, left: Duration) -> Duration {
    Duration::from_secs(minutes.saturating_mul(60)).min(left * 2 / 3)
}

/// Gives out the checked packages and waits for their agents, or until one of
/// them needs the lead ([`crate::team`]).
pub fn delegate(
    desk: &Arc<Desk>,
    packages: Vec<(String, Package)>,
    minutes: u64,
    ends: Instant,
) -> Result<String, String> {
    let workdir = &desk.task.workdir;
    let left = ends.saturating_duration_since(Instant::now());
    if left < LEAST_LEFT {
        return Err("too little time is left to give work out; do it yourself".to_string());
    }
    let limit = time(minutes, left);
    for (name, package) in packages.iter().filter(|(_, p)| !p.check.is_empty()) {
        workspace::readable(&desk.session, &package.check)
            .map_err(|why| format!("the check of {name:?}: {why}"))?;
    }

    // The green check, before any agent starts. The whole group is on the
    // board first, for each to be shown how it hangs together.
    let before: Vec<Option<State>> = packages
        .iter()
        .map(|(name, _)| desk.board.package(name).map(|p| p.state))
        .collect();
    for (name, package) in &packages {
        desk.board.put(name, package.clone())?;
    }
    let ready = || -> Result<Vec<Packet>, String> {
        let mut out = Vec::new();
        for ((name, package), state) in packages.iter().zip(&before) {
            let (base, faults) = match state {
                Some(State::Returned(faults)) => (Base::Kept, faults.clone()),
                Some(State::Unfinished(why)) => (Base::Kept, vec![why.clone()]),
                _ => (Base::Real, Vec::new()),
            };
            let packet = engineer(desk, name, package, base, &faults)
                .and_then(|p| green(desk, &p).map(|()| p))
                .map_err(|e| format!("the workspace of {name:?} is not ready: {e}"))?;
            out.push(packet);
        }
        Ok(out)
    };
    let none = |why: String| -> Result<String, String> {
        for (name, _) in &packages {
            desk.board.move_to(name, State::Unfinished(why.clone()))?;
        }
        Err(format!("no agent was started: {why}"))
    };
    let packets = match ready() {
        Ok(packets) => packets,
        Err(why) => return none(why),
    };
    let real = workspace::state(&desk.session, workdir)?;
    // Every agent that may be needed, round by round.
    let names = |name: &str, p: &Package| -> Vec<String> {
        let rounds = if p.seats.is_empty() { 1 } else { MAX_ROUNDS };
        (p.round..p.round + rounds + MAX_RESTARTS)
            .flat_map(|round| {
                let signers = p.seats.iter().map(|s| Role::Signer(*s));
                [Role::Engineer]
                    .into_iter()
                    .chain(signers)
                    .map(move |role| Packet::name_of(name, role, round))
            })
            .collect()
    };
    let all: Vec<String> = packages.iter().flat_map(|(n, p)| names(n, p)).collect();
    let given: Vec<String> = packages.iter().map(|(n, _)| n.clone()).collect();
    team::start(desk, RESULT, &given, move |desk, posts| {
        together(desk, &packets, &all, limit, posts, &real)
    })
}

/// Works the packages at the same time to their ends, and gives what the lead
/// is told of them.
fn together(
    desk: &Arc<Desk>,
    packets: &[Packet],
    all: &[String],
    limit: Duration,
    posts: Vec<(Post, Ending)>,
    real: &[String],
) -> Result<String, String> {
    let ran = watched(desk, all, |ends| {
        let mut ends: Ends = all.iter().cloned().zip(ends).collect();
        std::thread::scope(|scope| {
            let children: Vec<_> = packets
                .iter()
                .zip(posts)
                .map(|(p, (post, ending))| {
                    let of = |agent: &String| {
                        let agent = agent.rsplit_once("-r").map_or(agent.as_str(), |(a, _)| a);
                        let seats = Seat::ALL.map(Role::Signer);
                        [Role::Engineer]
                            .into_iter()
                            .chain(seats)
                            .any(|role| Packet::agent_of(&p.scope, role) == agent)
                    };
                    let mine: Vec<String> = ends.keys().filter(|a| of(a)).cloned().collect();
                    let mine: Ends = mine.iter().filter_map(|a| ends.remove_entry(a)).collect();
                    let child = scope.spawn(move || {
                        // Said when the worker ends, however it does.
                        let _ending = ending;
                        work(desk, p, limit, mine, &post)
                    });
                    (p, child)
                })
                .collect();
            children
                .into_iter()
                .map(|(p, child)| {
                    let ended = child.join().unwrap_or_else(|_| {
                        Err("the run broke off (a defect in the harness)".to_string())
                    });
                    (p.scope.as_str(), ended)
                })
                .collect::<Vec<_>>()
        })
    });
    let ran = match ran {
        Ok(ran) => ran,
        Err(why) => {
            for packet in packets {
                desk.board
                    .move_to(&packet.scope, State::Unfinished(why.clone()))?;
            }
            return Err(format!("no agent was started: {why}"));
        }
    };
    let mut out = String::from(
        "Before the start every workspace, record and bus end was checked: green.\n\n",
    );
    let mut good = false;
    for (name, ended) in ran {
        let said = match ended {
            Ok(said) => said,
            Err(why) => {
                desk.board.move_to(name, State::Unfinished(why.clone()))?;
                format!("UNFINISHED: {why}")
            }
        };
        good |= !said.starts_with("UNFINISHED");
        let _ = writeln!(out, "== {name} ==\n{}\n", clip(&said, REPORT_BYTES));
    }
    // Said, not judged: a program the lead left running may be the one.
    let strays = match workspace::state(&desk.session, &desk.task.workdir) {
        Ok(after) => workspace::changed(real, &after).join("\n- "),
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

/// The files the whole is judged by: those the task asks for and those that
/// came from packages.
pub fn result_files(desk: &Desk) -> Vec<String> {
    let mut files = desk.deliverables.clone();
    files.extend(desk.board.integrated());
    files.sort();
    files.dedup();
    files
}

/// The files the task asks for that no package in the real folder made. A
/// spreadsheet the calculator wrote is nobody's own work and is not one.
pub fn unpackaged(desk: &Desk) -> Vec<String> {
    let mut made = desk.board.integrated();
    made.extend(desk.board.exports().into_keys());
    let of = |file: &&String| {
        !made
            .iter()
            .any(|own| within(file, own) || within(own, file))
    };
    desk.deliverables.iter().filter(of).cloned().collect()
}

/// Has the auditor and QA, and whom the lead adds, read the whole result
/// against the task and sign it.
pub fn sign_off(
    desk: &Arc<Desk>,
    also: Vec<Seat>,
    minutes: u64,
    ends: Instant,
) -> Result<String, String> {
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
    if let Some(why) = crate::certify::unsettled(desk) {
        return Err(why);
    }
    let left = ends.saturating_duration_since(Instant::now());
    if left < LEAST_TO_SIGN {
        return Err("too little time is left to have it signed; check it yourself".to_string());
    }
    let limit = time(minutes, left);
    let mut seats = WHOLE.to_vec();
    for seat in also {
        if !seats.contains(&seat) {
            seats.push(seat);
        }
    }
    let files = result_files(desk);
    let sums = workspace::sums(&desk.session, "", &files)?;
    if sums.is_empty() {
        return Err("none of the files the task asks for exists yet".to_string());
    }
    let missing = crate::deliverables::missing(&desk.session, &files)?;
    let round = desk.board.next_whole();
    team::start(desk, RESULT, &[], move |desk, _| {
        whole(desk, round, &seats, &files, &sums, &missing, limit)
    })
}

/// Has `seats` read the whole result, and gives what the lead is told.
fn whole(
    desk: &Arc<Desk>,
    round: u32,
    seats: &[Seat],
    files: &[String],
    sums: &str,
    missing: &[String],
    limit: Duration,
) -> Result<String, String> {
    let there: Vec<String> = files
        .iter()
        .filter(|f| !missing.contains(f))
        .cloned()
        .collect();
    let mut packages = desk.board.packages();
    packages.retain(|_, p| matches!(p.state, State::Integrated(_)) && !p.check.is_empty());
    let checks: Vec<String> = packages
        .values()
        .map(|p| format!("( {} )", p.check))
        .collect();
    // All the packages' checks run as one, so it gets the time of all.
    let seconds = packages.values().map(|p| p.allocation.program_seconds);
    let mut allocation = Allocation::default();
    allocation.program_seconds = seconds.sum::<u64>().clamp(allocation.program_seconds, 600);
    let signing = Signing {
        scope: RESULT,
        round,
        files,
        sums,
        check: &checks.join(" && "),
        reads: &there,
        base: Base::Real,
        seats,
        allocation,
    };
    let names: Vec<String> = seats
        .iter()
        .map(|s| Packet::name_of(RESULT, Role::Signer(*s), round))
        .collect();
    let brief = |_: Seat, earlier: &[String], root: &str| -> Result<String, String> {
        let graph = Graph::of(&desk.board);
        Ok(format!(
            "# Situation report: the whole result, reading {round}\n\nEvery package is integrated and wired together by the principal engineer. What you sign is what is handed in.\n\n## The master report\n{}{}{}\n## How it hangs together\nOne thing a line, with what it rests on; the graph tool shows any of them in full.\n{}\n## Code of the result\n{}\n\n## The task, as it was given\n{}\n",
            desk.board.render(),
            list("Asked for and missing or empty", missing),
            list("What you found before; file each again with its status now", earlier),
            graph.render(&graph.slice(RESULT), false),
            code::graph(&desk.session, root, "", &there),
            desk.task.instruction
        ))
    };
    let unsigned = watched(desk, &names, |ends| {
        let mut ends: Ends = names.iter().cloned().zip(ends).collect();
        let theirs = Theirs {
            limit,
            ends: &mut ends,
            post: None,
        };
        sign(desk, &signing, theirs, brief)
    })??;
    let small = list("Minor findings left", &minor(desk, RESULT, seats));
    if unsigned.none() {
        let signed: Vec<&str> = seats.iter().map(|s| s.word()).collect();
        return Ok(format!(
            "SIGNED by {}. Any change to these files voids it.\n{small}",
            signed.join(" and ")
        ));
    }
    Err(format!(
        "NOT SIGNED:\n- {}\n{small}Check each finding against the sources. Have what is right put right, by its package's engineer where it is more than a line, then call sign_off again: the same seats read it again and close or keep what they found.",
        unsigned.words().join("\n- ")
    ))
}
