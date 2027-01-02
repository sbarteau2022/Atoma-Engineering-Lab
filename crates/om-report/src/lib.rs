//! The report of a finished task (packet REPORT, ONE_MIND.md §8.4.65).
//!
//! A run leaves chained logs: what each agent's loop decided, what the
//! coordinator saw, and beside them when each thing happened. This crate
//! turns them into what a person reads afterwards, and nothing else:
//!
//! ```text
//! OUT/agents/NAME.json   one log for each agent: the fields of packet TEL-1
//! OUT/task.json          the whole task: its agents, what became of it, and
//!                        every entry of every chain in one order
//! OUT/index.html         the same as pictures and tables, in one file
//! OUT/board.html         the same as a board that replays the record
//! OUT/SHA256SUMS         the digest of each file above
//! ```
//!
//! - **It reads closed records only.** Each chain is verified from its first
//!   entry to its head, a dispatch by `om-loop dispatch verify`'s own code
//!   (which replays every slice, the coordinator and the merge), a times log
//!   against the plan and the requests it stands beside. What does not hold
//!   is refused by name; nothing is left out in silence. A run that is still
//!   going has no head and is refused. One that ended in an error is reported
//!   and marked unfinished.
//! - **It is a function of the record.** No clock, no path, no machine and no
//!   option that changes what is said: the same folders give the same bytes
//!   anywhere, and [`check`] proves it for a report that is there.
//! - **What was not measured is absent, with the reason.** Never a zero and
//!   never an estimate.
//! - **No text of the run goes in.** A tool is named by the plan's own name; a
//!   name the plan does not offer is the model's text and stands as a digest.
//!   Prompts, replies, arguments, outputs and a failed slice's words stay in
//!   the record; the receipts here lead to them.
//!
//! It writes nothing into a run's folder and refuses to put a report inside
//! one. No agent is told of it, and nothing starts it during a run. Once a
//! run or a dispatch has closed, `om-loop` starts the `om-report` program
//! beside it, which compiles into the sibling `RUN.report` (packet AGG-1,
//! [`om_harness_model::aggregate`]). [`index`] lists the reports of one
//! folder, each held to its record (packet AGG-2).
//!
//! What it does not show. A record rewritten whole, by someone who may write
//! it, reads as another whole record; only a seal signed outside the folder
//! shows that. With `--record` the digest of the seal's body stands in the
//! agent's log, to be held against the signed one.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25). No
//! source file is carried.

mod board;
pub mod index;
pub mod ledger;
mod served;

pub use board::FILE_BOARD;
pub use om_task::prices::{Prices, FILE_PRICES};

const SUMS: &str = "SHA256SUMS";

/// Reads and parses a price list (packet ENERGY-1).
pub fn read_prices(path: &Path) -> Result<Prices, String> {
    // A link the user names is followed; what it leads to is read as any file.
    let found = path.canonicalize().and_then(|p| bytes(&p));
    let bytes = found.map_err(|e| {
        fault(
            "the price list cannot be read",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    Prices::parse(&bytes)
}

/// The bytes of the regular file at `path`, at most 4 GiB of them. A link is
/// refused, and a pipe is not waited on.
fn bytes(path: &Path) -> std::io::Result<Vec<u8>> {
    om_private::read_regular(path, 1 << 32)
}

use om_ares::view::{EventBody, EventSource};
use om_coord::CoordLog;
use om_harness::ir::harness_loop::bus::CoordKind;
use om_ir::digest::Digest32;
use om_seal::ServerRun;
use om_task::agent::{fault, Agent, Recorded};
use om_task::{order_of, By, Entry, Task, ALONE, UNGOVERNED};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

fn about(kind: &CoordKind) -> Option<String> {
    let name = |a: &[u8]| Some(String::from_utf8_lossy(a).into_owned());
    match kind {
        CoordKind::Read { agent, .. }
        | CoordKind::Sent { agent, .. }
        | CoordKind::Took { agent, .. }
        | CoordKind::Asked { agent, .. }
        | CoordKind::Governed { agent, .. }
        | CoordKind::Seat { agent, .. }
        | CoordKind::SeatRefused { agent, .. }
        | CoordKind::Lost { agent, .. } => name(agent),
        CoordKind::Open { .. } | CoordKind::Accept { .. } | CoordKind::Close { .. } => None,
    }
}

/// The coordinator's entry in words: which message it sent or took.
fn word(kind: &CoordKind) -> String {
    let base = om_coord::coord_word(kind);
    let message = |body: u8| match body {
        0x01 => "proposal",
        0x02 => "done",
        0x11 => "nudge",
        0x12 => "order",
        0x13 => "answer",
        0x14 => "cancel",
        _ => "message",
    };
    match kind {
        CoordKind::Sent { body, .. } | CoordKind::Took { body, .. } => {
            format!("{base}_{}", message(*body))
        }
        _ => base.to_string(),
    }
}

/// Reads the finished task in `dir`, with the server records that served
/// it when they are given. Reads only.
pub fn read(dir: &Path, records: &[PathBuf]) -> Result<Task, String> {
    task_of(dir, &opened(records)?)
}

fn opened(records: &[PathBuf]) -> Result<Vec<ServerRun>, String> {
    let open = |d: &PathBuf| ServerRun::open(d).map_err(|e| e.to_string());
    records.iter().map(open).collect()
}

/// The report's files: what the task says of itself and the board over it.
fn files(
    dir: &Path,
    records: &[PathBuf],
    prices: Option<&Prices>,
) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let servers = opened(records)?;
    let task = task_of(dir, &servers)?;
    let mut files = task.files_priced(prices)?;
    let times = servers.iter().map(|s| s.times.as_ref());
    let board = board::board(&task, &files, times, None)?;
    files.insert(FILE_BOARD.into(), board);
    summed(&mut files);
    Ok(files)
}

/// Writes the listing again over the files that are there now.
fn summed(files: &mut BTreeMap<String, Vec<u8>>) {
    files.remove(SUMS);
    let sums = om_task::sums(files);
    files.insert(SUMS.into(), sums);
}

/// The board alone, as one new file `out`: of the run or dispatch in `dir`,
/// with the words of it when `text`, or of a server's record or benchmark
/// that holds a `times.log` and no run.
pub fn board_alone(
    dir: &Path,
    records: &[PathBuf],
    text: bool,
    out: &Path,
) -> Result<Digest32, String> {
    outside(dir, records, out)?;
    let there = |f: &str| std::fs::symlink_metadata(dir.join(f)).is_ok();
    let run = ["loop.head", "loop.partial.head", "dispatch.record"];
    let page = if !run.iter().any(|f| there(f)) && there("times.log") {
        if text || !records.is_empty() {
            return Err(fault(
                "a server's times log holds no text and takes no --record",
                dir.display(),
            ));
        }
        let times = om_times::read(dir).map_err(|e| e.to_string())?;
        let times = times.ok_or_else(|| fault("no times log", dir.display()))?;
        board::of_server(&times)?
    } else {
        let servers = opened(records)?;
        let task = task_of(dir, &servers)?;
        let one = std::fs::symlink_metadata(dir.join("dispatch.record")).is_err();
        let of = |a: &Agent| match one {
            true => dir.to_path_buf(),
            false => dir.join("slices").join(&a.name).join("run"),
        };
        let times = servers.iter().map(|s| s.times.as_ref());
        board::board(
            &task,
            &task.files()?,
            times,
            text.then_some(&of as &dyn Fn(&Agent) -> PathBuf),
        )?
    };
    om_private::write_new_own(out, &page).map_err(|e| {
        fault(
            "cannot write the board",
            format!("file={}, error=\"{e}\"", out.display()),
        )
    })?;
    Ok(om_harness::sha256(&page))
}

fn task_of(dir: &Path, servers: &[ServerRun]) -> Result<Task, String> {
    let recorded = |at: &Path| -> Result<Recorded, String> {
        let mut r = Recorded::read(at)?;
        if !servers.is_empty() {
            served::join(&mut r, at, servers)?;
        }
        Ok(r)
    };
    let there = |f: &str| std::fs::symlink_metadata(dir.join(f)).is_ok();
    if there("dispatch.record") {
        return dispatched(dir, &recorded);
    }
    if there("coord") || there("slices") {
        return Err(fault(
            "the dispatch has not ended, or ended before it wrote its record",
            "no dispatch.record",
        ));
    }
    if !there("loop.head") && !there("loop.partial.head") {
        return Err(fault(
            "not a finished run: it has no head",
            format!("dir={}", dir.display()),
        ));
    }
    let r = recorded(dir)?;
    let head = r.run().run_id;
    let agent = Agent {
        name: "loop".into(),
        record: Ok(r),
    };
    Ok(Task {
        head,
        merge: None,
        failed_slices: None,
        coordinator: Err(ALONE.into()),
        order: order_of(std::slice::from_ref(&agent)),
        agents: vec![agent],
        governed: Err(format!("{UNGOVERNED}; one run, not a dispatch")),
    })
}

fn dispatched(
    dir: &Path,
    recorded: &dyn Fn(&Path) -> Result<Recorded, String>,
) -> Result<Task, String> {
    let proven = om_harness_model::dispatch::verify(dir)?;
    let mut agents = Vec::new();
    for (name, _) in &proven.slices {
        let run = dir.join("slices").join(name).join("run");
        let has = |f: &str| std::fs::symlink_metadata(run.join(f)).is_ok();
        let record = if has("loop.head") || has("loop.partial.head") {
            Ok(recorded(&run).map_err(|e| format!("agent {name}: {e}"))?)
        } else if std::fs::symlink_metadata(&run).is_err() {
            Err("it did not run in this attempt".to_string())
        } else {
            Err("it was stopped before it closed its record".to_string())
        };
        agents.push(Agent {
            name: name.clone(),
            record,
        });
    }
    let coordinated = std::fs::symlink_metadata(dir.join("coord/coord.log")).is_ok();
    let (coordinator, order) = if coordinated {
        let (head, order) = as_coordinated(dir)?;
        (Ok(head), order)
    } else {
        (Err(ALONE.into()), order_of(&agents))
    };
    let governed = if std::fs::symlink_metadata(
        dir.join(om_harness_model::govern::DIR)
            .join("govern.record"),
    )
    .is_ok()
    {
        Ok(om_harness_model::govern::verify_governed(dir, None)
            .map_err(|e| fault("the governed record does not hold", e))?)
    } else {
        Err(UNGOVERNED.to_string())
    };
    Ok(Task {
        head: proven.head,
        merge: Some(proven.merge),
        failed_slices: Some(
            proven
                .slices
                .iter()
                .filter(|(name, _)| !proven.trees.iter().any(|(done, ..)| done == name))
                .map(|(name, _)| name.clone())
                .collect(),
        ),
        coordinator,
        order,
        agents,
        governed,
    })
}

/// The coordinated run's entries as `om-ares` orders them, with the message
/// each of the coordinator's names.
fn as_coordinated(dir: &Path) -> Result<(Digest32, Vec<Entry>), String> {
    let record = om_ares::record::read(dir)?;
    let head = Digest32(record.head.0);
    let log =
        CoordLog::read_verified(&dir.join("coord/coord.log"), head).map_err(|e| e.to_string())?;
    let said: BTreeMap<Digest32, (String, Option<String>)> = log
        .entries()
        .iter()
        .map(|e| (e.digest(), (word(&e.body().kind), about(&e.body().kind))))
        .collect();
    let mut order = Vec::new();
    for e in record.events {
        let receipt = Digest32(e.receipt.0);
        let own = |by, word: String| Entry {
            by,
            word,
            about: None,
            receipt,
        };
        order.push(match (e.source, e.body) {
            (_, EventBody::End { .. } | EventBody::Cut { .. }) => continue,
            (EventSource::Tap { agent }, EventBody::LoopEntry { entry, .. }) => {
                own(By::Agent(agent), entry)
            }
            (EventSource::Coord, EventBody::CoordEntry { .. }) => {
                let (word, about) = said
                    .get(&receipt)
                    .cloned()
                    .ok_or_else(|| fault("an event's receipt is not in the chain", receipt))?;
                Entry {
                    by: By::Coordinator,
                    word,
                    about,
                    receipt,
                }
            }
            (EventSource::Seat, EventBody::SeatAct { act, .. }) => {
                use om_ares::view::SeatAct;
                let (word, agent) = match act {
                    SeatAct::Nudge { agent, .. } => ("nudge", agent),
                    SeatAct::Order { agent, .. } => ("order", agent),
                    SeatAct::Answer { agent, .. } => ("answer", agent),
                    SeatAct::Cancel { agent } => ("cancel", agent),
                };
                Entry {
                    by: By::Person,
                    word: word.into(),
                    about: Some(agent),
                    receipt,
                }
            }
            (source, body) => {
                return Err(fault(
                    "an event this build does not place",
                    format!("source={source:?}, body={body:?}"),
                ))
            }
        });
    }
    Ok((head, order))
}

/// Compiles the report of the task in `dir` into `out`, a new folder of this
/// account's own that is not inside the task's or a server record's.
pub fn compile(dir: &Path, records: &[PathBuf], out: &Path) -> Result<Digest32, String> {
    compile_priced(dir, records, None, out)
}

/// [`compile`], the cost taken from the price list `prices` (packet
/// ENERGY-1), which the report keeps as `prices.txt`.
pub fn compile_priced(
    dir: &Path,
    records: &[PathBuf],
    prices: Option<&Prices>,
    out: &Path,
) -> Result<Digest32, String> {
    outside(dir, records, out)?;
    let files = files(dir, records, prices)?;
    om_private::keep_empty(out).map_err(|e| match e {
        om_private::NotKept::Holds => fault("--out holds something already", out.display()),
        om_private::NotKept::Refused(why) => why,
    })?;
    om_private::keep(&out.join("agents"))?;
    write(out, &files)?;
    Ok(om_harness::sha256(&files["SHA256SUMS"]))
}

/// Writes each file whole and durably, `SHA256SUMS` last. If one cannot be
/// written, those this call made are removed, so the next compile is not
/// refused.
fn write(out: &Path, files: &BTreeMap<String, Vec<u8>>) -> Result<(), String> {
    let first = files.keys().map(String::as_str).filter(|n| *n != SUMS);
    let mut made = Vec::new();
    for name in first.chain([SUMS]) {
        let path = out.join(name);
        if let Err(e) = om_private::write_new_own(&path, &files[name]) {
            // The failed write is the error to report; what cannot be removed
            // is refused by name at the next compile.
            for path in made {
                let _ = std::fs::remove_file(path);
            }
            let _ = std::fs::remove_dir(out.join("agents"));
            return Err(fault(
                "cannot write the report",
                format!("file={name}, error=\"{e}\""),
            ));
        }
        made.push(path);
    }
    Ok(())
}

/// Compiles the report again and holds the one in `out` to it, byte for byte
/// and file for file.
/// A report compiled with a price list holds it as `prices.txt`, and is
/// checked with that list.
pub fn check(dir: &Path, records: &[PathBuf], out: &Path) -> Result<Digest32, String> {
    let kept = out.join(FILE_PRICES);
    let prices = match std::fs::symlink_metadata(&kept) {
        Err(_) => None,
        Ok(_) => Some(read_prices(&kept)?),
    };
    let mut files = files(dir, records, prices.as_ref())?;
    let found = names(out, "")?;
    // A report made before packet BOARD-1 has no board and its listing names
    // none: one whose board was taken away is told by its listing.
    if !found.iter().any(|n| n == FILE_BOARD) {
        files.remove(FILE_BOARD);
        summed(&mut files);
    }
    if let Some(extra) = found.iter().find(|n| !files.contains_key(*n)) {
        return Err(fault("the report holds a file it did not write", extra));
    }
    // Only now, with the record verified: an earlier form gives other bytes
    // without being changed, so its files are not compared.
    if bytes(&out.join("task.json")).is_ok_and(|t| om_task::earlier_form(&t)) {
        return Err(om_task::EARLIER.to_string());
    }
    for (name, want) in &files {
        let have = bytes(&out.join(name)).map_err(|e| {
            fault(
                "a file of the report cannot be read",
                format!("{name}: {e}"),
            )
        })?;
        if have != *want {
            return Err(fault(
                "a file of the report is not what the record gives",
                format!(
                    "file={name}, have={}, record={}",
                    om_harness::sha256(&have),
                    om_harness::sha256(want)
                ),
            ));
        }
    }
    Ok(om_harness::sha256(&files["SHA256SUMS"]))
}

fn names(dir: &Path, under: &str) -> Result<Vec<String>, String> {
    let bad = |e: std::io::Error| fault("the report cannot be listed", e);
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir.join(under)).map_err(bad)? {
        let e = e.map_err(bad)?;
        let name = format!("{under}{}", e.file_name().to_string_lossy());
        if name == "agents" && e.file_type().map_err(bad)?.is_dir() {
            out.extend(names(dir, "agents/")?);
        } else {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

fn outside(dir: &Path, records: &[PathBuf], out: &Path) -> Result<(), String> {
    let bad = |p: &Path, e| fault("a folder cannot be found", format!("{}: {e}", p.display()));
    if out.components().any(|c| c == Component::ParentDir) {
        return Err(fault("--out may not hold `..`", out.display()));
    }
    // The nearest folder of `out` that is there says where it will stand.
    let whole = std::path::absolute(out).map_err(|e| bad(out, e))?;
    let base = whole
        .ancestors()
        .find_map(|a| a.canonicalize().ok().map(|c| (a, c)));
    let (above, real) = base.ok_or_else(|| fault("a folder cannot be found", out.display()))?;
    let rest = whole.strip_prefix(above).unwrap_or(Path::new(""));
    let real = real.join(rest);
    for d in records.iter().map(PathBuf::as_path).chain([dir]) {
        if real.starts_with(d.canonicalize().map_err(|e| bad(d, e))?) {
            return Err(fault(
                "a report is not written into the record it is made from",
                format!("out={}, record={}", out.display(), d.display()),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{about, word};
    use om_harness::ir::harness_loop::bus::{CoordKind, SeatRefusal, Signal};
    use om_ir::digest::Digest32;

    /// Every kind of the coordinator's entry, with the word a report gives it
    /// and whether it names the agent it is about.
    #[test]
    fn every_kind_of_the_coordinators_entry_has_its_word() {
        let (agent, d) = (b"bravo".to_vec(), Digest32([1; 32]));
        let sent = |body| CoordKind::Sent {
            agent: agent.clone(),
            message: d,
            body,
            seq: 1,
        };
        let took = |body| CoordKind::Took {
            agent: agent.clone(),
            message: d,
            body,
            seq: 1,
        };
        let mut table = vec![
            (
                CoordKind::Open {
                    policy: d,
                    agents: vec![agent.clone()],
                },
                "open",
                false,
            ),
            (
                CoordKind::Read {
                    agent: agent.clone(),
                    run: d,
                    upto: 1,
                    head: d,
                },
                "read",
                true,
            ),
            (CoordKind::Close { sent: 0, took: 0 }, "close", false),
            (
                CoordKind::Asked {
                    agent: agent.clone(),
                    proposal: d,
                    request: d,
                    reply: None,
                },
                "asked",
                true,
            ),
            (
                CoordKind::Accept {
                    epoch: 1,
                    members: Vec::new(),
                },
                "accept",
                false,
            ),
            (
                CoordKind::Governed {
                    agent: agent.clone(),
                    signal: Signal::RepeatedCall,
                    nudge: true,
                    receipt: d,
                },
                "governed",
                true,
            ),
            (
                CoordKind::Seat {
                    agent: agent.clone(),
                    act: d,
                    seq: 1,
                },
                "seat",
                true,
            ),
            (
                CoordKind::SeatRefused {
                    agent: agent.clone(),
                    act: d,
                    seq: 1,
                    why: SeatRefusal::NoAgent,
                },
                "seat_refused",
                true,
            ),
            (
                CoordKind::Lost {
                    agent: agent.clone(),
                    why: Vec::new(),
                },
                "lost",
                true,
            ),
        ];
        for (body, sent_word, took_word) in [
            (0x01, "sent_proposal", "took_proposal"),
            (0x02, "sent_done", "took_done"),
            (0x11, "sent_nudge", "took_nudge"),
            (0x12, "sent_order", "took_order"),
            (0x13, "sent_answer", "took_answer"),
            (0x14, "sent_cancel", "took_cancel"),
            (0x7f, "sent_message", "took_message"),
        ] {
            table.push((sent(body), sent_word, true));
            table.push((took(body), took_word, true));
        }
        for (kind, said, named) in table {
            assert_eq!(word(&kind), said, "{kind:?}");
            assert_eq!(about(&kind), named.then(|| "bravo".into()), "{kind:?}");
        }
    }
}
