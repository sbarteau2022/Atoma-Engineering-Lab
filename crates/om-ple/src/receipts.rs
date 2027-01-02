//! The receipts of a task (packet BRIGADE-PLE, ONE_MIND §8.4.78): what each
//! agent did, who signed what, the calculator's workbook and the digests of
//! what was handed in, compiled when the work has ended and before the answer
//! goes out. No agent is told of them, starts them or can change them.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
//! No source file is carried. The page and the log of each agent are
//! `om-task`'s; the replays are `om-harness`'s and `om-coord`'s own.
//!
//! ```text
//! RECORD/N/                    one run of one agent: plan, chain, store, times
//! RECORD/coord-N/              one coordinator: policy, chain, store, messages
//! RECORD/board.jsonl           reports, packages, sign-offs, findings, in order
//! RECORD/facts.json            the answer, the digests of the files handed in,
//!                              the calculator's books, and which program ran
//! RECORD/receipts/receipt.json the whole in short
//!   report/                    index.html, and one log for each agent
//!   Adversarial_Audit_Findings.json
//!   Computation_Workbook.xlsx
//!   replay.sh, SHA256SUMS
//! ```
//!
//! - [`compile`] is a function of the record: no clock, no path and no machine
//!   goes in, so the same record gives the same bytes anywhere.
//! - [`replay`] makes every decision of every agent and coordinator again from
//!   its recorded inputs, compiles the receipts again, and compares them byte
//!   for byte. It asks no model and runs no command: it proves what happened,
//!   and not that a model would say the same again.
//! - What could not be read is said in the receipt with its reason, and a
//!   replay that meets it fails.

use crate::board::{LEAD, RESULT};
use crate::delegate::{books_of, result_files};
use crate::plan::Desk;
use crate::session::Session;
use crate::workspace;
use om_calc::Book;
use om_coord::{read_recorded_tap, replay_coordinator, CoordLog};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::bus::CoordinatorPolicy;
use om_harness::ir::harness_loop::LoopPlan;
use om_harness::{replay_loop, sha256, DirStore, LoopLog};
use om_json::Node;
use om_task::agent::{Agent, Recorded};
use om_task::json::Json;
use om_task::{order_of, Task};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::OnceLock;

/// The folder of a record the receipts are in.
pub const FOLDER: &str = "receipts";
const FACTS: &str = "facts.json";
const RECEIPT: &str = "receipt.json";
const WORKBOOK: &str = "Computation_Workbook.xlsx";
/// The most of the calculator's results the answer repeats.
const KEY_RESULTS: usize = 20;
const KEY_BYTES: usize = 2000;
/// Figures a result has in the answer; the workbook has all of them.
const FIGURES: u32 = 6;

type Fields = BTreeMap<String, String>;

/// The digest of the program that runs, taken once.
fn program() -> Result<Digest32, String> {
    static OWN: OnceLock<Result<Digest32, String>> = OnceLock::new();
    OWN.get_or_init(|| {
        let path = std::env::current_exe().map_err(|e| e.to_string())?;
        let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
        Ok(sha256(&bytes))
    })
    .clone()
}

/// The answer with what the calculator proved at its end, for a reader who
/// opens no file. A result with no second route is counted and not repeated.
pub fn with_results(answer: &str, books: &[(String, Book)]) -> String {
    let (mut lines, mut open, mut left) = (String::new(), 0, 0);
    let mut said = 0;
    for (_, book) in books {
        let waiting: Vec<String> = book.open().into_iter().map(|(name, _)| name).collect();
        for row in om_calc::xlsx::results(book) {
            let name = &row.entry.name;
            let unit = row.entry.unit.as_deref().unwrap_or("");
            let Ok(value) = book.value(name, unit) else {
                continue;
            };
            if waiting.contains(name) {
                open += 1;
                continue;
            }
            let about = row.entry.why.as_deref().map(|w| format!(" ({w})"));
            let value = om_calc::num::written(&value, FIGURES);
            let line = format!("- {name} = {value} {unit}{}\n", about.unwrap_or_default());
            if said == KEY_RESULTS || lines.len() + line.len() > KEY_BYTES {
                left += 1;
                continue;
            }
            said += 1;
            lines.push_str(&line);
        }
    }
    if said == 0 {
        return answer.to_string();
    }
    let mut out = format!(
        "{answer}\n\nResults of the computation workbook, each reached again by another formula from the same inputs:\n{lines}"
    );
    if left > 0 {
        let _ = writeln!(out, "{left} more are in the workbook.");
    }
    if open > 0 {
        let _ = writeln!(
            out,
            "{open} further lines have no second route and are not relied on here."
        );
    }
    out
}

/// Writes the last facts of a task, compiles its receipts beside its record,
/// and says them in the log. `session` has the time that is left for it.
pub fn close(desk: &Desk, session: &Session, ended: &Result<String, String>) -> Result<(), String> {
    let dir = &desk.records;
    let handed = workspace::sums(session, "", &result_files(desk));
    let books = desk.board.books();
    let book = |((agent, path), text): (&(String, String), &String)| {
        Json::Obj(vec![
            ("agent", agent.as_str().into()),
            ("path", path.as_str().into()),
            ("text", text.as_str().into()),
        ])
    };
    let of_lead = books_of(desk, LEAD)?;
    let named: Vec<Json> = of_lead.iter().map(|(n, _)| n.as_str().into()).collect();
    let snapshot = crate::context::live(desk);
    let facts = Json::Obj(vec![
        ("sitrep", snapshot.into()),
        (
            "verified_reset",
            u32::from(desk.settings.verified_reset).into(),
        ),
        ("format", "om-ple facts v1".into()),
        ("version", env!("CARGO_PKG_VERSION").into()),
        ("program", program().into()),
        ("model", desk.settings.model.as_str().into()),
        ("window", desk.settings.window.into()),
        ("subagents", desk.settings.subagents.into()),
        ("adaptive", u32::from(desk.settings.adaptive).into()),
        ("prompt_trigger", desk.trigger().into()),
        (
            "engineering_started",
            u32::from(desk.session.engineering()).into(),
        ),
        ("blind_check", u32::from(desk.settings.blind_check).into()),
        ("risk_review", u32::from(desk.settings.risk_review).into()),
        ("task", sha256(desk.task.instruction.as_bytes()).into()),
        ("answer", ended.clone().into()),
        ("workdir", desk.task.workdir.as_str().into()),
        ("files", handed.into()),
        ("books", Json::List(books.iter().map(book).collect())),
        ("workbook", Json::List(named)),
    ]);
    std::fs::write(dir.join(FACTS), facts.bytes()).map_err(|e| format!("{FACTS}: {e}"))?;
    let files = compile(dir)?;
    let out = dir.join(FOLDER);
    for (name, bytes) in &files {
        let path = out.join(name);
        path.parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&path, bytes))
            .map_err(|e| format!("{name}: {e}"))?;
    }
    let receipt = &files[RECEIPT];
    desk.session.log(&format!(
        "om-ple: receipt (sha256={})\n{}",
        sha256(receipt),
        String::from_utf8_lossy(receipt)
    ));
    Ok(())
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn parsed(path: &Path) -> Result<Node, String> {
    om_json::parse(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))
}

fn text<'n>(node: &'n Node, key: &str) -> &'n str {
    node.get(key).and_then(|m| m.value.as_str()).unwrap_or("")
}

/// A member of the facts that is text or was absent, with the reason.
fn had(node: &Node, key: &str) -> Result<String, String> {
    let Some(member) = node.get(key) else {
        return Err(format!("{FACTS} has no {key}"));
    };
    match member.value.as_str() {
        Some(text) => Ok(text.to_string()),
        None => Err(text(&member.value, "absent").to_string()),
    }
}

/// The lines of the board's record as fields.
fn board(dir: &Path) -> Result<Vec<Fields>, String> {
    let bytes = read(&dir.join("board.jsonl"))?;
    let mut out = Vec::new();
    for (n, line) in bytes.split(|b| *b == b'\n').enumerate() {
        if line.is_empty() {
            continue;
        }
        let node = om_json::parse(line).map_err(|e| format!("board.jsonl line {}: {e}", n + 1))?;
        let member = |m: &om_json::Member| Some((m.key.clone(), m.value.as_str()?.to_string()));
        out.push(
            node.as_object()
                .unwrap_or(&[])
                .iter()
                .filter_map(member)
                .collect(),
        );
    }
    Ok(out)
}

fn of<'b>(board: &'b [Fields], event: &'b str) -> impl Iterator<Item = &'b Fields> + 'b {
    board.iter().filter(move |l| field(l, "event") == event)
}

fn field<'b>(line: &'b Fields, key: &str) -> &'b str {
    line.get(key).map_or("", String::as_str)
}

/// `sha256sum` lines as path and digest.
fn files_json(sums: &str) -> Json {
    let file = |l: &str| {
        let (sum, path) = l.split_once("  ")?;
        Some(Json::Obj(vec![
            ("path", path.into()),
            ("sha256", sum.into()),
        ]))
    };
    Json::List(sums.lines().filter_map(file).collect())
}

/// Every filing of every signer in order, with its findings.
fn filings(board: &[Fields]) -> Json {
    struct Filing<'b> {
        line: &'b Fields,
        findings: Vec<&'b Fields>,
    }
    let mut all: Vec<Filing> = Vec::new();
    for line in board {
        let same = |f: &&mut Filing| {
            ["scope", "seat"]
                .iter()
                .all(|k| field(f.line, k) == field(line, k))
        };
        match field(line, "event") {
            "signoff" => all.push(Filing {
                line,
                findings: Vec::new(),
            }),
            "finding" => {
                if let Some(filing) = all.iter_mut().rev().find(same) {
                    filing.findings.push(line);
                }
            }
            _ => {}
        }
    }
    let finding = |f: &&Fields| {
        let keys = ["id", "severity", "status", "place", "what", "evidence"];
        Json::Obj(keys.iter().map(|k| (*k, field(f, k).into())).collect())
    };
    let filing = |f: &Filing| {
        Json::Obj(vec![
            ("scope", field(f.line, "scope").into()),
            ("seat", field(f.line, "seat").into()),
            ("signed", (field(f.line, "signed") == "true").into()),
            ("files", files_json(field(f.line, "files"))),
            (
                "findings",
                Json::List(f.findings.iter().map(finding).collect()),
            ),
        ])
    };
    Json::List(all.iter().map(filing).collect())
}

/// The seats whose last word on the whole signs exactly the files handed in.
fn signed(board: &[Fields], handed: &Result<String, String>) -> Json {
    let sums = match handed {
        Ok(sums) if !sums.is_empty() => sums,
        Ok(_) => return Json::Absent("no file was asked for or made".into()),
        Err(why) => return Json::Absent(why.clone()),
    };
    let mut last: BTreeMap<&str, bool> = BTreeMap::new();
    for line in board {
        match field(line, "event") {
            "invalidate_result" => {
                last.clear();
                continue;
            }
            "signoff" if field(line, "scope") == RESULT => {}
            _ => continue,
        }
        let holds = field(line, "signed") == "true" && field(line, "files") == sums;
        last.insert(field(line, "seat"), holds);
    }
    let seats = last.iter().filter(|(_, holds)| **holds);
    Json::List(seats.map(|(seat, _)| (*seat).into()).collect())
}

/// How each package last stood.
fn packages(board: &[Fields]) -> Json {
    let mut last: BTreeMap<&str, &Fields> = BTreeMap::new();
    for line in of(board, "package") {
        last.insert(field(line, "name"), line);
    }
    let one = |line: &&Fields| {
        let keys = ["name", "role", "round", "state", "owns"];
        Json::Obj(keys.iter().map(|k| (*k, field(line, k).into())).collect())
    };
    Json::List(last.values().map(one).collect())
}

/// The agents of a task: each run's record, or why it cannot be read.
fn agents(dir: &Path, board: &[Fields]) -> Vec<Agent> {
    let mut out: Vec<Agent> = Vec::new();
    for line in of(board, "run") {
        let (name, record) = (field(line, "agent"), field(line, "record"));
        let again = out.iter().any(|a| a.name == name);
        out.push(Agent {
            name: if again {
                format!("{name}.{record}")
            } else {
                name.to_string()
            },
            record: Recorded::read(&dir.join(record)),
        });
    }
    out
}

fn agent_json(agent: &Agent, record: &Fields) -> Json {
    let mut row = vec![
        ("agent", Json::from(agent.name.as_str())),
        ("record", field(record, "record").into()),
        ("model", field(record, "model").into()),
    ];
    match &agent.record {
        Err(why) => row.push(("head", Json::Absent(why.clone()))),
        Ok(r) => {
            let run = r.run();
            let outcome = run.outcome.clone();
            row.push(("head", run.run_id.into()));
            row.push((
                "outcome",
                outcome
                    .ok_or_else(|| "it ended in an error".to_string())
                    .into(),
            ));
            row.push(("turns", run.turns.into()));
            row.push(("model_calls", r.calls.len().into()));
            row.push(("tool_calls", r.rows.tool_calls.len().into()));
            row.push((
                "tokens",
                Json::Obj(r.tokens().map(|(k, v)| (k, v.into())).to_vec()),
            ));
        }
    }
    Json::Obj(row)
}

/// The head a coordinator's record says it ended at.
fn coordinator_head(at: &Path) -> Result<Digest32, String> {
    let said = String::from_utf8_lossy(&read(&at.join("coord.head"))?)
        .trim()
        .to_string();
    let bytes = read(&at.join("coord.log"))?;
    let last = bytes.last_chunk::<32>().ok_or("coord.log is cut short")?;
    let head = Digest32(*last);
    if head.to_string() != said {
        return Err("coord.log does not end at the digest coord.head names".to_string());
    }
    CoordLog::read_verified(&at.join("coord.log"), head).map_err(|e| e.to_string())?;
    Ok(head)
}

/// The calculator's books behind the result, as the facts hold them.
fn books(facts: &Node) -> Result<Vec<(String, Book)>, String> {
    let list = |key| {
        let list = facts.get(key).and_then(|m| m.value.as_array());
        list.unwrap_or(&[])
    };
    let named: Vec<&str> = list("workbook").iter().filter_map(Node::as_str).collect();
    let mut out = Vec::new();
    for book in list("books") {
        let name = crate::delegate::sheet_name(text(book, "agent"), text(book, "path"));
        if named.contains(&name.as_str()) {
            let read = Book::read(text(book, "text")).map_err(|e| format!("{name}: {e}"))?;
            out.push((name, read));
        }
    }
    Ok(out)
}

fn script(program: &Result<String, String>) -> String {
    let program = match program {
        Ok(sum) => format!("sha256 {sum}"),
        Err(why) => format!("not known: {why}"),
    };
    format!(
        "#!/bin/sh
# Replays this task from its record: every decision of every agent and
# coordinator is made again from its recorded inputs, the receipts are compiled
# again, and both are compared with what is here. It ends with 0 only if all
# of it is the same. It asks no model and runs no command of the task.
#
#   sh replay.sh [FOLDER]    FOLDER: where the files handed in stand, to hold
#                            them against their digests too
#
# The program that wrote this record: {program}
# OM_PLE names it where it is not on the PATH.
set -eu
record=$(cd \"$(dirname \"$0\")/..\" && pwd)
exec \"${{OM_PLE:-om-ple}}\" replay \"$record\" \"$@\"
"
    )
}

/// What each agent used of its allocation, when one was stopped or seemed to
/// go in circles, and what the lead then ordered.
fn metering(board: &[Fields]) -> Option<Json> {
    let lines = |event: &'static str, keys: &'static [&'static str]| {
        let one =
            |line: &Fields| Json::Obj(keys.iter().map(|k| (*k, field(line, k).into())).collect());
        Json::List(of(board, event).map(one).collect())
    };
    let any = ["meter", "halt", "alarm", "order"]
        .into_iter()
        .any(|e| of(board, e).next().is_some());
    any.then(|| {
        Json::Obj(vec![
            (
                "agents",
                lines(
                    "meter",
                    &[
                        "agent",
                        "allocation",
                        "replies",
                        "output_tokens",
                        "program_ms",
                        "programs_failed",
                        "programs_out_of_time",
                        "stopped",
                    ],
                ),
            ),
            ("stopped", lines("halt", &["agent", "why", "reading"])),
            ("alarms", lines("alarm", &["agent", "why", "reading"])),
            (
                "orders",
                lines("order", &["action", "package", "instruction", "allocation"]),
            ),
        ])
    })
}

/// The receipts of the record in `dir`, by their names under [`FOLDER`].
pub fn compile(dir: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let facts = parsed(&dir.join(FACTS))?;
    let board = board(dir)?;
    let agents = agents(dir, &board);
    let mut out = BTreeMap::new();

    let books = books(&facts)?;
    let workbook = if books.is_empty() {
        Json::Absent("nothing was worked in the calculator".into())
    } else {
        let bytes = om_calc::xlsx(&books).map_err(|e| e.to_string())?;
        let open: usize = books.iter().map(|(_, b)| b.open().len()).sum();
        let lines: usize = books.iter().map(|(_, b)| b.names().len()).sum();
        let sum = sha256(&bytes);
        out.insert(WORKBOOK.to_string(), bytes);
        Json::Obj(vec![
            ("file", WORKBOOK.into()),
            ("sha256", sum.into()),
            ("books", books.len().into()),
            ("lines", lines.into()),
            ("without_a_second_route", open.into()),
        ])
    };

    // What fixes the whole: the digest of each part's own head.
    let mut heads = String::new();
    for file in [FACTS, "board.jsonl"] {
        let _ = writeln!(heads, "{}  {file}", sha256(&read(&dir.join(file))?));
    }
    let mut runs = Vec::new();
    for (agent, line) in agents.iter().zip(of(&board, "run")) {
        if let Ok(r) = &agent.record {
            let _ = writeln!(heads, "{}  {}", r.run().run_id, field(line, "record"));
        }
        runs.push(agent_json(agent, line));
    }
    let mut coordinators = Vec::new();
    for line in of(&board, "coordinator") {
        let record = field(line, "record");
        let head = coordinator_head(&dir.join(record));
        if let Ok(head) = &head {
            let _ = writeln!(heads, "{head}  {record}");
        }
        coordinators.push(Json::Obj(vec![
            ("record", record.into()),
            ("agents", field(line, "agents").into()),
            ("ended", field(line, "ended").into()),
            ("head", head.into()),
        ]));
    }
    let head = sha256(heads.as_bytes());

    let handed = had(&facts, "files");
    let waived = of(&board, "waived").map(|l| field(l, "why").into());
    let warned = ["stray", "unsigned"]
        .into_iter()
        .flat_map(|e| of(&board, e))
        .map(|l| field(l, "files").to_string() + field(l, "why"));
    let findings = Json::Obj(vec![
        ("format", "om-ple findings v1".into()),
        ("filings", filings(&board)),
    ]);
    let answer = had(&facts, "answer");
    let mut receipt = vec![
        ("format", "om-ple receipt v1".into()),
        ("head", head.into()),
        ("program", had(&facts, "program").into()),
        ("version", had(&facts, "version").into()),
        ("model", had(&facts, "model").into()),
        ("task", had(&facts, "task").into()),
        (
            "answer",
            answer.clone().map(|a| sha256(a.as_bytes())).into(),
        ),
        (
            "files",
            handed.clone().map_or_else(Json::Absent, |s| files_json(&s)),
        ),
        ("signed_as_handed_in_by", signed(&board, &handed)),
        ("rules_waived", Json::List(waived.collect())),
        ("warnings", Json::List(warned.map(Json::from).collect())),
        ("packages", packages(&board)),
        ("workbook", workbook),
        ("agents", Json::List(runs)),
        ("coordinators", Json::List(coordinators)),
    ];
    // A record from before agents were metered compiles to what it was.
    if let Some(metering) = metering(&board) {
        receipt.push(("metering", metering));
    }
    // Older records omit this view. Their byte-for-byte replay stays stable.
    if facts.get("sitrep").is_some() {
        let snapshot = had(&facts, "sitrep")?;
        receipt.push(("sitrep_sha256", sha256(snapshot.as_bytes()).into()));
        out.insert("SITREP.md".into(), snapshot.into_bytes());
    }
    let receipt = Json::Obj(receipt);
    out.insert(RECEIPT.into(), receipt.bytes());
    out.insert("Adversarial_Audit_Findings.json".into(), findings.bytes());

    let integrated = of(&board, "package").filter(|l| field(l, "state") == "integrated");
    let task = Task {
        head,
        merge: Some(format!("{} integrations by the lead", integrated.count())),
        failed_slices: None,
        coordinator: Err(format!(
            "{} coordinators watched one group of agents each: receipt.json",
            of(&board, "coordinator").count()
        )),
        order: order_of(&agents),
        agents,
        governed: Err("sign-offs and findings are in Adversarial_Audit_Findings.json".into()),
    };
    for (name, bytes) in task.files()? {
        out.insert(format!("report/{name}"), bytes);
    }
    out.insert(
        "replay.sh".into(),
        script(&had(&facts, "program")).into_bytes(),
    );
    let sums = om_task::sums(&out);
    out.insert("SHA256SUMS".into(), sums);
    Ok(out)
}

/// Replays one run of one agent, and gives how many entries it has.
fn replay_run(at: &Path) -> Result<usize, String> {
    let recorded = Recorded::read(at)?;
    let plan = LoopPlan::decode(&read(&at.join("plan.bin"))?).map_err(|e| e.to_string())?;
    let store = DirStore::open_recorded(at.join("store")).map_err(|e| e.to_string())?;
    if !recorded.finished() {
        return Err("the run broke off: its chain holds, and there is no end to replay to".into());
    }
    let head = recorded.run().run_id;
    let log = LoopLog::read_verified(&at.join("loop.log"), head).map_err(|e| e.to_string())?;
    replay_loop(&plan, &log, &store).map_err(|e| e.to_string())?;
    Ok(log.entries().len())
}

fn replay_group(at: &Path, agents: &str) -> Result<usize, String> {
    let words = |e: om_ir::OmError| e.to_string();
    let head = coordinator_head(at)?;
    let log = CoordLog::read_verified(&at.join("coord.log"), head).map_err(words)?;
    let policy = CoordinatorPolicy::decode(&read(&at.join("policy.bin"))?).map_err(words)?;
    let store = DirStore::open_recorded(at.join("store")).map_err(words)?;
    let mut taps: Vec<(&[u8], LoopLog)> = Vec::new();
    for agent in agents.split(", ") {
        let tap = read_recorded_tap(&at.join("spool"), agent.as_bytes(), &log)
            .map_err(|e| format!("{agent}: {e:?}"))?;
        taps.extend(tap.chain.map(|chain| (agent.as_bytes(), chain)));
    }
    let chains: Vec<(&[u8], &LoopLog)> = taps.iter().map(|(a, l)| (*a, l)).collect();
    let done = replay_coordinator(&log, &policy, &store, &chains).map_err(words)?;
    if done.closed {
        Ok(done.entries)
    } else {
        Err("it did not close".to_string())
    }
}

/// The `SHA256SUMS` of `files` with each file of the report as it is kept
/// under `kept`, or none where one cannot be read. It is what a folder whose
/// report is of an earlier form holds, if nothing else of it changed.
fn sums_as_kept(files: &BTreeMap<String, Vec<u8>>, kept: &Path) -> Option<Vec<u8>> {
    let mut as_kept = files.clone();
    as_kept.remove("SHA256SUMS");
    for (name, bytes) in &mut as_kept {
        if name.starts_with("report/") {
            *bytes = read(&kept.join(name)).ok()?;
        }
    }
    Some(om_task::sums(&as_kept))
}

/// Replays the record in `dir` and compares its receipts, and with `handed` the
/// files handed in that stand there. One line for each thing held; `Err` where
/// any did not.
pub fn replay(dir: &Path, handed: Option<&Path>) -> Result<Vec<String>, Vec<String>> {
    let (mut said, mut whole) = (Vec::new(), true);
    let mut hold = |what: String, held: Result<String, String>| {
        whole &= held.is_ok();
        said.push(match held {
            Ok(how) => format!("same     {what}: {how}"),
            Err(why) if why == om_task::EARLIER => format!("earlier  {what}: {why}"),
            Err(why) => format!("NOT SAME {what}: {why}"),
        });
    };
    let unread = |e: String| vec![format!("NOT SAME the record cannot be read: {e}")];
    let facts = parsed(&dir.join(FACTS)).map_err(unread)?;
    let board = board(dir).map_err(unread)?;
    for line in of(&board, "run") {
        let record = field(line, "record");
        let ran = replay_run(&dir.join(record));
        hold(
            format!("run {record}, {}", field(line, "agent")),
            ran.map(|n| format!("{n} entries replayed")),
        );
    }
    for line in of(&board, "coordinator") {
        let record = field(line, "record");
        let ran = replay_group(&dir.join(record), field(line, "agents"));
        hold(
            record.to_string(),
            ran.map(|n| format!("{n} entries replayed")),
        );
    }
    match compile(dir) {
        Err(e) => hold("the receipts".into(), Err(e)),
        Ok(files) => {
            // Kept report bytes of an earlier form differ without being changed.
            let task = read(&dir.join(FOLDER).join("report/task.json"));
            let earlier = task.is_ok_and(|t| om_task::earlier_form(&t));
            for (name, bytes) in &files {
                let there = read(&dir.join(FOLDER).join(name));
                hold(
                    format!("{FOLDER}/{name}"),
                    there.and_then(|t| {
                        if t == *bytes {
                            Ok("compiled again, byte for byte".to_string())
                        } else if earlier
                            && (name.starts_with("report/")
                                || name == "SHA256SUMS"
                                    && sums_as_kept(&files, &dir.join(FOLDER)).as_ref() == Some(&t))
                        {
                            Err(om_task::EARLIER.to_string())
                        } else {
                            Err("the record gives other bytes".to_string())
                        }
                    }),
                );
            }
        }
    }
    if let Some(folder) = handed {
        match had(&facts, "files") {
            Err(why) => hold("the files handed in".into(), Err(why)),
            Ok(sums) => {
                for (sum, path) in sums.lines().filter_map(|l| l.split_once("  ")) {
                    let own = Path::new(path);
                    let own = own.strip_prefix(text(&facts, "workdir")).unwrap_or(own);
                    let there = read(&folder.join(own));
                    hold(
                        path.to_string(),
                        there.and_then(|t| {
                            if sha256(&t).to_string() == sum {
                                Ok("as it was handed in".to_string())
                            } else {
                                Err("not the file that was handed in".to_string())
                            }
                        }),
                    );
                }
            }
        }
    }
    let own = program().map(|sum| sum.to_string());
    if own != had(&facts, "program") {
        said.push("note     another build of om-ple wrote this record".to_string());
    }
    if whole {
        Ok(said)
    } else {
        Err(said)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        agents, close, compile, replay, signed, with_results, Fields, KEY_BYTES, KEY_RESULTS,
        RESULT,
    };
    use crate::board::State;
    use crate::stand;
    use om_calc::{Book, Entry};
    use std::time::{Duration, Instant};

    fn book(lines: &str) -> Vec<(String, Book)> {
        let mut book = Book::new();
        for line in lines.lines() {
            let line = line.as_bytes();
            let entry = Entry::from_json(&om_json::parse(line).unwrap(), line).unwrap();
            book.add(&entry).unwrap();
        }
        vec![("b".into(), book)]
    }

    #[test]
    fn only_results_with_a_second_route_are_said_and_the_rest_are_counted() {
        assert_eq!(with_results("Done.", &[]), "Done.");
        let one = concat!(
            r#"{"given":"a","value":"2","unit":"m","source":"brief"}"#,
            "\n",
            r#"{"line":"b","formula":"2*a","unit":"m","why":"length"}"#,
            "\n",
        );
        // Not one of them is recomputed: nothing is claimed.
        assert_eq!(with_results("Done.", &book(one)), "Done.");
        let two = format!(
            "{one}{}\n{}\n",
            r#"{"recheck":"b","formula":"sqrt(2*a*2*a)"}"#,
            r#"{"line":"c","formula":"a + a + a","unit":"m"}"#,
        );
        let said = with_results("Done.", &book(&two));
        assert!(said.contains("\n- b = 4 m (length)\n"), "{said}");
        assert!(!said.contains("- c") && said.contains("1 further lines have no"));
    }

    #[test]
    fn a_long_list_of_results_is_cut_and_says_so() {
        let mut lines = r#"{"given":"a","value":"2","source":"brief"}"#.to_string();
        for n in 0..KEY_RESULTS + 5 {
            lines += &format!("\n{{\"line\":\"r{n}\",\"formula\":\"a*2\"}}");
            lines += &format!("\n{{\"recheck\":\"r{n}\",\"formula\":\"sqrt(2*a*2*a)\"}}");
        }
        let said = with_results("Done.", &book(&lines));
        assert_eq!(said.matches("\n- r").count(), KEY_RESULTS, "{said}");
        assert!(said.ends_with("5 more are in the workbook.\n"), "{said}");
    }

    #[test]
    fn a_result_is_said_until_the_answer_would_grow_too_long() {
        let worked = |why: usize| {
            let why = "w".repeat(why);
            book(&format!(
                "{}\n{}\n{}",
                r#"{"given":"a","value":"2","source":"brief"}"#,
                format_args!(r#"{{"line":"b","formula":"a*2","why":"{why}"}}"#),
                r#"{"recheck":"b","formula":"sqrt(2*a*2*a)"}"#
            ))
        };
        let head = with_results("", &worked(1));
        let line = head.split_once(":\n").unwrap().1.len();
        let fits = KEY_BYTES - line + 1;
        assert!(with_results("", &worked(fits)).contains("- b = "));
        assert_eq!(with_results("", &worked(fits + 1)), "");
    }

    #[test]
    fn a_seat_has_signed_only_its_last_word_on_these_files() {
        let line = |seat: &str, sums: &str, word: &str| -> Fields {
            [
                ("event", "signoff"),
                ("scope", RESULT),
                ("seat", seat),
                ("signed", word),
                ("files", sums),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
        };
        let board = [
            line("qa", "new", "true"),
            line("auditor", "old", "true"),
            line("security", "new", "false"),
        ];
        let said = |handed: Result<&str, &str>| {
            let handed = handed.map(str::to_string).map_err(str::to_string);
            String::from_utf8(signed(&board, &handed).bytes()).unwrap()
        };
        assert_eq!(said(Ok("new")).trim(), r#"["qa"]"#);
        assert!(said(Ok("")).contains("no file was asked"));
        assert!(said(Err("no clock")).contains("no clock"));
        let mut history = board.to_vec();
        history.push(
            [("event".into(), "invalidate_result".into())]
                .into_iter()
                .collect(),
        );
        assert_eq!(
            String::from_utf8(signed(&history, &Ok("new".into())).bytes())
                .unwrap()
                .trim(),
            "[]"
        );
    }

    #[test]
    fn two_runs_under_one_name_are_told_apart() {
        let line = |record: &str| -> Fields {
            [("event", "run"), ("agent", "a"), ("record", record)]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };
        let board = [line("run-0"), line("run-1")];
        let found = agents(std::path::Path::new("/nowhere"), &board);
        let names: Vec<&str> = found.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["a", "a.run-1"]);
    }

    /// A record of real runs replays to what it says, and not to what was
    /// changed after.
    #[test]
    fn a_record_replays_as_it_was_written_and_a_changed_one_does_not() {
        let _one = stand::alone(crate::second::SECOND);
        let mut stand = stand::desk("Write the file.");
        stand.change().opening =
            crate::workspace::Opening::read(&stand.desk.session, &stand.app()).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let out = stand.file("out.json", br#"{"kN": 11}"#);
        stand.change().deliverables = vec![out.clone()];
        stand.change().settings.blind_check = true;
        let path = out.clone();
        stand::model(&mut stand, move |n, _| match n {
            0 => (
                "write_file",
                format!(r#"{{"path": "{path}", "content": "{{\"kN\": 10}}"}}"#),
            ),
            _ => ("finish", stand::FINISH.to_string()),
        });
        let ends = Instant::now() + crate::second::LEAST * 4;
        crate::second::work(&stand.desk, 5, ends).unwrap();
        stand.package("p", &[&out], &["R1"], State::Integrated("s".into()));
        close(&stand.desk, &stand.desk.session, &Ok("done".to_string())).unwrap();
        let all: Vec<u8> = compile(&stand.folder)
            .unwrap()
            .into_values()
            .flatten()
            .collect();
        assert!(String::from_utf8_lossy(&all).contains("1 integrations by the lead"));

        let app = std::path::PathBuf::from(stand.app());
        let said = replay(&stand.folder, Some(&app)).unwrap();
        let path = stand.folder.join(super::FOLDER).join("SITREP.md");
        let original = std::fs::read(&path).unwrap();
        assert_eq!(original, crate::context::live(&stand.desk).as_bytes());
        std::fs::write(&path, "unrecorded edit").unwrap();
        assert!(replay(&stand.folder, Some(&app))
            .unwrap_err()
            .iter()
            .any(|s| s.contains("NOT SAME") && s.contains("SITREP.md")));
        std::fs::write(&path, original).unwrap();
        let entries = |what: &str| -> Vec<usize> {
            said.iter()
                .filter(|l| l.starts_with("same") && l.contains(what))
                .filter_map(|l| l.strip_suffix(" entries replayed"))
                .filter_map(|l| l.rsplit(' ').next()?.parse().ok())
                .collect()
        };
        for what in ["run ", "coord-"] {
            let counts = entries(what);
            assert!(
                !counts.is_empty() && counts.iter().all(|n| *n > 1),
                "{said:?}"
            );
        }
        assert!(
            said.iter().any(|l| l.contains("as it was handed in")),
            "{said:?}"
        );
        assert!(
            !said.iter().any(|l| l.contains("another build")),
            "{said:?}"
        );

        std::fs::write(&out, "{}").unwrap();
        let said = replay(&stand.folder, Some(&app)).unwrap_err();
        assert!(said.iter().any(|l| l.contains("not the file")), "{said:?}");
        let _ = std::fs::remove_dir_all(crate::packet::Packet::root_of(crate::second::SECOND));
    }
}
