//! `om-loop step RUN [TURN [--out DIR]]`: a finished run opened at a turn.
//!
//! Provenance: written in this repository (packet STEP, 2026-12-25,
//! ONE_MIND.md §8.4.66). No source file is carried.
//!
//! With no TURN it lists the turns. With one it says what stood when that
//! turn began (the time, the tokens and the calls used, the files' digests)
//! and what the turn did; with `--out` it also writes, into a folder of this
//! account's own that is empty: `request.N.json`, the request of the turn's
//! N-th attempt as it was sent; `reply.txt` and `call.N.args.json`, what the
//! model answered; `call.N.output`, the whole output of each call that ran, and
//! `call.N.shown.txt`, what the model was shown of it, from the next request;
//! `files/work` and `files/shell-tmp`, the files as they stood when the turn
//! began; and `step.txt`, what is printed.
//!
//! The run is held first: its chain against its head, and its replay. A
//! request is given only when it is, byte for byte, what the chain's request
//! makes. What cannot be had is said with the reason. RUN is only read.

use crate::coord_run::CoordRun;
use crate::port::run_lane;
use crate::shell::LEAD;
use crate::steps::{Step, Steps, FOLDERS};
use crate::wire::{render_request, Asked};
use om_coord::SpoolEndpoint;
use om_harness::ir::harness_loop::{
    CallArgs, EntryKind, LoopPlan, Message, ModelReply, ModelRequest, TurnBody,
};
use om_harness::store::{DeliverableStore, DirStore};
use om_harness::{
    may_start_from, replay_loop, run_facts, sha256, start_of_turn, LoopLog, Origin, TurnStart,
};
use om_ir::digest::{unhex, Digest32};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// A finished run, held to its own record.
pub struct Past {
    /// The run's folder, canonical.
    pub dir: PathBuf,
    pub plan: LoopPlan,
    pub log: LoopLog,
    pub store: DirStore,
    /// `None`: it was not run with `--keep-steps`.
    pub steps: Option<Steps>,
    /// Where it was started from, if from another run.
    pub origin: Option<Origin>,
}

impl Past {
    /// Refuses a run with no `loop.head` (one that ended in an error), a
    /// chain that does not verify or replay, and a steps log that is not the
    /// one `run.txt` names.
    pub fn open(dir: &Path) -> Result<Past, String> {
        let dir =
            fs::canonicalize(dir).map_err(|e| format!("cannot find {}: {e}", dir.display()))?;
        let read = |name: &str| {
            let path = dir.join(name);
            fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))
        };
        // Packet LOOP-WAL: a run `om-loop recover` closed has a partial log
        // and no closed record; it is refused by name, not by a missing file.
        let recovered = !dir.join("loop.head").exists()
            && dir.join("loop.partial.head").exists()
            && fs::read_to_string(dir.join("run.txt"))
                .is_ok_and(|t| t.lines().next() == Some(crate::journal::RECOVERED_OUTCOME));
        if recovered {
            return Err(format!(
                "{} was recovered after its process died (om-loop recover) and has no closed record, so it is not opened at a turn",
                dir.display()
            ));
        }
        let head = read("loop.head").map_err(|e| {
            format!("{e} (a run that ended in an error has none, and is not opened at a turn)")
        })?;
        let head = String::from_utf8_lossy(&head);
        let head = unhex(head.trim())
            .map(Digest32)
            .ok_or_else(|| format!("{}/loop.head is not a digest", dir.display()))?;
        let words = |e: om_ir::OmError| e.to_string();
        let plan = LoopPlan::decode(&read("plan.bin")?).map_err(words)?;
        let log = LoopLog::read_verified(&dir.join("loop.log"), head).map_err(words)?;
        if !dir.join("store").is_dir() {
            return Err(format!("{} has no store", dir.display()));
        }
        let store = DirStore::open(dir.join("store")).map_err(words)?;
        replay_loop(&plan, &log, &store).map_err(words)?;
        let steps = Steps::read(&dir, sha256(&plan.encode()))?;
        let facts = run_facts(&dir).map_err(words)?;
        let said = facts.iter().find_map(|l| l.strip_prefix("steps_head: "));
        let found = steps.as_ref().map(|s| s.head.to_string());
        if said.is_some() && found.as_deref() != said {
            return Err(format!(
                "{}/steps.log is not the one run.txt names: it was cut, changed or taken away",
                dir.display()
            ));
        }
        let origin = Origin::read(&dir, &log).map_err(words)?;
        Ok(Past {
            dir,
            plan,
            log,
            store,
            steps,
            origin,
        })
    }

    /// The files as they stood when the turn that begins at `start` asked the
    /// model.
    pub fn files(&self, start: &TurnStart) -> Result<(&Steps, &Step), String> {
        let steps = self.steps.as_ref().ok_or_else(|| {
            format!(
                "{} was not run with --keep-steps, so its files are had only as it left them",
                self.dir.display()
            )
        })?;
        steps
            .at(start.calls + 1)
            .map(|step| (steps, step))
            .map_err(|why| match &self.origin {
                Some(o) if start.calls < o.start.calls => format!(
                    "{why}; this run was started from turn {} of the run {}, which has the turns before it",
                    o.turn, o.run
                ),
                _ => why,
            })
    }

    /// Refuses a folder to write in that is in this run's own.
    pub fn outside(&self, out: &Path) -> Result<(), String> {
        let within = out
            .ancestors()
            .find_map(|a| {
                fs::canonicalize(if a.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    a
                })
                .ok()
            })
            .is_some_and(|a| a.starts_with(&self.dir));
        match within {
            true => Err(format!(
                "{} is in the folder of the run {}, which is only read",
                out.display(),
                self.dir.display()
            )),
            false => Ok(()),
        }
    }

    fn turns(&self) -> impl Iterator<Item = &TurnBody> {
        let of = |e: &'_ om_harness::LoopReceipt| matches!(e.body().kind, EntryKind::Turn(_));
        self.log
            .entries()
            .iter()
            .filter(move |e| of(e))
            .filter_map(|e| match &e.body().kind {
                EntryKind::Turn(t) => Some(t),
                _ => None,
            })
    }

    fn held(&self, digest: &Digest32, what: &str) -> Result<Vec<u8>, String> {
        let had = self.store.get(digest).map_err(|e| e.to_string())?;
        had.ok_or_else(|| format!("the store does not hold {what} ({digest})"))
    }

    /// What the model was shown of a call of `turn`, from the next turn's
    /// request, and whether it is the text whose digest the receipt has: the
    /// loop may add a notice to a result after that ([`om_harness`]'s riders).
    fn shown(&self, turn: u32, id: &[u8], digest: &Digest32) -> Result<(Vec<u8>, bool), String> {
        let next = self.turns().find(|t| t.turn > turn);
        let next = next.ok_or("no request came after it")?;
        let request = ModelRequest::decode(&self.held(&next.request, "the next request")?);
        let mut last = Vec::new();
        // The results that follow the last reply, which is this turn's.
        for m in request.map_err(|e| e.to_string())?.messages {
            match m {
                Message::Assistant { .. } => last.clear(),
                Message::ToolResult { call_id, text } if call_id == id => last.push(text),
                _ => {}
            }
        }
        let same = last.iter().position(|t| sha256(t) == *digest);
        match (same, last.len()) {
            (Some(i), _) => Ok((last.swap_remove(i), true)),
            (None, 1) => Ok((last.remove(0), false)),
            _ => Err("the next request has no result of its own for it".to_string()),
        }
    }

    /// The bytes sent for model call `call` of the chain, whose request is
    /// `request`: the transcript's, when they are what that request makes.
    fn sent(&self, call: u32, request: &ModelRequest) -> Result<Vec<u8>, String> {
        let before = self.origin.map_or(0, |o| o.start.calls);
        let Some(n) = call.checked_sub(before).filter(|n| *n > 0) else {
            return Err("sent by the run this one was started from".to_string());
        };
        let name = format!("{n:03}-request.json");
        let body = fs::read(self.dir.join("transcript").join(&name))
            .map_err(|e| format!("transcript/{name} cannot be read: {e}"))?;
        let root = om_json::parse(&body).map_err(|e| format!("transcript/{name}: {e}"))?;
        let model = root.get("model").and_then(|m| m.value.as_str());
        let model = model.ok_or_else(|| format!("transcript/{name} names no model"))?;
        let lane = run_lane(&sha256(&self.plan.encode())).ok();
        let made = [Asked::Whole, Asked::Streamed].into_iter().any(|how| {
            [None, lane.as_ref()].into_iter().any(|lane| {
                render_request(model, request, lane, how).is_ok_and(|made| made == body)
            })
        });
        match made {
            true => Ok(body),
            false => Err(format!(
                "transcript/{name} is not what the chain's request makes"
            )),
        }
    }
}

/// A place to write what is opened, or none.
struct To(Option<PathBuf>);

impl To {
    fn put(&self, name: &str, bytes: &[u8]) -> Result<String, String> {
        let Some(dir) = &self.0 else {
            return Ok(format!("{} bytes", bytes.len()));
        };
        let path = dir.join(name);
        let wrote = om_private::new_own(&path).and_then(|mut f| {
            use std::io::Write as _;
            f.write_all(bytes)
        });
        wrote.map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        Ok(name.to_string())
    }
}

fn list(past: &Past) -> String {
    let mut text = String::new();
    for t in past.turns() {
        let files = start_of_turn(&past.log, t.turn)
            .map_err(|e| e.to_string())
            .and_then(|s| past.files(&s).map(drop));
        let _ = writeln!(
            text,
            "turn {}: attempts={} calls={} tokens_after={} files={}",
            t.turn,
            t.failures.len() + usize::from(t.reply.is_some()),
            t.calls.len(),
            t.tokens_total,
            files.err().unwrap_or_else(|| "kept".to_string()),
        );
    }
    text
}

/// What stood when `turn` began and what it did, written to `to`.
fn open(past: &Past, turn: u32, to: &To) -> Result<String, String> {
    let start = start_of_turn(&past.log, turn).map_err(|e| e.to_string())?;
    let body = past.turns().find(|t| t.turn == turn);
    let body = body.ok_or_else(|| format!("turn {turn} has no receipt"))?;
    let before = past.turns().filter(|t| t.turn < turn).last();
    let head = past.log.head();
    let mut text = format!(
        "run: {head}\nplan: {}\nturn: {turn}\nentry: {}\nafter: {}\n",
        sha256(&past.plan.encode()),
        start.entry,
        start.shared
    );
    if let Some(o) = &past.origin {
        let _ = writeln!(text, "started_from: run={} turn={}", o.run, o.turn);
    }
    let _ = writeln!(
        text,
        "before: elapsed_ms={} model_calls={} tokens={} tool_calls={}",
        start.elapsed,
        start.calls,
        before.map_or(0, |t| t.tokens_total),
        before.map_or(0, |t| t.tool_calls_total),
    );
    match past.files(&start) {
        Err(why) => {
            let _ = writeln!(text, "files: none: {why}");
        }
        Ok((steps, step)) => {
            let cut = if steps.ended {
                ""
            } else {
                " (its last line is lacking)"
            };
            let _ = writeln!(text, "steps: head={}{cut}", steps.head);
            for (i, (_, name)) in FOLDERS.iter().enumerate() {
                let Some((digest, _)) = &step.folders[i] else {
                    let _ = writeln!(text, "files {name}: the folder was not there");
                    continue;
                };
                let mut at = "kept".to_string();
                if let To(Some(dir)) = to {
                    at = format!("files/{name}");
                    let at = dir.join(&at);
                    fs::create_dir_all(&at)
                        .map_err(|e| format!("cannot create {}: {e}", at.display()))?;
                    steps.put_back(step, i, &at)?;
                }
                let _ = writeln!(text, "files {name}: tree={digest} {at}");
            }
        }
    }
    let attempts = body.failures.len() + usize::from(body.reply.is_some());
    match past.held(&body.request, "the request") {
        // A request with no encoding was never sent.
        Err(why) => {
            let _ = writeln!(text, "request: none: {why}");
        }
        Ok(bytes) => {
            let request = ModelRequest::decode(&bytes).map_err(|e| e.to_string())?;
            for k in 1..=attempts as u32 {
                let said = past
                    .sent(start.calls + k, &request)
                    .map(|sent| (sha256(&sent), to.put(&format!("request.{k}.json"), &sent)));
                match said {
                    Ok((digest, at)) => {
                        let _ = writeln!(text, "request {k}: sha256={digest} {}", at?);
                    }
                    Err(why) => {
                        let _ = writeln!(text, "request {k}: none: {why}");
                    }
                }
            }
        }
    }
    for (k, kind) in body.failures.iter().enumerate() {
        let _ = writeln!(text, "failed {}: {kind:?}", k + 1);
    }
    let Some(reply) = &body.reply else {
        text.push_str("reply: none: every attempt failed\n");
        return finish(text, to);
    };
    let reply = ModelReply::decode(&past.held(&reply.digest, "the reply")?);
    let reply = reply.map_err(|e| e.to_string())?;
    let _ = writeln!(
        text,
        "reply: {:?} {:?} {}",
        reply.stop,
        reply.usage,
        to.put("reply.txt", &reply.text)?
    );
    // How each call ended, in the words of the telemetry rows.
    let rows = om_telemetry::project_folder(&past.dir).map_err(|e| e.to_string())?;
    for (k, call) in body.calls.iter().enumerate() {
        let n = k + 1;
        let asked = reply.calls.get(k);
        let row = rows
            .tool_calls
            .iter()
            .find(|r| r.turn == turn && r.call_index as usize == k);
        let args = match asked.map(|a| &a.args) {
            Some(CallArgs::Parsed { forward, .. }) => {
                to.put(&format!("call.{n}.args.json"), forward)?
            }
            Some(CallArgs::Malformed(fault)) => format!("none: {fault:?}"),
            None => "none: the reply has no such call".to_string(),
        };
        let had = |name: &str, bytes: Result<Vec<u8>, String>| match bytes {
            Ok(bytes) => to.put(&format!("call.{n}.{name}"), &bytes),
            Err(why) => Ok(format!("none: {why}")),
        };
        let id = asked.map_or(&b""[..], |a| &a.call.id);
        let (text_shown, whole) = match past.shown(turn, id, &call.shown) {
            Ok((bytes, same)) => (Ok(bytes), same),
            Err(why) => (Err(why), true),
        };
        let mut shown = had("shown.txt", text_shown)?;
        if !whole {
            shown.push_str(" (with what the loop added after its receipt)");
        }
        let ran = row
            .filter(|r| r.disposition == "ran")
            .and_then(|r| r.result);
        let output = match ran {
            Some(digest) => had("output", past.held(&digest, "the output"))?,
            None => "none: it did not run".to_string(),
        };
        let name = asked.map(|a| crate::tree::one_line(&a.call.name));
        let _ = writeln!(
            text,
            "call {n}: {} {} {} args={args} output={output} shown={shown}",
            name.unwrap_or_default(),
            row.map_or("", |r| r.disposition.as_str()),
            row.and_then(|r| r.detail.as_deref()).unwrap_or(""),
        );
    }
    finish(text, to)
}

fn finish(text: String, to: &To) -> Result<String, String> {
    if to.0.is_some() {
        to.put("step.txt", text.as_bytes())?;
    }
    Ok(text)
}

fn result(words: &[String]) -> Result<Option<String>, String> {
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let (run, turn, out) = match words[..] {
        [run] if !run.starts_with("--") => (run, None, None),
        [run, turn] => (run, Some(turn), None),
        [run, turn, "--out", out] => (run, Some(turn), Some(out)),
        _ => return Ok(None),
    };
    let past = Past::open(Path::new(run))?;
    let Some(turn) = turn else {
        return Ok(Some(list(&past)));
    };
    let turn = turn
        .parse()
        .map_err(|_| format!("TURN is a turn's number, got {turn:?}"))?;
    start_of_turn(&past.log, turn).map_err(|e| e.to_string())?;
    let to = match out {
        None => To(None),
        Some(out) => {
            let out = Path::new(out);
            past.outside(out)?;
            om_private::keep_empty(out).map_err(|e| match e {
                om_private::NotKept::Holds => {
                    format!("{} holds something; give an empty folder", out.display())
                }
                om_private::NotKept::Refused(why) => why,
            })?;
            To(Some(fs::canonicalize(out).map_err(|e| e.to_string())?))
        }
    };
    open(&past, turn, &to).map(Some)
}

/// `om-loop step` (the words after it). Exit 0, 1 on a refusal, 2 on wrong
/// usage.
pub fn step_command(words: &[String]) -> ExitCode {
    match result(words) {
        Ok(Some(text)) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Ok(None) => {
            eprintln!("usage: om-loop step RUN [TURN [--out DIR]]");
            ExitCode::from(2)
        }
        Err(why) => {
            eprintln!("om-loop step: {why}");
            ExitCode::from(1)
        }
    }
}

/// `--from RUN --from-turn N`: the run another one starts from.
pub struct From {
    pub past: Past,
    pub origin: Origin,
}

/// The lines of `run.txt` that say what a run's shell reaches.
const REACH: [&str; 5] = [
    "shell-confinement: ",
    "shell-env: ",
    "shell-grants: ",
    LEAD,
    "control-files: ",
];

/// The directory in a new run's folder where the first run's files stand
/// while its code graph and slice are read again.
const FIRST: &str = "from-first";

impl From {
    /// Refuses, besides what [`Past::open`] refuses, a plan naming a port
    /// whose state the record does not keep ([`may_start_from`]), a turn the
    /// run has not, and a turn whose files were not kept.
    pub fn open(run: &Path, turn: u32) -> Result<From, String> {
        let past = Past::open(run)?;
        may_start_from(&past.plan).map_err(|e| e.to_string())?;
        let start = start_of_turn(&past.log, turn).map_err(|e| e.to_string())?;
        past.files(&start)?;
        let origin = Origin {
            run: past.log.head(),
            turn,
            start,
        };
        Ok(From { past, origin })
    }

    /// The bus of a run that has a coordinator: its queues must hold what the
    /// run had made and been given by that turn (packet TEAM-STEP).
    pub fn bus(&self, coord: Option<&CoordRun>) -> Result<Option<SpoolEndpoint>, String> {
        let shared = &self.past.log.entries()[..self.origin.start.entry];
        match (self.past.plan.parts().policy.coord.is_some(), coord) {
            (false, None) => Ok(None),
            (true, Some(c)) => c.reopen(shared).map(Some),
            (true, None) => Err(format!(
                "--from {}: it had a coordinator, which must stand where it stood then: om-loop dispatch --from starts the team again",
                self.past.dir.display()
            )),
            (false, Some(_)) => Err(format!(
                "--from {}: it had no coordinator, and --coord-agent gives one",
                self.past.dir.display()
            )),
        }
    }

    /// Puts the turn's files into `out`, the new run's folder, and the files
    /// the run began with beside them. The answer is where those are; they
    /// go when it is dropped.
    pub fn lay_out(&self, out: &Path) -> Result<First, String> {
        self.past.outside(out)?;
        om_private::keep(out)?;
        let (steps, step) = self.past.files(&self.origin.start)?;
        let make = |dir: &Path| {
            fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))
        };
        for (i, (_, name)) in FOLDERS.iter().enumerate() {
            if step.folders[i].is_some() {
                make(&out.join(name))?;
                steps.put_back(step, i, &out.join(name))?;
            }
        }
        let at = out.join(FIRST);
        // Only this makes the name; what a refused start left is not read.
        fs::create_dir(&at).map_err(|e| format!("cannot create {}: {e}", at.display()))?;
        let first = First(at);
        steps.put_back(steps.at(1)?, 0, &first.0)?;
        Ok(first)
    }

    /// Refuses options that do not make the run's own plan.
    pub fn same_plan(&self, plan: &LoopPlan) -> Result<(), String> {
        let (was, now) = (sha256(&self.past.plan.encode()), sha256(&plan.encode()));
        match was == now {
            true => Ok(()),
            false => Err(format!(
                "--from {}: the options and the task given make the plan {now}, and that run's is {was}; a run starts from a turn of another only under the same plan",
                self.past.dir.display()
            )),
        }
    }

    /// Refuses a shell that reaches more or less than the first run's: its
    /// jail, the paths and the variables given to it are not in the plan.
    /// `lines` are this run's of `run.txt`, held to that run's file, which no
    /// chain covers. A variable's value is in neither. A run recorded before
    /// 2026-12-26 does not say where its paths led ([`LEAD`]), and then that
    /// is not asked.
    pub fn same_reach(&self, lines: &str) -> Result<(), String> {
        let of = |l: &&str| REACH.iter().any(|name| l.starts_with(name));
        let facts = run_facts(&self.past.dir).map_err(|e| e.to_string())?;
        let was: Vec<&str> = facts.iter().map(String::as_str).filter(of).collect();
        let led = was.iter().any(|l| l.starts_with(LEAD));
        let asked = |l: &&str| of(l) && (led || !l.starts_with(LEAD));
        let now: Vec<&str> = lines.lines().filter(asked).collect();
        match was == now {
            true => Ok(()),
            false => Err(format!(
                "--from {}: a run starts from a turn of another only with the same shell; that run's was {was:?}, this one's is {now:?}",
                self.past.dir.display()
            )),
        }
    }

    /// The lines `run.txt` has of it.
    pub fn lines(&self) -> String {
        format!(
            "from: run={} turn={} entry={} calls={}\nfrom_files: work and shell-tmp were put back as that turn began; nothing outside them was, and a file that names the old folder's path still does\n",
            self.origin.run, self.origin.turn, self.origin.start.entry, self.origin.start.calls
        )
    }
}

/// A directory that is removed when it is dropped.
pub struct First(pub PathBuf);

impl Drop for First {
    fn drop(&mut self) {
        if let Err(why) = crate::tree::remove(&self.0) {
            eprintln!("om-loop: {} was not removed: {why:?}", self.0.display());
        }
    }
}
