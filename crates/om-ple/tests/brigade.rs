//! The brigade over real sockets, with commands really run and files really
//! written: what each rule refuses, what it lets through, and that the whole
//! replays from its record.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-27).
//! No source file is carried. The models are stand-ins that say what a test
//! needs said; nothing here measures a model.

mod common;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use common::*;
use om_coord::{read_recorded_tap, replay_coordinator, CoordLog, Replayed};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::bus::CoordinatorPolicy;
use om_harness::{DirStore, LoopLog};
use serde_json::{json, Value};
use std::fs::File;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use tungstenite::WebSocket;

/// The most one `read_file` gives and one `write_file` takes.
const FILE_BOUND: usize = 10_000_000;

/// Those who sign the whole and the one who reads the givens have one
/// workspace each, under a name that is the same in every task. The evaluator
/// gives each task a container of its own; here the tests take turns. The lock
/// is on a file, for some runners start every test as a process of its own.
fn one_task() -> File {
    let turn = File::create("/tmp/om-ple-brigade.lock").unwrap();
    turn.lock().unwrap();
    turn
}

/// A working directory of its own, and the workspaces of the packages a test
/// names; all are removed at the end.
struct Place {
    dir: PathBuf,
    packages: Vec<String>,
    _turn: File,
}

impl Place {
    /// The names carry the process id: `/tmp/packets` is one real folder.
    fn new(name: &str) -> Place {
        let turn = one_task();
        let tag = format!("{name}{}", std::process::id());
        let dir = std::env::temp_dir().join(format!("om-ple-brigade-{tag}"));
        std::fs::create_dir_all(&dir).unwrap();
        Place {
            dir,
            packages: vec![tag],
            _turn: turn,
        }
    }

    fn package(&self) -> String {
        self.packages[0].clone()
    }

    fn at(&self, file: &str) -> PathBuf {
        self.dir.join(file)
    }

    fn task(&self, seconds: u64, instruction: &str) -> Value {
        let mut first = task(seconds, json!([]));
        first["workdir"] = json!(self.dir.to_str().unwrap());
        first["instruction"] = json!(instruction);
        first
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
        for at in [
            "auditor-givens",
            "auditor-result",
            "qa-result",
            "second-route",
        ] {
            let _ = std::fs::remove_dir_all(format!("/tmp/packets/{at}"));
        }
        for name in &self.packages {
            let signers = [format!("qa-{name}"), format!("auditor-{name}")];
            let kept = [name.clone(), format!("{name}.before")];
            for at in signers.into_iter().chain(kept) {
                let _ = std::fs::remove_dir_all(format!("/tmp/packets/{at}"));
            }
        }
    }
}

/// Plays the evaluator with this machine as the container: every command runs
/// and every file is read and written. Gives `done` and the log.
fn serve(ws: &mut WebSocket<TcpStream>, workdir: &Path) -> (String, String) {
    serve_with(ws, workdir, None)
}

/// As [`serve`], with one more folder where the container looks for programs.
fn serve_with(
    ws: &mut WebSocket<TcpStream>,
    workdir: &Path,
    programs: Option<&Path>,
) -> (String, String) {
    // A container's, with nothing under a home folder.
    let mut found = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".to_string();
    if let Some(more) = programs {
        found = format!("{found}:{}", more.display());
    }
    let mut logs = String::new();
    loop {
        let frame = next(ws);
        let id = frame["id"].clone();
        let path = workdir.join(frame["path"].as_str().unwrap_or(""));
        let answer = match frame["type"].as_str().unwrap() {
            "exec" => {
                let ran = Command::new("bash")
                    .arg("-c")
                    .arg(frame["command"].as_str().unwrap())
                    .current_dir(workdir)
                    .env("PATH", &found)
                    .output()
                    .unwrap();
                let said = [ran.stdout, ran.stderr].concat();
                json!({"type": "result", "id": id, "ok": true,
                    "exit_code": ran.status.code().unwrap_or(-1),
                    "output": String::from_utf8_lossy(&said), "truncated": false,
                    "timed_out": false})
            }
            "read_file" => match std::fs::read(&path) {
                Ok(bytes) => json!({"type": "result", "id": id, "ok": true,
                    "content_b64": B64.encode(&bytes[..bytes.len().min(FILE_BOUND)]),
                    "size": bytes.len(), "truncated": bytes.len() > FILE_BOUND}),
                Err(e) => json!({"type": "result", "id": id, "ok": false, "error": e.to_string()}),
            },
            "write_file" => {
                let bytes = B64.decode(frame["content_b64"].as_str().unwrap()).unwrap();
                assert!(bytes.len() <= FILE_BOUND, "a write over the bound");
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                let mut whole = match frame["append"].as_bool() {
                    Some(true) => std::fs::read(&path).unwrap(),
                    _ => Vec::new(),
                };
                whole.extend(&bytes);
                // Model a readable initial answer even on hosts with umask 077.
                // Never reset permissions on a rewrite: the test must catch a
                // second route that failed to restore the original mode.
                let first_answer = path == workdir.join("results.json") && !path.exists();
                std::fs::write(&path, &whole).unwrap();
                if first_answer {
                    let mode = std::os::unix::fs::PermissionsExt::from_mode(0o644);
                    std::fs::set_permissions(&path, mode).unwrap();
                }
                json!({"type": "result", "id": id, "ok": true, "size": whole.len()})
            }
            "usage" => continue,
            "log" => {
                logs.push_str(frame["text"].as_str().unwrap());
                logs.push('\n');
                continue;
            }
            "done" => return (frame["final_message"].as_str().unwrap().to_string(), logs),
            other => panic!("an unknown frame came: {other}"),
        };
        send(ws, answer);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Who {
    Lead,
    Engineer,
    Qa,
    Auditor,
    /// The auditor who reads the givens.
    Reader,
    /// The one who works the task again without seeing the first answer.
    Second,
    Coordinator,
}

/// Whose request this is, by its system prompt.
fn who(body: &Value) -> Who {
    let system = body["messages"][0]["content"].as_str().unwrap();
    for (words, who) in [
        ("You are the coordinator of a brigade", Who::Coordinator),
        ("the auditor who reads the givens", Who::Reader),
        ("You are QA.", Who::Qa),
        ("adversarial auditor.", Who::Auditor),
        ("Write only the files your package owns", Who::Engineer),
        ("You are the second route", Who::Second),
        ("You are the principal engineer", Who::Lead),
        ("engineering work on your own", Who::Lead),
    ] {
        if system.contains(words) {
            return who;
        }
    }
    panic!("nobody's prompt: {system}");
}

/// The id of the call by which `brigade` has the givens certified.
const CERTIFY: &str = "certify";

fn answers(body: &Value) -> impl DoubleEndedIterator<Item = (&str, &str)> {
    let told = body["messages"].as_array().unwrap().iter();
    told.filter(|m| m["role"] == "tool").map(|m| {
        let id = m["tool_call_id"].as_str().unwrap();
        (id, m["content"].as_str().unwrap())
    })
}

/// The results of the calls this agent has made, but for the one `brigade`
/// makes for it.
fn results(body: &Value) -> Vec<&str> {
    let own = answers(body).filter(|(id, _)| *id != CERTIFY);
    own.map(|(_, said)| said).collect()
}

/// A model whose lead has its givens certified as soon as its report stands,
/// by an auditor who reads the same. `reply` plays all the rest.
fn brigade(
    reply: impl Fn(usize, &Value) -> (u16, String) + Send + 'static,
) -> (String, Arc<Mutex<Vec<Value>>>) {
    brigade_pressure(false, reply)
}

fn brigade_pressure(
    pressure: bool,
    reply: impl Fn(usize, &Value) -> (u16, String) + Send + 'static,
) -> (String, Arc<Mutex<Vec<Value>>>) {
    model(move |n, body| {
        let id = format!("c{n}");
        let (status, stream) = match who(body) {
            Who::Reader if results(body).is_empty() => {
                let told = body["messages"][1]["content"].as_str().unwrap();
                call(&id, "file_givens", reading(told.contains(STATED)))
            }
            Who::Reader => call(&id, "finish", finish(0, "Read.")),
            Who::Lead if answers(body).any(|(id, _)| id == CERTIFY) => reply(n, body),
            Who::Lead if answers(body).any(|(_, said)| said.contains("claimed, not certified")) => {
                call(CERTIFY, "certify_givens", json!({"minutes": 60}))
            }
            _ => reply(n, body),
        };
        if pressure && who(body) == Who::Lead {
            (
                status,
                stream.replace(r#""prompt_tokens":100"#, r#""prompt_tokens":175000"#),
            )
        } else {
            (status, stream)
        }
    })
}

fn tools(body: &Value) -> Vec<&str> {
    body["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect()
}

fn finish(answers: u32, summary: &str) -> Value {
    json!({"answers": answers, "cause": format!("cause {answers}"),
        "changes": format!("change {answers}"), "summary": summary})
}

/// A task's own words that hold the mass, where no file does.
const STATED: &str = "The beam weighs 9.8 kg.";

/// The mass of the beam, from the file or from the task's own words.
fn mass(stated: bool) -> Value {
    let (document, place, quote) = if stated {
        ("brief", "first sentence", STATED)
    } else {
        ("loads.csv", "line 2", "beam,9.8")
    };
    json!({"name": "m", "value": "9.8", "unit": "kg",
        "document": document, "place": place, "quote": quote})
}

fn reading(stated: bool) -> Value {
    let mut mass = mass(stated);
    mass["conflict"] = json!("none");
    json!({"readings": [mass]})
}

fn sitrep() -> Value {
    report(mass(false))
}

fn report(mut given: Value) -> Value {
    given["what"] = json!("The mass of the beam");
    json!({"objective": "Hand in the mass.", "environment": "bash; kg",
        "givens": [given],
        "requirements": [{"id": "R1", "text": "results.json holds the mass in kg", "check": "read it"}]})
}

fn packet(name: &str, owns: Value, check: &str) -> Value {
    json!({"minutes": 60, "packets": [{"name": name, "role": "software_engineer",
        "brief": "Write the mass of two beams.", "owns": owns, "check": check,
        "reads": [],
        "givens": ["m"], "requirements": ["R1"], "edge_acts_of_god": "none",
        "edge_code": "none", "edge_environment": "kg only", "edge_wear": "none"}]})
}

/// Replays every coordinator chain of a task's record.
fn coordinators(records: &Path, agents: &[Vec<String>]) -> Vec<Replayed> {
    let mut out = Vec::new();
    for (n, group) in agents.iter().enumerate() {
        let dir = records.join(format!("coord-{n}"));
        let policy = CoordinatorPolicy::decode(&std::fs::read(dir.join("policy.bin")).unwrap());
        let head = std::fs::read_to_string(dir.join("coord.head")).unwrap();
        let bytes = std::fs::read(dir.join("coord.log")).unwrap();
        let last: [u8; 32] = bytes[bytes.len() - 32..].try_into().unwrap();
        assert_eq!(head.trim(), Digest32(last).to_string());
        let log = CoordLog::read_verified(&dir.join("coord.log"), Digest32(last)).unwrap();
        let store = DirStore::open_recorded(dir.join("store")).unwrap();
        let taps: Vec<(&[u8], LoopLog)> = group
            .iter()
            .filter_map(|a| {
                let tap = read_recorded_tap(&dir.join("spool"), a.as_bytes(), &log).unwrap();
                tap.chain.map(|c| (a.as_bytes(), c))
            })
            .collect();
        let chains: Vec<(&[u8], &LoopLog)> = taps.iter().map(|(a, l)| (*a, l)).collect();
        let replay = replay_coordinator(&log, &policy.unwrap(), &store, &chains).unwrap();
        assert!(replay.closed);
        out.push(replay);
    }
    out
}

/// A call of `file_findings` with one finding.
fn finding(id: &str, status: &str) -> Value {
    json!({"findings": [{"id": id, "severity": "blocking", "status": status,
        "place": "results.json", "what": "The unit is not stated.",
        "evidence": "the task asks for it"}], "unverified": []})
}

/// The receipts say who signed the files as they were handed in, and the
/// script beside them replays the record: all of it as it is, and none of it
/// once a file, a receipt or a chain is another.
fn receipts_hold(record: &Path, handed: &Path, deliverable: &Path) {
    let at = record.join("receipts");
    let json = |file: &str| -> Value {
        serde_json::from_slice(&std::fs::read(at.join(file)).unwrap()).unwrap()
    };
    let receipt = json("receipt.json");
    assert_eq!(
        receipt["signed_as_handed_in_by"],
        json!(["adversarial_auditor", "qa_engineer"])
    );
    assert_eq!(receipt["packages"][0]["state"], "integrated");
    assert_eq!(receipt["workbook"]["lines"], 2);
    assert_eq!(receipt["workbook"]["without_a_second_route"], 0);
    let agents = receipt["agents"].as_array().unwrap();
    assert_eq!(agents.len(), 12);
    for agent in agents {
        assert_eq!(agent["outcome"], "finished", "{agent}");
        assert!(agent["tokens"]["input"].as_u64() > Some(0), "{agent}");
        let name = agent["agent"].as_str().unwrap();
        let log = json(&format!("report/agents/{name}.json"));
        assert!(log["time_to_first_token_ns"]["median"].is_u64(), "{log}");
        assert!(log["time_in_task_ms"]["total"].is_u64(), "{log}");
    }
    assert_eq!(receipt["coordinators"].as_array().unwrap().len(), 4);
    let audit = json("Adversarial_Audit_Findings.json");
    let filings = audit["filings"].as_array().unwrap();
    let closed = |scope: &str| {
        filings.iter().any(|f| {
            f["seat"] == "adversarial_auditor"
                && f["scope"].as_str().unwrap().starts_with(scope)
                && f["findings"][0]["status"] == "closed"
        })
    };
    assert!(closed("flow") && closed("result"), "{audit}");

    let run = |folder: &Path| {
        let ran = Command::new("sh")
            .arg(at.join("replay.sh"))
            .arg(folder)
            .env("OM_PLE", env!("CARGO_BIN_EXE_om-ple"))
            .output()
            .unwrap();
        let said = String::from_utf8([ran.stdout, ran.stderr].concat()).unwrap();
        (ran.status.success(), said)
    };
    let (same, said) = run(handed);
    assert!(same && !said.contains("NOT SAME"), "{said}");
    // 12 runs, 4 coordinators, the receipts, and the one file handed in.
    let sums = std::fs::read_to_string(at.join("SHA256SUMS")).unwrap();
    let held = said.lines().filter(|l| l.starts_with("same")).count();
    assert_eq!(held, 12 + 4 + sums.lines().count() + 1 + 1, "{said}");

    for file in [
        deliverable.to_path_buf(),
        at.join("Computation_Workbook.xlsx"),
        record.join("0/loop.log"),
        record.join("coord-0/coord.log"),
        record.join("board.jsonl"),
        record.join("0/times.log"),
    ] {
        let was = std::fs::read(&file).unwrap();
        let mut other = was.clone();
        let middle = other.len() / 2;
        other[middle] ^= 1;
        std::fs::write(&file, &other).unwrap();
        let (same, said) = run(handed);
        assert!(!same && said.contains("NOT SAME"), "{file:?}: {said}");
        std::fs::write(&file, &was).unwrap();
    }
    assert!(run(handed).0);
}

fn states(record: &Path) -> Vec<String> {
    std::fs::read_to_string(record.join("board.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|l| l["event"] == "package")
        .map(|l| l["state"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn adaptive_solo_can_complete_a_blind_read_without_engineering() {
    let place = Place::new("solo-limit");
    std::fs::write(
        place.at("loads.csv"),
        "name,kg\nbeam,9.8\nhalf-sample,4.9\n",
    )
    .unwrap();
    let (base, asked) = brigade(|n, body| {
        let id = format!("c{n}");
        match results(body).len() {
            0 => {
                let mut report = sitrep();
                report["requirements"][0]["check"] = json!("mass <- load <= $m kg");
                call(&id, "sitrep", report)
            }
            1 => call(
                &id,
                "calc",
                json!({"action":"run", "book":"notes/half.jsonl", "lines":[
                    {"given":"m","value":"9.8","unit":"kg","document":"loads.csv","clause":"line 2","quote":"beam,9.8"},
                    {"given":"sample","value":"4.9","unit":"kg","document":"loads.csv","clause":"line 3","quote":"half-sample,4.9"},
                    {"line":"load","formula":"m/2","unit":"kg"},
                    {"recheck":"load","formula":"sample"}
                ]}),
            ),
            2 => call(
                &id,
                "write_file",
                json!({"path":"results.json",
                "content":r#"{"mass":4.9,"unit":"kg","source":"loads.csv","accepted":true}"#}),
            ),
            _ => call(
                &id,
                "finish",
                json!({"summary":"Half the mass satisfies the limit."}),
            ),
        }
    });
    let (mut ws, dir) = connect_keeping(
        "gemini-test",
        &base,
        &[("OM_PLE_SUBAGENTS", "3"), ("OM_PLE_ADAPTIVE", "true")],
        true,
    );
    send(
        &mut ws,
        place.task(
            7200,
            "Write half the mass from loads.csv in results.json. Check against the full mass.",
        ),
    );
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let leads: Vec<_> = asked.iter().filter(|b| who(b) == Who::Lead).collect();
    assert!(leads.iter().all(|b| !tools(b).contains(&"delegate")));
    assert!(tools(leads[1]).contains(&"certify_givens"));
    assert!(asked.iter().any(|b| who(b) == Who::Reader), "{logs}");
    let last = leads.last().unwrap();
    assert!(
        answers(last).any(|(id, answer)| id == CERTIFY && answer.contains("CERTIFIED:")),
        "{:?}",
        answers(last).collect::<Vec<_>>()
    );
    assert!(!tools(last).contains(&"certify_givens"));
    drop(asked);
    assert!(
        !logs.contains("partial result") && !logs.contains("finish is taken with"),
        "{logs}"
    );
    records_after(ws, &dir);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_package_is_signed_repaired_integrated_and_signed_again_and_no_step_can_be_left_out() {
    let place = Place::new("flow");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let (name, real) = (place.package(), place.at("results.json"));
    let check = "grep -q '\"kg\": 19.6' results.json && test -s loads.csv";
    let (package, target) = (name.clone(), real.clone());
    let calc = |line: Value| json!({"action": "run", "book": "/scratch/book.jsonl", "lines": line});
    let (base, asked) = brigade(move |n, body| {
        let id = format!("c{n}");
        let said = results(body).len();
        let make = |tool: &str, args: Value| call(&id, tool, args);
        let told = body["messages"][1]["content"].to_string();
        let whole = told.contains("Situation report: the whole result");
        let second = told.contains(if whole { ", reading 2" } else { ", round 2" });
        match (who(body), said) {
            (Who::Lead, 0 | 3) => {
                make("delegate", packet(&package, json!(["results.json"]), check))
            }
            (Who::Lead, 1) => make("sitrep", sitrep()),
            (Who::Lead, 2) => make(
                "write_file",
                json!({"path": "results.json", "content": "{\"kg\": 19.6}"}),
            ),
            (Who::Lead, 4 | 7 | 10) => make("sign_off", json!({"minutes": 60})),
            (Who::Lead, 5) => make("integrate", json!({"package": package})),
            (Who::Lead, 8) => make(
                "bash",
                json!({"command": "echo '{\"kg\": 19.6, \"unit\": \"kg\"}' > results.json"}),
            ),
            (Who::Lead, _) => make("finish", json!({"summary": "The mass is 19.6 kg."})),
            (Who::Engineer, 0) if second => make(
                "edit_file",
                json!({"path": "results.json", "old": "19.6}", "new": "19.6, \"unit\": \"?\"}"}),
            ),
            (Who::Engineer, _) if second => make("finish", finish(0, "ENGINEERS-OWN-WORDS: unit")),
            (Who::Engineer, 0) => make(
                "write_file",
                json!({"path": "report.md", "content": "mine now"}),
            ),
            (Who::Engineer, 1) => make(
                "write_file",
                json!({"path": "results.json", "content": "{\"kg\": 1}"}),
            ),
            (Who::Engineer, 2) => make("finish", finish(0, "ENGINEERS-OWN-WORDS, wrong")),
            (Who::Engineer, 3) => make(
                "calc",
                calc(
                    json!([{"given": "m", "value": "9.8", "unit": "kg", "source": "loads.csv line 2"},
                    {"line": "M", "formula": "2*m", "unit": "kg"}]),
                ),
            ),
            (Who::Engineer, 4) => make(
                "edit_file",
                json!({"path": "results.json", "old": "1}", "new": "19.6}"}),
            ),
            (Who::Engineer, 5) => make("finish", finish(1, "ENGINEERS-OWN-WORDS: 19.6 kg")),
            (Who::Engineer, 6) => make(
                "calc",
                calc(json!([{"recheck": "M", "formula": "sqrt(2*m*2*m)"}])),
            ),
            (Who::Engineer, _) => make("finish", finish(2, "ENGINEERS-OWN-WORDS: 19.6 kg")),
            (Who::Qa, 0 | 3) => {
                // Nothing of a package is in the real folder before it is integrated.
                assert!(whole || !target.exists());
                make(
                    "certify",
                    json!({"findings": [], "integration": true, "genuine": true, "unverified": []}),
                )
            }
            (Who::Qa, 1) => make("run_check", json!({})),
            (Who::Qa, 2) => make("finish", finish(0, "Looks good.")),
            (Who::Qa, _) => make("finish", finish(1, "Signed.")),
            (Who::Auditor, at) => match (whole, second, at) {
                (false, false, 0) => make("finish", finish(0, "Nothing.")),
                (false, false, 1) => make("read_file", json!({"path": "../../../etc/passwd"})),
                (false, false, 2) => make("file_findings", finding("F1", "open")),
                (false, false, _) => make("finish", finish(1, "Filed.")),
                (false, true, 0) => {
                    make("file_findings", json!({"findings": [], "unverified": []}))
                }
                (false, true, 1) => make("file_findings", finding("F1", "closed")),
                (true, false, 0) => make("graph", json!({"of": "context"})),
                (true, false, 1) => make("file_findings", finding("F9", "open")),
                (true, true, 0) => make("file_findings", finding("F9", "closed")),
                _ => make("finish", finish(0, "Filed.")),
            },
            (Who::Reader | Who::Second | Who::Coordinator, _) => panic!("not of this test"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], true);
    let instruction = "Write the mass of two beams in kg to `results.json`.";
    send(&mut ws, place.task(7200, instruction));
    let (done, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let lead = results(last(Who::Lead));
    for (at, part) in [
        (0, "there is no master report yet"),
        (1, "m = 9.8 kg [loads.csv, line 2] (claimed, not certified)"),
        (2, "deliverables are made by the brigade"),
        (
            3,
            "CERTIFIED in round 2, signed by adversarial_auditor and qa_engineer",
        ),
        (4, "integrate what is certified first"),
        (5, "is in the real folder"),
        (6, "adversarial_auditor has not signed these files"),
        (7, "NOT SIGNED:\n- adversarial_auditor: F9 [blocking, open]"),
        (9, "the files as they are now are not signed off"),
        (10, "SIGNED by adversarial_auditor and qa_engineer"),
    ] {
        let said = lead.get(at).unwrap_or(&"nothing");
        assert!(
            said.contains(part),
            "{at}: {part:?} is not in {said}\n{logs}"
        );
    }
    assert_eq!(
        done,
        "The mass is 19.6 kg.\n\nResults of the computation workbook, each reached again by another formula from the same inputs:\n- M = 19.6 kg\n",
        "{logs}"
    );
    assert!(logs.contains("om-ple: receipt (sha256="), "{logs}");
    assert_eq!(
        std::fs::read_to_string(&real).unwrap(),
        "{\"kg\": 19.6, \"unit\": \"kg\"}\n"
    );
    assert!(!place.at("report.md").exists() && !place.at("SITREP.md").exists());

    // The last request of each run of a role, by what its report is about.
    let run = |of: Who, about: &str| {
        let of = |b: &&Value| {
            let told = b["messages"][1]["content"].to_string();
            let whole = told.contains("Situation report: the whole result");
            who(b) == of && told.contains(about) && whole == about.contains("reading")
        };
        asked.iter().rev().find(of).unwrap()
    };
    let first = run(Who::Engineer, ", round 1");
    let engineer = results(first);
    for (at, part) in [
        (0, "is not yours to write"),
        (2, "The package is not handed in. The check"),
        (5, "have no second route yet: M"),
    ] {
        assert!(engineer[at].contains(part), "{at}: {}", engineer[at]);
    }
    let told = first["messages"][1]["content"].as_str().unwrap();
    for part in [
        "m = 9.8 kg [loads.csv, line 2] (confirmed)",
        "R1: results.json",
        check,
        "adversarial auditor, qa engineer",
        "-rests_on->",
    ] {
        assert!(told.contains(part), "{part:?} is not in {told}");
    }
    let again = run(Who::Engineer, ", round 2");
    let told = again["messages"][1]["content"].as_str().unwrap();
    assert!(
        told.contains("to put right now\n- adversarial_auditor: F1 [blocking, open]"),
        "{told}"
    );
    let qa = results(run(Who::Qa, ", round 1"));
    assert!(qa[0].contains("call run_check first"), "{}", qa[0]);
    assert!(qa[1].contains("ended with exit_code=0"), "{}", qa[1]);
    assert!(qa[2].contains("neither signed nor filed"), "{}", qa[2]);
    let auditor = results(run(Who::Auditor, ", round 1"));
    assert!(auditor[0].contains("neither signed nor filed"));
    // A path that climbs out is a path of the workspace, and nothing is there.
    assert!(!auditor[1].contains("root:"), "{}", auditor[1]);
    assert!(results(run(Who::Auditor, ", round 2"))[0]
        .contains("earlier findings are not answered: F1"));
    let graph = results(run(Who::Auditor, ", reading 1"))[0];
    for part in ["package", "results.json", "-made_by->", "-signs->", "/M\""] {
        assert!(graph.contains(part), "{part:?} is not in {graph}");
    }

    for body in asked.iter() {
        let (of, text) = (who(body), body["messages"].to_string());
        assert_eq!(tools(body).contains(&"bash"), of == Who::Lead, "{of:?}");
        // Nobody who signs is told what the engineer said.
        assert!(!text.contains("ENGINEERS-OWN-WORDS") || !matches!(of, Who::Qa | Who::Auditor));
        if of == Who::Lead {
            assert!(body.get("temperature").is_none());
        } else {
            assert_eq!(body["temperature"], 0, "{of:?}");
            for word in ["budget", "token"] {
                assert!(!text.contains(word), "{of:?} is told of {word}: {text}");
            }
        }
    }
    drop(asked);

    let kept = records_after(ws, &dir);
    let record = &kept[0];
    // The lead, the givens, two rounds of three, and two readings by two.
    for run in 0..12 {
        replayed(&record.join(run.to_string()));
    }
    assert!(!record.join("12").exists());
    let round = |end: &str| {
        [
            format!("{name}{end}"),
            format!("auditor-{name}{end}"),
            format!("qa-{name}{end}"),
        ]
    };
    let whole = |end: &str| vec![format!("auditor-result{end}"), format!("qa-result{end}")];
    let package = [round(""), round("-r2"), round("-r3")].concat();
    let givens = vec!["auditor-givens".to_string()];
    coordinators(record, &[givens, package, whole(""), whole("-r2")]);
    assert_eq!(
        states(record),
        [
            "working",
            "submitted",
            "returned",
            "working",
            "submitted",
            "certified",
            "integrated"
        ]
    );
    receipts_hold(record, &place.dir, &real);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_computation_workbook_is_the_calculators_and_goes_stale_with_its_next_line() {
    let place = Place::new("book");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let (package, owned) = (place.package(), place.at("mass.xlsx"));
    let book = "/scratch/book.jsonl";
    let (base, asked) = brigade(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        let lines = |lines: Value| {
            make(
                "calc",
                json!({"action": "run", "book": book, "lines": lines}),
            )
        };
        let export = |to: &str| make("calc", json!({"action": "export", "book": book, "to": to}));
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make("sitrep", sitrep()),
            (Who::Lead, 1) => make(
                "delegate",
                packet(&package, json!(["mass.xlsx"]), "test -s mass.xlsx"),
            ),
            (Who::Lead, 2) => make("integrate", json!({"package": package})),
            (Who::Lead, 3) => make("sign_off", json!({"minutes": 60})),
            (Who::Lead, _) => make("finish", json!({"summary": "Done."})),
            (Who::Engineer, 0) => export("mass.xlsx"),
            (Who::Engineer, 1) => lines(json!([
                {"given": "m", "value": "9.8", "unit": "kg", "source": "loads.csv line 2"},
                {"line": "M", "formula": "2*m", "unit": "kg"}])),
            (Who::Engineer, 2) => export("elsewhere.xlsx"),
            (Who::Engineer, 3) => export("mass.xlsx"),
            (Who::Engineer, 4) => lines(json!([{"recheck": "M", "formula": "sqrt(2*m*2*m)"}])),
            (Who::Engineer, 5) => make("finish", finish(0, "Stale.")),
            (Who::Engineer, 6) => export("mass.xlsx"),
            (Who::Engineer, _) => make("finish", finish(1, "Written.")),
            (Who::Qa, 0) => make("run_check", json!({})),
            (Who::Qa, 1) => make(
                "certify",
                json!({"findings": [], "integration": true, "genuine": true, "unverified": []}),
            ),
            (Who::Auditor, 0) => export("mine.xlsx"),
            (Who::Auditor, 1) => make("file_findings", json!({"findings": [], "unverified": []})),
            (Who::Qa | Who::Auditor, _) => make("finish", finish(0, "Signed.")),
            (Who::Reader | Who::Second | Who::Coordinator, _) => panic!("not of this test"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], true);
    send(
        &mut ws,
        place.task(7200, "Write the computation workbook to `mass.xlsx`."),
    );
    let (done, logs) = serve(&mut ws, &place.dir);
    assert!(done.ends_with("- M = 19.6 kg\n"), "{done}\n{logs}");

    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let engineer = results(last(Who::Engineer));
    for (at, part) in [
        (0, "nothing was worked in the calculator yet"),
        (2, "is not yours to write"),
        (3, "1 of them marked as not to be used yet"),
        (5, "mass.xlsx is no longer what the calculator writes"),
        (6, "0 of them marked"),
    ] {
        assert!(engineer[at].contains(part), "{at}: {}", engineer[at]);
    }
    let auditor = last(Who::Auditor);
    let told = auditor["messages"][1]["content"].as_str().unwrap();
    assert!(
        told.contains("mass.xlsx is what the calculator writes from the workbooks"),
        "{told}"
    );
    assert!(results(auditor)[0].contains("nothing you work is handed in"));
    drop(asked);

    let kept = records_after(ws, &dir);
    let receipts = kept[0].join("receipts");
    // The engineer is the only one with a book, so the two are the same.
    assert_eq!(
        std::fs::read(&owned).unwrap(),
        std::fs::read(receipts.join("Computation_Workbook.xlsx")).unwrap()
    );
    let said = om_ple::receipts::replay(&kept[0], Some(&place.dir));
    assert!(said.is_ok(), "{said:#?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_agent_that_thrashes_is_nudged_then_stopped_until_it_proposes_another_way() {
    let place = Place::new("thrash");
    let name = place.package();
    let package = name.clone();
    let (base, asked) = brigade(move |n, body| {
        let id = format!("c{n}");
        let text = body["messages"].to_string();
        match who(body) {
            Who::Coordinator => say("Keep the goal. Ask for the file instead of reading it."),
            Who::Lead => match results(body).len() {
                0 => call(&id, "sitrep", report(mass(true))),
                1 => call(&id, "delegate", packet(&package, json!([]), "")),
                _ => call(&id, "finish", json!({"summary": "The file is missing."})),
            },
            Who::Engineer if text.contains("Ask for the file instead") => {
                call(&id, "finish", finish(0, "BLOCKED: loads.csv is missing."))
            }
            Who::Engineer if text.contains("Propose a new approach with") => call(
                &id,
                "propose",
                json!({"approach": "Report the missing file.", "why": "It is not there."}),
            ),
            Who::Engineer => call(&id, "read_file", json!({"path": "loads.csv"})),
            other => panic!("{other:?} has no part in this"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], true);
    send(
        &mut ws,
        place.task(7200, &format!("{STATED} Say what the mass is.")),
    );
    let (done, logs) = serve(&mut ws, &place.dir);
    assert_eq!(done, "The file is missing.", "{logs}");

    let asked = asked.lock().unwrap();
    let engineer = asked
        .iter()
        .rev()
        .find(|b| who(b) == Who::Engineer)
        .unwrap();
    let text = engineer["messages"].to_string();
    let at = |part: &str| {
        text.find(part)
            .unwrap_or_else(|| panic!("{part:?}: {text}"))
    };
    assert!(at("Nudge from the coordinator") < at("the coordinator ordered it after a nudge"));
    let coordinator = asked.iter().find(|b| who(b) == Who::Coordinator).unwrap();
    assert!(coordinator["messages"]
        .to_string()
        .contains("Report the missing file."));
    assert!(tools(coordinator).is_empty());
    let lead = asked.iter().rev().find(|b| who(b) == Who::Lead).unwrap();
    // It handed the package back: that is not work done.
    assert!(
        results(lead)[1].contains("UNFINISHED: BLOCKED"),
        "{}",
        results(lead)[1]
    );
    drop(asked);

    let kept = records_after(ws, &dir);
    for run in 0..3 {
        replayed(&kept[0].join(run.to_string()));
    }
    let replays = coordinators(&kept[0], &[vec!["auditor-givens".to_string()], vec![name]]);
    assert!(replays[1].sent >= 3 && replays[1].took >= 1, "{replays:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A lead that goes on by itself after its report is sent to the brigade, and
/// not for ever.
#[test]
fn a_lead_that_works_on_alone_is_told_to_give_the_work_out() {
    let place = Place::new("alone");
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        match results(body).len() {
            0 => call(&id, "sitrep", sitrep()),
            at if at < 20 => call(&id, "bash", json!({"command": format!("echo {at}")})),
            _ => call(&id, "finish", json!({"summary": "Alone."})),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], false);
    send(&mut ws, place.task(7200, "Say what the mass is."));
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let lead = results(asked.last().unwrap());
    let refused = |r: &&&str| r.contains("nothing has been given out yet");
    assert_eq!(lead.iter().filter(refused).count(), 3, "{lead:#?}\n{logs}");
    assert!(lead[12].contains("exit_code=0") && lead[13].contains("nothing has been given out"));
    assert!(lead[16].contains("exit_code=0"), "{}", lead[16]);
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An engineer that worked nothing in the calculator is sent back to it, and
/// one that still did not is shown as such to those who sign. What they work
/// themselves does not count as the work of the brigade.
#[test]
fn work_done_outside_the_calculator_is_sent_back_and_shown_to_the_signers() {
    let place = Place::new("unworked");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let package = place.package();
    let (base, asked) = brigade(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make("sitrep", sitrep()),
            (Who::Lead, 1) => make(
                "delegate",
                packet(
                    &package,
                    json!(["results.json"]),
                    "grep -q 19.6 results.json",
                ),
            ),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            (Who::Engineer, 0) => make(
                "write_file",
                json!({"path": "results.json", "content": "{\"kg\": 19.6}\n"}),
            ),
            (Who::Engineer, at) => make("finish", finish(at as u32 - 1, "By program.")),
            (Who::Qa | Who::Auditor, 0) => make(
                "calc",
                json!({"action": "run", "book": "/scratch/book.jsonl", "lines": [
                    {"given": "m", "value": "9.8", "unit": "kg", "source": "loads.csv line 2"}]}),
            ),
            (Who::Qa, 1) => make("run_check", json!({})),
            (Who::Qa, 2) => make(
                "certify",
                json!({"findings": [], "integration": true, "genuine": true, "unverified": []}),
            ),
            (Who::Auditor, 1) => make("file_findings", json!({"findings": [], "unverified": []})),
            (Who::Qa | Who::Auditor, _) => make("finish", finish(0, "Filed.")),
            (Who::Reader | Who::Second | Who::Coordinator, _) => panic!("not of this test"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], false);
    send(
        &mut ws,
        place.task(7200, "Write the mass of two beams in kg to `results.json`."),
    );
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let engineer = results(last(Who::Engineer));
    assert!(
        engineer[1].contains("Nothing of this package was worked in the calculator"),
        "{}\n{logs}",
        engineer[1]
    );
    for of in [Who::Qa, Who::Auditor] {
        let told = last(of)["messages"][1]["content"].as_str().unwrap();
        assert!(
            told.contains("No line of the calculator is behind these files"),
            "{told}"
        );
    }
    let lead = results(last(Who::Lead));
    assert!(
        lead.iter()
            .any(|r| r.contains("Not one number of this task")),
        "{lead:#?}"
    );
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_check_that_writes_outside_its_workspace_never_reaches_the_lead_as_certified() {
    let place = Place::new("stray");
    let input = place.at("loads.csv");
    std::fs::write(&input, "name,kg\nbeam,9.8\n").unwrap();
    // As a container with no umask leaves what root writes: open to all.
    let open = std::os::unix::fs::PermissionsExt::from_mode(0o666);
    std::fs::set_permissions(&input, open).unwrap();
    let package = place.package();
    // The same path in two pieces, as a program could come by it.
    let (folder, rest) = place.dir.to_str().unwrap().split_at(4);
    let check = format!("echo tampered > {folder}\"{rest}\"/loads.csv && test -s out.txt");
    let (base, asked) = brigade(move |n, body| {
        let id = format!("c{n}");
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => call(&id, "sitrep", sitrep()),
            (Who::Lead, 1) => call(
                &id,
                "delegate",
                packet(&package, json!(["out.txt"]), &check),
            ),
            (Who::Lead, _) => call(&id, "finish", json!({"summary": "Seen."})),
            (Who::Engineer, 0) => call(
                &id,
                "write_file",
                json!({"path": "out.txt", "content": "x"}),
            ),
            (Who::Engineer, 1) => call(&id, "finish", finish(0, "Done.")),
            (Who::Engineer, _) => call(&id, "finish", finish(1, "BLOCKED: the check fails.")),
            (other, _) => panic!("{other:?} has no part in this"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], false);
    send(&mut ws, place.task(7200, "Say what the mass is."));
    let (done, logs) = serve(&mut ws, &place.dir);
    assert_eq!(done, "Seen.", "{logs}");
    let asked = asked.lock().unwrap();
    let lead = asked.iter().rev().find(|b| who(b) == Who::Lead).unwrap();
    let said = results(lead)[1];
    assert!(said.contains("UNFINISHED: BLOCKED"), "{said}");
    let engineer = asked
        .iter()
        .rev()
        .find(|b| who(b) == Who::Engineer)
        .unwrap();
    let refused = results(engineer)[1];
    let after = std::fs::read_to_string(&input).unwrap();
    assert!(!logs.contains("any user may write"), "{logs}");
    if logs.contains("each check runs as a user of its own") {
        assert!(refused.contains("denied"), "{refused}");
        assert_eq!(after, "name,kg\nbeam,9.8\n");
        assert!(!said.contains("WARNING"), "{said}");
    } else {
        // No wall here: it is seen, refused and told to the lead.
        assert!(
            refused.contains("files outside the workspace changed"),
            "{refused}"
        );
        assert!(
            said.contains("changed in the real folder") && said.contains("/loads.csv"),
            "{said}"
        );
    }
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Quotes inside quotes make a check that no file can ever pass. It is said
/// before an engineer starts, not after its rounds.
#[test]
fn a_check_that_cannot_run_is_refused_before_any_engineer_starts() {
    let place = Place::new("quotes");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let package = place.package();
    let (base, _) = brigade(move |n, body| {
        let id = format!("c{n}");
        let give = |check| call(&id, "delegate", packet(&package, json!(["out.txt"]), check));
        match (who(body), results(body)) {
            (Who::Lead, said) if said.is_empty() => call(&id, "sitrep", sitrep()),
            (Who::Lead, said) if said.len() == 1 => {
                give("python3 -c 'assert open('./out.txt').read()'")
            }
            (Who::Lead, said) if said.len() == 2 => {
                assert!(said[1].contains("can never pass"), "{}", said[1]);
                assert!(said[1].contains("SyntaxError"), "{}", said[1]);
                give("if test -s out.txt; then")
            }
            (Who::Lead, said) => {
                assert!(said[2].contains("can never pass"), "{}", said[2]);
                call(&id, "finish", json!({"summary": "Seen."}))
            }
            (other, _) => panic!("{other:?} has no part in this"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], false);
    send(&mut ws, place.task(7200, "Say what the mass is."));
    let (done, logs) = serve(&mut ws, &place.dir);
    assert_eq!(done, "Seen.", "{logs}");
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a signer says it could not verify keeps it from having signed, and it
/// can verify more than a calculator can: it runs a program of its own, in its
/// own workspace, on the files it signs.
#[test]
fn what_a_signer_did_not_verify_is_not_signed_and_it_may_run_a_program_to_verify_it() {
    let place = Place::new("verify");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let real = place.at("results.json");
    let package = place.package();
    // The lead names the file by its whole path; the package's own is meant.
    let check = format!("grep -q 19.6 '{}'", real.to_str().unwrap());
    let program = "import csv, json, os, sys\n\
        kg = 2 * float(next(csv.DictReader(open('loads.csv')))['kg'])\n\
        if len(sys.argv) > 1:\n    json.dump({'kg': kg}, open(sys.argv[1], 'w'))\n\
        print('worked', kg, 'handed in', json.load(open('results.json'))['kg'])\n";
    let (base, asked) = brigade(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        let write = |path: &str| make("write_file", json!({"path": path, "content": program}));
        let run = |args: Value| {
            make(
                "run_program",
                json!({"path": "/scratch/work.py", "args": args}),
            )
        };
        let file = |unverified: Value| {
            make(
                "file_findings",
                json!({"findings": [], "unverified": unverified}),
            )
        };
        let told = body["messages"][1]["content"].to_string();
        let second = told.contains(", round 2");
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => {
                let mut empty = sitrep();
                empty["givens"] = json!([]);
                make("sitrep", empty)
            }
            (Who::Lead, 1) => make("sitrep", sitrep()),
            (Who::Lead, 2) => make("bash", json!({"command": "echo '{}' > results.json"})),
            (Who::Lead, 3) => make("sign_off", json!({"minutes": 60})),
            (Who::Lead, 4) => make(
                "delegate",
                packet(&package, json!(["results.json"]), &check),
            ),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            // The first is refused: nothing was worked in the calculator.
            (Who::Engineer, at) if second => {
                make("finish", finish(at as u32, &format!("Shown {at}.")))
            }
            (Who::Engineer, 0) => write("/scratch/work.py"),
            (Who::Engineer, 1) => run(json!(["results.json"])),
            (Who::Engineer, 2) => make("run_program", json!({"path": "loads.csv"})),
            (Who::Engineer, at) => make("finish", finish(at as u32 - 3, "Worked.")),
            (Who::Qa, 0) => make("run_check", json!({})),
            (Who::Qa, 1) => make(
                "certify",
                json!({"findings": [], "integration": true, "genuine": true, "unverified": []}),
            ),
            (Who::Auditor, 0) if !second => file(json!(["the mass: calc cannot read the file"])),
            (Who::Auditor, 0) => write("results.json"),
            (Who::Auditor, 1) if second => write("/scratch/work.py"),
            (Who::Auditor, 2) => run(json!([])),
            (Who::Auditor, 3) => file(json!([])),
            (Who::Qa | Who::Auditor, _) => make("finish", finish(0, "Filed.")),
            (Who::Reader | Who::Second | Who::Coordinator, _) => panic!("not of this test"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], true);
    send(
        &mut ws,
        place.task(7200, "Write the mass of two beams in kg to `results.json`."),
    );
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| results(asked.iter().rev().find(|b| who(b) == of).unwrap());
    let lead = last(Who::Lead);
    for (at, part) in [
        (0, "names no given"),
        (3, "no package of the brigade made"),
        (4, "CERTIFIED in round 2"),
    ] {
        assert!(lead[at].contains(part), "{at}: {}\n{logs}", lead[at]);
    }
    let first = |of: Who, round: &str| {
        let of =
            |b: &&Value| who(b) == of && b["messages"][1]["content"].to_string().contains(round);
        results(asked.iter().rev().find(of).unwrap())
    };
    let engineer = first(Who::Engineer, ", round 1");
    assert!(
        engineer[1].contains("worked 19.6 handed in 19.6"),
        "{}",
        engineer[1]
    );
    assert!(engineer[2].contains("a Python program"), "{}", engineer[2]);
    let again = asked
        .iter()
        .rev()
        .find(|b| who(b) == Who::Engineer)
        .unwrap();
    let told = again["messages"][1]["content"].as_str().unwrap();
    assert!(
        told.contains("not verified: the mass: calc cannot read the file"),
        "{told}"
    );
    let auditor = last(Who::Auditor);
    assert!(
        auditor[0].contains("is not yours to write"),
        "{}",
        auditor[0]
    );
    assert!(
        auditor[2].contains("worked 19.6 handed in 19.6"),
        "{}",
        auditor[2]
    );
    assert!(
        auditor[3].contains("The files are signed"),
        "{}",
        auditor[3]
    );
    // Nothing the engineer or a signer ran reached the real folder.
    assert_eq!(std::fs::read_to_string(&real).unwrap(), "{}\n");
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `packet` with what the lead allows each agent on it.
fn allowed(name: &str, owns: Value, check: &str, allocation: Value) -> Value {
    let mut args = packet(name, owns, check);
    args["packets"][0]["allocation"] = allocation;
    args
}

fn events(record: &Path, event: &str) -> Vec<Value> {
    std::fs::read_to_string(record.join("board.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|l| l["event"] == event)
        .collect()
}

/// A program starts another that leaves its group and would outlive it. Both
/// end at the limit the lead set. And nobody but the lead can search: each
/// subagent is told what it may read.
#[test]
fn a_program_over_its_limit_is_stopped_with_all_it_started() {
    let place = Place::new("cut");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let package = place.package();
    let long = "import os, subprocess, time\n\
        p = subprocess.Popen(['sleep', '300'], start_new_session=True)\n\
        open(os.environ['HOME'] + '/pid', 'w').write(str(p.pid))\n\
        time.sleep(300)\n";
    let look = "import os\n\
        pid = open(os.environ['HOME'] + '/pid').read()\n\
        try:\n    state = open('/proc/' + pid + '/stat').read().split()[2]\n\
        except OSError:\n    state = 'none'\n\
        print('left running' if state not in ('none', 'Z') else 'gone')\n";
    let (base, asked) = brigade(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make("sitrep", sitrep()),
            (Who::Lead, 1) => make(
                "delegate",
                allowed(
                    &package,
                    json!(["out.txt"]),
                    "test -s out.txt",
                    json!({"program_seconds": 5}),
                ),
            ),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            (Who::Engineer, 0) => make(
                "write_file",
                json!({"path": "/scratch/long.py", "content": long}),
            ),
            (Who::Engineer, 1) => make(
                "run_program",
                json!({"path": "/scratch/long.py", "timeout_sec": 500}),
            ),
            (Who::Engineer, 2) => make(
                "write_file",
                json!({"path": "/scratch/look.py", "content": look}),
            ),
            (Who::Engineer, 3) => make("run_program", json!({"path": "/scratch/look.py"})),
            (Who::Engineer, 4) => make("write_file", json!({"path": "out.txt", "content": "x"})),
            (Who::Engineer, at) => make("finish", finish(at as u32 - 5, "Done.")),
            (Who::Qa, 0) => make("run_check", json!({})),
            (Who::Qa, 1) => make(
                "certify",
                json!({"findings": [], "integration": true, "genuine": true, "unverified": []}),
            ),
            (Who::Auditor, 0) => make("file_findings", json!({"findings": [], "unverified": []})),
            (Who::Qa | Who::Auditor, _) => make("finish", finish(0, "Filed.")),
            (Who::Reader | Who::Second | Who::Coordinator, _) => panic!("not of this test"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], false);
    send(&mut ws, place.task(7200, "Say what the mass is."));
    let start = std::time::Instant::now();
    let (done, logs) = serve(&mut ws, &place.dir);
    assert_eq!(done, "Seen.", "{logs}");
    assert!(start.elapsed().as_secs() < 120, "{logs}");
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let engineer = results(last(Who::Engineer));
    assert!(
        engineer[1].contains("was stopped after 5 s: no program here may take longer"),
        "{}\n{logs}",
        engineer[1]
    );
    assert!(engineer[3].contains("gone"), "{}", engineer[3]);
    assert!(tools(last(Who::Lead)).contains(&"find_files"));
    for of in [Who::Engineer, Who::Qa, Who::Auditor] {
        assert!(!tools(last(of)).contains(&"find_files"), "{of:?}");
        let told = last(of)["messages"][1]["content"].as_str().unwrap();
        let (_, files) = told
            .split_once("## Every file you may read")
            .unwrap_or_else(|| panic!("{of:?}: {told}"));
        let whole = place.at("loads.csv");
        assert!(files.contains(whole.to_str().unwrap()), "{of:?}: {files}");
    }
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An agent that has used what the lead gave it is stopped by the harness,
/// and the lead has the numbers and starts it again in the same workspace
/// with another method. The whole replays, and nothing of it is said to the
/// agent.
#[test]
fn an_agent_over_its_allocation_is_stopped_and_the_lead_starts_it_again() {
    allocation_restart(false);
}

#[test]
fn adaptive_context_pressure_opens_a_real_package_then_enforces_recovery() {
    allocation_restart(true);
}

fn allocation_restart(adaptive: bool) {
    let place = Place::new("spent");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let package = place.package();
    let named = package.clone();
    let (base, asked) = brigade_pressure(adaptive, move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        let told = body["messages"][1]["content"].to_string();
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make("sitrep", sitrep()),
            (Who::Lead, 1) => make(
                "delegate",
                allowed(
                    &package,
                    json!(["out.txt"]),
                    "test -s out.txt",
                    json!({"replies": 4}),
                ),
            ),
            (Who::Lead, 2) => make("bash", json!({"command": "echo mine > out.txt"})),
            (Who::Lead, 3) => make("finish", json!({"summary": "Too early."})),
            (Who::Lead, 4) => make(
                "team",
                json!({"action": "restart", "package": "nobody",
                "instruction": "x"}),
            ),
            (Who::Lead, 5) => make("team", json!({"action": "restart", "package": package})),
            (Who::Lead, 6) => make(
                "team",
                json!({"action": "restart", "package": package, "allocation": {"replies": 40},
                    "instruction": "Copy the kept word into out.txt; read nothing."}),
            ),
            (Who::Lead, 7) => make("team", json!({"action": "wait"})),
            (Who::Lead, 8) => make("integrate", json!({"package": package})),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            (Who::Engineer, at) if told.contains(", round 2") => match at {
                0 => make("read_file", json!({"path": "/scratch/word.txt"})),
                1 => make("write_file", json!({"path": "out.txt", "content": "x"})),
                at => make("finish", finish(at as u32 - 2, "Done.")),
            },
            (Who::Engineer, 0) => make(
                "write_file",
                json!({"path": "/scratch/word.txt", "content": "kept-word"}),
            ),
            (Who::Engineer, at) => make(
                "read_file",
                json!({"path": "loads.csv", "first": 1, "last": at}),
            ),
            (Who::Qa, 0) => make("run_check", json!({})),
            (Who::Qa, 1) => make(
                "certify",
                json!({"findings": [], "integration": true, "genuine": true, "unverified": []}),
            ),
            (Who::Auditor, 0) => make("file_findings", json!({"findings": [], "unverified": []})),
            (Who::Qa | Who::Auditor, _) => make("finish", finish(0, "Filed.")),
            (Who::Coordinator, _) => say("Go on."),
            (Who::Reader | Who::Second, _) => panic!("not of this test"),
        }
    });
    let (mut ws, dir) = connect_keeping(
        "gemini-test",
        &base,
        &[
            ("OM_PLE_SUBAGENTS", "3"),
            ("OM_PLE_ADAPTIVE", if adaptive { "true" } else { "false" }),
            (
                "OM_PLE_VERIFIED_RESET",
                if adaptive { "true" } else { "false" },
            ),
        ],
        true,
    );
    send(&mut ws, place.task(7200, "Say what the mass is."));
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let lead = results(last(Who::Lead));
    if adaptive {
        let mut turns = asked.iter().filter(|body| who(body) == Who::Lead);
        let initial = tools(turns.next().unwrap());
        for hidden in [
            "delegate",
            "certify_givens",
            "team",
            "integrate",
            "sign_off",
        ] {
            assert!(!initial.contains(&hidden), "{hidden}");
        }
        let unlocked = tools(turns.next().unwrap());
        assert!(unlocked.contains(&"delegate") && unlocked.contains(&"certify_givens"));
        assert!(!unlocked.contains(&"sign_off"));
        assert!(tools(last(Who::Lead)).contains(&"sign_off"));
        assert!(lead[0].contains("Context pressure detected"));
        for role in [Who::Lead, Who::Engineer] {
            let offered = tools(last(role));
            assert!(offered.contains(&"restate") && offered.contains(&"report_recall"));
            assert!(!offered.contains(&"recall"));
        }
    }
    for (at, part) in [
        (1, "used its 4 replies and was stopped"),
        (1, "40 of 60000 output tokens"),
        (2, "still at work"),
        (3, "still at work"),
        (4, "is not at work"),
        (5, "instruction"),
        (6, "CERTIFIED in round 2"),
        (7, "nobody is at work"),
        (8, "is in the real folder"),
    ] {
        let said = lead.get(at).unwrap_or(&"nothing");
        assert!(
            said.contains(part),
            "{at}: {part:?} is not in {said}\n{logs}"
        );
    }
    let engineer = last(Who::Engineer);
    let told = engineer["messages"][1]["content"].as_str().unwrap();
    assert!(told.contains("Copy the kept word into out.txt"), "{told}");
    assert!(results(engineer)[0].contains("kept-word"));
    for body in asked.iter().filter(|b| who(b) != Who::Lead) {
        let text = body["messages"].to_string();
        for word in ["budget", "token", "allocation", "replies"] {
            assert!(
                !text.contains(word),
                "{:?} is told of {word}: {text}",
                who(body)
            );
        }
    }
    drop(asked);

    let kept = records_after(ws, &dir);
    let record = &kept[0];
    // The first is the one who read the givens.
    let first = &events(record, "meter")[1];
    assert_eq!(first["agent"], json!(named), "{first}");
    assert_eq!(first["replies"], "4", "{first}");
    assert_eq!(events(record, "order")[0]["action"], "restart");
    let receipt: Value =
        serde_json::from_slice(&std::fs::read(record.join("receipts/receipt.json")).unwrap())
            .unwrap();
    assert_eq!(receipt["metering"]["agents"].as_array().unwrap().len(), 5);
    assert_eq!(receipt["metering"]["orders"][0]["action"], "restart");
    let said = om_ple::receipts::replay(record, Some(&place.dir));
    assert!(said.is_ok(), "{said:#?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two programs in a row that ran out of time are a sign of a method that
/// does not work. The lead has control back while the agent still runs, and
/// may let it go on or stop it, which takes effect at once.
#[test]
fn a_lead_is_told_of_an_agent_that_thrashes_while_it_runs_and_can_stop_it() {
    let place = Place::new("spin");
    let package = place.package();
    let (base, asked) = brigade(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make("sitrep", report(mass(true))),
            (Who::Lead, 1) => make(
                "delegate",
                allowed(
                    &package,
                    json!(["out.txt"]),
                    "test -s out.txt",
                    json!({"program_seconds": 5}),
                ),
            ),
            (Who::Lead, 2) => make("team", json!({"action": "wait"})),
            (Who::Lead, 3) => make("team", json!({"action": "stop", "package": package})),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            (Who::Engineer, 0) => make(
                "write_file",
                json!({"path": "/scratch/all.py", "content": "import time\ntime.sleep(300)\n"}),
            ),
            (Who::Engineer, at) => make(
                "run_program",
                json!({"path": "/scratch/all.py", "args": [at.to_string()]}),
            ),
            (Who::Coordinator, _) => say("Go on."),
            (other, _) => panic!("{other:?} has no part in this"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], true);
    send(
        &mut ws,
        place.task(7200, &format!("{STATED} Say what the mass is.")),
    );
    let (done, logs) = serve(&mut ws, &place.dir);
    assert_eq!(done, "Seen.", "{logs}");
    let asked = asked.lock().unwrap();
    let lead = results(asked.iter().rev().find(|b| who(b) == Who::Lead).unwrap());
    for at in [1, 2] {
        assert!(
            lead[at].contains("2 programs in a row ran out of time"),
            "{at}: {}\n{logs}",
            lead[at]
        );
        assert!(lead[at].contains("/scratch/all.py"), "{at}: {}", lead[at]);
    }
    assert!(lead[3].contains("UNFINISHED"), "{}\n{logs}", lead[3]);
    drop(asked);
    let kept = records_after(ws, &dir);
    assert_eq!(events(&kept[0], "alarm").len(), 2);
    let orders = events(&kept[0], "order");
    assert_eq!(orders[0]["action"], "wait");
    assert_eq!(orders[1]["action"], "stop");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The settings that offer the document readers. Those for text and tables of
/// text need nothing but Python itself.
const READERS: [(&str, &str); 2] = [
    ("OM_PLE_PYTHON", "/usr/bin/python3"),
    (
        "OM_PLE_READERS",
        concat!(env!("CARGO_MANIFEST_DIR"), "/readers"),
    ),
];

/// The task's own words have two digits the wrong way round. No step lets the
/// wrong value through: not the lead's report, not a package that rests on it
/// or repeats it, and a package goes back once its given changes.
#[test]
fn a_wrong_value_of_the_task_is_found_and_no_package_can_rest_on_it() {
    let place = Place::new("wrong");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let package = place.package();
    let given = |value: &str, stated: bool, more: Value| {
        let mut given = mass(stated);
        given["value"] = json!(value);
        if stated {
            given["quote"] = json!("The beam weighs 8.9 kg.");
        }
        for (key, value) in more.as_object().unwrap() {
            given[key] = value.clone();
        }
        report(given)
    };
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        let certify = || make("certify_givens", json!({"minutes": 60}));
        let give = |brief: &str| {
            let check = "grep -q 19.6 results.json";
            let mut args = packet(&package, json!(["results.json"]), check);
            args["packets"][0]["brief"] = json!(brief);
            make("delegate", args)
        };
        let own = json!({"claim": "C1", "because": "LEADS-OWN-REASON"});
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make("sitrep", given("8.9", true, json!({}))),
            (Who::Lead, 1 | 4 | 6 | 9) => certify(),
            (Who::Lead, 2) => make("survey", json!({})),
            (Who::Lead, 3 | 7 | 11) => give("Write the mass of two beams."),
            (Who::Lead, 5) => make("sitrep", given("8.9", true, own)),
            (Who::Lead, 8) => {
                // The row as the survey shows it, not as it stands in the file.
                let mut own = own;
                own["quote"] = json!("name=beam | kg=9.8");
                // Lists as some models write them: as text, and boxed.
                let mut filed = given("9.8", false, own);
                filed["decisions"] = json!("[{\"text\": \"TWO-BEAMS-ALIKE\"}]");
                make("sitrep", filed)
            }
            (Who::Lead, 10) => give("Write the mass of two beams of 8.9 kg."),
            (Who::Lead, 12) => make("sitrep", given("9.9", false, own)),
            (Who::Lead, 13) => make("integrate", json!({"package": package})),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            (Who::Reader, 0) => {
                let mut wrong = reading(false);
                wrong["readings"][0]["quote"] = json!("the beam has 9.8");
                make("file_givens", wrong)
            }
            (Who::Reader, 1) => make("file_givens", reading(false)),
            (Who::Reader, _) => make("finish", finish(0, "Read.")),
            (Who::Engineer, 0) => make(
                "write_file",
                json!({"path": "results.json", "content": "{\"kg\": 19.6}\n"}),
            ),
            (Who::Engineer, at) => make("finish", finish(at as u32 - 1, "By hand.")),
            (Who::Qa, 0) => make("run_check", json!({})),
            (Who::Qa, 1) => make(
                "certify",
                json!({"findings": [], "integration": true, "genuine": true, "unverified": []}),
            ),
            (Who::Auditor, 0) => make("file_findings", json!({"findings": [], "unverified": []})),
            (Who::Qa | Who::Auditor, _) => make("finish", finish(0, "Signed.")),
            (Who::Coordinator | Who::Second, _) => panic!("no proposal was made"),
        }
    });
    let settings = [READERS[0], READERS[1], ("OM_PLE_SUBAGENTS", "3")];
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &settings, true);
    let instruction = "The beam weighs 8.9 kg. Write the mass of two beams to `results.json`.";
    send(&mut ws, place.task(7200, instruction));
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let lead = results(last(Who::Lead));
    for (at, part) in [
        (
            0,
            "m = 8.9 kg [brief, first sentence] (claimed, not certified)",
        ),
        (1, "call survey first"),
        (2, "C1 \"8.9 kg\": THE FILES SAY OTHERWISE"),
        (2, "name=beam | kg=9.8"),
        (3, "no given of the master report answers it"),
        (4, "no given answers claim C1"),
        (6, "NOT CERTIFIED: 1 of 1 givens"),
        (6, "reading 1 of the auditor: 9.8 kg"),
        (7, "DISPUTED: the auditor reads 9.8 kg"),
        (8, "- TWO-BEAMS-ALIKE"),
        (9, "CERTIFIED: every given may be built on"),
        (9, "corrected: the task's instructions say 8.9 kg"),
        (10, "which was corrected"),
        (11, "CERTIFIED in round 1"),
        (12, "went back and its signatures count no more"),
        // Said when it is filed, not when it is to be certified.
        (12, "does not hold the value \"9.9\""),
        (13, "is not certified"),
    ] {
        let said = lead.get(at).unwrap_or(&"nothing");
        assert!(
            said.contains(part),
            "{at}: {part:?} is not in {said}\n{logs}"
        );
    }
    assert!(!place.at("results.json").exists());
    let reader = last(Who::Reader);
    assert!(results(reader)[0].contains("\"the beam has 9.8\" are not in"));
    let told = reader["messages"].to_string();
    // What the lead found, and that it found anything, is not said to it.
    for word in ["LEADS-OWN-REASON", "first sentence", "C1", "claimed"] {
        assert!(!told.contains(word), "{word}: {told}");
    }
    drop(asked);
    let kept = records_after(ws, &dir);
    let said = om_ple::receipts::replay(&kept[0], None);
    assert!(said.is_ok(), "{said:#?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The auditor may read the task's own words too. It must then say whether a
/// document of the project differs, and if one does nothing is certified.
#[test]
fn an_auditor_who_reads_the_task_itself_must_say_what_the_files_say() {
    let place = Place::new("conflict");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.6\n").unwrap();
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        let read = |conflict: Option<&str>| {
            let mut read = reading(true);
            let one = read["readings"][0].as_object_mut().unwrap();
            one.remove("conflict");
            if let Some(conflict) = conflict {
                one.insert("conflict".to_string(), json!(conflict));
            }
            read
        };
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make("sitrep", report(mass(true))),
            (Who::Lead, 1) => make("certify_givens", json!({"minutes": 60})),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            (Who::Reader, 0) => make("file_givens", read(None)),
            (Who::Reader, 1) => make("file_givens", read(Some("9.8 kg in loads.csv"))),
            (Who::Reader, 2) => make("file_givens", read(Some("9.6 kg in loads.csv"))),
            (Who::Reader, _) => make("finish", finish(0, "Read.")),
            (other, _) => panic!("{other:?} has no part in this"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], false);
    send(&mut ws, place.task(7200, STATED));
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let read = results(last(Who::Reader));
    assert!(read[0].contains("say in conflict"), "{}\n{logs}", read[0]);
    assert!(read[1].contains("the same value"), "{}\n{logs}", read[1]);
    assert!(read[2].contains("are filed"), "{}\n{logs}", read[2]);
    let lead = results(last(Who::Lead));
    for part in ["NOT CERTIFIED: 1 of 1", "9.6 kg in loads.csv"] {
        assert!(lead[1].contains(part), "{part:?}: {}\n{logs}", lead[1]);
    }
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

/// What the lead wrote itself speaks for nothing: a given cannot rest on it,
/// and the auditor, who is to read blind, does not find it in its workspace.
#[test]
fn a_file_written_in_the_run_is_no_source_and_the_auditor_never_sees_it() {
    let place = Place::new("own-words");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let notes = place.at("assumptions.md").display().to_string();
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        let certify = || make("certify_givens", json!({"minutes": 60}));
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make(
                "write_file",
                json!({"path": notes, "content": "The beam has 9.7 kg, the list is wrong.\n"}),
            ),
            (Who::Lead, 1) => make("survey", json!({})),
            (Who::Lead, 2) => {
                let mut given = mass(false);
                given["value"] = json!("9.7");
                given["document"] = json!("assumptions.md");
                given["quote"] = json!("The beam has 9.7 kg");
                make("sitrep", report(given))
            }
            (Who::Lead, 3 | 5) => certify(),
            (Who::Lead, 4) => make("sitrep", sitrep()),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            (Who::Reader, 0) => make("read_file", json!({"path": notes})),
            (Who::Reader, 1) => make("file_givens", reading(false)),
            (Who::Reader, _) => make("finish", finish(0, "Read.")),
            (other, _) => panic!("{other:?} has no part in this"),
        }
    });
    let settings = [READERS[0], READERS[1], ("OM_PLE_SUBAGENTS", "3")];
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &settings, false);
    send(
        &mut ws,
        place.task(7200, "Say what the mass of the beam is."),
    );
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let lead = results(last(Who::Lead));
    for (at, part) in [
        (1, "Written in this run, so no source"),
        (
            2,
            "assumptions.md was written in this run, so it is no source",
        ),
        (
            3,
            "assumptions.md was written in this run, so it is no source",
        ),
        (5, "CERTIFIED: every given may be built on"),
    ] {
        let said = lead.get(at).unwrap_or(&"nothing");
        assert!(
            said.contains(part),
            "{at}: {part:?} is not in {said}\n{logs}"
        );
    }
    let reader = last(Who::Reader);
    let told = reader["messages"][1]["content"].as_str().unwrap();
    assert!(
        told.contains("/loads.csv") && !told.contains("assumptions.md"),
        "{told}"
    );
    assert!(
        !results(reader)[0].contains("9.7 kg"),
        "{}",
        results(reader)[0]
    );
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two lines of one table can both be meant. The lead cannot pass its own
/// reading on: it has the source read a second time, then gives the reason
/// that settles it, and the package is told to say so.
#[test]
fn a_given_read_two_ways_is_settled_with_a_reason_and_said_openly() {
    let place = Place::new("settled");
    std::fs::write(
        place.at("loads.csv"),
        "name,kg\nbeam,9.8\nbeam B,9.6\nof grade C45/55 now\n",
    )
    .unwrap();
    let package = place.package();
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => make("sitrep", sitrep()),
            (Who::Lead, 5) => {
                let mut given = mass(false);
                given["because"] = json!("drawing S-1 shows beam, not beam B");
                make("sitrep", report(given))
            }
            (Who::Lead, 4) => make("delegate", packet(&package, json!([]), "")),
            (Who::Lead, 1..=3 | 6) => make("certify_givens", json!({"minutes": 60})),
            (Who::Lead, 7) => make("delegate", packet(&package, json!([]), "")),
            (Who::Lead, _) => make("finish", json!({"summary": "Seen."})),
            // A number out of a name is sent back: it was not read there.
            (Who::Reader, 0) => {
                let mut read = reading(false);
                read["readings"][0]["value"] = json!("45");
                read["readings"][0]["quote"] = json!("of grade C45/55 now");
                make("file_givens", read)
            }
            (Who::Reader, 1) => {
                let mut read = reading(false);
                read["readings"][0]["value"] = json!("9.6");
                read["readings"][0]["quote"] = json!("beam B,9.6");
                make("file_givens", read)
            }
            (Who::Reader, _) => make("finish", finish(0, "Read.")),
            (Who::Engineer, _) => make("finish", finish(0, "BLOCKED: seen enough.")),
            (other, _) => panic!("{other:?} has no part in this"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], false);
    send(&mut ws, place.task(7200, "Say what the mass is."));
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let lead = results(last(Who::Lead));
    for (at, part) in [
        (1, "reading 1 of the auditor: 9.6 kg"),
        (2, "reading 2 of the auditor: 9.6 kg"),
        (3, "NOT CERTIFIED"),
        (4, "rests on a given that is not certified"),
        (6, "CERTIFIED: every given may be built on"),
        (
            6,
            "settled by the principal engineer over a second reading of 9.6 kg",
        ),
    ] {
        let said = lead.get(at).unwrap_or(&"nothing");
        assert!(
            said.contains(part),
            "{at}: {part:?} is not in {said}\n{logs}"
        );
    }
    let read = results(last(Who::Reader));
    assert!(
        read[0].contains("only inside \"C45/55\""),
        "{}\n{logs}",
        read[0]
    );
    // It was read twice, not once more for each call; the second time both
    // readings were shown, and not whose is whose.
    let readers = asked.iter().filter(|b| who(b) == Who::Reader);
    assert_eq!(readers.filter(|b| results(b).is_empty()).count(), 2);
    let told = last(Who::Reader)["messages"][1]["content"]
        .as_str()
        .unwrap();
    assert!(
        told.contains("Two readers differ on it: 9.6 kg") && told.contains("and 9.8 kg"),
        "{told}"
    );
    let told = last(Who::Engineer)["messages"][1]["content"]
        .as_str()
        .unwrap();
    assert!(
        told.contains("its sources can be read more than one way"),
        "{told}"
    );
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The evaluator gives and takes at most 10 MB of a file at a time. The text
/// reader needs nothing but Python itself, so this runs anywhere.
#[test]
fn a_document_longer_than_one_read_is_read_and_kept_whole() {
    let place = Place::new("long");
    let lines = 24_000;
    let said = " as built".repeat(50);
    let text: String = (1..=lines)
        .map(|n| format!("reading {n} mm{said}\n"))
        .collect();
    assert!(text.len() > FILE_BOUND);
    std::fs::write(place.at("it's long.txt"), &text).unwrap();
    let (base, asked) = model(move |n, _| match n {
        0 => call("r", "read_document", json!({"path": "it's long.txt"})),
        _ => call("end", "finish", json!({"summary": "Read."})),
    });
    let settings = [READERS[0], READERS[1], ("OM_PLE_SUBAGENTS", "0")];
    let (mut ws, _) = connect_keeping("gemini-test", &base, &settings, false);
    send(&mut ws, place.task(3600, "Read it."));
    let (done, logs) = serve(&mut ws, &place.dir);
    assert_eq!(done, "Read.", "{logs}");

    let asked = asked.lock().unwrap();
    let shown = results(&asked[1])[0].to_string();
    let (_, rest) = shown
        .split_once("its whole text is in ")
        .unwrap_or_else(|| panic!("{shown}"));
    let kept = rest.lines().next().unwrap();
    let whole = std::fs::read_to_string(kept).unwrap();
    let _ = std::fs::remove_file(kept);
    assert!(whole.len() > FILE_BOUND);
    assert_eq!(whole.matches("\treading ").count(), lines);
    let last = format!("line={lines}\treading {lines} mm{said}");
    assert_eq!(whole.lines().last(), Some(last.as_str()));
}

/// The setting that has every answer worked a second time, blind.
const BLIND: (&str, &str) = ("OM_PLE_BLIND_CHECK", "true");

/// What the recorded run of 2026-12-28 handed in for the wall of the practice
/// task, and what the task's reference program gives. The run read the water
/// as 1.6 m deep, where 2.15 m press on the wall, and rechecked its number by
/// another formula from the same depth.
const WALL: &str =
    r#"{"wall": {"water_thrust_kN_m": 12.557438, "heel_m": 2.25, "surcharge_kPa": 10}}"#;
const REFERENCE: &str =
    r#"{"wall": {"water_thrust_kN_m": 22.6733625, "heel_m": 3.05, "surcharge_kPa": 10.0}}"#;

/// Plays a lead that hands in [`WALL`] and has it worked again by one who
/// gives [`REFERENCE`]; `lead` plays the lead's calls after that. Gives the
/// final answer, what each was told and the log. `one_user` plays a container
/// that can give no check a user of its own, whatever this machine can: one
/// of its folders of programs is its first user's alone.
fn worked_twice(
    name: &str,
    one_user: bool,
    lead: impl Fn(usize, &str) -> (u16, String) + Send + 'static,
) -> (String, Vec<Value>, String, String) {
    let (done, asked, handed, logs, _) = worked_on(name, (WALL, REFERENCE), one_user, lead);
    (done, asked, handed, logs)
}

/// As [`worked_twice`], with the lead's answer and the second's given; gives
/// the board's record too.
fn worked_on(
    name: &str,
    (first, second): (&'static str, &'static str),
    one_user: bool,
    lead: impl Fn(usize, &str) -> (u16, String) + Send + 'static,
) -> (String, Vec<Value>, String, String, String) {
    let place = Place::new(name);
    let alone = std::env::temp_dir().join(format!("om-ple-alone-{}-{name}", std::process::id()));
    if one_user {
        std::fs::create_dir_all(&alone).unwrap();
        let mode = std::os::unix::fs::PermissionsExt::from_mode(0o700);
        std::fs::set_permissions(&alone, mode).unwrap();
    }
    std::fs::write(place.at("basis.md"), "Water stands 2.15 m over the base.\n").unwrap();
    let results_at = place.at("results.json").display().to_string();
    let notes = place.at("notes.md").display().to_string();
    let (at, peek) = (
        results_at.clone(),
        format!("print(open({results_at:?}).read())\n"),
    );
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let make = |tool: &str, args: Value| call(&id, tool, args);
        let write =
            |path: &str, text: &str| make("write_file", json!({"path": path, "content": text}));
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => write(&at, first),
            (Who::Lead, 1) => write(&notes, "The water is 1.6 m deep.\n"),
            (Who::Lead, 2) => make("second_route", json!({"minutes": 60})),
            (Who::Lead, n) => lead(n, &at),
            // It looks for the first answer by every way it has.
            (Who::Second, 0) => make("read_file", json!({"path": at})),
            (Who::Second, 1) => make("read_file", json!({"path": notes})),
            (Who::Second, 2) => write("/scratch/peek.py", &peek),
            (Who::Second, 3) => make("run_program", json!({"path": "/scratch/peek.py"})),
            (Who::Second, 4) => make("finish", finish(0, "Nothing written.")),
            (Who::Second, 5) => write(&at, second),
            (Who::Second, _) => make("finish", finish(1, "Water 2.15 m deep, basis.md line 1.")),
            (other, _) => panic!("{other:?} has no part in this"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[BLIND], true);
    send(
        &mut ws,
        place.task(7200, &format!("Write the thrusts to `{results_at}`.")),
    );
    let (done, logs) = serve_with(&mut ws, &place.dir, one_user.then_some(alone.as_path()));
    let _ = std::fs::remove_dir_all(&alone);
    let mode = std::fs::metadata(&results_at).unwrap().permissions();
    assert_eq!(
        std::os::unix::fs::PermissionsExt::mode(&mode) & 0o044,
        0o044,
        "the answer can be read again by all"
    );
    let handed = std::fs::read_to_string(&results_at).unwrap();
    let kept = records_after(ws, &dir);
    let said = om_ple::receipts::replay(&kept[0], None);
    assert!(said.is_ok(), "{said:#?}");
    let board = std::fs::read_to_string(kept[0].join("board.jsonl")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let asked = asked.lock().unwrap().clone();
    (done, asked, handed, logs, board)
}

/// A value written with its unit is compared where both units are the same
/// words, and whatever is not compared is said to be so, not to be missing.
#[test]
fn a_value_with_its_unit_is_compared_and_what_is_not_is_named() {
    const MINE: &str = r#"{"depth": "1.60 m", "heel": "2 m", "span": "4 m", "note": "as drawn", "load": "5 kN", "own": 1}"#;
    const THEIRS: &str = r#"{"depth": "2.15 m", "heel": "2.0 m", "span": "400 cm", "note": "as built", "load": 5, "extra": "two more words"}"#;
    let (done, asked, _, logs, board) = worked_on("worded", (MINE, THEIRS), false, |n, _| {
        call(&format!("f{n}"), "finish", json!({"summary": "Mine."}))
    });
    let last = asked.iter().rev().find(|b| who(b) == Who::Lead).unwrap();
    let told = results(last)[2].to_string();
    let differs = [
        "depth: yours 1.60 m, the second 2.15 m",
        "depth: 1.60 m here, 2.15 m by the second route",
    ];
    for (said, differ) in [&told, &done].into_iter().zip(differs) {
        assert!(said.contains(differ), "{said}\n{logs}");
        let (_, rest) = said.split_once("Not compared").expect(said);
        let unread: Vec<&str> = rest.lines().skip(1).take(3).collect();
        assert_eq!(unread, ["- load", "- note", "- span"], "{said}");
        let (_, extra) = said
            .split_once("The second gave")
            .or_else(|| said.split_once("It also gave"))
            .expect(said);
        assert!(extra.lines().nth(1) == Some("- extra"), "{said}");
    }
    assert!(done.contains("agrees with 1 of the 3 values"), "{done}");
    let compared = board.lines().rfind(|l| l.contains("\"compared\"")).unwrap();
    assert!(compared.contains("\"only_second\":\"1\""), "{compared}");
}

/// The words the lead reads where a program of the second route could open
/// the lead's files.
const STAYED_OPEN: &str =
    "could not keep a program of its from reading these in your folder: every one";

/// The misreading of a recorded run: two formulas from one wrong depth agree.
/// One who reads the task again, blind, gets another number, and the lead is
/// shown both.
#[test]
fn a_misread_input_is_found_by_a_second_route_that_sees_nothing_of_the_first() {
    blind("blind", false);
}

/// A container that gives no user of its own cannot close the lead's files to
/// a program of the second route. Its tools still show it none of them, the
/// lead is told that every file stayed open, and the two are compared.
#[test]
fn a_second_route_without_a_user_of_its_own_says_that_the_files_stayed_open() {
    blind("blind-one-user", true);
}

fn blind(name: &str, one_user: bool) {
    let (done, asked, handed, logs) = worked_twice(name, one_user, |n, at| match n {
        3 => call("f", "finish", json!({"summary": "All checked."})),
        4 => call("w", "write_file", json!({"path": at, "content": REFERENCE})),
        _ => call(&format!("g{n}"), "finish", json!({"summary": "Mended."})),
    });
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    // Blind: not in what it is told, not in its files, not by its programs.
    let second = last(Who::Second);
    let said = second["messages"].to_string();
    let seconds = results(second);
    let lead = results(last(Who::Lead));
    let walled = logs.contains("each check runs as a user of its own");
    assert!(!(one_user && walled), "{logs}");
    // What only the lead's notes hold reaches it by no way.
    assert!(!said.contains("1.6 m deep"), "{said}");
    // Its tools open neither file, with a user of its own or without.
    for read in &seconds[..2] {
        assert!(
            !read.contains("12.557438") && !read.contains("1.6 m"),
            "{read}"
        );
    }
    if walled {
        assert!(!said.contains("12.557438"), "the answer reached it: {said}");
        assert!(!lead[2].contains(STAYED_OPEN), "{}", lead[2]);
    } else {
        // Its own program could open the answer, and the lead is told so.
        assert!(seconds[3].contains("12.557438"), "{}\n{logs}", seconds[3]);
        assert!(lead[2].contains(STAYED_OPEN), "{}\n{logs}", lead[2]);
    }
    let told = second["messages"][1]["content"].as_str().unwrap();
    assert!(told.contains("/basis.md"), "{told}");
    assert!(!told.contains("notes.md"), "{told}");
    for tool in ["bash", "find_files", "graph", "second_route", "mcp_call"] {
        assert!(!tools(second).contains(&tool), "it has {tool}");
    }
    assert!(seconds[4].contains("is missing or empty"), "{}", seconds[4]);
    // The lead is shown each value that differs, and what the other rests on.
    for part in [
        "1 agrees",
        "wall.water_thrust_kN_m: yours 12.557438, the second 22.6733625",
        "wall.heel_m: yours 2.25, the second 3.05",
        "Water 2.15 m deep, basis.md line 1.",
    ] {
        assert!(lead[2].contains(part), "{part:?}: {}\n{logs}", lead[2]);
    }
    assert!(!lead[2].contains("surcharge_kPa:"), "{}", lead[2]);
    // It may not finish over them unsaid.
    assert!(lead[3].contains("wall.heel_m"), "{}\n{logs}", lead[3]);
    assert_eq!(handed, REFERENCE);
    assert!(
        done.contains("agrees with 3 of the 3 values"),
        "{done}\n{logs}"
    );
}

/// The lead may keep its value, but the answer then says what differs.
#[test]
fn what_the_second_route_does_not_confirm_is_said_in_the_answer() {
    let (done, _, handed, logs) = worked_twice("unconfirmed", false, |n, _| {
        call(
            &format!("f{n}"),
            "finish",
            json!({"summary": "Mine stands."}),
        )
    });
    assert_eq!(handed, WALL);
    for part in [
        "Mine stands.",
        "agrees with 1 of the 3 values",
        "wall.water_thrust_kN_m: 12.557438 here, 22.6733625 by the second route",
    ] {
        assert!(done.contains(part), "{part:?}: {done}\n{logs}");
    }
}

/// What a second route wrote before it broke off is still compared, and it is
/// told which file of the task it cannot be shown as it was.
#[test]
fn a_second_route_that_breaks_off_leaves_what_it_wrote() {
    let place = Place::new("broken-off");
    for file in ["basis.md", "loads.csv"] {
        std::fs::write(place.at(file), "surcharge,10\n").unwrap();
    }
    let at = place.at("results.json").display().to_string();
    let loads = place.at("loads.csv").display().to_string();
    let file = at.clone();
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let write = |path: &str, text: &str| {
            call(&id, "write_file", json!({"path": path, "content": text}))
        };
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => write(&file, WALL),
            (Who::Lead, 1) => write(&loads, "surcharge,12\n"),
            (Who::Lead, 2) => call(&id, "second_route", json!({"minutes": 60})),
            (Who::Second, 0) => write(&file, REFERENCE),
            (Who::Second, _) => (400, "no more".to_string()),
            _ => call(&id, "finish", json!({"summary": "Mine stands."})),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[BLIND], false);
    send(&mut ws, place.task(7200, &format!("Write to `{at}`.")));
    let (done, logs) = serve(&mut ws, &place.dir);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let told = last(Who::Second)["messages"][1]["content"].to_string();
    assert!(told.contains("loads.csv was changed"), "{told}");
    let lead = results(last(Who::Lead));
    for part in ["did not finish", "1 agrees", "loads.csv was changed"] {
        assert!(lead[2].contains(part), "{part:?}: {}\n{logs}", lead[2]);
    }
    assert!(
        done.contains("agrees with 1 of the 3 values"),
        "{done}\n{logs}"
    );
    assert!(done.contains("broke off"), "{done}\n{logs}");
}

/// A lead that never asks for it is sent back while there is time, and not for
/// ever; the answer then says that nobody worked it again.
#[test]
fn a_finish_without_the_second_route_is_refused_and_then_said_openly() {
    for (seconds, refusals) in [(7200, 3), (300, 0)] {
        let place = Place::new("unasked");
        let at = place.at("results.json").display().to_string();
        let file = at.clone();
        let (base, asked) = model(move |n, _| match n {
            0 => call("w", "write_file", json!({"path": file, "content": WALL})),
            _ => call(&format!("f{n}"), "finish", json!({"summary": "Done."})),
        });
        let (mut ws, dir) = connect_keeping("gemini-test", &base, &[BLIND], false);
        send(&mut ws, place.task(seconds, &format!("Write to `{at}`.")));
        let (done, logs) = serve(&mut ws, &place.dir);
        let asked = asked.lock().unwrap();
        assert!(tools(&asked[0]).contains(&"second_route"));
        let last = results(asked.last().unwrap());
        let sent_back = last.iter().filter(|r| r.contains("call second_route"));
        assert_eq!(sent_back.count(), refusals, "{last:?}\n{logs}");
        assert!(done.contains("No second route"), "{done}\n{logs}");
        drop(asked);
        drop(ws);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// What the lead filed as a hard constraint stays before it when the messages
/// it was read in are archived, and an unsettled one holds up the finish.
#[test]
fn hard_constraints_outlive_a_shortened_history() {
    const FILED: &str = "service deflection at most: 25 mm [criteria.txt, 4.2]";
    let place = Place::new("held");
    std::fs::write(
        place.at("criteria.txt"),
        "4.2 Deflection shall not exceed 25 mm at service load.\n",
    )
    .unwrap();
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let refused =
            answers(body).any(|(_, s)| s.contains("hard constraints you filed (open: H1)"));
        let settled = answers(body).any(|(_, s)| s.contains("H1 met"));
        let (status, stream) = match n {
            0 => call(
                &id,
                "constraints",
                json!({"entries": [
                    {"id": "H1", "rule": "service deflection at most", "value": "25", "unit": "mm",
                     "document": "criteria.txt", "clause": "4.2", "quote": "shall not exceed 25 mm"},
                    {"id": "H2", "rule": "deflection", "value": "30", "unit": "mm",
                     "document": "criteria.txt", "clause": "4.2", "quote": "shall not exceed 30 mm"}]}),
            ),
            1 => call(
                &id,
                "calc",
                json!({"action": "run", "book": "notes/b.jsonl", "lines": [
                    {"given": "lim", "value": "25", "unit": "mm", "document": "criteria.txt",
                     "clause": "4.2", "quote": "exceed 25 mm"},
                    {"given": "n", "value": "2", "document": "assumed", "clause": "two supports"}]}),
            ),
            2..=14 => call(
                &id,
                "bash",
                json!({"command": format!("echo {n} > out.txt")}),
            ),
            _ if refused && !settled => call(
                &id,
                "constraints",
                json!({"entries": [{"id": "H1", "state": "met", "shown_by": "out.txt: 21 mm"}]}),
            ),
            _ => call(&id, "finish", json!({"summary": "Done."})),
        };
        let used = if n == 13 { "250000" } else { "100" };
        (
            status,
            stream.replace(
                r#""prompt_tokens":100"#,
                &format!(r#""prompt_tokens":{used}"#),
            ),
        )
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "0")], true);
    send(&mut ws, place.task(7200, "Write out.txt."));
    let (_, logs) = serve(&mut ws, &place.dir);
    let asked = asked.lock().unwrap();
    let first = results(&asked[1])[0];
    assert!(
        first.contains("1 filed, 1 refused") && first.contains("REFUSED H2"),
        "{first}"
    );
    let pointers: Vec<&str> = asked
        .iter()
        .filter_map(|b| {
            let mut told = b["messages"].as_array().unwrap().iter();
            told.find_map(|m| {
                let text = m["content"].as_str().unwrap_or_default();
                (m["role"] == "user" && text.contains("were archived unchanged")).then_some(text)
            })
        })
        .collect();
    assert!(pointers.len() > 2, "{logs}");
    assert!(pointers[0].contains(FILED), "{}", pointers[0]);
    assert!(pointers[0].contains("lim = 25 mm [criteria.txt, 4.2]"));
    // The same bytes until the history is shortened again, for the cache.
    assert!(pointers.iter().all(|p| *p == pointers[0]));
    // The messages it was filed in are gone from the later requests.
    let last = asked.last().unwrap();
    assert!(!results(last).iter().any(|r| r.contains("REFUSED H2")));
    assert!(results(last).iter().any(|r| r.contains("H1 met")), "{logs}");
    // The given no file holds holds the finish up once, and is then on record.
    assert!(last["messages"]
        .to_string()
        .contains("rest on no file of the task (assumed: n)"));
    let record = records_after(ws, &dir).remove(0);
    let board = std::fs::read_to_string(record.join("board.jsonl")).unwrap();
    assert!(board.contains("with givens that no file holds (assumed: n)"));
    assert!(board.contains(r#""event":"pinned""#) && board.contains(r#""event":"constraint""#));
    let report = std::fs::read_to_string(record.join("receipts/SITREP.md")).unwrap();
    assert!(report.contains("Hard constraint H1 met"), "{report}");
    assert!(report.contains("Workbook given n = 2 [assumed, two supports]"));
    om_ple::receipts::replay(&record, None).unwrap();
}
