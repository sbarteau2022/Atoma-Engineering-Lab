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
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use tungstenite::WebSocket;

/// A working directory of its own, and the workspaces of the packages a test
/// names; all are removed at the end.
struct Place {
    dir: PathBuf,
    packages: Vec<String>,
}

impl Place {
    /// The names carry the process id: `/tmp/packets` is one real folder.
    fn new(name: &str) -> Place {
        let tag = format!("{name}{}", std::process::id());
        let dir = std::env::temp_dir().join(format!("om-ple-brigade-{tag}"));
        std::fs::create_dir_all(&dir).unwrap();
        Place {
            dir,
            packages: vec![tag],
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
        for name in &self.packages {
            for at in [name.clone(), format!("qa-{name}"), format!("{name}.before")] {
                let _ = std::fs::remove_dir_all(format!("/tmp/packets/{at}"));
            }
        }
    }
}

/// Plays the evaluator with this machine as the container: every command runs
/// and every file is read and written. Gives `done` and the log.
fn serve(ws: &mut WebSocket<TcpStream>, workdir: &Path) -> (String, String) {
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
                    "content_b64": B64.encode(&bytes), "size": bytes.len(), "truncated": false}),
                Err(e) => json!({"type": "result", "id": id, "ok": false, "error": e.to_string()}),
            },
            "write_file" => {
                let bytes = B64.decode(frame["content_b64"].as_str().unwrap()).unwrap();
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(&path, &bytes).unwrap();
                json!({"type": "result", "id": id, "ok": true, "size": bytes.len()})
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
    Coordinator,
}

/// Whose request this is, by its system prompt.
fn who(body: &Value) -> Who {
    let system = body["messages"][0]["content"].as_str().unwrap();
    for (words, who) in [
        ("You are the coordinator of a brigade", Who::Coordinator),
        ("You are QA.", Who::Qa),
        ("adversarial auditor.", Who::Auditor),
        ("Write only the files your package owns", Who::Engineer),
        ("You are the principal engineer", Who::Lead),
    ] {
        if system.contains(words) {
            return who;
        }
    }
    panic!("nobody's prompt: {system}");
}

/// The results of the calls this agent has made.
fn results(body: &Value) -> Vec<&str> {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["content"].as_str().unwrap())
        .collect()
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

fn sitrep() -> Value {
    json!({"objective": "Hand in the mass.", "environment": "bash; kg",
        "givens": [{"name": "m", "value": "9.8 kg", "source": "loads.csv line 2"}],
        "requirements": [{"id": "R1", "text": "results.json holds the mass in kg", "check": "read it"}]})
}

fn packet(name: &str, owns: Value, check: &str) -> Value {
    json!({"minutes": 60, "packets": [{"name": name, "role": "software_engineer",
        "brief": "Write the mass of two beams.", "owns": owns, "check": check,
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

#[test]
fn a_package_goes_from_the_report_to_the_real_folder_and_no_step_can_be_left_out() {
    let place = Place::new("flow");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let (name, real) = (place.package(), place.at("results.json"));
    let check = "grep -q '\"kg\": 19.6' results.json && test -s loads.csv";
    let (package, target) = (name.clone(), real.clone());
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let said = results(body).len();
        let make = |tool: &str, args: Value| call(&id, tool, args);
        match (who(body), said) {
            (Who::Lead, 0 | 2) => {
                make("delegate", packet(&package, json!(["results.json"]), check))
            }
            (Who::Lead, 1) => make("sitrep", sitrep()),
            (Who::Lead, 3) => make("audit", json!({"minutes": 60})),
            (Who::Lead, 4 | 6) => make("integrate", json!({"package": package})),
            (Who::Lead, 5 | 8 | 11) => make("finish", json!({"summary": "The mass is 19.6 kg."})),
            (Who::Lead, 7 | 10) => make("audit", json!({"minutes": 60})),
            (Who::Lead, _) => make(
                "bash",
                json!({"command": "echo '{\"kg\": 19.6, \"unit\": \"kg\"}' > results.json"}),
            ),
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
                json!({"action": "run", "book": format!("/tmp/packets/{package}/scratch/book.jsonl"),
                    "lines": [{"given": "m", "value": "9.8", "unit": "kg", "source": "loads.csv line 2"},
                        {"line": "M", "formula": "2*m", "unit": "kg"},
                        {"recheck": "M", "formula": "m + m"}]}),
            ),
            (Who::Engineer, 4) => make(
                "edit_file",
                json!({"path": "results.json", "old": "1}", "new": "19.6}"}),
            ),
            (Who::Engineer, _) => make("finish", finish(1, "ENGINEERS-OWN-WORDS: 19.6 kg")),
            (Who::Qa, 0 | 3) => {
                // Nothing of a package is in the real folder before it is integrated.
                assert!(!target.exists());
                make(
                    "certify",
                    json!({"findings": [], "integration": true, "genuine": true}),
                )
            }
            (Who::Qa, 1) => make("run_check", json!({})),
            (Who::Qa, 2) => make("finish", finish(0, "Looks good.")),
            (Who::Qa, _) => make("finish", finish(1, "Signed.")),
            (Who::Auditor, said) => {
                let again = body["messages"][1]["content"].to_string().contains("F1 [");
                let finding = |status: &str| {
                    json!({"findings": [{"id": "F1", "severity": "blocking", "status": status,
                        "place": "results.json", "what": "The unit is not stated.",
                        "evidence": "the task asks for it"}]})
                };
                match (again, said) {
                    (false, 0) => make("finish", finish(0, "Nothing.")),
                    (true, 0) => make("file_findings", json!({"findings": []})),
                    (false, 1) => make("file_findings", finding("open")),
                    (true, 1) => make("file_findings", finding("closed")),
                    (again, _) => make("finish", finish(u32::from(!again), "Filed.")),
                }
            }
            (Who::Coordinator, _) => panic!("no proposal was made"),
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[("OM_PLE_SUBAGENTS", "3")], true);
    let instruction = "Write the mass of two beams in kg to `results.json`.";
    send(&mut ws, place.task(7200, instruction));
    let (done, logs) = serve(&mut ws, &place.dir);
    assert_eq!(done, "The mass is 19.6 kg.", "{logs}");
    assert_eq!(
        std::fs::read_to_string(&real).unwrap(),
        "{\"kg\": 19.6, \"unit\": \"kg\"}\n"
    );
    assert!(!place.at("report.md").exists());

    let asked = asked.lock().unwrap();
    let last = |of: Who| asked.iter().rev().find(|b| who(b) == of).unwrap();
    let lead = results(last(Who::Lead));
    for (at, part) in [
        (0, "there is no master report yet"),
        (1, "m = 9.8 kg [loads.csv line 2]"),
        (2, "CERTIFIED by QA"),
        (3, "integrate what is certified first"),
        (4, "is in the real folder"),
        (5, "no auditor has read the files as they are now"),
        (6, "is not certified by QA"),
        (7, "F1 [blocking, open]"),
        (8, "these audit findings are open: F1"),
        (10, "F1 [blocking, closed]"),
    ] {
        assert!(
            lead[at].contains(part),
            "{at}: {part:?} is not in {}",
            lead[at]
        );
    }
    let engineer = results(last(Who::Engineer));
    assert!(
        engineer[0].contains("is not yours to write"),
        "{}",
        engineer[0]
    );
    assert!(
        engineer[2].contains("The package is not handed in"),
        "{}",
        engineer[2]
    );
    let qa = results(last(Who::Qa));
    assert!(qa[0].contains("call run_check first"), "{}", qa[0]);
    assert!(qa[1].contains("ended with exit_code=0"), "{}", qa[1]);
    assert!(qa[2].contains("not signed or returned"), "{}", qa[2]);
    let auditor: Vec<_> = asked.iter().filter(|b| who(b) == Who::Auditor).collect();
    assert!(results(auditor[1])[0].contains("You have filed nothing"));
    assert!(results(last(Who::Auditor))[0].contains("earlier findings are not answered: F1"));

    for body in asked.iter() {
        let (of, text) = (who(body), body["messages"].to_string());
        assert_eq!(tools(body).contains(&"bash"), of == Who::Lead, "{of:?}");
        // The auditor and QA are not told what the engineer said.
        assert!(!text.contains("ENGINEERS-OWN-WORDS") || !matches!(of, Who::Qa | Who::Auditor));
        if of == Who::Lead {
            assert!(body.get("temperature").is_none());
        } else {
            assert_eq!(body["temperature"], 0, "{of:?}");
            for word in ["minute", "time_left", "budget", "token"] {
                assert!(!text.contains(word), "{of:?} is told of {word}: {text}");
            }
        }
    }
    drop(asked);

    let kept = records_after(ws, &dir);
    let record = &kept[0];
    // The lead, the engineer, QA and the auditor twice.
    for run in 0..5 {
        replayed(&record.join(run.to_string()));
    }
    assert!(!record.join("5").exists());
    let auditor = vec!["auditor".to_string()];
    let group = vec![name.clone(), format!("qa-{name}")];
    coordinators(record, &[group, auditor.clone(), auditor]);
    let board = std::fs::read_to_string(record.join("board.jsonl")).unwrap();
    let states: Vec<String> = board
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|l| l["event"] == "package")
        .map(|l| l["state"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(states, ["working", "submitted", "certified", "integrated"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_agent_that_thrashes_is_nudged_then_stopped_until_it_proposes_another_way() {
    let place = Place::new("thrash");
    let name = place.package();
    let package = name.clone();
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        let text = body["messages"].to_string();
        match who(body) {
            Who::Coordinator => say("Keep the goal. Ask for the file instead of reading it."),
            Who::Lead => match results(body).len() {
                0 => call(&id, "sitrep", sitrep()),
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
    send(&mut ws, place.task(7200, "Say what the mass is."));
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
    for run in 0..2 {
        replayed(&kept[0].join(run.to_string()));
    }
    let replays = coordinators(&kept[0], &[vec![name]]);
    assert!(replays[0].sent >= 3 && replays[0].took >= 1, "{replays:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_package_that_changes_the_real_folder_is_told_to_the_lead() {
    let place = Place::new("stray");
    std::fs::write(place.at("loads.csv"), "name,kg\nbeam,9.8\n").unwrap();
    let package = place.package();
    // The workspace holds a link to the input, so this writes the real one.
    let check = "echo tampered > loads.csv; test -s out.txt";
    let (base, asked) = model(move |n, body| {
        let id = format!("c{n}");
        match (who(body), results(body).len()) {
            (Who::Lead, 0) => call(&id, "sitrep", sitrep()),
            (Who::Lead, 1) => call(&id, "delegate", packet(&package, json!(["out.txt"]), check)),
            (Who::Lead, _) => call(&id, "finish", json!({"summary": "Seen."})),
            (Who::Engineer, 0) => call(
                &id,
                "write_file",
                json!({"path": "out.txt", "content": "x"}),
            ),
            (Who::Engineer, _) => call(&id, "finish", finish(0, "Done.")),
            (Who::Qa, 0) => call(&id, "run_check", json!({})),
            (Who::Qa, 1) => call(
                &id,
                "certify",
                json!({"findings": ["it writes its input"], "integration": true, "genuine": true}),
            ),
            (Who::Qa, _) => call(&id, "finish", finish(0, "Returned.")),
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
    assert!(
        said.contains("RETURNED, not certified:\n- it writes its input"),
        "{said}"
    );
    assert!(
        said.contains("changed in the real folder while the packages were worked")
            && said.contains("/loads.csv"),
        "{said}"
    );
    drop(asked);
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}
