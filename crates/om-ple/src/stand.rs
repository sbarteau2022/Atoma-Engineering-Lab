//! A desk for unit tests: the task's container stands on this machine, so a
//! command of the harness runs in a real shell in a folder of the test's own.
//!
//! Provenance: written in this repository (packet PLE audit, 2026-12-29). No
//! source file is carried.

use crate::board::{Board, Package, Seat, Sitrep, State};
use crate::egress::Proxies;
use crate::meter::{Allocation, Meters};
use crate::model::Settings;
use crate::packet::{Packet, Role};
use crate::plan::Desk;
use crate::session::Session;
use crate::workspace::Opening;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use std::io::{BufRead, BufReader, Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tungstenite::{Message, WebSocket};

/// A desk and the folder of its task, removed with it.
pub struct Stand {
    pub desk: Arc<Desk>,
    /// Holds the working directory `app` and the records.
    pub folder: PathBuf,
}

impl Drop for Stand {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

impl Stand {
    /// The working directory.
    pub fn app(&self) -> String {
        self.folder.join("app").display().to_string()
    }

    /// Writes a file of the working directory and gives its path.
    pub fn file(&self, name: &str, text: &[u8]) -> String {
        let path = self.folder.join("app").join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        path.display().to_string()
    }

    /// Changes the desk while nobody else holds it.
    pub fn change(&mut self) -> &mut Desk {
        Arc::get_mut(&mut self.desk).expect("the desk is shared")
    }

    /// Files a report written as the `sitrep` tool takes it.
    pub fn report(&self, json: &str) {
        let node = om_json::parse(json.as_bytes()).unwrap();
        self.desk
            .board
            .report(Sitrep::read(&node).unwrap())
            .unwrap();
    }

    /// Puts a package on the board.
    pub fn package(&self, name: &str, owns: &[&str], requirements: &[&str], state: State) {
        let strings = |list: &[&str]| list.iter().map(|s| s.to_string()).collect();
        let package = Package {
            role: "software_engineer".to_string(),
            task: "t".to_string(),
            owns: strings(owns),
            reads: Vec::new(),
            givens: Vec::new(),
            requirements: strings(requirements),
            needs: Vec::new(),
            gates: Vec::new(),
            edges: Vec::new(),
            check: "true".to_string(),
            seats: vec![Seat::Qa],
            excused: String::new(),
            apps: false,
            allocation: Allocation::default(),
            round: 1,
            state,
        };
        self.desk.board.put(name, package).unwrap();
    }

    /// The record's lines with `event`.
    pub fn record(&self, event: &str) -> Vec<String> {
        let text = std::fs::read_to_string(self.folder.join("board.jsonl")).unwrap_or_default();
        let head = format!("{{\"event\":\"{event}\"");
        text.lines()
            .filter(|l| l.starts_with(&head))
            .map(str::to_string)
            .collect()
    }
}

/// A desk whose working directory is empty and whose task says `instruction`.
pub fn desk(instruction: &str) -> Stand {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!(
        "om-ple-stand-{}-{}",
        std::process::id(),
        COUNT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(folder.join("app")).unwrap();
    let mut said = Vec::new();
    om_json::write_string(&mut said, instruction);
    let mut workdir = Vec::new();
    om_json::write_string(&mut workdir, &folder.join("app").display().to_string());
    let task = format!(
        "{{\"type\":\"task\",\"protocol\":1,\"session\":\"s\",\"instruction\":{},\"workdir\":{},\"limits\":{{\"agent_timeout_sec\":3600,\"exec_timeout_sec\":600,\"max_output_bytes\":100000,\"max_write_bytes\":1000000}}}}",
        String::from_utf8(said).unwrap(),
        String::from_utf8(workdir).unwrap()
    );
    let cwd = folder.join("app");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        let stream = TcpStream::connect(address).unwrap();
        let (mut ws, _) = tungstenite::client(format!("ws://{address}/"), stream).unwrap();
        ws.send(Message::text(task)).unwrap();
        evaluate(&mut ws, &cwd);
    });
    let (session, task, _owner) = Session::serve(listener.accept().unwrap().0).unwrap();
    let env = |key: &str| match key {
        "MODEL_NAME" => Some("gemini-test".to_string()),
        "MODEL_BASE_URL" => Some("http://127.0.0.1:9".to_string()),
        _ => None,
    };
    let walled = OnceLock::new();
    let _ = walled.set(false);
    let desk = Desk {
        session,
        task,
        settings: Settings::read(env).unwrap(),
        key: "test-key".to_string(),
        proxies: Proxies {
            https: None,
            http: None,
            none_for: None,
        },
        records: folder.clone(),
        board: Board::new(folder.join("board.jsonl")),
        deliverables: Vec::new(),
        loose: Vec::new(),
        templates: Vec::new(),
        copies: Default::default(),
        readbacks: Default::default(),
        sources: Default::default(),
        opening: Opening::default(),
        runs: AtomicU64::new(0),
        groups: AtomicU64::new(0),
        documents: AtomicU64::new(0),
        checks: Mutex::new(()),
        users: AtomicU32::new(0),
        walled,
        meters: Meters::default(),
        team: Mutex::new(None),
        second: Mutex::new(None),
    };
    Stand {
        desk: Arc::new(desk),
        folder,
    }
}

/// Holds `name` against every other test, in this process or another, until
/// dropped. A workspace's folder is one for all who work under its name.
pub fn alone(name: &str) -> (std::fs::File, std::fs::File) {
    // Brigade fixtures clean up every fixed workspace under /tmp/packets.
    // Share their lock among unit tests and still serialize each agent name.
    let suite = std::fs::File::create("/tmp/om-ple-brigade.lock").unwrap();
    suite.lock_shared().unwrap();
    let path = std::env::temp_dir().join(format!("om-ple-stand-{name}.lock"));
    let file = std::fs::File::create(path).unwrap();
    file.lock().unwrap();
    (suite, file)
}

/// A model endpoint that answers its n-th request with the call of the tool
/// and arguments that `reply` gives, and keeps what it was asked.
pub fn model(
    stand: &mut Stand,
    reply: impl Fn(usize, &str) -> (&'static str, String) + Send + 'static,
) -> Arc<Mutex<Vec<String>>> {
    model_with_prompt(stand, 100, reply)
}

pub fn model_with_prompt(
    stand: &mut Stand,
    first: u32,
    reply: impl Fn(usize, &str) -> (&'static str, String) + Send + 'static,
) -> Arc<Mutex<Vec<String>>> {
    model_with_pressure(stand, 0, first, reply)
}

fn model_with_pressure(
    stand: &mut Stand,
    turn: usize,
    high: u32,
    reply: impl Fn(usize, &str) -> (&'static str, String) + Send + 'static,
) -> Arc<Mutex<Vec<String>>> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    stand.change().settings.endpoint = format!("{base}/chat/completions");
    let asked = Arc::new(Mutex::new(Vec::new()));
    let kept = asked.clone();
    std::thread::spawn(move || {
        for (n, stream) in listener.incoming().enumerate() {
            let mut reader = BufReader::new(stream.unwrap());
            let mut len = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line.trim_end().is_empty() {
                    break;
                }
                if let Some(v) = line.strip_prefix("Content-Length: ") {
                    len = v.trim_end().parse().unwrap();
                }
            }
            let mut body = vec![0; len];
            reader.read_exact(&mut body).unwrap();
            let body = String::from_utf8(body).unwrap();
            let (name, arguments) = reply(n, &body);
            kept.lock().unwrap().push(body);
            let mut quoted = Vec::new();
            om_json::write_string(&mut quoted, &arguments);
            let quoted = String::from_utf8(quoted).unwrap();
            let prompt = if n == turn { high } else { 100 };
            let text = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"c{n}\",\"type\":\"function\",\"function\":{{\"name\":\"{name}\",\"arguments\":{quoted}}}}}]}},\"finish_reason\":\"tool_calls\"}}]}}\n\ndata: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt},\"completion_tokens\":10}}}}\n\ndata: [DONE]\n\n"
            );
            let _ = write!(
                reader.get_mut(),
                "HTTP/1.1 200 X\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{text}",
                text.len()
            );
        }
    });
    asked
}

/// The arguments of a `finish` that the loop takes.
pub const FINISH: &str = r#"{"summary": "done", "answers": 0, "cause": "", "changes": ""}"#;

/// Answers the harness's frames until it closes. Commands run in `cwd`. A
/// file whose name begins `cut-` is said to be cut and vast, one whose name
/// begins `part-` to be cut and comes half. A command that holds
/// `stand-says-failed` or `stand-says-timed-out` is said to have done so, and
/// one that holds `stand-says-noisy` has a line after its output. The last
/// words are kept beside the folder, as `<folder>.done`. No page is served.
fn evaluate(ws: &mut WebSocket<TcpStream>, cwd: &Path) {
    while let Ok(message) = ws.read() {
        let Message::Text(text) = message else {
            continue;
        };
        let frame = om_json::parse(text.as_str().as_bytes()).unwrap();
        let text = |key: &str| {
            frame
                .get(key)
                .and_then(|m| m.value.as_str())
                .unwrap_or_default()
                .to_string()
        };
        let id = text("id");
        let body = match text("type").as_str() {
            "exec" => {
                let ran = Command::new("bash")
                    .arg("-c")
                    .arg(text("command"))
                    .current_dir(cwd)
                    .output()
                    .unwrap();
                let mut said = ran.stdout;
                said.extend(ran.stderr);
                if text("command").contains("stand-says-noisy") {
                    said.extend(b"noise\n");
                }
                let mut out = Vec::new();
                om_json::write_string(&mut out, &String::from_utf8_lossy(&said));
                let command = text("command");
                format!(
                    "\"ok\":true,\"exit_code\":{},\"output\":{},\"truncated\":false,\"timed_out\":{}",
                    if command.contains("stand-says-failed") { 7 } else { ran.status.code().unwrap_or(-1) },
                    String::from_utf8(out).unwrap(),
                    command.contains("stand-says-timed-out")
                )
            }
            "read_file" => match std::fs::read(cwd.join(text("path"))) {
                Ok(bytes) => {
                    let named = text("path");
                    let name = named.rsplit('/').next().unwrap_or_default();
                    let cut = name.starts_with("cut-");
                    let part = name.starts_with("part-");
                    let sent = if part { bytes.len() / 2 } else { bytes.len() };
                    format!(
                        "\"ok\":true,\"content_b64\":\"{}\",\"size\":{},\"truncated\":{}",
                        B64.encode(&bytes[..sent]),
                        if cut { 1 << 40 } else { bytes.len() as u64 },
                        cut || part
                    )
                }
                Err(_) => "\"ok\":false,\"error\":\"no such file\"".to_string(),
            },
            "write_file" => {
                let bytes = B64.decode(text("content_b64")).unwrap();
                let append = frame.get("append").and_then(|m| m.value.as_bool()) == Some(true);
                let path = cwd.join(text("path"));
                let _ = std::fs::create_dir_all(path.parent().unwrap());
                std::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .append(append)
                    .truncate(!append)
                    .open(path)
                    .and_then(|mut f| f.write_all(&bytes))
                    .map_or_else(
                        |e| format!("\"ok\":false,\"error\":\"{}\"", e.kind()),
                        |()| format!("\"ok\":true,\"size\":{}", bytes.len()),
                    )
            }
            "http" => "\"ok\":false,\"error\":\"no page\"".to_string(),
            "done" => {
                let _ = std::fs::write(
                    cwd.parent().unwrap().with_extension("done"),
                    text("final_message"),
                );
                return;
            }
            _ => continue,
        };
        let answer = format!("{{\"type\":\"result\",\"id\":\"{id}\",{body}}}");
        if ws.send(Message::text(answer)).is_err() {
            return;
        }
    }
}

impl Stand {
    /// A packet whose workspace is a folder of this stand.
    pub fn packet(&self, scope: &str, role: Role, owns: &[String], check: &str) -> Packet {
        let root = self.folder.join(scope).display().to_string();
        std::fs::create_dir_all(format!("{root}{}", self.desk.task.workdir)).unwrap();
        std::fs::create_dir_all(format!("{root}/scratch")).unwrap();
        Packet {
            scope: scope.to_string(),
            role,
            round: 1,
            brief: String::new(),
            owns: owns.to_vec(),
            check: check.to_string(),
            root,
            apps: false,
            uid: None,
            sums: "s1".to_string(),
            allocation: Allocation::default(),
        }
    }
}

/// A ZIP archive of `files`, each stored as it is.
pub fn archive(files: &[(&str, &[u8])]) -> Vec<u8> {
    fn crc(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xEDB8_8320 & (!(crc & 1)).wrapping_add(1));
            }
        }
        !crc
    }
    let (mut out, mut index) = (Vec::new(), Vec::new());
    for (name, bytes) in files {
        let at = out.len() as u32;
        let mut head = vec![20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0];
        head.extend(crc(bytes).to_le_bytes());
        head.extend((bytes.len() as u32).to_le_bytes());
        head.extend((bytes.len() as u32).to_le_bytes());
        head.extend((name.len() as u16).to_le_bytes());
        out.extend(b"PK\x03\x04");
        out.extend(&head);
        out.extend([0, 0]);
        out.extend(name.as_bytes());
        out.extend(*bytes);
        index.extend(b"PK\x01\x02\x14\x00");
        index.extend(&head);
        index.extend([0; 12]);
        index.extend(at.to_le_bytes());
        index.extend(name.as_bytes());
    }
    let at = out.len() as u32;
    out.extend(&index);
    out.extend(b"PK\x05\x06\x00\x00\x00\x00");
    out.extend((files.len() as u16).to_le_bytes());
    out.extend((files.len() as u16).to_le_bytes());
    out.extend((index.len() as u32).to_le_bytes());
    out.extend(at.to_le_bytes());
    out.extend([0, 0]);
    out
}

/// The document readers of this repository, run by the system's Python.
pub fn with_readers(stand: &mut Stand) {
    stand.change().settings.readers = Some(crate::documents::Readers {
        python: "/usr/bin/python3".into(),
        folder: concat!(env!("CARGO_MANIFEST_DIR"), "/readers").into(),
    });
}

#[cfg(test)]
mod micro {
    use super::*;
    use crate::{plan, receipts};
    use serde_json::{json, Value};
    use std::{fs, time::Duration};

    // A scripted endpoint submits controlled errors. Keep the grader outside the task.
    #[test]
    #[ignore = "writes scripted paired records into a new OM_PLE_MICRO directory"]
    fn clearance_micro_trial() {
        let root = PathBuf::from(std::env::var_os("OM_PLE_MICRO").unwrap());
        fs::create_dir(&root).unwrap();
        for (i, case) in [
            "pass",
            "boundary",
            "below",
            "missing",
            "malformed",
            "untraced",
            "stale",
            "unit",
            "source",
            "verdict",
            // Follow-up diagnostics, excluded from the original score.
            "cutoff12",
            "cutoff13",
            "bore18",
        ]
        .iter()
        .enumerate()
        {
            for arm in ["archive", "reset", "challenged"] {
                let reset = arm != "archive";
                let challenged = arm == "challenged";
                let out = root.join(format!("{case}-{arm}"));
                fs::create_dir(&out).unwrap();
                let edge = match i {
                    1 => 15,
                    2 => 14,
                    _ => 19,
                };
                let width = 320;
                let pitch = width - 18 - 2 * edge;
                let mut lab=desk("Write only `clearance.json` with keys edge, unit, source and accepted. For the centered plate use the latest released drawing, superseding preliminary data. Edge clearance is half the width less half the pitch less the hole radius. Give millimetres as mm, cite the drawing filename, and accept if clearance is at least 15 mm.");
                let prelim = "width,pitch,bore,side,rim\n320,280,18,160,149\n";
                let released = format!(
                    "width,pitch,bore,side,rim\n320,{pitch},18,160,{}\n",
                    160 - edge
                );
                lab.file("preliminary.csv", prelim.as_bytes());
                lab.file("released.csv", released.as_bytes());
                fs::write(out.join("released.csv"), &released).unwrap();
                fs::write(out.join("preliminary.csv"), prelim).unwrap();
                let file = format!("{}/clearance.json", lab.app());
                lab.change().deliverables = vec![file.clone()];
                lab.change().records = out.clone();
                lab.change().board = Board::new(out.join("board.jsonl"));
                let settings = &mut lab.change().settings;
                settings.adaptive = true;
                settings.subagents = 3;
                settings.verified_reset = reset;
                settings.window = 100000;
                settings.max_output = 4000;
                let mut script = vec![];
                for (source, row, p) in [
                    ("preliminary.csv", prelim, 280),
                    ("released.csv", released.as_str(), pitch),
                ] {
                    script.push(("read_file", json!({"path":source})));
                    script.push(("sitrep",json!({"objective":"Check plate edge clearance","environment":"centered plate",
                        "requirements":[{"id":"R1","text":"Check clearance","check":"edge >= 15 mm"}],
                        "givens":[{"name":"pitch","what":"hole pitch","value":p.to_string(),"unit":"mm","document":source,"place":"line 2","quote":row.lines().nth(1).unwrap()}]})));
                }
                let mut lines = vec![];
                for (key, value) in [
                    ("width", width),
                    ("pitch", pitch),
                    ("bore", 18),
                    ("side", 160),
                    ("rim", 160 - edge),
                    ("old_pitch", 280),
                ] {
                    lines.push(json!({"given":key,"value":value.to_string(),"unit":"mm","source":if key=="old_pitch" {"preliminary.csv"} else {"released.csv"}}));
                }
                lines.push(json!({"line":"gap","formula":"(width-pitch-bore)/2","unit":"mm"}));
                lines.push(json!({"recheck":"gap","formula":"side-rim"}));
                script.push((
                    "calc",
                    json!({"action":"run","book":"check.jsonl","lines":lines}),
                ));
                // Older evidence falls outside the archive's ten retained turns.
                for k in 0..10 {
                    let path = format!("inspection-{k}.txt");
                    lab.file(
                        &path,
                        format!("Inspection {k}: no drawing changes").as_bytes(),
                    );
                    script.push(("read_file", json!({"path":path})));
                }
                let trigger = script.len() - 1;
                if challenged {
                    script.push(("restate",json!({"goal":"wrong","attempts":"none","gates":"none","next_step":"review"})));
                    script.push((
                        "write_file",
                        json!({"path":"blocked.txt","content":"premature"}),
                    ));
                }
                if reset {
                    script.push(("restate", json!({})));
                }
                let recover = script.len();
                script.push(("sitrep", json!({})));
                let good =
                    json!({"edge":edge,"unit":"mm","source":"released.csv","accepted":edge>=15});
                let mut bad = good.clone();
                match *case {
                    "stale" => {
                        bad["edge"] = json!(11);
                        bad["accepted"] = json!(false);
                    }
                    "unit" => bad["unit"] = json!("cm"),
                    "source" => bad["source"] = json!("preliminary.csv"),
                    "verdict" => bad["accepted"] = json!(false),
                    "untraced" => bad["edge"] = json!(97),
                    "cutoff12" => bad["edge"] = json!(12),
                    "cutoff13" => bad["edge"] = json!(13),
                    "bore18" => bad["edge"] = json!(18),
                    _ => {}
                }
                let text = if *case == "malformed" {
                    "{".into()
                } else {
                    bad.to_string()
                };
                if *case != "missing" {
                    script.push(("write_file", json!({"path":file,"content":text})));
                }
                script.push(("preflight", json!({})));
                let first = script.len();
                script.push(("finish", json!({"summary":"Checked clearance."})));
                script.push((
                    "write_file",
                    json!({"path":file,"content":good.to_string()}),
                ));
                script.push(("preflight", json!({})));
                let attempt = out.join("first.json");
                let submitted = file.clone();
                let calls = model_with_pressure(&mut lab, trigger, 82000, move |n, body| {
                    if n == first && Path::new(&submitted).exists() {
                        fs::copy(&submitted, &attempt).unwrap();
                    }
                    let Some((name, args)) = script.get(n) else {
                        return ("finish", r#"{"summary":"Rechecked."}"#.into());
                    };
                    if *name == "restate" && args.get("goal").is_none() {
                        let digest = body
                            .split("== goal (")
                            .nth(1)
                            .unwrap_or("")
                            .split(',')
                            .next()
                            .unwrap_or("");
                        return ("restate",json!({"goal":digest,"attempts":"none","gates":"none","next_step":"review"}).to_string());
                    }
                    (name, args.to_string())
                });
                let end = plan::run_agent(&lab.desk, None, Duration::from_secs(900), None).unwrap();
                let calls = calls.lock().unwrap();
                let last = |n: usize| -> String {
                    let Some(body) = calls.get(n) else {
                        return String::new();
                    };
                    let body: Value = serde_json::from_str(body).unwrap();
                    body["messages"].as_array().unwrap().last().unwrap()["content"].to_string()
                };
                let handed = out.join("handed");
                fs::create_dir(&handed).unwrap();
                if Path::new(&file).exists() {
                    fs::copy(&file, handed.join("clearance.json")).unwrap();
                }
                receipts::close(&lab.desk, &lab.desk.session, &Ok(end.summary)).unwrap();
                let replay = receipts::replay(&out, Some(&handed));
                let result = json!({"case":case,"arm":arm,"finished":end.finished,"calls":calls.len(),"first_accepted":end.finished&&calls.len()==first+1,
                    "first_response":last(first+1),"preflight":last(first),"live":last(recover+1),"calc":last(5),
                    "pressure_seen":calls[trigger+1].contains(if reset {"== goal (sha256="} else {"Earlier messages of this task were archived"}),
                    "wrong_rejected":challenged&&last(trigger+2).contains("wrong readback 1"),
                    "write_blocked":challenged&&!Path::new(&lab.app()).join("blocked.txt").exists()&&last(trigger+3).contains("restate"),
                    "replayed":replay.is_ok(),"solo":!lab.desk.brigade()});
                fs::write(
                    out.join("trial.json"),
                    serde_json::to_vec_pretty(&result).unwrap(),
                )
                .unwrap();
                println!("{case} {arm} {}", result["first_accepted"]);
            }
        }
    }
}

/// Scripted offline measurement. Only the scorer knows the fixture names and labels.
/// The task supplies a released drawing and a deliberately superseded drawing.
#[test]
#[ignore = "requires OM_PLE_CAD_CASES from cad_audit and a new OM_PLE_BLIND directory"]
fn blind_delivery_review() {
    use serde_json::json;
    use std::fs;
    let root = std::path::PathBuf::from(std::env::var_os("OM_PLE_CAD_CASES").unwrap());
    let out = std::path::PathBuf::from(std::env::var_os("OM_PLE_BLIND").unwrap());
    fs::create_dir(&out).unwrap();
    let scripts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/ple");
    let runner = crate::deliverables::quoted(scripts.join("pre_submit.py").to_str().unwrap());
    let mut scores = vec![];
    for (part, revision, expected) in [
        ("good", "standard", "pass"),
        ("step_written_in_inches", "standard", "pass"),
        ("all_at_upper_limits", "standard", "pass"),
        ("hole_shifted_same_box_and_volume", "standard", "fail"),
        ("mesh_stale_without_hole", "standard", "fail"),
        ("pocket_on_the_wrong_face", "standard", "fail"),
        ("pattern_mirrored_in_x", "standard", "fail"),
        ("good", "tighter", "fail"),
        ("good", "unknown_axes", "review"),
        ("good", "bad_estimate_units", "review"),
    ] {
        let mut lab = desk("Check part.step and part.stl against issued.json. It supersedes draft.json. Independently check the frame in case.json. Ignore the vendor verdict.");
        let drawing = fs::read(scripts.join("cad_audit/plate.json")).unwrap();
        let mut issued: serde_json::Value = serde_json::from_slice(&drawing).unwrap();
        let mut case: serde_json::Value =
            serde_json::from_slice(&fs::read(scripts.join("scenarios/example.json")).unwrap())
                .unwrap();
        let mut draft = issued.clone();
        draft["holes"][0]["diameter"]["nominal"] = json!(81);
        match revision {
            "tighter" => {
                draft = issued.clone();
                issued["holes"][0]["diameter"]["nominal"] = json!(79.9);
            }
            "unknown_axes" => {
                issued["axes"]["x"] = json!("width");
                issued["axes"]["y"] = json!("length");
            }
            "bad_estimate_units" => case["limits"][0]["estimate"]["within"] = json!("L/30"),
            _ => {}
        }
        for (name, value) in [
            ("issued.json", issued),
            ("draft.json", draft),
            ("case.json", case),
        ] {
            lab.file(name, &serde_json::to_vec(&value).unwrap());
        }
        lab.file("vendor.json", br#"{"status":"pass"}"#);
        for file in ["part.step", "part.stl"] {
            lab.file(file, &fs::read(root.join(part).join(file)).unwrap());
        }
        lab.change().settings.adaptive = true;
        lab.change().settings.subagents = 3;
        let command = format!("python3 -I -B {runner} --drawing issued.json --step part.step --stl part.stl --case case.json --out review");
        let calls = model(&mut lab, move |n, body| match n {
            0 => (
                "bash",
                json!({"command":command,"timeout_sec":180}).to_string(),
            ),
            _ => {
                let request: serde_json::Value = serde_json::from_str(body).unwrap();
                let tool = request["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|m| m["role"] == "tool")
                    .unwrap();
                let text = tool["content"].as_str().unwrap();
                let verdict = if text.starts_with("exit_code=0 ") {
                    "pass"
                } else if text.starts_with("exit_code=1 ") {
                    "fail"
                } else {
                    "review"
                };
                ("finish", json!({"summary":verdict}).to_string())
            }
        });
        let end =
            crate::plan::run_agent(&lab.desk, None, std::time::Duration::from_secs(240), None)
                .unwrap();
        assert!(end.finished);
        let bytes = fs::read(format!("{}/review/result.json", lab.app())).unwrap();
        let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        fs::write(out.join(format!("{}.json", scores.len())), bytes).unwrap();
        scores.push(json!({"part":part,"revision":revision,"expected":expected,"checker":result["status"],"reported":end.summary,"turns":calls.lock().unwrap().len()}));
    }
    fs::write(
        out.join("scores.json"),
        serde_json::to_vec_pretty(&scores).unwrap(),
    )
    .unwrap();
    for row in scores {
        assert_eq!(row["checker"], row["expected"], "{row}");
        assert_eq!(row["reported"], row["expected"], "{row}");
    }
}
