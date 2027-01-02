//! The server end to end, over real sockets: a stand-in evaluator on one
//! side and a stand-in model endpoint on the other. The loop, the protocol,
//! the tools and both edges between them are the ones an entry runs.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. The stand-ins say what the kit's
//! `docs/protocol.md` and `docs/models.md` say an evaluator and a gateway
//! say; they test the plumbing and measure nothing.

mod common;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use common::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::{Duration, Instant};

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n-not-really-a-picture";

#[test]
fn a_context_refusal_preserves_the_prompt_and_reduces_the_reply_budget() {
    let (base, asked) = model(|n, _| match n {
        0 | 1 => (
            400,
            r#"{"error":{"code":"context_length_exceeded"}}"#.into(),
        ),
        _ => call("a", "finish", json!({"summary":"done"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "done", "{:?}", seen.logs);
    let asked = asked.lock().unwrap();
    // A subsequent turn answers the existing missing-calculation reminder.
    assert_eq!(asked.len(), 4);
    for pair in asked[..3].windows(2) {
        assert_eq!(pair[0]["messages"], pair[1]["messages"]);
        assert_eq!(
            pair[1]["max_tokens"],
            (pair[0]["max_tokens"].as_u64().unwrap() / 2).max(512)
        );
    }
}

#[test]
fn the_lead_can_find_and_repair_invalid_json_before_finishing() {
    let (base, asked) = model(|n, _| match n {
        0 => call(
            "a",
            "write_file",
            json!({"path":"/app/results.json","content":"{"}),
        ),
        1 => call("b", "preflight", json!({})),
        2 => call("c", "finish", json!({"summary":"premature"})),
        3 => call(
            "d",
            "write_file",
            json!({"path":"/app/results.json","content":"{}"}),
        ),
        _ => call("e", "finish", json!({"summary":"repaired"})),
    });
    let mut ws = connect("gemini-test", &base);
    let mut first = task(3600, json!([]));
    first["instruction"] = json!("Write one file, `/app/results.json`, holding a JSON object.");
    send(&mut ws, first);
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "repaired", "{:?}", seen.logs);
    let asked = asked.lock().unwrap();
    assert!(asked[2]["messages"]
        .to_string()
        .contains("JSON decode failed"));
    assert!(asked[3]["messages"]
        .to_string()
        .contains("Repair the output"));
}

#[test]
fn a_task_runs_from_its_first_frame_to_done() {
    let (base, asked) = model(|n, _| match n {
        0 => (429, r#"{"error":{"message":"slow down"}}"#.to_string()),
        1 => call("a", "bash", json!({"command": "ls"})),
        2 => call(
            "b",
            "write_file",
            json!({"path": "out.md", "content": "mass 10\n"}),
        ),
        3 => call(
            "c",
            "edit_file",
            json!({"path": "out.md", "old": "10", "new": "19.6"}),
        ),
        4 => call("d", "view_image", json!({"path": "plan.png"})),
        5 => call("e", "mcp_find", json!({"query": "mass"})),
        6 => call(
            "f",
            "mcp_call",
            json!({"server": "cad", "tool": "beam_mass", "arguments": {"length": 2.5}}),
        ),
        7 => call("g", "read_file", json!({"path": "missing.txt"})),
        _ => call("h", "finish", json!({"summary": "The mass is 19.6 kg."})),
    });
    let mut ws = connect("gemini-test", &base);
    let servers = json!([{"name": "cad", "transport": "streamable-http", "url": "http://127.0.0.1:8000/mcp"}]);
    send(&mut ws, task(3600, servers));
    let files = HashMap::from([("plan.png".to_string(), PNG.to_vec())]);
    let seen = evaluate(&mut ws, files);

    assert_eq!(seen.done, "The mass is 19.6 kg.", "logs: {:?}", seen.logs);
    // How the working directory stood is read before the model is asked.
    assert!(seen.commands[0].starts_with("date "), "{:?}", seen.commands);
    assert!(
        seen.commands[1].starts_with("find '/app' "),
        "{:?}",
        seen.commands
    );
    assert_eq!(seen.commands[2..], ["ls"]);
    assert_eq!(seen.files["out.md"], b"mass 19.6\n");
    // The first finish is refused: nothing was worked in the calculator.
    assert_eq!(seen.usage.len(), 9);
    assert_eq!(seen.usage[0]["cache_read_tokens"], 40);
    assert!(!seen.logs.concat().contains("test-key"));

    let asked = asked.lock().unwrap();
    let first = &asked[1];
    assert_eq!(asked[0], *first, "a retry asks the same");
    assert_eq!(first["stream"], true);
    assert!(first.get("temperature").is_none());
    let prompt = first["messages"][1]["content"].as_str().unwrap();
    assert!(prompt.starts_with("Size the beam."));
    assert!(prompt.contains("- cad: beam_mass"));

    let last = asked.last().unwrap()["messages"].as_array().unwrap();
    // Every request but the retried one only adds to the one before it.
    for pair in asked[1..].windows(2) {
        let (a, b) = (&pair[0]["messages"], &pair[1]["messages"]);
        let a = a.as_array().unwrap();
        assert_eq!(a[..], b.as_array().unwrap()[..a.len()]);
    }
    // The endpoint's id and signature go back with the call they came on.
    let sent = &last[2]["tool_calls"][0];
    assert_eq!(sent["id"], "a");
    assert_eq!(
        sent["extra_content"]["google"]["thought_signature"],
        "sig-a"
    );
    assert_eq!(last[3]["tool_call_id"], "a");
    let results: Vec<&str> = last
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["content"].as_str().unwrap())
        .collect();
    assert!(results[0].starts_with("exit_code=0"));
    assert!(results[0].ends_with("ran ls"));
    assert!(results[4].contains("\"length\""));
    assert_eq!(results[5], "19.6 kg");
    assert!(results[6].contains("no such file"));
    let picture = last
        .iter()
        .find_map(|m| m["content"][0]["image_url"]["url"].as_str())
        .unwrap();
    assert_eq!(
        picture,
        format!("data:image/png;base64,{}", B64.encode(PNG))
    );
}

#[test]
fn a_model_with_no_eyes_is_offered_none() {
    let (base, asked) = model(|_, _| call("a", "finish", json!({"summary": "ok"})));
    let mut ws = connect("Beam-1.0-501B-A23B", &base);
    send(&mut ws, task(3600, json!([])));
    assert_eq!(evaluate(&mut ws, HashMap::new()).done, "ok");
    let asked = asked.lock().unwrap();
    let names: Vec<&str> = asked[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "finish",
            "preflight",
            "bash",
            "read_file",
            "write_file",
            "edit_file",
            "calc",
            "find_files",
            "engineering_verify",
            "graph",
            "constraints",
            "recall"
        ]
    );
}

#[test]
fn a_refused_request_still_ends_in_done() {
    let (base, _) = model(|_, _| (400, r#"{"error":{"message":"no such model"}}"#.to_string()));
    let mut ws = connect("claude-test", &base);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert!(seen.done.starts_with("No final answer was made"));
    assert!(
        seen.logs.concat().contains("no such model"),
        "logs: {:?}",
        seen.logs
    );
}

#[test]
fn when_the_time_is_up_the_model_is_asked_for_its_answer() {
    let (base, asked) = model(|n, body| {
        if body["tool_choice"] == "none" {
            return say("Half done: the mass is 19.6 kg.");
        }
        std::thread::sleep(Duration::from_millis(300));
        call(
            &format!("c{n}"),
            "bash",
            json!({"command": format!("step {n}")}),
        )
    });
    let mut ws = connect("gemini-test", &base);
    let started = Instant::now();
    send(&mut ws, task(10, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(
        seen.done, "Half done: the mass is 19.6 kg.",
        "logs: {:?}",
        seen.logs
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    let asked = asked.lock().unwrap();
    // The tools stay, so the endpoint takes the calls of the history.
    assert_eq!(asked.last().unwrap()["tools"], asked[0]["tools"]);
}

/// A run that used all its time still says the numbers it proved, and its
/// receipt still knows the files it left.
#[test]
fn a_run_out_of_time_keeps_its_results_and_its_files_in_the_receipt() {
    let (base, _) = model(move |n, body| {
        if body["tool_choice"] == "none" {
            return say("Out of time.");
        }
        let file = json!({"path": "/app/results.json", "content": "{\"P\": 20}"});
        let lines = json!([
            {"given": "a", "value": "10", "unit": "lb", "document": "assumed", "clause": "chosen"},
            {"line": "P", "formula": "2*a", "unit": "lb"},
            {"recheck": "P", "formula": "sqrt(2*a*2*a)"}]);
        match n {
            0 => call("a", "write_file", file),
            1 => call(
                "b",
                "calc",
                json!({"action": "run", "book": "notes/book.jsonl", "lines": lines}),
            ),
            _ => {
                std::thread::sleep(Duration::from_millis(300));
                call(
                    &format!("c{n}"),
                    "bash",
                    json!({"command": format!("step {n}")}),
                )
            }
        }
    });
    let (mut ws, dir) = connect_keeping("gemini-test", &base, &[], true);
    let mut first = task(10, json!([]));
    first["instruction"] = json!("Write one file, `/app/results.json`, holding P.");
    send(&mut ws, first);
    let seen = evaluate(&mut ws, HashMap::new());
    assert!(seen.done.starts_with("Out of time."), "{}", seen.done);
    assert!(seen.done.ends_with("- P = 20 lb\n"), "{}", seen.done);
    let kept = records_after(ws, &dir);
    let facts = std::fs::read(kept[0].join("facts.json")).unwrap();
    let facts: Value = serde_json::from_slice(&facts).unwrap();
    let files = facts["files"].as_str().unwrap_or_default();
    assert!(files.contains("/app/results.json"), "{}", facts["files"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_missing_deliverable_is_named_until_the_end() {
    let (base, asked) = model(|n, body| {
        if body["tool_choice"] == "none" {
            return say("");
        }
        std::thread::sleep(Duration::from_millis(300));
        call(
            &format!("c{n}"),
            "bash",
            json!({"command": format!("step {n}")}),
        )
    });
    let mut ws = connect("gemini-test", &base);
    let mut first = task(20, json!([]));
    first["instruction"] =
        json!("Read `/app/loads.csv`. Write one file, `/app/results.json`, holding the mass.");
    send(&mut ws, first);
    let mut inputs = HashMap::new();
    inputs.insert("/app/loads.csv".to_string(), b"span,4\n".to_vec());
    let seen = evaluate(&mut ws, inputs);
    // No answer came, so the state of the file the task asked for is said.
    assert!(
        seen.done.starts_with("No final answer was made"),
        "{}",
        seen.done
    );
    assert!(
        seen.done.contains("/app/results.json (not written)"),
        "{}",
        seen.done
    );
    let asked = asked.lock().unwrap();
    let opening = asked[0]["messages"].to_string();
    assert!(opening.contains("Files the task asks for, which do not exist yet: /app/results.json."));
    assert!(!opening.contains("exist yet: /app/loads.csv"));
    let last = asked.last().unwrap()["messages"].to_string();
    assert!(
        last.contains("Notice from the harness: 25% of the work time is used and these deliverables are missing or empty: /app/results.json."),
        "{last}"
    );
}

/// One command does not take the time of all that is still to be done, and
/// less than that late in a run that has not written the file asked for.
#[test]
fn one_command_gets_a_share_of_the_time_left() {
    let one = |limit: u64, wait: u64, file: &'static str, most: u64| {
        let (base, _) = model(move |n, _| match n {
            0 => {
                std::thread::sleep(Duration::from_secs(wait));
                let ask = json!({"command": "step", "timeout_sec": 600});
                call("a", "bash", ask)
            }
            1 if !file.is_empty() => {
                call("b", "write_file", json!({"path": file, "content": "{}"}))
            }
            _ => call("c", "finish", json!({"summary": "ok"})),
        });
        let mut ws = connect("gemini-test", &base);
        let mut first = task(limit, json!([]));
        if !file.is_empty() {
            first["instruction"] = json!(format!("Write one file, `{file}`, holding P."));
        }
        send(&mut ws, first);
        let seen = evaluate(&mut ws, HashMap::new());
        let at = seen.commands.iter().position(|c| c == "step").unwrap();
        let given = seen.given[at];
        assert!((most - 2..=most).contains(&given), "{limit}: {given} s");
    };
    std::thread::scope(|all| {
        // A quarter of 3510 s is more than the evaluator allows.
        all.spawn(|| one(3600, 0, "", 600));
        all.spawn(|| one(400, 0, "", 80));
        all.spawn(|| one(44, 18, "", 17));
        all.spawn(|| one(44, 18, "/app/results.json", 15));
    });
}

#[test]
fn numbers_are_worked_in_the_calculator_and_kept_in_a_workbook() {
    let lines = json!([
        {"given": "q", "value": 250, "unit": "psf", "document": "standard", "clause": "live load table"},
        {"given": "f", "value": "15", "unit": "psf", "document": "assumed", "clause": "dead load"},
        {"given": "s", "value": "12", "unit": "ft", "document": "assumed", "clause": "span"},
        {"line": "P", "formula": "(q + f) * s**2", "unit": "lb"}
    ]);
    let (base, asked) = model(move |n, _| match n {
        0 => call(
            "a",
            "calc",
            json!({"action": "run", "book": "notes/book.jsonl", "lines": lines}),
        ),
        1 => call(
            "b",
            "calc",
            json!({"action": "run", "book": "notes/book.jsonl",
            "lines": [{"recheck": "P", "formula": "q*s*s + f*s*s"}]}),
        ),
        2 => call(
            "c",
            "calc",
            json!({"action": "open", "book": "notes/book.jsonl"}),
        ),
        3 => call(
            "d",
            "calc",
            json!({"action": "run", "book": "notes/book.jsonl",
            "lines": [{"line": "W", "formula": "P * 1.6", "unit": "lb"}]}),
        ),
        _ => call("e", "finish", json!({"summary": "P = 38160 lb"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(
        seen.done,
        "P = 38160 lb\n\nResults of the computation workbook, each reached again by another formula from the same inputs:\n- P = 38160 lb\n"
    );
    let book = String::from_utf8(seen.files["notes/book.jsonl"].clone()).unwrap();
    assert_eq!(book.lines().count(), 5, "{book}");
    assert!(book.contains(r#""recheck":"P","formula":"q*s*s + f*s*s","shows":"agrees""#));
    let asked = asked.lock().unwrap();
    let said = asked.last().unwrap()["messages"].to_string();
    assert!(said.contains("P = 38160 lb"), "{said}");
    assert!(said.contains("4 lines, 0 may not be used yet"), "{said}");
    assert!(
        said.contains("the bare number 1.6 needs a source"),
        "{said}"
    );
    // Nobody works the task a second time unless the entry says so.
    let offered = asked[0]["tools"].to_string();
    assert!(!offered.contains("second_route"), "{offered}");
    // The refused line was not written.
    assert!(!book.contains("\"W\""));
    // The system prompt carries the rule.
    assert!(asked[0]["messages"][0]["content"]
        .to_string()
        .contains("Never do arithmetic in your head"));
}

/// Every format the tool names, read by the real readers for a model that asks
/// for them. It needs their Python, set up as `entry/install.sh` sets it up:
/// `OM_PLE_PYTHON=<venv>/bin/python cargo test -p om-ple --test serve -- --ignored`.
#[test]
#[ignore = "needs the readers' Python: set OM_PLE_PYTHON"]
fn the_model_reads_every_kind_of_document() {
    let python = std::env::var("OM_PLE_PYTHON").expect("OM_PLE_PYTHON names the readers' Python");
    let readers = concat!(env!("CARGO_MANIFEST_DIR"), "/readers");
    // A file and a line of it, with its place, that the reading must hold.
    let expected = [
        ("ufc_3_520_01.pdf", "page=15 line=13\t", "480Y/277"),
        (
            "eia_table.xlsx",
            "sheet=epa_04_01 cell=A1\t",
            "Table 4.1. Count of Electric Power Industry",
        ),
        ("femp_uesc_task_order.docx", "revision: ", "DRAFT"),
        ("ezdxf_text.dxf", "block=att_block", "VALUE-rotated"),
        (
            "beam-standard-case.ifc",
            "entity=IFCBEAMSTANDARDCASE\t",
            "extruded 2000",
        ),
        ("noaa_USW00003145_head31.csv", "row=1 col=1\t", "STATION"),
        ("cpython_msg_07.eml", "header=From\t", "Barry"),
        ("SOURCES.txt", "line=6", "Licence"),
    ];
    let files: HashMap<String, Vec<u8>> = expected
        .iter()
        .map(|(name, ..)| {
            let bytes = std::fs::read(format!("{readers}/tests/data/{name}")).unwrap();
            (format!("/app/{name}"), bytes)
        })
        .collect();
    let (base, asked) = model(move |n, _| match expected.get(n) {
        Some((name, ..)) => call(
            &format!("r{n}"),
            "read_document",
            json!({"path": format!("/app/{name}")}),
        ),
        None => call("end", "finish", json!({"summary": "Read."})),
    });
    let settings = [
        ("OM_PLE_SUBAGENTS", "0"),
        ("OM_PLE_PYTHON", python.as_str()),
        ("OM_PLE_READERS", readers),
    ];
    let (mut ws, _) = connect_keeping("gemini-test", &base, &settings, false);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, files);
    let asked = asked.lock().unwrap();
    for (n, (name, place, words)) in expected.iter().enumerate() {
        // What the model is shown, in the request after its call.
        let shown = asked[n + 1]["messages"].to_string();
        assert!(
            shown.contains(&format!("/app/{name}: its whole text is in")),
            "{name} was not shown"
        );
        // The whole text, left where the message says.
        let (_, kept) = seen
            .files
            .iter()
            .find(|(path, _)| {
                path.starts_with("/tmp/documents/") && path.ends_with(&format!("{name}.txt"))
            })
            .unwrap_or_else(|| panic!("{name}: no text was kept"));
        let kept = String::from_utf8(kept.clone()).unwrap();
        assert!(
            kept.lines()
                .any(|line| line.contains(place) && line.contains(words)),
            "{name}: no line has {place:?} and {words:?}"
        );
    }
    // The drawing has no page to quote, so it is shown as a picture too.
    let last = asked.last().unwrap()["messages"].to_string();
    assert!(last.contains("data:image/png;base64,"));
}

#[test]
fn a_cancel_ends_the_task_with_what_the_model_last_said() {
    let (base, _) = model(|n, _| {
        if n > 0 {
            std::thread::sleep(Duration::from_secs(30));
        }
        sse(&[
            json!({"choices": [{"delta": {"content": "Starting with the loads.",
                "tool_calls": [{"index": 0, "id": "a", "function":
                    {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
                "finish_reason": "tool_calls"}]}),
            usage(),
        ])
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let mut answered = false;
    while !answered {
        let frame = next(&mut ws);
        if frame["type"] == "exec" {
            send(
                &mut ws,
                json!({"type": "result", "id": frame["id"], "ok": true, "exit_code": 0,
                    "output": "", "truncated": false, "timed_out": false}),
            );
            // The first exec of a run is the harness reading the clock
            // (workspace::Opening::read); the cancel waits for the model's own
            // call, or under load it lands before the model has said anything
            // (night review 2026-12-29, as diagnosed on PR 326).
            answered = frame["command"] == "ls";
        }
    }
    std::thread::sleep(Duration::from_millis(300));
    let cancelled = Instant::now();
    send(&mut ws, json!({"type": "cancel", "reason": "timeout"}));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "Starting with the loads.");
    assert!(cancelled.elapsed() < Duration::from_secs(10));
}

/// A task that asks for `/app/results.json`.
fn results_task(seconds: u64) -> Value {
    let mut first = task(seconds, json!([]));
    first["instruction"] = json!("Write the mass to `/app/results.json`.");
    first
}

#[test]
fn a_finish_is_refused_until_the_file_is_there() {
    let (base, asked) = model(|n, _| match n {
        0 => call("a", "finish", json!({"summary": "Done, trust me."})),
        1 => call(
            "b",
            "write_file",
            json!({"path": "/app/results.json", "content": "{\"kg\": 19.6}"}),
        ),
        _ => call("c", "finish", json!({"summary": "The mass is 19.6 kg."})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, results_task(3600));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "The mass is 19.6 kg.", "logs: {:?}", seen.logs);
    assert_eq!(seen.files["/app/results.json"], b"{\"kg\": 19.6}");
    let asked = asked.lock().unwrap();
    let last = asked.last().unwrap()["messages"].to_string();
    assert!(
        last.contains("missing or empty: /app/results.json"),
        "{last}"
    );
}

#[test]
fn a_file_the_model_never_writes_does_not_hold_it_for_ever() {
    let (base, asked) = model(|n, _| {
        call(
            &format!("c{n}"),
            "finish",
            json!({"summary": "No such file is asked for."}),
        )
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, results_task(3600));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(
        seen.done, "No such file is asked for.",
        "logs: {:?}",
        seen.logs
    );
    // Three refusals over the file, one over the calculator, then taken.
    assert_eq!(asked.lock().unwrap().len(), 5);
    assert!(
        seen.logs
            .concat()
            .contains("finish is taken with /app/results.json missing or empty"),
        "logs: {:?}",
        seen.logs
    );
}

/// The settings that offer the document readers. The reader of building
/// models needs nothing but Python itself.
const READERS: [(&str, &str); 3] = [
    ("OM_PLE_SUBAGENTS", "0"),
    ("OM_PLE_PYTHON", "/usr/bin/python3"),
    (
        "OM_PLE_READERS",
        concat!(env!("CARGO_MANIFEST_DIR"), "/readers"),
    ),
];

/// A building model of this repository's own making: a yard with one shed.
/// `shed` is how the relation that puts the shed in the yard names it.
fn yard(shed: &str) -> String {
    format!(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');\n\
FILE_NAME('yard.ifc','2026-12-28T00:00:00',('om'),('om'),'om','om','');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n\
#1=IFCPROJECT('0000000000000000000001',$,'Yard',$,$,$,$,$,#2);\n#2=IFCUNITASSIGNMENT((#3));\n\
#3=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n#4=IFCSITE('0000000000000000000002',$,'Yard',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);\n\
#5=IFCBUILDING('0000000000000000000003',$,'Shed',$,$,$,$,$,.ELEMENT.,$,$,$);\n\
#6=IFCRELAGGREGATES('0000000000000000000004',$,$,$,#1,(#4));\n\
#7=IFCRELAGGREGATES('0000000000000000000005',$,$,$,#4,{shed});\nENDSEC;\nEND-ISO-10303-21;\n"
    )
}

fn yard_task() -> Value {
    let mut first = task(3600, json!([]));
    first["instruction"] = json!("Write the model of the yard to `/app/yard.ifc`.");
    first
}

/// What the recorded run of 2026-12-28 did: the model wrote a building model
/// by hand, never opened it, and said done. The reader of its format is run on
/// the file as it is at each finish, and what it cannot open is sent back with
/// the reader's own words.
#[test]
fn a_file_its_reader_cannot_open_is_sent_back_at_finish() {
    let (base, asked) = model(|n, _| match n {
        0 => call(
            "a",
            "write_file",
            json!({"path": "/app/yard.ifc", "content": yard("#5")}),
        ),
        1 => call("b", "finish", json!({"summary": "The model is written."})),
        2 => call(
            "c",
            "write_file",
            json!({"path": "/app/yard.ifc", "content": yard("(#5)")}),
        ),
        _ => call("d", "finish", json!({"summary": "The model opens."})),
    });
    let (mut ws, _) = connect_keeping("gemini-test", &base, &READERS, false);
    send(&mut ws, yard_task());
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "The model opens.", "logs: {:?}", seen.logs);
    assert_eq!(seen.files["/app/yard.ifc"], yard("(#5)").as_bytes());
    let asked = asked.lock().unwrap();
    // What the first finish was answered with.
    let told = asked[2]["messages"].to_string();
    for part in [
        "The task is not finished",
        "/app/yard.ifc: malformed: #7 IFCRELAGGREGATES: attribute 6 must be a list in brackets, and #5 stands there",
        "read_document",
    ] {
        assert!(told.contains(part), "{part:?} is not in {told}");
    }
    // The repaired file is not sent back: one refusal over the reader, one
    // over the calculator, then taken.
    assert_eq!(asked.len(), 5, "logs: {:?}", seen.logs);
    let logs = seen.logs.concat();
    assert!(!logs.contains("its reader cannot open"), "{logs}");
}

/// A reader may be wrong about a file, so it holds a run no longer than any
/// other rule, and what was let go is in the log.
#[test]
fn a_file_its_reader_cannot_open_does_not_hold_the_run_for_ever() {
    let (base, asked) = model(|n, _| match n {
        0 => call(
            "a",
            "write_file",
            json!({"path": "/app/yard.ifc", "content": yard("#5")}),
        ),
        _ => call(
            &format!("c{n}"),
            "finish",
            json!({"summary": "It is as it is."}),
        ),
    });
    let (mut ws, _) = connect_keeping("gemini-test", &base, &READERS, false);
    send(&mut ws, yard_task());
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "It is as it is.", "logs: {:?}", seen.logs);
    // The write, three refusals over the reader, one over the calculator, then taken.
    assert_eq!(asked.lock().unwrap().len(), 6);
    let logs = seen.logs.concat();
    assert!(
        logs.contains("finish is taken though its reader cannot open /app/yard.ifc: malformed: #7"),
        "{logs}"
    );
}

/// Without the readers nothing is opened, and the log says which files went
/// unopened.
#[test]
fn without_the_readers_a_model_file_is_handed_in_unopened_and_the_log_says_so() {
    let (base, asked) = model(|n, _| match n {
        0 => call(
            "a",
            "write_file",
            json!({"path": "/app/yard.ifc", "content": yard("#5")}),
        ),
        _ => call("b", "finish", json!({"summary": "The model is written."})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, yard_task());
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "The model is written.");
    // The write, one refusal over the calculator, then taken.
    assert_eq!(asked.lock().unwrap().len(), 3);
    let logs = seen.logs.concat();
    assert!(
        logs.contains(
            "/app/yard.ifc was not opened with its reader: the document readers are not installed"
        ),
        "{logs}"
    );
    // Said once, though finish was asked twice.
    assert_eq!(
        logs.matches("was not opened with its reader").count(),
        1,
        "{logs}"
    );
}

fn pictures(body: &Value) -> usize {
    body["messages"].to_string().matches("data:image/").count()
}

#[test]
fn a_picture_the_endpoint_refuses_is_left_out_and_the_task_goes_on() {
    let bad = [PNG, b"-broken"].concat();
    let bad_b64 = B64.encode(&bad);
    let (base, asked) = model(move |_, body| {
        if body["messages"].to_string().contains(&bad_b64) {
            return (
                400,
                r#"{"error":{"message":"could not process image"}}"#.to_string(),
            );
        }
        match body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .count()
        {
            0 => call("a", "view_image", json!({"path": "good.png"})),
            1 => call("b", "view_image", json!({"path": "bad.png"})),
            2 => call("c", "bash", json!({"command": "ls"})),
            _ => call("d", "finish", json!({"summary": "ok"})),
        }
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let files = HashMap::from([
        ("good.png".to_string(), PNG.to_vec()),
        ("bad.png".to_string(), bad),
    ]);
    let seen = evaluate(&mut ws, files);
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    let asked = asked.lock().unwrap();
    // Refused once, never sent again; the good picture stays.
    let sent: Vec<usize> = asked.iter().map(pictures).collect();
    assert_eq!(sent, [0, 1, 2, 1, 1, 1]);
    let last = asked.last().unwrap()["messages"].to_string();
    assert!(last.contains("refused by the model's endpoint"), "{last}");
}

#[test]
fn pictures_taken_before_are_left_out_if_nothing_else_is_taken() {
    let (base, asked) = model(|n, body| match n {
        0 => call("a", "view_image", json!({"path": "good.png"})),
        1 => call("b", "bash", json!({"command": "ls"})),
        _ if pictures(body) > 0 => (400, r#"{"error":{"message":"no"}}"#.to_string()),
        _ => call("c", "finish", json!({"summary": "ok"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let files = HashMap::from([("good.png".to_string(), PNG.to_vec())]);
    let seen = evaluate(&mut ws, files);
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    let sent: Vec<usize> = asked.lock().unwrap().iter().map(pictures).collect();
    assert_eq!(sent, [0, 1, 1, 1, 0, 0]);
}

#[test]
fn a_request_refused_once_is_asked_once_more() {
    let (base, asked) = model(|n, _| match n {
        0 => (400, r#"{"error":{"message":"try later"}}"#.to_string()),
        _ => call("a", "finish", json!({"summary": "ok"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    assert_eq!(asked.lock().unwrap().len(), 3);
}

/// A reply with neither text nor a call.
fn silence() -> (u16, String) {
    sse(&[
        json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        usage(),
    ])
}

#[test]
fn an_empty_reply_is_asked_again_with_a_word_about_it() {
    let (base, asked) = model(|_, body| {
        if body["messages"]
            .to_string()
            .contains("Your last reply was empty")
        {
            call("a", "finish", json!({"summary": "ok"}))
        } else {
            silence()
        }
    });
    let mut ws = connect("gemini-test", &base);
    let started = Instant::now();
    send(&mut ws, task(60, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    assert!(started.elapsed() < Duration::from_secs(10));
    // The word is of one request: after the refused finish it is said again.
    assert_eq!(asked.lock().unwrap().len(), 4);
    assert_eq!(seen.usage.len(), 4, "an empty reply was paid for too");
}

/// A thinking model can spend its whole output limit before its first call,
/// several times over: it is told so, and the task goes on.
#[test]
fn replies_cut_off_in_their_thinking_do_not_end_the_task() {
    let (base, asked) = model(|n, _| {
        if n < 4 {
            return sse(&[
                json!({"choices": [{"delta": {"reasoning_content": "Let me see."},
                    "finish_reason": "length"}]}),
                usage(),
            ]);
        }
        call("a", "finish", json!({"summary": "ok"}))
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(60, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    let asked = asked.lock().unwrap();
    let told = asked[4]["messages"].to_string();
    for part in ["thinking counts against that limit", "make one tool call"] {
        assert!(told.contains(part), "{part}: {told}");
    }
}

#[test]
fn an_empty_last_answer_is_asked_for_again() {
    let (base, _) = model(|n, body| {
        if body["tool_choice"] == "none" {
            return if body["messages"]
                .to_string()
                .contains("Your last reply was empty")
            {
                say("The mass is 19.6 kg.")
            } else {
                silence()
            };
        }
        std::thread::sleep(Duration::from_millis(300));
        call(
            &format!("c{n}"),
            "bash",
            json!({"command": format!("step {n}")}),
        )
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(10, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "The mass is 19.6 kg.", "logs: {:?}", seen.logs);
}

#[test]
fn a_stream_without_usage_is_asked_for_whole() {
    let (base, asked) = model(|_, body| {
        if body["stream"] == true {
            return sse(&[
                json!({"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]}),
            ]);
        }
        assert!(body.get("stream_options").is_none());
        let whole = json!({"choices": [{"message": {"role": "assistant", "content": null,
            "tool_calls": [{"id": "a", "type": "function", "function":
                {"name": "finish", "arguments": "{\"summary\":\"ok\"}"}}]},
            "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10}});
        // 201 keeps the stand-in's content type from saying it is a stream.
        (201, whole.to_string())
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(60, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    assert_eq!(asked.lock().unwrap().len(), 3);
}

#[test]
fn a_kept_record_replays_and_one_not_kept_is_removed() {
    for keep in [true, false] {
        let (base, _) = model(|n, _| match n {
            0 => call("a", "bash", json!({"command": "ls"})),
            _ => call("b", "finish", json!({"summary": "ok"})),
        });
        let (mut ws, dir) = connect_keeping("gemini-test", &base, &[], keep);
        send(&mut ws, task(3600, json!([])));
        assert_eq!(evaluate(&mut ws, HashMap::new()).done, "ok");
        let kept = records_after(ws, &dir);
        assert_eq!(kept.len(), usize::from(keep), "{kept:?}");
        if keep {
            assert_eq!(replayed(&kept[0].join("0")), b"ok");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
