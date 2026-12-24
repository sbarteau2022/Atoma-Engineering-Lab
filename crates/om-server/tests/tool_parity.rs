//! Tools on the chat route against the checkpoint's own template
//! (`evidence/intake/tokenizer/tool-parity/CRITERION.txt`; packet A-1).
//!
//! `darwin-arm64/reference.jsonl` is written by
//! `sandbox/tokenizer/tool-parity/reference.py` and by nothing here. Set
//! `OM_TOKENIZER_DIR` to a folder with the tokenizer files of Qwen3.5-0.8B and
//! run `cargo test -p om-server --test tool_parity -- --include-ignored`.
//! Without it the test is reported as ignored; run anyway, it fails.
//!
//! Provenance: written in this repository (packet A-1, 2026-12-17).

use om_ir::text::SpanKind;
use om_server::text::{TextEdge, TextRoute};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn lines(name: &str) -> Vec<Value> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/intake/tokenizer/tool-parity")
        .join(name);
    std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn every_case_gives_the_references_ids_or_is_refused_as_stated() {
    let dir = std::env::var_os("OM_TOKENIZER_DIR")
        .map(PathBuf::from)
        .expect("set OM_TOKENIZER_DIR to the folder with Qwen3.5-0.8B's tokenizer files");
    let edge = TextEdge::load(&dir).unwrap();
    let (cases, reference) = (lines("cases.jsonl"), lines("darwin-arm64/reference.jsonl"));
    assert_eq!((cases.len(), reference.len()), (38, 38));
    let held = held_ids("tool");
    let refusals = [
        ("x01", "a tool result is the first message (index=0)"),
        ("x02", "(message=2, tool_call_id=2, call_there=1)"),
        ("x03", "(message=2, tool_call_id=9, call_there=1)"),
        ("x04", "are not a JSON object (message=1, call=0)"),
        ("x05", "are not valid JSON (message=1, call=0"),
        ("x06", "a number whose text would be a guess (value=1e300)"),
        ("x07", "carries tool calls (message=0, role=user)"),
        ("x08", "no user message"),
    ];
    let (mut rendered, mut refused, mut wrong) = (0, 0, Vec::new());
    for (c, r) in cases.iter().zip(&reference) {
        let name = c["name"].as_str().unwrap();
        assert_eq!(c["name"], r["name"]);
        let mut body = json!({"messages": c["messages"], "temperature": 0, "max_tokens": 1});
        if let Some(t) = c.get("tools") {
            body["tools"] = t.clone();
        }
        // Not `body`: `serde_json` sorts members, and their order is under test.
        let raw = raw_body("tool-parity/cases.jsonl", name);
        assert_eq!(serde_json::from_str::<Value>(&raw).unwrap(), body, "{name}");
        let got = edge.prepare(TextRoute::ChatCompletions, raw.as_bytes(), 100_000, 10);
        if c["expect"] == "render" {
            // A case whose text holds a marker has the ids of the guard's own
            // reference (packet GUARD-1); every other case the reference's.
            let want: Vec<u32> = match &held[name] {
                Some(ids) => ids.clone(),
                None => serde_json::from_value(r["ids"].clone()).unwrap(),
            };
            match got {
                Ok(p) if p.request.prompt_tokens == want => {
                    // The spans go to the scheduler as a typed submit under
                    // `--prefix dag` (DAG-2b): they tile the ids, and the tool
                    // pieces carry their own kinds (certifier, 2026-12-17).
                    let spans = p
                        .request
                        .spans
                        .as_ref()
                        .expect("the chat route gives spans");
                    om_ir::text::check_tiling(spans, want.len()).unwrap();
                    let kinds: Vec<SpanKind> = spans.iter().map(|s| s.kind).collect();
                    let has_calls = c["messages"].as_array().unwrap().iter().any(|m| {
                        m.get("tool_calls")
                            .and_then(Value::as_array)
                            .is_some_and(|v| !v.is_empty())
                    });
                    let has_results = c["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|m| m["role"] == "tool");
                    let wants = [
                        (
                            c.get("tools")
                                .is_some_and(|t| t.as_array().is_some_and(|v| !v.is_empty())),
                            SpanKind::ToolSchema,
                        ),
                        (has_calls, SpanKind::ToolCall),
                        (has_results, SpanKind::ToolResult),
                    ];
                    for (present, kind) in wants {
                        assert_eq!(
                            kinds.contains(&kind),
                            present,
                            "{name}: {kind:?} in {kinds:?}"
                        );
                    }
                    if wants[0].0 {
                        assert_eq!(
                            kinds[0],
                            SpanKind::ToolSchema,
                            "{name}: the tool list comes first"
                        );
                    }
                    rendered += 1
                }
                Ok(p) => {
                    let ids = &p.request.prompt_tokens;
                    let at = ids.iter().zip(&want).take_while(|(a, b)| a == b).count();
                    wrong.push(format!(
                        "{name}: {} ids, reference {}, first difference at {at}",
                        ids.len(),
                        want.len()
                    ));
                }
                Err(e) => wrong.push(format!("{name}: {e}")),
            }
        } else {
            let why = got.unwrap_err().to_string();
            let (_, want) = refusals.iter().find(|(x, _)| name.starts_with(x)).unwrap();
            if why.contains(want) {
                refused += 1;
            } else {
                wrong.push(format!("{name}: refused with {why}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!((rendered, refused), (30, 8));
    println!("{rendered} cases equal the reference's ids, {refused} refused as stated");
}

/// For each case of `set` in the guard's reference
/// (`sandbox/tokenizer/content-guard/reference.py`, packet GUARD-1): its ids
/// where they are written out, `None` where they are the reference's own and
/// only named so.
fn held_ids(set: &str) -> std::collections::BTreeMap<String, Option<Vec<u32>>> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/intake/tokenizer/content-guard/linux-x86_64/reference.txt");
    let text = std::fs::read_to_string(p).unwrap();
    text.lines()
        .map(|l| l.split(' ').collect::<Vec<_>>())
        .filter(|w| w[0] == set)
        .map(|w| {
            let ids = (w.len() > 3).then(|| w[3..].iter().map(|x| x.parse().unwrap()).collect());
            (w[1].to_string(), ids)
        })
        .collect()
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn generated_bodies_made_of_marker_pieces_give_the_ids_of_the_guards_reference() {
    // Packet GUARD-1 on the served path: 400 bodies written by
    // `sandbox/tokenizer/content-guard/generate.py`, their ids computed in
    // Python with every marker of the request held.
    let dir = std::env::var_os("OM_TOKENIZER_DIR")
        .map(PathBuf::from)
        .expect("set OM_TOKENIZER_DIR to the folder with Qwen3.5-0.8B's tokenizer files");
    let edge = TextEdge::load(&dir).unwrap();
    let want = held_ids("generated");
    assert_eq!(want.len(), 400);
    let mut wrong = Vec::new();
    for (name, ids) in &want {
        let raw = raw_body("content-guard/generated.jsonl", name);
        match edge.prepare(TextRoute::ChatCompletions, raw.as_bytes(), 100_000, 10) {
            Ok(p) => {
                if Some(&p.request.prompt_tokens) != ids.as_ref() {
                    wrong.push(format!("{name}: other ids"));
                }
            }
            Err(e) => wrong.push(format!("{name}: {e}")),
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The case's line as it stands in the file, made into a request body.
fn raw_body(file: &str, name: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/intake/tokenizer")
        .join(file);
    let all = std::fs::read_to_string(p).unwrap();
    let head = format!("{{\"name\": \"{name}\", ");
    let line = all.lines().find(|l| l.starts_with(&head)).unwrap();
    let rest = &line[line.find("\"messages\": ").unwrap()..];
    let end = rest.find(", \"why\": ").unwrap_or(rest.len() - 1);
    format!(
        "{{\"temperature\": 0, \"max_tokens\": 1, {}}}",
        &rest[..end]
    )
}
