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
        let raw = raw_body(name);
        assert_eq!(serde_json::from_str::<Value>(&raw).unwrap(), body, "{name}");
        let got = edge.prepare(TextRoute::ChatCompletions, raw.as_bytes(), 100_000, 10);
        if c["expect"] == "render" {
            let want: Vec<u32> = serde_json::from_value(r["ids"].clone()).unwrap();
            match got {
                Ok(p) if p.request.prompt_tokens == want => rendered += 1,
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

/// The case's line as it stands in the file, made into a request body.
fn raw_body(name: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/intake/tokenizer/tool-parity/cases.jsonl");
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
