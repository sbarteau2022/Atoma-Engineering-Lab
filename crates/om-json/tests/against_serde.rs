//! The reader against `serde_json`, an independent implementation.
//!
//! Provenance: written in this repository (the harness second batch,
//! 2026-12-13); moved here from the source file for the crate audit
//! (ONE_MIND.md §3.3.2).

use om_json::{parse, Node, Value};

fn to_serde(node: &Node, input: &[u8]) -> serde_json::Value {
    match &node.value {
        Value::Null => serde_json::Value::Null,
        Value::Bool(b) => serde_json::Value::Bool(*b),
        Value::Number { .. } => {
            serde_json::from_slice(node.bytes(input)).expect("a number serde accepts")
        }
        Value::Str(s) => serde_json::Value::String(s.clone()),
        Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(|i| to_serde(i, input)).collect())
        }
        Value::Object(members) => serde_json::Value::Object(
            members
                .iter()
                .map(|m| (m.key.clone(), to_serde(&m.value, input)))
                .collect(),
        ),
    }
}

#[test]
fn agrees_with_serde_json_on_a_corpus() {
    let docs: [&[u8]; 14] = [
        br#"{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"hi"}]}}"#,
        br#"[1,2,3,{"a":[true,false,null]}]"#,
        br#""\u00e9\ud83d\ude00""#,
        b"-12.5e-3",
        b"0",
        b"{}",
        b"[]",
        br#"{"a":{"b":{"c":{}}}}"#,
        b"  [ 1 , 2 ]  ",
        br#""tab\there""#,
        b"1E400",
        b"123456789012345678901234567890",
        b"{\"k\":\"v\"}\r\n",
        b"true",
    ];
    for doc in docs {
        let ours = parse(doc).unwrap_or_else(|e| panic!("{:?}: {e}", String::from_utf8_lossy(doc)));
        let theirs: Result<serde_json::Value, _> = serde_json::from_slice(doc);
        match theirs {
            Ok(value) => assert_eq!(
                to_serde(&ours, doc),
                value,
                "{:?}",
                String::from_utf8_lossy(doc)
            ),
            // serde_json without arbitrary_precision refuses 1E400.
            Err(_) => assert_eq!(doc, b"1E400"),
        }
    }
}

#[test]
fn agrees_with_serde_json_on_mutations() {
    // A deterministic xorshift generator mutates valid documents. Where
    // the two readers disagree the only allowed reasons are the two
    // documented differences: a repeated member name and deep nesting.
    let seeds: [&[u8]; 4] = [
        br#"{"jsonrpc":"2.0","id":12,"result":{"content":[{"type":"text","text":"a\nb"}],"isError":false}}"#,
        br#"{"tools":[{"name":"x","inputSchema":{"type":"object","properties":{"n":{"type":"integer"}}}}],"nextCursor":"c"}"#,
        br#"[0,-1,2.5,1e2,"\u00e9",null,true,{"k":[]}]"#,
        b"\"plain \\\\ \\\" string\"",
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut agreed_accept = 0usize;
    let mut agreed_refuse = 0usize;
    for round in 0..20_000usize {
        let mut doc = seeds[round % seeds.len()].to_vec();
        for _ in 0..(1 + next() % 3) {
            let at = (next() as usize) % doc.len();
            match next() % 4 {
                0 => doc[at] = (next() & 0xff) as u8,
                1 => doc[at] = b"{}[]:,\" \\0-e.tfn"[(next() % 15) as usize],
                2 => {
                    doc.remove(at);
                    if doc.is_empty() {
                        doc.push(b'0');
                    }
                }
                _ => doc.insert(at, b"{}[]:,\"\\ 1ae"[(next() % 12) as usize]),
            }
        }
        let ours = parse(&doc);
        let theirs: Result<serde_json::Value, _> = serde_json::from_slice(&doc);
        match (&ours, &theirs) {
            (Ok(node), Ok(value)) => {
                assert_eq!(
                    &to_serde(node, &doc),
                    value,
                    "{:?}",
                    String::from_utf8_lossy(&doc)
                );
                agreed_accept += 1;
            }
            (Err(_), Err(_)) => agreed_refuse += 1,
            (Err(e), Ok(_)) => {
                assert!(
                    e.what.contains("twice"),
                    "only a repeated name may be refused by us and accepted by serde: {:?} {e}",
                    String::from_utf8_lossy(&doc)
                );
            }
            (Ok(_), Err(e)) => {
                panic!(
                    "serde_json refused what we accepted: {:?}: {e}",
                    String::from_utf8_lossy(&doc)
                );
            }
        }
    }
    assert!(
        agreed_accept > 100 && agreed_refuse > 100,
        "{agreed_accept} {agreed_refuse}"
    );
}
