//! The one form of a log's bytes.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25).

use om_task::json::{Had, Json};

/// What is written reads back through the harness's one strict reader,
/// and an absent value keeps its reason.
#[test]
fn what_is_written_is_strict_json_and_says_what_is_absent() {
    let v = Json::Obj(vec![
        ("a", Json::List(vec![1u32.into(), 2u32.into()])),
        ("b", Had::<u64>::Err("the \"why\"".into()).into()),
        ("c", Json::Obj(vec![("d", Json::List(Vec::new()))])),
    ]);
    let bytes = v.bytes();
    let node = om_json::parse(&bytes).unwrap();
    let b = &node.get("b").unwrap().value;
    assert_eq!(b.get("absent").unwrap().value.as_str(), Some("the \"why\""));
    assert_eq!(
        String::from_utf8(bytes).unwrap(),
        "{\n  \"a\": [1, 2],\n  \"b\": {\"absent\": \"the \\\"why\\\"\"},\n  \"c\": {\n    \"d\": []\n  }\n}\n"
    );
}
