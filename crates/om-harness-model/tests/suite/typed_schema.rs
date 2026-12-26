//! Typed parameters as the model is shown them (packet HAR-OFFER): the
//! request writer renders a typed offer as JSON Schema, and that rendering
//! means what the loop's validator checks. Two ways:
//!
//! - read back: the rendered `parameters` document, read by the same reader
//!   a tool server's schema goes through (`om_harness_mcp::tool_offer`),
//!   gives the offer back exactly;
//! - accept and refuse alike: on a table of argument documents, an
//!   independent JSON Schema evaluator over the rendered document (written
//!   here on `serde_json`, standard JSON Schema meaning for each keyword the
//!   rendering uses) and the loop's validator
//!   (`om_harness::ir::tool_args::check_arguments` on what the edge reads) say the
//!   same, except on the cases the reader's module documentation lists as
//!   stricter than JSON Schema, which are a table of their own where the
//!   validator refuses and the evaluator accepts.
//!
//! Provenance: written in this repository (packet HAR-OFFER, 2026-12-20).

use om_harness::ir::harness_loop::{CallArgs, Message, ModelRequest, Sampling, ToolOffer};
use om_harness::ir::tool_args::check_arguments;
use om_harness_mcp::{mcp_tool_id, tool_offer, ListedTool};
use om_harness_model::wire::{parse_arguments_typed, render_request, Asked};
use om_json as json;
use serde_json::Value;

const SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "scale": {"type": "number", "minimum": -2.5, "maximum": 1e3,
              "default": 1.5, "description": "a scale"},
    "points": {"type": "array",
               "items": {"type": "number", "minimum": 0, "description": "a point"},
               "minItems": 1, "maxItems": 3, "description": "points"},
    "box": {"type": "object",
            "properties": {
              "w": {"type": "integer", "minimum": 0, "maximum": 100, "description": "width"},
              "tag": {"type": "string", "enum": ["a", "b"], "description": "a tag"}
            },
            "required": ["w"], "description": "a box"},
    "extra": {"type": "object", "description": "anything"},
    "mode": {"type": "string", "enum": ["fast", "slow"], "default": "fast",
             "description": "a mode"},
    "level": {"type": "integer", "enum": [1, 2, 3], "description": "a level"},
    "when": {"type": "string", "format": "date-time", "maxLength": 40,
             "description": "a time"},
    "on": {"type": "boolean", "description": "a switch"}
  },
  "required": ["points", "box"]
}"#;

fn listed(name: &str, schema: &[u8]) -> ListedTool {
    ListedTool {
        name: name.to_string(),
        id: mcp_tool_id(name, schema).expect("the schema is JSON"),
        input_schema: schema.to_vec(),
        description: Some("measures things".to_string()),
    }
}

fn offered() -> ToolOffer {
    tool_offer(&listed("measure", SCHEMA.as_bytes()), 16384, 1024).expect("the schema is read")
}

/// The `parameters` document the request writer renders for `offer`, and
/// that document's bytes exactly as the writer wrote them.
fn rendered(offer: &ToolOffer) -> (Value, Vec<u8>) {
    let request = ModelRequest {
        messages: vec![Message::User(b"go".to_vec())],
        tools: vec![offer.clone()],
        sampling: Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 16,
            seed: None,
        },
    };
    let body = render_request("m", &request, None, Asked::Whole).expect("the request renders");
    let doc: Value = serde_json::from_slice(&body).expect("the request is JSON");
    let parameters = doc["tools"][0]["function"]["parameters"].clone();
    let node = json::parse(&body).expect("the request is JSON");
    let tools = node
        .get("tools")
        .expect("tools")
        .value
        .as_array()
        .expect("a list");
    let function = &tools[0].get("function").expect("function").value;
    let bytes = function
        .get("parameters")
        .expect("parameters")
        .value
        .bytes(&body)
        .to_vec();
    (parameters, bytes)
}

#[test]
fn a_rendered_typed_offer_reads_back_as_the_same_offer() {
    let offer = offered();
    let (_, bytes) = rendered(&offer);
    let again = tool_offer(&listed("measure", &bytes), 16384, 1024)
        .expect("the rendered schema is in the subset the reader takes");
    assert_eq!(again, offer);
}

/// Standard JSON Schema meaning of the keywords the rendering uses.
fn evaluate(schema: &Value, value: &Value) -> bool {
    let s = schema.as_object().expect("a schema is an object");
    if let Some(kind) = s.get("type").and_then(Value::as_str) {
        let fits = match kind {
            "string" => value.is_string(),
            "integer" => value
                .as_f64()
                .is_some_and(|n| n.fract() == 0.0 && n.is_finite()),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            "array" => value.is_array(),
            "object" => value.is_object(),
            other => panic!("the rendering wrote a type this evaluator does not know: {other}"),
        };
        if !fits {
            return false;
        }
    }
    if let Some(values) = s.get("enum").and_then(Value::as_array) {
        let equal = |a: &Value, b: &Value| match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x == y,
            _ => a == b,
        };
        if !values.iter().any(|v| equal(v, value)) {
            return false;
        }
    }
    if let Some(n) = value.as_f64() {
        if s.get("minimum")
            .and_then(Value::as_f64)
            .is_some_and(|m| n < m)
        {
            return false;
        }
        if s.get("maximum")
            .and_then(Value::as_f64)
            .is_some_and(|m| n > m)
        {
            return false;
        }
    }
    if let (Some(text), Some(max)) = (value.as_str(), s.get("maxLength").and_then(Value::as_u64)) {
        if text.chars().count() as u64 > max {
            return false;
        }
    }
    if let Some(items) = value.as_array() {
        let len = items.len() as u64;
        if s.get("minItems")
            .and_then(Value::as_u64)
            .is_some_and(|m| len < m)
        {
            return false;
        }
        if s.get("maxItems")
            .and_then(Value::as_u64)
            .is_some_and(|m| len > m)
        {
            return false;
        }
        if let Some(item) = s.get("items") {
            if !items.iter().all(|i| evaluate(item, i)) {
                return false;
            }
        }
    }
    if let Some(members) = value.as_object() {
        let properties = s.get("properties").and_then(Value::as_object);
        if let Some(required) = s.get("required").and_then(Value::as_array) {
            if !required
                .iter()
                .all(|r| members.contains_key(r.as_str().expect("a required name")))
            {
                return false;
            }
        }
        for (name, member) in members {
            match properties.and_then(|p| p.get(name)) {
                Some(sub) => {
                    if !evaluate(sub, member) {
                        return false;
                    }
                }
                None => {
                    if s.get("additionalProperties") == Some(&Value::Bool(false)) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn validator(offer: &ToolOffer, arguments: &str) -> bool {
    match parse_arguments_typed(arguments.as_bytes()) {
        CallArgs::Parsed { values, .. } => check_arguments(&offer.params, &values).is_ok(),
        CallArgs::Malformed(fault) => panic!("the table holds JSON objects only: {fault:?}"),
    }
}

/// Argument documents and whether they are a valid call.
const TABLE: &[(&str, bool)] = &[
    (r#"{"points":[0.5],"box":{"w":3}}"#, true),
    (
        r#"{"points":[0,1e2,3.25],"box":{"w":100,"tag":"b"},"scale":-2.5,"mode":"slow",
            "level":2,"when":"2026-12-20T00:00:00Z","on":true,"extra":{"k":[1,{"z":null}]}}"#,
        true,
    ),
    (r#"{"points":[1],"box":{"w":0},"scale":1e3}"#, true),
    (r#"{"points":[1],"box":{"w":0},"scale":1E+3}"#, true),
    (r#"{"points":[1],"box":{"w":0},"scale":5}"#, true),
    (r#"{"points":[1],"box":{"w":0},"scale":-0.0}"#, true),
    (r#"{"points":[1],"box":{"w":0},"extra":{}}"#, true),
    (r#"{"points":[1],"box":{"w":0},"when":""}"#, true),
    (r#"{"box":{"w":3}}"#, false),
    (r#"{"points":[1]}"#, false),
    (r#"{"points":[],"box":{"w":3}}"#, false),
    (r#"{"points":[1,2,3,4],"box":{"w":3}}"#, false),
    (r#"{"points":[-1],"box":{"w":3}}"#, false),
    (r#"{"points":[-0.000001],"box":{"w":3}}"#, false),
    (r#"{"points":["1"],"box":{"w":3}}"#, false),
    (r#"{"points":5,"box":{"w":3}}"#, false),
    (r#"{"points":[1],"box":{"w":3,"zz":1}}"#, false),
    (r#"{"points":[1],"box":{"tag":"a"}}"#, false),
    (r#"{"points":[1],"box":{"w":101}}"#, false),
    (r#"{"points":[1],"box":{"w":-1}}"#, false),
    (r#"{"points":[1],"box":{"w":1,"tag":"c"}}"#, false),
    (r#"{"points":[1],"box":[1]}"#, false),
    (r#"{"points":[1],"box":{"w":0},"scale":1000.5}"#, false),
    (r#"{"points":[1],"box":{"w":0},"scale":-2.6}"#, false),
    (r#"{"points":[1],"box":{"w":0},"scale":"1"}"#, false),
    (r#"{"points":[1],"box":{"w":0},"scale":null}"#, false),
    (r#"{"points":[1],"box":{"w":0},"mode":"medium"}"#, false),
    (r#"{"points":[1],"box":{"w":0},"level":4}"#, false),
    (r#"{"points":[1],"box":{"w":0},"level":"1"}"#, false),
    (
        r#"{"points":[1],"box":{"w":0},"when":"12345678901234567890123456789012345678901"}"#,
        false,
    ),
    (r#"{"points":[1],"box":{"w":0},"on":1}"#, false),
    (r#"{"points":[1],"box":{"w":0},"extra":[1]}"#, false),
    (r#"{"points":[1],"box":{"w":0},"extra":"x"}"#, false),
    (r#"{"points":[1],"box":{"w":0},"zz":1}"#, false),
];

#[test]
fn the_rendered_schema_and_the_validator_accept_and_refuse_the_same_arguments() {
    let offer = offered();
    let (schema, _) = rendered(&offer);
    for (arguments, valid) in TABLE {
        let value: Value = serde_json::from_str(arguments).expect("a table row is JSON");
        assert_eq!(
            evaluate(&schema, &value),
            *valid,
            "evaluator on {arguments}"
        );
        assert_eq!(
            validator(&offer, arguments),
            *valid,
            "validator on {arguments}"
        );
    }
}

/// The cases the reader's documentation lists as stricter than JSON Schema:
/// a valid call under the rendered schema that the loop refuses.
const STRICTER: &[(&str, &str)] = &[
    (
        r#"{"points":[1],"box":{"w":3.0}}"#,
        "an integer written with a fraction",
    ),
    (
        r#"{"points":[1],"box":{"w":0},"level":2.0}"#,
        "an integer enum value written with a fraction",
    ),
    (
        r#"{"points":[1],"box":{"w":0},"when":"ééééééééééééééééééééé"}"#,
        "maxLength counted in bytes (21 characters, 42 bytes)",
    ),
    (
        r#"{"points":[1],"box":{"w":0},"scale":1000.0000000000000001}"#,
        "an exact bound a double rounds away",
    ),
    (
        r#"{"points":[1],"box":{"w":0},"scale":0.00000000000000000000000000000000000000000000000000000000000000001}"#,
        "a number text longer than 64 bytes",
    ),
    (
        r#"{"points":[1],"box":{"w":0},"scale":1e-9999999}"#,
        "an exponent of more than six digits",
    ),
    (
        r#"{"points":[1],"box":{"w":0},"extra":{"a":{"b":{"c":{"d":{"e":{"f":{"g":{"h":{"i":1}}}}}}}}}}"#,
        "an unchecked object nested past depth 8",
    ),
];

#[test]
fn where_the_loop_is_stricter_than_the_rendered_schema_it_refuses() {
    let offer = offered();
    let (schema, _) = rendered(&offer);
    for (arguments, why) in STRICTER {
        let value: Value = serde_json::from_str(arguments).expect("a row is JSON");
        assert!(evaluate(&schema, &value), "evaluator accepts: {why}");
        assert!(!validator(&offer, arguments), "validator refuses: {why}");
    }
}

/// This repository's own chat edge (`om_server::text::chat_history`, the
/// relay's reader before any template) takes a request that offers a typed
/// tool and holds an earlier call with structured arguments; a number it
/// could only guess the text of is refused, by that name, not passed on.
#[test]
fn the_chat_edge_takes_a_typed_request_or_refuses_it_by_name() {
    use om_harness::ir::harness_loop::{CallRef, ParamType};
    let offer = offered();
    let mut request = ModelRequest {
        messages: vec![
            Message::User(b"go".to_vec()),
            Message::Assistant {
                text: Vec::new(),
                calls: vec![CallRef {
                    id: b"c1".to_vec(),
                    name: b"measure".to_vec(),
                    raw_arguments:
                        br#"{"box":{"w":1},"extra":{"k":[1,{"z":null}]},"points":[0.5,2e0]}"#
                            .to_vec(),
                }],
                reasoning: None,
            },
            Message::ToolResult {
                call_id: b"c1".to_vec(),
                text: b"ok".to_vec(),
            },
        ],
        tools: vec![offer.clone()],
        sampling: Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 16,
            seed: None,
        },
    };
    let body = render_request("m", &request, None, Asked::Whole).expect("the request renders");
    om_server::text::chat_history(&body).expect("the chat edge takes the typed request");

    // A bound whose decimal text Python and Rust write differently.
    let mut odd = offer;
    let scale = odd
        .params
        .iter_mut()
        .find(|p| p.name == b"scale")
        .expect("scale");
    scale.ty = ParamType::Number {
        min: Some(b"1e-7".to_vec()),
        max: None,
    };
    request.tools = vec![odd];
    let body = render_request("m", &request, None, Asked::Whole).expect("the request renders");
    let e = om_server::text::chat_history(&body)
        .expect_err("a guessed number is refused")
        .to_string();
    assert!(e.contains("a number whose text would be a guess"), "{e}");
}
