//! A call's arguments in the shape its tool declares, where the model wrote
//! the same thing in another.
//!
//! Provenance: written in this repository (packet GIVENS-1, 2026-12-28). No
//! source file is carried. Measured need: in a recorded run a lead sent one
//! report four times, 8 to 10 minutes each, for a list that came as the text
//! of a list and for texts that came boxed as `{"text": ...}`.
//!
//! Two things are read, and nothing is guessed: a list or an object that came
//! as its own JSON text, and a text that came as the only member of an
//! object. Whatever else does not fit is left as it is, for the loop to
//! refuse.

use om_harness::ir::harness_loop::{ParamDecl, ParamType};
use om_json::{Member, Node, Value};

/// The arguments in the declared shape, or `None` where nothing was put
/// right.
pub fn fit(arguments: &[u8], params: &[ParamDecl]) -> Option<Vec<u8>> {
    let node = om_json::parse(arguments).ok()?;
    let mut put_right = false;
    let mut out = Vec::with_capacity(arguments.len());
    object(
        node.as_object()?,
        arguments,
        params,
        &mut out,
        &mut put_right,
    );
    // Canonical again: a member may have been moved.
    let node = om_json::parse(&out).ok().filter(|_| put_right)?;
    let mut text = Vec::with_capacity(out.len());
    om_json::canonical(&node, &out, &mut text);
    Some(text)
}

fn object(
    members: &[Member],
    input: &[u8],
    params: &[ParamDecl],
    out: &mut Vec<u8>,
    put_right: &mut bool,
) {
    out.push(b'{');
    for (at, m) in members.iter().enumerate() {
        if at > 0 {
            out.push(b',');
        }
        om_json::write_string(out, &m.key);
        out.push(b':');
        let declared = params.iter().find(|p| p.name == m.key.as_bytes());
        match declared {
            Some(p) => value(&m.value, input, &p.ty, out, put_right),
            None => om_json::canonical(&m.value, input, out),
        }
    }
    out.push(b'}');
}

fn value(node: &Node, input: &[u8], ty: &ParamType, out: &mut Vec<u8>, put_right: &mut bool) {
    match (ty, &node.value) {
        (ParamType::Array { items, .. }, Value::Array(given)) => {
            out.push(b'[');
            for (at, item) in given.iter().enumerate() {
                if at > 0 {
                    out.push(b',');
                }
                value(item, input, items, out, put_right);
            }
            out.push(b']');
        }
        (ParamType::Object { props }, Value::Object(given)) => {
            object(given, input, props, out, put_right)
        }
        (ParamType::Array { .. } | ParamType::Object { .. }, Value::Str(text)) => {
            let list = matches!(ty, ParamType::Array { .. });
            let meant = om_json::parse(text.as_bytes()).ok();
            match meant.filter(|m| {
                if list {
                    m.as_array().is_some()
                } else {
                    m.is_object()
                }
            }) {
                Some(meant) => {
                    *put_right = true;
                    value(&meant, text.as_bytes(), ty, out, put_right);
                }
                None => om_json::canonical(node, input, out),
            }
        }
        (ParamType::Str { .. }, Value::Object(boxed)) => match &boxed[..] {
            [Member {
                value:
                    only @ Node {
                        value: Value::Str(_),
                        ..
                    },
                ..
            }] => {
                *put_right = true;
                om_json::canonical(only, input, out);
            }
            _ => om_json::canonical(node, input, out),
        },
        _ => om_json::canonical(node, input, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn param(name: &str, ty: ParamType) -> ParamDecl {
        ParamDecl {
            name: name.as_bytes().to_vec(),
            ty,
            description: b"d".to_vec(),
            required: false,
            default: None,
            format: None,
        }
    }

    fn list(items: ParamType) -> ParamType {
        ParamType::Array {
            items: Box::new(items),
            items_description: Vec::new(),
            min_items: 0,
            max_items: 9,
        }
    }

    #[test]
    fn only_the_shape_changes_and_only_where_the_tool_declares_another() {
        let text = || ParamType::Str { max_bytes: 99 };
        let conflict = ParamType::Object {
            props: vec![param("about", text())],
        };
        let params = [
            param("conflicts", list(conflict)),
            param("decisions", list(text())),
            param("said", text()),
        ];
        for (from, to) in [
            // A list as text, its items boxed.
            (
                r#"{"decisions":"[{\"text\":\"a \\\"b\\\"\"}, \"c\"]"}"#,
                Some(r#"{"decisions":["a \"b\"","c"]}"#),
            ),
            (
                r#"{"said":"[1]","conflicts":"[{\"about\": \"x\"}]"}"#,
                Some(r#"{"conflicts":[{"about":"x"}],"said":"[1]"}"#),
            ),
            (
                r#"{"conflicts":["{\"about\":\"x\"}"]}"#,
                Some(r#"{"conflicts":[{"about":"x"}]}"#),
            ),
            // As declared, or nothing that can be read one way only.
            (r#"{"said":"[\"a\"]","decisions":["a"]}"#, None),
            (r#"{"decisions":[{"text":"a","why":"b"}]}"#, None),
            (r#"{"decisions":"a, b"}"#, None),
            (r#"{"decisions":"{\"a\":1}"}"#, None),
            (r#"{"decisions":[{"n":1.50}]}"#, None),
            (r#"{"other":"[1]"}"#, None),
            ("{", None),
        ] {
            let got = fit(from.as_bytes(), &params);
            let got = got.map(|g| String::from_utf8(g).unwrap());
            assert_eq!(got.as_deref(), to, "{from}");
        }
    }
}
