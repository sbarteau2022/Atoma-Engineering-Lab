//! A listed MCP tool as the agent loop offers it to a model (packet HW-1,
//! `evidence/review/harness-r22.txt` section 7).
//!
//! Provenance: written in this repository (packet HW-1, 2026-12-18). No
//! source is carried.
//!
//! The loop validates every call against typed parameters
//! ([`om_ir::harness_loop::ParamDecl`]: a bounded string, a bounded integer,
//! a boolean) before any executor is asked. A tool server describes its
//! parameters with a JSON Schema. [`tool_offer`] reads the one subset of JSON
//! Schema that those three types can state exactly, and refuses everything
//! else by name, so that the loop never offers a tool whose arguments it
//! would check more loosely than the schema the server published.
//!
//! What is read, from the canonical `inputSchema` the listing gave
//! ([`crate::ListedTool::input_schema`], the bytes the tool's identity
//! hashes):
//!
//! - the document: `"type": "object"`, optional `properties`, optional
//!   `required` (an array of property names), optional
//!   `additionalProperties: false`, and the annotations `description`,
//!   `title` and `$schema`;
//! - each property: `"type"` one of `"string"`, `"integer"`, `"boolean"`;
//!   for a string `maxLength` (1 ..= 1048576), else the caller's bound; for
//!   an integer `minimum` and `maximum` as integers, else the `i64` range;
//!   and the annotations `description` and `title`.
//!
//! Refused, each naming the tool, the property and the keyword: any other
//! keyword (`enum`, `pattern`, `minLength`, `format`, `default`, nested
//! `object` or `array`, `number`, a list of types, ...),
//! `additionalProperties` other than `false`, a `required` name that is not
//! a property. The parameters come out strictly ascending by name, the order
//! the plan requires.

use crate::json::{self, Node};
use crate::stdio::ListedTool;
use om_ir::harness_loop::{ParamDecl, ParamType, ToolOffer};
use om_ir::OmError;

/// The largest `maxLength` read, the plan's bound on a string parameter.
pub const MAX_STRING_BYTES: u32 = 1 << 20;

fn refuse(tool: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!(
        "harness.mcp.offer: {what} (tool={tool:?}, {detail})"
    ))
}

/// The offer of `tool`: its name, the listing's description (empty when the
/// listing gave none), and its parameters read from its `inputSchema`.
/// `string_max_bytes` bounds a string property that states no `maxLength`.
pub fn tool_offer(tool: &ListedTool, string_max_bytes: u32) -> Result<ToolOffer, OmError> {
    let name = tool.name.as_str();
    if string_max_bytes == 0 || string_max_bytes > MAX_STRING_BYTES {
        return Err(refuse(
            name,
            "the default string bound is outside 1 ..= 1048576",
            format!("string_max_bytes={string_max_bytes}"),
        ));
    }
    let input = tool.input_schema.as_slice();
    let root = json::parse(input).map_err(|e| {
        refuse(
            name,
            "the input schema is not JSON",
            format!("offset={}, why={}", e.offset, e.what),
        )
    })?;
    let Some(members) = root.as_object() else {
        return Err(refuse(
            name,
            "the input schema is not an object",
            format!("kind={}", root.kind()),
        ));
    };
    let mut properties: Option<&Node> = None;
    let mut required: Vec<String> = Vec::new();
    let mut typed = false;
    for member in members {
        match member.key.as_str() {
            "type" => {
                if member.value.as_str() != Some("object") {
                    return Err(refuse(
                        name,
                        "the input schema's type is not \"object\"",
                        format!("type={}", shown(&member.value, input)),
                    ));
                }
                typed = true;
            }
            "properties" => {
                if !member.value.is_object() {
                    return Err(refuse(
                        name,
                        "properties is not an object",
                        format!("kind={}", member.value.kind()),
                    ));
                }
                properties = Some(&member.value);
            }
            "required" => {
                let Some(items) = member.value.as_array() else {
                    return Err(refuse(
                        name,
                        "required is not an array",
                        format!("kind={}", member.value.kind()),
                    ));
                };
                for item in items {
                    let Some(text) = item.as_str() else {
                        return Err(refuse(
                            name,
                            "an entry of required is not a string",
                            format!("kind={}", item.kind()),
                        ));
                    };
                    required.push(text.to_string());
                }
            }
            "additionalProperties" => {
                if member.value.as_bool() != Some(false) {
                    return Err(refuse(
                        name,
                        "additionalProperties other than false cannot be offered (the loop checks named parameters only)",
                        format!("additionalProperties={}", shown(&member.value, input)),
                    ));
                }
            }
            "description" | "title" | "$schema" => {}
            other => {
                return Err(refuse(
                    name,
                    "the input schema uses a keyword the loop cannot check",
                    format!("keyword={other:?}"),
                ));
            }
        }
    }
    if !typed {
        return Err(refuse(
            name,
            "the input schema does not say \"type\": \"object\"",
            "type=absent",
        ));
    }
    let mut params = Vec::new();
    for member in properties.and_then(Node::as_object).unwrap_or(&[]) {
        params.push(param(
            name,
            &member.key,
            &member.value,
            input,
            string_max_bytes,
        )?);
    }
    for name_required in &required {
        match params
            .iter_mut()
            .find(|p| p.name == name_required.as_bytes())
        {
            Some(p) => p.required = true,
            None => {
                return Err(refuse(
                    name,
                    "required names a property the schema does not declare",
                    format!("property={name_required:?}"),
                ))
            }
        }
    }
    params.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(ToolOffer {
        name: tool.name.as_bytes().to_vec(),
        description: tool.description.clone().unwrap_or_default().into_bytes(),
        params,
    })
}

fn shown(node: &Node, input: &[u8]) -> String {
    String::from_utf8_lossy(node.bytes(input)).into_owned()
}

fn param(
    tool: &str,
    key: &str,
    node: &Node,
    input: &[u8],
    string_max_bytes: u32,
) -> Result<ParamDecl, OmError> {
    let Some(members) = node.as_object() else {
        return Err(refuse(
            tool,
            "a property's schema is not an object",
            format!("property={key:?}, kind={}", node.kind()),
        ));
    };
    let kind = node.get("type").and_then(|m| m.value.as_str());
    let mut description = String::new();
    let mut max_length: Option<u32> = None;
    let mut minimum: Option<i64> = None;
    let mut maximum: Option<i64> = None;
    for member in members {
        let integer = |m: &json::Member| {
            m.value.as_i64().ok_or_else(|| {
                refuse(
                    tool,
                    "a bound is not an integer",
                    format!(
                        "property={key:?}, keyword={:?}, value={}",
                        m.key,
                        shown(&m.value, input)
                    ),
                )
            })
        };
        match (member.key.as_str(), kind) {
            ("type", Some("string" | "integer" | "boolean")) => {}
            ("type", _) => {
                return Err(refuse(
                    tool,
                    "a property's type is not \"string\", \"integer\" or \"boolean\"",
                    format!("property={key:?}, type={}", shown(&member.value, input)),
                ))
            }
            ("description", _) => match member.value.as_str() {
                Some(text) => description = text.to_string(),
                None => {
                    return Err(refuse(
                        tool,
                        "a property's description is not a string",
                        format!("property={key:?}"),
                    ))
                }
            },
            ("title", _) => {}
            ("maxLength", Some("string")) => {
                let n = integer(member)?;
                if !(1..=i64::from(MAX_STRING_BYTES)).contains(&n) {
                    return Err(refuse(
                        tool,
                        "a maxLength is outside 1 ..= 1048576",
                        format!("property={key:?}, maxLength={n}"),
                    ));
                }
                max_length = Some(n as u32);
            }
            ("minimum", Some("integer")) => minimum = Some(integer(member)?),
            ("maximum", Some("integer")) => maximum = Some(integer(member)?),
            (other, _) => {
                return Err(refuse(
                    tool,
                    "a property uses a keyword the loop cannot check",
                    format!("property={key:?}, keyword={other:?}"),
                ))
            }
        }
    }
    let ty = match kind {
        Some("string") => ParamType::Str {
            max_bytes: max_length.unwrap_or(string_max_bytes),
        },
        Some("integer") => {
            let (lo, hi) = (minimum.unwrap_or(i64::MIN), maximum.unwrap_or(i64::MAX));
            if lo > hi {
                return Err(refuse(
                    tool,
                    "a property's minimum is above its maximum",
                    format!("property={key:?}, minimum={lo}, maximum={hi}"),
                ));
            }
            ParamType::Int { lo, hi }
        }
        Some("boolean") => ParamType::Bool,
        _ => {
            return Err(refuse(
                tool,
                "a property states no type",
                format!("property={key:?}"),
            ))
        }
    };
    Ok(ParamDecl {
        name: key.as_bytes().to_vec(),
        ty,
        description: description.into_bytes(),
        required: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp_tool_id;

    fn listed(name: &str, schema: &str) -> ListedTool {
        let node = json::parse(schema.as_bytes()).unwrap();
        let mut canonical = Vec::new();
        json::canonical(&node, schema.as_bytes(), &mut canonical);
        ListedTool {
            name: name.to_string(),
            id: mcp_tool_id(name, schema.as_bytes()).unwrap(),
            input_schema: canonical,
            description: Some("a tool".to_string()),
        }
    }

    fn refused(schema: &str, want: &str) {
        let e = tool_offer(&listed("t", schema), 100)
            .unwrap_err()
            .to_string();
        assert!(e.contains(want), "{e}");
    }

    #[test]
    fn the_three_types_are_read_with_their_bounds_in_name_order() {
        let offer = tool_offer(
            &listed(
                "t",
                r#"{"type":"object","properties":{"z":{"type":"boolean"},"a":{"type":"string","maxLength":7,"description":"the a"},"m":{"type":"integer","minimum":-2,"maximum":9}},"required":["a","m"],"additionalProperties":false}"#,
            ),
            100,
        )
        .unwrap();
        assert_eq!(offer.name, b"t");
        assert_eq!(offer.description, b"a tool");
        let got: Vec<(&[u8], ParamType, bool)> = offer
            .params
            .iter()
            .map(|p| (p.name.as_slice(), p.ty, p.required))
            .collect();
        assert_eq!(
            got,
            vec![
                (&b"a"[..], ParamType::Str { max_bytes: 7 }, true),
                (&b"m"[..], ParamType::Int { lo: -2, hi: 9 }, true),
                (&b"z"[..], ParamType::Bool, false),
            ]
        );
        assert_eq!(offer.params[0].description, b"the a");
    }

    #[test]
    fn unstated_bounds_take_the_default_string_bound_and_the_i64_range() {
        let offer = tool_offer(
            &listed(
                "t",
                r#"{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"}}}"#,
            ),
            100,
        )
        .unwrap();
        assert_eq!(
            offer.params[0].ty,
            ParamType::Int {
                lo: i64::MIN,
                hi: i64::MAX
            }
        );
        assert_eq!(offer.params[1].ty, ParamType::Str { max_bytes: 100 });
        let bare = tool_offer(&listed("t", r#"{"type":"object"}"#), 100).unwrap();
        assert!(bare.params.is_empty());
    }

    #[test]
    fn what_the_loop_cannot_check_is_refused_by_name() {
        refused(r#"{"type":"array"}"#, "type is not \"object\"");
        refused(r#"{"properties":{}}"#, "does not say \"type\"");
        refused(
            r#"{"type":"object","additionalProperties":true}"#,
            "additionalProperties other than false",
        );
        refused(r#"{"type":"object","oneOf":[]}"#, "keyword=\"oneOf\"");
        refused(
            r#"{"type":"object","properties":{"x":{"type":"number"}}}"#,
            "property=\"x\", type=\"number\"",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":["string","null"]}}}"#,
            "property=\"x\"",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":"string","enum":["a"]}}}"#,
            "keyword=\"enum\"",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":"integer","maxLength":3}}}"#,
            "keyword=\"maxLength\"",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":"string","maxLength":0}}}"#,
            "maxLength is outside",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":"integer","minimum":5,"maximum":1}}}"#,
            "minimum is above its maximum",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":"integer","minimum":1.5}}}"#,
            "a bound is not an integer",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":"string"}},"required":["y"]}"#,
            "property=\"y\"",
        );
        refused(
            r#"{"type":"object","properties":{"x":{}}}"#,
            "states no type",
        );
        let e = tool_offer(&listed("t", r#"{"type":"object"}"#), 0)
            .unwrap_err()
            .to_string();
        assert!(e.contains("default string bound"), "{e}");
    }
}
