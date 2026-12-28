//! A listed MCP tool as the agent loop offers it to a model (packet HW-1,
//! `evidence/review/harness-r22.txt` section 7; the typed parameters of
//! packet HAR-OFFER).
//!
//! Provenance: written in this repository (packet HW-1, 2026-12-18; packet
//! HAR-OFFER, 2026-12-20). No source is carried.
//!
//! The loop validates every call against typed parameters
//! ([`om_harness::ir::harness_loop::ParamDecl`], checked by
//! [`om_harness::ir::tool_args::check_arguments`]) before any executor is asked. A
//! tool server describes its parameters with a JSON Schema. [`tool_offer`]
//! reads the one subset of JSON Schema those types state, and refuses
//! everything else by name, so that the loop never offers a tool whose
//! arguments it would check more loosely than the schema the server
//! published. Where the loop is stricter than JSON Schema, that is said
//! below under "stricter".
//!
//! # What is read
//!
//! From the canonical `inputSchema` the listing gave
//! ([`crate::ListedTool::input_schema`], the bytes the tool's identity
//! hashes):
//!
//! - **the document**: `"type": "object"`, optional `properties`, optional
//!   `required` (an array of property names, each declared),
//!   `additionalProperties` absent or `false`; the annotations
//!   `description`, `title`, `$schema`.
//! - **every schema** (a property, an object member, an array's `items`):
//!   `type`, one name of `string`, `integer`, `number`, `boolean`, `array`,
//!   `object`; `description` (a string; carried); `title` (a string) and
//!   `examples` (an array): annotations, read and not carried.
//! - **`string`**: `maxLength` (1 ..= 1048576; absent, the caller's default
//!   bound), or `enum`, a list of 1 to 256 distinct strings of at most 1024
//!   bytes (an enum string, never beside `maxLength`).
//! - **`integer`**: `minimum` and `maximum` as integers of `i64` (absent,
//!   the `i64` range), or `enum`, a list of 1 to 256 distinct integers
//!   (never beside a bound).
//! - **`number`**: `minimum` and `maximum` as JSON numbers, inclusive,
//!   compared exactly as decimals and carried as the text the schema wrote
//!   (at most 64 bytes, an exponent of at most six digits).
//! - **`boolean`**: nothing more.
//! - **`array`**: `items` (required: one schema, any type above, nesting
//!   counted), `maxItems` (1 ..= 4096; absent, the caller's default bound),
//!   `minItems` (0 ..= `maxItems`).
//! - **`object`**: with `properties`, a closed object of typed members,
//!   `required` naming members, `additionalProperties` absent or `false`;
//!   without `properties`, `additionalProperties: false` makes a closed object
//!   with no members, and `additionalProperties` absent or `true` an
//!   UNCHECKED object (see [`ParamType::UncheckedObject`]: strict JSON,
//!   depth and size, nothing about its members).
//! - **on a property or object member only**: `default`, any JSON value,
//!   carried typed and shown to the model, checked here against the
//!   property's own type and never applied by the loop (the server applies
//!   it); `format` on a `string`, 1 to 64 bytes of `[A-Za-z0-9_-]`, carried
//!   and shown and NOT enforced; `optional`, a boolean from JSON Schema
//!   draft 3 and earlier and the style of the suite this lab is measured on,
//!   read as an annotation that must agree with `required` (`true` for a
//!   name `required` lists, or `false` for one it does not, is refused) and
//!   not carried.
//!
//! Arrays and objects nest at most 5 deep below a parameter
//! ([`om_harness::ir::harness_loop::MAX_PARAM_NESTING`]).
//!
//! # Refused, each naming the tool, the property path and the keyword
//!
//! Any other keyword (`pattern`, `minLength`, `exclusiveMinimum`,
//! `multipleOf`, `anyOf`, `oneOf`, `allOf`, `$ref`, `const`,
//! `uniqueItems`, `prefixItems`, `patternProperties`, ...); a list of
//! types; a schema with no `type`; `enum` on a `number`, `boolean`, `array`
//! or `object`; a keyword of another type's (`maxLength` on an integer);
//! `additionalProperties` that is a schema, or `true` beside `properties`;
//! an array with no `items`; `default`, `format` or `optional` inside
//! `items`; a
//! `default` that is not a value of its property's type (`null` for a
//! string included); a `required` name that is not a property; nesting past
//! the bound. The parameters come out strictly ascending by name, the order
//! the plan requires.
//!
//! # Stricter than JSON Schema
//!
//! - `maxLength` counts bytes, not characters: a string of multi-byte
//!   characters within the schema's bound in characters can be refused.
//! - `integer` refuses `1.0`, which JSON Schema 2019-09 counts an integer.
//! - a typed object with `additionalProperties` absent refuses a member it
//!   does not name, as the document level always did; the schema the
//!   endpoint is sent says `additionalProperties: false`.
//! - an unchecked object refuses nesting deeper than 8 and more than 4096
//!   values.
//! - a number is refused past 64 bytes or a six-digit exponent.

use crate::stdio::ListedTool;
use om_harness::ir::harness_loop::{
    ArgValue, ParamDecl, ParamType, ToolOffer, MAX_ARRAY_ITEMS, MAX_ENUM_VALUES,
    MAX_ENUM_VALUE_BYTES, MAX_PARAM_NESTING,
};
use om_ir::OmError;
use om_json::{self as json, Node, Value};
use std::collections::BTreeSet;

/// The largest `maxLength` read, the plan's bound on a string parameter.
const MAX_STRING_BYTES: u32 = 1 << 20;

fn refuse(tool: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!(
        "harness.mcp.offer: {what} (tool={tool:?}, {detail})"
    ))
}

/// The value a JSON node states, as the loop holds an argument: a string,
/// an integer of `i64`, any other number as its text exactly as written, a
/// boolean, null, a list, or a map with its members sorted by the bytes of
/// their names. The edge reads a call's arguments with this when an offered
/// tool has a typed parameter, and this module reads a `default` with it.
pub fn arg_value(node: &Node, input: &[u8]) -> ArgValue {
    match &node.value {
        Value::Str(s) => ArgValue::Str(s.as_bytes().to_vec()),
        Value::Number { int: Some(n) } => ArgValue::Int(*n),
        Value::Number { int: None } => ArgValue::Num(node.bytes(input).to_vec()),
        Value::Bool(b) => ArgValue::Bool(*b),
        Value::Null => ArgValue::Null,
        Value::Array(items) => ArgValue::List(items.iter().map(|i| arg_value(i, input)).collect()),
        Value::Object(members) => {
            let mut map: Vec<(Vec<u8>, ArgValue)> = members
                .iter()
                .map(|m| (m.key.as_bytes().to_vec(), arg_value(&m.value, input)))
                .collect();
            map.sort_by(|a, b| a.0.cmp(&b.0));
            ArgValue::Map(map)
        }
    }
}

/// The caller's bounds for what a schema leaves unstated.
struct Bounds {
    string_max_bytes: u32,
    array_max_items: u32,
}

/// One reading: the tool's name and the canonical schema bytes.
struct Read<'a> {
    tool: &'a str,
    input: &'a [u8],
    bounds: Bounds,
}

impl Read<'_> {
    fn refuse(&self, what: &str, detail: impl std::fmt::Display) -> OmError {
        refuse(self.tool, what, detail)
    }

    fn shown(&self, node: &Node) -> String {
        String::from_utf8_lossy(node.bytes(self.input)).into_owned()
    }
}

/// The offer of `tool`: its name, the listing's description (empty when the
/// listing gave none), and its parameters read from its `inputSchema`.
/// `string_max_bytes` bounds a string property that states no `maxLength`;
/// `array_max_items` bounds an array that states no `maxItems`.
pub fn tool_offer(
    tool: &ListedTool,
    string_max_bytes: u32,
    array_max_items: u32,
) -> Result<ToolOffer, OmError> {
    let name = tool.name.as_str();
    if string_max_bytes == 0 || string_max_bytes > MAX_STRING_BYTES {
        return Err(refuse(
            name,
            "the default string bound is outside 1 ..= 1048576",
            format!("string_max_bytes={string_max_bytes}"),
        ));
    }
    if array_max_items == 0 || array_max_items > MAX_ARRAY_ITEMS {
        return Err(refuse(
            name,
            "the default array bound is outside 1 ..= 4096",
            format!("array_max_items={array_max_items}"),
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
    let read = Read {
        tool: name,
        input,
        bounds: Bounds {
            string_max_bytes,
            array_max_items,
        },
    };
    let Some(members) = root.as_object() else {
        return Err(read.refuse(
            "the input schema is not an object",
            format!("kind={}", root.kind()),
        ));
    };
    let mut properties: Option<&Node> = None;
    let mut required: Option<&Node> = None;
    let mut typed = false;
    for member in members {
        match member.key.as_str() {
            "type" => {
                if member.value.as_str() != Some("object") {
                    return Err(read.refuse(
                        "the input schema's type is not \"object\"",
                        format!("type={}", read.shown(&member.value)),
                    ));
                }
                typed = true;
            }
            "properties" => {
                if !member.value.is_object() {
                    return Err(read.refuse(
                        "properties is not an object",
                        format!("kind={}", member.value.kind()),
                    ));
                }
                properties = Some(&member.value);
            }
            "required" => required = Some(&member.value),
            "additionalProperties" => {
                if member.value.as_bool() != Some(false) {
                    return Err(read.refuse(
                        "additionalProperties other than false cannot be offered (the loop checks named parameters only)",
                        format!("additionalProperties={}", read.shown(&member.value)),
                    ));
                }
            }
            "description" | "title" | "$schema" => {}
            other => {
                return Err(read.refuse(
                    "the input schema uses a keyword the loop cannot check",
                    format!("keyword={other:?}"),
                ));
            }
        }
    }
    if !typed {
        return Err(read.refuse(
            "the input schema does not say \"type\": \"object\"",
            "type=absent",
        ));
    }
    let params = read.members(properties, required, "", 0)?;
    Ok(ToolOffer {
        name: tool.name.as_bytes().to_vec(),
        description: tool.description.clone().unwrap_or_default().into_bytes(),
        params,
    })
}

fn joined(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

impl Read<'_> {
    /// The members of an object (or the document's parameters) under
    /// `prefix`, strictly ascending by name, each `required` as the list
    /// says.
    fn members(
        &self,
        properties: Option<&Node>,
        required: Option<&Node>,
        prefix: &str,
        nesting: usize,
    ) -> Result<Vec<ParamDecl>, OmError> {
        let mut names: Vec<&str> = Vec::new();
        if let Some(required) = required {
            let Some(items) = required.as_array() else {
                return Err(self.refuse(
                    "required is not an array",
                    format!("property={prefix:?}, kind={}", required.kind()),
                ));
            };
            for item in items {
                let Some(text) = item.as_str() else {
                    return Err(self.refuse(
                        "an entry of required is not a string",
                        format!("property={prefix:?}, kind={}", item.kind()),
                    ));
                };
                names.push(text);
            }
        }
        let declared = properties.and_then(Node::as_object).unwrap_or(&[]);
        let has: BTreeSet<&str> = declared.iter().map(|m| m.key.as_str()).collect();
        if let Some(wanted) = names.iter().find(|name| !has.contains(*name)) {
            return Err(self.refuse(
                "required names a property the schema does not declare",
                format!("property={:?}", joined(prefix, wanted)),
            ));
        }
        let names: BTreeSet<&str> = names.into_iter().collect();
        let mut params = Vec::with_capacity(declared.len());
        for member in declared {
            let path = joined(prefix, &member.key);
            let is_required = names.contains(member.key.as_str());
            params.push(self.decl(&member.key, &path, &member.value, is_required, nesting)?);
        }
        params.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(params)
    }

    /// One property or object member.
    fn decl(
        &self,
        key: &str,
        path: &str,
        node: &Node,
        required: bool,
        nesting: usize,
    ) -> Result<ParamDecl, OmError> {
        let (ty, description) = self.schema(path, node, nesting, true)?;
        let mut default = None;
        let mut format = None;
        for member in node.as_object().unwrap_or(&[]) {
            match member.key.as_str() {
                "default" => {
                    let value = arg_value(&member.value, self.input);
                    if let Err((_, why)) =
                        om_harness::ir::tool_args::check_value(&ty, &value, path.as_bytes())
                    {
                        return Err(self.refuse(
                            "a default is not a value of its property's type",
                            format!(
                                "property={path:?}, default={}, why={why:?}",
                                self.shown(&member.value)
                            ),
                        ));
                    }
                    default = Some(value);
                }
                "format" => {
                    let text = member.value.as_str().unwrap_or("");
                    let named = !text.is_empty()
                        && text.len() <= 64
                        && text
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
                    if !named {
                        return Err(self.refuse(
                            "a format is not 1 to 64 bytes of [A-Za-z0-9_-]",
                            format!("property={path:?}, format={}", self.shown(&member.value)),
                        ));
                    }
                    if !matches!(ty, ParamType::Str { .. } | ParamType::StrEnum { .. }) {
                        return Err(self.refuse(
                            "a format on a property that is not a string",
                            format!("property={path:?}, keyword=\"format\""),
                        ));
                    }
                    format = Some(text.as_bytes().to_vec());
                }
                "optional" => match member.value.as_bool() {
                    Some(optional) if optional == required => {
                        return Err(self.refuse(
                            "optional disagrees with required",
                            format!("property={path:?}, optional={optional}, required={required}"),
                        ))
                    }
                    Some(_) => {}
                    None => {
                        return Err(self.refuse(
                            "optional is not a boolean",
                            format!("property={path:?}, optional={}", self.shown(&member.value)),
                        ))
                    }
                },
                _ => {}
            }
        }
        Ok(ParamDecl {
            name: key.as_bytes().to_vec(),
            ty,
            description,
            required,
            default,
            format,
        })
    }

    /// The type and description of one schema at `path`. `member` is true
    /// for a property or object member, which may carry `default`,
    /// `format` and `optional` (read by [`Read::decl`]); false for `items`.
    fn schema(
        &self,
        path: &str,
        node: &Node,
        nesting: usize,
        member: bool,
    ) -> Result<(ParamType, Vec<u8>), OmError> {
        let Some(members) = node.as_object() else {
            return Err(self.refuse(
                "a property's schema is not an object",
                format!("property={path:?}, kind={}", node.kind()),
            ));
        };
        let kind = match node.get("type").map(|m| &m.value) {
            None => {
                return Err(self.refuse(
                    "a property states no type",
                    format!("property={path:?}"),
                ))
            }
            Some(t) => match t.as_str() {
                Some(k @ ("string" | "integer" | "number" | "boolean" | "array" | "object")) => k,
                _ => {
                    return Err(self.refuse(
                        "a property's type is not one of \"string\", \"integer\", \"number\", \"boolean\", \"array\", \"object\"",
                        format!("property={path:?}, type={}", self.shown(t)),
                    ))
                }
            },
        };
        let mut description = Vec::new();
        let mut max_length: Option<u32> = None;
        let (mut int_min, mut int_max): (Option<i64>, Option<i64>) = (None, None);
        let (mut num_min, mut num_max): (Option<Vec<u8>>, Option<Vec<u8>>) = (None, None);
        let mut enumerated: Option<&Node> = None;
        let mut items: Option<&Node> = None;
        let (mut min_items, mut max_items): (Option<u32>, Option<u32>) = (None, None);
        let mut properties: Option<&Node> = None;
        let mut required: Option<&Node> = None;
        let mut additional: Option<bool> = None;
        for m in members {
            let keyword = m.key.as_str();
            let integer = || {
                m.value.as_i64().ok_or_else(|| {
                    self.refuse(
                        "a bound is not an integer",
                        format!(
                            "property={path:?}, keyword={keyword:?}, value={}",
                            self.shown(&m.value)
                        ),
                    )
                })
            };
            match (keyword, kind) {
                ("type", _) => {}
                ("description", _) => match m.value.as_str() {
                    Some(text) => description = text.as_bytes().to_vec(),
                    None => {
                        return Err(self.refuse(
                            "a property's description is not a string",
                            format!("property={path:?}"),
                        ))
                    }
                },
                ("title", _) if m.value.as_str().is_some() => {}
                ("examples", _) if m.value.as_array().is_some() => {}
                ("default" | "format" | "optional", _) if member => {}
                ("maxLength", "string") => {
                    let n = integer()?;
                    if !(1..=i64::from(MAX_STRING_BYTES)).contains(&n) {
                        return Err(self.refuse(
                            "a maxLength is outside 1 ..= 1048576",
                            format!("property={path:?}, maxLength={n}"),
                        ));
                    }
                    max_length = Some(n as u32);
                }
                ("minimum", "integer") => int_min = Some(integer()?),
                ("maximum", "integer") => int_max = Some(integer()?),
                ("minimum" | "maximum", "number") => {
                    let text = m.value.bytes(self.input);
                    let ok = matches!(m.value.value, Value::Number { .. })
                        && om_harness::ir::tool_args::read_number(text).is_some();
                    if !ok {
                        return Err(self.refuse(
                            "a number bound is not a JSON number of at most 64 bytes with an exponent of at most six digits",
                            format!(
                                "property={path:?}, keyword={keyword:?}, value={}",
                                self.shown(&m.value)
                            ),
                        ));
                    }
                    if keyword == "minimum" {
                        num_min = Some(text.to_vec());
                    } else {
                        num_max = Some(text.to_vec());
                    }
                }
                ("enum", "string" | "integer") => enumerated = Some(&m.value),
                ("items", "array") => items = Some(&m.value),
                ("minItems" | "maxItems", "array") => {
                    let n = integer()?;
                    if !(0..=i64::from(MAX_ARRAY_ITEMS)).contains(&n) {
                        return Err(self.refuse(
                            "an item bound is outside 0 ..= 4096",
                            format!("property={path:?}, keyword={keyword:?}, value={n}"),
                        ));
                    }
                    if keyword == "minItems" {
                        min_items = Some(n as u32);
                    } else {
                        max_items = Some(n as u32);
                    }
                }
                ("properties", "object") => {
                    if !m.value.is_object() {
                        return Err(self.refuse(
                            "properties is not an object",
                            format!("property={path:?}, kind={}", m.value.kind()),
                        ));
                    }
                    properties = Some(&m.value);
                }
                ("required", "object") => required = Some(&m.value),
                ("additionalProperties", "object") => match m.value.as_bool() {
                    Some(b) => additional = Some(b),
                    None => {
                        return Err(self.refuse(
                            "additionalProperties is a schema, which the loop cannot check",
                            format!("property={path:?}"),
                        ))
                    }
                },
                (other, _) => {
                    return Err(self.refuse(
                        "a property uses a keyword the loop cannot check",
                        format!("property={path:?}, keyword={other:?}"),
                    ))
                }
            }
        }
        let container = matches!(kind, "array" | "object");
        if container && nesting >= MAX_PARAM_NESTING {
            return Err(self.refuse(
                "arrays and objects nest deeper than 5 below a parameter",
                format!("property={path:?}"),
            ));
        }
        let ty = match kind {
            "string" => match (enumerated, max_length) {
                (Some(_), Some(_)) => {
                    return Err(self.refuse(
                        "enum beside maxLength",
                        format!("property={path:?}, keyword=\"maxLength\""),
                    ))
                }
                (Some(list), None) => ParamType::StrEnum {
                    values: self.enum_strings(path, list)?,
                },
                (None, max) => ParamType::Str {
                    max_bytes: max.unwrap_or(self.bounds.string_max_bytes),
                },
            },
            "integer" => match (enumerated, int_min.is_some() || int_max.is_some()) {
                (Some(_), true) => {
                    return Err(self.refuse(
                        "enum beside a bound",
                        format!("property={path:?}, keyword=\"enum\""),
                    ))
                }
                (Some(list), false) => ParamType::IntEnum {
                    values: self.enum_integers(path, list)?,
                },
                (None, _) => {
                    let (lo, hi) = (int_min.unwrap_or(i64::MIN), int_max.unwrap_or(i64::MAX));
                    if lo > hi {
                        return Err(self.refuse(
                            "a property's minimum is above its maximum",
                            format!("property={path:?}, minimum={lo}, maximum={hi}"),
                        ));
                    }
                    ParamType::Int { lo, hi }
                }
            },
            "number" => {
                if let (Some(lo), Some(hi)) = (&num_min, &num_max) {
                    let read = |t: &[u8]| om_harness::ir::tool_args::read_number(t);
                    if let (Some(lo), Some(hi)) = (read(lo), read(hi)) {
                        if om_harness::ir::tool_args::compare(&lo, &hi) == std::cmp::Ordering::Greater {
                            return Err(self.refuse(
                                "a property's minimum is above its maximum",
                                format!("property={path:?}"),
                            ));
                        }
                    }
                }
                ParamType::Number {
                    min: num_min,
                    max: num_max,
                }
            }
            "boolean" => ParamType::Bool,
            "array" => {
                let Some(items) = items else {
                    return Err(self.refuse(
                        "an array states no items",
                        format!("property={path:?}"),
                    ));
                };
                let max_items = max_items.unwrap_or(self.bounds.array_max_items);
                let min_items = min_items.unwrap_or(0);
                if max_items == 0 || min_items > max_items {
                    return Err(self.refuse(
                        "an array's item bounds are not 0 <= minItems <= maxItems, 1 <= maxItems",
                        format!("property={path:?}, minItems={min_items}, maxItems={max_items}"),
                    ));
                }
                let inner = format!("{path}[]");
                let (item_ty, items_description) = self.schema(&inner, items, nesting + 1, false)?;
                ParamType::Array {
                    items: Box::new(item_ty),
                    items_description,
                    min_items,
                    max_items,
                }
            }
            _ => match (properties, additional) {
                (None, None | Some(true)) => {
                    if required.is_some() {
                        return Err(self.refuse(
                            "required on an object with no properties",
                            format!("property={path:?}"),
                        ));
                    }
                    ParamType::UncheckedObject
                }
                (Some(_), Some(true)) => {
                    return Err(self.refuse(
                        "additionalProperties true beside properties (a partly typed object) cannot be offered",
                        format!("property={path:?}"),
                    ))
                }
                (props, None | Some(false)) => ParamType::Object {
                    props: self.members(props, required, path, nesting + 1)?,
                },
            },
        };
        Ok((ty, description))
    }

    fn enum_strings(&self, path: &str, list: &Node) -> Result<Vec<Vec<u8>>, OmError> {
        let items = self.enum_items(path, list)?;
        let mut values: Vec<Vec<u8>> = Vec::with_capacity(items.len());
        for item in items {
            let Some(text) = item.as_str() else {
                return Err(self.refuse(
                    "an enum value is not of its property's type",
                    format!("property={path:?}, value={}", self.shown(item)),
                ));
            };
            if text.len() > MAX_ENUM_VALUE_BYTES {
                return Err(self.refuse(
                    "an enum value is longer than 1024 bytes",
                    format!("property={path:?}, len={}", text.len()),
                ));
            }
            if values.iter().any(|v| v == text.as_bytes()) {
                return Err(self.refuse(
                    "an enum lists one value twice",
                    format!("property={path:?}, value={}", self.shown(item)),
                ));
            }
            values.push(text.as_bytes().to_vec());
        }
        Ok(values)
    }

    fn enum_integers(&self, path: &str, list: &Node) -> Result<Vec<i64>, OmError> {
        let items = self.enum_items(path, list)?;
        let mut values: Vec<i64> = Vec::with_capacity(items.len());
        for item in items {
            let Some(n) = item.as_i64() else {
                return Err(self.refuse(
                    "an enum value is not of its property's type",
                    format!("property={path:?}, value={}", self.shown(item)),
                ));
            };
            if values.contains(&n) {
                return Err(self.refuse(
                    "an enum lists one value twice",
                    format!("property={path:?}, value={n}"),
                ));
            }
            values.push(n);
        }
        Ok(values)
    }

    fn enum_items<'n>(&self, path: &str, list: &'n Node) -> Result<&'n [Node], OmError> {
        match list.as_array() {
            Some(items) if !items.is_empty() && items.len() <= MAX_ENUM_VALUES => Ok(items),
            _ => Err(self.refuse(
                "an enum is not a list of 1 to 256 values",
                format!("property={path:?}, enum={}", self.shown(list)),
            )),
        }
    }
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

    fn offer(schema: &str) -> ToolOffer {
        tool_offer(&listed("t", schema), 100, 10).unwrap_or_else(|e| panic!("{schema}: {e}"))
    }

    /// The one parameter `x` of `{"type":"object","properties":{"x":<schema>}}`.
    fn one(schema: &str) -> ParamDecl {
        let mut o = offer(&format!(
            r#"{{"type":"object","properties":{{"x":{schema}}}}}"#
        ));
        assert_eq!(o.params.len(), 1);
        o.params.remove(0)
    }

    fn refused(schema: &str, want: &str) {
        let e = tool_offer(&listed("t", schema), 100, 10)
            .unwrap_err()
            .to_string();
        assert!(e.contains(want), "{schema}: {e}");
        assert!(e.contains("tool=\"t\""), "{e}");
    }

    /// `x`'s schema refused, the refusal naming `want`.
    fn refused_x(schema: &str, want: &str) {
        refused(
            &format!(r#"{{"type":"object","properties":{{"x":{schema}}}}}"#),
            want,
        );
    }

    #[test]
    fn every_bound_holds_at_its_limit() {
        let listed_x = listed("t", r#"{"type":"object"}"#);
        assert!(tool_offer(&listed_x, MAX_STRING_BYTES, MAX_ARRAY_ITEMS).is_ok());
        assert!(tool_offer(&listed_x, MAX_STRING_BYTES + 1, 1).is_err());
        assert!(tool_offer(&listed_x, 1, MAX_ARRAY_ITEMS + 1).is_err());
        // A minimum equal to its maximum.
        one(r#"{"type":"integer","minimum":3,"maximum":3}"#);
        one(r#"{"type":"array","items":{"type":"boolean"},"minItems":2,"maxItems":2}"#);
        let longest = "e".repeat(MAX_ENUM_VALUE_BYTES);
        one(&format!(r#"{{"type":"string","enum":["{longest}"]}}"#));
    }

    #[test]
    fn the_three_types_are_read_with_their_bounds_in_name_order() {
        let offer = offer(
            r#"{"type":"object","properties":{"z":{"type":"boolean"},"a":{"type":"string","maxLength":7,"description":"the a"},"m":{"type":"integer","minimum":-2,"maximum":9}},"required":["a","m"],"additionalProperties":false}"#,
        );
        assert_eq!(offer.name, b"t");
        assert_eq!(offer.description, b"a tool");
        let got: Vec<(&[u8], ParamType, bool)> = offer
            .params
            .iter()
            .map(|p| (p.name.as_slice(), p.ty.clone(), p.required))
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
        assert!(offer.params.iter().all(|p| !p.is_typed()));
    }

    #[test]
    fn unstated_bounds_take_the_default_string_bound_and_the_i64_range() {
        let offer = offer(
            r#"{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"}}}"#,
        );
        assert_eq!(
            offer.params[0].ty,
            ParamType::Int {
                lo: i64::MIN,
                hi: i64::MAX
            }
        );
        assert_eq!(offer.params[1].ty, ParamType::Str { max_bytes: 100 });
        let bare = tool_offer(&listed("t", r#"{"type":"object"}"#), 100, 10).unwrap();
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
        refused_x(r#"{"type":["string","null"]}"#, "property=\"x\"");
        refused_x(r#"{"type":"float"}"#, "property=\"x\", type=\"float\"");
        refused_x(r#"{"type":"dict"}"#, "type=\"dict\"");
        refused_x(
            r#"{"type":"integer","maxLength":3}"#,
            "keyword=\"maxLength\"",
        );
        refused_x(r#"{"type":"string","maxLength":0}"#, "maxLength is outside");
        refused_x(
            r#"{"type":"integer","minimum":5,"maximum":1}"#,
            "minimum is above its maximum",
        );
        refused_x(
            r#"{"type":"integer","minimum":1.5}"#,
            "a bound is not an integer",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":"string"}},"required":["y"]}"#,
            "property=\"y\"",
        );
        refused_x(r#"{}"#, "states no type");
        for keyword in [
            "pattern",
            "minLength",
            "anyOf",
            "$ref",
            "const",
            "exclusiveMinimum",
        ] {
            refused_x(
                &format!(r#"{{"type":"string","{keyword}":1}}"#),
                &format!("property=\"x\", keyword=\"{keyword}\""),
            );
        }
        let e = tool_offer(&listed("t", r#"{"type":"object"}"#), 0, 10)
            .unwrap_err()
            .to_string();
        assert!(e.contains("default string bound"), "{e}");
        let e = tool_offer(&listed("t", r#"{"type":"object"}"#), 10, 0)
            .unwrap_err()
            .to_string();
        assert!(e.contains("default array bound"), "{e}");
        let e = tool_offer(&listed("t", r#"{"type":"object"}"#), 10, 4097)
            .unwrap_err()
            .to_string();
        assert!(e.contains("default array bound"), "{e}");
    }

    #[test]
    fn a_number_keeps_its_bounds_as_the_schema_wrote_them() {
        let p = one(r#"{"type":"number","minimum":-0.5,"maximum":1e3}"#);
        assert_eq!(
            p.ty,
            ParamType::Number {
                min: Some(b"-0.5".to_vec()),
                max: Some(b"1e3".to_vec())
            }
        );
        assert!(p.is_typed());
        assert_eq!(
            one(r#"{"type":"number"}"#).ty,
            ParamType::Number {
                min: None,
                max: None
            }
        );
        assert_eq!(
            one(r#"{"type":"number","minimum":3}"#).ty,
            ParamType::Number {
                min: Some(b"3".to_vec()),
                max: None
            }
        );
        refused_x(
            r#"{"type":"number","minimum":2,"maximum":1.5}"#,
            "minimum is above its maximum",
        );
        refused_x(r#"{"type":"number","maximum":"1"}"#, "a number bound");
        refused_x(r#"{"type":"number","maximum":1e1000000}"#, "a number bound");
        refused_x(r#"{"type":"number","enum":[1.5]}"#, "keyword=\"enum\"");
        refused_x(
            r#"{"type":"number","exclusiveMaximum":1}"#,
            "keyword=\"exclusiveMaximum\"",
        );
    }

    #[test]
    fn an_enum_keeps_its_order_and_refuses_what_is_not_its_type() {
        let p = one(r#"{"type":"string","enum":["b","a"],"description":"pick"}"#);
        assert_eq!(
            p.ty,
            ParamType::StrEnum {
                values: vec![b"b".to_vec(), b"a".to_vec()]
            }
        );
        assert_eq!(p.description, b"pick");
        assert_eq!(
            one(r#"{"type":"integer","enum":[3,-1]}"#).ty,
            ParamType::IntEnum {
                values: vec![3, -1]
            }
        );
        refused_x(r#"{"type":"string","enum":[]}"#, "not a list of 1 to 256");
        refused_x(r#"{"type":"string","enum":"a"}"#, "not a list of 1 to 256");
        refused_x(
            r#"{"type":"string","enum":["a",1]}"#,
            "not of its property's type",
        );
        refused_x(
            r#"{"type":"integer","enum":[1,1.5]}"#,
            "not of its property's type",
        );
        refused_x(r#"{"type":"string","enum":["a","a"]}"#, "one value twice");
        refused_x(r#"{"type":"integer","enum":[2,2]}"#, "one value twice");
        refused_x(
            r#"{"type":"string","enum":["a"],"maxLength":3}"#,
            "enum beside maxLength",
        );
        refused_x(
            r#"{"type":"integer","enum":[1],"minimum":0}"#,
            "enum beside a bound",
        );
        refused_x(r#"{"type":"boolean","enum":[true]}"#, "keyword=\"enum\"");
        let many: Vec<String> = (0..257).map(|i| format!("\"v{i}\"")).collect();
        refused_x(
            &format!(r#"{{"type":"string","enum":[{}]}}"#, many.join(",")),
            "not a list of 1 to 256",
        );
        let long = "a".repeat(1025);
        refused_x(
            &format!(r#"{{"type":"string","enum":["{long}"]}}"#),
            "longer than 1024 bytes",
        );
    }

    #[test]
    fn an_array_takes_its_items_and_bounds_or_the_callers() {
        let p = one(
            r#"{"type":"array","items":{"type":"number","description":"a reading"},"minItems":1,"maxItems":3}"#,
        );
        assert_eq!(
            p.ty,
            ParamType::Array {
                items: Box::new(ParamType::Number {
                    min: None,
                    max: None
                }),
                items_description: b"a reading".to_vec(),
                min_items: 1,
                max_items: 3
            }
        );
        assert_eq!(
            one(r#"{"type":"array","items":{"type":"string"}}"#).ty,
            ParamType::Array {
                items: Box::new(ParamType::Str { max_bytes: 100 }),
                items_description: Vec::new(),
                min_items: 0,
                max_items: 10
            }
        );
        refused_x(r#"{"type":"array"}"#, "an array states no items");
        refused_x(
            r#"{"type":"array","items":{"type":"string"},"minItems":4,"maxItems":3}"#,
            "item bounds",
        );
        refused_x(
            r#"{"type":"array","items":{"type":"string"},"maxItems":0}"#,
            "item bounds",
        );
        refused_x(
            r#"{"type":"array","items":{"type":"string"},"maxItems":4097}"#,
            "outside 0 ..= 4096",
        );
        refused_x(
            r#"{"type":"array","items":{"type":"string","default":"a"}}"#,
            "property=\"x[]\", keyword=\"default\"",
        );
        refused_x(
            r#"{"type":"array","items":{"type":"string","format":"uri"}}"#,
            "keyword=\"format\"",
        );
        refused_x(
            r#"{"type":"array","items":[{"type":"string"}]}"#,
            "property=\"x[]\"",
        );
        refused_x(
            r#"{"type":"array","items":{"type":"string"},"uniqueItems":true}"#,
            "keyword=\"uniqueItems\"",
        );
    }

    #[test]
    fn an_object_is_typed_with_properties_and_unchecked_without() {
        let p = one(
            r#"{"type":"object","properties":{"lon":{"type":"number"},"lat":{"type":"number","default":0}},"required":["lon"]}"#,
        );
        let ParamType::Object { props } = &p.ty else {
            panic!("{:?}", p.ty);
        };
        assert_eq!(props.len(), 2);
        assert_eq!(props[0].name, b"lat");
        assert!(!props[0].required);
        assert_eq!(props[0].default, Some(ArgValue::Int(0)));
        assert_eq!(props[1].name, b"lon");
        assert!(props[1].required);
        assert_eq!(one(r#"{"type":"object"}"#).ty, ParamType::UncheckedObject);
        assert_eq!(
            one(r#"{"type":"object","additionalProperties":true}"#).ty,
            ParamType::UncheckedObject
        );
        assert_eq!(
            one(r#"{"type":"object","additionalProperties":false}"#).ty,
            ParamType::Object { props: Vec::new() }
        );
        assert_eq!(
            one(r#"{"type":"object","properties":{}}"#).ty,
            ParamType::Object { props: Vec::new() }
        );
        refused_x(
            r#"{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true}"#,
            "partly typed object",
        );
        refused_x(
            r#"{"type":"object","additionalProperties":{"type":"string"}}"#,
            "additionalProperties is a schema",
        );
        refused_x(
            r#"{"type":"object","required":["a"]}"#,
            "required on an object with no properties",
        );
        refused_x(
            r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["b","a","0"]}"#,
            "property=\"x.b\"",
        );
        refused_x(
            r#"{"type":"object","properties":{"a":{"type":"set"}}}"#,
            "property=\"x.a\", type=\"set\"",
        );
        refused_x(
            r#"{"type":"object","patternProperties":{}}"#,
            "keyword=\"patternProperties\"",
        );
    }

    #[test]
    fn nesting_is_bounded_at_five_arrays_and_objects() {
        let mut deep = r#"{"type":"string"}"#.to_string();
        for _ in 0..MAX_PARAM_NESTING {
            deep = format!(r#"{{"type":"array","items":{deep}}}"#);
        }
        assert!(matches!(one(&deep).ty, ParamType::Array { .. }));
        let deeper = format!(r#"{{"type":"array","items":{deep}}}"#);
        refused_x(&deeper, "property=\"x[][][][][]\"");
        refused_x(&deeper, "nest deeper than 5");
        let mut objects = r#"{"type":"object"}"#.to_string();
        for _ in 0..MAX_PARAM_NESTING {
            objects = format!(r#"{{"type":"object","properties":{{"o":{objects}}}}}"#);
        }
        refused_x(&objects, "property=\"x.o.o.o.o.o\"");
    }

    #[test]
    fn a_default_is_carried_typed_and_must_be_of_its_type() {
        let p = one(r#"{"type":"string","default":"metric","description":"units"}"#);
        assert_eq!(p.default, Some(ArgValue::Str(b"metric".to_vec())));
        assert!(p.is_typed());
        assert_eq!(
            one(r#"{"type":"number","default":2.50}"#).default,
            Some(ArgValue::Num(b"2.50".to_vec()))
        );
        assert_eq!(
            one(r#"{"type":"array","items":{"type":"integer"},"default":[3,1]}"#).default,
            Some(ArgValue::List(vec![ArgValue::Int(3), ArgValue::Int(1)]))
        );
        assert_eq!(
            one(r#"{"type":"object","default":{"b":1,"a":null}}"#).default,
            Some(ArgValue::Map(vec![
                (b"a".to_vec(), ArgValue::Null),
                (b"b".to_vec(), ArgValue::Int(1))
            ]))
        );
        refused_x(
            r#"{"type":"string","default":null}"#,
            "a default is not a value of its property's type",
        );
        refused_x(r#"{"type":"string","default":null}"#, "why=WrongType");
        refused_x(
            r#"{"type":"integer","maximum":3,"default":4}"#,
            "why=OutOfRange",
        );
        refused_x(
            r#"{"type":"string","enum":["a"],"default":"b"}"#,
            "why=NotListed",
        );
        refused_x(
            r#"{"type":"string","maxLength":2,"default":"abc"}"#,
            "why=TooLong",
        );
        refused_x(
            r#"{"type":"array","items":{"type":"integer"},"maxItems":1,"default":[1,2]}"#,
            "why=TooMany",
        );
        refused_x(r#"{"type":"integer","default":1.0}"#, "why=WrongType");
    }

    #[test]
    fn format_is_an_annotation_on_strings_and_optional_must_agree_with_required() {
        let p = one(r#"{"type":"string","format":"date-time"}"#);
        assert_eq!(p.format, Some(b"date-time".to_vec()));
        assert!(p.is_typed());
        refused_x(
            r#"{"type":"integer","format":"int32"}"#,
            "a format on a property that is not a string",
        );
        refused_x(r#"{"type":"string","format":"a b"}"#, "not 1 to 64 bytes");
        refused_x(r#"{"type":"string","format":1}"#, "not 1 to 64 bytes");
        let p = one(r#"{"type":"string","optional":true}"#);
        assert!(!p.required && !p.is_typed());
        refused_x(
            r#"{"type":"string","optional":false}"#,
            "optional disagrees with required",
        );
        refused_x(
            r#"{"type":"string","optional":"yes"}"#,
            "optional is not a boolean",
        );
        refused(
            r#"{"type":"object","properties":{"x":{"type":"string","optional":true}},"required":["x"]}"#,
            "optional=true, required=true",
        );
        let o = offer(
            r#"{"type":"object","properties":{"x":{"type":"string","optional":false}},"required":["x"]}"#,
        );
        assert!(o.params[0].required);
        let p = one(r#"{"type":"string","title":"X","examples":["a","b"]}"#);
        assert_eq!(p.ty, ParamType::Str { max_bytes: 100 });
        assert!(!p.is_typed());
        refused_x(
            r#"{"type":"string","examples":"a"}"#,
            "keyword=\"examples\"",
        );
        refused_x(r#"{"type":"string","title":1}"#, "keyword=\"title\"");
    }

    /// A schema in the style of the suite's multi-turn documents, after the
    /// adapter has turned its Python type names into JSON Schema.
    #[test]
    fn a_suite_style_schema_is_offered_whole() {
        let o = offer(
            r#"{"type":"object","properties":{"destination":{"type":"string","description":"where"},"distance":{"type":"number","description":"km"},"waypoints":{"type":"array","items":{"type":"number"},"description":"stops"},"options":{"type":"object","properties":{"avoid_tolls":{"type":"boolean","default":false}},"description":"opts"},"metadata":{"type":"object","description":"anything","default":{}},"mode":{"type":"string","enum":["drive","walk"],"default":"drive"},"retries":{"type":"integer","default":3}},"required":["destination","distance"]}"#,
        );
        let names: Vec<&[u8]> = o.params.iter().map(|p| p.name.as_slice()).collect();
        assert_eq!(
            names,
            vec![
                &b"destination"[..],
                b"distance",
                b"metadata",
                b"mode",
                b"options",
                b"retries",
                b"waypoints"
            ]
        );
        assert_eq!(o.params[2].ty, ParamType::UncheckedObject);
        assert_eq!(o.params[2].default, Some(ArgValue::Map(Vec::new())));
        assert_eq!(o.params[5].default, Some(ArgValue::Int(3)));
        assert!(o.params[0].required && o.params[1].required && !o.params[3].required);
    }
}
