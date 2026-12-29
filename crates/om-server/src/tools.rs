//! Tools at the JSON edge of the chat route: the offered list and the calls of
//! earlier turns become the text the chat template writes for them, and the
//! calls in a reply become the `tool_calls` OpenAI clients read (ONE_MIND.md
//! section 3.4.6; packet A-1).
//!
//! Provenance: written in this repository (packet A-1, 2026-12-17). No source
//! file is carried. What the template writes is checked against the
//! checkpoint's own template by `tests/tool_parity.rs`.
//!
//! # In: JSON as the template writes it
//!
//! The template writes a tool with Jinja's `tojson` as `transformers` sets it
//! up (`json.dumps` with `ensure_ascii=False`: members in the order given,
//! `", "` and `": "` between them), and an argument that is neither an object
//! nor a list as Python's `str` of it. [`Json`] keeps member order and writes
//! both. Refused, because the text would be a guess: a number that is not an
//! integer of 64 bits nor a decimal of ordinary size (Python and Rust write
//! the others differently), and an object with a member name twice.
//!
//! The template shows no call id, so the model can only match results to calls
//! by their order. Ids that are not in that order are refused.
//!
//! # Out: calls read from a reply
//!
//! Only when the request offered tools and the model ended its reply itself.
//! The one form read is the one the template teaches:
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! any number of them, with nothing but white space between and after them.
//! Text before the first is the reply's `content`, and a stream sends of it
//! what is sure to be that ([`words`]). A mark that is quoted opens
//! no call ([`opens`]). A value ends at the first closing mark, and one with a
//! line that starts or ends as the lines of a call do is refused: it may be the
//! rest of the reply behind a parameter that was not closed. Behind other text
//! on its line a closing mark is let through, because XML has the same ones.
//! A reply that opens a call, with its first mark or without it, and does not
//! keep to the form has no calls: its whole text is the content,
//! `om.tool_calls.refused` says what was wrong and `at` the byte of the content
//! where the first call opens, so that a client can keep a malformed call out
//! of what it holds the model to have said. Nothing is repaired.
//!
//! A value is text. It becomes the JSON type the offered tool declares for
//! that parameter when the text spells one; otherwise it stays a string, and
//! whoever runs the tool refuses it by its type. A function or a parameter
//! that was not offered is passed on as called, for the same reason.

use om_ir::text::ToolCall;
use om_ir::OmError;
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use std::collections::HashSet;
use std::fmt;

/// A JSON value with its members in the order they were written.
/// The most members of an object looked through one by one.
const FEW_MEMBERS: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Json {
    Null,
    Bool(bool),
    Int(i128),
    /// A decimal Python and Rust write the same way.
    Decimal(f64),
    Str(String),
    List(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, b: bool) -> Result<Json, E> {
                Ok(Json::Bool(b))
            }
            fn visit_i64<E>(self, n: i64) -> Result<Json, E> {
                Ok(Json::Int(n.into()))
            }
            fn visit_u64<E>(self, n: u64) -> Result<Json, E> {
                Ok(Json::Int(n.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, x: f64) -> Result<Json, E> {
                // Python's repr turns to an exponent outside this range, and
                // "-0" is an integer there and a decimal here.
                if (1e-4..1e16).contains(&x.abs()) || (x == 0.0 && x.is_sign_positive()) {
                    Ok(Json::Decimal(x))
                } else {
                    Err(E::custom(format!(
                        "a number whose text would be a guess (value={x:e})"
                    )))
                }
            }
            fn visit_str<E>(self, s: &str) -> Result<Json, E> {
                Ok(Json::Str(s.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut out = Vec::new();
                while let Some(v) = a.next_element()? {
                    out.push(v);
                }
                Ok(Json::List(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut out: Vec<(String, Json)> = Vec::new();
                // As om-json does: the names seen are kept in a set once there
                // are too many to look through for each new one.
                let mut names = HashSet::new();
                while let Some((k, v)) = a.next_entry::<String, Json>()? {
                    let twice = if out.len() < FEW_MEMBERS {
                        out.iter().any(|(had, _)| *had == k)
                    } else {
                        if names.is_empty() {
                            names.extend(out.iter().map(|(had, _)| had.clone()));
                        }
                        !names.insert(k.clone())
                    };
                    if twice {
                        return Err(serde::de::Error::custom(format!(
                            "a member name appears twice (name={k})"
                        )));
                    }
                    out.push((k, v));
                }
                Ok(Json::Object(out))
            }
        }
        d.deserialize_any(V)
    }
}

impl Json {
    pub(crate) fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    fn write(&self, out: &mut String, comma: &str, colon: &str) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(n) => out.push_str(&n.to_string()),
            Json::Decimal(x) => out.push_str(&format!("{x:?}")),
            Json::Str(s) => out.push_str(&quoted(s)),
            Json::List(v) => {
                out.push('[');
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        out.push_str(comma);
                    }
                    x.write(out, comma, colon);
                }
                out.push(']');
            }
            Json::Object(m) => {
                out.push('{');
                for (i, (k, x)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push_str(comma);
                    }
                    out.push_str(&quoted(k));
                    out.push_str(colon);
                    x.write(out, comma, colon);
                }
                out.push('}');
            }
        }
    }

    /// The text of the template's `tojson`.
    fn tojson(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, ", ", ": ");
        out
    }

    fn compact(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, ",", ":");
        out
    }

    /// The text the template writes for an argument of this value.
    fn argument(&self) -> String {
        match self {
            Json::Str(s) => s.clone(),
            Json::Null => "None".into(),
            Json::Bool(true) => "True".into(),
            Json::Bool(false) => "False".into(),
            Json::Int(_) | Json::Decimal(_) | Json::List(_) | Json::Object(_) => self.tojson(),
        }
    }
}

/// A JSON string. `serde_json` escapes what `json.dumps(ensure_ascii=False)`
/// escapes, the same way.
fn quoted(s: &str) -> String {
    serde_json::Value::from(s).to_string()
}

/// A tool the request offered, as far as reading a call of it needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Offered {
    name: String,
    /// Parameter name and the `type` its schema states, where it is one name.
    types: Vec<(String, String)>,
}

/// The offered list: the text the template shows for each tool, and what is
/// kept to read the calls.
pub(crate) fn offered(tools: &[Json]) -> Result<(Vec<String>, Vec<Offered>), OmError> {
    let mut texts = Vec::with_capacity(tools.len());
    let mut kept: Vec<Offered> = Vec::with_capacity(tools.len());
    for (i, t) in tools.iter().enumerate() {
        let name = t
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Json::as_str)
            .filter(|n| !n.is_empty())
            .filter(|_| t.get("type").and_then(Json::as_str) == Some("function"))
            .ok_or_else(|| {
                OmError::Invalid(format!(
                    "a tool is not of type function with a function.name (tool={i})"
                ))
            })?;
        if kept.iter().any(|k| k.name == name) {
            return Err(OmError::Invalid(format!(
                "two tools have the same name (tool={i}, name={name})"
            )));
        }
        let types = match t
            .get("function")
            .and_then(|f| f.get("parameters"))
            .and_then(|p| p.get("properties"))
        {
            Some(Json::Object(m)) => m
                .iter()
                .filter_map(|(k, v)| Some((k.clone(), v.get("type")?.as_str()?.to_string())))
                .collect(),
            _ => Vec::new(),
        };
        kept.push(Offered {
            name: name.to_string(),
            types,
        });
        texts.push(t.tojson());
    }
    Ok((texts, kept))
}

/// A call of an earlier turn, with its arguments as the template writes them.
/// `arguments` is the JSON text of an object, or the object itself.
pub(crate) fn earlier_call(
    at: &str,
    name: String,
    arguments: Option<Json>,
) -> Result<ToolCall, OmError> {
    let members = match arguments {
        None => Vec::new(),
        Some(Json::Object(m)) => m,
        Some(Json::Str(text)) => match serde_json::from_str(&text) {
            Ok(Json::Object(m)) => m,
            Ok(_) => {
                return Err(OmError::Invalid(format!(
                    "a tool call's arguments are not a JSON object ({at})"
                )))
            }
            Err(e) => {
                return Err(OmError::Invalid(format!(
                    "a tool call's arguments are not valid JSON ({at}, error={e})"
                )))
            }
        },
        Some(_) => {
            return Err(OmError::Invalid(format!(
                "a tool call's arguments are neither a JSON text nor an object ({at})"
            )))
        }
    };
    Ok(ToolCall {
        name,
        arguments: members
            .into_iter()
            .map(|(k, v)| {
                let text = v.argument();
                (k, text)
            })
            .collect(),
    })
}

/// One call read from a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Called {
    pub name: String,
    /// One compact JSON object.
    pub arguments: String,
}

/// The calls of a reply and the text before them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Calls {
    pub before: String,
    pub calls: Vec<Called>,
}

const CALL_OPEN: &str = "<tool_call>";
/// The marks that nothing but a call uses, its first apart. A line of a reply
/// that starts with one is a call that lost its first mark.
const LEFT_OPEN: [&str; 3] = ["<function=", "<parameter=", "</tool_call>"];
/// The other closing marks. They are ordinary XML too, so they open nothing.
const CLOSINGS: [&str; 2] = ["</parameter>", "</function>"];
/// Longest name of a function or a parameter, in bytes; a reply with a longer
/// one has no encoding in `om-harness`.
const MAX_NAME_BYTES: usize = 256;

/// A text that opened a call and did not keep to the form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LeftForm {
    /// What was wrong, and in which call.
    pub why: String,
    /// The byte of the text where its first call opens.
    pub at: usize,
    /// The call that left the form, from 0.
    pub call: usize,
    /// Its name, when that much was read.
    pub name: Option<String>,
}

/// Where the first call of `text` opens: at its first `<tool_call>` that is
/// not quoted, or at a line that starts with another mark of a call
/// ([`LEFT_OPEN`]), whichever comes first. So an answer that names a mark
/// without quotes is refused as a call: a malformed one must not pass for
/// words. The template closes the model's thought before the reply starts, so
/// no part of a reply is a thought.
pub(crate) fn opens(text: &str) -> Option<usize> {
    let quoted = |at: usize| {
        let next = &text[at + CALL_OPEN.len()..];
        let by = |q: &char| text[..at].ends_with(*q) && next.starts_with(*q);
        ['`', '"', '\''].iter().any(by)
    };
    let mut calls = text.match_indices(CALL_OPEN).map(|(at, _)| at);
    let mut start = 0;
    let line = text.split_inclusive('\n').find_map(|line| {
        let at = start + line.len() - line.trim_start().len();
        start += line.len();
        let left = LEFT_OPEN.iter().any(|m| text[at..].starts_with(m));
        left.then_some(at)
    });
    calls.find(|at| !quoted(*at)).into_iter().chain(line).min()
}

/// How much of a reply that is still being written is words whatever comes
/// next: up to where a call opens, or up to a last `<` that may yet grow into
/// a mark. The second value says that a call has opened and no later text
/// undoes it; the mark at the very end may still turn out to be quoted.
/// Asked of the text from the start of any line, it answers for that part.
pub(crate) fn words(text: &str) -> (usize, bool) {
    if let Some(at) = opens(text) {
        return (at, text[at..] != *CALL_OPEN);
    }
    let Some(at) = text.rfind('<') else {
        return (text.len(), false);
    };
    // From the line's break on: the trim below takes it.
    let line = text[..at].rfind('\n').unwrap_or(0);
    let starts_line = text[line..at].trim_start().is_empty();
    let may = |mark: &str| mark.starts_with(&text[at..]);
    let held = may(CALL_OPEN) || (starts_line && LEFT_OPEN.iter().any(|m| may(m)));
    (if held { at } else { text.len() }, false)
}

/// Reads the calls of `text` (see the module docs). `Ok(None)` when it opens
/// none; `Err` says where it left the form.
pub(crate) fn read_calls(text: &str, offered: &[Offered]) -> Result<Option<Calls>, LeftForm> {
    let Some(at) = opens(text) else {
        return Ok(None);
    };
    let mut rest = &text[at..];
    let mut calls = Vec::new();
    loop {
        let (call, mut name) = (calls.len(), None);
        calls.push(
            read_call(&mut rest, offered, call, &mut name).map_err(|why| LeftForm {
                why,
                at,
                call,
                name: name.map(str::to_string),
            })?,
        );
        if rest.is_empty() {
            return Ok(Some(Calls {
                before: text[..at].to_string(),
                calls,
            }));
        }
    }
}

/// Reads call `k` off the front of `rest`, and the white space after it.
fn read_call<'a>(
    rest: &mut &'a str,
    offered: &[Offered],
    k: usize,
    named: &mut Option<&'a str>,
) -> Result<Called, String> {
    *rest = after(rest, "<tool_call>\n<function=", k)?;
    let name = until(rest, ">\n", k)?;
    can_be_name("the function's", name, k)?;
    *named = Some(name);
    let types = offered
        .iter()
        .find(|o| o.name == name)
        .map_or(&[][..], |o| &o.types);
    let mut members: Vec<(String, Json)> = Vec::new();
    while rest.starts_with("<parameter=") {
        *rest = after(rest, "<parameter=", k)?;
        let key = until(rest, ">\n", k)?;
        can_be_name("a parameter's", key, k)?;
        if members.iter().any(|(had, _)| had == key) {
            return Err(format!("a parameter is given twice (call={k}, name={key})"));
        }
        let value = until(rest, "\n</parameter>\n", k)?;
        if let Some(line) = value.split('\n').find(|line| runs_on(line)) {
            let line: String = line.chars().take(80).collect();
            return Err(format!(
                "a value holds a mark of the form at the start or the end of a line, so where it \
                 ends would be a guess (call={k}, name={key}, line={line:?})"
            ));
        }
        let ty = types.iter().find(|(n, _)| n == key).map(|(_, t)| &**t);
        members.push((key.to_string(), typed(value, ty)));
    }
    *rest = after(rest, "</function>\n</tool_call>", k)?.trim_start();
    if !rest.is_empty() && !rest.starts_with(CALL_OPEN) {
        return Err(format!("text follows a call (call={k})"));
    }
    Ok(Called {
        name: name.to_string(),
        arguments: Json::Object(members).compact(),
    })
}

/// Whether this line of a value may be the rest of the reply behind a
/// parameter that was not closed: it starts with a mark of the form, or ends
/// with one that only a call uses, as the lines of a call do.
fn runs_on(line: &str) -> bool {
    let own = |s: &str| s.starts_with(CALL_OPEN) || LEFT_OPEN.iter().any(|m| s.starts_with(m));
    let last = line
        .trim_end()
        .rfind('<')
        .map_or("", |at| line[at..].trim_end());
    own(line) || CLOSINGS.iter().any(|m| line.starts_with(m)) || (own(last) && last.ends_with('>'))
}

fn can_be_name(whose: &str, name: &str, call: usize) -> Result<(), String> {
    if name.is_empty() || name.contains('\n') {
        return Err(format!("{whose} name is not one line (call={call})"));
    }
    if name.contains(['<', '>']) || name.len() > MAX_NAME_BYTES {
        let len = name.len();
        return Err(format!(
            "what stands for {whose} name cannot be a name (call={call}, bytes={len})"
        ));
    }
    Ok(())
}

fn after<'a>(rest: &'a str, want: &str, call: usize) -> Result<&'a str, String> {
    rest.strip_prefix(want)
        .ok_or_else(|| format!("{want:?} is missing (call={call})"))
}

fn until<'a>(rest: &mut &'a str, mark: &str, call: usize) -> Result<&'a str, String> {
    let at = rest
        .find(mark)
        .ok_or_else(|| format!("{mark:?} is missing (call={call})"))?;
    let (got, left) = (&rest[..at], &rest[at + mark.len()..]);
    *rest = left;
    Ok(got)
}

/// `value` as the type the tool declares, when it spells one.
fn typed(value: &str, ty: Option<&str>) -> Json {
    let json = || serde_json::from_str::<Json>(value).ok();
    let read = match ty {
        Some("boolean") => match value {
            "true" | "True" => Some(Json::Bool(true)),
            "false" | "False" => Some(Json::Bool(false)),
            _ => None,
        },
        Some("integer") => json().filter(|j| matches!(j, Json::Int(_))),
        Some("number") => json().filter(|j| matches!(j, Json::Int(_) | Json::Decimal(_))),
        Some("array") => json().filter(|j| matches!(j, Json::List(_))),
        Some("object") => json().filter(|j| matches!(j, Json::Object(_))),
        _ => None,
    };
    read.unwrap_or_else(|| Json::Str(value.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(s: &str) -> Json {
        serde_json::from_str(s).unwrap()
    }

    fn shell() -> Vec<Offered> {
        offered(&[json(
            r#"{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"script":{"type":"string"},"n":{"type":"integer"},"deep":{"type":"boolean"},"list":{"type":"array"},"obj":{"type":"object"}}}}}"#,
        )])
        .unwrap()
        .1
    }

    fn one(text: &str) -> String {
        let c = read_calls(text, &shell()).unwrap().unwrap();
        assert_eq!((c.calls.len(), &*c.calls[0].name), (1, "shell"));
        c.calls[0].arguments.clone()
    }

    #[test]
    fn a_value_is_the_declared_type_when_it_spells_one() {
        for (value, ty, read) in [
            ("False", "boolean", "false"),
            ("2.5", "number", "2.5"),
            (r#"{"a":1}"#, "object", r#"{"a":1}"#),
            ("x", "object", r#""x""#),
        ] {
            assert_eq!(typed(value, Some(ty)), json(read), "{value} {ty}");
        }
        assert!(can_be_name("its", &"a".repeat(MAX_NAME_BYTES), 0).is_ok());
        assert!(can_be_name("its", &"a".repeat(MAX_NAME_BYTES + 1), 0).is_err());
    }

    #[test]
    fn json_is_written_as_python_writes_it_in_the_order_given() {
        let j = json("{\"b\":1,\"a\":[true,null,-2.50,\"é\\u0001\\\"/\"],\"c\":{}}");
        assert_eq!(
            j.tojson(),
            "{\"b\": 1, \"a\": [true, null, -2.5, \"é\\u0001\\\"/\"], \"c\": {}}"
        );
        assert_eq!(json("100000.0").tojson(), "100000.0");
        assert_eq!(json("0.0001").tojson(), "0.0001");
    }

    #[test]
    fn a_number_or_an_object_whose_text_would_be_a_guess_is_refused() {
        for bad in ["1e16", "0.00001", "-0", "99999999999999999999", "[1e300]"] {
            let e = serde_json::from_str::<Json>(bad).unwrap_err().to_string();
            assert!(e.contains("would be a guess"), "{bad}: {e}");
        }
        let e = serde_json::from_str::<Json>(r#"{"a":1,"a":2}"#).unwrap_err();
        assert!(e.to_string().contains("appears twice (name=a)"), "{e}");
    }

    #[test]
    fn an_argument_is_written_as_the_template_writes_it() {
        let call = earlier_call(
            "x",
            "f".into(),
            Some(Json::Str(
                r#"{"s":"a b","t":true,"n":null,"i":-3,"l":[1,"x"]}"#.into(),
            )),
        )
        .unwrap();
        let texts: Vec<&str> = call.arguments.iter().map(|(_, v)| &**v).collect();
        assert_eq!(texts, ["a b", "True", "None", "-3", "[1, \"x\"]"]);
    }

    #[test]
    fn a_call_is_read_with_the_types_its_tool_declares() {
        assert_eq!(
            one("<tool_call>\n<function=shell>\n<parameter=script>\necho 1\n\necho 2\n</parameter>\n<parameter=n>\n12\n</parameter>\n<parameter=deep>\nTrue\n</parameter>\n<parameter=list>\n[1, {\"b\": 2, \"a\": 1}]\n</parameter>\n</function>\n</tool_call>"),
            r#"{"script":"echo 1\n\necho 2","n":12,"deep":true,"list":[1,{"b":2,"a":1}]}"#
        );
        // A string that looks like a number stays a string, and text that does
        // not spell the declared type is passed on as text.
        assert_eq!(
            one("<tool_call>\n<function=shell>\n<parameter=script>\n5\n</parameter>\n<parameter=n>\nmany\n</parameter>\n<parameter=other>\n7\n</parameter>\n</function>\n</tool_call>\n"),
            r#"{"script":"5","n":"many","other":"7"}"#
        );
        assert_eq!(
            one("<tool_call>\n<function=shell>\n</function>\n</tool_call>"),
            "{}"
        );
        // A decimal is not an integer, and a list is not an object: each stays
        // text (certifier, 2026-12-17).
        assert_eq!(
            one("<tool_call>\n<function=shell>\n<parameter=n>\n2.5\n</parameter>\n<parameter=deep>\n1\n</parameter>\n<parameter=list>\n{}\n</parameter>\n<parameter=obj>\n[1]\n</parameter>\n</function>\n</tool_call>"),
            r#"{"n":"2.5","deep":"1","list":"{}","obj":"[1]"}"#
        );
    }

    #[test]
    fn several_calls_and_the_text_before_them_are_kept_apart() {
        let c = read_calls(
            "I will look.\n\n<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n</function>\n</tool_call>",
            &[],
        )
        .unwrap()
        .unwrap();
        assert_eq!(c.before, "I will look.\n\n");
        let names: Vec<&str> = c.calls.iter().map(|c| &*c.name).collect();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(read_calls("no call <function=a>", &[]), Ok(None));
    }

    /// A mark that is quoted is a word, and does not hide the call after it.
    #[test]
    fn a_mark_that_opens_no_call_is_text() {
        const CALL: &str = "<tool_call>\n<function=shell>\n</function>\n</tool_call>";
        for text in [
            "A call opens with `<tool_call>` and closes with `</tool_call>`.",
            "The marks are \"<tool_call>\" and '<tool_call>'",
            "The line `<function=NAME>` names the tool, </parameter> ends a value.",
            "In XML:\n<parameter name=\"n\">\n5\n</parameter>\n</function>",
        ] {
            assert_eq!(read_calls(text, &shell()), Ok(None), "{text}");
            let before = format!("{text}\n");
            let c = read_calls(&format!("{before}{CALL}"), &shell())
                .unwrap()
                .unwrap();
            assert_eq!((c.before, c.calls.len()), (before, 1));
        }
        let c = read_calls(&format!("Now: {CALL}"), &shell())
            .unwrap()
            .unwrap();
        assert_eq!((&*c.before, c.calls.len()), ("Now: ", 1));
    }

    /// Every other mark opens a call, wherever it stands, and a good call
    /// after it does not make it one.
    #[test]
    fn a_mark_opens_a_call_wherever_it_stands() {
        for open in [
            "<tool_call>",
            "<tool_call>shell(ls)</tool_call>",
            "<tool_call> {\"name\": \"shell\"}</tool_call>",
            "<tool_call>\n<parameter=script>\nls\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<func",
            "<tool_call>\n{\"script\": \"grep '</think>' log\"}\n</tool_call>",
        ] {
            for before in [
                "",
                "Now: ",
                "So `<tool_call>` it is.\n",
                "Hm.\n</think>\n\nNow: ",
            ] {
                for after in [
                    "",
                    "\n<tool_call>\n<function=shell>\n</function>\n</tool_call>",
                ] {
                    let text = format!("{before}{open}{after}");
                    let e = read_calls(&text, &shell()).unwrap_err();
                    assert_eq!((e.at, e.call), (before.len(), 0), "{text:?}");
                }
            }
        }
    }

    /// Two calls with one or two of their marks or line breaks left out, given
    /// twice, or moved: what is read is what was meant, or nothing is, and no
    /// text that holds a mark is taken for words.
    #[test]
    fn what_is_said_to_be_words_stays_so_whatever_comes_next() {
        let call = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
        let texts = [
            "",
            "plain words, a < b, and é",
            "a <tool",
            "a <tool_calls> of another kind <",
            "it writes `<tool_call>` to call, \"<tool_call>\" too",
            "`<tool_call>` and\n<tool_call>\n<function=f>\n</function>\n</tool_call>",
            "`<tool_call>\n",
            "one\n  <function=f>\n</function>",
            "one <function=f> two\n<functional",
            "x\n</tool_call> y",
            "x </tool_call> y\n</tool_cal",
            "\n\n<parameter=k>",
            &format!("words before {call}"),
            &format!("{call}\n{call}"),
        ];
        for text in texts {
            let end = opens(text).unwrap_or(text.len());
            let (mut said, mut had_opened) = (0, false);
            for to in (0..=text.len()).filter(|&to| text.is_char_boundary(to)) {
                let (n, opened) = words(&text[..to]);
                assert!(n <= end, "{text:?} to {to}: {n} is past {end}");
                assert!(n >= said, "{text:?} to {to}: {n} takes back {said}");
                assert!(opened >= had_opened, "{text:?} to {to}");
                if opened {
                    assert_eq!((n, opens(text)), (end, Some(end)), "{text:?} to {to}");
                }
                // Read from the start of the line the last word is on, as a
                // stream reads it, the answer is the same.
                let line = text[..said].rfind('\n').map_or(0, |i| i + 1);
                let (m, o) = words(&text[line..to]);
                assert_eq!((line + m, o), (n, opened), "{text:?} to {to} from {line}");
                (said, had_opened) = (n, opened);
            }
            // Nothing is held that could not become a mark.
            assert!(
                end - said < CALL_OPEN.len().max("<parameter=".len()),
                "{text:?}"
            );
        }
        assert_eq!(words("a < b"), (5, false));
        assert_eq!(words("a <"), (2, false));
        assert_eq!(words("a <func"), (7, false));
        assert_eq!(words("a\n <func"), (3, false));
        assert_eq!(words("a <tool_call>"), (2, false));
        assert_eq!(words("a <tool_call>\n"), (2, true));
    }

    #[test]
    fn a_damaged_reply_is_refused_or_read_as_it_was_meant() {
        let marks = |of: &str| -> Vec<String> {
            of.split_inclusive(['\n', '>'])
                .flat_map(|p| match p.strip_suffix('\n') {
                    Some(text) if !text.is_empty() => vec![text.to_string(), "\n".to_string()],
                    _ => vec![p.to_string()],
                })
                .collect()
        };
        let whole = marks(
            "<tool_call>\n<function=shell>\n<parameter=script>\nrm a\n</parameter>\n\
             <parameter=n>\n5\n</parameter>\n</function>\n</tool_call>\n\
             <tool_call>\n<function=shell>\n<parameter=script>\nrm b\n</parameter>\n\
             </function>\n</tool_call>",
        );
        let damaged = |of: &[String]| -> Vec<Vec<String>> {
            let mut out = Vec::new();
            for at in 0..of.len() {
                let mut less = of.to_vec();
                let part = less.remove(at);
                let (mut more, mut moved) = (of.to_vec(), less.clone());
                more.insert(at, part.clone());
                moved.insert((at + 1).min(less.len()), part);
                out.extend([less, more, moved]);
            }
            out
        };
        // With one fault a value holds nothing of the form. With two it may
        // hold a closing mark that is ordinary XML where it stands: behind
        // other text on its line.
        let meant = |value: &str, faults: usize| {
            let own = [CALL_OPEN].into_iter().chain(LEFT_OPEN);
            let closes = |l: &str| CLOSINGS.iter().any(|m| l.starts_with(m));
            match faults {
                1 => !value.contains(['<', '>']),
                _ => !own.into_iter().any(|m| value.contains(m)) && !value.lines().any(closes),
            }
        };
        let (mut read, mut refused) = (0, 0);
        let mut look = |text: String, faults: usize| match read_calls(&text, &shell()) {
            Err(_) => refused += 1,
            Ok(Some(c)) => {
                assert!(!c.before.contains(['<', '>']), "{text}\n{c:?}");
                for call in &c.calls {
                    let arguments: Json = serde_json::from_str(&call.arguments).unwrap();
                    let Json::Object(members) = arguments else {
                        panic!("{text}\n{c:?}");
                    };
                    for (key, value) in members {
                        let value = value.as_str().map_or(value.compact(), String::from);
                        let known = ["script", "n"].contains(&&*key);
                        assert!(known && meant(&value, faults), "{text}\n{c:?}");
                    }
                }
                read += 1;
            }
            Ok(None) => panic!("taken for words: {text}"),
        };
        for once in damaged(&whole) {
            for twice in damaged(&once) {
                look(twice.concat(), 2);
            }
            look(once.concat(), 1);
        }
        assert!(read > 0 && refused > read, "read={read}, refused={refused}");
    }

    /// A call whose first mark the model left out did not keep to the form
    /// either.
    #[test]
    fn a_call_without_its_first_mark_is_refused() {
        const REST: &str = "\n<parameter=script>\nls\n</parameter>\n</function>\n</tool_call>";
        for function in [
            "<function=shell>",
            "  <function=shell>",
            "<function=shell><x>",
            "<function=shell> <parameter=n>\n5\n</parameter>",
            "<function=shell>{\"script\": \"ls\"}</function>",
            "<function=shell>ls</function>",
            "<function=shell\n<parameter=n>\n5\n</parameter>",
            "<function=shell>\ngrep '</think>' log",
            "<function=NAME> names the tool.",
            "<parameter=script>",
            "</tool_call>",
        ] {
            let at = 4 + function.find('<').unwrap();
            for rest in [REST, ""] {
                let e = read_calls(&format!("So.\n{function}{rest}"), &shell()).unwrap_err();
                assert_eq!((e.at, e.call, e.name.as_deref()), (at, 0, None), "{e:?}");
                assert!(e.why.contains("<tool_call>"), "{e:?}");
            }
        }
        assert_eq!(
            read_calls("So.\n<function=she", &shell()).unwrap_err().at,
            4
        );
    }

    /// What stands where a name goes and cannot be one is not given as one.
    #[test]
    fn a_name_that_cannot_be_one_is_refused() {
        let line = "<tool_call>\n<function=shell><parameter=script>ls</parameter></function></tool_call>\n";
        let long = |of: &str| of.replace('*', &"a".repeat(257));
        for text in [
            line.to_string(),
            long("<tool_call>\n<function=*>\n</function>\n</tool_call>"),
        ] {
            let e = read_calls(&text, &shell()).unwrap_err();
            assert_eq!((e.at, e.name.as_deref()), (0, None), "{e:?}");
            assert!(e.why.contains("cannot be a name"), "{e:?}");
        }
        for text in [
            "<tool_call>\n<function=shell>\n<parameter=script>ls</parameter>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>".to_string(),
            long("<tool_call>\n<function=shell>\n<parameter=*>\n5\n</parameter>\n</function>\n</tool_call>"),
        ] {
            let e = read_calls(&text, &shell()).unwrap_err();
            assert_eq!(e.name.as_deref(), Some("shell"), "{e:?}");
            assert!(e.why.contains("cannot be a name"), "{e:?}");
        }
    }

    /// A parameter that is not closed does not take what follows it into its
    /// value, be it the next parameter or the next call.
    #[test]
    fn a_value_that_holds_a_mark_is_refused() {
        const NEXT: &str = "<tool_call>\n<function=shell>\n<parameter=script>\nls\n</parameter>\n</function>\n</tool_call>";
        for left in [
            format!("rm -r build\n</function>\n</tool_call>\n{NEXT}"),
            format!("rm -r build</parameter>\n</function></tool_call>\n{NEXT}"),
            format!("rm -r build\n{NEXT}"),
            "ls\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>".to_string(),
            "<function=shell>\n</parameter>\n</function>\n</tool_call>".to_string(),
            "ls\n</parameter><parameter=n>\n5\n</parameter>\n</function>\n</tool_call>".to_string(),
            "ls\n</function>\n</parameter>\n</function>\n</tool_call>".to_string(),
            "ls</parameter><parameter=n>\n5\n</parameter>\n</function>\n</tool_call>".to_string(),
            "ls\n</function></tool_call><tool_call><function=shell><parameter=script>\nls\n</parameter>\n</function>\n</tool_call>".to_string(),
        ] {
            let text = format!("<tool_call>\n<function=shell>\n<parameter=script>\n{left}");
            let e = read_calls(&text, &shell()).unwrap_err();
            assert!(
                e.why.contains("holds a mark of the form"),
                "{left:?}: {e:?}"
            );
            assert_eq!((e.at, e.call), (0, 0));
        }
        // Inside a line it is text of the value.
        let said = "echo '<tool_call>' \"</tool_call>\" '<p>5</parameter>' | grep '<parameter=n>'";
        let text = format!("<tool_call>\n<function=shell>\n<parameter=script>\n{said}\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(
            json(&one(&text)),
            json(&format!("{{\"script\":{:?}}}", said))
        );
    }

    #[test]
    fn a_call_that_leaves_the_form_is_refused_with_the_place() {
        let bad = |text: &str, why: &str| {
            let e = read_calls(text, &shell()).unwrap_err();
            assert!(e.why.contains(why), "{text:?}: {e:?}");
            assert_eq!(e.at, 0, "{text:?}: {e:?}");
        };
        bad("<tool_call>", "<function=");
        bad(
            "<tool_call>\n{\"name\": \"shell\"}\n</tool_call>",
            "<function=",
        );
        bad("<tool_call>\n<function=shell>\n", "</function>");
        bad(
            "<tool_call>\n<function=shell>\n<parameter=script>\nls\n</function>\n</tool_call>",
            "</parameter>",
        );
        bad(
            "<tool_call>\n<function=shell>\n<parameter=n>\n1\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>",
            "given twice (call=0, name=n)",
        );
        bad(
            "<tool_call>\n<function=shell>\n</function>\n</tool_call> done",
            "text follows a call (call=0)",
        );
        bad(
            "<tool_call>\n<function=shell>\n</function>\n</tool_call>\n<tool_call>\n",
            "(call=1)",
        );
        bad(
            "<tool_call>\n<function=>\n</function>\n</tool_call>",
            "name",
        );
        bad(
            "<tool_call>\n<function=a\nb>\n</function>\n</tool_call>",
            "not one line (call=0)",
        );
        bad(
            "<tool_call>\n<function=shell>\n<parameter=a\nb>\nx\n</parameter>\n</function>\n</tool_call>",
            "a parameter's name is not one line (call=0)",
        );
        // Where the first call opens, and which one left the form, by its
        // name when that much was read.
        let first = "<tool_call>\n<function=shell>\n</function>\n</tool_call>\n";
        for (rest, name) in [
            ("<tool_call>\n<function=b>\n<", Some("b")),
            ("<tool_call>\n<function=b", None),
        ] {
            let e = read_calls(&format!("So.\n{first}{rest}"), &shell()).unwrap_err();
            assert_eq!((e.at, e.call, e.name.as_deref()), (4, 1, name), "{e:?}");
        }
    }

    #[test]
    fn a_tool_without_a_name_or_with_anothers_name_is_refused() {
        let e = offered(&[json(r#"{"type":"function"}"#)]).unwrap_err();
        assert!(e.to_string().contains("(tool=0)"), "{e}");
        let t = json(r#"{"type":"function","function":{"name":"a"}}"#);
        let e = offered(&[t.clone(), t]).unwrap_err();
        assert!(e.to_string().contains("(tool=1, name=a)"), "{e}");
    }

    /// A schema may name many members: finding one given twice must not look
    /// through all before it, on a thread that serves others.
    #[test]
    fn many_members_are_read_at_once_and_one_given_twice_is_still_refused() {
        let members: String = (0..200_000).map(|k| format!("\"m{k:07}\":0,")).collect();
        let started = std::time::Instant::now();
        let read: Json = serde_json::from_str(&format!("{{{members}\"z\":0}}")).unwrap();
        assert!(matches!(read, Json::Object(m) if m.len() == 200_001));
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
        // The first, the one the set is begun after, and one far in.
        for twice in ["m0000007", "m0000032", "m0100000"] {
            let text = format!("{{{members}\"{twice}\":0}}");
            let said = serde_json::from_str::<Json>(&text).unwrap_err();
            assert!(said.to_string().contains("appears twice"), "{said}");
        }
    }
}
