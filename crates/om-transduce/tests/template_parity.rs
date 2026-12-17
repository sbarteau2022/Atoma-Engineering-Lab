//! The typed chat template against the reference's `apply_chat_template`
//! (ONE_MIND.md section 3.4.6 items 3 and 5; packet P2-31).
//!
//! The criterion is `evidence/intake/tokenizer/template-parity/CRITERION.txt`;
//! the fixed conversation set is `conversations.txt` beside it and the
//! reference's text and ids are `darwin-arm64/reference.txt`, written by
//! `sandbox/tokenizer/template-parity/reference.py` and by nothing here.
//!
//! The tests that compare ids need the tokenizer files of Qwen3.5-0.8B, which
//! are not on the main branch. Set `OM_TOKENIZER_DIR` to a folder holding
//! `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` (branch
//! `fixtures/qwen35-tokenizer`, folder `tokenizer/qwen3.5-0.8b`) and run
//! `cargo test -p om-transduce --test template_parity -- --include-ignored`.
//! They are marked ignored so that a plain `cargo test` reports them as not
//! run; run with the variable unset, they fail with that instruction. The
//! tests that compare the rendered text, the refusals, the white-space rule
//! and the span identities need no fixture and always run.
//!
//! Provenance: written in this repository (first added in commit f6e0691,
//! 2026-12-13, "P2-31: typed spans, typed chat template, chat rendering, and
//! the text routes up to the engine hole").

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use om_ir::text::{
    ChatMessage, ChatRequest, Content, ContentPart, Role, Span, SpanId, SpanKind, Template,
    ToolCall,
};
use om_ir::OmError;
use om_transduce::{
    compile, jinja_trim, render_text, span_identities, span_identity, TransducerProgram,
};

// ---- the shared files -----------------------------------------------------------------------

fn evidence() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/intake/tokenizer/template-parity")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

#[derive(Debug)]
enum Expect {
    Render,
    Refuse(String),
    Error,
}

struct Case {
    name: String,
    expect: Expect,
    /// The request, or the refusal the edge gives while building it (an unknown role).
    request: Result<ChatRequest, OmError>,
}

#[derive(Debug, PartialEq)]
enum Reference {
    Ok { text: String, ids: Vec<u32> },
    Error { error_type: String, message: String },
}

/// The items of one line: quoted strings (unescaped) and bare words.
#[derive(Debug, PartialEq, Clone)]
enum Item {
    Str(String),
    Word(String),
}

fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next().expect("a backslash ends the string") {
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            '\\' => out.push('\\'),
            '"' => out.push('"'),
            'u' => {
                assert_eq!(it.next(), Some('{'));
                let mut hex = String::new();
                for h in it.by_ref() {
                    if h == '}' {
                        break;
                    }
                    hex.push(h);
                }
                out.push(char::from_u32(u32::from_str_radix(&hex, 16).unwrap()).unwrap());
            }
            other => panic!("unknown escape \\{other}"),
        }
    }
    out
}

fn items(line: &str) -> Vec<Item> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b' ' => i += 1,
            b'"' => {
                let start = i + 1;
                i = start;
                while b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                out.push(Item::Str(unescape(&line[start..i])));
                i += 1;
            }
            _ => {
                let start = i;
                while i < b.len() && b[i] != b' ' {
                    i += 1;
                }
                out.push(Item::Word(line[start..i].to_string()));
            }
        }
    }
    out
}

fn word(i: &Item) -> &str {
    match i {
        Item::Word(w) => w,
        Item::Str(s) => panic!("expected a word, got the string {s:?}"),
    }
}

/// The text of `reference.py`'s `TOOL`, as the template shows it. Its
/// `TOOL_CALL` is built in `cases`.
const TOOL: &str = r#"{"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#;

fn cases() -> Vec<Case> {
    struct Open {
        name: String,
        expect: Expect,
        gen: bool,
        tools: u32,
        thinking: Option<bool>,
        messages: Vec<ChatMessage>,
        role_error: Option<OmError>,
    }
    let mut out = Vec::new();
    let mut cur: Option<Open> = None;
    for raw in read(&evidence().join("conversations.txt")).lines() {
        if raw.trim().is_empty() || raw.trim_start().starts_with('#') {
            continue;
        }
        let t = items(raw);
        match word(&t[0]) {
            "case" => {
                cur = Some(Open {
                    name: word(&t[1]).to_string(),
                    expect: Expect::Error,
                    gen: false,
                    tools: 0,
                    thinking: None,
                    messages: Vec::new(),
                    role_error: None,
                })
            }
            "expect" => {
                let c = cur.as_mut().unwrap();
                let w = word(&t[1]);
                c.expect = match w {
                    "render" => Expect::Render,
                    "error" => Expect::Error,
                    other => Expect::Refuse(other.strip_prefix("refuse:").unwrap().to_string()),
                };
            }
            "gen" => cur.as_mut().unwrap().gen = word(&t[1]) == "1",
            "tools" => cur.as_mut().unwrap().tools = word(&t[1]).parse().unwrap(),
            "thinking" => cur.as_mut().unwrap().thinking = Some(word(&t[1]) == "true"),
            "end" => {
                let c = cur.take().unwrap();
                let request = match c.role_error {
                    Some(e) => Err(e),
                    None => Ok(ChatRequest {
                        messages: c.messages,
                        add_generation_prompt: c.gen,
                        tools: vec![TOOL.to_string(); c.tools as usize],
                        enable_thinking: c.thinking,
                    }),
                };
                out.push(Case {
                    name: c.name,
                    expect: c.expect,
                    request,
                });
            }
            role => {
                let c = cur.as_mut().unwrap();
                let mut rest = &t[1..];
                let content = match &rest[0] {
                    Item::Word(w) if w == "none" => {
                        rest = &rest[1..];
                        Content::Absent
                    }
                    Item::Str(s) => {
                        rest = &rest[1..];
                        Content::Text(s.clone())
                    }
                    Item::Word(w) if w == "parts" => {
                        rest = &rest[1..];
                        let mut parts = Vec::new();
                        while let Some(item) = rest.first() {
                            match item {
                                Item::Str(s) => parts.push(ContentPart::Text(s.clone())),
                                Item::Word(w) if w == "@image" => parts.push(ContentPart::Image),
                                Item::Word(w) if w == "@video" => parts.push(ContentPart::Video),
                                Item::Word(_) => break,
                            }
                            rest = &rest[1..];
                        }
                        Content::Parts(parts)
                    }
                    other => panic!("bad content {other:?}"),
                };
                let mut reasoning_content = None;
                let mut tool_calls = 0;
                while !rest.is_empty() {
                    match (word(&rest[0]), &rest[1]) {
                        ("reasoning", Item::Str(s)) => reasoning_content = Some(s.clone()),
                        ("tool_calls", Item::Word(n)) => tool_calls = n.parse().unwrap(),
                        other => panic!("bad field {other:?}"),
                    }
                    rest = &rest[2..];
                }
                match Role::from_name(role) {
                    Ok(role) => c.messages.push(ChatMessage {
                        role,
                        content,
                        reasoning_content,
                        tool_calls: vec![
                            ToolCall {
                                name: "get_weather".into(),
                                arguments: vec![("city".into(), "Paris".into())],
                            };
                            tool_calls
                        ],
                    }),
                    Err(e) => c.role_error = Some(e),
                }
            }
        }
    }
    assert!(cur.is_none(), "a case has no end");
    out
}

fn reference() -> BTreeMap<String, Reference> {
    let mut out = BTreeMap::new();
    let mut name = String::new();
    let (mut ok, mut text, mut ids) = (false, String::new(), Vec::new());
    let (mut error_type, mut message) = (String::new(), String::new());
    for line in read(&evidence().join("darwin-arm64/reference.txt")).lines() {
        let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
        match head {
            "case" => name = rest.to_string(),
            "status" => ok = rest == "ok",
            "text" => text = unescape(&rest[1..rest.len() - 1]),
            "ids" => {
                let mut it = rest.split(' ');
                let n: usize = it.next().unwrap().parse().unwrap();
                ids = it.map(|x| x.parse().unwrap()).collect();
                assert_eq!(ids.len(), n, "{name}");
            }
            "error_type" => error_type = rest.to_string(),
            "message" => message = unescape(&rest[1..rest.len() - 1]),
            "end" => {
                let r = if ok {
                    Reference::Ok {
                        text: std::mem::take(&mut text),
                        ids: std::mem::take(&mut ids),
                    }
                } else {
                    Reference::Error {
                        error_type: std::mem::take(&mut error_type),
                        message: std::mem::take(&mut message),
                    }
                };
                assert!(out.insert(name.clone(), r).is_none(), "{name} twice");
            }
            other => panic!("unknown line {other}"),
        }
    }
    out
}

fn template() -> Template {
    om_discover::template_for_digest(&om_discover::QWEN35_CHAT_TEMPLATE_SHA256).unwrap()
}

fn request_of(c: &Case) -> &ChatRequest {
    c.request
        .as_ref()
        .unwrap_or_else(|e| panic!("{}: the request could not be built: {e}", c.name))
}

// ---- tests that need no fixture ---------------------------------------------------------------

#[test]
fn the_set_has_the_counts_the_criterion_states_and_the_reference_answers_each_case_as_expected() {
    let cases = cases();
    let reference = reference();
    assert_eq!(cases.len(), 142);
    assert_eq!(reference.len(), 142);
    let count = |f: fn(&Expect) -> bool| cases.iter().filter(|c| f(&c.expect)).count();
    assert_eq!(count(|e| matches!(e, Expect::Render)), 121);
    assert_eq!(count(|e| matches!(e, Expect::Refuse(_))), 11);
    assert_eq!(count(|e| matches!(e, Expect::Error)), 10);
    for c in &cases {
        let r = &reference[&c.name];
        match (&c.expect, r) {
            (Expect::Render | Expect::Refuse(_), Reference::Ok { .. }) => {}
            (Expect::Error, Reference::Error { .. }) => {}
            (e, r) => panic!("{}: expect {e:?} but the reference gave {r:?}", c.name),
        }
    }
}

#[test]
fn the_rendered_text_of_every_expect_render_case_equals_the_references_text_byte_for_byte() {
    let template = template();
    let reference = reference();
    let mut checked = 0;
    for c in cases() {
        if !matches!(c.expect, Expect::Render) {
            continue;
        }
        let want = match &reference[&c.name] {
            Reference::Ok { text, .. } => text,
            other => panic!("{}: {other:?}", c.name),
        };
        let got =
            render_text(&template, request_of(&c)).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        assert_eq!(&got.text, want, "text of {}", c.name);
        checked += 1;
    }
    assert_eq!(checked, 121);
}

#[test]
fn each_turn_of_a_rendering_starts_at_an_im_start_in_the_text() {
    let template = template();
    let reference = reference();
    for c in cases() {
        let Expect::Render = c.expect else { continue };
        let got = render_text(&template, request_of(&c)).unwrap();
        let Reference::Ok { text, .. } = &reference[&c.name] else {
            unreachable!()
        };
        assert!(!got.cuts.is_empty(), "{}", c.name);
        assert_eq!(got.cuts[0].byte_offset, 0, "{}", c.name);
        for cut in &got.cuts {
            let opens = match cut.kind {
                SpanKind::ToolCall => "<tool_call>",
                _ => "<|im_start|>",
            };
            assert!(
                text[cut.byte_offset..].starts_with(opens),
                "{}: cut at {}",
                c.name,
                cut.byte_offset
            );
        }
        let request = request_of(&c);
        let calls: usize = request.messages.iter().map(|m| m.tool_calls.len()).sum();
        let list = !request.tools.is_empty() && request.messages[0].role != Role::System;
        let turns = request.messages.len()
            + usize::from(request.add_generation_prompt)
            + calls
            + usize::from(list);
        assert_eq!(
            got.cuts.len(),
            turns,
            "{}: one cut per message, call and prompt, and one for a tool list of its own",
            c.name
        );
    }
}

#[test]
fn calls_and_results_are_spans_of_their_own_kind() {
    let call = ToolCall {
        name: "f".into(),
        arguments: vec![],
    };
    let mut asks = ChatMessage::text(Role::Assistant, "two");
    asks.tool_calls = vec![call.clone(), call];
    let mut request = ChatRequest::new(
        vec![
            ChatMessage::text(Role::System, "s"),
            ChatMessage::text(Role::User, "q"),
            asks,
            ChatMessage::text(Role::Tool, "a"),
            ChatMessage::text(Role::Tool, "b"),
        ],
        true,
    );
    request.tools = vec!["{}".into()];
    let got = render_text(&template(), &request).unwrap();
    use SpanKind::{AssistantTurn, ToolCall as Call, ToolResult, ToolSchema, UserTurn};
    let want = [
        (ToolSchema, "<|im_start|>system\n# Tools"),
        (UserTurn, "<|im_start|>user\nq"),
        (
            AssistantTurn,
            "<|im_start|>assistant\n<think>\n\n</think>\n\ntwo\n\n",
        ),
        (
            Call,
            "<tool_call>\n<function=f>\n</function>\n</tool_call>\n",
        ),
        (
            Call,
            "<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n",
        ),
        (
            ToolResult,
            "<|im_start|>user\n<tool_response>\na\n</tool_response>\n",
        ),
        (
            ToolResult,
            "<tool_response>\nb\n</tool_response><|im_end|>\n",
        ),
        (AssistantTurn, "<|im_start|>assistant\n"),
    ];
    assert_eq!(got.cuts.len(), want.len());
    for (cut, (kind, opens)) in got.cuts.iter().zip(want) {
        assert_eq!(cut.kind, kind);
        assert!(
            got.text[cut.byte_offset..].starts_with(opens),
            "{kind:?}: {:?}",
            &got.text[cut.byte_offset..]
        );
    }
}

fn unbuilt(feature: &str, what: &str, detail: &str) -> OmError {
    OmError::Refused(format!(
        "transduce.chat: the chat template build does not implement {what} (hole=H-TOKENIZER-01, feature={feature}, {detail})"
    ))
}

#[test]
fn every_case_refused_by_design_is_refused_with_its_exact_message() {
    let template = template();
    let reference = reference();
    let table: Vec<(&str, &str, OmError)> = vec![
        (
            "f07-image-in-user-content",
            "image",
            unbuilt("image", "images in message content", "message=0, part=1"),
        ),
        (
            "f08-video-in-user-content",
            "video",
            unbuilt("video", "videos in message content", "message=0, part=0"),
        ),
        (
            "f09-text-parts-in-user-content",
            "parts",
            unbuilt(
                "parts",
                "message content given as a list of parts",
                "message=0, parts=2",
            ),
        ),
        (
            "f10-text-parts-in-system-content",
            "parts",
            unbuilt(
                "parts",
                "message content given as a list of parts",
                "message=0, parts=1",
            ),
        ),
        (
            "f11-text-parts-in-assistant-content",
            "parts",
            unbuilt(
                "parts",
                "message content given as a list of parts",
                "message=1, parts=1",
            ),
        ),
        (
            "f12-thinking-switch-on",
            "thinking",
            unbuilt(
                "thinking",
                "the enable_thinking switch",
                "enable_thinking=true",
            ),
        ),
        (
            "f13-thinking-switch-off",
            "thinking",
            unbuilt(
                "thinking",
                "the enable_thinking switch",
                "enable_thinking=false",
            ),
        ),
        (
            "f14-thinking-switch-without-generation-prompt",
            "thinking",
            unbuilt(
                "thinking",
                "the enable_thinking switch",
                "enable_thinking=true",
            ),
        ),
        (
            "f15-reasoning-content-field",
            "reasoning_content",
            unbuilt(
                "reasoning_content",
                "the reasoning_content field",
                "message=1",
            ),
        ),
        (
            "f16-reasoning-content-field-before-last-query",
            "reasoning_content",
            unbuilt(
                "reasoning_content",
                "the reasoning_content field",
                "message=1",
            ),
        ),
        (
            "f17-image-after-text-in-a-later-message",
            "image",
            unbuilt("image", "images in message content", "message=2, part=1"),
        ),
    ];
    let cases = cases();
    assert_eq!(table.len(), 11);
    for (name, feature, want) in table {
        let c = cases.iter().find(|c| c.name == name).unwrap();
        match &c.expect {
            Expect::Refuse(f) => assert_eq!(f, feature, "{name}"),
            other => panic!("{name}: {other:?}"),
        }
        assert!(
            matches!(reference[name], Reference::Ok { .. }),
            "{name}: the reference must render what we refuse"
        );
        assert_eq!(render_text(&template, request_of(c)), Err(want), "{name}");
    }
    // The messages, as a person reads them.
    assert_eq!(
        unbuilt("tools", "a tool list", "tools=1").to_string(),
        "transduce.chat: the chat template build does not implement a tool list (hole=H-TOKENIZER-01, feature=tools, tools=1)"
    );
}

fn invalid(what: &str) -> Result<(), OmError> {
    Err(OmError::Invalid(what.into()))
}

#[test]
fn every_case_the_reference_raises_on_is_refused_with_its_exact_message() {
    let template = template();
    let reference = reference();
    let cases = cases();
    const NO_USER: &str = "chat has no user message that is not a tool-response wrapper";
    const NOT_FIRST: &str = "a system message is not the first message";
    // (case, what the reference raised, what we answer)
    let table: Vec<(&str, &str, String)> = vec![
        (
            "x01-no-messages",
            "Cannot apply chat template to an empty conversation. Provide at least one message.",
            "chat has no messages (messages=0)".into(),
        ),
        ("x02-system-only", "No user query found in messages.", format!("{NO_USER} (messages=1)")),
        ("x03-assistant-only", "No user query found in messages.", format!("{NO_USER} (messages=1)")),
        (
            "x04-system-after-user",
            "System message must be at the beginning.",
            format!("{NOT_FIRST} (index=1)"),
        ),
        (
            "x05-two-systems",
            "System message must be at the beginning.",
            format!("{NOT_FIRST} (index=1)"),
        ),
        (
            "x06-unknown-role",
            "Unexpected message role.",
            "message role is not one the chat template knows (role=developer, known=system|user|assistant|tool)".into(),
        ),
        (
            "x07-system-after-assistant",
            "System message must be at the beginning.",
            format!("{NOT_FIRST} (index=3)"),
        ),
        (
            "x08-only-wrapped-user-with-system",
            "No user query found in messages.",
            format!("{NO_USER} (messages=2)"),
        ),
        ("x09-only-assistants", "No user query found in messages.", format!("{NO_USER} (messages=2)")),
        (
            "x10-system-and-assistant-only",
            "No user query found in messages.",
            format!("{NO_USER} (messages=2)"),
        ),
    ];
    assert_eq!(table.len(), 10);
    for (name, raised, answer) in table {
        let c = cases.iter().find(|c| c.name == name).unwrap();
        assert!(matches!(c.expect, Expect::Error), "{name}");
        match &reference[name] {
            Reference::Error { message, .. } => assert_eq!(message, raised, "{name}: reference"),
            other => panic!("{name}: {other:?}"),
        }
        let got = match &c.request {
            Err(e) => Err(e.clone()),
            Ok(r) => render_text(&template, r).map(|_| ()),
        };
        assert_eq!(got, invalid(&answer), "{name}");
    }
}

#[test]
fn jinja_trim_agrees_with_pythons_strip_on_every_unicode_scalar_value() {
    // The ranges are what `str.strip()` removes, written by whitespace.py.
    let text = read(&evidence().join("darwin-arm64/python-strip-ranges.txt"));
    let ranges: Vec<(u32, u32)> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (a, b) = l.split_once('-').unwrap();
            (
                u32::from_str_radix(a, 16).unwrap(),
                u32::from_str_radix(b, 16).unwrap(),
            )
        })
        .collect();
    assert_eq!(ranges.len(), 10);
    let mut stripped = 0;
    for cp in 0..=0x10FFFFu32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let python = ranges.iter().any(|&(a, b)| (a..=b).contains(&cp));
        let ours = jinja_trim(&format!("{c}x{c}")) == "x";
        assert_eq!(ours, python, "U+{cp:04X}");
        stripped += usize::from(python);
    }
    // 9..=13 (5), 1c..=20 (5), 85, a0, 1680, 2000..=200a (11), 2028, 2029, 202f, 205f, 3000.
    assert_eq!(stripped, 5 + 5 + 1 + 1 + 1 + 11 + 2 + 1 + 1 + 1);
}

// ---- span identity (G-TX-5) --------------------------------------------------------------------

/// One line of identities.txt: its kind (`fixed` or `case`), its name, and the rest.
fn identity_file() -> Vec<(String, String, Vec<String>)> {
    read(&evidence().join("darwin-arm64/identities.txt"))
        .lines()
        .map(|line| {
            let mut it = line.split(' ');
            let kind = it.next().unwrap().to_string();
            let name = it.next().unwrap().to_string();
            (kind, name, it.map(String::from).collect())
        })
        .collect()
}

fn hex_of(id: &SpanId) -> String {
    id.to_hex()
}

#[test]
fn span_identities_of_fixed_inputs_equal_the_values_hashlib_gives_from_the_stated_layout() {
    // identity.py computed these from the layout of ctx_trie.rs lines 95 to 106 and 276 to 308,
    // with Python's hashlib and no call into this crate.
    let file = identity_file();
    let want = |name: &str, i: usize| {
        let (_, _, fields) = file
            .iter()
            .find(|(k, n, _)| k == "fixed" && n == name)
            .unwrap_or_else(|| panic!("no fixed line {name}"));
        fields[2 + i].clone()
    };
    let spans = [
        Span {
            kind: SpanKind::System,
            start: 0,
            end: 3,
        },
        Span {
            kind: SpanKind::UserTurn,
            start: 3,
            end: 4,
        },
        Span {
            kind: SpanKind::AssistantTurn,
            start: 4,
            end: 6,
        },
    ];
    let ids = [1, 2, 3, 4, 5, 6];
    let chain = span_identities(&spans, &ids, b"");
    for (i, id) in chain.iter().enumerate() {
        assert_eq!(
            hex_of(id),
            want("chain-system-user-assistant", i),
            "chain {i}"
        );
    }
    assert_eq!(
        chain[0].to_hex(),
        "4610ddc5574b764c2b4276af9053ec50bb968a84c997250333f238a29d464561"
    );
    let first_system_salted = span_identity(None, SpanKind::System, b"om-test-salt", &[1, 2, 3]);
    assert_eq!(hex_of(&first_system_salted), want("first-system", 0));
    let first_span = span_identity(None, SpanKind::Span, b"", &[1, 2, 3]);
    assert_eq!(hex_of(&first_span), want("first-span", 0));
    let first_user = span_identity(None, SpanKind::UserTurn, b"", &[1, 2, 3]);
    assert_eq!(hex_of(&first_user), want("first-user", 0));
    let second_user = span_identity(Some(&chain[0]), SpanKind::UserTurn, b"", &[1, 2, 3]);
    assert_eq!(hex_of(&second_user), want("second-user-after-system", 0));
    let empty = span_identity(None, SpanKind::Span, b"", &[]);
    assert_eq!(hex_of(&empty), want("first-span-empty", 0));
}

#[test]
fn span_identities_are_equal_across_two_runs_and_differ_when_only_the_kind_or_only_the_parent_differs(
) {
    let ids = [10, 20, 30];
    let run = || span_identity(None, SpanKind::UserTurn, b"salt", &ids);
    assert_eq!(run(), run(), "two runs");
    // Only the kind differs: every kind gives its own identity.
    let by_kind: Vec<SpanId> = SpanKind::ALL
        .iter()
        .map(|&k| span_identity(None, k, b"salt", &ids))
        .collect();
    for (i, a) in by_kind.iter().enumerate() {
        for (j, b) in by_kind.iter().enumerate() {
            assert_eq!(
                a == b,
                i == j,
                "kinds {} and {}",
                SpanKind::ALL[i].name(),
                SpanKind::ALL[j].name()
            );
        }
    }
    // Only the parent differs.
    let p1 = span_identity(None, SpanKind::System, b"salt", &[1]);
    let p2 = span_identity(None, SpanKind::System, b"salt", &[2]);
    assert_ne!(p1, p2);
    let under_p1 = span_identity(Some(&p1), SpanKind::UserTurn, b"salt", &ids);
    let under_p2 = span_identity(Some(&p2), SpanKind::UserTurn, b"salt", &ids);
    assert_ne!(under_p1, under_p2);
    assert_ne!(under_p1, run(), "a parent against no parent");
    assert_eq!(
        under_p1,
        span_identity(Some(&p1), SpanKind::UserTurn, b"salt", &ids)
    );
}

// ---- tests that need the tokenizer files --------------------------------------------------------

fn dir() -> PathBuf {
    std::env::var_os("OM_TOKENIZER_DIR")
        .map(PathBuf::from)
        .expect(
            "OM_TOKENIZER_DIR is not set: point it at a folder holding tokenizer.json, \
         tokenizer_config.json and chat_template.jinja of Qwen3.5-0.8B",
        )
}

fn program() -> &'static TransducerProgram {
    static PROGRAM: OnceLock<TransducerProgram> = OnceLock::new();
    PROGRAM.get_or_init(|| compile(&om_discover::vocabulary(&dir()).unwrap()).unwrap())
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn ids_equal_the_references_ids_for_every_expect_render_case_with_the_spans_tiling_them() {
    let template = template();
    let reference = reference();
    let (mut checked, mut id_total) = (0, 0);
    for c in cases() {
        if !matches!(c.expect, Expect::Render) {
            continue;
        }
        let Reference::Ok { text, ids } = &reference[&c.name] else {
            panic!("{}", c.name)
        };
        let got = program()
            .render_chat(&template, request_of(&c), b"")
            .unwrap_or_else(|e| panic!("{}: {e}", c.name));
        assert_eq!(got.ids.len(), ids.len(), "id count of {}", c.name);
        assert_eq!(&got.ids, ids, "ids of {}", c.name);
        assert_eq!(got.receipt.bytes_in, text.len(), "{}", c.name);
        assert_eq!(got.receipt.ids_out, ids.len(), "{}", c.name);
        // Every id belongs to exactly one span, and the spans tile the ids.
        let mut owner = vec![0u32; ids.len()];
        for s in &got.spans {
            assert!(s.start < s.end, "{}: empty span", c.name);
            for k in s.start..s.end {
                owner[k as usize] += 1;
            }
        }
        assert!(
            owner.iter().all(|&n| n == 1),
            "{}: owners {owner:?}",
            c.name
        );
        assert_eq!(got.spans[0].start, 0, "{}", c.name);
        assert_eq!(
            got.spans.last().unwrap().end as usize,
            ids.len(),
            "{}",
            c.name
        );
        for w in got.spans.windows(2) {
            assert_eq!(w[0].end, w[1].start, "{}: gap or overlap", c.name);
        }
        assert_eq!(got.identities.len(), got.spans.len(), "{}", c.name);
        // Each span opens with the added token the renderer cut at: <tool_call>
        // (id 248058) for a call, <|im_start|> (id 248045) for every other span here.
        for s in &got.spans {
            let opens = match s.kind {
                SpanKind::ToolCall => 248_058,
                _ => 248_045,
            };
            assert_eq!(ids[s.start as usize], opens, "{}", c.name);
        }
        checked += 1;
        id_total += ids.len();
    }
    assert_eq!(checked, 121);
    assert!(id_total > 2000, "{id_total}");
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn spans_and_identities_equal_those_computed_independently_from_the_references_ids() {
    // identity.py cut the REFERENCE ids at every <|im_start|> id, named each span by its role
    // word, and chained the identities with hashlib. The renderer's own cuts and the identities
    // of this crate must come out equal, for two salts.
    let template = template();
    let cases = cases();
    let (mut lines, mut spans_checked) = (0, 0);
    for (kind, name, fields) in identity_file() {
        if kind != "case" {
            continue;
        }
        let salt = fields[0].strip_prefix("salt=").unwrap().as_bytes();
        let c = cases
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("{name}"));
        let got = program()
            .render_chat(&template, request_of(c), salt)
            .unwrap();
        let want = &fields[1..];
        assert_eq!(got.spans.len(), want.len(), "{name}: span count");
        for (i, w) in want.iter().enumerate() {
            let p: Vec<&str> = w.split(':').collect();
            let (start, end): (u32, u32) = (p[1].parse().unwrap(), p[2].parse().unwrap());
            assert_eq!(got.spans[i].kind.name(), p[0], "{name} span {i} kind");
            assert_eq!(
                (got.spans[i].start, got.spans[i].end),
                (start, end),
                "{name} span {i}"
            );
            assert_eq!(got.identities[i].to_hex(), p[3], "{name} span {i} identity");
            spans_checked += 1;
        }
        lines += 1;
    }
    assert_eq!(lines, 14, "seven conversations under two salts");
    assert!(spans_checked >= 30, "{spans_checked}");
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_template_read_from_the_real_folder_is_the_known_one_and_its_digest_is_the_packets() {
    let text = std::fs::read(dir().join("chat_template.jinja")).unwrap();
    assert_eq!(
        om_discover::template_digest(&text)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
    );
    assert_eq!(om_discover::template(&dir()).unwrap(), template());
    assert_eq!(
        template().source_digest(),
        &om_discover::QWEN35_CHAT_TEMPLATE_SHA256
    );
}
