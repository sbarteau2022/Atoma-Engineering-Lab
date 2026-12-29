//! Rendering and cutting on a vocabulary small enough to check by hand: every
//! byte is a piece (id = byte value), "ab" is 256, "abc" is 257, "aa" is 258
//! and "<x>" is the special added token 259. A template of the same size
//! opens each turn with `<x>`. Parity with the reference on the real
//! template is `template_parity.rs`.
//!
//! Provenance: written in this repository (first added in commit f6e0691,
//! 2026-12-13, "P2-31: typed spans, typed chat template, chat rendering, and
//! the text routes up to the engine hole").

use om_ir::text::{
    AddedToken, ChatMessage, ChatRequest, Merge, ModelKind, NormalizerStep, PreTokenizerStep, Role,
    Span, SpanKind, SplitPattern, Template, TemplateParts, ToolCall, ToolLayout, TurnLayout,
    TurnPiece, Vocabulary, VocabularyParts,
};
use om_ir::OmError;
use om_transduce::{compile, render_text, span_identities, span_identity, TransducerProgram};

fn program() -> TransducerProgram {
    program_with(&[])
}

/// The same vocabulary, with further added tokens from id 260.
fn program_with(more: &[&str]) -> TransducerProgram {
    let mut piece_bytes: Vec<u8> = (0..=255u8).collect();
    let mut piece_ends: Vec<u32> = (1..=256).collect();
    for piece in [&b"ab"[..], b"abc", b"aa"] {
        piece_bytes.extend_from_slice(piece);
        piece_ends.push(piece_bytes.len() as u32);
    }
    let (a, b, c) = (u32::from(b'a'), u32::from(b'b'), u32::from(b'c'));
    let merge = |first, second, merged| Merge {
        first,
        second,
        merged,
    };
    let mut parts = VocabularyParts {
        piece_bytes,
        piece_ends,
        merges: vec![merge(a, b, 256), merge(256, c, 257), merge(a, a, 258)],
        normalizer: vec![NormalizerStep::Nfc],
        pre_tokenizer: vec![
            PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
            PreTokenizerStep::ByteLevel,
        ],
        model: ModelKind::BytePairOverBytes,
        added: vec![AddedToken {
            id: 259,
            content: b"<x>".to_vec(),
            special: true,
        }],
        bos: None,
        eos: Some(259),
        pad: None,
    };
    for (i, content) in more.iter().enumerate() {
        parts.added.push(AddedToken {
            id: 260 + i as u32,
            content: content.as_bytes().to_vec(),
            special: false,
        });
    }
    compile(&Vocabulary::new(parts, [9; 32]).unwrap()).unwrap()
}

fn lit(s: &str) -> TurnPiece {
    TurnPiece::Literal(s.into())
}

/// Turns open with `<x>` unless `plain_user` is set, which makes the user turn open with text.
fn template(plain_user: bool) -> Template {
    Template::new(template_parts(plain_user)).unwrap()
}

fn template_parts(plain_user: bool) -> TemplateParts {
    let user_head = if plain_user { "u:" } else { "<x>u:" };
    TemplateParts {
        source_digest: [1; 32],
        system: TurnLayout {
            kind: SpanKind::System,
            pieces: vec![lit("<x>s:"), TurnPiece::Content, lit(";")],
        },
        user: TurnLayout {
            kind: SpanKind::UserTurn,
            pieces: vec![lit(user_head), TurnPiece::Content, lit(";")],
        },
        assistant: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![lit("<x>a:"), TurnPiece::Content, lit(";")],
        },
        assistant_after_query: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![
                lit("<x>A:"),
                TurnPiece::Reasoning,
                lit("|"),
                TurnPiece::Content,
                lit(";"),
            ],
        },
        generation_prompt: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![lit("<x>a:")],
        },
        reasoning_open: "(".into(),
        reasoning_close: ")".into(),
        response_open: "{".into(),
        response_close: "}".into(),
        tools: None,
    }
}

fn msg(role: Role, text: &str) -> ChatMessage {
    ChatMessage::text(role, text)
}

#[test]
fn a_system_user_and_generation_prompt_give_these_ids_and_these_spans() {
    let request = ChatRequest::new(
        vec![msg(Role::System, " ab "), msg(Role::User, "abc")],
        true,
    );
    let got = program().render_chat(&template(false), &request).unwrap();
    // "<x>s:ab;" "<x>u:abc;" "<x>a:" : the added token, then the words "s", ":ab", ";".
    let x = 259;
    assert_eq!(
        got.ids,
        [
            x, 115, 58, 256, 59, //
            x, 117, 58, 257, 59, //
            x, 97, 58
        ]
    );
    assert_eq!(
        got.spans,
        [
            Span {
                kind: SpanKind::System,
                start: 0,
                end: 5
            },
            Span {
                kind: SpanKind::UserTurn,
                start: 5,
                end: 10
            },
            Span {
                kind: SpanKind::AssistantTurn,
                start: 10,
                end: 13
            },
        ]
    );
    // The identities are the chain over those spans.
    let a = span_identity(None, SpanKind::System, b"", &got.ids[0..5]);
    let b = span_identity(Some(&a), SpanKind::UserTurn, b"", &got.ids[5..10]);
    let c = span_identity(Some(&b), SpanKind::AssistantTurn, b"", &got.ids[10..13]);
    assert_eq!(span_identities(&got.spans, &got.ids, b""), [a, b, c]);
    assert_eq!(got.receipt.bytes_in, "<x>s:ab;<x>u:abc;<x>a:".len());
    assert_eq!(got.receipt.ids_out, 13);
}

#[test]
fn an_added_token_inside_the_content_stays_text_and_is_counted() {
    // Packet GUARD-1: only the template's literals give added tokens.
    let request = ChatRequest::new(vec![msg(Role::User, "a<x>b<x><x")], false);
    let got = program().render_chat(&template(false), &request).unwrap();
    // The marker's three bytes are three pieces of ordinary text.
    let marker = [60, 120, 62];
    let want: Vec<u32> = [259, 117, 58, 97]
        .into_iter()
        .chain(marker)
        .chain([98])
        .chain(marker)
        .chain([60, 120, 59])
        .collect();
    assert_eq!(got.ids, want);
    assert_eq!(
        got.spans,
        [Span {
            kind: SpanKind::UserTurn,
            start: 0,
            end: want.len() as u32
        }]
    );
    assert_eq!(got.receipt.added.len(), 1, "the template's own <x>");
    assert_eq!(got.receipt.held, 2, "two whole markers, not the half one");
    assert_eq!(got.receipt.bytes_in, "<x>u:a<x>b<x><x;".len());
}

#[test]
fn a_marker_made_of_content_and_a_literal_is_held_from_either_side() {
    // The literals around the content complete a marker the content began, or
    // begin one the content completes. Neither is a marker of the template.
    let mut parts = template_parts(false);
    parts.user.pieces = vec![lit("<x>u:<"), TurnPiece::Content, lit(">;")];
    let t = Template::new(parts).unwrap();
    for (content, held) in [("x", 1), ("x><", 1), ("x><x", 2), ("ab", 0)] {
        let request = ChatRequest::new(vec![msg(Role::User, content)], false);
        let got = program().render_chat(&t, &request).unwrap();
        assert_eq!(got.receipt.added.len(), 1, "{content}");
        assert_eq!(got.receipt.held, held, "{content}");
        assert_eq!(got.ids.iter().filter(|&&i| i == 259).count(), 1);
    }
}

#[test]
fn a_marker_in_any_slot_of_a_request_with_tools_is_held() {
    // Every slot stands between a `<` and a `>`, so its text can begin, end
    // and hold a marker. What the template alone writes is read off the same
    // request with other letters, not off the renderer's account of itself.
    let l = |s: &str| s.to_string();
    let mut parts = template_parts(false);
    parts.system.pieces = vec![lit("<x>s:<"), TurnPiece::Content, lit(">;")];
    parts.user.pieces = vec![lit("<x>u:<"), TurnPiece::Content, lit(">;")];
    parts.assistant_after_query.pieces = vec![
        lit("<x>A:<"),
        TurnPiece::Reasoning,
        lit(">|<"),
        TurnPiece::Content,
        lit(">;"),
    ];
    parts.tools = Some(ToolLayout {
        schema_open: l("<x>t:"),
        schema_item: l("\n<"),
        schema_close: l(">."),
        schema_system: l("<"),
        schema_end: l(">;"),
        call_open: l("<x>c<"),
        call_name_end: l(">("),
        argument_open: l("<"),
        argument_name_end: l(">=<"),
        argument_close: l(">,"),
        call_close: l(")"),
        call_after_text: l("> "),
        call_between: l(" "),
        result_header: l("<x>r"),
        result_lead: l("\n"),
        result_open: l("<x><"),
        result_close: l(">."),
        result_end: l(";"),
    });
    let t = Template::new(parts).unwrap();
    const MARKED: &str = "x>a<x>b<x";
    const SLOTS: usize = 11;
    let render = |marked: usize| {
        let mut slot = 0;
        let mut text = || {
            slot += 1;
            if slot - 1 == marked {
                MARKED
            } else {
                "yyyyyyyyy"
            }
            .to_string()
        };
        let mut request = ChatRequest::new(vec![], true);
        request.tools = vec![text(), text()];
        let mut answer = msg(Role::Assistant, "");
        request.messages.push(msg(Role::System, &text()));
        request.messages.push(msg(Role::User, &text()));
        answer.reasoning_content = Some(text());
        answer.content = msg(Role::Assistant, &text()).content;
        answer.tool_calls = vec![ToolCall {
            name: text(),
            arguments: vec![(text(), text())],
        }];
        request.messages.push(answer);
        request.messages.push(msg(Role::Tool, &text()));
        request.messages.push(msg(Role::Tool, &text()));
        assert_eq!(slot, SLOTS);
        let bytes = render_text(&t, &request).unwrap().text;
        assert_eq!(bytes.matches(MARKED).count(), usize::from(marked < SLOTS));
        program().render_chat(&t, &request).unwrap()
    };
    let plain = render(SLOTS);
    assert!(!plain.receipt.added.is_empty());
    assert_eq!(plain.receipt.held, 0);
    for slot in 0..SLOTS {
        let got = render(slot);
        assert_eq!(got.receipt.added, plain.receipt.added, "slot {slot}");
        assert!(got.receipt.held >= 2, "slot {slot}");
        let ids = got.ids.iter().filter(|&&i| i == 259).count();
        assert_eq!(ids, plain.receipt.added.len(), "slot {slot}");
    }
}

#[test]
fn a_marker_that_two_literals_meet_in_around_empty_content_is_the_templates() {
    let mut parts = template_parts(false);
    parts.user.pieces = vec![lit("<x>u:<"), TurnPiece::Content, lit("x>;")];
    let t = Template::new(parts).unwrap();
    let request = ChatRequest::new(vec![msg(Role::User, "  ")], false);
    let got = program().render_chat(&t, &request).unwrap();
    assert_eq!((got.receipt.added.len(), got.receipt.held), (2, 0));
    assert_eq!(render_text(&t, &request).unwrap().content, []);
}

#[test]
fn a_turn_that_does_not_start_at_an_added_token_is_refused_with_its_kind_and_offset() {
    let request = ChatRequest::new(vec![msg(Role::System, "ab"), msg(Role::User, "abc")], false);
    let err = program()
        .render_chat(&template(true), &request)
        .unwrap_err();
    assert_eq!(
        err,
        OmError::Refused(
            "transduce.chat: a turn does not start at an added token (hole=H-TOKENIZER-01, kind=user_turn, byte_offset=8)"
                .into()
        )
    );
    // The same request renders as text: the refusal is in cutting, not in rendering.
    let text = render_text(&template(true), &request).unwrap();
    assert_eq!(text.text, "<x>s:ab;u:abc;");
    assert_eq!(text.text.as_bytes()[8], b'u');
}

#[test]
fn a_request_the_renderer_refuses_is_refused_before_any_ids_are_made() {
    let mut request = ChatRequest::new(vec![msg(Role::User, "ab")], false);
    request.tools = vec!["{}".into(), "{}".into()];
    assert_eq!(
        program().render_chat(&template(false), &request).unwrap_err(),
        OmError::Refused(
            "transduce.chat: the chat template build does not implement a tool list (hole=H-TOKENIZER-01, feature=tools, tools=2)"
                .into()
        )
    );
}

#[test]
fn the_reasoning_slot_is_filled_only_for_a_turn_after_the_last_user_query() {
    // user, assistant, user, assistant: the first assistant is before the last query.
    let request = ChatRequest::new(
        vec![
            msg(Role::User, "a"),
            msg(Role::Assistant, "(b)c"),
            msg(Role::User, "a"),
            msg(Role::Assistant, "(b)c"),
        ],
        false,
    );
    let got = render_text(&template(false), &request).unwrap();
    assert_eq!(got.text, "<x>u:a;<x>a:c;<x>u:a;<x>A:b|c;");
    assert_eq!(
        got.cuts
            .iter()
            .map(|c| (c.kind, c.byte_offset))
            .collect::<Vec<_>>(),
        [
            (SpanKind::UserTurn, 0),
            (SpanKind::AssistantTurn, 7),
            (SpanKind::UserTurn, 14),
            (SpanKind::AssistantTurn, 21),
        ]
    );
}

#[test]
fn plain_text_is_one_untyped_span_and_empty_text_has_none() {
    let p = program();
    let got = p.render_plain(b"abab").unwrap();
    assert_eq!(got.ids, [256, 256]);
    assert_eq!(
        got.spans,
        [Span {
            kind: SpanKind::Span,
            start: 0,
            end: 2
        }]
    );
    assert_eq!(
        span_identities(&got.spans, &got.ids, b"k"),
        [span_identity(None, SpanKind::Span, b"k", &[256, 256])]
    );
    let empty = p.render_plain(b"").unwrap();
    assert_eq!((empty.ids.len(), empty.spans.len()), (0, 0));
    assert_eq!(
        p.render_plain(&[0xff, 0xfe]).unwrap_err(),
        OmError::Refused("transduce.ingress: the input is not UTF-8 (offset=0, bytes=2)".into())
    );
}

#[test]
fn identities_of_a_rendering_are_equal_across_two_runs_and_follow_the_chain() {
    let p = program();
    let t = template(false);
    let request = |first: &str| {
        ChatRequest::new(
            vec![msg(Role::User, first), msg(Role::Assistant, "ab")],
            false,
        )
    };
    let named = |first: &str, salt: &[u8]| {
        let got = p.render_chat(&t, &request(first)).unwrap();
        let names = span_identities(&got.spans, &got.ids, salt);
        (got, names)
    };
    let (one, one_names) = named("abc", b"k");
    let (_, two_names) = named("abc", b"k");
    assert_eq!(one_names, two_names, "two runs");
    // Change only the first message: its own identity changes, and so does the second span's,
    // although the second span's ids are the same, because the parent differs.
    let (other, other_names) = named("ab", b"k");
    assert_eq!(
        one.ids[one.spans[1].start as usize..],
        other.ids[other.spans[1].start as usize..],
        "the second span has the same ids"
    );
    assert_ne!(one_names[0], other_names[0]);
    assert_ne!(one_names[1], other_names[1]);
    // Another salt changes every identity.
    let (_, salted_names) = named("abc", b"j");
    assert_ne!(one_names[0], salted_names[0]);
    assert_ne!(one_names[1], salted_names[1]);
    // The same ids and parent under another kind is another identity.
    let as_system = span_identity(
        None,
        SpanKind::System,
        b"k",
        &one.ids[one.spans[0].start as usize..one.spans[0].end as usize],
    );
    assert_ne!(one_names[0], as_system);
}

fn reasoned(text: &str, reasoning: &str) -> ChatMessage {
    let mut m = msg(Role::Assistant, text);
    m.reasoning_content = Some(reasoning.to_string());
    m
}

/// Packet HAR-LIVE: a `reasoning_content` field is the turn's reasoning,
/// trimmed, and the content is then taken whole. It fills the slot only
/// after the last user query, like reasoning split out of the content.
/// Each expected text is written out by hand from the layouts above.
#[test]
fn a_reasoning_content_field_is_the_reasoning_and_the_content_is_not_split() {
    let render = |messages: Vec<ChatMessage>| {
        render_text(&template(false), &ChatRequest::new(messages, false))
            .unwrap()
            .text
    };
    // After the last query: the field fills the slot.
    assert_eq!(
        render(vec![msg(Role::User, "a"), reasoned("c", "b")]),
        "<x>u:a;<x>A:b|c;"
    );
    // The same turn written with marks in its content renders the same.
    assert_eq!(
        render(vec![msg(Role::User, "a"), msg(Role::Assistant, "(b)c")]),
        "<x>u:a;<x>A:b|c;"
    );
    // The field is trimmed like split reasoning; the content is trimmed as
    // every content is.
    assert_eq!(
        render(vec![msg(Role::User, "a"), reasoned(" c ", " \n b \n")]),
        "<x>u:a;<x>A:b|c;"
    );
    // With the field, marks in the content are content: nothing is split.
    assert_eq!(
        render(vec![msg(Role::User, "a"), reasoned("(z)c", "b")]),
        "<x>u:a;<x>A:b|(z)c;"
    );
    // An empty field is still a field: the slot is empty and the content
    // is not split.
    assert_eq!(
        render(vec![msg(Role::User, "a"), reasoned("(z)c", "")]),
        "<x>u:a;<x>A:|(z)c;"
    );
    // At or before the last query the field is dropped, and the content is
    // still whole.
    assert_eq!(
        render(vec![
            msg(Role::User, "a"),
            reasoned("(z)c", "b"),
            msg(Role::User, "a"),
            reasoned("c", "b"),
        ]),
        "<x>u:a;<x>a:(z)c;<x>u:a;<x>A:b|c;"
    );
}

#[test]
fn a_reasoning_content_field_on_a_message_that_is_not_the_assistants_is_invalid() {
    for (role, name) in [(Role::User, "user"), (Role::System, "system")] {
        let mut first = msg(role, "a");
        first.reasoning_content = Some("b".into());
        let request = ChatRequest::new(vec![first, msg(Role::User, "a")], false);
        assert_eq!(
            render_text(&template(false), &request).unwrap_err(),
            OmError::Invalid(format!(
                "a message that is not the assistant's carries a reasoning_content field (message=0, role={name})"
            ))
        );
    }
}

#[test]
fn a_marker_inside_a_held_marker_is_not_counted_again() {
    let request = ChatRequest::new(vec![msg(Role::User, "<x>")], false);
    let got = program_with(&["x>"])
        .render_chat(&template(false), &request)
        .unwrap();
    assert_eq!(got.receipt.held, 1);
}

#[test]
fn a_second_tool_call_is_set_off_by_the_text_between_calls() {
    let mut parts = template_parts(false);
    let l = |s: &str| s.to_string();
    parts.tools = Some(ToolLayout {
        schema_open: l("t:"),
        schema_item: l("\n"),
        schema_close: l("."),
        schema_system: l("s"),
        schema_end: l(";"),
        call_open: l("c<"),
        call_name_end: l(">("),
        argument_open: l("<"),
        argument_name_end: l(">=<"),
        argument_close: l(">,"),
        call_close: l(")"),
        call_after_text: l("!"),
        call_between: l("+"),
        result_header: l("r"),
        result_lead: l("\n"),
        result_open: l("<"),
        result_close: l(">."),
        result_end: l(";"),
    });
    let t = Template::new(parts).unwrap();
    let call = |name: &str| ToolCall {
        name: name.into(),
        arguments: vec![],
    };
    for (content, want) in [("ok", "ok!c<f>()+c<g>()"), ("", "c<f>()+c<g>()")] {
        let mut answer = msg(Role::Assistant, content);
        answer.tool_calls = vec![call("f"), call("g")];
        let request = ChatRequest::new(vec![msg(Role::User, "u"), answer], false);
        let text = render_text(&t, &request).unwrap().text;
        assert!(text.contains(want), "{text:?}");
    }
}
