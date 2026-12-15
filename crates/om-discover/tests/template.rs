//! The chat template at the edge: recognised by the digest of its text,
//! refused by name otherwise (ONE_MIND.md section 3.4.6 item 3; Q15).
//!
//! The tests that need the real `chat_template.jinja` of Qwen3.5-0.8B are
//! marked ignored; set `OM_TOKENIZER_DIR` to a folder holding it (branch
//! `fixtures/qwen35-tokenizer`, folder `tokenizer/qwen3.5-0.8b`) and run
//! `cargo test -p om-discover --test template -- --include-ignored`. Run with
//! the variable unset, they fail with that instruction. The digests quoted
//! below were computed with `shasum -a 256` and Python's hashlib, not by this
//! crate.
//!
//! Provenance: written in this repository (first added in commit f6e0691,
//! 2026-12-13, "P2-31: typed spans, typed chat template, chat rendering, and
//! the text routes up to the engine hole").

use std::path::PathBuf;

use om_discover::{
    template, template_digest, template_for_digest, template_from_source,
    QWEN35_CHAT_TEMPLATE_SHA256,
};
use om_ir::text::{SpanKind, TurnPiece};
use om_ir::OmError;

fn refusal(r: Result<om_ir::text::Template, OmError>) -> String {
    match r {
        Err(OmError::Refused(why)) => why,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn dir() -> PathBuf {
    std::env::var_os("OM_TOKENIZER_DIR")
        .map(PathBuf::from)
        .expect(
            "OM_TOKENIZER_DIR is not set: point it at a folder holding chat_template.jinja of \
         Qwen3.5-0.8B",
        )
}

#[test]
fn an_unknown_template_text_is_refused_naming_its_digest_and_the_hole() {
    assert_eq!(
        refusal(template_from_source(b"not a template\n")),
        "discover.chat_template.jinja: the template text is not one this build knows (hole=H-TOKENIZER-01, sha256=40f3cf698a5984141ee40e9078fc9423234e436f2bad9631072563b82f427414)"
    );
    assert_eq!(
        refusal(template_from_source(b"")),
        "discover.chat_template.jinja: the template text is not one this build knows (hole=H-TOKENIZER-01, sha256=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855)"
    );
}

#[test]
fn an_unknown_digest_is_refused_the_same_way_whatever_reaches_it() {
    assert_eq!(
        refusal(template_for_digest(&[0xab; 32])),
        "discover.chat_template.jinja: the template text is not one this build knows (hole=H-TOKENIZER-01, sha256=abababababababababababababababababababababababababababababababab)"
    );
}

#[test]
fn the_digest_of_a_text_is_its_sha256() {
    assert_eq!(
        hex(&template_digest(b"not a template\n")),
        "40f3cf698a5984141ee40e9078fc9423234e436f2bad9631072563b82f427414"
    );
    assert_eq!(
        hex(&QWEN35_CHAT_TEMPLATE_SHA256),
        "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
    );
}

#[test]
fn a_folder_with_an_unknown_template_file_is_refused_with_the_digest_of_the_file() {
    let dir = std::env::temp_dir().join(format!("om-discover-template-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), b"not a template\n").unwrap();
    let got = refusal(template(&dir));
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(
        got,
        "discover.chat_template.jinja: the template text is not one this build knows (hole=H-TOKENIZER-01, sha256=40f3cf698a5984141ee40e9078fc9423234e436f2bad9631072563b82f427414)"
    );
}

#[test]
fn a_folder_without_the_template_file_is_refused_with_its_path() {
    let dir = std::path::Path::new("/nonexistent/om-discover-template");
    let got = refusal(template(dir));
    assert!(
        got.starts_with("discover.chat_template.jinja: cannot be read (path=/nonexistent/om-discover-template/chat_template.jinja, error="),
        "{got}"
    );
}

#[test]
fn the_known_digest_gives_the_qwen35_layouts_the_parity_set_proves() {
    let t = template_for_digest(&QWEN35_CHAT_TEMPLATE_SHA256).unwrap();
    assert_eq!(t.source_digest(), &QWEN35_CHAT_TEMPLATE_SHA256);
    let lit = |s: &str| TurnPiece::Literal(s.into());
    assert_eq!(t.system().kind, SpanKind::System);
    assert_eq!(
        t.system().pieces,
        [
            lit("<|im_start|>system\n"),
            TurnPiece::Content,
            lit("<|im_end|>\n")
        ]
    );
    assert_eq!(t.user().kind, SpanKind::UserTurn);
    assert_eq!(
        t.user().pieces,
        [
            lit("<|im_start|>user\n"),
            TurnPiece::Content,
            lit("<|im_end|>\n")
        ]
    );
    assert_eq!(t.assistant().kind, SpanKind::AssistantTurn);
    assert_eq!(
        t.assistant().pieces,
        [
            lit("<|im_start|>assistant\n"),
            TurnPiece::Content,
            lit("<|im_end|>\n")
        ]
    );
    assert_eq!(
        t.assistant_after_query().pieces,
        [
            lit("<|im_start|>assistant\n<think>\n"),
            TurnPiece::Reasoning,
            lit("\n</think>\n\n"),
            TurnPiece::Content,
            lit("<|im_end|>\n")
        ]
    );
    assert_eq!(t.generation_prompt().kind, SpanKind::AssistantTurn);
    assert_eq!(
        t.generation_prompt().pieces,
        [lit("<|im_start|>assistant\n<think>\n\n</think>\n\n")]
    );
    assert_eq!(
        (t.reasoning_open(), t.reasoning_close()),
        ("<think>", "</think>")
    );
    assert_eq!(
        (t.response_open(), t.response_close()),
        ("<tool_response>", "</tool_response>")
    );
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_real_template_file_is_recognised_and_gives_the_known_template() {
    let text = std::fs::read(dir().join("chat_template.jinja")).unwrap();
    assert_eq!(text.len(), 7755);
    assert_eq!(
        hex(&template_digest(&text)),
        "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
    );
    let from_dir = template(&dir()).unwrap();
    assert_eq!(
        from_dir,
        template_for_digest(&QWEN35_CHAT_TEMPLATE_SHA256).unwrap()
    );
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_real_template_with_one_character_changed_is_refused_with_its_new_digest() {
    let mut text =
        String::from_utf8(std::fs::read(dir().join("chat_template.jinja")).unwrap()).unwrap();
    text = text.replacen("Reminder:", "Reminder;", 1);
    assert_eq!(text.len(), 7755);
    assert_eq!(
        refusal(template_from_source(text.as_bytes())),
        "discover.chat_template.jinja: the template text is not one this build knows (hole=H-TOKENIZER-01, sha256=5b1f481d484cc36ab30059f662cdbc36dc6324c8b02e4caf75c9ee23820571b1)"
    );
}
