//! Packet HAR-LIVE, the measurement its first fix asks for: when the
//! harness sends a reply's reasoning back on its assistant message, does
//! each later prompt still hold the earlier prompt whole?
//!
//! Measured here on the checkpoint's own chat template (the typed template
//! `om-discover` recognises by the SHA-256 of the Jinja text; no tokenizer
//! file is needed for text). The conversation is a tool chain: a system
//! message, the task, then three assistant turns that each make one call
//! and get one result. Request `k` is the history up to result `k - 1` with
//! the generation prompt. Each prompt is compared, byte for byte, with the
//! prompt of the request after it.
//!
//! Provenance: written in this repository (packet HAR-LIVE, 2026-12-19).
//! The messages are hand-written; nothing here is a model's output.

use om_ir::text::{ChatMessage, ChatRequest, Content, Role, Template, ToolCall};
use om_transduce::render_text;

fn template() -> Template {
    om_discover::template_for_digest(&om_discover::QWEN35_CHAT_TEMPLATE_SHA256).unwrap()
}

const TOOL: &str = "{\"type\": \"function\", \"function\": {\"name\": \"shell\", \"description\": \"run a script\", \"parameters\": {\"type\": \"object\", \"properties\": {\"script\": {\"type\": \"string\"}}, \"required\": [\"script\"]}}}";

fn assistant(step: usize, reasoning: Option<&str>) -> ChatMessage {
    ChatMessage {
        role: Role::Assistant,
        content: Content::Text(String::new()),
        reasoning_content: reasoning.map(str::to_string),
        tool_calls: vec![ToolCall {
            name: "shell".into(),
            arguments: vec![("script".into(), format!("echo step {step}"))],
        }],
    }
}

/// The prompts of requests 1 to 4 of the chain. `reasoning(k)` is what the
/// history holds as the reasoning of assistant turn `k` (from 1).
fn prompts(reasoning: impl Fn(usize) -> Option<String>) -> Vec<String> {
    let template = template();
    let mut history = vec![
        ChatMessage::text(Role::System, "You are a careful assistant."),
        ChatMessage::text(Role::User, "Run three steps and report."),
    ];
    let mut out = Vec::new();
    for step in 1..=4 {
        let request = ChatRequest {
            messages: history.clone(),
            add_generation_prompt: true,
            tools: vec![TOOL.to_string()],
            enable_thinking: None,
        };
        out.push(render_text(&template, &request).unwrap().text);
        history.push(assistant(step, reasoning(step).as_deref()));
        history.push(ChatMessage::text(Role::Tool, format!("step {step}\n")));
    }
    out
}

fn common_prefix(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count()
}

/// The generation prompt of this template: an assistant header and a closed,
/// empty reasoning block (the `enable_thinking` switch is not built, so the
/// block is never left open).
const GENERATION: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
/// What of the generation prompt a turn with reasoning text keeps: the
/// header and the opening of the block.
const KEPT_OF_GENERATION: &str = "<|im_start|>assistant\n<think>\n";

#[test]
fn the_prompt_a_reasoning_text_sent_back_shares_with_the_prompt_before_it() {
    // No reasoning anywhere (what a server that returns none gives, this
    // repository's own included): every prompt holds the one before whole.
    let none = prompts(|_| None);
    for pair in none.windows(2) {
        assert!(pair[0].ends_with(GENERATION));
        assert_eq!(common_prefix(&pair[0], &pair[1]), pair[0].len());
    }

    // An empty reasoning text sent back: the same bytes as none at all.
    assert_eq!(prompts(|_| Some(String::new())), none);

    // A reasoning text sent back on every assistant turn. The later prompt
    // holds the earlier one up to the opening of the generation prompt's
    // reasoning block and no further: the earlier prompt closed that block
    // empty, the later one writes the text into it. The 11 bytes
    // "\n</think>\n\n" are what the earlier prompt has past the shared part.
    let sent = prompts(|k| Some(format!("I should run step {k}.")));
    let lost = GENERATION.len() - KEPT_OF_GENERATION.len();
    assert_eq!(lost, 11);
    for (k, pair) in sent.windows(2).enumerate() {
        assert!(pair[0].ends_with(GENERATION));
        let shared = common_prefix(&pair[0], &pair[1]);
        assert_eq!(shared, pair[0].len() - lost, "request {}", k + 1);
        assert!(pair[0][..shared].ends_with(KEPT_OF_GENERATION));
        assert!(
            pair[1][shared..].starts_with(&format!("I should run step {}.\n</think>\n\n", k + 1))
        );
    }
    // Everything before the generation prompt is held whole at every step:
    // the reasoning of an earlier turn, once written, is never rewritten
    // inside the chain (no user message arrives in it).
    for pair in sent.windows(2) {
        let body = &pair[0][..pair[0].len() - GENERATION.len()];
        assert!(pair[1].starts_with(body));
    }
    println!(
        "measured: prompt lengths with reasoning sent back {:?}; shared with the next prompt {:?}; without reasoning {:?}, shared whole",
        sent.iter().map(String::len).collect::<Vec<_>>(),
        sent.windows(2)
            .map(|p| common_prefix(&p[0], &p[1]))
            .collect::<Vec<_>>(),
        none.iter().map(String::len).collect::<Vec<_>>(),
    );
}

/// The other half: a history whose reasoning was dropped (what `om-loop`
/// sent before this packet) against the prompt the server would have had to
/// build to continue its own output. Under this template the two differ
/// inside the reasoning block of every assistant turn of the chain, so a
/// server that wrote reasoning there cannot reuse what it generated.
#[test]
fn a_dropped_reasoning_text_changes_every_assistant_turn_of_the_chain() {
    let sent = prompts(|k| Some(format!("I should run step {k}.")));
    let dropped = prompts(|_| None);
    // Request 1 has no assistant turn yet: the same prompt.
    assert_eq!(sent[0], dropped[0]);
    for k in 1..4 {
        let shared = common_prefix(&sent[k], &dropped[k]);
        // They part inside the first assistant turn's reasoning block,
        // which is where request 1's prompt ended.
        assert_eq!(shared, sent[0].len() - 11, "request {}", k + 1);
    }
}
