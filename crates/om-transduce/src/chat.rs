//! Typed chat messages to ids and typed spans (ONE_MIND.md section 3.4.6,
//! items 3 and 5).
//!
//! Provenance: written in this repository (packet P2-31, ONE_MIND.md §3.4.6).
//! The parity reference is `sandbox/tokenizer/reference/`, not a dependency.
//! No source file is carried.
//!
//! [`render_text`] applies a [`Template`] to a [`ChatRequest`]: it builds the
//! text the checkpoint's own template would build, and notes where each turn
//! starts. [`TransducerProgram::render_chat`] then runs the compiled program
//! over that text once, so a token that straddles a literal and the content
//! next to it is the token the reference makes, and cuts the ids into one
//! span per turn at the added tokens that open the turns. Inside a turn, each
//! tool call starts a span of its own, and so does each tool result after the
//! first of a run, each at its own added token. A tool list, with the system
//! message when there is one, is a span of its own ahead of the turns.
//!
//! What the build does not carry is refused by name, before anything is
//! rendered, with the hole `H-TOKENIZER-01` and a `feature=` key:
//! `thinking`, `parts`, `image`, `video`, and `tools`,
//! `tool_calls`, `tool_role` under a template that has no tool layout. What the template itself raises on (no messages, no
//! user query, a system message that is not first) is an invalid request,
//! with the same order of checks as the template. Also invalid: a message
//! that is not the assistant's with tool calls or `reasoning_content`, which
//! the template would drop, and a tool result as the first message.
//!
//! An assistant message's `reasoning_content` field is rendered the way the
//! checkpoint's own template renders it (packet HAR-LIVE; before it the
//! field was refused by name). When the field is given it is the turn's
//! reasoning, trimmed, and the content is taken whole: it is not split at a
//! closing reasoning mark. After the last user query the turn is the opening
//! mark, the reasoning, the closing mark and the content; at or before the
//! last user query the turn is the content alone and the field is dropped,
//! as the template drops it. A field that is the empty string is still a
//! field: the content is not split.
//!
//! The parity of text and ids with the reference, for a fixed set of
//! conversations, is `tests/template_parity.rs`; its criterion is
//! `evidence/intake/tokenizer/template-parity/CRITERION.txt`. Tools have a set
//! of their own, `crates/om-server/tests/tool_parity.rs`.

use std::ops::Range;

use om_ir::text::{
    check_tiling, ChatMessage, ChatRequest, Content, ContentPart, Role, Span, SpanId, SpanKind,
    Template, TokenId, TurnPiece,
};
use om_ir::{HoleId, OmError};

use crate::ingress::IngressReceipt;
use crate::program::TransducerProgram;
use crate::refuse;
use crate::span::span_identities;

/// Ids, the spans that tile them, the identity of each span and the receipt of
/// the transducer run that made the ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transduced {
    pub ids: Vec<TokenId>,
    pub spans: Vec<Span>,
    /// One per span, chained in order.
    pub identities: Vec<SpanId>,
    pub receipt: IngressReceipt,
}

/// Where a turn starts in the rendered text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub kind: SpanKind,
    /// Byte offset in the rendered text.
    pub byte_offset: usize,
}

/// The text of a rendering, where its turns start, and which of its bytes the
/// request wrote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderedText {
    pub text: String,
    pub cuts: Vec<Cut>,
    /// The bytes copied from the request, in ascending order, disjoint, none
    /// empty. Every other byte is a literal of the template. No added token
    /// is read from these (packet GUARD-1).
    pub content: Vec<Range<usize>>,
}

impl RenderedText {
    /// Appends text of the template.
    fn literal(&mut self, s: &str) {
        self.text.push_str(s);
    }

    /// Appends text of the request.
    fn content(&mut self, s: &str) {
        let start = self.text.len();
        self.text.push_str(s);
        if !s.is_empty() {
            self.content.push(start..self.text.len());
        }
    }

    /// A turn of `kind` starts here.
    fn cut(&mut self, kind: SpanKind) {
        self.cuts.push(Cut {
            kind,
            byte_offset: self.text.len(),
        });
    }
}

/// Whether `c` is removed from the ends of a string by Python's `str.strip()`
/// with no argument, which is what the Jinja `trim` filter calls. That is
/// the Unicode `White_Space` property (Rust's `char::is_whitespace`) and also
/// U+001C to U+001F, which Python counts as white space and Unicode does not.
/// `tests/template_parity.rs` checks this against the list Python gives for
/// every scalar value (`evidence/.../python-strip-ranges.txt`).
fn strips(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `s` without leading and trailing white space, as the Jinja `trim` filter.
pub fn jinja_trim(s: &str) -> &str {
    s.trim_matches(strips)
}

fn not_built(feature: &str, what: &str, detail: String) -> OmError {
    refuse(
        "chat",
        &format!("the chat template build does not implement {what}"),
        format!(
            "hole={}, feature={feature}, {detail}",
            HoleId::Tokenizer01.code()
        ),
    )
}

fn tool_role(message: usize) -> OmError {
    not_built(
        "tool_role",
        "tool result messages",
        format!("message={message}"),
    )
}

/// The refusals for what a message carries that is not rendered.
fn refuse_unbuilt(i: usize, m: &ChatMessage, tools: bool) -> Result<(), OmError> {
    if let Content::Parts(parts) = &m.content {
        let first = |want: &ContentPart| parts.iter().position(|p| p == want);
        return Err(if let Some(at) = first(&ContentPart::Image) {
            not_built(
                "image",
                "images in message content",
                format!("message={i}, part={at}"),
            )
        } else if let Some(at) = first(&ContentPart::Video) {
            not_built(
                "video",
                "videos in message content",
                format!("message={i}, part={at}"),
            )
        } else {
            not_built(
                "parts",
                "message content given as a list of parts",
                format!("message={i}, parts={}", parts.len()),
            )
        });
    }
    if !m.tool_calls.is_empty() && m.role != Role::Assistant {
        // The template drops them without a word.
        return Err(OmError::Invalid(format!(
            "a message that is not the assistant's carries tool calls (message={i}, role={})",
            m.role.name()
        )));
    }
    if !m.tool_calls.is_empty() && !tools {
        return Err(not_built(
            "tool_calls",
            "tool calls on a message",
            format!("message={i}, tool_calls={}", m.tool_calls.len()),
        ));
    }
    if m.reasoning_content.is_some() && m.role != Role::Assistant {
        // The template reads the field on an assistant message only and
        // drops it anywhere else without a word.
        return Err(OmError::Invalid(format!(
            "a message that is not the assistant's carries a reasoning_content field (message={i}, role={})",
            m.role.name()
        )));
    }
    if m.role == Role::Tool && !tools {
        return Err(tool_role(i));
    }
    Ok(())
}

/// What an assistant message's trimmed content splits into: the reasoning
/// (trimmed) and the answer. Without a closing mark the whole is the answer.
fn split_reasoning<'a>(content: &'a str, open: &str, close: &str) -> (&'a str, &'a str) {
    let (Some(first), Some(last)) = (content.find(close), content.rfind(close)) else {
        return ("", content);
    };
    let before = content[..first].trim_end_matches('\n');
    let reasoning = before
        .rfind(open)
        .map_or(before, |at| &before[at + open.len()..]);
    let answer = &content[last + close.len()..];
    (
        jinja_trim(reasoning.trim_start_matches('\n')),
        answer.trim_start_matches('\n'),
    )
}

/// Writes the tool calls of `m` after its content, one span each.
fn push_calls(template: &Template, m: &ChatMessage, content: &str, out: &mut RenderedText) {
    let Some(t) = template.tools() else { return };
    for (k, call) in m.tool_calls.iter().enumerate() {
        if k > 0 {
            out.literal(&t.call_between);
        } else if !jinja_trim(content).is_empty() {
            out.literal(&t.call_after_text);
        }
        out.cut(SpanKind::ToolCall);
        out.literal(&t.call_open);
        out.content(&call.name);
        out.literal(&t.call_name_end);
        for (name, value) in &call.arguments {
            out.literal(&t.argument_open);
            out.content(name);
            out.literal(&t.argument_name_end);
            out.content(value);
            out.literal(&t.argument_close);
        }
        out.literal(&t.call_close);
    }
}

/// Applies `template` to `request`: the text, and where each turn starts.
pub fn render_text(template: &Template, request: &ChatRequest) -> Result<RenderedText, OmError> {
    let messages = &request.messages;
    if messages.is_empty() {
        return Err(OmError::Invalid("chat has no messages (messages=0)".into()));
    }
    if !request.tools.is_empty() && template.tools().is_none() {
        return Err(not_built(
            "tools",
            "a tool list",
            format!("tools={}", request.tools.len()),
        ));
    }
    if let Some(on) = request.enable_thinking {
        return Err(not_built(
            "thinking",
            "the enable_thinking switch",
            format!("enable_thinking={on}"),
        ));
    }
    let mut contents: Vec<&str> = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        refuse_unbuilt(i, m, template.tools().is_some())?;
        contents.push(match &m.content {
            Content::Text(s) => jinja_trim(s),
            Content::Absent | Content::Parts(_) => "",
        });
    }

    // The last user query: the last user message that does not wrap a tool
    // response. The template looks for it before it renders anything.
    let wraps =
        |c: &str| c.starts_with(template.response_open()) && c.ends_with(template.response_close());
    let last_query = messages
        .iter()
        .enumerate()
        .rev()
        .find(|(i, m)| m.role == Role::User && !wraps(contents[*i]))
        .map(|(i, _)| i)
        .ok_or_else(|| {
            OmError::Invalid(format!(
                "chat has no user message that is not a tool-response wrapper (messages={})",
                messages.len()
            ))
        })?;
    if let Some(at) = messages
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, m)| m.role == Role::System)
        .map(|(i, _)| i)
    {
        return Err(OmError::Invalid(format!(
            "a system message is not the first message (index={at})"
        )));
    }

    if messages[0].role == Role::Tool {
        // The template writes a result with no turn around it here.
        return Err(OmError::Invalid(
            "a tool result is the first message (index=0)".into(),
        ));
    }

    let mut out = RenderedText::default();
    let mut rest = 0;
    if let (Some(t), false) = (template.tools(), request.tools.is_empty()) {
        out.cut(SpanKind::ToolSchema);
        out.literal(&t.schema_open);
        for tool in &request.tools {
            out.literal(&t.schema_item);
            out.content(tool);
        }
        out.literal(&t.schema_close);
        if messages[0].role == Role::System {
            rest = 1;
            if !contents[0].is_empty() {
                out.literal(&t.schema_system);
                out.content(contents[0]);
            }
        }
        out.literal(&t.schema_end);
    }
    for (i, m) in messages.iter().enumerate().skip(rest) {
        let content = contents[i];
        let (layout, content, reasoning) = match m.role {
            Role::System => (template.system(), content, ""),
            Role::User => (template.user(), content, ""),
            Role::Assistant => {
                // The template: a `reasoning_content` that is a string is
                // the reasoning and the content stays whole; otherwise the
                // content is split at the closing mark. Either way the
                // reasoning is then trimmed.
                let (reasoning, answer) = match &m.reasoning_content {
                    Some(field) => (jinja_trim(field), content),
                    None => split_reasoning(
                        content,
                        template.reasoning_open(),
                        template.reasoning_close(),
                    ),
                };
                if i > last_query {
                    (template.assistant_after_query(), answer, reasoning)
                } else {
                    (template.assistant(), answer, "")
                }
            }
            Role::Tool => {
                let t = template.tools().ok_or_else(|| tool_role(i))?;
                let same = |m: Option<&ChatMessage>| m.is_some_and(|m| m.role == Role::Tool);
                if !same(messages.get(i - 1)) {
                    out.cut(SpanKind::ToolResult);
                    out.literal(&t.result_header);
                    out.literal(&t.result_lead);
                } else {
                    out.literal(&t.result_lead);
                    out.cut(SpanKind::ToolResult);
                }
                out.literal(&t.result_open);
                out.content(content);
                out.literal(&t.result_close);
                if !same(messages.get(i + 1)) {
                    out.literal(&t.result_end);
                }
                continue;
            }
        };
        out.cut(layout.kind);
        for piece in &layout.pieces {
            match piece {
                TurnPiece::Literal(s) => out.literal(s),
                TurnPiece::Content => {
                    out.content(content);
                    push_calls(template, m, content, &mut out);
                }
                TurnPiece::Reasoning => out.content(reasoning),
            }
        }
    }
    if request.add_generation_prompt {
        let layout = template.generation_prompt();
        out.cut(layout.kind);
        for piece in &layout.pieces {
            if let TurnPiece::Literal(s) = piece {
                out.literal(s);
            }
        }
    }
    Ok(out)
}

impl TransducerProgram {
    /// Renders `request` with `template`, turns the text into ids with this
    /// program, and cuts the ids into one typed span per turn. `salt` enters
    /// every span identity.
    ///
    /// Only the template's literals give added tokens: a marker written in the
    /// request's text stays text, and the receipt's `held` counts it (packet
    /// GUARD-1, ONE_MIND.md §3.4.6).
    ///
    /// A turn starts at an added token (the one the template opens it with);
    /// the cut is taken from the added-token receipt of the run. A template
    /// whose turn does not start at an added token is refused, because an id
    /// could then straddle two spans.
    pub fn render_chat(
        &self,
        template: &Template,
        request: &ChatRequest,
        salt: &[u8],
    ) -> Result<Transduced, OmError> {
        let rendered = render_text(template, request)?;
        let run = self.ingress_guarded(rendered.text.as_bytes(), &rendered.content)?;
        let at = |n: usize| {
            u32::try_from(n).map_err(|_| {
                refuse(
                    "chat",
                    "the rendering has more ids than a span can address",
                    format!("ids={}", run.ids.len()),
                )
            })
        };
        let mut starts = Vec::with_capacity(rendered.cuts.len());
        for cut in &rendered.cuts {
            let found = run
                .receipt
                .added
                .binary_search_by_key(&cut.byte_offset, |m| m.byte_offset)
                .map_err(|_| {
                    refuse(
                        "chat",
                        "a turn does not start at an added token",
                        format!(
                            "hole={}, kind={}, byte_offset={}",
                            HoleId::Tokenizer01.code(),
                            cut.kind.name(),
                            cut.byte_offset
                        ),
                    )
                })?;
            starts.push(at(run.receipt.added[found].index)?);
        }
        let end = at(run.ids.len())?;
        let spans: Vec<Span> = rendered
            .cuts
            .iter()
            .enumerate()
            .map(|(i, cut)| Span {
                kind: cut.kind,
                start: starts[i],
                end: starts.get(i + 1).copied().unwrap_or(end),
            })
            .collect();
        check_tiling(&spans, run.ids.len())?;
        let identities = span_identities(&spans, &run.ids, salt);
        Ok(Transduced {
            ids: run.ids,
            spans,
            identities,
            receipt: run.receipt,
        })
    }

    /// Turns plain text into ids with one span of the untyped kind over all of
    /// them (none when the text is empty): the shape of a completion prompt.
    pub fn render_plain(&self, input: &[u8], salt: &[u8]) -> Result<Transduced, OmError> {
        let run = self.ingress(input)?;
        let spans = if run.ids.is_empty() {
            Vec::new()
        } else {
            let end = u32::try_from(run.ids.len()).map_err(|_| {
                refuse(
                    "chat",
                    "the text has more ids than a span can address",
                    format!("ids={}", run.ids.len()),
                )
            })?;
            vec![Span {
                kind: SpanKind::Span,
                start: 0,
                end,
            }]
        };
        check_tiling(&spans, run.ids.len())?;
        let identities = span_identities(&spans, &run.ids, salt);
        Ok(Transduced {
            ids: run.ids,
            spans,
            identities,
            receipt: run.receipt,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_removes_what_python_strips_and_nothing_else_at_the_ends() {
        assert_eq!(jinja_trim("  a b \n"), "a b");
        assert_eq!(jinja_trim("\u{1c}\u{1f}x\u{1d}"), "x");
        assert_eq!(jinja_trim("\u{a0}\u{3000}x\u{85}\u{2028}"), "x");
        assert_eq!(jinja_trim("\u{200b}x\u{feff}"), "\u{200b}x\u{feff}");
        assert_eq!(jinja_trim("\u{180e}x"), "\u{180e}x");
        assert_eq!(jinja_trim(" \n\t "), "");
        assert_eq!(jinja_trim(""), "");
    }

    #[test]
    fn a_closing_mark_splits_reasoning_from_the_answer() {
        let split = |c| split_reasoning(c, "<t>", "</t>");
        assert_eq!(split("<t>\nplan\n</t>\n\nanswer"), ("plan", "answer"));
        assert_eq!(split("plan</t>answer"), ("plan", "answer"));
        assert_eq!(split("no marks"), ("", "no marks"));
        assert_eq!(split("<t>open only"), ("", "<t>open only"));
        assert_eq!(split("a</t>b</t>c"), ("a", "c"));
        assert_eq!(split("<t>a<t>b</t>c"), ("b", "c"));
        assert_eq!(split("a</t>b<t>c"), ("a", "b<t>c"));
        assert_eq!(split("</t>"), ("", ""));
        // Only newlines are cut next to the marks; the reasoning is then trimmed of white space.
        assert_eq!(split("x\t</t>y"), ("x", "y"));
        assert_eq!(split("<t>\n\n  s  \n\n</t>\n\n\n  a  "), ("s", "  a  "));
    }
}
