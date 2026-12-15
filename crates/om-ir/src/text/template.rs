//! The typed chat template (ONE_MIND.md section 3.4.6, item 3).
//!
//! Provenance: written in this repository (packet P2-31, ONE_MIND.md §3.4.6
//! items 3 and 5). No source file is carried.
//!
//! A chat template is a program in a string. Inside the boundary it is this:
//! for each kind of turn, a layout of literal text and slots, and the span
//! kind the turn opens, plus the few marks the template's rules read. The edge
//! (`om-discover`) builds one of these in code for each template text it
//! recognises by digest (Q15); nothing here interprets a template language.
//!
//! The renderer in `om-transduce` applies the rules, which are the rules of
//! the one template this build knows, and are stated here so that a second
//! template that differs in them can be told apart and refused:
//!
//! - the [`TurnPiece::Content`] slot is the message's text with white space
//!   removed from both ends, as Python's `str.strip()` removes it (the Jinja
//!   `trim` filter);
//! - an assistant message is split at the closing reasoning mark: what is
//!   before the first one, after the last opening mark that precedes it and
//!   with newlines trimmed, is the reasoning; what is after the last closing
//!   mark, without its leading newlines, is the content;
//! - a turn after the last user query that is not a tool-response wrapper
//!   uses the layout that has a reasoning slot; the others do not;
//! - a user message whose trimmed text starts with the response opening mark
//!   and ends with the response closing mark is a tool-response wrapper and is
//!   not a user query.
//!
//! Literal text, not ids: a token can straddle the end of a literal and the
//! start of what follows it, so the literals are tokenized together with the
//! content, by the compiled program, and the cuts between spans are found
//! from the transducer's own added-token receipt. A cut that is not at an
//! added token is refused by the renderer.

use crate::error::OmError;
use crate::text::span::SpanKind;

/// One piece of a turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnPiece {
    /// Text copied as it is.
    Literal(String),
    /// The message's content.
    Content,
    /// The message's reasoning, split from its content.
    Reasoning,
}

/// The layout of one kind of turn and the span it opens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnLayout {
    pub kind: SpanKind,
    pub pieces: Vec<TurnPiece>,
}

impl TurnLayout {
    fn count(&self, piece: &TurnPiece) -> usize {
        self.pieces
            .iter()
            .filter(|p| std::mem::discriminant(*p) == std::mem::discriminant(piece))
            .count()
    }
}

/// What the edge hands to [`Template::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateParts {
    /// SHA-256 of the template text this value stands for.
    pub source_digest: [u8; 32],
    pub system: TurnLayout,
    pub user: TurnLayout,
    /// An assistant turn that is not after the last user query: no reasoning.
    pub assistant: TurnLayout,
    /// An assistant turn after the last user query: with its reasoning slot.
    pub assistant_after_query: TurnLayout,
    /// The header that asks for the next assistant turn.
    pub generation_prompt: TurnLayout,
    pub reasoning_open: String,
    pub reasoning_close: String,
    pub response_open: String,
    pub response_close: String,
}

/// The typed form of one chat template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    parts: TemplateParts,
}

fn refuse(what: &str, detail: String) -> OmError {
    OmError::Refused(format!("template: {what} ({detail})"))
}

fn check_layout(
    name: &str,
    l: &TurnLayout,
    contents: usize,
    reasonings: usize,
) -> Result<(), OmError> {
    match l.pieces.first() {
        Some(TurnPiece::Literal(s)) if !s.is_empty() => {}
        _ => {
            return Err(refuse(
                "a turn layout must start with literal text, where its span starts",
                format!("layout={name}"),
            ))
        }
    }
    for p in &l.pieces {
        if matches!(p, TurnPiece::Literal(s) if s.is_empty()) {
            return Err(refuse(
                "a turn layout has an empty literal",
                format!("layout={name}"),
            ));
        }
    }
    let got = (l.count(&TurnPiece::Content), l.count(&TurnPiece::Reasoning));
    if got != (contents, reasonings) {
        return Err(refuse(
            "a turn layout has the wrong slots",
            format!(
                "layout={name}, content_slots={}, reasoning_slots={}, wanted_content_slots={contents}, wanted_reasoning_slots={reasonings}",
                got.0, got.1
            ),
        ));
    }
    if reasonings == 1 {
        let r = l.pieces.iter().position(|p| *p == TurnPiece::Reasoning);
        let c = l.pieces.iter().position(|p| *p == TurnPiece::Content);
        if r > c {
            return Err(refuse(
                "the reasoning slot must come before the content slot",
                format!("layout={name}"),
            ));
        }
    }
    Ok(())
}

impl Template {
    /// Checks the layouts are well formed and keeps them.
    pub fn new(parts: TemplateParts) -> Result<Self, OmError> {
        check_layout("system", &parts.system, 1, 0)?;
        check_layout("user", &parts.user, 1, 0)?;
        check_layout("assistant", &parts.assistant, 1, 0)?;
        check_layout("assistant_after_query", &parts.assistant_after_query, 1, 1)?;
        check_layout("generation_prompt", &parts.generation_prompt, 0, 0)?;
        for (name, mark) in [
            ("reasoning_open", &parts.reasoning_open),
            ("reasoning_close", &parts.reasoning_close),
            ("response_open", &parts.response_open),
            ("response_close", &parts.response_close),
        ] {
            if mark.is_empty() {
                return Err(refuse("a mark is empty", format!("mark={name}")));
            }
        }
        Ok(Self { parts })
    }

    /// SHA-256 of the template text this value stands for.
    pub fn source_digest(&self) -> &[u8; 32] {
        &self.parts.source_digest
    }

    pub fn system(&self) -> &TurnLayout {
        &self.parts.system
    }

    pub fn user(&self) -> &TurnLayout {
        &self.parts.user
    }

    pub fn assistant(&self) -> &TurnLayout {
        &self.parts.assistant
    }

    pub fn assistant_after_query(&self) -> &TurnLayout {
        &self.parts.assistant_after_query
    }

    pub fn generation_prompt(&self) -> &TurnLayout {
        &self.parts.generation_prompt
    }

    pub fn reasoning_open(&self) -> &str {
        &self.parts.reasoning_open
    }

    pub fn reasoning_close(&self) -> &str {
        &self.parts.reasoning_close
    }

    pub fn response_open(&self) -> &str {
        &self.parts.response_open
    }

    pub fn response_close(&self) -> &str {
        &self.parts.response_close
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(s: &str) -> TurnPiece {
        TurnPiece::Literal(s.into())
    }

    fn layout(kind: SpanKind, pieces: Vec<TurnPiece>) -> TurnLayout {
        TurnLayout { kind, pieces }
    }

    fn parts() -> TemplateParts {
        TemplateParts {
            source_digest: [9; 32],
            system: layout(
                SpanKind::System,
                vec![lit("<s>system\n"), TurnPiece::Content, lit("<e>\n")],
            ),
            user: layout(
                SpanKind::UserTurn,
                vec![lit("<s>user\n"), TurnPiece::Content, lit("<e>\n")],
            ),
            assistant: layout(
                SpanKind::AssistantTurn,
                vec![lit("<s>assistant\n"), TurnPiece::Content, lit("<e>\n")],
            ),
            assistant_after_query: layout(
                SpanKind::AssistantTurn,
                vec![
                    lit("<s>assistant\n<t>\n"),
                    TurnPiece::Reasoning,
                    lit("\n</t>\n\n"),
                    TurnPiece::Content,
                    lit("<e>\n"),
                ],
            ),
            generation_prompt: layout(SpanKind::AssistantTurn, vec![lit("<s>assistant\n")]),
            reasoning_open: "<t>".into(),
            reasoning_close: "</t>".into(),
            response_open: "<r>".into(),
            response_close: "</r>".into(),
        }
    }

    fn refusal(p: TemplateParts) -> String {
        match Template::new(p) {
            Err(OmError::Refused(why)) => why,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_well_formed_template_is_kept_as_given() {
        let t = Template::new(parts()).unwrap();
        assert_eq!(t.source_digest(), &[9; 32]);
        assert_eq!(t.system().kind, SpanKind::System);
        assert_eq!(t.user().kind, SpanKind::UserTurn);
        assert_eq!(t.assistant_after_query().pieces.len(), 5);
        assert_eq!(t.generation_prompt().pieces, vec![lit("<s>assistant\n")]);
        assert_eq!((t.reasoning_open(), t.reasoning_close()), ("<t>", "</t>"));
        assert_eq!((t.response_open(), t.response_close()), ("<r>", "</r>"));
    }

    #[test]
    fn a_layout_that_does_not_start_with_literal_text_is_refused() {
        let mut p = parts();
        p.user.pieces.insert(0, TurnPiece::Content);
        assert_eq!(
            refusal(p),
            "template: a turn layout must start with literal text, where its span starts (layout=user)"
        );
    }

    #[test]
    fn an_empty_literal_is_refused() {
        let mut p = parts();
        p.system.pieces.push(lit(""));
        assert_eq!(
            refusal(p),
            "template: a turn layout has an empty literal (layout=system)"
        );
    }

    #[test]
    fn a_layout_with_two_content_slots_is_refused_with_the_counts() {
        let mut p = parts();
        p.assistant.pieces.push(TurnPiece::Content);
        assert_eq!(
            refusal(p),
            "template: a turn layout has the wrong slots (layout=assistant, content_slots=2, reasoning_slots=0, wanted_content_slots=1, wanted_reasoning_slots=0)"
        );
    }

    #[test]
    fn the_generation_prompt_may_not_have_a_slot() {
        let mut p = parts();
        p.generation_prompt.pieces.push(TurnPiece::Content);
        assert_eq!(
            refusal(p),
            "template: a turn layout has the wrong slots (layout=generation_prompt, content_slots=1, reasoning_slots=0, wanted_content_slots=0, wanted_reasoning_slots=0)"
        );
    }

    #[test]
    fn the_reasoning_slot_must_come_before_the_content_slot() {
        let mut p = parts();
        p.assistant_after_query.pieces = vec![
            lit("<s>"),
            TurnPiece::Content,
            lit("-"),
            TurnPiece::Reasoning,
        ];
        assert_eq!(
            refusal(p),
            "template: the reasoning slot must come before the content slot (layout=assistant_after_query)"
        );
    }

    #[test]
    fn an_empty_mark_is_refused_by_name() {
        let mut p = parts();
        p.response_close = String::new();
        assert_eq!(
            refusal(p),
            "template: a mark is empty (mark=response_close)"
        );
    }
}
