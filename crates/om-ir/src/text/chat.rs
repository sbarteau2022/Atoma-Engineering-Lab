//! A typed chat request: what the edge hands to the renderer
//! (ONE_MIND.md section 3.4.6, item 3).
//!
//! Provenance: written in this repository (packet P2-31, ONE_MIND.md §3.4.6
//! items 3 and 5). No source file is carried.
//!
//! The request carries everything the Qwen3.5 chat template reads, including
//! the things this build does not render (a list of content parts, the thinking
//! switch, and tools under a template with no tool layout). They are carried so that the renderer
//! can refuse each by name; an edge that cannot represent a thing would have
//! to drop it, and a dropped thing is a different prompt.

use crate::error::OmError;

/// The roles the chat template names. A role it does not name is refused when
/// the request is built ([`Role::from_name`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    System,
    User,
    Assistant,
    /// A tool result.
    Tool,
}

impl Role {
    pub const fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }

    /// The role a request names. At the edge only: the name is text there,
    /// and nothing past this call holds it.
    pub fn from_name(name: &str) -> Result<Role, OmError> {
        match name {
            "system" => Ok(Role::System),
            "user" => Ok(Role::User),
            "assistant" => Ok(Role::Assistant),
            "tool" => Ok(Role::Tool),
            other => Err(OmError::Invalid(format!(
                "message role is not one the chat template knows (role={other}, known=system|user|assistant|tool)"
            ))),
        }
    }
}

/// One item of content given as a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    Image,
    Video,
}

/// The content of a message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Content {
    /// Null or missing: the template renders nothing for it.
    Absent,
    Text(String),
    /// A list of parts. Carried so that the renderer refuses it by name.
    Parts(Vec<ContentPart>),
}

/// One tool call an assistant message carries. The edge has already turned each
/// argument into the text the template writes for it, so no JSON is here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    /// Argument name and text, in the order the call gave them.
    pub arguments: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: Content,
    /// The `reasoning_content` field, when the message has one (null and
    /// absent are both `None`). On an assistant message the renderer takes
    /// it as the turn's reasoning, as the chat template does; on any other
    /// message it is an invalid request.
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

impl ChatMessage {
    /// A message of text with nothing else on it.
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            content: Content::Text(text.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    /// Whether the rendering ends with the header of a new assistant turn.
    pub add_generation_prompt: bool,
    /// The tools the request offers, each as the text the template shows for it
    /// (the edge writes that text; the renderer copies it).
    pub tools: Vec<String>,
    /// The `enable_thinking` switch, when the request gives it. Carried so
    /// that the renderer refuses either value by name.
    pub enable_thinking: Option<bool>,
}

impl ChatRequest {
    /// Messages of text and nothing else: no tools, no thinking switch.
    pub fn new(messages: Vec<ChatMessage>, add_generation_prompt: bool) -> Self {
        Self {
            messages,
            add_generation_prompt,
            tools: Vec::new(),
            enable_thinking: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_four_role_names_round_trip() {
        for role in [Role::System, Role::User, Role::Assistant, Role::Tool] {
            assert_eq!(Role::from_name(role.name()), Ok(role));
        }
    }

    #[test]
    fn a_role_the_template_does_not_name_is_refused_with_the_role() {
        assert_eq!(
            Role::from_name("developer"),
            Err(OmError::Invalid(
                "message role is not one the chat template knows (role=developer, known=system|user|assistant|tool)"
                    .into()
            ))
        );
        assert_eq!(
            Role::from_name("User").unwrap_err().to_string(),
            "invalid request: message role is not one the chat template knows (role=User, known=system|user|assistant|tool)"
        );
    }

    #[test]
    fn a_text_message_carries_nothing_but_its_text() {
        let m = ChatMessage::text(Role::User, "hi");
        assert_eq!(m.content, Content::Text("hi".into()));
        assert_eq!((m.reasoning_content, m.tool_calls), (None, vec![]));
        let r = ChatRequest::new(vec![], true);
        assert_eq!(
            (r.tools, r.enable_thinking, r.add_generation_prompt),
            (vec![], None, true)
        );
    }
}
