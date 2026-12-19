//! What the model is shown about a call, and the schema check that decides
//! it. All of it is built from typed facts, never read back from text (C35,
//! D10): the receipt records the type, the model is shown the sentence.
//!
//! Provenance: written in this repository (the agent loop, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the 110 rules of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03, a read of
//! the loop of `sbarteau2022/PLE-Harness` at `8dc2ff0b39`). The rules are
//! carried as a contract; no code of that loop is carried.
//!
//! The sentences are English and fixed here; the wording of notices the loop
//! adds on a schedule is plan data instead (C12 b).

use om_ir::harness::Digest32;
use om_ir::harness::{Ended, RefusalKind};
use om_ir::harness_loop::{
    ArgFault, ArgValue, AttemptFault, GraphFault, MemoryAnswer, MemoryOp, Message, NoteKind,
    ParamType, PathFault, SchemaWhy, ToolOffer, MAX_WORKSPACE_FILE_BYTES,
};

fn lossy(bytes: &[u8]) -> String {
    format!("{:?}", String::from_utf8_lossy(bytes))
}

/// The first way the arguments break the declared schema, or `Ok`. Supplied
/// arguments are checked first, in name order, then required parameters in
/// declaration order. The refusal names the field (C24 b).
pub(crate) fn check_schema(
    offer: &ToolOffer,
    values: &[(Vec<u8>, ArgValue)],
) -> Result<(), (Vec<u8>, SchemaWhy)> {
    for (name, value) in values {
        let Some(param) = offer.params.iter().find(|p| p.name == *name) else {
            return Err((name.clone(), SchemaWhy::Unknown));
        };
        match (&param.ty, value) {
            (ParamType::Str { max_bytes }, ArgValue::Str(s)) => {
                if s.len() > *max_bytes as usize {
                    return Err((name.clone(), SchemaWhy::TooLong));
                }
                if std::str::from_utf8(s).is_err() {
                    return Err((name.clone(), SchemaWhy::NotText));
                }
            }
            (ParamType::Int { lo, hi }, ArgValue::Int(n)) => {
                if n < lo || n > hi {
                    return Err((name.clone(), SchemaWhy::OutOfRange));
                }
            }
            (ParamType::Bool, ArgValue::Bool(_)) => {}
            _ => return Err((name.clone(), SchemaWhy::WrongType)),
        }
    }
    for param in &offer.params {
        if param.required && !values.iter().any(|(n, _)| *n == param.name) {
            return Err((param.name.clone(), SchemaWhy::Missing));
        }
    }
    Ok(())
}

fn why_text(why: SchemaWhy) -> &'static str {
    match why {
        SchemaWhy::Missing => "required and absent",
        SchemaWhy::Unknown => "not a declared parameter",
        SchemaWhy::WrongType => "of the wrong type",
        SchemaWhy::OutOfRange => "outside its range",
        SchemaWhy::TooLong => "longer than its limit",
        SchemaWhy::NotText => "not valid UTF-8",
        SchemaWhy::Empty => "empty, and this record must say something",
    }
}

pub(crate) fn schema_text(tool: &[u8], field: &[u8], why: SchemaWhy) -> String {
    format!(
        "refused: the arguments do not match the declared schema (tool={}, field={}, why={})",
        lossy(tool),
        lossy(field),
        why_text(why)
    )
}

pub(crate) fn malformed_text(fault: ArgFault) -> String {
    let what = match fault {
        ArgFault::NotJson => "the arguments are not one strict JSON document",
        ArgFault::NotObject => "the arguments are JSON but not an object",
        ArgFault::DuplicateName => "the arguments name one member twice",
    };
    format!("refused: tool arguments were not valid ({what})")
}

/// Packet HAR-ARGS: most bytes of a held call's arguments shown in its text
/// form. The whole text is in the stored reply, named by the digest the
/// form states.
pub(crate) const HELD_ARGUMENT_BYTES: usize = 512;

/// `bytes` as one quoted string the model cannot read as framing: invalid
/// UTF-8 becomes U+FFFD, and `\`, `"`, every control character (C0, DEL,
/// C1) and the Unicode line and paragraph separators are escaped as `\n`,
/// `\r`, `\t` or `\u{hex}`. Written here, not with `{:?}`, so the bytes
/// do not move with the toolchain's printable tables.
pub(crate) fn quoted(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0}'..='\u{1f}' | '\u{7f}'..='\u{9f}' | '\u{2028}' | '\u{2029}' => {
                out.push_str(&format!("\\u{{{:x}}}", u32::from(c)));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Packet HAR-ARGS: the text form of held call `number` (from 1, in the
/// reply's order) whose arguments the edge could not read. It names the
/// call, states the arguments' exact length and SHA-256, and shows at most
/// [`HELD_ARGUMENT_BYTES`] of them, cut at a character boundary and quoted
/// by [`quoted`]. One line, opened and closed by the harness's brackets.
pub(crate) fn held_call_text(number: u32, id: &[u8], name: &[u8], arguments: &[u8]) -> String {
    let mut cut = arguments.len().min(HELD_ARGUMENT_BYTES);
    // Back off to a character boundary when the bytes are UTF-8 there; bytes
    // that are not UTF-8 are cut where the bound falls and shown lossily.
    if let Ok(text) = std::str::from_utf8(arguments) {
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
    }
    let utf8 = if std::str::from_utf8(arguments).is_ok() {
        "yes"
    } else {
        "no"
    };
    format!(
        "[harness: held call {number}, not sent as a tool call because its arguments could not be read; tool={}, id={}, arguments_len={}, arguments_utf8={utf8}, arguments_sha256={}, shown_bytes={cut}, arguments_head={}]",
        quoted(name),
        quoted(id),
        arguments.len(),
        crate::digest::sha256(arguments),
        quoted(&arguments[..cut]),
    )
}

/// Packet HAR-ARGS: the notice that follows a reply's tool results for held
/// call `number`: which call, and its refusal as the loop words it.
pub(crate) fn held_refusal_text(number: u32, name: &[u8], refusal: &str) -> String {
    format!(
        "[harness: held call {number} (tool={}) of the reply above] {refusal}",
        quoted(name)
    )
}

pub(crate) fn unknown_tool_text(name: &[u8]) -> String {
    format!(
        "refused: no tool of this name is offered in this run (tool={})",
        lossy(name)
    )
}

pub(crate) fn finish_beside_text() -> &'static str {
    "not finished: finish was called in the same turn as other calls, before their results were \
     seen; nothing in this turn ran. Call finish on its own."
}

pub(crate) fn turn_refused_text() -> &'static str {
    "not run: this turn held a finish beside other calls, so the whole turn was refused before \
     any call ran."
}

/// Packet HAR-TURN: the yield's own refusal when it shares a reply.
pub(crate) fn yield_beside_text() -> &'static str {
    "not yielded: the turn was yielded in the same reply as other calls, before their results \
     were seen; nothing in this reply ran. Yield on its own."
}

/// Packet HAR-TURN: every other call of a reply that held a yield.
pub(crate) fn turn_refused_yield_text() -> &'static str {
    "not run: this reply held a yield beside other calls, so the whole reply was refused before \
     any call ran."
}

/// Packet HAR-TURN: a yield answered with the next user turn, which
/// follows this result as the user's message.
pub(crate) fn yield_delivered_text(yielded: u32, next: u32) -> String {
    format!("yielded user turn {yielded}; user turn {next} follows.")
}

/// Packet HAR-TURN: a yield the source had no turn for.
pub(crate) fn yield_ended_text(yielded: u32) -> String {
    format!("yielded user turn {yielded}; no user turn is left, so the session ends.")
}

/// Packet HAR-TURN: a yield whose source failed.
pub(crate) fn yield_failed_text(yielded: u32) -> String {
    format!("yielded user turn {yielded}; the turn source failed, so the session ends.")
}

pub(crate) fn truncated_call_text() -> &'static str {
    "refused: the reply was cut by the output limit, so this call was not run; its arguments may \
     be incomplete."
}

pub(crate) fn skipped_text(why: &str) -> String {
    format!("not run: {why}")
}

pub(crate) fn budget_text(what: &str) -> String {
    format!("refused: {what}")
}

/// The sentence for a call that an executor answered. `text` is the output as
/// UTF-8; a result that is not text is described, never repaired (F-3).
pub(crate) fn ran_text(ended: Ended, output: &[u8], wall_millis: u64, output_bound: u64) -> String {
    let body = match std::str::from_utf8(output) {
        Ok(t) => t.to_string(),
        Err(e) => format!(
            "error: the result is not valid UTF-8 (len={}, valid_up_to={})",
            output.len(),
            e.valid_up_to()
        ),
    };
    match ended {
        Ended::Exited(code) => format!("exit_code={code}\n{body}"),
        Ended::Signaled => format!("error: the process ended by a signal\n{body}"),
        Ended::TimedOut => format!("error: the call timed out (wall_millis={wall_millis})"),
        Ended::OutputLimit => {
            format!("error: the result passed the output limit (max_output_bytes={output_bound})")
        }
        Ended::ToolReturned => body,
        Ended::ToolFailed => format!("error: the tool reported an error\n{body}"),
    }
}

/// The executor was asked and could not do it. The cause is in
/// [`super::LoopRun::faults`], not here: what the model is shown must be derivable from the
/// chain alone, or replay could not reproduce it.
pub(crate) fn failed_text() -> &'static str {
    "error: the executor could not make the call"
}

pub(crate) fn gated_text(kind: RefusalKind) -> &'static str {
    match kind {
        RefusalKind::NoGrant => "refused: this tool has no capability granted in this run",
        RefusalKind::GrantExhausted => {
            "refused: the capability granted for this tool is used up in this run"
        }
        RefusalKind::ExecutorNotAttached => {
            "refused: no executor is attached that could take this call"
        }
        RefusalKind::ToolNotOffered => "refused: the attached executor does not offer this tool",
        RefusalKind::ExecutorFailed => "error: the executor could not make the call",
    }
}

/// The pointer notice that takes the place of an archived span (packet
/// PH-1). The plan's wording first (C12 b), then typed facts only: the
/// archive's number, how many messages it holds, the names of the tools
/// called in it (in order, each once, at most 16) and how to recall one.
/// Nothing in it is a summary of what the span said.
pub(crate) fn pointer_text(
    wording: &[u8],
    recall_tool: &[u8],
    index: u32,
    span: &[Message],
) -> Vec<u8> {
    let mut names: Vec<&[u8]> = Vec::new();
    for m in span {
        if let Message::Assistant { calls, .. } = m {
            for c in calls {
                if names.len() < 16 && !names.contains(&c.name.as_slice()) {
                    names.push(&c.name);
                }
            }
        }
    }
    let tools = names
        .iter()
        .map(|n| String::from_utf8_lossy(n).into_owned())
        .collect::<Vec<_>>()
        .join(",");
    let mut out = wording.to_vec();
    out.extend_from_slice(
        format!(
            " (archive={index}, messages={}, tools_called=[{tools}]; recall one with {}(archive={index}, message=0..={}))",
            span.len(),
            String::from_utf8_lossy(recall_tool),
            span.len() - 1,
        )
        .as_bytes(),
    );
    out
}

/// One archived message as the model is shown it on recall: its kind and
/// its words exactly as they were in the history.
pub(crate) fn recall_bytes(message: &Message) -> Vec<u8> {
    let mut out = Vec::new();
    match message {
        Message::System(t) => {
            out.extend_from_slice(b"[system] ");
            out.extend_from_slice(t);
        }
        Message::User(t) => {
            out.extend_from_slice(b"[user] ");
            out.extend_from_slice(t);
        }
        Message::Notice { text, .. } => {
            out.extend_from_slice(b"[notice] ");
            out.extend_from_slice(text);
        }
        Message::Assistant { text, calls } => {
            out.extend_from_slice(b"[assistant] ");
            out.extend_from_slice(text);
            for c in calls {
                out.extend_from_slice(b"\n[call id=");
                out.extend_from_slice(&c.id);
                out.extend_from_slice(b" name=");
                out.extend_from_slice(&c.name);
                out.extend_from_slice(b"] ");
                out.extend_from_slice(&c.raw_arguments);
            }
        }
        Message::ToolResult { call_id, text } => {
            out.extend_from_slice(b"[tool_result id=");
            out.extend_from_slice(call_id);
            out.extend_from_slice(b"] ");
            out.extend_from_slice(text);
        }
    }
    out
}

/// The recall text: the message as it was, or a description when its bytes
/// are not text (described, never repaired, F-3).
pub(crate) fn recall_text(message: &Message) -> String {
    let bytes = recall_bytes(message);
    match String::from_utf8(bytes) {
        Ok(t) => t,
        Err(e) => format!(
            "error: the archived message is not valid UTF-8 (len={}, valid_up_to={})",
            e.as_bytes().len(),
            e.utf8_error().valid_up_to()
        ),
    }
}

pub(crate) fn no_archive_text(archive: i64, message: i64, archives: usize) -> String {
    format!(
        "refused: no such archived message in this run (archive={archive}, message={message}, archives={archives})"
    )
}

/// A phased plan refused a call because a record is missing (packet
/// LOOP-2). Names each missing record and the tool that makes it.
pub(crate) fn phase_text(
    tool: &[u8],
    research: bool,
    hypothesis: bool,
    research_tool: &[u8],
    hypothesis_tool: &[u8],
) -> String {
    let mut missing = Vec::new();
    if research {
        missing.push(format!(
            "a research record (call {} first)",
            lossy(research_tool)
        ));
    }
    if hypothesis {
        missing.push(format!(
            "a hypothesis record (call {} first)",
            lossy(hypothesis_tool)
        ));
    }
    format!(
        "refused: this run builds only after it researches and hypothesizes; it holds no {} (tool={})",
        missing.join(" and no "),
        lossy(tool)
    )
}

/// A typed record was kept (packet LOOP-2).
pub(crate) fn noted_text(kind: NoteKind, record: &Digest32, count: usize) -> String {
    let what = match kind {
        NoteKind::Research => "research",
        NoteKind::Hypothesis => "hypothesis",
    };
    format!("ok: {what} record {count} kept (sha256={record})")
}

/// An attempt was refused because its approach is an earlier one's.
pub(crate) fn same_approach_text(earlier: &Digest32, number: u32) -> String {
    format!(
        "refused: this attempt's approach is the approach of attempt {number} at this gate (receipt sha256={earlier}); the gate was not asked. Change what you do before you try again."
    )
}

/// An attempt was refused because it does not say what it answers or what
/// it changes.
pub(crate) fn attempt_unstated_text(fault: AttemptFault, made: usize) -> String {
    let why = match fault {
        AttemptFault::NamesNone => {
            "answers is 0 and an attempt was made before: name the attempt this one answers"
        }
        AttemptFault::NoSuchAttempt => "answers names no attempt made at this gate",
        AttemptFault::NoCause => "cause is empty: say why the answered attempt failed",
        AttemptFault::NoChange => "changes is empty: say what this attempt changes",
    };
    format!("refused: {why} (attempts_made={made}); the gate was not asked")
}

/// The memory answered (packet LOOP-2). Built from the typed answer only.
pub(crate) fn memory_text(answer: &MemoryAnswer) -> String {
    match answer {
        MemoryAnswer::Committed {
            entry,
            content,
            already_present,
        } => format!(
            "ok: committed (entry={}, content sha256={content}, already_present={already_present})",
            hex(entry)
        ),
        MemoryAnswer::Recalled { answer, hits } => {
            let mut out = format!("recalled {} entries (answer sha256={answer})", hits.len());
            for (at, hit) in hits.iter().enumerate() {
                out.push_str(&format!(
                    "\n[{} entry={} receipt={}] {}",
                    at + 1,
                    hex(&hit.entry),
                    hit.receipt,
                    String::from_utf8_lossy(&hit.text)
                ));
            }
            out
        }
    }
}

/// The memory port could not answer. The words are a fault, not here.
pub(crate) fn memory_failed_text(op: MemoryOp) -> &'static str {
    match op {
        MemoryOp::Commit => "error: the memory could not commit",
        MemoryOp::Recall => "error: the memory could not recall",
    }
}

/// A call other than the restate tool while a readback is due (packet
/// CTX-1b).
pub(crate) fn readback_due_text(reset: u32, restate_tool: &[u8]) -> String {
    format!(
        "refused: the context was reset (reset {reset}); the first call must be {} restating the goal, the gate table and the attempts from the situation report",
        String::from_utf8_lossy(restate_tool)
    )
}

/// A restate call with no readback due.
pub(crate) fn readback_not_due_text() -> &'static str {
    "refused: no readback is due; restate only right after a reset"
}

/// A wrong readback, with the comparison's own words.
pub(crate) fn readback_wrong_text(reset: u32, tries: u32, limit: u32, why: &str) -> String {
    format!(
        "refused: the restatement of reset {reset} differs from the record (wrong readback {tries} of {limit} allowed): {why}"
    )
}

/// A matched readback.
pub(crate) fn restated_text(reset: u32, next_step: &Digest32) -> String {
    format!(
        "ok: the readback of reset {reset} matches the record; next step kept (sha256={next_step})"
    )
}

/// A report recall that names no section of a report of this run.
pub(crate) fn no_such_cut_text(why: &str) -> String {
    format!("refused: no such cut section in this run's reports: {why}")
}

/// A file read the loop or the workspace refused (packet CTX-2).
pub(crate) fn path_refused_text(path: &[u8], fault: &PathFault) -> String {
    let why = match fault {
        PathFault::Absolute => "the path is absolute; name a path relative to the workspace root".to_string(),
        PathFault::DotDot => "the path holds a '..' component; name a path inside the workspace".to_string(),
        PathFault::NotCanonical => "the path is empty, too long, not UTF-8, or holds an empty or '.' component, a backslash or a NUL".to_string(),
        PathFault::Escapes => "the path leaves the workspace through a symbolic link".to_string(),
        PathFault::NotAFile => "the path names something that is not a regular file".to_string(),
        PathFault::Missing => "no such file in the workspace".to_string(),
        PathFault::TooLarge => format!("the file is longer than {MAX_WORKSPACE_FILE_BYTES} bytes"),
        PathFault::Unreadable => "the workspace could not read the file".to_string(),
        PathFault::NotText { .. } => "the file is not UTF-8 text".to_string(),
        PathFault::LineRange { lines, .. } => {
            format!("the lines asked are not first..=last within the file's {lines} lines")
        }
        PathFault::Excluded => "the path is excluded from this workspace (a credential, key or version-control path, or one the plan excludes)".to_string(),
        PathFault::SymlinkComponent => "a component of the path is a symbolic link; the workspace reads no path through a link".to_string(),
        PathFault::OutOfSlice => "the path is outside this run's slice: read only its interior and boundary paths".to_string(),
    };
    format!(
        "refused: cannot read {}: {why}",
        String::from_utf8_lossy(path)
    )
}

/// A file read answered (packet CTX-2): a header naming the lines, the
/// file's key and content digest, then the lines.
pub(crate) fn file_text(
    path: &str,
    first: u32,
    last: u32,
    lines: u32,
    key: &Digest32,
    content: &Digest32,
    shown: &str,
) -> String {
    format!(
        "file {path} lines {first}..={last} of {lines} (key sha256={key}, content sha256={content})\n{shown}"
    )
}

/// A graph walk refused (packet CTX-2).
pub(crate) fn graph_refused_text(fault: GraphFault, node: &[u8], link: &[u8]) -> String {
    let why = match fault {
        GraphFault::Malformed => "the node is not a reference as the report prints one (goal, research:N, hypothesis:N, attempt:N, gate:N, call:T.I, file:<64 hex>, memory:<32 hex>, reset:N)".to_string(),
        GraphFault::NoSuchNode => format!("{} is not a node of this run's work graph", String::from_utf8_lossy(node)),
        GraphFault::NoSuchLink => format!(
            "{} is not a link type; the types are answers, judged_by, made_of, read, after, from, recalled_by, dropped, same_path",
            String::from_utf8_lossy(link)
        ),
    };
    format!("refused: no graph walk: {why}")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Keeps the head and the tail of `text` when it is longer than `limit`
/// bytes (C34), cutting only at character boundaries, with a marker that
/// says how much is gone. The whole result is in the store.
pub(crate) fn clip(text: &str, limit: usize, digest_hex: &str) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    let half = limit / 2;
    let mut head = half;
    while !text.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = text.len() - half;
    while !text.is_char_boundary(tail) {
        tail += 1;
    }
    format!(
        "{}\n... [{} bytes truncated; full result sha256={digest_hex}] ...\n{}",
        &text[..head],
        tail - head,
        &text[tail..]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_of_exactly_the_limit_is_kept_whole_and_one_byte_more_is_clipped() {
        let text = "x".repeat(40);
        assert_eq!(clip(&text, 40, "ab"), text);
        let longer = "x".repeat(41);
        let clipped = clip(&longer, 40, "ab");
        assert_ne!(clipped, longer);
        assert!(
            clipped.contains("bytes truncated; full result sha256=ab"),
            "{clipped}"
        );
        // 20 bytes of head, 20 of tail, 1 byte gone.
        assert!(clipped.starts_with(&"x".repeat(20)));
        assert!(clipped.ends_with(&"x".repeat(20)));
        assert!(clipped.contains("[1 bytes truncated"), "{clipped}");
    }

    #[test]
    fn a_clip_never_splits_a_character_and_says_how_much_is_gone() {
        // Three-byte characters: some limit lands inside one for every offset.
        let text = "\u{20ac}".repeat(30);
        for limit in 1..text.len() {
            let clipped = clip(&text, limit, "ab");
            let marker = clipped
                .lines()
                .find(|l| l.contains("bytes truncated"))
                .unwrap_or_else(|| panic!("no marker at limit {limit}: {clipped}"));
            let dropped: usize = marker
                .trim_start_matches("... [")
                .split(' ')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            let kept = clipped.matches('\u{20ac}').count() * 3;
            assert_eq!(kept + dropped, text.len(), "limit {limit}: {clipped}");
        }
    }
}
