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

use super::code::{CodeSeam, SeamClass, SymbolFact};
use crate::digest::sha256;
use crate::ir::harness::{Ended, RefusalKind};
use crate::ir::harness_loop::bus::{Signal, Trigger};
use crate::ir::harness_loop::{
    ArgFault, ArgValue, AttemptFault, CallArgs, CallRefusal, GraphFault, LibraryAnswer,
    LibraryFault, LoopPlan, MemoryAnswer, MemoryOp, Message, ModelReply, NativeCall, NoteKind,
    NoticeRole, ParamDecl, ParamType, PathFault, SchemaWhy, ToolOffer, ToolTarget,
    MAX_WORKSPACE_FILE_BYTES,
};
use crate::ir::harness_loop::{CodeFault, MAX_SYMBOL_READ_BYTES};
use crate::ir::work_plan::WorkForm;
use om_ir::digest::{hex, Digest32};

fn lossy(bytes: &[u8]) -> String {
    format!("{:?}", String::from_utf8_lossy(bytes))
}

/// The first way the arguments break the declared schema, or `Ok`. Supplied
/// arguments are checked first, in name order, then required parameters in
/// declaration order. The refusal names the field, or for a value inside a
/// list or an object its path (`points[2].x`, packet HAR-OFFER) (C24 b). The
/// check is [`crate::ir::tool_args::check_arguments`], the one a plan's defaults
/// pass too.
pub(crate) fn check_schema(
    offer: &ToolOffer,
    values: &[(Vec<u8>, ArgValue)],
) -> Result<(), (Vec<u8>, SchemaWhy)> {
    crate::ir::tool_args::check_arguments(&offer.params, values)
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
        SchemaWhy::NotListed => "not one of its listed values",
        SchemaWhy::TooFew => "a list with fewer items than its least",
        SchemaWhy::TooMany => "a list or object with more items than its most",
        SchemaWhy::TooDeep => "an object nested deeper than its limit",
        SchemaWhy::NumberForm => {
            "a number longer than 64 bytes or with an exponent of more than six digits"
        }
    }
}

/// The type a tool declares at `path`: a parameter's, or that of a member
/// (`box.h`) or an item (`points[1]`) inside it, as [`check_schema`] writes
/// the path.
fn type_at<'p>(params: &'p [ParamDecl], path: &[u8]) -> Option<&'p ParamType> {
    params.iter().find_map(|p| {
        let mut rest = path.strip_prefix(&p.name[..])?;
        let mut ty = &p.ty;
        while let (Some(b'['), ParamType::Array { items, .. }) = (rest.first(), ty) {
            rest = &rest[rest.iter().position(|b| *b == b']')? + 1..];
            ty = items;
        }
        match (rest.first(), ty) {
            (None, _) => Some(ty),
            (Some(b'.'), ParamType::Object { props }) => type_at(props, &rest[1..]),
            _ => None,
        }
    })
}

/// [`why_text`], and what the tool declares there.
fn wanted_text(offer: &ToolOffer, field: &[u8], why: SchemaWhy) -> String {
    let names = |params: &[ParamDecl]| {
        let names: Vec<String> = params.iter().map(|p| lossy(&p.name)).collect();
        names.join(", ")
    };
    let wanted = match type_at(&offer.params, field) {
        Some(ParamType::Str { max_bytes }) => format!("a string of at most {max_bytes} bytes"),
        Some(ParamType::Int { lo, hi }) => format!("a whole number from {lo} to {hi}"),
        Some(ParamType::Bool) => "true or false".to_string(),
        Some(ParamType::Number { min, max }) => {
            let bound = |word, b: &Option<Vec<u8>>| match b {
                Some(b) => format!(" {word} {}", String::from_utf8_lossy(b)),
                None => String::new(),
            };
            format!("a number{}{}", bound("from", min), bound("to", max))
        }
        Some(ParamType::StrEnum { values }) => {
            let shown: Vec<String> = values.iter().take(16).map(|v| lossy(v)).collect();
            format!("one of its listed texts ({})", shown.join(", "))
        }
        Some(ParamType::IntEnum { values }) => {
            let shown: Vec<String> = values.iter().take(16).map(i64::to_string).collect();
            format!("one of its listed whole numbers ({})", shown.join(", "))
        }
        Some(ParamType::Array {
            min_items,
            max_items,
            ..
        }) => format!("a list of {min_items} to {max_items} items"),
        Some(ParamType::Object { props }) => format!("an object with {}", names(props)),
        Some(ParamType::UncheckedObject) => "an object".to_string(),
        None if why == SchemaWhy::Unknown && !field.contains(&b'.') => {
            return format!("{}; it takes {}", why_text(why), names(&offer.params))
        }
        None => return why_text(why).to_string(),
    };
    format!("{}; it must be {wanted}", why_text(why))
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
    format!("refused: tool arguments were not valid ({})", fault.says())
}

/// Packet KIT-3: for each call of a reply, whether it passes its type under
/// a policy of typed calls: the refusal of one that does not, and what did
/// not fit, for the model. It reads the plan and the reply only, so the loop,
/// a replay and [`super::sitrep`] say the same of one call. Every call passes
/// under any other policy.
pub(crate) fn misfits(plan: &LoopPlan, reply: &ModelReply) -> Vec<Option<(CallRefusal, String)>> {
    let typed = plan.parts().policy.typed_calls;
    let one = |native| match (typed, reply.truncated) {
        (false, _) => None,
        (true, true) => Some((
            CallRefusal::ReplyTruncated,
            truncated_call_text().to_string(),
        )),
        (true, false) => misfit(plan, native),
    };
    reply.calls.iter().map(one).collect()
}

fn misfit(plan: &LoopPlan, native: &NativeCall) -> Option<(CallRefusal, String)> {
    let name = quoted(&native.call.name[..cut_at(&native.call.name, SHOWN_NAME_BYTES)]);
    // The name of a call that left its form may not have been read.
    if let CallArgs::Malformed(fault @ ArgFault::NotInForm) = native.args {
        return Some((CallRefusal::ArgsMalformed(fault), fault.says().to_string()));
    }
    let Some((_, decl)) = plan.tool(&native.call.name) else {
        let text = format!("{name} is not a tool you have");
        return Some((CallRefusal::UnknownTool, text));
    };
    let values = match &native.args {
        CallArgs::Malformed(fault) => {
            let text = format!("{name}: {}", fault.says());
            return Some((CallRefusal::ArgsMalformed(*fault), text));
        }
        CallArgs::Parsed { values, .. } => values,
    };
    let schema = |field: &[u8], why, says: &str| {
        let shown = lossy(&field[..cut_at(field, SHOWN_NAME_BYTES)]);
        let field = sha256(field);
        Some((
            CallRefusal::Schema { field, why },
            format!("{name}: {shown}: {says}"),
        ))
    };
    // A plan's own reading names the member, what it must be and what it
    // was; the schema's is what every other tool has.
    let work = match decl.target {
        ToolTarget::Work { form, .. } => Some(form),
        _ => None,
    };
    if work != Some(WorkForm::Sent) {
        if let Err((field, why)) = check_schema(&decl.offer, values) {
            return schema(&field, why, &wanted_text(&decl.offer, &field, why));
        }
    }
    if matches!(decl.target, ToolTarget::Propose) && plan.parts().policy.plan_first.is_some() {
        let plan_vals: Vec<_> = values
            .iter()
            .filter(|(k, _)| matches!(k.as_slice(), b"order" | b"scope" | b"solutions"))
            .cloned()
            .collect();
        match crate::ir::work_plan::WorkPlan::from_args(&plan_vals) {
            Ok(wp) => {
                if let Ok(crate::ir::work_plan::Class::Look) = wp.check() {
                    return schema(
                        b"solutions",
                        SchemaWhy::NotListed,
                        "a proposed plan must change files (look plans run directly through work)",
                    );
                }
            }
            Err(m) => return schema(m.path.as_bytes(), m.why, &m.says),
        }
    }
    let m = work?.call_bytes(values).err()?;
    schema(m.path.as_bytes(), m.why, &m.says)
}

/// Packet KIT-3: the notice that ends a reply with calls that did not pass
/// their types.
pub(crate) fn untyped_text(misfits: &[String]) -> String {
    let mut text = String::from("Not run: ");
    if misfits.len() == 1 {
        text.push_str("a call did not typecheck.");
    } else {
        text.push_str(&format!("{} calls did not typecheck.", misfits.len()));
    }
    for m in misfits {
        text.push_str("\n- ");
        text.push_str(m);
    }
    text.push_str(if misfits.len() == 1 {
        "\nIt did not run, so it has no output to use or describe, and it is not kept in this conversation. Send the whole call again with this fixed."
    } else {
        "\nThey did not run, so they have no output to use or describe, and they are not kept in this conversation. Send each whole call again with this fixed."
    });
    text
}

/// Packet HAR-ARGS: most bytes of a held call's arguments shown in its
/// tool result. The whole text is in the stored reply, named by the digest
/// the result states.
pub(crate) const HELD_ARGUMENT_BYTES: usize = 512;

/// Packet HAR-NOTICE: most bytes of a tool name the model gave that
/// harness-written text of a prefix-stable plan (version 9) shows: the
/// longest name a plan may offer (`MAX_NAME_BYTES`), so a name the plan
/// offers is always shown whole. A longer name is cut at a character
/// boundary and its length stated. The edge's own bound on a name or call
/// id is `MAX_CALL_ID_BYTES` (256): a reply with a longer one has no
/// encoding and is refused at intake.
pub(crate) const SHOWN_NAME_BYTES: usize = crate::ir::harness_loop::MAX_NAME_BYTES;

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

/// The length of `bytes` cut to at most `bound`, backed off to a character
/// boundary when the bytes are UTF-8; bytes that are not UTF-8 are cut where
/// the bound falls (and shown lossily by [`quoted`]).
fn cut_at(bytes: &[u8], bound: usize) -> usize {
    let mut cut = bytes.len().min(bound);
    if let Ok(text) = std::str::from_utf8(bytes) {
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
    }
    cut
}

/// Packet HAR-NOTICE: a tool name the model gave, as harness-written text of
/// a prefix-stable plan shows it: [`quoted`], at most [`SHOWN_NAME_BYTES`]
/// of it, and when cut, the cut and the whole length.
pub(crate) fn name_text(name: &[u8]) -> String {
    let cut = cut_at(name, SHOWN_NAME_BYTES);
    if cut == name.len() {
        quoted(name)
    } else {
        format!(
            "{} (first {cut} of {} bytes)",
            quoted(&name[..cut]),
            name.len()
        )
    }
}

/// Packets HAR-ARGS and HAR-NOTICE: the tool result of a call whose
/// arguments the edge could not read, under a prefix-stable plan. The call
/// stays native in its assistant message with its arguments replaced by
/// `{}`; this text says so on its first line, one bracketed line that
/// states the arguments' exact length, whether they were UTF-8, their
/// SHA-256 and at most [`HELD_ARGUMENT_BYTES`] of them, cut at a character
/// boundary and quoted by [`quoted`]. The refusal, as the loop words it,
/// follows on the next line. Neither the call's id nor its name is in it:
/// the native call beside it carries both.
pub(crate) fn held_result_text(arguments: &[u8], refusal: &str) -> String {
    let cut = cut_at(arguments, HELD_ARGUMENT_BYTES);
    let utf8 = if std::str::from_utf8(arguments).is_ok() {
        "yes"
    } else {
        "no"
    };
    format!(
        "[harness: this call's arguments could not be read, so the history shows them as {{}}; arguments_len={}, arguments_utf8={utf8}, arguments_sha256={}, shown_bytes={cut}, arguments_head={}]\n{refusal}",
        arguments.len(),
        crate::digest::sha256(arguments),
        quoted(&arguments[..cut]),
    )
}

/// Packet HAR-NOTICE: the word of a notice role in a rider line.
fn notice_word(role: NoticeRole) -> String {
    match role {
        NoticeRole::TimeWarning => "time_warning".to_string(),
        NoticeRole::TimeUp => "time_up".to_string(),
        NoticeRole::Schedule(i) => format!("schedule {i}"),
        NoticeRole::IdleContinue => "idle_continue".to_string(),
        NoticeRole::RepeatWarning => "repeat_warning".to_string(),
        NoticeRole::Truncated => "truncated".to_string(),
        NoticeRole::Archived(i) => format!("archived {i}"),
        NoticeRole::Reset(i) => format!("reset {i}"),
        NoticeRole::Pinned(i) => format!("pinned {i}"),
        NoticeRole::Nudge(i) => format!("nudge {i}"),
        NoticeRole::Redesign(i) => format!("redesign {i}"),
        NoticeRole::Answer(i) => format!("answer {i}"),
        NoticeRole::Untyped => "untyped".to_string(),
        NoticeRole::Core => "core".to_string(),
    }
}

/// Packet HAR-NOTICE: the line a notice adds when it rides at the end of a
/// tool result of `before` bytes, under a prefix-stable plan. A line break,
/// then one bracketed line: the notice's role, the length of the result
/// above it (so a line inside the result that imitates this one is told
/// apart by its place), and the notice's text quoted by [`quoted`].
pub(crate) fn rider_text(role: NoticeRole, before: usize, text: &[u8]) -> String {
    format!(
        "\n[harness notice: {}; after the {before} bytes of this tool result above; text={}]",
        notice_word(role),
        quoted(text)
    )
}

/// Packet HAR-LIVE: the repeat notice under a live policy. One sentence of
/// fact: which call, how many times it was made in the run, how many times
/// in a row it returned the same result, and that result's SHA-256 (the
/// digest of the text the model was shown). It gives no instruction: a
/// repeat the task asked for is not a fault, and what to do next is the
/// model's to decide.
pub(crate) fn repeat_fact_text(name: &[u8], made: u32, same: u32, result: &Digest32) -> String {
    format!(
        "Notice: the call {} with the same arguments has been made {made} times in this run; the last {same} of them returned the same result (result_sha256={result}).",
        name_text(name)
    )
}

/// Packet HAR-NOTICE: [`unknown_tool_text`] under a prefix-stable plan, the
/// name shown by [`name_text`].
pub(crate) fn unknown_tool_name_text(name: &[u8]) -> String {
    format!(
        "refused: no tool of this name is offered in this run (tool={})",
        name_text(name)
    )
}

/// Packet HAR-LATE: a call of a tool the plan offers only from a later
/// user turn, made while the model answered user turn `current` (0 is
/// none yet).
pub(crate) fn not_yet_offered_text(name: &[u8], from_turn: u32, current: u32) -> String {
    format!(
        "refused: this tool is offered from user turn {from_turn}, and this is user turn {}; it is not in this request's tool list and nothing ran (tool={})",
        current.max(1),
        name_text(name)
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
pub(crate) fn ran_text(
    ended: Ended,
    output: &[u8],
    wall_millis: u64,
    output_bound: u64,
    cut_by_run: Option<u64>,
) -> String {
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
        Ended::TimedOut => match cut_by_run {
            Some(run_wall) => format!(
                "error: the call was stopped at the run's time limit (run_wall_millis={run_wall})"
            ),
            None => format!("error: the call timed out (wall_millis={wall_millis})"),
        },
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

/// The most pinned entries the core view shows (C65: the last 20).
pub const CORE_VIEW_ENTRIES: usize = 20;
/// The most bytes of an entry's text the core view shows (C65: 120).
pub const CORE_VIEW_TEXT_BYTES: usize = 120;

/// The core view (C65, packet PIN-1): the newest [`CORE_VIEW_ENTRIES`]
/// pinned entries, newest last, one per line as `m<id> <text>` with the
/// text cut on a character boundary and its line breaks shown as spaces.
/// `None` when nothing is pinned, so a run that pins nothing is the build
/// before's.
pub fn core_view(core: &[([u8; 16], Vec<u8>)]) -> Option<Vec<u8>> {
    if core.is_empty() {
        return None;
    }
    let shown = &core[core.len().saturating_sub(CORE_VIEW_ENTRIES)..];
    let mut out =
        String::from("[core memory] Entries you pinned with memory_commit(pin=true), newest last:");
    for (entry, text) in shown {
        let text = String::from_utf8_lossy(text);
        let mut cut = text.len().min(CORE_VIEW_TEXT_BYTES);
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        let id: String = entry[..6].iter().map(|b| format!("{b:02x}")).collect();
        let line = text[..cut].replace(['\n', '\r'], " ");
        let more = if cut < text.len() { " ..." } else { "" };
        out.push_str(&format!("\nm{id} {line}{more}"));
    }
    if core.len() > shown.len() {
        out.push_str(&format!(
            "\n({} older pinned entries are not shown; memory_recall finds them.)",
            core.len() - shown.len()
        ));
    }
    Some(out.into_bytes())
}

/// The pointer notice that takes the place of an archived span (packet
/// PH-1). The plan's wording first (C12 b), then typed facts only: the
/// archive's number, how many messages it holds, the names of the tools
/// called in it (in order, each once, at most 16) and how to recall one.
/// Nothing in it is a summary of what the span said. Under a prefix-stable
/// plan (`bounded`, packet HAR-NOTICE) each name is shown by [`name_text`];
/// otherwise as it was, lossily and whole.
pub(crate) fn pointer_text(
    wording: &[u8],
    recall_tool: &[u8],
    index: u32,
    span: &[Message],
    bounded: bool,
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
        .map(|n| {
            if bounded {
                name_text(n)
            } else {
                String::from_utf8_lossy(n).into_owned()
            }
        })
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
        Message::Assistant {
            text,
            calls,
            reasoning,
        } => {
            if let Some(reasoning) = reasoning {
                // Packet HAR-LIVE: the reasoning the endpoint returned with
                // the reply comes first, as it did in the reply.
                out.extend_from_slice(b"[assistant reasoning] ");
                out.extend_from_slice(reasoning);
                out.extend_from_slice(b"\n");
            }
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

/// The library answered (packet LIB-PORT). Built from the typed answer
/// only; nothing in it is read from a clock. Answers the text and how many
/// hits it lists.
///
/// ```text
/// library: hits=N (answer sha256=D, bound=B bytes)
/// [1 source="S" date_read="YYYY-MM-DD" receipt=R]
/// the hit's text
/// [2 source="S" date_read="YYYY-MM-DD" receipt=R text_bytes=L cut]
/// the head of a text that did not fit
/// [omitted: K of N hits beyond the byte bound]
/// ```
///
/// The text is never longer than `bound` bytes (the plan's
/// `max_shown_bytes`, at least 256, which the first line and the last
/// always fit in). Hits are listed whole, in the library's order, while
/// they fit; the first that does not is listed with the head of its text,
/// cut at a character boundary, when at least one byte of it fits, and the
/// rest are counted on the last line. Source and date are shown quoted
/// ([`quoted`]): they are the library's bytes, not the harness's words.
pub(crate) fn library_text(
    answer: &LibraryAnswer,
    digest: &Digest32,
    bound: usize,
) -> (String, u32) {
    let n = answer.hits.len();
    let mut out = format!("library: hits={n} (answer sha256={digest}, bound={bound} bytes)");
    let foot = |left: usize| format!("\n[omitted: {left} of {n} hits beyond the byte bound]");
    let mut shown = 0usize;
    for (at, hit) in answer.hits.iter().enumerate() {
        let label = format!(
            "\n[{} source={} date_read={} receipt={}",
            at + 1,
            quoted(&hit.source),
            quoted(&hit.date_read),
            hit.receipt
        );
        // The last line is needed unless this hit is the last and fits
        // whole.
        let after = if at + 1 == n { 0 } else { foot(n).len() };
        if out.len() + label.len() + 2 + hit.text.len() + after <= bound {
            out.push_str(&label);
            out.push_str("]\n");
            out.push_str(&String::from_utf8_lossy(&hit.text));
            shown += 1;
            continue;
        }
        let cut_label = format!("{label} text_bytes={} cut]\n", hit.text.len());
        let used = out.len() + cut_label.len() + foot(n).len();
        let cut = cut_at(&hit.text, bound.saturating_sub(used));
        if cut > 0 {
            out.push_str(&cut_label);
            out.push_str(&String::from_utf8_lossy(&hit.text[..cut]));
            shown += 1;
        }
        break;
    }
    if shown < n {
        out.push_str(&foot(n - shown));
    }
    (out, shown as u32)
}

/// The library gave no usable answer (packet LIB-PORT). The port's words
/// are a fault, not here: the text is fixed for each kind.
pub(crate) fn library_failed_text(fault: LibraryFault) -> String {
    let why = match fault {
        LibraryFault::Unreachable => "it could not be reached",
        LibraryFault::TlsRefused => "the connection's TLS rule refused it",
        LibraryFault::Refused => "it answered an error status",
        LibraryFault::BadReply => "its reply was not one the harness can read",
        LibraryFault::NotAsked => {
            return format!(
                "error: the library was not asked: the query is not one it takes ({}). Nothing was sent.",
                fault.word()
            )
        }
    };
    format!(
        "error: the library gave no answer: {why} ({}). The query was asked once and is not retried by the harness.",
        fault.word()
    )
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

/// A symbol read or a seam walk refused (packet CODE-4): the hole, named.
pub(crate) fn code_refused_text(path: &[u8], name: &[u8], fault: &CodeFault) -> String {
    let why = match fault {
        CodeFault::NoSuchFile => "the code graph was not built from this file".to_string(),
        CodeFault::FileLevelOnly => "the code graph holds this file at file level only (it has no symbols there); read it with the file read tool".to_string(),
        CodeFault::NoSuchSymbol => "the file holds no symbol of that name; a name is the in-file path, as Type, Type::method or <impl Type>::method".to_string(),
        CodeFault::Ambiguous { definitions } => format!("the name has {definitions} definitions in the file; read the file by lines"),
        CodeFault::Stale { key, .. } => format!("the workspace's file (key sha256={key}) is not the one the code graph was built from"),
        CodeFault::OutOfSlice => "the symbol is outside this run's slice: read only its interior and boundary symbols and paths".to_string(),
        CodeFault::TooLarge { bytes } => format!("the symbol is {bytes} bytes, longer than {MAX_SYMBOL_READ_BYTES}; read the file by lines"),
        CodeFault::File(f) => return format!(
            "refused: no symbol {}::{}: {}",
            String::from_utf8_lossy(path),
            String::from_utf8_lossy(name),
            path_refused_text(path, f)
                .strip_prefix("refused: ")
                .unwrap_or("the workspace refused the file")
        ),
    };
    format!(
        "refused: no symbol {}::{}: {why}",
        String::from_utf8_lossy(path),
        String::from_utf8_lossy(name)
    )
}

/// A symbol read answered (packet CODE-4): a header naming the symbol, its
/// byte span, the file's key, the code graph and the symbol's digests, then
/// the symbol's bytes.
pub(crate) fn symbol_text(
    path: &[u8],
    name: &[u8],
    fact: &SymbolFact,
    graph: &Digest32,
    content: &Digest32,
    text: &str,
) -> String {
    format!(
        "symbol {}::{} bytes {}..{} (key sha256={}, graph sha256={graph}, surface sha256={}, body sha256={}, content sha256={content})\n{text}",
        String::from_utf8_lossy(path),
        String::from_utf8_lossy(name),
        fact.start,
        fact.end,
        fact.file_key,
        fact.surface,
        fact.body,
    )
}

/// A seam walk answered (packet CODE-4): a header with the counts, then
/// one line per listed seam in the graph's order.
pub(crate) fn seams_text(
    path: &[u8],
    name: &[u8],
    graph: &Digest32,
    seams: u32,
    listed: &[CodeSeam],
) -> String {
    let mut out = format!(
        "seams of {}::{} (graph sha256={graph}): {seams} seams, {} listed",
        String::from_utf8_lossy(path),
        String::from_utf8_lossy(name),
        listed.len()
    );
    if (listed.len() as u64) < u64::from(seams) {
        out.push_str("; the rest are over this plan's bound or in excluded paths");
    }
    out.push('\n');
    for class in SeamClass::ALL {
        let n = listed.iter().filter(|s| s.class == class).count();
        out.push_str(&format!("{} {n}\n", class.name()));
    }
    for seam in listed {
        let within = match &seam.within {
            Some(w) => format!(" in {}", String::from_utf8_lossy(w)),
            None => String::new(),
        };
        out.push_str(&format!(
            "{} {}:{}{within}: {}\n",
            class_word(seam.class),
            String::from_utf8_lossy(&seam.path),
            seam.line,
            seam.why
        ));
    }
    out
}

fn class_word(class: SeamClass) -> &'static str {
    match class {
        SeamClass::Hard => "HARD",
        SeamClass::Soft => "SOFT",
        SeamClass::Use => "USE",
        SeamClass::Abi => "ABI",
        SeamClass::File => "FILE",
    }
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

// ------------------------------------------------- packet COORD-1

/// Why redesign `number` began, built from its trigger only (the chain's
/// `Redesign` entry): the one notice the model is shown for it.
pub(crate) fn redesign_text(number: u32, trigger: &Trigger, propose_tool: &[u8]) -> String {
    let why = match trigger {
        Trigger::StallLimit { stalled } => format!(
            "{stalled} attempts at the gate stalled (no movement and nothing new learned), which is the plan's stall limit"
        ),
        Trigger::SameApproach { refusals } => format!(
            "{refusals} attempts were refused as the same approach as an earlier one since the last redesign"
        ),
        Trigger::Ordered { order } => format!(
            "the coordinator ordered it after a nudge (order message sha256={order})"
        ),
        Trigger::PlanDue { prior } => format!(
            "a change plan is due (prior={})",
            prior.word()
        ),
    };
    format!(
        "Redesign {number}: {why}. Build, process and tool calls, memory commits, finish and yield are refused until the coordinator answers; reading and thinking tools stay open. Propose a new approach with {} (why, approach, and optionally ask_kind and ask_text).",
        String::from_utf8_lossy(propose_tool)
    )
}

/// A nudge taken in from the bus: the signal's word and the
/// coordinator's text, quoted. It is information, not an order.
pub(crate) fn nudge_text(signal: Signal, text: &[u8]) -> String {
    if signal == Signal::Seat {
        return format!("Nudge from a person on the run's seat: {}", quoted(text));
    }
    format!(
        "Nudge from the coordinator (signal {}): {}",
        signal.word(),
        quoted(text)
    )
}

/// The amend text of the answer to the proposal of redesign `number`.
pub(crate) fn answer_text(number: u32, text: &[u8]) -> String {
    format!(
        "The coordinator approved the proposal of redesign {number} with an amendment: {}",
        quoted(text)
    )
}

/// A call refused while a redesign is due or its proposal awaits its
/// answer.
pub(crate) fn redesign_due_text(number: u32, sent: bool, propose_tool: &[u8]) -> String {
    if sent {
        format!(
            "refused: redesign {number} is in progress and its proposal awaits the coordinator's answer; nothing ran"
        )
    } else {
        format!(
            "refused: redesign {number} is due; nothing ran. Read and think, then propose a new approach with {}",
            String::from_utf8_lossy(propose_tool)
        )
    }
}

/// A proposal whose approach is an earlier proposal's.
pub(crate) fn same_proposal_text(earlier: &Digest32) -> String {
    format!(
        "refused: this approach is the approach of an earlier proposal (message sha256={earlier}); nothing was sent. Propose a different approach."
    )
}

/// A propose call with no redesign due, or after the proposal was sent.
pub(crate) fn proposal_not_due_text() -> &'static str {
    "refused: no redesign is due, or its proposal was already sent; nothing was sent"
}

/// PLAN-1: refusal text for `CallRefusal::NotGranted`.
pub(crate) fn not_granted_text(approved_waiting: bool, last_passed: bool) -> &'static str {
    match (approved_waiting, last_passed) {
        (true, _) => "refused (not granted): an approved plan awaits execution via run_plan; nothing ran",
        (false, true) => "refused (not granted): only look plans, reading, thinking, finish, or a new proposal are open; nothing ran",
        (false, false) => "refused (not granted): change plans must be proposed and approved before running via run_plan; nothing ran",
    }
}

/// A proposal built, stored and sent.
pub(crate) fn proposed_text(number: u32, message: &Digest32, seq: u32) -> String {
    format!(
        "ok: the proposal of redesign {number} was sent to the coordinator (message sha256={message}, seq={seq}); the run waits for its answer before the next turn"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packet HAR-LIVE: a recalled assistant message shows the reasoning it
    /// carried, first and under its own mark, and one without reasoning is
    /// shown as it always was.
    #[test]
    fn a_recalled_assistant_message_shows_its_reasoning_first() {
        let message = |reasoning: Option<&[u8]>| Message::Assistant {
            text: b"said".to_vec(),
            calls: vec![crate::ir::harness_loop::CallRef {
                id: b"c1".to_vec(),
                name: b"echo".to_vec(),
                raw_arguments: b"{}".to_vec(),
            }],
            reasoning: reasoning.map(<[u8]>::to_vec),
        };
        assert_eq!(
            recall_bytes(&message(None)),
            b"[assistant] said\n[call id=c1 name=echo] {}"
        );
        assert_eq!(
            recall_bytes(&message(Some(b"why"))),
            b"[assistant reasoning] why\n[assistant] said\n[call id=c1 name=echo] {}"
        );
        assert_eq!(
            recall_bytes(&message(Some(b""))),
            b"[assistant reasoning] \n[assistant] said\n[call id=c1 name=echo] {}"
        );
    }

    /// Packet HAR-NOTICE: a name is shown whole up to 64 bytes, and cut at
    /// a character boundary past that, with its length.
    #[test]
    fn a_name_is_quoted_and_cut_at_64_bytes() {
        assert_eq!(name_text(b"echo"), "\"echo\"");
        let at = "n".repeat(SHOWN_NAME_BYTES);
        assert_eq!(name_text(at.as_bytes()), format!("\"{at}\""));
        let over = format!("{at}m");
        assert_eq!(
            name_text(over.as_bytes()),
            format!("\"{at}\" (first 64 of 65 bytes)")
        );
        let wide = format!("{}\u{20ac}", "n".repeat(62));
        assert_eq!(
            name_text(wide.as_bytes()),
            format!("\"{}\" (first 62 of 65 bytes)", "n".repeat(62))
        );
        assert_eq!(name_text(b"a\nb\xff"), "\"a\\nb\u{fffd}\"");
    }

    /// Packet HAR-NOTICE: the archive pointer of a prefix-stable plan quotes
    /// and bounds each name; the plan of before shows them as it did.
    #[test]
    fn the_pointer_bounds_its_names_only_when_asked() {
        let long = "t".repeat(200);
        let span = vec![Message::Assistant {
            text: Vec::new(),
            calls: vec![crate::ir::harness_loop::CallRef {
                id: b"c".to_vec(),
                name: long.clone().into_bytes(),
                raw_arguments: b"{}".to_vec(),
            }],
            reasoning: None,
        }];
        let before = String::from_utf8(pointer_text(b"w", b"recall", 1, &span, false)).unwrap();
        assert!(
            before.contains(&format!("tools_called=[{long}]")),
            "{before}"
        );
        let now = String::from_utf8(pointer_text(b"w", b"recall", 1, &span, true)).unwrap();
        assert!(
            now.contains(&format!(
                "tools_called=[\"{}\" (first 64 of 200 bytes)]",
                "t".repeat(64)
            )),
            "{now}"
        );
    }

    /// Packet HAR-NOTICE: a rider is a line break and one bracketed line
    /// with the role, the bytes above it and the text quoted.
    #[test]
    fn a_rider_is_one_line_after_a_break() {
        let r = rider_text(NoticeRole::Schedule(2), 17, b"a\nb \"c\"");
        assert_eq!(
            r,
            "\n[harness notice: schedule 2; after the 17 bytes of this tool result above; text=\"a\\nb \\\"c\\\"\"]"
        );
        assert_eq!(r.matches('\n').count(), 1);
    }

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
    /// Packet LIB-PORT: the library's shown text is held to every byte
    /// bound a plan may carry. At the bound that is exactly the whole
    /// text's length every hit is shown whole; one byte under it the text
    /// still fits and says what it left out; and at no bound is the text
    /// longer than the bound, the line of what was left out included.
    #[test]
    fn the_library_text_fits_every_bound_and_is_whole_at_its_own_length() {
        use crate::ir::harness_loop::{LibraryAnswer, LibraryItem};
        let hit = |n: u8, text: &str| LibraryItem {
            source: format!("https://example.org/{n}").into_bytes(),
            date_read: b"2026-11-02".to_vec(),
            receipt: Digest32([n; 32]),
            text: text.as_bytes().to_vec(),
        };
        let answer = LibraryAnswer {
            library: Digest32([7; 32]),
            raw: Digest32([8; 32]),
            hits: vec![
                hit(1, "a short finding"),
                hit(2, &"the second finding is longer. ".repeat(6)),
                hit(3, "the third"),
            ],
        };
        let digest = Digest32([9; 32]);
        // The whole text's length is found at a bound of the same number
        // of digits, so the header is the same.
        let (whole, n) = library_text(&answer, &digest, 9999);
        assert_eq!(n, 3);
        assert!(
            !whole.contains("omitted") && !whole.contains(" cut]"),
            "{whole}"
        );
        let full = whole.len() - 1; // "bound=999" is one digit shorter
        assert!((300..1000).contains(&full), "{full}");
        let (exact, n) = library_text(&answer, &digest, full);
        assert_eq!((exact.len(), n), (full, 3), "{exact}");
        assert!(
            !exact.contains("omitted") && !exact.contains(" cut]"),
            "{exact}"
        );
        let (under, n) = library_text(&answer, &digest, full - 1);
        assert!(under.len() < full, "{under}");
        assert!(n < 3 || under.contains(" cut]"), "{under}");
        for bound in 256..=full + 2 {
            let (text, shown) = library_text(&answer, &digest, bound);
            assert!(
                text.len() <= bound,
                "bound {bound}: {} bytes: {text}",
                text.len()
            );
            assert!(shown <= 3, "bound {bound}");
            let left = 3 - shown;
            assert_eq!(
                text.ends_with(&format!(
                    "\n[omitted: {left} of 3 hits beyond the byte bound]"
                )),
                left > 0,
                "bound {bound}: {text}"
            );
            for at in 1..=3u32 {
                assert_eq!(
                    text.contains(&format!("\n[{at} source=")),
                    at <= shown,
                    "bound {bound}: {text}"
                );
            }
        }
    }
}
