//! Typed records of the agent loop (ONE_MIND.md section 3.6, "The agent loop:
//! rulings on the open choices of the loop contract"; contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt`).
//!
//! Plain data and its canonical byte encodings. Nothing in this module hashes
//! (the rest of `om-harness` does), runs a model or touches a clock, and nothing here is
//! JSON: a tool call arrives already decoded by an edge crate into the typed
//! form below, and the argument bytes a tool server is sent travel as opaque
//! bytes the edge produced. A message is a typed span (the closed set of
//! kinds of section 3.4.6, [`SpanKind`]); a loop-owned notice is a span of
//! kind `span` and its role is its salt (ruling of section 3.6).
//!
//! Provenance: ours, written against the 110 rules of the loop contract and
//! the house pattern of [`crate::ir::harness`] (hand-written canonical encoding,
//! magic and version first, no tag 0, refusals of the shape
//! `site: what (key=value, ...)` that name an offset). No code was carried
//! over from the Python loop.
//!
//! # The records
//!
//! - [`LoopPlan`]: everything the run is allowed to be, fixed before it
//!   starts (C85 a, C98 a): the system text and the task, the declared tools
//!   ([`ToolDecl`]), the capability grants tool calls are dispatched under,
//!   the sampling, the one [`LoopBudget`], the retry policy, the scheduled
//!   notices and every wording the loop itself adds (as data, C12 b). Its
//!   digest is in the first entry of the log.
//! - [`ModelRequest`]: messages as typed spans, the tools offered and the
//!   sampling, for one model call. Its encoding is what is hashed and stored.
//! - [`ModelReply`]: the text, the native typed tool calls, the stop reason,
//!   the truncated flag, the token counts as the endpoint reported them and
//!   the raw reply bytes verbatim (C9 b, C59).
//! - [`LoopEntryBody`]: the chain. One kind of body, six kinds of entry:
//!   `Open`, `Input` (a recorded clock and cancel reading), `Intent` (written
//!   before a call that has a side effect), `Turn` (the turn receipt),
//!   `Archive` (one step of the context archive, packet PH-1) and `Close`
//!   (the one typed outcome).
//!
//! # What each constructor checks
//!
//! [`LoopPlan::new`] and [`LoopPlan::decode`] apply the same rules, so a plan
//! that broke one cannot exist: tool names are unique and made of
//! `[A-Za-z0-9_-]`; there is exactly one `finish` tool and it takes at most an
//! optional string `summary`; parameter names are strictly ascending (one plan,
//! one byte string); text is UTF-8; every number is inside its stated range;
//! the capability set obeys the rules of [`CapabilitySet`] and is ascending.
//! [`ModelRequest::encode`] and [`ModelReply::encode`] check their own rules
//! and refuse, so the loop never hashes a record its decoder would refuse.
//!
//! # The canonical encodings
//!
//! Integers are fixed width little-endian. `bytes` is a `u32` length and the
//! bytes. A list is a `u32` count and its elements. A `digest` is 32 raw bytes.
//! A `bool` is one byte, 0x00 or 0x01. Every enum is one tag byte and tag 0 is
//! never used. All of this is the encoding of [`crate::ir::harness`]; the kinds
//! below add their own magic.
//!
//! ```text
//! plan      = "om-loop-plan" (12 bytes)  version:u16 (=1, =2 with an archive policy, =3 with a finish verifier)
//!             system:bytes (<= 1 MiB)  task:bytes (<= 1 MiB)
//!             tool_count:u32 (1 ..= 64)  tool*
//!             sampling  budget  retry
//!             time_warning:bytes  time_up:bytes  idle_continue:bytes
//!             repeat_warning:bytes  truncated:bytes      (each 1 ..= 4096, UTF-8)
//!             notice_count:u32 (<= 16)  (when text:bytes)*
//!             result_clip_bytes:u32 (256 ..= 4 MiB)
//!             capability_count:u32 (<= 256)  capability*  (strictly ascending by tool)
//!             archive (version 2 only)
//!             verifier (version 3 only)
//! archive   = trigger_permille:u16 (1 ..= window_stop_permille)  keep_recent_turns:u32 (1 ..= 1000)
//!             pointer_text:bytes (1 ..= 4096, UTF-8)
//! verifier  = archive_tag  name:bytes (1 ..= 64, [A-Za-z0-9_-])
//! archive_tag = 0x01 none | 0x02 archive
//! tool      = name:bytes (1 ..= 64)  description:bytes (<= 1024, UTF-8)
//!             param_count:u32 (<= 32)  param*  (strictly ascending by name)  target
//! param     = name:bytes (1 ..= 64)  type  description:bytes (<= 512, UTF-8)  required:bool
//!             (required is true for every param of a process tool)
//! type      = 0x01 string max_bytes:u32 (1 ..= 1 MiB)
//!           | 0x02 integer lo:i64 hi:i64 (lo <= hi)  | 0x03 boolean
//! target    = 0x01 finish
//!           | 0x02 tool:(name:digest schema:digest)
//!           | 0x03 process program:bytes (absolute, 1 ..= 4096)
//!             fixed_count:u32 (<= 64) fixed:bytes (<= 4096)*  confinement
//!             max_calls:u32 (1 ..= 1_000_000)  wall_millis:u64 (1 ..= 86_400_000)
//!             max_output_bytes:u64 (1 ..= 1 GiB)
//!           | 0x04 recall (params exactly archive:int, message:int, both required)
//! confinement = 0x01 unconfined | 0x02 deny count:u32 (1 ..= 32) needle:bytes (1 ..= 256)*
//! when      = 0x01 turns_remaining:u32 (>= 1) | 0x02 turns_used_permille:u16 (1 ..= 1000)
//! sampling  = temperature_milli:u16 (<= 2000)  top_p_milli:u16 (1 ..= 1000)
//!             max_output_tokens:u32 (1 ..= 1_048_576)  seed:(0x01 none | 0x02 u64)
//! budget    = max_turns:u32 (1 ..= 100_000)  max_tool_calls:u32 (1 ..= 1_000_000)
//!             tokens:(0x01 unlimited | 0x02 limit:u64 (>= 1))
//!             wall_millis:u64 (1 ..= 86_400_000)  warn_remaining_millis:u64 (< wall)
//!             summary_max_tokens:u32 (1 ..= 1_048_576)
//!             idle_turn_limit:u32 (1 ..= 1000)  repeat_limit:u32 (2 ..= 1000)
//!             model_call_wall_millis:u64 (1 ..= 86_400_000)
//!             window_stop_permille:u16 (1 ..= 1000)
//! retry     = max_attempts:u32 (1 ..= 16)  first_wait_millis:u64  max_wait_millis:u64 (>= first)
//!
//! request   = "om-loop-request" (15 bytes)  version:u16 (=1)
//!             sampling  offer_count:u32 (<= 64)  offer*  message_count:u32 (1 ..= 65536)  message*
//! offer     = name:bytes  description:bytes  param_count:u32  param*
//! message   = 0x01 system text:bytes | 0x02 user text:bytes
//!           | 0x03 notice role text:bytes
//!           | 0x04 assistant text:bytes call_count:u32 (<= 128) (id:bytes name:bytes arguments:bytes)*
//!           | 0x05 tool_result id:bytes text:bytes
//!           | 0x06 assistant with reasoning: the fields of 0x04, then reasoning:bytes (<= 1 MiB)
//! role      = 0x01 time_warning | 0x02 time_up | 0x03 schedule index:u32
//!           | 0x04 idle_continue | 0x05 repeat_warning | 0x06 truncated
//!           | 0x07 archived index:u32 (>= 1) | 0x08 reset index:u32 (>= 1)
//!           | 0x09 pinned index:u32 (>= 1)
//!           | 0x0b nudge index:u32 (>= 1) | 0x0c redesign index:u32 (>= 1)
//!           | 0x0d answer index:u32 (>= 1)   (packet COORD-1; 0x0a stays unused)
//!
//! reply     = "om-loop-reply" (13 bytes)  version:u16 (=1, =2 with a reasoning text)
//!             text:bytes (<= 8 MiB)  call_count:u32 (<= 32)  call*
//!             stop:u8  truncated:bool  prompt_tokens:u32  completion_tokens:u32
//!             raw:bytes (<= 32 MiB)
//!             reasoning:bytes (<= 1 MiB, version 2 only)
//! call      = id:bytes (<= 256)  name:bytes (<= 256)  arguments:bytes (<= 1 MiB)  args
//! args      = 0x01 parsed count:u32 (<= 64) (name:bytes value)* (strictly ascending)  forward:bytes
//!           | 0x02 malformed fault:u8
//! value     = 0x01 string bytes | 0x02 integer i64 | 0x03 boolean bool | 0x04 null
//!           | 0x05 other kind:u8
//! stop      = 0x01 stop | 0x02 tool_calls | 0x03 length | 0x04 filtered | 0x05 other
//!
//! entry     = "om-loop-entry" (13 bytes)  version:u16 (=1)
//!             prev:digest  seq:u64  kind:u8  payload
//! ```
//!
//! Typed parameters (packet HAR-OFFER). A plan of version 13
//! ([`LOOP_PLAN_VERSION_TYPED`]) writes every tool's parameters as `param13`
//! and ends in the typed tail (see `put_typed_tail`); a request that offers
//! one is version 2 and writes its offers' parameters as `param13`; a reply
//! whose arguments hold a value 0x06 to 0x08 is version 3, its reasoning an
//! option at its end. Each is refused without a typed thing in it, and a
//! type or value tag of these productions under an older version is
//! refused at its tag. The checks of [`crate::ir::tool_args`] apply to defaults
//! and arguments.
//!
//! ```text
//! param13   = name:bytes (1 ..= 64)  type13  description:bytes (<= 512, UTF-8)  required:bool
//!             default:(0x01 none | 0x02 value)  format:(0x01 none | 0x02 bytes (1 ..= 64, [A-Za-z0-9_-]))
//!             (format on a string or a string enum only; a default holds its own type)
//! type13    = the three of type
//!           | 0x04 number min:(0x01 none | 0x02 text) max:(0x01 none | 0x02 text)
//!             (text: JSON number grammar, <= 64 bytes, exponent <= 6 digits; min <= max)
//!           | 0x05 string_enum count:u32 (1 ..= 256) value:bytes (<= 1024, UTF-8)*  (distinct, in the order given)
//!           | 0x06 integer_enum count:u32 (1 ..= 256) value:i64*  (distinct, in the order given)
//!           | 0x07 array items:type13  items_description:bytes (<= 512, UTF-8)
//!             min_items:u32  max_items:u32 (1 ..= 4096, min_items <= max_items)
//!           | 0x08 object count:u32 (<= 32) param13* (strictly ascending by name)
//!           | 0x09 unchecked_object
//!             (arrays and objects nest at most 5 deep below a parameter)
//! value     = the five above
//!           | 0x06 number text:bytes (1 ..= 1 MiB, JSON number grammar; the edge writes an i64 as 0x02)
//!           | 0x07 list count:u32 value*  | 0x08 map count:u32 (name:bytes value)* (strictly ascending)
//!             (lists and maps nest at most 64 deep)
//! ```
//!
//! Tools offered from a later user turn (packet HAR-LATE). A plan of
//! version 14 ([`LOOP_PLAN_VERSION_LATER_TOOLS`]) is a version 13 plan's
//! bytes (every parameter as `param13`, then the typed tail, whose turns
//! option is present) followed by `later`, which names at least one tool.
//! Until the user turn a later tool names, no request carries it in its
//! tool list and a call of it is refused with reason `0x16`
//! (`CallRefusal::NotYetOffered`, the turn as a `u32`, at least 2); from
//! the first request of that turn on it is offered as any other tool.
//!
//! ```text
//! later     = count:u32 (1 ..= 64) (name:bytes (<= 64) from_turn:u32)*
//!             (strictly ascending by name; each a declared tool an executor
//!             answers; from_turn in 2 ..= 1024 and, for listed turns, at most
//!             the last listed turn; the plan's history is prefix-stable)
//! ```
//!
//! The research library as a tool (packet LIB-PORT). A plan of version 16
//! ([`LOOP_PLAN_VERSION_LIBRARY`]) is a version 15 plan's layout (every
//! parameter as `param13`, the typed tail, the `later` list as written)
//! with the pin rule written either way, followed by `library`.
//!
//! ```text
//! pin_rule  = 0x01 whole files | 0x02 symbols where the record proves them
//! library   = library:digest (not zero)  host:bytes (1 ..= 300, [A-Za-z0-9.:\[\]-])
//!             max_hits:u32 (1 ..= 64)  max_shown_bytes:u32 (256 ..= 262144)
//! library_answer = "om-loop-library" (15 bytes) version:u16 (=1)
//!             library:digest  raw:digest  hit_count:u32 (<= 64)
//!             (source:bytes (1 ..= 2048, UTF-8)  date_read:bytes (10, UTF-8)
//!              receipt:digest  text:bytes (1 ..= 16384, UTF-8))*
//! ```
//!
//! A session with no finish tool (packet HAR-SUITE-TOOLS). A plan of version
//! 17 ([`LOOP_PLAN_VERSION_NO_FINISH`]) is a version 16 plan's layout with
//! the library as an option, followed by the session end. It declares no
//! finish tool: the run closes when the turn source ends (`TurnsDone`), at
//! a budget, at the wall or at the context stop, and a call of any name the
//! plan does not declare, `finish` included, is refused as an unknown tool.
//!
//! ```text
//! tail17      = typed_tail  later  pin_rule
//!               library:(0x01 none | 0x02 library)  session_end
//! session_end = 0x02 (no finish tool; the turn source's end closes the run)
//!               (the turn policy is present and its turns end with a text
//!               reply; no finish verifier, and so no attempt policy)
//! ```
//!
//! The wall read before a model failure closes the run (packet
//! HAR-WALL-END). A plan of version 18 ([`LOOP_PLAN_VERSION_WALL_END`]) is
//! a version 17 plan's layout followed by the model end. It has a live
//! policy and no finish tool, and under it the loop reads the run control
//! once more ([`InputPoint::BeforeEnd`]) after the model attempt that would
//! close the run `ModelFailed`: a cancel or a spent wall read there ends
//! the turn as any other interrupted turn, and the run closes `Cancelled`
//! or `TimeBudget`.
//!
//! ```text
//! tail18      = tail17  model_end
//! model_end   = 0x02 (the run control is read before a model failure
//!               closes the run; the live policy is present)
//! ```
//!
//! The coordination policy (packet COORD-1, `evidence/review/coord-r22.txt`
//! sections 3.1 to 3.4). A plan of version 19 ([`LOOP_PLAN_VERSION_COORD`])
//! is a version 18 plan's layout with the session end and the model end
//! each written either way, followed by `coord` ([`CoordPolicy`]). It
//! declares exactly one propose tool, which no other plan declares. Only a
//! version 19 chain holds the entry kinds `Redesign`, `Outbox` and `Inbox`,
//! the input point `await_answer`, the notice roles `nudge`, `redesign` and
//! `answer`, the refusals `redesign_due`, `same_proposal` and
//! `proposal_not_due`, the disposition `proposed` and the outcome `halted`.
//!
//! ```text
//! tail19      = typed_tail  later  pin_rule  library:(0x01 none | 0x02 library)
//!               session_end:(0x01 finish | 0x02 at the source)
//!               model_end:(0x01 none | 0x02 reads the run control)  coord
//! ```
//!
//! Version 20 (packet KIT-3, owner's rule 2026-12-24, ONE_MIND.md section
//! 8.4.43) is a plan whose calls are typed ([`RunPolicy::typed_calls`]). A
//! call that names no tool, whose arguments are not one strict JSON object,
//! that misses its tool's declared types, or that ends a truncated reply is
//! no call: it is refused, not run and not counted, the assistant message
//! the history keeps does not hold it, and one `untyped` notice after the
//! results says what did not fit. Only such a plan declares a work tool
//! ([`ToolTarget::Work`]), whose argument is a typed
//! [`WorkPlan`]. The coordination policy is an option here, so a version 20
//! plan is any earlier plan with typed calls.
//!
//! ```text
//! tail20      = typed_tail  later  pin_rule  library:(0x01 none | 0x02 library)
//!               session_end:(0x01 finish | 0x02 at the source)
//!               model_end:(0x01 none | 0x02 reads the run control)
//!               coordination:(0x01 none | 0x02 coord)
//! ```
//!
//! The payloads of the six kinds are stated on [`EntryKind`]. `decode(encode(x))
//! == x` and `encode(decode(b)) == b` for every accepted `b`.
//!
//! Time never enters a decision except through an [`EntryKind::Input`] entry:
//! the loop reads no clock, it is handed readings and each one is recorded
//! (ONE_MIND.md section 3.6, ruling on clocks; contract C36).

use crate::ir::harness::{
    put_bytes, put_dispatch, put_tool, put_u32, read_dispatch, read_tool, refuse, Capability,
    CapabilitySet, Digest32, Dispatch, Ended, GrantUse, Reader, RefusalKind, ToolId,
    MAX_CAPABILITIES, MAX_WALL_MILLIS,
};
use crate::ir::work_plan::{Class, WorkForm, WorkPlan};
use om_ir::text::SpanKind;
use om_ir::OmError;
use std::fmt;

pub mod bus;

/// First bytes of a loop plan encoding.
pub const LOOP_PLAN_MAGIC: &[u8; 12] = b"om-loop-plan";
/// The loop plan encoding version this build writes for a plan with no
/// archive policy (and reads).
pub const LOOP_PLAN_VERSION: u16 = 1;
/// The loop plan encoding version of a plan that carries an archive policy
/// (packet PH-1): version 1 with the `archive` production appended.
pub const LOOP_PLAN_VERSION_ARCHIVE: u16 = 2;
/// The loop plan encoding version of a plan that names a finish verifier
/// (packet PH-2). Version 1 and version 2 bytes are unchanged.
pub const LOOP_PLAN_VERSION_VERIFIER: u16 = 3;
/// The loop plan encoding version of a plan whose [`RunPolicy`] asks
/// anything (packet LOOP-2).
pub const LOOP_PLAN_VERSION_POLICY: u16 = 4;
/// The loop plan encoding version of a plan whose [`RunPolicy`] asks for a
/// reset (packet CTX-1b): version 4 with the `reset` production after the
/// policy. A plan with no reset keeps its version 1 to 4 bytes.
pub const LOOP_PLAN_VERSION_RESET: u16 = 5;
/// The loop plan encoding version of a plan whose [`RunPolicy`] names a
/// workspace or a work graph (packet CTX-2): version 4, then the reset, the
/// workspace and the graph policy, each an option. A plan with neither keeps
/// its version 1 to 5 bytes.
pub const LOOP_PLAN_VERSION_WORK: u16 = 6;
/// The loop plan encoding version of a plan whose workspace carries
/// exclusions or that names a slice (packet CTX-3): version 6, then the
/// exclusion list and the slice. A plan with neither keeps its version 1 to
/// 6 bytes.
pub const LOOP_PLAN_VERSION_SCOPE: u16 = 7;
/// The loop plan encoding version of a plan that takes more than one user
/// turn in one session (packet HAR-TURN): version 7's tail (the version 6
/// tail and the scope, each written even when empty), then the turns
/// production. A plan with no turn policy keeps its version 1 to 7 bytes.
pub const LOOP_PLAN_VERSION_TURNS: u16 = 8;
/// The loop plan encoding version of a plan whose history is prefix-stable
/// (packets HAR-ARGS and HAR-NOTICE, [`RunPolicy::prefix_stable`]): version
/// 8's tail with the turns production as an option (`0x01` none, `0x02`
/// turns). The version itself is the policy: every version 9 plan has it,
/// and no plan of an earlier version does. A plan without the policy keeps
/// its version 1 to 8 bytes.
pub const LOOP_PLAN_VERSION_PREFIX: u16 = 9;
/// The loop plan encoding version of a plan that carries a code policy
/// (packet CODE-4, [`RunPolicy::code`]): version 9's tail, then the `code`
/// production (the code graph's digest, whether C-family files were read to
/// symbols, the seam bound) and, when the plan
/// names a slice, the slice's two symbol rule lists. Every version 10 plan
/// is prefix-stable. A plan without a code policy keeps its version 1 to 9
/// bytes.
pub const LOOP_PLAN_VERSION_CODE: u16 = 10;
/// The loop plan encoding version of a plan that carries a live policy
/// (packet HAR-LIVE, [`RunPolicy::live`]): version 9's tail, then the code
/// policy as an option (`0x01` none, `0x02` the `code` production), then
/// the `live` production (the grace of the summary call, in milliseconds).
/// Every version 11 plan is prefix-stable. A plan without a live policy
/// keeps its version 1 to 10 bytes.
pub const LOOP_PLAN_VERSION_LIVE: u16 = 11;
/// The loop plan encoding version of a plan whose turn policy ends a user
/// turn with a reply that holds no tool call ([`TurnPolicy::text_yields`],
/// packet HAR-YIELD): version 9's tail (the turns production is then
/// always present), then the code policy as an option (`0x01` none,
/// `0x02` the `code` production), the live policy as an option (`0x01`
/// none, `0x02` the summary grace in milliseconds), and the turn end
/// `0x02` (a reply with no tool call yields). Every version 12 plan is
/// prefix-stable and takes more than one user turn; no plan of an earlier
/// version has text yields, and a plan without them keeps its version 1 to
/// 11 bytes.
pub const LOOP_PLAN_VERSION_TEXT_YIELDS: u16 = 12;
/// The loop plan encoding version of a plan that declares a typed parameter
/// ([`ParamDecl::is_typed`], packet HAR-OFFER): a number, an enum, an array,
/// an object, a default or a format. Its tools are read with the typed
/// parameter production (`param13` in the module docs), and its tail
/// states every policy field as an option: the archive and the verifier,
/// the policy, the version 6 and 7 tails as written, the turns, the
/// prefix-stable flag, the code and live policies and the text-yield flag.
/// A version 13 plan with no typed parameter is not one plan's bytes; a
/// plan with none keeps its version 1 to 12 bytes, and an older version
/// that holds a typed parameter is refused at its tag.
pub const LOOP_PLAN_VERSION_TYPED: u16 = 13;
/// The loop plan encoding version of a plan whose turn policy offers a
/// tool only from a later user turn ([`TurnPolicy::later_tools`], packet
/// HAR-LATE): version 13's layout (every tool's parameters as `param13`,
/// typed or not, and the typed tail), then the `later` production, which
/// is not empty. A plan with no later tool keeps its version 1 to 13
/// bytes.
pub const LOOP_PLAN_VERSION_LATER_TOOLS: u16 = 14;
/// The loop plan encoding version of a plan whose resets pin symbols
/// ([`GraphPolicy::symbol_pins`], packet CODE-PIN): version 14's layout
/// with the `later` production as written (empty allowed), then the pin
/// rule `0x02` (symbols where the record proves them). A plan without
/// symbol pins keeps its version 1 to 14 bytes.
pub const LOOP_PLAN_VERSION_SYMBOL_PINS: u16 = 15;
/// The loop plan encoding version of a plan that names a hosted research
/// library ([`RunPolicy::library`], packet LIB-PORT): version 15's layout
/// (every parameter as `param13`, the typed tail, the `later` production
/// as written, empty allowed), then the pin rule as a byte either way
/// (`0x01` whole files, `0x02` symbols), then the `library` production. A
/// plan without a library policy keeps its version 1 to 15 bytes.
pub const LOOP_PLAN_VERSION_LIBRARY: u16 = 16;
/// The loop plan encoding version of a plan that declares no finish tool
/// ([`TurnPolicy::no_finish`], packet HAR-SUITE-TOOLS): version 16's
/// layout (every parameter as `param13`, the typed tail, the `later`
/// production as written, the pin rule as a byte either way), then the
/// library as an option (`0x01` none, `0x02` the `library` production),
/// then the session end `0x02` (the turn source's end closes the run).
/// Every version 17 plan has a turn policy whose turns end with a text
/// reply; no plan of an earlier version is without a finish tool, and a
/// plan with one keeps its version 1 to 16 bytes.
pub const LOOP_PLAN_VERSION_NO_FINISH: u16 = 17;
/// The loop plan encoding version of a plan whose live policy reads the
/// run control before a model failure closes the run
/// ([`LivePolicy::read_before_end`], packet HAR-WALL-END): version 17's
/// layout (the session end included), then the model end `0x02`. Every
/// version 18 plan has a live policy and declares no finish tool; no plan
/// of an earlier version has the reading, and a plan without it keeps its
/// version 1 to 17 bytes.
pub const LOOP_PLAN_VERSION_WALL_END: u16 = 18;
/// The loop plan encoding version of a plan with a coordination policy
/// ([`CoordPolicy`], packet COORD-1, `evidence/review/coord-r22.txt` section
/// 4): version 18's layout with the session end and the model end each
/// written either way, then the coordination policy. Every version 19 plan
/// has a coordination policy and declares one propose tool; no plan of an
/// earlier version has either, and a plan without one keeps its version 1
/// to 18 bytes. Only a chain of a version 19 plan holds a `Redesign`,
/// `Outbox` or `Inbox` entry, an `AwaitAnswer` reading, a nudge, redesign
/// or answer notice, a `Proposed` call, a redesign refusal or a `Halted`
/// close.
pub const LOOP_PLAN_VERSION_COORD: u16 = 19;
/// The loop plan encoding version of a plan whose calls are typed
/// ([`RunPolicy::typed_calls`], packet KIT-3): version 19's layout with the
/// coordination policy as an option (`0x01` none, `0x02` the `coord`
/// production). Every plan that declares a work tool ([`ToolTarget::Work`])
/// is one; a plan without the policy keeps its version 1 to 19 bytes.
pub const LOOP_PLAN_VERSION_TYPED_CALLS: u16 = 20;
/// The loop plan encoding version of a sealed plan ([`RunPolicy::sealed`],
/// packet SEAL): version 20's layout with its calls typed or not
/// (`typed:(0x01 untyped | 0x02 typed)` after the coordination byte). Only
/// a chain of a version 21 plan holds a [`EntryKind::Sealed`] entry.
pub const LOOP_PLAN_VERSION_SEALED: u16 = 21;
/// The loop plan encoding version of a governed plan ([`RunPolicy::governed`],
/// packet GOV): version 21's layout with the seal as an option
/// (`sealed:(0x01 no | 0x02 yes)` after the typed byte). Only a chain of a
/// version 22 plan holds a [`EntryKind::Governed`] entry.
pub const LOOP_PLAN_VERSION_GOVERNED: u16 = 22;
/// The loop plan encoding version of a plan its governor acts on
/// ([`RunPolicy::acting`], packet GOV-ACT): version 22's layout with the
/// digest of the past runs the governor chooses from (not zero) after the
/// sealed byte. Its chain holds one [`EntryKind::Governed`] entry, the [`LoopPoint::Trigger`] of
/// turn 1, whose `proposed` is the trigger that ran.
pub const LOOP_PLAN_VERSION_ACTING: u16 = 23;
/// The loop plan encoding version of a plan with a lean reset
/// ([`RunPolicy::lean_reset`], packet GOV-ACT): version 22's layout with the
/// governed flag and the past runs as options after the sealed byte
/// (`governed:(0x01 no | 0x02 yes) past_runs:(0x01 none | 0x02 digest)`). The version is the rule.
pub const LOOP_PLAN_VERSION_LEAN_RESET: u16 = 24;
/// The loop plan encoding version of a plan that resets earlier where a user
/// turn starts ([`RunPolicy::turn_start_reset`], packet GOV-ACT): version 24's
/// layout with that trigger (`u16`, thousandths of the window) after the past
/// runs.
pub const LOOP_PLAN_VERSION_TURN_START_RESET: u16 = 25;
/// PLAN-1: approval-before-work plan-first policy (`RunPolicy::plan_first`,
/// `ToolTarget::RunPlan`).
pub const LOOP_PLAN_VERSION_PLAN_FIRST: u16 = 26;
/// The session end byte of a version 19 plan that declares a finish tool.
const SESSION_END_FINISH: u8 = 0x01;
/// The model end byte of a version 19 plan that does not read the run
/// control before a model failure closes the run.
const MODEL_END_NONE: u8 = 0x01;
/// The most redesigns a coordination policy may allow in one run.
pub const MAX_REDESIGNS: u32 = 8;
/// The longest word a propose call may give for what it asks.
pub const MAX_ASK_KIND_BYTES: u32 = 16;
/// The one model end byte a version 18 plan carries: the run control is
/// read before a model failure closes the run.
const MODEL_END_READS_CONTROL: u8 = 0x02;
/// The one session end byte a version 17 plan carries: the plan declares
/// no finish tool, and the run closes when the turn source ends.
const SESSION_END_AT_SOURCE: u8 = 0x02;
/// The pin rule byte of a version 16 or 17 plan whose resets pin whole
/// files.
const PIN_RULE_WHOLE: u8 = 0x01;
/// Most hits one library query asks for and one answer holds (packet
/// LIB-PORT).
pub const MAX_LIBRARY_HITS: u32 = 64;
/// The least and the most bytes of result text a library policy may bound
/// one query's answer to.
pub const MIN_LIBRARY_SHOWN_BYTES: u32 = 256;
pub const MAX_LIBRARY_SHOWN_BYTES: u32 = 256 * 1024;
/// Longest library query, in bytes.
pub const MAX_LIBRARY_QUERY_BYTES: usize = 4096;
/// Longest `host:port` a library policy names, in bytes.
pub const MAX_LIBRARY_HOST_BYTES: usize = 300;
/// Longest source of a library hit, in bytes.
pub const MAX_LIBRARY_SOURCE_BYTES: usize = 2048;
/// Longest text of a library hit, in bytes.
pub const MAX_LIBRARY_TEXT_BYTES: usize = 16 * 1024;
/// The bytes of a library hit's date read (`YYYY-MM-DD` as the library
/// holds it).
pub const LIBRARY_DATE_BYTES: usize = 10;
/// The pin rule byte of a version 15 plan: a reset pins the symbols the
/// record proves were read, with the whole file as the floor.
const PIN_RULE_SYMBOLS: u8 = 0x02;
/// Most values of one enum (packet HAR-OFFER).
pub const MAX_ENUM_VALUES: usize = 256;
/// Longest string value of an enum, in bytes.
pub const MAX_ENUM_VALUE_BYTES: usize = 1024;
/// Largest item bound of an array parameter.
pub const MAX_ARRAY_ITEMS: u32 = 4096;
/// Most arrays and objects on the way from a parameter to a value it
/// declares (packet HAR-OFFER): `points` of type array of object of number
/// nests 2. An unchecked object counts as one.
pub const MAX_PARAM_NESTING: usize = 5;
/// Deepest nesting of a list or map argument value a reply or a default may
/// carry: the edge's JSON reader's own bound (`om_json`).
pub const MAX_VALUE_DEPTH: usize = 64;
/// The one turn end byte a version 12 plan carries: a reply with no tool
/// call, not cut by the output limit, yields the user turn.
const TURN_END_TEXT_REPLY: u8 = 0x02;
/// Longest reasoning text of one reply, in bytes (packet HAR-LIVE). A reply
/// with more is refused; none of it is kept.
pub const MAX_REASONING_BYTES: usize = 1 << 20;
/// The least limit a model call is given under a live policy (packet
/// HAR-LIVE), in milliseconds. A call that starts with less time left to
/// the wall than this still gets this much, so the run may pass its wall by
/// at most this before the summary call; a shorter limit would spend an
/// attempt on a call that cannot return.
pub const MIN_MODEL_CALL_MILLIS: u64 = 1_000;
/// Most seams one seam walk lists (packet CODE-4); a code policy's bound
/// is at most this.
pub const MAX_SEAM_LINES: u32 = 4096;
/// Longest symbol one symbol read shows, in bytes (packet CODE-4). A longer
/// one is refused, naming its length: it is read by lines through the file
/// read tool.
pub const MAX_SYMBOL_READ_BYTES: u32 = 262_144;
/// Most definitions of one name in one file a refused symbol read may count:
/// as many as the longest file a run may read ([`MAX_WORKSPACE_FILE_BYTES`])
/// has bytes. Each definition writes the name, at least one byte, at a place
/// of its own, so no such file holds more. The loop refuses a code graph
/// that counts more, and the decoder a record that says more.
pub const MAX_SYMBOL_DEFINITIONS: u32 = MAX_WORKSPACE_FILE_BYTES as u32;
/// Most user turns one session may hold, the task (turn 1) included
/// (packet HAR-TURN).
pub const MAX_USER_TURNS: u32 = 1024;
/// Longest text of one user turn after the first, in bytes (the task's own
/// limit).
pub const MAX_USER_TURN_BYTES: usize = MAX_PLAN_TEXT_BYTES;
/// Deepest walk a graph policy may ask (packet CTX-2).
pub const MAX_GRAPH_DEPTH: u32 = 4;
/// Most wrong readbacks a reset policy may allow.
pub const MAX_READBACK_LIMIT: u32 = 8;
/// The fixed rule that turns a token budget into a byte budget for the
/// situation report (packet CTX-1b): `bytes = tokens * BYTES_PER_TOKEN`. It is
/// a stated rule, not a tokenizer measurement; the request the endpoint
/// measures after a reset is the ground truth, and the reset records both
/// numbers.
pub const REPORT_BYTES_PER_TOKEN: u64 = 4;
/// Most bytes of a restated goal, gate list, attempt list or next step.
pub const MAX_RESTATE_FIELD_BYTES: u32 = 65536;
/// Most build tools a phased plan names.
pub const MAX_BUILD_TOOLS: usize = 64;
/// Largest stall limit of an attempt policy.
pub const MAX_STALL_LIMIT: u32 = 64;
/// Largest recall limit of a named memory.
pub const MAX_RECALL_LIMIT: u32 = 32;
/// First bytes of an archived span encoding (packet PH-1).
pub const SPAN_MAGIC: &[u8; 12] = b"om-loop-span";
/// The archived span encoding version this build writes and reads.
pub const SPAN_VERSION: u16 = 1;
/// First bytes of a model request encoding.
pub const REQUEST_MAGIC: &[u8; 15] = b"om-loop-request";
/// The request encoding version this build writes and reads.
pub const REQUEST_VERSION: u16 = 1;
/// The request encoding version of a request that offers a typed parameter
/// (packet HAR-OFFER): version 1 with every offer's parameters written as
/// `param13`. A request with none keeps its version 1 bytes.
pub const REQUEST_VERSION_TYPED: u16 = 2;
/// First bytes of a model reply encoding.
pub const REPLY_MAGIC: &[u8; 13] = b"om-loop-reply";
/// The reply encoding version of a reply with no reasoning text.
pub const REPLY_VERSION: u16 = 1;
/// The reply encoding version of a reply that carries a reasoning text
/// (packet HAR-LIVE): version 1 with `reasoning:bytes` appended. A reply
/// without one keeps its version 1 bytes.
pub const REPLY_VERSION_REASONING: u16 = 2;
/// The reply encoding version of a reply whose arguments hold a number that
/// is not an `i64`, a list or a map as a value (packet HAR-OFFER, values
/// 0x06 to 0x08), with the reasoning text as an option at its end (`0x01`
/// none, `0x02` the text). A reply with none keeps its version 1 or 2
/// bytes.
pub const REPLY_VERSION_VALUES: u16 = 3;
/// First bytes of a loop entry encoding.
pub const ENTRY_MAGIC: &[u8; 13] = b"om-loop-entry";
/// The entry encoding version this build writes and reads.
pub const ENTRY_VERSION: u16 = 1;

/// Most tools one plan declares.
pub const MAX_TOOLS: usize = 64;
/// Longest tool or parameter name, in bytes.
pub const MAX_NAME_BYTES: usize = 64;
/// Longest tool description, in bytes.
pub const MAX_TOOL_DESCRIPTION_BYTES: usize = 1024;
/// Longest parameter description, in bytes.
pub const MAX_PARAM_DESCRIPTION_BYTES: usize = 512;
/// Most parameters of one tool.
pub const MAX_PARAMS: usize = 32;
/// Longest system text or task, in bytes.
pub const MAX_PLAN_TEXT_BYTES: usize = 1 << 20;
/// Longest loop-owned wording, in bytes.
pub const MAX_WORDING_BYTES: usize = 4096;
/// Most scheduled notices in one plan.
pub const MAX_NOTICES: usize = 16;
/// Smallest and largest result clip, in bytes.
pub const MIN_RESULT_CLIP_BYTES: u32 = 256;
pub const MAX_RESULT_CLIP_BYTES: u32 = 4 << 20;
/// Longest argument of a process tool or a fixed argument, in bytes.
pub const MAX_PROCESS_FIELD_BYTES: usize = 4096;
/// Most fixed arguments of a process tool.
pub const MAX_FIXED_ARGS: usize = 64;
/// Most deny entries of a confinement, and the longest entry.
pub const MAX_DENY_ENTRIES: usize = 32;
pub const MAX_DENY_BYTES: usize = 256;
/// Most output tokens one call may be allowed to produce.
pub const MAX_OUTPUT_TOKENS: u32 = 1 << 20;
/// Most turns, and most tool calls, a budget may allow.
pub const MAX_TURNS: u32 = 100_000;
pub const MAX_TOOL_CALLS: u32 = 1_000_000;
/// Most attempts of one model call.
pub const MAX_ATTEMPTS: u32 = 16;

/// Most messages in one request.
pub const MAX_MESSAGES: usize = 65_536;
/// Longest message text, in bytes.
pub const MAX_MESSAGE_BYTES: usize = 8 << 20;
/// Most calls a reply may carry.
pub const MAX_REPLY_CALLS: usize = 32;
/// Most calls an assistant message in a request may carry.
pub const MAX_MESSAGE_CALLS: usize = 128;
/// Longest call id or call name, in bytes.
pub const MAX_CALL_ID_BYTES: usize = 256;
/// Longest raw argument text of one call, in bytes.
pub const MAX_CALL_ARGUMENT_BYTES: usize = 1 << 20;
/// Most parsed arguments of one call.
pub const MAX_ARGUMENTS: usize = 64;
/// Longest raw reply, in bytes.
pub const MAX_RAW_REPLY_BYTES: usize = 32 << 20;

/// Longest workspace file a read may take, in bytes (packet CTX-2).
pub const MAX_WORKSPACE_FILE_BYTES: u64 = 4 << 20;
/// Longest workspace path, in bytes.
pub const MAX_WORKSPACE_PATH_BYTES: usize = 4096;
/// Most file keys one `Handed` entry may name, handed and cut together.
pub const MAX_HANDED_FILES: usize = 4096;
/// Most rules of one kind one slice may hold (packet CTX-3).
pub const MAX_SLICE_RULES: usize = 4096;
/// Most exclusions one workspace may carry (packet CTX-3).
pub const MAX_EXCLUSIONS: usize = 256;
/// Longest component name, prefix or suffix an exclusion may hold.
pub const MAX_EXCLUSION_NAME_BYTES: usize = 255;

/// Most failed model attempts one turn receipt records.
pub const MAX_RECORDED_FAILURES: usize = 16;
/// Most call records one turn receipt holds.
pub const MAX_TURN_CALLS: usize = MAX_REPLY_CALLS;

// ------------------------------------------------------------------ helpers

fn site_refuse(what: &str, detail: impl fmt::Display) -> OmError {
    refuse("harness.loop", what, detail)
}

/// Whether `name` is a plain name: 1 to [`MAX_NAME_BYTES`] bytes of ASCII
/// letters, digits, `_` and `-`. The one rule for the names of tools, agents,
/// workspaces and tasks, some of which name folders.
pub fn valid_name(name: &[u8]) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && name
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

fn shown(bytes: &[u8]) -> String {
    format!("{:?}", String::from_utf8_lossy(bytes))
}

fn is_utf8(bytes: &[u8]) -> bool {
    std::str::from_utf8(bytes).is_ok()
}

fn put_u8(out: &mut Vec<u8>, byte: u8) {
    out.push(byte);
}

fn put_bool(out: &mut Vec<u8>, flag: bool) {
    out.push(u8::from(flag));
}

fn put_digest(out: &mut Vec<u8>, digest: &Digest32) {
    out.extend_from_slice(&digest.0);
}

trait ReaderExt {
    fn i64_(&mut self, field: &str) -> Result<i64, OmError>;
    fn bool_(&mut self, field: &str) -> Result<bool, OmError>;
    fn count(&mut self, field: &str, max: usize) -> Result<usize, OmError>;
    fn text(&mut self, field: &'static str, min: usize, max: usize) -> Result<Vec<u8>, OmError>;
    fn tag(&mut self, field: &str) -> Result<(usize, u8), OmError>;
}

impl ReaderExt for Reader<'_> {
    fn i64_(&mut self, field: &str) -> Result<i64, OmError> {
        let b = self.take(8, field)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(i64::from_le_bytes(a))
    }

    fn bool_(&mut self, field: &str) -> Result<bool, OmError> {
        let at = self.at();
        match self.u8(field)? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(self.refuse_at(
                at,
                &format!("a {field} flag is neither 0 nor 1"),
                format!("byte={other:#04x}"),
            )),
        }
    }

    /// A list count of at most `max`, checked before anything is read.
    fn count(&mut self, field: &str, max: usize) -> Result<usize, OmError> {
        let at = self.at();
        let n = self.u32(field)? as usize;
        if n > max {
            return Err(self.refuse_at(
                at,
                &format!("more {field} than the limit"),
                format!("count={n}, max={max}"),
            ));
        }
        Ok(n)
    }

    /// A `bytes` field of `min ..= max` bytes.
    fn text(&mut self, field: &'static str, min: usize, max: usize) -> Result<Vec<u8>, OmError> {
        let at = self.at();
        let len = self.u32(field)? as usize;
        if len > max || len < min {
            return Err(self.refuse_at(
                at,
                &format!("a {field} field is outside its length range"),
                format!("len={len}, min={min}, max={max}"),
            ));
        }
        Ok(self.take(len, field)?.to_vec())
    }

    fn tag(&mut self, field: &str) -> Result<(usize, u8), OmError> {
        let at = self.at();
        Ok((at, self.u8(field)?))
    }
}

fn need_utf8(r: &Reader<'_>, at: usize, field: &str, bytes: &[u8]) -> Result<(), OmError> {
    match std::str::from_utf8(bytes) {
        Ok(_) => Ok(()),
        Err(e) => Err(r.refuse_at(
            at,
            &format!("a {field} field is not UTF-8"),
            format!("valid_up_to={}", e.valid_up_to()),
        )),
    }
}

// ----------------------------------------------------- tools and parameters

/// The type of one tool parameter. A closed set: an edge that meets a schema
/// it cannot state in these terms refuses the tool by name instead of
/// widening what the loop accepts.
///
/// `Str`, `Int` and `Bool` are the types of every plan of version 1 to 12.
/// The rest (packet HAR-OFFER) make a plan version 13
/// ([`LOOP_PLAN_VERSION_TYPED`]); [`crate::ir::tool_args::check_value`] is the
/// one check of a value against any of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamType {
    /// A string of at most `max_bytes` bytes.
    Str {
        max_bytes: u32,
    },
    /// An integer in `lo ..= hi`.
    Int {
        lo: i64,
        hi: i64,
    },
    Bool,
    /// A JSON number, integer or not, held as the decimal text the model
    /// wrote (never a float: see [`crate::ir::tool_args`]), with optional
    /// inclusive bounds compared exactly as decimals. Each bound is a JSON
    /// number text of at most [`crate::ir::tool_args::MAX_NUMBER_BYTES`] bytes.
    Number {
        min: Option<Vec<u8>>,
        max: Option<Vec<u8>>,
    },
    /// A string that is one of `values` (1 ..= [`MAX_ENUM_VALUES`] distinct
    /// UTF-8 texts of at most [`MAX_ENUM_VALUE_BYTES`] bytes, in the order
    /// the schema listed them).
    StrEnum {
        values: Vec<Vec<u8>>,
    },
    /// An integer that is one of `values` (1 ..= [`MAX_ENUM_VALUES`]
    /// distinct, in the order the schema listed them).
    IntEnum {
        values: Vec<i64>,
    },
    /// A list of `min_items ..= max_items` items (`max_items` in
    /// 1 ..= [`MAX_ARRAY_ITEMS`]), each of type `items`;
    /// `items_description` is what the schema said of an item.
    Array {
        items: Box<ParamType>,
        items_description: Vec<u8>,
        min_items: u32,
        max_items: u32,
    },
    /// An object with exactly these named, typed members (strictly ascending
    /// by name, each required or not, at most [`MAX_PARAMS`]); a member it
    /// does not name is refused.
    Object {
        props: Vec<ParamDecl>,
    },
    /// An object whose members are NOT checked: any strict JSON object (the
    /// edge's reader refuses repeated names and malformed text) nested at
    /// most [`crate::ir::tool_args::MAX_UNCHECKED_DEPTH`] deep and holding at
    /// most [`crate::ir::tool_args::MAX_UNCHECKED_VALUES`] values, its strings
    /// UTF-8 and its numbers within the number bound. That is all the loop
    /// checks of it; the tool server is the one that reads its members.
    UncheckedObject,
}

impl ParamType {
    /// True for the three types every plan version has: a string, an
    /// integer, a boolean.
    pub fn is_scalar(&self) -> bool {
        matches!(
            self,
            ParamType::Str { .. } | ParamType::Int { .. } | ParamType::Bool
        )
    }
}

/// One declared parameter of a tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamDecl {
    pub name: Vec<u8>,
    pub ty: ParamType,
    pub description: Vec<u8>,
    pub required: bool,
    /// The value the tool server takes when the parameter is absent (packet
    /// HAR-OFFER): an annotation shown to the model, never applied by the
    /// loop. It is checked against `ty` when the plan is made, so it is a
    /// value of the parameter's own type. `Some` makes the plan version 13.
    pub default: Option<ArgValue>,
    /// The JSON Schema `format` the server stated for a string (packet
    /// HAR-OFFER): 1 to 64 bytes of `[A-Za-z0-9_-]`, shown to the model and
    /// NOT checked by the loop. Only on `Str` and `StrEnum`. `Some` makes the
    /// plan version 13.
    pub format: Option<Vec<u8>>,
}

impl ParamDecl {
    /// True when this declaration needs plan version 13: a type other than
    /// the three scalars, a default or a format.
    pub fn is_typed(&self) -> bool {
        !self.ty.is_scalar() || self.default.is_some() || self.format.is_some()
    }
}

/// What the model is told about a tool: its name, what it does and its
/// parameters, strictly ascending by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolOffer {
    pub name: Vec<u8>,
    pub description: Vec<u8>,
    pub params: Vec<ParamDecl>,
}

/// What a process tool refuses to be given. A deny list is a byte-substring
/// check on each argument, not a sandbox (contract C102 a; the stated limit is
/// in `om-harness`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Confinement {
    /// Declared unconfined: the receipt chain says so, because the plan is in
    /// its first entry. This is the plan's argument layer only: no argument
    /// is filtered. It says nothing about the operating system, where the
    /// executor may still jail the process and end its tree (`om-loop`'s
    /// shell does both by default; its `run.txt` line `shell-confinement:`
    /// names each layer, audit finding H-05).
    Unconfined,
    /// A call is refused if any argument contains any of these byte strings.
    DenyArguments(Vec<Vec<u8>>),
}

/// A tool that runs one fixed program. The model supplies typed parameters;
/// each becomes one argument after the fixed ones, in the order of the
/// parameters, with no shell in between. Because the arguments are
/// positional, every parameter of a process tool is required: a plan that
/// declares an optional one is refused.
///
/// Two limits follow, and a plan's author has to know both. The parameters of
/// a tool are in ascending order of their names, so the order of the
/// arguments on the command line is the alphabetical order of the parameter
/// names: a program that wants its arguments in another order needs names
/// that sort that way. And a process tool has no optional and no named
/// options (`--flag value`): every call passes the same count of arguments.
/// A program that needs either is reached through a native tool of an
/// attached tool server, or through a fixed wrapper program that takes
/// positional arguments and builds the command line itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessTool {
    /// An absolute path.
    pub program: Vec<u8>,
    pub fixed_args: Vec<Vec<u8>>,
    pub confinement: Confinement,
    /// Most calls of this tool in one run.
    pub max_calls: u32,
    /// Wall budget of one call, in milliseconds.
    pub wall_millis: u64,
    /// Most stdout bytes of one call the loop keeps.
    pub max_output_bytes: u64,
}

/// What a call of a tool does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolTarget {
    /// The one tool that ends a run with a claim (C37). It takes an optional
    /// string `summary` and nothing else.
    Finish,
    /// A tool call through an executor named by a capability of the plan.
    Tool(ToolId),
    /// A process the plan names.
    Process(ProcessTool),
    /// The loop's own recall of an archived message (packet PH-1). It takes
    /// exactly two required integers, `archive` (from 1) and `message` (from
    /// 0), and answers with the message as the model was shown it, read back
    /// from the store by digest. No executor is asked.
    Recall,
    /// The loop's typed research record (packet LOOP-2, the research phase
    /// of a phased plan). It takes exactly three required strings,
    /// `finding`, `question` and `source`, each non-empty. The record is
    /// [`encode_note`] of them, kept in the store; no executor is asked.
    Research,
    /// The loop's typed hypothesis record (packet LOOP-2, the hypothesize
    /// phase). It takes exactly three required strings, `claim`,
    /// `refuted_if` and `test`, each non-empty. Kept as [`encode_note`].
    Hypothesis,
    /// A commit to the plan's named memory through the memory port (packet
    /// LOOP-2). It takes exactly one required string, `summary`.
    MemoryCommit,
    /// A recall from the plan's named memory through the memory port. It
    /// takes exactly one required string, `query`.
    MemoryRecall,
    /// The readback after a reset (packet CTX-1b). It takes exactly four
    /// required strings, `attempts`, `gates`, `goal` and `next_step`, and
    /// is checked against the facts the reset's report was rendered from.
    /// No executor is asked. A plan with a reset policy declares exactly one;
    /// a plan without one declares none.
    Restate,
    /// The exact recall of a section a reset's report cut (packet CTX-1b).
    /// It takes exactly one required string, `cut`, of the form the report's
    /// cut lines print: `sitrep=<64 hex> <section>[<first>..=<last>]`. It is
    /// answered from the facts of that reset, uncut. A plan with a reset
    /// policy declares at most one; a plan without one declares none.
    ReportRecall,
    /// A read of one file of the plan's workspace, answered by the loop
    /// through the workspace port (packet CTX-2). It takes exactly `first`
    /// and `last` (optional integers from 1, a line range) and `path` (a
    /// required string, relative to the workspace root). A plan with a
    /// workspace declares exactly one; a plan without one declares none.
    FileRead,
    /// The exact proven neighbours of one node of the run's work graph
    /// (packet CTX-2). It takes exactly two required strings, `link` (a link
    /// type) and `node` (a node reference as the report prints it). A plan
    /// with a graph policy declares exactly one; a plan without one declares
    /// none.
    GraphWalk,
    /// The model yields the turn to the user (packet HAR-TURN): its reply
    /// to the current user turn is done, and the next user turn is asked
    /// for. It takes at most one parameter, an optional string `reply` (the
    /// answer handed to the user; absent is the empty reply). A plan with a
    /// turn policy declares exactly one; a plan without one declares none.
    /// A reply with no call is not a yield: it stays an idle turn (C42).
    Yield,
    /// A read of one symbol of the plan's workspace (packet CODE-4): its
    /// source bytes, with its path, byte span, lines and digests in the
    /// header, answered by the loop from the code port (which symbol, and
    /// where) and the workspace port (the bytes). It takes exactly two
    /// required strings, `name` (the symbol's in-file name, as a
    /// [`SymbolRule`] writes it) and `path`. Under a slice it reads a symbol
    /// of an interior or boundary file, an interior or boundary symbol, or
    /// a symbol inside one. A plan with a code policy declares exactly one;
    /// a plan without one declares none.
    SymbolRead,
    /// The seams of one symbol, by class (packet CODE-4): the sites the
    /// code graph says depend on its surface, at most the policy's bound.
    /// It takes exactly two required strings, `name` and `path`, and is
    /// scoped as a symbol read is. A plan with a code policy declares
    /// exactly one; a plan without one declares none.
    SeamWalk,
    /// A query of the hosted research library the plan names (packet
    /// LIB-PORT), answered by the loop through the library port: read
    /// only, there is no tool that writes to the library. It takes exactly
    /// one required string, `query`, of at most [`MAX_LIBRARY_QUERY_BYTES`]
    /// bytes. The answer shown is bounded by the
    /// policy ([`LibraryPolicy::max_hits`], [`LibraryPolicy::max_shown_bytes`])
    /// and the typed answer is kept in the store, so replay never asks the
    /// library. A plan with a library policy declares exactly one; a plan
    /// without one declares none.
    LibraryQuery,
    /// The proposal of a new approach after a redesign (packet COORD-1,
    /// card section 3.2), answered by the loop: it builds the typed
    /// proposal from the chain and the model's words, stores it, and sends
    /// it up the bus. It takes exactly `approach` (a required string),
    /// `ask_kind` (an optional string of at most [`MAX_ASK_KIND_BYTES`]
    /// bytes: question, tools, slice, well or budget), `ask_text` (an
    /// optional string, given exactly when `ask_kind` is) and `why` (a
    /// required string), each text at most 16384 bytes. A plan with a
    /// coordination policy declares exactly one; a plan without one
    /// declares none.
    Propose,
    /// A call that is a typed work plan, or runs one (packet KIT-3). Its
    /// executor is named by a capability, as [`ToolTarget::Tool`]'s is, and
    /// is handed the canonical bytes [`WorkForm::call_bytes`] gives, never
    /// the call's JSON.
    Work { tool: ToolId, form: WorkForm },
    /// PLAN-1: zero-argument tool executing the exact approved change plan bytes
    /// through the run's work executor `tool`.
    RunPlan { tool: ToolId },
}

/// Three chain facts deciding open tools under PLAN-1 (ONE_MIND.md §8.4.43).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanFacts {
    pub approved_waiting: bool,
    pub last_passed: bool,
    pub proposal_waiting: bool,
}

/// Pure gate (PLAN-1: one gate, two readers — loop and chain checker).
pub fn plan_gate(facts: PlanFacts, target: &ToolTarget, work_class: Option<Class>) -> bool {
    use ToolTarget as T;
    match target {
        T::FileRead
        | T::SymbolRead
        | T::SeamWalk
        | T::GraphWalk
        | T::LibraryQuery
        | T::Recall
        | T::ReportRecall
        | T::MemoryRecall
        | T::Research
        | T::Hypothesis
        | T::Restate
        | T::Work {
            form: WorkForm::Kit(Class::Look),
            ..
        } => true,
        T::Work {
            form: WorkForm::Sent,
            ..
        } => matches!(work_class, Some(Class::Look)),
        T::Work {
            form: WorkForm::Kit(Class::Change),
            ..
        } => false,
        T::RunPlan { .. } => facts.approved_waiting,
        T::Finish | T::MemoryCommit => {
            facts.last_passed && !facts.approved_waiting && !facts.proposal_waiting
        }
        T::Propose => !facts.approved_waiting && !facts.proposal_waiting,
        T::Process(_) | T::Tool(_) | T::Yield => false,
    }
}

/// A tool as the plan declares it: the offer and what a call does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDecl {
    pub offer: ToolOffer,
    pub target: ToolTarget,
}

// ------------------------------------------------------------- the plan

/// Sampling, as integers (nothing in the boundary is a float).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampling {
    /// Temperature in thousandths, 0 ..= 2000.
    pub temperature_milli: u16,
    /// Nucleus mass in thousandths, 1 ..= 1000.
    pub top_p_milli: u16,
    /// Most tokens one reply may have (C49), 1 ..= [`MAX_OUTPUT_TOKENS`].
    pub max_output_tokens: u32,
    pub seed: Option<u64>,
}

/// The cumulative token ceiling of a run (C50 b): a hard number, or unlimited
/// stated out loud. It counts the tokens the endpoint reports, prompt and
/// completion of every call (C59).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenCeiling {
    Unlimited,
    Limit(u64),
}

/// The one budget object (C98 a), enforced inside the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopBudget {
    /// Most turns (C48).
    pub max_turns: u32,
    /// Most tool calls dispatched in the whole run.
    pub max_tool_calls: u32,
    pub tokens: TokenCeiling,
    /// The wall budget of the run, in milliseconds (C44 b). The loop reads no
    /// clock: it is handed readings.
    pub wall_millis: u64,
    /// The one warning comes when this much or less is left.
    pub warn_remaining_millis: u64,
    /// The bounded summary turn after the budget is spent may produce this
    /// many tokens.
    pub summary_max_tokens: u32,
    /// Consecutive turns without a call before the run stops (C42).
    pub idle_turn_limit: u32,
    /// Equal consecutive call fingerprints before the repeat warning (C56).
    pub repeat_limit: u32,
    /// Wall budget of one model call (C53), in milliseconds.
    pub model_call_wall_millis: u64,
    /// The run stops before a call that could pass this share of the window
    /// the model port reports (C103 a), in thousandths.
    pub window_stop_permille: u16,
}

/// How a failed model call is retried (C54). Waiting is asked of the run
/// control, never done by the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Attempts per call, 1 for none.
    pub max_attempts: u32,
    /// The wait after the first failure; it doubles up to `max_wait_millis`.
    pub first_wait_millis: u64,
    pub max_wait_millis: u64,
}

/// When a scheduled notice is due (C11, C12 b). Each fires once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoticeWhen {
    /// This many turns or fewer remain.
    TurnsRemaining(u32),
    /// This share of the turn budget or more is used, in thousandths.
    TurnsUsedPermille(u16),
}

/// A scheduled notice: the condition is typed, the wording is data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoticeRule {
    pub when: NoticeWhen,
    pub text: Vec<u8>,
}

/// The wording the loop adds by itself, all of it data (C12 b).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopTexts {
    pub time_warning: Vec<u8>,
    pub time_up: Vec<u8>,
    pub idle_continue: Vec<u8>,
    pub repeat_warning: Vec<u8>,
    pub truncated: Vec<u8>,
}

/// How the loop archives the history instead of stopping at the window
/// (packet PH-1, contract C60 to C70; ONE_MIND.md section 8.4.8).
///
/// Archiving is mechanical: when the last reported context plus the next
/// reply's output limit passes `trigger_permille` of the window, every
/// message between the pinned head and the oldest of the last
/// `keep_recent_turns` assistant messages (with the notices just before it)
/// is moved, whole and unchanged, into the store as one span. A pointer
/// notice takes its place in the pinned head. Nothing is summarised and
/// nothing is deleted. When there is nothing left to archive the run stops
/// at `window_stop_permille` as before (outcome `ContextWindow`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchivePolicy {
    /// Archive when the next request could pass this share of the window,
    /// in thousandths, 1 ..= `window_stop_permille`.
    pub trigger_permille: u16,
    /// The carving floor: the most recent assistant messages (each with its
    /// calls' results) that always stay whole in the history, 1 ..= 1000.
    pub keep_recent_turns: u32,
    /// The wording at the head of each pointer notice (data, C12 b), 1 ..=
    /// 4096 bytes of UTF-8. The loop adds the typed facts after it.
    pub pointer_text: Vec<u8>,
}

/// The verifier a `finish` must pass before the run ends (packet PH-2,
/// contract C19 and C41; ONE_MIND.md §8.4.8).
///
/// Absent, `finish` is accepted as a claim and the receipt is the encoding
/// the plan already had. Present, `finish` is a request: the verifier port
/// is asked, and the run ends only when it passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinishVerifier {
    /// 1 to 64 bytes of `[A-Za-z0-9_-]`. The first verifier is
    /// `engineering_verify`.
    pub name: Vec<u8>,
}

/// The phases of a phased plan (packet LOOP-2, owner answer A-4: every run
/// researches and hypothesizes before it builds). A call of a build tool is
/// refused until the run holds a research record and a hypothesis record; a
/// hypothesis is refused until it holds a research record. The refusal
/// names the missing record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhasePolicy {
    /// The names of the build-phase tools, 1 to 64, strictly ascending, each
    /// a declared tool that is not the research or the hypothesis tool.
    pub build_tools: Vec<Vec<u8>>,
}

/// Fail forward (packet LOOP-2, R22 card section 12). Each `finish` of a
/// plan with a verifier is an attempt at the verifier's gate and leaves an
/// [`EntryKind::Attempt`] record. A plan with this policy needs a verifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttemptPolicy {
    /// After this many stalled attempts at the gate the run closes with
    /// [`LoopOutcome::Stalled`], 1 ..= 64.
    pub stall_limit: u32,
}

/// The memory a plan names (packet LOOP-2, H-LIB-2). The plan names it and
/// declares the commit and recall tools; the caller hands the loop the port.
/// Where the memory lives (a directory) is not in the plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRef {
    /// 1 to 64 bytes of `[A-Za-z0-9_-]`.
    pub name: Vec<u8>,
    /// How many entries one recall asks for, 1 ..= 32.
    pub recall_limit: u32,
}

/// The reset of the context window (packet CTX-1b, R22 card section 13).
/// When the next request could pass `trigger_permille` of the window (the
/// measure the archive uses), the loop builds the situation report's facts
/// from the chain, renders them under `budget_permille` of the window, stores
/// both, and replaces the history with the system text and the report as one
/// notice. The model's first call after it must be the restate tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResetPolicy {
    /// 1 ..= `window_stop_permille`, and above `budget_permille`.
    pub trigger_permille: u16,
    /// The report's budget, in thousandths of the window's tokens, 1 ..=
    /// 1000; turned into bytes by [`REPORT_BYTES_PER_TOKEN`].
    pub budget_permille: u16,
    /// Wrong readbacks after one reset before the run closes with
    /// [`LoopOutcome::ReadbackFailed`], 1 ..= [`MAX_READBACK_LIMIT`].
    pub readback_limit: u32,
}

/// The workspace a plan reads files from (packet CTX-2). The plan names it
/// and the commit its files are read at; the caller hands the loop a
/// workspace port. Where the workspace lives (a directory) is not in the
/// plan or the record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceRef {
    /// 1 to 64 bytes of `[A-Za-z0-9_-]`.
    pub name: Vec<u8>,
    /// The commit, as given: 20 bytes (SHA-1) or 32 bytes (SHA-256). It is
    /// part of every file key.
    pub commit: Vec<u8>,
    /// Packet CTX-3: paths the loop refuses before the port is asked, in
    /// canonical order ([`Exclusion`]'s `Ord`), each once, at most
    /// [`MAX_EXCLUSIONS`]. Non-empty makes the plan version 7.
    pub exclusions: Vec<Exclusion>,
}

/// A path the loop refuses to read (packet CTX-3). The rule is exact and
/// has no globbing engine: a path is cut at each `/` into components, and
///
/// - `Path(p)` matches the path `p` and every path that begins `p/`;
/// - `Name(n)` matches a path one of whose components is exactly `n`;
/// - `NamePrefix(s)` matches a path one of whose components begins with `s`;
/// - `NameSuffix(s)` matches a path one of whose components ends with `s`.
///
/// So `Name(".git")` refuses `.git/config` and `a/.git/HEAD` but not
/// `a.git` or `.gitignore`; `NameSuffix(".pem")` refuses `certs/a.pem` but
/// not `a.pem.txt`. A name rule matching a directory component refuses
/// everything under it. The variant order is the canonical order.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Exclusion {
    /// A canonical workspace path ([`check_workspace_path`]).
    Path(Vec<u8>),
    /// A whole component, not `.` or `..`.
    Name(Vec<u8>),
    /// The start of a component.
    NamePrefix(Vec<u8>),
    /// The end of a component.
    NameSuffix(Vec<u8>),
}

impl Exclusion {
    /// True when this rule refuses `path`.
    pub fn matches(&self, path: &[u8]) -> bool {
        let mut parts = path.split(|b| *b == b'/');
        match self {
            Exclusion::Path(p) => {
                path == p.as_slice()
                    || (path.len() > p.len() && path.starts_with(p) && path[p.len()] == b'/')
            }
            Exclusion::Name(n) => parts.any(|c| c == n.as_slice()),
            Exclusion::NamePrefix(s) => parts.any(|c| c.starts_with(s)),
            Exclusion::NameSuffix(s) => parts.any(|c| c.ends_with(s)),
        }
    }

    fn tag(&self) -> u8 {
        match self {
            Exclusion::Path(_) => 0x01,
            Exclusion::Name(_) => 0x02,
            Exclusion::NamePrefix(_) => 0x03,
            Exclusion::NameSuffix(_) => 0x04,
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Exclusion::Path(b)
            | Exclusion::Name(b)
            | Exclusion::NamePrefix(b)
            | Exclusion::NameSuffix(b) => b,
        }
    }

    /// The text form `om-loop` prints: `path:P`, `name:N`,
    /// `name-prefix:S` or `name-suffix:S`.
    pub fn text(&self) -> String {
        let kind = match self {
            Exclusion::Path(_) => "path",
            Exclusion::Name(_) => "name",
            Exclusion::NamePrefix(_) => "name-prefix",
            Exclusion::NameSuffix(_) => "name-suffix",
        };
        format!("{kind}:{}", String::from_utf8_lossy(self.bytes()))
    }

    /// The default set `om-loop --workspace` carries unless told not to
    /// (packet CTX-3): `.git`, `.env` and `.env.*`, `*.pem`, `*.key`,
    /// `id_rsa*`, `id_ed25519*`, `.ssh`, `.aws`, `.npmrc` and `.netrc`, in
    /// canonical order.
    pub fn defaults() -> Vec<Exclusion> {
        let mut out = vec![
            Exclusion::Name(b".aws".to_vec()),
            Exclusion::Name(b".env".to_vec()),
            Exclusion::Name(b".git".to_vec()),
            Exclusion::Name(b".netrc".to_vec()),
            Exclusion::Name(b".npmrc".to_vec()),
            Exclusion::Name(b".ssh".to_vec()),
            Exclusion::NamePrefix(b".env.".to_vec()),
            Exclusion::NamePrefix(b"id_ed25519".to_vec()),
            Exclusion::NamePrefix(b"id_rsa".to_vec()),
            Exclusion::NameSuffix(b".key".to_vec()),
            Exclusion::NameSuffix(b".pem".to_vec()),
        ];
        out.sort();
        out
    }

    /// Why this rule is malformed, or `None`.
    pub fn fault(&self) -> Option<&'static str> {
        let b = self.bytes();
        match self {
            Exclusion::Path(p) => check_workspace_path(p)
                .err()
                .map(|_| "an excluded path is not a canonical workspace path"),
            Exclusion::Name(_) | Exclusion::NamePrefix(_) | Exclusion::NameSuffix(_)
                if b.is_empty()
                    || b.len() > MAX_EXCLUSION_NAME_BYTES
                    || !is_utf8(b)
                    || b.iter().any(|c| *c == b'/' || *c == b'\\' || *c < 0x20 || *c == 0x7f) =>
            {
                Some("an excluded name is empty, longer than 255 bytes, not UTF-8, or holds a '/', a backslash or a control byte")
            }
            Exclusion::Name(n) if n == b"." || n == b".." => {
                Some("an excluded name is '.' or '..'")
            }
            Exclusion::Name(_) | Exclusion::NamePrefix(_) | Exclusion::NameSuffix(_) => None,
        }
    }
}

/// A slice rule (packet CTX-3, R22 card section 14): an exact canonical
/// workspace path, or a directory prefix, a canonical path followed by one
/// `/`, which matches every path under it. No globs.
pub fn slice_rule_matches(rule: &[u8], path: &[u8]) -> bool {
    match rule.last() {
        Some(b'/') => path.len() > rule.len() && path.starts_with(rule),
        Some(_) | None => path == rule,
    }
}

/// Why a slice rule is malformed, or `None`. `prefix_only` is for a `new`
/// rule, which must be a directory prefix.
pub fn slice_rule_fault(rule: &[u8], prefix_only: bool) -> Option<&'static str> {
    let (body, prefix) = match rule.strip_suffix(b"/") {
        Some(body) => (body, true),
        None => (rule, false),
    };
    if check_workspace_path(body).is_err() || body.iter().any(|b| *b < 0x20 || *b == 0x7f) {
        return Some(
            "a slice rule is not a canonical workspace path, or that path followed by one '/'",
        );
    }
    if prefix_only && !prefix {
        return Some("a new rule is not a directory prefix ending in '/'");
    }
    None
}

/// True when two slice rules match a common path: their trees intersect.
/// The intersection's root is then the longer rule.
pub fn slice_rules_overlap(a: &[u8], b: &[u8]) -> bool {
    match (a.last() == Some(&b'/'), b.last() == Some(&b'/')) {
        (false, false) => a == b,
        (false, true) => slice_rule_matches(b, a),
        (true, false) => slice_rule_matches(a, b),
        (true, true) => a.starts_with(b) || b.starts_with(a),
    }
}

/// Longest in-file name of a [`SymbolRule`], in bytes.
pub const MAX_SYMBOL_RULE_NAME_BYTES: usize = 4096;
/// Most symbol rules one slice lists, interior and boundary each.
pub const MAX_SLICE_SYMBOLS: usize = 4096;

/// A symbol a slice names (packet CODE-4, R22 card section 22 D8): a
/// workspace file and the in-file qualified path of one of its symbols
/// (the names from the outermost container down, joined by `::`, as
/// `om_code::code_graph::UnitFacts::in_file_path` gives it: `EntryKind`,
/// `EntryKind::Open`, `<impl LoopPlan>::encode`). Written `<path>::<name>`
/// and split at the first `::`, so a file whose path holds `::` cannot be
/// named by a symbol rule (it stays nameable by a file rule). A rule names
/// every definition of that file with that in-file path: two `cfg` twins,
/// or two `impl` blocks of one type, are one rule.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolRule {
    pub path: Vec<u8>,
    pub name: Vec<u8>,
}

impl SymbolRule {
    /// Reads `<path>::<name>`, or says why not.
    pub fn parse(text: &[u8]) -> Result<SymbolRule, &'static str> {
        let Some(at) = text.windows(2).position(|w| w == b"::") else {
            return Err("a symbol rule is not `<path>::<name>`");
        };
        let rule = SymbolRule {
            path: text[..at].to_vec(),
            name: text[at + 2..].to_vec(),
        };
        match rule.fault() {
            Some(why) => Err(why),
            None => Ok(rule),
        }
    }

    /// Why this rule is malformed, or `None`.
    pub fn fault(&self) -> Option<&'static str> {
        if check_workspace_path(&self.path).is_err()
            || self.path.iter().any(|b| *b < 0x20 || *b == 0x7f)
            || self.path.windows(2).any(|w| w == b"::")
        {
            return Some(
                "a symbol rule's path is not a canonical workspace path, or holds `::` or a control byte",
            );
        }
        if self.name.is_empty()
            || self.name.len() > MAX_SYMBOL_RULE_NAME_BYTES
            || !is_utf8(&self.name)
            || self.name.iter().any(|b| *b < 0x20 || *b == 0x7f)
            || self.name.first() == Some(&b' ')
            || self.name.last() == Some(&b' ')
        {
            return Some(
                "a symbol rule's name is empty, longer than 4096 bytes, not UTF-8, holds a control byte, or begins or ends with a space",
            );
        }
        None
    }

    /// `<path>::<name>`.
    pub fn text(&self) -> String {
        format!(
            "{}::{}",
            String::from_utf8_lossy(&self.path),
            String::from_utf8_lossy(&self.name)
        )
    }
}

/// What a file of a slice is to the slice's run (packet CTX-3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SliceRole {
    /// The slice may change it.
    Interior,
    /// The slice reads it and may not change it.
    Boundary,
}

impl SliceRole {
    pub fn name(&self) -> &'static str {
        match self {
            SliceRole::Interior => "interior",
            SliceRole::Boundary => "boundary",
        }
    }
}

/// The slice of a decomposition a run is scoped to (packet CTX-3, R22 card
/// section 14). The run reads only paths its rules match; a path matched
/// by an interior rule or a `new` prefix is interior, one matched by a
/// boundary rule is boundary. The two digests name the decomposition and
/// the slice as resolved against the workspace's manifest by
/// `om_harness::slice`; the loop carries them and does not recompute them
/// (it holds no manifest). The slice does not police writes inside the run:
/// the run has no write tool, and what a slice changed is judged when its
/// submission is checked, not here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceRef {
    /// 1 to 64 bytes of `[A-Za-z0-9_-]`.
    pub name: Vec<u8>,
    pub decomposition: Digest32,
    pub slice: Digest32,
    /// Each list sorted, each rule once ([`slice_rule_fault`]).
    pub interior: Vec<Vec<u8>>,
    pub boundary: Vec<Vec<u8>>,
    /// Directory prefixes only.
    pub new: Vec<Vec<u8>>,
    /// Packet CODE-4: the symbols the slice may change, sorted, each once.
    /// Empty unless the plan carries a code policy.
    pub interior_symbols: Vec<SymbolRule>,
    /// Packet CODE-4: the symbols the slice reads and may not change.
    pub boundary_symbols: Vec<SymbolRule>,
}

impl SliceRef {
    /// The role of the symbol `name` of `path` in this slice (packet
    /// CODE-4), or `None` when it is outside: the role of its file when a
    /// file rule matches the path, else interior when an interior symbol
    /// rule names it or a symbol that holds it (`T` holds `T::f`), else
    /// boundary by the boundary symbol rules in the same way.
    pub fn symbol_role(&self, path: &[u8], name: &[u8]) -> Option<SliceRole> {
        if let Some(role) = self.role_of(path) {
            return Some(role);
        }
        let named = |rules: &[SymbolRule]| {
            rules.iter().any(|r| {
                r.path == path
                    && (r.name == name
                        || (name.len() > r.name.len() + 2
                            && name.starts_with(&r.name)
                            && &name[r.name.len()..r.name.len() + 2] == b"::"))
            })
        };
        if named(&self.interior_symbols) {
            Some(SliceRole::Interior)
        } else if named(&self.boundary_symbols) {
            Some(SliceRole::Boundary)
        } else {
            None
        }
    }

    /// The role of `path` in this slice, or `None` when it is outside.
    pub fn role_of(&self, path: &[u8]) -> Option<SliceRole> {
        let any = |rules: &[Vec<u8>]| rules.iter().any(|r| slice_rule_matches(r, path));
        if any(&self.interior) || any(&self.new) {
            Some(SliceRole::Interior)
        } else if any(&self.boundary) {
            Some(SliceRole::Boundary)
        } else {
            None
        }
    }
}

/// The loop's path rule (packet CTX-2), applied before a workspace is
/// asked: a relative path of UTF-8 components separated by single `/`,
/// none empty, `.` or `..`, with no backslash or NUL, at most
/// [`MAX_WORKSPACE_PATH_BYTES`] bytes.
pub fn check_workspace_path(path: &[u8]) -> Result<(), PathFault> {
    if path.first() == Some(&b'/') {
        return Err(PathFault::Absolute);
    }
    if path.split(|b| *b == b'/').any(|c| c == b"..") {
        return Err(PathFault::DotDot);
    }
    if path.is_empty()
        || path.len() > MAX_WORKSPACE_PATH_BYTES
        || std::str::from_utf8(path).is_err()
        || path.iter().any(|b| *b == b'\\' || *b == 0)
        || path
            .split(|b| *b == b'/')
            .any(|c| c.is_empty() || c == b".")
    {
        return Err(PathFault::NotCanonical);
    }
    Ok(())
}

/// The work graph at a reset (packet CTX-2, R22 card sections 13a and 13b).
/// The loop walks the run's proven links from the report's open items, the
/// last attempt and the newest hypothesis to `depth` links, lists what it
/// reached in the report, and re-injects the files it reached, pinned after
/// the system text, within `file_budget_permille` of the window. Needs a
/// reset policy and a workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphPolicy {
    /// 1 ..= [`MAX_GRAPH_DEPTH`].
    pub depth: u32,
    /// The pinned files' budget in thousandths of the window's tokens,
    /// turned into bytes by [`REPORT_BYTES_PER_TOKEN`]. At least 1, and the
    /// report's budget and this one together stay under the reset trigger.
    pub file_budget_permille: u16,
    /// Packet CODE-PIN. `true` makes the plan version 15: a reset pins, for
    /// a file the walk reached, the symbols the record proves the run read
    /// (successful symbol reads of that file version), each with its span
    /// and digests, instead of the whole file. A file with no such symbol,
    /// a file the code graph holds at file level only, a stale symbol read
    /// (another version of the file than the one reached), and a file whose
    /// symbol pin is not smaller than its whole pin are pinned whole, and
    /// the `Handed` entry says which rule pinned each file and why. Needs a
    /// code policy. `false` pins every file whole, as before.
    pub symbol_pins: bool,
}

/// The parsed code graph of a plan's workspace (packet CODE-4, R22 card
/// section 22 D8). `Some` makes the plan version 10. The loop asks a code
/// port for symbols and seams; it parses nothing itself. Needs a workspace
/// and a prefix-stable history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodePolicy {
    /// The digest of the linked graph the run's code port must report. Not
    /// zero. A port that reports another is refused before the run opens.
    pub graph: Digest32,
    /// True when the graph's builder read C-family files into symbols.
    /// False: every C-family file is at file level only in this run.
    pub c_family: bool,
    /// Most seams one seam walk lists: 1 ..= [`MAX_SEAM_LINES`]. The rest
    /// are counted by class in the answer, never dropped unsaid.
    pub max_seams: u32,
}

/// The hosted research library of a plan (packet LIB-PORT). `Some` makes
/// the plan version 16. The loop asks a library port and only ever reads:
/// the one tool is a query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryPolicy {
    /// The identity the run's library port must report (the endpoint's
    /// scheme, host, port and prefix, the collection and the payload
    /// schema; never a key). Not zero. A port that reports another is
    /// refused before the run opens.
    pub library: Digest32,
    /// The endpoint's `host:port` as text, so the plan (and with it the
    /// run's `Open` entry) names where the run reads from: 1 to
    /// [`MAX_LIBRARY_HOST_BYTES`] bytes of `[A-Za-z0-9.:\[\]-]`.
    pub host: Vec<u8>,
    /// Most hits one query asks for: 1 ..= [`MAX_LIBRARY_HITS`].
    pub max_hits: u32,
    /// Most bytes of result text one query shows the model:
    /// [`MIN_LIBRARY_SHOWN_BYTES`] ..= [`MAX_LIBRARY_SHOWN_BYTES`].
    pub max_shown_bytes: u32,
}

/// Where the user turns after the first come from (packet HAR-TURN). Turn
/// 1 is always the plan's task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnSource {
    /// Known up front, in order: turn 2 first. Each is non-empty UTF-8 of
    /// at most [`MAX_USER_TURN_BYTES`]; with the task they are at most
    /// [`MAX_USER_TURNS`]. An empty list is a one-turn session.
    Listed(Vec<Vec<u8>>),
    /// Supplied one at a time by the run's turn port, each only after the
    /// turn before it was yielded. `name` (1 to 64 bytes of
    /// `[A-Za-z0-9_-]`) names the port the plan expects, as a memory's name
    /// does.
    Port { name: Vec<u8> },
}

/// The turn policy of a plan (packet HAR-TURN): the session takes more than
/// one user turn. `Some` makes the plan version 8.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnPolicy {
    pub source: TurnSource,
    /// Packet HAR-YIELD. `true` makes the plan version 12: a reply with no
    /// tool call that the output limit did not cut is the yield of the
    /// current user turn (its text is the reply handed to the source), and
    /// the plan declares no yield tool, so a turn ends one way. `false`
    /// keeps the yield tool of packet HAR-TURN, and a reply with no call is
    /// idle. Needs a prefix-stable history.
    pub text_yields: bool,
    /// Packet HAR-LATE. Tools offered only from a later user turn, strictly
    /// ascending by name, at most [`MAX_TOOLS`]. Non-empty makes the plan
    /// version 14. Each names a declared tool that an executor answers (a
    /// [`ToolTarget::Tool`] or [`ToolTarget::Process`]; the loop's own
    /// tools are offered from turn 1), and a user turn from 2: before the
    /// first request of that user turn the tool is not in the request's
    /// tool list and a call of it is refused
    /// ([`CallRefusal::NotYetOffered`]); from that request on it is
    /// offered. Under a listed source the turn is one the plan lists. Needs
    /// a prefix-stable history.
    pub later_tools: Vec<LaterTool>,
    /// Packet HAR-SUITE-TOOLS. `true` makes the plan version 17: the plan
    /// declares no finish tool, so the model cannot end the session. The
    /// run closes when the turn source ends ([`LoopOutcome::TurnsDone`]),
    /// at a budget, at the wall or at the context stop, and a call named
    /// `finish` is refused as any name the plan does not declare
    /// ([`CallRefusal::UnknownTool`]). Needs `text_yields` (a turn ends one
    /// way, a session ends one way), and a plan with no finish verifier
    /// (and so no attempt policy, which needs one): it judges a finish. `false` keeps
    /// the one finish tool of every plan of version 1 to 16.
    pub no_finish: bool,
}

/// A tool offered only from a later user turn (packet HAR-LATE).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaterTool {
    /// A declared tool's name.
    pub name: Vec<u8>,
    /// The user turn from which it is offered: 2 ..= [`MAX_USER_TURNS`].
    pub from_turn: u32,
}

/// The live policy of a plan (packet HAR-LIVE). `Some` makes the plan
/// version 11, and with it the loop:
///
/// - keeps a reply's reasoning text ([`ModelReply::reasoning`]) and sends it
///   back, verbatim, on that reply's assistant message in every later
///   request, for exactly the replies that carried one. A reset drops it
///   with the span it is part of; nothing of it is carried into the report;
/// - offers the same tools in the summary request as in every other
///   request (the tool list is part of the prompt's prefix) and still runs
///   no call of the summary reply;
/// - gives each model call the model-call limit or the time left to the
///   wall, whichever is less, and never less than
///   [`MIN_MODEL_CALL_MILLIS`]; gives the summary call the model-call limit
///   or `summary_grace_millis`, whichever is less; reads the run control
///   before a retry wait ([`InputPoint::BeforeWait`]) and waits no longer
///   than the time left;
/// - writes the repeat notice itself, as a statement of fact with no
///   instruction, once for each distinct call (name and arguments).
///
/// With `read_before_end` (packet HAR-WALL-END, plan version 18) the loop
/// also reads the run control ([`InputPoint::BeforeEnd`]) after a failed
/// model attempt of a call bound by the run that no retry follows (the
/// attempts are spent, or the failure is not retryable): a cancel or a
/// spent wall read there ends the turn interrupted, so the run closes
/// `Cancelled` or `TimeBudget` (with its summary turn) as it does when the
/// wall falls on an earlier attempt; otherwise the run closes
/// `ModelFailed` as before. The summary call is not bound by the run and
/// has no such reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LivePolicy {
    /// How long the summary call after the wall may take, in milliseconds:
    /// [`MIN_MODEL_CALL_MILLIS`] to the largest wall budget.
    pub summary_grace_millis: u64,
    /// Packet HAR-WALL-END. `true` makes the plan version 18; needs a plan
    /// with no finish tool ([`TurnPolicy::no_finish`]).
    pub read_before_end: bool,
}

/// What a coordinated run does when the wait for an answer to its proposal
/// passes with no answer (packet COORD-1, card section 3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnSilence {
    /// Proceed with the run's own proposal, as if it was approved.
    Own,
    /// Close the run `Stalled`.
    Close,
}

impl OnSilence {
    fn tag(self) -> u8 {
        match self {
            OnSilence::Own => 0x01,
            OnSilence::Close => 0x02,
        }
    }
}

/// The coordination policy of a plan (packet COORD-1,
/// `evidence/review/coord-r22.txt` sections 3.1 to 3.4). `Some` makes the
/// plan version 19, and with it the loop, when a hard trigger fires (the
/// stall limit at the gate reached, `same_approach_limit` same-approach
/// refusals since the last redesign, or an order taken in from the bus),
/// mints a `Redesign` entry instead of closing, refuses every call but the
/// reading and thinking tools until the model proposes a new approach
/// through the plan's propose tool, sends the proposal up the bus, and
/// waits for the answer without asking the model.
///
/// ```text
/// coord = agent:bytes (1 ..= 64, [A-Za-z0-9_-])  answer_wait_millis:u64 (<= 86400000)
///         on_silence:(0x01 own | 0x02 close)  max_redesigns:u32 (1 ..= 8)
///         same_approach_limit:u32 (1 ..= 64)  nudges:bool
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordPolicy {
    /// The run's name in its brigade: the `agent` of every bus message the
    /// run sends or takes in. 1 to 64 bytes of `[A-Za-z0-9_-]`.
    pub agent: Vec<u8>,
    /// How long the pause waits for an answer to a proposal, in
    /// milliseconds; 0 waits not at all.
    pub answer_wait_millis: u64,
    pub on_silence: OnSilence,
    /// The most redesigns in a run, 1 ..= [`MAX_REDESIGNS`]: a hard trigger
    /// past them closes the run `Stalled`.
    pub max_redesigns: u32,
    /// Same-approach refusals since the last redesign that trigger one, 1
    /// ..= [`MAX_STALL_LIMIT`].
    pub same_approach_limit: u32,
    /// Take down messages in at each turn start, and after each tool when
    /// the plan asks for hooks; `false` takes them in only during the
    /// pause.
    pub nudges: bool,
}

/// What a plan asks of the loop beyond the rules every plan has (packet
/// LOOP-2). All of it is opt-in: [`RunPolicy::default`] asks nothing, and a
/// plan that asks nothing has the encoding and the digest it had before.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunPolicy {
    /// A call that does not pass its type is not a call (packet KIT-3): a
    /// name the plan does not declare, arguments that are not one strict
    /// JSON object, or arguments that do not match the tool's types. It is
    /// never run and never counted, the history sent back to the model does
    /// not hold it, and the model is told what did not fit and that nothing
    /// ran ([`NoticeRole::Untyped`]). A reply with no typed call is an idle
    /// turn. The log keeps the refusal, and the store the reply, for replay.
    pub typed_calls: bool,
    /// Packet SEAL (plan version 21): after every model attempt, record
    /// which server record and driver ticket served it, as the port reports
    /// them ([`EntryKind::Sealed`]), with or without hooks.
    pub sealed: bool,
    /// Packet GOV (plan version 22): at each loop decision point
    /// ([`LoopPoint`]) the regulator port gives a shadow verdict, recorded
    /// as [`EntryKind::Governed`]; the plan's default always runs.
    pub governed: bool,
    /// Packet GOV-ACT (plan version 23): the regulator chooses the reset
    /// trigger of the run, at most the plan's own, and the loop resets at
    /// the chosen one. Needs `governed` and `reset`. The shadow points of
    /// version 22 are not asked. The digest is the past runs' it chooses
    /// from, so the chain names what the choice was made on.
    pub acting: Option<Digest32>,
    /// Packet GOV-ACT (plan version 24): the reset as the first live pilot
    /// of PR-GOV-2 asked for it (ONE_MIND.md section 8.4.57). Needs `reset`.
    /// (1) What the model reads after a reset says nothing of the run's
    /// budget: no turns, tool calls, tokens, idle turns, time or window used
    /// or left, and no latency (owner's rule, 2026-12-24, section 8.4.68).
    /// It also leaves out what only an auditor reads: digests, chain
    /// entries, earlier resets, the readback's own calls. The facts keep
    /// them all, and the report adds what the worker answered the earlier
    /// user turns. (2) After one reset the next waits until the context holds
    /// twice what that one dropped, or the next request would not fit. (3) A readback may say `none` for an empty list. `false` is
    /// the reset of every plan of version 1 to 23.
    pub lean_reset: bool,
    /// Packet GOV-ACT (plan version 25): a lower reset trigger, in thousandths
    /// of the window, that holds only before the first request of a new user
    /// turn: the worker has just answered, so a reset there interrupts no
    /// work. Anywhere else the reset policy's own trigger holds. It does not
    /// wait for a doubled context, because a run has at most one such reset
    /// for each user turn, and leaves that bar as it was. When its report does
    /// not fit, the run goes on without the reset. Needs `lean_reset` and
    /// `turns`, is below the reset policy's trigger and above the output
    /// allowance's share of the window, and stands without a governor, acting
    /// or in shadow.
    pub turn_start_reset: Option<u16>,
    /// Read the run control after each model attempt and after each tool
    /// returns, and record the server's request id when the model port has
    /// one ([`InputPoint::AfterModel`], [`InputPoint::AfterTool`],
    /// [`EntryKind::Served`]).
    pub hooks: bool,
    pub phases: Option<PhasePolicy>,
    pub attempts: Option<AttemptPolicy>,
    pub memory: Option<MemoryRef>,
    /// Packet CTX-1b. `Some` makes the plan version 5; never beside an
    /// archive policy.
    pub reset: Option<ResetPolicy>,
    /// Packet CTX-2. `Some` makes the plan version 6.
    pub workspace: Option<WorkspaceRef>,
    /// Packet CTX-2. `Some` makes the plan version 6; needs `reset` and
    /// `workspace`.
    pub graph: Option<GraphPolicy>,
    /// Packet CTX-3. `Some` makes the plan version 7; needs `workspace`.
    pub slice: Option<SliceRef>,
    /// Packet HAR-TURN. `Some` makes the plan version 8; never beside an
    /// archive policy.
    pub turns: Option<TurnPolicy>,
    /// Packets HAR-ARGS and HAR-NOTICE. `true` makes the plan version 9,
    /// whose history only grows at its end inside a tool chain: nothing the
    /// loop appends between a reply that made calls and the next request is
    /// a user message. A call whose arguments the edge could not read
    /// ([`CallArgs::Malformed`]) stays a native call with its arguments
    /// replaced in the history by the empty object `{}`, and its refusal is
    /// its tool result, which states what the arguments were (length,
    /// UTF-8, SHA-256, a bounded quoted head). A notice that follows a reply
    /// with at least one tool result not yet sent rides at the end of that
    /// reply's last tool result, framed on its own line, instead of being a
    /// user message. A reply whose call has an empty or non-UTF-8 id or name,
    /// which no chat history can carry as a native call, is refused as
    /// `Malformed`. `false` keeps the history of every plan of version 1 to
    /// 8: malformed arguments verbatim and every notice a user message.
    pub prefix_stable: bool,
    /// Packet CODE-4. `Some` makes the plan version 10; needs `workspace`
    /// and `prefix_stable`.
    pub code: Option<CodePolicy>,
    /// Packet HAR-LIVE. `Some` makes the plan version 11; needs
    /// `prefix_stable`.
    pub live: Option<LivePolicy>,
    /// Packet LIB-PORT. `Some` makes the plan version 16.
    pub library: Option<LibraryPolicy>,
    /// Packet COORD-1. `Some` makes the plan version 19.
    pub coord: Option<CoordPolicy>,
    /// PLAN-1 (version 26): approval-before-work tranche size in tokens (`>= 1`).
    pub plan_first: Option<u64>,
}

impl RunPolicy {
    /// True when the policy asks nothing.
    pub fn is_empty(&self) -> bool {
        !self.typed_calls
            && !self.sealed
            && !self.governed
            && self.acting.is_none()
            && !self.lean_reset
            && self.turn_start_reset.is_none()
            && !self.hooks
            && self.phases.is_none()
            && self.attempts.is_none()
            && self.memory.is_none()
            && self.reset.is_none()
            && self.workspace.is_none()
            && self.graph.is_none()
            && self.slice.is_none()
            && self.turns.is_none()
            && !self.prefix_stable
            && self.code.is_none()
            && self.live.is_none()
            && self.library.is_none()
            && self.coord.is_none()
            && self.plan_first.is_none()
    }

    /// True when the plan needs version 7 (packet CTX-3): its workspace
    /// carries an exclusion, or it names a slice.
    pub fn has_scope(&self) -> bool {
        self.slice.is_some()
            || self
                .workspace
                .as_ref()
                .is_some_and(|w| !w.exclusions.is_empty())
    }
}

/// The fields of a plan, before they are checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopPlanParts {
    /// Message 0 (C3).
    pub system: Vec<u8>,
    /// Message 1 (C3).
    pub task: Vec<u8>,
    pub tools: Vec<ToolDecl>,
    pub sampling: Sampling,
    pub budget: LoopBudget,
    pub retry: RetryPolicy,
    pub texts: LoopTexts,
    pub notices: Vec<NoticeRule>,
    /// A tool result longer than this many bytes is shown to the model as its
    /// head and tail (C34); the whole result is in the store.
    pub result_clip_bytes: u32,
    pub capabilities: CapabilitySet,
    /// Archive instead of stopping at the window (packet PH-1). `None` keeps
    /// the stop (outcome `ContextWindow`) and the version 1 encoding. A plan
    /// with a policy declares exactly one recall tool; a plan without one
    /// declares none.
    pub archive: Option<ArchivePolicy>,
    /// The finish verifier (packet PH-2). `None` keeps `finish` as a claim
    /// and the version 1 or 2 encoding, including a version 2 plan that has
    /// an archive and no verifier. `Some` is version 3.
    pub verifier: Option<FinishVerifier>,
    /// Packet LOOP-2. An empty policy keeps the version 1, 2 or 3 encoding;
    /// any other is version 4.
    pub policy: RunPolicy,
}

/// A plan that has passed every rule in the module documentation. Private
/// fields: an unchecked plan cannot exist.
///
/// ```compile_fail,E0451
/// use om_harness::ir::harness_loop::{LoopPlan, LoopPlanParts};
/// fn unchecked(parts: LoopPlanParts) -> LoopPlan {
///     LoopPlan { parts }
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopPlan {
    parts: LoopPlanParts,
}

impl LoopPlan {
    /// Checks every rule and builds the plan. Refuses, naming the field.
    pub fn new(parts: LoopPlanParts) -> Result<LoopPlan, OmError> {
        check_parts(&parts).map_err(|(what, detail)| site_refuse(&what, detail))?;
        Ok(LoopPlan { parts })
    }

    pub fn parts(&self) -> &LoopPlanParts {
        &self.parts
    }

    /// The declared tool called `name`.
    pub fn tool(&self, name: &[u8]) -> Option<(usize, &ToolDecl)> {
        self.parts
            .tools
            .iter()
            .enumerate()
            .find(|(_, t)| t.offer.name == name)
    }

    /// The user turn from which the tool `name` is offered (packet
    /// HAR-LATE): its [`LaterTool::from_turn`], or 1 for every other tool.
    pub fn offered_from(&self, name: &[u8]) -> u32 {
        self.parts
            .policy
            .turns
            .as_ref()
            .and_then(|t| t.later_tools.iter().find(|l| l.name == name))
            .map_or(1, |l| l.from_turn)
    }

    /// The tools a request made while the model answers user turn
    /// `user_turn` offers, in the plan's order: every declared tool whose
    /// [`LoopPlan::offered_from`] is at most `user_turn` (a plan with no
    /// turn policy answers turn 1 throughout).
    pub fn offers_at(&self, user_turn: u32) -> Vec<ToolOffer> {
        let user_turn = user_turn.max(1);
        self.parts
            .tools
            .iter()
            .filter(|t| self.offered_from(&t.offer.name) <= user_turn)
            .map(|t| t.offer.clone())
            .collect()
    }

    /// The canonical encoding (the `plan` production in the module docs).
    pub fn encode(&self) -> Vec<u8> {
        let p = &self.parts;
        let mut out = Vec::new();
        out.extend_from_slice(LOOP_PLAN_MAGIC);
        let later = p
            .policy
            .turns
            .as_ref()
            .is_some_and(|t| !t.later_tools.is_empty());
        let pins = p.policy.graph.is_some_and(|g| g.symbol_pins);
        let typed = offers_typed(p.tools.iter().map(|t| &t.offer));
        let no_finish = p.policy.turns.as_ref().is_some_and(|t| t.no_finish);
        let wall_end = p.policy.live.is_some_and(|l| l.read_before_end);
        let version = match (&p.archive, &p.verifier) {
            _ if p.policy.plan_first.is_some() => LOOP_PLAN_VERSION_PLAN_FIRST,
            _ if p.policy.turn_start_reset.is_some() => LOOP_PLAN_VERSION_TURN_START_RESET,
            _ if p.policy.lean_reset => LOOP_PLAN_VERSION_LEAN_RESET,
            _ if p.policy.acting.is_some() => LOOP_PLAN_VERSION_ACTING,
            _ if p.policy.governed => LOOP_PLAN_VERSION_GOVERNED,
            _ if p.policy.sealed => LOOP_PLAN_VERSION_SEALED,
            _ if p.policy.typed_calls => LOOP_PLAN_VERSION_TYPED_CALLS,
            _ if p.policy.coord.is_some() => LOOP_PLAN_VERSION_COORD,
            _ if wall_end => LOOP_PLAN_VERSION_WALL_END,
            _ if no_finish => LOOP_PLAN_VERSION_NO_FINISH,
            _ if p.policy.library.is_some() => LOOP_PLAN_VERSION_LIBRARY,
            _ if pins => LOOP_PLAN_VERSION_SYMBOL_PINS,
            _ if later => LOOP_PLAN_VERSION_LATER_TOOLS,
            _ if typed => LOOP_PLAN_VERSION_TYPED,
            _ if p.policy.turns.as_ref().is_some_and(|t| t.text_yields) => {
                LOOP_PLAN_VERSION_TEXT_YIELDS
            }
            _ if p.policy.live.is_some() => LOOP_PLAN_VERSION_LIVE,
            _ if p.policy.code.is_some() => LOOP_PLAN_VERSION_CODE,
            _ if p.policy.prefix_stable => LOOP_PLAN_VERSION_PREFIX,
            _ if p.policy.turns.is_some() => LOOP_PLAN_VERSION_TURNS,
            _ if p.policy.has_scope() => LOOP_PLAN_VERSION_SCOPE,
            _ if p.policy.workspace.is_some() || p.policy.graph.is_some() => LOOP_PLAN_VERSION_WORK,
            _ if p.policy.reset.is_some() => LOOP_PLAN_VERSION_RESET,
            _ if !p.policy.is_empty() => LOOP_PLAN_VERSION_POLICY,
            (_, Some(_)) => LOOP_PLAN_VERSION_VERIFIER,
            (Some(_), None) => LOOP_PLAN_VERSION_ARCHIVE,
            (None, None) => LOOP_PLAN_VERSION,
        };
        out.extend_from_slice(&version.to_le_bytes());
        put_bytes(&mut out, &p.system);
        put_bytes(&mut out, &p.task);
        put_u32(&mut out, p.tools.len());
        // Versions 14 and 15 keep version 13's layout: every parameter is
        // written as `param13`, typed or not.
        let param13 = version >= LOOP_PLAN_VERSION_TYPED;
        for tool in &p.tools {
            put_tool_decl(&mut out, tool, param13);
        }
        put_sampling(&mut out, &p.sampling);
        put_budget(&mut out, &p.budget);
        put_u32(&mut out, p.retry.max_attempts as usize);
        out.extend_from_slice(&p.retry.first_wait_millis.to_le_bytes());
        out.extend_from_slice(&p.retry.max_wait_millis.to_le_bytes());
        for text in [
            &p.texts.time_warning,
            &p.texts.time_up,
            &p.texts.idle_continue,
            &p.texts.repeat_warning,
            &p.texts.truncated,
        ] {
            put_bytes(&mut out, text);
        }
        put_u32(&mut out, p.notices.len());
        for rule in &p.notices {
            match rule.when {
                NoticeWhen::TurnsRemaining(n) => {
                    put_u8(&mut out, 0x01);
                    out.extend_from_slice(&n.to_le_bytes());
                }
                NoticeWhen::TurnsUsedPermille(m) => {
                    put_u8(&mut out, 0x02);
                    out.extend_from_slice(&m.to_le_bytes());
                }
            }
            put_bytes(&mut out, &rule.text);
        }
        out.extend_from_slice(&p.result_clip_bytes.to_le_bytes());
        put_u32(&mut out, p.capabilities.grants().len());
        for grant in p.capabilities.grants() {
            out.extend_from_slice(&grant.encode());
        }
        if version == LOOP_PLAN_VERSION_TYPED {
            put_typed_tail(&mut out, p);
            return out;
        }
        if version == LOOP_PLAN_VERSION_COORD || version >= LOOP_PLAN_VERSION_TYPED_CALLS {
            // Packet COORD-1: version 18's layout with the session end and
            // the model end each written either way, then the coordination
            // policy; packet KIT-3: that policy as an option.
            put_typed_tail(&mut out, p);
            put_later(&mut out, &p.policy);
            put_u8(
                &mut out,
                if pins {
                    PIN_RULE_SYMBOLS
                } else {
                    PIN_RULE_WHOLE
                },
            );
            match &p.policy.library {
                None => put_u8(&mut out, 0x01),
                Some(library) => {
                    put_u8(&mut out, 0x02);
                    put_library(&mut out, library);
                }
            }
            put_u8(
                &mut out,
                if no_finish {
                    SESSION_END_AT_SOURCE
                } else {
                    SESSION_END_FINISH
                },
            );
            put_u8(
                &mut out,
                if wall_end {
                    MODEL_END_READS_CONTROL
                } else {
                    MODEL_END_NONE
                },
            );
            if version >= LOOP_PLAN_VERSION_TYPED_CALLS {
                put_u8(&mut out, 0x01 + u8::from(p.policy.coord.is_some()));
            }
            if version >= LOOP_PLAN_VERSION_SEALED {
                put_u8(&mut out, 0x01 + u8::from(p.policy.typed_calls));
            }
            if version >= LOOP_PLAN_VERSION_GOVERNED {
                put_u8(&mut out, 0x01 + u8::from(p.policy.sealed));
            }
            if version >= LOOP_PLAN_VERSION_LEAN_RESET {
                put_u8(&mut out, 0x01 + u8::from(p.policy.governed));
                put_u8(&mut out, 0x01 + u8::from(p.policy.acting.is_some()));
            }
            if version >= LOOP_PLAN_VERSION_PLAN_FIRST {
                put_u8(&mut out, 0x01 + u8::from(p.policy.lean_reset));
                put_u8(
                    &mut out,
                    0x01 + u8::from(p.policy.turn_start_reset.is_some()),
                );
            }
            if let Some(past_runs) = &p.policy.acting {
                put_digest(&mut out, past_runs);
            }
            if let Some(permille) = p.policy.turn_start_reset {
                out.extend_from_slice(&permille.to_le_bytes());
            }
            if let Some(tranche) = p.policy.plan_first {
                out.extend_from_slice(&tranche.to_le_bytes());
            }
            if let Some(coord) = &p.policy.coord {
                put_coord(&mut out, coord);
            }
            return out;
        }
        if version == LOOP_PLAN_VERSION_NO_FINISH || version == LOOP_PLAN_VERSION_WALL_END {
            // Packet HAR-SUITE-TOOLS: version 16's layout with the library
            // as an option, then the session end. Packet HAR-WALL-END:
            // version 18 is that layout, then the model end.
            put_typed_tail(&mut out, p);
            put_later(&mut out, &p.policy);
            put_u8(
                &mut out,
                if pins {
                    PIN_RULE_SYMBOLS
                } else {
                    PIN_RULE_WHOLE
                },
            );
            match &p.policy.library {
                None => put_u8(&mut out, 0x01),
                Some(library) => {
                    put_u8(&mut out, 0x02);
                    put_library(&mut out, library);
                }
            }
            put_u8(&mut out, SESSION_END_AT_SOURCE);
            if version == LOOP_PLAN_VERSION_WALL_END {
                put_u8(&mut out, MODEL_END_READS_CONTROL);
            }
            return out;
        }
        if version == LOOP_PLAN_VERSION_LATER_TOOLS
            || version == LOOP_PLAN_VERSION_SYMBOL_PINS
            || version == LOOP_PLAN_VERSION_LIBRARY
        {
            put_typed_tail(&mut out, p);
            put_later(&mut out, &p.policy);
            if version == LOOP_PLAN_VERSION_SYMBOL_PINS {
                put_u8(&mut out, PIN_RULE_SYMBOLS);
            }
            if let (LOOP_PLAN_VERSION_LIBRARY, Some(library)) = (version, &p.policy.library) {
                // Packet LIB-PORT: the pin rule either way, then the
                // library.
                put_u8(
                    &mut out,
                    if pins {
                        PIN_RULE_SYMBOLS
                    } else {
                        PIN_RULE_WHOLE
                    },
                );
                put_library(&mut out, library);
            }
            return out;
        }
        if version == LOOP_PLAN_VERSION_POLICY
            || version == LOOP_PLAN_VERSION_RESET
            || version == LOOP_PLAN_VERSION_WORK
            || version == LOOP_PLAN_VERSION_SCOPE
            || version == LOOP_PLAN_VERSION_TURNS
            || version == LOOP_PLAN_VERSION_PREFIX
            || version == LOOP_PLAN_VERSION_CODE
            || version == LOOP_PLAN_VERSION_LIVE
            || version == LOOP_PLAN_VERSION_TEXT_YIELDS
        {
            match &p.archive {
                None => put_u8(&mut out, 0x01),
                Some(a) => {
                    put_u8(&mut out, 0x02);
                    put_archive(&mut out, a);
                }
            }
            match &p.verifier {
                None => put_u8(&mut out, 0x01),
                Some(v) => {
                    put_u8(&mut out, 0x02);
                    put_bytes(&mut out, &v.name);
                }
            }
            put_policy(&mut out, &p.policy);
            if version == LOOP_PLAN_VERSION_WORK
                || version == LOOP_PLAN_VERSION_SCOPE
                || version == LOOP_PLAN_VERSION_TURNS
                || version == LOOP_PLAN_VERSION_PREFIX
                || version == LOOP_PLAN_VERSION_CODE
                || version == LOOP_PLAN_VERSION_LIVE
                || version == LOOP_PLAN_VERSION_TEXT_YIELDS
            {
                put_work(&mut out, &p.policy);
                if version != LOOP_PLAN_VERSION_WORK {
                    put_scope(&mut out, &p.policy);
                }
                if version == LOOP_PLAN_VERSION_PREFIX
                    || version == LOOP_PLAN_VERSION_CODE
                    || version == LOOP_PLAN_VERSION_LIVE
                    || version == LOOP_PLAN_VERSION_TEXT_YIELDS
                {
                    match &p.policy.turns {
                        None => put_u8(&mut out, 0x01),
                        Some(turns) => {
                            put_u8(&mut out, 0x02);
                            put_turns(&mut out, turns);
                        }
                    }
                    if version == LOOP_PLAN_VERSION_CODE {
                        put_code(&mut out, &p.policy);
                    }
                    if let (LOOP_PLAN_VERSION_LIVE, Some(live)) = (version, &p.policy.live) {
                        match &p.policy.code {
                            None => put_u8(&mut out, 0x01),
                            Some(_) => {
                                put_u8(&mut out, 0x02);
                                put_code(&mut out, &p.policy);
                            }
                        }
                        out.extend_from_slice(&live.summary_grace_millis.to_le_bytes());
                    }
                    if version == LOOP_PLAN_VERSION_TEXT_YIELDS {
                        // Packet HAR-YIELD: the code and live policies as
                        // options, then the turn end.
                        match &p.policy.code {
                            None => put_u8(&mut out, 0x01),
                            Some(_) => {
                                put_u8(&mut out, 0x02);
                                put_code(&mut out, &p.policy);
                            }
                        }
                        match &p.policy.live {
                            None => put_u8(&mut out, 0x01),
                            Some(live) => {
                                put_u8(&mut out, 0x02);
                                out.extend_from_slice(&live.summary_grace_millis.to_le_bytes());
                            }
                        }
                        put_u8(&mut out, TURN_END_TEXT_REPLY);
                    }
                } else if let Some(turns) = &p.policy.turns {
                    put_turns(&mut out, turns);
                }
            } else if let Some(reset) = &p.policy.reset {
                put_reset(&mut out, reset);
            }
            return out;
        }
        match (&p.archive, &p.verifier) {
            (Some(a), None) => put_archive(&mut out, a),
            (archive, Some(v)) => {
                match archive {
                    None => put_u8(&mut out, 0x01),
                    Some(a) => {
                        put_u8(&mut out, 0x02);
                        put_archive(&mut out, a);
                    }
                }
                put_bytes(&mut out, &v.name);
            }
            (None, None) => {}
        }
        out
    }

    /// Reads a plan back and applies every rule of [`LoopPlan::new`]. Refuses,
    /// with the byte offset, anything malformed.
    pub fn decode(bytes: &[u8]) -> Result<LoopPlan, OmError> {
        let mut r = Reader::for_site(bytes, 0, "harness.loop.decode");
        let version = plan_header(&mut r)?;
        let system = r.text("system", 0, MAX_PLAN_TEXT_BYTES)?;
        let task = r.text("task", 0, MAX_PLAN_TEXT_BYTES)?;
        let tool_count = r.count("tools", MAX_TOOLS)?;
        let mut tools = Vec::with_capacity(tool_count);
        let typed = version == LOOP_PLAN_VERSION_TYPED;
        let param13 = version >= LOOP_PLAN_VERSION_TYPED;
        for _ in 0..tool_count {
            tools.push(read_tool_decl(&mut r, param13)?);
        }
        let sampling = read_sampling(&mut r)?;
        let budget = read_budget(&mut r)?;
        let max_attempts = r.u32("retry attempts")?;
        let first_wait_millis = r.u64("retry first wait")?;
        let max_wait_millis = r.u64("retry max wait")?;
        let retry = RetryPolicy {
            max_attempts,
            first_wait_millis,
            max_wait_millis,
        };
        let mut wording = Vec::new();
        for field in [
            "time warning",
            "time up",
            "idle continue",
            "repeat warning",
            "truncated",
        ] {
            let at = r.at();
            let text = r.text("wording", 0, MAX_WORDING_BYTES)?;
            need_utf8(&r, at, field, &text)?;
            wording.push(text);
        }
        let mut wording = wording.into_iter();
        let mut next = || {
            wording
                .next()
                .expect("five wordings were read just above, and five are taken")
        };
        let texts = LoopTexts {
            time_warning: next(),
            time_up: next(),
            idle_continue: next(),
            repeat_warning: next(),
            truncated: next(),
        };
        let notice_count = r.count("notices", MAX_NOTICES)?;
        let mut notices = Vec::with_capacity(notice_count);
        for _ in 0..notice_count {
            let (at, tag) = r.tag("notice condition")?;
            let when = match tag {
                0x01 => NoticeWhen::TurnsRemaining(r.u32("turns remaining")?),
                0x02 => NoticeWhen::TurnsUsedPermille(r.u16("turns used permille")?),
                other => return Err(r.unknown_tag("notice condition", at, other)),
            };
            let at = r.at();
            let text = r.text("notice text", 0, MAX_WORDING_BYTES)?;
            need_utf8(&r, at, "notice text", &text)?;
            notices.push(NoticeRule { when, text });
        }
        let result_clip_bytes = r.u32("result clip")?;
        let grants_at = r.at();
        let grant_count = r.count("capabilities", MAX_CAPABILITIES)?;
        let mut grants: Vec<Capability> = Vec::with_capacity(grant_count);
        for _ in 0..grant_count {
            let at = r.at();
            let grant = crate::ir::harness::read_capability(&mut r)?;
            if let Some(previous) = grants.last() {
                if grant.tool <= previous.tool {
                    return Err(r.refuse_at(
                        at,
                        "capabilities are not strictly ascending by tool, or a tool is granted twice",
                        format!("capability={}", grants.len()),
                    ));
                }
            }
            grants.push(grant);
        }
        let capabilities = CapabilitySet::new(grants).map_err(|cause| {
            r.refuse_at(
                grants_at,
                "the capabilities of the plan are not usable",
                format!("cause=\"{cause}\""),
            )
        })?;
        let mut policy = RunPolicy::default();
        let (archive, verifier) = match version {
            LOOP_PLAN_VERSION_TYPED => read_typed_tail(&mut r, &mut policy)?,
            LOOP_PLAN_VERSION_COORD
            | LOOP_PLAN_VERSION_TYPED_CALLS
            | LOOP_PLAN_VERSION_SEALED
            | LOOP_PLAN_VERSION_GOVERNED
            | LOOP_PLAN_VERSION_ACTING
            | LOOP_PLAN_VERSION_LEAN_RESET
            | LOOP_PLAN_VERSION_TURN_START_RESET
            | LOOP_PLAN_VERSION_PLAN_FIRST => {
                // Packet COORD-1: version 18's layout with the session end
                // and the model end each as written, then the coordination
                // policy. The version is the coordination policy. Packet
                // KIT-3: version 20 has it as an option.
                let read = read_typed_tail(&mut r, &mut policy)?;
                let at = r.at();
                let later = read_later(&mut r)?;
                if !later.is_empty() {
                    match &mut policy.turns {
                        Some(turns) => turns.later_tools = later,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                "a plan that offers a tool from a later user turn and has no turn policy",
                                format!("later_tools={}, turns=none", later.len()),
                            ))
                        }
                    }
                }
                let (at, tag) = r.tag("pin rule")?;
                match tag {
                    PIN_RULE_WHOLE => {}
                    PIN_RULE_SYMBOLS => match &mut policy.graph {
                        Some(g) => g.symbol_pins = true,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                &format!("a version {version} plan whose resets pin symbols and that has no graph policy"),
                                "graph=none",
                            ))
                        }
                    },
                    other => return Err(r.unknown_tag("pin rule", at, other)),
                }
                let (at, tag) = r.tag("plan library")?;
                match tag {
                    0x01 => {}
                    0x02 => policy.library = Some(read_library(&mut r)?),
                    other => return Err(r.unknown_tag("plan library", at, other)),
                }
                let (at, tag) = r.tag("session end")?;
                match tag {
                    SESSION_END_FINISH => {}
                    SESSION_END_AT_SOURCE => match &mut policy.turns {
                        Some(turns) => turns.no_finish = true,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                &format!("a version {version} plan whose session ends at the turn source and that has no turn policy"),
                                "turns=none",
                            ))
                        }
                    },
                    other => return Err(r.unknown_tag("session end", at, other)),
                }
                let (at, tag) = r.tag("model end")?;
                match tag {
                    MODEL_END_NONE => {}
                    MODEL_END_READS_CONTROL => match &mut policy.live {
                        Some(live) => live.read_before_end = true,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                &format!("a version {version} plan whose model end reads the run control and that has no live policy"),
                                "live=none",
                            ))
                        }
                    },
                    other => return Err(r.unknown_tag("model end", at, other)),
                }
                policy.typed_calls = version == LOOP_PLAN_VERSION_TYPED_CALLS;
                let coord = if version == LOOP_PLAN_VERSION_COORD {
                    true
                } else {
                    let (at, tag) = r.tag("plan coordination")?;
                    match tag {
                        0x01 => false,
                        0x02 => true,
                        other => return Err(r.unknown_tag("plan coordination", at, other)),
                    }
                };
                if version >= LOOP_PLAN_VERSION_SEALED {
                    policy.sealed = true;
                    let (at, tag) = r.tag("plan typed calls")?;
                    policy.typed_calls = match tag {
                        0x01 => false,
                        0x02 => true,
                        other => return Err(r.unknown_tag("plan typed calls", at, other)),
                    };
                }
                if version >= LOOP_PLAN_VERSION_GOVERNED {
                    // Packet GOV: version 21's layout with the seal as an
                    // option; the version is the governed flag.
                    policy.governed = true;
                    let (at, tag) = r.tag("plan sealed")?;
                    policy.sealed = match tag {
                        0x01 => false,
                        0x02 => true,
                        other => return Err(r.unknown_tag("plan sealed", at, other)),
                    };
                    let mut acting = version == LOOP_PLAN_VERSION_ACTING;
                    if version >= LOOP_PLAN_VERSION_LEAN_RESET {
                        policy.lean_reset = true;
                        for (what, flag) in [
                            ("plan governed", &mut policy.governed),
                            ("plan acting", &mut acting),
                        ] {
                            let (at, tag) = r.tag(what)?;
                            *flag = match tag {
                                0x01 => false,
                                0x02 => true,
                                other => return Err(r.unknown_tag(what, at, other)),
                            };
                        }
                    }
                    let mut has_tsr = version == LOOP_PLAN_VERSION_TURN_START_RESET;
                    if version >= LOOP_PLAN_VERSION_PLAN_FIRST {
                        for (what, flag) in [
                            ("plan lean reset", &mut policy.lean_reset),
                            ("plan turn start reset", &mut has_tsr),
                        ] {
                            let (at, tag) = r.tag(what)?;
                            *flag = match tag {
                                0x01 => false,
                                0x02 => true,
                                other => return Err(r.unknown_tag(what, at, other)),
                            };
                        }
                    }
                    if acting {
                        policy.acting = Some(r.digest("plan past runs")?);
                    }
                    if has_tsr {
                        policy.turn_start_reset = Some(r.u16("plan turn start reset")?);
                    }
                    if version >= LOOP_PLAN_VERSION_PLAN_FIRST {
                        policy.plan_first = Some(r.u64("plan first tranche")?);
                    }
                }
                if coord {
                    policy.coord = Some(read_coord(&mut r)?);
                }
                read
            }
            LOOP_PLAN_VERSION_NO_FINISH | LOOP_PLAN_VERSION_WALL_END => {
                // Packet HAR-SUITE-TOOLS: version 16's layout with the
                // library as an option, then the session end. The version
                // is the missing finish tool. Packet HAR-WALL-END: version
                // 18 is that layout, then the model end.
                let read = read_typed_tail(&mut r, &mut policy)?;
                let at = r.at();
                let later = read_later(&mut r)?;
                if !later.is_empty() {
                    match &mut policy.turns {
                        Some(turns) => turns.later_tools = later,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                "a plan that offers a tool from a later user turn and has no turn policy",
                                format!("later_tools={}, turns=none", later.len()),
                            ))
                        }
                    }
                }
                let (at, tag) = r.tag("pin rule")?;
                match tag {
                    PIN_RULE_WHOLE => {}
                    PIN_RULE_SYMBOLS => match &mut policy.graph {
                        Some(g) => g.symbol_pins = true,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                &format!("a version {version} plan whose resets pin symbols and that has no graph policy"),
                                "graph=none",
                            ))
                        }
                    },
                    other => return Err(r.unknown_tag("pin rule", at, other)),
                }
                let (at, tag) = r.tag("plan library")?;
                match tag {
                    0x01 => {}
                    0x02 => policy.library = Some(read_library(&mut r)?),
                    other => return Err(r.unknown_tag("plan library", at, other)),
                }
                let (at, tag) = r.tag("session end")?;
                if tag != SESSION_END_AT_SOURCE {
                    return Err(r.unknown_tag("session end", at, tag));
                }
                match &mut policy.turns {
                    Some(turns) => turns.no_finish = true,
                    None => {
                        return Err(r.refuse_at(
                            at,
                            &format!("a version {version} plan with no turn policy (the turn source's end closes its run)"),
                            "turns=none",
                        ))
                    }
                }
                if version == LOOP_PLAN_VERSION_WALL_END {
                    let (at, tag) = r.tag("model end")?;
                    if tag != MODEL_END_READS_CONTROL {
                        return Err(r.unknown_tag("model end", at, tag));
                    }
                    match &mut policy.live {
                        Some(live) => live.read_before_end = true,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                "a version 18 plan with no live policy (its model end is a reading of the live policy)",
                                "live=none",
                            ))
                        }
                    }
                }
                read
            }
            LOOP_PLAN_VERSION_LATER_TOOLS
            | LOOP_PLAN_VERSION_SYMBOL_PINS
            | LOOP_PLAN_VERSION_LIBRARY => {
                let read = read_typed_tail(&mut r, &mut policy)?;
                let at = r.at();
                let later = read_later(&mut r)?;
                if version == LOOP_PLAN_VERSION_LATER_TOOLS && later.is_empty() {
                    // One plan, one byte string: a plan with no later tool
                    // is version 1 to 13.
                    return Err(r.refuse_at(
                        at,
                        "a version 14 plan that offers no tool from a later user turn",
                        "later_tools=0",
                    ));
                }
                if !later.is_empty() {
                    match &mut policy.turns {
                        Some(turns) => turns.later_tools = later,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                "a plan that offers a tool from a later user turn and has no turn policy",
                                format!("later_tools={}, turns=none", later.len()),
                            ))
                        }
                    }
                }
                if version == LOOP_PLAN_VERSION_SYMBOL_PINS {
                    let (at, tag) = r.tag("pin rule")?;
                    if tag != PIN_RULE_SYMBOLS {
                        return Err(r.unknown_tag("pin rule", at, tag));
                    }
                    match &mut policy.graph {
                        Some(g) => g.symbol_pins = true,
                        None => {
                            return Err(r.refuse_at(
                                at,
                                "a version 15 plan with no graph policy (its resets pin symbols)",
                                "graph=none",
                            ))
                        }
                    }
                }
                if version == LOOP_PLAN_VERSION_LIBRARY {
                    // Packet LIB-PORT: the pin rule either way, then the
                    // library. The version is the library policy.
                    let (at, tag) = r.tag("pin rule")?;
                    match tag {
                        PIN_RULE_WHOLE => {}
                        PIN_RULE_SYMBOLS => match &mut policy.graph {
                            Some(g) => g.symbol_pins = true,
                            None => {
                                return Err(r.refuse_at(
                                    at,
                                    "a version 16 plan whose resets pin symbols and that has no graph policy",
                                    "graph=none",
                                ))
                            }
                        },
                        other => return Err(r.unknown_tag("pin rule", at, other)),
                    }
                    policy.library = Some(read_library(&mut r)?);
                }
                read
            }
            LOOP_PLAN_VERSION_POLICY
            | LOOP_PLAN_VERSION_RESET
            | LOOP_PLAN_VERSION_WORK
            | LOOP_PLAN_VERSION_SCOPE
            | LOOP_PLAN_VERSION_TURNS
            | LOOP_PLAN_VERSION_PREFIX
            | LOOP_PLAN_VERSION_CODE
            | LOOP_PLAN_VERSION_LIVE
            | LOOP_PLAN_VERSION_TEXT_YIELDS => {
                let (at, tag) = r.tag("policy plan archive")?;
                let archive = match tag {
                    0x01 => None,
                    0x02 => Some(read_archive(&mut r)?),
                    other => return Err(r.unknown_tag("policy plan archive", at, other)),
                };
                let (at, tag) = r.tag("policy plan verifier")?;
                let verifier = match tag {
                    0x01 => None,
                    0x02 => Some(FinishVerifier {
                        name: r.text("verifier name", 1, MAX_NAME_BYTES)?,
                    }),
                    other => return Err(r.unknown_tag("policy plan verifier", at, other)),
                };
                let at = r.at();
                policy = read_policy(&mut r)?;
                if version == LOOP_PLAN_VERSION_RESET {
                    policy.reset = Some(read_reset(&mut r)?);
                }
                if version == LOOP_PLAN_VERSION_PREFIX
                    || version == LOOP_PLAN_VERSION_CODE
                    || version == LOOP_PLAN_VERSION_LIVE
                    || version == LOOP_PLAN_VERSION_TEXT_YIELDS
                {
                    // Version 9: the version 6 and 7 tails as written (empty
                    // is allowed), then the turns as an option. The version
                    // is the prefix-stable policy. Version 10 (packet
                    // CODE-4) is version 9 and then the code policy.
                    // Version 11 (packet HAR-LIVE) is version 9, then the
                    // code policy as an option, then the live policy.
                    read_work(&mut r, &mut policy)?;
                    read_scope(&mut r, &mut policy)?;
                    let (at, tag) = r.tag("plan turns")?;
                    policy.turns = match tag {
                        0x01 => None,
                        0x02 => Some(read_turns(&mut r)?),
                        other => return Err(r.unknown_tag("plan turns", at, other)),
                    };
                    policy.prefix_stable = true;
                    if version == LOOP_PLAN_VERSION_CODE {
                        read_code(&mut r, &mut policy)?;
                    }
                    if version == LOOP_PLAN_VERSION_LIVE {
                        let (at, tag) = r.tag("plan code")?;
                        match tag {
                            0x01 => {}
                            0x02 => read_code(&mut r, &mut policy)?,
                            other => return Err(r.unknown_tag("plan code", at, other)),
                        }
                        policy.live = Some(LivePolicy {
                            summary_grace_millis: r.u64("summary grace milliseconds")?,
                            read_before_end: false,
                        });
                    }
                    if version == LOOP_PLAN_VERSION_TEXT_YIELDS {
                        // Version 12 (packet HAR-YIELD): version 9, then the
                        // code and live policies as options, then the turn
                        // end. The version is the text yield: a version 12
                        // plan without turns is not one plan's bytes.
                        let (at, tag) = r.tag("plan code")?;
                        match tag {
                            0x01 => {}
                            0x02 => read_code(&mut r, &mut policy)?,
                            other => return Err(r.unknown_tag("plan code", at, other)),
                        }
                        let (at, tag) = r.tag("plan live")?;
                        match tag {
                            0x01 => {}
                            0x02 => {
                                policy.live = Some(LivePolicy {
                                    summary_grace_millis: r.u64("summary grace milliseconds")?,
                                    read_before_end: false,
                                })
                            }
                            other => return Err(r.unknown_tag("plan live", at, other)),
                        }
                        let (at, tag) = r.tag("turn end")?;
                        if tag != TURN_END_TEXT_REPLY {
                            return Err(r.unknown_tag("turn end", at, tag));
                        }
                        match &mut policy.turns {
                            Some(turns) => turns.text_yields = true,
                            None => {
                                return Err(r.refuse_at(
                                    at,
                                    "a version 12 plan with no turn policy (its text yields end user turns)",
                                    "turns=none",
                                ))
                            }
                        }
                    }
                } else if version == LOOP_PLAN_VERSION_TURNS {
                    // Version 8: the version 6 and 7 tails, each as written
                    // (empty is allowed: the turns alone make the version),
                    // then the turns.
                    read_work(&mut r, &mut policy)?;
                    read_scope(&mut r, &mut policy)?;
                    policy.turns = Some(read_turns(&mut r)?);
                } else if version == LOOP_PLAN_VERSION_WORK || version == LOOP_PLAN_VERSION_SCOPE {
                    let work_at = r.at();
                    read_work(&mut r, &mut policy)?;
                    if version == LOOP_PLAN_VERSION_SCOPE {
                        let scope_at = r.at();
                        read_scope(&mut r, &mut policy)?;
                        if !policy.has_scope() {
                            // One plan, one byte string.
                            return Err(r.refuse_at(
                                scope_at,
                                "a version 7 plan whose workspace carries no exclusion and that names no slice",
                                "exclusions=0, slice=none",
                            ));
                        }
                    } else if policy.workspace.is_none() && policy.graph.is_none() {
                        // One plan, one byte string.
                        return Err(r.refuse_at(
                            work_at,
                            "a version 6 plan that names neither a workspace nor a graph policy",
                            "workspace=none, graph=none",
                        ));
                    }
                }
                if policy.is_empty() {
                    // One plan, one byte string: a plan that asks nothing
                    // is version 1, 2 or 3.
                    return Err(r.refuse_at(
                        at,
                        "a version 4 plan whose policy asks nothing",
                        "policy=empty",
                    ));
                }
                (archive, verifier)
            }
            LOOP_PLAN_VERSION_ARCHIVE => (Some(read_archive(&mut r)?), None),
            LOOP_PLAN_VERSION_VERIFIER => {
                let (at, tag) = r.tag("finish verifier archive")?;
                let archive = match tag {
                    0x01 => None,
                    0x02 => Some(read_archive(&mut r)?),
                    other => return Err(r.unknown_tag("finish verifier archive", at, other)),
                };
                let name = r.text("verifier name", 1, MAX_NAME_BYTES)?;
                (archive, Some(FinishVerifier { name }))
            }
            _ => (None, None),
        };
        let parts = LoopPlanParts {
            system,
            task,
            tools,
            sampling,
            budget,
            retry,
            texts,
            notices,
            result_clip_bytes,
            capabilities,
            archive,
            verifier,
            policy,
        };
        // Offsets cannot be kept for rules over a whole plan; the first one
        // broken is named at the start of the plan body.
        check_parts(&parts)
            .map_err(|(what, detail)| r.refuse_at(LOOP_PLAN_MAGIC.len() + 2, &what, detail))?;
        if typed && !offers_typed(parts.tools.iter().map(|t| &t.offer)) {
            // One plan, one byte string: a plan with no typed parameter is
            // version 1 to 12.
            return Err(r.refuse_at(
                LOOP_PLAN_MAGIC.len(),
                "a version 13 plan that declares no typed parameter",
                "typed=0",
            ));
        }
        r.finish("loop plan")?;
        Ok(LoopPlan { parts })
    }
}

fn put_archive(out: &mut Vec<u8>, a: &ArchivePolicy) {
    out.extend_from_slice(&a.trigger_permille.to_le_bytes());
    out.extend_from_slice(&a.keep_recent_turns.to_le_bytes());
    put_bytes(out, &a.pointer_text);
}

fn read_archive(r: &mut Reader<'_>) -> Result<ArchivePolicy, OmError> {
    let trigger_permille = r.u16("archive trigger permille")?;
    let keep_recent_turns = r.u32("archive keep recent turns")?;
    let at = r.at();
    let pointer_text = r.text("archive pointer text", 0, MAX_WORDING_BYTES)?;
    need_utf8(r, at, "archive pointer text", &pointer_text)?;
    Ok(ArchivePolicy {
        trigger_permille,
        keep_recent_turns,
        pointer_text,
    })
}

fn put_reset(out: &mut Vec<u8>, p: &ResetPolicy) {
    out.extend_from_slice(&p.trigger_permille.to_le_bytes());
    out.extend_from_slice(&p.budget_permille.to_le_bytes());
    out.extend_from_slice(&p.readback_limit.to_le_bytes());
}

fn read_reset(r: &mut Reader<'_>) -> Result<ResetPolicy, OmError> {
    Ok(ResetPolicy {
        trigger_permille: r.u16("reset trigger permille")?,
        budget_permille: r.u16("reset budget permille")?,
        readback_limit: r.u32("readback limit")?,
    })
}

/// The version 6 tail (packet CTX-2): reset, workspace and graph policy,
/// each an option.
fn put_work(out: &mut Vec<u8>, p: &RunPolicy) {
    match &p.reset {
        None => put_u8(out, 0x01),
        Some(reset) => {
            put_u8(out, 0x02);
            put_reset(out, reset);
        }
    }
    match &p.workspace {
        None => put_u8(out, 0x01),
        Some(w) => {
            put_u8(out, 0x02);
            put_bytes(out, &w.name);
            put_bytes(out, &w.commit);
        }
    }
    match &p.graph {
        None => put_u8(out, 0x01),
        Some(g) => {
            put_u8(out, 0x02);
            out.extend_from_slice(&g.depth.to_le_bytes());
            out.extend_from_slice(&g.file_budget_permille.to_le_bytes());
        }
    }
}

fn read_work(r: &mut Reader<'_>, policy: &mut RunPolicy) -> Result<(), OmError> {
    let (at, tag) = r.tag("work plan reset")?;
    policy.reset = match tag {
        0x01 => None,
        0x02 => Some(read_reset(r)?),
        other => return Err(r.unknown_tag("work plan reset", at, other)),
    };
    let (at, tag) = r.tag("work plan workspace")?;
    policy.workspace = match tag {
        0x01 => None,
        0x02 => Some(WorkspaceRef {
            name: r.text("workspace name", 0, MAX_NAME_BYTES)?,
            commit: r.text("workspace commit", 0, 32)?,
            exclusions: Vec::new(),
        }),
        other => return Err(r.unknown_tag("work plan workspace", at, other)),
    };
    let (at, tag) = r.tag("work plan graph")?;
    policy.graph = match tag {
        0x01 => None,
        0x02 => Some(GraphPolicy {
            depth: r.u32("graph depth")?,
            file_budget_permille: r.u16("graph file budget")?,
            symbol_pins: false,
        }),
        other => return Err(r.unknown_tag("work plan graph", at, other)),
    };
    Ok(())
}

/// The version 7 tail (packet CTX-3), after the version 6 tail:
///
/// ```text
/// scope     = exclusion_count:u32 (<= 256) exclusion*  (strictly ascending)
///             slice:(0x01 none | 0x02 name:bytes decomposition:digest slice:digest
///                    interior_count:u32 rule:bytes* boundary_count:u32 rule:bytes*
///                    new_count:u32 rule:bytes*)
/// exclusion = (0x01 path | 0x02 name | 0x03 name_prefix | 0x04 name_suffix) bytes
/// ```
///
/// The exclusions are the workspace's; a slice needs a workspace.
fn put_scope(out: &mut Vec<u8>, p: &RunPolicy) {
    let exclusions: &[Exclusion] = match &p.workspace {
        Some(w) => &w.exclusions,
        None => &[],
    };
    put_u32(out, exclusions.len());
    for e in exclusions {
        put_u8(out, e.tag());
        put_bytes(out, e.bytes());
    }
    match &p.slice {
        None => put_u8(out, 0x01),
        Some(sl) => {
            put_u8(out, 0x02);
            put_bytes(out, &sl.name);
            put_digest(out, &sl.decomposition);
            put_digest(out, &sl.slice);
            for rules in [&sl.interior, &sl.boundary, &sl.new] {
                put_u32(out, rules.len());
                for rule in rules {
                    put_bytes(out, rule);
                }
            }
        }
    }
}

fn read_scope(r: &mut Reader<'_>, policy: &mut RunPolicy) -> Result<(), OmError> {
    let at = r.at();
    let count = r.u32("exclusion count")? as usize;
    if count > MAX_EXCLUSIONS {
        return Err(r.refuse_at(
            at,
            "more exclusions than a workspace may carry",
            format!("count={count}, max={MAX_EXCLUSIONS}"),
        ));
    }
    let mut exclusions = Vec::with_capacity(count);
    for _ in 0..count {
        let (at, tag) = r.tag("exclusion")?;
        let bytes = r.text("exclusion bytes", 0, MAX_WORKSPACE_PATH_BYTES)?;
        exclusions.push(match tag {
            0x01 => Exclusion::Path(bytes),
            0x02 => Exclusion::Name(bytes),
            0x03 => Exclusion::NamePrefix(bytes),
            0x04 => Exclusion::NameSuffix(bytes),
            other => return Err(r.unknown_tag("exclusion", at, other)),
        });
    }
    match &mut policy.workspace {
        Some(w) => w.exclusions = exclusions,
        None if exclusions.is_empty() => {}
        None => {
            return Err(r.refuse_at(
                at,
                "a version 7 plan carries exclusions and names no workspace",
                format!("exclusions={count}"),
            ))
        }
    }
    let (at, tag) = r.tag("plan slice")?;
    policy.slice = match tag {
        0x01 => None,
        0x02 => {
            let name = r.text("slice name", 0, MAX_NAME_BYTES)?;
            let decomposition = r.digest("decomposition digest")?;
            let slice = r.digest("slice digest")?;
            let mut lists: [Vec<Vec<u8>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for list in lists.iter_mut() {
                let lat = r.at();
                let n = r.u32("slice rule count")? as usize;
                if n > MAX_SLICE_RULES {
                    return Err(r.refuse_at(
                        lat,
                        "more slice rules than a slice may hold",
                        format!("count={n}, max={MAX_SLICE_RULES}"),
                    ));
                }
                for _ in 0..n {
                    list.push(r.text("slice rule", 0, MAX_WORKSPACE_PATH_BYTES + 1)?);
                }
            }
            let [interior, boundary, new] = lists;
            Some(SliceRef {
                name,
                decomposition,
                slice,
                interior,
                boundary,
                new,
                interior_symbols: Vec::new(),
                boundary_symbols: Vec::new(),
            })
        }
        other => return Err(r.unknown_tag("plan slice", at, other)),
    };
    Ok(())
}

/// The version 8 tail (packet HAR-TURN), after the version 7 tail:
///
/// ```text
/// turns  = 0x01 listed count:u32 (< MAX_USER_TURNS) text:bytes*  (turn 2 first)
///        | 0x02 port name:bytes (1 ..= 64, [A-Za-z0-9_-])
/// ```
fn put_turns(out: &mut Vec<u8>, t: &TurnPolicy) {
    match &t.source {
        TurnSource::Listed(list) => {
            put_u8(out, 0x01);
            put_u32(out, list.len());
            for text in list {
                put_bytes(out, text);
            }
        }
        TurnSource::Port { name } => {
            put_u8(out, 0x02);
            put_bytes(out, name);
        }
    }
}

fn read_turns(r: &mut Reader<'_>) -> Result<TurnPolicy, OmError> {
    let (at, tag) = r.tag("turn source")?;
    let source = match tag {
        0x01 => {
            let n = r.count("listed user turns", MAX_USER_TURNS as usize - 1)?;
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                list.push(r.text("user turn", 0, MAX_USER_TURN_BYTES)?);
            }
            TurnSource::Listed(list)
        }
        0x02 => TurnSource::Port {
            name: r.text("turn port name", 0, MAX_NAME_BYTES)?,
        },
        other => return Err(r.unknown_tag("turn source", at, other)),
    };
    Ok(TurnPolicy {
        source,
        text_yields: false,
        later_tools: Vec::new(),
        no_finish: false,
    })
}

/// The `later` production of a version 14 or 15 plan (packet HAR-LATE):
///
/// ```text
/// later = count:u32 (<= 64) (name:bytes (1 ..= 64) from_turn:u32 (2 ..= 1024))*
///         (strictly ascending by name; each names a declared tool)
/// ```
///
/// The rules on the entries are [`LoopPlan::new`]'s, checked once the plan
/// is whole.
fn put_later(out: &mut Vec<u8>, p: &RunPolicy) {
    let later: &[LaterTool] = match &p.turns {
        Some(t) => &t.later_tools,
        None => &[],
    };
    put_u32(out, later.len());
    for l in later {
        put_bytes(out, &l.name);
        out.extend_from_slice(&l.from_turn.to_le_bytes());
    }
}

fn read_later(r: &mut Reader<'_>) -> Result<Vec<LaterTool>, OmError> {
    let n = r.count("later tools", MAX_TOOLS)?;
    let mut later = Vec::with_capacity(n);
    for _ in 0..n {
        later.push(LaterTool {
            name: r.text("later tool name", 0, MAX_NAME_BYTES)?,
            from_turn: r.u32("later tool turn")?,
        });
    }
    Ok(later)
}

/// The `library` production of a version 16 plan (packet LIB-PORT):
/// `library:digest host:bytes max_hits:u32 max_shown_bytes:u32`. The rules
/// on the fields are [`LoopPlan::new`]'s, checked once the plan is whole.
fn put_library(out: &mut Vec<u8>, l: &LibraryPolicy) {
    put_digest(out, &l.library);
    put_bytes(out, &l.host);
    out.extend_from_slice(&l.max_hits.to_le_bytes());
    out.extend_from_slice(&l.max_shown_bytes.to_le_bytes());
}

/// The `coord` production of a version 19 plan (packet COORD-1), as
/// stated on [`CoordPolicy`]. The rules on the fields are
/// [`LoopPlan::new`]'s, checked once the plan is whole; the silence rule's
/// tag is refused here.
fn put_coord(out: &mut Vec<u8>, c: &CoordPolicy) {
    put_bytes(out, &c.agent);
    out.extend_from_slice(&c.answer_wait_millis.to_le_bytes());
    put_u8(out, c.on_silence.tag());
    out.extend_from_slice(&c.max_redesigns.to_le_bytes());
    out.extend_from_slice(&c.same_approach_limit.to_le_bytes());
    put_bool(out, c.nudges);
}

fn read_coord(r: &mut Reader<'_>) -> Result<CoordPolicy, OmError> {
    let agent = r.text("coord agent", 0, MAX_NAME_BYTES)?;
    let answer_wait_millis = r.u64("coord answer wait milliseconds")?;
    let (at, tag) = r.tag("coord silence rule")?;
    let on_silence = match tag {
        0x01 => OnSilence::Own,
        0x02 => OnSilence::Close,
        other => return Err(r.unknown_tag("coord silence rule", at, other)),
    };
    Ok(CoordPolicy {
        agent,
        answer_wait_millis,
        on_silence,
        max_redesigns: r.u32("coord max redesigns")?,
        same_approach_limit: r.u32("coord same approach limit")?,
        nudges: r.bool_("coord nudges")?,
    })
}

fn read_library(r: &mut Reader<'_>) -> Result<LibraryPolicy, OmError> {
    Ok(LibraryPolicy {
        library: r.digest("library identity")?,
        host: r.text("library host", 0, MAX_LIBRARY_HOST_BYTES)?,
        max_hits: r.u32("library max hits")?,
        max_shown_bytes: r.u32("library max shown bytes")?,
    })
}

/// The `code` production of a version 10 plan (packet CODE-4):
/// `graph:digest c_family:bool max_seams:u32`, then, when
/// the plan names a slice, its interior and its boundary symbol rules, each
/// list a `u32` count and `(path:bytes name:bytes)*`.
fn put_code(out: &mut Vec<u8>, p: &RunPolicy) {
    let Some(code) = &p.code else {
        return;
    };
    put_digest(out, &code.graph);
    put_bool(out, code.c_family);
    out.extend_from_slice(&code.max_seams.to_le_bytes());
    if let Some(sl) = &p.slice {
        for rules in [&sl.interior_symbols, &sl.boundary_symbols] {
            put_u32(out, rules.len());
            for rule in rules {
                put_bytes(out, &rule.path);
                put_bytes(out, &rule.name);
            }
        }
    }
}

fn read_code(r: &mut Reader<'_>, policy: &mut RunPolicy) -> Result<(), OmError> {
    let graph = r.digest("code graph digest")?;
    let c_family = r.bool_("code c_family")?;
    let max_seams = r.u32("code max seams")?;
    policy.code = Some(CodePolicy {
        graph,
        c_family,
        max_seams,
    });
    if let Some(sl) = &mut policy.slice {
        let mut lists: [Vec<SymbolRule>; 2] = [Vec::new(), Vec::new()];
        for list in lists.iter_mut() {
            let lat = r.at();
            let n = r.u32("slice symbol count")? as usize;
            if n > MAX_SLICE_SYMBOLS {
                return Err(r.refuse_at(
                    lat,
                    "more symbol rules than a slice may hold",
                    format!("count={n}, max={MAX_SLICE_SYMBOLS}"),
                ));
            }
            for _ in 0..n {
                let path = r.text("symbol rule path", 0, MAX_WORKSPACE_PATH_BYTES)?;
                let name = r.text("symbol rule name", 0, MAX_SYMBOL_RULE_NAME_BYTES)?;
                list.push(SymbolRule { path, name });
            }
        }
        let [interior, boundary] = lists;
        sl.interior_symbols = interior;
        sl.boundary_symbols = boundary;
    }
    Ok(())
}

/// The tail of a version 13 plan (packet HAR-OFFER), after the
/// capabilities: every field of every earlier tail, each as written or as
/// an option, so any policy can stand beside a typed parameter.
///
/// ```text
/// typed_tail = archive:(0x01 none | 0x02 archive)  verifier:(0x01 none | 0x02 name:bytes)
///              policy  work  scope  turns:(0x01 none | 0x02 turns)
///              prefix_stable:bool  code:(0x01 none | 0x02 code)
///              live:(0x01 none | 0x02 summary_grace_millis:u64)  text_yields:bool
/// ```
fn put_typed_tail(out: &mut Vec<u8>, p: &LoopPlanParts) {
    match &p.archive {
        None => put_u8(out, 0x01),
        Some(a) => {
            put_u8(out, 0x02);
            put_archive(out, a);
        }
    }
    match &p.verifier {
        None => put_u8(out, 0x01),
        Some(v) => {
            put_u8(out, 0x02);
            put_bytes(out, &v.name);
        }
    }
    put_policy(out, &p.policy);
    put_work(out, &p.policy);
    put_scope(out, &p.policy);
    match &p.policy.turns {
        None => put_u8(out, 0x01),
        Some(turns) => {
            put_u8(out, 0x02);
            put_turns(out, turns);
        }
    }
    put_bool(out, p.policy.prefix_stable);
    match &p.policy.code {
        None => put_u8(out, 0x01),
        Some(_) => {
            put_u8(out, 0x02);
            put_code(out, &p.policy);
        }
    }
    match &p.policy.live {
        None => put_u8(out, 0x01),
        Some(live) => {
            put_u8(out, 0x02);
            out.extend_from_slice(&live.summary_grace_millis.to_le_bytes());
        }
    }
    put_bool(out, p.policy.turns.as_ref().is_some_and(|t| t.text_yields));
}

fn read_typed_tail(
    r: &mut Reader<'_>,
    policy: &mut RunPolicy,
) -> Result<(Option<ArchivePolicy>, Option<FinishVerifier>), OmError> {
    let (at, tag) = r.tag("typed plan archive")?;
    let archive = match tag {
        0x01 => None,
        0x02 => Some(read_archive(r)?),
        other => return Err(r.unknown_tag("typed plan archive", at, other)),
    };
    let (at, tag) = r.tag("typed plan verifier")?;
    let verifier = match tag {
        0x01 => None,
        0x02 => Some(FinishVerifier {
            name: r.text("verifier name", 1, MAX_NAME_BYTES)?,
        }),
        other => return Err(r.unknown_tag("typed plan verifier", at, other)),
    };
    *policy = read_policy(r)?;
    read_work(r, policy)?;
    read_scope(r, policy)?;
    let (at, tag) = r.tag("plan turns")?;
    policy.turns = match tag {
        0x01 => None,
        0x02 => Some(read_turns(r)?),
        other => return Err(r.unknown_tag("plan turns", at, other)),
    };
    policy.prefix_stable = r.bool_("prefix stable")?;
    let (at, tag) = r.tag("plan code")?;
    match tag {
        0x01 => {}
        0x02 => read_code(r, policy)?,
        other => return Err(r.unknown_tag("plan code", at, other)),
    }
    let (at, tag) = r.tag("plan live")?;
    match tag {
        0x01 => {}
        0x02 => {
            policy.live = Some(LivePolicy {
                summary_grace_millis: r.u64("summary grace milliseconds")?,
                read_before_end: false,
            })
        }
        other => return Err(r.unknown_tag("plan live", at, other)),
    }
    let at = r.at();
    if r.bool_("text yields")? {
        match &mut policy.turns {
            Some(turns) => turns.text_yields = true,
            None => {
                return Err(r.refuse_at(
                    at,
                    "a plan with text yields and no turn policy",
                    "turns=none",
                ))
            }
        }
    }
    Ok((archive, verifier))
}

fn put_policy(out: &mut Vec<u8>, p: &RunPolicy) {
    put_bool(out, p.hooks);
    match &p.phases {
        None => put_u8(out, 0x01),
        Some(ph) => {
            put_u8(out, 0x02);
            put_u32(out, ph.build_tools.len());
            for name in &ph.build_tools {
                put_bytes(out, name);
            }
        }
    }
    match &p.attempts {
        None => put_u8(out, 0x01),
        Some(a) => {
            put_u8(out, 0x02);
            out.extend_from_slice(&a.stall_limit.to_le_bytes());
        }
    }
    match &p.memory {
        None => put_u8(out, 0x01),
        Some(m) => {
            put_u8(out, 0x02);
            put_bytes(out, &m.name);
            out.extend_from_slice(&m.recall_limit.to_le_bytes());
        }
    }
}

fn read_policy(r: &mut Reader<'_>) -> Result<RunPolicy, OmError> {
    let hooks = r.bool_("hooks")?;
    let (at, tag) = r.tag("phases")?;
    let phases = match tag {
        0x01 => None,
        0x02 => {
            let n = r.count("build tools", MAX_BUILD_TOOLS)?;
            let mut build_tools = Vec::with_capacity(n);
            for _ in 0..n {
                build_tools.push(r.text("build tool name", 0, MAX_NAME_BYTES)?);
            }
            Some(PhasePolicy { build_tools })
        }
        other => return Err(r.unknown_tag("phases", at, other)),
    };
    let (at, tag) = r.tag("attempts")?;
    let attempts = match tag {
        0x01 => None,
        0x02 => Some(AttemptPolicy {
            stall_limit: r.u32("stall limit")?,
        }),
        other => return Err(r.unknown_tag("attempts", at, other)),
    };
    let (at, tag) = r.tag("memory")?;
    let memory = match tag {
        0x01 => None,
        0x02 => Some(MemoryRef {
            name: r.text("memory name", 0, MAX_NAME_BYTES)?,
            recall_limit: r.u32("recall limit")?,
        }),
        other => return Err(r.unknown_tag("memory", at, other)),
    };
    Ok(RunPolicy {
        typed_calls: false,
        sealed: false,
        governed: false,
        acting: None,
        lean_reset: false,
        turn_start_reset: None,
        hooks,
        phases,
        attempts,
        memory,
        reset: None,
        workspace: None,
        graph: None,
        slice: None,
        turns: None,
        prefix_stable: false,
        code: None,
        live: None,
        library: None,
        coord: None,
        plan_first: None,
    })
}

/// Reads the plan's magic and version: version 1 (no archive policy and no
/// verifier), version 2 (an archive policy follows the capabilities) or
/// version 3 (a finish verifier, and an archive policy only if its tag says so).
fn plan_header(r: &mut Reader<'_>) -> Result<u16, OmError> {
    let at = r.at();
    if r.take(LOOP_PLAN_MAGIC.len(), "kind tag")? != LOOP_PLAN_MAGIC {
        return Err(r.refuse_at(
            at,
            "the input is not a loop plan encoding",
            format!("expected={}", String::from_utf8_lossy(LOOP_PLAN_MAGIC)),
        ));
    }
    let at = r.at();
    let found = r.u16("version")?;
    if found != LOOP_PLAN_VERSION
        && found != LOOP_PLAN_VERSION_ARCHIVE
        && found != LOOP_PLAN_VERSION_VERIFIER
        && found != LOOP_PLAN_VERSION_POLICY
        && found != LOOP_PLAN_VERSION_RESET
        && found != LOOP_PLAN_VERSION_WORK
        && found != LOOP_PLAN_VERSION_SCOPE
        && found != LOOP_PLAN_VERSION_TURNS
        && found != LOOP_PLAN_VERSION_PREFIX
        && found != LOOP_PLAN_VERSION_CODE
        && found != LOOP_PLAN_VERSION_LIVE
        && found != LOOP_PLAN_VERSION_TEXT_YIELDS
        && found != LOOP_PLAN_VERSION_TYPED
        && found != LOOP_PLAN_VERSION_LATER_TOOLS
        && found != LOOP_PLAN_VERSION_SYMBOL_PINS
        && found != LOOP_PLAN_VERSION_LIBRARY
        && found != LOOP_PLAN_VERSION_NO_FINISH
        && found != LOOP_PLAN_VERSION_WALL_END
        && found != LOOP_PLAN_VERSION_COORD
        && found != LOOP_PLAN_VERSION_TYPED_CALLS
        && found != LOOP_PLAN_VERSION_SEALED
        && found != LOOP_PLAN_VERSION_GOVERNED
        && found != LOOP_PLAN_VERSION_ACTING
        && found != LOOP_PLAN_VERSION_LEAN_RESET
        && found != LOOP_PLAN_VERSION_TURN_START_RESET
        && found != LOOP_PLAN_VERSION_PLAN_FIRST
    {
        return Err(r.refuse_at(
            at,
            "unknown loop plan encoding version",
            format!(
                "version={found}, supported={LOOP_PLAN_VERSION},{LOOP_PLAN_VERSION_ARCHIVE},{LOOP_PLAN_VERSION_VERIFIER},{LOOP_PLAN_VERSION_POLICY},{LOOP_PLAN_VERSION_RESET},{LOOP_PLAN_VERSION_WORK},{LOOP_PLAN_VERSION_SCOPE},{LOOP_PLAN_VERSION_TURNS},{LOOP_PLAN_VERSION_PREFIX},{LOOP_PLAN_VERSION_CODE},{LOOP_PLAN_VERSION_LIVE},{LOOP_PLAN_VERSION_TEXT_YIELDS},{LOOP_PLAN_VERSION_TYPED},{LOOP_PLAN_VERSION_LATER_TOOLS},{LOOP_PLAN_VERSION_SYMBOL_PINS},{LOOP_PLAN_VERSION_LIBRARY},{LOOP_PLAN_VERSION_NO_FINISH},{LOOP_PLAN_VERSION_WALL_END},{LOOP_PLAN_VERSION_COORD},{LOOP_PLAN_VERSION_TYPED_CALLS},{LOOP_PLAN_VERSION_SEALED},{LOOP_PLAN_VERSION_GOVERNED},{LOOP_PLAN_VERSION_ACTING},{LOOP_PLAN_VERSION_LEAN_RESET},{LOOP_PLAN_VERSION_TURN_START_RESET},{LOOP_PLAN_VERSION_PLAN_FIRST}"
            ),
        ));
    }
    Ok(found)
}

type Broken = (String, String);

fn broken(what: &str, detail: impl fmt::Display) -> Broken {
    (what.to_string(), detail.to_string())
}

fn check_params(tool: usize, params: &[ParamDecl]) -> Result<(), Broken> {
    check_decls(tool, params, b"", 0)
}

/// The path of a declaration under `prefix`: `a`, `a.b`, `a[].b`.
fn decl_path(prefix: &[u8], name: &[u8]) -> Vec<u8> {
    let mut path = prefix.to_vec();
    if !path.is_empty() {
        path.push(b'.');
    }
    path.extend_from_slice(name);
    path
}

/// The rules of one list of parameters, or of one object's members, at
/// `nesting` arrays and objects below the tool.
fn check_decls(
    tool: usize,
    params: &[ParamDecl],
    prefix: &[u8],
    nesting: usize,
) -> Result<(), Broken> {
    if params.len() > MAX_PARAMS {
        return Err(broken(
            "more parameters than the limit",
            format!(
                "tool={tool}, path={}, count={}, max={MAX_PARAMS}",
                shown(prefix),
                params.len()
            ),
        ));
    }
    let mut previous: Option<&[u8]> = None;
    for (at, p) in params.iter().enumerate() {
        if !valid_name(&p.name) {
            return Err(broken(
                "a parameter name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("tool={tool}, param={at}, name={}", shown(&p.name)),
            ));
        }
        if let Some(prev) = previous {
            if p.name.as_slice() <= prev {
                return Err(broken(
                    "parameters are not strictly ascending by name",
                    format!("tool={tool}, param={at}, name={}", shown(&p.name)),
                ));
            }
        }
        previous = Some(&p.name);
        if p.description.len() > MAX_PARAM_DESCRIPTION_BYTES || !is_utf8(&p.description) {
            return Err(broken(
                "a parameter description is too long or not UTF-8",
                format!(
                    "tool={tool}, param={at}, len={}, max={MAX_PARAM_DESCRIPTION_BYTES}",
                    p.description.len()
                ),
            ));
        }
        let path = decl_path(prefix, &p.name);
        check_type(tool, &p.ty, &path, nesting)?;
        if let Some(format) = &p.format {
            if !matches!(p.ty, ParamType::Str { .. } | ParamType::StrEnum { .. }) {
                return Err(broken(
                    "a parameter that is not a string states a format",
                    format!("tool={tool}, path={}", shown(&path)),
                ));
            }
            if !valid_name(format) {
                return Err(broken(
                    "a format is not 1 to 64 bytes of [A-Za-z0-9_-]",
                    format!(
                        "tool={tool}, path={}, format={}",
                        shown(&path),
                        shown(format)
                    ),
                ));
            }
        }
        if let Some(default) = &p.default {
            check_value_shape(default, 0).map_err(|why| {
                broken(
                    "a parameter's default is not a value a plan can hold",
                    format!("tool={tool}, path={}, why={why}", shown(&path)),
                )
            })?;
            if let Err((at_path, why)) = crate::ir::tool_args::check_value(&p.ty, default, &path) {
                return Err(broken(
                    "a parameter's default is not a value of its type",
                    format!("tool={tool}, path={}, why={why:?}", shown(&at_path)),
                ));
            }
        }
    }
    Ok(())
}

/// The rules of one type at `path`, `nesting` arrays and objects below the
/// tool.
fn check_type(tool: usize, ty: &ParamType, path: &[u8], nesting: usize) -> Result<(), Broken> {
    match ty {
        ParamType::Str { max_bytes } if *max_bytes == 0 || *max_bytes > (1 << 20) => {
            return Err(broken(
                "a string parameter's byte limit is outside 1 ..= 1048576",
                format!("tool={tool}, path={}, max_bytes={max_bytes}", shown(path)),
            ));
        }
        ParamType::Int { lo, hi } if lo > hi => {
            return Err(broken(
                "an integer parameter's lower bound is above its upper bound",
                format!("tool={tool}, path={}, lo={lo}, hi={hi}", shown(path)),
            ));
        }
        ParamType::Str { .. } | ParamType::Int { .. } | ParamType::Bool => {}
        ParamType::Number { min, max } => {
            let read = |bound: &Option<Vec<u8>>| {
                match bound {
                None => Ok(None),
                Some(text) => crate::ir::tool_args::read_number(text).map(Some).ok_or_else(|| {
                    broken(
                        "a number bound is not a JSON number of at most 64 bytes with an exponent of at most six digits",
                        format!("tool={tool}, path={}, bound={}", shown(path), shown(text)),
                    )
                }),
            }
            };
            if let (Some(lo), Some(hi)) = (read(min)?, read(max)?) {
                if crate::ir::tool_args::compare(&lo, &hi) == std::cmp::Ordering::Greater {
                    return Err(broken(
                        "a number parameter's minimum is above its maximum",
                        format!("tool={tool}, path={}", shown(path)),
                    ));
                }
            }
        }
        ParamType::StrEnum { values } => {
            if values.is_empty() || values.len() > MAX_ENUM_VALUES {
                return Err(broken(
                    "an enum's value count is outside 1 ..= 256",
                    format!("tool={tool}, path={}, count={}", shown(path), values.len()),
                ));
            }
            for (i, v) in values.iter().enumerate() {
                if v.len() > MAX_ENUM_VALUE_BYTES || !is_utf8(v) {
                    return Err(broken(
                        "an enum value is longer than 1024 bytes or not UTF-8",
                        format!("tool={tool}, path={}, value={i}", shown(path)),
                    ));
                }
                if values[..i].contains(v) {
                    return Err(broken(
                        "an enum lists one value twice",
                        format!("tool={tool}, path={}, value={}", shown(path), shown(v)),
                    ));
                }
            }
        }
        ParamType::IntEnum { values } => {
            if values.is_empty() || values.len() > MAX_ENUM_VALUES {
                return Err(broken(
                    "an enum's value count is outside 1 ..= 256",
                    format!("tool={tool}, path={}, count={}", shown(path), values.len()),
                ));
            }
            for (i, v) in values.iter().enumerate() {
                if values[..i].contains(v) {
                    return Err(broken(
                        "an enum lists one value twice",
                        format!("tool={tool}, path={}, value={v}", shown(path)),
                    ));
                }
            }
        }
        ParamType::Array {
            items,
            items_description,
            min_items,
            max_items,
        } => {
            nested(tool, path, nesting)?;
            if *max_items == 0 || *max_items > MAX_ARRAY_ITEMS || min_items > max_items {
                return Err(broken(
                    "an array's item bounds are not 0 <= min <= max, 1 <= max <= 4096",
                    format!(
                        "tool={tool}, path={}, min_items={min_items}, max_items={max_items}",
                        shown(path)
                    ),
                ));
            }
            if items_description.len() > MAX_PARAM_DESCRIPTION_BYTES || !is_utf8(items_description)
            {
                return Err(broken(
                    "an array's item description is too long or not UTF-8",
                    format!("tool={tool}, path={}", shown(path)),
                ));
            }
            let mut inner = path.to_vec();
            inner.extend_from_slice(b"[]");
            check_type(tool, items, &inner, nesting + 1)?;
        }
        ParamType::Object { props } => {
            nested(tool, path, nesting)?;
            check_decls(tool, props, path, nesting + 1)?;
        }
        ParamType::UncheckedObject => nested(tool, path, nesting)?,
    }
    Ok(())
}

fn nested(tool: usize, path: &[u8], nesting: usize) -> Result<(), Broken> {
    if nesting >= MAX_PARAM_NESTING {
        return Err(broken(
            "parameters nest arrays and objects deeper than 5",
            format!("tool={tool}, path={}", shown(path)),
        ));
    }
    Ok(())
}

/// The rules every argument value or default holds, whatever its type:
/// nesting at most [`MAX_VALUE_DEPTH`], map members strictly ascending,
/// a number text in JSON number grammar, no string, name or number longer
/// than [`MAX_CALL_ARGUMENT_BYTES`], no kind-only value inside a list or a
/// map.
fn check_value_shape(value: &ArgValue, depth: usize) -> Result<(), &'static str> {
    if depth > MAX_VALUE_DEPTH {
        return Err("nested deeper than 64");
    }
    match value {
        ArgValue::Str(s) | ArgValue::Num(s) if s.len() > MAX_CALL_ARGUMENT_BYTES => {
            Err("a string or number text longer than 1 MiB")
        }
        ArgValue::Num(text) if !crate::ir::tool_args::is_number_grammar(text) => {
            Err("a number text that is not JSON number grammar")
        }
        ArgValue::Other(_) if depth > 0 => Err("a kind-only value inside a list or a map"),
        ArgValue::List(items) => items
            .iter()
            .try_for_each(|item| check_value_shape(item, depth + 1)),
        ArgValue::Map(members) => {
            for pair in members.windows(2) {
                if pair[1].0 <= pair[0].0 {
                    return Err("map members not strictly ascending by name");
                }
            }
            for (name, item) in members {
                if name.len() > MAX_CALL_ARGUMENT_BYTES {
                    return Err("a member name longer than 1 MiB");
                }
                check_value_shape(item, depth + 1)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The rules of the module documentation, in encoding order.
pub fn check_offer(index: usize, offer: &ToolOffer) -> Result<(), (String, String)> {
    if !valid_name(&offer.name) {
        return Err(broken(
            "a tool name is not 1 to 64 bytes of [A-Za-z0-9_-]",
            format!("tool={index}, name={}", shown(&offer.name)),
        ));
    }
    if offer.description.len() > MAX_TOOL_DESCRIPTION_BYTES || !is_utf8(&offer.description) {
        return Err(broken(
            "a tool description is too long or not UTF-8",
            format!(
                "tool={index}, len={}, max={MAX_TOOL_DESCRIPTION_BYTES}",
                offer.description.len()
            ),
        ));
    }
    check_params(index, &offer.params)
}

/// True when `params` are exactly required strings with these names, in
/// this (ascending) order.
fn exactly_strings(params: &[ParamDecl], names: &[&[u8]]) -> bool {
    params.len() == names.len()
        && params.iter().zip(names).all(|(p, name)| {
            p.name.as_slice() == *name && matches!(p.ty, ParamType::Str { .. }) && p.required
        })
}

/// Every string parameter's limit is at most `max` bytes.
fn strings_within(params: &[ParamDecl], max: usize) -> bool {
    params.iter().all(|p| match p.ty {
        ParamType::Str { max_bytes } => max_bytes as usize <= max,
        _ => true,
    })
}

/// The finish parameters of a plan with an attempt policy (packet LOOP-2):
/// `answers` (a required integer from 0), `cause` and `changes` (required
/// strings) and `summary` (an optional string).
fn attempt_finish_params(params: &[ParamDecl]) -> bool {
    match params {
        [a, c, h, s] => {
            a.name == b"answers"
                && matches!(a.ty, ParamType::Int { lo, .. } if lo >= 0)
                && a.required
                && exactly_strings(&[c.clone(), h.clone()], &[b"cause", b"changes"])
                && s.name == b"summary"
                && matches!(s.ty, ParamType::Str { .. })
                && !s.required
        }
        _ => false,
    }
}

fn check_tool(index: usize, tool: &ToolDecl, attempts: bool) -> Result<(), Broken> {
    check_offer(index, &tool.offer)?;
    match &tool.target {
        ToolTarget::Finish if attempts => {
            if !attempt_finish_params(&tool.offer.params) {
                return Err(broken(
                    "under an attempt policy the finish tool takes exactly answers (a required integer from 0), cause and changes (required strings) and summary (an optional string)",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Finish => {
            let ok = match tool.offer.params.as_slice() {
                [] => true,
                [p] => p.name == b"summary" && matches!(p.ty, ParamType::Str { .. }) && !p.required,
                _ => false,
            };
            if !ok {
                return Err(broken(
                    "the finish tool takes at most an optional string parameter named summary",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Research => {
            if !exactly_strings(&tool.offer.params, &[b"finding", b"question", b"source"])
                || !strings_within(&tool.offer.params, MAX_NOTE_FIELD_BYTES)
            {
                return Err(broken(
                    "the research tool takes exactly three required strings of at most 16384 bytes, finding, question and source",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Hypothesis => {
            if !exactly_strings(&tool.offer.params, &[b"claim", b"refuted_if", b"test"])
                || !strings_within(&tool.offer.params, MAX_NOTE_FIELD_BYTES)
            {
                return Err(broken(
                    "the hypothesis tool takes exactly three required strings of at most 16384 bytes, claim, refuted_if and test",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::MemoryCommit => {
            // Packet PIN-1 (C65): an optional boolean `pin` may come first.
            let params = match tool.offer.params.as_slice() {
                [p, rest @ ..]
                    if p.name == b"pin" && matches!(p.ty, ParamType::Bool) && !p.required =>
                {
                    rest
                }
                all => all,
            };
            if !exactly_strings(params, &[b"summary"])
                || !strings_within(&tool.offer.params, MAX_MEMORY_TEXT_BYTES)
            {
                return Err(broken(
                    "the memory commit tool takes exactly one required string of at most 65536 bytes, summary, after an optional boolean pin",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::MemoryRecall => {
            if !exactly_strings(&tool.offer.params, &[b"query"]) {
                return Err(broken(
                    "the memory recall tool takes exactly one required string, query",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Restate => {
            if !exactly_strings(
                &tool.offer.params,
                &[b"attempts", b"gates", b"goal", b"next_step"],
            ) || !strings_within(&tool.offer.params, MAX_RESTATE_FIELD_BYTES as usize)
            {
                return Err(broken(
                    "the restate tool takes exactly four required strings of at most 65536 bytes, attempts, gates, goal and next_step",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::FileRead => {
            let line = |p: &ParamDecl, name: &[u8]| {
                p.name == name
                    && matches!(p.ty, ParamType::Int { lo, .. } if lo >= 1)
                    && !p.required
            };
            let ok = if let [f, l, path] = tool.offer.params.as_slice() {
                line(f, b"first")
                    && line(l, b"last")
                    && exactly_strings(std::slice::from_ref(path), &[b"path"])
            } else {
                false
            };
            if !ok {
                return Err(broken(
                    "the file read tool takes exactly first and last (optional integers from 1) and path (a required string)",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::GraphWalk => {
            if !exactly_strings(&tool.offer.params, &[b"link", b"node"]) {
                return Err(broken(
                    "the graph walk tool takes exactly two required strings, link and node",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::SymbolRead | ToolTarget::SeamWalk => {
            if !exactly_strings(&tool.offer.params, &[b"name", b"path"]) {
                return Err(broken(
                    "the symbol read tool and the seam walk tool each take exactly two required strings, name and path",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::LibraryQuery => {
            if !exactly_strings(&tool.offer.params, &[b"query"])
                || !strings_within(&tool.offer.params, MAX_LIBRARY_QUERY_BYTES)
            {
                return Err(broken(
                    "the library query tool takes exactly one required string of at most 4096 bytes, query",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Propose => {
            let text = |p: &ParamDecl, name: &[u8], required: bool, max: u32| {
                p.name == name
                    && p.required == required
                    && matches!(p.ty, ParamType::Str { max_bytes } if max_bytes <= max)
            };
            let max = bus::MAX_BUS_TEXT_BYTES as u32;
            let ok = match tool.offer.params.as_slice() {
                [a, k, t, w] => {
                    text(a, b"approach", true, max)
                        && text(k, b"ask_kind", false, MAX_ASK_KIND_BYTES)
                        && text(t, b"ask_text", false, max)
                        && text(w, b"why", true, max)
                }
                [a, k, t, ord, sc, sol, w] => {
                    text(a, b"approach", true, max)
                        && text(k, b"ask_kind", false, MAX_ASK_KIND_BYTES)
                        && text(t, b"ask_text", false, max)
                        && WorkPlan::takes(&[ord.clone(), sc.clone(), sol.clone()])
                        && text(w, b"why", true, max)
                }
                _ => false,
            };
            if !ok {
                return Err(broken(
                    "the propose tool takes exactly approach (a required string of at most 16384 bytes), ask_kind (an optional string of at most 16 bytes), ask_text (an optional string of at most 16384 bytes), optional plan (under plan_first) and why (a required string of at most 16384 bytes)",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::RunPlan { .. } => {
            if !tool.offer.params.is_empty() {
                return Err(broken(
                    "the run_plan tool takes no arguments",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::ReportRecall => {
            if !exactly_strings(&tool.offer.params, &[b"cut"]) {
                return Err(broken(
                    "the report recall tool takes exactly one required string, cut",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Yield => {
            let ok = match tool.offer.params.as_slice() {
                [] => true,
                [p] => p.name == b"reply" && matches!(p.ty, ParamType::Str { .. }) && !p.required,
                _ => false,
            };
            if !ok {
                return Err(broken(
                    "the yield tool takes at most an optional string parameter named reply",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Tool(_) => {}
        ToolTarget::Work { form, .. } => {
            let ok = match form {
                WorkForm::Sent => WorkPlan::takes(&tool.offer.params),
                WorkForm::Kit(_) => tool.offer.params.iter().all(|p| {
                    p.required && matches!(p.ty, ParamType::Str { .. } | ParamType::StrEnum { .. })
                }),
            };
            if !ok {
                return Err(broken(
                    "a work tool takes a work plan's own parameters, or, for a tool of the kit, required texts only",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Recall => {
            let int_named = |p: &ParamDecl, name: &[u8]| {
                p.name == name && matches!(p.ty, ParamType::Int { .. }) && p.required
            };
            let ok = match tool.offer.params.as_slice() {
                [a, m] => int_named(a, b"archive") && int_named(m, b"message"),
                _ => false,
            };
            if !ok {
                return Err(broken(
                    "the recall tool takes exactly two required integer parameters, archive and message",
                    format!("tool={index}, params={}", tool.offer.params.len()),
                ));
            }
        }
        ToolTarget::Process(p) => {
            // Arguments are positional: the n-th parameter is the n-th
            // argument after the fixed ones. An optional parameter left out
            // would move every later one, so there is none.
            if let Some((at, optional)) = tool
                .offer
                .params
                .iter()
                .enumerate()
                .find(|(_, param)| !param.required)
            {
                return Err(broken(
                    "a process tool has an optional parameter (its arguments are positional, so every parameter is required)",
                    format!("tool={index}, param={at}, name={}", shown(&optional.name)),
                ));
            }
            if let Some((at, typed)) = tool
                .offer
                .params
                .iter()
                .enumerate()
                .find(|(_, param)| param.is_typed())
            {
                // Packet HAR-OFFER: an argument vector holds text; a list,
                // an object or a number text has no one form there.
                return Err(broken(
                    "a process tool has a parameter that is not a plain string, integer or boolean (its arguments are an argument vector)",
                    format!("tool={index}, param={at}, name={}", shown(&typed.name)),
                ));
            }
            if p.program.first() != Some(&b'/') || p.program.len() > MAX_PROCESS_FIELD_BYTES {
                return Err(broken(
                    "a process tool's program is not an absolute path of at most 4096 bytes",
                    format!("tool={index}, program={}", shown(&p.program)),
                ));
            }
            if p.fixed_args.len() > MAX_FIXED_ARGS
                || p.fixed_args
                    .iter()
                    .any(|a| a.len() > MAX_PROCESS_FIELD_BYTES)
            {
                return Err(broken(
                    "a process tool's fixed arguments are too many or too long",
                    format!("tool={index}, count={}", p.fixed_args.len()),
                ));
            }
            if let Confinement::DenyArguments(list) = &p.confinement {
                if list.is_empty()
                    || list.len() > MAX_DENY_ENTRIES
                    || list
                        .iter()
                        .any(|d| d.is_empty() || d.len() > MAX_DENY_BYTES)
                {
                    return Err(broken(
                        "a deny list is empty, too long, or holds an empty or too long entry",
                        format!("tool={index}, count={}", list.len()),
                    ));
                }
            }
            if p.max_calls == 0 || p.max_calls > MAX_TOOL_CALLS {
                return Err(broken(
                    "a process tool's max_calls is outside 1 ..= 1000000",
                    format!("tool={index}, max_calls={}", p.max_calls),
                ));
            }
            if p.wall_millis == 0 || p.wall_millis > MAX_WALL_MILLIS {
                return Err(broken(
                    "a process tool's wall budget is outside 1 ..= 86400000 ms",
                    format!("tool={index}, wall_millis={}", p.wall_millis),
                ));
            }
            if p.max_output_bytes == 0 || p.max_output_bytes > (1 << 30) {
                return Err(broken(
                    "a process tool's output bound is outside 1 ..= 1073741824",
                    format!("tool={index}, max_output_bytes={}", p.max_output_bytes),
                ));
            }
        }
    }
    Ok(())
}

fn check_parts(p: &LoopPlanParts) -> Result<(), Broken> {
    for (what, text) in [("system", &p.system), ("task", &p.task)] {
        if text.len() > MAX_PLAN_TEXT_BYTES || !is_utf8(text) {
            return Err(broken(
                "a plan text is too long or not UTF-8",
                format!(
                    "field={what}, len={}, max={MAX_PLAN_TEXT_BYTES}",
                    text.len()
                ),
            ));
        }
    }
    if p.tools.is_empty() || p.tools.len() > MAX_TOOLS {
        return Err(broken(
            "the number of tools is outside 1 ..= 64",
            format!("count={}", p.tools.len()),
        ));
    }
    let mut finish = 0usize;
    let mut recall = 0usize;
    let (mut research, mut hypothesis, mut commit, mut recollect) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut restate, mut report_recall) = (0usize, 0usize);
    let (mut file_read, mut graph_walk) = (0usize, 0usize);
    let mut yields = 0usize;
    let (mut symbol_read, mut seam_walk) = (0usize, 0usize);
    let mut library_query = 0usize;
    let mut propose = 0usize;
    for (at, tool) in p.tools.iter().enumerate() {
        check_tool(at, tool, p.policy.attempts.is_some())?;
        match tool.target {
            ToolTarget::Research => research += 1,
            ToolTarget::Hypothesis => hypothesis += 1,
            ToolTarget::MemoryCommit => commit += 1,
            ToolTarget::MemoryRecall => recollect += 1,
            ToolTarget::Restate => restate += 1,
            ToolTarget::ReportRecall => report_recall += 1,
            ToolTarget::FileRead => file_read += 1,
            ToolTarget::GraphWalk => graph_walk += 1,
            ToolTarget::Yield => yields += 1,
            ToolTarget::SymbolRead => symbol_read += 1,
            ToolTarget::SeamWalk => seam_walk += 1,
            ToolTarget::LibraryQuery => library_query += 1,
            ToolTarget::Propose => propose += 1,
            _ => {}
        }
        if p.tools[..at]
            .iter()
            .any(|t| t.offer.name == tool.offer.name)
        {
            return Err(broken(
                "two tools have one name",
                format!("tool={at}, name={}", shown(&tool.offer.name)),
            ));
        }
        if matches!(tool.target, ToolTarget::Finish) {
            finish += 1;
        }
        if matches!(tool.target, ToolTarget::Recall) {
            recall += 1;
        }
    }
    // Packet HAR-SUITE-TOOLS: a plan whose turn policy says so declares no
    // finish tool; every other plan declares exactly one.
    let no_finish = p.policy.turns.as_ref().is_some_and(|t| t.no_finish);
    if finish != usize::from(!no_finish) {
        return Err(broken(
            "a plan needs exactly one finish tool, and a plan whose turn policy ends the session at the turn source (no_finish) declares none",
            format!("finish_tools={finish}, no_finish={no_finish}"),
        ));
    }
    let wanted = usize::from(p.archive.is_some());
    if recall != wanted {
        return Err(broken(
            "a plan with an archive policy declares exactly one recall tool, and a plan without one declares none",
            format!("recall_tools={recall}, archive_policy={}", p.archive.is_some()),
        ));
    }
    if let Some(a) = &p.archive {
        if a.trigger_permille == 0 || a.trigger_permille > p.budget.window_stop_permille {
            return Err(broken(
                "the archive trigger is outside 1 ..= window_stop_permille",
                format!(
                    "trigger_permille={}, window_stop_permille={}",
                    a.trigger_permille, p.budget.window_stop_permille
                ),
            ));
        }
        if a.keep_recent_turns == 0 || a.keep_recent_turns > 1000 {
            return Err(broken(
                "the archive carving floor is outside 1 ..= 1000",
                format!("keep_recent_turns={}", a.keep_recent_turns),
            ));
        }
        if a.pointer_text.is_empty()
            || a.pointer_text.len() > MAX_WORDING_BYTES
            || !is_utf8(&a.pointer_text)
        {
            return Err(broken(
                "the archive pointer text is empty, too long or not UTF-8",
                format!("len={}, max={MAX_WORDING_BYTES}", a.pointer_text.len()),
            ));
        }
    }
    check_policy(p, research, hypothesis, commit, recollect)?;
    check_reset(p, restate, report_recall)?;
    check_work(p, file_read, graph_walk)?;
    check_turns(p, yields)?;
    check_code(p, symbol_read, seam_walk)?;
    check_library(&p.policy, library_query)?;
    check_live(&p.policy)?;
    check_coord(p, propose)?;
    let work = |t: &ToolDecl| matches!(t.target, ToolTarget::Work { .. });
    if !p.policy.typed_calls && p.tools.iter().any(work) {
        return Err(broken(
            "a plan that declares a work tool has typed calls",
            "typed_calls=false",
        ));
    }
    if let Some(v) = &p.verifier {
        if !valid_name(&v.name) {
            return Err(broken(
                "a finish verifier name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("name={}", shown(&v.name)),
            ));
        }
    }
    let s = &p.sampling;
    if s.temperature_milli > 2000
        || s.top_p_milli == 0
        || s.top_p_milli > 1000
        || s.max_output_tokens == 0
        || s.max_output_tokens > MAX_OUTPUT_TOKENS
    {
        return Err(broken(
            "sampling is outside its ranges",
            format!(
                "temperature_milli={}, top_p_milli={}, max_output_tokens={}",
                s.temperature_milli, s.top_p_milli, s.max_output_tokens
            ),
        ));
    }
    let b = &p.budget;
    let bad = |what: &str, v: u64| Err(broken(what, format!("value={v}")));
    if b.max_turns == 0 || b.max_turns > MAX_TURNS {
        return bad("max_turns is outside 1 ..= 100000", u64::from(b.max_turns));
    }
    if b.max_tool_calls == 0 || b.max_tool_calls > MAX_TOOL_CALLS {
        return bad(
            "max_tool_calls is outside 1 ..= 1000000",
            u64::from(b.max_tool_calls),
        );
    }
    if let TokenCeiling::Limit(0) = b.tokens {
        return bad(
            "a token ceiling of 0 allows nothing; use Unlimited to say none",
            0,
        );
    }
    if b.wall_millis == 0 || b.wall_millis > MAX_WALL_MILLIS {
        return bad("wall_millis is outside 1 ..= 86400000", b.wall_millis);
    }
    if b.warn_remaining_millis >= b.wall_millis {
        return bad(
            "the warning point is not inside the wall budget",
            b.warn_remaining_millis,
        );
    }
    if b.summary_max_tokens == 0 || b.summary_max_tokens > MAX_OUTPUT_TOKENS {
        return bad(
            "summary_max_tokens is outside 1 ..= 1048576",
            u64::from(b.summary_max_tokens),
        );
    }
    if b.idle_turn_limit == 0 || b.idle_turn_limit > 1000 {
        return bad(
            "idle_turn_limit is outside 1 ..= 1000",
            u64::from(b.idle_turn_limit),
        );
    }
    if b.repeat_limit < 2 || b.repeat_limit > 1000 {
        return bad(
            "repeat_limit is outside 2 ..= 1000",
            u64::from(b.repeat_limit),
        );
    }
    if b.model_call_wall_millis == 0 || b.model_call_wall_millis > MAX_WALL_MILLIS {
        return bad(
            "model_call_wall_millis is outside 1 ..= 86400000",
            b.model_call_wall_millis,
        );
    }
    if b.window_stop_permille == 0 || b.window_stop_permille > 1000 {
        return bad(
            "window_stop_permille is outside 1 ..= 1000",
            u64::from(b.window_stop_permille),
        );
    }
    let r = &p.retry;
    if r.max_attempts == 0
        || r.max_attempts > MAX_ATTEMPTS
        || r.first_wait_millis > MAX_WALL_MILLIS
        || r.max_wait_millis < r.first_wait_millis
        || r.max_wait_millis > MAX_WALL_MILLIS
    {
        return Err(broken(
            "the retry policy is outside its ranges",
            format!(
                "max_attempts={}, first_wait_millis={}, max_wait_millis={}",
                r.max_attempts, r.first_wait_millis, r.max_wait_millis
            ),
        ));
    }
    for (field, text) in [
        ("time_warning", &p.texts.time_warning),
        ("time_up", &p.texts.time_up),
        ("idle_continue", &p.texts.idle_continue),
        ("repeat_warning", &p.texts.repeat_warning),
        ("truncated", &p.texts.truncated),
    ] {
        if text.is_empty() || text.len() > MAX_WORDING_BYTES || !is_utf8(text) {
            return Err(broken(
                "a loop wording is empty, too long or not UTF-8",
                format!("field={field}, len={}, max={MAX_WORDING_BYTES}", text.len()),
            ));
        }
    }
    if p.notices.len() > MAX_NOTICES {
        return Err(broken(
            "more scheduled notices than the limit",
            format!("count={}, max={MAX_NOTICES}", p.notices.len()),
        ));
    }
    for (at, rule) in p.notices.iter().enumerate() {
        let when_ok = match rule.when {
            NoticeWhen::TurnsRemaining(n) => n >= 1,
            NoticeWhen::TurnsUsedPermille(m) => (1..=1000).contains(&m),
        };
        if !when_ok
            || rule.text.is_empty()
            || rule.text.len() > MAX_WORDING_BYTES
            || !is_utf8(&rule.text)
        {
            return Err(broken(
                "a scheduled notice has an unusable condition or wording",
                format!("notice={at}"),
            ));
        }
    }
    if p.result_clip_bytes < MIN_RESULT_CLIP_BYTES || p.result_clip_bytes > MAX_RESULT_CLIP_BYTES {
        return Err(broken(
            "the result clip is outside 256 ..= 4194304 bytes",
            format!("result_clip_bytes={}", p.result_clip_bytes),
        ));
    }
    Ok(())
}

/// The rules of a turn policy (packet HAR-TURN). `yields` is how many yield
/// tools the plan declares.
fn check_turns(p: &LoopPlanParts, yields: usize) -> Result<(), Broken> {
    let text_yields = p.policy.turns.as_ref().is_some_and(|t| t.text_yields);
    let wanted = usize::from(p.policy.turns.is_some() && !text_yields);
    if yields != wanted {
        return Err(broken(
            "a plan with a turn policy declares exactly one yield tool, a plan whose turns end with a text reply (text yields) declares none, and a plan without a turn policy declares none",
            format!(
                "yield_tools={yields}, turns={}, text_yields={text_yields}",
                p.policy.turns.is_some()
            ),
        ));
    }
    let Some(turns) = &p.policy.turns else {
        return Ok(());
    };
    if turns.text_yields && !p.policy.prefix_stable {
        // Packet HAR-YIELD: the next user turn follows the reply that
        // yielded, and nothing earlier is rewritten; that is the history of
        // version 9 and later, and the version 12 encoding is built on it.
        return Err(broken(
            "a plan whose turns end with a text reply (text yields) needs a prefix-stable history",
            "text_yields=true, prefix_stable=false",
        ));
    }
    if turns.no_finish {
        // Packet HAR-SUITE-TOOLS: with no finish tool the turn source's end
        // is the one way the session ends, so a turn ends one way too (a
        // text reply), and nothing that judges a finish has a finish to
        // judge (a finish verifier, and with it an attempt policy).
        if !turns.text_yields {
            return Err(broken(
                "a plan with no finish tool (no_finish) needs turns that end with a text reply (text yields)",
                "no_finish=true, text_yields=false",
            ));
        }
        if p.verifier.is_some() {
            return Err(broken(
                "a plan with no finish tool (no_finish) cannot name a finish verifier (it judges a finish)",
                "no_finish=true, verifier=some",
            ));
        }
        // An attempt policy needs a finish verifier (`check_policy`,
        // above), so the rule just applied rules it out too.
    }
    if p.task.is_empty() {
        return Err(broken(
            "a plan with a turn policy has an empty task (the task is user turn 1, and a user turn says something)",
            "task_len=0",
        ));
    }
    if p.archive.is_some() {
        // An archive moves the oldest messages out of the window, user
        // turns among them, and its pointer does not restate them: a later
        // user turn would leave an earlier one recallable only by an index
        // the model has to guess. A reset restates every turn instead.
        return Err(broken(
            "a plan with a turn policy cannot have an archive policy (use a reset policy: its report restates the user turns)",
            "archive=some, turns=some",
        ));
    }
    if let Some(ph) = &p.policy.phases {
        if let Some((at, name)) = ph.build_tools.iter().enumerate().find(|(_, name)| {
            p.tools
                .iter()
                .any(|t| t.offer.name == **name && matches!(t.target, ToolTarget::Yield))
        }) {
            return Err(broken(
                "a build tool names the yield tool (a yield builds nothing)",
                format!("build_tool={at}, name={}", shown(name)),
            ));
        }
    }
    check_later_tools(p, turns)?;
    match &turns.source {
        TurnSource::Listed(list) => {
            if list.len() >= MAX_USER_TURNS as usize {
                return Err(broken(
                    "more listed user turns than a session may hold (the task is turn 1)",
                    format!("listed={}, max={}", list.len(), MAX_USER_TURNS - 1),
                ));
            }
            for (i, text) in list.iter().enumerate() {
                if text.is_empty() || text.len() > MAX_USER_TURN_BYTES || !is_utf8(text) {
                    return Err(broken(
                        "a listed user turn is empty, too long or not UTF-8",
                        format!(
                            "turn={}, len={}, max={MAX_USER_TURN_BYTES}",
                            i + 2,
                            text.len()
                        ),
                    ));
                }
            }
        }
        TurnSource::Port { name } => {
            if !valid_name(name) {
                return Err(broken(
                    "a turn port name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                    format!("name={}", shown(name)),
                ));
            }
        }
    }
    Ok(())
}

/// The rules of a reset policy (packet CTX-1b). `restate` and
/// `report_recall` are how many tools of each target the plan declares.
fn check_reset(p: &LoopPlanParts, restate: usize, report_recall: usize) -> Result<(), Broken> {
    let wanted = usize::from(p.policy.reset.is_some());
    if restate != wanted {
        return Err(broken(
            "a plan with a reset policy declares exactly one restate tool, and a plan without one declares none",
            format!("restate_tools={restate}, reset={}", p.policy.reset.is_some()),
        ));
    }
    if report_recall > wanted {
        return Err(broken(
            "a plan with a reset policy declares at most one report recall tool, and a plan without one declares none",
            format!(
                "report_recall_tools={report_recall}, reset={}",
                p.policy.reset.is_some()
            ),
        ));
    }
    if p.policy.acting == Some(Digest32::ZERO) {
        return Err(broken(
            "a plan its governor acts on names the past runs it chooses from",
            "past_runs=zero",
        ));
    }
    if p.policy.acting.is_some() && !(p.policy.governed && p.policy.reset.is_some()) {
        return Err(broken(
            "a plan its governor acts on is governed and has a reset policy (the trigger is what the governor chooses)",
            format!("governed={}, reset={}", p.policy.governed, p.policy.reset.is_some()),
        ));
    }
    if p.policy.lean_reset && p.policy.reset.is_none() {
        return Err(broken(
            "a plan with a lean reset has a reset policy",
            "lean_reset=true, reset=none",
        ));
    }
    if let Some(early) = p.policy.turn_start_reset {
        let trigger = p.policy.reset.as_ref().map_or(0, |r| r.trigger_permille);
        let fits = (1..trigger).contains(&early);
        if !fits || !p.policy.lean_reset || p.policy.turns.is_none() || p.policy.governed {
            return Err(broken(
                "a reset where a user turn starts needs a lean reset, a turn policy, a trigger below the reset policy's, and no governor",
                format!(
                    "turn_start_permille={early}, trigger_permille={trigger}, lean_reset={}, turns={}, governed={}",
                    p.policy.lean_reset,
                    p.policy.turns.is_some(),
                    p.policy.governed
                ),
            ));
        }
    }
    let Some(reset) = &p.policy.reset else {
        return Ok(());
    };
    if p.archive.is_some() {
        return Err(broken(
            "a plan asks for both an archive and a reset: each replaces the history its own way, and one run has one",
            "archive=some, reset=some",
        ));
    }
    if reset.trigger_permille == 0 || reset.trigger_permille > p.budget.window_stop_permille {
        return Err(broken(
            "the reset trigger is outside 1 ..= window_stop_permille",
            format!(
                "trigger_permille={}, window_stop_permille={}",
                reset.trigger_permille, p.budget.window_stop_permille
            ),
        ));
    }
    if reset.budget_permille == 0 || reset.budget_permille >= reset.trigger_permille {
        return Err(broken(
            "the report budget is outside 1 ..< trigger_permille (a report as large as the trigger would reset again at once)",
            format!(
                "budget_permille={}, trigger_permille={}",
                reset.budget_permille, reset.trigger_permille
            ),
        ));
    }
    if reset.readback_limit == 0 || reset.readback_limit > MAX_READBACK_LIMIT {
        return Err(broken(
            "the readback limit is outside 1 ..= 8",
            format!("readback_limit={}", reset.readback_limit),
        ));
    }
    Ok(())
}

/// The rules of the tools a turn policy offers only from a later user turn
/// (packet HAR-LATE).
fn check_later_tools(p: &LoopPlanParts, turns: &TurnPolicy) -> Result<(), Broken> {
    let later = &turns.later_tools;
    if !later.is_empty() && !p.policy.prefix_stable {
        // Packet HAR-LATE: the claim that is restated is the prefix-stable
        // one; under the history of before there is nothing to restate.
        return Err(broken(
            "a tool offered from a later user turn needs a prefix-stable history (a version 14 plan is one)",
            format!("later_tools={}, prefix_stable=false", later.len()),
        ));
    }
    if later.len() > MAX_TOOLS {
        return Err(broken(
            "more tools offered from a later user turn than a plan declares",
            format!("later_tools={}, max={MAX_TOOLS}", later.len()),
        ));
    }
    for (i, l) in later.iter().enumerate() {
        if i > 0 && later[i - 1].name >= l.name {
            return Err(broken(
                "the tools offered from a later user turn are not strictly ascending by name, or one is named twice",
                format!("later_tool={i}, name={}", shown(&l.name)),
            ));
        }
        let Some(decl) = p.tools.iter().find(|t| t.offer.name == l.name) else {
            return Err(broken(
                "a tool offered from a later user turn is not a tool the plan declares",
                format!("later_tool={i}, name={}", shown(&l.name)),
            ));
        };
        if !matches!(decl.target, ToolTarget::Tool(_) | ToolTarget::Process(_)) {
            // The loop's own tools (finish, the yield, the readback, the
            // reads it answers itself) are the frame every user turn is
            // answered in; only a tool an executor answers comes later.
            return Err(broken(
                "a tool offered from a later user turn is one of the loop's own tools (only a tool an executor answers may come later)",
                format!("later_tool={i}, name={}", shown(&l.name)),
            ));
        }
        if l.from_turn < 2 || l.from_turn > MAX_USER_TURNS {
            return Err(broken(
                "a tool is offered from a user turn outside 2 ..= 1024 (turn 1 is the task, from which every other tool is offered)",
                format!("later_tool={i}, name={}, from_turn={}", shown(&l.name), l.from_turn),
            ));
        }
        if let TurnSource::Listed(list) = &turns.source {
            let last = list.len() as u32 + 1;
            if l.from_turn > last {
                return Err(broken(
                    "a tool is offered from a user turn the plan does not list (it would never be offered)",
                    format!(
                        "later_tool={i}, name={}, from_turn={}, last_turn={last}",
                        shown(&l.name),
                        l.from_turn
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// The rules of a code policy and of a slice's symbol rules (packet
/// CODE-4).
/// The rules of a live policy (packet HAR-LIVE).
fn check_live(policy: &RunPolicy) -> Result<(), Broken> {
    let Some(live) = &policy.live else {
        return Ok(());
    };
    if !policy.prefix_stable {
        return Err(broken(
            "a live policy needs a prefix-stable history (a version 11 plan is one)",
            "live=some, prefix_stable=false",
        ));
    }
    if live.summary_grace_millis < MIN_MODEL_CALL_MILLIS
        || live.summary_grace_millis > MAX_WALL_MILLIS
    {
        return Err(broken(
            "the summary grace of a live policy is outside 1_000 ..= 86_400_000 milliseconds",
            format!("summary_grace_millis={}", live.summary_grace_millis),
        ));
    }
    if live.read_before_end && !policy.turns.as_ref().is_some_and(|t| t.no_finish) {
        return Err(broken(
            "a live policy that reads the run control before a model failure closes the run (read_before_end) needs a plan with no finish tool (a version 18 plan is one)",
            "read_before_end=true, no_finish=false",
        ));
    }
    Ok(())
}

/// The rules of a library policy (packet LIB-PORT).
/// The rules of a coordination policy (packet COORD-1). `propose` is how
/// many propose tools the plan declares.
fn check_coord(p: &LoopPlanParts, propose: usize) -> Result<(), Broken> {
    let wanted = usize::from(p.policy.coord.is_some());
    if propose != wanted {
        return Err(broken(
            "a plan with a coordination policy declares exactly one propose tool, and a plan without one declares none",
            format!("propose_tools={propose}, coord={}", p.policy.coord.is_some()),
        ));
    }
    let Some(c) = &p.policy.coord else {
        if p.policy.plan_first.is_some()
            || p.tools
                .iter()
                .any(|t| matches!(t.target, ToolTarget::RunPlan { .. }))
        {
            return Err(broken(
                "plan_first and run_plan require a coordination policy",
                "coord=none",
            ));
        }
        return Ok(());
    };
    if !valid_name(&c.agent) {
        return Err(broken(
            "a coordination policy's agent name is not 1 to 64 bytes of [A-Za-z0-9_-]",
            format!("agent={}", shown(&c.agent)),
        ));
    }
    if c.answer_wait_millis > MAX_WALL_MILLIS {
        return Err(broken(
            "a coordination policy's answer wait is outside 0 ..= 86400000 ms",
            format!("answer_wait_millis={}", c.answer_wait_millis),
        ));
    }
    if c.max_redesigns == 0 || c.max_redesigns > MAX_REDESIGNS {
        return Err(broken(
            "a coordination policy's max_redesigns is outside 1 ..= 8",
            format!("max_redesigns={}", c.max_redesigns),
        ));
    }
    if c.same_approach_limit == 0 || c.same_approach_limit > MAX_STALL_LIMIT {
        return Err(broken(
            "a coordination policy's same_approach_limit is outside 1 ..= 64",
            format!("same_approach_limit={}", c.same_approach_limit),
        ));
    }
    if let Some(ph) = &p.policy.phases {
        let proposes = p
            .tools
            .iter()
            .filter(|t| matches!(t.target, ToolTarget::Propose))
            .any(|t| ph.build_tools.contains(&t.offer.name));
        if proposes {
            return Err(broken(
                "the propose tool is named a build tool (a redesign refuses build tools until the proposal is taken)",
                "build_tools holds the propose tool",
            ));
        }
    }
    let run_plans: Vec<ToolId> = p
        .tools
        .iter()
        .filter_map(|t| match t.target {
            ToolTarget::RunPlan { tool } => Some(tool),
            _ => None,
        })
        .collect();
    let propose_has_plan = p
        .tools
        .iter()
        .find(|t| matches!(t.target, ToolTarget::Propose))
        .is_some_and(|t| t.offer.params.len() == 7);
    match p.policy.plan_first {
        None => {
            if !run_plans.is_empty() || propose_has_plan {
                return Err(broken(
                    "run_plan or plan-carrying propose requires plan_first",
                    format!("run_plans={}", run_plans.len()),
                ));
            }
        }
        Some(tranche) => {
            if tranche == 0 {
                return Err(broken("plan_first tranche is 0", "tranche=0"));
            }
            if c.on_silence != OnSilence::Close {
                return Err(broken(
                    "plan_first refuses silence-as-approval (on_silence must be close)",
                    "on_silence=own",
                ));
            }
            if c.nudges {
                return Err(broken("plan_first refuses nudges", "nudges=true"));
            }
            if p.policy.turns.is_some() {
                return Err(broken("plan_first refuses a turn policy", "turns=some"));
            }
            if !p.policy.typed_calls {
                return Err(broken(
                    "plan_first requires typed_calls",
                    "typed_calls=false",
                ));
            }
            if p.tools
                .iter()
                .any(|t| matches!(t.target, ToolTarget::Process(_) | ToolTarget::Tool(_)))
            {
                return Err(broken(
                    "plan_first refuses process and MCP tools",
                    "process_or_mcp=true",
                ));
            }
            let work_sent = p.tools.iter().find_map(|t| match t.target {
                ToolTarget::Work {
                    tool,
                    form: WorkForm::Sent,
                } => Some(tool),
                _ => None,
            });
            if run_plans.len() != 1 || work_sent != run_plans.first().copied() || !propose_has_plan
            {
                return Err(broken(
                    "plan_first requires a work tool, one matching run_plan tool, and a plan-carrying propose tool",
                    format!("run_plans={}, propose_has_plan={propose_has_plan}", run_plans.len()),
                ));
            }
            let want_ceiling = tranche.checked_mul(1 + u64::from(c.max_redesigns));
            if want_ceiling.map(TokenCeiling::Limit) != Some(p.budget.tokens) {
                return Err(broken(
                    "plan_first token ceiling must equal tranche * (1 + max_redesigns)",
                    format!("tranche={tranche}, max_redesigns={}", c.max_redesigns),
                ));
            }
        }
    }
    Ok(())
}

fn check_library(policy: &RunPolicy, library_query: usize) -> Result<(), Broken> {
    let want = usize::from(policy.library.is_some());
    if library_query != want {
        return Err(broken(
            "a plan with a library policy declares exactly one library query tool, and a plan without one declares none",
            format!(
                "library_query_tools={library_query}, library={}",
                policy.library.is_some()
            ),
        ));
    }
    let Some(l) = &policy.library else {
        return Ok(());
    };
    if l.library == Digest32::ZERO {
        return Err(broken(
            "a library policy names an all-zero library identity",
            "library=0000000000000000",
        ));
    }
    if l.host.is_empty()
        || l.host.len() > MAX_LIBRARY_HOST_BYTES
        || !l
            .host
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b".:[]-".contains(b))
    {
        return Err(broken(
            "a library policy's host is not 1 to 300 bytes of [A-Za-z0-9.:[]-]",
            format!("len={}", l.host.len()),
        ));
    }
    if l.max_hits == 0 || l.max_hits > MAX_LIBRARY_HITS {
        return Err(broken(
            "a library policy's hit bound is outside 1 ..= 64",
            format!("max_hits={}", l.max_hits),
        ));
    }
    if l.max_shown_bytes < MIN_LIBRARY_SHOWN_BYTES || l.max_shown_bytes > MAX_LIBRARY_SHOWN_BYTES {
        return Err(broken(
            "a library policy's shown text bound is outside 256 ..= 262144 bytes",
            format!("max_shown_bytes={}", l.max_shown_bytes),
        ));
    }
    Ok(())
}

fn check_code(p: &LoopPlanParts, symbol_read: usize, seam_walk: usize) -> Result<(), Broken> {
    let policy = &p.policy;
    let want = usize::from(policy.code.is_some());
    if symbol_read != want || seam_walk != want {
        return Err(broken(
            "a plan with a code policy declares exactly one symbol read tool and one seam walk tool, and a plan without one declares neither",
            format!(
                "symbol_read_tools={symbol_read}, seam_walk_tools={seam_walk}, code={}",
                policy.code.is_some()
            ),
        ));
    }
    if policy.graph.is_some_and(|g| g.symbol_pins) && policy.code.is_none() {
        // Packet CODE-PIN: a symbol pin is a span of the code graph's.
        return Err(broken(
            "symbol pins need a code policy: without a code graph no symbol was read",
            "symbol_pins=true, code=none",
        ));
    }
    let symbols = policy
        .slice
        .as_ref()
        .map_or(0, |s| s.interior_symbols.len() + s.boundary_symbols.len());
    let Some(code) = &policy.code else {
        if symbols > 0 {
            return Err(broken(
                "a slice's symbol rules need a code policy: without a code graph a symbol names nothing",
                format!("symbol_rules={symbols}, code=none"),
            ));
        }
        return Ok(());
    };
    if policy.workspace.is_none() {
        return Err(broken(
            "a code policy needs a workspace: its graph is of the workspace's files",
            "code=some, workspace=none",
        ));
    }
    if !policy.prefix_stable {
        return Err(broken(
            "a code policy needs a prefix-stable history (a version 10 plan is one)",
            "code=some, prefix_stable=false",
        ));
    }
    if code.graph == Digest32([0; 32]) {
        return Err(broken("a code policy names no graph", "graph=0"));
    }
    if code.max_seams == 0 || code.max_seams > MAX_SEAM_LINES {
        return Err(broken(
            "a code policy's seam bound is not 1 to 4096",
            format!("max_seams={}", code.max_seams),
        ));
    }
    let Some(sl) = &policy.slice else {
        return Ok(());
    };
    for (kind, rules) in [
        ("interior-symbol", &sl.interior_symbols),
        ("boundary-symbol", &sl.boundary_symbols),
    ] {
        if rules.len() > MAX_SLICE_SYMBOLS {
            return Err(broken(
                "more symbol rules than a slice may hold",
                format!(
                    "kind={kind}, count={}, max={MAX_SLICE_SYMBOLS}",
                    rules.len()
                ),
            ));
        }
        for (i, rule) in rules.iter().enumerate() {
            if let Some(why) = rule.fault() {
                return Err(broken(why, format!("kind={kind}, rule={:?}", rule.text())));
            }
            if i > 0 && rules[i - 1] >= *rule {
                return Err(broken(
                    "the symbol rules are not strictly ascending (sorted, each once)",
                    format!("kind={kind}, rule={:?}", rule.text()),
                ));
            }
        }
    }
    for rule in &sl.interior_symbols {
        if sl
            .interior
            .iter()
            .chain(&sl.new)
            .any(|r| slice_rule_matches(r, &rule.path))
        {
            return Err(broken(
                "a symbol and its whole file are both interior in one slice",
                format!("slice={}, symbol={:?}", shown(&sl.name), rule.text()),
            ));
        }
        if sl.boundary_symbols.contains(rule) {
            return Err(broken(
                "a symbol is both interior and boundary in one slice",
                format!("slice={}, symbol={:?}", shown(&sl.name), rule.text()),
            ));
        }
    }
    Ok(())
}

/// The rules of a workspace and a graph policy (packet CTX-2).
fn check_work(p: &LoopPlanParts, file_read: usize, graph_walk: usize) -> Result<(), Broken> {
    let policy = &p.policy;
    if file_read != usize::from(policy.workspace.is_some()) {
        return Err(broken(
            "a plan with a workspace declares exactly one file read tool, and a plan without one declares none",
            format!(
                "file_read_tools={file_read}, workspace={}",
                policy.workspace.is_some()
            ),
        ));
    }
    if graph_walk != usize::from(policy.graph.is_some()) {
        return Err(broken(
            "a plan with a graph policy declares exactly one graph walk tool, and a plan without one declares none",
            format!(
                "graph_walk_tools={graph_walk}, graph={}",
                policy.graph.is_some()
            ),
        ));
    }
    if let Some(w) = &policy.workspace {
        if !valid_name(&w.name) {
            return Err(broken(
                "a workspace name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("name={}", shown(&w.name)),
            ));
        }
        if w.commit.len() != 20 && w.commit.len() != 32 {
            return Err(broken(
                "a workspace commit is not 20 bytes (SHA-1) or 32 bytes (SHA-256)",
                format!("commit_len={}", w.commit.len()),
            ));
        }
        if w.exclusions.len() > MAX_EXCLUSIONS {
            return Err(broken(
                "more exclusions than a workspace may carry",
                format!("count={}, max={MAX_EXCLUSIONS}", w.exclusions.len()),
            ));
        }
        for (i, e) in w.exclusions.iter().enumerate() {
            if let Some(why) = e.fault() {
                return Err(broken(
                    why,
                    format!("exclusion={}", shown(e.text().as_bytes())),
                ));
            }
            if i > 0 && w.exclusions[i - 1] >= *e {
                return Err(broken(
                    "the exclusions are not strictly ascending (sorted, each once)",
                    format!("exclusion={}", shown(e.text().as_bytes())),
                ));
            }
        }
    }
    if let Some(sl) = &policy.slice {
        check_slice(sl, policy.workspace.is_some())?;
    }
    let Some(g) = &policy.graph else {
        return Ok(());
    };
    let Some(reset) = &policy.reset else {
        return Err(broken(
            "a graph policy needs a reset policy: the walk is made at a reset",
            "graph=some, reset=none",
        ));
    };
    if policy.workspace.is_none() {
        return Err(broken(
            "a graph policy needs a workspace: the files it pins are the workspace's",
            "graph=some, workspace=none",
        ));
    }
    if g.depth == 0 || g.depth > MAX_GRAPH_DEPTH {
        return Err(broken(
            "the graph depth is outside 1 ..= 4",
            format!("depth={}", g.depth),
        ));
    }
    if g.file_budget_permille == 0
        || u32::from(g.file_budget_permille) + u32::from(reset.budget_permille)
            >= u32::from(reset.trigger_permille)
    {
        return Err(broken(
            "the file budget is 0, or with the report budget it reaches the reset trigger (the window after a reset would reset again at once)",
            format!(
                "file_budget_permille={}, budget_permille={}, trigger_permille={}",
                g.file_budget_permille, reset.budget_permille, reset.trigger_permille
            ),
        ));
    }
    Ok(())
}

/// The rules of a [`SliceRef`] (packet CTX-3).
fn check_slice(sl: &SliceRef, workspace: bool) -> Result<(), Broken> {
    if !workspace {
        return Err(broken(
            "a slice needs a workspace: its rules name the workspace's paths",
            "slice=some, workspace=none",
        ));
    }
    if !valid_name(&sl.name) {
        return Err(broken(
            "a slice name is not 1 to 64 bytes of [A-Za-z0-9_-]",
            format!("name={}", shown(&sl.name)),
        ));
    }
    for (kind, rules) in [
        ("interior", &sl.interior),
        ("boundary", &sl.boundary),
        ("new", &sl.new),
    ] {
        if rules.len() > MAX_SLICE_RULES {
            return Err(broken(
                "more slice rules than a slice may hold",
                format!("kind={kind}, count={}, max={MAX_SLICE_RULES}", rules.len()),
            ));
        }
        for (i, rule) in rules.iter().enumerate() {
            if let Some(why) = slice_rule_fault(rule, kind == "new") {
                return Err(broken(why, format!("kind={kind}, rule={}", shown(rule))));
            }
            if i > 0 && rules[i - 1] >= *rule {
                return Err(broken(
                    "the slice rules are not strictly ascending (sorted, each once)",
                    format!("kind={kind}, rule={}", shown(rule)),
                ));
            }
        }
    }
    for owned in sl.interior.iter().chain(&sl.new) {
        if let Some(read) = sl.boundary.iter().find(|b| slice_rules_overlap(owned, b)) {
            return Err(broken(
                "a path is both interior and boundary in one slice",
                format!(
                    "slice={}, interior={}, boundary={}",
                    shown(&sl.name),
                    shown(owned),
                    shown(read)
                ),
            ));
        }
    }
    Ok(())
}

/// The rules of a [`RunPolicy`] (packet LOOP-2). `research` and the other
/// counts are how many tools of each loop-answered target the plan declares.
fn check_policy(
    p: &LoopPlanParts,
    research: usize,
    hypothesis: usize,
    commit: usize,
    recall: usize,
) -> Result<(), Broken> {
    let policy = &p.policy;
    let phased = usize::from(policy.phases.is_some());
    if research != phased || hypothesis != phased {
        return Err(broken(
            "a phased plan declares exactly one research tool and one hypothesis tool, and a plan without phases declares none",
            format!(
                "research_tools={research}, hypothesis_tools={hypothesis}, phased={}",
                policy.phases.is_some()
            ),
        ));
    }
    if let Some(phases) = &policy.phases {
        if phases.build_tools.is_empty() || phases.build_tools.len() > MAX_BUILD_TOOLS {
            return Err(broken(
                "a phased plan names 1 to 64 build tools",
                format!("build_tools={}", phases.build_tools.len()),
            ));
        }
        let mut previous: Option<&[u8]> = None;
        for (at, name) in phases.build_tools.iter().enumerate() {
            if previous.is_some_and(|prev| name.as_slice() <= prev) {
                return Err(broken(
                    "the build tools are not strictly ascending by name",
                    format!("build_tool={at}, name={}", shown(name)),
                ));
            }
            previous = Some(name);
            let declared = p.tools.iter().find(|t| t.offer.name == *name);
            match declared.map(|t| &t.target) {
                None => {
                    return Err(broken(
                        "a build tool names no declared tool",
                        format!("build_tool={at}, name={}", shown(name)),
                    ))
                }
                Some(ToolTarget::Research | ToolTarget::Hypothesis) => {
                    return Err(broken(
                        "a build tool names the research or the hypothesis tool",
                        format!("build_tool={at}, name={}", shown(name)),
                    ))
                }
                Some(_) => {}
            }
        }
    }
    if let Some(a) = &policy.attempts {
        if a.stall_limit == 0 || a.stall_limit > MAX_STALL_LIMIT {
            return Err(broken(
                "the stall limit is outside 1 ..= 64",
                format!("stall_limit={}", a.stall_limit),
            ));
        }
        if p.verifier.is_none() {
            return Err(broken(
                "an attempt policy needs a finish verifier: the verifier is the gate an attempt is measured at",
                "verifier=none",
            ));
        }
    }
    let named = usize::from(policy.memory.is_some());
    if commit != named || recall != named {
        return Err(broken(
            "a plan that names a memory declares exactly one memory commit tool and one memory recall tool, and a plan that names none declares neither",
            format!(
                "commit_tools={commit}, recall_tools={recall}, memory={}",
                policy.memory.is_some()
            ),
        ));
    }
    if let Some(m) = &policy.memory {
        if !valid_name(&m.name) {
            return Err(broken(
                "a memory name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("name={}", shown(&m.name)),
            ));
        }
        if m.recall_limit == 0 || m.recall_limit > MAX_RECALL_LIMIT {
            return Err(broken(
                "a memory's recall limit is outside 1 ..= 32",
                format!("recall_limit={}", m.recall_limit),
            ));
        }
    }
    Ok(())
}

/// The `value` production: an argument value of a reply, or a default.
fn put_value(out: &mut Vec<u8>, value: &ArgValue) {
    match value {
        ArgValue::Str(s) => {
            put_u8(out, 0x01);
            put_bytes(out, s);
        }
        ArgValue::Int(n) => {
            put_u8(out, 0x02);
            out.extend_from_slice(&n.to_le_bytes());
        }
        ArgValue::Bool(b) => {
            put_u8(out, 0x03);
            put_bool(out, *b);
        }
        ArgValue::Null => put_u8(out, 0x04),
        ArgValue::Other(k) => {
            put_u8(out, 0x05);
            put_u8(
                out,
                match k {
                    OtherKind::Number => 0x01,
                    OtherKind::Array => 0x02,
                    OtherKind::Object => 0x03,
                },
            );
        }
        ArgValue::Num(text) => {
            put_u8(out, 0x06);
            put_bytes(out, text);
        }
        ArgValue::List(items) => {
            put_u8(out, 0x07);
            put_u32(out, items.len());
            for item in items {
                put_value(out, item);
            }
        }
        ArgValue::Map(members) => {
            put_u8(out, 0x08);
            put_u32(out, members.len());
            for (name, item) in members {
                put_bytes(out, name);
                put_value(out, item);
            }
        }
    }
}

/// Reads a `value`. The structured values (0x06 to 0x08) only when
/// `structured`; nesting at most [`MAX_VALUE_DEPTH`].
fn read_value(r: &mut Reader<'_>, structured: bool, depth: usize) -> Result<ArgValue, OmError> {
    let (at, tag) = r.tag("argument value")?;
    if tag >= 0x06 && !structured {
        return Err(r.unknown_tag("argument value", at, tag));
    }
    if depth > MAX_VALUE_DEPTH {
        return Err(r.refuse_at(
            at,
            "an argument value nests deeper than the limit",
            format!("depth={depth}, max={MAX_VALUE_DEPTH}"),
        ));
    }
    Ok(match tag {
        0x01 => ArgValue::Str(r.text("argument string", 0, MAX_CALL_ARGUMENT_BYTES)?),
        0x02 => ArgValue::Int(r.i64_("argument integer")?),
        0x03 => ArgValue::Bool(r.bool_("argument boolean")?),
        0x04 => ArgValue::Null,
        0x05 => {
            let (kat, kind) = r.tag("other kind")?;
            ArgValue::Other(match kind {
                0x01 => OtherKind::Number,
                0x02 => OtherKind::Array,
                0x03 => OtherKind::Object,
                other => return Err(r.unknown_tag("other kind", kat, other)),
            })
        }
        0x06 => {
            let nat = r.at();
            let text = r.text("argument number", 1, MAX_CALL_ARGUMENT_BYTES)?;
            if !crate::ir::tool_args::is_number_grammar(&text) {
                return Err(r.refuse_at(
                    nat,
                    "an argument number is not JSON number grammar",
                    format!("text={}", shown(&text)),
                ));
            }
            ArgValue::Num(text)
        }
        0x07 => {
            let n = r.count("list items", MAX_CALL_ARGUMENT_BYTES)?;
            let mut items = Vec::with_capacity(n.min(1024));
            for _ in 0..n {
                items.push(read_value(r, structured, depth + 1)?);
            }
            ArgValue::List(items)
        }
        0x08 => {
            let n = r.count("map members", MAX_CALL_ARGUMENT_BYTES)?;
            let mut members: Vec<(Vec<u8>, ArgValue)> = Vec::with_capacity(n.min(1024));
            for _ in 0..n {
                let kat = r.at();
                let name = r.text("map member name", 0, MAX_CALL_ARGUMENT_BYTES)?;
                if members.last().is_some_and(|(prev, _)| name <= *prev) {
                    return Err(r.refuse_at(
                        kat,
                        "map members are not strictly ascending by name",
                        format!("name={}", shown(&name)),
                    ));
                }
                let value = read_value(r, structured, depth + 1)?;
                members.push((name, value));
            }
            ArgValue::Map(members)
        }
        other => return Err(r.unknown_tag("argument value", at, other)),
    })
}

fn put_type(out: &mut Vec<u8>, ty: &ParamType) {
    match ty {
        ParamType::Str { max_bytes } => {
            put_u8(out, 0x01);
            out.extend_from_slice(&max_bytes.to_le_bytes());
        }
        ParamType::Int { lo, hi } => {
            put_u8(out, 0x02);
            out.extend_from_slice(&lo.to_le_bytes());
            out.extend_from_slice(&hi.to_le_bytes());
        }
        ParamType::Bool => put_u8(out, 0x03),
        ParamType::Number { min, max } => {
            put_u8(out, 0x04);
            for bound in [min, max] {
                match bound {
                    None => put_u8(out, 0x01),
                    Some(text) => {
                        put_u8(out, 0x02);
                        put_bytes(out, text);
                    }
                }
            }
        }
        ParamType::StrEnum { values } => {
            put_u8(out, 0x05);
            put_u32(out, values.len());
            for v in values {
                put_bytes(out, v);
            }
        }
        ParamType::IntEnum { values } => {
            put_u8(out, 0x06);
            put_u32(out, values.len());
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        ParamType::Array {
            items,
            items_description,
            min_items,
            max_items,
        } => {
            put_u8(out, 0x07);
            put_type(out, items);
            put_bytes(out, items_description);
            out.extend_from_slice(&min_items.to_le_bytes());
            out.extend_from_slice(&max_items.to_le_bytes());
        }
        ParamType::Object { props } => {
            put_u8(out, 0x08);
            put_u32(out, props.len());
            for p in props {
                put_param(out, p, true);
            }
        }
        ParamType::UncheckedObject => put_u8(out, 0x09),
    }
}

/// The `param` production, or `param13` when `typed` (a version 13 plan, a
/// version 2 request).
fn put_param(out: &mut Vec<u8>, p: &ParamDecl, typed: bool) {
    put_bytes(out, &p.name);
    put_type(out, &p.ty);
    put_bytes(out, &p.description);
    put_bool(out, p.required);
    if typed {
        match &p.default {
            None => put_u8(out, 0x01),
            Some(value) => {
                put_u8(out, 0x02);
                put_value(out, value);
            }
        }
        match &p.format {
            None => put_u8(out, 0x01),
            Some(format) => {
                put_u8(out, 0x02);
                put_bytes(out, format);
            }
        }
    }
}

fn put_offer(out: &mut Vec<u8>, offer: &ToolOffer, typed: bool) {
    put_bytes(out, &offer.name);
    put_bytes(out, &offer.description);
    put_u32(out, offer.params.len());
    for p in &offer.params {
        put_param(out, p, typed);
    }
}

/// True when any of `offers` declares a typed parameter.
fn offers_typed<'a>(mut offers: impl Iterator<Item = &'a ToolOffer>) -> bool {
    offers.any(|o| o.params.iter().any(ParamDecl::is_typed))
}

fn put_tool_decl(out: &mut Vec<u8>, tool: &ToolDecl, typed: bool) {
    put_offer(out, &tool.offer, typed);
    match &tool.target {
        ToolTarget::Finish => put_u8(out, 0x01),
        ToolTarget::Tool(id) => {
            put_u8(out, 0x02);
            put_tool(out, id);
        }
        ToolTarget::Process(p) => {
            put_u8(out, 0x03);
            put_bytes(out, &p.program);
            put_u32(out, p.fixed_args.len());
            for a in &p.fixed_args {
                put_bytes(out, a);
            }
            match &p.confinement {
                Confinement::Unconfined => put_u8(out, 0x01),
                Confinement::DenyArguments(list) => {
                    put_u8(out, 0x02);
                    put_u32(out, list.len());
                    for d in list {
                        put_bytes(out, d);
                    }
                }
            }
            out.extend_from_slice(&p.max_calls.to_le_bytes());
            out.extend_from_slice(&p.wall_millis.to_le_bytes());
            out.extend_from_slice(&p.max_output_bytes.to_le_bytes());
        }
        ToolTarget::Recall => put_u8(out, 0x04),
        ToolTarget::Research => put_u8(out, 0x05),
        ToolTarget::Hypothesis => put_u8(out, 0x06),
        ToolTarget::MemoryCommit => put_u8(out, 0x07),
        ToolTarget::MemoryRecall => put_u8(out, 0x08),
        ToolTarget::Restate => put_u8(out, 0x09),
        ToolTarget::ReportRecall => put_u8(out, 0x0a),
        ToolTarget::FileRead => put_u8(out, 0x0b),
        ToolTarget::GraphWalk => put_u8(out, 0x0c),
        ToolTarget::Yield => put_u8(out, 0x0d),
        ToolTarget::SymbolRead => put_u8(out, 0x0e),
        ToolTarget::SeamWalk => put_u8(out, 0x0f),
        ToolTarget::LibraryQuery => put_u8(out, 0x10),
        ToolTarget::Propose => put_u8(out, 0x11),
        ToolTarget::Work { tool, form } => {
            put_u8(out, 0x12);
            put_u8(out, form.tag());
            put_tool(out, tool);
        }
        ToolTarget::RunPlan { tool } => {
            put_u8(out, 0x13);
            put_tool(out, tool);
        }
    }
}

fn put_sampling(out: &mut Vec<u8>, s: &Sampling) {
    out.extend_from_slice(&s.temperature_milli.to_le_bytes());
    out.extend_from_slice(&s.top_p_milli.to_le_bytes());
    out.extend_from_slice(&s.max_output_tokens.to_le_bytes());
    match s.seed {
        None => put_u8(out, 0x01),
        Some(seed) => {
            put_u8(out, 0x02);
            out.extend_from_slice(&seed.to_le_bytes());
        }
    }
}

fn put_budget(out: &mut Vec<u8>, b: &LoopBudget) {
    out.extend_from_slice(&b.max_turns.to_le_bytes());
    out.extend_from_slice(&b.max_tool_calls.to_le_bytes());
    match b.tokens {
        TokenCeiling::Unlimited => put_u8(out, 0x01),
        TokenCeiling::Limit(n) => {
            put_u8(out, 0x02);
            out.extend_from_slice(&n.to_le_bytes());
        }
    }
    out.extend_from_slice(&b.wall_millis.to_le_bytes());
    out.extend_from_slice(&b.warn_remaining_millis.to_le_bytes());
    out.extend_from_slice(&b.summary_max_tokens.to_le_bytes());
    out.extend_from_slice(&b.idle_turn_limit.to_le_bytes());
    out.extend_from_slice(&b.repeat_limit.to_le_bytes());
    out.extend_from_slice(&b.model_call_wall_millis.to_le_bytes());
    out.extend_from_slice(&b.window_stop_permille.to_le_bytes());
}

fn read_type(r: &mut Reader<'_>, typed: bool, nesting: usize) -> Result<ParamType, OmError> {
    let (at, tag) = r.tag("parameter type")?;
    if (0x04..=0x09).contains(&tag) && !typed {
        return Err(r.refuse_at(
            at,
            "a parameter type of plan version 13 in a plan or request of an older version",
            format!("tag={tag:#04x}"),
        ));
    }
    if (0x07..=0x09).contains(&tag) && nesting >= MAX_PARAM_NESTING {
        return Err(r.refuse_at(
            at,
            "parameters nest arrays and objects deeper than 5",
            format!("nesting={nesting}"),
        ));
    }
    Ok(match tag {
        0x01 => ParamType::Str {
            max_bytes: r.u32("string limit")?,
        },
        0x02 => {
            let lo = r.i64_("integer lower bound")?;
            let hi = r.i64_("integer upper bound")?;
            ParamType::Int { lo, hi }
        }
        0x03 => ParamType::Bool,
        0x04 => {
            let mut bounds = [None, None];
            for (bound, field) in bounds.iter_mut().zip(["number minimum", "number maximum"]) {
                let (bat, btag) = r.tag(field)?;
                *bound = match btag {
                    0x01 => None,
                    0x02 => {
                        Some(r.text("number bound", 1, crate::ir::tool_args::MAX_NUMBER_BYTES)?)
                    }
                    other => return Err(r.unknown_tag(field, bat, other)),
                };
            }
            let [min, max] = bounds;
            ParamType::Number { min, max }
        }
        0x05 => {
            let n = r.count("enum values", MAX_ENUM_VALUES)?;
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(r.text("enum value", 0, MAX_ENUM_VALUE_BYTES)?);
            }
            ParamType::StrEnum { values }
        }
        0x06 => {
            let n = r.count("enum values", MAX_ENUM_VALUES)?;
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(r.i64_("enum integer")?);
            }
            ParamType::IntEnum { values }
        }
        0x07 => {
            let items = Box::new(read_type(r, typed, nesting + 1)?);
            let dat = r.at();
            let items_description = r.text("item description", 0, MAX_PARAM_DESCRIPTION_BYTES)?;
            need_utf8(r, dat, "item description", &items_description)?;
            ParamType::Array {
                items,
                items_description,
                min_items: r.u32("array min items")?,
                max_items: r.u32("array max items")?,
            }
        }
        0x08 => {
            let n = r.count("object members", MAX_PARAMS)?;
            let mut props = Vec::with_capacity(n);
            for _ in 0..n {
                props.push(read_param(r, true, nesting + 1)?);
            }
            ParamType::Object { props }
        }
        0x09 => ParamType::UncheckedObject,
        other => return Err(r.unknown_tag("parameter type", at, other)),
    })
}

fn read_param(r: &mut Reader<'_>, typed: bool, nesting: usize) -> Result<ParamDecl, OmError> {
    let name = r.text("parameter name", 0, MAX_NAME_BYTES)?;
    let ty = read_type(r, typed, nesting)?;
    let at = r.at();
    let description = r.text("parameter description", 0, MAX_PARAM_DESCRIPTION_BYTES)?;
    need_utf8(r, at, "parameter description", &description)?;
    let required = r.bool_("required")?;
    let (mut default, mut format) = (None, None);
    if typed {
        let (at, tag) = r.tag("parameter default")?;
        default = match tag {
            0x01 => None,
            0x02 => Some(read_value(r, true, 0)?),
            other => return Err(r.unknown_tag("parameter default", at, other)),
        };
        let (at, tag) = r.tag("parameter format")?;
        format = match tag {
            0x01 => None,
            0x02 => Some(r.text("parameter format", 0, MAX_NAME_BYTES)?),
            other => return Err(r.unknown_tag("parameter format", at, other)),
        };
    }
    Ok(ParamDecl {
        name,
        ty,
        description,
        required,
        default,
        format,
    })
}

fn read_offer(r: &mut Reader<'_>, typed: bool) -> Result<ToolOffer, OmError> {
    let name = r.text("tool name", 0, MAX_NAME_BYTES)?;
    let at = r.at();
    let description = r.text("tool description", 0, MAX_TOOL_DESCRIPTION_BYTES)?;
    need_utf8(r, at, "tool description", &description)?;
    let count = r.count("parameters", MAX_PARAMS)?;
    let mut params = Vec::with_capacity(count);
    for _ in 0..count {
        params.push(read_param(r, typed, 0)?);
    }
    Ok(ToolOffer {
        name,
        description,
        params,
    })
}

fn read_tool_decl(r: &mut Reader<'_>, typed: bool) -> Result<ToolDecl, OmError> {
    let offer = read_offer(r, typed)?;
    let (at, tag) = r.tag("tool target")?;
    let target = match tag {
        0x01 => ToolTarget::Finish,
        0x02 => ToolTarget::Tool(read_tool(r)?),
        0x03 => {
            let program = r.text("program", 0, MAX_PROCESS_FIELD_BYTES)?;
            let n = r.count("fixed arguments", MAX_FIXED_ARGS)?;
            let mut fixed_args = Vec::with_capacity(n);
            for _ in 0..n {
                fixed_args.push(r.text("fixed argument", 0, MAX_PROCESS_FIELD_BYTES)?);
            }
            let (cat, ctag) = r.tag("confinement")?;
            let confinement = match ctag {
                0x01 => Confinement::Unconfined,
                0x02 => {
                    let n = r.count("deny entries", MAX_DENY_ENTRIES)?;
                    let mut list = Vec::with_capacity(n);
                    for _ in 0..n {
                        list.push(r.text("deny entry", 0, MAX_DENY_BYTES)?);
                    }
                    Confinement::DenyArguments(list)
                }
                other => return Err(r.unknown_tag("confinement", cat, other)),
            };
            ToolTarget::Process(ProcessTool {
                program,
                fixed_args,
                confinement,
                max_calls: r.u32("process max calls")?,
                wall_millis: r.u64("process wall milliseconds")?,
                max_output_bytes: r.u64("process max output bytes")?,
            })
        }
        0x04 => ToolTarget::Recall,
        0x05 => ToolTarget::Research,
        0x06 => ToolTarget::Hypothesis,
        0x07 => ToolTarget::MemoryCommit,
        0x08 => ToolTarget::MemoryRecall,
        0x09 => ToolTarget::Restate,
        0x0a => ToolTarget::ReportRecall,
        0x0b => ToolTarget::FileRead,
        0x0c => ToolTarget::GraphWalk,
        0x0d => ToolTarget::Yield,
        0x0e => ToolTarget::SymbolRead,
        0x0f => ToolTarget::SeamWalk,
        0x10 => ToolTarget::LibraryQuery,
        0x11 => ToolTarget::Propose,
        0x12 => {
            let (at, tag) = r.tag("work tool form")?;
            let form =
                WorkForm::from_tag(tag).ok_or_else(|| r.unknown_tag("work tool form", at, tag))?;
            ToolTarget::Work {
                tool: read_tool(r)?,
                form,
            }
        }
        0x13 => ToolTarget::RunPlan {
            tool: read_tool(r)?,
        },
        other => return Err(r.unknown_tag("tool target", at, other)),
    };
    Ok(ToolDecl { offer, target })
}

fn read_sampling(r: &mut Reader<'_>) -> Result<Sampling, OmError> {
    let temperature_milli = r.u16("temperature")?;
    let top_p_milli = r.u16("top p")?;
    let max_output_tokens = r.u32("max output tokens")?;
    let (at, tag) = r.tag("seed")?;
    let seed = match tag {
        0x01 => None,
        0x02 => Some(r.u64("seed")?),
        other => return Err(r.unknown_tag("seed", at, other)),
    };
    Ok(Sampling {
        temperature_milli,
        top_p_milli,
        max_output_tokens,
        seed,
    })
}

fn read_budget(r: &mut Reader<'_>) -> Result<LoopBudget, OmError> {
    let max_turns = r.u32("max turns")?;
    let max_tool_calls = r.u32("max tool calls")?;
    let (at, tag) = r.tag("token ceiling")?;
    let tokens = match tag {
        0x01 => TokenCeiling::Unlimited,
        0x02 => TokenCeiling::Limit(r.u64("token ceiling")?),
        other => return Err(r.unknown_tag("token ceiling", at, other)),
    };
    Ok(LoopBudget {
        max_turns,
        max_tool_calls,
        tokens,
        wall_millis: r.u64("wall milliseconds")?,
        warn_remaining_millis: r.u64("warning point")?,
        summary_max_tokens: r.u32("summary tokens")?,
        idle_turn_limit: r.u32("idle turn limit")?,
        repeat_limit: r.u32("repeat limit")?,
        model_call_wall_millis: r.u64("model call wall milliseconds")?,
        window_stop_permille: r.u16("window stop")?,
    })
}

// ------------------------------------------------------------- messages

/// The role a loop-owned notice plays. It is the notice's salt: the same
/// words under another role are another span (section 3.6 ruling).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoticeRole {
    /// The one warning that the wall budget is nearly spent (C44 b).
    TimeWarning,
    /// The budget is spent; the next reply is the bounded summary.
    TimeUp,
    /// A scheduled notice, by its index in the plan (C12 b).
    Schedule(u32),
    /// No call last turn (C42).
    IdleContinue,
    /// The same action three times (C56).
    RepeatWarning,
    /// The last reply was cut by the output limit (C23 a, D14).
    Truncated,
    /// The pointer to archive number `n` (from 1) of the run (packet PH-1).
    /// It stays in the pinned head of the history for the rest of the run.
    Archived(u32),
    /// The situation report of reset number `n` (from 1) of the run (packet
    /// CTX-1b): after a reset it is the only message beside the system text.
    Reset(u32),
    /// A file handed in whole at a reset (packet CTX-2), by its position
    /// (from 1) in the canonical order of the handed files. Its text names
    /// no reset, so the same files at two resets are the same messages.
    Pinned(u32),
    /// A nudge taken in from the bus (packet COORD-1), by its number among
    /// the run's nudges, from 1: the signal word and the coordinator's text.
    /// It never stops the run.
    Nudge(u32),
    /// Why redesign number `n` (from 1) of the run began (packet COORD-1):
    /// shown once, as the redesign is minted.
    Redesign(u32),
    /// The amend text of the answer to the proposal of redesign `n`
    /// (packet COORD-1).
    Answer(u32),
    /// What did not typecheck in the last reply (packet KIT-3), under a
    /// policy of typed calls only.
    Untyped,
    /// The core view (C65, packet PIN-1): the newest entries the model
    /// pinned with `memory_commit`, kept in the pinned head and rewritten
    /// only by an archive step.
    Core,
}

/// A call as it appears in the history: what the endpoint produced, verbatim
/// (C7: the arguments stay the raw bytes whether they parse or not).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallRef {
    pub id: Vec<u8>,
    pub name: Vec<u8>,
    pub raw_arguments: Vec<u8>,
}

/// One message of the conversation: a typed span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Message {
    System(Vec<u8>),
    User(Vec<u8>),
    /// Loop-owned text, shown to the model as a user message.
    Notice {
        role: NoticeRole,
        text: Vec<u8>,
    },
    Assistant {
        text: Vec<u8>,
        calls: Vec<CallRef>,
        /// The reasoning text the endpoint returned with this reply (packet
        /// HAR-LIVE), sent back verbatim. `None` when the reply carried
        /// none, and always under a plan with no live policy.
        reasoning: Option<Vec<u8>>,
    },
    /// The result of the call whose id this is.
    ToolResult {
        call_id: Vec<u8>,
        text: Vec<u8>,
    },
}

impl Message {
    /// The span kind of this message (section 3.4.6). A loop-owned notice is
    /// of kind `span`.
    pub fn kind(&self) -> SpanKind {
        match self {
            Message::System(_) => SpanKind::System,
            Message::User(_) => SpanKind::UserTurn,
            Message::Notice { .. } => SpanKind::Span,
            Message::Assistant { .. } => SpanKind::AssistantTurn,
            Message::ToolResult { .. } => SpanKind::ToolResult,
        }
    }
}

/// One model call: everything the endpoint is sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRequest {
    pub messages: Vec<Message>,
    /// The tools offered. Empty on the summary turn of a plan with no live
    /// policy; under a live policy the summary turn offers what every
    /// other turn offers.
    pub tools: Vec<ToolOffer>,
    pub sampling: Sampling,
}

fn put_role(out: &mut Vec<u8>, role: NoticeRole) {
    match role {
        NoticeRole::TimeWarning => put_u8(out, 0x01),
        NoticeRole::TimeUp => put_u8(out, 0x02),
        NoticeRole::Schedule(i) => {
            put_u8(out, 0x03);
            out.extend_from_slice(&i.to_le_bytes());
        }
        NoticeRole::IdleContinue => put_u8(out, 0x04),
        NoticeRole::RepeatWarning => put_u8(out, 0x05),
        NoticeRole::Truncated => put_u8(out, 0x06),
        NoticeRole::Archived(n) => {
            put_u8(out, 0x07);
            out.extend_from_slice(&n.to_le_bytes());
        }
        NoticeRole::Reset(n) => {
            put_u8(out, 0x08);
            out.extend_from_slice(&n.to_le_bytes());
        }
        NoticeRole::Pinned(n) => {
            put_u8(out, 0x09);
            out.extend_from_slice(&n.to_le_bytes());
        }
        NoticeRole::Nudge(n) => {
            // 0x0a stays unused: it was the `held` role of an unmerged plan
            // 9 branch, and bytes holding it are refused as unknown.
            put_u8(out, 0x0b);
            out.extend_from_slice(&n.to_le_bytes());
        }
        NoticeRole::Redesign(n) => {
            put_u8(out, 0x0c);
            out.extend_from_slice(&n.to_le_bytes());
        }
        NoticeRole::Answer(n) => {
            put_u8(out, 0x0d);
            out.extend_from_slice(&n.to_le_bytes());
        }
        NoticeRole::Untyped => put_u8(out, 0x0e),
        NoticeRole::Core => put_u8(out, 0x0f),
    }
}

fn read_role(r: &mut Reader<'_>) -> Result<NoticeRole, OmError> {
    let (at, tag) = r.tag("notice role")?;
    Ok(match tag {
        0x01 => NoticeRole::TimeWarning,
        0x02 => NoticeRole::TimeUp,
        0x03 => NoticeRole::Schedule(r.u32("schedule index")?),
        0x04 => NoticeRole::IdleContinue,
        0x05 => NoticeRole::RepeatWarning,
        0x06 => NoticeRole::Truncated,
        0x07 => {
            let nat = r.at();
            let n = r.u32("archive number")?;
            if n == 0 {
                return Err(r.refuse_at(nat, "an archive pointer names archive 0", "archive=0"));
            }
            NoticeRole::Archived(n)
        }
        0x08 => NoticeRole::Reset(nonzero_u32(
            r,
            "reset number",
            "a report notice names reset 0",
        )?),
        0x09 => NoticeRole::Pinned(nonzero_u32(
            r,
            "pinned file position",
            "a pinned file notice names position 0",
        )?),
        0x0b => NoticeRole::Nudge(nonzero_u32(
            r,
            "nudge number",
            "a nudge notice names nudge 0",
        )?),
        0x0c => NoticeRole::Redesign(nonzero_u32(
            r,
            "redesign number",
            "a redesign notice names redesign 0",
        )?),
        0x0d => NoticeRole::Answer(nonzero_u32(
            r,
            "redesign number",
            "an answer notice names redesign 0",
        )?),
        0x0e => NoticeRole::Untyped,
        0x0f => NoticeRole::Core,
        other => return Err(r.unknown_tag("notice role", at, other)),
    })
}

fn check_call_ref(c: &CallRef) -> Result<(), Broken> {
    if c.id.len() > MAX_CALL_ID_BYTES
        || c.name.len() > MAX_CALL_ID_BYTES
        || c.raw_arguments.len() > MAX_CALL_ARGUMENT_BYTES
    {
        return Err(broken(
            "a call id, name or argument text is longer than the limit",
            format!(
                "id_len={}, name_len={}, arguments_len={}",
                c.id.len(),
                c.name.len(),
                c.raw_arguments.len()
            ),
        ));
    }
    Ok(())
}

fn put_call_ref(out: &mut Vec<u8>, c: &CallRef) {
    put_bytes(out, &c.id);
    put_bytes(out, &c.name);
    put_bytes(out, &c.raw_arguments);
}

fn read_call_ref(r: &mut Reader<'_>) -> Result<CallRef, OmError> {
    Ok(CallRef {
        id: r.text("call id", 0, MAX_CALL_ID_BYTES)?,
        name: r.text("call name", 0, MAX_CALL_ID_BYTES)?,
        raw_arguments: r.text("call arguments", 0, MAX_CALL_ARGUMENT_BYTES)?,
    })
}

fn check_request(q: &ModelRequest) -> Result<(), Broken> {
    if q.messages.is_empty() || q.messages.len() > MAX_MESSAGES {
        return Err(broken(
            "the number of messages is outside 1 ..= 65536",
            format!("count={}", q.messages.len()),
        ));
    }
    if q.tools.len() > MAX_TOOLS {
        return Err(broken(
            "more tools offered than the limit",
            format!("count={}, max={MAX_TOOLS}", q.tools.len()),
        ));
    }
    for (at, offer) in q.tools.iter().enumerate() {
        check_offer(at, offer)?;
    }
    check_messages(&q.messages)
}

fn check_messages(messages: &[Message]) -> Result<(), Broken> {
    for (at, m) in messages.iter().enumerate() {
        let (texts, calls): (Vec<&Vec<u8>>, &[CallRef]) = match m {
            Message::System(t) | Message::User(t) => (vec![t], &[]),
            Message::Notice { text, .. } => (vec![text], &[]),
            Message::Assistant {
                text,
                calls,
                reasoning,
            } => {
                if let Some(reasoning) = reasoning {
                    if reasoning.len() > MAX_REASONING_BYTES {
                        return Err(broken(
                            "an assistant message's reasoning is longer than the limit",
                            format!(
                                "message={at}, len={}, max={MAX_REASONING_BYTES}",
                                reasoning.len()
                            ),
                        ));
                    }
                }
                (vec![text], calls)
            }
            Message::ToolResult { call_id, text } => (vec![call_id, text], &[]),
        };
        if texts.iter().any(|t| t.len() > MAX_MESSAGE_BYTES) {
            return Err(broken(
                "a message text is longer than the limit",
                format!("message={at}, max={MAX_MESSAGE_BYTES}"),
            ));
        }
        if calls.len() > MAX_MESSAGE_CALLS {
            return Err(broken(
                "an assistant message carries more calls than the limit",
                format!(
                    "message={at}, count={}, max={MAX_MESSAGE_CALLS}",
                    calls.len()
                ),
            ));
        }
        for c in calls {
            check_call_ref(c)?;
        }
    }
    Ok(())
}

impl ModelRequest {
    /// The canonical encoding. Checks the request first and refuses what the
    /// decoder would refuse.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        check_request(self).map_err(|(what, detail)| site_refuse(&what, detail))?;
        let mut out = Vec::new();
        out.extend_from_slice(REQUEST_MAGIC);
        let typed = offers_typed(self.tools.iter());
        let version = if typed {
            REQUEST_VERSION_TYPED
        } else {
            REQUEST_VERSION
        };
        out.extend_from_slice(&version.to_le_bytes());
        put_sampling(&mut out, &self.sampling);
        put_u32(&mut out, self.tools.len());
        for offer in &self.tools {
            put_offer(&mut out, offer, typed);
        }
        put_u32(&mut out, self.messages.len());
        for m in &self.messages {
            put_message(&mut out, m);
        }
        Ok(out)
    }

    /// Reads a request back. Refuses, with the byte offset, anything
    /// malformed.
    pub fn decode(bytes: &[u8]) -> Result<ModelRequest, OmError> {
        let mut r = Reader::for_site(bytes, 0, "harness.loop.decode");
        let at = r.at();
        if r.take(REQUEST_MAGIC.len(), "kind tag")? != REQUEST_MAGIC {
            return Err(r.refuse_at(
                at,
                "the input is not a model request encoding",
                format!("expected={}", String::from_utf8_lossy(REQUEST_MAGIC)),
            ));
        }
        let vat = r.at();
        let version = r.u16("version")?;
        if version != REQUEST_VERSION && version != REQUEST_VERSION_TYPED {
            return Err(r.refuse_at(
                vat,
                "unknown model request encoding version",
                format!("version={version}, supported={REQUEST_VERSION},{REQUEST_VERSION_TYPED}"),
            ));
        }
        let typed = version == REQUEST_VERSION_TYPED;
        let sampling = read_sampling(&mut r)?;
        let tool_count = r.count("tools", MAX_TOOLS)?;
        let mut tools = Vec::with_capacity(tool_count);
        for _ in 0..tool_count {
            tools.push(read_offer(&mut r, typed)?);
        }
        if typed && !offers_typed(tools.iter()) {
            return Err(r.refuse_at(
                vat,
                "a version 2 request that offers no typed parameter",
                "typed=0",
            ));
        }
        let n = r.count("messages", MAX_MESSAGES)?;
        let mut messages = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            messages.push(read_message(&mut r)?);
        }
        r.finish("model request")?;
        let request = ModelRequest {
            messages,
            tools,
            sampling,
        };
        check_request(&request).map_err(|(what, detail)| r.refuse_at(0, &what, detail))?;
        Ok(request)
    }
}

fn put_message(out: &mut Vec<u8>, m: &Message) {
    match m {
        Message::System(t) => {
            put_u8(out, 0x01);
            put_bytes(out, t);
        }
        Message::User(t) => {
            put_u8(out, 0x02);
            put_bytes(out, t);
        }
        Message::Notice { role, text } => {
            put_u8(out, 0x03);
            put_role(out, *role);
            put_bytes(out, text);
        }
        Message::Assistant {
            text,
            calls,
            reasoning,
        } => {
            // One message, one byte string: tag 0x04 has no reasoning and
            // tag 0x06 always has one.
            put_u8(out, if reasoning.is_some() { 0x06 } else { 0x04 });
            put_bytes(out, text);
            put_u32(out, calls.len());
            for c in calls {
                put_call_ref(out, c);
            }
            if let Some(reasoning) = reasoning {
                put_bytes(out, reasoning);
            }
        }
        Message::ToolResult { call_id, text } => {
            put_u8(out, 0x05);
            put_bytes(out, call_id);
            put_bytes(out, text);
        }
    }
}

fn read_message(r: &mut Reader<'_>) -> Result<Message, OmError> {
    let (at, tag) = r.tag("message")?;
    Ok(match tag {
        0x01 => Message::System(r.text("system text", 0, MAX_MESSAGE_BYTES)?),
        0x02 => Message::User(r.text("user text", 0, MAX_MESSAGE_BYTES)?),
        0x03 => {
            let role = read_role(r)?;
            Message::Notice {
                role,
                text: r.text("notice text", 0, MAX_MESSAGE_BYTES)?,
            }
        }
        0x04 | 0x06 => {
            let text = r.text("assistant text", 0, MAX_MESSAGE_BYTES)?;
            let k = r.count("assistant calls", MAX_MESSAGE_CALLS)?;
            let mut calls = Vec::with_capacity(k);
            for _ in 0..k {
                calls.push(read_call_ref(r)?);
            }
            let reasoning = if tag == 0x06 {
                Some(r.text("assistant reasoning", 0, MAX_REASONING_BYTES)?)
            } else {
                None
            };
            Message::Assistant {
                text,
                calls,
                reasoning,
            }
        }
        0x05 => Message::ToolResult {
            call_id: r.text("call id", 0, MAX_CALL_ID_BYTES)?,
            text: r.text("tool result text", 0, MAX_MESSAGE_BYTES)?,
        },
        other => return Err(r.unknown_tag("message", at, other)),
    })
}

/// The canonical encoding of a run of messages: an archived span, or the
/// pinned head whose digest the loop checks every turn (packet PH-1).
///
/// ```text
/// span = "om-loop-span" (12 bytes)  version:u16 (=1)
///        message_count:u32 (1 ..= 65536)  message*
/// ```
///
/// Refuses what [`decode_span`] would refuse.
pub fn encode_span(messages: &[Message]) -> Result<Vec<u8>, OmError> {
    if messages.is_empty() || messages.len() > MAX_MESSAGES {
        return Err(site_refuse(
            "the number of messages of a span is outside 1 ..= 65536",
            format!("count={}", messages.len()),
        ));
    }
    check_messages(messages).map_err(|(what, detail)| site_refuse(&what, detail))?;
    let mut out = Vec::new();
    out.extend_from_slice(SPAN_MAGIC);
    out.extend_from_slice(&SPAN_VERSION.to_le_bytes());
    put_u32(&mut out, messages.len());
    for m in messages {
        put_message(&mut out, m);
    }
    Ok(out)
}

/// Reads a span back. `decode_span(encode_span(x)) == x`.
pub fn decode_span(bytes: &[u8]) -> Result<Vec<Message>, OmError> {
    let mut r = Reader::for_site(bytes, 0, "harness.loop.decode");
    r.header(SPAN_MAGIC, SPAN_VERSION, "message span")?;
    let at = r.at();
    let n = r.count("messages", MAX_MESSAGES)?;
    if n == 0 {
        return Err(r.refuse_at(at, "a span holds no message", "count=0"));
    }
    let mut messages = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        messages.push(read_message(&mut r)?);
    }
    r.finish("message span")?;
    check_messages(&messages).map_err(|(what, detail)| r.refuse_at(0, &what, detail))?;
    Ok(messages)
}

// --------------------------------------------------------------- the reply

/// Why the endpoint ended the reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Stop,
    ToolCalls,
    /// The output limit cut the reply: the text, and any call's arguments,
    /// may be incomplete.
    Length,
    Filtered,
    /// Any other finish reason the endpoint named. Never a switch to another
    /// protocol (C22 a).
    Other,
}

/// Token counts exactly as the endpoint reported them (C59). The loop never
/// estimates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// Why the edge could not read a call's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgFault {
    /// Not one strict JSON document (C23 a: nothing is repaired).
    NotJson,
    /// JSON, but not an object.
    NotObject,
    /// A member name appears twice.
    DuplicateName,
    /// No arguments were read: the text opened a call and left its form.
    NotInForm,
}

impl ArgFault {
    pub fn says(self) -> &'static str {
        match self {
            ArgFault::NotJson => "the arguments are not one strict JSON document",
            ArgFault::NotObject => "the arguments are JSON but not an object",
            ArgFault::DuplicateName => "the arguments name one member twice",
            ArgFault::NotInForm => "a tool call was opened and does not keep to its form",
        }
    }
}

/// A value the edge could not state as a scalar. It is carried so a schema
/// refusal can name the field and the kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OtherKind {
    /// A number that is not an integer in `i64`.
    Number,
    Array,
    Object,
}

/// One argument value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgValue {
    Str(Vec<u8>),
    Int(i64),
    Bool(bool),
    Null,
    /// What an edge that reads values only as scalars carries for a number
    /// that is not an `i64`, a list or an object: the kind, not the value.
    Other(OtherKind),
    /// Packet HAR-OFFER: a JSON number that is not an integer of `i64`, as
    /// the exact text the model wrote (JSON number grammar; `1.0`, `1e5`
    /// and `-0.5` stay as written, because rewriting a number would be
    /// rewriting a value). The same text is in the forwarded arguments.
    Num(Vec<u8>),
    /// Packet HAR-OFFER: a JSON array, its items in order.
    List(Vec<ArgValue>),
    /// Packet HAR-OFFER: a JSON object, its members strictly ascending by
    /// the bytes of their names.
    Map(Vec<(Vec<u8>, ArgValue)>),
}

impl ArgValue {
    /// True for the values of reply version 3: a number text, a list, a
    /// map.
    pub fn is_structured(&self) -> bool {
        matches!(
            self,
            ArgValue::Num(_) | ArgValue::List(_) | ArgValue::Map(_)
        )
    }
}

/// A call's arguments as the edge decoded them (C24 b).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallArgs {
    /// A strict JSON object. `values` are its members, strictly ascending by
    /// name; `forward` is the one canonical compact JSON text of the object
    /// that a tool server is sent and the receipt hashes. That the two agree
    /// is the edge's to guarantee (stated limit of the loop).
    Parsed {
        values: Vec<(Vec<u8>, ArgValue)>,
        forward: Vec<u8>,
    },
    Malformed(ArgFault),
}

/// A native tool call of a reply: the history form and the decoded arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeCall {
    pub call: CallRef,
    pub args: CallArgs,
}

/// One reply of the model port.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelReply {
    pub text: Vec<u8>,
    pub calls: Vec<NativeCall>,
    pub stop: StopReason,
    /// True exactly when `stop` is [`StopReason::Length`].
    pub truncated: bool,
    pub usage: Usage,
    /// The reply as the endpoint sent it, verbatim (C9 b). May be empty for a
    /// hand-built case that has no wire form.
    pub raw: Vec<u8>,
    /// The reasoning text the endpoint returned beside the reply's content
    /// (packet HAR-LIVE), verbatim: `Some` exactly when the endpoint sent
    /// one, the empty text included. The edge reads it only for a plan with
    /// a live policy, and the loop keeps none under any other plan.
    pub reasoning: Option<Vec<u8>>,
}

fn check_reply(p: &ModelReply) -> Result<(), Broken> {
    if p.text.len() > MAX_MESSAGE_BYTES || p.raw.len() > MAX_RAW_REPLY_BYTES {
        return Err(broken(
            "a reply text or raw reply is longer than the limit",
            format!("text_len={}, raw_len={}", p.text.len(), p.raw.len()),
        ));
    }
    if let Some(reasoning) = &p.reasoning {
        if reasoning.len() > MAX_REASONING_BYTES {
            return Err(broken(
                "a reply's reasoning is longer than the limit",
                format!("len={}, max={MAX_REASONING_BYTES}", reasoning.len()),
            ));
        }
    }
    if p.calls.len() > MAX_REPLY_CALLS {
        return Err(broken(
            "a reply carries more calls than the limit",
            format!("count={}, max={MAX_REPLY_CALLS}", p.calls.len()),
        ));
    }
    if p.truncated != (p.stop == StopReason::Length) {
        return Err(broken(
            "the truncated flag disagrees with the stop reason",
            format!("truncated={}, stop={:?}", p.truncated, p.stop),
        ));
    }
    for (at, c) in p.calls.iter().enumerate() {
        check_call_ref(&c.call)?;
        if let CallArgs::Parsed { values, forward } = &c.args {
            if values.len() > MAX_ARGUMENTS || forward.len() > MAX_CALL_ARGUMENT_BYTES {
                return Err(broken(
                    "a call has more arguments than the limit, or its forward bytes are too long",
                    format!(
                        "call={at}, count={}, forward_len={}",
                        values.len(),
                        forward.len()
                    ),
                ));
            }
            for (name, value) in values {
                let long_value =
                    matches!(value, ArgValue::Str(s) if s.len() > MAX_CALL_ARGUMENT_BYTES);
                if name.len() > MAX_CALL_ID_BYTES || long_value {
                    return Err(broken(
                        "an argument name or string value is longer than the limit",
                        format!("call={at}, name_len={}", name.len()),
                    ));
                }
                check_value_shape(value, 0).map_err(|why| {
                    broken(
                        "an argument value is not one a reply can hold",
                        format!("call={at}, name={}, why={why}", shown(name)),
                    )
                })?;
            }
            for pair in values.windows(2) {
                if pair[1].0 <= pair[0].0 {
                    return Err(broken(
                        "a call's arguments are not strictly ascending by name",
                        format!("call={at}, name={}", shown(&pair[1].0)),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn stop_tag(s: StopReason) -> u8 {
    match s {
        StopReason::Stop => 0x01,
        StopReason::ToolCalls => 0x02,
        StopReason::Length => 0x03,
        StopReason::Filtered => 0x04,
        StopReason::Other => 0x05,
    }
}

impl ModelReply {
    /// The canonical encoding. Checks the reply first.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        check_reply(self).map_err(|(what, detail)| site_refuse(&what, detail))?;
        let mut out = Vec::new();
        out.extend_from_slice(REPLY_MAGIC);
        let structured = self.calls.iter().any(|c| match &c.args {
            CallArgs::Parsed { values, .. } => values.iter().any(|(_, v)| v.is_structured()),
            CallArgs::Malformed(_) => false,
        });
        let version = match (structured, &self.reasoning) {
            (true, _) => REPLY_VERSION_VALUES,
            (false, None) => REPLY_VERSION,
            (false, Some(_)) => REPLY_VERSION_REASONING,
        };
        out.extend_from_slice(&version.to_le_bytes());
        put_bytes(&mut out, &self.text);
        put_u32(&mut out, self.calls.len());
        for c in &self.calls {
            put_call_ref(&mut out, &c.call);
            match &c.args {
                CallArgs::Parsed { values, forward } => {
                    put_u8(&mut out, 0x01);
                    put_u32(&mut out, values.len());
                    for (name, value) in values {
                        put_bytes(&mut out, name);
                        put_value(&mut out, value);
                    }
                    put_bytes(&mut out, forward);
                }
                CallArgs::Malformed(f) => {
                    put_u8(&mut out, 0x02);
                    put_u8(
                        &mut out,
                        match f {
                            ArgFault::NotJson => 0x01,
                            ArgFault::NotObject => 0x02,
                            ArgFault::DuplicateName => 0x03,
                            ArgFault::NotInForm => 0x04,
                        },
                    );
                }
            }
        }
        put_u8(&mut out, stop_tag(self.stop));
        put_bool(&mut out, self.truncated);
        out.extend_from_slice(&self.usage.prompt_tokens.to_le_bytes());
        out.extend_from_slice(&self.usage.completion_tokens.to_le_bytes());
        put_bytes(&mut out, &self.raw);
        match (version, &self.reasoning) {
            (REPLY_VERSION_VALUES, None) => put_u8(&mut out, 0x01),
            (REPLY_VERSION_VALUES, Some(reasoning)) => {
                put_u8(&mut out, 0x02);
                put_bytes(&mut out, reasoning);
            }
            (_, Some(reasoning)) => put_bytes(&mut out, reasoning),
            (_, None) => {}
        }
        Ok(out)
    }

    /// Reads a reply back. Refuses, with the byte offset, anything malformed.
    pub fn decode(bytes: &[u8]) -> Result<ModelReply, OmError> {
        let mut r = Reader::for_site(bytes, 0, "harness.loop.decode");
        let at = r.at();
        if r.take(REPLY_MAGIC.len(), "kind tag")? != REPLY_MAGIC {
            return Err(r.refuse_at(
                at,
                "the input is not a model reply encoding",
                format!("expected={}", String::from_utf8_lossy(REPLY_MAGIC)),
            ));
        }
        let at = r.at();
        let version = r.u16("version")?;
        if version != REPLY_VERSION
            && version != REPLY_VERSION_REASONING
            && version != REPLY_VERSION_VALUES
        {
            return Err(r.refuse_at(
                at,
                "unknown model reply encoding version",
                format!(
                    "version={version}, supported={REPLY_VERSION},{REPLY_VERSION_REASONING},{REPLY_VERSION_VALUES}"
                ),
            ));
        }
        let version_at = at;
        let structured = version == REPLY_VERSION_VALUES;
        let text = r.text("reply text", 0, MAX_MESSAGE_BYTES)?;
        let n = r.count("calls", MAX_REPLY_CALLS)?;
        let mut calls = Vec::with_capacity(n);
        for _ in 0..n {
            let call = read_call_ref(&mut r)?;
            let (at, tag) = r.tag("arguments form")?;
            let args = match tag {
                0x01 => {
                    let k = r.count("arguments", MAX_ARGUMENTS)?;
                    let mut values = Vec::with_capacity(k);
                    for _ in 0..k {
                        let name = r.text("argument name", 0, MAX_CALL_ID_BYTES)?;
                        let value = read_value(&mut r, structured, 0)?;
                        values.push((name, value));
                    }
                    let forward = r.text("forward bytes", 0, MAX_CALL_ARGUMENT_BYTES)?;
                    CallArgs::Parsed { values, forward }
                }
                0x02 => {
                    let (fat, fault) = r.tag("argument fault")?;
                    CallArgs::Malformed(match fault {
                        0x01 => ArgFault::NotJson,
                        0x02 => ArgFault::NotObject,
                        0x03 => ArgFault::DuplicateName,
                        0x04 => ArgFault::NotInForm,
                        other => return Err(r.unknown_tag("argument fault", fat, other)),
                    })
                }
                other => return Err(r.unknown_tag("arguments form", at, other)),
            };
            calls.push(NativeCall { call, args });
        }
        let (at, tag) = r.tag("stop reason")?;
        let stop = match tag {
            0x01 => StopReason::Stop,
            0x02 => StopReason::ToolCalls,
            0x03 => StopReason::Length,
            0x04 => StopReason::Filtered,
            0x05 => StopReason::Other,
            other => return Err(r.unknown_tag("stop reason", at, other)),
        };
        let truncated = r.bool_("truncated")?;
        let usage = Usage {
            prompt_tokens: r.u32("prompt tokens")?,
            completion_tokens: r.u32("completion tokens")?,
        };
        let raw = r.text("raw reply", 0, MAX_RAW_REPLY_BYTES)?;
        let reasoning = match version {
            REPLY_VERSION_REASONING => Some(r.text("reply reasoning", 0, MAX_REASONING_BYTES)?),
            REPLY_VERSION_VALUES => {
                let (at, tag) = r.tag("reply reasoning")?;
                match tag {
                    0x01 => None,
                    0x02 => Some(r.text("reply reasoning", 0, MAX_REASONING_BYTES)?),
                    other => return Err(r.unknown_tag("reply reasoning", at, other)),
                }
            }
            _ => None,
        };
        r.finish("model reply")?;
        if structured
            && !calls.iter().any(|c| match &c.args {
                CallArgs::Parsed { values, .. } => values.iter().any(|(_, v)| v.is_structured()),
                CallArgs::Malformed(_) => false,
            })
        {
            // One reply, one byte string.
            return Err(r.refuse_at(
                version_at,
                "a version 3 reply that holds no number text, list or map",
                "structured=0",
            ));
        }
        let reply = ModelReply {
            text,
            calls,
            stop,
            truncated,
            usage,
            raw,
            reasoning,
        };
        check_reply(&reply).map_err(|(what, detail)| r.refuse_at(0, &what, detail))?;
        Ok(reply)
    }
}

// -------------------------------------------------------------- the chain

/// Why a model call failed, as a closed set (C71): never decided by a pattern
/// over message text. The edge classifies from typed facts (an HTTP status, a
/// socket error, a protocol breach).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFailureKind {
    /// HTTP 429.
    RateLimited,
    /// HTTP 5xx.
    ServerError,
    /// The connection could not be made or broke (including a body cut short).
    Connection,
    /// The call's wall budget passed.
    TimedOut,
    /// The endpoint does not do what was asked (404, 405, 415, 422): never a
    /// switch to a text protocol (C22 a).
    Unsupported,
    /// HTTP 400 and any other 4xx not named here.
    BadRequest,
    /// HTTP 401 or 403.
    Auth,
    /// The endpoint said the prompt is past its context window.
    ContextLength,
    /// The reply broke the protocol: wrong content type, not strict JSON, a
    /// field missing or of the wrong type, no usage counts.
    Malformed,
    /// The request could not be written (a message that is not UTF-8 text).
    Unrenderable,
}

impl ModelFailureKind {
    /// True for the four kinds C54 retries.
    pub fn retryable(self) -> bool {
        matches!(
            self,
            ModelFailureKind::RateLimited
                | ModelFailureKind::ServerError
                | ModelFailureKind::Connection
                | ModelFailureKind::TimedOut
        )
    }

    pub const ALL: [ModelFailureKind; 10] = [
        ModelFailureKind::RateLimited,
        ModelFailureKind::ServerError,
        ModelFailureKind::Connection,
        ModelFailureKind::TimedOut,
        ModelFailureKind::Unsupported,
        ModelFailureKind::BadRequest,
        ModelFailureKind::Auth,
        ModelFailureKind::ContextLength,
        ModelFailureKind::Malformed,
        ModelFailureKind::Unrenderable,
    ];

    fn tag(self) -> u8 {
        Self::ALL.iter().position(|k| *k == self).unwrap_or(0) as u8 + 1
    }

    fn from_tag(tag: u8) -> Option<ModelFailureKind> {
        (tag as usize)
            .checked_sub(1)
            .and_then(|i| Self::ALL.get(i))
            .copied()
    }
}

/// Why a call of a turn was not made, before any side effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipCause {
    /// The wall budget was spent (C44 b).
    TimeUp,
    /// A cooperative cancel was read (C74).
    Cancelled,
    /// The token ceiling was reached by this reply (C50 b).
    TokenCeiling,
}

/// Why a field of a call broke the declared schema (C24 b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchemaWhy {
    /// The parameter is required and absent.
    Missing,
    /// The argument names no declared parameter.
    Unknown,
    /// The value is of another type, null, array, object or a non-integer
    /// number included.
    WrongType,
    /// An integer outside its range.
    OutOfRange,
    /// A string longer than its limit.
    TooLong,
    /// A string that is not UTF-8 (it cannot reach a process as text).
    NotText,
    /// A field of a typed record (a research or hypothesis note, a memory
    /// summary or query, or an attempt's cause or change) that must say
    /// something is empty (packet LOOP-2).
    Empty,
    /// Packet HAR-OFFER: a string or integer that is not one of its enum's
    /// values.
    NotListed,
    /// Packet HAR-OFFER: a list with fewer items than its least.
    TooFew,
    /// Packet HAR-OFFER: a list with more items than its most, or an
    /// unchecked object holding more values than the bound.
    TooMany,
    /// Packet HAR-OFFER: an unchecked object nested deeper than the bound.
    TooDeep,
    /// Packet HAR-OFFER: a number text that is not JSON number grammar,
    /// is longer than the number bound, or has an exponent of more than six
    /// digits.
    NumberForm,
}

/// Why a call was refused before any executor was asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallRefusal {
    /// The name is not a tool offered in this run (C26 b).
    UnknownTool,
    /// The arguments are not one strict JSON object (C25).
    ArgsMalformed(ArgFault),
    /// An argument breaks the declared schema; `field` is the SHA-256 of the
    /// parameter's name (the name itself is in the text the model was shown).
    Schema {
        field: Digest32,
        why: SchemaWhy,
    },
    /// A `finish` beside another call: the whole turn is refused and no call
    /// ran (C39 b, G-HAR-3).
    FinishBesideOthers,
    /// The reply was cut by the output limit, so no call in it is trusted.
    ReplyTruncated,
    /// The run's tool-call budget is spent.
    CallBudget,
    /// This tool's own `max_calls` is spent.
    ToolBudget,
    /// An argument matched the tool's deny list; `argument` is its index.
    Denied {
        argument: u32,
    },
    Skipped(SkipCause),
    /// A recall named an archive this run has not made, or a message past
    /// the end of that archive (packet PH-1).
    NoSuchArchive,
    /// Under a phased plan, a build tool was called before the run held a
    /// research record and a hypothesis record, or a hypothesis before it
    /// held a research record (packet LOOP-2). The flags say which record
    /// is missing; at least one is true.
    PhaseMissing {
        research: bool,
        hypothesis: bool,
    },
    /// An attempt at a gate whose approach digest equals an earlier
    /// attempt's at the same gate (packet LOOP-2). `earlier` is the digest
    /// of that attempt's [`EntryKind::Attempt`] receipt. The gate was not
    /// asked.
    SameApproach {
        earlier: Digest32,
    },
    /// An attempt that does not say what it answers or what it changes
    /// (packet LOOP-2). The gate was not asked.
    AttemptUnstated(AttemptFault),
    /// A call other than the restate tool while the readback of reset
    /// `reset` is due (packet CTX-1b). Nothing ran.
    ReadbackDue {
        reset: u32,
    },
    /// A restatement that differs from the facts of reset `reset`, or that
    /// does not parse; `tries` counts the wrong readbacks of that reset, this
    /// one included. The model was shown the differences.
    ReadbackWrong {
        reset: u32,
        tries: u32,
    },
    /// A restate call when no readback is due.
    ReadbackNotDue,
    /// A report recall whose `cut` names no section of a report this run
    /// made, or indices past that section's end.
    NoSuchCut,
    /// A file read the loop or the workspace refused (packet CTX-2).
    PathRefused(PathFault),
    /// A graph walk naming no node or no link of the run's work graph, or
    /// whose node reference does not parse (packet CTX-2). `entries` is how
    /// many chain entries the graph was built from.
    GraphRefused {
        fault: GraphFault,
        entries: u64,
    },
    /// A yield beside another call (packet HAR-TURN): the whole turn is
    /// refused and no call ran, as for a finish beside others. A yield ends
    /// the model's part of a user turn, so nothing may run after it in the
    /// same reply, and nothing before it is left half reported.
    YieldBesideOthers,
    /// A symbol read or a seam walk the code graph could not answer
    /// (packet CODE-4): the fault, and the digest of the graph that was
    /// asked.
    CodeRefused {
        fault: CodeFault,
        graph: Digest32,
    },
    /// A call of a tool the plan offers only from user turn `from_turn`
    /// (packet HAR-LATE), made while the model answered an earlier user
    /// turn: the tool was in no request yet. Nothing ran.
    NotYetOffered {
        from_turn: u32,
    },
    /// A build, process or tool call, a memory commit, a finish or a yield
    /// while redesign `redesign` is due or its proposal awaits its answer
    /// (packet COORD-1). Nothing ran. The reading and thinking tools stay
    /// open.
    RedesignDue {
        redesign: u32,
    },
    /// A proposal whose approach digest equals an earlier proposal's
    /// (packet COORD-1). `earlier` is the digest of that proposal's
    /// message. Nothing was sent.
    SameProposal {
        earlier: Digest32,
    },
    /// A propose call when no redesign is due, or after the proposal of
    /// the redesign that is due was sent (packet COORD-1).
    ProposalNotDue,
    /// PLAN-1: tool call is not open under the current plan-first gate state.
    /// Not counted as a failed call.
    NotGranted,
}

/// Why a file read was refused (packet CTX-2). The first three are found by
/// the loop before the workspace is asked; the next five are the
/// workspace's answer; the last two are found by the loop in the bytes the
/// workspace returned, which are stored under `content` so that replay can
/// answer the read without the workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathFault {
    /// The path begins with `/`.
    Absolute,
    /// A component of the path is `..`.
    DotDot,
    /// The path is empty, holds an empty or `.` component, a backslash, a
    /// NUL or a byte that is not UTF-8, or is longer than the limit.
    NotCanonical,
    /// The path leaves the workspace through a symbolic link.
    Escapes,
    /// The path names something that is not a regular file.
    NotAFile,
    /// The path names nothing.
    Missing,
    /// The file is longer than [`MAX_WORKSPACE_FILE_BYTES`].
    TooLarge,
    /// The workspace could not read it; its words are in the run's faults.
    Unreadable,
    /// The file is not UTF-8, so it cannot be shown as text.
    NotText { content: Digest32 },
    /// The lines asked are past the file's end, or `first` is past `last`.
    /// `lines` is the file's line count.
    LineRange { content: Digest32, lines: u32 },
    /// The path matches one of the workspace's exclusions (packet CTX-3);
    /// the loop refuses it before the workspace is asked.
    Excluded,
    /// A component of the path is a symbolic link (packet CTX-3): the
    /// workspace refuses every such path, a link to a file inside the
    /// root included.
    SymlinkComponent,
    /// The path is in neither the interior nor the boundary of the run's
    /// slice (packet CTX-3); the loop refuses it before the workspace is
    /// asked.
    OutOfSlice,
}

impl PathFault {
    /// True for the faults the workspace answers (replay reads them from
    /// the record instead of asking a workspace).
    pub fn from_workspace(&self) -> bool {
        match self {
            PathFault::Escapes
            | PathFault::NotAFile
            | PathFault::Missing
            | PathFault::TooLarge
            | PathFault::Unreadable
            | PathFault::SymlinkComponent => true,
            PathFault::Absolute
            | PathFault::DotDot
            | PathFault::NotCanonical
            | PathFault::NotText { .. }
            | PathFault::LineRange { .. }
            | PathFault::Excluded
            | PathFault::OutOfSlice => false,
        }
    }
}

/// Why a graph walk was refused (packet CTX-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphFault {
    /// The node reference does not parse as the report prints one.
    Malformed,
    /// The node is not in the graph.
    NoSuchNode,
    /// The link type is not one of the graph's link types.
    NoSuchLink,
}

/// Why a symbol read or a seam walk was refused (packet CODE-4): the hole
/// the code graph has there, named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeFault {
    /// The code graph was not built from this file.
    NoSuchFile,
    /// The graph holds the file at file level only (the parser refused it,
    /// a C-family file kept at the file floor, a file no module reaches):
    /// it has no symbols. The file read tool reads it.
    FileLevelOnly,
    /// The file holds no symbol of that name.
    NoSuchSymbol,
    /// The name has this many definitions in the file (at least 2: `cfg`
    /// twins, or several `impl` blocks of one type; at most
    /// [`MAX_SYMBOL_DEFINITIONS`]); a symbol read shows exactly one.
    Ambiguous { definitions: u32 },
    /// The workspace's bytes are not the bytes the graph was built from:
    /// `key` is the file key of what the workspace answered and `content`
    /// SHA-256 of those bytes, in the store. The graph's span would be of
    /// other bytes, so nothing is shown.
    Stale { key: Digest32, content: Digest32 },
    /// The symbol is neither interior nor boundary in the run's slice.
    OutOfSlice,
    /// The symbol is longer than [`MAX_SYMBOL_READ_BYTES`].
    TooLarge { bytes: u32 },
    /// The workspace refused the symbol's file, or its bytes are not UTF-8
    /// text: the fault is one of those [`PathFault::from_workspace`] names,
    /// or [`PathFault::NotText`].
    File(PathFault),
}

/// Why an attempt was refused as unstated (packet LOOP-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptFault {
    /// `answers` is 0 and the run has made an attempt at this gate before: a
    /// new attempt names the attempt it answers.
    NamesNone,
    /// `answers` names no attempt this run made at this gate.
    NoSuchAttempt,
    /// `answers` names an attempt and `cause` (why that attempt failed) is
    /// empty.
    NoCause,
    /// `answers` names an attempt and `changes` (what this attempt changes)
    /// is empty.
    NoChange,
}

/// Which typed record a note is (packet LOOP-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoteKind {
    Research,
    Hypothesis,
}

/// Which memory operation a call made (packet LOOP-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOp {
    Commit,
    Recall,
}

/// What became of one call of a turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Disposition {
    /// Refused by the loop; nothing else happened.
    Refused(CallRefusal),
    /// Refused at the capability gate or because no executor could take it
    /// (the same four refusals as [`RefusalKind`], never `ExecutorFailed`).
    Gated {
        kind: RefusalKind,
        dispatch: Dispatch,
    },
    /// An executor was asked and the call ended this way. `output` is the
    /// digest of the bytes the executor returned.
    Ran {
        dispatch: Dispatch,
        executor: Digest32,
        ended: Ended,
        output: Digest32,
        output_len: u64,
    },
    /// An executor was asked and could not do it.
    ExecutorFailed {
        dispatch: Dispatch,
        executor: Digest32,
    },
    /// The accepted `finish`. With no verifier, `pass` is `None` and the
    /// encoding is tag 0x05 and the summary digest: the bytes a finish had
    /// before packet PH-2. With a verifier that passed, `pass` is the digest
    /// of the verifier's pass receipt and the encoding is tag 0x07.
    Finished {
        summary: Digest32,
        pass: Option<Digest32>,
    },
    /// A `finish` the named verifier refused (packet PH-2). Not
    /// [`Disposition::Finished`]. `findings` is the digest of the text shown
    /// to the model. The run continues.
    FinishRefused { findings: Digest32 },
    /// A recall answered from the store (packet PH-1): `span` is the digest
    /// of the archived span read back, `message` the index in it.
    Recalled { span: Digest32, message: u32 },
    /// A typed research or hypothesis record was kept (packet LOOP-2).
    /// `record` is the digest of its [`encode_note`] bytes in the store.
    Noted { kind: NoteKind, record: Digest32 },
    /// The memory port answered (packet LOOP-2). `memory` is the port's
    /// identity; `answer` the digest of the [`MemoryAnswer::encode`] bytes in
    /// the store, which replay reads instead of the memory.
    Memory {
        op: MemoryOp,
        memory: Digest32,
        answer: Digest32,
    },
    /// The memory port was asked and could not answer (packet LOOP-2). Its
    /// words are in the run's faults, beside the chain.
    MemoryFailed { op: MemoryOp, memory: Digest32 },
    /// The readback of reset `reset` matched its facts (packet CTX-1b).
    /// `next_step` is the digest of the stated next step as stored: kept,
    /// never judged.
    Restated { reset: u32, next_step: Digest32 },
    /// A report recall answered from the facts of a reset (packet CTX-1b):
    /// `facts` is the digest of those facts' encoding, `text` of the
    /// section lines shown, uncut.
    ReportRecalled { facts: Digest32, text: Digest32 },
    /// A file read answered from the plan's workspace (packet CTX-2).
    /// `path` is SHA-256 of the relative path, whose bytes are in the store
    /// under it; `key` the file's identity, SHA-256 of
    /// `"om-file-v1" 0x00 path 0x00 commit 0x00 bytes` (om-harness's `file_key`);
    /// `content` SHA-256 of the file's bytes, in the store; lines
    /// `first..=last` (from 1) were shown, `0..=0` for an empty file.
    FileRead {
        path: Digest32,
        key: Digest32,
        content: Digest32,
        first: u32,
        last: u32,
    },
    /// A graph walk answered (packet CTX-2): the graph was built from the
    /// first `entries` entries of the chain, `graph` is its digest and
    /// `answer` the digest of the text shown, in the store.
    GraphWalked {
        entries: u64,
        graph: Digest32,
        answer: Digest32,
    },
    /// The model yielded user turn `user_turn` (packet HAR-TURN). `reply`
    /// is the digest of the stated reply, in the store; `next` is what the
    /// turn source answered when asked for turn `user_turn + 1`.
    Yielded {
        user_turn: u32,
        reply: Digest32,
        next: YieldNext,
    },
    /// One symbol read (packet CODE-4). `path` and `name` are SHA-256 of
    /// the path and of the in-file name, whose bytes are in the store under
    /// them; `key` is the file key of the file version read, which is the
    /// one the graph `graph` was built from, and `file` SHA-256 of that
    /// file's bytes, in the store; `content` is SHA-256 of the symbol's
    /// bytes, in the store; the bytes are `start..end` of the
    /// file (`start < end`); `surface` and `body` are the symbol's digests
    /// as the graph gives them.
    SymbolRead {
        path: Digest32,
        name: Digest32,
        key: Digest32,
        file: Digest32,
        content: Digest32,
        graph: Digest32,
        start: u32,
        end: u32,
        surface: Digest32,
        body: Digest32,
    },
    /// A seam walk answered (packet CODE-4): `path` and `name` as in a
    /// symbol read, `graph` the code graph asked, `answer` the digest of
    /// the text shown, in the store; the graph gave `seams` seams and the
    /// answer lists `listed` of them (`listed <= seams`), whose encoding
    /// (om-harness's `encode_seams`) is in the store under `list`.
    SeamWalked {
        path: Digest32,
        name: Digest32,
        graph: Digest32,
        list: Digest32,
        answer: Digest32,
        seams: u32,
        listed: u32,
    },
    /// The library port answered a query (packet LIB-PORT). `library` is
    /// the port's identity (the plan's); `query` SHA-256 of the query text,
    /// whose bytes are in the store under it; `raw` the digest the port
    /// gave for the reply as it received it; `answer` the digest of the
    /// [`LibraryAnswer::encode`] bytes in the store, which replay reads
    /// instead of the library. The library gave `hits` hits and the text
    /// shown lists `shown` of them (`shown <= hits`).
    LibraryQueried {
        library: Digest32,
        query: Digest32,
        raw: Digest32,
        answer: Digest32,
        hits: u32,
        shown: u32,
    },
    /// The library port was asked and gave no usable answer (packet
    /// LIB-PORT): `query` as above, `fault` the closed kind. Its words are
    /// in the run's faults, beside the chain. The call is not asked again
    /// by the loop.
    LibraryFailed {
        library: Digest32,
        query: Digest32,
        fault: LibraryFault,
    },
    /// The proposal of redesign `number` was built from the chain, stored
    /// and sent up the bus (packet COORD-1): `message` is the digest of the
    /// bus message's encoding, in the store, and the [`EntryKind::Outbox`]
    /// entry that names it follows the turn receipt.
    Proposed { number: u32, message: Digest32 },
}

impl Disposition {
    /// Whether the call did not pass its type, so that under
    /// [`RunPolicy::typed_calls`] the model has neither the call nor a result
    /// of it.
    pub fn is_untyped(&self) -> bool {
        matches!(
            self,
            Disposition::Refused(
                CallRefusal::UnknownTool
                    | CallRefusal::ArgsMalformed(_)
                    | CallRefusal::Schema { .. }
                    | CallRefusal::ReplyTruncated
            )
        )
    }
}

/// Why a library query gave no usable answer (packet LIB-PORT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibraryFault {
    /// No answer came: the host did not resolve, the connection was not
    /// made or broke, or the time limit passed.
    Unreachable,
    /// The transport's rule refused the call: TLS could not be set up or
    /// the peer was not trusted, or a plain endpoint was not loopback.
    TlsRefused,
    /// The library answered an error status (a wrong key, no such
    /// collection, a server error).
    Refused,
    /// An answer came and is not one the loop can use: not the protocol,
    /// not the schema, a point that fails its checks, more hits than
    /// asked, or another library's identity.
    BadReply,
    /// The library was not asked: the query or its hit bound is not one
    /// this library takes, and nothing was sent.
    NotAsked,
}

impl LibraryFault {
    /// The word of this fault in shown text and in a run's record.
    pub fn word(self) -> &'static str {
        match self {
            LibraryFault::Unreachable => "unreachable",
            LibraryFault::TlsRefused => "tls_refused",
            LibraryFault::Refused => "refused",
            LibraryFault::BadReply => "bad_reply",
            LibraryFault::NotAsked => "not_asked",
        }
    }
}

/// What the turn source answered a yield with (packet HAR-TURN).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldNext {
    /// The next user turn was received: its [`EntryKind::UserTurn`] entry
    /// is minted before this turn's receipt, and its text follows the
    /// yield's result in the history.
    Delivered,
    /// No turn is left: the run closes `turns_done` after this receipt.
    Ended,
    /// The source failed (it refused, answered another turn than the one
    /// asked, or a text that is empty, too long or not UTF-8). The words
    /// are in the run's faults; the run closes `turn_source_failed`.
    SourceFailed,
}

/// Where a user turn came from (packet HAR-TURN).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnFrom {
    /// The plan: the task (turn 1) or a listed turn.
    Plan,
    /// The run's turn port, by the identity it gave when the run opened.
    Port(Digest32),
}

/// A user turn the session received (packet HAR-TURN).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserTurnBody {
    /// From 1; turn 1 is the task.
    pub index: u32,
    /// The model turn whose yield received it; 0 for turn 1, received at
    /// open.
    pub after_turn: u32,
    /// SHA-256 of the text, which is in the store, and its length.
    pub text: Digest32,
    pub text_len: u64,
    pub from: TurnFrom,
}

/// A user turn that a reply with no tool call yielded (packet HAR-YIELD,
/// a plan with [`TurnPolicy::text_yields`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextYieldBody {
    /// The model turn whose reply yielded, from 1.
    pub turn: u32,
    /// The user turn the reply answered, from 1.
    pub user_turn: u32,
    /// SHA-256 of the reply's text, which is in the store (an empty text
    /// is the empty bytes' digest), and its length.
    pub reply: Digest32,
    pub reply_len: u64,
    /// What the turn source answered when asked for turn `user_turn + 1`.
    pub next: YieldNext,
}

/// One call of a turn, by digest. `shown` is the digest of the text the model
/// was shown as the call's result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallRecord {
    /// SHA-256 of the call id as the endpoint gave it.
    pub id: Digest32,
    /// SHA-256 of the name as the endpoint gave it.
    pub name: Digest32,
    /// SHA-256 of the forward bytes of a tool call, of the argument vector of
    /// a process call, of the raw argument text otherwise.
    pub args: Digest32,
    pub disposition: Disposition,
    pub shown: Digest32,
}

/// The decision about the wall budget a turn was made under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnShape {
    Normal,
    /// The one bounded turn after the wall budget: no tools offered.
    Summary,
}

/// The reply of a turn, by digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplyRecord {
    /// SHA-256 of [`ModelReply::encode`].
    pub digest: Digest32,
    pub len: u64,
    pub usage: Usage,
    pub stop: StopReason,
}

/// A turn receipt: everything decided in one turn, by digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnBody {
    /// 1 for the first turn.
    pub turn: u32,
    pub shape: TurnShape,
    /// A notice appended before the request.
    pub lead_notice: Option<NoticeRole>,
    /// SHA-256 of [`ModelRequest::encode`], and its length. All zero with a
    /// length of 0 when the request had no encoding: the model was not asked,
    /// `failures` is `[Unrenderable]`, and nothing is stored under the zero
    /// digest.
    pub request: Digest32,
    pub request_len: u64,
    /// The failed attempts before the reply (or before the run gave up).
    pub failures: Vec<ModelFailureKind>,
    pub reply: Option<ReplyRecord>,
    /// A notice appended after the turn.
    pub tail_notice: Option<NoticeRole>,
    pub calls: Vec<CallRecord>,
    /// Totals after this turn.
    pub tokens_total: u64,
    pub tool_calls_total: u32,
    pub idle_turns: u32,
}

/// The one typed outcome of a run (C46). Each is a recorded reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopOutcome {
    /// A `finish` was accepted: a claim by the model, not a verdict (C41 b,
    /// C95 a).
    Finished,
    /// Turns without a call reached the limit (C42).
    IdleLimit,
    /// The turn budget is spent (C45, C48).
    TurnLimit,
    /// The token ceiling was reached (C50 b).
    TokenCeiling,
    /// The wall budget was spent and the bounded summary turn was made (C44 b).
    TimeBudget,
    /// The tool-call budget is spent.
    ToolCallLimit,
    /// The next call could pass the share of the window the plan allows (C103 a).
    ContextWindow,
    /// A cooperative cancel (C74).
    Cancelled,
    /// The model could not be reached or read (C47, C71).
    ModelFailed(ModelFailureKind),
    /// The plan's number of stalled attempts at the gate was reached
    /// (packet LOOP-2, fail forward): the step closed with a failure
    /// record.
    Stalled,
    /// A reset was due and its situation report could not be rendered
    /// under the budget (packet CTX-1b). The words are in the run's faults.
    /// Never a silent truncation.
    ReportUnrenderable,
    /// The plan's number of wrong readbacks after one reset was reached
    /// (packet CTX-1b).
    ReadbackFailed,
    /// The model yielded and the turn source had no turn left (packet
    /// HAR-TURN): the session ended from outside, as a turn limit does. Not
    /// a finish: no claim was made and no verifier was asked.
    TurnsDone,
    /// The model yielded and the turn source failed (packet HAR-TURN). The
    /// words are in the run's faults.
    TurnSourceFailed,
    /// The coordinator answered a proposal with stop (packet COORD-1): the
    /// run closed on its order, the answer is an `Inbox` entry before the
    /// close.
    Halted,
}

/// What the summary of a close is (C75 b: labelled, never passed off as a
/// verdict).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SummaryLabel {
    /// The `summary` of the accepted `finish`.
    FinishClaim,
    /// The last assistant text, kept beside a stop that is not a finish.
    PartialLastText,
    /// The text of the bounded summary turn.
    TimeSummary,
}

/// The summary a close points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SummaryRecord {
    pub label: SummaryLabel,
    pub digest: Digest32,
}

/// A decision point of the agent loop that a governed plan (packet GOV)
/// shows the regulator. The value of an option is the plan's own number:
/// 0 continue or 1 reset; the count of recalled entries kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoopPoint {
    /// Reset the context window now, or continue (`--reset-trigger-permille`).
    Reset,
    /// How many of the recalled entries to keep (`--memory-recall-k`).
    Recall,
    /// The coordinator's monitor: send the nudge (1) or wait (0). Only in
    /// the coordinator's chain (`CoordKind::Governed`), never a loop's.
    Nudge,
    /// The reset trigger of an acting plan (packet GOV-ACT), in thousandths
    /// of the window: asked once, at turn 1, and the answer runs.
    Trigger,
}

impl LoopPoint {
    pub fn tag(self) -> u8 {
        match self {
            LoopPoint::Reset => 0x01,
            LoopPoint::Recall => 0x02,
            LoopPoint::Nudge => 0x03,
            LoopPoint::Trigger => 0x04,
        }
    }
}

/// Where in a turn a clock reading was taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputPoint {
    TurnStart,
    /// Before call `index` of the turn is made.
    BeforeCall(u32),
    /// After the wait before retry number `attempt` (1 for the first retry).
    AfterWait(u32),
    /// After model attempt `attempt` of the turn returned, a reply or a
    /// failure (from 1). Read only under a plan whose policy asks for hooks
    /// (packet LOOP-2).
    AfterModel(u32),
    /// After call `index` of the turn returned from its executor or the
    /// memory port. Read only under a plan whose policy asks for hooks.
    AfterTool(u32),
    /// After model attempt `attempt` of the turn failed and before the wait
    /// for its retry (from 1). Read only under a plan with a live policy
    /// (packet HAR-LIVE): the wait is no longer than the time this reading
    /// leaves to the wall.
    BeforeWait(u32),
    /// After model attempt `attempt` of the turn failed with no retry to
    /// follow (the attempts are spent, or the failure is not retryable) and
    /// before the run closes on it (from 1). Read only under a plan whose
    /// live policy asks for it ([`LivePolicy::read_before_end`], packet
    /// HAR-WALL-END, plan version 18): a cancel or a spent wall read here
    /// ends the turn interrupted and no `ModelFailed` close follows.
    BeforeEnd(u32),
    /// The pause after the proposal of redesign `n` (from 1) was sent and
    /// the bus was waited on (packet COORD-1, plan version 19): no model
    /// was asked. The `Inbox` entries of what the wait took in follow.
    AwaitAnswer(u32),
}

/// What the gate measured for one attempt (packet LOOP-2): the verifier's
/// own answer, never the model's claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateResult {
    /// The verifier passed; the digest of its pass receipt.
    Passed(Digest32),
    /// The verifier refused; the digest of its findings.
    Failed(Digest32),
}

/// One attempt at a gate (packet LOOP-2, R22 card section 12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttemptBody {
    pub turn: u32,
    /// The call of the turn that made the attempt (the `finish`).
    pub call: u32,
    /// The attempt's number at this gate, from 1.
    pub number: u32,
    /// SHA-256 of the gate's name (the verifier).
    pub gate: Digest32,
    /// The approach digest (see `om-harness`'s run module for its bytes).
    pub approach: Digest32,
    /// The attempt this one answers, 0 for none (the first).
    pub answers: u32,
    /// Digest of the stated cause of the answered attempt's failure, as
    /// stored (the empty string's digest for a first attempt that states
    /// none).
    pub cause: Digest32,
    /// Digest of what this attempt states it changes, as stored.
    pub changes: Digest32,
    pub result: GateResult,
    /// Whether the gate result moved from the answered attempt's: passed,
    /// or findings whose digest differs. True for a first attempt.
    pub moved: bool,
    /// Whether this attempt is stalled: not moved, and no new memory entry
    /// since the attempt before it at this gate.
    pub stalled: bool,
    /// Stalled attempts at this gate so far, this one included.
    pub stalled_total: u32,
}

/// What became of the memory commit of a reset's report (packet CTX-1b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetMemory {
    /// The plan names no memory.
    None,
    /// The memory port committed the report text. `answer` is the digest of
    /// the [`MemoryAnswer::encode`] bytes in the store.
    Committed { memory: Digest32, answer: Digest32 },
    /// The memory port was asked and could not answer; the reset happened
    /// all the same. Its words are in the run's faults.
    Failed { memory: Digest32 },
}

/// One reset of the context window (packet CTX-1b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResetBody {
    pub turn: u32,
    /// The reset's number in the run, from 1.
    pub number: u32,
    /// Digest of the situation report facts' encoding, in the store.
    pub facts: Digest32,
    /// Digest of the rendered report text, in the store, and its length.
    pub text: Digest32,
    pub text_len: u64,
    /// The report budget: `window * budget_permille / 1000` tokens, and
    /// those tokens times [`REPORT_BYTES_PER_TOKEN`] bytes.
    pub budget_tokens: u64,
    pub budget_bytes: u64,
    /// Sections the rendering cut.
    pub cuts: u32,
    /// The indices of the history messages the reset dropped,
    /// `dropped_first..=dropped_last` (the system text, index 0, is never
    /// dropped), and the digest of their [`encode_span`] in the store.
    pub dropped_first: u32,
    pub dropped_last: u32,
    pub dropped: Digest32,
    pub memory: ResetMemory,
}

/// What a reset handed in under a graph policy (packet CTX-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandedBody {
    /// The reset's number.
    pub reset: u32,
    /// The digest of the work graph the neighbourhood was walked in, and
    /// how many chain entries (those before the `Reset` entry) it was
    /// built from.
    pub graph: Digest32,
    pub entries: u64,
    /// The digest of the neighbourhood's encoding.
    pub neighbourhood: Digest32,
    /// The bytes of the pinned file messages' text, and the file budget.
    pub file_bytes: u64,
    pub budget_bytes: u64,
    /// The keys of the files pinned, in canonical order (path bytes, then
    /// commit), and of the files reached and not pinned, in the same order.
    pub handed: Vec<Digest32>,
    pub cut: Vec<Digest32>,
    /// Packet CODE-PIN, only under a plan whose resets pin symbols
    /// ([`GraphPolicy::symbol_pins`]): how each handed file was pinned, one
    /// for each key of `handed`, in its order. `None` keeps the entry's
    /// bytes of before (tag 0x0a); `Some` is tag 0x0d.
    pub pins: Option<Vec<FilePin>>,
}

/// How one handed file was pinned (packet CODE-PIN).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilePin {
    /// The bytes of the message the whole-file rule pins for this file
    /// version, and of the message pinned. Equal for a whole pin; for a
    /// symbol pin `pinned_bytes < whole_bytes`, and the difference is the
    /// bytes the symbol rule saved.
    pub whole_bytes: u64,
    pub pinned_bytes: u64,
    pub rule: PinRule,
}

/// Which rule pinned a file (packet CODE-PIN).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PinRule {
    /// The symbols the record proves the run read in this file version,
    /// each once, outermost only (a symbol inside another pinned one is
    /// shown by it), ascending by span. Not empty.
    Symbols(Vec<SymbolPin>),
    /// The whole file, for the reason named.
    Whole(WholeWhy),
}

/// One symbol a reset pinned (packet CODE-PIN): the span and digests a
/// successful symbol read recorded ([`Disposition::SymbolRead`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymbolPin {
    /// SHA-256 of the in-file name, whose bytes are in the store.
    pub name: Digest32,
    /// `start < end`, within the file.
    pub start: u32,
    pub end: u32,
    /// SHA-256 of the symbol's bytes, in the store.
    pub content: Digest32,
    pub surface: Digest32,
    pub body: Digest32,
}

/// Why a file under a symbol pin rule was pinned whole (packet CODE-PIN).
/// The whole file is the floor: each of these keeps what the whole-file
/// rule kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WholeWhy {
    /// The record holds no successful symbol read of this path: no symbol
    /// set is proven.
    NoSymbolRead,
    /// The record holds no successful symbol read of this path and a symbol
    /// read of it the code graph refused as file level only (a C-family
    /// file in a build without the feature, a file the parser refused or no
    /// module reaches).
    FileLevelOnly,
    /// A symbol of this path was read in another version of the file than
    /// the one the walk reached: the spans are not proven of these bytes.
    Stale,
    /// The symbol pin would not be smaller than the whole pin.
    NoSaving,
}

/// The kinds of entry of the chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntryKind {
    /// First entry. `plan` is SHA-256 of the plan's encoding; `model` the
    /// identity the model port gave; `window` the context window it reported
    /// (C103 a: a run cannot open without one).
    ///
    /// ```text
    /// 0x01 plan:digest model:digest window:u32 (>= 1)
    /// ```
    Open {
        plan: Digest32,
        model: Digest32,
        window: u32,
    },
    /// A recorded input: the clock reading and the cancel flag the loop acted
    /// on.
    ///
    /// ```text
    /// 0x02 turn:u32 (>= 1) point elapsed_millis:u64 cancelled:bool
    /// point = 0x01 turn_start | 0x02 before_call index:u32 | 0x03 after_wait attempt:u32
    ///       | 0x04 after_model attempt:u32 (>= 1) | 0x05 after_tool index:u32
    ///       | 0x06 before_wait attempt:u32 (>= 1) | 0x07 before_end attempt:u32 (>= 1)
    ///       | 0x08 await_answer redesign:u32 (>= 1)
    /// ```
    Input {
        turn: u32,
        point: InputPoint,
        elapsed_millis: u64,
        cancelled: bool,
    },
    /// Minted before a call that has a side effect is made, so the chain
    /// holds that the call was about to be made ahead of what it gave back.
    /// A crash leaves that evidence only where the holder of the log writes
    /// each entry out as it is minted. `args` is as in [`CallRecord`].
    ///
    /// ```text
    /// 0x03 turn:u32 call:u32 executor:digest (not zero) dispatch args:digest
    /// ```
    Intent {
        turn: u32,
        call: u32,
        executor: Digest32,
        dispatch: Dispatch,
        args: Digest32,
    },
    /// The turn receipt.
    ///
    /// ```text
    /// 0x04 turn:u32 shape lead:opt-role request:digest request_len:u64
    ///      failure_count:u32 (<= 16) failure:u8*  reply:opt-reply  tail:opt-role
    ///      call_count:u32 (<= 32) call*  tokens_total:u64 tool_calls_total:u32 idle_turns:u32
    /// shape = 0x01 normal | 0x02 summary     opt-role = 0x01 | 0x02 role
    /// opt-reply = 0x01 | 0x02 digest len:u64 prompt:u32 completion:u32 stop:u8
    /// call = id:digest name:digest args:digest disposition shown:digest
    /// disposition = 0x01 refused reason
    ///             | 0x02 gated kind:u8 dispatch
    ///             | 0x03 ran dispatch executor:digest ended output:digest output_len:u64
    ///             | 0x04 executor_failed dispatch executor:digest
    ///             | 0x05 finished summary:digest
    ///             | 0x06 recalled span:digest message:u32
    ///             | 0x07 finished summary:digest pass:digest
    ///             | 0x08 finish_refused findings:digest
    ///             | 0x09 noted kind:u8 (0x01 research | 0x02 hypothesis) record:digest
    ///             | 0x0a memory op:u8 (0x01 commit | 0x02 recall) memory:digest answer:digest
    ///             | 0x0b memory_failed op:u8 memory:digest
    ///             | 0x0c restated reset:u32 (>= 1) next_step:digest
    ///             | 0x0d report_recalled facts:digest (not zero) text:digest
    ///             | 0x10 yielded user_turn:u32 (>= 1) reply:digest
    ///               next:(0x01 delivered | 0x02 ended | 0x03 source_failed)
    ///             | 0x13 library_queried library:digest (not zero) query:digest (not zero)
    ///               raw:digest answer:digest hits:u32 (<= 64) shown:u32 (<= hits)
    ///             | 0x14 library_failed library:digest (not zero) query:digest (not zero)
    ///               fault:(0x01 unreachable | 0x02 tls_refused | 0x03 refused | 0x04 bad_reply |
    ///                      0x05 not_asked)
    ///             | 0x15 proposed number:u32 (>= 1) message:digest (not zero)
    /// reason = 0x01 unknown_tool | 0x02 args_malformed fault:u8 | 0x03 schema field:digest why:u8
    ///        | 0x04 finish_beside_others | 0x05 reply_truncated | 0x06 call_budget
    ///        | 0x07 tool_budget | 0x08 denied argument:u32 | 0x09 skipped cause:u8
    ///        | 0x0a no_such_archive | 0x0b phase_missing missing:u8 (1 research, 2 hypothesis, 3 both)
    ///        | 0x0c same_approach earlier:digest
    ///        | 0x0d attempt_unstated fault:u8 (1 names_none, 2 no_such_attempt, 3 no_cause, 4 no_change)
    ///        | 0x0e readback_due reset:u32 (>= 1) | 0x0f readback_wrong reset:u32 (>= 1) tries:u32 (>= 1)
    ///        | 0x10 readback_not_due | 0x11 no_such_cut
    ///        | 0x14 yield_beside_others
    ///        | 0x16 not_yet_offered from_turn:u32 (>= 2)
    ///        | 0x17 redesign_due redesign:u32 (>= 1) | 0x18 same_proposal earlier:digest (not zero)
    ///        | 0x19 proposal_not_due
    /// why = 0x01 missing .. 0x06 not_text | 0x07 empty
    /// ended = 0x01 exited code:i32 | 0x02 signaled | 0x03 timed_out | 0x04 output_limit
    ///       | 0x05 tool_returned | 0x06 tool_failed
    /// ```
    Turn(TurnBody),
    /// One archive step (packet PH-1): the messages between the pinned head
    /// and the carving floor were moved, unchanged, into the store as one
    /// span, and a pointer notice was added to the pinned head. Minted at
    /// the start of turn `turn`, before its request is built.
    ///
    /// ```text
    /// 0x06 turn:u32 (>= 1) index:u32 (>= 1) span:digest span_len:u64
    ///      messages:u32 (>= 1) pinned:digest
    /// ```
    ///
    /// `span` and `span_len` are the digest and length of the span's
    /// encoding ([`encode_span`]); `messages` is how many it holds; `pinned`
    /// is the digest of the encoding of the pinned head after the step (the
    /// system text, the task and every pointer notice so far).
    Archive {
        turn: u32,
        index: u32,
        span: Digest32,
        span_len: u64,
        messages: u32,
        pinned: Digest32,
    },
    /// One attempt at a gate (packet LOOP-2). Minted after the verifier
    /// answered a `finish` of a plan with an attempt policy, before the turn
    /// receipt.
    ///
    /// ```text
    /// 0x07 turn:u32 (>= 1) call:u32 number:u32 (>= 1) gate:digest approach:digest
    ///      answers:u32 (< number) cause:digest changes:digest
    ///      result:(0x01 passed pass:digest | 0x02 failed findings:digest)
    ///      moved:bool stalled:bool stalled_total:u32
    /// ```
    Attempt(AttemptBody),
    /// The request id the server gave for model attempt `attempt` of turn
    /// `turn` (packet LOOP-2; om-server's `x-om-request-id`). Minted after
    /// the `AfterModel` reading of that attempt, only under hooks and only
    /// when the model port has one.
    ///
    /// ```text
    /// 0x08 turn:u32 (>= 1) attempt:u32 (>= 1) request_id:u64
    /// ```
    Served {
        turn: u32,
        attempt: u32,
        request_id: u64,
    },
    /// What served model attempt `attempt` of turn `turn` of a sealed plan
    /// (packet SEAL, version 21): the server's request id, and the run
    /// record and driver ticket, each as the port reported them (om-server's
    /// `x-om-request-id`, `x-om-record`, `x-om-ticket`). Minted after every
    /// attempt, answered or failed, after its `AfterModel` reading when the
    /// plan has hooks.
    ///
    /// ```text
    /// 0x11 turn:u32 (>= 1) attempt:u32 (>= 1)
    ///      request_id:(0x01 none | 0x02 u64)
    ///      at:(0x01 none | 0x02 record:digest (not zero) ticket:u64)
    /// ```
    Sealed {
        turn: u32,
        attempt: u32,
        request_id: Option<u64>,
        at: Option<(Digest32, u64)>,
    },
    /// The regulator's verdict at one loop decision point of a governed plan
    /// (packet GOV, version 22). `default` is what the plan does, and runs;
    /// `proposed` what the regulator would have chosen. At a `Trigger` point
    /// (packet GOV-ACT, version 23) `proposed` runs and the default does not;
    /// `receipt` the digest of the regulator's Decide receipt, which the
    /// regulator log holds. Never part of a request, a reset report or a
    /// recall: the worker does not see it.
    ///
    /// ```text
    /// 0x12 turn:u32 (>= 1) point:(0x01 reset | 0x02 recall | 0x04 trigger)
    ///      default:u16 proposed:u16 receipt:digest (not zero)
    /// ```
    Governed {
        turn: u32,
        point: LoopPoint,
        default: u16,
        proposed: u16,
        receipt: Digest32,
    },
    /// One reset of the context window (packet CTX-1b). Minted at the start
    /// of turn `turn`, after its `TurnStart` reading and before its request
    /// is built.
    ///
    /// ```text
    /// 0x09 turn:u32 (>= 1) number:u32 (>= 1) facts:digest (not zero)
    ///      text:digest text_len:u64 (<= budget_bytes) budget_tokens:u64 (>= 1)
    ///      budget_bytes:u64 (= budget_tokens * 4) cuts:u32
    ///      dropped_first:u32 (>= 1) dropped_last:u32 (>= dropped_first) dropped:digest
    ///      memory:(0x01 none | 0x02 committed memory:digest answer:digest
    ///             | 0x03 failed memory:digest)
    /// ```
    Reset(ResetBody),
    /// What a reset under a graph policy handed in (packet CTX-2), minted
    /// directly after the `Reset` entry of the same number, so that the
    /// `Reset` entry keeps the bytes it has without a graph.
    ///
    /// ```text
    /// 0x0a reset:u32 (>= 1) graph:digest (not zero) entries:u64 (>= 1)
    ///      neighbourhood:digest (not zero) file_bytes:u64 (<= budget_bytes)
    ///      budget_bytes:u64 (>= 1)
    ///      handed_count:u32 handed_key:digest* cut_count:u32 cut_key:digest*
    ///      (handed + cut <= MAX_HANDED_FILES, no key twice)
    /// 0x0d the fields of 0x0a, then pin* (one for each handed key, packet
    ///      CODE-PIN, only under a plan whose resets pin symbols)
    /// ```
    Handed(HandedBody),
    /// A user turn the session received (packet HAR-TURN). Turn 1 (the
    /// task) is minted right after `Open`, under a turn policy only; a later
    /// turn during the model turn that yielded, after the yield was
    /// answered and before that turn's receipt.
    ///
    /// ```text
    /// 0x0b index:u32 (>= 1) after_turn:u32 (0 exactly for index 1)
    ///      text:digest text_len:u64 (1 ..= 1 MiB)
    ///      from:(0x01 plan | 0x02 port identity:digest (not zero))
    /// ```
    UserTurn(UserTurnBody),
    /// A reply with no tool call yielded the user turn (packet HAR-YIELD,
    /// only under a plan with text yields). Minted during the model turn
    /// `turn`, after its reply and before the `UserTurn` entry of the turn
    /// it delivered (if any) and before that turn's receipt.
    ///
    /// ```text
    /// 0x0c turn:u32 (>= 1) user_turn:u32 (>= 1) reply:digest
    ///      reply_len:u64 (<= 8 MiB)
    ///      next:(0x01 delivered | 0x02 ended | 0x03 source_failed)
    /// ```
    TextYield(TextYieldBody),
    /// A hard trigger fired under a coordination policy (packet COORD-1,
    /// plan version 19): redesign `number` (from 1) of the run began, and
    /// why. Minted where the trigger was found: after the turn receipt of
    /// the attempt that reached the stall limit or of the refusal that
    /// reached the same-approach limit, or after the `Inbox` entry of the
    /// order.
    ///
    /// ```text
    /// 0x0e number:u32 (>= 1) trigger
    /// trigger = 0x01 stall_limit stalled:u32 (>= 1) | 0x02 same_approach refusals:u32 (>= 1)
    ///         | 0x03 ordered order:digest (not zero)
    /// ```
    Redesign { number: u32, trigger: bus::Trigger },
    /// A message the run sent up the bus (packet COORD-1): the digest of
    /// its encoding (in the store), its body tag and its envelope sequence
    /// number. Minted after the turn receipt of the call that made it.
    ///
    /// ```text
    /// 0x0f message:digest (not zero) body:u8 (0x01 proposal) seq:u32 (>= 1)
    /// ```
    Outbox {
        message: Digest32,
        body: u8,
        seq: u32,
    },
    /// A message the run took in from the bus (packet COORD-1): the digest
    /// of its encoding (in the store, where replay reads it), its body tag
    /// and its envelope sequence number. Minted after the `Input` reading
    /// whose poll or wait took it in.
    ///
    /// ```text
    /// 0x10 message:digest (not zero) body:u8 (0x11 nudge | 0x12 order | 0x13 answer
    ///      | 0x14 cancel) seq:u32 (>= 1)
    /// ```
    Inbox {
        message: Digest32,
        body: u8,
        seq: u32,
    },
    /// The one typed outcome, last in the chain.
    ///
    /// ```text
    /// 0x05 outcome turns:u32 tool_calls:u32 tokens:u64 summary:(0x01 | 0x02 label:u8 digest)
    /// outcome = 0x01 finished | 0x02 idle_limit | 0x03 turn_limit | 0x04 token_ceiling
    ///         | 0x05 time_budget | 0x06 tool_call_limit | 0x07 context_window
    ///         | 0x08 cancelled | 0x09 model_failed kind:u8 | 0x0a stalled
    ///         | 0x0b report_unrenderable | 0x0c readback_failed
    ///         | 0x0d turns_done | 0x0e turn_source_failed | 0x0f halted
    /// label = 0x01 finish_claim | 0x02 partial_last_text | 0x03 time_summary
    /// ```
    Close {
        outcome: LoopOutcome,
        turns: u32,
        tool_calls: u32,
        tokens: u64,
        summary: Option<SummaryRecord>,
    },
}

/// One entry of the chain, before it is sealed. `prev` and `seq` are filled
/// in by the log, never by a caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopEntryBody {
    pub prev: Digest32,
    pub seq: u64,
    pub kind: EntryKind,
}

fn put_opt_role(out: &mut Vec<u8>, role: &Option<NoticeRole>) {
    match role {
        None => put_u8(out, 0x01),
        Some(r) => {
            put_u8(out, 0x02);
            put_role(out, *r);
        }
    }
}

fn read_opt_role(r: &mut Reader<'_>) -> Result<Option<NoticeRole>, OmError> {
    let (at, tag) = r.tag("optional role")?;
    match tag {
        0x01 => Ok(None),
        0x02 => Ok(Some(read_role(r)?)),
        other => Err(r.unknown_tag("optional role", at, other)),
    }
}

fn put_ended(out: &mut Vec<u8>, ended: Ended) {
    match ended {
        Ended::Exited(code) => {
            put_u8(out, 0x01);
            out.extend_from_slice(&code.to_le_bytes());
        }
        Ended::Signaled => put_u8(out, 0x02),
        Ended::TimedOut => put_u8(out, 0x03),
        Ended::OutputLimit => put_u8(out, 0x04),
        Ended::ToolReturned => put_u8(out, 0x05),
        Ended::ToolFailed => put_u8(out, 0x06),
    }
}

fn read_ended(r: &mut Reader<'_>) -> Result<Ended, OmError> {
    let (at, tag) = r.tag("ended")?;
    Ok(match tag {
        0x01 => Ended::Exited(r.i32("exit code")?),
        0x02 => Ended::Signaled,
        0x03 => Ended::TimedOut,
        0x04 => Ended::OutputLimit,
        0x05 => Ended::ToolReturned,
        0x06 => Ended::ToolFailed,
        other => return Err(r.unknown_tag("ended", at, other)),
    })
}

fn put_gate_kind(out: &mut Vec<u8>, kind: RefusalKind) {
    put_u8(
        out,
        match kind {
            RefusalKind::NoGrant => 0x01,
            RefusalKind::GrantExhausted => 0x02,
            RefusalKind::ExecutorNotAttached => 0x03,
            RefusalKind::ToolNotOffered => 0x04,
            RefusalKind::ExecutorFailed => 0x05,
        },
    );
}

fn put_reason(out: &mut Vec<u8>, reason: &CallRefusal) {
    match reason {
        CallRefusal::UnknownTool => put_u8(out, 0x01),
        CallRefusal::ArgsMalformed(f) => {
            put_u8(out, 0x02);
            put_u8(
                out,
                match f {
                    ArgFault::NotJson => 0x01,
                    ArgFault::NotObject => 0x02,
                    ArgFault::DuplicateName => 0x03,
                    ArgFault::NotInForm => 0x04,
                },
            );
        }
        CallRefusal::Schema { field, why } => {
            put_u8(out, 0x03);
            put_digest(out, field);
            put_u8(
                out,
                match why {
                    SchemaWhy::Missing => 0x01,
                    SchemaWhy::Unknown => 0x02,
                    SchemaWhy::WrongType => 0x03,
                    SchemaWhy::OutOfRange => 0x04,
                    SchemaWhy::TooLong => 0x05,
                    SchemaWhy::NotText => 0x06,
                    SchemaWhy::Empty => 0x07,
                    SchemaWhy::NotListed => 0x08,
                    SchemaWhy::TooFew => 0x09,
                    SchemaWhy::TooMany => 0x0a,
                    SchemaWhy::TooDeep => 0x0b,
                    SchemaWhy::NumberForm => 0x0c,
                },
            );
        }
        CallRefusal::FinishBesideOthers => put_u8(out, 0x04),
        CallRefusal::ReplyTruncated => put_u8(out, 0x05),
        CallRefusal::CallBudget => put_u8(out, 0x06),
        CallRefusal::ToolBudget => put_u8(out, 0x07),
        CallRefusal::Denied { argument } => {
            put_u8(out, 0x08);
            out.extend_from_slice(&argument.to_le_bytes());
        }
        CallRefusal::Skipped(cause) => {
            put_u8(out, 0x09);
            put_u8(
                out,
                match cause {
                    SkipCause::TimeUp => 0x01,
                    SkipCause::Cancelled => 0x02,
                    SkipCause::TokenCeiling => 0x03,
                },
            );
        }
        CallRefusal::NoSuchArchive => put_u8(out, 0x0a),
        CallRefusal::PhaseMissing {
            research,
            hypothesis,
        } => {
            put_u8(out, 0x0b);
            put_u8(out, u8::from(*research) | (u8::from(*hypothesis) << 1));
        }
        CallRefusal::SameApproach { earlier } => {
            put_u8(out, 0x0c);
            put_digest(out, earlier);
        }
        CallRefusal::AttemptUnstated(fault) => {
            put_u8(out, 0x0d);
            put_u8(
                out,
                match fault {
                    AttemptFault::NamesNone => 0x01,
                    AttemptFault::NoSuchAttempt => 0x02,
                    AttemptFault::NoCause => 0x03,
                    AttemptFault::NoChange => 0x04,
                },
            );
        }
        CallRefusal::ReadbackDue { reset } => {
            put_u8(out, 0x0e);
            out.extend_from_slice(&reset.to_le_bytes());
        }
        CallRefusal::ReadbackWrong { reset, tries } => {
            put_u8(out, 0x0f);
            out.extend_from_slice(&reset.to_le_bytes());
            out.extend_from_slice(&tries.to_le_bytes());
        }
        CallRefusal::ReadbackNotDue => put_u8(out, 0x10),
        CallRefusal::NoSuchCut => put_u8(out, 0x11),
        CallRefusal::PathRefused(f) => {
            put_u8(out, 0x12);
            put_path_fault(out, f);
        }
        CallRefusal::GraphRefused { fault, entries } => {
            put_u8(out, 0x13);
            put_u8(
                out,
                match fault {
                    GraphFault::Malformed => 0x01,
                    GraphFault::NoSuchNode => 0x02,
                    GraphFault::NoSuchLink => 0x03,
                },
            );
            out.extend_from_slice(&entries.to_le_bytes());
        }
        CallRefusal::YieldBesideOthers => put_u8(out, 0x14),
        CallRefusal::NotYetOffered { from_turn } => {
            put_u8(out, 0x16);
            out.extend_from_slice(&from_turn.to_le_bytes());
        }
        CallRefusal::RedesignDue { redesign } => {
            put_u8(out, 0x17);
            out.extend_from_slice(&redesign.to_le_bytes());
        }
        CallRefusal::SameProposal { earlier } => {
            put_u8(out, 0x18);
            put_digest(out, earlier);
        }
        CallRefusal::ProposalNotDue => put_u8(out, 0x19),
        CallRefusal::NotGranted => put_u8(out, 0x1a),
        CallRefusal::CodeRefused { fault, graph } => {
            put_u8(out, 0x15);
            match fault {
                CodeFault::NoSuchFile => put_u8(out, 0x01),
                CodeFault::FileLevelOnly => put_u8(out, 0x02),
                CodeFault::NoSuchSymbol => put_u8(out, 0x03),
                CodeFault::Ambiguous { definitions } => {
                    put_u8(out, 0x04);
                    out.extend_from_slice(&definitions.to_le_bytes());
                }
                CodeFault::Stale { key, content } => {
                    put_u8(out, 0x05);
                    put_digest(out, key);
                    put_digest(out, content);
                }
                CodeFault::OutOfSlice => put_u8(out, 0x06),
                CodeFault::TooLarge { bytes } => {
                    put_u8(out, 0x07);
                    out.extend_from_slice(&bytes.to_le_bytes());
                }
                CodeFault::File(f) => {
                    put_u8(out, 0x08);
                    put_path_fault(out, f);
                }
            }
            put_digest(out, graph);
        }
    }
}

fn read_path_fault(r: &mut Reader<'_>) -> Result<PathFault, OmError> {
    let (fat, f) = r.tag("path fault")?;
    Ok(match f {
        0x01 => PathFault::Absolute,
        0x02 => PathFault::DotDot,
        0x03 => PathFault::NotCanonical,
        0x04 => PathFault::Escapes,
        0x05 => PathFault::NotAFile,
        0x06 => PathFault::Missing,
        0x07 => PathFault::TooLarge,
        0x08 => PathFault::Unreadable,
        0x09 => PathFault::NotText {
            content: read_nonzero_digest(r, "file content", "a refused file names no content")?,
        },
        0x0a => PathFault::LineRange {
            content: read_nonzero_digest(r, "file content", "a refused file names no content")?,
            lines: r.u32("file lines")?,
        },
        0x0b => PathFault::Excluded,
        0x0c => PathFault::SymlinkComponent,
        0x0d => PathFault::OutOfSlice,
        other => return Err(r.unknown_tag("path fault", fat, other)),
    })
}

fn put_path_fault(out: &mut Vec<u8>, f: &PathFault) {
    match f {
        PathFault::Absolute => put_u8(out, 0x01),
        PathFault::DotDot => put_u8(out, 0x02),
        PathFault::NotCanonical => put_u8(out, 0x03),
        PathFault::Escapes => put_u8(out, 0x04),
        PathFault::NotAFile => put_u8(out, 0x05),
        PathFault::Missing => put_u8(out, 0x06),
        PathFault::TooLarge => put_u8(out, 0x07),
        PathFault::Unreadable => put_u8(out, 0x08),
        PathFault::NotText { content } => {
            put_u8(out, 0x09);
            put_digest(out, content);
        }
        PathFault::LineRange { content, lines } => {
            put_u8(out, 0x0a);
            put_digest(out, content);
            out.extend_from_slice(&lines.to_le_bytes());
        }
        PathFault::Excluded => put_u8(out, 0x0b),
        PathFault::SymlinkComponent => put_u8(out, 0x0c),
        PathFault::OutOfSlice => put_u8(out, 0x0d),
    }
}

fn read_reason(r: &mut Reader<'_>) -> Result<CallRefusal, OmError> {
    let (at, tag) = r.tag("call refusal")?;
    Ok(match tag {
        0x01 => CallRefusal::UnknownTool,
        0x02 => {
            let (fat, f) = r.tag("argument fault")?;
            CallRefusal::ArgsMalformed(match f {
                0x01 => ArgFault::NotJson,
                0x02 => ArgFault::NotObject,
                0x03 => ArgFault::DuplicateName,
                0x04 => ArgFault::NotInForm,
                other => return Err(r.unknown_tag("argument fault", fat, other)),
            })
        }
        0x03 => {
            let field = r.digest("schema field")?;
            let (wat, w) = r.tag("schema reason")?;
            CallRefusal::Schema {
                field,
                why: match w {
                    0x01 => SchemaWhy::Missing,
                    0x02 => SchemaWhy::Unknown,
                    0x03 => SchemaWhy::WrongType,
                    0x04 => SchemaWhy::OutOfRange,
                    0x05 => SchemaWhy::TooLong,
                    0x06 => SchemaWhy::NotText,
                    0x07 => SchemaWhy::Empty,
                    0x08 => SchemaWhy::NotListed,
                    0x09 => SchemaWhy::TooFew,
                    0x0a => SchemaWhy::TooMany,
                    0x0b => SchemaWhy::TooDeep,
                    0x0c => SchemaWhy::NumberForm,
                    other => return Err(r.unknown_tag("schema reason", wat, other)),
                },
            }
        }
        0x04 => CallRefusal::FinishBesideOthers,
        0x05 => CallRefusal::ReplyTruncated,
        0x06 => CallRefusal::CallBudget,
        0x07 => CallRefusal::ToolBudget,
        0x08 => CallRefusal::Denied {
            argument: r.u32("denied argument")?,
        },
        0x09 => {
            let (cat, c) = r.tag("skip cause")?;
            CallRefusal::Skipped(match c {
                0x01 => SkipCause::TimeUp,
                0x02 => SkipCause::Cancelled,
                0x03 => SkipCause::TokenCeiling,
                other => return Err(r.unknown_tag("skip cause", cat, other)),
            })
        }
        0x0a => CallRefusal::NoSuchArchive,
        0x0b => {
            let (mat, mask) = r.tag("missing records")?;
            if !(1..=3).contains(&mask) {
                return Err(r.refuse_at(
                    mat,
                    "a phase refusal names no missing record, or an unknown one",
                    format!("mask={mask:#04x}"),
                ));
            }
            CallRefusal::PhaseMissing {
                research: mask & 1 != 0,
                hypothesis: mask & 2 != 0,
            }
        }
        0x0c => CallRefusal::SameApproach {
            earlier: r.digest("earlier attempt receipt")?,
        },
        0x0d => {
            let (fat, f) = r.tag("attempt fault")?;
            CallRefusal::AttemptUnstated(match f {
                0x01 => AttemptFault::NamesNone,
                0x02 => AttemptFault::NoSuchAttempt,
                0x03 => AttemptFault::NoCause,
                0x04 => AttemptFault::NoChange,
                other => return Err(r.unknown_tag("attempt fault", fat, other)),
            })
        }
        0x0e => CallRefusal::ReadbackDue {
            reset: nonzero_u32(r, "reset number", "a readback refusal names reset 0")?,
        },
        0x0f => CallRefusal::ReadbackWrong {
            reset: nonzero_u32(r, "reset number", "a readback refusal names reset 0")?,
            tries: nonzero_u32(r, "wrong readbacks", "a wrong readback counts 0 tries")?,
        },
        0x10 => CallRefusal::ReadbackNotDue,
        0x11 => CallRefusal::NoSuchCut,
        0x12 => CallRefusal::PathRefused(read_path_fault(r)?),
        0x13 => {
            let (fat, f) = r.tag("graph fault")?;
            let fault = match f {
                0x01 => GraphFault::Malformed,
                0x02 => GraphFault::NoSuchNode,
                0x03 => GraphFault::NoSuchLink,
                other => return Err(r.unknown_tag("graph fault", fat, other)),
            };
            let eat = r.at();
            let entries = r.u64("graph entries")?;
            if entries == 0 {
                return Err(r.refuse_at(
                    eat,
                    "a graph refusal names a graph of 0 entries",
                    "entries=0",
                ));
            }
            CallRefusal::GraphRefused { fault, entries }
        }
        0x14 => CallRefusal::YieldBesideOthers,
        0x16 => {
            let fat = r.at();
            let from_turn = r.u32("offered from turn")?;
            if from_turn < 2 {
                return Err(r.refuse_at(
                    fat,
                    "a not-yet-offered refusal names a tool offered from user turn 0 or 1",
                    format!("from_turn={from_turn}"),
                ));
            }
            CallRefusal::NotYetOffered { from_turn }
        }
        0x17 => CallRefusal::RedesignDue {
            redesign: nonzero_u32(
                r,
                "redesign number",
                "a redesign-due refusal names redesign 0",
            )?,
        },
        0x18 => CallRefusal::SameProposal {
            earlier: read_nonzero_digest(
                r,
                "earlier proposal",
                "a same-proposal refusal names no earlier proposal",
            )?,
        },
        0x19 => CallRefusal::ProposalNotDue,
        0x1a => CallRefusal::NotGranted,
        0x15 => {
            let (fat, f) = r.tag("code fault")?;
            let fault = match f {
                0x01 => CodeFault::NoSuchFile,
                0x02 => CodeFault::FileLevelOnly,
                0x03 => CodeFault::NoSuchSymbol,
                0x04 => {
                    let dat = r.at();
                    let definitions = r.u32("symbol definitions")?;
                    if definitions < 2 {
                        return Err(r.refuse_at(
                            dat,
                            "an ambiguous symbol names fewer than 2 definitions",
                            format!("definitions={definitions}"),
                        ));
                    }
                    if definitions > MAX_SYMBOL_DEFINITIONS {
                        return Err(r.refuse_at(
                            dat,
                            "an ambiguous symbol names more definitions than a readable file can hold",
                            format!("definitions={definitions}, max={MAX_SYMBOL_DEFINITIONS}"),
                        ));
                    }
                    CodeFault::Ambiguous { definitions }
                }
                0x05 => CodeFault::Stale {
                    key: r.digest("stale file key")?,
                    content: read_nonzero_digest(
                        r,
                        "stale file content",
                        "a stale file names no content",
                    )?,
                },
                0x06 => CodeFault::OutOfSlice,
                0x07 => {
                    let bat = r.at();
                    let bytes = r.u32("symbol bytes")?;
                    if bytes <= MAX_SYMBOL_READ_BYTES {
                        return Err(r.refuse_at(
                            bat,
                            "a symbol refused as too large is within the limit",
                            format!("bytes={bytes}, max={MAX_SYMBOL_READ_BYTES}"),
                        ));
                    }
                    CodeFault::TooLarge { bytes }
                }
                0x08 => {
                    let pat = r.at();
                    let f = read_path_fault(r)?;
                    if !(f.from_workspace() || matches!(f, PathFault::NotText { .. })) {
                        return Err(r.refuse_at(
                            pat,
                            "a symbol read's file fault is not one the workspace or the file's bytes give",
                            format!("fault={f:?}"),
                        ));
                    }
                    CodeFault::File(f)
                }
                other => return Err(r.unknown_tag("code fault", fat, other)),
            };
            CallRefusal::CodeRefused {
                fault,
                graph: read_nonzero_digest(r, "code graph", "a code refusal names no graph")?,
            }
        }
        other => return Err(r.unknown_tag("call refusal", at, other)),
    })
}

fn put_disposition(out: &mut Vec<u8>, d: &Disposition) {
    match d {
        Disposition::Refused(reason) => {
            put_u8(out, 0x01);
            put_reason(out, reason);
        }
        Disposition::Gated { kind, dispatch } => {
            put_u8(out, 0x02);
            put_gate_kind(out, *kind);
            put_dispatch(out, dispatch);
        }
        Disposition::Ran {
            dispatch,
            executor,
            ended,
            output,
            output_len,
        } => {
            put_u8(out, 0x03);
            put_dispatch(out, dispatch);
            put_digest(out, executor);
            put_ended(out, *ended);
            put_digest(out, output);
            out.extend_from_slice(&output_len.to_le_bytes());
        }
        Disposition::ExecutorFailed { dispatch, executor } => {
            put_u8(out, 0x04);
            put_dispatch(out, dispatch);
            put_digest(out, executor);
        }
        Disposition::Finished { summary, pass } => match pass {
            None => {
                put_u8(out, 0x05);
                put_digest(out, summary);
            }
            Some(pass) => {
                put_u8(out, 0x07);
                put_digest(out, summary);
                put_digest(out, pass);
            }
        },
        Disposition::FinishRefused { findings } => {
            put_u8(out, 0x08);
            put_digest(out, findings);
        }
        Disposition::Recalled { span, message } => {
            put_u8(out, 0x06);
            put_digest(out, span);
            out.extend_from_slice(&message.to_le_bytes());
        }
        Disposition::Noted { kind, record } => {
            put_u8(out, 0x09);
            put_u8(
                out,
                match kind {
                    NoteKind::Research => 0x01,
                    NoteKind::Hypothesis => 0x02,
                },
            );
            put_digest(out, record);
        }
        Disposition::Memory { op, memory, answer } => {
            put_u8(out, 0x0a);
            put_u8(out, memory_op_tag(*op));
            put_digest(out, memory);
            put_digest(out, answer);
        }
        Disposition::MemoryFailed { op, memory } => {
            put_u8(out, 0x0b);
            put_u8(out, memory_op_tag(*op));
            put_digest(out, memory);
        }
        Disposition::Restated { reset, next_step } => {
            put_u8(out, 0x0c);
            out.extend_from_slice(&reset.to_le_bytes());
            put_digest(out, next_step);
        }
        Disposition::ReportRecalled { facts, text } => {
            put_u8(out, 0x0d);
            put_digest(out, facts);
            put_digest(out, text);
        }
        Disposition::FileRead {
            path,
            key,
            content,
            first,
            last,
        } => {
            put_u8(out, 0x0e);
            put_digest(out, path);
            put_digest(out, key);
            put_digest(out, content);
            out.extend_from_slice(&first.to_le_bytes());
            out.extend_from_slice(&last.to_le_bytes());
        }
        Disposition::GraphWalked {
            entries,
            graph,
            answer,
        } => {
            put_u8(out, 0x0f);
            out.extend_from_slice(&entries.to_le_bytes());
            put_digest(out, graph);
            put_digest(out, answer);
        }
        Disposition::Yielded {
            user_turn,
            reply,
            next,
        } => {
            put_u8(out, 0x10);
            out.extend_from_slice(&user_turn.to_le_bytes());
            put_digest(out, reply);
            put_u8(
                out,
                match next {
                    YieldNext::Delivered => 0x01,
                    YieldNext::Ended => 0x02,
                    YieldNext::SourceFailed => 0x03,
                },
            );
        }
        Disposition::SymbolRead {
            path,
            name,
            key,
            file,
            content,
            graph,
            start,
            end,
            surface,
            body,
        } => {
            put_u8(out, 0x11);
            put_digest(out, path);
            put_digest(out, name);
            put_digest(out, key);
            put_digest(out, file);
            put_digest(out, content);
            put_digest(out, graph);
            out.extend_from_slice(&start.to_le_bytes());
            out.extend_from_slice(&end.to_le_bytes());
            put_digest(out, surface);
            put_digest(out, body);
        }
        Disposition::SeamWalked {
            path,
            name,
            graph,
            list,
            answer,
            seams,
            listed,
        } => {
            put_u8(out, 0x12);
            put_digest(out, path);
            put_digest(out, name);
            put_digest(out, graph);
            put_digest(out, list);
            put_digest(out, answer);
            out.extend_from_slice(&seams.to_le_bytes());
            out.extend_from_slice(&listed.to_le_bytes());
        }
        Disposition::LibraryQueried {
            library,
            query,
            raw,
            answer,
            hits,
            shown,
        } => {
            put_u8(out, 0x13);
            put_digest(out, library);
            put_digest(out, query);
            put_digest(out, raw);
            put_digest(out, answer);
            out.extend_from_slice(&hits.to_le_bytes());
            out.extend_from_slice(&shown.to_le_bytes());
        }
        Disposition::LibraryFailed {
            library,
            query,
            fault,
        } => {
            put_u8(out, 0x14);
            put_digest(out, library);
            put_digest(out, query);
            put_u8(
                out,
                match fault {
                    LibraryFault::Unreachable => 0x01,
                    LibraryFault::TlsRefused => 0x02,
                    LibraryFault::Refused => 0x03,
                    LibraryFault::BadReply => 0x04,
                    LibraryFault::NotAsked => 0x05,
                },
            );
        }
        Disposition::Proposed { number, message } => {
            put_u8(out, 0x15);
            out.extend_from_slice(&number.to_le_bytes());
            put_digest(out, message);
        }
    }
}

fn memory_op_tag(op: MemoryOp) -> u8 {
    match op {
        MemoryOp::Commit => 0x01,
        MemoryOp::Recall => 0x02,
    }
}

fn read_memory_op(r: &mut Reader<'_>) -> Result<MemoryOp, OmError> {
    let (at, tag) = r.tag("memory operation")?;
    match tag {
        0x01 => Ok(MemoryOp::Commit),
        0x02 => Ok(MemoryOp::Recall),
        other => Err(r.unknown_tag("memory operation", at, other)),
    }
}

fn read_nonzero_digest(r: &mut Reader<'_>, field: &str, what: &str) -> Result<Digest32, OmError> {
    let at = r.at();
    let d = r.digest(field)?;
    if d == Digest32::ZERO {
        return Err(r.refuse_at(at, what, format!("{field}=0000000000000000")));
    }
    Ok(d)
}

fn read_disposition(r: &mut Reader<'_>) -> Result<Disposition, OmError> {
    let (at, tag) = r.tag("disposition")?;
    Ok(match tag {
        0x01 => Disposition::Refused(read_reason(r)?),
        0x02 => {
            let (kat, k) = r.tag("gate refusal")?;
            let kind = match k {
                0x01 => RefusalKind::NoGrant,
                0x02 => RefusalKind::GrantExhausted,
                0x03 => RefusalKind::ExecutorNotAttached,
                0x04 => RefusalKind::ToolNotOffered,
                other => return Err(r.unknown_tag("gate refusal", kat, other)),
            };
            Disposition::Gated {
                kind,
                dispatch: read_dispatch(r)?,
            }
        }
        0x03 => {
            let dispatch = read_dispatch(r)?;
            let eat = r.at();
            let executor = r.digest("executor identity")?;
            if executor == Digest32::ZERO {
                return Err(r.refuse_at(
                    eat,
                    "a call that reached an executor names none",
                    "executor=0000000000000000",
                ));
            }
            Disposition::Ran {
                dispatch,
                executor,
                ended: read_ended(r)?,
                output: r.digest("output digest")?,
                output_len: r.u64("output length")?,
            }
        }
        0x04 => {
            let dispatch = read_dispatch(r)?;
            let eat = r.at();
            let executor = r.digest("executor identity")?;
            if executor == Digest32::ZERO {
                return Err(r.refuse_at(
                    eat,
                    "a call that reached an executor names none",
                    "executor=0000000000000000",
                ));
            }
            Disposition::ExecutorFailed { dispatch, executor }
        }
        0x05 => Disposition::Finished {
            summary: r.digest("summary digest")?,
            pass: None,
        },
        0x07 => Disposition::Finished {
            summary: r.digest("summary digest")?,
            pass: Some(r.digest("verifier pass")?),
        },
        0x08 => Disposition::FinishRefused {
            findings: r.digest("finish findings")?,
        },
        0x06 => Disposition::Recalled {
            span: r.digest("recalled span digest")?,
            message: r.u32("recalled message index")?,
        },
        0x09 => {
            let (kat, k) = r.tag("note kind")?;
            let kind = match k {
                0x01 => NoteKind::Research,
                0x02 => NoteKind::Hypothesis,
                other => return Err(r.unknown_tag("note kind", kat, other)),
            };
            Disposition::Noted {
                kind,
                record: r.digest("note record")?,
            }
        }
        0x0a => Disposition::Memory {
            op: read_memory_op(r)?,
            memory: read_nonzero_digest(r, "memory identity", "a memory answer names no memory")?,
            answer: r.digest("memory answer")?,
        },
        0x0b => Disposition::MemoryFailed {
            op: read_memory_op(r)?,
            memory: read_nonzero_digest(r, "memory identity", "a memory failure names no memory")?,
        },
        0x0c => Disposition::Restated {
            reset: nonzero_u32(r, "reset number", "a readback names reset 0")?,
            next_step: r.digest("next step")?,
        },
        0x0d => Disposition::ReportRecalled {
            facts: read_nonzero_digest(r, "report facts", "a report recall names no facts")?,
            text: r.digest("recalled section text")?,
        },
        0x0e => {
            let path = read_nonzero_digest(r, "file path", "a file read names no path")?;
            let key = read_nonzero_digest(r, "file key", "a file read names no key")?;
            let content = read_nonzero_digest(r, "file content", "a file read names no content")?;
            let lat = r.at();
            let first = r.u32("first line")?;
            let last = r.u32("last line")?;
            if (first == 0) != (last == 0) || first > last {
                return Err(r.refuse_at(
                    lat,
                    "a file read's lines are not first..=last from 1, or 0..=0",
                    format!("first={first}, last={last}"),
                ));
            }
            Disposition::FileRead {
                path,
                key,
                content,
                first,
                last,
            }
        }
        0x0f => {
            let eat = r.at();
            let entries = r.u64("graph entries")?;
            if entries == 0 {
                return Err(r.refuse_at(
                    eat,
                    "a graph walk names a graph of 0 entries",
                    "entries=0",
                ));
            }
            Disposition::GraphWalked {
                entries,
                graph: read_nonzero_digest(r, "graph", "a graph walk names no graph")?,
                answer: r.digest("graph walk answer")?,
            }
        }
        0x10 => {
            let user_turn = nonzero_u32(r, "user turn", "a yield names user turn 0")?;
            let reply = r.digest("yield reply")?;
            let (nat, n) = r.tag("yield next")?;
            let next = match n {
                0x01 => YieldNext::Delivered,
                0x02 => YieldNext::Ended,
                0x03 => YieldNext::SourceFailed,
                other => return Err(r.unknown_tag("yield next", nat, other)),
            };
            Disposition::Yielded {
                user_turn,
                reply,
                next,
            }
        }
        0x11 => {
            let path = read_nonzero_digest(r, "symbol path", "a symbol read names no path")?;
            let name = read_nonzero_digest(r, "symbol name", "a symbol read names no symbol")?;
            let key = r.digest("file key")?;
            let file = r.digest("symbol file content")?;
            let content = r.digest("symbol content")?;
            let graph = read_nonzero_digest(r, "code graph", "a symbol read names no code graph")?;
            let sat = r.at();
            let start = r.u32("symbol start")?;
            let end = r.u32("symbol end")?;
            if start >= end {
                return Err(r.refuse_at(
                    sat,
                    "a symbol read's span is not start..end with start < end",
                    format!("start={start}, end={end}"),
                ));
            }
            Disposition::SymbolRead {
                path,
                name,
                key,
                file,
                content,
                graph,
                start,
                end,
                surface: r.digest("symbol surface")?,
                body: r.digest("symbol body")?,
            }
        }
        0x12 => {
            let path = read_nonzero_digest(r, "symbol path", "a seam walk names no path")?;
            let name = read_nonzero_digest(r, "symbol name", "a seam walk names no symbol")?;
            let graph = read_nonzero_digest(r, "code graph", "a seam walk names no code graph")?;
            let list = r.digest("seam walk list")?;
            let answer = r.digest("seam walk answer")?;
            let cat = r.at();
            let seams = r.u32("seams")?;
            let listed = r.u32("listed seams")?;
            if listed > seams {
                return Err(r.refuse_at(
                    cat,
                    "a seam walk lists more seams than the graph gave",
                    format!("seams={seams}, listed={listed}"),
                ));
            }
            Disposition::SeamWalked {
                path,
                name,
                graph,
                list,
                answer,
                seams,
                listed,
            }
        }
        0x13 => {
            let library =
                read_nonzero_digest(r, "library identity", "a library query names no library")?;
            let query = read_nonzero_digest(r, "library query", "a library query names no query")?;
            let raw = r.digest("library raw reply")?;
            let answer = r.digest("library answer")?;
            let cat = r.at();
            let hits = r.u32("library hits")?;
            let shown = r.u32("library hits shown")?;
            if hits > MAX_LIBRARY_HITS || shown > hits {
                return Err(r.refuse_at(
                    cat,
                    "a library query shows more hits than the library gave, or holds more than a query may ask",
                    format!("hits={hits}, shown={shown}, max={MAX_LIBRARY_HITS}"),
                ));
            }
            Disposition::LibraryQueried {
                library,
                query,
                raw,
                answer,
                hits,
                shown,
            }
        }
        0x14 => {
            let library =
                read_nonzero_digest(r, "library identity", "a library failure names no library")?;
            let query =
                read_nonzero_digest(r, "library query", "a library failure names no query")?;
            let (fat, f) = r.tag("library fault")?;
            let fault = match f {
                0x01 => LibraryFault::Unreachable,
                0x02 => LibraryFault::TlsRefused,
                0x03 => LibraryFault::Refused,
                0x04 => LibraryFault::BadReply,
                0x05 => LibraryFault::NotAsked,
                other => return Err(r.unknown_tag("library fault", fat, other)),
            };
            Disposition::LibraryFailed {
                library,
                query,
                fault,
            }
        }
        0x15 => Disposition::Proposed {
            number: nonzero_u32(r, "redesign number", "a proposal names redesign 0")?,
            message: read_nonzero_digest(r, "proposal message", "a proposal names no message")?,
        },
        other => return Err(r.unknown_tag("disposition", at, other)),
    })
}

fn put_summary(out: &mut Vec<u8>, s: &Option<SummaryRecord>) {
    match s {
        None => put_u8(out, 0x01),
        Some(rec) => {
            put_u8(out, 0x02);
            put_u8(
                out,
                match rec.label {
                    SummaryLabel::FinishClaim => 0x01,
                    SummaryLabel::PartialLastText => 0x02,
                    SummaryLabel::TimeSummary => 0x03,
                },
            );
            put_digest(out, &rec.digest);
        }
    }
}

impl LoopEntryBody {
    /// The canonical encoding (the `entry` production in the module docs).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(ENTRY_MAGIC);
        out.extend_from_slice(&ENTRY_VERSION.to_le_bytes());
        put_digest(&mut out, &self.prev);
        out.extend_from_slice(&self.seq.to_le_bytes());
        match &self.kind {
            EntryKind::Open {
                plan,
                model,
                window,
            } => {
                put_u8(&mut out, 0x01);
                put_digest(&mut out, plan);
                put_digest(&mut out, model);
                out.extend_from_slice(&window.to_le_bytes());
            }
            EntryKind::Input {
                turn,
                point,
                elapsed_millis,
                cancelled,
            } => {
                put_u8(&mut out, 0x02);
                out.extend_from_slice(&turn.to_le_bytes());
                match point {
                    InputPoint::TurnStart => put_u8(&mut out, 0x01),
                    InputPoint::BeforeCall(i) => {
                        put_u8(&mut out, 0x02);
                        out.extend_from_slice(&i.to_le_bytes());
                    }
                    InputPoint::AfterWait(a) => {
                        put_u8(&mut out, 0x03);
                        out.extend_from_slice(&a.to_le_bytes());
                    }
                    InputPoint::AfterModel(a) => {
                        put_u8(&mut out, 0x04);
                        out.extend_from_slice(&a.to_le_bytes());
                    }
                    InputPoint::AfterTool(i) => {
                        put_u8(&mut out, 0x05);
                        out.extend_from_slice(&i.to_le_bytes());
                    }
                    InputPoint::BeforeWait(a) => {
                        put_u8(&mut out, 0x06);
                        out.extend_from_slice(&a.to_le_bytes());
                    }
                    InputPoint::BeforeEnd(a) => {
                        put_u8(&mut out, 0x07);
                        out.extend_from_slice(&a.to_le_bytes());
                    }
                    InputPoint::AwaitAnswer(n) => {
                        put_u8(&mut out, 0x08);
                        out.extend_from_slice(&n.to_le_bytes());
                    }
                }
                out.extend_from_slice(&elapsed_millis.to_le_bytes());
                put_bool(&mut out, *cancelled);
            }
            EntryKind::Intent {
                turn,
                call,
                executor,
                dispatch,
                args,
            } => {
                put_u8(&mut out, 0x03);
                out.extend_from_slice(&turn.to_le_bytes());
                out.extend_from_slice(&call.to_le_bytes());
                put_digest(&mut out, executor);
                put_dispatch(&mut out, dispatch);
                put_digest(&mut out, args);
            }
            EntryKind::Turn(t) => {
                put_u8(&mut out, 0x04);
                out.extend_from_slice(&t.turn.to_le_bytes());
                put_u8(
                    &mut out,
                    match t.shape {
                        TurnShape::Normal => 0x01,
                        TurnShape::Summary => 0x02,
                    },
                );
                put_opt_role(&mut out, &t.lead_notice);
                put_digest(&mut out, &t.request);
                out.extend_from_slice(&t.request_len.to_le_bytes());
                put_u32(&mut out, t.failures.len());
                for f in &t.failures {
                    put_u8(&mut out, f.tag());
                }
                match &t.reply {
                    None => put_u8(&mut out, 0x01),
                    Some(rep) => {
                        put_u8(&mut out, 0x02);
                        put_digest(&mut out, &rep.digest);
                        out.extend_from_slice(&rep.len.to_le_bytes());
                        out.extend_from_slice(&rep.usage.prompt_tokens.to_le_bytes());
                        out.extend_from_slice(&rep.usage.completion_tokens.to_le_bytes());
                        put_u8(&mut out, stop_tag(rep.stop));
                    }
                }
                put_opt_role(&mut out, &t.tail_notice);
                put_u32(&mut out, t.calls.len());
                for c in &t.calls {
                    put_digest(&mut out, &c.id);
                    put_digest(&mut out, &c.name);
                    put_digest(&mut out, &c.args);
                    put_disposition(&mut out, &c.disposition);
                    put_digest(&mut out, &c.shown);
                }
                out.extend_from_slice(&t.tokens_total.to_le_bytes());
                out.extend_from_slice(&t.tool_calls_total.to_le_bytes());
                out.extend_from_slice(&t.idle_turns.to_le_bytes());
            }
            EntryKind::Close {
                outcome,
                turns,
                tool_calls,
                tokens,
                summary,
            } => {
                put_u8(&mut out, 0x05);
                match outcome {
                    LoopOutcome::Finished => put_u8(&mut out, 0x01),
                    LoopOutcome::IdleLimit => put_u8(&mut out, 0x02),
                    LoopOutcome::TurnLimit => put_u8(&mut out, 0x03),
                    LoopOutcome::TokenCeiling => put_u8(&mut out, 0x04),
                    LoopOutcome::TimeBudget => put_u8(&mut out, 0x05),
                    LoopOutcome::ToolCallLimit => put_u8(&mut out, 0x06),
                    LoopOutcome::ContextWindow => put_u8(&mut out, 0x07),
                    LoopOutcome::Cancelled => put_u8(&mut out, 0x08),
                    LoopOutcome::ModelFailed(kind) => {
                        put_u8(&mut out, 0x09);
                        put_u8(&mut out, kind.tag());
                    }
                    LoopOutcome::Stalled => put_u8(&mut out, 0x0a),
                    LoopOutcome::ReportUnrenderable => put_u8(&mut out, 0x0b),
                    LoopOutcome::ReadbackFailed => put_u8(&mut out, 0x0c),
                    LoopOutcome::TurnsDone => put_u8(&mut out, 0x0d),
                    LoopOutcome::TurnSourceFailed => put_u8(&mut out, 0x0e),
                    LoopOutcome::Halted => put_u8(&mut out, 0x0f),
                }
                out.extend_from_slice(&turns.to_le_bytes());
                out.extend_from_slice(&tool_calls.to_le_bytes());
                out.extend_from_slice(&tokens.to_le_bytes());
                put_summary(&mut out, summary);
            }
            EntryKind::Archive {
                turn,
                index,
                span,
                span_len,
                messages,
                pinned,
            } => {
                put_u8(&mut out, 0x06);
                out.extend_from_slice(&turn.to_le_bytes());
                out.extend_from_slice(&index.to_le_bytes());
                put_digest(&mut out, span);
                out.extend_from_slice(&span_len.to_le_bytes());
                out.extend_from_slice(&messages.to_le_bytes());
                put_digest(&mut out, pinned);
            }
            EntryKind::Attempt(a) => {
                put_u8(&mut out, 0x07);
                out.extend_from_slice(&a.turn.to_le_bytes());
                out.extend_from_slice(&a.call.to_le_bytes());
                out.extend_from_slice(&a.number.to_le_bytes());
                put_digest(&mut out, &a.gate);
                put_digest(&mut out, &a.approach);
                out.extend_from_slice(&a.answers.to_le_bytes());
                put_digest(&mut out, &a.cause);
                put_digest(&mut out, &a.changes);
                match a.result {
                    GateResult::Passed(d) => {
                        put_u8(&mut out, 0x01);
                        put_digest(&mut out, &d);
                    }
                    GateResult::Failed(d) => {
                        put_u8(&mut out, 0x02);
                        put_digest(&mut out, &d);
                    }
                }
                put_bool(&mut out, a.moved);
                put_bool(&mut out, a.stalled);
                out.extend_from_slice(&a.stalled_total.to_le_bytes());
            }
            EntryKind::Served {
                turn,
                attempt,
                request_id,
            } => {
                put_u8(&mut out, 0x08);
                out.extend_from_slice(&turn.to_le_bytes());
                out.extend_from_slice(&attempt.to_le_bytes());
                out.extend_from_slice(&request_id.to_le_bytes());
            }
            EntryKind::Sealed {
                turn,
                attempt,
                request_id,
                at,
            } => {
                put_u8(&mut out, 0x11);
                out.extend_from_slice(&turn.to_le_bytes());
                out.extend_from_slice(&attempt.to_le_bytes());
                match request_id {
                    None => put_u8(&mut out, 0x01),
                    Some(id) => {
                        put_u8(&mut out, 0x02);
                        out.extend_from_slice(&id.to_le_bytes());
                    }
                }
                match at {
                    None => put_u8(&mut out, 0x01),
                    Some((record, ticket)) => {
                        put_u8(&mut out, 0x02);
                        put_digest(&mut out, record);
                        out.extend_from_slice(&ticket.to_le_bytes());
                    }
                }
            }
            EntryKind::Governed {
                turn,
                point,
                default,
                proposed,
                receipt,
            } => {
                put_u8(&mut out, 0x12);
                out.extend_from_slice(&turn.to_le_bytes());
                put_u8(&mut out, point.tag());
                out.extend_from_slice(&default.to_le_bytes());
                out.extend_from_slice(&proposed.to_le_bytes());
                put_digest(&mut out, receipt);
            }
            EntryKind::Reset(b) => {
                put_u8(&mut out, 0x09);
                out.extend_from_slice(&b.turn.to_le_bytes());
                out.extend_from_slice(&b.number.to_le_bytes());
                put_digest(&mut out, &b.facts);
                put_digest(&mut out, &b.text);
                out.extend_from_slice(&b.text_len.to_le_bytes());
                out.extend_from_slice(&b.budget_tokens.to_le_bytes());
                out.extend_from_slice(&b.budget_bytes.to_le_bytes());
                out.extend_from_slice(&b.cuts.to_le_bytes());
                out.extend_from_slice(&b.dropped_first.to_le_bytes());
                out.extend_from_slice(&b.dropped_last.to_le_bytes());
                put_digest(&mut out, &b.dropped);
                match b.memory {
                    ResetMemory::None => put_u8(&mut out, 0x01),
                    ResetMemory::Committed { memory, answer } => {
                        put_u8(&mut out, 0x02);
                        put_digest(&mut out, &memory);
                        put_digest(&mut out, &answer);
                    }
                    ResetMemory::Failed { memory } => {
                        put_u8(&mut out, 0x03);
                        put_digest(&mut out, &memory);
                    }
                }
            }
            EntryKind::Handed(h) => {
                put_u8(&mut out, if h.pins.is_some() { 0x0d } else { 0x0a });
                out.extend_from_slice(&h.reset.to_le_bytes());
                put_digest(&mut out, &h.graph);
                out.extend_from_slice(&h.entries.to_le_bytes());
                put_digest(&mut out, &h.neighbourhood);
                out.extend_from_slice(&h.file_bytes.to_le_bytes());
                out.extend_from_slice(&h.budget_bytes.to_le_bytes());
                for keys in [&h.handed, &h.cut] {
                    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
                    for k in keys {
                        put_digest(&mut out, k);
                    }
                }
                if let Some(pins) = &h.pins {
                    put_pins(&mut out, pins);
                }
            }
            EntryKind::Redesign { number, trigger } => {
                put_u8(&mut out, 0x0e);
                out.extend_from_slice(&number.to_le_bytes());
                bus::put_trigger(&mut out, *trigger);
            }
            EntryKind::Outbox { message, body, seq } => {
                put_u8(&mut out, 0x0f);
                put_digest(&mut out, message);
                put_u8(&mut out, *body);
                out.extend_from_slice(&seq.to_le_bytes());
            }
            EntryKind::Inbox { message, body, seq } => {
                put_u8(&mut out, 0x10);
                put_digest(&mut out, message);
                put_u8(&mut out, *body);
                out.extend_from_slice(&seq.to_le_bytes());
            }
            EntryKind::TextYield(y) => {
                put_u8(&mut out, 0x0c);
                out.extend_from_slice(&y.turn.to_le_bytes());
                out.extend_from_slice(&y.user_turn.to_le_bytes());
                put_digest(&mut out, &y.reply);
                out.extend_from_slice(&y.reply_len.to_le_bytes());
                put_u8(&mut out, yield_next_tag(y.next));
            }
            EntryKind::UserTurn(u) => {
                put_u8(&mut out, 0x0b);
                out.extend_from_slice(&u.index.to_le_bytes());
                out.extend_from_slice(&u.after_turn.to_le_bytes());
                put_digest(&mut out, &u.text);
                out.extend_from_slice(&u.text_len.to_le_bytes());
                match u.from {
                    TurnFrom::Plan => put_u8(&mut out, 0x01),
                    TurnFrom::Port(id) => {
                        put_u8(&mut out, 0x02);
                        put_digest(&mut out, &id);
                    }
                }
            }
        }
        out
    }

    /// Reads an entry back. `base` is the offset of `bytes[0]` in the stream
    /// that holds it, added to every offset a refusal reports.
    pub fn decode(bytes: &[u8], base: usize) -> Result<LoopEntryBody, OmError> {
        let mut r = Reader::for_site(bytes, base, "harness.loop.decode");
        r.header(ENTRY_MAGIC, ENTRY_VERSION, "loop entry")?;
        let prev = r.digest("previous entry digest")?;
        let seq = r.u64("sequence number")?;
        let (kat, kind_tag) = r.tag("entry kind")?;
        let kind = match kind_tag {
            0x01 => {
                let plan = r.digest("plan digest")?;
                let model = r.digest("model identity")?;
                let wat = r.at();
                let window = r.u32("context window")?;
                if window == 0 {
                    return Err(r.refuse_at(wat, "the context window is 0", "window=0"));
                }
                EntryKind::Open {
                    plan,
                    model,
                    window,
                }
            }
            0x02 => {
                let tat = r.at();
                let turn = r.u32("turn")?;
                if turn == 0 {
                    return Err(r.refuse_at(tat, "an input names turn 0", "turn=0"));
                }
                let (pat, ptag) = r.tag("input point")?;
                let point = match ptag {
                    0x01 => InputPoint::TurnStart,
                    0x02 => InputPoint::BeforeCall(r.u32("call index")?),
                    0x03 => InputPoint::AfterWait(r.u32("retry attempt")?),
                    0x04 => InputPoint::AfterModel(nonzero_u32(
                        &mut r,
                        "model attempt",
                        "a reading after a model attempt names attempt 0",
                    )?),
                    0x05 => InputPoint::AfterTool(r.u32("call index")?),
                    0x06 => InputPoint::BeforeWait(nonzero_u32(
                        &mut r,
                        "failed attempt",
                        "a reading before a retry wait names attempt 0",
                    )?),
                    0x07 => InputPoint::BeforeEnd(nonzero_u32(
                        &mut r,
                        "last attempt",
                        "a reading before a model failure closes the run names attempt 0",
                    )?),
                    0x08 => InputPoint::AwaitAnswer(nonzero_u32(
                        &mut r,
                        "redesign number",
                        "a reading of the pause names redesign 0",
                    )?),
                    other => return Err(r.unknown_tag("input point", pat, other)),
                };
                EntryKind::Input {
                    turn,
                    point,
                    elapsed_millis: r.u64("elapsed milliseconds")?,
                    cancelled: r.bool_("cancelled")?,
                }
            }
            0x03 => {
                let turn = r.u32("turn")?;
                let call = r.u32("call")?;
                let eat = r.at();
                let executor = r.digest("executor identity")?;
                if executor == Digest32::ZERO {
                    return Err(r.refuse_at(
                        eat,
                        "an intent names no executor",
                        "executor=0000000000000000",
                    ));
                }
                EntryKind::Intent {
                    turn,
                    call,
                    executor,
                    dispatch: read_dispatch(&mut r)?,
                    args: r.digest("arguments digest")?,
                }
            }
            0x04 => {
                let tat = r.at();
                let turn = r.u32("turn")?;
                if turn == 0 {
                    return Err(r.refuse_at(tat, "a turn receipt names turn 0", "turn=0"));
                }
                let (sat, stag) = r.tag("turn shape")?;
                let shape = match stag {
                    0x01 => TurnShape::Normal,
                    0x02 => TurnShape::Summary,
                    other => return Err(r.unknown_tag("turn shape", sat, other)),
                };
                let lead_notice = read_opt_role(&mut r)?;
                let request = r.digest("request digest")?;
                let request_len = r.u64("request length")?;
                let fc = r.count("failures", MAX_RECORDED_FAILURES)?;
                let mut failures = Vec::with_capacity(fc);
                for _ in 0..fc {
                    let (fat, f) = r.tag("failure kind")?;
                    failures.push(
                        ModelFailureKind::from_tag(f)
                            .ok_or_else(|| r.unknown_tag("failure kind", fat, f))?,
                    );
                }
                let (rat, rtag) = r.tag("reply record")?;
                let reply = match rtag {
                    0x01 => None,
                    0x02 => {
                        let digest = r.digest("reply digest")?;
                        let len = r.u64("reply length")?;
                        let usage = Usage {
                            prompt_tokens: r.u32("prompt tokens")?,
                            completion_tokens: r.u32("completion tokens")?,
                        };
                        let (sat, s) = r.tag("stop reason")?;
                        let stop = match s {
                            0x01 => StopReason::Stop,
                            0x02 => StopReason::ToolCalls,
                            0x03 => StopReason::Length,
                            0x04 => StopReason::Filtered,
                            0x05 => StopReason::Other,
                            other => return Err(r.unknown_tag("stop reason", sat, other)),
                        };
                        Some(ReplyRecord {
                            digest,
                            len,
                            usage,
                            stop,
                        })
                    }
                    other => return Err(r.unknown_tag("reply record", rat, other)),
                };
                let tail_notice = read_opt_role(&mut r)?;
                let cc = r.count("calls", MAX_TURN_CALLS)?;
                let mut calls = Vec::with_capacity(cc);
                for _ in 0..cc {
                    calls.push(CallRecord {
                        id: r.digest("call id digest")?,
                        name: r.digest("call name digest")?,
                        args: r.digest("call arguments digest")?,
                        disposition: read_disposition(&mut r)?,
                        shown: r.digest("shown digest")?,
                    });
                }
                EntryKind::Turn(TurnBody {
                    turn,
                    shape,
                    lead_notice,
                    request,
                    request_len,
                    failures,
                    reply,
                    tail_notice,
                    calls,
                    tokens_total: r.u64("tokens total")?,
                    tool_calls_total: r.u32("tool calls total")?,
                    idle_turns: r.u32("idle turns")?,
                })
            }
            0x05 => {
                let (oat, otag) = r.tag("outcome")?;
                let outcome = match otag {
                    0x01 => LoopOutcome::Finished,
                    0x02 => LoopOutcome::IdleLimit,
                    0x03 => LoopOutcome::TurnLimit,
                    0x04 => LoopOutcome::TokenCeiling,
                    0x05 => LoopOutcome::TimeBudget,
                    0x06 => LoopOutcome::ToolCallLimit,
                    0x07 => LoopOutcome::ContextWindow,
                    0x08 => LoopOutcome::Cancelled,
                    0x09 => {
                        let (fat, f) = r.tag("failure kind")?;
                        LoopOutcome::ModelFailed(
                            ModelFailureKind::from_tag(f)
                                .ok_or_else(|| r.unknown_tag("failure kind", fat, f))?,
                        )
                    }
                    0x0a => LoopOutcome::Stalled,
                    0x0b => LoopOutcome::ReportUnrenderable,
                    0x0c => LoopOutcome::ReadbackFailed,
                    0x0d => LoopOutcome::TurnsDone,
                    0x0e => LoopOutcome::TurnSourceFailed,
                    0x0f => LoopOutcome::Halted,
                    other => return Err(r.unknown_tag("outcome", oat, other)),
                };
                let turns = r.u32("turns")?;
                let tool_calls = r.u32("tool calls")?;
                let tokens = r.u64("tokens")?;
                let (sat, stag) = r.tag("summary")?;
                let summary = match stag {
                    0x01 => None,
                    0x02 => {
                        let (lat, l) = r.tag("summary label")?;
                        let label = match l {
                            0x01 => SummaryLabel::FinishClaim,
                            0x02 => SummaryLabel::PartialLastText,
                            0x03 => SummaryLabel::TimeSummary,
                            other => return Err(r.unknown_tag("summary label", lat, other)),
                        };
                        Some(SummaryRecord {
                            label,
                            digest: r.digest("summary digest")?,
                        })
                    }
                    other => return Err(r.unknown_tag("summary", sat, other)),
                };
                EntryKind::Close {
                    outcome,
                    turns,
                    tool_calls,
                    tokens,
                    summary,
                }
            }
            0x06 => {
                let turn = nonzero_u32(&mut r, "turn", "an archive step names turn 0")?;
                let index =
                    nonzero_u32(&mut r, "archive index", "an archive step names archive 0")?;
                let span = r.digest("span digest")?;
                let span_len = r.u64("span length")?;
                let messages = nonzero_u32(
                    &mut r,
                    "archived messages",
                    "an archive step moves no message",
                )?;
                EntryKind::Archive {
                    turn,
                    index,
                    span,
                    span_len,
                    messages,
                    pinned: r.digest("pinned head digest")?,
                }
            }
            0x07 => EntryKind::Attempt(read_attempt(&mut r)?),
            0x08 => {
                let turn = nonzero_u32(&mut r, "turn", "a served request id names turn 0")?;
                let attempt =
                    nonzero_u32(&mut r, "attempt", "a served request id names attempt 0")?;
                EntryKind::Served {
                    turn,
                    attempt,
                    request_id: r.u64("request id")?,
                }
            }
            0x11 => {
                let turn = nonzero_u32(&mut r, "turn", "a sealed call names turn 0")?;
                let attempt = nonzero_u32(&mut r, "attempt", "a sealed call names attempt 0")?;
                let (at, tag) = r.tag("sealed request id")?;
                let request_id = match tag {
                    0x01 => None,
                    0x02 => Some(r.u64("request id")?),
                    other => return Err(r.unknown_tag("sealed request id", at, other)),
                };
                let (at, tag) = r.tag("sealed record")?;
                let at = match tag {
                    0x01 => None,
                    0x02 => Some((
                        read_nonzero_digest(&mut r, "record", "a sealed call names record zero")?,
                        r.u64("ticket")?,
                    )),
                    other => return Err(r.unknown_tag("sealed record", at, other)),
                };
                EntryKind::Sealed {
                    turn,
                    attempt,
                    request_id,
                    at,
                }
            }
            0x12 => {
                let turn = nonzero_u32(&mut r, "turn", "a governed point names turn 0")?;
                let (at, tag) = r.tag("governed point")?;
                let point = match tag {
                    0x01 => LoopPoint::Reset,
                    0x02 => LoopPoint::Recall,
                    0x03 => LoopPoint::Nudge,
                    0x04 => LoopPoint::Trigger,
                    other => return Err(r.unknown_tag("governed point", at, other)),
                };
                let default = r.u16("governed default")?;
                let proposed = r.u16("governed proposal")?;
                let receipt = read_nonzero_digest(
                    &mut r,
                    "governed receipt",
                    "a governed point names receipt zero",
                )?;
                EntryKind::Governed {
                    turn,
                    point,
                    default,
                    proposed,
                    receipt,
                }
            }
            0x09 => EntryKind::Reset(read_reset_body(&mut r)?),
            0x0a => EntryKind::Handed(read_handed_body(&mut r, false)?),
            0x0d => EntryKind::Handed(read_handed_body(&mut r, true)?),
            0x0b => EntryKind::UserTurn(read_user_turn(&mut r)?),
            0x0c => EntryKind::TextYield(read_text_yield(&mut r)?),
            0x0e => EntryKind::Redesign {
                number: nonzero_u32(&mut r, "redesign number", "a redesign names number 0")?,
                trigger: bus::read_trigger(&mut r)?,
            },
            0x0f | 0x10 => {
                let up = kind_tag == 0x0f;
                let message =
                    read_nonzero_digest(&mut r, "bus message", "a bus entry names no message")?;
                let (bat, body) = r.tag("bus body")?;
                // Only a proposal is sent during a run: the done message
                // follows the close and has no entry.
                let fits = if up {
                    body == 0x01
                } else {
                    (0x11..=0x14).contains(&body)
                };
                if !fits {
                    return Err(r.refuse_at(
                        bat,
                        if up {
                            "an outbox entry names a body other than a proposal"
                        } else {
                            "an inbox entry names a body that is not a down message"
                        },
                        format!("body=0x{body:02x}"),
                    ));
                }
                let seq = nonzero_u32(&mut r, "bus sequence", "a bus entry names sequence 0")?;
                if up {
                    EntryKind::Outbox { message, body, seq }
                } else {
                    EntryKind::Inbox { message, body, seq }
                }
            }
            other => return Err(r.unknown_tag("entry kind", kat, other)),
        };
        r.finish("loop entry")?;
        Ok(LoopEntryBody { prev, seq, kind })
    }
}

/// The tag of what a turn source answered a yield with, in a call's
/// disposition and in a text yield entry alike.
fn yield_next_tag(next: YieldNext) -> u8 {
    match next {
        YieldNext::Delivered => 0x01,
        YieldNext::Ended => 0x02,
        YieldNext::SourceFailed => 0x03,
    }
}

fn read_yield_next(r: &mut Reader<'_>) -> Result<YieldNext, OmError> {
    let (at, tag) = r.tag("yield next")?;
    match tag {
        0x01 => Ok(YieldNext::Delivered),
        0x02 => Ok(YieldNext::Ended),
        0x03 => Ok(YieldNext::SourceFailed),
        other => Err(r.unknown_tag("yield next", at, other)),
    }
}

fn read_text_yield(r: &mut Reader<'_>) -> Result<TextYieldBody, OmError> {
    let turn = nonzero_u32(
        r,
        "text yield turn",
        "a text yield entry names model turn 0",
    )?;
    let user_turn = nonzero_u32(
        r,
        "text yield user turn",
        "a text yield entry names user turn 0",
    )?;
    let reply = r.digest("text yield reply")?;
    let lat = r.at();
    let reply_len = r.u64("text yield reply length")?;
    if reply_len > MAX_MESSAGE_BYTES as u64 {
        return Err(r.refuse_at(
            lat,
            "a text yield entry's reply is longer than a reply's text may be",
            format!("reply_len={reply_len}, max={MAX_MESSAGE_BYTES}"),
        ));
    }
    let next = read_yield_next(r)?;
    Ok(TextYieldBody {
        turn,
        user_turn,
        reply,
        reply_len,
        next,
    })
}

fn read_user_turn(r: &mut Reader<'_>) -> Result<UserTurnBody, OmError> {
    let index = nonzero_u32(r, "user turn index", "a user turn entry names turn 0")?;
    let aat = r.at();
    let after_turn = r.u32("user turn after")?;
    if (index == 1) != (after_turn == 0) {
        return Err(r.refuse_at(
            aat,
            "a user turn entry's model turn does not fit its index (turn 1 is received at open, every later one after a model turn)",
            format!("index={index}, after_turn={after_turn}"),
        ));
    }
    let text = r.digest("user turn text")?;
    let lat = r.at();
    let text_len = r.u64("user turn length")?;
    if text_len == 0 || text_len > MAX_USER_TURN_BYTES as u64 {
        return Err(r.refuse_at(
            lat,
            "a user turn entry's text is empty or longer than a user turn may be",
            format!("text_len={text_len}, max={MAX_USER_TURN_BYTES}"),
        ));
    }
    let (fat, f) = r.tag("user turn source")?;
    let from = match f {
        0x01 => TurnFrom::Plan,
        0x02 => TurnFrom::Port(read_nonzero_digest(
            r,
            "turn port identity",
            "a user turn entry names an all-zero turn port",
        )?),
        other => return Err(r.unknown_tag("user turn source", fat, other)),
    };
    Ok(UserTurnBody {
        index,
        after_turn,
        text,
        text_len,
        from,
    })
}

/// The pins of a `Handed` entry of tag 0x0d (packet CODE-PIN), one for
/// each handed key, in its order:
///
/// ```text
/// pin  = whole_bytes:u64 pinned_bytes:u64
///        rule:(0x01 symbols count:u32 (>= 1)
///                   (name:digest start:u32 end:u32 content:digest surface:digest body:digest)*
///                   (start < end, strictly ascending, not overlapping; pinned < whole)
///             | 0x02 whole why:(0x01 no_symbol_read | 0x02 file_level_only | 0x03 stale
///                               | 0x04 no_saving) (pinned = whole))
/// ```
///
/// The pinned bytes of all pins add up to the entry's `file_bytes`.
fn put_pins(out: &mut Vec<u8>, pins: &[FilePin]) {
    for pin in pins {
        out.extend_from_slice(&pin.whole_bytes.to_le_bytes());
        out.extend_from_slice(&pin.pinned_bytes.to_le_bytes());
        match &pin.rule {
            PinRule::Symbols(symbols) => {
                put_u8(out, 0x01);
                put_u32(out, symbols.len());
                for s in symbols {
                    put_digest(out, &s.name);
                    out.extend_from_slice(&s.start.to_le_bytes());
                    out.extend_from_slice(&s.end.to_le_bytes());
                    put_digest(out, &s.content);
                    put_digest(out, &s.surface);
                    put_digest(out, &s.body);
                }
            }
            PinRule::Whole(why) => {
                put_u8(out, 0x02);
                put_u8(
                    out,
                    match why {
                        WholeWhy::NoSymbolRead => 0x01,
                        WholeWhy::FileLevelOnly => 0x02,
                        WholeWhy::Stale => 0x03,
                        WholeWhy::NoSaving => 0x04,
                    },
                );
            }
        }
    }
}

fn read_pins(r: &mut Reader<'_>, handed: usize, file_bytes: u64) -> Result<Vec<FilePin>, OmError> {
    let mut pins = Vec::with_capacity(handed);
    let mut total: u64 = 0;
    for i in 0..handed {
        let at = r.at();
        let whole_bytes = r.u64("whole pin bytes")?;
        let pinned_bytes = r.u64("pinned bytes")?;
        let (tat, tag) = r.tag("pin rule")?;
        let rule = match tag {
            0x01 => {
                let cat = r.at();
                let n = r.u32("pinned symbols")? as usize;
                if n == 0 || n > MAX_SLICE_SYMBOLS {
                    return Err(r.refuse_at(
                        cat,
                        "a symbol pin names no symbol, or more than a pin may hold",
                        format!("pin={i}, symbols={n}, max={MAX_SLICE_SYMBOLS}"),
                    ));
                }
                let mut symbols: Vec<SymbolPin> = Vec::with_capacity(n);
                for _ in 0..n {
                    let sat = r.at();
                    let pin = SymbolPin {
                        name: r.digest("pinned symbol name")?,
                        start: r.u32("pinned symbol start")?,
                        end: r.u32("pinned symbol end")?,
                        content: r.digest("pinned symbol content")?,
                        surface: r.digest("pinned symbol surface")?,
                        body: r.digest("pinned symbol body")?,
                    };
                    if pin.start >= pin.end || symbols.last().is_some_and(|p| p.end > pin.start) {
                        return Err(r.refuse_at(
                            sat,
                            "a pinned symbol's span is empty, or not after the one before it",
                            format!("pin={i}, start={}, end={}", pin.start, pin.end),
                        ));
                    }
                    symbols.push(pin);
                }
                if pinned_bytes >= whole_bytes {
                    return Err(r.refuse_at(
                        at,
                        "a symbol pin that is not smaller than the whole pin (the rule pins it whole)",
                        format!("pin={i}, pinned_bytes={pinned_bytes}, whole_bytes={whole_bytes}"),
                    ));
                }
                PinRule::Symbols(symbols)
            }
            0x02 => {
                let (wat, w) = r.tag("whole pin reason")?;
                let why = match w {
                    0x01 => WholeWhy::NoSymbolRead,
                    0x02 => WholeWhy::FileLevelOnly,
                    0x03 => WholeWhy::Stale,
                    0x04 => WholeWhy::NoSaving,
                    other => return Err(r.unknown_tag("whole pin reason", wat, other)),
                };
                if pinned_bytes != whole_bytes {
                    return Err(r.refuse_at(
                        at,
                        "a whole pin whose pinned bytes are not its whole bytes",
                        format!("pin={i}, pinned_bytes={pinned_bytes}, whole_bytes={whole_bytes}"),
                    ));
                }
                PinRule::Whole(why)
            }
            other => return Err(r.unknown_tag("pin rule", tat, other)),
        };
        total = total.saturating_add(pinned_bytes);
        pins.push(FilePin {
            whole_bytes,
            pinned_bytes,
            rule,
        });
    }
    if total != file_bytes {
        return Err(r.refuse_at(
            r.at(),
            "a handed entry's pinned bytes do not add up to its file bytes",
            format!("pinned_total={total}, file_bytes={file_bytes}"),
        ));
    }
    Ok(pins)
}

fn read_handed_body(r: &mut Reader<'_>, pinned: bool) -> Result<HandedBody, OmError> {
    let reset = nonzero_u32(r, "reset number", "a handed entry names reset 0")?;
    let graph = read_nonzero_digest(r, "graph", "a handed entry names no graph")?;
    let eat = r.at();
    let entries = r.u64("graph entries")?;
    if entries == 0 {
        return Err(r.refuse_at(
            eat,
            "a handed entry names a graph of 0 entries",
            "entries=0",
        ));
    }
    let neighbourhood =
        read_nonzero_digest(r, "neighbourhood", "a handed entry names no neighbourhood")?;
    let fat = r.at();
    let file_bytes = r.u64("file bytes")?;
    let budget_bytes = r.u64("file budget bytes")?;
    if budget_bytes == 0 || file_bytes > budget_bytes {
        return Err(r.refuse_at(
            fat,
            "a handed entry's files are past its budget, or the budget is 0",
            format!("file_bytes={file_bytes}, budget_bytes={budget_bytes}"),
        ));
    }
    let mut lists: [Vec<Digest32>; 2] = [Vec::new(), Vec::new()];
    for (i, field) in ["handed files", "cut files"].iter().enumerate() {
        let cat = r.at();
        let count = r.u32(field)? as usize;
        if lists[0].len() + count > MAX_HANDED_FILES {
            return Err(r.refuse_at(
                cat,
                "a handed entry names more files than the limit",
                format!("count={}, limit={MAX_HANDED_FILES}", lists[0].len() + count),
            ));
        }
        for _ in 0..count {
            let kat = r.at();
            let k = read_nonzero_digest(r, "file key", "a handed entry names a zero file key")?;
            if lists[0].contains(&k) || lists[1].contains(&k) {
                return Err(r.refuse_at(
                    kat,
                    "a handed entry names a file key twice",
                    format!("key={k}"),
                ));
            }
            lists[i].push(k);
        }
    }
    let [handed, cut] = lists;
    let pins = if pinned {
        Some(read_pins(r, handed.len(), file_bytes)?)
    } else {
        None
    };
    Ok(HandedBody {
        reset,
        graph,
        entries,
        neighbourhood,
        file_bytes,
        budget_bytes,
        handed,
        cut,
        pins,
    })
}

fn read_reset_body(r: &mut Reader<'_>) -> Result<ResetBody, OmError> {
    let turn = nonzero_u32(r, "turn", "a reset names turn 0")?;
    let number = nonzero_u32(r, "reset number", "a reset is numbered 0")?;
    let facts = read_nonzero_digest(r, "report facts", "a reset names no facts")?;
    let text = r.digest("report text")?;
    let text_len = r.u64("report text length")?;
    let tat = r.at();
    let budget_tokens = r.u64("report budget tokens")?;
    if budget_tokens == 0 {
        return Err(r.refuse_at(
            tat,
            "a reset's report budget is 0 tokens",
            "budget_tokens=0",
        ));
    }
    let bat = r.at();
    let budget_bytes = r.u64("report budget bytes")?;
    if Some(budget_bytes) != budget_tokens.checked_mul(REPORT_BYTES_PER_TOKEN) {
        return Err(r.refuse_at(
            bat,
            "a reset's byte budget is not its token budget times the fixed rule",
            format!(
                "budget_tokens={budget_tokens}, budget_bytes={budget_bytes}, bytes_per_token={REPORT_BYTES_PER_TOKEN}"
            ),
        ));
    }
    if text_len > budget_bytes {
        return Err(r.refuse_at(
            bat,
            "a reset's report is longer than its byte budget",
            format!("text_len={text_len}, budget_bytes={budget_bytes}"),
        ));
    }
    let cuts = r.u32("report cuts")?;
    let dropped_first = nonzero_u32(r, "dropped first", "a reset drops the system text")?;
    let lat = r.at();
    let dropped_last = r.u32("dropped last")?;
    if dropped_last < dropped_first {
        return Err(r.refuse_at(
            lat,
            "a reset's dropped span ends before it starts",
            format!("dropped_first={dropped_first}, dropped_last={dropped_last}"),
        ));
    }
    let dropped = r.digest("dropped span")?;
    let (mat, mtag) = r.tag("reset memory")?;
    let memory = match mtag {
        0x01 => ResetMemory::None,
        0x02 => ResetMemory::Committed {
            memory: read_nonzero_digest(r, "memory identity", "a reset commit names no memory")?,
            answer: r.digest("memory answer")?,
        },
        0x03 => ResetMemory::Failed {
            memory: read_nonzero_digest(r, "memory identity", "a reset commit names no memory")?,
        },
        other => return Err(r.unknown_tag("reset memory", mat, other)),
    };
    Ok(ResetBody {
        turn,
        number,
        facts,
        text,
        text_len,
        budget_tokens,
        budget_bytes,
        cuts,
        dropped_first,
        dropped_last,
        dropped,
        memory,
    })
}

fn read_attempt(r: &mut Reader<'_>) -> Result<AttemptBody, OmError> {
    let turn = nonzero_u32(r, "turn", "an attempt names turn 0")?;
    let call = r.u32("call")?;
    let number = nonzero_u32(r, "attempt number", "an attempt is numbered 0")?;
    let gate = read_nonzero_digest(r, "gate", "an attempt names no gate")?;
    let approach = r.digest("approach")?;
    let aat = r.at();
    let answers = r.u32("answers")?;
    if answers >= number {
        return Err(r.refuse_at(
            aat,
            "an attempt answers itself or a later attempt",
            format!("answers={answers}, number={number}"),
        ));
    }
    let cause = r.digest("cause")?;
    let changes = r.digest("changes")?;
    let (rat, rtag) = r.tag("gate result")?;
    let result = match rtag {
        0x01 => GateResult::Passed(r.digest("gate pass")?),
        0x02 => GateResult::Failed(r.digest("gate findings")?),
        other => return Err(r.unknown_tag("gate result", rat, other)),
    };
    let moved = r.bool_("moved")?;
    let sat = r.at();
    let stalled = r.bool_("stalled")?;
    if stalled && (moved || matches!(result, GateResult::Passed(_))) {
        return Err(r.refuse_at(
            sat,
            "an attempt is stalled and its gate result moved or passed",
            format!("moved={moved}"),
        ));
    }
    let tat = r.at();
    let stalled_total = r.u32("stalled total")?;
    if stalled_total > number || (stalled && stalled_total == 0) {
        return Err(r.refuse_at(
            tat,
            "an attempt's stalled count is not possible for its number",
            format!("stalled_total={stalled_total}, number={number}, stalled={stalled}"),
        ));
    }
    Ok(AttemptBody {
        turn,
        call,
        number,
        gate,
        approach,
        answers,
        cause,
        changes,
        result,
        moved,
        stalled,
        stalled_total,
    })
}

fn nonzero_u32(r: &mut Reader<'_>, field: &str, what: &str) -> Result<u32, OmError> {
    let at = r.at();
    let n = r.u32(field)?;
    if n == 0 {
        return Err(r.refuse_at(at, what, format!("{field}=0")));
    }
    Ok(n)
}

/// A dispatch of a call the loop hands to an executor, bound by digest. Kept
/// here so both the loop and its replay build it one way.
pub fn tool_dispatch(
    tool: ToolId,
    args: Digest32,
    args_len: u64,
    grant: Option<GrantUse>,
) -> Dispatch {
    Dispatch::Tool {
        tool,
        args,
        args_len,
        grant,
    }
}

// ------------------------------------------------- typed records (LOOP-2)

/// First bytes of a note encoding (a research or hypothesis record).
pub const NOTE_MAGIC: &[u8; 12] = b"om-loop-note";
/// The note encoding version this build writes and reads.
pub const NOTE_VERSION: u16 = 1;
/// Longest field of a note, in bytes.
pub const MAX_NOTE_FIELD_BYTES: usize = 16 * 1024;
/// First bytes of a memory answer encoding.
pub const MEMORY_ANSWER_MAGIC: &[u8; 14] = b"om-loop-memory";
/// The memory answer encoding version this build writes and reads.
pub const MEMORY_ANSWER_VERSION: u16 = 1;
/// Longest text of one recalled entry, in bytes (om-memory's own bound).
pub const MAX_MEMORY_TEXT_BYTES: usize = 64 * 1024;

/// The field names of a note of `kind`, in the order they are encoded (the
/// ascending order of the tool's parameters).
pub fn note_fields(kind: NoteKind) -> [&'static [u8]; 3] {
    match kind {
        NoteKind::Research => [b"finding", b"question", b"source"],
        NoteKind::Hypothesis => [b"claim", b"refuted_if", b"test"],
    }
}

/// The canonical bytes of a research or hypothesis record (packet LOOP-2):
///
/// ```text
/// note = "om-loop-note" (12 bytes) version:u16 (=1) kind:u8 (0x01 research | 0x02 hypothesis)
///        field:bytes x 3 (each 1 ..= 16384 bytes of UTF-8, in the order of [`note_fields`])
/// ```
///
/// Refuses an empty, too long or non-UTF-8 field, naming it.
pub fn encode_note(kind: NoteKind, fields: [&[u8]; 3]) -> Result<Vec<u8>, OmError> {
    let names = note_fields(kind);
    for (name, field) in names.iter().zip(fields) {
        if field.is_empty() || field.len() > MAX_NOTE_FIELD_BYTES || !is_utf8(field) {
            return Err(site_refuse(
                "a note field is empty, too long or not UTF-8",
                format!(
                    "field={}, len={}, max={MAX_NOTE_FIELD_BYTES}",
                    shown(name),
                    field.len()
                ),
            ));
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(NOTE_MAGIC);
    out.extend_from_slice(&NOTE_VERSION.to_le_bytes());
    put_u8(
        &mut out,
        match kind {
            NoteKind::Research => 0x01,
            NoteKind::Hypothesis => 0x02,
        },
    );
    for field in fields {
        put_bytes(&mut out, field);
    }
    Ok(out)
}

/// Reads a note back. `encode_note(decode_note(b)) == b`.
pub fn decode_note(bytes: &[u8]) -> Result<(NoteKind, [Vec<u8>; 3]), OmError> {
    let mut r = Reader::for_site(bytes, 0, "harness.loop.decode");
    r.header(NOTE_MAGIC, NOTE_VERSION, "note")?;
    let (at, tag) = r.tag("note kind")?;
    let kind = match tag {
        0x01 => NoteKind::Research,
        0x02 => NoteKind::Hypothesis,
        other => return Err(r.unknown_tag("note kind", at, other)),
    };
    let mut fields: [Vec<u8>; 3] = Default::default();
    for field in fields.iter_mut() {
        let at = r.at();
        *field = r.text("note field", 1, MAX_NOTE_FIELD_BYTES)?;
        need_utf8(&r, at, "note field", field)?;
    }
    r.finish("note")?;
    Ok((kind, fields))
}

/// One recalled entry of a memory answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryHit {
    /// The entry's id in the memory (16 bytes).
    pub entry: [u8; 16],
    /// The digest of the receipt that admitted the entry.
    pub receipt: Digest32,
    /// The entry's summary text, as committed.
    pub text: Vec<u8>,
}

/// What the memory port answered (packet LOOP-2). The loop keeps its
/// encoding in the run's store by digest and replay reads it from there,
/// never from the memory (H-LIB-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryAnswer {
    /// A commit: the entry's id, its content digest, and whether it was
    /// already held (nothing new was written).
    Committed {
        entry: [u8; 16],
        content: Digest32,
        already_present: bool,
    },
    /// A recall: the memory's own answer digest and the hits, best first.
    Recalled {
        answer: Digest32,
        hits: Vec<MemoryHit>,
    },
}

impl MemoryAnswer {
    /// The canonical encoding:
    ///
    /// ```text
    /// memory_answer = "om-loop-memory" (14 bytes) version:u16 (=1)
    ///   ( 0x01 committed entry:16 content:digest already_present:bool
    ///   | 0x02 recalled answer:digest hit_count:u32 (<= 32)
    ///          (entry:16 receipt:digest text:bytes (1 ..= 65536, UTF-8))* )
    /// ```
    ///
    /// Refuses what [`MemoryAnswer::decode`] would refuse.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        let mut out = Vec::new();
        out.extend_from_slice(MEMORY_ANSWER_MAGIC);
        out.extend_from_slice(&MEMORY_ANSWER_VERSION.to_le_bytes());
        match self {
            MemoryAnswer::Committed {
                entry,
                content,
                already_present,
            } => {
                put_u8(&mut out, 0x01);
                out.extend_from_slice(entry);
                put_digest(&mut out, content);
                put_bool(&mut out, *already_present);
            }
            MemoryAnswer::Recalled { answer, hits } => {
                if hits.len() > MAX_RECALL_LIMIT as usize {
                    return Err(site_refuse(
                        "a memory answer holds more hits than the recall limit allows",
                        format!("hits={}, max={MAX_RECALL_LIMIT}", hits.len()),
                    ));
                }
                put_u8(&mut out, 0x02);
                put_digest(&mut out, answer);
                put_u32(&mut out, hits.len());
                for (at, hit) in hits.iter().enumerate() {
                    if hit.text.is_empty()
                        || hit.text.len() > MAX_MEMORY_TEXT_BYTES
                        || !is_utf8(&hit.text)
                    {
                        return Err(site_refuse(
                            "a recalled entry's text is empty, too long or not UTF-8",
                            format!("hit={at}, len={}", hit.text.len()),
                        ));
                    }
                    out.extend_from_slice(&hit.entry);
                    put_digest(&mut out, &hit.receipt);
                    put_bytes(&mut out, &hit.text);
                }
            }
        }
        Ok(out)
    }

    /// Reads an answer back. `decode(encode(x)) == x`.
    pub fn decode(bytes: &[u8]) -> Result<MemoryAnswer, OmError> {
        let mut r = Reader::for_site(bytes, 0, "harness.loop.decode");
        r.header(MEMORY_ANSWER_MAGIC, MEMORY_ANSWER_VERSION, "memory answer")?;
        let (at, tag) = r.tag("memory answer kind")?;
        let id = |r: &mut Reader<'_>| -> Result<[u8; 16], OmError> {
            let mut entry = [0u8; 16];
            entry.copy_from_slice(r.take(16, "entry id")?);
            Ok(entry)
        };
        let answer = match tag {
            0x01 => MemoryAnswer::Committed {
                entry: id(&mut r)?,
                content: r.digest("entry content")?,
                already_present: r.bool_("already present")?,
            },
            0x02 => {
                let answer = r.digest("memory answer digest")?;
                let n = r.count("hits", MAX_RECALL_LIMIT as usize)?;
                let mut hits = Vec::with_capacity(n);
                for _ in 0..n {
                    let entry = id(&mut r)?;
                    let receipt = r.digest("hit receipt")?;
                    let at = r.at();
                    let text = r.text("hit text", 1, MAX_MEMORY_TEXT_BYTES)?;
                    need_utf8(&r, at, "hit text", &text)?;
                    hits.push(MemoryHit {
                        entry,
                        receipt,
                        text,
                    });
                }
                MemoryAnswer::Recalled { answer, hits }
            }
            other => return Err(r.unknown_tag("memory answer kind", at, other)),
        };
        r.finish("memory answer")?;
        Ok(answer)
    }
}

/// First bytes of a library answer encoding (packet LIB-PORT).
pub const LIBRARY_ANSWER_MAGIC: &[u8; 15] = b"om-loop-library";
/// The library answer encoding version this build writes and reads.
pub const LIBRARY_ANSWER_VERSION: u16 = 1;

/// One hit of a library answer, as the library returned it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryItem {
    /// Where the finding was read (a public source).
    pub source: Vec<u8>,
    /// The date it was read, as the library holds it.
    pub date_read: Vec<u8>,
    /// The digest of the receipt that admitted it to the library.
    pub receipt: Digest32,
    /// The finding.
    pub text: Vec<u8>,
}

/// What the library port answered a query with (packet LIB-PORT). The loop
/// keeps its encoding in the run's store by digest and replay reads it
/// from there, never from the library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryAnswer {
    /// The identity of the library that answered.
    pub library: Digest32,
    /// The port's digest of the reply as it received it (for the hosted
    /// library: of the bodies of the HTTP answers, in order).
    pub raw: Digest32,
    /// The hits, best first, at most [`MAX_LIBRARY_HITS`].
    pub hits: Vec<LibraryItem>,
}

impl LibraryAnswer {
    /// The canonical encoding (the `library_answer` production in the
    /// module docs). Refuses what [`LibraryAnswer::decode`] would refuse.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        if self.hits.len() > MAX_LIBRARY_HITS as usize {
            return Err(site_refuse(
                "a library answer holds more hits than a query may ask",
                format!("hits={}, max={MAX_LIBRARY_HITS}", self.hits.len()),
            ));
        }
        let mut out = Vec::new();
        out.extend_from_slice(LIBRARY_ANSWER_MAGIC);
        out.extend_from_slice(&LIBRARY_ANSWER_VERSION.to_le_bytes());
        put_digest(&mut out, &self.library);
        put_digest(&mut out, &self.raw);
        put_u32(&mut out, self.hits.len());
        for (at, hit) in self.hits.iter().enumerate() {
            let fields: [(&str, &[u8], usize, usize); 3] = [
                ("source", &hit.source, 1, MAX_LIBRARY_SOURCE_BYTES),
                (
                    "date_read",
                    &hit.date_read,
                    LIBRARY_DATE_BYTES,
                    LIBRARY_DATE_BYTES,
                ),
                ("text", &hit.text, 1, MAX_LIBRARY_TEXT_BYTES),
            ];
            for (name, bytes, min, max) in fields {
                if bytes.len() < min || bytes.len() > max || !is_utf8(bytes) {
                    return Err(site_refuse(
                        "a library hit's field is outside its length range or not UTF-8",
                        format!(
                            "hit={at}, field={name}, len={}, min={min}, max={max}",
                            bytes.len()
                        ),
                    ));
                }
            }
            put_bytes(&mut out, &hit.source);
            put_bytes(&mut out, &hit.date_read);
            put_digest(&mut out, &hit.receipt);
            put_bytes(&mut out, &hit.text);
        }
        Ok(out)
    }

    /// Reads an answer back. `decode(encode(x)) == x`.
    pub fn decode(bytes: &[u8]) -> Result<LibraryAnswer, OmError> {
        let mut r = Reader::for_site(bytes, 0, "harness.loop.decode");
        r.header(
            LIBRARY_ANSWER_MAGIC,
            LIBRARY_ANSWER_VERSION,
            "library answer",
        )?;
        let library = r.digest("library identity")?;
        let raw = r.digest("library raw reply")?;
        let n = r.count("library hits", MAX_LIBRARY_HITS as usize)?;
        let mut hits = Vec::with_capacity(n);
        for _ in 0..n {
            let at = r.at();
            let source = r.text("library hit source", 1, MAX_LIBRARY_SOURCE_BYTES)?;
            need_utf8(&r, at, "library hit source", &source)?;
            let at = r.at();
            let date_read = r.text(
                "library hit date read",
                LIBRARY_DATE_BYTES,
                LIBRARY_DATE_BYTES,
            )?;
            need_utf8(&r, at, "library hit date read", &date_read)?;
            let receipt = r.digest("library hit receipt")?;
            let at = r.at();
            let text = r.text("library hit text", 1, MAX_LIBRARY_TEXT_BYTES)?;
            need_utf8(&r, at, "library hit text", &text)?;
            hits.push(LibraryItem {
                source,
                date_read,
                receipt,
                text,
            });
        }
        r.finish("library answer")?;
        Ok(LibraryAnswer { library, raw, hits })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn message(e: OmError) -> String {
        match e {
            OmError::Refused(text) => text,
            other => panic!("not a refusal: {other}"),
        }
    }

    fn param(name: &str, ty: ParamType, required: bool) -> ParamDecl {
        ParamDecl {
            name: name.as_bytes().to_vec(),
            ty,
            description: b"a parameter".to_vec(),
            required,
            default: None,
            format: None,
        }
    }

    fn offer(name: &str, params: Vec<ParamDecl>) -> ToolOffer {
        ToolOffer {
            name: name.as_bytes().to_vec(),
            description: b"a tool".to_vec(),
            params,
        }
    }

    fn tool_id() -> ToolId {
        ToolId {
            name: d(1),
            schema: d(2),
        }
    }

    fn parts() -> LoopPlanParts {
        LoopPlanParts {
            system: b"system".to_vec(),
            task: b"task".to_vec(),
            tools: vec![
                ToolDecl {
                    offer: offer(
                        "finish",
                        vec![param("summary", ParamType::Str { max_bytes: 100 }, false)],
                    ),
                    target: ToolTarget::Finish,
                },
                ToolDecl {
                    offer: offer(
                        "remote",
                        vec![
                            param("flag", ParamType::Bool, false),
                            param("n", ParamType::Int { lo: -5, hi: 5 }, true),
                            param("q", ParamType::Str { max_bytes: 10 }, true),
                        ],
                    ),
                    target: ToolTarget::Tool(tool_id()),
                },
                ToolDecl {
                    offer: offer("run", vec![]),
                    target: ToolTarget::Process(ProcessTool {
                        program: b"/bin/echo".to_vec(),
                        fixed_args: vec![b"a".to_vec(), b"b".to_vec()],
                        confinement: Confinement::DenyArguments(vec![
                            b"x".to_vec(),
                            b"yy".to_vec(),
                        ]),
                        max_calls: 3,
                        wall_millis: 1000,
                        max_output_bytes: 4096,
                    }),
                },
                ToolDecl {
                    offer: offer("plain", vec![]),
                    target: ToolTarget::Process(ProcessTool {
                        program: b"/bin/cat".to_vec(),
                        fixed_args: vec![],
                        confinement: Confinement::Unconfined,
                        max_calls: 1,
                        wall_millis: 1,
                        max_output_bytes: 1,
                    }),
                },
            ],
            sampling: Sampling {
                temperature_milli: 200,
                top_p_milli: 950,
                max_output_tokens: 512,
                seed: Some(7),
            },
            budget: LoopBudget {
                max_turns: 10,
                max_tool_calls: 20,
                tokens: TokenCeiling::Limit(1000),
                wall_millis: 5000,
                warn_remaining_millis: 1000,
                summary_max_tokens: 64,
                idle_turn_limit: 3,
                repeat_limit: 3,
                model_call_wall_millis: 2000,
                window_stop_permille: 900,
            },
            retry: RetryPolicy {
                max_attempts: 3,
                first_wait_millis: 10,
                max_wait_millis: 100,
            },
            texts: LoopTexts {
                time_warning: b"w".to_vec(),
                time_up: b"u".to_vec(),
                idle_continue: b"i".to_vec(),
                repeat_warning: b"r".to_vec(),
                truncated: b"t".to_vec(),
            },
            notices: vec![
                NoticeRule {
                    when: NoticeWhen::TurnsRemaining(2),
                    text: b"two left".to_vec(),
                },
                NoticeRule {
                    when: NoticeWhen::TurnsUsedPermille(500),
                    text: b"half".to_vec(),
                },
            ],
            result_clip_bytes: 1024,
            capabilities: CapabilitySet::new(vec![Capability {
                executor: d(3),
                tool: tool_id(),
                max_calls: 2,
                max_wall_millis: 100,
                max_output_bytes: 100,
            }])
            .unwrap(),
            archive: None,
            verifier: None,
            policy: RunPolicy::default(),
        }
    }

    /// Every truncation is refused, every flipped bit is refused or decodes to
    /// a value whose canonical encoding is exactly the flipped bytes (so the
    /// encoding has one form), and trailing bytes are refused.
    fn hostile<T: PartialEq + std::fmt::Debug>(
        bytes: &[u8],
        decode: impl Fn(&[u8]) -> Result<T, OmError>,
        encode: impl Fn(&T) -> Vec<u8>,
    ) {
        for len in 0..bytes.len() {
            assert!(decode(&bytes[..len]).is_err(), "cut to {len} accepted");
        }
        let mut longer = bytes.to_vec();
        longer.push(0);
        assert!(decode(&longer).is_err(), "a trailing byte was accepted");
        for bit in 0..bytes.len() * 8 {
            let mut bad = bytes.to_vec();
            bad[bit / 8] ^= 1 << (bit % 8);
            if let Ok(value) = decode(&bad) {
                assert_eq!(
                    encode(&value),
                    bad,
                    "a flip of bit {bit} decoded to a value with another encoding"
                );
            }
        }
    }

    // ------------------------------------------------------------- the plan

    #[test]
    fn a_plan_round_trips_and_is_canonical() {
        let plan = LoopPlan::new(parts()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[..12], b"om-loop-plan");
        assert_eq!(&bytes[12..14], &[1, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        assert_eq!(plan.tool(b"remote").unwrap().0, 1);
        assert!(plan.tool(b"missing").is_none());
    }

    #[test]
    fn a_plan_that_is_cut_or_flipped_is_refused_or_has_one_form() {
        let bytes = LoopPlan::new(parts()).unwrap().encode();
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
    }

    #[test]
    fn a_plan_with_another_magic_or_version_is_refused_with_its_offset() {
        let mut bytes = LoopPlan::new(parts()).unwrap().encode();
        bytes[0] = b'X';
        let e = message(LoopPlan::decode(&bytes).unwrap_err());
        assert!(
            e.starts_with("harness.loop.decode:") && e.contains("offset=0"),
            "{e}"
        );
        let mut bytes = LoopPlan::new(parts()).unwrap().encode();
        bytes[12] = 27;
        let e = message(LoopPlan::decode(&bytes).unwrap_err());
        assert!(e.contains("version") && e.contains("offset=12"), "{e}");
    }

    /// A plan with an archive policy and its recall tool (packet PH-1).
    fn archive_parts() -> LoopPlanParts {
        let mut p = parts();
        p.tools.push(ToolDecl {
            offer: offer(
                "recall",
                vec![
                    param("archive", ParamType::Int { lo: 1, hi: 1000 }, true),
                    param("message", ParamType::Int { lo: 0, hi: 65535 }, true),
                ],
            ),
            target: ToolTarget::Recall,
        });
        p.archive = Some(ArchivePolicy {
            trigger_permille: p.budget.window_stop_permille,
            keep_recent_turns: 2,
            pointer_text: b"archived".to_vec(),
        });
        p
    }

    #[test]
    fn a_plan_with_an_archive_policy_is_version_2_round_trips_and_resists_damage() {
        let plan = LoopPlan::new(archive_parts()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[2, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // A version 1 plan is unchanged by the second version: same bytes.
        let v1 = LoopPlan::new(parts()).unwrap().encode();
        assert_eq!(&v1[12..14], &[1, 0]);
        // Version 2 bytes relabelled 1 carry trailing bytes: refused.
        let mut relabelled = bytes.clone();
        relabelled[12] = 1;
        assert!(LoopPlan::decode(&relabelled).is_err());
        // Version 1 bytes relabelled 2 lack the policy: refused.
        let mut relabelled = v1.clone();
        relabelled[12] = 2;
        assert!(LoopPlan::decode(&relabelled).is_err());
    }

    #[test]
    fn the_archive_rules_are_refused_naming_the_rule() {
        let refused = |p: LoopPlanParts, needle: &str| {
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(e.contains(needle), "{needle}: {e}");
        };
        let mut p = archive_parts();
        p.archive = None;
        refused(p, "exactly one recall tool");
        let mut p = parts();
        p.archive = archive_parts().archive;
        refused(p, "exactly one recall tool");
        let mut p = archive_parts();
        p.tools.push(ToolDecl {
            offer: offer(
                "recall2",
                archive_parts().tools.last().unwrap().offer.params.clone(),
            ),
            target: ToolTarget::Recall,
        });
        refused(p, "exactly one recall tool");
        let mut p = archive_parts();
        p.archive.as_mut().unwrap().trigger_permille = p.budget.window_stop_permille + 1;
        refused(p, "archive trigger");
        let mut p = archive_parts();
        p.archive.as_mut().unwrap().trigger_permille = 0;
        refused(p, "archive trigger");
        let mut p = archive_parts();
        p.archive.as_mut().unwrap().keep_recent_turns = 0;
        refused(p, "carving floor");
        let mut p = archive_parts();
        p.archive.as_mut().unwrap().keep_recent_turns = 1001;
        refused(p, "carving floor");
        let mut p = archive_parts();
        p.archive.as_mut().unwrap().pointer_text = Vec::new();
        refused(p, "pointer text");
        let mut p = archive_parts();
        p.archive.as_mut().unwrap().pointer_text = vec![0xff];
        refused(p, "pointer text");
        // The recall tool's parameters are exactly archive and message.
        for params in [
            vec![param("archive", ParamType::Int { lo: 1, hi: 9 }, true)],
            vec![
                param("archive", ParamType::Int { lo: 1, hi: 9 }, false),
                param("message", ParamType::Int { lo: 0, hi: 9 }, true),
            ],
            vec![
                param("archive", ParamType::Str { max_bytes: 9 }, true),
                param("message", ParamType::Int { lo: 0, hi: 9 }, true),
            ],
            vec![
                param("archive", ParamType::Int { lo: 1, hi: 9 }, true),
                param("messages", ParamType::Int { lo: 0, hi: 9 }, true),
            ],
        ] {
            let mut p = archive_parts();
            p.tools.last_mut().unwrap().offer.params = params;
            refused(p, "the recall tool takes exactly two");
        }
    }

    #[test]
    fn a_plan_that_names_a_verifier_is_version_3_and_version_2_still_decodes() {
        let mut named = parts();
        named.verifier = Some(FinishVerifier {
            name: b"engineering_verify".to_vec(),
        });
        let plan = LoopPlan::new(named).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &LOOP_PLAN_VERSION_VERIFIER.to_le_bytes());
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        assert_eq!(
            back.parts().verifier.as_ref().unwrap().name,
            b"engineering_verify"
        );
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);

        // Archive and a verifier together: version 3, both fields.
        let mut both = archive_parts();
        both.verifier = Some(FinishVerifier {
            name: b"engineering_verify".to_vec(),
        });
        let plan = LoopPlan::new(both).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &LOOP_PLAN_VERSION_VERIFIER.to_le_bytes());
        assert_eq!(LoopPlan::decode(&bytes).unwrap(), plan);

        // A version 2 plan has no verifier and its version byte is unchanged.
        let v2 = LoopPlan::new(archive_parts()).unwrap();
        let bytes = v2.encode();
        assert_eq!(&bytes[12..14], &LOOP_PLAN_VERSION_ARCHIVE.to_le_bytes());
        assert!(LoopPlan::decode(&bytes).unwrap().parts().verifier.is_none());
        // A version 1 plan is still version 1.
        let v1 = LoopPlan::new(parts()).unwrap().encode();
        assert_eq!(&v1[12..14], &LOOP_PLAN_VERSION.to_le_bytes());
        assert!(LoopPlan::decode(&v1).unwrap().parts().verifier.is_none());

        let mut bad = parts();
        bad.verifier = Some(FinishVerifier {
            name: b"has space".to_vec(),
        });
        let e = message(LoopPlan::new(bad).unwrap_err());
        assert!(e.contains("finish verifier"), "{e}");

        // Relabelling a version 1 or 2 plan as version 3, or a version 3 plan
        // as an older version, does not decode.
        let v3 = plan.encode();
        for (mut bytes, version) in [
            (v1.clone(), 3u8),
            (v2.encode(), 3u8),
            (v3.clone(), 1u8),
            (v3, 2u8),
        ] {
            bytes[12] = version;
            assert!(LoopPlan::decode(&bytes).is_err(), "version {version}");
        }
    }

    #[test]
    fn a_span_round_trips_is_canonical_and_resists_damage() {
        let messages = request().messages;
        let bytes = encode_span(&messages).unwrap();
        assert_eq!(&bytes[..12], b"om-loop-span");
        let back = decode_span(&bytes).unwrap();
        assert_eq!(back, messages);
        assert_eq!(encode_span(&back).unwrap(), bytes);
        hostile(&bytes, decode_span, |m| encode_span(m).unwrap());
        assert!(message(encode_span(&[]).unwrap_err()).contains("outside 1 ..= 65536"));
        let mut empty = bytes[..14].to_vec();
        empty.extend_from_slice(&0u32.to_le_bytes());
        assert!(message(decode_span(&empty).unwrap_err()).contains("holds no message"));
        let too_long = vec![Message::User(vec![b'x'; MAX_MESSAGE_BYTES + 1])];
        assert!(encode_span(&too_long).is_err());
    }

    #[test]
    fn every_rule_of_a_plan_is_refused_naming_the_field() {
        type Edit = fn(&mut LoopPlanParts);
        let cases: Vec<(&str, Edit, &str)> = vec![
            (
                "a huge system text",
                |p| p.system = vec![b'a'; MAX_PLAN_TEXT_BYTES + 1],
                "a plan text is too long or not UTF-8",
            ),
            (
                "a task that is not UTF-8",
                |p| p.task = vec![0xff],
                "field=task",
            ),
            (
                "no tools",
                |p| p.tools.clear(),
                "the number of tools is outside 1 ..= 64",
            ),
            (
                "two finishes",
                |p| {
                    let mut again = p.tools[0].clone();
                    again.offer.name = b"finish2".to_vec();
                    p.tools.push(again);
                },
                "exactly one finish tool",
            ),
            (
                "no finish",
                |p| {
                    p.tools.remove(0);
                },
                "exactly one finish tool",
            ),
            (
                "two tools of one name",
                |p| p.tools[3].offer.name = b"run".to_vec(),
                "two tools have one name",
            ),
            (
                "a tool name with a space",
                |p| p.tools[3].offer.name = b"a b".to_vec(),
                "a tool name is not 1 to 64 bytes",
            ),
            (
                "an empty tool name",
                |p| p.tools[3].offer.name = Vec::new(),
                "a tool name is not 1 to 64 bytes",
            ),
            (
                "a long tool description",
                |p| p.tools[3].offer.description = vec![b'a'; MAX_TOOL_DESCRIPTION_BYTES + 1],
                "a tool description is too long or not UTF-8",
            ),
            (
                "parameters not ascending",
                |p| p.tools[1].offer.params.swap(0, 2),
                "ascending",
            ),
            (
                "a finish with a second parameter",
                |p| {
                    p.tools[0]
                        .offer
                        .params
                        .push(param("zz", ParamType::Bool, false))
                },
                "the finish tool takes at most",
            ),
            (
                "a required finish summary",
                |p| p.tools[0].offer.params[0].required = true,
                "the finish tool takes at most",
            ),
            (
                "an optional process parameter",
                |p| {
                    p.tools[2]
                        .offer
                        .params
                        .push(param("arg", ParamType::Bool, false))
                },
                "a process tool has an optional parameter",
            ),
            (
                "a relative program",
                |p| {
                    if let ToolTarget::Process(t) = &mut p.tools[2].target {
                        t.program = b"echo".to_vec()
                    }
                },
                "not an absolute path",
            ),
            (
                "an empty deny list",
                |p| {
                    if let ToolTarget::Process(t) = &mut p.tools[2].target {
                        t.confinement = Confinement::DenyArguments(vec![])
                    }
                },
                "a deny list is empty",
            ),
            (
                "an empty deny entry",
                |p| {
                    if let ToolTarget::Process(t) = &mut p.tools[2].target {
                        t.confinement = Confinement::DenyArguments(vec![vec![]])
                    }
                },
                "a deny list is empty",
            ),
            (
                "zero tool max calls",
                |p| {
                    if let ToolTarget::Process(t) = &mut p.tools[2].target {
                        t.max_calls = 0
                    }
                },
                "max_calls is outside",
            ),
            (
                "zero tool wall",
                |p| {
                    if let ToolTarget::Process(t) = &mut p.tools[2].target {
                        t.wall_millis = 0
                    }
                },
                "wall budget is outside",
            ),
            (
                "zero tool output bound",
                |p| {
                    if let ToolTarget::Process(t) = &mut p.tools[2].target {
                        t.max_output_bytes = 0
                    }
                },
                "output bound is outside",
            ),
            (
                "a temperature of 3",
                |p| p.sampling.temperature_milli = 3000,
                "sampling is outside its ranges",
            ),
            (
                "a top_p of 0",
                |p| p.sampling.top_p_milli = 0,
                "sampling is outside its ranges",
            ),
            (
                "no output tokens",
                |p| p.sampling.max_output_tokens = 0,
                "sampling is outside its ranges",
            ),
            (
                "zero turns",
                |p| p.budget.max_turns = 0,
                "max_turns is outside",
            ),
            (
                "zero tool calls",
                |p| p.budget.max_tool_calls = 0,
                "max_tool_calls is outside",
            ),
            (
                "a token ceiling of zero",
                |p| p.budget.tokens = TokenCeiling::Limit(0),
                "a token ceiling of 0",
            ),
            (
                "zero wall",
                |p| p.budget.wall_millis = 0,
                "wall_millis is outside",
            ),
            (
                "a warning outside the wall",
                |p| p.budget.warn_remaining_millis = 5000,
                "warning point",
            ),
            (
                "zero summary tokens",
                |p| p.budget.summary_max_tokens = 0,
                "summary_max_tokens",
            ),
            (
                "zero idle limit",
                |p| p.budget.idle_turn_limit = 0,
                "idle_turn_limit",
            ),
            (
                "a repeat limit of 1",
                |p| p.budget.repeat_limit = 1,
                "repeat_limit",
            ),
            (
                "zero model wall",
                |p| p.budget.model_call_wall_millis = 0,
                "model_call_wall_millis",
            ),
            (
                "zero window share",
                |p| p.budget.window_stop_permille = 0,
                "window_stop_permille",
            ),
            (
                "a window share past 1000",
                |p| p.budget.window_stop_permille = 1001,
                "window_stop_permille",
            ),
            (
                "zero attempts",
                |p| p.retry.max_attempts = 0,
                "the retry policy",
            ),
            (
                "too many attempts",
                |p| p.retry.max_attempts = 17,
                "the retry policy",
            ),
            (
                "a max wait below the first",
                |p| p.retry.max_wait_millis = 1,
                "the retry policy",
            ),
            (
                "an empty wording",
                |p| p.texts.truncated = Vec::new(),
                "field=truncated",
            ),
            (
                "a wording that is not UTF-8",
                |p| p.texts.time_up = vec![0xc0],
                "field=time_up",
            ),
            (
                "too many notices",
                |p| {
                    p.notices = (0..17)
                        .map(|_| NoticeRule {
                            when: NoticeWhen::TurnsRemaining(1),
                            text: b"n".to_vec(),
                        })
                        .collect()
                },
                "more scheduled notices",
            ),
            (
                "a notice due at 0 turns",
                |p| p.notices[0].when = NoticeWhen::TurnsRemaining(0),
                "a scheduled notice has an unusable condition",
            ),
            (
                "a notice due at 0 permille",
                |p| p.notices[1].when = NoticeWhen::TurnsUsedPermille(0),
                "a scheduled notice has an unusable condition",
            ),
            (
                "a notice with no words",
                |p| p.notices[1].text = Vec::new(),
                "a scheduled notice has an unusable condition",
            ),
            (
                "a clip below 256",
                |p| p.result_clip_bytes = 255,
                "the result clip",
            ),
            (
                "a clip above 4 MiB",
                |p| p.result_clip_bytes = MAX_RESULT_CLIP_BYTES + 1,
                "the result clip",
            ),
        ];
        for (name, edit, expect) in cases {
            let mut p = parts();
            edit(&mut p);
            let e = message(LoopPlan::new(p).expect_err(name));
            assert!(e.starts_with("harness.loop:"), "{name}: {e}");
            assert!(e.contains(expect), "{name}: {e}");
        }
        // The edges of the allowed ranges are accepted.
        let mut p = parts();
        p.result_clip_bytes = MIN_RESULT_CLIP_BYTES;
        p.budget.window_stop_permille = 1000;
        p.budget.repeat_limit = 2;
        p.sampling.top_p_milli = 1;
        assert!(LoopPlan::new(p).is_ok());
    }

    #[test]
    fn a_decoded_plan_obeys_the_rules_of_a_built_one() {
        // A plan whose bytes break a rule is refused by decode, not only by
        // `new`: encode an unchecked variant by hand-editing a valid one.
        let bytes = LoopPlan::new(parts()).unwrap().encode();
        // The window share is the last u16 of the budget; set it to 0.
        let mut bad = bytes.clone();
        let at = bytes
            .windows(2)
            .rposition(|w| w == 900u16.to_le_bytes())
            .unwrap();
        bad[at..at + 2].copy_from_slice(&0u16.to_le_bytes());
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("window_stop_permille"), "{e}");

        // A process tool's parameter, required in the built plan, made
        // optional in the bytes: the `required` byte follows the parameter's
        // description.
        let mut p = parts();
        p.tools[2]
            .offer
            .params
            .push(param("onlyone", ParamType::Bool, true));
        let bytes = LoopPlan::new(p).unwrap().encode();
        assert!(LoopPlan::decode(&bytes).is_ok());
        let name = bytes.windows(7).position(|w| w == b"onlyone").unwrap();
        let described = name
            + bytes[name..]
                .windows(11)
                .position(|w| w == b"a parameter")
                .unwrap();
        let required = described + 11;
        assert_eq!(bytes[required], 1);
        let mut bad = bytes.clone();
        bad[required] = 0;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(
            e.contains("a process tool has an optional parameter") && e.contains("onlyone"),
            "{e}"
        );
    }

    // ---------------------------------------------------------- the request

    fn request() -> ModelRequest {
        ModelRequest {
            messages: vec![
                Message::System(b"sys".to_vec()),
                Message::User(b"task".to_vec()),
                Message::Notice {
                    role: NoticeRole::TimeWarning,
                    text: b"w".to_vec(),
                },
                Message::Notice {
                    role: NoticeRole::Schedule(7),
                    text: b"s".to_vec(),
                },
                Message::Assistant {
                    text: b"calling".to_vec(),
                    calls: vec![CallRef {
                        id: b"c1".to_vec(),
                        name: b"remote".to_vec(),
                        raw_arguments: b"{\"q\":\"x\"}".to_vec(),
                    }],
                    reasoning: None,
                },
                Message::ToolResult {
                    call_id: b"c1".to_vec(),
                    text: b"result".to_vec(),
                },
                Message::Notice {
                    role: NoticeRole::IdleContinue,
                    text: b"i".to_vec(),
                },
                Message::Notice {
                    role: NoticeRole::RepeatWarning,
                    text: b"r".to_vec(),
                },
                Message::Notice {
                    role: NoticeRole::Truncated,
                    text: b"t".to_vec(),
                },
                Message::Notice {
                    role: NoticeRole::TimeUp,
                    text: b"u".to_vec(),
                },
                Message::Notice {
                    role: NoticeRole::Archived(3),
                    text: b"a".to_vec(),
                },
                Message::Notice {
                    role: NoticeRole::Reset(2),
                    text: b"report".to_vec(),
                },
                Message::Notice {
                    role: NoticeRole::Pinned(1),
                    text: b"file".to_vec(),
                },
            ],
            tools: vec![offer(
                "remote",
                vec![param("q", ParamType::Str { max_bytes: 5 }, true)],
            )],
            sampling: parts().sampling,
        }
    }

    #[test]
    fn a_request_round_trips_and_is_canonical() {
        let q = request();
        let bytes = q.encode().unwrap();
        assert_eq!(&bytes[..15], b"om-loop-request");
        assert_eq!(ModelRequest::decode(&bytes).unwrap(), q);
        assert_eq!(
            ModelRequest::decode(&bytes).unwrap().encode().unwrap(),
            bytes
        );
    }

    #[test]
    fn a_request_that_is_cut_or_flipped_is_refused_or_has_one_form() {
        let bytes = request().encode().unwrap();
        hostile(&bytes, ModelRequest::decode, |q| q.encode().unwrap());
    }

    /// Packet HAR-NOTICE: notice role `0x0a` (the `held` role of a plan 9
    /// that existed only on an unmerged branch, before HAR-NOTICE redefined
    /// version 9) is not written by anything and is refused as unknown.
    #[test]
    fn notice_role_0x0a_is_not_a_role() {
        let bytes = request().encode().unwrap();
        let mut pinned = vec![0x03, 0x09];
        pinned.extend_from_slice(&1u32.to_le_bytes());
        pinned.extend_from_slice(&4u32.to_le_bytes());
        pinned.extend_from_slice(b"file");
        let at = bytes
            .windows(pinned.len())
            .position(|w| w == pinned.as_slice())
            .expect("the pinned notice's bytes");
        let mut bad = bytes.clone();
        bad[at + 1] = 0x0a;
        let e = message(ModelRequest::decode(&bad).unwrap_err());
        assert!(e.contains("notice role"), "{e}");
    }

    #[test]
    fn a_request_the_decoder_would_refuse_is_refused_by_encode() {
        let mut q = request();
        q.messages.clear();
        let e = message(q.encode().unwrap_err());
        assert!(
            e.contains("the number of messages is outside 1 ..= 65536"),
            "{e}"
        );
        let mut q = request();
        q.messages[0] = Message::System(vec![0; MAX_MESSAGE_BYTES + 1]);
        assert!(
            message(q.encode().unwrap_err()).contains("a message text is longer than the limit")
        );
        let mut q = request();
        q.messages[4] = Message::Assistant {
            text: Vec::new(),
            calls: vec![
                CallRef {
                    id: vec![],
                    name: vec![],
                    raw_arguments: vec![]
                };
                MAX_MESSAGE_CALLS + 1
            ],
            reasoning: None,
        };
        assert!(message(q.encode().unwrap_err()).contains("more calls than the limit"));
        let mut q = request();
        q.tools = vec![offer("bad name", vec![])];
        assert!(message(q.encode().unwrap_err()).contains("a tool name is not 1 to 64 bytes"));
    }

    #[test]
    fn a_notice_is_a_span_of_kind_span_and_each_message_has_its_kind() {
        let kinds: Vec<SpanKind> = request().messages.iter().map(|m| m.kind()).collect();
        assert_eq!(kinds[0], SpanKind::System);
        assert_eq!(kinds[1], SpanKind::UserTurn);
        assert_eq!(kinds[2], SpanKind::Span);
        assert_eq!(kinds[4], SpanKind::AssistantTurn);
        assert_eq!(kinds[5], SpanKind::ToolResult);
    }

    #[test]
    fn a_roles_words_under_another_role_are_another_message() {
        let a = Message::Notice {
            role: NoticeRole::TimeWarning,
            text: b"same".to_vec(),
        };
        let b = Message::Notice {
            role: NoticeRole::TimeUp,
            text: b"same".to_vec(),
        };
        assert_ne!(a, b);
        let one = ModelRequest {
            messages: vec![a],
            tools: vec![],
            sampling: parts().sampling,
        };
        let two = ModelRequest {
            messages: vec![b],
            tools: vec![],
            sampling: parts().sampling,
        };
        assert_ne!(one.encode().unwrap(), two.encode().unwrap());
    }

    // ------------------------------------------------------------ the reply

    fn reply() -> ModelReply {
        ModelReply {
            text: b"text".to_vec(),
            calls: vec![
                NativeCall {
                    call: CallRef {
                        id: b"c1".to_vec(),
                        name: b"remote".to_vec(),
                        raw_arguments: b"{\"flag\":true,\"n\":3,\"q\":\"x\",\"z\":null}".to_vec(),
                    },
                    args: CallArgs::Parsed {
                        values: vec![
                            (b"flag".to_vec(), ArgValue::Bool(true)),
                            (b"n".to_vec(), ArgValue::Int(-3)),
                            (b"q".to_vec(), ArgValue::Str(b"x".to_vec())),
                            (b"z".to_vec(), ArgValue::Null),
                            (b"zz".to_vec(), ArgValue::Other(OtherKind::Number)),
                            (b"zzz".to_vec(), ArgValue::Other(OtherKind::Array)),
                            (b"zzzz".to_vec(), ArgValue::Other(OtherKind::Object)),
                        ],
                        forward: b"{\"flag\":true}".to_vec(),
                    },
                },
                NativeCall {
                    call: CallRef {
                        id: b"c2".to_vec(),
                        name: b"x".to_vec(),
                        raw_arguments: b"{{".to_vec(),
                    },
                    args: CallArgs::Malformed(ArgFault::NotJson),
                },
            ],
            stop: StopReason::ToolCalls,
            truncated: false,
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 20,
            },
            raw: b"{\"choices\":[]}".to_vec(),
            reasoning: None,
        }
    }

    /// Packet HAR-LIVE: a reply with a reasoning text is version 2, the
    /// version 1 bytes and then the text; without one it is the version 1
    /// reply of before, byte for byte.
    #[test]
    fn a_reply_with_reasoning_is_version_2_and_one_without_keeps_version_1() {
        let plain = reply().encode().unwrap();
        assert_eq!(&plain[13..15], &[1, 0]);
        for text in [&b"because"[..], &b""[..], "caf\u{e9} \n".as_bytes()] {
            let mut p = reply();
            p.reasoning = Some(text.to_vec());
            let bytes = p.encode().unwrap();
            assert_eq!(&bytes[13..15], &[2, 0]);
            // Version 1's bytes after the version, then the reasoning.
            let mut expected = plain.clone();
            expected[13] = 2;
            expected.extend_from_slice(&(text.len() as u32).to_le_bytes());
            expected.extend_from_slice(text);
            assert_eq!(bytes, expected);
            let back = ModelReply::decode(&bytes).unwrap();
            assert_eq!(back, p);
            assert_eq!(back.reasoning.as_deref(), Some(text));
            hostile(&bytes, ModelReply::decode, |p| p.encode().unwrap());
        }
        // The bound is checked by encode and by decode.
        let mut long = reply();
        long.reasoning = Some(vec![b'r'; MAX_REASONING_BYTES + 1]);
        let e = message(long.encode().unwrap_err());
        assert!(
            e.contains("a reply's reasoning is longer than the limit")
                && e.contains("len=1048577, max=1048576"),
            "{e}"
        );
        let mut at_limit = reply();
        at_limit.reasoning = Some(vec![b'r'; MAX_REASONING_BYTES]);
        let mut bytes = at_limit.encode().unwrap();
        assert_eq!(ModelReply::decode(&bytes).unwrap(), at_limit);
        let at = bytes.len() - MAX_REASONING_BYTES - 4;
        bytes[at..at + 4].copy_from_slice(&(MAX_REASONING_BYTES as u32 + 1).to_le_bytes());
        bytes.push(b'r');
        assert!(ModelReply::decode(&bytes).is_err());
        // An unknown version names both it reads.
        let mut v4 = plain.clone();
        v4[13] = 4;
        let e = message(ModelReply::decode(&v4).unwrap_err());
        assert!(e.contains("version=4, supported=1,2,3"), "{e}");
    }

    /// Packet HAR-LIVE: an assistant message with a reasoning text is tag
    /// 0x06, the fields of tag 0x04 and then the text; without one it is
    /// the tag 0x04 message of before.
    #[test]
    fn an_assistant_message_with_reasoning_has_its_own_tag() {
        let assistant = |reasoning: Option<&[u8]>| Message::Assistant {
            text: b"t".to_vec(),
            calls: vec![CallRef {
                id: b"c1".to_vec(),
                name: b"remote".to_vec(),
                raw_arguments: b"{}".to_vec(),
            }],
            reasoning: reasoning.map(<[u8]>::to_vec),
        };
        let plain = encode_span(&[assistant(None)]).unwrap();
        assert_eq!(plain[18], 0x04);
        for text in [&b"why"[..], &b""[..]] {
            let with = encode_span(&[assistant(Some(text))]).unwrap();
            let mut expected = plain.clone();
            expected[18] = 0x06;
            expected.extend_from_slice(&(text.len() as u32).to_le_bytes());
            expected.extend_from_slice(text);
            assert_eq!(with, expected);
            assert_eq!(decode_span(&with).unwrap(), vec![assistant(Some(text))]);
            hostile(&with, decode_span, |m| encode_span(m).unwrap());
        }
        assert_eq!(decode_span(&plain).unwrap(), vec![assistant(None)]);
        // In a request too, and the bound is checked.
        let mut q = request();
        q.messages[4] = assistant(Some(b"why"));
        let bytes = q.encode().unwrap();
        assert_eq!(ModelRequest::decode(&bytes).unwrap(), q);
        q.messages[4] = assistant(Some(&vec![b'r'; MAX_REASONING_BYTES + 1]));
        let e = message(q.encode().unwrap_err());
        assert!(
            e.contains("an assistant message's reasoning is longer than the limit")
                && e.contains("message=4, len=1048577, max=1048576"),
            "{e}"
        );
    }

    #[test]
    fn a_reply_round_trips_and_is_canonical() {
        let p = reply();
        let bytes = p.encode().unwrap();
        assert_eq!(&bytes[..13], b"om-loop-reply");
        assert_eq!(ModelReply::decode(&bytes).unwrap(), p);
        assert_eq!(ModelReply::decode(&bytes).unwrap().encode().unwrap(), bytes);
        for fault in [
            ArgFault::NotJson,
            ArgFault::NotObject,
            ArgFault::DuplicateName,
            ArgFault::NotInForm,
        ] {
            let mut p = reply();
            p.calls[1].args = CallArgs::Malformed(fault);
            assert_eq!(ModelReply::decode(&p.encode().unwrap()).unwrap(), p);
        }
        for stop in [
            StopReason::Stop,
            StopReason::ToolCalls,
            StopReason::Length,
            StopReason::Filtered,
            StopReason::Other,
        ] {
            let mut p = reply();
            p.stop = stop;
            p.truncated = stop == StopReason::Length;
            assert_eq!(ModelReply::decode(&p.encode().unwrap()).unwrap(), p);
        }
    }

    #[test]
    fn a_reply_that_is_cut_or_flipped_is_refused_or_has_one_form() {
        let bytes = reply().encode().unwrap();
        hostile(&bytes, ModelReply::decode, |p| p.encode().unwrap());
    }

    #[test]
    fn a_reply_that_breaks_a_rule_is_refused_by_encode_and_by_decode() {
        let mut p = reply();
        p.truncated = true;
        let e = message(p.encode().unwrap_err());
        assert!(
            e.contains("the truncated flag disagrees with the stop reason"),
            "{e}"
        );
        let mut p = reply();
        p.stop = StopReason::Length;
        assert!(message(p.encode().unwrap_err()).contains("truncated flag"));

        let mut p = reply();
        if let CallArgs::Parsed { values, .. } = &mut p.calls[0].args {
            values.swap(0, 1);
        }
        let e = message(p.encode().unwrap_err());
        assert!(e.contains("not strictly ascending by name"), "{e}");

        let mut p = reply();
        if let CallArgs::Parsed { values, .. } = &mut p.calls[0].args {
            let again = values[0].clone();
            values.insert(1, again);
        }
        assert!(message(p.encode().unwrap_err()).contains("not strictly ascending by name"));

        let mut p = reply();
        p.calls = (0..MAX_REPLY_CALLS + 1)
            .map(|_| p.calls[1].clone())
            .collect();
        assert!(message(p.encode().unwrap_err()).contains("more calls than the limit"));

        // The decoder refuses what the encoder refuses: flip the truncated
        // byte of valid bytes.
        let bytes = reply().encode().unwrap();
        let mut bad = bytes.clone();
        let at = bytes.len() - (4 + reply().raw.len()) - 8 - 1;
        bad[at] = 1;
        let e = message(ModelReply::decode(&bad).unwrap_err());
        assert!(
            e.contains("the truncated flag disagrees with the stop reason"),
            "{e}"
        );
    }

    // ------------------------------------------------------------- entries

    fn calls() -> Vec<CallRecord> {
        let dispatch = tool_dispatch(
            tool_id(),
            d(9),
            11,
            Some(GrantUse {
                capability: 0,
                ordinal: 2,
            }),
        );
        let record = |disposition| CallRecord {
            id: d(1),
            name: d(2),
            args: d(3),
            disposition,
            shown: d(4),
        };
        let mut out = vec![
            record(Disposition::Refused(CallRefusal::UnknownTool)),
            record(Disposition::Refused(CallRefusal::ArgsMalformed(
                ArgFault::NotJson,
            ))),
            record(Disposition::Refused(CallRefusal::ArgsMalformed(
                ArgFault::NotObject,
            ))),
            record(Disposition::Refused(CallRefusal::ArgsMalformed(
                ArgFault::DuplicateName,
            ))),
            record(Disposition::Refused(CallRefusal::ArgsMalformed(
                ArgFault::NotInForm,
            ))),
            record(Disposition::Refused(CallRefusal::FinishBesideOthers)),
            record(Disposition::Refused(CallRefusal::ReplyTruncated)),
            record(Disposition::Refused(CallRefusal::CallBudget)),
            record(Disposition::Refused(CallRefusal::ToolBudget)),
            record(Disposition::Refused(CallRefusal::Denied { argument: 4 })),
            record(Disposition::Gated {
                kind: RefusalKind::NoGrant,
                dispatch: Dispatch::Process,
            }),
            record(Disposition::Gated {
                kind: RefusalKind::GrantExhausted,
                dispatch,
            }),
            record(Disposition::Gated {
                kind: RefusalKind::ExecutorNotAttached,
                dispatch,
            }),
            record(Disposition::Gated {
                kind: RefusalKind::ToolNotOffered,
                dispatch,
            }),
            record(Disposition::ExecutorFailed {
                dispatch,
                executor: d(5),
            }),
            record(Disposition::Finished {
                summary: d(6),
                pass: None,
            }),
            record(Disposition::Finished {
                summary: d(6),
                pass: Some(d(9)),
            }),
            record(Disposition::FinishRefused { findings: d(10) }),
        ];
        for why in [
            SchemaWhy::Missing,
            SchemaWhy::Unknown,
            SchemaWhy::WrongType,
            SchemaWhy::OutOfRange,
            SchemaWhy::TooLong,
            SchemaWhy::NotText,
        ] {
            out.push(record(Disposition::Refused(CallRefusal::Schema {
                field: d(8),
                why,
            })));
        }
        for cause in [
            SkipCause::TimeUp,
            SkipCause::Cancelled,
            SkipCause::TokenCeiling,
        ] {
            out.push(record(Disposition::Refused(CallRefusal::Skipped(cause))));
        }
        for ended in [
            Ended::Exited(-3),
            Ended::Signaled,
            Ended::TimedOut,
            Ended::OutputLimit,
            Ended::ToolReturned,
            Ended::ToolFailed,
        ] {
            out.push(record(Disposition::Ran {
                dispatch: Dispatch::Process,
                executor: d(5),
                ended,
                output: d(7),
                output_len: 12,
            }));
        }
        out.push(record(Disposition::Recalled {
            span: d(8),
            message: 4,
        }));
        out.push(record(Disposition::Refused(CallRefusal::NoSuchArchive)));
        // Packet LOOP-2.
        out.push(record(Disposition::Refused(CallRefusal::Schema {
            field: d(8),
            why: SchemaWhy::Empty,
        })));
        for (research, hypothesis) in [(true, false), (false, true), (true, true)] {
            out.push(record(Disposition::Refused(CallRefusal::PhaseMissing {
                research,
                hypothesis,
            })));
        }
        out.push(record(Disposition::Refused(CallRefusal::SameApproach {
            earlier: d(11),
        })));
        for fault in [
            AttemptFault::NamesNone,
            AttemptFault::NoSuchAttempt,
            AttemptFault::NoCause,
            AttemptFault::NoChange,
        ] {
            out.push(record(Disposition::Refused(CallRefusal::AttemptUnstated(
                fault,
            ))));
        }
        for kind in [NoteKind::Research, NoteKind::Hypothesis] {
            out.push(record(Disposition::Noted {
                kind,
                record: d(12),
            }));
        }
        for op in [MemoryOp::Commit, MemoryOp::Recall] {
            out.push(record(Disposition::Memory {
                op,
                memory: d(13),
                answer: d(14),
            }));
            out.push(record(Disposition::MemoryFailed { op, memory: d(13) }));
        }
        out.push(record(Disposition::Refused(CallRefusal::ReadbackDue {
            reset: 2,
        })));
        out.push(record(Disposition::Refused(CallRefusal::ReadbackWrong {
            reset: 2,
            tries: 3,
        })));
        out.push(record(Disposition::Refused(CallRefusal::ReadbackNotDue)));
        out.push(record(Disposition::Refused(CallRefusal::NoSuchCut)));
        out.push(record(Disposition::Restated {
            reset: 1,
            next_step: d(15),
        }));
        out.push(record(Disposition::ReportRecalled {
            facts: d(16),
            text: d(17),
        }));
        // Packet CTX-2.
        for fault in [
            PathFault::Absolute,
            PathFault::DotDot,
            PathFault::NotCanonical,
            PathFault::Escapes,
            PathFault::NotAFile,
            PathFault::Missing,
            PathFault::TooLarge,
            PathFault::Unreadable,
            PathFault::NotText { content: d(18) },
            PathFault::LineRange {
                content: d(18),
                lines: 7,
            },
        ] {
            out.push(record(Disposition::Refused(CallRefusal::PathRefused(
                fault,
            ))));
        }
        for fault in [
            GraphFault::Malformed,
            GraphFault::NoSuchNode,
            GraphFault::NoSuchLink,
        ] {
            out.push(record(Disposition::Refused(CallRefusal::GraphRefused {
                fault,
                entries: 9,
            })));
        }
        out.push(record(Disposition::FileRead {
            path: d(19),
            key: d(20),
            content: d(21),
            first: 2,
            last: 5,
        }));
        out.push(record(Disposition::FileRead {
            path: d(19),
            key: d(20),
            content: d(21),
            first: 0,
            last: 0,
        }));
        out.push(record(Disposition::GraphWalked {
            entries: 12,
            graph: d(22),
            answer: d(23),
        }));
        // Packet CODE-4.
        out.push(record(Disposition::SymbolRead {
            path: d(24),
            name: d(25),
            key: d(26),
            file: d(27),
            content: d(28),
            graph: d(29),
            start: 3,
            end: 40,
            surface: d(30),
            body: d(31),
        }));
        for (seams, listed) in [(0, 0), (9, 9), (9, 4)] {
            out.push(record(Disposition::SeamWalked {
                path: d(24),
                name: d(25),
                graph: d(29),
                list: d(32),
                answer: d(33),
                seams,
                listed,
            }));
        }
        for fault in [
            CodeFault::NoSuchFile,
            CodeFault::FileLevelOnly,
            CodeFault::NoSuchSymbol,
            CodeFault::Ambiguous { definitions: 2 },
            CodeFault::Ambiguous {
                definitions: MAX_SYMBOL_DEFINITIONS,
            },
            CodeFault::Stale {
                key: d(26),
                content: d(27),
            },
            CodeFault::OutOfSlice,
            CodeFault::TooLarge {
                bytes: MAX_SYMBOL_READ_BYTES + 1,
            },
            CodeFault::File(PathFault::Missing),
            CodeFault::File(PathFault::Escapes),
            CodeFault::File(PathFault::NotAFile),
            CodeFault::File(PathFault::TooLarge),
            CodeFault::File(PathFault::Unreadable),
            CodeFault::File(PathFault::NotText { content: d(27) }),
        ] {
            out.push(record(Disposition::Refused(CallRefusal::CodeRefused {
                fault,
                graph: d(29),
            })));
        }
        out
    }

    fn turn() -> TurnBody {
        TurnBody {
            turn: 3,
            shape: TurnShape::Summary,
            lead_notice: Some(NoticeRole::Schedule(1)),
            request: d(1),
            request_len: 500,
            failures: ModelFailureKind::ALL.to_vec(),
            reply: Some(ReplyRecord {
                digest: d(2),
                len: 99,
                usage: Usage {
                    prompt_tokens: 5,
                    completion_tokens: 6,
                },
                stop: StopReason::Filtered,
            }),
            tail_notice: Some(NoticeRole::Truncated),
            // One turn holds at most MAX_REPLY_CALLS records; all_entries
            // splits every disposition over two turns.
            calls: calls().into_iter().take(MAX_REPLY_CALLS).collect(),
            tokens_total: 1234,
            tool_calls_total: 5,
            idle_turns: 1,
        }
    }

    /// One attempt of each shape the loop makes (packet LOOP-2).
    fn attempts() -> Vec<AttemptBody> {
        let first = AttemptBody {
            turn: 2,
            call: 0,
            number: 1,
            gate: d(20),
            approach: d(21),
            answers: 0,
            cause: d(22),
            changes: d(23),
            result: GateResult::Failed(d(24)),
            moved: true,
            stalled: false,
            stalled_total: 0,
        };
        let stalled = AttemptBody {
            number: 3,
            answers: 2,
            moved: false,
            stalled: true,
            stalled_total: 2,
            ..first
        };
        let passed = AttemptBody {
            number: 4,
            answers: 3,
            result: GateResult::Passed(d(25)),
            stalled_total: 2,
            ..first
        };
        vec![first, stalled, passed]
    }

    fn reset_body(memory: ResetMemory) -> ResetBody {
        ResetBody {
            turn: 5,
            number: 2,
            facts: d(20),
            text: d(21),
            text_len: 400,
            budget_tokens: 100,
            budget_bytes: 400,
            cuts: 3,
            dropped_first: 1,
            dropped_last: 9,
            dropped: d(22),
            memory,
        }
    }

    #[test]
    fn a_reset_entry_that_breaks_a_rule_is_refused_naming_it() {
        type Change = fn(&mut ResetBody);
        let cases: [(&str, Change); 6] = [
            ("a reset names turn 0", |b| b.turn = 0),
            ("a reset is numbered 0", |b| b.number = 0),
            ("a reset names no facts", |b| b.facts = Digest32::ZERO),
            ("not its token budget times the fixed rule", |b| {
                b.budget_bytes += 1
            }),
            ("longer than its byte budget", |b| b.text_len = 401),
            ("ends before it starts", |b| b.dropped_last = 0),
        ];
        for (want, change) in cases {
            let mut body = reset_body(ResetMemory::None);
            change(&mut body);
            let bytes = entry(EntryKind::Reset(body)).encode();
            let e = message(LoopEntryBody::decode(&bytes, 0).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        let mut zero_budget = reset_body(ResetMemory::None);
        zero_budget.budget_tokens = 0;
        zero_budget.budget_bytes = 0;
        zero_budget.text_len = 0;
        let e = message(
            LoopEntryBody::decode(&entry(EntryKind::Reset(zero_budget)).encode(), 0).unwrap_err(),
        );
        assert!(e.contains("report budget is 0 tokens"), "{e}");
        let mut drops_system = reset_body(ResetMemory::None);
        drops_system.dropped_first = 0;
        let e = message(
            LoopEntryBody::decode(&entry(EntryKind::Reset(drops_system)).encode(), 0).unwrap_err(),
        );
        assert!(e.contains("a reset drops the system text"), "{e}");
    }

    /// H-TURN-2: a user turn entry that breaks a rule is refused at decode,
    /// naming the rule; a sound one round-trips for both sources.
    #[test]
    fn h_turn_2_a_user_turn_entry_that_breaks_a_rule_is_refused_naming_it() {
        let sound = UserTurnBody {
            index: 2,
            after_turn: 3,
            text: d(30),
            text_len: 12,
            from: TurnFrom::Port(d(31)),
        };
        for body in [
            sound,
            UserTurnBody {
                index: 1,
                after_turn: 0,
                from: TurnFrom::Plan,
                ..sound
            },
        ] {
            let e = entry(EntryKind::UserTurn(body));
            assert_eq!(LoopEntryBody::decode(&e.encode(), 0).unwrap(), e);
        }
        type Change = fn(&mut UserTurnBody);
        let cases: [(&str, Change); 7] = [
            ("a user turn entry names turn 0", |b| b.index = 0),
            ("does not fit its index", |b| {
                b.index = 1;
                b.after_turn = 3
            }),
            ("does not fit its index", |b| b.after_turn = 0),
            ("text is empty or longer", |b| b.text_len = 0),
            ("text is empty or longer", |b| {
                b.text_len = MAX_USER_TURN_BYTES as u64 + 1
            }),
            ("an all-zero turn port", |b| {
                b.from = TurnFrom::Port(Digest32::ZERO)
            }),
            // Control: the limit itself is sound.
            ("", |b| b.text_len = MAX_USER_TURN_BYTES as u64),
        ];
        for (want, change) in cases {
            let mut body = sound;
            change(&mut body);
            let bytes = entry(EntryKind::UserTurn(body)).encode();
            match LoopEntryBody::decode(&bytes, 0) {
                Ok(_) => assert!(want.is_empty(), "{want}: decoded"),
                Err(e) => {
                    let e = message(e);
                    assert!(!want.is_empty() && e.contains(want), "{want}: {e}");
                }
            }
        }
        let mut bytes = entry(EntryKind::UserTurn(sound)).encode();
        let at = bytes.len() - 33;
        assert_eq!(bytes[at], 0x02);
        bytes[at] = 0x03;
        let e = message(LoopEntryBody::decode(&bytes, 0).unwrap_err());
        assert!(e.contains("user turn source"), "{e}");
    }

    fn entry(kind: EntryKind) -> LoopEntryBody {
        LoopEntryBody {
            prev: d(0xaa),
            seq: 41,
            kind,
        }
    }

    fn handed_body() -> HandedBody {
        HandedBody {
            reset: 2,
            graph: d(24),
            entries: 40,
            neighbourhood: d(25),
            file_bytes: 300,
            budget_bytes: 4000,
            handed: vec![d(26), d(27)],
            cut: vec![d(28)],
            pins: None,
        }
    }

    /// Packet CODE-PIN: the handed body with a pin for each of its two
    /// keys: the first by two symbols (200 of its 1000 whole bytes), the
    /// second whole because no symbol of it was read (100 bytes); 300 in all,
    /// the body's file bytes.
    fn pinned_body() -> HandedBody {
        HandedBody {
            pins: Some(vec![
                FilePin {
                    whole_bytes: 1000,
                    pinned_bytes: 200,
                    rule: PinRule::Symbols(vec![
                        SymbolPin {
                            name: d(30),
                            start: 10,
                            end: 60,
                            content: d(31),
                            surface: d(32),
                            body: d(33),
                        },
                        SymbolPin {
                            name: d(34),
                            start: 60,
                            end: 90,
                            content: d(35),
                            surface: d(36),
                            body: d(37),
                        },
                    ]),
                },
                FilePin {
                    whole_bytes: 100,
                    pinned_bytes: 100,
                    rule: PinRule::Whole(WholeWhy::NoSymbolRead),
                },
            ]),
            ..handed_body()
        }
    }

    fn all_entries() -> Vec<LoopEntryBody> {
        // Every disposition, over as many turns as it takes: one turn holds at most
        // MAX_REPLY_CALLS records, and PH-2's two finish forms passed it
        // (certifier, R15, PR #48).
        let every = calls();
        assert!(
            every.len() > MAX_REPLY_CALLS,
            "the split is needed only past the limit"
        );
        let turns: Vec<LoopEntryBody> = every
            .chunks(MAX_REPLY_CALLS)
            .map(|chunk| {
                let mut t = turn();
                t.calls = chunk.to_vec();
                entry(EntryKind::Turn(t))
            })
            .collect();
        let mut out = vec![
            entry(EntryKind::Open {
                plan: d(1),
                model: d(2),
                window: 8192,
            }),
            entry(EntryKind::Intent {
                turn: 2,
                call: 1,
                executor: d(5),
                dispatch: Dispatch::Process,
                args: d(6),
            }),
            entry(EntryKind::Archive {
                turn: 4,
                index: 2,
                span: d(7),
                span_len: 300,
                messages: 9,
                pinned: d(8),
            }),
        ];
        out.extend(turns);
        for point in [
            InputPoint::TurnStart,
            InputPoint::BeforeCall(3),
            InputPoint::AfterWait(2),
            InputPoint::AfterModel(1),
            InputPoint::AfterTool(0),
            InputPoint::BeforeWait(1),
            InputPoint::BeforeEnd(4),
        ] {
            out.push(entry(EntryKind::Input {
                turn: 1,
                point,
                elapsed_millis: 777,
                cancelled: true,
            }));
        }
        let outcomes = [
            LoopOutcome::Finished,
            LoopOutcome::IdleLimit,
            LoopOutcome::TurnLimit,
            LoopOutcome::TokenCeiling,
            LoopOutcome::TimeBudget,
            LoopOutcome::ToolCallLimit,
            LoopOutcome::ContextWindow,
            LoopOutcome::Cancelled,
            LoopOutcome::Stalled,
            LoopOutcome::ReportUnrenderable,
            LoopOutcome::ReadbackFailed,
        ];
        for memory in [
            ResetMemory::None,
            ResetMemory::Committed {
                memory: d(13),
                answer: d(14),
            },
            ResetMemory::Failed { memory: d(13) },
        ] {
            out.push(entry(EntryKind::Reset(reset_body(memory))));
        }
        for attempt in attempts() {
            out.push(entry(EntryKind::Attempt(attempt)));
        }
        out.push(entry(EntryKind::Handed(handed_body())));
        out.push(entry(EntryKind::Handed(HandedBody {
            handed: Vec::new(),
            cut: Vec::new(),
            file_bytes: 0,
            ..handed_body()
        })));
        out.push(entry(EntryKind::Handed(pinned_body())));
        out.push(entry(EntryKind::Handed(HandedBody {
            handed: Vec::new(),
            cut: Vec::new(),
            file_bytes: 0,
            pins: Some(Vec::new()),
            ..handed_body()
        })));
        out.push(entry(EntryKind::Served {
            turn: 2,
            attempt: 3,
            request_id: u64::MAX,
        }));
        for outcome in outcomes
            .into_iter()
            .chain(ModelFailureKind::ALL.map(LoopOutcome::ModelFailed))
        {
            out.push(entry(EntryKind::Close {
                outcome,
                turns: 3,
                tool_calls: 2,
                tokens: 99,
                summary: None,
            }));
        }
        for label in [
            SummaryLabel::FinishClaim,
            SummaryLabel::PartialLastText,
            SummaryLabel::TimeSummary,
        ] {
            out.push(entry(EntryKind::Close {
                outcome: LoopOutcome::Finished,
                turns: 3,
                tool_calls: 2,
                tokens: 99,
                summary: Some(SummaryRecord {
                    label,
                    digest: d(4),
                }),
            }));
        }
        out
    }

    #[test]
    fn every_kind_of_entry_round_trips_and_is_canonical() {
        for body in all_entries() {
            let bytes = body.encode();
            assert_eq!(&bytes[..13], b"om-loop-entry");
            let back = LoopEntryBody::decode(&bytes, 0).unwrap();
            assert_eq!(back, body);
            assert_eq!(back.encode(), bytes);
        }
    }

    #[test]
    fn an_entry_that_is_cut_or_flipped_is_refused_or_has_one_form() {
        for body in all_entries() {
            let bytes = body.encode();
            hostile(&bytes, |b| LoopEntryBody::decode(b, 0), |e| e.encode());
        }
    }

    #[test]
    fn an_entry_refusal_carries_the_offset_with_the_frame_base_added() {
        let bytes = all_entries()[0].encode();
        let e = message(LoopEntryBody::decode(&bytes[..20], 100).unwrap_err());
        assert!(e.starts_with("harness.loop.decode:"), "{e}");
        assert!(e.contains("offset="), "{e}");
        // The base is added: the first byte of the entry is at offset 100.
        let mut bad = bytes.clone();
        bad[0] = 0;
        let e = message(LoopEntryBody::decode(&bad, 100).unwrap_err());
        assert!(e.contains("offset=100"), "{e}");
    }

    #[test]
    fn an_entry_that_breaks_a_field_rule_is_refused() {
        let encode_with = |kind: EntryKind| entry(kind).encode();
        // A window of 0.
        let e = message(
            LoopEntryBody::decode(
                &encode_with(EntryKind::Open {
                    plan: d(1),
                    model: d(2),
                    window: 0,
                }),
                0,
            )
            .unwrap_err(),
        );
        assert!(e.contains("the context window is 0"), "{e}");
        // An input of turn 0, a receipt of turn 0.
        let e = message(
            LoopEntryBody::decode(
                &encode_with(EntryKind::Input {
                    turn: 0,
                    point: InputPoint::TurnStart,
                    elapsed_millis: 0,
                    cancelled: false,
                }),
                0,
            )
            .unwrap_err(),
        );
        assert!(e.contains("an input names turn 0"), "{e}");
        let mut t = turn();
        t.turn = 0;
        let e = message(LoopEntryBody::decode(&encode_with(EntryKind::Turn(t)), 0).unwrap_err());
        assert!(e.contains("a turn receipt names turn 0"), "{e}");
        // An intent naming no executor.
        let e = message(
            LoopEntryBody::decode(
                &encode_with(EntryKind::Intent {
                    turn: 1,
                    call: 0,
                    executor: Digest32::ZERO,
                    dispatch: Dispatch::Process,
                    args: d(1),
                }),
                0,
            )
            .unwrap_err(),
        );
        assert!(e.contains("an intent names no executor"), "{e}");
        // A call that ran or failed at an executor with no identity.
        for disposition in [
            Disposition::Ran {
                dispatch: Dispatch::Process,
                executor: Digest32::ZERO,
                ended: Ended::Signaled,
                output: d(1),
                output_len: 0,
            },
            Disposition::ExecutorFailed {
                dispatch: Dispatch::Process,
                executor: Digest32::ZERO,
            },
        ] {
            let mut t = turn();
            t.calls = vec![CallRecord {
                id: d(1),
                name: d(1),
                args: d(1),
                disposition,
                shown: d(1),
            }];
            let e =
                message(LoopEntryBody::decode(&encode_with(EntryKind::Turn(t)), 0).unwrap_err());
            assert!(
                e.contains("a call that reached an executor names none"),
                "{e}"
            );
        }
    }

    #[test]
    fn an_archive_entry_with_a_zero_turn_index_or_count_is_refused() {
        let base = EntryKind::Archive {
            turn: 4,
            index: 2,
            span: d(7),
            span_len: 300,
            messages: 9,
            pinned: d(8),
        };
        for (field, needle) in [
            ("turn", "names turn 0"),
            ("index", "names archive 0"),
            ("messages", "moves no message"),
        ] {
            let mut kind = base.clone();
            if let EntryKind::Archive {
                turn,
                index,
                messages,
                ..
            } = &mut kind
            {
                match field {
                    "turn" => *turn = 0,
                    "index" => *index = 0,
                    _ => *messages = 0,
                }
            }
            let e = message(LoopEntryBody::decode(&entry(kind).encode(), 0).unwrap_err());
            assert!(e.contains(needle), "{field}: {e}");
        }
    }

    #[test]
    fn tag_zero_and_unknown_tags_are_refused_in_every_enum() {
        // Walk a valid entry and replace each tag byte the encoder wrote by
        // 0 and by 0xff: whichever position it is, decode must not accept it
        // as the same value.
        for body in all_entries() {
            let bytes = body.encode();
            for at in 0..bytes.len() {
                for bad_value in [0u8, 0xff] {
                    if bytes[at] == bad_value {
                        continue;
                    }
                    let mut bad = bytes.clone();
                    bad[at] = bad_value;
                    if let Ok(value) = LoopEntryBody::decode(&bad, 0) {
                        assert_eq!(value.encode(), bad);
                        assert_ne!(value, body);
                    }
                }
            }
        }
        // And, named: the entry kind tag.
        let mut bytes = all_entries()[0].encode();
        let kind_at = 13 + 2 + 32 + 8;
        bytes[kind_at] = 0;
        let e = message(LoopEntryBody::decode(&bytes, 0).unwrap_err());
        assert!(
            e.contains("entry kind") && e.contains(&format!("offset={kind_at}")),
            "{e}"
        );
    }

    #[test]
    fn failure_kinds_have_the_documented_retry_rule() {
        let retried: Vec<ModelFailureKind> = ModelFailureKind::ALL
            .into_iter()
            .filter(|k| k.retryable())
            .collect();
        assert_eq!(
            retried,
            [
                ModelFailureKind::RateLimited,
                ModelFailureKind::ServerError,
                ModelFailureKind::Connection,
                ModelFailureKind::TimedOut
            ]
        );
    }

    #[test]
    fn a_tool_dispatch_is_the_tool_variant_with_its_fields() {
        let g = GrantUse {
            capability: 1,
            ordinal: 2,
        };
        assert_eq!(
            tool_dispatch(tool_id(), d(1), 5, Some(g)),
            Dispatch::Tool {
                tool: tool_id(),
                args: d(1),
                args_len: 5,
                grant: Some(g)
            }
        );
    }

    // ------------------------------------------------------------ LOOP-2

    fn short(name: &str, max: u32) -> ParamDecl {
        param(name, ParamType::Str { max_bytes: max }, true)
    }

    /// A plan that asks every part of the LOOP-2 policy.
    fn policy_parts() -> LoopPlanParts {
        let mut p = parts();
        p.tools[0] = ToolDecl {
            offer: offer(
                "finish",
                vec![
                    param("answers", ParamType::Int { lo: 0, hi: 64 }, true),
                    short("cause", 100),
                    short("changes", 100),
                    param("summary", ParamType::Str { max_bytes: 100 }, false),
                ],
            ),
            target: ToolTarget::Finish,
        };
        p.tools.push(ToolDecl {
            offer: offer(
                "note_research",
                vec![
                    short("finding", 100),
                    short("question", 100),
                    short("source", 100),
                ],
            ),
            target: ToolTarget::Research,
        });
        p.tools.push(ToolDecl {
            offer: offer(
                "state_hypothesis",
                vec![
                    short("claim", 100),
                    short("refuted_if", 100),
                    short("test", 100),
                ],
            ),
            target: ToolTarget::Hypothesis,
        });
        p.tools.push(ToolDecl {
            offer: offer("memory_commit", vec![short("summary", 100)]),
            target: ToolTarget::MemoryCommit,
        });
        p.tools.push(ToolDecl {
            offer: offer("memory_recall", vec![short("query", 100)]),
            target: ToolTarget::MemoryRecall,
        });
        p.verifier = Some(FinishVerifier {
            name: b"engineering_verify".to_vec(),
        });
        p.policy = RunPolicy {
            typed_calls: false,
            sealed: false,
            governed: false,
            acting: None,
            lean_reset: false,
            turn_start_reset: None,
            hooks: true,
            phases: Some(PhasePolicy {
                build_tools: vec![b"plain".to_vec(), b"run".to_vec()],
            }),
            attempts: Some(AttemptPolicy { stall_limit: 3 }),
            memory: Some(MemoryRef {
                name: b"short_term".to_vec(),
                recall_limit: 5,
            }),
            reset: None,
            workspace: None,
            graph: None,
            slice: None,
            turns: None,
            prefix_stable: false,
            code: None,
            live: None,
            library: None,
            coord: None,
            plan_first: None,
        };
        p
    }

    #[test]
    fn a_plan_with_a_policy_is_version_4_round_trips_and_resists_damage() {
        let plan = LoopPlan::new(policy_parts()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[4, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // Each part alone is version 4 too, and round trips.
        let mut hooks_only = parts();
        hooks_only.policy.hooks = true;
        let hooks_only = LoopPlan::new(hooks_only).unwrap().encode();
        assert_eq!(&hooks_only[12..14], &[4, 0]);
        assert_eq!(LoopPlan::decode(&hooks_only).unwrap().encode(), hooks_only);
    }

    /// Packets HAR-ARGS and HAR-NOTICE: the prefix-stable policy is version
    /// 9, alone, beside turns, and beside an archive; a plan without it keeps
    /// its version.
    #[test]
    fn a_prefix_stable_plan_is_version_9() {
        let check = |p: LoopPlanParts| {
            let plan = LoopPlan::new(p).unwrap();
            let bytes = plan.encode();
            assert_eq!(&bytes[12..14], &LOOP_PLAN_VERSION_PREFIX.to_le_bytes());
            let back = LoopPlan::decode(&bytes).unwrap();
            assert!(back.parts().policy.prefix_stable);
            assert_eq!(back, plan);
            assert_eq!(back.encode(), bytes);
            hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
            bytes
        };
        let mut held = parts();
        held.policy.prefix_stable = true;
        let alone = check(held.clone());
        // The same plan without the policy is version 1, byte for byte the
        // plan of before.
        assert_eq!(
            LoopPlan::new(parts()).unwrap().encode()[12..14],
            LOOP_PLAN_VERSION.to_le_bytes()
        );
        // Beside a turn policy: the turns follow their tag.
        let mut turned = held.clone();
        turned.tools.push(ToolDecl {
            offer: offer("yield_turn", Vec::new()),
            target: ToolTarget::Yield,
        });
        turned.policy.turns = Some(TurnPolicy {
            source: TurnSource::Listed(vec![b"second".to_vec()]),
            text_yields: false,
            later_tools: Vec::new(),
            no_finish: false,
        });
        let with_turns = check(turned.clone());
        assert_eq!(with_turns.last(), Some(&b'd'));
        turned.policy.prefix_stable = false;
        let v8 = LoopPlan::new(turned).unwrap().encode();
        assert_eq!(&v8[12..14], &LOOP_PLAN_VERSION_TURNS.to_le_bytes());
        // Beside an archive (packet PH-1), which turns forbid.
        let mut archived = archive_parts();
        archived.policy.prefix_stable = true;
        check(archived);
        // The turns tag is closed: 0x01 none, 0x02 turns.
        let mut bad = alone.clone();
        let last = bad.len() - 1;
        assert_eq!(bad[last], 0x01);
        bad[last] = 0x03;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("plan turns"), "{e}");
    }

    fn reset_parts() -> LoopPlanParts {
        let mut p = parts();
        p.tools.push(ToolDecl {
            offer: offer(
                "restate",
                vec![
                    short("attempts", 100),
                    short("gates", 100),
                    short("goal", 100),
                    short("next_step", 100),
                ],
            ),
            target: ToolTarget::Restate,
        });
        p.tools.push(ToolDecl {
            offer: offer("report_recall", vec![short("cut", 200)]),
            target: ToolTarget::ReportRecall,
        });
        p.policy.reset = Some(ResetPolicy {
            trigger_permille: 700,
            budget_permille: 100,
            readback_limit: 2,
        });
        p
    }

    /// H-CTX-1 (plan half): a reset plan is version 5 and round trips; a
    /// version 4 plan keeps its bytes, which end with the four policy bytes.
    #[test]
    fn a_plan_with_a_reset_is_version_5_round_trips_and_resists_damage() {
        let plan = LoopPlan::new(reset_parts()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[5, 0]);
        // The reset production is the last eight bytes.
        assert_eq!(&bytes[bytes.len() - 8..], &[188, 2, 100, 0, 2, 0, 0, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        let v4 = LoopPlan::new(policy_parts()).unwrap();
        let v4_bytes = v4.encode();
        assert_eq!(&v4_bytes[12..14], &[4, 0]);
        assert_eq!(
            LoopPlan::decode(&v4_bytes).unwrap().parts().policy.reset,
            None
        );
        // A version 5 header on version 4 bytes: the reset is missing.
        let mut lied = v4_bytes.clone();
        lied[12] = 5;
        assert!(LoopPlan::decode(&lied).is_err());
    }

    #[test]
    fn a_reset_policy_that_breaks_a_rule_is_refused_naming_it() {
        let cases: Vec<(&str, Breaker)> = vec![
            (
                "exactly one restate tool",
                Box::new(|p| p.tools.retain(|t| !matches!(t.target, ToolTarget::Restate))),
            ),
            (
                "exactly one restate tool",
                Box::new(|p| p.policy.reset = None),
            ),
            (
                "at most one report recall tool",
                Box::new(|p| {
                    let mut again = p.tools.last().unwrap().clone();
                    again.offer.name = b"report_recall_2".to_vec();
                    p.tools.push(again);
                }),
            ),
            (
                "both an archive and a reset",
                Box::new(|p| {
                    p.archive = archive_parts().archive;
                    p.tools.extend(
                        archive_parts()
                            .tools
                            .into_iter()
                            .filter(|t| matches!(t.target, ToolTarget::Recall)),
                    );
                }),
            ),
            (
                "reset trigger is outside",
                Box::new(|p| p.policy.reset.as_mut().unwrap().trigger_permille = 0),
            ),
            (
                "reset trigger is outside",
                Box::new(|p| {
                    p.policy.reset.as_mut().unwrap().trigger_permille =
                        p.budget.window_stop_permille + 1
                }),
            ),
            (
                "report budget is outside",
                Box::new(|p| p.policy.reset.as_mut().unwrap().budget_permille = 0),
            ),
            (
                "report budget is outside",
                Box::new(|p| p.policy.reset.as_mut().unwrap().budget_permille = 700),
            ),
            (
                "readback limit is outside",
                Box::new(|p| p.policy.reset.as_mut().unwrap().readback_limit = 0),
            ),
            (
                "readback limit is outside",
                Box::new(|p| p.policy.reset.as_mut().unwrap().readback_limit = 9),
            ),
            (
                "the restate tool takes exactly four",
                Box::new(|p| {
                    let t = p
                        .tools
                        .iter_mut()
                        .find(|t| matches!(t.target, ToolTarget::Restate))
                        .unwrap();
                    t.offer.params.pop();
                }),
            ),
            (
                "the report recall tool takes exactly one",
                Box::new(|p| {
                    let t = p
                        .tools
                        .iter_mut()
                        .find(|t| matches!(t.target, ToolTarget::ReportRecall))
                        .unwrap();
                    t.offer.params[0].name = b"section".to_vec();
                }),
            ),
        ];
        assert!(LoopPlan::new(reset_parts()).is_ok());
        for (want, change) in cases {
            let mut p = reset_parts();
            change(&mut p);
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        // A restate tool in a plan with no reset is refused as well.
        let mut stray = parts();
        stray
            .tools
            .push(reset_parts().tools[reset_parts().tools.len() - 2].clone());
        let e = message(LoopPlan::new(stray).unwrap_err());
        assert!(e.contains("exactly one restate tool"), "{e}");
    }

    /// A plan with a workspace and a graph policy (packet CTX-2).
    fn work_parts() -> LoopPlanParts {
        let mut p = reset_parts();
        p.tools.push(ToolDecl {
            offer: offer(
                "file_read",
                vec![
                    param("first", ParamType::Int { lo: 1, hi: 1 << 20 }, false),
                    param("last", ParamType::Int { lo: 1, hi: 1 << 20 }, false),
                    short("path", 4096),
                ],
            ),
            target: ToolTarget::FileRead,
        });
        p.tools.push(ToolDecl {
            offer: offer("graph_walk", vec![short("link", 64), short("node", 200)]),
            target: ToolTarget::GraphWalk,
        });
        p.policy.workspace = Some(WorkspaceRef {
            name: b"repo".to_vec(),
            commit: vec![7; 20],
            exclusions: Vec::new(),
        });
        p.policy.graph = Some(GraphPolicy {
            depth: 2,
            file_budget_permille: 200,
            symbol_pins: false,
        });
        p
    }

    /// H-GR-1 (plan half): a plan with a workspace or a graph is version 6
    /// and round trips; a version 5 plan keeps its bytes.
    #[test]
    fn a_plan_with_a_workspace_or_graph_is_version_6_round_trips_and_resists_damage() {
        let plan = LoopPlan::new(work_parts()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[6, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // A workspace alone, no reset and no graph, is version 6 too.
        let mut alone = parts();
        alone
            .tools
            .push(work_parts().tools[work_parts().tools.len() - 2].clone());
        alone.policy.workspace = work_parts().policy.workspace;
        let alone = LoopPlan::new(alone).unwrap();
        let alone_bytes = alone.encode();
        assert_eq!(&alone_bytes[12..14], &[6, 0]);
        assert_eq!(LoopPlan::decode(&alone_bytes).unwrap(), alone);
        // The version 5 plan is the one it was before this packet.
        let v5 = LoopPlan::new(reset_parts()).unwrap().encode();
        assert_eq!(&v5[12..14], &[5, 0]);
        let mut lied = v5.clone();
        lied[12] = 6;
        assert!(LoopPlan::decode(&lied).is_err());
    }

    #[test]
    fn a_work_policy_that_breaks_a_rule_is_refused_naming_it() {
        let cases: Vec<(&str, Breaker)> = vec![
            (
                "exactly one file read tool",
                Box::new(|p| {
                    p.tools
                        .retain(|t| !matches!(t.target, ToolTarget::FileRead))
                }),
            ),
            (
                "exactly one graph walk tool",
                Box::new(|p| {
                    p.tools
                        .retain(|t| !matches!(t.target, ToolTarget::GraphWalk))
                }),
            ),
            (
                "workspace name is not",
                Box::new(|p| p.policy.workspace.as_mut().unwrap().name = b"a/b".to_vec()),
            ),
            (
                "workspace commit is not 20 bytes",
                Box::new(|p| p.policy.workspace.as_mut().unwrap().commit = vec![1; 21]),
            ),
            (
                "a graph policy needs a reset policy",
                Box::new(|p| {
                    p.policy.reset = None;
                    p.tools.retain(|t| {
                        !matches!(t.target, ToolTarget::Restate | ToolTarget::ReportRecall)
                    });
                }),
            ),
            (
                "graph depth is outside",
                Box::new(|p| p.policy.graph.as_mut().unwrap().depth = 0),
            ),
            (
                "graph depth is outside",
                Box::new(|p| p.policy.graph.as_mut().unwrap().depth = 5),
            ),
            (
                "the file budget is 0",
                Box::new(|p| p.policy.graph.as_mut().unwrap().file_budget_permille = 0),
            ),
            (
                "reaches the reset trigger",
                Box::new(|p| p.policy.graph.as_mut().unwrap().file_budget_permille = 600),
            ),
            (
                "the file read tool takes exactly first and last",
                Box::new(|p| {
                    let t = p
                        .tools
                        .iter_mut()
                        .find(|t| matches!(t.target, ToolTarget::FileRead))
                        .unwrap();
                    t.offer.params[0].required = true;
                }),
            ),
            (
                "the graph walk tool takes exactly two",
                Box::new(|p| {
                    let t = p
                        .tools
                        .iter_mut()
                        .find(|t| matches!(t.target, ToolTarget::GraphWalk))
                        .unwrap();
                    t.offer.params.pop();
                }),
            ),
        ];
        assert!(LoopPlan::new(work_parts()).is_ok());
        for (want, change) in cases {
            let mut p = work_parts();
            change(&mut p);
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        // A graph policy with no workspace.
        let mut no_ws = work_parts();
        no_ws.policy.workspace = None;
        no_ws
            .tools
            .retain(|t| !matches!(t.target, ToolTarget::FileRead));
        let e = message(LoopPlan::new(no_ws).unwrap_err());
        assert!(e.contains("a graph policy needs a workspace"), "{e}");
    }

    #[test]
    fn a_handed_entry_that_breaks_a_rule_is_refused_naming_it() {
        type Change = fn(&mut HandedBody);
        let cases: [(&str, Change); 7] = [
            ("a handed entry names reset 0", |b| b.reset = 0),
            ("a handed entry names no graph", |b| {
                b.graph = Digest32::ZERO
            }),
            ("a handed entry names a graph of 0 entries", |b| {
                b.entries = 0
            }),
            ("a handed entry names no neighbourhood", |b| {
                b.neighbourhood = Digest32::ZERO
            }),
            ("past its budget", |b| b.file_bytes = b.budget_bytes + 1),
            ("names a file key twice", |b| b.cut.push(b.handed[0])),
            ("a zero file key", |b| b.handed.push(Digest32::ZERO)),
        ];
        for (want, change) in cases {
            let mut body = handed_body();
            change(&mut body);
            let bytes = entry(EntryKind::Handed(body)).encode();
            let e = message(LoopEntryBody::decode(&bytes, 0).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        let mut many = handed_body();
        many.cut = (0..MAX_HANDED_FILES as u32)
            .map(|i| {
                let mut k = [1u8; 32];
                k[..4].copy_from_slice(&i.to_le_bytes());
                Digest32(k)
            })
            .collect();
        let e = message(
            LoopEntryBody::decode(&entry(EntryKind::Handed(many)).encode(), 0).unwrap_err(),
        );
        assert!(e.contains("more files than the limit"), "{e}");
    }

    #[test]
    fn a_file_read_or_graph_walk_that_breaks_a_rule_is_refused_naming_it() {
        let bad = [
            (
                Disposition::FileRead {
                    path: d(1),
                    key: d(2),
                    content: d(3),
                    first: 0,
                    last: 4,
                },
                "first..=last from 1, or 0..=0",
            ),
            (
                Disposition::FileRead {
                    path: d(1),
                    key: d(2),
                    content: d(3),
                    first: 5,
                    last: 4,
                },
                "first..=last from 1, or 0..=0",
            ),
            (
                Disposition::FileRead {
                    path: Digest32::ZERO,
                    key: d(2),
                    content: d(3),
                    first: 1,
                    last: 4,
                },
                "a file read names no path",
            ),
            (
                Disposition::GraphWalked {
                    entries: 0,
                    graph: d(2),
                    answer: d(3),
                },
                "a graph of 0 entries",
            ),
            (
                Disposition::Refused(CallRefusal::GraphRefused {
                    fault: GraphFault::NoSuchNode,
                    entries: 0,
                }),
                "a graph of 0 entries",
            ),
            (
                Disposition::Refused(CallRefusal::PathRefused(PathFault::NotText {
                    content: Digest32::ZERO,
                })),
                "a refused file names no content",
            ),
            // Packet CODE-4.
            (
                Disposition::SymbolRead {
                    path: d(1),
                    name: d(2),
                    key: d(3),
                    file: d(4),
                    content: d(5),
                    graph: d(6),
                    start: 9,
                    end: 9,
                    surface: d(7),
                    body: d(8),
                },
                "a symbol read's span is not start..end with start < end",
            ),
            (
                Disposition::SymbolRead {
                    path: d(1),
                    name: d(2),
                    key: d(3),
                    file: d(4),
                    content: d(5),
                    graph: d(6),
                    start: 9,
                    end: 4,
                    surface: d(7),
                    body: d(8),
                },
                "a symbol read's span is not start..end with start < end",
            ),
            (
                Disposition::SymbolRead {
                    path: Digest32::ZERO,
                    name: d(2),
                    key: d(3),
                    file: d(4),
                    content: d(5),
                    graph: d(6),
                    start: 4,
                    end: 9,
                    surface: d(7),
                    body: d(8),
                },
                "a symbol read names no path",
            ),
            (
                Disposition::SymbolRead {
                    path: d(1),
                    name: Digest32::ZERO,
                    key: d(3),
                    file: d(4),
                    content: d(5),
                    graph: d(6),
                    start: 4,
                    end: 9,
                    surface: d(7),
                    body: d(8),
                },
                "a symbol read names no symbol",
            ),
            (
                Disposition::SymbolRead {
                    path: d(1),
                    name: d(2),
                    key: d(3),
                    file: d(4),
                    content: d(5),
                    graph: Digest32::ZERO,
                    start: 4,
                    end: 9,
                    surface: d(7),
                    body: d(8),
                },
                "a symbol read names no code graph",
            ),
            (
                Disposition::SeamWalked {
                    path: d(1),
                    name: d(2),
                    graph: d(6),
                    list: d(3),
                    answer: d(4),
                    seams: 3,
                    listed: 4,
                },
                "a seam walk lists more seams than the graph gave",
            ),
            (
                Disposition::SeamWalked {
                    path: d(1),
                    name: d(2),
                    graph: Digest32::ZERO,
                    list: d(3),
                    answer: d(4),
                    seams: 3,
                    listed: 3,
                },
                "a seam walk names no code graph",
            ),
            (
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::Ambiguous { definitions: 1 },
                    graph: d(6),
                }),
                "an ambiguous symbol names fewer than 2 definitions",
            ),
            (
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::Ambiguous {
                        definitions: MAX_SYMBOL_DEFINITIONS + 1,
                    },
                    graph: d(6),
                }),
                "an ambiguous symbol names more definitions than a readable file can hold",
            ),
            (
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::TooLarge {
                        bytes: MAX_SYMBOL_READ_BYTES,
                    },
                    graph: d(6),
                }),
                "a symbol refused as too large is within the limit",
            ),
            (
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::Stale {
                        key: d(1),
                        content: Digest32::ZERO,
                    },
                    graph: d(6),
                }),
                "a stale file names no content",
            ),
            (
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::File(PathFault::Absolute),
                    graph: d(6),
                }),
                "a symbol read's file fault is not one the workspace or the file's bytes give",
            ),
            (
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::File(PathFault::Excluded),
                    graph: d(6),
                }),
                "a symbol read's file fault is not one the workspace or the file's bytes give",
            ),
            (
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::File(PathFault::LineRange {
                        content: d(1),
                        lines: 2,
                    }),
                    graph: d(6),
                }),
                "a symbol read's file fault is not one the workspace or the file's bytes give",
            ),
            (
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::NoSuchSymbol,
                    graph: Digest32::ZERO,
                }),
                "a code refusal names no graph",
            ),
        ];
        for (disposition, want) in bad {
            let mut out = Vec::new();
            put_disposition(&mut out, &disposition);
            let mut r = Reader::new(&out, 0);
            let e = message(read_disposition(&mut r).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
    }

    fn code_parts() -> LoopPlanParts {
        let mut p = work_parts();
        p.policy.prefix_stable = true;
        for (name, target) in [
            ("symbol_read", ToolTarget::SymbolRead),
            ("seam_walk", ToolTarget::SeamWalk),
        ] {
            p.tools.push(ToolDecl {
                offer: offer(name, vec![short("name", 4096), short("path", 4096)]),
                target,
            });
        }
        p.policy.code = Some(CodePolicy {
            graph: d(40),
            c_family: false,
            max_seams: 64,
        });
        p
    }

    /// Packet CODE-4 (plan half): a plan with a code policy is version 10
    /// and round trips; without it the same parts are the version 9 plan.
    #[test]
    fn a_plan_with_a_code_policy_is_version_10_round_trips_and_resists_damage() {
        let plan = LoopPlan::new(code_parts()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[10, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // The C-family flag is part of the plan's bytes.
        let mut c = code_parts();
        c.policy.code.as_mut().unwrap().c_family = true;
        let c_bytes = LoopPlan::new(c).unwrap().encode();
        assert_ne!(c_bytes, bytes);
        assert_eq!(c_bytes.len(), bytes.len());
        // The version 9 plan is the one it was before this packet, and a
        // version 9 plan that claims to be version 10 is refused.
        let mut nine = code_parts();
        nine.policy.code = None;
        nine.tools
            .retain(|t| !matches!(t.target, ToolTarget::SymbolRead | ToolTarget::SeamWalk));
        let v9 = LoopPlan::new(nine).unwrap().encode();
        assert_eq!(&v9[12..14], &[9, 0]);
        let mut lied = v9.clone();
        lied[12] = 10;
        assert!(LoopPlan::decode(&lied).is_err());
        let mut lied = bytes.clone();
        lied[12] = 9;
        assert!(LoopPlan::decode(&lied).is_err());
        // A slice with symbol rules round trips under a code policy, and
        // its rules are held to their form.
        let mut sliced = code_parts();
        sliced.policy.slice = Some(SliceRef {
            name: b"alpha".to_vec(),
            decomposition: d(42),
            slice: d(41),
            interior: vec![b"src/a.rs".to_vec()],
            boundary: Vec::new(),
            new: Vec::new(),
            interior_symbols: vec![SymbolRule {
                path: b"src/k.rs".to_vec(),
                name: b"<impl K>::f".to_vec(),
            }],
            boundary_symbols: vec![SymbolRule {
                path: b"src/k.rs".to_vec(),
                name: b"K".to_vec(),
            }],
        });
        let plan = LoopPlan::new(sliced.clone()).unwrap();
        let bytes = plan.encode();
        assert_eq!(LoopPlan::decode(&bytes).unwrap(), plan);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        let role = |path: &[u8], name: &[u8]| {
            sliced
                .policy
                .slice
                .as_ref()
                .unwrap()
                .symbol_role(path, name)
        };
        assert_eq!(role(b"src/k.rs", b"<impl K>::f"), Some(SliceRole::Interior));
        assert_eq!(
            role(b"src/k.rs", b"<impl K>::f::inner"),
            Some(SliceRole::Interior)
        );
        assert_eq!(role(b"src/k.rs", b"K"), Some(SliceRole::Boundary));
        assert_eq!(role(b"src/k.rs", b"K::A"), Some(SliceRole::Boundary));
        assert_eq!(role(b"src/k.rs", b"<impl K>"), None);
        assert_eq!(role(b"src/k.rs", b"Kx"), None);
        // A longer name is inside the rule's symbol only across `::`.
        assert_eq!(role(b"src/k.rs", b"Kind"), None);
        assert_eq!(role(b"src/k.rs", b"K:xA"), None);
        assert_eq!(role(b"src/k.rs", b"<impl K>::fold"), None);
        assert_eq!(role(b"src/other.rs", b"K"), None);
        assert_eq!(role(b"src/a.rs", b"anything"), Some(SliceRole::Interior));
        for (edit, want) in [
            (
                (|s: &mut SliceRef| s.interior_symbols[0].name.clear()) as fn(&mut SliceRef),
                "a symbol rule's name is empty",
            ),
            (
                |s: &mut SliceRef| s.interior_symbols[0].path = b"/abs.rs".to_vec(),
                "a symbol rule's path is not a canonical workspace path",
            ),
            (
                |s: &mut SliceRef| {
                    let again = s.boundary_symbols[0].clone();
                    s.boundary_symbols.push(again);
                },
                "the symbol rules are not strictly ascending",
            ),
        ] {
            let mut q = sliced.clone();
            edit(q.policy.slice.as_mut().unwrap());
            let e = message(LoopPlan::new(q).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        // A symbol rule is written `<path>::<name>` and split at the first `::`.
        let rule = SymbolRule::parse(b"src/k.rs::<impl K>::f").unwrap();
        assert_eq!(
            rule,
            plan.parts().policy.slice.as_ref().unwrap().interior_symbols[0]
        );
        assert_eq!(rule.text(), "src/k.rs::<impl K>::f");
        assert!(SymbolRule::parse(b"src/k.rs").is_err());
        assert!(SymbolRule::parse(b"src/k.rs::").is_err());
        assert!(SymbolRule::parse(b"::K").is_err());
    }

    /// H-LOOP-1: a plan that asks nothing keeps its version and its bytes.
    #[test]
    fn an_empty_policy_keeps_versions_1_2_and_3_and_their_bytes() {
        let v1 = LoopPlan::new(parts()).unwrap().encode();
        assert_eq!(&v1[12..14], &[1, 0]);
        let v2 = LoopPlan::new(archive_parts()).unwrap().encode();
        assert_eq!(&v2[12..14], &[2, 0]);
        let mut verified = parts();
        verified.verifier = Some(FinishVerifier {
            name: b"engineering_verify".to_vec(),
        });
        let v3 = LoopPlan::new(verified).unwrap().encode();
        assert_eq!(&v3[12..14], &[3, 0]);
        for bytes in [&v1, &v2, &v3] {
            assert_eq!(LoopPlan::decode(bytes).unwrap().encode(), *bytes);
            assert!(LoopPlan::decode(bytes).unwrap().parts().policy.is_empty());
        }
    }

    #[test]
    fn a_version_4_plan_whose_policy_asks_nothing_is_refused() {
        // A hooks-only plan with its hooks flag turned off: the policy is
        // the last four bytes (hooks, phases, attempts, memory).
        let mut hooks_only = parts();
        hooks_only.policy.hooks = true;
        let mut bytes = LoopPlan::new(hooks_only).unwrap().encode();
        let at = bytes.len() - 4;
        assert_eq!(&bytes[at..], &[0x01, 0x01, 0x01, 0x01]);
        bytes[at] = 0x00;
        let e = message(LoopPlan::decode(&bytes).unwrap_err());
        assert!(
            e.contains("a version 4 plan whose policy asks nothing"),
            "{e}"
        );
    }

    /// One change to a plan's parts.
    type Breaker = Box<dyn Fn(&mut LoopPlanParts)>;

    #[test]
    fn a_policy_that_breaks_a_rule_is_refused_naming_it() {
        let cases: Vec<(&str, Breaker)> = vec![
            (
                "exactly one research tool",
                Box::new(|p| {
                    p.tools
                        .retain(|t| !matches!(t.target, ToolTarget::Research));
                }),
            ),
            (
                "exactly one research tool",
                Box::new(|p| p.policy.phases = None),
            ),
            (
                "1 to 64 build tools",
                Box::new(|p| {
                    p.policy.phases = Some(PhasePolicy {
                        build_tools: vec![],
                    });
                }),
            ),
            (
                "not strictly ascending",
                Box::new(|p| {
                    p.policy.phases = Some(PhasePolicy {
                        build_tools: vec![b"run".to_vec(), b"plain".to_vec()],
                    });
                }),
            ),
            (
                "names no declared tool",
                Box::new(|p| {
                    p.policy.phases = Some(PhasePolicy {
                        build_tools: vec![b"nothing".to_vec()],
                    });
                }),
            ),
            (
                "names the research or the hypothesis tool",
                Box::new(|p| {
                    p.policy.phases = Some(PhasePolicy {
                        build_tools: vec![b"note_research".to_vec()],
                    });
                }),
            ),
            (
                "stall limit is outside",
                Box::new(|p| {
                    p.policy.attempts = Some(AttemptPolicy { stall_limit: 0 });
                }),
            ),
            (
                "stall limit is outside",
                Box::new(|p| {
                    p.policy.attempts = Some(AttemptPolicy { stall_limit: 65 });
                }),
            ),
            (
                "an attempt policy needs a finish verifier",
                Box::new(|p| p.verifier = None),
            ),
            (
                "exactly one memory commit tool",
                Box::new(|p| p.policy.memory = None),
            ),
            (
                "memory name is not",
                Box::new(|p| {
                    p.policy.memory = Some(MemoryRef {
                        name: b"a b".to_vec(),
                        recall_limit: 5,
                    });
                }),
            ),
            (
                "recall limit is outside",
                Box::new(|p| {
                    p.policy.memory = Some(MemoryRef {
                        name: b"m".to_vec(),
                        recall_limit: 33,
                    });
                }),
            ),
            (
                "under an attempt policy the finish tool",
                Box::new(|p| {
                    p.tools[0].offer.params.remove(0);
                }),
            ),
            (
                "the research tool takes exactly three",
                Box::new(|p| {
                    let t = p
                        .tools
                        .iter_mut()
                        .find(|t| matches!(t.target, ToolTarget::Research))
                        .unwrap();
                    t.offer.params[0].ty = ParamType::Str { max_bytes: 16385 };
                }),
            ),
            (
                "the memory recall tool takes exactly one",
                Box::new(|p| {
                    let t = p
                        .tools
                        .iter_mut()
                        .find(|t| matches!(t.target, ToolTarget::MemoryRecall))
                        .unwrap();
                    t.offer.params[0].required = false;
                }),
            ),
        ];
        assert!(LoopPlan::new(policy_parts()).is_ok());
        for (want, change) in cases {
            let mut p = policy_parts();
            change(&mut p);
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
    }

    #[test]
    fn a_note_round_trips_resists_damage_and_refuses_an_empty_field() {
        for kind in [NoteKind::Research, NoteKind::Hypothesis] {
            let bytes = encode_note(kind, [b"one", b"two", b"three"]).unwrap();
            assert_eq!(&bytes[..12], b"om-loop-note");
            let (back, fields) = decode_note(&bytes).unwrap();
            assert_eq!(back, kind);
            assert_eq!(
                fields,
                [b"one".to_vec(), b"two".to_vec(), b"three".to_vec()]
            );
            hostile(&bytes, decode_note, |(k, f)| {
                encode_note(*k, [&f[0], &f[1], &f[2]]).unwrap()
            });
            for at in 0..3 {
                let mut fields: [&[u8]; 3] = [b"a", b"b", b"c"];
                fields[at] = b"";
                let e = message(encode_note(kind, fields).unwrap_err());
                assert!(e.contains("a note field is empty"), "{e}");
                assert!(
                    e.contains(&format!("field={}", shown(note_fields(kind)[at]))),
                    "{e}"
                );
            }
        }
    }

    #[test]
    fn a_memory_answer_round_trips_and_resists_damage() {
        let answers = [
            MemoryAnswer::Committed {
                entry: [7; 16],
                content: d(3),
                already_present: false,
            },
            MemoryAnswer::Committed {
                entry: [7; 16],
                content: d(3),
                already_present: true,
            },
            MemoryAnswer::Recalled {
                answer: d(4),
                hits: vec![],
            },
            MemoryAnswer::Recalled {
                answer: d(4),
                hits: vec![
                    MemoryHit {
                        entry: [1; 16],
                        receipt: d(5),
                        text: b"first".to_vec(),
                    },
                    MemoryHit {
                        entry: [2; 16],
                        receipt: d(6),
                        text: b"second".to_vec(),
                    },
                ],
            },
        ];
        for answer in answers {
            let bytes = answer.encode().unwrap();
            assert_eq!(&bytes[..14], b"om-loop-memory");
            assert_eq!(MemoryAnswer::decode(&bytes).unwrap(), answer);
            hostile(&bytes, MemoryAnswer::decode, |a| a.encode().unwrap());
        }
        let empty_hit = MemoryAnswer::Recalled {
            answer: d(4),
            hits: vec![MemoryHit {
                entry: [1; 16],
                receipt: d(5),
                text: Vec::new(),
            }],
        };
        let e = message(empty_hit.encode().unwrap_err());
        assert!(e.contains("a recalled entry's text is empty"), "{e}");
    }

    #[test]
    fn an_attempt_or_served_entry_that_breaks_a_field_rule_is_refused() {
        let encode_with = |kind: EntryKind| entry(kind).encode();
        let base = attempts()[0];
        let cases = [
            (AttemptBody { turn: 0, ..base }, "an attempt names turn 0"),
            (
                AttemptBody { number: 0, ..base },
                "an attempt is numbered 0",
            ),
            (
                AttemptBody {
                    gate: Digest32::ZERO,
                    ..base
                },
                "an attempt names no gate",
            ),
            (
                AttemptBody { answers: 1, ..base },
                "an attempt answers itself or a later attempt",
            ),
            (
                AttemptBody {
                    stalled: true,
                    stalled_total: 1,
                    ..base
                },
                "an attempt is stalled and its gate result moved or passed",
            ),
            (
                AttemptBody {
                    stalled_total: 2,
                    ..base
                },
                "an attempt's stalled count is not possible",
            ),
        ];
        for (body, want) in cases {
            let e = message(
                LoopEntryBody::decode(&encode_with(EntryKind::Attempt(body)), 0).unwrap_err(),
            );
            assert!(e.contains(want), "{want}: {e}");
        }
        for (turn, attempt) in [(0, 1), (1, 0)] {
            assert!(LoopEntryBody::decode(
                &encode_with(EntryKind::Served {
                    turn,
                    attempt,
                    request_id: 9,
                }),
                0
            )
            .is_err());
        }
        // A phase refusal that names no missing record.
        let mut t = turn();
        t.calls = vec![CallRecord {
            id: d(1),
            name: d(1),
            args: d(1),
            disposition: Disposition::Refused(CallRefusal::PhaseMissing {
                research: false,
                hypothesis: false,
            }),
            shown: d(1),
        }];
        assert!(LoopEntryBody::decode(&encode_with(EntryKind::Turn(t)), 0).is_err());
        // A memory answer that names no memory.
        let mut t = turn();
        t.calls = vec![CallRecord {
            id: d(1),
            name: d(1),
            args: d(1),
            disposition: Disposition::Memory {
                op: MemoryOp::Commit,
                memory: Digest32::ZERO,
                answer: d(2),
            },
            shown: d(1),
        }];
        assert!(LoopEntryBody::decode(&encode_with(EntryKind::Turn(t)), 0).is_err());
        assert!(LoopEntryBody::decode(
            &encode_with(EntryKind::Input {
                turn: 1,
                point: InputPoint::AfterModel(0),
                elapsed_millis: 0,
                cancelled: false,
            }),
            0
        )
        .is_err());
        // Packet HAR-LIVE: a reading before a retry wait follows a failed
        // attempt, and attempts count from 1.
        let e = message(
            LoopEntryBody::decode(
                &encode_with(EntryKind::Input {
                    turn: 1,
                    point: InputPoint::BeforeWait(0),
                    elapsed_millis: 0,
                    cancelled: false,
                }),
                0,
            )
            .unwrap_err(),
        );
        assert!(
            e.contains("a reading before a retry wait names attempt 0"),
            "{e}"
        );
    }

    /// Packet HAR-LIVE (plan half): a plan with a live policy is version
    /// 11, alone and beside a code policy, and round trips; without it the
    /// same parts are the version 9 or version 10 plan of before.
    #[test]
    fn a_plan_with_a_live_policy_is_version_11_round_trips_and_resists_damage() {
        let live = Some(LivePolicy {
            summary_grace_millis: 30_000,
            read_before_end: false,
        });
        let mut alone = parts();
        alone.policy.prefix_stable = true;
        let nine = LoopPlan::new(alone.clone()).unwrap().encode();
        assert_eq!(&nine[12..14], &[9, 0]);
        alone.policy.live = live;
        let plan = LoopPlan::new(alone.clone()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[11, 0]);
        // Version 9's bytes, then "no code" and the grace.
        let mut expected = nine.clone();
        expected[12] = 11;
        expected.push(0x01);
        expected.extend_from_slice(&30_000u64.to_le_bytes());
        assert_eq!(bytes, expected);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.parts().policy.live, live);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);

        // Beside a code policy: version 10's bytes, with the code behind
        // its tag, then the grace.
        let mut coded = code_parts();
        let ten = LoopPlan::new(coded.clone()).unwrap().encode();
        assert_eq!(&ten[12..14], &[10, 0]);
        coded.policy.code = None;
        coded
            .tools
            .retain(|t| !matches!(t.target, ToolTarget::SymbolRead | ToolTarget::SeamWalk));
        let ten_less_code = LoopPlan::new(coded).unwrap().encode();
        let code_len = ten.len() - ten_less_code.len();
        let mut coded = code_parts();
        coded.policy.live = live;
        let plan = LoopPlan::new(coded).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[11, 0]);
        assert_eq!(bytes.len(), ten.len() + 1 + 8);
        assert_eq!(bytes[14..ten.len() - 37], ten[14..ten.len() - 37]);
        assert!(code_len > 37, "the tools are part of the difference");
        assert_eq!(bytes[ten.len() - 37], 0x02);
        assert_eq!(bytes[ten.len() - 36..ten.len() + 1], ten[ten.len() - 37..]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);

        // The code tag is closed, and the grace has a range.
        let at = expected.len() - 9;
        let mut bad = expected.clone();
        bad[at] = 0x03;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("plan code"), "{e}");
        for (grace, ok) in [
            (MIN_MODEL_CALL_MILLIS - 1, false),
            (MIN_MODEL_CALL_MILLIS, true),
            (MAX_WALL_MILLIS, true),
            (MAX_WALL_MILLIS + 1, false),
        ] {
            let mut p = alone.clone();
            p.policy.live = Some(LivePolicy {
                summary_grace_millis: grace,
                read_before_end: false,
            });
            let built = LoopPlan::new(p);
            assert_eq!(built.is_ok(), ok, "grace={grace}");
            let mut raw = expected.clone();
            let end = raw.len();
            raw[end - 8..].copy_from_slice(&grace.to_le_bytes());
            let read = LoopPlan::decode(&raw);
            assert_eq!(read.is_ok(), ok, "grace={grace}");
            if !ok {
                let e = message(read.unwrap_err());
                assert!(
                    e.contains("the summary grace of a live policy is outside")
                        && e.contains(&format!("summary_grace_millis={grace}")),
                    "{e}"
                );
            }
        }
        // A live policy needs the prefix-stable history.
        let mut loose = alone.clone();
        loose.policy.prefix_stable = false;
        let e = message(LoopPlan::new(loose).unwrap_err());
        assert!(
            e.contains("a live policy needs a prefix-stable history")
                && e.contains("live=some, prefix_stable=false"),
            "{e}"
        );
    }

    /// Packet HAR-YIELD: the parts of a plan whose user turns end with a
    /// reply that holds no call: a listed turn, no yield tool, the
    /// prefix-stable history.
    fn text_yield_parts() -> LoopPlanParts {
        let mut p = parts();
        p.policy.prefix_stable = true;
        p.policy.turns = Some(TurnPolicy {
            source: TurnSource::Listed(vec![b"second".to_vec()]),
            text_yields: true,
            later_tools: Vec::new(),
            no_finish: false,
        });
        p
    }

    /// Packet HAR-YIELD (plan half): a plan whose turns end with a text
    /// reply is version 12: version 9's bytes with the turns, then the
    /// code option, the live option and the turn end byte. It round trips
    /// and resists damage; the same parts without the switch are the plan
    /// of before, byte for byte, and their digest differs.
    #[test]
    fn a_plan_with_text_yields_is_version_12_round_trips_and_resists_damage() {
        let yielding = text_yield_parts();
        let plan = LoopPlan::new(yielding.clone()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[12, 0]);
        // The plan of before: the same turns with a yield tool, version 9.
        let mut before = yielding.clone();
        before.policy.turns.as_mut().unwrap().text_yields = false;
        before.tools.push(ToolDecl {
            offer: offer("yield_turn", Vec::new()),
            target: ToolTarget::Yield,
        });
        let nine = LoopPlan::new(before.clone()).unwrap().encode();
        assert_eq!(&nine[12..14], &[9, 0]);
        // Version 9 with no yield tool and the three version 12 bytes.
        let mut toolless = yielding.clone();
        toolless.policy.turns = None;
        let nine_bare = LoopPlan::new(toolless).unwrap().encode();
        let mut expected = nine_bare[..nine_bare.len() - 1].to_vec();
        expected[12] = 12;
        expected.push(0x02);
        put_turns(&mut expected, yielding.policy.turns.as_ref().unwrap());
        expected.extend_from_slice(&[0x01, 0x01, 0x02]);
        assert_eq!(bytes, expected);
        assert_ne!(bytes, nine);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert!(back.parts().policy.turns.as_ref().unwrap().text_yields);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // The version 9 plan of before still decodes to no text yields.
        let old = LoopPlan::decode(&nine).unwrap();
        assert!(!old.parts().policy.turns.as_ref().unwrap().text_yields);
        assert_eq!(old.encode(), nine);

        // With a live policy and a code policy: both behind their tags.
        let mut live = yielding.clone();
        live.policy.live = Some(LivePolicy {
            summary_grace_millis: 30_000,
            read_before_end: false,
        });
        let live_bytes = LoopPlan::new(live.clone()).unwrap().encode();
        assert_eq!(&live_bytes[12..14], &[12, 0]);
        let mut grace = vec![0x01, 0x02];
        grace.extend_from_slice(&30_000u64.to_le_bytes());
        grace.push(0x02);
        assert!(live_bytes.ends_with(&grace));
        let back = LoopPlan::decode(&live_bytes).unwrap();
        assert_eq!(back.parts().policy.live, live.policy.live);
        assert_eq!(back.encode(), live_bytes);
        hostile(&live_bytes, LoopPlan::decode, LoopPlan::encode);
        let mut coded = code_parts();
        coded.policy.turns = yielding.policy.turns.clone();
        let coded_plan = LoopPlan::new(coded).unwrap();
        let coded_bytes = coded_plan.encode();
        assert_eq!(&coded_bytes[12..14], &[12, 0]);
        let back = LoopPlan::decode(&coded_bytes).unwrap();
        assert_eq!(back, coded_plan);
        assert!(back.parts().policy.code.is_some());
        hostile(&coded_bytes, LoopPlan::decode, LoopPlan::encode);

        // The turn end byte is closed.
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] = 0x03;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("turn end"), "{e}");
        // A version 12 header on a plan with no turns is refused by name.
        let mut no_turns = nine_bare.clone();
        no_turns[12] = 12;
        let last = no_turns.len() - 1;
        no_turns.truncate(last);
        no_turns.extend_from_slice(&[0x01, 0x01, 0x01, 0x02]);
        let e = message(LoopPlan::decode(&no_turns).unwrap_err());
        assert!(e.contains("a version 12 plan with no turn policy"), "{e}");
    }

    /// Packet HAR-YIELD: the plan's rules around text yields.
    #[test]
    fn a_text_yield_plan_offers_no_yield_tool_and_keeps_the_prefix_stable_history() {
        let mut with_tool = text_yield_parts();
        with_tool.tools.push(ToolDecl {
            offer: offer("yield_turn", Vec::new()),
            target: ToolTarget::Yield,
        });
        let e = message(LoopPlan::new(with_tool).unwrap_err());
        assert!(e.contains("yield"), "{e}");
        let mut loose = text_yield_parts();
        loose.policy.prefix_stable = false;
        let e = message(LoopPlan::new(loose).unwrap_err());
        assert!(
            e.contains("needs a prefix-stable history")
                && e.contains("text_yields=true, prefix_stable=false"),
            "{e}"
        );
        // A port source is as good as a listed one.
        let mut port = text_yield_parts();
        port.policy.turns = Some(TurnPolicy {
            source: TurnSource::Port {
                name: b"next_turn".to_vec(),
            },
            text_yields: true,
            later_tools: Vec::new(),
            no_finish: false,
        });
        let plan = LoopPlan::new(port).unwrap();
        assert_eq!(LoopPlan::decode(&plan.encode()).unwrap(), plan);
    }

    /// Packet HAR-YIELD (chain half): a text yield entry round trips for
    /// each next, and one that breaks a rule is refused naming it.
    #[test]
    fn a_text_yield_entry_round_trips_and_is_refused_naming_its_rule() {
        let sound = TextYieldBody {
            turn: 3,
            user_turn: 1,
            reply: d(40),
            reply_len: 5,
            next: YieldNext::Delivered,
        };
        for next in [
            YieldNext::Delivered,
            YieldNext::Ended,
            YieldNext::SourceFailed,
        ] {
            let e = entry(EntryKind::TextYield(TextYieldBody { next, ..sound }));
            let bytes = e.encode();
            assert_eq!(LoopEntryBody::decode(&bytes, 0).unwrap(), e);
            hostile(
                &bytes,
                |b| LoopEntryBody::decode(b, 0),
                LoopEntryBody::encode,
            );
        }
        // An empty reply is a reply.
        let empty = entry(EntryKind::TextYield(TextYieldBody {
            reply_len: 0,
            ..sound
        }));
        assert_eq!(LoopEntryBody::decode(&empty.encode(), 0).unwrap(), empty);
        type Change = fn(&mut TextYieldBody);
        let cases: [(&str, Change); 4] = [
            ("names model turn 0", |b| b.turn = 0),
            ("names user turn 0", |b| b.user_turn = 0),
            ("longer than a reply's text may be", |b| {
                b.reply_len = MAX_MESSAGE_BYTES as u64 + 1
            }),
            ("", |b| b.reply_len = MAX_MESSAGE_BYTES as u64),
        ];
        for (want, change) in cases {
            let mut body = sound;
            change(&mut body);
            match LoopEntryBody::decode(&entry(EntryKind::TextYield(body)).encode(), 0) {
                Ok(_) => assert!(want.is_empty(), "{want}: decoded"),
                Err(e) => {
                    let e = message(e);
                    assert!(!want.is_empty() && e.contains(want), "{want}: {e}");
                }
            }
        }
        let mut bytes = entry(EntryKind::TextYield(sound)).encode();
        let last = bytes.len() - 1;
        bytes[last] = 0x04;
        assert!(LoopEntryBody::decode(&bytes, 0).is_err());
    }

    // ------------------------------------------ later tools (HAR-LATE)

    /// Packet HAR-LATE: the text yield parts with two listed turns after
    /// the task and the tool `remote` offered from user turn 3.
    fn later_parts() -> LoopPlanParts {
        let mut p = text_yield_parts();
        let turns = p.policy.turns.as_mut().unwrap();
        turns.source = TurnSource::Listed(vec![b"second".to_vec(), b"third".to_vec()]);
        turns.later_tools = vec![LaterTool {
            name: b"remote".to_vec(),
            from_turn: 3,
        }];
        p
    }

    /// A plan with a later tool is version 14: version 13's bytes (every
    /// parameter as `param13`, then the typed tail), then the later list.
    /// It round trips, resists damage, and the same parts without the later
    /// tool are the plan of before, byte for byte.
    #[test]
    fn a_plan_with_a_later_tool_is_version_14_round_trips_and_resists_damage() {
        let p = later_parts();
        let plan = LoopPlan::new(p.clone()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[14, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // Without the later tool: version 12, as before.
        let mut before = p.clone();
        before.policy.turns.as_mut().unwrap().later_tools.clear();
        let twelve = LoopPlan::new(before.clone()).unwrap().encode();
        assert_eq!(&twelve[12..14], &[12, 0]);
        // Version 14 is the version 13 encoding of the same parts, then the
        // later list. A format makes the parts version 13 and adds the same
        // bytes to both, so it is written into both.
        let mut typed = before.clone();
        typed.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let thirteen = LoopPlan::new(typed.clone()).unwrap().encode();
        assert_eq!(&thirteen[12..14], &[13, 0]);
        let mut typed_later = typed.clone();
        typed_later.policy.turns.as_mut().unwrap().later_tools =
            p.policy.turns.as_ref().unwrap().later_tools.clone();
        let fourteen = LoopPlan::new(typed_later).unwrap().encode();
        let mut expected = thirteen.clone();
        expected[12] = 14;
        expected.extend_from_slice(&1u32.to_le_bytes());
        expected.extend_from_slice(&6u32.to_le_bytes());
        expected.extend_from_slice(b"remote");
        expected.extend_from_slice(&3u32.to_le_bytes());
        assert_eq!(fourteen, expected);
        // A port source carries later tools too.
        let mut port = p.clone();
        port.policy.turns.as_mut().unwrap().source = TurnSource::Port {
            name: b"next_turn".to_vec(),
        };
        port.policy.turns.as_mut().unwrap().later_tools[0].from_turn = 1024;
        let plan = LoopPlan::new(port).unwrap();
        assert_eq!(LoopPlan::decode(&plan.encode()).unwrap(), plan);
        // The plan says which tools each user turn offers.
        let plan = LoopPlan::new(p).unwrap();
        let names = |turn: u32| -> Vec<Vec<u8>> {
            plan.offers_at(turn).into_iter().map(|o| o.name).collect()
        };
        assert_eq!(plan.offered_from(b"remote"), 3);
        assert_eq!(plan.offered_from(b"run"), 1);
        assert_eq!(plan.offered_from(b"no such tool"), 1);
        for turn in [0, 1, 2] {
            assert!(!names(turn).contains(&b"remote".to_vec()), "{turn}");
            assert_eq!(names(turn).len(), plan.parts().tools.len() - 1);
        }
        for turn in [3, 4] {
            let all: Vec<Vec<u8>> = plan
                .parts()
                .tools
                .iter()
                .map(|t| t.offer.name.clone())
                .collect();
            assert_eq!(names(turn), all, "{turn}");
        }
    }

    /// The version 13 encodings of the typed fixtures as the build before
    /// packet HAR-LATE wrote them (`om-ir` at `af97019`, printed by a test
    /// run there on 2026-12-21): a plan with no later tool keeps its bytes.
    #[test]
    fn typed_plans_without_a_later_tool_keep_the_bytes_of_the_build_before() {
        let plans: [(&str, LoopPlanParts, usize, u64); 7] = [
            ("parts", parts(), 974, 0x974f802692ec650e),
            ("archive", archive_parts(), 1109, 0x3bcac567ee748038),
            ("policy", policy_parts(), 1549, 0x4ab645dcf1bd6e63),
            ("reset", reset_parts(), 1204, 0x100c13d474766c74),
            ("work", work_parts(), 1479, 0x5079efe313854479),
            ("code", code_parts(), 1698, 0xa2ea576e3f83d53b),
            ("text_yield", text_yield_parts(), 989, 0x280d7120d35fd1e7),
        ];
        for (name, p, len, pin) in plans {
            let bytes = LoopPlan::new(with_typed(p)).unwrap().encode();
            assert_eq!((bytes.len(), fnv(&bytes)), (len, pin), "{name}");
        }
    }

    /// Version 14 bytes that break its one form are refused by name.
    #[test]
    fn a_version_14_plan_with_no_later_tool_or_no_turns_is_refused() {
        let bytes = LoopPlan::new(later_parts()).unwrap().encode();
        let tail = 4 + 4 + 6 + 4;
        // The later list emptied.
        let mut empty = bytes[..bytes.len() - tail].to_vec();
        empty.extend_from_slice(&0u32.to_le_bytes());
        let e = message(LoopPlan::decode(&empty).unwrap_err());
        assert!(
            e.contains("a version 14 plan that offers no tool from a later user turn")
                && e.contains("later_tools=0"),
            "{e}"
        );
        // A version 14 header on version 13 bytes with no turn policy.
        let mut p = parts();
        p.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let thirteen = LoopPlan::new(p).unwrap().encode();
        let mut no_turns = thirteen.clone();
        no_turns[12] = 14;
        no_turns.extend_from_slice(&bytes[bytes.len() - tail..]);
        let e = message(LoopPlan::decode(&no_turns).unwrap_err());
        assert!(
            e.contains("a plan that offers a tool from a later user turn and has no turn policy"),
            "{e}"
        );
        // A count past the bound is refused before anything is read.
        let mut many = bytes[..bytes.len() - tail].to_vec();
        many.extend_from_slice(&(MAX_TOOLS as u32 + 1).to_le_bytes());
        assert!(LoopPlan::decode(&many).is_err());
    }

    /// Each rule of later tools is checked and named.
    #[test]
    fn the_rules_of_later_tools_are_checked_and_named() {
        type Change = fn(&mut LoopPlanParts);
        fn later(p: &mut LoopPlanParts) -> &mut Vec<LaterTool> {
            &mut p.policy.turns.as_mut().unwrap().later_tools
        }
        let cases: [(&str, Change); 9] = [
            ("needs a prefix-stable history", |p| {
                p.policy.prefix_stable = false;
                p.policy.turns.as_mut().unwrap().text_yields = false;
                p.tools.push(ToolDecl {
                    offer: offer("yield_turn", Vec::new()),
                    target: ToolTarget::Yield,
                });
            }),
            (
                "not strictly ascending by name, or one is named twice",
                |p| {
                    later(p).push(LaterTool {
                        name: b"plain".to_vec(),
                        from_turn: 2,
                    })
                },
            ),
            (
                "not strictly ascending by name, or one is named twice",
                |p| {
                    later(p).push(LaterTool {
                        name: b"remote".to_vec(),
                        from_turn: 2,
                    })
                },
            ),
            ("is not a tool the plan declares", |p| {
                later(p)[0].name = b"nothing".to_vec()
            }),
            ("is one of the loop's own tools", |p| {
                later(p)[0].name = b"finish".to_vec()
            }),
            ("outside 2 ..= 1024", |p| later(p)[0].from_turn = 1),
            ("outside 2 ..= 1024", |p| later(p)[0].from_turn = 0),
            ("a user turn the plan does not list", |p| {
                later(p)[0].from_turn = 4
            }),
            ("", |p| {
                later(p).push(LaterTool {
                    name: b"run".to_vec(),
                    from_turn: 2,
                })
            }),
        ];
        for (want, change) in cases {
            let mut p = later_parts();
            change(&mut p);
            match LoopPlan::new(p) {
                Ok(_) => assert!(want.is_empty(), "{want}: accepted"),
                Err(e) => {
                    let e = message(e);
                    assert!(!want.is_empty() && e.contains(want), "{want}: {e}");
                }
            }
        }
        // Past the bound of the port source.
        let mut port = later_parts();
        port.policy.turns.as_mut().unwrap().source = TurnSource::Port {
            name: b"next_turn".to_vec(),
        };
        later(&mut port)[0].from_turn = 1025;
        let e = message(LoopPlan::new(port).unwrap_err());
        assert!(e.contains("outside 2 ..= 1024"), "{e}");
    }

    /// The refusal of a call to a tool not yet offered round trips, and one
    /// that names turn 0 or 1 is refused.
    #[test]
    fn a_not_yet_offered_refusal_round_trips_and_names_a_turn_from_2() {
        for from_turn in [2, 3, 1024] {
            let refusal = CallRefusal::NotYetOffered { from_turn };
            let mut bytes = Vec::new();
            put_reason(&mut bytes, &refusal);
            assert_eq!(bytes[0], 0x16);
            let mut r = Reader::new(&bytes, 0);
            assert_eq!(read_reason(&mut r).unwrap(), refusal);
        }
        for from_turn in [0u32, 1] {
            let mut bytes = vec![0x16];
            bytes.extend_from_slice(&from_turn.to_le_bytes());
            let mut r = Reader::new(&bytes, 0);
            let e = message(read_reason(&mut r).unwrap_err());
            assert!(
                e.contains("names a tool offered from user turn 0 or 1"),
                "{e}"
            );
        }
    }

    // ------------------------------------------ typed parameters (HAR-OFFER)

    /// FNV-1a 64 of `bytes`: a pin of bytes written before packet HAR-OFFER,
    /// not a digest anything trusts.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |x, b| {
            (x ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// The encodings of this module's fixtures as the build before packet
    /// HAR-OFFER wrote them (`om-ir` at `377eb51`, printed by a test run
    /// there on 2026-12-20): a plan, request or reply with no typed
    /// parameter and no structured value keeps its bytes.
    #[test]
    fn records_without_typed_parameters_keep_the_bytes_of_the_build_before() {
        let plans: [(&str, LoopPlanParts, usize, u64); 7] = [
            ("parts", parts(), 690, 0x97120788a9dac321),
            ("archive", archive_parts(), 821, 0x4d089970bf9018b3),
            ("policy", policy_parts(), 1249, 0x53faecfd3d33a348),
            ("reset", reset_parts(), 916, 0x33b92959bc743001),
            ("work", work_parts(), 1184, 0x79fca6e291252055),
            ("code", code_parts(), 1401, 0x1d99f47bf4488cfb),
            ("text_yield", text_yield_parts(), 723, 0xd8c6d3df8452325b),
        ];
        for (name, p, len, pin) in plans {
            let bytes = LoopPlan::new(p).unwrap().encode();
            assert_eq!((bytes.len(), fnv(&bytes)), (len, pin), "{name}");
        }
        let bytes = request().encode().unwrap();
        assert_eq!((bytes.len(), fnv(&bytes)), (258, 0xda2f056ebf04b1d6));
        let bytes = reply().encode().unwrap();
        assert_eq!((bytes.len(), fnv(&bytes)), (220, 0xdb8a8c8a00eecbe8));
    }

    fn typed_param(name: &str, ty: ParamType) -> ParamDecl {
        param(name, ty, false)
    }

    /// Every typed parameter type once, with a default and a format.
    fn typed_params() -> Vec<ParamDecl> {
        let point = ParamType::Object {
            props: vec![
                param(
                    "x",
                    ParamType::Number {
                        min: Some(b"-1e3".to_vec()),
                        max: Some(b"1000.0".to_vec()),
                    },
                    true,
                ),
                ParamDecl {
                    default: Some(ArgValue::Num(b"0.5".to_vec())),
                    ..param(
                        "y",
                        ParamType::Number {
                            min: None,
                            max: None,
                        },
                        false,
                    )
                },
            ],
        };
        vec![
            ParamDecl {
                default: Some(ArgValue::Str(b"km".to_vec())),
                ..typed_param(
                    "a_unit",
                    ParamType::StrEnum {
                        values: vec![b"km".to_vec(), b"mi".to_vec()],
                    },
                )
            },
            typed_param(
                "b_level",
                ParamType::IntEnum {
                    values: vec![3, -1],
                },
            ),
            ParamDecl {
                format: Some(b"date-time".to_vec()),
                ..typed_param("c_when", ParamType::Str { max_bytes: 40 })
            },
            typed_param("d_meta", ParamType::UncheckedObject),
            ParamDecl {
                default: Some(ArgValue::List(vec![])),
                ..typed_param(
                    "e_points",
                    ParamType::Array {
                        items: Box::new(point),
                        items_description: b"a point".to_vec(),
                        min_items: 0,
                        max_items: 8,
                    },
                )
            },
            typed_param(
                "f_ratio",
                ParamType::Number {
                    min: Some(b"0".to_vec()),
                    max: None,
                },
            ),
        ]
    }

    fn with_typed(mut p: LoopPlanParts) -> LoopPlanParts {
        p.tools[1].offer.params = typed_params();
        p
    }

    #[test]
    fn a_typed_plan_is_version_13_round_trips_and_has_one_form() {
        for (name, p) in [
            ("parts", parts()),
            ("archive", archive_parts()),
            ("policy", policy_parts()),
            ("reset", reset_parts()),
            ("work", work_parts()),
            ("code", code_parts()),
            ("text_yield", text_yield_parts()),
        ] {
            let plan = LoopPlan::new(with_typed(p)).unwrap();
            let bytes = plan.encode();
            assert_eq!(&bytes[12..14], &[13, 0], "{name}");
            let back = LoopPlan::decode(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(back, plan, "{name}");
            assert_eq!(back.encode(), bytes, "{name}");
        }
        let mut verified = with_typed(archive_parts());
        verified.verifier = Some(FinishVerifier {
            name: b"engineering".to_vec(),
        });
        let plan = LoopPlan::new(verified).unwrap();
        assert_eq!(LoopPlan::decode(&plan.encode()).unwrap(), plan);
    }

    #[test]
    fn a_format_alone_makes_a_plan_version_13_and_is_kept() {
        let mut p = parts();
        p.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let bytes = LoopPlan::new(p.clone()).unwrap().encode();
        assert_eq!(&bytes[12..14], &[13, 0]);
        assert_eq!(LoopPlan::decode(&bytes).unwrap().parts(), &p);
    }

    #[test]
    fn a_typed_plan_that_is_cut_or_flipped_is_refused_or_has_one_form() {
        let bytes = LoopPlan::new(with_typed(parts())).unwrap().encode();
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
    }

    #[test]
    fn a_typed_type_under_an_older_version_and_version_13_without_one_are_refused() {
        // An older plan whose string tag is turned into a number tag.
        let mut p = parts();
        p.tools[0].offer.params[0].description = b"MARK".to_vec();
        let old = LoopPlan::new(p.clone()).unwrap().encode();
        let at = old.windows(7).position(|w| w == b"summary").unwrap() + 7;
        assert_eq!(old[at], 0x01);
        for tag in 0x04..=0x09 {
            let mut bad = old.clone();
            bad[at] = tag;
            let e = message(LoopPlan::decode(&bad).unwrap_err());
            assert!(
                e.contains(
                    "a parameter type of plan version 13 in a plan or request of an older version"
                ) && e.contains(&format!("offset={at}")),
                "{tag}: {e}"
            );
        }
        // Version 13 bytes whose only typed thing, a default, is taken out.
        p.tools[0].offer.params[0].default = Some(ArgValue::Str(Vec::new()));
        let typed = LoopPlan::new(p).unwrap().encode();
        assert_eq!(&typed[12..14], &[13, 0]);
        let mark = b"MARK\x00\x02\x01\x00\x00\x00\x00\x01".as_slice();
        let at = typed.windows(mark.len()).position(|w| w == mark).unwrap();
        let mut stripped = typed[..at].to_vec();
        stripped.extend_from_slice(b"MARK\x00\x01\x01");
        stripped.extend_from_slice(&typed[at + mark.len()..]);
        let e = message(LoopPlan::decode(&stripped).unwrap_err());
        assert!(
            e.contains("a version 13 plan that declares no typed parameter"),
            "{e}"
        );
    }

    #[test]
    fn the_rules_of_typed_parameters_are_checked_and_named() {
        type Change = fn(&mut Vec<ParamDecl>);
        let cases: [(&str, Change); 22] = [
            ("number bound is not a JSON number", |ps| {
                ps[5].ty = ParamType::Number {
                    min: Some(b"1.".to_vec()),
                    max: None,
                }
            }),
            ("number bound is not a JSON number", |ps| {
                ps[5].ty = ParamType::Number {
                    min: None,
                    max: Some(b"1e1000000".to_vec()),
                }
            }),
            ("minimum is above its maximum", |ps| {
                ps[5].ty = ParamType::Number {
                    min: Some(b"2".to_vec()),
                    max: Some(b"1.99".to_vec()),
                }
            }),
            ("value count is outside 1 ..= 256", |ps| {
                ps[1].ty = ParamType::IntEnum { values: vec![] }
            }),
            ("value count is outside 1 ..= 256", |ps| {
                ps[0].ty = ParamType::StrEnum {
                    values: (0..257).map(|i| i.to_string().into_bytes()).collect(),
                };
                ps[0].default = None;
            }),
            ("lists one value twice", |ps| {
                ps[1].ty = ParamType::IntEnum { values: vec![1, 1] }
            }),
            ("lists one value twice", |ps| {
                ps[0].ty = ParamType::StrEnum {
                    values: vec![b"km".to_vec(), b"km".to_vec()],
                }
            }),
            ("enum value is longer than 1024 bytes or not UTF-8", |ps| {
                ps[0].ty = ParamType::StrEnum {
                    values: vec![b"km".to_vec(), vec![0xff]],
                }
            }),
            ("enum value is longer than 1024 bytes or not UTF-8", |ps| {
                ps[0].ty = ParamType::StrEnum {
                    values: vec![b"km".to_vec(), vec![b'a'; 1025]],
                }
            }),
            ("item bounds", |ps| {
                if let ParamType::Array { max_items, .. } = &mut ps[4].ty {
                    *max_items = 0;
                }
            }),
            ("item bounds", |ps| {
                if let ParamType::Array { max_items, .. } = &mut ps[4].ty {
                    *max_items = MAX_ARRAY_ITEMS + 1;
                }
            }),
            ("item bounds", |ps| {
                if let ParamType::Array { min_items, .. } = &mut ps[4].ty {
                    *min_items = 9;
                }
            }),
            ("item description is too long or not UTF-8", |ps| {
                if let ParamType::Array {
                    items_description, ..
                } = &mut ps[4].ty
                {
                    *items_description = vec![0xc3];
                }
            }),
            ("nest arrays and objects deeper than 5", |ps| {
                let mut ty = ParamType::UncheckedObject;
                for _ in 0..MAX_PARAM_NESTING {
                    ty = ParamType::Array {
                        items: Box::new(ty),
                        items_description: Vec::new(),
                        min_items: 0,
                        max_items: 1,
                    };
                }
                ps[3].ty = ty;
            }),
            ("strictly ascending by name", |ps| {
                if let ParamType::Array { items, .. } = &mut ps[4].ty {
                    if let ParamType::Object { props } = items.as_mut() {
                        props.swap(0, 1);
                    }
                }
            }),
            ("path=\"e_points[].x\", lo=2, hi=1", |ps| {
                if let ParamType::Array { items, .. } = &mut ps[4].ty {
                    if let ParamType::Object { props } = items.as_mut() {
                        props[0].ty = ParamType::Int { lo: 2, hi: 1 };
                    }
                }
            }),
            ("a parameter that is not a string states a format", |ps| {
                ps[1].format = Some(b"int32".to_vec())
            }),
            ("a format is not 1 to 64 bytes", |ps| {
                ps[2].format = Some(b"date time".to_vec())
            }),
            ("default is not a value of its type", |ps| {
                ps[0].default = Some(ArgValue::Str(b"m".to_vec()))
            }),
            ("default is not a value of its type", |ps| {
                ps[2].default = Some(ArgValue::Null)
            }),
            ("default is not a value a plan can hold", |ps| {
                ps[3].default = Some(ArgValue::Map(vec![
                    (b"b".to_vec(), ArgValue::Null),
                    (b"a".to_vec(), ArgValue::Null),
                ]))
            }),
            ("default is not a value a plan can hold", |ps| {
                ps[5].default = Some(ArgValue::Num(b"01".to_vec()))
            }),
        ];
        for (want, change) in cases {
            let mut p = with_typed(parts());
            change(&mut p.tools[1].offer.params);
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        let mut p = parts();
        p.tools[2].offer.params = vec![param(
            "n",
            ParamType::Number {
                min: None,
                max: None,
            },
            true,
        )];
        let e = message(LoopPlan::new(p).unwrap_err());
        assert!(
            e.contains("a process tool has a parameter that is not a plain string"),
            "{e}"
        );
        let mut p = parts();
        p.tools[2].offer.params = vec![ParamDecl {
            default: Some(ArgValue::Str(b"x".to_vec())),
            ..param("s", ParamType::Str { max_bytes: 4 }, true)
        }];
        assert!(LoopPlan::new(p).is_err());
    }

    fn typed_request() -> ModelRequest {
        let mut r = request();
        r.tools = with_typed(parts())
            .tools
            .into_iter()
            .map(|t| t.offer)
            .collect();
        r
    }

    #[test]
    fn a_typed_request_is_version_2_and_has_one_form() {
        let r = typed_request();
        let bytes = r.encode().unwrap();
        assert_eq!(&bytes[15..17], &[2, 0]);
        assert_eq!(ModelRequest::decode(&bytes).unwrap(), r);
        hostile(&bytes, ModelRequest::decode, |r| r.encode().unwrap());
        let mut v3 = bytes.clone();
        v3[15] = 3;
        let e = message(ModelRequest::decode(&v3).unwrap_err());
        assert!(e.contains("version=3, supported=1,2"), "{e}");
        let plain = request().encode().unwrap();
        let mut v2 = plain.clone();
        v2[15] = 2;
        // The version 1 offers do not read as version 2 offers (each
        // parameter lacks its two option tags), or read as none typed.
        assert!(ModelRequest::decode(&v2).is_err());
    }

    fn typed_reply(reasoning: Option<Vec<u8>>) -> ModelReply {
        let mut r = reply();
        let CallArgs::Parsed { values, .. } = &mut r.calls[0].args else {
            unreachable!("the fixture's first call is parsed")
        };
        values.push((
            b"zzzzz".to_vec(),
            ArgValue::List(vec![
                ArgValue::Num(b"-1.5e3".to_vec()),
                ArgValue::Map(vec![
                    (b"a".to_vec(), ArgValue::List(vec![])),
                    (b"b".to_vec(), ArgValue::Str(b"s".to_vec())),
                ]),
            ]),
        ));
        r.reasoning = reasoning;
        r
    }

    #[test]
    fn a_reply_with_structured_values_is_version_3_with_its_reasoning_as_an_option() {
        for reasoning in [None, Some(b"thought".to_vec()), Some(Vec::new())] {
            let r = typed_reply(reasoning);
            let bytes = r.encode().unwrap();
            assert_eq!(&bytes[13..15], &[3, 0]);
            assert_eq!(ModelReply::decode(&bytes).unwrap(), r);
        }
        let bytes = typed_reply(Some(b"r".to_vec())).encode().unwrap();
        hostile(&bytes, ModelReply::decode, |r| r.encode().unwrap());
        // A version 1 reply cannot hold a structured tag.
        let plain = reply().encode().unwrap();
        let at = plain.windows(4).position(|w| w == b"zzzz").unwrap() + 4;
        assert_eq!(plain[at], 0x05);
        let mut bad = plain.clone();
        bad[at] = 0x06;
        let e = message(ModelReply::decode(&bad).unwrap_err());
        assert!(
            e.contains("argument value") && e.contains(&format!("offset={at}")),
            "{e}"
        );
        // Version 3 with no structured value is not one reply's bytes.
        let mut v3 = plain.clone();
        v3[13] = 3;
        v3.push(0x01);
        let e = message(ModelReply::decode(&v3).unwrap_err());
        assert!(
            e.contains("a version 3 reply that holds no number text"),
            "{e}"
        );
    }

    #[test]
    fn structured_values_hold_their_shape_rules() {
        let with = |value: ArgValue| {
            let mut r = reply();
            let CallArgs::Parsed { values, .. } = &mut r.calls[0].args else {
                unreachable!("the fixture's first call is parsed")
            };
            values.push((b"zzzzz".to_vec(), value));
            r
        };
        for (value, want) in [
            (ArgValue::Num(b"1.".to_vec()), "not JSON number grammar"),
            (ArgValue::Num(b"NaN".to_vec()), "not JSON number grammar"),
            (
                ArgValue::Map(vec![
                    (b"b".to_vec(), ArgValue::Null),
                    (b"a".to_vec(), ArgValue::Null),
                ]),
                "not strictly ascending",
            ),
            (
                ArgValue::Map(vec![
                    (b"a".to_vec(), ArgValue::Null),
                    (b"a".to_vec(), ArgValue::Null),
                ]),
                "not strictly ascending",
            ),
            (
                ArgValue::List(vec![ArgValue::Other(OtherKind::Array)]),
                "kind-only value",
            ),
        ] {
            let e = message(with(value).encode().unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        let mut deep = ArgValue::Null;
        for _ in 0..MAX_VALUE_DEPTH {
            deep = ArgValue::List(vec![deep]);
        }
        let r = with(deep.clone());
        assert_eq!(ModelReply::decode(&r.encode().unwrap()).unwrap(), r);
        let e = message(with(ArgValue::List(vec![deep])).encode().unwrap_err());
        assert!(e.contains("nested deeper than 64"), "{e}");
    }

    #[test]
    fn new_schema_reasons_round_trip_in_an_entry_and_keep_their_tags() {
        for (why, tag) in [
            (SchemaWhy::NotListed, 0x08u8),
            (SchemaWhy::TooFew, 0x09),
            (SchemaWhy::TooMany, 0x0a),
            (SchemaWhy::TooDeep, 0x0b),
            (SchemaWhy::NumberForm, 0x0c),
        ] {
            let refusal = CallRefusal::Schema { field: d(9), why };
            let mut out = Vec::new();
            put_reason(&mut out, &refusal);
            assert_eq!(*out.last().unwrap(), tag, "{why:?}");
        }
    }

    // ------------------------------------------ symbol pins (CODE-PIN)

    /// Packet CODE-PIN: the code parts whose resets pin symbols.
    fn pin_parts() -> LoopPlanParts {
        let mut p = code_parts();
        p.policy.graph.as_mut().unwrap().symbol_pins = true;
        p
    }

    /// A plan whose resets pin symbols is version 15: the version 14 layout
    /// with the later list as written (empty here), then the pin rule byte.
    /// It round trips and resists damage; the same parts with the switch
    /// off are the version 10 plan of before, byte for byte, and a later
    /// tool beside it is carried in the same list.
    #[test]
    fn a_plan_whose_resets_pin_symbols_is_version_15_and_round_trips() {
        let p = pin_parts();
        let plan = LoopPlan::new(p.clone()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[15, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert!(back.parts().policy.graph.unwrap().symbol_pins);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // Switched off: version 10, the bytes of before.
        let ten = LoopPlan::new(code_parts()).unwrap().encode();
        assert_eq!(&ten[12..14], &[10, 0]);
        // Version 15 is the version 13 encoding of the same parts (every
        // parameter as `param13` and the typed tail), an empty later list
        // and the rule byte.
        let mut typed = code_parts();
        typed.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let thirteen = LoopPlan::new(typed.clone()).unwrap().encode();
        assert_eq!(&thirteen[12..14], &[13, 0]);
        let mut typed_pins = typed.clone();
        typed_pins.policy.graph.as_mut().unwrap().symbol_pins = true;
        let fifteen = LoopPlan::new(typed_pins).unwrap().encode();
        let mut expected = thirteen.clone();
        expected[12] = 15;
        expected.extend_from_slice(&0u32.to_le_bytes());
        expected.push(PIN_RULE_SYMBOLS);
        assert_eq!(fifteen, expected);
        // An unknown rule byte is refused by name.
        let mut bad = bytes.clone();
        *bad.last_mut().unwrap() = 0x03;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("pin rule"), "{e}");
    }

    /// The version 15 forms that cannot be a plan whose resets pin symbols
    /// are refused by name: no graph policy in the bytes, and symbol pins
    /// without a code policy.
    #[test]
    fn a_version_15_plan_without_a_graph_or_a_code_policy_is_refused() {
        // A version 15 header on version 13 bytes with no graph policy.
        let mut p = parts();
        p.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let mut no_graph = LoopPlan::new(p).unwrap().encode();
        no_graph[12] = 15;
        no_graph.extend_from_slice(&0u32.to_le_bytes());
        no_graph.push(PIN_RULE_SYMBOLS);
        let e = message(LoopPlan::decode(&no_graph).unwrap_err());
        assert!(e.contains("a version 15 plan with no graph policy"), "{e}");
        // A graph without the code graph: nothing was read as a symbol.
        let mut q = work_parts();
        q.policy.graph.as_mut().unwrap().symbol_pins = true;
        let e = message(LoopPlan::new(q).unwrap_err());
        assert!(
            e.contains("symbol pins need a code policy") && e.contains("code=none"),
            "{e}"
        );
    }

    /// A pinned handed entry is tag 0x0d, the fields of 0x0a then one pin
    /// for each handed key; an entry without pins keeps tag 0x0a and its
    /// bytes. Every rule of a pin is refused by name.
    #[test]
    fn a_pinned_handed_entry_round_trips_and_breaks_no_rule_unnamed() {
        let plain = entry(EntryKind::Handed(handed_body())).encode();
        let pinned = entry(EntryKind::Handed(pinned_body())).encode();
        let kind_at = 13 + 2 + 32 + 8;
        assert_eq!((plain[kind_at], pinned[kind_at]), (0x0a, 0x0d));
        // The fields of 0x0a, then the pins.
        assert_eq!(pinned[..kind_at], plain[..kind_at]);
        assert_eq!(pinned[kind_at + 1..plain.len()], plain[kind_at + 1..]);
        let back = LoopEntryBody::decode(&pinned, 0).unwrap();
        assert_eq!(back, entry(EntryKind::Handed(pinned_body())));
        type Change = fn(&mut HandedBody);
        fn first(b: &mut HandedBody) -> &mut FilePin {
            &mut b.pins.as_mut().unwrap()[0]
        }
        fn symbols(b: &mut HandedBody) -> &mut Vec<SymbolPin> {
            match &mut first(b).rule {
                PinRule::Symbols(s) => s,
                PinRule::Whole(_) => unreachable!(),
            }
        }
        let cases: [(&str, Change); 9] = [
            ("a symbol pin names no symbol", |b| symbols(b).clear()),
            ("a pinned symbol's span is empty", |b| {
                symbols(b)[0].end = symbols(b)[0].start
            }),
            ("not after the one before it", |b| symbols(b)[1].start = 59),
            ("not after the one before it", |b| symbols(b).reverse()),
            ("a symbol pin that is not smaller than the whole pin", |b| {
                first(b).whole_bytes = 200
            }),
            (
                "a whole pin whose pinned bytes are not its whole bytes",
                |b| b.pins.as_mut().unwrap()[1].whole_bytes = 101,
            ),
            ("do not add up to its file bytes", |b| b.file_bytes = 299),
            // One pin for each handed key: one fewer ends the entry early.
            ("field=whole pin bytes", |b| {
                b.pins.as_mut().unwrap().pop();
            }),
            // One more is bytes after the entry.
            ("bytes follow the end of the loop entry", |b| {
                b.pins.as_mut().unwrap().push(FilePin {
                    whole_bytes: 5,
                    pinned_bytes: 5,
                    rule: PinRule::Whole(WholeWhy::Stale),
                })
            }),
        ];
        for (want, change) in cases {
            let mut body = pinned_body();
            change(&mut body);
            let bytes = entry(EntryKind::Handed(body)).encode();
            match LoopEntryBody::decode(&bytes, 0) {
                Err(e) => {
                    let e = message(e);
                    assert!(e.contains(want), "{want}: {e}");
                }
                Ok(v) => panic!("{want}: decoded {v:?}"),
            }
        }
        // Each reason of a whole pin keeps its byte.
        for (why, tag) in [
            (WholeWhy::NoSymbolRead, 1u8),
            (WholeWhy::FileLevelOnly, 2),
            (WholeWhy::Stale, 3),
            (WholeWhy::NoSaving, 4),
        ] {
            let mut body = pinned_body();
            body.pins.as_mut().unwrap()[1].rule = PinRule::Whole(why);
            let bytes = entry(EntryKind::Handed(body.clone())).encode();
            assert_eq!(*bytes.last().unwrap(), tag, "{why:?}");
            assert_eq!(
                LoopEntryBody::decode(&bytes, 0).unwrap(),
                entry(EntryKind::Handed(body))
            );
        }
        // More symbols than a pin may hold is refused before they are read.
        let mut many = pinned.clone();
        let count_at = plain.len() + 8 + 8 + 1;
        many[count_at..count_at + 4].copy_from_slice(&(MAX_SLICE_SYMBOLS as u32 + 1).to_le_bytes());
        let e = message(LoopEntryBody::decode(&many, 0).unwrap_err());
        assert!(e.contains("more than a pin may hold"), "{e}");
    }

    // ------------------------------------------ the library (LIB-PORT)

    fn library_policy() -> LibraryPolicy {
        LibraryPolicy {
            library: d(0x51),
            host: b"127.0.0.1:6333".to_vec(),
            max_hits: 8,
            max_shown_bytes: 4096,
        }
    }

    /// `p` with a library policy and its one tool.
    fn with_library(mut p: LoopPlanParts) -> LoopPlanParts {
        p.tools.push(ToolDecl {
            offer: offer("library_query", vec![short("query", 4096)]),
            target: ToolTarget::LibraryQuery,
        });
        p.policy.library = Some(library_policy());
        p
    }

    /// Packet LIB-PORT: a plan with a library policy is version 16 (the
    /// version 15 layout, the pin rule either way, then the library). It
    /// round trips and resists damage beside every other policy, and the
    /// library's host and bounds are part of the plan's bytes.
    #[test]
    fn a_plan_with_a_library_is_version_16_round_trips_and_resists_damage() {
        for (name, base, pins) in [
            ("parts", parts(), false),
            ("policy", policy_parts(), false),
            ("code", code_parts(), false),
            ("pins", pin_parts(), true),
            ("later", later_parts(), false),
        ] {
            let p = with_library(base);
            let plan = LoopPlan::new(p.clone()).unwrap();
            let bytes = plan.encode();
            assert_eq!(&bytes[12..14], &[16, 0], "{name}");
            let back = LoopPlan::decode(&bytes).unwrap();
            assert_eq!(back, plan, "{name}");
            assert_eq!(back.parts().policy.library, Some(library_policy()));
            assert_eq!(
                back.parts().policy.graph.is_some_and(|g| g.symbol_pins),
                pins,
                "{name}"
            );
            assert_eq!(back.encode(), bytes, "{name}");
            // The tail is the pin rule byte and the library production.
            let tail = 32 + 4 + 14 + 4 + 4;
            assert_eq!(
                bytes[bytes.len() - tail - 1],
                if pins { 0x02 } else { 0x01 },
                "{name}"
            );
            let mut expect = Vec::new();
            expect.extend_from_slice(&d(0x51).0);
            expect.extend_from_slice(&14u32.to_le_bytes());
            expect.extend_from_slice(b"127.0.0.1:6333");
            expect.extend_from_slice(&8u32.to_le_bytes());
            expect.extend_from_slice(&4096u32.to_le_bytes());
            assert_eq!(&bytes[bytes.len() - tail..], &expect[..], "{name}");
        }
        let bytes = LoopPlan::new(with_library(parts())).unwrap().encode();
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        let pinned = LoopPlan::new(with_library(pin_parts())).unwrap().encode();
        hostile(&pinned, LoopPlan::decode, LoopPlan::encode);
        // Another host, another hit bound or another byte bound is another
        // plan.
        let mut other = with_library(parts());
        other.policy.library.as_mut().unwrap().host = b"127.0.0.1:6334".to_vec();
        assert_ne!(LoopPlan::new(other).unwrap().encode(), bytes);
        let mut other = with_library(parts());
        other.policy.library.as_mut().unwrap().max_hits = 9;
        assert_ne!(LoopPlan::new(other).unwrap().encode(), bytes);
        let mut other = with_library(parts());
        other.policy.library.as_mut().unwrap().max_shown_bytes = 4097;
        assert_ne!(LoopPlan::new(other).unwrap().encode(), bytes);
    }

    /// The version 14 and 15 encodings of this module's fixtures as the
    /// build before packet LIB-PORT wrote them (`om-ir` at `85bb24f`,
    /// printed by a test run there on 2026-12-21): a plan with no library
    /// keeps its bytes. The versions 1 to 13 are held by the two pin tests
    /// above, which this packet leaves as they were.
    #[test]
    fn plans_without_a_library_keep_the_bytes_of_the_build_before() {
        let mut typed_pins = pin_parts();
        typed_pins.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let plans: [(&str, LoopPlanParts, u8, usize, u64); 3] = [
            ("later", later_parts(), 14, 759, 0x4528feb95083f808),
            ("pins", pin_parts(), 15, 1446, 0x27dde3809274b8ce),
            ("typed_pins", typed_pins, 15, 1459, 0x275fdfb8dce9aa76),
        ];
        for (name, p, version, len, pin) in plans {
            let bytes = LoopPlan::new(p).unwrap().encode();
            assert_eq!(
                (bytes[12], bytes.len(), fnv(&bytes)),
                (version, len, pin),
                "{name}"
            );
        }
    }

    /// The version 16 forms that are not one plan's bytes, and the rules of
    /// a library policy, are refused by name.
    #[test]
    fn the_rules_of_a_library_policy_are_checked_and_named() {
        let bytes = LoopPlan::new(with_library(parts())).unwrap().encode();
        let tail = 32 + 4 + 14 + 4 + 4;
        // An unknown pin rule byte.
        let mut bad = bytes.clone();
        let at = bad.len() - tail - 1;
        bad[at] = 0x03;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("pin rule"), "{e}");
        // Symbol pins in the bytes with no graph policy.
        bad[at] = 0x02;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(
            e.contains("a version 16 plan whose resets pin symbols and that has no graph policy"),
            "{e}"
        );
        // A version 16 header on a plan with no library is cut short; a
        // version 15 header on a library plan leaves bytes over.
        let mut lied = LoopPlan::new(pin_parts()).unwrap().encode();
        lied[12] = 16;
        assert!(LoopPlan::decode(&lied).is_err());
        let mut lied = LoopPlan::new(with_library(pin_parts())).unwrap().encode();
        lied[12] = 15;
        assert!(LoopPlan::decode(&lied).is_err());
        // The tool without the policy, the policy without the tool, and
        // two tools.
        let mut p = with_library(parts());
        p.policy.library = None;
        let e = message(LoopPlan::new(p).unwrap_err());
        assert!(
            e.contains("declares exactly one library query tool")
                && e.contains("library_query_tools=1, library=false"),
            "{e}"
        );
        let mut p = with_library(parts());
        p.tools.pop();
        let e = message(LoopPlan::new(p).unwrap_err());
        assert!(e.contains("library_query_tools=0, library=true"), "{e}");
        let mut p = with_library(parts());
        p.tools.push(ToolDecl {
            offer: offer("library_again", vec![short("query", 4096)]),
            target: ToolTarget::LibraryQuery,
        });
        let e = message(LoopPlan::new(p).unwrap_err());
        assert!(e.contains("library_query_tools=2, library=true"), "{e}");
        // The tool's one parameter.
        for params in [
            vec![short("text", 4096)],
            vec![short("query", 4097)],
            vec![param("query", ParamType::Str { max_bytes: 64 }, false)],
            vec![short("k", 8), short("query", 64)],
            vec![],
        ] {
            let mut p = with_library(parts());
            p.tools.last_mut().unwrap().offer.params = params;
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(
                e.contains("the library query tool takes exactly one required string"),
                "{e}"
            );
        }
        // The policy's fields, each at its edges.
        type Change = fn(&mut LibraryPolicy);
        let bad: [(&str, Change); 9] = [
            ("all-zero library identity", |l| l.library = Digest32::ZERO),
            ("host is not 1 to 300 bytes", |l| l.host.clear()),
            ("host is not 1 to 300 bytes", |l| l.host = vec![b'a'; 301]),
            ("host is not 1 to 300 bytes", |l| {
                l.host = b"host name".to_vec()
            }),
            ("host is not 1 to 300 bytes", |l| {
                l.host = b"h/path".to_vec()
            }),
            ("hit bound is outside 1 ..= 64", |l| l.max_hits = 0),
            ("hit bound is outside 1 ..= 64", |l| l.max_hits = 65),
            ("shown text bound is outside", |l| l.max_shown_bytes = 255),
            ("shown text bound is outside", |l| {
                l.max_shown_bytes = 262_145
            }),
        ];
        for (want, change) in bad {
            let mut p = with_library(parts());
            change(p.policy.library.as_mut().unwrap());
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        let good: [Change; 6] = [
            |l| l.host = vec![b'a'; 300],
            |l| l.host = b"[::1]:6333".to_vec(),
            |l| l.max_hits = 1,
            |l| l.max_hits = 64,
            |l| l.max_shown_bytes = 256,
            |l| l.max_shown_bytes = 262_144,
        ];
        for change in good {
            let mut p = with_library(parts());
            change(p.policy.library.as_mut().unwrap());
            let plan = LoopPlan::new(p).unwrap();
            assert_eq!(LoopPlan::decode(&plan.encode()).unwrap(), plan);
        }
        // The library tool is one of the loop's own: it cannot come later.
        let mut p = with_library(later_parts());
        let turns = p.policy.turns.as_mut().unwrap();
        turns.later_tools = vec![LaterTool {
            name: b"library_query".to_vec(),
            from_turn: 2,
        }];
        let e = message(LoopPlan::new(p).unwrap_err());
        assert!(e.contains("one of the loop's own tools"), "{e}");
    }

    /// Packet HAR-SUITE-TOOLS: `p`, which has a text-yield turn policy,
    /// with its finish tool taken out and the turn policy saying so.
    fn without_finish(mut p: LoopPlanParts) -> LoopPlanParts {
        p.tools.retain(|t| !matches!(t.target, ToolTarget::Finish));
        p.policy.turns.as_mut().unwrap().no_finish = true;
        p
    }

    /// The version 16 encodings of this module's fixtures as the build
    /// before packet HAR-SUITE-TOOLS wrote them (`om-ir` at `d84bbc5`,
    /// printed by a test run there on 2026-12-21): a plan with a finish
    /// tool keeps its bytes. Versions 1 to 15 are held by the pin tests
    /// above, which this packet leaves as they were.
    #[test]
    fn plans_with_a_finish_tool_keep_the_bytes_of_the_build_before() {
        let plans: [(&str, LoopPlanParts, usize, u64); 6] = [
            ("parts", parts(), 844, 0x621aca7e2421adb7),
            ("policy", policy_parts(), 1419, 0x9447da44eccf9ac8),
            ("code", code_parts(), 1568, 0x90dce5892390639e),
            ("pins", pin_parts(), 1568, 0xeb5684aeb53bc6f3),
            ("later", later_parts(), 882, 0xd52fa7b79d969c5d),
            ("text_yield", text_yield_parts(), 859, 0x0e7a72d50a92426c),
        ];
        for (name, p, len, pin) in plans {
            let bytes = LoopPlan::new(with_library(p)).unwrap().encode();
            assert_eq!(
                (bytes[12], bytes.len(), fnv(&bytes)),
                (16, len, pin),
                "{name}"
            );
        }
    }

    /// Packet HAR-SUITE-TOOLS: a plan with no finish tool is version 17:
    /// the version 16 layout with the library as an option, then the
    /// session end. It round trips and resists damage beside a later tool,
    /// a library and symbol pins, and it is the same parts' older encoding
    /// with those bytes in place of the finish tool's.
    #[test]
    fn a_plan_with_no_finish_tool_is_version_17_round_trips_and_resists_damage() {
        let p = without_finish(text_yield_parts());
        let plan = LoopPlan::new(p.clone()).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[17, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        let turns = back.parts().policy.turns.as_ref().unwrap();
        assert!(turns.no_finish && turns.text_yields);
        assert!(back.tool(b"finish").is_none());
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // No request offers a finish: the offers are the declared tools.
        let names: Vec<Vec<u8>> = plan.offers_at(1).into_iter().map(|o| o.name).collect();
        assert_eq!(
            names,
            vec![b"remote".to_vec(), b"run".to_vec(), b"plain".to_vec()]
        );
        // The tail: an empty later list, the whole-file pin rule, no
        // library, the session end.
        assert!(
            bytes.ends_with(&[0, 0, 0, 0, 0x01, 0x01, 0x02]),
            "{bytes:?}"
        );
        // The bytes are the version 14 encoding of the same tools and
        // policy with a later tool (the typed layout, then the later
        // list), then the three bytes; the turn policy's flag is nowhere
        // else in them.
        let mut later = p.clone();
        later.policy.turns.as_mut().unwrap().later_tools = vec![LaterTool {
            name: b"remote".to_vec(),
            from_turn: 2,
        }];
        let seventeen = LoopPlan::new(later.clone()).unwrap().encode();
        assert_eq!(&seventeen[12..14], &[17, 0]);
        let mut with_finish = later.clone();
        with_finish.policy.turns.as_mut().unwrap().no_finish = false;
        with_finish.tools.insert(0, parts().tools[0].clone());
        let fourteen = LoopPlan::new(with_finish).unwrap().encode();
        assert_eq!(&fourteen[12..14], &[14, 0]);
        // The finish declaration: name, description, one parameter, target.
        let mut finish_decl = Vec::new();
        put_tool_decl(&mut finish_decl, &parts().tools[0], true);
        let at = 14 + 4 + 6 + 4 + 4 + 4;
        assert_eq!(&fourteen[at..at + finish_decl.len()], &finish_decl[..]);
        let mut expected = fourteen[..at].to_vec();
        expected.extend_from_slice(&fourteen[at + finish_decl.len()..]);
        expected[12] = 17;
        expected[at - 4..at].copy_from_slice(&3u32.to_le_bytes());
        expected.extend_from_slice(&[0x01, 0x01, 0x02]);
        assert_eq!(seventeen, expected);
        let back = LoopPlan::decode(&seventeen).unwrap();
        assert_eq!(
            back.parts()
                .policy
                .turns
                .as_ref()
                .unwrap()
                .later_tools
                .len(),
            1
        );
        assert_eq!(back.encode(), seventeen);
        hostile(&seventeen, LoopPlan::decode, LoopPlan::encode);

        // Beside a library: the library behind its tag, then the end.
        let lib = with_library(p.clone());
        let lib_plan = LoopPlan::new(lib).unwrap();
        let lib_bytes = lib_plan.encode();
        assert_eq!(&lib_bytes[12..14], &[17, 0]);
        let tail = 32 + 4 + 14 + 4 + 4;
        assert_eq!(lib_bytes[lib_bytes.len() - 1], 0x02);
        assert_eq!(
            &lib_bytes[lib_bytes.len() - tail - 3..lib_bytes.len() - tail - 1],
            &[0x01, 0x02]
        );
        let back = LoopPlan::decode(&lib_bytes).unwrap();
        assert_eq!(back, lib_plan);
        assert_eq!(back.parts().policy.library, Some(library_policy()));
        assert_eq!(back.encode(), lib_bytes);
        hostile(&lib_bytes, LoopPlan::decode, LoopPlan::encode);

        // Beside symbol pins: the pin rule byte says so and is read back.
        let mut pinned = pin_parts();
        pinned.policy.turns = text_yield_parts().policy.turns;
        let pinned = without_finish(pinned);
        let pin_plan = LoopPlan::new(pinned).unwrap();
        let pin_bytes = pin_plan.encode();
        assert_eq!(&pin_bytes[12..14], &[17, 0]);
        assert!(pin_bytes.ends_with(&[0x02, 0x01, 0x02]));
        let back = LoopPlan::decode(&pin_bytes).unwrap();
        assert_eq!(back, pin_plan);
        assert!(back.parts().policy.graph.unwrap().symbol_pins);
        assert_eq!(back.encode(), pin_bytes);
        // The same plan with whole-file pins is another plan, read back so.
        let mut whole = pin_parts();
        whole.policy.graph.as_mut().unwrap().symbol_pins = false;
        whole.policy.turns = text_yield_parts().policy.turns;
        let whole_plan = LoopPlan::new(without_finish(whole)).unwrap();
        let whole_bytes = whole_plan.encode();
        assert!(whole_bytes.ends_with(&[0x01, 0x01, 0x02]));
        let back = LoopPlan::decode(&whole_bytes).unwrap();
        assert!(!back.parts().policy.graph.unwrap().symbol_pins);
        assert_eq!(back, whole_plan);
    }

    /// Packet HAR-SUITE-TOOLS: the version 17 forms that are not one
    /// plan's bytes are refused by name.
    #[test]
    fn version_17_bytes_that_break_its_one_form_are_refused_by_name() {
        let bytes = LoopPlan::new(without_finish(text_yield_parts()))
            .unwrap()
            .encode();
        let n = bytes.len();
        // The session end byte is closed.
        for other in [0x00, 0x01, 0x03] {
            let mut bad = bytes.clone();
            bad[n - 1] = other;
            let e = message(LoopPlan::decode(&bad).unwrap_err());
            assert!(e.contains("session end"), "{other}: {e}");
        }
        // So is the library tag.
        let mut bad = bytes.clone();
        bad[n - 2] = 0x03;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("plan library"), "{e}");
        // And the pin rule.
        let mut bad = bytes.clone();
        bad[n - 3] = 0x03;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("pin rule"), "{e}");
        // Symbol pins with no graph policy.
        let mut bad = bytes.clone();
        bad[n - 3] = 0x02;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(
            e.contains("a version 17 plan whose resets pin symbols and that has no graph policy"),
            "{e}"
        );
        // A version 17 tail on a plan that declares a finish tool: the
        // version says there is none.
        let mut typed = text_yield_parts();
        typed.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let thirteen = LoopPlan::new(typed).unwrap().encode();
        assert_eq!(&thirteen[12..14], &[13, 0]);
        let mut with_finish = thirteen.clone();
        with_finish[12] = 17;
        with_finish.extend_from_slice(&[0, 0, 0, 0, 0x01, 0x01, 0x02]);
        let e = message(LoopPlan::decode(&with_finish).unwrap_err());
        assert!(
            e.contains("a plan needs exactly one finish tool")
                && e.contains("finish_tools=1, no_finish=true"),
            "{e}"
        );
        // A version 17 tail on a plan with no turn policy.
        let mut typed = parts();
        typed.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let thirteen = LoopPlan::new(typed).unwrap().encode();
        let mut no_turns = thirteen.clone();
        no_turns[12] = 17;
        no_turns.extend_from_slice(&[0, 0, 0, 0, 0x01, 0x01, 0x02]);
        let e = message(LoopPlan::decode(&no_turns).unwrap_err());
        assert!(
            e.contains("a version 17 plan with no turn policy") && e.contains("turns=none"),
            "{e}"
        );
        // A later tool on a plan with no turn policy is named first.
        let mut later_no_turns = thirteen.clone();
        later_no_turns[12] = 17;
        later_no_turns.extend_from_slice(&1u32.to_le_bytes());
        later_no_turns.extend_from_slice(&6u32.to_le_bytes());
        later_no_turns.extend_from_slice(b"remote");
        later_no_turns.extend_from_slice(&2u32.to_le_bytes());
        later_no_turns.extend_from_slice(&[0x01, 0x01, 0x02]);
        let e = message(LoopPlan::decode(&later_no_turns).unwrap_err());
        assert!(
            e.contains("a plan that offers a tool from a later user turn and has no turn policy")
                && e.contains("later_tools=1, turns=none"),
            "{e}"
        );
        // An older version's bytes with the finish tool cut out are not a
        // plan: version 12 always declares one.
        let twelve = LoopPlan::new(text_yield_parts()).unwrap().encode();
        let mut finish_decl = Vec::new();
        put_tool_decl(&mut finish_decl, &parts().tools[0], false);
        let at = 14 + 4 + 6 + 4 + 4 + 4;
        assert_eq!(&twelve[at..at + finish_decl.len()], &finish_decl[..]);
        let mut cut = twelve[..at].to_vec();
        cut[at - 4..at].copy_from_slice(&3u32.to_le_bytes());
        cut.extend_from_slice(&twelve[at + finish_decl.len()..]);
        let e = message(LoopPlan::decode(&cut).unwrap_err());
        assert!(
            e.contains("a plan needs exactly one finish tool")
                && e.contains("finish_tools=0, no_finish=false"),
            "{e}"
        );
        // A version this build does not know is refused naming 17 among
        // the ones it does.
        // (Packet PLAN-1 made 26 a known version, so the unknown one is 27.)
        let mut unknown = bytes.clone();
        unknown[12] = 27;
        let e = message(LoopPlan::decode(&unknown).unwrap_err());
        assert!(e.contains("version=27") && e.contains(",16,17"), "{e}");
    }

    /// A plan with no finish tool and a live policy: version 17, or version
    /// 18 when the live policy reads before the end.
    fn wall_end_parts(read_before_end: bool) -> LoopPlanParts {
        let mut p = without_finish(text_yield_parts());
        p.policy.live = Some(LivePolicy {
            summary_grace_millis: 30_000,
            read_before_end,
        });
        p
    }

    /// Packet HAR-WALL-END: a plan whose live policy reads the run control
    /// before a model failure closes the run is version 18: the version 17
    /// encoding of the same parts without the reading, with the version 18
    /// and one byte more, the model end. It round trips and resists
    /// damage, alone and beside a later tool, a library and symbol pins.
    /// The version 17 plan keeps the bytes the build before this packet
    /// wrote (`om-ir` at `c6a974b`, printed by a test run there on
    /// 2026-12-21).
    #[test]
    fn a_plan_that_reads_before_the_end_is_version_18_round_trips_and_resists_damage() {
        let before = LoopPlan::new(wall_end_parts(false)).unwrap();
        let seventeen = before.encode();
        assert_eq!(&seventeen[12..14], &[17, 0]);
        assert_eq!(
            (seventeen.len(), fnv(&seventeen)),
            (PLAN_17_LEN, PLAN_17_FNV),
            "the version 17 plan's bytes moved"
        );
        let plan = LoopPlan::new(wall_end_parts(true)).unwrap();
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[18, 0]);
        let mut expected = seventeen.clone();
        expected[12] = 18;
        expected.push(0x02);
        assert_eq!(bytes, expected);
        assert_ne!(plan, before);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(
            back.parts().policy.live,
            Some(LivePolicy {
                summary_grace_millis: 30_000,
                read_before_end: true,
            })
        );
        assert!(back.parts().policy.turns.as_ref().unwrap().no_finish);
        assert_eq!(back.encode(), bytes);
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        // The version 17 bytes read back without the reading.
        let back = LoopPlan::decode(&seventeen).unwrap();
        assert_eq!(back, before);
        assert!(!back.parts().policy.live.unwrap().read_before_end);

        // Beside a later tool, a library and symbol pins: each is the
        // version 17 encoding with the version and the model end.
        let mut later = wall_end_parts(true);
        later.policy.turns.as_mut().unwrap().later_tools = vec![LaterTool {
            name: b"remote".to_vec(),
            from_turn: 2,
        }];
        let mut pinned = pin_parts();
        pinned.policy.turns = text_yield_parts().policy.turns;
        let mut pinned = without_finish(pinned);
        pinned.policy.live = wall_end_parts(true).policy.live;
        for (name, p) in [
            ("later", later),
            ("library", with_library(wall_end_parts(true))),
            ("pins", pinned),
        ] {
            let plan = LoopPlan::new(p.clone()).unwrap();
            let bytes = plan.encode();
            assert_eq!(&bytes[12..14], &[18, 0], "{name}");
            let mut older = p;
            older.policy.live.as_mut().unwrap().read_before_end = false;
            let mut expected = LoopPlan::new(older).unwrap().encode();
            assert_eq!(&expected[12..14], &[17, 0], "{name}");
            expected[12] = 18;
            expected.push(0x02);
            assert_eq!(bytes, expected, "{name}");
            let back = LoopPlan::decode(&bytes).unwrap();
            assert_eq!(back, plan, "{name}");
            assert_eq!(back.encode(), bytes, "{name}");
            hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        }
    }

    /// The length and FNV-1a of the version 17 plan of
    /// [`wall_end_parts`]`(false)` as `om-ir` at `c6a974b` encoded it.
    const PLAN_17_LEN: usize = 688;
    const PLAN_17_FNV: u64 = 0x0b3a_f264_baf9_8fcc;

    /// Packet HAR-WALL-END: the version 18 forms that are not one plan's
    /// bytes are refused by name, and so is the reading on a plan that
    /// declares a finish tool.
    #[test]
    fn version_18_bytes_that_break_its_one_form_are_refused_by_name() {
        let bytes = LoopPlan::new(wall_end_parts(true)).unwrap().encode();
        let n = bytes.len();
        // The model end byte is closed.
        for other in [0x00, 0x01, 0x03] {
            let mut bad = bytes.clone();
            bad[n - 1] = other;
            let e = message(LoopPlan::decode(&bad).unwrap_err());
            assert!(e.contains("model end"), "{other}: {e}");
        }
        // It is not optional: the version 17 bytes under the version 18
        // end before it.
        let e = message(LoopPlan::decode(&bytes[..n - 1]).unwrap_err());
        assert!(e.contains("model end"), "{e}");
        // And nothing follows it.
        let mut longer = bytes.clone();
        longer.push(0x02);
        assert!(LoopPlan::decode(&longer).is_err());
        // The session end before it is still closed, and its refusals name
        // the version read.
        let mut bad = bytes.clone();
        bad[n - 2] = 0x01;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("session end"), "{e}");
        let mut bad = bytes.clone();
        bad[n - 4] = 0x02;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(
            e.contains("a version 18 plan whose resets pin symbols and that has no graph policy"),
            "{e}"
        );
        // A version 18 plan with no live policy: the model end is a
        // reading of the live policy.
        let no_live = LoopPlan::new(without_finish(text_yield_parts()))
            .unwrap()
            .encode();
        assert_eq!(&no_live[12..14], &[17, 0]);
        let mut bad = no_live.clone();
        bad[12] = 18;
        bad.push(0x02);
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(
            e.contains("a version 18 plan with no live policy") && e.contains("live=none"),
            "{e}"
        );
        // A version 18 tail on a plan with no turn policy.
        let mut typed = parts();
        typed.tools[1].offer.params[2].format = Some(b"date-time".to_vec());
        let mut no_turns = LoopPlan::new(typed).unwrap().encode();
        no_turns[12] = 18;
        no_turns.extend_from_slice(&[0, 0, 0, 0, 0x01, 0x01, 0x02, 0x02]);
        let e = message(LoopPlan::decode(&no_turns).unwrap_err());
        assert!(
            e.contains("a version 18 plan with no turn policy") && e.contains("turns=none"),
            "{e}"
        );
        // The reading on a plan that declares a finish tool is refused
        // when the plan is made: the plan would be no version's bytes.
        for mut p in [text_yield_parts(), stable_live_parts()] {
            p.policy.live = Some(LivePolicy {
                summary_grace_millis: 30_000,
                read_before_end: true,
            });
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(
                e.contains("(read_before_end) needs a plan with no finish tool")
                    && e.contains("read_before_end=true, no_finish=false"),
                "{e}"
            );
        }
        // A version this build does not know is refused naming 18 among
        // the ones it does.
        // (Packet PLAN-1 made 26 a known version, so the unknown one is 27.)
        let mut unknown = bytes.clone();
        unknown[12] = 27;
        let e = message(LoopPlan::decode(&unknown).unwrap_err());
        assert!(
            e.contains("version=27") && e.contains(",16,17,18,19,20,21,22"),
            "{e}"
        );
    }

    /// A prefix-stable plan with a finish tool and no turn policy.
    fn stable_live_parts() -> LoopPlanParts {
        let mut p = parts();
        p.policy.prefix_stable = true;
        p
    }

    /// Packet HAR-WALL-END: the reading before the end is an input point
    /// of its own, tag `0x07` with the failed attempt (from 1) after it.
    #[test]
    fn the_reading_before_the_end_is_input_point_7_and_names_an_attempt() {
        let at = |point| {
            entry(EntryKind::Input {
                turn: 2,
                point,
                elapsed_millis: 60_700,
                cancelled: false,
            })
            .encode()
        };
        let bytes = at(InputPoint::BeforeEnd(3));
        let wait = at(InputPoint::BeforeWait(3));
        // The two encodings differ in the one point tag.
        let differing: Vec<usize> = (0..bytes.len()).filter(|&i| bytes[i] != wait[i]).collect();
        assert_eq!(differing.len(), 1);
        assert_eq!((wait[differing[0]], bytes[differing[0]]), (0x06, 0x07));
        let back = LoopEntryBody::decode(&bytes, 0).unwrap();
        assert_eq!(
            back.kind,
            EntryKind::Input {
                turn: 2,
                point: InputPoint::BeforeEnd(3),
                elapsed_millis: 60_700,
                cancelled: false,
            }
        );
        assert_eq!(back.encode(), bytes);
        let e = message(LoopEntryBody::decode(&at(InputPoint::BeforeEnd(0)), 0).unwrap_err());
        assert!(
            e.contains("a reading before a model failure closes the run names attempt 0"),
            "{e}"
        );
        // The next tag is still unknown (0x08 is packet COORD-1's pause).
        let mut bad = bytes.clone();
        bad[differing[0]] = 0x09;
        let e = message(LoopEntryBody::decode(&bad, 0).unwrap_err());
        assert!(e.contains("input point"), "{e}");
    }

    /// Packet HAR-SUITE-TOOLS: each rule of a plan with no finish tool is
    /// checked and named.
    #[test]
    fn the_rules_of_a_plan_with_no_finish_tool_are_checked_and_named() {
        // The flag with a finish tool still declared, and no flag with
        // none declared.
        let mut still = text_yield_parts();
        still.policy.turns.as_mut().unwrap().no_finish = true;
        let e = message(LoopPlan::new(still).unwrap_err());
        assert!(e.contains("finish_tools=1, no_finish=true"), "{e}");
        let mut none = text_yield_parts();
        none.tools.remove(0);
        let e = message(LoopPlan::new(none).unwrap_err());
        assert!(e.contains("finish_tools=0, no_finish=false"), "{e}");
        // Two finish tools are refused under either.
        let mut two = text_yield_parts();
        let mut second = parts().tools[0].clone();
        second.offer.name = b"done".to_vec();
        two.tools.push(second);
        let e = message(LoopPlan::new(two.clone()).unwrap_err());
        assert!(e.contains("finish_tools=2, no_finish=false"), "{e}");
        two.policy.turns.as_mut().unwrap().no_finish = true;
        let e = message(LoopPlan::new(two).unwrap_err());
        assert!(e.contains("finish_tools=2, no_finish=true"), "{e}");
        // A plan with no turn policy and no finish tool.
        let mut bare = parts();
        bare.tools.remove(0);
        let e = message(LoopPlan::new(bare).unwrap_err());
        assert!(e.contains("finish_tools=0, no_finish=false"), "{e}");
        // Turns that end with a yield tool: the flag needs text yields.
        let mut yielding = text_yield_parts();
        yielding.tools.remove(0);
        yielding.tools.push(ToolDecl {
            offer: offer("yield_turn", Vec::new()),
            target: ToolTarget::Yield,
        });
        let turns = yielding.policy.turns.as_mut().unwrap();
        turns.text_yields = false;
        turns.no_finish = true;
        let e = message(LoopPlan::new(yielding).unwrap_err());
        assert!(
            e.contains("needs turns that end with a text reply")
                && e.contains("no_finish=true, text_yields=false"),
            "{e}"
        );
        // A finish verifier has nothing to judge.
        let mut verified = without_finish(text_yield_parts());
        verified.verifier = Some(FinishVerifier {
            name: b"engineering_verify".to_vec(),
        });
        let e = message(LoopPlan::new(verified).unwrap_err());
        assert!(
            e.contains("cannot name a finish verifier")
                && e.contains("no_finish=true, verifier=some"),
            "{e}"
        );
        // An attempt policy needs a verifier, so it is refused with or
        // without one.
        let mut attempts = without_finish(text_yield_parts());
        attempts.policy.attempts = Some(AttemptPolicy { stall_limit: 3 });
        let e = message(LoopPlan::new(attempts.clone()).unwrap_err());
        assert!(
            e.contains("an attempt policy needs a finish verifier"),
            "{e}"
        );
        attempts.verifier = Some(FinishVerifier {
            name: b"engineering_verify".to_vec(),
        });
        let e = message(LoopPlan::new(attempts).unwrap_err());
        assert!(e.contains("cannot name a finish verifier"), "{e}");
        // A port source, hooks and a live policy stand beside it.
        let mut port = without_finish(text_yield_parts());
        port.policy.turns.as_mut().unwrap().source = TurnSource::Port {
            name: b"next_turn".to_vec(),
        };
        port.policy.hooks = true;
        port.policy.live = Some(LivePolicy {
            summary_grace_millis: 30_000,
            read_before_end: false,
        });
        let plan = LoopPlan::new(port).unwrap();
        assert_eq!(&plan.encode()[12..14], &[17, 0]);
        assert_eq!(LoopPlan::decode(&plan.encode()).unwrap(), plan);
    }

    fn library_answer() -> LibraryAnswer {
        LibraryAnswer {
            library: d(0x51),
            raw: d(0x52),
            hits: vec![
                LibraryItem {
                    source: b"https://a.example/p".to_vec(),
                    date_read: b"2026-12-20".to_vec(),
                    receipt: d(0x53),
                    text: b"a finding".to_vec(),
                },
                LibraryItem {
                    source: b"https://b.example/q".to_vec(),
                    date_read: b"2026-12-19".to_vec(),
                    receipt: d(0x54),
                    text: "eine Erkenntnis \u{2713}".as_bytes().to_vec(),
                },
            ],
        }
    }

    /// A library answer round trips, resists damage, and refuses every
    /// field outside its range at encode as at decode.
    #[test]
    fn a_library_answer_round_trips_and_its_fields_are_bounded() {
        let a = library_answer();
        let bytes = a.encode().unwrap();
        assert_eq!(&bytes[..15], b"om-loop-library");
        assert_eq!(LibraryAnswer::decode(&bytes).unwrap(), a);
        hostile(&bytes, LibraryAnswer::decode, |a| a.encode().unwrap());
        let empty = LibraryAnswer {
            library: d(1),
            raw: d(2),
            hits: Vec::new(),
        };
        assert_eq!(
            LibraryAnswer::decode(&empty.encode().unwrap()).unwrap(),
            empty
        );
        type Change = fn(&mut LibraryAnswer);
        let bad: [(&str, Change); 8] = [
            ("field=source, len=0", |a| a.hits[0].source.clear()),
            ("field=source, len=2049", |a| {
                a.hits[0].source = vec![b's'; 2049]
            }),
            ("field=source", |a| a.hits[0].source = vec![0xff]),
            ("field=date_read, len=9", |a| {
                a.hits[1].date_read = b"2026-12-2".to_vec()
            }),
            ("field=date_read, len=11", |a| {
                a.hits[1].date_read = b"2026-12-200".to_vec()
            }),
            ("field=text, len=0", |a| a.hits[0].text.clear()),
            ("field=text, len=16385", |a| {
                a.hits[0].text = vec![b't'; 16385]
            }),
            ("more hits than a query may ask", |a| {
                let h = a.hits[0].clone();
                a.hits = vec![h; 65];
            }),
        ];
        for (want, change) in bad {
            let mut a = library_answer();
            change(&mut a);
            let e = message(a.encode().unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        // The edges are accepted.
        let mut a = library_answer();
        a.hits[0].source = vec![b's'; 2048];
        a.hits[0].text = vec![b't'; 16384];
        let h = a.hits[0].clone();
        a.hits = vec![h; 64];
        assert_eq!(LibraryAnswer::decode(&a.encode().unwrap()).unwrap(), a);
        // Decode holds the same bounds: a count over the most, and a date
        // of another length.
        let mut many = library_answer().encode().unwrap();
        let count_at = 15 + 2 + 32 + 32;
        many[count_at..count_at + 4].copy_from_slice(&65u32.to_le_bytes());
        assert!(LibraryAnswer::decode(&many).is_err());
        let mut version = library_answer().encode().unwrap();
        version[15] = 2;
        let e = message(LibraryAnswer::decode(&version).unwrap_err());
        assert!(e.contains("unknown library answer encoding version"), "{e}");
    }

    /// The two library dispositions round trip in a turn entry with their
    /// tags, and each rule on them is refused by name.
    #[test]
    fn library_dispositions_round_trip_and_break_no_rule_unnamed() {
        let queried = Disposition::LibraryQueried {
            library: d(1),
            query: d(2),
            raw: d(3),
            answer: d(4),
            hits: 5,
            shown: 3,
        };
        let mut out = Vec::new();
        put_disposition(&mut out, &queried);
        assert_eq!(out[0], 0x13);
        assert_eq!(out.len(), 1 + 4 * 32 + 8);
        let mut r = Reader::new(&out, 0);
        assert_eq!(read_disposition(&mut r).unwrap(), queried);
        for (fault, tag) in [
            (LibraryFault::Unreachable, 0x01u8),
            (LibraryFault::TlsRefused, 0x02),
            (LibraryFault::Refused, 0x03),
            (LibraryFault::BadReply, 0x04),
            (LibraryFault::NotAsked, 0x05),
        ] {
            let failed = Disposition::LibraryFailed {
                library: d(1),
                query: d(2),
                fault,
            };
            let mut out = Vec::new();
            put_disposition(&mut out, &failed);
            assert_eq!((out[0], *out.last().unwrap()), (0x14, tag), "{fault:?}");
            let mut r = Reader::new(&out, 0);
            assert_eq!(read_disposition(&mut r).unwrap(), failed);
        }
        assert_eq!(
            [
                LibraryFault::Unreachable.word(),
                LibraryFault::TlsRefused.word(),
                LibraryFault::Refused.word(),
                LibraryFault::BadReply.word()
            ],
            ["unreachable", "tls_refused", "refused", "bad_reply"]
        );
        let q = |hits, shown| Disposition::LibraryQueried {
            library: d(1),
            query: d(2),
            raw: d(3),
            answer: d(4),
            hits,
            shown,
        };
        // The edges that are allowed.
        for ok in [q(64, 64), q(0, 0), q(64, 0)] {
            let mut out = Vec::new();
            put_disposition(&mut out, &ok);
            let mut r = Reader::new(&out, 0);
            assert_eq!(read_disposition(&mut r).unwrap(), ok);
        }
        let bad = [
            (q(3, 4), "shows more hits than the library gave"),
            (q(65, 1), "shows more hits than the library gave"),
            (
                Disposition::LibraryQueried {
                    library: Digest32::ZERO,
                    query: d(2),
                    raw: d(3),
                    answer: d(4),
                    hits: 1,
                    shown: 1,
                },
                "a library query names no library",
            ),
            (
                Disposition::LibraryQueried {
                    library: d(1),
                    query: Digest32::ZERO,
                    raw: d(3),
                    answer: d(4),
                    hits: 1,
                    shown: 1,
                },
                "a library query names no query",
            ),
            (
                Disposition::LibraryFailed {
                    library: Digest32::ZERO,
                    query: d(2),
                    fault: LibraryFault::BadReply,
                },
                "a library failure names no library",
            ),
            (
                Disposition::LibraryFailed {
                    library: d(1),
                    query: Digest32::ZERO,
                    fault: LibraryFault::BadReply,
                },
                "a library failure names no query",
            ),
        ];
        for (disposition, want) in bad {
            let mut out = Vec::new();
            put_disposition(&mut out, &disposition);
            let mut r = Reader::new(&out, 0);
            let e = message(read_disposition(&mut r).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
        let mut out = Vec::new();
        put_disposition(
            &mut out,
            &Disposition::LibraryFailed {
                library: d(1),
                query: d(2),
                fault: LibraryFault::BadReply,
            },
        );
        *out.last_mut().unwrap() = 0x06;
        let mut r = Reader::new(&out, 0);
        let e = message(read_disposition(&mut r).unwrap_err());
        assert!(e.contains("library fault"), "{e}");
    }

    // ------------------------------------------------- packet COORD-1

    fn coord_policy() -> CoordPolicy {
        CoordPolicy {
            agent: b"worker-1".to_vec(),
            answer_wait_millis: 60_000,
            on_silence: OnSilence::Own,
            max_redesigns: 2,
            same_approach_limit: 2,
            nudges: true,
        }
    }

    fn propose_tool() -> ToolDecl {
        ToolDecl {
            offer: offer(
                "propose",
                vec![
                    short("approach", 16384),
                    param("ask_kind", ParamType::Str { max_bytes: 16 }, false),
                    param("ask_text", ParamType::Str { max_bytes: 16384 }, false),
                    short("why", 16384),
                ],
            ),
            target: ToolTarget::Propose,
        }
    }

    /// `p` with a coordination policy and its one propose tool.
    fn with_coord(mut p: LoopPlanParts) -> LoopPlanParts {
        p.tools.push(propose_tool());
        p.policy.coord = Some(coord_policy());
        p
    }

    /// Packet COORD-1: a plan with a coordination policy is version 19,
    /// round trips and resists damage beside a finish tool, the LOOP-2
    /// policy, a library, and a plan with no finish tool that reads before
    /// the end; each field of the policy is part of the plan's bytes.
    #[test]
    fn a_plan_with_a_coordination_policy_is_version_19_and_round_trips() {
        for (name, base) in [
            ("parts", parts()),
            ("policy", policy_parts()),
            ("library", with_library(parts())),
            ("wall_end", wall_end_parts(true)),
            ("no_finish", wall_end_parts(false)),
        ] {
            let p = with_coord(base.clone());
            let plan = LoopPlan::new(p).unwrap();
            let bytes = plan.encode();
            assert_eq!(&bytes[12..14], &[19, 0], "{name}");
            let back = LoopPlan::decode(&bytes).unwrap();
            assert_eq!(back, plan, "{name}");
            assert_eq!(back.parts().policy.coord, Some(coord_policy()), "{name}");
            assert_eq!(back.encode(), bytes, "{name}");
            // The tail is the coord production.
            let mut tail = Vec::new();
            put_coord(&mut tail, &coord_policy());
            assert_eq!(&bytes[bytes.len() - tail.len()..], &tail[..], "{name}");
            // The same parts without the policy and the tool are the plan
            // they were.
            let without = LoopPlan::new(base).unwrap();
            assert_ne!(without.encode()[12], 19, "{name}");
        }
        let bytes = LoopPlan::new(with_coord(parts())).unwrap().encode();
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
        type Edit = Box<dyn Fn(&mut CoordPolicy)>;
        let mut edits: Vec<Edit> = vec![
            Box::new(|c| c.agent = b"worker-2".to_vec()),
            Box::new(|c| c.answer_wait_millis = 1),
            Box::new(|c| c.on_silence = OnSilence::Close),
            Box::new(|c| c.max_redesigns = 3),
            Box::new(|c| c.same_approach_limit = 3),
            Box::new(|c| c.nudges = false),
        ];
        for (i, edit) in edits.drain(..).enumerate() {
            let mut p = with_coord(parts());
            edit(p.policy.coord.as_mut().unwrap());
            let other = LoopPlan::new(p).unwrap().encode();
            assert_ne!(other, bytes, "edit {i}");
            assert_eq!(
                LoopPlan::decode(&other).unwrap().encode(),
                other,
                "edit {i}"
            );
        }
    }

    /// Packet KIT-3: any plan whose calls are typed is version 20, with or
    /// without a coordination policy; it round trips and resists damage, and
    /// without the field it is the plan it was, byte for byte.
    #[test]
    fn a_plan_with_typed_calls_is_version_20_and_round_trips() {
        for (name, base) in [
            ("parts", parts()),
            ("policy", policy_parts()),
            ("library", with_library(parts())),
            ("wall_end", wall_end_parts(true)),
            ("no_finish", wall_end_parts(false)),
            ("coord", with_coord(wall_end_parts(true))),
        ] {
            let mut p = base.clone();
            p.policy.typed_calls = true;
            let plan = LoopPlan::new(p).unwrap();
            let bytes = plan.encode();
            assert_eq!(&bytes[12..14], &[20, 0], "{name}");
            let back = LoopPlan::decode(&bytes).unwrap();
            assert_eq!(back, plan, "{name}");
            assert_eq!(back.encode(), bytes, "{name}");
            let mut untyped = back.parts().clone();
            untyped.policy.typed_calls = false;
            assert_eq!(untyped, base, "{name}");
            assert_ne!(LoopPlan::new(base).unwrap().encode()[12], 20, "{name}");
        }
        let p = RunPolicy {
            typed_calls: true,
            ..Default::default()
        };
        assert!(!p.is_empty());
        let mut p = with_coord(parts());
        p.policy.typed_calls = true;
        let bytes = LoopPlan::new(p).unwrap().encode();
        hostile(&bytes, LoopPlan::decode, LoopPlan::encode);
    }

    /// Plans without a coordination policy keep the bytes of the build
    /// before packet COORD-1: the fixtures of the pin tests above, encoded
    /// again here beside their v19 twins, and the v18 plan's pinned bytes.
    #[test]
    fn plans_without_a_coordination_policy_keep_their_bytes() {
        let eighteen = LoopPlan::new(wall_end_parts(true)).unwrap().encode();
        assert_eq!(&eighteen[12..14], &[18, 0]);
        let seventeen = LoopPlan::new(wall_end_parts(false)).unwrap().encode();
        assert_eq!(
            (seventeen.len(), fnv(&seventeen)),
            (PLAN_17_LEN, PLAN_17_FNV),
            "the version 17 plan's bytes moved"
        );
        assert!(RunPolicy::default().is_empty());
        let p = RunPolicy {
            coord: Some(coord_policy()),
            ..Default::default()
        };
        assert!(!p.is_empty());
    }

    /// The rules of a coordination policy and of its propose tool are
    /// checked when a plan is made and when one is read, and named.
    #[test]
    fn the_rules_of_a_coordination_policy_are_checked_and_named() {
        let refused = |p: LoopPlanParts, want: &str| {
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        };
        let mut p = parts();
        p.tools.push(propose_tool());
        refused(p, "exactly one propose tool");
        let mut p = parts();
        p.policy.coord = Some(coord_policy());
        refused(p, "exactly one propose tool");
        let mut p = with_coord(parts());
        p.tools.push(propose_tool());
        p.tools.last_mut().unwrap().offer.name = b"propose2".to_vec();
        refused(p, "exactly one propose tool");
        for (agent, ok) in [
            (b"".to_vec(), false),
            (b"a b".to_vec(), false),
            (vec![b'a'; 65], false),
            (vec![b'a'; 64], true),
        ] {
            let mut p = with_coord(parts());
            p.policy.coord.as_mut().unwrap().agent = agent;
            match LoopPlan::new(p) {
                Ok(_) => assert!(ok),
                Err(e) => {
                    assert!(!ok);
                    assert!(message(e).contains("agent name"));
                }
            }
        }
        let mut p = with_coord(parts());
        p.policy.coord.as_mut().unwrap().answer_wait_millis = MAX_WALL_MILLIS + 1;
        refused(p, "answer wait");
        for n in [0, MAX_REDESIGNS + 1] {
            let mut p = with_coord(parts());
            p.policy.coord.as_mut().unwrap().max_redesigns = n;
            refused(p, "max_redesigns is outside 1 ..= 8");
        }
        for n in [0, MAX_STALL_LIMIT + 1] {
            let mut p = with_coord(parts());
            p.policy.coord.as_mut().unwrap().same_approach_limit = n;
            refused(p, "same_approach_limit is outside 1 ..= 64");
        }
        // The propose tool's parameters, each way they can be wrong.
        type Break = Box<dyn Fn(&mut Vec<ParamDecl>)>;
        let breaks: Vec<Break> = vec![
            Box::new(|ps| {
                ps.pop();
            }),
            Box::new(|ps| ps[0].required = false),
            Box::new(|ps| ps[1].required = true),
            Box::new(|ps| ps[1].ty = ParamType::Str { max_bytes: 17 }),
            Box::new(|ps| ps[3].ty = ParamType::Str { max_bytes: 16385 }),
            Box::new(|ps| ps[2].name = b"ask_texts".to_vec()),
        ];
        for (i, broken) in breaks.iter().enumerate() {
            let mut p = with_coord(parts());
            broken(&mut p.tools.last_mut().unwrap().offer.params);
            let e = message(LoopPlan::new(p).unwrap_err());
            assert!(
                e.contains("the propose tool takes exactly"),
                "break {i}: {e}"
            );
        }
        // The propose tool is not a build tool.
        let mut p = with_coord(policy_parts());
        p.policy
            .phases
            .as_mut()
            .unwrap()
            .build_tools
            .push(b"propose".to_vec());
        p.policy.phases.as_mut().unwrap().build_tools.sort();
        refused(p, "the propose tool is named a build tool");
        // The decoder refuses an unknown silence rule and what the plan
        // check refuses.
        let bytes = LoopPlan::new(with_coord(parts())).unwrap().encode();
        let mut bad = bytes.clone();
        let at = bad.len() - (1 + 4 + 4 + 1);
        assert_eq!(bad[at], 0x01);
        bad[at] = 0x03;
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("coord silence rule"), "{e}");
        let mut bad = bytes.clone();
        let at = bad.len() - (4 + 4 + 1);
        bad[at..at + 4].copy_from_slice(&9u32.to_le_bytes());
        let e = message(LoopPlan::decode(&bad).unwrap_err());
        assert!(e.contains("max_redesigns"), "{e}");
    }

    /// The new entry kinds and the input point round trip, resist damage,
    /// and refuse what they cannot hold, by name.
    #[test]
    fn coordination_entries_round_trip_and_break_no_rule_unnamed() {
        let kinds = [
            EntryKind::Redesign {
                number: 1,
                trigger: bus::Trigger::StallLimit { stalled: 2 },
            },
            EntryKind::Redesign {
                number: 2,
                trigger: bus::Trigger::SameApproach { refusals: 3 },
            },
            EntryKind::Redesign {
                number: 8,
                trigger: bus::Trigger::Ordered { order: d(7) },
            },
            EntryKind::Outbox {
                message: d(3),
                body: 0x01,
                seq: 1,
            },
            EntryKind::Inbox {
                message: d(4),
                body: 0x13,
                seq: 2,
            },
            EntryKind::Input {
                turn: 3,
                point: InputPoint::AwaitAnswer(1),
                elapsed_millis: 9,
                cancelled: false,
            },
            EntryKind::Close {
                outcome: LoopOutcome::Halted,
                turns: 3,
                tool_calls: 1,
                tokens: 10,
                summary: None,
            },
        ];
        for kind in kinds {
            let e = entry(kind);
            let bytes = e.encode();
            assert_eq!(LoopEntryBody::decode(&bytes, 0).unwrap(), e);
            hostile(
                &bytes,
                |b| LoopEntryBody::decode(b, 0),
                LoopEntryBody::encode,
            );
        }
        for body in [0x11u8, 0x12, 0x13, 0x14] {
            let e = entry(EntryKind::Inbox {
                message: d(4),
                body,
                seq: 1,
            });
            assert_eq!(LoopEntryBody::decode(&e.encode(), 0).unwrap(), e);
        }
        let bad = [
            (
                EntryKind::Outbox {
                    message: d(3),
                    body: 0x02,
                    seq: 1,
                },
                "an outbox entry names a body other than a proposal",
            ),
            (
                EntryKind::Inbox {
                    message: d(3),
                    body: 0x01,
                    seq: 1,
                },
                "an inbox entry names a body that is not a down message",
            ),
            (
                EntryKind::Inbox {
                    message: d(3),
                    body: 0x15,
                    seq: 1,
                },
                "an inbox entry names a body that is not a down message",
            ),
            (
                EntryKind::Inbox {
                    message: d(3),
                    body: 0x11,
                    seq: 0,
                },
                "a bus entry names sequence 0",
            ),
            (
                EntryKind::Outbox {
                    message: Digest32::ZERO,
                    body: 0x01,
                    seq: 1,
                },
                "a bus entry names no message",
            ),
            (
                EntryKind::Redesign {
                    number: 0,
                    trigger: bus::Trigger::StallLimit { stalled: 2 },
                },
                "a redesign names number 0",
            ),
            (
                EntryKind::Redesign {
                    number: 1,
                    trigger: bus::Trigger::StallLimit { stalled: 0 },
                },
                "a trigger counts nothing",
            ),
            (
                EntryKind::Input {
                    turn: 1,
                    point: InputPoint::AwaitAnswer(0),
                    elapsed_millis: 0,
                    cancelled: false,
                },
                "a reading of the pause names redesign 0",
            ),
        ];
        for (kind, want) in bad {
            let e = message(LoopEntryBody::decode(&entry(kind).encode(), 0).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
    }

    /// The new refusals, the disposition and the notice roles round trip
    /// with the tags this packet chose, and refuse a zero where a number or
    /// a digest is needed.
    #[test]
    fn coordination_refusals_dispositions_and_roles_keep_their_tags() {
        for (reason, tag) in [
            (CallRefusal::RedesignDue { redesign: 1 }, 0x17u8),
            (CallRefusal::SameProposal { earlier: d(5) }, 0x18),
            (CallRefusal::ProposalNotDue, 0x19),
        ] {
            let mut out = Vec::new();
            put_reason(&mut out, &reason);
            assert_eq!(out[0], tag);
            let mut r = Reader::new(&out, 0);
            assert_eq!(read_reason(&mut r).unwrap(), reason);
        }
        let proposed = Disposition::Proposed {
            number: 2,
            message: d(6),
        };
        let mut out = Vec::new();
        put_disposition(&mut out, &proposed);
        assert_eq!((out[0], out.len()), (0x15, 1 + 4 + 32));
        let mut r = Reader::new(&out, 0);
        assert_eq!(read_disposition(&mut r).unwrap(), proposed);
        for (role, tag) in [
            (NoticeRole::Nudge(1), 0x0bu8),
            (NoticeRole::Redesign(2), 0x0c),
            (NoticeRole::Answer(3), 0x0d),
            (NoticeRole::Core, 0x0f),
        ] {
            let mut out = Vec::new();
            put_role(&mut out, role);
            assert_eq!(out[0], tag);
            let mut r = Reader::new(&out, 0);
            assert_eq!(read_role(&mut r).unwrap(), role);
        }
        let zeros: [(Vec<u8>, &str); 5] = [
            (
                {
                    let mut o = Vec::new();
                    put_reason(&mut o, &CallRefusal::RedesignDue { redesign: 0 });
                    o
                },
                "a redesign-due refusal names redesign 0",
            ),
            (
                {
                    let mut o = Vec::new();
                    put_reason(
                        &mut o,
                        &CallRefusal::SameProposal {
                            earlier: Digest32::ZERO,
                        },
                    );
                    o
                },
                "a same-proposal refusal names no earlier proposal",
            ),
            (
                {
                    let mut o = Vec::new();
                    put_role(&mut o, NoticeRole::Nudge(0));
                    o
                },
                "a nudge notice names nudge 0",
            ),
            (
                {
                    let mut o = Vec::new();
                    put_role(&mut o, NoticeRole::Redesign(0));
                    o
                },
                "a redesign notice names redesign 0",
            ),
            (
                {
                    let mut o = Vec::new();
                    put_role(&mut o, NoticeRole::Answer(0));
                    o
                },
                "an answer notice names redesign 0",
            ),
        ];
        for (bytes, want) in zeros {
            let mut r = Reader::new(&bytes, 0);
            let e = if bytes[0] >= 0x17 {
                message(read_reason(&mut r).unwrap_err())
            } else {
                message(read_role(&mut r).unwrap_err())
            };
            assert!(e.contains(want), "{want}: {e}");
        }
        for (disp, want) in [
            (
                Disposition::Proposed {
                    number: 0,
                    message: d(1),
                },
                "a proposal names redesign 0",
            ),
            (
                Disposition::Proposed {
                    number: 1,
                    message: Digest32::ZERO,
                },
                "a proposal names no message",
            ),
        ] {
            let mut out = Vec::new();
            put_disposition(&mut out, &disp);
            let mut r = Reader::new(&out, 0);
            let e = message(read_disposition(&mut r).unwrap_err());
            assert!(e.contains(want), "{want}: {e}");
        }
    }
}
