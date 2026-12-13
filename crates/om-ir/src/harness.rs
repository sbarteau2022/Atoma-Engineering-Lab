//! Typed harness IR: plans, packets, judges and receipt bodies
//! (ONE_MIND.md §3.6, packet P5-04).
//!
//! Plain data and its canonical byte encoding. Nothing here hashes: `om-ir`
//! has no SHA-256, so it only defines the bytes that `om-harness` hashes.
//! No identifier is a `String`: a packet is named by its index in its plan,
//! and a plan, a judge, an executor and a receipt are named by a [`Digest32`].
//! The display label of a packet is bounded bytes and is not an identity.
//!
//! Provenance: ours, written against the findings of
//! `evidence/intake/harness/AUDIT.txt` and `AUDIT-lanes-missions.txt`. The
//! research-grade harness it replaces carried ids and outcomes as strings, let
//! a packet with no judge pass, and bound nothing in its receipts. No code was
//! carried over.
//!
//! # What is checked when
//!
//! A [`Plan`] has private fields. The only ways to get one are [`Plan::new`]
//! and [`Plan::decode`], and both apply the same rules, so a plan that broke a
//! rule cannot exist:
//!
//! - the plan has at least one packet and at most [`MAX_PACKETS`];
//! - every packet has at least one judge and at most [`MAX_JUDGES`], and no
//!   judge is one that cannot decide (an empty needle, a length range that
//!   admits everything or nothing);
//! - a dependency is the index of an earlier packet, and a packet's
//!   dependencies are strictly ascending. A dependency on a later or the same
//!   packet is refused, so a cycle cannot be written, and one plan has one
//!   byte string;
//! - a packet's action is a process command (the program is not empty) or a
//!   tool call (a [`ToolId`] and opaque argument bytes of at most
//!   [`MAX_TOOL_ARGUMENT_BYTES`]; no judge of a tool packet is an exit code,
//!   because a tool call has none); every byte field is at most
//!   [`MAX_FIELD_BYTES`]; a budget allows at least one tool call and between 1
//!   and [`MAX_WALL_MILLIS`] milliseconds;
//! - the [`CapabilitySet`] has at most [`MAX_CAPABILITIES`] grants, each for a
//!   different tool, each naming an executor identity that is not zero, with
//!   bounds that are positive and at most their maxima.
//!
//! A refusal has the shape `<site>: <what is wrong> (<key>=<value>, ...)`.
//! [`Plan::new`] names the packet (`harness.plan: ... (packet=3, ...)`);
//! decoding names the byte offset (`harness.decode: ... (offset=57, ...)`).
//!
//! # The canonical encoding, `om-harness-plan-v2`, `om-harness-receipt-v2`, `om-harness-attempt-v1`
//!
//! Integers are fixed width and little-endian (`i32` is two's complement).
//! A `bytes` field is a `u32` length and then that many bytes. A list is a
//! `u32` count and then its elements. A `digest` is 32 raw bytes. Every enum
//! is one tag byte, and tag 0 is never used. Offsets below are the offsets the
//! decoder reports, counted from the first byte of the input.
//!
//! ```text
//! plan      = "om-harness-plan" (15 bytes)  version:u16 (=2)
//!             packet_count:u32 (1 ..= 1024)  packet*
//!             capability_count:u32 (<= 256)  capability*   (strictly ascending by tool)
//! capability = executor:digest (not zero)  tool:(name:digest schema:digest)
//!             max_calls:u32 (1 ..= 1_000_000)  max_wall_millis:u64 (1 ..= 86_400_000)
//!             max_output_bytes:u64 (1 ..= 1_073_741_824)
//! packet    = label:bytes (<= 128)
//!             dependency_count:u32 (<= 64)  dependency:u32*   (strictly ascending, each < own index)
//!             judge_count:u32 (1 ..= 16)    judge*
//!             action
//!             tool_calls:u32 (>= 1)  wall_millis:u64 (1 ..= 86_400_000)
//! action    = 0x01 program:bytes (1 ..= 4096)  argument_count:u32 (<= 256)  argument:bytes (<= 4096)*
//!           | 0x02 tool:(name:digest schema:digest)  arguments:bytes (<= 1_048_576)
//! judge     = 0x01 code:i32                      exit code equals code
//!           | 0x02 digest                        output digest equals digest
//!           | 0x03 needle:bytes (1 ..= 4096)     output contains needle
//!           | 0x04 lo:u64 hi:u64                 lo <= output length <= hi, not (0, u64::MAX)
//!
//! receipt   = "om-harness-receipt" (18 bytes)  version:u16 (=2)
//!             plan:digest  packet:u32  attempt:u32  outcome:u8
//!             executor:digest  termination  output:digest  output_len:u64
//!             judge_count:u32 (<= 16)  (definition:digest verdict:u8)*
//!             tool_calls_used:u32  dispatch  refusal  prev:digest  seq:u64
//! attempt   = "om-harness-attempt" (18 bytes)  version:u16 (=1)
//!             plan:digest  packet:u32  attempt:u32  executor:digest (not zero)
//!             dispatch  prev:digest  seq:u64
//! dispatch  = 0x01 process
//!           | 0x02 tool:(name:digest schema:digest)  args:digest  args_len:u64  grant
//! grant     = 0x01 none | 0x02 capability:u32 ordinal:u32 (>= 1)
//! refusal   = 0x01 none | 0x02 no grant | 0x03 grant exhausted
//!           | 0x04 executor not attached | 0x05 tool not offered | 0x06 executor failed
//! outcome   = 0x01 pass | 0x02 fail | 0x03 escalate
//! verdict   = 0x01 pass | 0x02 fail
//! termination = 0x01 not run | 0x02 refused | 0x03 exited code:i32
//!             | 0x04 signaled | 0x05 timed out | 0x06 output limit
//!             | 0x07 tool returned | 0x08 tool failed
//! ```
//!
//! `seq` is the position in the whole chain, attempts and receipts together.
//! Version 1 plan and receipt bytes (before tool calls and capabilities) are
//! not read: the decoder refuses them at the version field and names the
//! version it found and the one it supports. Nothing converts them.
//!
//! The first bytes name the kind and the version. A decoder refuses another
//! kind at offset 0 and an unknown version at offset 15 (plan) or 18
//! (receipt, attempt). It refuses, with the offset: input that ends inside a field
//! (the offset is where that field starts), an unknown tag (the tag's
//! offset), a count or length above its limit (the offset of the count or
//! length), a rule of the list above (the offset of the field that broke it,
//! for example the judge count of a packet with no judge), and bytes after the
//! last field (the offset of the first extra byte). Decoding allocates
//! nothing larger than the limits allow before the bytes are known to exist.
//!
//! `decode(encode(x)) == x` and `encode(decode(b)) == b` for every accepted
//! `b`: one value has one byte string. A hash of that byte string is the
//! value's digest (`om-harness`); the first bytes carry the kind and version,
//! so a plan and a receipt can never share a digest.
//!
//! Time never appears in a receipt body. Replay equality does not depend on a
//! clock.

use crate::OmError;
use std::fmt;

/// First bytes of a plan encoding.
pub const PLAN_MAGIC: &[u8; 15] = b"om-harness-plan";
/// The plan encoding version this build writes and reads.
pub const PLAN_VERSION: u16 = 2;
/// First bytes of a receipt body encoding.
pub const RECEIPT_MAGIC: &[u8; 18] = b"om-harness-receipt";
/// The receipt body encoding version this build writes and reads.
pub const RECEIPT_VERSION: u16 = 2;
/// First bytes of an attempt record encoding.
pub const ATTEMPT_MAGIC: &[u8; 18] = b"om-harness-attempt";
/// The attempt record encoding version this build writes and reads.
pub const ATTEMPT_VERSION: u16 = 1;

/// Most packets in one plan.
pub const MAX_PACKETS: usize = 1024;
/// Longest packet label, in bytes.
pub const MAX_LABEL_BYTES: usize = 128;
/// Most dependencies of one packet.
pub const MAX_DEPENDENCIES: usize = 64;
/// Most judges of one packet, and of one receipt.
pub const MAX_JUDGES: usize = 16;
/// Most arguments of one command.
pub const MAX_ARGUMENTS: usize = 256;
/// Longest program path, argument or needle, in bytes.
pub const MAX_FIELD_BYTES: usize = 4096;
/// Longest wall budget, in milliseconds (24 hours).
pub const MAX_WALL_MILLIS: u64 = 86_400_000;

/// Most capability grants in one plan.
pub const MAX_CAPABILITIES: usize = 256;
/// Longest argument byte string of a tool call, in bytes.
pub const MAX_TOOL_ARGUMENT_BYTES: usize = 1 << 20;
/// Most calls one capability may allow.
pub const MAX_GRANT_CALLS: u32 = 1_000_000;
/// Most output bytes one capability may allow per call.
pub const MAX_GRANT_OUTPUT_BYTES: u64 = 1 << 30;

/// A 32-byte digest. This type only carries the bytes; `om-harness` computes
/// them (SHA-256).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest32(pub [u8; 32]);

impl Digest32 {
    /// All zero bytes. In a receipt it means "no previous receipt" (as `prev`)
    /// and "no executor ran" (as the executor identity).
    pub const ZERO: Digest32 = Digest32([0; 32]);
}

impl fmt::Display for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest32({self})")
    }
}

/// The decision a receipt records for one packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Outcome {
    /// The command ran to the end and every judge passed.
    Pass,
    /// The command ran and was judged, killed or limited, and did not pass.
    Fail,
    /// The packet could not be decided: no executor, or the executor refused.
    Escalate,
}

/// What one judge decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Verdict {
    Pass,
    Fail,
}

/// How a command that an executor ran came to an end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ended {
    /// The process exited with this code.
    Exited(i32),
    /// The operating system ended the process by a signal it did not send
    /// because of a budget.
    Signaled,
    /// The wall budget ran out and the executor killed the process.
    TimedOut,
    /// The process wrote more than the executor's output limit and was killed.
    OutputLimit,
    /// A tool call returned a result that the tool did not flag as an error.
    ToolReturned,
    /// A tool call ended in a protocol error response or a result the tool
    /// flagged as an error. Never a pass.
    ToolFailed,
}

/// What a receipt says happened to the command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Termination {
    /// No executor ran. The executor identity is [`Digest32::ZERO`].
    NotRun,
    /// An executor was asked and refused, for example because the program
    /// could not be started.
    Refused,
    /// The command ran and ended this way.
    Ran(Ended),
}

/// A judge: a decision rule that is data, so its definition can be hashed into
/// the plan and run again at replay. It decides over the command's exit code
/// and output bytes. A judge never passes unless the command ran and exited
/// ([`Ended::Exited`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JudgeKind {
    /// The exit code equals this value.
    ExitCodeEquals(i32),
    /// The output's digest equals this one.
    OutputDigestEquals(Digest32),
    /// The output contains these bytes. The bytes are not empty.
    OutputContains(Vec<u8>),
    /// `lo <= output length <= hi`, in bytes.
    OutputLengthWithin { lo: u64, hi: u64 },
}

/// A command for an executor: a program path and its arguments, as bytes. No
/// shell string is ever built from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    pub program: Vec<u8>,
    pub args: Vec<Vec<u8>>,
}

/// The identity of a tool: the digest of its declared name and the digest of
/// its declared input schema bytes. `om-harness` computes both (`tool_id`
/// there); this type only carries them. A grant for a tool names one `ToolId`,
/// so a tool whose name or schema changed is a different tool.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ToolId {
    pub name: Digest32,
    pub schema: Digest32,
}

/// A call of a tool: which tool, and the argument bytes. The bytes are opaque
/// here; the executor that forwards them says what it accepts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub tool: ToolId,
    pub args: Vec<u8>,
}

/// What a packet does: run a process, or call a tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Process(Command),
    Tool(ToolCall),
}

/// What a packet may spend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Tool calls the packet may make. At least 1.
    pub tool_calls: u32,
    /// Wall time the executor may give the command, in milliseconds.
    pub wall_millis: u64,
}

/// One unit of work. It has no identity of its own: it is its index in the
/// plan that holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// A name for people. Not an identity; nothing looks a packet up by it.
    pub label: Vec<u8>,
    /// Indices of earlier packets that must pass first, ascending.
    pub dependencies: Vec<u32>,
    /// Non-empty. The packet passes only if every one of these passes.
    pub judges: Vec<JudgeKind>,
    pub action: Action,
    pub budget: Budget,
}

/// A closed grant to call one tool through one executor, with bounds. It is a
/// typed value, not a name: it holds the executor's identity digest and the
/// [`ToolId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    /// The identity of the one executor allowed to make the call. Not zero.
    pub executor: Digest32,
    pub tool: ToolId,
    /// Most calls, over a whole run and its resumes. 1 ..= [`MAX_GRANT_CALLS`].
    pub max_calls: u32,
    /// Most wall time of one call, in milliseconds.
    pub max_wall_millis: u64,
    /// Most output bytes of one call. 1 ..= [`MAX_GRANT_OUTPUT_BYTES`].
    pub max_output_bytes: u64,
}

/// The grants of a plan: at most one per tool, ordered by tool. The fields are
/// private, so an unchecked set cannot exist.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CapabilitySet {
    grants: Vec<Capability>,
}

/// An ordered list of packets and the capability set that has passed every
/// rule in the module documentation. The fields are private: an unchecked plan
/// cannot exist.
///
/// A struct literal is refused by the compiler:
///
/// ```compile_fail,E0451
/// use om_ir::harness::{Packet, Plan};
/// fn unchecked(packets: Vec<Packet>) -> Plan {
///     Plan { packets }
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    packets: Vec<Packet>,
    capabilities: CapabilitySet,
}

/// One judge's recorded decision in a receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JudgeVerdict {
    /// The digest of the judge's definition (`om-harness` states the scheme).
    pub definition: Digest32,
    pub verdict: Verdict,
}

/// Why a dispatch was refused. Five closed reasons; the text of the cause is
/// in the run report, not in the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefusalKind {
    /// The plan holds no capability for the tool.
    NoGrant,
    /// The capability's `max_calls` is used up.
    GrantExhausted,
    /// The capability names an executor the engine does not hold.
    ExecutorNotAttached,
    /// The executor named by the capability does not offer the tool.
    ToolNotOffered,
    /// The executor was asked and could not do it (the process could not be
    /// started, the server broke the protocol, ...).
    ExecutorFailed,
}

impl RefusalKind {
    /// True if an executor was asked: the call counts, an attempt record
    /// precedes the receipt, and the executor identity is in the receipt.
    pub fn reached_executor(self) -> bool {
        matches!(self, RefusalKind::ExecutorFailed)
    }
}

/// Which capability a tool call was made under, and which call of it this was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrantUse {
    /// Index in the plan's capability set.
    pub capability: u32,
    /// 1 for the first call under this capability in the chain, then 2, ...
    pub ordinal: u32,
}

/// What was dispatched, bound by digest: the receipt names the tool and the
/// arguments, not only the packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    Process,
    Tool {
        tool: ToolId,
        /// Digest of the argument bytes the packet holds.
        args: Digest32,
        args_len: u64,
        /// `None` when the call was refused before it reached an executor.
        grant: Option<GrantUse>,
    },
}

/// The record written before a call is made: write-ahead evidence that an
/// executor was about to be asked. Plain data; the sealed wrapper in
/// `om-harness` is what the engine alone mints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptBody {
    pub plan: Digest32,
    pub packet: u32,
    /// Same numbering as the receipt that completes it.
    pub attempt: u32,
    /// The identity of the executor about to be asked. Not zero.
    pub executor: Digest32,
    pub dispatch: Dispatch,
    pub prev: Digest32,
    pub seq: u64,
}

/// Everything a receipt says. Plain data; the sealed `Receipt` that wraps it
/// in `om-harness` is what only an engine can mint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceiptBody {
    /// The digest of the plan's canonical encoding.
    pub plan: Digest32,
    /// The packet's index in that plan.
    pub packet: u32,
    /// 1 for the first receipt of this packet in the log, then 2, and so on.
    pub attempt: u32,
    pub outcome: Outcome,
    /// The executor's identity digest, or [`Digest32::ZERO`] when none ran.
    pub executor: Digest32,
    pub termination: Termination,
    /// The digest of the output bytes (the empty output when none).
    pub output: Digest32,
    pub output_len: u64,
    /// One entry per judge of the packet, in the packet's order.
    pub judges: Vec<JudgeVerdict>,
    pub tool_calls_used: u32,
    /// What was dispatched.
    pub dispatch: Dispatch,
    /// `Some` exactly when the termination is [`Termination::Refused`].
    pub refusal: Option<RefusalKind>,
    /// The digest of the previous entry of the chain, zero for the first.
    pub prev: Digest32,
    /// 0 for the first entry of a log, then consecutive (attempt records and
    /// receipts share the numbering).
    pub seq: u64,
}

// ------------------------------------------------------------------ faults

pub(crate) fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

/// A broken plan rule. Plan construction and decoding both raise these from
/// the same checks, so they cannot disagree about what a plan is.
#[derive(Debug)]
enum Fault {
    NoPackets,
    TooManyPackets {
        count: u64,
    },
    FieldTooLong {
        field: &'static str,
        len: u64,
        max: usize,
    },
    TooManyDependencies {
        count: u64,
    },
    DependencyNotEarlier {
        dependency: u32,
    },
    DependenciesNotAscending {
        dependency: u32,
        previous: u32,
    },
    NoJudges,
    TooManyJudges {
        count: u64,
    },
    UnusableJudge {
        judge: usize,
        why: &'static str,
    },
    EmptyProgram,
    TooManyArguments {
        count: u64,
    },
    NoToolCalls,
    NoWallTime,
    WallTimeTooLong {
        millis: u64,
    },
    TooManyCapabilities {
        count: u64,
    },
    CapabilitiesNotAscending {
        capability: usize,
    },
    UnusableCapability {
        capability: usize,
        why: &'static str,
    },
}

impl Fault {
    fn what(&self) -> &'static str {
        match self {
            Fault::NoPackets => "a plan needs at least one packet",
            Fault::TooManyPackets { .. } => "more packets than the limit",
            Fault::FieldTooLong { .. } => "a byte field is longer than the limit",
            Fault::TooManyDependencies { .. } => "more dependencies than the limit",
            Fault::DependencyNotEarlier { .. } => "a dependency is not an earlier packet",
            Fault::DependenciesNotAscending { .. } => "dependencies are not strictly ascending",
            Fault::NoJudges => "a packet has no judge",
            Fault::TooManyJudges { .. } => "more judges than the limit",
            Fault::UnusableJudge { .. } => "a judge cannot decide anything",
            Fault::EmptyProgram => "the program is empty",
            Fault::TooManyArguments { .. } => "more arguments than the limit",
            Fault::NoToolCalls => "the budget allows no tool call",
            Fault::NoWallTime => "the budget allows no wall time",
            Fault::WallTimeTooLong { .. } => "the wall budget is above the limit",
            Fault::TooManyCapabilities { .. } => "more capabilities than the limit",
            Fault::CapabilitiesNotAscending { .. } => {
                "capabilities are not strictly ascending by tool, or a tool is granted twice"
            }
            Fault::UnusableCapability { .. } => "a capability cannot be used",
        }
    }

    fn detail(&self) -> String {
        match self {
            Fault::NoPackets | Fault::NoJudges | Fault::EmptyProgram => "count=0".to_string(),
            Fault::TooManyPackets { count } => format!("count={count}, max={MAX_PACKETS}"),
            Fault::FieldTooLong { field, len, max } => {
                format!("field={field}, len={len}, max={max}")
            }
            Fault::TooManyDependencies { count } => {
                format!("count={count}, max={MAX_DEPENDENCIES}")
            }
            Fault::DependencyNotEarlier { dependency } => format!("dependency={dependency}"),
            Fault::DependenciesNotAscending {
                dependency,
                previous,
            } => format!("dependency={dependency}, previous={previous}"),
            Fault::TooManyJudges { count } => format!("count={count}, max={MAX_JUDGES}"),
            Fault::UnusableJudge { judge, why } => format!("judge={judge}, why={why}"),
            Fault::TooManyArguments { count } => format!("count={count}, max={MAX_ARGUMENTS}"),
            Fault::NoToolCalls => "tool_calls=0".to_string(),
            Fault::NoWallTime => "wall_millis=0".to_string(),
            Fault::WallTimeTooLong { millis } => {
                format!("wall_millis={millis}, max={MAX_WALL_MILLIS}")
            }
            Fault::TooManyCapabilities { count } => {
                format!("count={count}, max={MAX_CAPABILITIES}")
            }
            Fault::CapabilitiesNotAscending { capability } => format!("capability={capability}"),
            Fault::UnusableCapability { capability, why } => {
                format!("capability={capability}, why={why}")
            }
        }
    }
}

fn check_packet_count(count: u64) -> Result<(), Fault> {
    if count == 0 {
        Err(Fault::NoPackets)
    } else if count > MAX_PACKETS as u64 {
        Err(Fault::TooManyPackets { count })
    } else {
        Ok(())
    }
}

fn check_len(field: &'static str, len: u64, max: usize) -> Result<(), Fault> {
    if len > max as u64 {
        Err(Fault::FieldTooLong { field, len, max })
    } else {
        Ok(())
    }
}

fn check_dependency_count(count: u64) -> Result<(), Fault> {
    if count > MAX_DEPENDENCIES as u64 {
        Err(Fault::TooManyDependencies { count })
    } else {
        Ok(())
    }
}

fn check_dependency(index: usize, previous: Option<u32>, dependency: u32) -> Result<(), Fault> {
    if dependency as u64 >= index as u64 {
        return Err(Fault::DependencyNotEarlier { dependency });
    }
    match previous {
        Some(previous) if dependency <= previous => Err(Fault::DependenciesNotAscending {
            dependency,
            previous,
        }),
        _ => Ok(()),
    }
}

fn check_judge_count(count: u64) -> Result<(), Fault> {
    if count == 0 {
        Err(Fault::NoJudges)
    } else if count > MAX_JUDGES as u64 {
        Err(Fault::TooManyJudges { count })
    } else {
        Ok(())
    }
}

fn check_judge(judge: usize, kind: &JudgeKind) -> Result<(), Fault> {
    match kind {
        JudgeKind::OutputContains(needle) => {
            check_len("needle", needle.len() as u64, MAX_FIELD_BYTES)?;
            if needle.is_empty() {
                return Err(Fault::UnusableJudge {
                    judge,
                    why: "the needle is empty, so every output contains it",
                });
            }
            Ok(())
        }
        JudgeKind::OutputLengthWithin { lo, hi } => {
            if lo > hi {
                Err(Fault::UnusableJudge {
                    judge,
                    why: "lo is above hi, so no output has that length",
                })
            } else if *lo == 0 && *hi == u64::MAX {
                Err(Fault::UnusableJudge {
                    judge,
                    why: "the range holds every length, so every output passes",
                })
            } else {
                Ok(())
            }
        }
        JudgeKind::ExitCodeEquals(_) | JudgeKind::OutputDigestEquals(_) => Ok(()),
    }
}

fn check_program(program_len: u64) -> Result<(), Fault> {
    if program_len == 0 {
        return Err(Fault::EmptyProgram);
    }
    check_len("program", program_len, MAX_FIELD_BYTES)
}

fn check_argument_count(count: u64) -> Result<(), Fault> {
    if count > MAX_ARGUMENTS as u64 {
        Err(Fault::TooManyArguments { count })
    } else {
        Ok(())
    }
}

fn check_budget(budget: &Budget) -> Result<(), Fault> {
    if budget.tool_calls == 0 {
        Err(Fault::NoToolCalls)
    } else if budget.wall_millis == 0 {
        Err(Fault::NoWallTime)
    } else if budget.wall_millis > MAX_WALL_MILLIS {
        Err(Fault::WallTimeTooLong {
            millis: budget.wall_millis,
        })
    } else {
        Ok(())
    }
}

/// Every packet rule, in encoding order. The decoder applies the same checks
/// one field at a time as it reads, so the first fault it meets is this one.
fn check_packet(index: usize, packet: &Packet) -> Result<(), Fault> {
    check_len("label", packet.label.len() as u64, MAX_LABEL_BYTES)?;
    check_dependency_count(packet.dependencies.len() as u64)?;
    let mut previous = None;
    for &dependency in &packet.dependencies {
        check_dependency(index, previous, dependency)?;
        previous = Some(dependency);
    }
    check_judge_count(packet.judges.len() as u64)?;
    for (at, judge) in packet.judges.iter().enumerate() {
        check_judge(at, judge)?;
    }
    match &packet.action {
        Action::Process(command) => {
            check_program(command.program.len() as u64)?;
            check_argument_count(command.args.len() as u64)?;
            for arg in &command.args {
                check_len("argument", arg.len() as u64, MAX_FIELD_BYTES)?;
            }
        }
        Action::Tool(call) => {
            check_len(
                "tool arguments",
                call.args.len() as u64,
                MAX_TOOL_ARGUMENT_BYTES,
            )?;
            check_tool_judges(&packet.judges)?;
        }
    }
    check_budget(&packet.budget)
}

/// A tool call has no exit code, so a judge on one could never pass.
fn check_tool_judges(judges: &[JudgeKind]) -> Result<(), Fault> {
    for (judge, kind) in judges.iter().enumerate() {
        if matches!(kind, JudgeKind::ExitCodeEquals(_)) {
            return Err(Fault::UnusableJudge {
                judge,
                why: "a tool call has no exit code, so this judge can never pass",
            });
        }
    }
    Ok(())
}

fn check_capability_count(count: u64) -> Result<(), Fault> {
    if count > MAX_CAPABILITIES as u64 {
        Err(Fault::TooManyCapabilities { count })
    } else {
        Ok(())
    }
}

fn check_capability(index: usize, grant: &Capability) -> Result<(), Fault> {
    let bad = |why: &'static str| {
        Err(Fault::UnusableCapability {
            capability: index,
            why,
        })
    };
    if grant.executor == Digest32::ZERO {
        return bad("the executor identity is zero, which means no executor");
    }
    if grant.max_calls == 0 {
        return bad("max_calls is 0, so the grant allows nothing");
    }
    if grant.max_calls > MAX_GRANT_CALLS {
        return bad("max_calls is above the limit");
    }
    if grant.max_wall_millis == 0 {
        return bad("max_wall_millis is 0, so the grant allows nothing");
    }
    if grant.max_wall_millis > MAX_WALL_MILLIS {
        return bad("max_wall_millis is above the limit");
    }
    if grant.max_output_bytes == 0 {
        return bad("max_output_bytes is 0, so the grant allows nothing");
    }
    if grant.max_output_bytes > MAX_GRANT_OUTPUT_BYTES {
        return bad("max_output_bytes is above the limit");
    }
    Ok(())
}

fn check_capability_order(
    index: usize,
    previous: &Capability,
    grant: &Capability,
) -> Result<(), Fault> {
    if grant.tool <= previous.tool {
        Err(Fault::CapabilitiesNotAscending { capability: index })
    } else {
        Ok(())
    }
}

impl CapabilitySet {
    /// The set with no grant: a plan with it can hold no tool call that is
    /// dispatched.
    pub fn empty() -> CapabilitySet {
        CapabilitySet { grants: Vec::new() }
    }

    /// Checks every grant, orders them by tool, and refuses two grants for one
    /// tool. The refusal names the grant by its index in `grants` as given
    /// (for an ordering fault, by index in the sorted list).
    pub fn new(mut grants: Vec<Capability>) -> Result<CapabilitySet, OmError> {
        let fail = |f: Fault| refuse("harness.capability", f.what(), f.detail());
        check_capability_count(grants.len() as u64).map_err(fail)?;
        for (index, grant) in grants.iter().enumerate() {
            check_capability(index, grant).map_err(fail)?;
        }
        grants.sort_by_key(|g| g.tool);
        for index in 1..grants.len() {
            check_capability_order(index, &grants[index - 1], &grants[index]).map_err(fail)?;
        }
        Ok(CapabilitySet { grants })
    }

    /// The grants, strictly ascending by tool.
    pub fn grants(&self) -> &[Capability] {
        &self.grants
    }

    /// The grant for `tool` and its index, if the set holds one.
    pub fn find(&self, tool: &ToolId) -> Option<(usize, &Capability)> {
        self.grants
            .binary_search_by(|g| g.tool.cmp(tool))
            .ok()
            .map(|at| (at, &self.grants[at]))
    }
}

// ------------------------------------------------------------------- write

pub(crate) fn put_u32(out: &mut Vec<u8>, n: usize) {
    // Every count and length written is held to a limit far below u32::MAX
    // before it reaches the encoder, except a receipt's judge list, which a
    // decoder refuses above MAX_JUDGES.
    out.extend_from_slice(&(n as u32).to_le_bytes());
}

pub(crate) fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u32(out, bytes.len());
    out.extend_from_slice(bytes);
}

pub(crate) fn put_tool(out: &mut Vec<u8>, tool: &ToolId) {
    out.extend_from_slice(&tool.name.0);
    out.extend_from_slice(&tool.schema.0);
}

impl Capability {
    /// The canonical encoding of this grant (the `capability` production).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.executor.0);
        put_tool(&mut out, &self.tool);
        out.extend_from_slice(&self.max_calls.to_le_bytes());
        out.extend_from_slice(&self.max_wall_millis.to_le_bytes());
        out.extend_from_slice(&self.max_output_bytes.to_le_bytes());
        out
    }
}

impl Action {
    /// The canonical encoding of this action (the `action` production).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Action::Process(command) => {
                out.push(0x01);
                put_bytes(&mut out, &command.program);
                put_u32(&mut out, command.args.len());
                for arg in &command.args {
                    put_bytes(&mut out, arg);
                }
            }
            Action::Tool(call) => {
                out.push(0x02);
                put_tool(&mut out, &call.tool);
                put_bytes(&mut out, &call.args);
            }
        }
        out
    }
}

impl JudgeKind {
    /// The canonical encoding of this judge (the `judge` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            JudgeKind::ExitCodeEquals(code) => {
                out.push(0x01);
                out.extend_from_slice(&code.to_le_bytes());
            }
            JudgeKind::OutputDigestEquals(digest) => {
                out.push(0x02);
                out.extend_from_slice(&digest.0);
            }
            JudgeKind::OutputContains(needle) => {
                out.push(0x03);
                put_bytes(&mut out, needle);
            }
            JudgeKind::OutputLengthWithin { lo, hi } => {
                out.push(0x04);
                out.extend_from_slice(&lo.to_le_bytes());
                out.extend_from_slice(&hi.to_le_bytes());
            }
        }
        out
    }
}

impl Packet {
    /// The canonical encoding of this packet (the `packet` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        put_bytes(&mut out, &self.label);
        put_u32(&mut out, self.dependencies.len());
        for dependency in &self.dependencies {
            out.extend_from_slice(&dependency.to_le_bytes());
        }
        put_u32(&mut out, self.judges.len());
        for judge in &self.judges {
            out.extend_from_slice(&judge.encode());
        }
        out.extend_from_slice(&self.action.encode());
        out.extend_from_slice(&self.budget.tool_calls.to_le_bytes());
        out.extend_from_slice(&self.budget.wall_millis.to_le_bytes());
        out
    }
}

fn encode_plan(packets: &[Packet], capabilities: &CapabilitySet) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(PLAN_MAGIC);
    out.extend_from_slice(&PLAN_VERSION.to_le_bytes());
    put_u32(&mut out, packets.len());
    for packet in packets {
        out.extend_from_slice(&packet.encode());
    }
    put_u32(&mut out, capabilities.grants.len());
    for grant in &capabilities.grants {
        out.extend_from_slice(&grant.encode());
    }
    out
}

impl Plan {
    /// A plan with no capability grant. Checks every rule in the module
    /// documentation. Refuses, naming the packet by index, the first packet
    /// that breaks one.
    pub fn new(packets: Vec<Packet>) -> Result<Plan, OmError> {
        Plan::with_capabilities(packets, CapabilitySet::empty())
    }

    /// As [`Plan::new`], with the grants that tool packets are dispatched
    /// under. The grants are part of the plan's bytes and so of its digest.
    pub fn with_capabilities(
        packets: Vec<Packet>,
        capabilities: CapabilitySet,
    ) -> Result<Plan, OmError> {
        check_packet_count(packets.len() as u64)
            .map_err(|f| refuse("harness.plan", f.what(), f.detail()))?;
        for (index, packet) in packets.iter().enumerate() {
            check_packet(index, packet).map_err(|f| {
                refuse(
                    "harness.plan",
                    f.what(),
                    format!("packet={index}, {}", f.detail()),
                )
            })?;
        }
        Ok(Plan {
            packets,
            capabilities,
        })
    }

    /// The packets, in order. A packet's index is its identity.
    pub fn packets(&self) -> &[Packet] {
        &self.packets
    }

    /// The grants that tool packets are dispatched under.
    pub fn capabilities(&self) -> &CapabilitySet {
        &self.capabilities
    }

    /// The canonical encoding (the `plan` production above).
    pub fn encode(&self) -> Vec<u8> {
        encode_plan(&self.packets, &self.capabilities)
    }

    /// Reads a plan back and applies every rule of [`Plan::new`]. Refuses,
    /// with the byte offset, anything malformed.
    pub fn decode(bytes: &[u8]) -> Result<Plan, OmError> {
        let mut r = Reader::new(bytes, 0);
        r.header(PLAN_MAGIC, PLAN_VERSION, "plan")?;
        let count_at = r.at();
        let count = r.u32("packet count")?;
        r.check(count_at, None, check_packet_count(u64::from(count)))?;
        let mut packets = Vec::with_capacity(count as usize);
        for index in 0..count as usize {
            packets.push(read_packet(&mut r, index)?);
        }
        let at = r.at();
        let grant_count = r.u32("capability count")?;
        r.check(at, None, check_capability_count(u64::from(grant_count)))?;
        let mut grants: Vec<Capability> = Vec::with_capacity(grant_count as usize);
        for index in 0..grant_count as usize {
            let at = r.at();
            let grant = read_capability(&mut r)?;
            r.check(at, None, check_capability(index, &grant))?;
            if let Some(previous) = grants.last() {
                r.check(at, None, check_capability_order(index, previous, &grant))?;
            }
            grants.push(grant);
        }
        r.finish("plan")?;
        // Every rule `Plan::new` applies was applied above, field by field,
        // through the same `check_*` functions.
        Ok(Plan {
            packets,
            capabilities: CapabilitySet { grants },
        })
    }
}

impl ReceiptBody {
    /// The canonical encoding (the `receipt` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(RECEIPT_MAGIC);
        out.extend_from_slice(&RECEIPT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.plan.0);
        out.extend_from_slice(&self.packet.to_le_bytes());
        out.extend_from_slice(&self.attempt.to_le_bytes());
        out.push(match self.outcome {
            Outcome::Pass => 0x01,
            Outcome::Fail => 0x02,
            Outcome::Escalate => 0x03,
        });
        out.extend_from_slice(&self.executor.0);
        match self.termination {
            Termination::NotRun => out.push(0x01),
            Termination::Refused => out.push(0x02),
            Termination::Ran(Ended::Exited(code)) => {
                out.push(0x03);
                out.extend_from_slice(&code.to_le_bytes());
            }
            Termination::Ran(Ended::Signaled) => out.push(0x04),
            Termination::Ran(Ended::TimedOut) => out.push(0x05),
            Termination::Ran(Ended::OutputLimit) => out.push(0x06),
            Termination::Ran(Ended::ToolReturned) => out.push(0x07),
            Termination::Ran(Ended::ToolFailed) => out.push(0x08),
        }
        out.extend_from_slice(&self.output.0);
        out.extend_from_slice(&self.output_len.to_le_bytes());
        put_u32(&mut out, self.judges.len());
        for judge in &self.judges {
            out.extend_from_slice(&judge.definition.0);
            out.push(match judge.verdict {
                Verdict::Pass => 0x01,
                Verdict::Fail => 0x02,
            });
        }
        out.extend_from_slice(&self.tool_calls_used.to_le_bytes());
        put_dispatch(&mut out, &self.dispatch);
        out.push(match self.refusal {
            None => 0x01,
            Some(RefusalKind::NoGrant) => 0x02,
            Some(RefusalKind::GrantExhausted) => 0x03,
            Some(RefusalKind::ExecutorNotAttached) => 0x04,
            Some(RefusalKind::ToolNotOffered) => 0x05,
            Some(RefusalKind::ExecutorFailed) => 0x06,
        });
        out.extend_from_slice(&self.prev.0);
        out.extend_from_slice(&self.seq.to_le_bytes());
        out
    }

    /// Reads a receipt body back. `base` is the offset of `bytes[0]` in the
    /// stream that holds it, added to every offset a refusal reports; pass 0
    /// for a body decoded on its own.
    pub fn decode(bytes: &[u8], base: usize) -> Result<ReceiptBody, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(RECEIPT_MAGIC, RECEIPT_VERSION, "receipt")?;
        let plan = r.digest("plan digest")?;
        let packet = r.u32("packet index")?;
        let attempt = r.u32("attempt")?;
        let at = r.at();
        let outcome = match r.u8("outcome")? {
            0x01 => Outcome::Pass,
            0x02 => Outcome::Fail,
            0x03 => Outcome::Escalate,
            tag => return Err(r.unknown_tag("outcome", at, tag)),
        };
        let executor = r.digest("executor identity")?;
        let at = r.at();
        let termination = match r.u8("termination")? {
            0x01 => Termination::NotRun,
            0x02 => Termination::Refused,
            0x03 => Termination::Ran(Ended::Exited(r.i32("exit code")?)),
            0x04 => Termination::Ran(Ended::Signaled),
            0x05 => Termination::Ran(Ended::TimedOut),
            0x06 => Termination::Ran(Ended::OutputLimit),
            0x07 => Termination::Ran(Ended::ToolReturned),
            0x08 => Termination::Ran(Ended::ToolFailed),
            tag => return Err(r.unknown_tag("termination", at, tag)),
        };
        let output = r.digest("output digest")?;
        let output_len = r.u64("output length")?;
        let count_at = r.at();
        let count = r.u32("judge count")?;
        if count as usize > MAX_JUDGES {
            return Err(r.refuse_at(
                count_at,
                "more judge verdicts than the limit",
                format!("count={count}, max={MAX_JUDGES}"),
            ));
        }
        let mut judges = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let definition = r.digest("judge definition digest")?;
            let at = r.at();
            let verdict = match r.u8("verdict")? {
                0x01 => Verdict::Pass,
                0x02 => Verdict::Fail,
                tag => return Err(r.unknown_tag("verdict", at, tag)),
            };
            judges.push(JudgeVerdict {
                definition,
                verdict,
            });
        }
        let tool_calls_used = r.u32("tool calls used")?;
        let dispatch = read_dispatch(&mut r)?;
        let at = r.at();
        let refusal = match r.u8("refusal")? {
            0x01 => None,
            0x02 => Some(RefusalKind::NoGrant),
            0x03 => Some(RefusalKind::GrantExhausted),
            0x04 => Some(RefusalKind::ExecutorNotAttached),
            0x05 => Some(RefusalKind::ToolNotOffered),
            0x06 => Some(RefusalKind::ExecutorFailed),
            tag => return Err(r.unknown_tag("refusal", at, tag)),
        };
        let prev = r.digest("previous entry digest")?;
        let seq = r.u64("sequence number")?;
        r.finish("receipt")?;
        Ok(ReceiptBody {
            plan,
            packet,
            attempt,
            outcome,
            executor,
            termination,
            output,
            output_len,
            judges,
            tool_calls_used,
            dispatch,
            refusal,
            prev,
            seq,
        })
    }
}

pub(crate) fn put_dispatch(out: &mut Vec<u8>, dispatch: &Dispatch) {
    match dispatch {
        Dispatch::Process => out.push(0x01),
        Dispatch::Tool {
            tool,
            args,
            args_len,
            grant,
        } => {
            out.push(0x02);
            put_tool(out, tool);
            out.extend_from_slice(&args.0);
            out.extend_from_slice(&args_len.to_le_bytes());
            match grant {
                None => out.push(0x01),
                Some(used) => {
                    out.push(0x02);
                    out.extend_from_slice(&used.capability.to_le_bytes());
                    out.extend_from_slice(&used.ordinal.to_le_bytes());
                }
            }
        }
    }
}

impl AttemptBody {
    /// The canonical encoding (the `attempt` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(ATTEMPT_MAGIC);
        out.extend_from_slice(&ATTEMPT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.plan.0);
        out.extend_from_slice(&self.packet.to_le_bytes());
        out.extend_from_slice(&self.attempt.to_le_bytes());
        out.extend_from_slice(&self.executor.0);
        put_dispatch(&mut out, &self.dispatch);
        out.extend_from_slice(&self.prev.0);
        out.extend_from_slice(&self.seq.to_le_bytes());
        out
    }

    /// Reads an attempt record back. `base` is as for [`ReceiptBody::decode`].
    /// Refuses a zero executor identity (an attempt asks a real executor) and
    /// a grant ordinal of 0.
    pub fn decode(bytes: &[u8], base: usize) -> Result<AttemptBody, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(ATTEMPT_MAGIC, ATTEMPT_VERSION, "attempt")?;
        let plan = r.digest("plan digest")?;
        let packet = r.u32("packet index")?;
        let attempt = r.u32("attempt")?;
        let at = r.at();
        let executor = r.digest("executor identity")?;
        if executor == Digest32::ZERO {
            return Err(r.refuse_at(
                at,
                "an attempt names no executor",
                "executor=0000000000000000",
            ));
        }
        let dispatch = read_dispatch(&mut r)?;
        let prev = r.digest("previous entry digest")?;
        let seq = r.u64("sequence number")?;
        r.finish("attempt")?;
        Ok(AttemptBody {
            plan,
            packet,
            attempt,
            executor,
            dispatch,
            prev,
            seq,
        })
    }
}

// -------------------------------------------------------------------- read

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    base: usize,
    /// The `site` of every refusal this reader raises.
    site: &'static str,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8], base: usize) -> Self {
        Reader::for_site(bytes, base, "harness.decode")
    }

    /// A reader whose refusals name `site` (another encoding that shares the
    /// field readers of this module).
    pub(crate) fn for_site(bytes: &'a [u8], base: usize, site: &'static str) -> Self {
        Reader {
            bytes,
            pos: 0,
            base,
            site,
        }
    }

    /// The offset of the next byte, counted from the start of the stream.
    pub(crate) fn at(&self) -> usize {
        self.base + self.pos
    }

    pub(crate) fn refuse_at(
        &self,
        offset: usize,
        what: &str,
        detail: impl fmt::Display,
    ) -> OmError {
        refuse(self.site, what, format!("offset={offset}, {detail}"))
    }

    pub(crate) fn unknown_tag(&self, field: &str, offset: usize, tag: u8) -> OmError {
        self.refuse_at(
            offset,
            &format!("unknown {field} tag"),
            format!("tag={tag:#04x}"),
        )
    }

    /// Turns a broken rule found at `offset` into a refusal that names it.
    fn check(
        &self,
        offset: usize,
        packet: Option<usize>,
        result: Result<(), Fault>,
    ) -> Result<(), OmError> {
        result.map_err(|f| {
            let packet = packet.map_or(String::new(), |p| format!("packet={p}, "));
            self.refuse_at(offset, f.what(), format!("{packet}{}", f.detail()))
        })
    }

    pub(crate) fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
        let available = self.bytes.len() - self.pos;
        match self
            .pos
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.pos..end))
        {
            Some(slice) => {
                self.pos += n;
                Ok(slice)
            }
            None => Err(self.refuse_at(
                self.at(),
                "input ends inside a field",
                format!("field={field}, needed={n}, available={available}"),
            )),
        }
    }

    pub(crate) fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.take(1, field)?[0])
    }

    pub(crate) fn u16(&mut self, field: &str) -> Result<u16, OmError> {
        let b = self.take(2, field)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(crate) fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        let b = self.take(4, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn i32(&mut self, field: &str) -> Result<i32, OmError> {
        let b = self.take(4, field)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn u64(&mut self, field: &str) -> Result<u64, OmError> {
        let b = self.take(8, field)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    pub(crate) fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        let b = self.take(32, field)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(Digest32(a))
    }

    /// A `bytes` field no longer than `max`. The length is checked before
    /// the bytes are taken.
    pub(crate) fn bytes(
        &mut self,
        field: &'static str,
        max: usize,
        packet: Option<usize>,
    ) -> Result<Vec<u8>, OmError> {
        let at = self.at();
        let len = self.u32(field)?;
        self.check(at, packet, check_len(field, u64::from(len), max))?;
        Ok(self.take(len as usize, field)?.to_vec())
    }

    pub(crate) fn header(
        &mut self,
        magic: &'static [u8],
        version: u16,
        kind: &str,
    ) -> Result<(), OmError> {
        let at = self.at();
        if self.take(magic.len(), "kind tag")? != magic {
            return Err(self.refuse_at(
                at,
                &format!("the input is not a {kind} encoding"),
                format!("expected={}", String::from_utf8_lossy(magic)),
            ));
        }
        let at = self.at();
        let found = self.u16("version")?;
        if found != version {
            return Err(self.refuse_at(
                at,
                &format!("unknown {kind} encoding version"),
                format!("version={found}, supported={version}"),
            ));
        }
        Ok(())
    }

    pub(crate) fn finish(&self, kind: &str) -> Result<(), OmError> {
        let extra = self.bytes.len() - self.pos;
        if extra == 0 {
            Ok(())
        } else {
            Err(self.refuse_at(
                self.at(),
                &format!("bytes follow the end of the {kind}"),
                format!("extra={extra}"),
            ))
        }
    }
}

pub(crate) fn read_tool(r: &mut Reader<'_>) -> Result<ToolId, OmError> {
    Ok(ToolId {
        name: r.digest("tool name digest")?,
        schema: r.digest("tool schema digest")?,
    })
}

pub(crate) fn read_capability(r: &mut Reader<'_>) -> Result<Capability, OmError> {
    Ok(Capability {
        executor: r.digest("capability executor identity")?,
        tool: read_tool(r)?,
        max_calls: r.u32("capability max calls")?,
        max_wall_millis: r.u64("capability max wall milliseconds")?,
        max_output_bytes: r.u64("capability max output bytes")?,
    })
}

pub(crate) fn read_dispatch(r: &mut Reader<'_>) -> Result<Dispatch, OmError> {
    let at = r.at();
    match r.u8("dispatch")? {
        0x01 => Ok(Dispatch::Process),
        0x02 => {
            let tool = read_tool(r)?;
            let args = r.digest("argument digest")?;
            let args_len = r.u64("argument length")?;
            let at = r.at();
            let grant = match r.u8("grant")? {
                0x01 => None,
                0x02 => {
                    let capability = r.u32("grant capability")?;
                    let at = r.at();
                    let ordinal = r.u32("grant ordinal")?;
                    if ordinal == 0 {
                        return Err(r.refuse_at(at, "a grant ordinal is 0", "ordinal=0"));
                    }
                    Some(GrantUse {
                        capability,
                        ordinal,
                    })
                }
                tag => return Err(r.unknown_tag("grant", at, tag)),
            };
            Ok(Dispatch::Tool {
                tool,
                args,
                args_len,
                grant,
            })
        }
        tag => Err(r.unknown_tag("dispatch", at, tag)),
    }
}

fn read_judge(r: &mut Reader<'_>, packet: usize, judge: usize) -> Result<JudgeKind, OmError> {
    let at = r.at();
    let kind = match r.u8("judge tag")? {
        0x01 => JudgeKind::ExitCodeEquals(r.i32("exit code")?),
        0x02 => JudgeKind::OutputDigestEquals(r.digest("output digest")?),
        0x03 => JudgeKind::OutputContains(r.bytes("needle", MAX_FIELD_BYTES, Some(packet))?),
        0x04 => {
            let lo = r.u64("lower length")?;
            let hi = r.u64("upper length")?;
            JudgeKind::OutputLengthWithin { lo, hi }
        }
        tag => return Err(r.unknown_tag("judge", at, tag)),
    };
    r.check(at, Some(packet), check_judge(judge, &kind))?;
    Ok(kind)
}

fn read_packet(r: &mut Reader<'_>, index: usize) -> Result<Packet, OmError> {
    let packet = Some(index);
    let label = r.bytes("label", MAX_LABEL_BYTES, packet)?;

    let at = r.at();
    let dependency_count = r.u32("dependency count")?;
    r.check(
        at,
        packet,
        check_dependency_count(u64::from(dependency_count)),
    )?;
    let mut dependencies = Vec::with_capacity(dependency_count as usize);
    let mut previous = None;
    for _ in 0..dependency_count {
        let at = r.at();
        let dependency = r.u32("dependency")?;
        r.check(at, packet, check_dependency(index, previous, dependency))?;
        previous = Some(dependency);
        dependencies.push(dependency);
    }

    let at = r.at();
    let judge_count = r.u32("judge count")?;
    r.check(at, packet, check_judge_count(u64::from(judge_count)))?;
    let mut judges = Vec::with_capacity(judge_count as usize);
    for judge in 0..judge_count as usize {
        judges.push(read_judge(r, index, judge)?);
    }

    let action_at = r.at();
    let action = match r.u8("action tag")? {
        0x01 => {
            let at = r.at();
            let program = r.bytes("program", MAX_FIELD_BYTES, packet)?;
            r.check(at, packet, check_program(program.len() as u64))?;

            let at = r.at();
            let arg_count = r.u32("argument count")?;
            r.check(at, packet, check_argument_count(u64::from(arg_count)))?;
            let mut args = Vec::with_capacity(arg_count as usize);
            for _ in 0..arg_count {
                args.push(r.bytes("argument", MAX_FIELD_BYTES, packet)?);
            }
            Action::Process(Command { program, args })
        }
        0x02 => {
            let tool = read_tool(r)?;
            let args = r.bytes("tool arguments", MAX_TOOL_ARGUMENT_BYTES, packet)?;
            r.check(action_at, packet, check_tool_judges(&judges))?;
            Action::Tool(ToolCall { tool, args })
        }
        tag => return Err(r.unknown_tag("action", action_at, tag)),
    };

    let at = r.at();
    let tool_calls = r.u32("tool calls")?;
    let wall_millis = r.u64("wall milliseconds")?;
    let budget = Budget {
        tool_calls,
        wall_millis,
    };
    r.check(at, packet, check_budget(&budget))?;

    Ok(Packet {
        label,
        dependencies,
        judges,
        action,
        budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exit_zero() -> JudgeKind {
        JudgeKind::ExitCodeEquals(0)
    }

    fn packet(label: &str, deps: &[u32]) -> Packet {
        Packet {
            label: label.as_bytes().to_vec(),
            dependencies: deps.to_vec(),
            judges: vec![exit_zero()],
            action: Action::Process(Command {
                program: b"/bin/echo".to_vec(),
                args: vec![b"hi".to_vec()],
            }),
            budget: Budget {
                tool_calls: 1,
                wall_millis: 1000,
            },
        }
    }

    fn set_program(p: &mut Packet, program: Vec<u8>) {
        let Action::Process(command) = &mut p.action else {
            panic!("not a process packet")
        };
        command.program = program;
    }

    fn set_args(p: &mut Packet, args: Vec<Vec<u8>>) {
        let Action::Process(command) = &mut p.action else {
            panic!("not a process packet")
        };
        command.args = args;
    }

    fn message(e: OmError) -> String {
        match e {
            OmError::Refused(text) => text,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn hex_display_is_lowercase_and_64_characters() {
        let mut bytes = [0u8; 32];
        bytes[0] = 0xab;
        bytes[31] = 0x07;
        let text = Digest32(bytes).to_string();
        assert_eq!(text.len(), 64);
        assert!(text.starts_with("ab00"));
        assert!(text.ends_with("0007"));
        assert_eq!(
            Digest32::ZERO.to_string(),
            "0000000000000000000000000000000000000000000000000000000000000000"
        );
        assert_eq!(
            format!("{:?}", Digest32(bytes)),
            format!("Digest32({text})")
        );
    }

    #[test]
    fn plan_new_names_the_packet_that_has_no_judge() {
        let mut bad = packet("b", &[0]);
        bad.judges.clear();
        let text = message(Plan::new(vec![packet("a", &[]), bad]).unwrap_err());
        assert_eq!(
            text,
            "harness.plan: a packet has no judge (packet=1, count=0)"
        );
    }

    #[test]
    fn plan_new_refuses_a_dependency_that_is_not_an_earlier_packet() {
        // On itself, on a later packet and past the end: all three would make
        // a cycle or an unknown reference possible.
        for dependency in [1u32, 2, 99] {
            let text =
                message(Plan::new(vec![packet("a", &[]), packet("b", &[dependency])]).unwrap_err());
            assert_eq!(
                text,
                format!(
                    "harness.plan: a dependency is not an earlier packet \
                     (packet=1, dependency={dependency})"
                )
            );
        }
        let text = message(Plan::new(vec![packet("a", &[0])]).unwrap_err());
        assert!(text.contains("(packet=0, dependency=0)"), "{text}");
    }

    #[test]
    fn plan_new_refuses_unsorted_and_repeated_dependencies() {
        let three = vec![packet("a", &[]), packet("b", &[]), packet("c", &[1, 0])];
        let text = message(Plan::new(three).unwrap_err());
        assert!(
            text.contains("(packet=2, dependency=0, previous=1)"),
            "{text}"
        );
        let twice = vec![packet("a", &[]), packet("b", &[0, 0])];
        let text = message(Plan::new(twice).unwrap_err());
        assert!(
            text.contains("(packet=1, dependency=0, previous=0)"),
            "{text}"
        );
    }

    #[test]
    fn plan_new_refuses_an_empty_plan_and_one_over_the_packet_limit() {
        let text = message(Plan::new(Vec::new()).unwrap_err());
        assert_eq!(
            text,
            "harness.plan: a plan needs at least one packet (count=0)"
        );
        let many: Vec<Packet> = (0..=MAX_PACKETS).map(|_| packet("p", &[])).collect();
        let text = message(Plan::new(many).unwrap_err());
        assert_eq!(
            text,
            format!(
                "harness.plan: more packets than the limit (count={}, max={MAX_PACKETS})",
                MAX_PACKETS + 1
            )
        );
        let exactly: Vec<Packet> = (0..MAX_PACKETS).map(|_| packet("p", &[])).collect();
        assert_eq!(Plan::new(exactly).unwrap().packets().len(), MAX_PACKETS);
    }

    #[test]
    fn plan_new_refuses_an_empty_program_and_names_the_packet() {
        let mut bad = packet("b", &[]);
        set_program(&mut bad, Vec::new());
        let text = message(Plan::new(vec![packet("a", &[]), bad]).unwrap_err());
        assert_eq!(
            text,
            "harness.plan: the program is empty (packet=1, count=0)"
        );
    }

    #[test]
    fn plan_new_refuses_judges_that_cannot_decide() {
        let cases = [
            (
                JudgeKind::OutputContains(Vec::new()),
                "the needle is empty, so every output contains it",
            ),
            (
                JudgeKind::OutputLengthWithin { lo: 5, hi: 4 },
                "lo is above hi, so no output has that length",
            ),
            (
                JudgeKind::OutputLengthWithin {
                    lo: 0,
                    hi: u64::MAX,
                },
                "the range holds every length, so every output passes",
            ),
        ];
        for (judge, why) in cases {
            let mut bad = packet("a", &[]);
            bad.judges = vec![exit_zero(), judge];
            let text = message(Plan::new(vec![bad]).unwrap_err());
            assert_eq!(
                text,
                format!(
                    "harness.plan: a judge cannot decide anything (packet=0, judge=1, why={why})"
                )
            );
        }
        let mut fine = packet("a", &[]);
        fine.judges = vec![JudgeKind::OutputLengthWithin { lo: 0, hi: 0 }];
        assert!(Plan::new(vec![fine]).is_ok());
    }

    #[test]
    fn plan_new_enforces_every_size_limit_at_the_limit_and_one_over() {
        let at_limit = |f: &dyn Fn(&mut Packet)| {
            let mut p = packet("a", &[]);
            f(&mut p);
            Plan::new(vec![p])
        };
        assert!(at_limit(&|p| p.label = vec![b'x'; MAX_LABEL_BYTES]).is_ok());
        let text = message(at_limit(&|p| p.label = vec![b'x'; MAX_LABEL_BYTES + 1]).unwrap_err());
        assert!(
            text.contains("(packet=0, field=label, len=129, max=128)"),
            "{text}"
        );

        assert!(at_limit(&|p| set_program(p, vec![b'/'; MAX_FIELD_BYTES])).is_ok());
        let text =
            message(at_limit(&|p| set_program(p, vec![b'/'; MAX_FIELD_BYTES + 1])).unwrap_err());
        assert!(text.contains("field=program, len=4097, max=4096"), "{text}");

        let text =
            message(at_limit(&|p| set_args(p, vec![vec![b'a'; MAX_FIELD_BYTES + 1]])).unwrap_err());
        assert!(text.contains("field=argument"), "{text}");
        let text = message(
            at_limit(&|p| p.judges = vec![JudgeKind::OutputContains(vec![1; MAX_FIELD_BYTES + 1])])
                .unwrap_err(),
        );
        assert!(text.contains("field=needle"), "{text}");

        assert!(at_limit(&|p| set_args(p, vec![Vec::new(); MAX_ARGUMENTS])).is_ok());
        let text =
            message(at_limit(&|p| set_args(p, vec![Vec::new(); MAX_ARGUMENTS + 1])).unwrap_err());
        assert!(text.contains("count=257, max=256"), "{text}");

        assert!(at_limit(&|p| p.judges = vec![exit_zero(); MAX_JUDGES]).is_ok());
        let text =
            message(at_limit(&|p| p.judges = vec![exit_zero(); MAX_JUDGES + 1]).unwrap_err());
        assert!(text.contains("count=17, max=16"), "{text}");
    }

    #[test]
    fn plan_new_enforces_the_budget_limits() {
        let with = |tool_calls, wall_millis| {
            let mut p = packet("a", &[]);
            p.budget = Budget {
                tool_calls,
                wall_millis,
            };
            Plan::new(vec![p])
        };
        assert!(with(1, 1).is_ok());
        assert!(with(1, MAX_WALL_MILLIS).is_ok());
        assert!(message(with(0, 1).unwrap_err()).contains("(packet=0, tool_calls=0)"));
        assert!(message(with(1, 0).unwrap_err()).contains("(packet=0, wall_millis=0)"));
        assert!(message(with(1, MAX_WALL_MILLIS + 1).unwrap_err())
            .contains("wall_millis=86400001, max=86400000"));
    }

    #[test]
    fn plan_new_refuses_more_dependencies_than_the_limit() {
        let mut packets: Vec<Packet> = (0..=MAX_DEPENDENCIES + 1)
            .map(|_| packet("p", &[]))
            .collect();
        let last = packets.len();
        packets.push(packet(
            "q",
            &(0..=MAX_DEPENDENCIES as u32).collect::<Vec<_>>(),
        ));
        let text = message(Plan::new(packets).unwrap_err());
        assert!(
            text.contains(&format!("(packet={last}, count=65, max=64)")),
            "{text}"
        );
    }

    fn sample_plan() -> Plan {
        let mut third = packet("third", &[0, 1]);
        third.judges = vec![
            JudgeKind::OutputContains(b"needle".to_vec()),
            JudgeKind::OutputLengthWithin { lo: 1, hi: 90 },
            JudgeKind::OutputDigestEquals(Digest32([7; 32])),
            JudgeKind::ExitCodeEquals(-3),
        ];
        Plan::new(vec![packet("first", &[]), packet("second", &[0]), third]).unwrap()
    }

    #[test]
    fn a_plan_decodes_to_the_value_that_was_encoded_and_to_the_same_bytes() {
        let plan = sample_plan();
        let bytes = plan.encode();
        assert_eq!(&bytes[..15], b"om-harness-plan");
        assert_eq!(&bytes[15..17], &[2, 0]);
        assert_eq!(&bytes[17..21], &[3, 0, 0, 0]);
        let back = Plan::decode(&bytes).unwrap();
        assert_eq!(back, plan);
        assert_eq!(back.encode(), bytes);
    }

    #[test]
    fn a_plan_encoding_is_its_header_and_its_packets_encodings_in_order() {
        let plan = sample_plan();
        let mut expected = Vec::new();
        expected.extend_from_slice(b"om-harness-plan");
        expected.extend_from_slice(&2u16.to_le_bytes());
        expected.extend_from_slice(&3u32.to_le_bytes());
        for p in plan.packets() {
            expected.extend_from_slice(&p.encode());
        }
        expected.extend_from_slice(&0u32.to_le_bytes()); // no capability
        assert_eq!(plan.encode(), expected);
    }

    #[test]
    fn a_packet_encodes_to_exactly_the_documented_bytes() {
        let p = Packet {
            label: b"L".to_vec(),
            dependencies: vec![],
            judges: vec![JudgeKind::ExitCodeEquals(-2)],
            action: Action::Process(Command {
                program: b"/p".to_vec(),
                args: vec![b"a".to_vec()],
            }),
            budget: Budget {
                tool_calls: 3,
                wall_millis: 258,
            },
        };
        let expected: Vec<u8> = [
            &[1, 0, 0, 0, b'L'][..],             // label
            &[0, 0, 0, 0][..],                   // dependency count
            &[1, 0, 0, 0][..],                   // judge count
            &[0x01, 0xfe, 0xff, 0xff, 0xff][..], // exit code equals -2
            &[0x01][..],                         // action: process
            &[2, 0, 0, 0, b'/', b'p'][..],       // program
            &[1, 0, 0, 0][..],                   // argument count
            &[1, 0, 0, 0, b'a'][..],             // argument
            &[3, 0, 0, 0][..],                   // tool calls
            &[2, 1, 0, 0, 0, 0, 0, 0][..],       // wall millis 258
        ]
        .concat();
        assert_eq!(p.encode(), expected);
    }

    #[test]
    fn every_judge_kind_has_its_documented_tag_and_layout() {
        assert_eq!(JudgeKind::ExitCodeEquals(1).encode(), [1, 1, 0, 0, 0]);
        let mut digest_judge = vec![2];
        digest_judge.extend_from_slice(&[9; 32]);
        assert_eq!(
            JudgeKind::OutputDigestEquals(Digest32([9; 32])).encode(),
            digest_judge
        );
        assert_eq!(
            JudgeKind::OutputContains(b"ab".to_vec()).encode(),
            [3, 2, 0, 0, 0, b'a', b'b']
        );
        let mut range = vec![4];
        range.extend_from_slice(&5u64.to_le_bytes());
        range.extend_from_slice(&6u64.to_le_bytes());
        assert_eq!(
            JudgeKind::OutputLengthWithin { lo: 5, hi: 6 }.encode(),
            range
        );
    }

    #[test]
    fn decode_refuses_input_that_ends_inside_a_field_at_that_fields_offset() {
        let bytes = sample_plan().encode();
        // Header only: the packet count would start at offset 17.
        let text = message(Plan::decode(&bytes[..17]).unwrap_err());
        assert!(
            text.starts_with(
                "harness.decode: input ends inside a field (offset=17, field=packet count"
            ),
            "{text}"
        );
        // Not even the header: the version field starts at 15.
        let text = message(Plan::decode(&bytes[..16]).unwrap_err());
        assert!(text.contains("(offset=15, field=version"), "{text}");
        // Empty input: the kind tag starts at 0.
        let text = message(Plan::decode(&[]).unwrap_err());
        assert!(text.contains("(offset=0, field=kind tag"), "{text}");
        // Every proper prefix is refused, and none panics.
        for cut in 0..bytes.len() {
            assert!(Plan::decode(&bytes[..cut]).is_err(), "cut={cut}");
        }
    }

    #[test]
    fn decode_refuses_a_trailing_byte_at_its_offset() {
        let mut bytes = sample_plan().encode();
        let end = bytes.len();
        bytes.push(0);
        let text = message(Plan::decode(&bytes).unwrap_err());
        assert_eq!(
            text,
            format!("harness.decode: bytes follow the end of the plan (offset={end}, extra=1)")
        );
    }

    #[test]
    fn decode_refuses_another_kind_at_offset_0_and_an_unknown_version_at_15() {
        let mut bytes = sample_plan().encode();
        bytes[16] = 2;
        let text = message(Plan::decode(&bytes).unwrap_err());
        assert_eq!(
            text,
            "harness.decode: unknown plan encoding version (offset=15, version=514, supported=2)"
        );
        let mut bytes = sample_plan().encode();
        bytes[15] = 3;
        bytes[16] = 0;
        let text = message(Plan::decode(&bytes).unwrap_err());
        assert!(
            text.contains("(offset=15, version=3, supported=2)"),
            "{text}"
        );
        let mut bytes = sample_plan().encode();
        bytes[0] = b'X';
        let text = message(Plan::decode(&bytes).unwrap_err());
        assert!(
            text.starts_with("harness.decode: the input is not a plan encoding (offset=0,"),
            "{text}"
        );
    }

    #[test]
    fn decode_refuses_an_unknown_judge_tag_at_the_tags_offset() {
        // header 17 + count 4 = 21; label (4+1); deps count 4; judge count 4.
        let bytes = Plan::new(vec![packet("a", &[])]).unwrap().encode();
        let judge_tag_at = 21 + 5 + 4 + 4;
        assert_eq!(bytes[judge_tag_at], 0x01);
        let mut bad = bytes.clone();
        bad[judge_tag_at] = 9;
        let text = message(Plan::decode(&bad).unwrap_err());
        assert_eq!(
            text,
            format!("harness.decode: unknown judge tag (offset={judge_tag_at}, tag=0x09)")
        );
    }

    #[test]
    fn decode_refuses_zero_judges_at_the_judge_count_and_a_forward_dependency_at_the_dependency() {
        let one = Plan::new(vec![packet("a", &[])]).unwrap().encode();
        let judge_count_at = 21 + 5 + 4;
        let mut zero = one.clone();
        zero[judge_count_at..judge_count_at + 4].copy_from_slice(&0u32.to_le_bytes());
        let text = message(Plan::decode(&zero).unwrap_err());
        assert_eq!(
            text,
            format!(
                "harness.decode: a packet has no judge (offset={judge_count_at}, packet=0, count=0)"
            )
        );

        // Two packets; the second one lists dependency 1, which is itself.
        let two = Plan::new(vec![packet("a", &[]), packet("b", &[0])])
            .unwrap()
            .encode();
        let second_at = 21 + packet("a", &[]).encode().len();
        let dependency_at = second_at + 5 + 4;
        assert_eq!(two[dependency_at..dependency_at + 4], 0u32.to_le_bytes());
        let mut forward = two.clone();
        forward[dependency_at..dependency_at + 4].copy_from_slice(&1u32.to_le_bytes());
        let text = message(Plan::decode(&forward).unwrap_err());
        assert_eq!(
            text,
            format!(
                "harness.decode: a dependency is not an earlier packet \
                 (offset={dependency_at}, packet=1, dependency=1)"
            )
        );
    }

    #[test]
    fn decode_and_new_refuse_the_same_plans() {
        let mut no_program = packet("a", &[]);
        set_program(&mut no_program, Vec::new());
        let mut vacuous = packet("a", &[]);
        vacuous.judges = vec![JudgeKind::OutputContains(Vec::new())];
        let mut no_calls = packet("a", &[]);
        no_calls.budget.tool_calls = 0;
        let mut slow = packet("a", &[]);
        slow.budget.wall_millis = MAX_WALL_MILLIS + 1;
        let unordered = packet("c", &[1, 0]);
        let cases: Vec<Vec<Packet>> = vec![
            vec![no_program],
            vec![vacuous],
            vec![no_calls],
            vec![slow],
            vec![packet("a", &[]), packet("b", &[]), unordered],
            vec![packet("a", &[1])],
        ];
        for packets in cases {
            let by_new = Plan::new(packets.clone()).unwrap_err();
            let by_decode =
                Plan::decode(&encode_plan(&packets, &CapabilitySet::empty())).unwrap_err();
            let (a, b) = (message(by_new), message(by_decode));
            // Same rule: the text after the site, up to the detail list.
            let rule = |t: &str| {
                t.split(" (")
                    .next()
                    .unwrap()
                    .split(": ")
                    .nth(1)
                    .unwrap()
                    .to_string()
            };
            assert_eq!(rule(&a), rule(&b), "{a} / {b}");
            assert!(b.contains("(offset="), "{b}");
            assert!(a.contains("(packet=") || a.contains("(count="), "{a}");
        }
    }

    #[test]
    fn decode_refuses_a_count_above_the_limit_before_allocating_for_it() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(PLAN_MAGIC);
        bytes.extend_from_slice(&PLAN_VERSION.to_le_bytes());
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        let text = message(Plan::decode(&bytes).unwrap_err());
        assert_eq!(
            text,
            "harness.decode: more packets than the limit (offset=17, count=4294967295, max=1024)"
        );
        bytes.truncate(17);
        bytes.extend_from_slice(&0u32.to_le_bytes());
        let text = message(Plan::decode(&bytes).unwrap_err());
        assert_eq!(
            text,
            "harness.decode: a plan needs at least one packet (offset=17, count=0)"
        );
    }

    fn sample_body() -> ReceiptBody {
        ReceiptBody {
            plan: Digest32([1; 32]),
            packet: 2,
            attempt: 3,
            outcome: Outcome::Fail,
            executor: Digest32([4; 32]),
            termination: Termination::Ran(Ended::Exited(-7)),
            output: Digest32([5; 32]),
            output_len: 600,
            judges: vec![
                JudgeVerdict {
                    definition: Digest32([6; 32]),
                    verdict: Verdict::Pass,
                },
                JudgeVerdict {
                    definition: Digest32([7; 32]),
                    verdict: Verdict::Fail,
                },
            ],
            tool_calls_used: 1,
            dispatch: Dispatch::Process,
            refusal: None,
            prev: Digest32([8; 32]),
            seq: 41,
        }
    }

    #[test]
    fn a_receipt_body_encodes_to_the_documented_layout() {
        let body = sample_body();
        let bytes = body.encode();
        let mut expected = Vec::new();
        expected.extend_from_slice(b"om-harness-receipt");
        expected.extend_from_slice(&[2, 0]);
        expected.extend_from_slice(&[1; 32]);
        expected.extend_from_slice(&[2, 0, 0, 0]);
        expected.extend_from_slice(&[3, 0, 0, 0]);
        expected.push(0x02);
        expected.extend_from_slice(&[4; 32]);
        expected.extend_from_slice(&[0x03, 0xf9, 0xff, 0xff, 0xff]);
        expected.extend_from_slice(&[5; 32]);
        expected.extend_from_slice(&600u64.to_le_bytes());
        expected.extend_from_slice(&[2, 0, 0, 0]);
        expected.extend_from_slice(&[6; 32]);
        expected.push(0x01);
        expected.extend_from_slice(&[7; 32]);
        expected.push(0x02);
        expected.extend_from_slice(&[1, 0, 0, 0]);
        expected.push(0x01); // dispatch: process
        expected.push(0x01); // refusal: none
        expected.extend_from_slice(&[8; 32]);
        expected.extend_from_slice(&41u64.to_le_bytes());
        assert_eq!(bytes, expected);
        assert_eq!(ReceiptBody::decode(&bytes, 0).unwrap(), body);
    }

    #[test]
    fn every_termination_and_outcome_survives_a_round_trip() {
        let terminations = [
            Termination::NotRun,
            Termination::Refused,
            Termination::Ran(Ended::Exited(0)),
            Termination::Ran(Ended::Exited(i32::MIN)),
            Termination::Ran(Ended::Signaled),
            Termination::Ran(Ended::TimedOut),
            Termination::Ran(Ended::OutputLimit),
        ];
        for termination in terminations {
            for outcome in [Outcome::Pass, Outcome::Fail, Outcome::Escalate] {
                let mut body = sample_body();
                body.termination = termination;
                body.outcome = outcome;
                let bytes = body.encode();
                assert_eq!(ReceiptBody::decode(&bytes, 0).unwrap(), body);
            }
        }
    }

    #[test]
    fn receipt_decoding_refuses_with_the_offset_shifted_by_the_base() {
        let bytes = sample_body().encode();
        // The outcome tag is at 18 + 2 + 32 + 4 + 4 = 60.
        let mut bad = bytes.clone();
        bad[60] = 0;
        let text = message(ReceiptBody::decode(&bad, 0).unwrap_err());
        assert_eq!(
            text,
            "harness.decode: unknown outcome tag (offset=60, tag=0x00)"
        );
        let text = message(ReceiptBody::decode(&bad, 1000).unwrap_err());
        assert_eq!(
            text,
            "harness.decode: unknown outcome tag (offset=1060, tag=0x00)"
        );
        // Termination tag at 60 + 1 + 32 = 93; verdict tag of judge 0 after
        // the output digest (32), output length (8), judge count (4), digest (32).
        let mut bad = bytes.clone();
        bad[93] = 9;
        assert!(message(ReceiptBody::decode(&bad, 0).unwrap_err())
            .contains("unknown termination tag (offset=93, tag=0x09)"));
        let verdict_at = 93 + 5 + 32 + 8 + 4 + 32;
        let mut bad = bytes.clone();
        bad[verdict_at] = 3;
        assert!(
            message(ReceiptBody::decode(&bad, 0).unwrap_err()).contains(&format!(
                "unknown verdict tag (offset={verdict_at}, tag=0x03)"
            ))
        );
        let mut bad = bytes.clone();
        bad.push(0);
        let end = bytes.len();
        assert!(message(ReceiptBody::decode(&bad, 0).unwrap_err())
            .contains(&format!("(offset={end}, extra=1)")));
        let mut bad = bytes.clone();
        bad[18] = 9;
        assert!(message(ReceiptBody::decode(&bad, 0).unwrap_err())
            .contains("unknown receipt encoding version (offset=18, version=9, supported=2)"));
        for cut in 0..bytes.len() {
            assert!(ReceiptBody::decode(&bytes[..cut], 0).is_err(), "cut={cut}");
        }
    }

    #[test]
    fn a_receipt_with_more_verdicts_than_the_limit_is_refused_at_the_count() {
        let mut body = sample_body();
        body.judges = (0..=MAX_JUDGES)
            .map(|i| JudgeVerdict {
                definition: Digest32([i as u8; 32]),
                verdict: Verdict::Pass,
            })
            .collect();
        let text = message(ReceiptBody::decode(&body.encode(), 0).unwrap_err());
        let count_at = 18 + 2 + 32 + 4 + 4 + 1 + 32 + 5 + 32 + 8;
        assert_eq!(
            text,
            format!(
                "harness.decode: more judge verdicts than the limit \
                 (offset={count_at}, count=17, max=16)"
            )
        );
    }

    // ------------------------------------------------ tool calls and grants

    fn tool(n: u8) -> ToolId {
        ToolId {
            name: Digest32([n; 32]),
            schema: Digest32([n.wrapping_add(100); 32]),
        }
    }

    fn tool_packet(label: &str, deps: &[u32], n: u8, args: &[u8]) -> Packet {
        let mut p = packet(label, deps);
        p.judges = vec![JudgeKind::OutputContains(b"x".to_vec())];
        p.action = Action::Tool(ToolCall {
            tool: tool(n),
            args: args.to_vec(),
        });
        p
    }

    fn grant(n: u8) -> Capability {
        Capability {
            executor: Digest32([200; 32]),
            tool: tool(n),
            max_calls: 3,
            max_wall_millis: 5000,
            max_output_bytes: 4096,
        }
    }

    #[test]
    fn a_tool_packet_encodes_to_exactly_the_documented_bytes() {
        let p = tool_packet("T", &[], 1, b"{}");
        let expected: Vec<u8> = [
            &[1, 0, 0, 0, b'T'][..],
            &[0, 0, 0, 0][..],
            &[1, 0, 0, 0][..],
            &[0x03, 1, 0, 0, 0, b'x'][..],
            &[0x02][..],
            &[1u8; 32][..],
            &[101u8; 32][..],
            &[2, 0, 0, 0, b'{', b'}'][..],
            &[1, 0, 0, 0][..],
            &1000u64.to_le_bytes()[..],
        ]
        .concat();
        assert_eq!(p.encode(), expected);
    }

    #[test]
    fn a_plan_with_tool_packets_and_grants_round_trips_and_the_grants_are_in_the_bytes() {
        let caps = CapabilitySet::new(vec![grant(7), grant(2)]).unwrap();
        // Sorted by tool whatever the order given.
        assert_eq!(caps.grants()[0].tool, tool(2));
        assert_eq!(caps.grants()[1].tool, tool(7));
        let plan = Plan::with_capabilities(
            vec![packet("p", &[]), tool_packet("t", &[0], 2, b"{\"a\":1}")],
            caps.clone(),
        )
        .unwrap();
        let bytes = plan.encode();
        assert_eq!(Plan::decode(&bytes).unwrap(), plan);
        assert_eq!(Plan::decode(&bytes).unwrap().encode(), bytes);
        // The grants are the tail of the plan's bytes: 4 + 2 * 116.
        let tail = &bytes[bytes.len() - 4 - 2 * 116..];
        assert_eq!(&tail[..4], &2u32.to_le_bytes());
        assert_eq!(&tail[4..120], &caps.grants()[0].encode()[..]);
        // A plan with other grants has other bytes.
        let other = Plan::with_capabilities(
            plan.packets().to_vec(),
            CapabilitySet::new(vec![grant(2)]).unwrap(),
        )
        .unwrap();
        assert_ne!(other.encode(), bytes);
        assert_eq!(caps.find(&tool(7)).map(|(i, _)| i), Some(1));
        assert!(caps.find(&tool(3)).is_none());
    }

    #[test]
    fn version_1_plan_and_receipt_bytes_are_refused_with_the_version_named() {
        let mut bytes = sample_plan().encode();
        bytes[15] = 1;
        bytes[16] = 0;
        let text = message(Plan::decode(&bytes).unwrap_err());
        assert_eq!(
            text,
            "harness.decode: unknown plan encoding version (offset=15, version=1, supported=2)"
        );
        let mut bytes = sample_body().encode();
        bytes[18] = 1;
        bytes[19] = 0;
        let text = message(ReceiptBody::decode(&bytes, 0).unwrap_err());
        assert_eq!(
            text,
            "harness.decode: unknown receipt encoding version (offset=18, version=1, supported=2)"
        );
    }

    #[test]
    fn a_tool_packet_may_not_have_an_exit_code_judge() {
        let mut p = tool_packet("t", &[], 1, b"{}");
        p.judges = vec![JudgeKind::OutputContains(b"x".to_vec()), exit_zero()];
        let text = message(Plan::new(vec![p.clone()]).unwrap_err());
        assert_eq!(
            text,
            "harness.plan: a judge cannot decide anything (packet=0, judge=1, \
             why=a tool call has no exit code, so this judge can never pass)"
        );
        // The decoder refuses the same bytes, at the action tag.
        let bytes = encode_plan(&[p], &CapabilitySet::empty());
        let text = message(Plan::decode(&bytes).unwrap_err());
        let action_at = 21 + 5 + 4 + 4 + 6 + 5;
        assert!(
            text.starts_with(&format!(
                "harness.decode: a judge cannot decide anything (offset={action_at}, packet=0, judge=1"
            )),
            "{text}"
        );
    }

    #[test]
    fn tool_arguments_are_bounded_at_the_limit_and_one_over() {
        let ok = tool_packet("t", &[], 1, &vec![b'a'; MAX_TOOL_ARGUMENT_BYTES]);
        assert!(Plan::new(vec![ok]).is_ok());
        let big = tool_packet("t", &[], 1, &vec![b'a'; MAX_TOOL_ARGUMENT_BYTES + 1]);
        let text = message(Plan::new(vec![big]).unwrap_err());
        assert!(
            text.contains("field=tool arguments, len=1048577, max=1048576"),
            "{text}"
        );
    }

    #[test]
    fn capability_rules_each_refuse_with_the_grant_named() {
        let cases: Vec<(Capability, &str)> = vec![
            (
                Capability {
                    executor: Digest32::ZERO,
                    ..grant(1)
                },
                "the executor identity is zero",
            ),
            (
                Capability {
                    max_calls: 0,
                    ..grant(1)
                },
                "max_calls is 0",
            ),
            (
                Capability {
                    max_calls: MAX_GRANT_CALLS + 1,
                    ..grant(1)
                },
                "max_calls is above the limit",
            ),
            (
                Capability {
                    max_wall_millis: 0,
                    ..grant(1)
                },
                "max_wall_millis is 0",
            ),
            (
                Capability {
                    max_wall_millis: MAX_WALL_MILLIS + 1,
                    ..grant(1)
                },
                "max_wall_millis is above the limit",
            ),
            (
                Capability {
                    max_output_bytes: 0,
                    ..grant(1)
                },
                "max_output_bytes is 0",
            ),
            (
                Capability {
                    max_output_bytes: MAX_GRANT_OUTPUT_BYTES + 1,
                    ..grant(1)
                },
                "max_output_bytes is above the limit",
            ),
        ];
        for (bad, why) in cases {
            let text = message(CapabilitySet::new(vec![grant(0), bad]).unwrap_err());
            assert!(
                text.starts_with(
                    "harness.capability: a capability cannot be used (capability=1, why="
                ),
                "{text}"
            );
            assert!(text.contains(why), "{text} / {why}");
        }
        let text = message(CapabilitySet::new(vec![grant(5), grant(5)]).unwrap_err());
        assert!(
            text.contains("tool is granted twice (capability=1)"),
            "{text}"
        );
        let many: Vec<Capability> = (0..=MAX_CAPABILITIES)
            .map(|i| Capability {
                tool: ToolId {
                    name: Digest32([(i % 256) as u8; 32]),
                    schema: Digest32([(i / 256) as u8; 32]),
                },
                ..grant(0)
            })
            .collect();
        let text = message(CapabilitySet::new(many).unwrap_err());
        assert!(text.contains("count=257, max=256"), "{text}");
    }

    #[test]
    fn the_decoder_refuses_unsorted_and_repeated_grants_and_a_bad_grant_at_its_offset() {
        let plan = Plan::with_capabilities(
            vec![packet("p", &[])],
            CapabilitySet::new(vec![grant(1), grant(2)]).unwrap(),
        )
        .unwrap();
        let bytes = plan.encode();
        let first_at = bytes.len() - 2 * 116;
        // Swap the two grants: now descending.
        let mut swapped = bytes[..first_at].to_vec();
        swapped.extend_from_slice(&bytes[first_at + 116..]);
        swapped.extend_from_slice(&bytes[first_at..first_at + 116]);
        let text = message(Plan::decode(&swapped).unwrap_err());
        assert!(
            text.starts_with(&format!(
                "harness.decode: capabilities are not strictly ascending by tool, or a tool is granted twice (offset={}, capability=1)",
                first_at + 116
            )),
            "{text}"
        );
        // Zero the executor of the first grant.
        let mut zero = bytes.clone();
        zero[first_at..first_at + 32].fill(0);
        let text = message(Plan::decode(&zero).unwrap_err());
        assert!(
            text.starts_with(&format!(
                "harness.decode: a capability cannot be used (offset={first_at}, capability=0"
            )),
            "{text}"
        );
        // A count above the limit is refused at the count.
        let mut many = bytes.clone();
        many[first_at - 4..first_at].copy_from_slice(&u32::MAX.to_le_bytes());
        let text = message(Plan::decode(&many).unwrap_err());
        assert!(
            text.contains(&format!(
                "more capabilities than the limit (offset={}, count=4294967295, max=256)",
                first_at - 4
            )),
            "{text}"
        );
        for cut in 0..bytes.len() {
            assert!(Plan::decode(&bytes[..cut]).is_err(), "cut={cut}");
        }
    }

    #[test]
    fn an_unknown_action_tag_is_refused_at_the_tag() {
        let bytes = Plan::new(vec![packet("a", &[])]).unwrap().encode();
        let at = 21 + 5 + 4 + 4 + 5;
        assert_eq!(bytes[at], 0x01);
        let mut bad = bytes.clone();
        bad[at] = 3;
        let text = message(Plan::decode(&bad).unwrap_err());
        assert_eq!(
            text,
            format!("harness.decode: unknown action tag (offset={at}, tag=0x03)")
        );
    }

    fn tool_dispatch(grant: Option<GrantUse>) -> Dispatch {
        Dispatch::Tool {
            tool: tool(4),
            args: Digest32([9; 32]),
            args_len: 17,
            grant,
        }
    }

    #[test]
    fn a_tool_receipt_and_an_attempt_round_trip_in_the_documented_layout() {
        let mut body = sample_body();
        body.termination = Termination::Ran(Ended::ToolFailed);
        body.dispatch = tool_dispatch(Some(GrantUse {
            capability: 3,
            ordinal: 2,
        }));
        body.refusal = None;
        let bytes = body.encode();
        assert_eq!(ReceiptBody::decode(&bytes, 0).unwrap(), body);
        let tail = [
            &[0x02][..],
            &[4u8; 32][..],
            &[104u8; 32][..],
            &[9u8; 32][..],
            &17u64.to_le_bytes()[..],
            &[0x02][..],
            &3u32.to_le_bytes()[..],
            &2u32.to_le_bytes()[..],
            &[0x01][..],
            &[8u8; 32][..],
            &41u64.to_le_bytes()[..],
        ]
        .concat();
        assert!(bytes.ends_with(&tail));

        let attempt = AttemptBody {
            plan: Digest32([1; 32]),
            packet: 2,
            attempt: 1,
            executor: Digest32([4; 32]),
            dispatch: body.dispatch,
            prev: Digest32([8; 32]),
            seq: 40,
        };
        let abytes = attempt.encode();
        assert_eq!(&abytes[..18], b"om-harness-attempt");
        assert_eq!(&abytes[18..20], &[1, 0]);
        assert_eq!(AttemptBody::decode(&abytes, 0).unwrap(), attempt);
        for cut in 0..abytes.len() {
            assert!(AttemptBody::decode(&abytes[..cut], 0).is_err(), "cut={cut}");
        }
        // A receipt is not an attempt and the reverse.
        assert!(message(AttemptBody::decode(&bytes, 0).unwrap_err()).contains("not a attempt"));
        assert!(message(ReceiptBody::decode(&abytes, 0).unwrap_err()).contains("not a receipt"));
    }

    #[test]
    fn every_refusal_kind_and_termination_tag_round_trips() {
        for kind in [
            RefusalKind::NoGrant,
            RefusalKind::GrantExhausted,
            RefusalKind::ExecutorNotAttached,
            RefusalKind::ToolNotOffered,
            RefusalKind::ExecutorFailed,
        ] {
            let mut body = sample_body();
            body.termination = Termination::Refused;
            body.refusal = Some(kind);
            body.dispatch = tool_dispatch(None);
            assert_eq!(ReceiptBody::decode(&body.encode(), 0).unwrap(), body);
        }
        assert!(RefusalKind::ExecutorFailed.reached_executor());
        assert!(!RefusalKind::NoGrant.reached_executor());
        assert!(!RefusalKind::GrantExhausted.reached_executor());
        assert!(!RefusalKind::ExecutorNotAttached.reached_executor());
        assert!(!RefusalKind::ToolNotOffered.reached_executor());
        for ended in [Ended::ToolReturned, Ended::ToolFailed] {
            let mut body = sample_body();
            body.termination = Termination::Ran(ended);
            assert_eq!(ReceiptBody::decode(&body.encode(), 0).unwrap(), body);
        }
    }

    #[test]
    fn dispatch_refusals_name_the_tag_and_the_zero_ordinal_and_the_zero_executor() {
        let attempt = AttemptBody {
            plan: Digest32([1; 32]),
            packet: 0,
            attempt: 1,
            executor: Digest32([4; 32]),
            dispatch: tool_dispatch(Some(GrantUse {
                capability: 0,
                ordinal: 1,
            })),
            prev: Digest32::ZERO,
            seq: 0,
        };
        let bytes = attempt.encode();
        // magic 18 + version 2 + plan 32 + packet 4 + attempt 4 = 60.
        let executor_at = 60;
        let dispatch_at = executor_at + 32;
        let mut bad = bytes.clone();
        bad[executor_at..executor_at + 32].fill(0);
        let text = message(AttemptBody::decode(&bad, 0).unwrap_err());
        assert!(
            text.starts_with(&format!(
                "harness.decode: an attempt names no executor (offset={executor_at},"
            )),
            "{text}"
        );
        let mut bad = bytes.clone();
        bad[dispatch_at] = 9;
        let text = message(AttemptBody::decode(&bad, 0).unwrap_err());
        assert_eq!(
            text,
            format!("harness.decode: unknown dispatch tag (offset={dispatch_at}, tag=0x09)")
        );
        // dispatch tag 1 + tool 64 + args 32 + len 8 = 105, then the grant tag.
        let grant_at = dispatch_at + 105;
        assert_eq!(bytes[grant_at], 0x02);
        let mut bad = bytes.clone();
        bad[grant_at] = 7;
        let text = message(AttemptBody::decode(&bad, 0).unwrap_err());
        assert_eq!(
            text,
            format!("harness.decode: unknown grant tag (offset={grant_at}, tag=0x07)")
        );
        let ordinal_at = grant_at + 1 + 4;
        let mut bad = bytes.clone();
        bad[ordinal_at..ordinal_at + 4].fill(0);
        let text = message(AttemptBody::decode(&bad, 0).unwrap_err());
        assert_eq!(
            text,
            format!("harness.decode: a grant ordinal is 0 (offset={ordinal_at}, ordinal=0)")
        );
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(message(AttemptBody::decode(&bad, 0).unwrap_err()).contains("extra=1"));
    }
}
