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
//! - the program is not empty; every byte field is at most
//!   [`MAX_FIELD_BYTES`]; a budget allows at least one tool call and between 1
//!   and [`MAX_WALL_MILLIS`] milliseconds.
//!
//! A refusal has the shape `<site>: <what is wrong> (<key>=<value>, ...)`.
//! [`Plan::new`] names the packet (`harness.plan: ... (packet=3, ...)`);
//! decoding names the byte offset (`harness.decode: ... (offset=57, ...)`).
//!
//! # The canonical encoding, `om-harness-plan-v1` and `om-harness-receipt-v1`
//!
//! Integers are fixed width and little-endian (`i32` is two's complement).
//! A `bytes` field is a `u32` length and then that many bytes. A list is a
//! `u32` count and then its elements. A `digest` is 32 raw bytes. Every enum
//! is one tag byte, and tag 0 is never used. Offsets below are the offsets the
//! decoder reports, counted from the first byte of the input.
//!
//! ```text
//! plan      = "om-harness-plan" (15 bytes)  version:u16 (=1)
//!             packet_count:u32 (1 ..= 1024)  packet*
//! packet    = label:bytes (<= 128)
//!             dependency_count:u32 (<= 64)  dependency:u32*   (strictly ascending, each < own index)
//!             judge_count:u32 (1 ..= 16)    judge*
//!             program:bytes (1 ..= 4096)
//!             argument_count:u32 (<= 256)   argument:bytes (<= 4096)*
//!             tool_calls:u32 (>= 1)  wall_millis:u64 (1 ..= 86_400_000)
//! judge     = 0x01 code:i32                      exit code equals code
//!           | 0x02 digest                        output digest equals digest
//!           | 0x03 needle:bytes (1 ..= 4096)     output contains needle
//!           | 0x04 lo:u64 hi:u64                 lo <= output length <= hi, not (0, u64::MAX)
//!
//! receipt   = "om-harness-receipt" (18 bytes)  version:u16 (=1)
//!             plan:digest  packet:u32  attempt:u32  outcome:u8
//!             executor:digest  termination  output:digest  output_len:u64
//!             judge_count:u32 (<= 16)  (definition:digest verdict:u8)*
//!             tool_calls_used:u32  prev:digest  seq:u64
//! outcome   = 0x01 pass | 0x02 fail | 0x03 escalate
//! verdict   = 0x01 pass | 0x02 fail
//! termination = 0x01 not run | 0x02 refused | 0x03 exited code:i32
//!             | 0x04 signaled | 0x05 timed out | 0x06 output limit
//! ```
//!
//! The first bytes name the kind and the version. A decoder refuses another
//! kind at offset 0 and an unknown version at offset 15 (plan) or 18
//! (receipt). It refuses, with the offset: input that ends inside a field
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
pub const PLAN_VERSION: u16 = 1;
/// First bytes of a receipt body encoding.
pub const RECEIPT_MAGIC: &[u8; 18] = b"om-harness-receipt";
/// The receipt body encoding version this build writes and reads.
pub const RECEIPT_VERSION: u16 = 1;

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
    pub command: Command,
    pub budget: Budget,
}

/// An ordered list of packets that has passed every rule in the module
/// documentation. The fields are private: an unchecked plan cannot exist.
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
}

/// One judge's recorded decision in a receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JudgeVerdict {
    /// The digest of the judge's definition (`om-harness` states the scheme).
    pub definition: Digest32,
    pub verdict: Verdict,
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
    /// The digest of the previous receipt in the log, zero for the first.
    pub prev: Digest32,
    /// 0 for the first receipt of a log, then consecutive.
    pub seq: u64,
}

// ------------------------------------------------------------------ faults

fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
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
    check_program(packet.command.program.len() as u64)?;
    check_argument_count(packet.command.args.len() as u64)?;
    for arg in &packet.command.args {
        check_len("argument", arg.len() as u64, MAX_FIELD_BYTES)?;
    }
    check_budget(&packet.budget)
}

// ------------------------------------------------------------------- write

fn put_u32(out: &mut Vec<u8>, n: usize) {
    // Every count and length written is held to a limit far below u32::MAX
    // before it reaches the encoder, except a receipt's judge list, which a
    // decoder refuses above MAX_JUDGES.
    out.extend_from_slice(&(n as u32).to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u32(out, bytes.len());
    out.extend_from_slice(bytes);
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
        put_bytes(&mut out, &self.command.program);
        put_u32(&mut out, self.command.args.len());
        for arg in &self.command.args {
            put_bytes(&mut out, arg);
        }
        out.extend_from_slice(&self.budget.tool_calls.to_le_bytes());
        out.extend_from_slice(&self.budget.wall_millis.to_le_bytes());
        out
    }
}

fn encode_packets(packets: &[Packet]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(PLAN_MAGIC);
    out.extend_from_slice(&PLAN_VERSION.to_le_bytes());
    put_u32(&mut out, packets.len());
    for packet in packets {
        out.extend_from_slice(&packet.encode());
    }
    out
}

impl Plan {
    /// Checks every rule in the module documentation. Refuses, naming the
    /// packet by index, the first packet that breaks one.
    pub fn new(packets: Vec<Packet>) -> Result<Plan, OmError> {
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
        Ok(Plan { packets })
    }

    /// The packets, in order. A packet's index is its identity.
    pub fn packets(&self) -> &[Packet] {
        &self.packets
    }

    /// The canonical encoding (the `plan` production above).
    pub fn encode(&self) -> Vec<u8> {
        encode_packets(&self.packets)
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
        r.finish("plan")?;
        // Every rule `Plan::new` applies was applied above, field by field,
        // through the same `check_*` functions.
        Ok(Plan { packets })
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
        let prev = r.digest("previous receipt digest")?;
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
            prev,
            seq,
        })
    }
}

// -------------------------------------------------------------------- read

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], base: usize) -> Self {
        Reader {
            bytes,
            pos: 0,
            base,
        }
    }

    /// The offset of the next byte, counted from the start of the stream.
    fn at(&self) -> usize {
        self.base + self.pos
    }

    fn refuse_at(&self, offset: usize, what: &str, detail: impl fmt::Display) -> OmError {
        refuse("harness.decode", what, format!("offset={offset}, {detail}"))
    }

    fn unknown_tag(&self, field: &str, offset: usize, tag: u8) -> OmError {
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

    fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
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

    fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.take(1, field)?[0])
    }

    fn u16(&mut self, field: &str) -> Result<u16, OmError> {
        let b = self.take(2, field)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        let b = self.take(4, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self, field: &str) -> Result<i32, OmError> {
        let b = self.take(4, field)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self, field: &str) -> Result<u64, OmError> {
        let b = self.take(8, field)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        let b = self.take(32, field)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(Digest32(a))
    }

    /// A `bytes` field no longer than `max`. The length is checked before
    /// the bytes are taken.
    fn bytes(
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

    fn header(&mut self, magic: &'static [u8], version: u16, kind: &str) -> Result<(), OmError> {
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

    fn finish(&self, kind: &str) -> Result<(), OmError> {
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
        command: Command { program, args },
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
            command: Command {
                program: b"/bin/echo".to_vec(),
                args: vec![b"hi".to_vec()],
            },
            budget: Budget {
                tool_calls: 1,
                wall_millis: 1000,
            },
        }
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
        bad.command.program.clear();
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

        assert!(at_limit(&|p| p.command.program = vec![b'/'; MAX_FIELD_BYTES]).is_ok());
        let text = message(
            at_limit(&|p| p.command.program = vec![b'/'; MAX_FIELD_BYTES + 1]).unwrap_err(),
        );
        assert!(text.contains("field=program, len=4097, max=4096"), "{text}");

        let text = message(
            at_limit(&|p| p.command.args = vec![vec![b'a'; MAX_FIELD_BYTES + 1]]).unwrap_err(),
        );
        assert!(text.contains("field=argument"), "{text}");
        let text = message(
            at_limit(&|p| p.judges = vec![JudgeKind::OutputContains(vec![1; MAX_FIELD_BYTES + 1])])
                .unwrap_err(),
        );
        assert!(text.contains("field=needle"), "{text}");

        assert!(at_limit(&|p| p.command.args = vec![Vec::new(); MAX_ARGUMENTS]).is_ok());
        let text = message(
            at_limit(&|p| p.command.args = vec![Vec::new(); MAX_ARGUMENTS + 1]).unwrap_err(),
        );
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
        assert_eq!(&bytes[15..17], &[1, 0]);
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
        expected.extend_from_slice(&1u16.to_le_bytes());
        expected.extend_from_slice(&3u32.to_le_bytes());
        for p in plan.packets() {
            expected.extend_from_slice(&p.encode());
        }
        assert_eq!(plan.encode(), expected);
    }

    #[test]
    fn a_packet_encodes_to_exactly_the_documented_bytes() {
        let p = Packet {
            label: b"L".to_vec(),
            dependencies: vec![],
            judges: vec![JudgeKind::ExitCodeEquals(-2)],
            command: Command {
                program: b"/p".to_vec(),
                args: vec![b"a".to_vec()],
            },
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
            "harness.decode: unknown plan encoding version (offset=15, version=513, supported=1)"
        );
        let mut bytes = sample_plan().encode();
        bytes[15] = 2;
        bytes[16] = 0;
        let text = message(Plan::decode(&bytes).unwrap_err());
        assert!(
            text.contains("(offset=15, version=2, supported=1)"),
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
        no_program.command.program.clear();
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
            let by_decode = Plan::decode(&encode_packets(&packets)).unwrap_err();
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
        expected.extend_from_slice(&[1, 0]);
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
        bad[93] = 7;
        assert!(message(ReceiptBody::decode(&bad, 0).unwrap_err())
            .contains("unknown termination tag (offset=93, tag=0x07)"));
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
            .contains("unknown receipt encoding version (offset=18, version=9, supported=1)"));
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
}
