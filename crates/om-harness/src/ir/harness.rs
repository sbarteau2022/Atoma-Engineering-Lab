//! The harness's shared typed records: commands, tool calls, capability grants
//! and dispatches (ONE_MIND.md §3.6, packet P5-04).
//!
//! Plain data and its canonical byte encoding. Nothing here hashes: this module
//! only defines the bytes that the rest of `om-harness` hashes. A tool and an
//! executor are named by digests ([`ToolId`], [`Digest32`]), never by a string.
//!
//! Provenance: ours, written against the findings of
//! `evidence/intake/harness/AUDIT.txt` and `AUDIT-lanes-missions.txt`. No code
//! of the research-grade harness was carried over. Until 2026-12-25 the module
//! also held the packet plan with its receipt and attempt bodies (encodings
//! `om-harness-plan-v2`, `om-harness-receipt-v2`, `om-harness-attempt-v1`),
//! which no shipped program wrote (crate audit HAR-6). The agent loop's plan
//! and entries are in [`crate::ir::harness_loop`].
//!
//! # Grants
//!
//! A [`CapabilitySet`] has at most [`MAX_CAPABILITIES`] grants, each for a
//! different tool, each naming an executor identity that is not zero, with
//! bounds that are positive and at most their maxima. [`CapabilitySet::new`]
//! is the only way to get one that holds a grant.
//!
//! # The canonical encoding
//!
//! Integers are fixed width and little-endian. A `digest` is 32 raw bytes.
//! Every enum is one tag byte, and tag 0 is never used.
//!
//! ```text
//! capability = executor:digest (not zero)  tool:(name:digest schema:digest)
//!             max_calls:u32 (1 ..= 1_000_000)  max_wall_millis:u64 (1 ..= 86_400_000)
//!             max_output_bytes:u64 (1 ..= 1_073_741_824)
//! dispatch  = 0x01 process
//!           | 0x02 tool:(name:digest schema:digest)  args:digest  args_len:u64  grant
//! grant     = 0x01 none | 0x02 capability:u32 ordinal:u32 (>= 1)
//! ```
//!
//! A refusal has the shape `<site>: <what is wrong> (<key>=<value>, ...)`.
//! [`Reader`] refuses, with the offset: input that ends inside a field (the
//! offset is where that field starts), an unknown tag (the tag's offset),
//! another kind or an unknown version, and bytes after the last field.

pub use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fmt;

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

/// A command for an executor: a program path and its arguments, as bytes. No
/// shell string is ever built from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    pub program: Vec<u8>,
    pub args: Vec<Vec<u8>>,
}

/// The identity of a tool: the digest of its declared name and the digest of
/// its declared input schema bytes. [`crate::tool::tool_id`] computes both;
/// this type only carries them. A grant for a tool names one `ToolId`, so a
/// tool whose name or schema changed is a different tool.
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

/// What one process command may spend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Tool calls the command counts as. The executor does not read it, and
    /// callers in this workspace set 1.
    pub tool_calls: u32,
    /// Wall time the executor may give the command, in milliseconds.
    pub wall_millis: u64,
}

/// A closed grant to call one tool through one executor, with bounds. It is a
/// typed value, not a name: it holds the executor's identity digest and the
/// [`ToolId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    /// The identity of the one executor allowed to make the call. Not zero.
    pub executor: Digest32,
    pub tool: ToolId,
    /// Most calls, over a whole run. 1 ..= [`MAX_GRANT_CALLS`].
    pub max_calls: u32,
    /// Most wall time of one call, in milliseconds. 1 ..=
    /// [`MAX_WALL_MILLIS`].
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

/// Why a dispatch was refused. Five closed reasons; the text of the cause is
/// in the run's faults, not in the chain.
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

/// Which capability a tool call was made under, and which call of it this was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrantUse {
    /// Index in the plan's capability set.
    pub capability: u32,
    /// 1 for the first call under this capability in the chain, then 2, ...
    pub ordinal: u32,
}

/// What was dispatched, bound by digest: the receipt names the tool and the
/// arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    Process,
    Tool {
        tool: ToolId,
        /// Digest of the call's argument bytes.
        args: Digest32,
        args_len: u64,
        /// `None` when the call was refused before it reached an executor.
        grant: Option<GrantUse>,
    },
}

// ------------------------------------------------------------------ faults

/// The refusal of an encoding of this crate or of one that shares its field
/// readers (`om-code`'s records): the site, what is wrong, and the detail.
pub fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

/// A broken rule of a [`CapabilitySet`].
#[derive(Debug)]
enum Fault {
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
            Fault::TooManyCapabilities { .. } => "more capabilities than the limit",
            Fault::CapabilitiesNotAscending { .. } => {
                "capabilities are not strictly ascending by tool, or a tool is granted twice"
            }
            Fault::UnusableCapability { .. } => "a capability cannot be used",
        }
    }

    fn detail(&self) -> String {
        match self {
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

/// Writes a count or a length. The caller holds `n` to a limit far below
/// `u32::MAX` before it encodes: a larger `n` is cut to its low 32 bits.
pub fn put_u32(out: &mut Vec<u8>, n: usize) {
    // Every count and length written in this crate is held to such a limit.
    out.extend_from_slice(&(n as u32).to_le_bytes());
}

/// Writes a byte string field: its length as a `u32`, then the bytes. The
/// caller holds the length to a limit, as for [`put_u32`].
pub fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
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

// -------------------------------------------------------------------- read

/// The strict field reader of the canonical encodings: every refusal names the
/// site and the offset. Public for `om-code`, whose records are written in the
/// same field forms; only what they read is public.
pub struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    base: usize,
    /// The `site` of every refusal this reader raises.
    site: &'static str,
}

impl<'a> Reader<'a> {
    /// The unit tests' reader (`harness_loop`'s too), at site `harness.decode`.
    #[cfg(test)]
    pub(crate) fn new(bytes: &'a [u8], base: usize) -> Self {
        Reader::for_site(bytes, base, "harness.decode")
    }

    /// A reader whose refusals name `site` (another encoding that shares the
    /// field readers of this module).
    pub fn for_site(bytes: &'a [u8], base: usize, site: &'static str) -> Self {
        Reader {
            bytes,
            pos: 0,
            base,
            site,
        }
    }

    /// The offset of the next byte, counted from the start of the stream.
    pub fn at(&self) -> usize {
        self.base + self.pos
    }

    pub fn refuse_at(&self, offset: usize, what: &str, detail: impl fmt::Display) -> OmError {
        refuse(self.site, what, format!("offset={offset}, {detail}"))
    }

    pub fn unknown_tag(&self, field: &str, offset: usize, tag: u8) -> OmError {
        self.refuse_at(
            offset,
            &format!("unknown {field} tag"),
            format!("tag={tag:#04x}"),
        )
    }

    pub fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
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

    pub fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.take(1, field)?[0])
    }

    pub(crate) fn u16(&mut self, field: &str) -> Result<u16, OmError> {
        let b = self.take(2, field)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        let b = self.take(4, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn i32(&mut self, field: &str) -> Result<i32, OmError> {
        let b = self.take(4, field)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn u64(&mut self, field: &str) -> Result<u64, OmError> {
        let b = self.take(8, field)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    pub fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        let b = self.take(32, field)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(Digest32(a))
    }

    /// A `bytes` field no longer than `max`. The length is checked before
    /// the bytes are taken.
    pub(crate) fn bytes(&mut self, field: &'static str, max: usize) -> Result<Vec<u8>, OmError> {
        let at = self.at();
        let len = self.u32(field)? as usize;
        if len > max {
            return Err(self.refuse_at(
                at,
                "a byte field is longer than the limit",
                format!("field={field}, len={len}, max={max}"),
            ));
        }
        Ok(self.take(len, field)?.to_vec())
    }

    pub fn header(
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

    pub fn finish(&self, kind: &str) -> Result<(), OmError> {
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

#[cfg(test)]
mod tests {
    use super::*;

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

    fn tool(n: u8) -> ToolId {
        ToolId {
            name: Digest32([n; 32]),
            schema: Digest32([n.wrapping_add(100); 32]),
        }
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

    fn tool_dispatch(grant: Option<GrantUse>) -> Dispatch {
        Dispatch::Tool {
            tool: tool(4),
            args: Digest32([9; 32]),
            args_len: 17,
            grant,
        }
    }

    #[test]
    fn a_capability_encodes_to_exactly_the_documented_bytes_and_is_found_by_its_tool() {
        let expected: Vec<u8> = [
            &[200u8; 32][..],
            &[7u8; 32][..],
            &[107u8; 32][..],
            &3u32.to_le_bytes()[..],
            &5000u64.to_le_bytes()[..],
            &4096u64.to_le_bytes()[..],
        ]
        .concat();
        assert_eq!(expected.len(), 116);
        assert_eq!(grant(7).encode(), expected);

        let set = CapabilitySet::new(vec![grant(9), grant(2), grant(7)]).unwrap();
        assert_eq!(set.grants(), [grant(2), grant(7), grant(9)]);
        assert_eq!(set.find(&tool(7)), Some((1, &grant(7))));
        assert_eq!(set.find(&tool(3)), None);
        assert_eq!(CapabilitySet::empty().find(&tool(7)), None);
    }

    fn dispatch_bytes(dispatch: &Dispatch) -> Vec<u8> {
        let mut out = Vec::new();
        put_dispatch(&mut out, dispatch);
        out
    }

    fn read(bytes: &[u8], base: usize) -> Result<Dispatch, OmError> {
        let mut r = Reader::for_site(bytes, base, "harness.test");
        let dispatch = read_dispatch(&mut r)?;
        r.finish("dispatch")?;
        Ok(dispatch)
    }

    #[test]
    fn a_dispatch_encodes_to_exactly_the_documented_bytes_and_reads_back() {
        let bound: Vec<u8> = [
            &[0x02][..],
            &[4u8; 32][..],
            &[104u8; 32][..],
            &[9u8; 32][..],
            &17u64.to_le_bytes()[..],
        ]
        .concat();
        let used = GrantUse {
            capability: 5,
            ordinal: 6,
        };
        let cases = [
            (Dispatch::Process, vec![0x01]),
            (tool_dispatch(None), [&bound[..], &[0x01]].concat()),
            (
                tool_dispatch(Some(used)),
                [&bound[..], &[0x02, 5, 0, 0, 0, 6, 0, 0, 0]].concat(),
            ),
        ];
        for (dispatch, expected) in cases {
            assert_eq!(dispatch_bytes(&dispatch), expected);
            assert_eq!(read(&expected, 0).unwrap(), dispatch);
        }
    }

    #[test]
    fn dispatch_refusals_name_the_tag_and_the_zero_ordinal() {
        let bytes = dispatch_bytes(&tool_dispatch(Some(GrantUse {
            capability: 0,
            ordinal: 1,
        })));
        // Tag 1 + tool 64 + arguments 32 + length 8 = 105, then the grant tag
        // and the capability index. The reader starts at offset 20 of a
        // larger stream.
        let refused = |at: usize, with: &[u8]| {
            let mut bad = bytes.clone();
            bad[at..at + with.len()].copy_from_slice(with);
            message(read(&bad, 20).unwrap_err())
        };
        assert_eq!(
            refused(0, &[9]),
            "harness.test: unknown dispatch tag (offset=20, tag=0x09)"
        );
        assert_eq!(
            refused(105, &[7]),
            "harness.test: unknown grant tag (offset=125, tag=0x07)"
        );
        assert_eq!(
            refused(110, &[0; 4]),
            "harness.test: a grant ordinal is 0 (offset=130, ordinal=0)"
        );
    }

    #[test]
    fn the_reader_refuses_with_the_offset_of_the_field() {
        let bytes = dispatch_bytes(&tool_dispatch(None));
        assert_eq!(
            message(read(&bytes[..70], 20).unwrap_err()),
            "harness.test: input ends inside a field (offset=85, field=argument digest, \
             needed=32, available=5)"
        );
        for cut in 0..bytes.len() {
            let text = message(read(&bytes[..cut], 0).unwrap_err());
            assert!(text.contains("input ends inside a field"), "{cut}: {text}");
        }
        assert_eq!(
            message(read(&[&bytes[..], &[0, 0]].concat(), 20).unwrap_err()),
            "harness.test: bytes follow the end of the dispatch (offset=126, extra=2)"
        );
        let header =
            |bytes: &[u8]| Reader::for_site(bytes, 0, "harness.test").header(b"kind", 2, "k");
        header(b"kind\x02\x00").unwrap();
        assert_eq!(
            message(header(b"kinx\x02\x00").unwrap_err()),
            "harness.test: the input is not a k encoding (offset=0, expected=kind)"
        );
        assert_eq!(
            message(header(b"kind\x03\x00").unwrap_err()),
            "harness.test: unknown k encoding version (offset=4, version=3, supported=2)"
        );
    }
}
