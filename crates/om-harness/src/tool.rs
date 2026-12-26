//! Tool calls: the identity of a tool, the transport an edge crate supplies,
//! and the sealed executor built on it.
//!
//! Provenance: written in this repository (the harness second batch,
//! 2026-12-13, ONE_MIND.md §3.6 and the §11 log). It answers the capability
//! audit `evidence/intake/harness/AUDIT-capability-registry.txt` of record
//! IR-C-HAR-01
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`); no code of the source is carried.
//!
//! # Tool identity
//!
//! A [`ToolId`] is two digests. `name` is SHA-256 of [`TOOL_NAME_SCHEME`], one
//! 0x00 byte and the tool's declared name; `schema` is SHA-256 of
//! [`TOOL_SCHEMA_SCHEME`], one 0x00 byte and the tool's declared input schema
//! bytes (the edge crate says which bytes: the MCP edge uses the compact
//! canonical form of the `inputSchema` value). [`tool_id`] computes it. A tool
//! whose name or schema changed is another tool, so a grant for the old one
//! does not cover it.
//!
//! # Why the executor stays sealed
//!
//! [`Executor`] is sealed so that a receipt that says a call ran can only come
//! from code in this crate. An edge crate (MCP, HTTP) has to
//! talk to a process or a service, which this crate cannot do for every
//! protocol, so it implements [`ToolTransport`], which is not sealed, and
//! hands it to [`ToolExecutor::new`]. What a transport can say is bounded by
//! its types:
//!
//! - its identity digest, and the tools it offers (as [`ToolId`]s);
//! - for a call, one of four replies ([`TransportReply`]): the result bytes it
//!   received and whether the tool flagged them as an error, a timeout, or
//!   that the reply passed the byte bound. It cannot say "exited 0", it
//!   cannot decide a finish, and it cannot build a [`crate::LoopReceipt`]
//!   (which has no public constructor).
//!
//! [`ToolExecutor`] checks the bytes against the bound; the loop hashes them
//! (nothing a transport says about a digest is used) and mints the receipt.
//!
//! What this does not give: a transport may return canned bytes. The executor
//! identity in the receipt names which transport answered (for MCP over
//! stdio: the pinned program digest, its arguments and environment, the
//! server's name and version, the digest of its tool list; over HTTP: the
//! URL, the protocol version, the server's name and version, the digest of its
//! tool list and the message size bound); that the work behind the bytes was
//! done is not something any client-side check establishes.

pub use crate::digest::argv_digest;
use crate::digest::sha256;
use crate::executor::{CallLimits, Execution, Executor, ExecutorKind};
use crate::ir::harness::{Budget, Command, Digest32, Ended, ToolCall, ToolId};
use crate::sealed::Sealed;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::sync::Mutex;

/// Hashed first in a tool's name digest.
pub const TOOL_NAME_SCHEME: &str = "om-harness-tool-name-v1";
/// Hashed first in a tool's schema digest.
pub const TOOL_SCHEMA_SCHEME: &str = "om-harness-tool-schema-v1";
/// Hashed first in a tool executor's identity.
pub const TOOL_EXECUTOR_SCHEME: &str = "om-harness-tool-executor-v1";

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.tool: {what} ({detail})"))
}

fn scheme_digest(scheme: &str, bytes: &[u8]) -> Digest32 {
    let mut hasher = Sha256::new();
    hasher.update(scheme.as_bytes());
    hasher.update([0u8]);
    hasher.update(bytes);
    Digest32(hasher.finalize().into())
}

/// The identity of the tool called `name` whose declared input schema is
/// `schema`.
pub fn tool_id(name: &[u8], schema: &[u8]) -> ToolId {
    ToolId {
        name: scheme_digest(TOOL_NAME_SCHEME, name),
        schema: scheme_digest(TOOL_SCHEMA_SCHEME, schema),
    }
}

/// The digest of a tool call's argument bytes: SHA-256, nothing added.
pub fn args_digest(args: &[u8]) -> Digest32 {
    sha256(args)
}

/// A tool named in a refusal: both digests in full hex.
pub(crate) fn tool_label(tool: &ToolId) -> String {
    format!("name:{}/schema:{}", tool.name, tool.schema)
}

/// What a transport answers for one call. The bytes are what it received as
/// the result, unaltered; the loop hashes them itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransportReply {
    /// A result the tool did not flag as an error.
    Returned(Vec<u8>),
    /// A result the tool flagged as an error, or an error response. A failed
    /// call, never a pass.
    Failed(Vec<u8>),
    /// The call's deadline passed. The transport has ended its session.
    TimedOut,
    /// The reply was longer than the bound. The transport has ended its
    /// session.
    OutputLimit,
}

/// What an edge crate supplies to make tool calls. Implementors move bytes;
/// see the module documentation for what they cannot say.
pub trait ToolTransport: Send {
    /// A digest of everything about this transport that can change a result.
    /// Not zero.
    fn identity(&self) -> Digest32;

    /// The tools this transport offers, each once.
    fn tools(&self) -> Vec<ToolId>;

    /// Makes one call. `arguments` are the call's argument bytes. The
    /// transport enforces `limits` while it reads, and answers `Err` when it
    /// cannot make the call or the other side broke the protocol; the text
    /// names what was seen and where.
    fn call(
        &mut self,
        tool: &ToolId,
        arguments: &[u8],
        limits: &CallLimits,
    ) -> Result<TransportReply, OmError>;
}

/// The executor of tool calls over a [`ToolTransport`].
pub struct ToolExecutor<T: ToolTransport> {
    transport: Mutex<T>,
    identity: Digest32,
    tools: Vec<ToolId>,
}

impl<T: ToolTransport> ToolExecutor<T> {
    /// Wraps `transport`. Refuses a transport whose identity is zero (that
    /// value means no executor ran) or that lists a tool twice.
    pub fn new(transport: T) -> Result<ToolExecutor<T>, OmError> {
        let inner = transport.identity();
        if inner == Digest32::ZERO {
            return Err(refuse(
                "the transport's identity is zero, which means no executor",
                "identity=0000000000000000",
            ));
        }
        let tools = transport.tools();
        for (at, tool) in tools.iter().enumerate() {
            if tools[..at].contains(tool) {
                return Err(refuse(
                    "the transport lists a tool twice",
                    format!("tool={}", tool_label(tool)),
                ));
            }
        }
        let identity = scheme_digest(TOOL_EXECUTOR_SCHEME, &inner.0);
        Ok(ToolExecutor {
            transport: Mutex::new(transport),
            identity,
            tools,
        })
    }

    /// The tools the transport offered when it was wrapped.
    pub fn tools(&self) -> &[ToolId] {
        &self.tools
    }
}

impl<T: ToolTransport> Sealed for ToolExecutor<T> {}

impl<T: ToolTransport> Executor for ToolExecutor<T> {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn kind(&self) -> ExecutorKind {
        ExecutorKind::Tools
    }

    fn execute(&self, command: &Command, _budget: &Budget) -> Result<Execution, OmError> {
        Err(refuse(
            "this executor makes tool calls and runs no process",
            format!("program_len={}", command.program.len()),
        ))
    }

    fn offers(&self, tool: &ToolId) -> bool {
        self.tools.contains(tool)
    }

    fn call_tool(&self, call: &ToolCall, limits: &CallLimits) -> Result<Execution, OmError> {
        if !self.offers(&call.tool) {
            return Err(refuse(
                "the executor does not offer this tool",
                format!("tool={}", tool_label(&call.tool)),
            ));
        }
        let mut transport = self.transport.lock().map_err(|_| {
            refuse(
                "the transport is unusable after a panic in an earlier call",
                format!("tool={}", tool_label(&call.tool)),
            )
        })?;
        let reply = transport.call(&call.tool, &call.args, limits)?;
        let (ended, output) = match reply {
            TransportReply::Returned(bytes) => (Ended::ToolReturned, bytes),
            TransportReply::Failed(bytes) => (Ended::ToolFailed, bytes),
            TransportReply::TimedOut => (Ended::TimedOut, Vec::new()),
            TransportReply::OutputLimit => (Ended::OutputLimit, Vec::new()),
        };
        if output.len() as u64 > limits.max_output_bytes {
            return Err(refuse(
                "the transport returned more bytes than the bound",
                format!(
                    "len={}, max_output_bytes={}",
                    output.len(),
                    limits.max_output_bytes
                ),
            ));
        }
        Ok(Execution { ended, output })
    }
}
