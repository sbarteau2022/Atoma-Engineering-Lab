//! The harness's typed IR: commands, tool calls, grants and dispatches
//! ([`harness`]), the agent loop's records ([`harness_loop`]), tool arguments
//! ([`tool_args`]), the work plan a call of a work tool is ([`work_plan`])
//! and a rule its scripts are held to ([`work_script`]) and the trace
//! ([`trace`]). Plain data and its canonical bytes. The code graph's records
//! are in `om-code`, which writes and reads them; what the harness asks of a
//! graph is the port [`crate::agent::code::CodePort`].
//!
//! Moved here from `om-ir` (2026-12-23) so that a change to the harness's
//! records tests the harness crates and not the engine's: every crate that
//! reads these types already depends on this one. The bytes are unchanged; the
//! shared [`om_ir::digest::Digest32`] and [`om_ir::OmError`] stay in `om-ir`.
//!
//! Provenance: ours; the modules were written in this repository as modules of
//! `om-ir`, and each names its own packet.

pub mod harness;
pub mod harness_loop;
pub mod tool_args;
pub mod trace;
pub mod work_plan;
pub mod work_script;
