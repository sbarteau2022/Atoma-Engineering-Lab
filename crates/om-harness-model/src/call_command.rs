//! `om-loop call check FILE` (packet KIT-3, ONE_MIND.md §8.4.43): the type
//! gate of a work call, with no run.
//!
//! # The rule of a run
//!
//! Every plan `om-loop` builds without an option that asks for an older one
//! is version 20 (`RunPolicy::typed_calls`). A call that does not pass its
//! type is not a call: a name no tool has, arguments that are not one strict
//! JSON object, a member that is missing, unknown, of the wrong type or out
//! of range. It is not run and not counted, no later request holds it or a
//! result of it, and after the reply's results the model is told which call
//! it was, which member did not fit and what was expected there, that nothing
//! ran, and to send the whole call again. A reply with no typed call is idle,
//! and three idle replies in a row end the run. The log keeps the refusal and
//! the store the reply, so a replay is exact. `run.txt` counts them apart
//! from the calls that were made.
//!
//! `--pre-typed-calls` asks for the plan of before, byte for byte: a
//! malformed call stays in the history with its refusal as its result.
//! `--legacy-history`, `--pre-live-plan` and `--pre-wall-read-plan` ask for
//! plans older still.
//!
//! # The command
//!
//! Each line of FILE is the arguments of one call of `work`. They are read by
//! the reader the model port uses on a reply ([`parse_arguments_typed`]) and
//! by [`WorkPlan::from_args`], so what this prints of a call is what the loop
//! decides of it:
//!
//! ```text
//! typed look|change SHA256      the call is a plan; the digest names it
//! untyped MEMBER: WHY           it is not, and would not run
//! ```
//!
//! Exit code 0 when every line is typed, 3 when one is not, 2 for a command
//! line or a file that cannot be read.
//!
//! `scripts/checks/ts_types.py` holds this gate and the TypeScript compiler
//! to the same corpus.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use crate::wire::parse_arguments_typed;
use om_harness::ir::harness_loop::CallArgs;
use om_harness::ir::work_plan::WorkPlan;
use std::process::ExitCode;

/// The plan that the arguments of a call are, or what does not fit.
pub fn typecheck(arguments: &[u8]) -> Result<WorkPlan, String> {
    match parse_arguments_typed(arguments) {
        CallArgs::Malformed(fault) => Err(fault.says().to_string()),
        CallArgs::Parsed { values, .. } => WorkPlan::from_args(&values).map_err(|m| m.to_string()),
    }
}

pub fn call_command(args: &[String]) -> ExitCode {
    let [verb, file] = args else {
        return refuse("usage: om-loop call check FILE (one call's arguments a line)");
    };
    if verb != "check" {
        return refuse(&format!("om-loop call {verb}: the one command is `check`"));
    }
    let text = match std::fs::read(file) {
        Ok(text) => text,
        Err(e) => return refuse(&format!("cannot read {file}: {e}")),
    };
    let mut every = true;
    for line in text.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
        match typecheck(line).and_then(|p| Ok((p.check().map_err(|m| m.to_string())?, p))) {
            Ok((class, plan)) => println!("typed {} {}", class.name(), plan.digest()),
            Err(why) => {
                every = false;
                println!("untyped {}", why.replace('\n', " "));
            }
        }
    }
    ExitCode::from(if every { 0 } else { 3 })
}

fn refuse(why: &str) -> ExitCode {
    eprintln!("om-loop: {why}");
    ExitCode::from(2)
}
