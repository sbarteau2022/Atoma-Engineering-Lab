//! The tools whose calls are work plans, as a run offers them (packet KIT-3,
//! ONE_MIND.md §8.4.43): `work`, whose arguments are the plan, and the tools
//! of a run's kit, whose plan is a file of the kit and whose arguments are
//! texts for its scripts. [`WorkRunner`] runs them all.
//!
//! `om-loop --work-plans` offers `work` in the shell's place, `--kit KIT` the
//! tools of a kit; `--work-seconds N` is the wall of one call of either, and
//! `--rerun-checks` runs a check each time ([`crate::work_recall`]). Both run
//! in the jail the shell runs in, so both are refused beside the options that
//! take it away.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use crate::work_run::{WorkConfig, WorkRunner};
use om_harness::ir::harness::{Capability, ToolId};
use om_harness::ir::harness_loop::{ToolDecl, ToolOffer, ToolTarget};
use om_harness::ir::work_plan::{Class, KitTool, WorkForm, WorkPlan, TYPES};
use om_harness::tool::tool_id;
use om_harness::{Executor, ToolExecutor};

/// The name of the tool whose arguments are a plan.
pub const WORK: &str = "work";
/// The default of `--work-seconds`: one call's wall.
pub const DEFAULT_WORK_SECONDS: u64 = 300;

/// The system message's first sentence when `work` takes the shell's place.
pub const SYSTEM_OPENING: &str = "You are a careful assistant working in a scratch directory, the workspace; the paths in your plans are relative to it.";

/// The gates, as the model is told them. `work_run.rs` holds them.
pub const RULES: &str = "\
A plan looks, or it changes files. A plan that looks has only read and check steps and an empty scope; every solution runs and you see what each prints. Look first: an edit's `find` must be text you have seen.
A plan that changes files has 1 to 4 solutions to the same task, best first, and its scope names every file or directory it may change. Each solution works in its own copy of the workspace and stops at its first step that does not pass. The first solution that passes is put in place; if none does, the workspace stays as it was.
- read passes when it exits 0 and prints something; its output may be cut with head. It cannot change the workspace.
- edit passes when `find` occurs exactly once in the file. An empty `find` makes a new file.
- change passes when it exits 0 and changes a file in scope. What it changes outside scope is dropped.
- check passes when it exits 0 and prints every text of `expect`. It runs in a clean copy that holds only what the solution changed in scope, and must not change that. Let it print everything: a check whose output is cut by a last tail, head or grep is refused. A report shows the start and the end of a long output, and ../plan/N/S.T.out holds all of it (plan N, solution S, step T).
A check that ran before on the same files is not run again: the report gives that result and names its run. To run it once more, change its script.
In a plan that changes files, a solution ends with a check. The checks after its last edit or change are also run on the workspace as it is now, and must not all pass there: a check that passes without the change proves nothing. Nor does one that runs out of time or over its output limit there, so give a check that may hang there a time of its own, as in timeout 20 ./run.sh.
Scripts run under bash -o pipefail from the workspace. They can read the system's programs and libraries, and write only their own copy and $TMPDIR.
The arguments are JSON. Inside a string, JSON writes a backslash as \\\\ and a double quote as \\\"; a call whose JSON breaks there does not run.";

/// The generated types in two parts: a plan's, and what a kit's tool adds.
pub fn types() -> (&'static str, &'static str) {
    let from = TYPES.find("export type").unwrap_or_default();
    let kit = TYPES.find("export type KitTool").unwrap_or(TYPES.len());
    (TYPES[from..kit].trim_end(), TYPES[kit..].trim_end())
}

/// What the system message says of `work`.
pub fn system() -> String {
    let (plan, _) = types();
    format!("A call of the tool `{WORK}` is a WorkPlan:\n\n{plan}\n\n{RULES}")
}

/// One tool the runner takes calls of.
#[derive(Clone, Debug)]
pub struct WorkTool {
    pub offer: ToolOffer,
    pub id: ToolId,
    /// The kit's tool, or none for the one whose arguments are the plan.
    pub kit: Option<KitTool>,
}

impl WorkTool {
    /// The tool `work`, whose calls end within `wall_millis`. Its type and
    /// its gates are in the system message ([`system`]): a plan bounds a
    /// tool's description at 1024 bytes, as some providers do.
    pub fn work(wall_millis: u64) -> WorkTool {
        let description = format!(
            "Run a typed work plan. The arguments are one WorkPlan, whose type and gates the system message gives; a call that is not one does not run. A call has {} seconds, shared evenly by its solutions and the runs of their checks before and after.",
            wall_millis / 1000
        );
        WorkTool {
            offer: ToolOffer {
                name: WORK.as_bytes().to_vec(),
                description: description.into_bytes(),
                params: WorkPlan::params(),
            },
            id: tool_id(WORK.as_bytes(), TYPES.as_bytes()),
            kit: None,
        }
    }

    /// A tool of a run's kit. Its identity is what the tool does, whatever
    /// its file looked like.
    pub fn of_kit(name: &str, description: String, kit: KitTool) -> WorkTool {
        let mut schema = Vec::new();
        let mut put = |b: &[u8]| {
            schema.extend_from_slice(&(b.len() as u32).to_le_bytes());
            schema.extend_from_slice(b);
        };
        for p in &kit.params {
            put(p.name.as_bytes());
            put(p.about.as_bytes());
            put(&(p.one_of.len() as u32).to_le_bytes());
            p.one_of.iter().for_each(|v| put(v.as_bytes()));
        }
        put(&kit.plan.encode());
        WorkTool {
            offer: ToolOffer {
                name: name.as_bytes().to_vec(),
                description: description.into_bytes(),
                params: kit.offer_params(),
            },
            id: tool_id(name.as_bytes(), &schema),
            kit: Some(kit),
        }
    }

    pub fn decl(&self) -> Result<ToolDecl, String> {
        let form = match &self.kit {
            None => WorkForm::Sent,
            Some(kit) => WorkForm::Kit(class(kit)?),
        };
        Ok(ToolDecl {
            offer: self.offer.clone(),
            target: ToolTarget::Work {
                tool: self.id,
                form,
            },
        })
    }
}

/// The class of a kit tool's plan.
pub fn class(kit: &KitTool) -> Result<Class, String> {
    kit.plan.check().map_err(|m| format!("plan.{m}"))
}

/// What a run's work tools add to its plan and its engine.
pub struct Offered {
    pub decls: Vec<ToolDecl>,
    pub grants: Vec<Capability>,
    pub executor: ToolExecutor<WorkRunner>,
}

/// Opens the runner of `tools` with `on`, whose own list of tools is filled
/// in here, and grants each tool `max_calls` calls of `wall_millis`. The
/// `quiet` tools have no declaration and no grant: the harness calls them (a
/// kit's hooks, packet KIT-4), and the model cannot.
pub fn offer(
    tools: &[WorkTool],
    quiet: &[WorkTool],
    mut on: WorkConfig,
    max_calls: u32,
    wall_millis: u64,
) -> Result<Offered, String> {
    on.tools = tools.iter().map(|t| (t.id, t.kit.clone())).collect();
    for t in quiet {
        if !on.tools.iter().any(|(id, _)| *id == t.id) {
            on.tools.push((t.id, t.kit.clone()));
        }
    }
    let executor = ToolExecutor::new(WorkRunner::open(on)?).map_err(|e| e.to_string())?;
    let grant = |t: &WorkTool| Capability {
        executor: executor.identity(),
        tool: t.id,
        max_calls,
        max_wall_millis: wall_millis,
        max_output_bytes: crate::work_run::MAX_OUTPUT,
    };
    Ok(Offered {
        decls: tools.iter().map(WorkTool::decl).collect::<Result<_, _>>()?,
        grants: tools.iter().map(grant).collect(),
        executor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_types_are_split_at_the_kit_s() {
        let (plan, kit) = types();
        assert!(plan.starts_with("export type WorkPlan = {"), "{plan}");
        assert!(plan.contains("export type Order") && plan.contains("export type Step"));
        assert!(!plan.contains("KitTool"), "{plan}");
        assert!(kit.starts_with("export type KitTool = {"), "{kit}");
        assert!(kit.contains("export type Param"), "{kit}");
    }
}
