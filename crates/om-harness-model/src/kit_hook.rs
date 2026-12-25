//! Hooks of a kit (packet KIT-4, ONE_MIND.md §8.4.67): checks nobody has to
//! remember. The harness runs a hook's check after each call of the tools it
//! names, or before a finish.
//!
//! A hook is `hooks/NAME/HOOK.md` in the kit's `live/` tree: a skill's front
//! matter, `check: TOOL` (a tool of the kit that only looks and takes no
//! parameters), and `after:` (a comma list of `shell`, `work` and tools of
//! the kit), `before: finish`, or both. The body is advice shown when the
//! check does not pass.
//!
//! # What a hook can and cannot do
//!
//! - After a call that ended by itself, its word is added to the call's
//!   result, within the call's own time and output bound. A call that ran out
//!   of either has no hook.
//! - Before a finish, a failed check refuses the finish, at most
//!   [`MAX_REFUSALS`] times in a run; then the finish goes through and the
//!   record says so. A hook the agent wrote wrong must not hold a run.
//! - The operator's checker (`--verifier`) is asked first, and its refusal
//!   and its pass receipt are what they are without a hook. With no such
//!   checker the plan names [`KIT_HOOKS`], which nothing takes for a judge.
//! - A hook's check is called behind the loop's port, so it starts no hook.
//!
//! Provenance: written in this repository (packet KIT-4, 2026-12-25).

use crate::kit::{entry_of, Entry, Tree};
use crate::kit_flow::{check_of, cut, event, front_of};
use crate::work_tool::{WorkTool, WORK};
use om_harness::ir::harness::{Budget, Capability, Command, Ended, RefusalKind, ToolCall, ToolId};
use om_harness::ir::work_plan::{Class, WorkForm};
use om_harness::{CallLimits, Dispatched, EnginePort, Execution, ToolPort};
use om_harness::{VerifierPort, VerifyAnswer};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The most hooks a kit holds.
pub const MAX_HOOKS: usize = 16;
/// The time of all hooks of one moment.
pub const HOOK_MILLIS: u64 = 60_000;
/// How many finishes the hooks of a run may refuse.
pub const MAX_REFUSALS: u32 = 3;
/// The most bytes shown of one hook's report.
const MAX_SHOWN: usize = 3 << 10;
/// The finish verifier a plan names when only the kit's hooks check it. The
/// agent wrote them, so a pass is no verified result.
pub const KIT_HOOKS: &str = "kit_hooks";

/// A hook, as its `HOOK.md` declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hook {
    pub entry: Entry,
    pub after: Vec<String>,
    pub finish: bool,
    pub check: String,
}

/// Reads `hooks/NAME/HOOK.md`. [`check_refs`] checks the tools it names.
pub fn hook_of(path: &str, folder: &str, bytes: &[u8]) -> Result<Hook, String> {
    let entry = entry_of(path, folder, bytes)?;
    let keys = ["name", "description", "check", "after", "before"];
    let front = front_of(path, bytes, &keys)?;
    let fault = |why: String| format!("the kit file {path}: {why}");
    let get = |k: &str| front.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    let check =
        get("check").ok_or_else(|| fault("its front matter has no `check:` line".into()))?;
    let mut after: Vec<String> = Vec::new();
    for name in get("after").into_iter().flat_map(|v| v.split(',')) {
        let name = name.trim().to_string();
        if name.is_empty() || after.contains(&name) {
            return Err(fault(format!("`after` holds {name:?} empty or twice")));
        }
        after.push(name);
    }
    let finish = match get("before") {
        None => false,
        Some("finish") => true,
        Some(other) => {
            return Err(fault(format!(
                "`before` is {other:?}; the one moment it knows is finish"
            )))
        }
    };
    if after.is_empty() && !finish {
        return Err(fault(
            "it names no moment: give `after: TOOL, ...` or `before: finish`".into(),
        ));
    }
    Ok(Hook {
        entry,
        after,
        finish,
        check: check.to_string(),
    })
}

/// The hooks of a tree, in name order.
pub fn hooks(tree: &Tree) -> Vec<Hook> {
    let mut out = Vec::new();
    for (path, bytes) in &tree.files {
        if let ["hooks", name, "HOOK.md"] = path.split('/').collect::<Vec<_>>()[..] {
            out.push(hook_of(path, name, bytes).expect("checked by read_tree"));
        }
    }
    out
}

/// Every tool a hook names is there, and its check can be one.
pub fn check_refs(files: &[(String, Vec<u8>)]) -> Result<(), String> {
    for (path, bytes) in files {
        let ["hooks", name, "HOOK.md"] = path.split('/').collect::<Vec<_>>()[..] else {
            continue;
        };
        let hook = hook_of(path, name, bytes)?;
        check_of(path, files, &hook.check)?;
        for t in &hook.after {
            let file = format!("tools/{t}/TOOL.md");
            if t != "shell" && t != WORK && !files.iter().any(|(p, _)| *p == file) {
                return Err(format!(
                    "the kit file {path}: `after` names {t:?}, which is neither shell, work nor a tool of this kit"
                ));
            }
        }
    }
    Ok(())
}

/// A hook with its tools found.
struct Ready {
    hook: Hook,
    /// The tools it runs after, without the shell, which is no tool call.
    tools: Vec<ToolId>,
    check: ToolId,
}

/// The hooks of a run.
pub struct Hooks {
    on: Vec<Ready>,
    /// The executor of work plans, which runs the checks.
    executor: Digest32,
    out: PathBuf,
}

/// What came of one hook's check.
enum Came {
    Passed,
    Not(String),
}

impl Default for Hooks {
    /// No hook, and so no executor asked.
    fn default() -> Hooks {
        Hooks {
            on: Vec::new(),
            executor: Digest32::ZERO,
            out: PathBuf::new(),
        }
    }
}

impl Hooks {
    /// The hooks of `tree` in a run whose work plans `executor` runs, and
    /// whose tools of the kit are `tools`, offered or not.
    pub fn of(
        tree: &Tree,
        tools: &[WorkTool],
        executor: Digest32,
        out: &Path,
    ) -> Result<Hooks, String> {
        let id = |name: &str| {
            tools
                .iter()
                .find(|t| t.offer.name == name.as_bytes())
                .map(|t| t.id)
        };
        let mut on = Vec::new();
        for hook in hooks(tree) {
            let check = id(&hook.check)
                .ok_or_else(|| format!("the kit's hook {} has no check", hook.entry.name))?;
            on.push(Ready {
                tools: hook.after.iter().filter_map(|n| id(n)).collect(),
                hook,
                check,
            });
        }
        Ok(Hooks {
            on,
            executor,
            out: out.to_path_buf(),
        })
    }

    pub fn before_finish(&self) -> bool {
        self.on.iter().any(|r| r.hook.finish)
    }

    fn run(
        &self,
        port: &mut EnginePort<'_>,
        r: &Ready,
        moment: &str,
        left: u64,
    ) -> Result<Came, OmError> {
        let name = &r.hook.entry.name;
        let note = |what: &str| {
            event(
                &self.out,
                &format!("hook {name} {moment} {what} {}", r.hook.check),
            )
            .map_err(OmError::Refused)
        };
        if left == 0 {
            note("no-time")?;
            return Ok(Came::Not("no time was left to run it".to_string()));
        }
        let call = ToolCall {
            tool: r.check,
            args: WorkForm::Kit(Class::Look)
                .call_bytes(&[])
                .map_err(|m| OmError::Refused(format!("harness.hook: {m}")))?,
        };
        let limits = CallLimits {
            wall_millis: left,
            max_output_bytes: crate::work_run::MAX_OUTPUT,
        };
        Ok(match port.call_tool(self.executor, &call, &limits) {
            Dispatched::Done(d) if d.ended == Ended::ToolReturned => {
                note("passed")?;
                Came::Passed
            }
            Dispatched::Done(d) => {
                note("failed")?;
                let mut why = cut(&String::from_utf8_lossy(&d.output), MAX_SHOWN);
                if !r.hook.entry.body.is_empty() {
                    why = format!("{}\n{why}", cut(&r.hook.entry.body, MAX_SHOWN));
                }
                Came::Not(why)
            }
            Dispatched::Failed(e) => {
                note("fault")?;
                Came::Not(format!("it could not run: {e}"))
            }
        })
    }

    /// Runs the hooks `which` picks within `wall`, and what they say.
    fn moment(
        &self,
        port: &mut EnginePort<'_>,
        moment: &str,
        wall: u64,
        which: impl Fn(&Ready) -> bool,
    ) -> Result<(bool, String), OmError> {
        let start = Instant::now();
        let (mut all, mut said) = (true, String::new());
        for r in self.on.iter().filter(|r| which(r)) {
            let spent = start.elapsed().as_millis() as u64;
            let left = wall.min(HOOK_MILLIS).saturating_sub(spent);
            let name = &r.hook.entry.name;
            match self.run(port, r, moment, left)? {
                Came::Passed => said.push_str(&format!("\n[kit hook {name}] passed")),
                Came::Not(why) => {
                    all = false;
                    said.push_str(&format!("\n[kit hook {name}] did not pass: {why}"));
                }
            }
        }
        Ok((all, said))
    }
}

/// Adds what the hooks said to a call's output, up to `bound` bytes in all.
fn add(output: &mut Vec<u8>, said: &str, bound: u64) {
    let room = usize::try_from(bound).unwrap_or(usize::MAX);
    let mut end = room.saturating_sub(output.len()).min(said.len());
    while !said.is_char_boundary(end) {
        end -= 1;
    }
    output.extend_from_slice(&said.as_bytes()[..end]);
}

/// The loop's port, with the hooks after each call.
pub struct HookPort<'e, 'h> {
    port: EnginePort<'e>,
    hooks: &'h Hooks,
}

impl<'e, 'h> HookPort<'e, 'h> {
    pub fn new(port: EnginePort<'e>, hooks: &'h Hooks) -> HookPort<'e, 'h> {
        HookPort { port, hooks }
    }

    fn after(
        &mut self,
        done: Dispatched,
        (wall, bound): (u64, u64),
        start: Instant,
        which: impl Fn(&Ready) -> bool,
    ) -> Dispatched {
        let Dispatched::Done(Execution { ended, mut output }) = done else {
            return done;
        };
        if matches!(ended, Ended::TimedOut | Ended::OutputLimit) {
            return Dispatched::Done(Execution { ended, output });
        }
        let left = wall.saturating_sub(start.elapsed().as_millis() as u64);
        match self.hooks.moment(&mut self.port, "after", left, which) {
            Ok((_, said)) => {
                add(&mut output, &said, bound);
                Dispatched::Done(Execution { ended, output })
            }
            Err(e) => Dispatched::Failed(e),
        }
    }
}

impl ToolPort for HookPort<'_, '_> {
    fn resolve_tool(&mut self, grant: &Capability) -> Result<Digest32, RefusalKind> {
        self.port.resolve_tool(grant)
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        self.port.resolve_process()
    }

    fn call_tool(
        &mut self,
        executor: Digest32,
        call: &ToolCall,
        limits: &CallLimits,
    ) -> Dispatched {
        let start = Instant::now();
        let done = self.port.call_tool(executor, call, limits);
        let bounds = (limits.wall_millis, limits.max_output_bytes);
        self.after(done, bounds, start, |r| r.tools.contains(&call.tool))
    }

    fn call_process(&mut self, command: &Command, budget: &Budget) -> Dispatched {
        let start = Instant::now();
        let done = self.port.call_process(command, budget);
        // The shell's own bound on its output is under the loop's.
        let bounds = (budget.wall_millis, crate::work_run::MAX_OUTPUT);
        self.after(done, bounds, start, |r| {
            r.hook.after.iter().any(|n| n == "shell")
        })
    }
}

/// The finish checker of a run whose kit has hooks before the finish.
pub struct HookVerifier<'e, 'h> {
    /// The operator's checker, asked first.
    pub checker: Option<Box<dyn VerifierPort + 'h>>,
    pub port: EnginePort<'e>,
    pub hooks: &'h Hooks,
    refused: u32,
}

impl<'e, 'h> HookVerifier<'e, 'h> {
    pub fn new(
        checker: Option<Box<dyn VerifierPort + 'h>>,
        port: EnginePort<'e>,
        hooks: &'h Hooks,
    ) -> HookVerifier<'e, 'h> {
        HookVerifier {
            checker,
            port,
            hooks,
            refused: 0,
        }
    }
}

impl VerifierPort for HookVerifier<'_, '_> {
    fn verify(&mut self, name: &[u8], summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        let receipt = match &mut self.checker {
            None => None,
            Some(c) => match c.verify(name, summary)? {
                VerifyAnswer::Pass(receipt) => Some(receipt),
                fail => return Ok(fail),
            },
        };
        let (passed, said) = self
            .hooks
            .moment(&mut self.port, "finish", HOOK_MILLIS, |r| r.hook.finish)?;
        let note = |line: &str| event(&self.hooks.out, line).map_err(OmError::Refused);
        if !passed && self.refused < MAX_REFUSALS {
            self.refused += 1;
            note(&format!("finish refused {}", self.refused))?;
            return Ok(VerifyAnswer::Fail(
                format!(
                    "Your kit's hooks refuse this finish (refusal {} of {MAX_REFUSALS}; after them a finish goes through and the record says so).{said}",
                    self.refused
                )
                .into_bytes(),
            ));
        }
        if !passed {
            note("finish let-through")?;
        }
        Ok(VerifyAnswer::Pass(receipt.unwrap_or_else(|| {
            let how = match passed {
                true => "passed",
                false => "did not pass, and the finish was let through",
            };
            format!(
                "the kit's own hooks {how}; the agent wrote them, so this verifies nothing{said}"
            )
            .into_bytes()
        })))
    }
}

/// The `kit_flow:` line of run.txt, from the run's events; nothing for a kit
/// with neither kind.
pub fn line(tree: &Tree, out: &Path) -> String {
    let (flows, hooks) = (crate::kit_flow::flows(tree).len(), hooks(tree).len());
    if flows + hooks == 0 {
        return String::new();
    }
    let text = std::fs::read_to_string(out.join(crate::kit_flow::EVENTS)).unwrap_or_default();
    let count = |f: &dyn Fn(&str) -> bool| text.lines().filter(|l| f(l)).count();
    format!(
        "kit_flow: workflows={flows} hooks={hooks} hook_runs={} finish_refused={} let_through={} workflows_complete={} (each in {})\n",
        count(&|l| l.starts_with("hook ")),
        count(&|l| l.starts_with("finish refused ")),
        count(&|l| l == "finish let-through"),
        count(&|l| l.starts_with("workflow ") && l.ends_with(" complete -")),
        crate::kit_flow::EVENTS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(front: &str) -> Result<Hook, String> {
        let text = format!("---\nname: h\ndescription: D.\n{front}---\nAdvice.\n");
        hook_of("hooks/h/HOOK.md", "h", text.as_bytes())
    }

    #[test]
    fn the_word_of_a_hook_stays_within_the_bound_of_the_call() {
        let with = |bound: u64| {
            let mut out = b"abc".to_vec();
            add(&mut out, "\u{e9}\u{e9}", bound);
            String::from_utf8(out).unwrap()
        };
        assert_eq!(with(100), "abc\u{e9}\u{e9}");
        assert_eq!(with(6), "abc\u{e9}");
        assert_eq!(with(2), "abc");
    }

    #[test]
    fn a_hook_names_only_what_the_kit_holds() {
        let tool = |name: &str, params: &str, plan: &str| {
            let text = format!(
                "{{\"params\":[{params}],\"plan\":{{\"order\":\"one_at_a_time\",{plan}}}}}"
            );
            (format!("tools/{name}/plan.json"), text.into_bytes())
        };
        let look = "\"scope\":[],\"solutions\":[{\"steps\":[{\"kind\":\"read\",\"run\":\"ls\"}]}]";
        let write = "\"scope\":[\"a\"],\"solutions\":[{\"steps\":[{\"kind\":\"change\",\"run\":\"touch a\"},{\"kind\":\"check\",\"run\":\"ls\",\"expect\":[]}]}]";
        let param = "{\"name\":\"who\",\"about\":\"Whom.\",\"one_of\":[]}";
        let refs = |front: &str| {
            let text = format!("---\nname: h\ndescription: D.\n{front}---\n");
            check_refs(&[
                ("hooks/h/HOOK.md".to_string(), text.into_bytes()),
                tool("ok", "", look),
                tool("writes", "", write),
                tool("asks", param, look),
            ])
        };
        refs("check: ok\nafter: shell, work\n").unwrap();
        for (front, says) in [
            ("check: gone\nafter: shell\n", "is no tool of this kit"),
            ("check: writes\nafter: shell\n", "changes files"),
            ("check: asks\nafter: shell\n", "takes parameters"),
            ("check: ok\nafter: gone\n", "neither shell, work nor a tool"),
        ] {
            let e = refs(front).unwrap_err();
            assert!(e.contains(says), "{front}: {e}");
        }
    }

    #[test]
    fn a_hook_reads_its_moments_and_refuses_what_is_out_of_form() {
        let h = read("check: ok\nafter: shell, greet\nbefore: finish\n").unwrap();
        assert_eq!((h.after.len(), h.finish), (2, true));
        assert_eq!((h.check.as_str(), h.entry.body.as_str()), ("ok", "Advice."));
        for (front, says) in [
            ("check: ok\n", "names no moment"),
            ("before: finish\n", "no `check:` line"),
            (
                "check: ok\nbefore: start\n",
                "the one moment it knows is finish",
            ),
            ("check: ok\nafter: shell,\n", "empty or twice"),
            ("check: ok\nafter: shell, shell\n", "empty or twice"),
            ("check: ok\nafter: shell\nallow: all\n", "\"allow: all\""),
            ("check: ok\ncheck: no\nafter: shell\n", "`check` twice"),
        ] {
            let e = read(front).unwrap_err();
            assert!(e.contains(says), "{front}: {e}");
        }
    }
}
