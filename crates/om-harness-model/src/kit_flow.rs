//! Workflows of a kit (packet KIT-4, ONE_MIND.md §8.4.67): an order of steps
//! the harness keeps. A skill is advice; a workflow shows the text of a step
//! only when the check of the step before it has passed.
//!
//! A workflow is `workflows/NAME/WORKFLOW.md` in the kit's `live/` tree: a
//! skill's front matter, an optional opening text, then 1 to [`MAX_STEPS`]
//! sections `## STEP`, each a text whose last line is `check: TOOL`. The
//! check is a tool of the same kit that only looks and takes no parameters.
//!
//! The run offers the tool `workflow` (`name`, `do`: `open` or `done`). The
//! runner of work plans ([`crate::work_run`]) answers it from a [`FlowBook`]
//! and runs each check as it runs any kit tool, so a check has the jail and
//! the record of one. What came of each is a line of [`EVENTS`], a file no
//! jail can write; the kit's trial reads there whether a step was moved.
//!
//! The agent can read `../kit/workflows/NAME/WORKFLOW.md` itself. The order is
//! about what counts as done, not a secret.
//!
//! Provenance: written in this repository (packet KIT-4, 2026-12-25).

use crate::kit::{entry_of, tool_of, Entry, Tree};
use crate::work_tool::{class, WorkTool};
use om_harness::ir::harness::ToolId;
use om_harness::ir::work_plan::{Class, KitTool, Order, Param, Solution, Step, WorkPlan};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::Path;

/// The most workflows a kit holds, and the most steps of one.
pub const MAX_WORKFLOWS: usize = 32;
pub const MAX_STEPS: usize = 16;
/// The most bytes of one step's text, and of a report shown with it: both
/// are read whole, under the clip of a tool's result.
pub const MAX_STEP_TEXT: usize = 8 << 10;
const MAX_SHOWN: usize = 4 << 10;
/// The tool that opens a workflow and closes its steps.
pub const WORKFLOW: &str = "workflow";
/// What workflows and hooks did in a run, one line each, in `OUT`.
pub const EVENTS: &str = "kit-events.txt";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowStep {
    pub name: String,
    pub text: String,
    pub check: String,
}

/// A workflow, as its `WORKFLOW.md` declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flow {
    pub entry: Entry,
    /// What stands before the first step.
    pub opening: String,
    pub steps: Vec<FlowStep>,
}

/// The front matter's lines as key and value, each key one of `keys` and
/// given once: a misspelt key would otherwise say nothing.
pub(crate) fn front_of(
    path: &str,
    bytes: &[u8],
    keys: &[&str],
) -> Result<Vec<(String, String)>, String> {
    let fault = |why: String| format!("the kit file {path}: {why}");
    // The caller has read the frame ([`entry_of`]).
    let text = std::str::from_utf8(bytes).map_err(|_| fault("not UTF-8".to_string()))?;
    let rest = text.strip_prefix("---\n").unwrap_or_default();
    let front = match rest.find("\n---\n") {
        Some(end) => &rest[..end],
        None => rest.strip_suffix("\n---").unwrap_or(rest),
    };
    let mut out: Vec<(String, String)> = Vec::new();
    for line in front.lines() {
        let Some((key, value)) = line.split_once(':').filter(|(k, _)| keys.contains(k)) else {
            return Err(fault(format!(
                "its front matter has the line {line:?}; its keys are {}",
                keys.join(", ")
            )));
        };
        if out.iter().any(|(k, _)| k == key) {
            return Err(fault(format!("its front matter names `{key}` twice")));
        }
        out.push((key.to_string(), value.trim().to_string()));
    }
    Ok(out)
}

/// Reads `workflows/NAME/WORKFLOW.md`. [`check_of`] checks that the kit holds
/// the checks it names.
pub fn flow_of(path: &str, folder: &str, bytes: &[u8]) -> Result<Flow, String> {
    let entry = entry_of(path, folder, bytes)?;
    front_of(path, bytes, &["name", "description"])?;
    let fault = |why: String| format!("the kit file {path}: {why}");
    let mut opening = String::new();
    let mut sections: Vec<(String, String)> = Vec::new();
    for line in entry.body.lines() {
        if let Some(name) = line.strip_prefix("## ") {
            sections.push((name.trim().to_string(), String::new()));
            continue;
        }
        let into = sections.last_mut().map_or(&mut opening, |(_, t)| t);
        into.push_str(line);
        into.push('\n');
    }
    if sections.is_empty() || sections.len() > MAX_STEPS {
        return Err(fault(format!(
            "it has {} steps; a workflow has 1 to {MAX_STEPS}, each opened by a line `## STEP`",
            sections.len()
        )));
    }
    let mut steps: Vec<FlowStep> = Vec::new();
    for (name, text) in sections {
        let text = text.trim();
        let (text, last) = text.rsplit_once('\n').unwrap_or(("", text));
        let Some(check) = last.strip_prefix("check:").map(str::trim) else {
            return Err(fault(format!(
                "the step {name:?} does not end with a line `check: TOOL`"
            )));
        };
        let text = text.trim();
        if name.is_empty() || text.is_empty() || steps.iter().any(|s| s.name == name) {
            return Err(fault(format!(
                "the step {name:?} has no name, says nothing to do, or has the name of another"
            )));
        }
        if text.len() > MAX_STEP_TEXT {
            return Err(fault(format!(
                "the step {name:?} is {} bytes, more than {MAX_STEP_TEXT}",
                text.len()
            )));
        }
        if text.lines().any(|l| l.starts_with("check:")) {
            return Err(fault(format!("the step {name:?} has two `check:` lines")));
        }
        steps.push(FlowStep {
            name,
            text: text.to_string(),
            check: check.to_string(),
        });
    }
    let opening = opening.trim().to_string();
    if opening.len() > MAX_SHOWN {
        return Err(fault(format!(
            "what stands before its first step is {} bytes, more than {MAX_SHOWN}",
            opening.len()
        )));
    }
    Ok(Flow {
        entry,
        opening,
        steps,
    })
}

/// The tool `name` as a check of a workflow or a hook: in the kit, one that
/// only looks, and with no parameters.
pub(crate) fn check_of(
    path: &str,
    files: &[(String, Vec<u8>)],
    name: &str,
) -> Result<KitTool, String> {
    let fault = |why: &str| format!("the kit file {path}: its check {name:?} {why}");
    let plan = format!("tools/{name}/plan.json");
    let Some((_, bytes)) = files.iter().find(|(p, _)| *p == plan) else {
        return Err(fault("is no tool of this kit"));
    };
    let tool = tool_of(&plan, bytes)?;
    if class(&tool)? != Class::Look {
        return Err(fault("changes files; a check only looks"));
    }
    if !tool.params.is_empty() {
        return Err(fault("takes parameters; a check takes none"));
    }
    Ok(tool)
}

/// The workflows of a tree, in name order.
pub fn flows(tree: &Tree) -> Vec<Flow> {
    let mut out = Vec::new();
    for (path, bytes) in &tree.files {
        if let ["workflows", name, "WORKFLOW.md"] = path.split('/').collect::<Vec<_>>()[..] {
            out.push(flow_of(path, name, bytes).expect("checked by read_tree"));
        }
    }
    out
}

/// Every check a workflow names can be one.
pub fn check_refs(files: &[(String, Vec<u8>)]) -> Result<(), String> {
    for (path, bytes) in files {
        if let ["workflows", name, "WORKFLOW.md"] = path.split('/').collect::<Vec<_>>()[..] {
            for step in flow_of(path, name, bytes)?.steps {
                check_of(path, files, &step.check)?;
            }
        }
    }
    Ok(())
}

/// Adds one line to `OUT/kit-events.txt`.
pub(crate) fn event(out: &Path, line: &str) -> Result<(), String> {
    let path = out.join(EVENTS);
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    f.write_all(format!("{line}\n").as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// The start and the end of `text`, at most about `max` bytes.
pub(crate) fn cut(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let (mut head, mut tail) = (max / 2, text.len() - max / 2);
    while !text.is_char_boundary(head) {
        head -= 1;
    }
    while !text.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{}\n... [cut] ...\n{}", &text[..head], &text[tail..])
}

/// Where a run stands in one workflow.
#[derive(Clone, Copy, Debug)]
struct At {
    step: usize,
    /// The step's check passed when the step was opened.
    idle: bool,
}

/// The workflows of a run, their checks, and where the run stands in each.
pub struct FlowBook {
    pub id: ToolId,
    flows: Vec<Flow>,
    checks: BTreeMap<String, KitTool>,
    at: BTreeMap<String, At>,
}

/// Runs a check within one of so many equal parts of the call's time:
/// whether it passed, and its report.
pub type RunCheck<'a> = dyn FnMut(&KitTool, u64) -> Result<(bool, String), OmError> + 'a;

/// The tool `workflow` of these workflows. Its plan stands for the form of
/// its call only (it looks, and takes two texts): the runner answers from the
/// book and never runs it.
fn tool(flows: &[Flow]) -> WorkTool {
    let one = |name: &str, about: &str, one_of: Vec<String>| Param {
        name: name.to_string(),
        about: about.to_string(),
        one_of,
    };
    let names = flows.iter().map(|f| f.entry.name.clone()).collect();
    let kit = KitTool {
        params: vec![
            one("name", "The workflow's name.", names),
            one(
                "do",
                "open shows the current step; done runs its check and, when that passes, shows the next.",
                vec!["open".to_string(), "done".to_string()],
            ),
        ],
        plan: WorkPlan {
            order: Order::OneAtATime,
            scope: Vec::new(),
            solutions: vec![Solution {
                steps: vec![Step::Read {
                    run: "cat -- \"../kit/workflows/$ARG_name/WORKFLOW.md\"".to_string(),
                }],
            }],
        },
    };
    let description = "Work through one of your workflows step by step. A step ends when its check passes; only then is the next one shown. The system message lists them.";
    WorkTool::of_kit(WORKFLOW, description.to_string(), kit)
}

impl FlowBook {
    /// The book of a tree's workflows and the tool that reads it, or none.
    pub fn of(tree: &Tree) -> Result<Option<(WorkTool, FlowBook)>, String> {
        let flows = flows(tree);
        if flows.is_empty() {
            return Ok(None);
        }
        let mut checks = BTreeMap::new();
        for f in &flows {
            for s in &f.steps {
                let path = format!("workflows/{}/WORKFLOW.md", f.entry.name);
                checks.insert(s.check.clone(), check_of(&path, &tree.files, &s.check)?);
            }
        }
        let tool = tool(&flows);
        let id = tool.id;
        Ok(Some((
            tool,
            FlowBook {
                id,
                flows,
                checks,
                at: BTreeMap::new(),
            },
        )))
    }

    /// Everything in the book that can change an answer.
    pub fn identity(&self) -> Vec<u8> {
        let mut out = format!("{:?}", self.flows).into_bytes();
        for (name, tool) in &self.checks {
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&tool.plan.encode());
        }
        out
    }

    /// One call: whether it did what it asked, and what the model is shown.
    pub fn call(
        &mut self,
        out: &Path,
        args: &[(String, String)],
        run: &mut RunCheck<'_>,
    ) -> Result<(bool, String), OmError> {
        let arg = |k: &str| args.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        let named = arg("name").and_then(|n| self.flows.iter().find(|f| f.entry.name == n));
        let (Some(flow), Some(act)) = (named, arg("do")) else {
            return Err(OmError::Refused(
                "harness.workflow: the call passed its type and names no workflow".to_string(),
            ));
        };
        let checks = &self.checks;
        let name = &flow.entry.name;
        let total = flow.steps.len();
        let note = |step: usize, what: &str| {
            let check = &flow.steps[step].check;
            event(out, &format!("workflow {name} {} {what} {check}", step + 1))
                .map_err(OmError::Refused)
        };
        // Opens a step: its check runs once before the work, so a check that
        // passes already is seen to prove nothing.
        let open = |step: usize, run: &mut RunCheck<'_>, parts: u64| {
            let s = &flow.steps[step];
            let (idle, _) = run(&checks[&s.check], parts)?;
            note(step, if idle { "already" } else { "opened" })?;
            let mut text = format!(
                "workflow {name}, step {} of {total}: {}\n\n{}\n\nWhen it is done, call workflow with do=done: the check {} runs then.",
                step + 1,
                s.name,
                s.text,
                s.check
            );
            if idle {
                text.push_str(" That check passes already, before this step's work, so it will prove nothing about it: make sure of the work yourself.");
            }
            Ok::<_, OmError>((At { step, idle }, text))
        };
        let Some(at) = self.at.get(name).copied() else {
            if act == "done" {
                return Ok((
                    false,
                    format!("The workflow {name} is not open. Call workflow with do=open first."),
                ));
            }
            let (at, mut text) = open(0, run, 1)?;
            if !flow.opening.is_empty() {
                text = format!("{}\n\n{text}", flow.opening);
            }
            self.at.insert(name.clone(), at);
            return Ok((true, text));
        };
        if act != "done" {
            let (at, text) = open(at.step, run, 1)?;
            self.at.insert(name.clone(), at);
            return Ok((true, text));
        }
        let last = at.step + 1 == total;
        let parts = if last { total as u64 } else { 2 };
        let step = &flow.steps[at.step];
        let (passed, report) = run(&checks[&step.check], parts)?;
        if !passed {
            note(at.step, "failed")?;
            return Ok((
                false,
                format!(
                    "workflow {name}, step {} of {total} ({}) is not done: its check {} did not pass.\n\n{}",
                    at.step + 1,
                    step.name,
                    step.check,
                    cut(&report, MAX_SHOWN)
                ),
            ));
        }
        note(at.step, if at.idle { "idle" } else { "passed" })?;
        if !last {
            let (next, text) = open(at.step + 1, run, parts)?;
            self.at.insert(name.clone(), next);
            return Ok((true, text));
        }
        for (i, earlier) in flow.steps[..at.step].iter().enumerate() {
            let (holds, report) = run(&checks[&earlier.check], parts)?;
            if !holds {
                note(i, "lost")?;
                self.at.insert(
                    name.clone(),
                    At {
                        step: i,
                        idle: false,
                    },
                );
                return Ok((
                    false,
                    format!(
                        "workflow {name}: the last step's check passed, but step {} ({}) no longer holds, so it is the current step again.\n\n{}\n\n{}",
                        i + 1,
                        earlier.name,
                        earlier.text,
                        cut(&report, MAX_SHOWN)
                    ),
                ));
            }
        }
        event(out, &format!("workflow {name} {total} complete -")).map_err(OmError::Refused)?;
        self.at.remove(name);
        Ok((
            true,
            format!(
                "workflow {name} is complete: every check passed, and all of them held at the end."
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "---\nname: w\ndescription: D.\n---\n";

    fn refused(body: &str) -> String {
        flow_of(
            "workflows/w/WORKFLOW.md",
            "w",
            format!("{HEAD}{body}").as_bytes(),
        )
        .unwrap_err()
    }

    #[test]
    fn a_workflow_reads_its_steps_and_refuses_what_is_out_of_form() {
        let good =
            format!("{HEAD}First.\n\n## A\nDo a.\ncheck: a_ok\n## B\nDo b.\n\ncheck: b_ok\n");
        let f = flow_of("p", "w", good.as_bytes()).unwrap();
        assert_eq!(f.opening, "First.");
        assert_eq!(f.steps.len(), 2);
        assert_eq!(
            (f.steps[1].text.as_str(), f.steps[1].check.as_str()),
            ("Do b.", "b_ok")
        );
        assert!(refused("no step").contains("it has 0 steps"));
        let many: String = (0..=MAX_STEPS)
            .map(|i| format!("## S{i}\nDo.\ncheck: a\n"))
            .collect();
        assert!(refused(&many).contains("it has 17 steps"));
        assert!(refused("## A\nDo a.\n").contains("does not end with a line `check: TOOL`"));
        assert!(refused("## A\ncheck: a\n").contains("says nothing to do"));
        assert!(refused("## A\nx\ncheck: a\n## A\ny\ncheck: a\n").contains("name of another"));
        assert!(refused("## A\ncheck: b\nx\ncheck: a\n").contains("two `check:` lines"));
        let long = "x".repeat(MAX_STEP_TEXT + 1);
        assert!(refused(&format!("## A\n{long}\ncheck: a\n")).contains("more than 8192"));
        let long = "x".repeat(MAX_SHOWN + 1);
        assert!(refused(&format!("{long}\n## A\nx\ncheck: a\n")).contains("before its first step"));
        let key = "---\nname: w\ndescription: D.\nskip: yes\n---\n## A\nx\ncheck: a\n";
        let e = flow_of("p", "w", key.as_bytes()).unwrap_err();
        assert!(e.contains("\"skip: yes\""), "{e}");
    }

    #[test]
    fn a_workflow_is_opened_first_and_starts_again_after_its_end() {
        let look = r#"{"params":[],"plan":{"order":"one_at_a_time","scope":[],"solutions":[{"steps":[{"kind":"read","run":"ls"}]}]}}"#;
        let tree = Tree {
            files: vec![
                ("tools/ok/plan.json".to_string(), look.into()),
                (
                    "workflows/w/WORKFLOW.md".to_string(),
                    format!("{HEAD}## A\nDo a.\ncheck: ok\n").into(),
                ),
            ],
            proposal: None,
        };
        let (_, mut book) = FlowBook::of(&tree).unwrap().unwrap();
        let out = std::env::temp_dir().join(format!("om-kit-flow-{}", std::process::id()));
        fs::create_dir_all(&out).unwrap();
        let mut act = |act: &str, passes: bool| {
            let args = [("name", "w"), ("do", act)].map(|(k, v)| (k.to_string(), v.to_string()));
            let mut run = |_: &KitTool, _: u64| Ok((passes, String::new()));
            book.call(&out, &args, &mut run).unwrap()
        };
        let (ok, text) = act("done", true);
        assert!(!ok && text.contains("is not open"), "{text}");
        assert!(act("open", false).0);
        assert!(act("done", true).1.contains("is complete"));
        assert!(!act("done", true).0);
        assert!(act("open", true)
            .1
            .contains("it will prove nothing about it"));
        fs::remove_dir_all(&out).unwrap();
    }

    #[test]
    fn a_long_report_keeps_its_start_and_end_at_character_bounds() {
        assert_eq!(cut("short", 10), "short");
        let t = cut(&"é".repeat(100), 11);
        assert!(t.starts_with('é') && t.ends_with('é') && t.contains("[cut]"));
    }
}
