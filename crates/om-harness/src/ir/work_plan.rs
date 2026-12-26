//! The work plan (packet KIT-3, ONE_MIND.md §8.4.43): several solutions to
//! one task, each a list of typed steps, checked as a type before anything
//! runs.
//!
//! Provenance: written in this repository (2026-12-24), from the owner's
//! words of 2026-12-23 23:40Z, 23:43Z and 23:45Z quoted in the card. No source
//! file is carried.
//!
//! The model's JSON is read once at the edge into [`ArgValue`]s;
//! [`WorkPlan::from_args`] turns those into this type or names the member that
//! does not fit, what was expected and what was found. From there only the
//! canonical bytes travel, and their SHA-256 names the plan.
//! `bindings/WorkPlan.ts` is generated from these types by ts-rs, never
//! edited, and is the text the model is shown ([`TYPES`]).
//!
//! # Encoding
//!
//! ```text
//! plan     = "om-work-plan" (12 bytes) version:u16 (=1) order:u8 (0x01 one_at_a_time | 0x02 parallel)
//!            scope_count:u32 text*  solution_count:u32 solution*
//! solution = step_count:u32 step*
//! step     = 0x01 read run:text
//!          | 0x02 edit path:text find:text put:text
//!          | 0x03 change run:text
//!          | 0x04 check run:text expect_count:u32 text*
//! text     = length:u32 UTF-8 bytes
//! args     = "om-work-args" (12 bytes) version:u16 (=1) count:u32 (name:text value:text)*
//! ```
//!
//! `args` is a call of a kit tool: its texts, ascending by name.
//!
//! [`WorkPlan::decode`] reads back exactly what [`WorkPlan::encode`] writes
//! and refuses everything else, a plan that breaks a rule included.

use crate::ir::harness::{put_bytes, put_u32, Reader};
use crate::ir::harness_loop::{ArgValue, OtherKind, ParamDecl, ParamType, SchemaWhy};
use crate::ir::work_script::cut_by;
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};

/// The generated TypeScript of the types below, as the model is shown it.
pub const TYPES: &str = include_str!("../../../../bindings/WorkPlan.ts");

pub const MAGIC: &[u8] = b"om-work-plan";
const ARGS_MAGIC: &[u8] = b"om-work-args";
pub const VERSION: u16 = 1;

/// Most solutions of a plan. In parallel each has its own thread and copy.
pub const MAX_SOLUTIONS: usize = 4;
/// Most steps of a solution.
pub const MAX_STEPS: usize = 8;
/// Most files and directories in scope.
pub const MAX_SCOPE: usize = 32;
/// Most texts a step expects.
pub const MAX_EXPECT: usize = 8;
/// Longest path, name of a file or directory in scope.
pub const MAX_PATH: usize = 256;
/// Longest expected text.
pub const MAX_EXPECT_BYTES: usize = 256;
/// Longest script, and longest `find` or `put` of an edit.
pub const MAX_TEXT: usize = 16 * 1024;
/// Longest encoding.
pub const MAX_PLAN: usize = 64 * 1024;
/// Most characters of what a misfit says.
const MAX_SAYS: usize = 256;
/// Most texts a kit tool takes, and the longest name of one.
pub const MAX_PARAMS: usize = 8;
pub const MAX_NAME: usize = 32;
/// The one directory outside the workspace a path may name: the draft of the
/// run's kit (packet KIT-1), beside the workspace.
pub const DRAFT: &str = "../kit-draft";
/// [`MAX_PATH`] is measured without [`DRAFT`]; the bytes hold both.
const MAX_PATH_BYTES: usize = DRAFT.len() + 1 + MAX_PATH;

/// A plan of work: one or more solutions to one task.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct WorkPlan {
    /// In a plan that changes files: one after another until one is kept, or
    /// all at once; the first that passes in the listed order is kept. A plan
    /// that only looks runs every solution and keeps none.
    pub order: Order,
    /// The files and directories a plan with edits or changes may touch,
    /// relative to the workspace. Empty in a plan that only looks.
    pub scope: Vec<String>,
    /// Best first.
    pub solutions: Vec<Solution>,
}

/// One way to do the task.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct Solution {
    /// Run in order; the first that does not pass ends the solution.
    pub steps: Vec<Step>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(rename_all = "snake_case"))]
pub enum Order {
    OneAtATime,
    Parallel,
}

/// One step. Its kind decides where it runs and what must hold for it to
/// pass.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(tag = "kind", rename_all = "snake_case"))]
pub enum Step {
    /// A script that looks. The workspace is read-only to it.
    Read { run: String },
    /// Replaces the one place `find` occurs in the file at `path` with `put`.
    /// An empty `find` makes a new file.
    Edit {
        path: String,
        find: String,
        put: String,
    },
    /// A script that changes files in scope.
    Change { run: String },
    /// A script that decides: it passes when it exits 0 and prints every
    /// text of `expect`. It does not cut its own output with `tail`, `head`
    /// or `grep`: all of it is kept.
    Check { run: String, expect: Vec<String> },
}

/// A tool of the kit (packet KIT-1): one plan with places for a caller's
/// texts. `tools/NAME/plan.json` holds one.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct KitTool {
    pub params: Vec<Param>,
    pub plan: WorkPlan,
}

/// A text a kit tool's caller gives. The plan's scripts read it as
/// `$ARG_name`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
pub struct Param {
    pub name: String,
    /// What the text is, for the caller.
    pub about: String,
    /// The texts it may be; empty means any.
    pub one_of: Vec<String>,
}

/// What a plan does, by its steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Reads and checks: nothing changes, and every solution runs.
    Look,
    /// Edits, changes and checks: the first solution that passes is kept.
    Change,
}

impl Class {
    pub fn name(self) -> &'static str {
        match self {
            Class::Look => "look",
            Class::Change => "change",
        }
    }
}

/// What a call of a work tool says, and so what its executor is handed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkForm {
    /// The arguments are the plan.
    Sent,
    /// A tool of the run's kit ([`KitTool`]): its plan is fixed, of this
    /// class, and the arguments are texts for the plan's scripts.
    Kit(Class),
}

impl WorkForm {
    pub(crate) fn tag(self) -> u8 {
        match self {
            WorkForm::Sent => 0x01,
            WorkForm::Kit(Class::Look) => 0x02,
            WorkForm::Kit(Class::Change) => 0x03,
        }
    }

    pub(crate) fn from_tag(tag: u8) -> Option<WorkForm> {
        Some(match tag {
            0x01 => WorkForm::Sent,
            0x02 => WorkForm::Kit(Class::Look),
            0x03 => WorkForm::Kit(Class::Change),
            _ => return None,
        })
    }

    /// The canonical bytes of a call: the encoded plan, or a kit tool's
    /// texts in the order of their names.
    pub fn call_bytes(self, values: &[(Vec<u8>, ArgValue)]) -> Result<Vec<u8>, Misfit> {
        match self {
            WorkForm::Sent => Ok(WorkPlan::from_args(values)?.encode()),
            WorkForm::Kit(_) => {
                let mut given = values
                    .iter()
                    .map(|(k, v)| {
                        let k = String::from_utf8_lossy(k).into_owned();
                        let v = text(&k, v, "a string")?;
                        if v.contains('\0') {
                            return Err(misfit(k, SchemaWhy::NotText, "holds a NUL byte"));
                        }
                        Ok((k, v))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                given.sort();
                let mut out = ARGS_MAGIC.to_vec();
                out.extend_from_slice(&VERSION.to_le_bytes());
                put_u32(&mut out, given.len());
                for (k, v) in &given {
                    put_bytes(&mut out, k.as_bytes());
                    put_bytes(&mut out, v.as_bytes());
                }
                Ok(out)
            }
        }
    }
}

/// The texts of a kit tool's call, by name.
pub fn decode_args(bytes: &[u8]) -> Result<Vec<(String, String)>, OmError> {
    let mut r = Reader::for_site(bytes, 0, "harness.work_args");
    r.header(ARGS_MAGIC, VERSION, "work arguments")?;
    let n = count(&mut r, "arguments", MAX_PARAMS)?;
    let mut given: Vec<(String, String)> = Vec::with_capacity(n);
    for _ in 0..n {
        let at = r.at();
        let k = read_text(&mut r, "name", MAX_NAME)?;
        if given.last().is_some_and(|(last, _)| *last >= k) {
            return Err(r.refuse_at(at, "the names are not ascending", &k));
        }
        given.push((k, read_text(&mut r, "value", MAX_TEXT)?));
    }
    r.finish("work arguments")?;
    Ok(given)
}

/// Why a value is not a work plan: the member, the kind of fault, and what
/// was expected and found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Misfit {
    /// The member's path, e.g. `solutions[1].steps[0].expect`.
    pub path: String,
    pub why: SchemaWhy,
    pub says: String,
}

impl std::fmt::Display for Misfit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.says)
    }
}

/// Both texts may quote the caller's, so both are cut.
fn misfit(path: impl Into<String>, why: SchemaWhy, says: impl Into<String>) -> Misfit {
    let cut = |text: String| match text.char_indices().nth(MAX_SAYS) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text,
    };
    Misfit {
        path: cut(path.into()),
        why,
        says: cut(says.into()),
    }
}

/// The kinds of a step and the members each one has beside `kind`.
const KINDS: [(&str, &[&str]); 4] = [
    ("read", &["run"]),
    ("edit", &["path", "find", "put"]),
    ("change", &["run"]),
    ("check", &["run", "expect"]),
];

impl Step {
    pub fn kind(&self) -> &'static str {
        match self {
            Step::Read { .. } => "read",
            Step::Edit { .. } => "edit",
            Step::Change { .. } => "change",
            Step::Check { .. } => "check",
        }
    }

    /// The step's script; an edit has none.
    pub fn script(&self) -> Option<&str> {
        match self {
            Step::Edit { .. } => None,
            Step::Read { run } | Step::Change { run } | Step::Check { run, .. } => Some(run),
        }
    }
}

/// The members of one object, each taken once.
struct Members<'a> {
    path: String,
    left: Vec<(&'a [u8], &'a ArgValue)>,
}

impl<'a> Members<'a> {
    fn of(path: &str, value: &'a ArgValue, what: &str) -> Result<Members<'a>, Misfit> {
        match value {
            ArgValue::Map(m) => Ok(Members::new(path, m)),
            _ => Err(wrong_type(path, value, what)),
        }
    }

    fn new(path: &str, members: &'a [(Vec<u8>, ArgValue)]) -> Members<'a> {
        Members {
            path: path.to_string(),
            left: members.iter().map(|(k, v)| (k.as_slice(), v)).collect(),
        }
    }

    fn at(&self, name: &str) -> String {
        if self.path.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.path)
        }
    }

    fn take(&mut self, name: &str, what: &str) -> Result<&'a ArgValue, Misfit> {
        match self.left.iter().position(|(k, _)| *k == name.as_bytes()) {
            Some(i) => Ok(self.left.remove(i).1),
            None => Err(misfit(
                self.at(name),
                SchemaWhy::Missing,
                format!("is missing; it must be {what}"),
            )),
        }
    }

    fn text(&mut self, name: &str, what: &str) -> Result<String, Misfit> {
        text(&self.at(name), self.take(name, what)?, what)
    }

    fn list(&mut self, name: &str, what: &str) -> Result<&'a [ArgValue], Misfit> {
        match self.take(name, what)? {
            ArgValue::List(l) => Ok(l),
            other => Err(wrong_type(self.at(name), other, what)),
        }
    }

    fn texts(&mut self, name: &str, what: &str) -> Result<Vec<String>, Misfit> {
        let at = self.at(name);
        self.list(name, what)?
            .iter()
            .enumerate()
            .map(|(i, v)| text(&format!("{at}[{i}]"), v, "a string"))
            .collect()
    }

    /// Refuses a member nothing took.
    fn end(self, has: &str) -> Result<(), Misfit> {
        match self.left.first() {
            None => Ok(()),
            Some((k, _)) => Err(misfit(
                self.at(&String::from_utf8_lossy(k)),
                SchemaWhy::Unknown,
                format!("is not a member here; {has}"),
            )),
        }
    }
}

fn text(path: &str, value: &ArgValue, what: &str) -> Result<String, Misfit> {
    match value {
        ArgValue::Str(s) => String::from_utf8(s.clone())
            .map_err(|_| misfit(path, SchemaWhy::NotText, "is not UTF-8")),
        _ => Err(wrong_type(path, value, what)),
    }
}

/// Says what was sent beside what is wanted: the call itself is not kept, so
/// the model that sent it cannot look (probe 1 of the card: three calls in a
/// row that all sent the same wrong shape).
fn wrong_type(path: impl Into<String>, value: &ArgValue, what: &str) -> Misfit {
    let sent = match value {
        ArgValue::Str(_) => "a string",
        ArgValue::List(_) | ArgValue::Other(OtherKind::Array) => "a list",
        ArgValue::Map(_) | ArgValue::Other(OtherKind::Object) => "an object",
        ArgValue::Int(_) | ArgValue::Num(_) | ArgValue::Other(OtherKind::Number) => "a number",
        ArgValue::Bool(_) => "true or false",
        ArgValue::Null => "null",
    };
    let says = format!("must be {what}, and {sent} was sent");
    misfit(path, SchemaWhy::WrongType, says)
}

fn one_of<T: Copy>(
    m: &mut Members<'_>,
    name: &str,
    what: &str,
    values: &[(&str, T)],
) -> Result<T, Misfit> {
    let found = m.text(name, what)?;
    values
        .iter()
        .find(|(v, _)| *v == found)
        .map(|(_, t)| *t)
        .ok_or_else(|| {
            misfit(
                m.at(name),
                SchemaWhy::NotListed,
                format!("must be {what}, not {found:?}"),
            )
        })
}

/// A path in scope or edited: relative, plain components, not under `.git`.
fn check_path(at: &str, path: &str) -> Result<(), Misfit> {
    let bad = |says: &str| Err(misfit(at, SchemaWhy::NotListed, says));
    let path = match path.strip_prefix(DRAFT) {
        Some("") => return Ok(()),
        Some(rest) if rest.starts_with('/') => &rest[1..],
        _ => path,
    };
    if path.is_empty() {
        return Err(misfit(at, SchemaWhy::Empty, "is empty"));
    }
    if path.len() > MAX_PATH {
        return Err(misfit(
            at,
            SchemaWhy::TooLong,
            format!("is longer than {MAX_PATH} bytes"),
        ));
    }
    if path.starts_with('/') {
        return bad("must be relative to the workspace, not absolute");
    }
    if path.chars().any(char::is_control) {
        return bad("holds a control character");
    }
    if path.split('/').any(|c| matches!(c, "" | "." | "..")) {
        return bad("must be plain names joined by single slashes, with no `.` or `..`");
    }
    if path.split('/').any(|c| c == ".git") {
        return bad("is inside .git, which no plan may touch");
    }
    Ok(())
}

/// Whether `path` is `scope` or under it.
pub fn under(path: &str, scope: &str) -> bool {
    path == scope
        || path
            .strip_prefix(scope)
            .is_some_and(|rest| rest.starts_with('/'))
}

impl WorkPlan {
    /// Reads a plan from a call's typed arguments.
    pub fn from_args(values: &[(Vec<u8>, ArgValue)]) -> Result<WorkPlan, Misfit> {
        let mut m = Members::new("", values);
        let order = one_of(
            &mut m,
            "order",
            "\"one_at_a_time\" or \"parallel\"",
            &[
                ("one_at_a_time", Order::OneAtATime),
                ("parallel", Order::Parallel),
            ],
        )?;
        let scope = m.texts("scope", "a list of paths")?;
        let solutions = m
            .list("solutions", "a list of solutions")?
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut m = Members::of(&format!("solutions[{i}]"), v, "{ steps: Array<Step> }")?;
                let at = m.at("steps");
                let steps = m
                    .list("steps", "a list of steps")?
                    .iter()
                    .enumerate()
                    .map(|(j, s)| Step::from_arg(&format!("{at}[{j}]"), s))
                    .collect::<Result<_, _>>()?;
                m.end("a solution has steps")?;
                Ok(Solution { steps })
            })
            .collect::<Result<Vec<_>, _>>()?;
        m.end("a plan has order, scope and solutions")?;
        let plan = WorkPlan {
            order,
            scope,
            solutions,
        };
        plan.check()?;
        Ok(plan)
    }

    /// The plan's class, if every rule of the type that its shape cannot
    /// carry holds.
    pub fn check(&self) -> Result<Class, Misfit> {
        let n = self.solutions.len();
        if n == 0 {
            return Err(misfit("solutions", SchemaWhy::TooFew, "has no solution"));
        }
        if n > MAX_SOLUTIONS {
            return Err(misfit(
                "solutions",
                SchemaWhy::TooMany,
                format!("has {n} solutions; the most is {MAX_SOLUTIONS}"),
            ));
        }
        for (i, s) in self.solutions.iter().enumerate() {
            let at = format!("solutions[{i}].steps");
            let n = s.steps.len();
            if n == 0 {
                return Err(misfit(at, SchemaWhy::TooFew, "has no step"));
            }
            if n > MAX_STEPS {
                return Err(misfit(
                    at,
                    SchemaWhy::TooMany,
                    format!("has {n} steps; the most is {MAX_STEPS}"),
                ));
            }
            for (j, step) in s.steps.iter().enumerate() {
                step.check(&format!("{at}[{j}]"))?;
            }
            if let Some(j) = self.solutions[..i].iter().position(|p| p == s) {
                return Err(misfit(
                    format!("solutions[{i}]"),
                    SchemaWhy::NotListed,
                    format!("is the same as solutions[{j}]; a second solution must differ"),
                ));
            }
        }
        let class = self.class()?;
        self.check_scope(class)?;
        let len = self.encode().len();
        if len > MAX_PLAN {
            return Err(misfit(
                "solutions",
                SchemaWhy::TooLong,
                format!("the plan is {len} bytes; the most is {MAX_PLAN}"),
            ));
        }
        Ok(class)
    }

    /// Every step of every solution.
    pub fn steps(&self) -> impl Iterator<Item = &Step> {
        self.solutions.iter().flat_map(|s| &s.steps)
    }

    fn class(&self) -> Result<Class, Misfit> {
        let changes = |s: &Step| matches!(s, Step::Edit { .. } | Step::Change { .. });
        if !self.steps().any(changes) {
            return Ok(Class::Look);
        }
        for (i, Solution { steps: s }) in self.solutions.iter().enumerate() {
            if let Some(j) = s.iter().position(|t| matches!(t, Step::Read { .. })) {
                return Err(misfit(
                    format!("solutions[{i}].steps[{j}].kind"),
                    SchemaWhy::NotListed,
                    "is \"read\" in a plan that changes files; read in a plan of its own first, because these edits are already fixed",
                ));
            }
            let last = s.len() - 1;
            if !matches!(s[last], Step::Check { .. }) {
                return Err(misfit(
                    format!("solutions[{i}].steps[{last}].kind"),
                    SchemaWhy::NotListed,
                    "must be \"check\": a solution that changes files ends with the check that decides it",
                ));
            }
            if !s.iter().any(changes) {
                return Err(misfit(
                    format!("solutions[{i}]"),
                    SchemaWhy::TooFew,
                    "has no edit and no change, so it is not a solution",
                ));
            }
        }
        Ok(Class::Change)
    }

    fn check_scope(&self, class: Class) -> Result<(), Misfit> {
        if class == Class::Look {
            return if self.scope.is_empty() {
                Ok(())
            } else {
                Err(misfit(
                    "scope",
                    SchemaWhy::TooMany,
                    "must be empty: this plan has no edit and no change",
                ))
            };
        }
        if self.scope.is_empty() {
            return Err(misfit(
                "scope",
                SchemaWhy::TooFew,
                "must name the files or directories this plan may change",
            ));
        }
        if self.scope.len() > MAX_SCOPE {
            return Err(misfit(
                "scope",
                SchemaWhy::TooMany,
                format!("has {} paths; the most is {MAX_SCOPE}", self.scope.len()),
            ));
        }
        for (i, p) in self.scope.iter().enumerate() {
            check_path(&format!("scope[{i}]"), p)?;
            if let Some(j) = self.scope[..i].iter().position(|q| q == p) {
                return Err(misfit(
                    format!("scope[{i}]"),
                    SchemaWhy::NotListed,
                    format!("repeats scope[{j}]"),
                ));
            }
        }
        for (i, s) in self.solutions.iter().enumerate() {
            for (j, step) in s.steps.iter().enumerate() {
                if let Step::Edit { path, .. } = step {
                    if !self.in_scope(path) {
                        return Err(misfit(
                            format!("solutions[{i}].steps[{j}].path"),
                            SchemaWhy::NotListed,
                            format!("{path:?} is not in scope"),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether a workspace path is one the plan may change. Nothing under a
    /// `.git` is, whatever the scope says.
    pub fn in_scope(&self, path: &str) -> bool {
        !path.split('/').any(|c| c == ".git") && self.scope.iter().any(|s| under(path, s))
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.push(match self.order {
            Order::OneAtATime => 0x01,
            Order::Parallel => 0x02,
        });
        put_texts(&mut out, &self.scope);
        put_u32(&mut out, self.solutions.len());
        for s in &self.solutions {
            put_u32(&mut out, s.steps.len());
            for step in &s.steps {
                put_step(&mut out, step);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<WorkPlan, OmError> {
        let mut r = Reader::for_site(bytes, 0, "harness.work_plan");
        r.header(MAGIC, VERSION, "work plan")?;
        let (at, tag) = (r.at(), r.u8("order")?);
        let order = match tag {
            0x01 => Order::OneAtATime,
            0x02 => Order::Parallel,
            _ => return Err(r.unknown_tag("order", at, tag)),
        };
        let scope = read_texts(&mut r, "scope", MAX_SCOPE, MAX_PATH_BYTES)?;
        let n = count(&mut r, "solutions", MAX_SOLUTIONS)?;
        let mut solutions = Vec::with_capacity(n);
        for _ in 0..n {
            let k = count(&mut r, "steps", MAX_STEPS)?;
            let steps = (0..k).map(|_| read_step(&mut r));
            solutions.push(Solution {
                steps: steps.collect::<Result<_, _>>()?,
            });
        }
        r.finish("work plan")?;
        let plan = WorkPlan {
            order,
            scope,
            solutions,
        };
        plan.check()
            .map_err(|m| r.refuse_at(0, "the bytes are a plan that breaks a rule", m))?;
        Ok(plan)
    }

    pub fn digest(&self) -> Digest32 {
        Digest32(Sha256::digest(self.encode()).into())
    }

    /// The plan as the parameters of a tool, for the schema the model's
    /// endpoint is given. A step's members beside `kind` are optional there
    /// (the schema has no unions); [`WorkPlan::from_args`] holds each kind to
    /// its own.
    pub fn params() -> Vec<ParamDecl> {
        let step = vec![
            param(
                "expect",
                texts(MAX_EXPECT_BYTES, 0, MAX_EXPECT),
                "check only: texts it must print; may be empty",
                false,
            ),
            param(
                "find",
                string(MAX_TEXT),
                "edit only: text that occurs once in the file; empty to make a new file",
                false,
            ),
            param(
                "kind",
                list_of(&KINDS.map(|(k, _)| k)),
                "read, edit, change or check",
                true,
            ),
            param("path", string(MAX_PATH), "edit only: the file", false),
            param(
                "put",
                string(MAX_TEXT),
                "edit only: what replaces it",
                false,
            ),
            param(
                "run",
                string(MAX_TEXT),
                "every kind but edit: a bash script",
                false,
            ),
        ];
        let steps = array(ParamType::Object { props: step }, "one step", 1, MAX_STEPS);
        let solution = ParamType::Object {
            props: vec![param("steps", steps, "run in this order", true)],
        };
        vec![
            param(
                "order",
                list_of(&["one_at_a_time", "parallel"]),
                "one after another until one is kept, or all at once",
                true,
            ),
            param(
                "scope",
                texts(MAX_PATH, 0, MAX_SCOPE),
                "files and directories the plan may change; empty when it changes none",
                true,
            ),
            param(
                "solutions",
                array(solution, "one solution", 1, MAX_SOLUTIONS),
                "best first; the first that passes is kept",
                true,
            ),
        ]
    }

    /// Whether a call of `params` is a call of a plan. What they say of
    /// themselves may differ: a recorded loop plan keeps the wording of its
    /// day. Another name, type or limit needs a new version of that plan.
    pub fn takes(params: &[ParamDecl]) -> bool {
        unworded(params) == unworded(&WorkPlan::params())
    }
}

/// `params` with every description left out, at any depth.
fn unworded(params: &[ParamDecl]) -> Vec<ParamDecl> {
    fn within(ty: &ParamType) -> ParamType {
        let mut ty = ty.clone();
        match &mut ty {
            ParamType::Array {
                items,
                items_description,
                ..
            } => {
                items_description.clear();
                **items = within(items);
            }
            ParamType::Object { props } => *props = unworded(props),
            _ => {}
        }
        ty
    }
    let bare = |p: &ParamDecl| ParamDecl {
        ty: within(&p.ty),
        description: Vec::new(),
        ..p.clone()
    };
    params.iter().map(bare).collect()
}

impl KitTool {
    /// Reads a tool from the members of its JSON.
    pub fn from_args(values: &[(Vec<u8>, ArgValue)]) -> Result<KitTool, Misfit> {
        let mut m = Members::new("", values);
        let params = m
            .list("params", "a list of parameters")?
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut m = Members::of(&format!("params[{i}]"), v, "a Param")?;
                let p = Param {
                    name: m.text("name", "a string")?,
                    about: m.text("about", "a string")?,
                    one_of: m.texts("one_of", "a list of texts (it may be empty)")?,
                };
                m.end("a parameter has name, about and one_of")?;
                Ok(p)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let plan = match m.take("plan", "a work plan")? {
            ArgValue::Map(plan) => WorkPlan::from_args(plan)
                .map_err(|e| misfit(format!("plan.{}", e.path), e.why, e.says))?,
            other => return Err(wrong_type("plan", other, "a WorkPlan")),
        };
        m.end("a tool has params and plan")?;
        let tool = KitTool { params, plan };
        tool.check_params()?;
        Ok(tool)
    }

    fn check_params(&self) -> Result<(), Misfit> {
        if self.params.len() > MAX_PARAMS {
            return Err(misfit(
                "params",
                SchemaWhy::TooMany,
                format!("has {}; the most is {MAX_PARAMS}", self.params.len()),
            ));
        }
        for (i, p) in self.params.iter().enumerate() {
            let at = |m: &str| format!("params[{i}].{m}");
            let plain = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_';
            if !p.name.starts_with(|c: char| c.is_ascii_lowercase())
                || p.name.len() > MAX_NAME
                || !p.name.bytes().all(plain)
            {
                return Err(misfit(
                    at("name"),
                    SchemaWhy::NotListed,
                    format!("must be 1 to {MAX_NAME} of a-z, 0-9 and _, a letter first"),
                ));
            }
            if self.params[..i].iter().any(|q| q.name == p.name) {
                return Err(misfit(at("name"), SchemaWhy::NotListed, "is named twice"));
            }
            if p.about.trim().is_empty() || p.about.len() > MAX_EXPECT_BYTES {
                return Err(misfit(
                    at("about"),
                    SchemaWhy::Empty,
                    format!("must say what the text is, in at most {MAX_EXPECT_BYTES} bytes"),
                ));
            }
            for (j, v) in p.one_of.iter().enumerate() {
                if v.is_empty() || v.len() > MAX_EXPECT_BYTES || p.one_of[..j].contains(v) {
                    return Err(misfit(
                        format!("params[{i}].one_of[{j}]"),
                        SchemaWhy::NotListed,
                        format!("is empty, repeated, or over {MAX_EXPECT_BYTES} bytes"),
                    ));
                }
            }
        }
        Ok(())
    }

    /// The parameters of the tool's offer, ascending by name.
    pub fn offer_params(&self) -> Vec<ParamDecl> {
        let mut params: Vec<ParamDecl> = self
            .params
            .iter()
            .map(|p| {
                let any = p.one_of.is_empty();
                let of: Vec<&str> = p.one_of.iter().map(String::as_str).collect();
                let ty = if any { string(MAX_TEXT) } else { list_of(&of) };
                param(&p.name, ty, &p.about, true)
            })
            .collect();
        params.sort_by(|a, b| a.name.cmp(&b.name));
        params
    }
}

impl Step {
    fn from_arg(path: &str, value: &ArgValue) -> Result<Step, Misfit> {
        let mut m = Members::of(path, value, "a Step")?;
        let kinds = KINDS.map(|(k, _)| (k, k));
        let kind = one_of(
            &mut m,
            "kind",
            "\"read\", \"edit\", \"change\" or \"check\"",
            &kinds,
        )?;
        let script = "a bash script, as a string";
        let step = match kind {
            "read" => Step::Read {
                run: m.text("run", script)?,
            },
            "edit" => Step::Edit {
                path: m.text("path", "the file to edit, as a string")?,
                find: m.text(
                    "find",
                    "the text to replace, as a string (empty to make a new file)",
                )?,
                put: m.text("put", "the text that replaces it, as a string")?,
            },
            "change" => Step::Change {
                run: m.text("run", script)?,
            },
            _ => Step::Check {
                run: m.text("run", script)?,
                expect: m.texts(
                    "expect",
                    "a list of texts the script must print (it may be empty)",
                )?,
            },
        };
        let has = KINDS
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(k, members)| format!("the members of {k} are kind, {}", members.join(", ")))
            .unwrap_or_default();
        m.end(&has)?;
        Ok(step)
    }

    fn check(&self, path: &str) -> Result<(), Misfit> {
        let sized = |name: &str, s: &str| {
            if s.len() > MAX_TEXT {
                return Err(misfit(
                    format!("{path}.{name}"),
                    SchemaWhy::TooLong,
                    format!("is {} bytes; the most is {MAX_TEXT}", s.len()),
                ));
            }
            if s.contains('\0') {
                return Err(misfit(
                    format!("{path}.{name}"),
                    SchemaWhy::NotText,
                    "holds a NUL byte",
                ));
            }
            Ok(())
        };
        if let Some(run) = self.script() {
            sized("run", run)?;
            if run.trim().is_empty() {
                return Err(misfit(format!("{path}.run"), SchemaWhy::Empty, "is empty"));
            }
        }
        match self {
            Step::Read { .. } | Step::Change { .. } => Ok(()),
            Step::Edit {
                path: file,
                find,
                put,
            } => {
                check_path(&format!("{path}.path"), file)?;
                sized("find", find)?;
                sized("put", put)?;
                if find == put {
                    return Err(misfit(
                        format!("{path}.put"),
                        SchemaWhy::NotListed,
                        "equals find, so the edit changes nothing",
                    ));
                }
                Ok(())
            }
            Step::Check { run, expect } => {
                if let Some(by) = cut_by(run) {
                    return Err(misfit(
                        format!("{path}.run"),
                        SchemaWhy::NotListed,
                        format!(
                            "cuts what the check prints with `| {by}`; leave that out and name \
                             the text that decides in `expect`. All of the output is kept in a \
                             file, and `grep -q` may ask of it"
                        ),
                    ));
                }
                if expect.len() > MAX_EXPECT {
                    return Err(misfit(
                        format!("{path}.expect"),
                        SchemaWhy::TooMany,
                        format!("has {} texts; the most is {MAX_EXPECT}", expect.len()),
                    ));
                }
                for (i, e) in expect.iter().enumerate() {
                    if e.trim().is_empty() {
                        return Err(misfit(
                            format!("{path}.expect[{i}]"),
                            SchemaWhy::Empty,
                            "is empty, so every output would hold it",
                        ));
                    }
                    if e.len() > MAX_EXPECT_BYTES {
                        return Err(misfit(
                            format!("{path}.expect[{i}]"),
                            SchemaWhy::TooLong,
                            format!("is longer than {MAX_EXPECT_BYTES} bytes"),
                        ));
                    }
                }
                Ok(())
            }
        }
    }
}

fn param(name: &str, ty: ParamType, description: &str, required: bool) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: description.as_bytes().to_vec(),
        required,
        default: None,
        format: None,
    }
}

fn string(max: usize) -> ParamType {
    ParamType::Str {
        max_bytes: max as u32,
    }
}

fn list_of(values: &[&str]) -> ParamType {
    ParamType::StrEnum {
        values: values.iter().map(|v| v.as_bytes().to_vec()).collect(),
    }
}

fn array(items: ParamType, says: &str, min: usize, max: usize) -> ParamType {
    ParamType::Array {
        items: Box::new(items),
        items_description: says.as_bytes().to_vec(),
        min_items: min as u32,
        max_items: max as u32,
    }
}

fn texts(each: usize, min: usize, max: usize) -> ParamType {
    array(string(each), "", min, max)
}

fn put_texts(out: &mut Vec<u8>, list: &[String]) {
    put_u32(out, list.len());
    for t in list {
        put_bytes(out, t.as_bytes());
    }
}

fn put_step(out: &mut Vec<u8>, step: &Step) {
    let mut put = |tag: u8, texts: &[&String]| {
        out.push(tag);
        for t in texts {
            put_bytes(out, t.as_bytes());
        }
    };
    match step {
        Step::Read { run } => put(0x01, &[run]),
        Step::Edit {
            path,
            find,
            put: with,
        } => put(0x02, &[path, find, with]),
        Step::Change { run } => put(0x03, &[run]),
        Step::Check { run, expect } => {
            put(0x04, &[run]);
            put_texts(out, expect);
        }
    }
}

fn count(r: &mut Reader<'_>, field: &str, max: usize) -> Result<usize, OmError> {
    let at = r.at();
    let n = r.u32(field)? as usize;
    if n > max {
        return Err(r.refuse_at(
            at,
            &format!("more {field} than the limit"),
            format!("count={n}, max={max}"),
        ));
    }
    Ok(n)
}

fn read_text(r: &mut Reader<'_>, field: &'static str, max: usize) -> Result<String, OmError> {
    let at = r.at();
    let bytes = r.bytes(field, max)?;
    String::from_utf8(bytes)
        .map_err(|e| r.refuse_at(at, &format!("a {field} field is not UTF-8"), e.utf8_error()))
}

fn read_texts(
    r: &mut Reader<'_>,
    field: &'static str,
    max: usize,
    each: usize,
) -> Result<Vec<String>, OmError> {
    let n = count(r, field, max)?;
    (0..n).map(|_| read_text(r, field, each)).collect()
}

fn read_step(r: &mut Reader<'_>) -> Result<Step, OmError> {
    let (at, tag) = (r.at(), r.u8("step")?);
    Ok(match tag {
        0x01 => Step::Read {
            run: read_text(r, "run", MAX_TEXT)?,
        },
        0x02 => Step::Edit {
            path: read_text(r, "path", MAX_PATH_BYTES)?,
            find: read_text(r, "find", MAX_TEXT)?,
            put: read_text(r, "put", MAX_TEXT)?,
        },
        0x03 => Step::Change {
            run: read_text(r, "run", MAX_TEXT)?,
        },
        0x04 => Step::Check {
            run: read_text(r, "run", MAX_TEXT)?,
            expect: read_texts(r, "expect", MAX_EXPECT, MAX_EXPECT_BYTES)?,
        },
        _ => return Err(r.unknown_tag("step", at, tag)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ts_rs::TS;

    fn s(t: &str) -> String {
        t.to_string()
    }

    fn read(run: &str) -> Step {
        Step::Read { run: s(run) }
    }

    fn change(run: &str) -> Step {
        Step::Change { run: s(run) }
    }

    fn check(expect: Vec<String>) -> Step {
        Step::Check {
            run: s("t"),
            expect,
        }
    }

    fn edit(path: &str, find: &str, put: &str) -> Step {
        Step::Edit {
            path: s(path),
            find: s(find),
            put: s(put),
        }
    }

    fn of(steps: Vec<Step>) -> Solution {
        Solution { steps }
    }

    fn look() -> WorkPlan {
        WorkPlan {
            order: Order::Parallel,
            scope: vec![],
            solutions: vec![of(vec![read("ls"), check(vec![])]), of(vec![read("cat x")])],
        }
    }

    /// Holds every kind of step a change plan may hold.
    fn work() -> WorkPlan {
        let ok = || check(vec![s("ok")]);
        WorkPlan {
            order: Order::OneAtATime,
            scope: vec![s("src"), s("README.md"), s("../kit-draft/skills")],
            solutions: vec![
                of(vec![edit("src/a.rs", "1", "2"), ok()]),
                of(vec![change("sed -i s/1/2/ src/a.rs"), ok()]),
            ],
        }
    }

    fn arg(s: &str) -> ArgValue {
        ArgValue::Str(s.as_bytes().to_vec())
    }

    fn args(list: &[String]) -> ArgValue {
        ArgValue::List(list.iter().map(|s| arg(s)).collect())
    }

    impl WorkPlan {
        /// The plan as the argument values it is read from.
        fn to_args(&self) -> Vec<(Vec<u8>, ArgValue)> {
            let order = match self.order {
                Order::OneAtATime => "one_at_a_time",
                Order::Parallel => "parallel",
            };
            vec![
                (b"order".to_vec(), arg(order)),
                (b"scope".to_vec(), args(&self.scope)),
                (
                    b"solutions".to_vec(),
                    ArgValue::List(
                        self.solutions
                            .iter()
                            .map(|s| {
                                let steps = s.steps.iter().map(Step::to_arg).collect();
                                ArgValue::Map(vec![(b"steps".to_vec(), ArgValue::List(steps))])
                            })
                            .collect(),
                    ),
                ),
            ]
        }
    }

    impl Step {
        fn to_arg(&self) -> ArgValue {
            let mut m = vec![(b"kind".to_vec(), arg(self.kind()))];
            match self {
                Step::Read { run } | Step::Change { run } => m.push((b"run".to_vec(), arg(run))),
                Step::Edit { path, find, put } => {
                    m.push((b"path".to_vec(), arg(path)));
                    m.push((b"find".to_vec(), arg(find)));
                    m.push((b"put".to_vec(), arg(put)));
                }
                Step::Check { run, expect } => {
                    m.push((b"run".to_vec(), arg(run)));
                    m.push((b"expect".to_vec(), args(expect)));
                }
            }
            m.sort_by(|a, b| a.0.cmp(&b.0));
            ArgValue::Map(m)
        }
    }

    #[test]
    fn a_plan_survives_its_bytes_and_its_arguments() {
        for (class, plan) in [(Class::Look, look()), (Class::Change, work())] {
            assert_eq!(plan.check(), Ok(class));
            let bytes = plan.encode();
            assert_eq!(WorkPlan::decode(&bytes).unwrap(), plan);
            assert_eq!(WorkPlan::from_args(&plan.to_args()).unwrap(), plan);
            crate::ir::tool_args::check_arguments(&WorkPlan::params(), &plan.to_args()).unwrap();
            for cut in 0..bytes.len() {
                assert!(WorkPlan::decode(&bytes[..cut]).is_err(), "cut at {cut}");
            }
            // One value, one encoding: whatever still decodes after a byte
            // changed is another plan, written back as those bytes.
            for at in 0..bytes.len() {
                let mut other = bytes.clone();
                other[at] ^= 1;
                if let Ok(p) = WorkPlan::decode(&other) {
                    assert_ne!(p, plan);
                    assert_eq!(p.encode(), other);
                }
            }
            let mut long = bytes;
            long.push(0);
            assert!(WorkPlan::decode(&long).is_err());
        }
    }

    type Break = (&'static str, SchemaWhy, fn(&mut WorkPlan));

    #[test]
    fn every_rule_refuses_the_plan_that_breaks_it_and_names_the_member() {
        use SchemaWhy::*;
        let breaks: Vec<Break> = vec![
            ("solutions", TooFew, |p| p.solutions.clear()),
            ("solutions", TooMany, |p| {
                p.solutions = vec![p.solutions[0].clone(); MAX_SOLUTIONS + 1]
            }),
            ("solutions[1]", NotListed, |p| {
                p.solutions[1] = p.solutions[0].clone()
            }),
            ("solutions[0].steps", TooFew, |p| {
                p.solutions[0].steps.clear()
            }),
            ("solutions[0].steps", TooMany, |p| {
                p.solutions[0].steps = vec![check(vec![]); MAX_STEPS + 1]
            }),
            ("solutions[0].steps[1].kind", NotListed, |p| {
                p.solutions[0].steps[1] = change("x")
            }),
            ("solutions[0]", TooFew, |p| {
                p.solutions[0].steps = vec![check(vec![])]
            }),
            ("solutions[0].steps[0].kind", NotListed, |p| {
                p.solutions[0].steps[0] = read("ls")
            }),
            ("solutions[0].steps[1].run", NotListed, |p| {
                p.solutions[0].steps[1] = Step::Check {
                    run: s("t 2>&1 | tail -3"),
                    expect: vec![],
                }
            }),
            ("scope", TooMany, |p| {
                *p = look();
                p.scope.push(s("src"));
            }),
            ("solutions[0].steps[0].run", Empty, |p| {
                p.solutions[0].steps[0] = change(" \n")
            }),
            ("solutions[0].steps[0].run", NotText, |p| {
                p.solutions[0].steps[0] = change("a\0")
            }),
            ("solutions[0].steps[0].run", TooLong, |p| {
                p.solutions[0].steps[0] = change(&"a".repeat(MAX_TEXT + 1))
            }),
            ("solutions[0].steps[0].path", NotListed, |p| {
                p.solutions[0].steps[0] = edit("srcs/a.rs", "1", "2")
            }),
            ("solutions[0].steps[0].put", NotListed, |p| {
                p.solutions[0].steps[0] = edit("src/a.rs", "1", "1")
            }),
            ("solutions[0].steps[1].expect[0]", Empty, |p| {
                p.solutions[0].steps[1] = check(vec![s(" ")])
            }),
            ("solutions[0].steps[1].expect", TooMany, |p| {
                p.solutions[0].steps[1] = check(vec![s("x"); MAX_EXPECT + 1])
            }),
            ("solutions[0].steps[1].expect[0]", TooLong, |p| {
                p.solutions[0].steps[1] = check(vec!["x".repeat(MAX_EXPECT_BYTES + 1)])
            }),
            ("scope", TooFew, |p| p.scope.clear()),
            ("scope", TooMany, |p| {
                p.scope = (0..=MAX_SCOPE).map(|i| format!("f{i}")).collect()
            }),
            ("scope[1]", NotListed, |p| p.scope[1] = p.scope[0].clone()),
            ("scope[0]", Empty, |p| p.scope[0] = s("")),
            ("scope[0]", TooLong, |p| {
                p.scope[0] = "a".repeat(MAX_PATH + 1)
            }),
            ("scope[0]", NotListed, |p| p.scope[0] = s("/src")),
            ("scope[0]", NotListed, |p| p.scope[0] = s("src/../x")),
            ("scope[0]", NotListed, |p| p.scope[0] = s("../kit")),
            ("scope[0]", NotListed, |p| p.scope[0] = s("../kit-drafts")),
            ("scope[0]", NotListed, |p| {
                p.scope[0] = s("../kit-draft/../work")
            }),
            ("scope[0]", NotListed, |p| p.scope[0] = s("./src")),
            ("scope[0]", NotListed, |p| p.scope[0] = s("src/")),
            ("scope[0]", NotListed, |p| p.scope[0] = s(".git/hooks")),
            ("scope[0]", NotListed, |p| p.scope[0] = s("a\nb")),
            ("solutions", TooLong, |p| {
                p.solutions[0].steps = (0..5)
                    .map(|i| change(&format!("{i}{}", "a".repeat(MAX_TEXT - 1))))
                    .chain([check(vec![])])
                    .collect();
            }),
        ];
        for (n, (path, why, broken)) in breaks.into_iter().enumerate() {
            let mut plan = work();
            broken(&mut plan);
            let m = plan.check().expect_err(path);
            assert_eq!((m.path.as_str(), m.why), (path, why), "break {n}: {m}");
            assert!(WorkPlan::decode(&plan.encode()).is_err(), "break {n}");
        }
    }

    #[test]
    fn a_step_has_the_members_of_its_kind_and_no_other() {
        type Members = Vec<(Vec<u8>, ArgValue)>;
        fn list(v: &mut ArgValue) -> &mut Vec<ArgValue> {
            match v {
                ArgValue::List(l) => l,
                _ => panic!("not a list"),
            }
        }
        let told = |f: &dyn Fn(&mut Members)| {
            let mut args = work().to_args();
            let ArgValue::Map(solution) = &mut list(&mut args[2].1)[0] else {
                panic!("not an object")
            };
            let ArgValue::Map(check) = &mut list(&mut solution[0].1)[1] else {
                panic!("not an object")
            };
            f(check);
            WorkPlan::from_args(&args).unwrap_err().to_string()
        };
        let set = |m: &mut Members, k: &[u8], v: ArgValue| {
            m.iter_mut().find(|(n, _)| n == k).unwrap().1 = v;
        };
        assert_eq!(
            told(&|m| m.retain(|(k, _)| k != b"expect")),
            "solutions[0].steps[1].expect: is missing; it must be a list of texts the script must print (it may be empty)"
        );
        assert_eq!(
            told(&|m| m.push((b"path".to_vec(), arg("x")))),
            "solutions[0].steps[1].path: is not a member here; the members of check are kind, run, expect"
        );
        assert_eq!(
            told(&|m| set(m, b"kind", arg("test"))),
            "solutions[0].steps[1].kind: must be \"read\", \"edit\", \"change\" or \"check\", not \"test\""
        );
        assert_eq!(
            told(&|m| set(m, b"run", ArgValue::Int(1))),
            "solutions[0].steps[1].run: must be a bash script, as a string, and a number was sent"
        );
        // The two shapes a real model sent in the first probe.
        let sent = |v: ArgValue| {
            let mut args = work().to_args();
            args[2].1 = v;
            WorkPlan::from_args(&args).unwrap_err().to_string()
        };
        assert_eq!(
            sent(ArgValue::List(vec![ArgValue::List(vec![])])),
            "solutions[0]: must be { steps: Array<Step> }, and a list was sent"
        );
        assert_eq!(
            sent(arg("[]")),
            "solutions: must be a list of solutions, and a string was sent"
        );
    }

    /// Gate G-BND-2 for this type (rule R11): the committed TypeScript is what
    /// the Rust types generate. `UPDATE_BINDINGS=1` writes it.
    #[test]
    fn the_typescript_is_generated_from_these_types() {
        let cfg = ts_rs::Config::default();
        let mut made = String::from(
            "// Generated from crates/om-harness/src/ir/work_plan.rs by ts-rs. Do not edit.\n",
        );
        for decl in [
            WorkPlan::decl(&cfg),
            Order::decl(&cfg),
            Solution::decl(&cfg),
            Step::decl(&cfg),
            KitTool::decl(&cfg),
            Param::decl(&cfg),
        ] {
            made.push_str(&format!("export {decl}\n"));
        }
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bindings/WorkPlan.ts");
        if std::env::var_os("UPDATE_BINDINGS").is_some() {
            std::fs::write(file, &made).unwrap();
        }
        assert_eq!(std::fs::read_to_string(file).unwrap(), made);
    }
}
