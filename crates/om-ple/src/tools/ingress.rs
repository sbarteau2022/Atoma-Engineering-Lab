//! Only the transport edge reads the canonical argument envelope. The
//! executor receives a closed operation with domain types, never a syntax tree.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, pull request
//! 310, 2026-12-28). No source file is carried.

use super::fields::{Field, Fields};
use super::{Desk, Kind};
use crate::board::{findings, Finding, Package, Seat, Sitrep};
use crate::constraints::Change;
use crate::givens::Reading;
use crate::grounds::Basis;
use crate::meter::Allocation;
use crate::team::Ask;
use om_harness::ir::harness_loop::ArgValue;
use om_json::{Node, Value};

pub(super) enum Call<'a> {
    Bash(&'a str, Option<i64>),
    Read(&'a str, Option<i64>, Option<i64>),
    Write(&'a str, &'a str),
    Edit(&'a str, &'a str, &'a str),
    View(&'a str),
    McpFind(&'a str),
    InvokeMcp(&'a str, &'a str, ArgValue),
    Calc(
        om_calc::Action,
        &'a str,
        Vec<om_calc::Entry>,
        Vec<String>,
        Vec<Option<Basis>>,
    ),
    Export(&'a str),
    Delegate(Vec<(String, Package)>, u64),
    SignOff(Vec<Seat>, u64),
    Survey(Vec<String>),
    CertifyGivens(u64),
    SecondRoute(u64),
    FileGivens(Vec<Reading>),
    Graph(&'a str, &'a str),
    Library(&'a str, Option<&'a str>),
    Constraints(Vec<Change>),
    Integrate(&'a str),
    Team(Ask<'a>),
    Preflight,
    Candidate(&'a str, &'a str, &'a str),
    Sitrep(Option<Box<Sitrep>>),
    Find(&'a str, Option<&'a str>),
    Document(&'a str),
    Engineering(&'a str),
    RunProgram(&'a str, Vec<String>, Option<i64>),
    RunCheck,
    Certify {
        genuine: bool,
        integration: bool,
        faults: Vec<String>,
        unverified: Vec<String>,
    },
    FileFindings(Vec<Finding>, Vec<String>),
}

pub(super) struct Envelope<'a> {
    root: Node,
    bytes: &'a [u8],
}

impl<'a> Envelope<'a> {
    pub(super) fn read(bytes: &'a [u8]) -> Result<Self, String> {
        let root =
            om_json::parse(bytes).map_err(|e| format!("the arguments are not strict JSON: {e}"))?;
        Ok(Self { root, bytes })
    }

    pub(super) fn lower(&self, kind: Kind, desk: &Desk) -> Result<Call<'_>, String> {
        let (node, bytes) = (&self.root, self.bytes);
        let members = node.as_object().ok_or("expected an argument object")?;
        let mut fields = Vec::with_capacity(members.len());
        for m in members {
            let field = match &m.value.value {
                Value::Str(s) => Field::Text(s),
                Value::Number { int: Some(n) } => Field::Integer(*n),
                Value::Bool(b) => Field::Flag(*b),
                Value::Array(items) => Field::List(items),
                Value::Object(_) => Field::Object(&m.value),
                _ => return Err(format!("invalid operand {}", m.key)),
            };
            fields.push((m.key.as_str(), field));
        }
        let f = Fields::bind(fields)?;
        let strings = |key: &str| -> Result<Vec<String>, String> {
            f.list(key)?
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| format!("{key} needs strings"))
                })
                .collect()
        };
        let minutes = || {
            f.integer("minutes")?
                .filter(|m| (1..=240).contains(m))
                .map(|m| m as u64)
                .ok_or_else(|| "minutes must be 1 to 240".to_owned())
        };
        Ok(match kind {
            Kind::Bash => Call::Bash(f.text("command")?, f.integer("timeout_sec")?),
            Kind::Read => Call::Read(f.text("path")?, f.integer("first")?, f.integer("last")?),
            Kind::Write => Call::Write(f.text("path")?, f.text("content")?),
            Kind::Edit => Call::Edit(f.text("path")?, f.text("old")?, f.text("new")?),
            Kind::View => Call::View(f.text("path")?),
            Kind::McpFind => Call::McpFind(f.text("query")?),
            Kind::McpCall => Call::InvokeMcp(
                f.text("server")?,
                f.text("tool")?,
                om_harness_mcp::arg_value(f.object("arguments")?, bytes),
            ),
            Kind::Calc => {
                let action = match f.text("action")? {
                    "export" => return Ok(Call::Export(f.text("to")?)),
                    "run" => om_calc::Action::Run,
                    "show" => om_calc::Action::Show,
                    "open" => om_calc::Action::Open,
                    other => return Err(format!("unknown calculator action {other}")),
                };
                let entries = f
                    .list("lines")?
                    .iter()
                    .map(|line| om_calc::Entry::from_json(line, bytes))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("refused: {e}"))?;
                let bases = f.list("lines")?.iter().map(Basis::read).collect();
                Call::Calc(action, f.text("book")?, entries, strings("names")?, bases)
            }
            Kind::Delegate => Call::Delegate(
                crate::packet::read(
                    &desk.task.workdir,
                    &desk.board,
                    node,
                    desk.settings.subagents,
                    desk.settings.readers.is_some(),
                )?,
                minutes()?,
            ),
            Kind::SignOff => Call::SignOff(
                strings("also")?
                    .iter()
                    .map(|s| Seat::of(s).ok_or_else(|| format!("nobody signs as {s:?}")))
                    .collect::<Result<_, _>>()?,
                minutes()?,
            ),
            Kind::Survey => Call::Survey(strings("also")?),
            Kind::CertifyGivens => Call::CertifyGivens(minutes()?),
            Kind::SecondRoute => Call::SecondRoute(minutes()?),
            Kind::FileGivens => Call::FileGivens(
                f.list("readings")?
                    .iter()
                    .map(Reading::read)
                    .collect::<Result<_, _>>()?,
            ),
            Kind::Graph => Call::Graph(f.text("of")?, f.optional_text("about")?.unwrap_or("")),
            Kind::Library => Call::Library(f.text("query")?, f.optional_text("domain")?),
            Kind::Constraints => Call::Constraints(
                f.list("entries")?
                    .iter()
                    .map(Change::read)
                    .collect::<Result<_, _>>()?,
            ),
            Kind::Integrate => Call::Integrate(f.text("package")?),
            Kind::Team => {
                let name = || {
                    f.optional_text("package")?
                        .ok_or_else(|| "name the package".to_owned())
                };
                Call::Team(match f.text("action")? {
                    "wait" => Ask::Wait,
                    "stop" => Ask::Stop(name()?),
                    "restart" => {
                        let name = name()?;
                        let how = f
                            .optional_text("instruction")?
                            .filter(|i| !i.trim().is_empty())
                            .ok_or("a restart needs an instruction: what to do another way")?;
                        let had = desk.board.package(name).map(|p| p.allocation);
                        let given = node.get("allocation").map(|m| &m.value);
                        Ask::Restart(name, how, Allocation::read(given, had.unwrap_or_default())?)
                    }
                    other => return Err(format!("unknown action {other}")),
                })
            }
            Kind::Candidate => Call::Candidate(
                f.text("action")?,
                f.text("path")?,
                f.optional_text("line")?.unwrap_or(""),
            ),
            Kind::Preflight => Call::Preflight,
            Kind::Sitrep => Call::Sitrep(
                f.optional_text("objective")?
                    .map(|_| Sitrep::read(node).map(Box::new))
                    .transpose()?,
            ),
            Kind::Find => Call::Find(f.text("path")?, f.optional_text("contains")?),
            Kind::Document => Call::Document(f.text("path")?),
            Kind::Engineering => Call::Engineering(f.text("path")?),
            Kind::RunProgram => {
                Call::RunProgram(f.text("path")?, strings("args")?, f.integer("timeout_sec")?)
            }
            Kind::RunCheck => Call::RunCheck,
            Kind::Certify => Call::Certify {
                genuine: f.flag("genuine")?,
                integration: f.flag("integration")?,
                faults: strings("findings")?,
                unverified: strings("unverified")?,
            },
            Kind::FileFindings => Call::FileFindings(findings(node)?, strings("unverified")?),
        })
    }
}
