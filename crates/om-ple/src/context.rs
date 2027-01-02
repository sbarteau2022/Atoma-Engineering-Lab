//! The relational context of a task as a typed graph, and the scoped report
//! each agent is sent out with.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
//! No source file is carried. The owner's rule (2026-12-27 23:30Z): every
//! subagent gets the code graph, the relational context, and a scoped report
//! with quality gates, submission criteria and who must sign.
//!
//! A node is one thing the brigade knows (an objective, a given, a
//! requirement, one round of a package, a file with its digest, a line of the
//! calculator, a finding); an edge says how one rests on another. A node can
//! only point at nodes made before it, so the graph has no cycle, and work
//! that goes round (a package handed back and done again) is one node for each
//! round, the later one pointing at the one it repairs. A node's id is a
//! digest of its kind, its words and the ids it points at, so the same id is
//! the same thing resting on the same things.
//!
//! The lead also sees the opening inventory and survey. For packages, no word of an engineer's own
//! report is in it.

use crate::board::{Board, Finding, Package, Seat, Sitrep, State, LEAD, RESULT};
use crate::packet::Role;
use om_harness::sha256;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// The hex digits of an id that are shown.
const SHOWN: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Objective,
    Environment,
    Conflict,
    Decision,
    Given,
    Requirement,
    Input,
    Package,
    File,
    Line,
    Finding,
    Signature,
    Claim,
    Open,
    Failed,
    Deliverable,
    Evidence,
    Brief,
    Limit,
    Constraint,
}

impl Kind {
    fn word(self) -> &'static str {
        match self {
            Kind::Objective => "objective",
            Kind::Environment => "environment",
            Kind::Conflict => "conflict",
            Kind::Decision => "decision",
            Kind::Given => "given",
            Kind::Requirement => "requirement",
            Kind::Input => "input",
            Kind::Package => "package",
            Kind::File => "file",
            Kind::Line => "line",
            Kind::Finding => "finding",
            Kind::Claim => "unverified claim",
            Kind::Open => "open",
            Kind::Limit => "unverified limit",
            Kind::Constraint => "hard constraint",
            Kind::Brief => "unverified brief excerpt",
            Kind::Evidence => "delivery claim",
            Kind::Deliverable => "requested output",
            Kind::Failed => "failed",
            Kind::Signature => "signature",
        }
    }
}

/// How a node rests on another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Edge {
    Serves,
    RestsOn,
    Meets,
    Needs,
    Reads,
    Repairs,
    MadeBy,
    Uses,
    About,
    Signs,
}

impl Edge {
    fn word(self) -> &'static str {
        match self {
            Edge::Serves => "serves",
            Edge::RestsOn => "rests_on",
            Edge::Meets => "meets",
            Edge::Needs => "needs",
            Edge::Reads => "reads",
            Edge::Repairs => "repairs",
            Edge::MadeBy => "made_by",
            Edge::Uses => "uses",
            Edge::About => "about",
            Edge::Signs => "signs",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: String,
    pub kind: Kind,
    pub name: String,
    pub text: String,
    /// Where it points, each to a node before it.
    pub edges: Vec<(Edge, usize)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub(crate) addresses: BTreeMap<String, Vec<usize>>,
}

impl Graph {
    fn add(&mut self, kind: Kind, name: &str, text: &str, edges: Vec<(Edge, usize)>) -> usize {
        let mut bytes = Vec::new();
        let mut put = |part: &str| {
            bytes.extend_from_slice(&(part.len() as u64).to_le_bytes());
            bytes.extend_from_slice(part.as_bytes());
        };
        put(kind.word());
        put(name);
        put(text);
        for (edge, to) in &edges {
            put(edge.word());
            put(&self.nodes[*to].id);
        }
        self.nodes.push(Node {
            id: sha256(&bytes).to_string()[..SHOWN].to_string(),
            kind,
            name: name.to_string(),
            text: text.to_string(),
            edges,
        });
        let at = self.nodes.len() - 1;
        let node = &self.nodes[at];
        for key in [format!("%{}", node.id), crate::recall::tile(node)] {
            self.addresses.entry(key).or_default().push(at);
        }
        at
    }

    /// The last node of a kind and name: of a package, its latest round.
    fn at(&self, kind: Kind, name: &str) -> Option<usize> {
        self.nodes
            .iter()
            .rposition(|n| n.kind == kind && n.name == name)
    }

    fn all(&self, edge: Edge, kind: Kind, names: &[String]) -> Vec<(Edge, usize)> {
        names
            .iter()
            .filter_map(|n| Some((edge, self.at(kind, n)?)))
            .collect()
    }

    /// The graph of everything the board holds.
    pub fn of(board: &Board) -> Graph {
        let mut graph = Graph::default();
        let Some(report) = board.sitrep() else {
            return graph;
        };
        let objective = graph.add(Kind::Objective, "objective", &report.objective, Vec::new());
        graph.report(&report, objective);
        let books = board.books();
        let filed = board.all_filed();
        for (name, package) in board.rounds() {
            graph.package(&name, &package, objective);
            // Its lines, once: the workbook goes on through the rounds.
            let latest = board.package(&name).map(|p| p.round) == Some(package.round);
            if latest {
                for ((agent, _), text) in &books {
                    if *agent == name {
                        graph.lines(&name, text);
                    }
                }
                graph.findings(&name, &filed);
            }
        }
        for ((agent, _), text) in &books {
            if agent == LEAD {
                graph.lines(agent, text);
            }
        }
        graph.findings(RESULT, &filed);
        graph
    }

    /// Lead-only evidence. Keep raw survey results out of package reports
    /// and the independent reader's blind certification pass.
    pub(crate) fn lead(desk: &crate::plan::Desk) -> Self {
        let board = &desk.board;
        let mut graph = Self::of(board);
        if graph.nodes.is_empty() {
            graph.add(Kind::Objective, "task", &desk.task.instruction, vec![]);
            for ((agent, _), text) in board.books() {
                if agent == LEAD {
                    graph.lines(&agent, &text);
                }
            }
        }
        for path in &desk.deliverables {
            graph.add(
                Kind::Deliverable,
                path,
                "requested",
                vec![(Edge::Serves, 0)],
            );
        }
        if let Some(report) = board.sitrep() {
            for (n, e) in report.evidence.iter().enumerate() {
                let mut edges = graph.all(
                    Edge::About,
                    Kind::Requirement,
                    std::slice::from_ref(&e.requirement),
                );
                edges.extend(graph.all(Edge::RestsOn, Kind::Given, &e.dependencies()));
                if let Some(line) = e.rule.split_whitespace().next() {
                    edges.extend(
                        graph
                            .at(Kind::Line, &format!("{LEAD}/{line}"))
                            .map(|id| (Edge::Uses, id)),
                    );
                }
                let path = e.target.split('!').next().unwrap_or_default();
                let path = crate::packet::absolute(&desk.task.workdir, path);
                edges.extend(
                    graph
                        .at(Kind::Deliverable, &path)
                        .map(|id| (Edge::About, id)),
                );
                graph.add(
                    Kind::Evidence,
                    &format!("evidence-{}", n + 1),
                    &e.render(),
                    edges,
                );
            }
        }
        let mut inputs: BTreeMap<_, _> = graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == Kind::Input)
            .map(|(i, n)| (n.name.clone(), i))
            .collect();
        for path in desk
            .opening
            .paths()
            .take(200)
            .map(str::to_owned)
            .chain(board.surveyed())
        {
            inputs.entry(path.clone()).or_insert_with(|| {
                graph.add(
                    Kind::Input,
                    &path,
                    "source candidate",
                    vec![(Edge::Serves, 0)],
                )
            });
        }
        // Keep the original wording, units and comparators. A numeric line
        // can be a date, an order or an obsolete claim. Never infer a given.
        let mut excerpts = Vec::new();
        for (line, text) in desk
            .task
            .instruction
            .lines()
            .enumerate()
            .filter(|(_, text)| text.bytes().any(|b| b.is_ascii_digit()))
            .take(64)
        {
            let i = graph.add(
                Kind::Brief,
                &format!("brief-L{}", line + 1),
                text,
                vec![(Edge::Serves, 0)],
            );
            excerpts.push((i, text));
        }
        let report = board.sitrep();
        for (n, limit) in board.limits().iter().enumerate() {
            let mut edges: Vec<_> = if limit.document == crate::givens::BRIEF {
                excerpts
                    .iter()
                    .filter(|(_, text)| text.trim() == limit.text.trim())
                    .map(|(i, _)| (Edge::Reads, *i))
                    .collect()
            } else {
                inputs
                    .get(&limit.document)
                    .map(|&i| (Edge::Reads, i))
                    .into_iter()
                    .collect()
            };
            let mut description = limit.render();
            if let Some(review) = report
                .as_ref()
                .and_then(|r| r.limit_reviews.iter().find(|r| r.key == limit.key))
            {
                let _ = write!(description, " [{}: {}]", review.status, review.because);
                if let Some(i) = graph.at(Kind::Requirement, &review.requirement) {
                    edges.push((Edge::About, i));
                }
            }
            graph.add(
                Kind::Limit,
                &format!("limit-{}", n + 1),
                &description,
                edges,
            );
        }
        for c in board.constraints() {
            let mut edges = vec![(Edge::Serves, 0)];
            let path = crate::packet::absolute(&desk.task.workdir, &c.document);
            edges.extend(inputs.get(&path).map(|&i| (Edge::Reads, i)));
            graph.add(
                Kind::Constraint,
                &c.id,
                &format!("{} {}", c.state, c.said()),
                edges,
            );
        }
        for claim in board.claims().unwrap_or_default() {
            let mut edges: Vec<_> = claim
                .same
                .iter()
                .chain(&claim.others)
                .filter_map(|s| inputs.get(&s.document).map(|&i| (Edge::Reads, i)))
                .collect();
            if !claim.sentence.is_empty() {
                edges.extend(
                    excerpts
                        .iter()
                        .filter(|(_, text)| text.contains(&claim.sentence))
                        .map(|(i, _)| (Edge::Reads, *i)),
                );
            }
            edges.sort_unstable();
            edges.dedup();
            if let Some(r) = &report {
                for g in &r.givens {
                    if g.claim == claim.id {
                        if let Some(i) = graph.at(Kind::Given, &g.name) {
                            edges.push((Edge::About, i));
                        }
                    }
                }
            }
            graph.add(Kind::Claim, &claim.id, &claim.render(), edges);
        }
        if let Some(r) = report {
            for (kind, items) in [(Kind::Open, r.open), (Kind::Failed, r.failed)] {
                for (i, text) in items.iter().enumerate() {
                    graph.add(
                        kind,
                        &format!("{}-{}", kind.word(), i + 1),
                        text,
                        vec![(Edge::Serves, 0)],
                    );
                }
            }
        }
        graph
    }

    fn report(&mut self, report: &Sitrep, objective: usize) {
        let serves = vec![(Edge::Serves, objective)];
        self.add(
            Kind::Environment,
            "environment",
            &report.environment,
            serves.clone(),
        );
        for c in &report.conflicts {
            let text = format!(
                "{} governs, not {}, because {}",
                c.governs, c.superseded, c.because
            );
            self.add(Kind::Conflict, &c.about, &text, serves.clone());
        }
        for (n, decision) in report.decisions.iter().enumerate() {
            self.add(
                Kind::Decision,
                &format!("D{}", n + 1),
                decision,
                serves.clone(),
            );
        }
        for g in &report.givens {
            self.add(Kind::Given, &g.name, &g.said(), Vec::new());
        }
        for r in &report.requirements {
            let text = format!("{} (checked by: {})", r.text, r.check);
            let mut edges = serves.clone();
            edges.extend(self.all(
                Edge::RestsOn,
                Kind::Given,
                &crate::quantity::dependencies(&r.check),
            ));
            self.add(Kind::Requirement, &r.id, &text, edges);
        }
    }

    fn package(&mut self, name: &str, p: &Package, objective: usize) {
        for path in &p.reads {
            if self.at(Kind::Input, path).is_none() {
                let made = self.at(Kind::File, path).map(|f| (Edge::MadeBy, f));
                self.add(Kind::Input, path, "", made.into_iter().collect());
            }
        }
        let mut edges = vec![(Edge::Serves, objective)];
        edges.extend(self.all(Edge::RestsOn, Kind::Given, &p.givens));
        edges.extend(self.all(Edge::Meets, Kind::Requirement, &p.requirements));
        edges.extend(self.all(Edge::Needs, Kind::Package, &p.needs));
        edges.extend(self.all(Edge::Reads, Kind::Input, &p.reads));
        let before = self.at(Kind::Package, name);
        edges.extend(before.map(|b| (Edge::Repairs, b)));
        let text = format!(
            "round {}, {}; {}; check: {}",
            p.round,
            p.role.replace('_', " "),
            p.state.word(),
            if p.check.is_empty() { "none" } else { &p.check }
        );
        let node = self.add(Kind::Package, name, &text, edges);
        if let State::Returned(faults) = &p.state {
            for (n, fault) in faults.iter().enumerate() {
                let id = format!("{name}@{}.{}", p.round, n + 1);
                self.add(Kind::Finding, &id, fault, vec![(Edge::About, node)]);
            }
        }
        if let State::Submitted(sums) | State::Certified(sums) | State::Integrated(sums) = &p.state
        {
            for line in sums.lines() {
                let (sum, path) = line.split_once("  ").unwrap_or(("", line));
                let text = format!("sha256 {sum}");
                self.add(Kind::File, path, &text, vec![(Edge::MadeBy, node)]);
            }
        }
    }

    /// The calculator's lines of an agent. A book that does not read is one
    /// node that says so.
    fn lines(&mut self, agent: &str, text: &str) {
        let maker = self.at(Kind::Package, agent).map(|p| (Edge::MadeBy, p));
        let named = |name: &str| format!("{agent}/{name}");
        let book = match om_calc::Book::read(text) {
            Ok(book) => book,
            Err(e) => {
                let edges = maker.into_iter().collect();
                self.add(Kind::Line, &named("book"), &format!("unread: {e}"), edges);
                return;
            }
        };
        let open: BTreeMap<String, String> = book.open().into_iter().collect();
        for row in book.rows() {
            let name = &row.entry.name;
            let uses: Vec<String> = row.uses.iter().map(|u| named(u)).collect();
            let mut edges = self.all(Edge::Uses, Kind::Line, &uses);
            edges.extend(maker);
            let mut text = book.show(name).unwrap_or_else(|e| e.to_string());
            if let Some(why) = open.get(name) {
                let _ = write!(text, " NOT TO BE USED YET: {why}");
            }
            self.add(Kind::Line, &named(name), &text, edges);
        }
    }

    fn findings(&mut self, scope: &str, filed: &BTreeMap<(String, Seat), crate::board::Filed>) {
        for ((of, seat), filed) in filed {
            if of != scope {
                continue;
            }
            let mut edges: Vec<_> = self
                .at(Kind::Package, scope)
                .map(|p| (Edge::Signs, p))
                .into_iter()
                .collect();
            for line in filed.sums.lines() {
                let path = line.split_once("  ").map_or(line, |(_, p)| p);
                edges.extend(self.at(Kind::File, path).map(|f| (Edge::Signs, f)));
            }
            let about = edges
                .iter()
                .map(|(_, to)| (Edge::About, *to))
                .collect::<Vec<_>>();
            let signs = !filed.findings.iter().any(Finding::blocks);
            let name = format!("{} on {scope}", seat.word());
            let text = if filed.revoked() {
                "revoked"
            } else if signs {
                "signed"
            } else {
                "not signed"
            };
            self.add(Kind::Signature, &name, text, edges);
            for f in &filed.findings {
                let name = format!("{scope}/{}", f.id);
                self.add(Kind::Finding, &name, &f.render(), about.clone());
            }
        }
    }

    /// What a package can see: all it rests on, at any remove, with the files
    /// and calculated lines of the packages it needs, and what was found on
    /// its own rounds.
    pub fn slice(&self, scope: &str) -> BTreeSet<usize> {
        let mut seen = BTreeSet::new();
        let mut todo: Vec<usize> = match self.at(Kind::Package, scope) {
            Some(at) => vec![at],
            None if scope.is_empty() || scope == RESULT => return (0..self.nodes.len()).collect(),
            None => return seen,
        };
        while let Some(at) = todo.pop() {
            if !seen.insert(at) {
                continue;
            }
            todo.extend(self.nodes[at].edges.iter().map(|(_, to)| *to));
            if self.nodes[at].kind == Kind::Package {
                let of = |n: &Node| {
                    matches!(n.kind, Kind::File | Kind::Line | Kind::Finding)
                        && n.edges.iter().any(|(_, to)| *to == at)
                };
                todo.extend((0..self.nodes.len()).filter(|n| of(&self.nodes[*n])));
            }
        }
        // What the whole task rests on is everybody's.
        let shared = [Kind::Environment, Kind::Conflict, Kind::Decision];
        seen.extend((0..self.nodes.len()).filter(|n| shared.contains(&self.nodes[*n].kind)));
        seen
    }

    pub(crate) fn line(&self, at: usize, whole: bool, scope: &BTreeSet<usize>) -> String {
        let node = &self.nodes[at];
        let mut out = format!("%{} {} {:?}", node.id, node.kind.word(), node.name);
        if whole && !node.text.is_empty() {
            let _ = write!(out, ": {}", node.text);
        }
        let mut last = None;
        for (edge, to) in &node.edges {
            if !scope.contains(to) {
                continue;
            }
            let to = &self.nodes[*to];
            let _ = if last == Some(*edge) {
                write!(out, ", %{} {:?}", to.id, to.name)
            } else {
                write!(out, " -{}-> %{} {:?}", edge.word(), to.id, to.name)
            };
            last = Some(*edge);
        }
        let _ = write!(out, " {}", crate::recall::tile(node));
        out
    }

    /// The nodes `of`, one a line, each with its edges; with `whole`, what
    /// each says too.
    pub fn render(&self, of: &BTreeSet<usize>, whole: bool) -> String {
        of.iter()
            .map(|at| self.line(*at, whole, of) + "\n")
            .collect::<String>()
    }

    /// Exact addresses first, then scoped text seeds and a bounded walk.
    pub fn about(&self, of: &BTreeSet<usize>, asked: &str) -> String {
        crate::recall::about(self, of, asked)
    }
}

/// The same lead-only view at recovery and close. Rebuild from the board
/// so certification, returns and integration cannot leave a stale cache.
pub fn live(desk: &crate::plan::Desk) -> String {
    let board = &desk.board;
    let mut out = format!(
        "# Engineering SITREP\nLead prompt {} tokens, delegation threshold {}, engineering started {}, reported tokens {}.\n",
        desk.session.lead_prompt(), desk.trigger(), desk.session.engineering(), desk.session.reported()
    );
    for path in &desk.deliverables {
        let _ = writeln!(out, "Deliverable requested: {path}");
    }
    match crate::delegate::books_of(desk, LEAD) {
        Ok(books) => {
            for (name, book) in books {
                let _ = writeln!(
                    out,
                    "Workbook {name}, {} lines, {} awaiting independent checks.",
                    book.names().len(),
                    book.open().len()
                );
            }
        }
        Err(why) => {
            let _ = writeln!(out, "Workbook unreadable: {why}");
        }
    }
    let packages = board.packages();
    if let Some(report) = board.sitrep() {
        let unassigned: Vec<_> = report
            .requirements
            .iter()
            .filter(|req| {
                !packages.values().any(|p| {
                    p.requirements.contains(&req.id)
                        && !matches!(p.state, State::Returned(_) | State::Unfinished(_))
                })
            })
            .map(|r| r.id.as_str())
            .collect();
        if !unassigned.is_empty() {
            let _ = writeln!(
                out,
                "Requirements without an active package (keep local while they fit): {}",
                unassigned.join(", ")
            );
        }
        for (name, p) in &packages {
            if let State::Returned(why) = &p.state {
                let _ = writeln!(out, "Recheck {name}: {}", why.join(", "));
            }
        }
    } else {
        let _ = writeln!(out, "Task: {}", desk.task.instruction);
    }
    if let Some(coverage) = board.limit_coverage() {
        let _ = writeln!(out, "{coverage}");
    }
    for c in board.constraints() {
        let _ = writeln!(out, "Hard constraint {}", c.render());
    }
    for line in crate::grounds::lines(desk).lines() {
        let _ = writeln!(out, "Workbook given {line}");
    }
    out.push_str(&board.render());
    let graph = Graph::lead(desk);
    for signature in graph.nodes.iter().filter(|n| n.kind == Kind::Signature) {
        let _ = writeln!(out, "{}: {}", signature.name, signature.text);
    }
    // Keep source lists searchable without replaying the inventory at
    // every compaction. The primary board and its gates stay in full above.
    let links = crate::packet::clip(&graph.render(&graph.slice(""), false), 6000);
    if !links.is_empty() {
        let _ = write!(out, "\n## Dependencies\n{links}");
    }
    out
}

fn section(out: &mut String, title: &str, lines: impl IntoIterator<Item = String>) {
    let lines: Vec<String> = lines.into_iter().collect();
    if !lines.is_empty() {
        let _ = writeln!(out, "\n## {title}");
        for line in lines {
            let _ = writeln!(out, "- {line}");
        }
    }
}

/// The scoped report of one package, for its engineer or for one who signs
/// it: what it is for, what it rests on, what it must meet, who signs it and
/// how it hangs together with the rest. `earlier` is what was found in the
/// last round, and `code` the graph of the code it touches.
pub fn scoped(
    board: &Board,
    name: &str,
    package: &Package,
    role: Role,
    earlier: &[String],
    code: &str,
) -> Result<String, String> {
    let report = board.sitrep().ok_or("there is no master report")?;
    let mut out = format!(
        "# Situation report: package {name}, round {}\n\nRole: {}\nObjective of the whole: {}\nEnvironment: {}\n\n## Mission\n{}\n",
        package.round,
        package.role.replace('_', " "),
        report.objective,
        report.environment,
        package.task
    );
    section(
        &mut out,
        "Givens, each with its source and where it stands",
        package
            .givens
            .iter()
            .filter_map(|id| Some(report.givens.iter().find(|g| g.name == *id)?.render())),
    );
    section(&mut out, "Inputs in the workspace", package.reads.clone());
    section(
        &mut out,
        "Sources that disagree, and which governs",
        report.conflicts.iter().map(|c| {
            format!(
                "{}: {} governs, not {}, because {}",
                c.about, c.governs, c.superseded, c.because
            )
        }),
    );
    section(
        &mut out,
        "Submission criteria: what it must meet",
        package.requirements.iter().filter_map(|id| {
            let r = report.requirements.iter().find(|r| r.id == *id)?;
            Some(format!("{}: {} (checked by: {})", r.id, r.text, r.check))
        }),
    );
    let mut gates = Vec::new();
    if !package.owns.is_empty() {
        gates.push(format!(
            "it writes these and nothing else: {}",
            package.owns.join(", ")
        ));
        gates.push(format!(
            "the check, which nobody can change, passes in the workspace: {}",
            package.check
        ));
        gates.push("every quantity handed in is a line of the calculator whose value a second route reached".to_string());
        gates.push("nothing in it is invented, a placeholder, unfinished, or a result written in by hand where it should be worked".to_string());
    }
    let givens = report.givens.iter();
    let mine = givens.filter(|g| package.givens.contains(&g.name));
    gates.extend(mine.filter_map(|g| g.openly()));
    gates.extend(package.gates.iter().cloned());
    section(&mut out, "Quality gates", gates);
    section(
        &mut out,
        "Edge cases to answer for",
        package
            .edges
            .iter()
            .map(|(kind, what)| format!("{kind}: {what}")),
    );
    if !package.seats.is_empty() {
        let seats: Vec<String> = package
            .seats
            .iter()
            .map(|s| s.word().replace('_', " "))
            .collect();
        let mut lines = vec![format!(
            "Before the principal engineer gets the package, each of these signs these same files or sends them back: {}",
            seats.join(", ")
        )];
        if !package.excused.is_empty() {
            lines.push(format!(
                "Left out by the principal engineer, because: {}",
                package.excused
            ));
        }
        section(&mut out, "Who signs it", lines);
    }
    section(
        &mut out,
        match role {
            Role::Engineer => "What was found in the last round, to put right now",
            _ => "What was found in the last round",
        },
        earlier.iter().cloned(),
    );
    let graph = Graph::of(board);
    let _ = write!(
        out,
        "\n## How it hangs together\nOne thing a line, with what it rests on; the graph tool shows any of them in full.\n{}",
        graph.render(&graph.slice(name), false)
    );
    if !code.is_empty() {
        let _ = write!(out, "\n## Code it touches\n{code}");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::givens::Standing;

    const REPORT: &str = r#"{"objective":"o","environment":"e","givens":[{"name":"q","what":"the roof load","value":"5","unit":"kPa","document":"loads.csv","place":"line 2","quote":"roof,5"},{"name":"w","what":"the wind","value":"1","unit":"kPa","document":"brief","place":"Loads","quote":"1 kPa"}],"requirements":[{"id":"R1","text":"t","check":"c"},{"id":"R2","text":"u","check":"c"}]}"#;

    fn package(round: u32, given: &str, needs: &[&str], state: State) -> Package {
        Package {
            role: "senior_engineer".to_string(),
            task: "Size it.".to_string(),
            owns: vec!["/app/out.csv".to_string()],
            reads: vec!["/app/loads.csv".to_string()],
            givens: vec![given.to_string()],
            requirements: vec!["R1".to_string()],
            needs: needs.iter().map(|n| n.to_string()).collect(),
            gates: vec!["it is to scale".to_string()],
            edges: vec![("wear".to_string(), "rounding".to_string())],
            check: "test -s out.csv".to_string(),
            seats: vec![Seat::Auditor, Seat::Qa],
            excused: String::new(),
            allocation: crate::meter::Allocation::default(),
            apps: false,
            round,
            state,
        }
    }

    fn board(name: &str) -> Board {
        let board = Board::new(
            std::env::temp_dir()
                .join(format!("om-ple-context-{}-{name}", std::process::id()))
                .join("board.jsonl"),
        );
        let report = Sitrep::read(&om_json::parse(REPORT.as_bytes()).unwrap()).unwrap();
        board.report(report).unwrap();
        board.stand("q", Standing::BriefOnly).unwrap();
        board
    }

    #[test]
    fn intake_and_survey_agree_on_the_original_words_without_certifying_them() {
        let lab = crate::stand::desk("Check the joint.\nThe limit is 0.35 mm.");
        let before = Graph::lead(&lab.desk);
        let at = before.at(Kind::Brief, "brief-L2").unwrap();
        let id = format!("%{}", before.nodes[at].id);
        let claim = crate::givens::Claim {
            id: "C1".into(),
            quote: "0.35 mm".into(),
            sentence: "The limit is 0.35 mm.".into(),
            value: "0.35".into(),
            unit: "mm".into(),
            same: vec![],
            others: vec![crate::givens::Stated {
                document: "drawing.pdf".into(),
                value: "0.30".into(),
                unit: "mm".into(),
                text: "clearance 0.30 mm".into(),
                revision: "B".into(),
                place: "p2".into(),
                loose: false,
            }],
        };
        lab.desk
            .board
            .survey(vec![claim], vec!["drawing.pdf".into()])
            .unwrap();
        let after = Graph::lead(&lab.desk);
        let hit = after.about(&after.slice(""), &id);
        for word in [
            "0.35 mm",
            "0.30",
            "drawing.pdf",
            "THE FILES SAY OTHERWISE",
            "hop 2",
        ] {
            assert!(hit.contains(word), "{hit}");
        }
        assert!(!after.nodes.iter().any(|n| n.kind == Kind::Given));
        assert!(Graph::of(&lab.desk.board).nodes.is_empty());
    }

    #[test]
    fn recall_is_scoped_and_follows_real_edges_only() {
        let board = board("recall");
        board
            .put("geometry", package(1, "q", &[], State::Working))
            .unwrap();
        board
            .put("hidden", package(1, "w", &[], State::Working))
            .unwrap();
        let graph = Graph::of(&board);
        let mine = graph.slice("geometry");
        let q = &graph.nodes[graph.at(Kind::Given, "q").unwrap()];
        let w = &graph.nodes[graph.at(Kind::Given, "w").unwrap()];
        let tile = crate::recall::tile(q);
        assert_eq!(tile, crate::recall::tile(w));
        let exact = graph.about(&mine, &format!("%{}", q.id));
        assert_eq!(exact, graph.about(&mine, &tile));
        assert!(!exact.contains("Text candidates"));
        assert!(graph.about(&mine, &format!("%{}", w.id)).is_empty());
        for stale in ["%q", "@q", "%loads.csv", "@kPa"] {
            assert!(graph.about(&mine, stale).is_empty());
        }
        let hits = graph.about(&mine, "kPa loads");
        assert!(
            hits.contains("Text candidates") && hits.contains("geometry") && hits.contains("5 kPa"),
            "{hits}"
        );
        assert!(!hits.contains("1 kPa") && !hits.contains("hidden"));
        assert_eq!(hits, graph.about(&mine, "kPa loads"));
    }

    #[test]
    fn a_revised_report_retires_the_old_address() {
        let board = board("revision");
        let first = Graph::of(&board);
        let id = &first.nodes[first.at(Kind::Given, "q").unwrap()].id;
        let changed = REPORT.replace("5", "6");
        board
            .report(Sitrep::read(&om_json::parse(changed.as_bytes()).unwrap()).unwrap())
            .unwrap();
        let now = Graph::of(&board);
        assert!(now.about(&now.slice(""), &format!("%{id}")).is_empty());
        assert!(now.about(&now.slice(""), "q").contains("6 kPa"));
    }

    #[test]
    fn a_package_sees_what_it_rests_on_and_no_other_packages_work() {
        let board = board("slice");
        let done = State::Integrated("ab  /app/geo.csv\n".to_string());
        board.put("geometry", package(1, "q", &[], done)).unwrap();
        board
            .put("other", package(1, "w", &[], State::Working))
            .unwrap();
        let back = State::Returned(vec!["the load is halved".to_string()]);
        board
            .put("loads", package(1, "q", &["geometry"], back))
            .unwrap();
        board
            .put("loads", package(2, "q", &["geometry"], State::Working))
            .unwrap();
        let line = om_calc::Entry::from_json(
            &om_json::parse(br#"{"given":"a","value":"2","unit":"m","source":"s"}"#).unwrap(),
            b"",
        )
        .unwrap();
        let (book, _) = om_calc::call("", om_calc::Action::Run, &[line], &[]).unwrap();
        board.book("geometry", "/scratch/b.jsonl", &book);

        let graph = Graph::of(&board);
        for (at, node) in graph.nodes.iter().enumerate() {
            assert!(node.edges.iter().all(|(_, to)| *to < at), "{node:?}");
        }
        assert_eq!(graph, Graph::of(&board));
        let text = graph.render(&graph.slice("loads"), true);
        for part in [
            "round 2",
            "-repairs->",
            "the load is halved",
            "-rests_on->",
            "/app/geo.csv",
            "geometry/a",
            "given \"q\": 5 kPa [loads.csv, line 2] (only the task's instructions say so)",
        ] {
            assert!(text.contains(part), "{part:?} is not in {text}");
        }
        assert!(!text.contains("other") && !text.contains("given \"w\"") && !text.contains("R2"));
        let about = graph.about(&graph.slice("loads"), "q");
        assert!(about.contains("What rests on it") && about.contains("package \"loads\""));
    }

    #[test]
    fn a_scoped_report_names_the_gates_the_criteria_and_who_signs() {
        let board = board("scoped");
        let p = package(2, "q", &[], State::Working);
        board.put("loads", p.clone()).unwrap();
        let faults = ["qa_engineer: the unit is missing".to_string()];
        let said = scoped(&board, "loads", &p, Role::Engineer, &faults, "file x.py").unwrap();
        for part in [
            "q = 5 kPa [loads.csv, line 2] (only the task's instructions say so)",
            "it says that q = 5 kPa is used and that only",
            "## Submission criteria",
            "R1: t",
            "## Quality gates",
            "test -s out.csv",
            "it is to scale",
            "adversarial auditor, qa engineer",
            "to put right now\n- qa_engineer: the unit is missing",
            "wear: rounding",
            "## Code it touches\nfile x.py",
        ] {
            assert!(said.contains(part), "{part:?} is not in {said}");
        }
        assert!(!said.contains("w = 1 kPa") && !said.contains("R2"));
    }

    #[test]
    fn who_signed_the_leads_lines_and_what_a_slice_leaves_out() {
        let board = board("signed");
        let done = |path: &str| State::Integrated(format!("ab  {path}\n"));
        board
            .put("geometry", package(1, "q", &[], done("/app/geo.csv")))
            .unwrap();
        board
            .put("other", package(1, "w", &[], done("/app/other.csv")))
            .unwrap();
        let line = om_calc::Entry::from_json(
            &om_json::parse(br#"{"given":"a","value":"2","unit":"m","source":"s"}"#).unwrap(),
            b"",
        )
        .unwrap();
        let (book, _) = om_calc::call("", om_calc::Action::Run, &[line], &[]).unwrap();
        board.book(LEAD, "/scratch/b.jsonl", &book);
        board
            .sign("geometry", Seat::Qa, "ab  /app/geo.csv\n", Vec::new())
            .unwrap();
        let finding = Finding {
            id: "F1".to_string(),
            severity: "blocking".to_string(),
            place: "p".to_string(),
            what: "wrong".to_string(),
            evidence: "e".to_string(),
            open: true,
        };
        board
            .sign(
                "other",
                Seat::Auditor,
                "ab  /app/other.csv\n",
                vec![finding],
            )
            .unwrap();

        let graph = Graph::of(&board);
        let all = (0..graph.nodes.len()).collect();
        let text = graph.render(&all, true);
        assert_eq!(text.matches(&format!("\"{LEAD}/a\"")).count(), 1, "{text}");
        for part in [
            "\"qa_engineer on geometry\": signed -signs->",
            "\"adversarial_auditor on other\": not signed",
        ] {
            assert_eq!(text.matches(part).count(), 1, "{part}: {text}");
        }
        assert!(graph.slice("unknown_worker").is_empty());
        let mine = graph.slice("geometry");
        let seen = graph.render(&mine, false);
        assert!(
            seen.contains("/app/geo.csv") && !seen.contains("other"),
            "{seen}"
        );
        assert!(!seen.contains(": "), "{seen}");
        let about = graph.about(&mine, "geo.csv");
        assert_eq!(
            about.matches("File \"/app/geo.csv\"").count()
                + about.matches("file \"/app/geo.csv\"").count(),
            1,
            "{about}"
        );
        assert!(!about.contains("5 kPa [loads.csv"), "{about}");
    }

    #[test]
    fn a_seat_left_out_is_said_with_its_reason() {
        let board = board("excused");
        let mut p = package(1, "q", &[], State::Working);
        board.put("loads", p.clone()).unwrap();
        let said = |p: &Package| scoped(&board, "loads", p, Role::Engineer, &[], "").unwrap();
        assert!(!said(&p).contains("Left out"));
        p.excused = "one file".to_string();
        assert!(said(&p).contains("Left out by the principal engineer, because: one file"));
    }
}
