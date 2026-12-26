//! The work graph and the pinned files of packet CTX-2 (R22 card sections
//! 13a and 13b): a file read served from a plan-declared workspace, the
//! run's work graph with proven and claimed links, and, at a reset under a
//! graph policy, the neighbourhood of the open work and the whole files it
//! reached, pinned after the system text. One test or more per hypothesis
//! H-GR-1 to H-GR-7.
//!
//! Provenance: packet CTX-2. The replies are a hand-built protocol case (see
//! `agent_kit`); the verifier answers and the memory are the hand-built ports
//! of `agent_policy`; the workspace is [`Files`], a hand-built port written
//! here whose files are byte strings in the test (the real folder port,
//! `DirWorkspace`, is tested in `om-harness-model`). Every run below is a
//! real run of the loop (`run_loop_ports`) and every replay a real replay.

use super::agent_kit::*;
use super::agent_policy::{
    attempt, commit, hypothesis, recall, research, with_attempts, with_memory, with_phases,
    Notebook, Scripted,
};
use super::agent_reset::{
    big, dispositions, get, kinds_of, rechain, resets_of, restate, shown_in, turns_of, with_reset,
    GOAL,
};
use om_harness::agent::graph::{self, LinkKind, Node, WorkGraph};
use om_harness::agent::sitrep::facts;
use om_harness::ir::harness_loop::{
    ArgValue, CallRefusal, Disposition, EntryKind, Exclusion, GraphFault, GraphPolicy, HandedBody,
    LoopOutcome, LoopPlan, LoopPlanParts, Message, NativeCall, NoticeRole, ParamDecl, ParamType,
    PathFault, ToolTarget, WorkspaceRef,
};
use om_harness::{
    replay_loop, run_loop_ports, sha256, DeliverableStore, DirStore, EnginePort, Listing, LoopLog,
    LoopPorts, LoopRun, MemoryPort, ModelPort, VerifierPort, WorkspaceFault, WorkspacePort,
};
use om_ir::digest::Digest32;
use std::collections::BTreeSet;

// ------------------------------------------------------------------- plans

/// The declared commit: 20 bytes, as a SHA-1 commit is.
pub(super) const COMMIT: [u8; 20] = [0xab; 20];

fn line_param(name: &str) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Int { lo: 1, hi: 1 << 20 },
        description: format!("the {name} line").into_bytes(),
        required: false,
        default: None,
        format: None,
    }
}

fn str_param(name: &str, max_bytes: u32) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Str { max_bytes },
        description: format!("the {name}").into_bytes(),
        required: true,
        default: None,
        format: None,
    }
}

/// The workspace with its file read tool, and the graph policy with its
/// walk tool when `graph` is given.
pub(super) fn with_work(mut p: LoopPlanParts, graph: Option<GraphPolicy>) -> LoopPlanParts {
    p.tools.push(decl(
        "file_read",
        vec![
            line_param("first"),
            line_param("last"),
            str_param("path", 4096),
        ],
        ToolTarget::FileRead,
    ));
    if graph.is_some() {
        p.tools.push(decl(
            "graph_walk",
            vec![str_param("link", 64), str_param("node", 256)],
            ToolTarget::GraphWalk,
        ));
    }
    p.policy.workspace = Some(WorkspaceRef {
        name: b"ws".to_vec(),
        commit: COMMIT.to_vec(),
        exclusions: Vec::new(),
    });
    p.policy.graph = graph;
    p
}

pub(super) const DEPTH_2: GraphPolicy = GraphPolicy {
    depth: 2,
    file_budget_permille: 200,
    symbol_pins: false,
};

/// Reset at 500 permille, report 100 permille, files under `graph`.
pub(super) fn graph_plan(graph: GraphPolicy) -> LoopPlan {
    plan(with_work(with_reset(parts(), 500, 100, 3), Some(graph)))
}

// ------------------------------------------------------------------- calls

pub(super) fn read(id: &str, path: &str) -> NativeCall {
    native(id, "file_read", &[("path", s(path))])
}

fn read_lines(id: &str, path: &str, first: i64, last: i64) -> NativeCall {
    native(
        id,
        "file_read",
        &[
            ("first", ArgValue::Int(first)),
            ("last", ArgValue::Int(last)),
            ("path", s(path)),
        ],
    )
}

pub(super) fn walk(id: &str, node: &str, link: &str) -> NativeCall {
    native(id, "graph_walk", &[("link", s(link)), ("node", s(node))])
}

// ------------------------------------------------------------------- ports

/// One answer of the hand-built workspace.
type Answer = Result<Vec<u8>, WorkspaceFault>;

/// A hand-built workspace: each path answers its versions in order (the
/// last one again once they run out), or a fault. Counts what it is asked.
pub(super) struct Files {
    files: Vec<(Vec<u8>, Vec<Answer>)>,
    pub(super) asked: Vec<Vec<u8>>,
}

impl Files {
    pub(super) fn new(files: &[(&str, &str)]) -> Files {
        Files {
            files: files
                .iter()
                .map(|(p, t)| (p.as_bytes().to_vec(), vec![Ok(t.as_bytes().to_vec())]))
                .collect(),
            asked: Vec::new(),
        }
    }

    /// Forgets every file: a replay that asked would now be refused.
    pub(super) fn files_cleared(&mut self) {
        self.files.clear();
    }

    pub(super) fn with(mut self, path: &str, answers: Vec<Answer>) -> Files {
        self.files.push((path.as_bytes().to_vec(), answers));
        self
    }
}

impl WorkspacePort for Files {
    fn read(&mut self, path: &[u8], limit: u64) -> Result<Vec<u8>, WorkspaceFault> {
        self.asked.push(path.to_vec());
        let Some((_, answers)) = self.files.iter_mut().find(|(p, _)| p == path) else {
            return Err(WorkspaceFault::Missing);
        };
        let answer = if answers.len() > 1 {
            answers.remove(0)
        } else {
            answers[0].clone()
        };
        let bytes = answer?;
        if bytes.len() as u64 > limit {
            return Err(WorkspaceFault::TooLarge);
        }
        Ok(bytes)
    }

    /// Its paths, sorted, less the excluded ones.
    fn list(&mut self, exclusions: &[Exclusion]) -> Listing {
        let mut out: Vec<Vec<u8>> = self
            .files
            .iter()
            .map(|(p, _)| p.clone())
            .filter(|p| !exclusions.iter().any(|e| e.matches(p)))
            .collect();
        out.sort();
        out.dedup();
        Ok(out)
    }
}

pub(super) const A_RS: &str = "pub fn a() -> u32 {\n    1\n}\n";
pub(super) const B_RS: &str = "pub fn b() -> u32 {\n    a() + 1\n}\n";

pub(super) fn two_files() -> Files {
    Files::new(&[("src/a.rs", A_RS), ("src/b.rs", B_RS)])
}

pub(super) fn run_ws(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    files: &mut Files,
    verifier: Option<&mut Scripted>,
    memory: Option<&mut Notebook>,
) -> LoopRun {
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        library: None,
        code: None,
        verifier: verifier.map(|v| v as &mut dyn VerifierPort),
        memory: memory.map(|m| m as &mut dyn MemoryPort),
        workspace: Some(files as &mut dyn WorkspacePort),
        turns: None,
        bus: None,
        regulator: None,
        journal: None,
    };
    run_loop_ports(
        plan,
        model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .unwrap_or_else(|e| panic!("the run aborted: {e}"))
}

// ------------------------------------------------------------------- reading

/// The file key computed here, from its definition, not by the code under
/// test: SHA-256 of "om-file-v1" 0 path 0 commit 0 bytes.
pub(super) fn key_of(path: &str, bytes: &str) -> Digest32 {
    let mut pre = b"om-file-v1\0".to_vec();
    pre.extend_from_slice(path.as_bytes());
    pre.push(0);
    pre.extend_from_slice(&COMMIT);
    pre.push(0);
    pre.extend_from_slice(bytes.as_bytes());
    sha256(&pre)
}

/// The pinned message of a file, from its stated form.
pub(super) fn pinned_of(path: &str, bytes: &str) -> Vec<u8> {
    let lines = bytes.split_inclusive('\n').count();
    format!(
        "== file {path} at commit {} (key sha256={}, {} bytes, {lines} lines), whole, as read in this run\n{bytes}",
        "ab".repeat(20),
        key_of(path, bytes),
        bytes.len()
    )
    .into_bytes()
}

pub(super) fn handed_of(run: &LoopRun) -> Vec<(u64, HandedBody)> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| {
            let EntryKind::Handed(h) = &e.body().kind else {
                return None;
            };
            Some((e.body().seq, h.clone()))
        })
        .collect()
}

fn file_node(g: &WorkGraph, key: Digest32) -> &graph::FileFacts {
    g.node(&Node::File(key))
        .and_then(|n| n.file.as_ref())
        .unwrap_or_else(|| panic!("the graph holds no file {key}"))
}

/// The run folder of a run: plan, chain, head and a copy of the store.
pub(super) fn write_folder(rig: &Rig, plan: &LoopPlan, log: &LoopLog) -> std::path::PathBuf {
    let folder = rig.dir.path().join("folder");
    let store = folder.join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(folder.join("plan.bin"), plan.encode()).unwrap();
    let head = log.write_new(&folder.join("loop.log")).unwrap();
    std::fs::write(folder.join("loop.head"), format!("{head}\n")).unwrap();
    copy_dir(&rig.dir.path().join("store-loop"), &store);
    folder
}

fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            std::fs::create_dir_all(&target).unwrap();
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

// ------------------------------------------------------------------ H-GR-1

/// A plan without the new policy keeps its plan bytes and version, and a
/// reset without a graph policy keeps the CTX-1b record: no `Handed`
/// entry, and the request after it is the system text and the report
/// alone. The head of that run is pinned at the value the same script gave
/// at the CTX-1b commit (ebf1237), before this packet.
#[test]
fn h_gr_1_a_plan_without_the_new_policy_keeps_its_bytes() {
    let base = plan(parts());
    assert_eq!(&base.encode()[12..14], &[1, 0]);
    let reset_only = plan(with_reset(parts(), 500, 100, 2));
    assert_eq!(&reset_only.encode()[12..14], &[5, 0]);
    let work = plan(with_work(parts(), None));
    assert_eq!(
        &work.encode()[12..14],
        &[6, 0],
        "a workspace plan is version 6"
    );
    assert_eq!(LoopPlan::decode(&work.encode()).unwrap(), work);

    let mut rig = Rig::new("ctx2-parity");
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "one")]),
        calling(vec![restate("r1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    // A hand-built tool port: the process tool is refused the same way at
    // every run, so the chain does not depend on the temporary directory.
    let mut tools = HandBuiltTools::returning(Digest32([7; 32]), "x");
    let run = run_loop_ports(
        &reset_only,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        LoopPorts {
            library: None,
            code: None,
            verifier: None,
            memory: None,
            workspace: None,
            turns: None,
            bus: None,
            regulator: None,
            journal: None,
        },
    )
    .unwrap();
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert!(handed_of(&run).is_empty());
    assert_eq!(model.requests[1].messages.len(), 2);
    assert!(matches!(
        model.requests[1].messages[1],
        Message::Notice {
            role: NoticeRole::Reset(1),
            ..
        }
    ));
    assert_eq!(
        run.log.head().to_string(),
        CTX1B_HEAD,
        "the CTX-1b run's chain changed"
    );
    replays(&mut rig, &reset_only, &run);
}

/// The head the script of [`h_gr_1_a_plan_without_the_new_policy_keeps_its_bytes`]
/// gives at commit ebf1237 (computed there, with this test's code, before
/// any CTX-2 change was present).
const CTX1B_HEAD: &str = "5199d22ccc7e3a94f7f598526a185e253e5f0f107456d5558f947e52311cc6f0";

// ------------------------------------------------------------------ H-GR-2

/// Every node kind and every link kind in one run: research, a hypothesis
/// after it, two files read, a memory commit and a recall, a failed attempt
/// judged by its gate row, a second version of a file, a reset that drops
/// calls, and an attempt that answers the first.
pub(super) fn full_run(rig: &mut Rig) -> (LoopPlan, LoopRun, HandBuilt) {
    let plan = plan(with_work(
        with_reset(
            with_memory(with_attempts(with_phases(parts()), 8)),
            500,
            100,
            3,
        ),
        Some(DEPTH_2),
    ));
    let mut files = two_files().with(
        "src/c.rs",
        vec![Ok(b"one\n".to_vec()), Ok(b"two\n".to_vec())],
    );
    let mut model = HandBuilt::replies(vec![
        calling(vec![research("n1"), hypothesis("h1")]),
        calling(vec![read("r1", "src/a.rs"), read("r2", "src/c.rs")]),
        calling(vec![commit("m1", "a.rs holds a")]),
        calling(vec![recall("m2", "a.rs")]),
        calling(vec![attempt("a1", 0, "", "", "first src/a.rs")]),
        big(vec![read("r3", "src/c.rs")]),
        calling(vec![restate("s1", GOAL, "1=fail", "1=fail")]),
        calling(vec![attempt(
            "a2",
            1,
            "f1",
            "read src/c.rs again",
            "second",
        )]),
    ]);
    let mut verifier = Scripted::passing_after(&["f1"]);
    let mut memory = Notebook::new();
    let run = run_ws(
        rig,
        &plan,
        &mut model,
        &mut files,
        Some(&mut verifier),
        Some(&mut memory),
    );
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    (plan, run, model)
}

fn kind_of(n: &Node) -> &'static str {
    match n {
        Node::Goal => "goal",
        Node::Research(_) => "research",
        Node::Hypothesis(_) => "hypothesis",
        Node::Attempt(_) => "attempt",
        Node::GateRow(_) => "gate",
        Node::Call { .. } => "call",
        Node::File(_) => "file",
        Node::MemoryEntry(_) => "memory",
        Node::Reset(_) => "reset",
        Node::UserTurn(_) => "user_turn",
    }
}

/// The graph is one byte string: built from the run folder and from the
/// live run it is the same bytes, and the digest the reset recorded is the
/// digest of the graph of the chain before it. One planted fault per node
/// kind and per link kind fails verification, naming it.
#[test]
fn h_gr_2_the_graph_is_one_byte_string_and_a_planted_fault_is_named() {
    let mut rig = Rig::new("ctx2-full");
    let (plan, run, _) = full_run(&mut rig);
    let live = graph::build(&run.log, &plan, &rig.store).unwrap();
    let folder = write_folder(&rig, &plan, &run.log);
    let read = graph::build(
        &LoopLog::read_verified(&folder.join("loop.log"), run.log.head()).unwrap(),
        &LoopPlan::decode(&std::fs::read(folder.join("plan.bin")).unwrap()).unwrap(),
        &DirStore::open(folder.join("store")).unwrap(),
    )
    .unwrap();
    assert_eq!(read.encode(), live.encode());
    assert!(live.encode().starts_with(b"om-work-graph\x01\x00"));
    // The reset's record: the graph of the chain before the Reset entry.
    let handed = handed_of(&run);
    assert_eq!(handed.len(), 1);
    let h = &handed[0].1;
    // Depth 2 from attempt 1 (made_of, then read) reaches src/a.rs and the
    // first src/c.rs; the call after it reaches the second src/c.rs. The
    // newest version of each path is pinned, in path order; the older one
    // is cut and named.
    let (ka, kc1, kc2) = (
        key_of("src/a.rs", A_RS),
        key_of("src/c.rs", "one\n"),
        key_of("src/c.rs", "two\n"),
    );
    assert_eq!(h.handed, [ka, kc2]);
    assert_eq!(h.cut, [kc1]);
    let before = run.log.prefix(h.entries as usize).unwrap();
    assert_eq!(
        graph::build(&before, &plan, &rig.store).unwrap().digest(),
        h.graph
    );

    let node_kinds: BTreeSet<&str> = live.nodes.iter().map(|n| kind_of(&n.node)).collect();
    assert_eq!(
        node_kinds,
        BTreeSet::from([
            "goal",
            "research",
            "hypothesis",
            "attempt",
            "gate",
            "call",
            "file",
            "memory",
            "reset"
        ]),
        "the run does not hold every node kind"
    );
    let link_kinds: BTreeSet<LinkKind> = live.links.iter().map(|l| l.kind).collect();
    // Every link kind but `for_turn`, which only a plan with a turn policy
    // proves (packet HAR-TURN; `agent_turns.rs` plants its fault).
    assert_eq!(
        link_kinds,
        LinkKind::ALL
            .into_iter()
            .filter(|k| *k != LinkKind::ForTurn)
            .collect::<BTreeSet<_>>(),
        "the run does not hold every link kind"
    );
    assert!(graph::verify(&live, &run.log, &plan, &rig.store).is_ok());

    // One fault per node kind: the node's proving entry moved by one.
    for kind in &node_kinds {
        let i = live
            .nodes
            .iter()
            .position(|n| kind_of(&n.node) == *kind)
            .unwrap();
        let mut planted = live.clone();
        planted.nodes[i].at.seq += 1;
        let e = graph::verify(&planted, &run.log, &plan, &rig.store)
            .unwrap_err()
            .to_string();
        let named = format!("node={}", live.nodes[i].node.reference());
        assert!(
            e.contains("the graph differs at a node") && e.contains(&named),
            "{kind}: {e}"
        );
    }
    // One fault per link kind: a proof entry the record does not hold.
    for kind in LinkKind::ALL
        .into_iter()
        .filter(|k| *k != LinkKind::ForTurn)
    {
        let i = live.links.iter().position(|l| l.kind == kind).unwrap();
        let mut planted = live.clone();
        planted.links[i].proof[0].seq += 1000;
        let e = graph::verify(&planted, &run.log, &plan, &rig.store)
            .unwrap_err()
            .to_string();
        let l = &live.links[i];
        let named = format!(
            "link={} -{}-> {}",
            l.from.reference(),
            kind.name(),
            l.to.reference()
        );
        assert!(
            e.contains("the graph differs at a link") && e.contains(&named),
            "{}: {e}",
            kind.name()
        );
    }
    // A node removed, and one added, are named too.
    let mut fewer = live.clone();
    let gone = fewer.nodes.pop().unwrap();
    let e = graph::verify(&fewer, &run.log, &plan, &rig.store)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("the graph lacks a node the record proves")
            && e.contains(&gone.node.reference()),
        "{e}"
    );
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

// ------------------------------------------------------------------ H-GR-3

/// Altering or removing an entry that proves a link, in a record rebuilt
/// around the change so the chain itself verifies, is refused: by the
/// chain's own placement check, by the facts (which re-check each read
/// against the stored bytes and each `Handed` against the graph of the
/// chain before it), or by replay. A claimed link is never walked: it is
/// kept apart, the walk does not follow it and the walk tool refuses it as
/// a link type.
#[test]
fn h_gr_3_a_forged_proof_is_refused_and_a_claim_is_never_walked() {
    let mut rig = Rig::new("ctx2-proofs");
    let (plan, run, _) = full_run(&mut rig);
    let live = graph::build(&run.log, &plan, &rig.store).unwrap();
    let kinds = kinds_of(&run.log);

    let refused = |kinds: &[EntryKind], rig: &mut Rig| -> String {
        let (bytes, head) = rechain(&run.log, kinds);
        let forged = match LoopLog::decode_verified(&bytes, head) {
            Ok(log) => log,
            Err(e) => return format!("chain: {e}"),
        };
        if let Err(e) = facts(&forged, &plan, &rig.store) {
            return format!("facts: {e}");
        }
        if let Err(e) = graph::build(&forged, &plan, &rig.store) {
            return format!("graph: {e}");
        }
        match replay_loop(&plan, &forged, &rig.store) {
            Ok(_) => panic!("a forged record was accepted"),
            Err(e) => format!("replay: {e}"),
        }
    };

    // Every entry that proves a link, other than the Open entry, removed.
    let proving: BTreeSet<u64> = live
        .links
        .iter()
        .flat_map(|l| l.proof.iter().map(|a| a.seq))
        .filter(|seq| *seq > 0)
        .collect();
    assert!(proving.len() >= 8, "{proving:?}");
    for seq in &proving {
        let mut fewer = kinds.clone();
        fewer.remove(*seq as usize);
        let why = refused(&fewer, &mut rig);
        assert!(!why.is_empty(), "entry {seq}");
    }

    // The read of src/a.rs altered: another key, another content.
    let read_at = kinds
        .iter()
        .position(|k| {
            matches!(k, EntryKind::Turn(t) if t.calls.iter().any(|c| matches!(c.disposition, Disposition::FileRead { .. })))
        })
        .unwrap();
    for field in 0..3 {
        let mut altered = kinds.clone();
        let EntryKind::Turn(t) = &mut altered[read_at] else {
            unreachable!()
        };
        let Disposition::FileRead {
            key, content, last, ..
        } = &mut t.calls[0].disposition
        else {
            unreachable!()
        };
        if field == 0 {
            *key = sha256(b"another file");
        } else if field == 1 {
            *content = sha256(b"other bytes");
        } else {
            *last += 1;
        }
        let why = refused(&altered, &mut rig);
        let words = [
            "facts: harness.sitrep: a file read's key is not the key of its path, the plan's commit and its bytes",
            "facts: harness.sitrep: the store does not hold bytes the chain names (what=file bytes",
            "facts: harness.sitrep: a file read's lines shown are not the lines its reply asks of its bytes",
        ][field];
        assert!(why.starts_with(words), "{field}: {why}");
    }
    // The Handed entry altered: its graph, neighbourhood, handed and cut
    // lists, each refused naming the reset.
    let handed_at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Handed(_)))
        .unwrap();
    for field in 0..5 {
        let mut altered = kinds.clone();
        let EntryKind::Handed(h) = &mut altered[handed_at] else {
            unreachable!()
        };
        if field == 0 {
            h.graph = sha256(b"another graph");
        } else if field == 1 {
            h.neighbourhood = sha256(b"another neighbourhood");
        } else if field == 2 {
            h.handed.reverse();
        } else if field == 3 {
            h.cut.push(sha256(b"a file never read"));
        } else {
            h.file_bytes -= 1;
        }
        let why = refused(&altered, &mut rig);
        assert!(
            why.starts_with(
                "facts: harness.sitrep: a handed entry is not the handing its reset's graph and file budget give"
            ) && why.contains("reset=1"),
            "{field}: {why}"
        );
    }
    // The Handed entry naming a graph of other entries: the chain's own
    // placement check refuses it.
    let mut other = kinds.clone();
    let EntryKind::Handed(h) = &mut other[handed_at] else {
        unreachable!()
    };
    h.entries -= 1;
    let why = refused(&other, &mut rig);
    assert!(
        why.starts_with(
            "chain: harness.loop.log: a handed entry's graph is not of the entries before its reset"
        ),
        "{why}"
    );
    // The Handed entry removed: the next entry is refused for not being it.
    let mut without = kinds.clone();
    without.remove(handed_at);
    let why = refused(&without, &mut rig);
    assert!(
        why.starts_with(
            "facts: harness.sitrep: a reset under a graph policy is not directly followed by its handed entry"
        ),
        "{why}"
    );
    // A chain that ends at the reset, before its Handed entry (a run cut
    // off there): refused naming the reset.
    let cut_off = kinds[..handed_at].to_vec();
    let why = refused(&cut_off, &mut rig);
    assert!(
        why.starts_with(
            "facts: harness.sitrep: the chain ends after a reset under a graph policy and before its handed entry (reset=1)"
        ),
        "{why}"
    );

    // The claims: attempt 1's summary does not count (it is not its cause
    // or changes); attempt 2's changes mention src/c.rs, read before it.
    assert!(!live.claimed.is_empty());
    for c in &live.claimed {
        assert_eq!(c.kind, "mentions");
        assert!(matches!(c.to, Node::File(_)));
        // No proven link stands for a claim.
        assert!(!live.links.iter().any(|l| l.from == c.from && l.to == c.to));
        // A walk from the claimant to any depth does not reach it through
        // the claim.
        let n = graph::walk(&live, &[c.from], 1);
        assert!(!n.reached.iter().any(|(r, _)| *r == c.to), "{c:?}");
    }
    let claimed = live
        .claimed
        .iter()
        .find(|c| c.from == Node::Attempt(2))
        .unwrap_or_else(|| panic!("no claim of attempt 2: {:?}", live.claimed));
    let Node::File(k) = claimed.to else {
        unreachable!()
    };
    assert_eq!(file_node(&live, k).path, b"src/c.rs");
}

/// The walk tool refuses `mentions` as a link type, an unknown node, and a
/// reference it cannot read, each receipted; a good walk answers the
/// proven links out and in.
#[test]
fn h_gr_3_the_walk_tool_answers_proven_links_and_refuses_the_rest() {
    let mut rig = Rig::new("ctx2-walk-tool");
    let plan = graph_plan(DEPTH_2);
    let mut files = two_files();
    let ka = key_of("src/a.rs", A_RS);
    let mut model = HandBuilt::replies(vec![
        calling(vec![read("r1", "src/a.rs")]),
        calling(vec![
            walk("w1", &format!("file:{ka}"), "read"),
            walk("w2", &format!("file:{ka}"), "mentions"),
            walk("w3", "attempt:9", "read"),
            walk("w4", "call:01.0", "read"),
        ]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_ws(&mut rig, &plan, &mut model, &mut files, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let good = shown_in(&model, 2, "w1");
    assert!(
        good.contains("read links out and in of file:")
            && good.contains("  in call:1.0 (proof entries "),
        "{good}"
    );
    let d = dispositions(&run);
    let faults: Vec<GraphFault> = d
        .iter()
        .filter_map(|d| {
            let Disposition::Refused(CallRefusal::GraphRefused { fault, .. }) = d else {
                return None;
            };
            Some(*fault)
        })
        .collect();
    assert_eq!(
        faults,
        [
            GraphFault::NoSuchLink,
            GraphFault::NoSuchNode,
            GraphFault::Malformed
        ]
    );
    assert!(shown_in(&model, 2, "w2").contains("mentions is not a link type"));
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

// ------------------------------------------------------------------ H-GR-4

/// After a graph reset the request is the system text, the reached files
/// whole in canonical order (by path, whatever order they were read in),
/// then the report. The same files at two resets give byte-identical
/// leading messages. The `Handed` entry names what was pinned and the
/// budget.
#[test]
fn h_gr_4_pinned_files_follow_the_system_text_in_canonical_order() {
    let mut rig = Rig::new("ctx2-pinned");
    let plan = graph_plan(DEPTH_2);
    let mut files = two_files();
    let mut model = HandBuilt::replies(vec![
        // Read b before a: the pinned order is the canonical one.
        big(vec![read("r1", "src/b.rs"), read("r2", "src/a.rs")]),
        calling(vec![restate("s1", GOAL, "", "")]),
        big(vec![echo("e1", "one")]),
        calling(vec![restate("s2", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_ws(&mut rig, &plan, &mut model, &mut files, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let resets = resets_of(&run);
    assert_eq!(resets.len(), 2);

    let first = &model.requests[1].messages;
    assert_eq!(first.len(), 4, "{first:?}");
    assert_eq!(first[0], Message::System(b"You are a worker.".to_vec()));
    assert_eq!(
        first[1],
        Message::Notice {
            role: NoticeRole::Pinned(1),
            text: pinned_of("src/a.rs", A_RS),
        }
    );
    assert_eq!(
        first[2],
        Message::Notice {
            role: NoticeRole::Pinned(2),
            text: pinned_of("src/b.rs", B_RS),
        }
    );
    let Message::Notice {
        role: NoticeRole::Reset(1),
        text: report,
    } = &first[3]
    else {
        panic!("the report is not last: {first:?}")
    };
    let report = String::from_utf8(report.clone()).unwrap();
    assert!(
        report.contains("== work graph: proven links within 2 of "),
        "{report}"
    );
    assert!(report.contains("not a parsed code graph"), "{report}");
    // The second reset: the same files, the same leading messages.
    let second = &model.requests[3].messages;
    assert_eq!(second.len(), 4);
    assert_eq!(second[..3], first[..3]);

    let handed = handed_of(&run);
    assert_eq!(handed.len(), 2);
    for (n, (_, h)) in handed.iter().enumerate() {
        assert_eq!(h.reset, n as u32 + 1);
        assert_eq!(
            h.handed,
            [key_of("src/a.rs", A_RS), key_of("src/b.rs", B_RS)]
        );
        assert!(h.cut.is_empty());
        assert_eq!(
            h.file_bytes,
            (pinned_of("src/a.rs", A_RS).len() + pinned_of("src/b.rs", B_RS).len()) as u64
        );
        // window * permille / 1000 tokens at 4 bytes per token.
        assert_eq!(h.budget_bytes, 100_000 * 200 / 1000 * 4);
    }
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

/// The file budget is kept: the files that fit are pinned in canonical
/// order up to the first that does not, and that one and the rest are cut
/// and named by key in the `Handed` entry and in the report.
#[test]
fn h_gr_4_the_file_budget_is_kept_and_cut_files_are_named() {
    let mut rig = Rig::new("ctx2-budget");
    // 1 permille of 100 000 tokens: 100 tokens, 400 bytes. a.rs's message
    // fits, b.rs's does not beside it.
    let plan = graph_plan(GraphPolicy {
        depth: 2,
        file_budget_permille: 1,
        symbol_pins: false,
    });
    let pa = pinned_of("src/a.rs", A_RS).len();
    let pb = pinned_of("src/b.rs", B_RS).len();
    assert!(pa <= 400 && pa + pb > 400, "{pa} {pb}");
    let mut files = two_files();
    let mut model = HandBuilt::replies(vec![
        big(vec![read("r1", "src/a.rs"), read("r2", "src/b.rs")]),
        calling(vec![restate("s1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_ws(&mut rig, &plan, &mut model, &mut files, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let (_, h) = &handed_of(&run)[0];
    let (ka, kb) = (key_of("src/a.rs", A_RS), key_of("src/b.rs", B_RS));
    assert_eq!(h.handed, [ka]);
    assert_eq!(h.cut, [kb]);
    assert_eq!(h.file_bytes, pa as u64);
    assert_eq!(h.budget_bytes, 400);
    let sent = &model.requests[1].messages;
    assert_eq!(sent.len(), 3);
    assert!(matches!(
        sent[1],
        Message::Notice {
            role: NoticeRole::Pinned(1),
            ..
        }
    ));
    let Message::Notice { text, .. } = &sent[2] else {
        panic!()
    };
    let report = String::from_utf8(text.clone()).unwrap();
    assert!(report.contains(&format!("file:{kb}")), "{report}");
    replays(&mut rig, &plan, &run);
}

// ------------------------------------------------------------------ H-GR-5

/// What the harness handed in and what the agent asked for are kept apart:
/// a file handed in and never read again has `asked_at` empty; one read
/// again after it was handed in has both lists.
#[test]
fn h_gr_5_handed_in_and_asked_for_are_kept_apart() {
    let mut rig = Rig::new("ctx2-asked");
    let plan = graph_plan(DEPTH_2);
    let mut files = two_files();
    let mut model = HandBuilt::replies(vec![
        big(vec![read("r1", "src/a.rs"), read("r2", "src/b.rs")]),
        calling(vec![restate("s1", GOAL, "", "")]),
        calling(vec![
            read("r3", "src/a.rs"),
            read_lines("r4", "src/a.rs", 2, 2),
        ]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_ws(&mut rig, &plan, &mut model, &mut files, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(shown_in(&model, 3, "r4").lines().nth(1), Some("    1"));
    let g = graph::build(&run.log, &plan, &rig.store).unwrap();
    let a = file_node(&g, key_of("src/a.rs", A_RS));
    assert_eq!(a.read_at, [(1, 0)]);
    assert_eq!(a.handed_in_at, [1]);
    assert_eq!(a.asked_at, [(3, 0), (3, 1)]);
    let b = file_node(&g, key_of("src/b.rs", B_RS));
    assert_eq!(b.read_at, [(1, 1)]);
    assert_eq!(b.handed_in_at, [1]);
    assert!(b.asked_at.is_empty());
    replays(&mut rig, &plan, &run);
}

// ------------------------------------------------------------------ H-GR-6

/// A run with reads, a graph reset and a graph walk replays to the same
/// head with no workspace at all; the files changing afterwards changes
/// nothing, because every answer is in the store by digest.
#[test]
fn h_gr_6_a_graph_run_replays_with_no_workspace() {
    let mut rig = Rig::new("ctx2-replay");
    let plan = graph_plan(DEPTH_2);
    let mut files = two_files();
    let mut model = HandBuilt::replies(vec![
        big(vec![read("r1", "src/a.rs"), read("r2", "src/b.rs")]),
        calling(vec![restate("s1", GOAL, "", "")]),
        calling(vec![walk("w1", "call:1.0", "read")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_ws(&mut rig, &plan, &mut model, &mut files, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(files.asked.len(), 2, "the workspace is asked once per read");
    assert!(dispositions(&run)
        .iter()
        .any(|d| matches!(d, Disposition::GraphWalked { .. })));
    assert!(shown_in(&model, 3, "w1").contains(&format!("  out file:{}", key_of("src/a.rs", A_RS))));
    // Replay holds no workspace port.
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.head(), run.log.head());
    // The files change; the record and its replay do not.
    files.files.clear();
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.encode(), run.log.encode());
    let f = facts(&run.log, &plan, &rig.store).unwrap();
    assert_eq!(f.head, run.log.head());
    // The stored bytes are what the reads saw.
    for (path, text) in [("src/a.rs", A_RS), ("src/b.rs", B_RS)] {
        let g = graph::build(&run.log, &plan, &rig.store).unwrap();
        let ff = file_node(&g, key_of(path, text));
        assert_eq!(get(&rig, &ff.content), text.as_bytes());
    }
    // A live walk answer is rebuilt from the chain at the call: a changed
    // answer in the store is refused.
    let walked = turns_of(&run)
        .iter()
        .flat_map(|t| t.calls.clone())
        .find_map(|c| {
            let Disposition::GraphWalked { answer, .. } = c.disposition else {
                return None;
            };
            Some(answer)
        })
        .unwrap();
    assert!(rig.store.get(&walked).unwrap().is_some());
    // A walk whose graph digest or answer is changed, in a record rebuilt
    // around it, is refused: the facts build the graph of its entries again.
    let kinds = kinds_of(&run.log);
    let at = kinds
        .iter()
        .position(|k| {
            matches!(k, EntryKind::Turn(t) if t.calls.iter().any(|c| matches!(c.disposition, Disposition::GraphWalked { .. })))
        })
        .unwrap();
    for field in 0..2 {
        let mut altered = kinds.clone();
        let EntryKind::Turn(t) = &mut altered[at] else {
            unreachable!()
        };
        let Disposition::GraphWalked { graph, answer, .. } = &mut t.calls[0].disposition else {
            unreachable!()
        };
        if field == 0 {
            *graph = sha256(b"another graph");
        } else {
            *answer = rig.store.put(b"another answer").unwrap();
        }
        let (bytes, head) = rechain(&run.log, &altered);
        let forged = LoopLog::decode_verified(&bytes, head).unwrap();
        let e = facts(&forged, &plan, &rig.store).unwrap_err().to_string();
        assert!(
            e.contains("a graph walk's answer is not the answer the graph of its entries gives"),
            "{field}: {e}"
        );
    }
}

// ------------------------------------------------------------------ H-GR-7

/// The workspace refuses absolute paths, `..`, paths it reports as leaving
/// the root or naming a directory, and missing files, each as a receipted
/// refusal; the loop asks the workspace only for paths its own rule
/// accepted, and the refusals replay with no workspace.
#[test]
fn h_gr_7_path_refusals_are_receipted() {
    let mut rig = Rig::new("ctx2-paths");
    let plan = plan(with_work(parts(), None));
    let mut files = two_files()
        .with("link/out.rs", vec![Err(WorkspaceFault::Escapes)])
        .with("src", vec![Err(WorkspaceFault::NotAFile)])
        .with("bin.dat", vec![Ok(vec![0xff, 0xfe])]);
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            read("p1", "/etc/passwd"),
            read("p2", "src/../../x"),
            read("p3", "./src/a.rs"),
            read("p4", "link/out.rs"),
            read("p5", "src"),
            read("p6", "src/none.rs"),
            read("p7", "bin.dat"),
            read_lines("p8", "src/a.rs", 4, 9),
        ]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_ws(&mut rig, &plan, &mut model, &mut files, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let faults: Vec<PathFault> = dispositions(&run)
        .iter()
        .filter_map(|d| {
            let Disposition::Refused(CallRefusal::PathRefused(f)) = d else {
                return None;
            };
            Some(*f)
        })
        .collect();
    let ka = sha256(A_RS.as_bytes());
    assert_eq!(
        faults,
        [
            PathFault::Absolute,
            PathFault::DotDot,
            PathFault::NotCanonical,
            PathFault::Escapes,
            PathFault::NotAFile,
            PathFault::Missing,
            PathFault::NotText {
                content: sha256(&[0xff, 0xfe])
            },
            PathFault::LineRange {
                content: ka,
                lines: 3
            },
        ]
    );
    // The loop's own rule refuses before the workspace is asked.
    assert_eq!(
        files.asked,
        [
            b"link/out.rs".to_vec(),
            b"src".to_vec(),
            b"src/none.rs".to_vec(),
            b"bin.dat".to_vec(),
            b"src/a.rs".to_vec()
        ]
    );
    assert!(shown_in(&model, 1, "p1")
        .contains("refused: cannot read /etc/passwd: the path is absolute"));
    assert!(shown_in(&model, 1, "p4").contains("leaves the workspace through a symbolic link"));
    replays(&mut rig, &plan, &run);
    // A plan that names a workspace refuses to run without its port.
    let mut tools = EnginePort::new(&rig.engine);
    let mut model = HandBuilt::replies(vec![calling(vec![finish("f1", "done")])]);
    let e = match run_loop_ports(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        LoopPorts {
            library: None,
            code: None,
            verifier: None,
            memory: None,
            workspace: None,
            turns: None,
            bus: None,
            regulator: None,
            journal: None,
        },
    ) {
        Ok(_) => panic!("a workspace plan ran without its port"),
        Err(e) => e.to_string(),
    };
    assert!(
        e.contains("the plan names a workspace and no workspace port was given"),
        "{e}"
    );
}

/// A memory or a workspace beside a plan that names none is refused before
/// the run opens, as a stray code graph, library or bus is: the run would
/// go on without it and nobody would be told. The model is never asked.
#[test]
fn a_memory_or_workspace_port_beside_a_plan_that_names_none_is_refused() {
    let mut rig = Rig::new("ctx2-stray-ports");
    let plain = plan(parts());
    let mut tools = EnginePort::new(&rig.engine);
    let mut model = HandBuilt::replies(vec![calling(vec![finish("f1", "done")])]);
    let mut notebook = Notebook::new();
    let e = match run_loop_ports(
        &plain,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        LoopPorts {
            memory: Some(&mut notebook),
            ..LoopPorts::default()
        },
    ) {
        Ok(_) => panic!("a memory port beside a plan without a memory ran"),
        Err(e) => e.to_string(),
    };
    assert!(
        e.contains("a memory port was given and the plan names no memory"),
        "{e}"
    );
    let mut files = two_files();
    let e = match run_loop_ports(
        &plain,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        LoopPorts {
            workspace: Some(&mut files),
            ..LoopPorts::default()
        },
    ) {
        Ok(_) => panic!("a workspace port beside a plan without a workspace ran"),
        Err(e) => e.to_string(),
    };
    assert!(
        e.contains("a workspace port was given and the plan names no workspace"),
        "{e}"
    );
    assert!(model.requests.is_empty());
    assert!(files.asked.is_empty());
}
