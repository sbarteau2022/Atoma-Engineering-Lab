//! Packet CODE-4, the code port in a run: plan version 10 and its two tool
//! targets, `symbol_read` and `seam_walk`. Plans 1 to 9 keep their bytes;
//! version 10 exists only when a plan asks for a code graph.
//!
//! Provenance: the replies are a hand-built protocol case (see
//! `agent_kit`); the workspace is `agent_graph::Files`; the code graph is
//! built from the same bytes by `code_kit::code_of`, a real in-memory graph
//! and not a table of answers. Every run is a real run of the loop and
//! every replay a real replay.

use super::agent_graph::{read, with_work, Files, COMMIT, DEPTH_2};
use super::agent_kit::*;
use super::agent_reset::{dispositions, get, kinds_of, rechain, shown_in, with_reset};
use super::agent_turns::with_listed;
use super::code_kit::{code_of, tree, with_file, Tree};
use super::slice_code::{BASE, KIND_RS};
use om_harness::agent::code::{
    decode_seams, CodePort, CodeRefusal, CodeSeam, FileFact, MemoryCode, SymbolFact,
};
use om_harness::agent::sitrep::facts;
use om_harness::agent::slice::{dispatch_check_code, Decomposition};
use om_harness::ir::harness_loop::{
    ArchivePolicy, CallRefusal, CodeFault, CodePolicy, Disposition, EntryKind, Exclusion,
    FinishVerifier, LoopOutcome, LoopPlan, LoopPlanParts, Message, NativeCall, ParamDecl,
    ParamType, PathFault, SliceRef, ToolDecl, ToolOffer, ToolTarget, MAX_SYMBOL_DEFINITIONS,
    MAX_SYMBOL_READ_BYTES,
};
use om_harness::{
    replay_loop, run_loop_ports, sha256, EnginePort, LoopAbort, LoopLog, LoopPorts, LoopRun,
    ModelPort, WorkspacePort,
};
use om_ir::digest::Digest32;

// ------------------------------------------------------------------- plans

fn archived() -> LoopPlanParts {
    let mut p = parts();
    let int = |name: &str, min: i64, max: i64| ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Int { lo: min, hi: max },
        description: format!("the {name}").into_bytes(),
        required: true,
        default: None,
        format: None,
    };
    p.tools.push(ToolDecl {
        offer: ToolOffer {
            name: b"recall".to_vec(),
            description: b"read back an archived message exactly".to_vec(),
            params: vec![int("archive", 1, 1000), int("message", 0, 65535)],
        },
        target: ToolTarget::Recall,
    });
    p.archive = Some(ArchivePolicy {
        trigger_permille: 500,
        keep_recent_turns: 2,
        pointer_text: b"Earlier messages were archived unchanged.".to_vec(),
    });
    p
}

/// One plan of each version 1 to 9, the least that makes each version.
fn plans_1_to_9() -> Vec<LoopPlanParts> {
    let mut v3 = parts();
    v3.verifier = Some(FinishVerifier {
        name: b"check".to_vec(),
    });
    let mut v4 = parts();
    v4.policy.hooks = true;
    let v6 = with_work(with_reset(parts(), 500, 100, 3), Some(DEPTH_2));
    let mut v7 = v6.clone();
    v7.policy.workspace.as_mut().unwrap().exclusions = Exclusion::defaults();
    let mut v9 = v7.clone();
    v9.policy.prefix_stable = true;
    vec![
        parts(),
        archived(),
        v3,
        v4,
        with_reset(parts(), 500, 100, 3),
        v6,
        v7,
        with_listed(parts(), &["x"]),
        v9,
    ]
}

fn symbol_tool(name: &str, target: ToolTarget) -> ToolDecl {
    let text = |n: &str| ParamDecl {
        name: n.as_bytes().to_vec(),
        ty: ParamType::Str { max_bytes: 4096 },
        description: format!("the {n}").into_bytes(),
        required: true,
        default: None,
        format: None,
    };
    ToolDecl {
        offer: ToolOffer {
            name: name.as_bytes().to_vec(),
            description: format!("the {name} tool").into_bytes(),
            params: vec![text("name"), text("path")],
        },
        target,
    }
}

/// A workspace plan with a code policy and the two symbol tools.
pub(super) fn with_code(graph: Digest32, max_seams: u32) -> LoopPlanParts {
    let mut p = with_work(parts(), None);
    p.policy.prefix_stable = true;
    p.tools
        .push(symbol_tool("symbol_read", ToolTarget::SymbolRead));
    p.tools.push(symbol_tool("seam_walk", ToolTarget::SeamWalk));
    p.policy.code = Some(CodePolicy {
        graph,
        c_family: false,
        max_seams,
    });
    p
}

fn sym(id: &str, path: &str, name: &str) -> NativeCall {
    native(id, "symbol_read", &[("name", s(name)), ("path", s(path))])
}

fn seams(id: &str, path: &str, name: &str) -> NativeCall {
    native(id, "seam_walk", &[("name", s(name)), ("path", s(path))])
}

fn try_run(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    files: &mut Files,
    code: Option<&dyn CodePort>,
) -> Result<LoopRun, Box<LoopAbort>> {
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        library: None,
        code,
        verifier: None,
        memory: None,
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
}

fn run_code(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut HandBuilt,
    files: &mut Files,
    code: &dyn CodePort,
) -> LoopRun {
    let run = try_run(rig, plan, model, files, Some(code))
        .unwrap_or_else(|e| panic!("the run aborted: {}", e.error));
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    run
}

fn code_faults(run: &LoopRun) -> Vec<CodeFault> {
    dispositions(run)
        .iter()
        .filter_map(|d| match d {
            Disposition::Refused(CallRefusal::CodeRefused { fault, .. }) => Some(*fault),
            _ => None,
        })
        .collect()
}

// ------------------------------------------------- plans 1 to 9 keep their bytes

/// The length and SHA-256 of one encoded plan of each version 1 to 9, at
/// commit 16de2c2, before any CODE-4 change, printed there by encoding
/// these same parts.
const PLANS_BEFORE: [(usize, &str); 9] = [
    (
        794,
        "d1fb5e676ff5aa0460d32701e88750e02ba1d049e639782ea4c6c974218b55e2",
    ),
    (
        989,
        "04f51ac4bc8e59c78ae77a25fa0c53dfdd91499f03f97a736ebdfaad57d48b61",
    ),
    (
        804,
        "68809d517fc1f9e5d62e1e1e5fe82c8e6102f24cb60c2c0478523e505cb7c3b2",
    ),
    (
        800,
        "feca7c56ad2dc18f61bdaacd48580ecb8880a3b985695493e05e567a9a3e7ab6",
    ),
    (
        1040,
        "7923d0f2eaac70aa054d7ccf3848d072e609f425f64c1a792553e86f74e338cf",
    ),
    (
        1327,
        "6831a5abb225b1292c486860188f098ea2efcb1aafc96eeb7c34b2522b4ea16d",
    ),
    (
        1444,
        "e6073b57dc49d896a4106b403222978cf4131e1fc5c60cc7e34612f1e27443d5",
    ),
    (
        925,
        "33f3c7b095811512681560d20d29f403a77a7c28ae5d8bd2b38a7e443a376171",
    ),
    (
        1445,
        "1dfbfe83f526ff7a332378ace97a57f3e756015d2bdd81b2613790194d375faa",
    ),
];

#[test]
fn plans_1_to_9_keep_their_bytes() {
    for (i, p) in plans_1_to_9().into_iter().enumerate() {
        assert_eq!(p.policy.code, None);
        let bytes = plan(p.clone()).encode();
        assert_eq!(&bytes[12..14], &[(i + 1) as u8, 0], "version {}", i + 1);
        assert_eq!(
            (bytes.len(), sha256(&bytes).to_string().as_str()),
            PLANS_BEFORE[i],
            "version {}",
            i + 1
        );
        // And they read back as the same parts.
        assert_eq!(LoopPlan::decode(&bytes).unwrap().parts(), &p);
    }
}

#[test]
fn version_10_is_a_plan_that_asks_for_a_code_graph_and_nothing_else() {
    let graph = sha256(b"a graph");
    let p = with_code(graph, 16);
    let bytes = plan(p.clone()).encode();
    assert_eq!(&bytes[12..14], &[10, 0]);
    let back = LoopPlan::decode(&bytes).unwrap();
    assert_eq!(back.parts(), &p);
    assert_eq!(back.encode(), bytes);
    // Without the policy and its tools the same parts are a version 9 plan.
    let mut nine = p.clone();
    nine.policy.code = None;
    nine.tools
        .retain(|t| !matches!(t.target, ToolTarget::SymbolRead | ToolTarget::SeamWalk));
    assert_eq!(&plan(nine).encode()[12..14], &[9, 0]);
    // Every half-asked form is refused, naming the rule.
    let refusal = |edit: &dyn Fn(&mut LoopPlanParts)| -> String {
        let mut q = p.clone();
        edit(&mut q);
        LoopPlan::new(q)
            .expect_err("the plan was built")
            .to_string()
    };
    // The tools without the policy, and the policy without each tool.
    let e = refusal(&|q| q.policy.code = None);
    assert!(
        e.contains("declares exactly one symbol read tool and one seam walk tool"),
        "{e}"
    );
    for target in [ToolTarget::SymbolRead, ToolTarget::SeamWalk] {
        let e = refusal(&|q| q.tools.retain(|t| t.target != target));
        assert!(
            e.contains("declares exactly one symbol read tool and one seam walk tool"),
            "{e}"
        );
    }
    let e = refusal(&|q| {
        q.tools
            .push(symbol_tool("symbol_read_2", ToolTarget::SymbolRead))
    });
    assert!(e.contains("symbol_read_tools=2"), "{e}");
    // No workspace.
    let e = refusal(&|q| {
        q.policy.workspace = None;
        q.tools.retain(|t| t.target != ToolTarget::FileRead);
    });
    assert!(e.contains("a code policy needs a workspace"), "{e}");
    // The history of plans 1 to 8.
    let e = refusal(&|q| q.policy.prefix_stable = false);
    assert!(
        e.contains("a code policy needs a prefix-stable history"),
        "{e}"
    );
    // No graph, and a seam bound outside 1 ..= 4096.
    let e = refusal(&|q| q.policy.code.as_mut().unwrap().graph = Digest32([0; 32]));
    assert!(e.contains("a code policy names no graph"), "{e}");
    for bound in [0, 4097] {
        let e = refusal(&|q| q.policy.code.as_mut().unwrap().max_seams = bound);
        assert!(e.contains("seam bound is not 1 to 4096"), "{bound}: {e}");
    }
    for bound in [1, 4096] {
        let mut q = p.clone();
        q.policy.code.as_mut().unwrap().max_seams = bound;
        LoopPlan::new(q).unwrap();
    }
    // A slice's symbol rules without a code policy name nothing.
    let t = tree(&BASE);
    let slice = sliced(&t, "slice a\ninterior-symbol src/kind.rs::Kind\n", "a");
    let mut q = with_work(parts(), None);
    q.policy.prefix_stable = true;
    q.policy.slice = Some(slice);
    let e = LoopPlan::new(q)
        .expect_err("the plan was built")
        .to_string();
    assert!(
        e.contains("a slice's symbol rules need a code policy"),
        "{e}"
    );
    // A symbol tool's parameters are exactly `name` and `path`.
    let e = refusal(&|q| {
        for t in &mut q.tools {
            if t.target == ToolTarget::SeamWalk {
                t.offer.params.pop();
            }
        }
    });
    assert!(e.contains("name") && e.contains("path"), "{e}");
}

fn sliced(t: &Tree, body: &str, name: &str) -> SliceRef {
    let text = format!(
        "om-decomposition v2\nbase {}\ncode {}\n{body}",
        t.manifest.digest(),
        t.code.graph_digest()
    );
    let d = Decomposition::parse(text.as_bytes()).unwrap();
    dispatch_check_code(&d, &t.manifest, &t.code)
        .unwrap()
        .slice(name.as_bytes())
        .unwrap()
        .slice_ref()
}

// --------------------------------------------------------------- symbol_read

#[test]
fn a_symbol_read_shows_one_symbol_with_its_path_span_and_digests() {
    let mut rig = Rig::new("code4-read");
    let mut t = tree(&BASE);
    let graph = t.code.graph_digest();
    let plan = plan(with_code(graph, 16));
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            sym("y1", "src/kind.rs", "Kind"),
            sym("y2", "src/kind.rs", "<impl Kind>::tag"),
        ]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_code(&mut rig, &plan, &mut model, &mut t.files, &t.code);
    let fact = &t.code.symbol(b"src/kind.rs", b"Kind").unwrap()[0];
    let text = "pub enum Kind {\n    A,\n    B,\n}";
    // The key and content digests computed here, from their definitions.
    let mut pre = b"om-file-v1\0src/kind.rs\0".to_vec();
    pre.extend_from_slice(&COMMIT);
    pre.push(0);
    pre.extend_from_slice(KIND_RS.as_bytes());
    let key = sha256(&pre);
    assert_eq!(
        shown_in(&model, 1, "y1"),
        format!(
            "symbol src/kind.rs::Kind bytes 0..31 (key sha256={key}, graph sha256={graph}, surface sha256={}, body sha256={}, content sha256={})\n{text}",
            fact.surface,
            fact.body,
            sha256(text.as_bytes())
        )
    );
    let tag = shown_in(&model, 1, "y2");
    assert!(
        tag.starts_with("symbol src/kind.rs::<impl Kind>::tag bytes 49..163 ("),
        "{tag}"
    );
    assert!(tag.ends_with("pub fn tag(&self) -> u8 {\n        match self {\n            Kind::A => 1,\n            Kind::B => 2,\n        }\n    }"), "{tag}");
    // The receipt.
    let d = dispositions(&run);
    let Disposition::SymbolRead {
        path,
        name,
        key: got_key,
        file,
        content,
        graph: got_graph,
        start,
        end,
        surface,
        body,
    } = &d[0]
    else {
        panic!("{:?}", d[0]);
    };
    assert_eq!(get(&rig, path), b"src/kind.rs");
    assert_eq!(get(&rig, name), b"Kind");
    assert_eq!(get(&rig, file), KIND_RS.as_bytes());
    assert_eq!(get(&rig, content), text.as_bytes());
    assert_eq!(
        (*got_key, *got_graph, *start, *end, *surface, *body),
        (key, graph, 0, 31, fact.surface, fact.body)
    );
    // Each answer is the result of its call: the request after it holds
    // the system text, one user message (the task), the reply and two tool
    // results, and nothing the harness added as a user message.
    let kinds: Vec<&str> = model.requests[1]
        .messages
        .iter()
        .map(|m| match m {
            Message::System(_) => "system",
            Message::User(_) => "user",
            Message::Notice { .. } => "notice",
            Message::Assistant { .. } => "assistant",
            Message::ToolResult { .. } => "tool",
        })
        .collect();
    assert_eq!(kinds, ["system", "user", "assistant", "tool", "tool"]);
    // The workspace was asked for the file, once per read.
    assert_eq!(
        t.files.asked,
        [b"src/kind.rs".to_vec(), b"src/kind.rs".to_vec()]
    );
}

// ----------------------------------------------------------------- seam_walk

#[test]
fn a_seam_walk_lists_the_seams_by_class_within_the_plans_bound() {
    let mut rig = Rig::new("code4-walk");
    let mut t = tree(&BASE);
    let graph = t.code.graph_digest();
    let all = t
        .code
        .seams(&[(b"src/kind.rs".to_vec(), b"Kind".to_vec())])
        .unwrap();
    assert_eq!(all.len(), 7);
    // Under a bound of 16 every seam is listed.
    let wide = plan(with_code(graph, 16));
    let mut model = HandBuilt::replies(vec![
        calling(vec![seams("w1", "src/kind.rs", "Kind")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_code(&mut rig, &wide, &mut model, &mut t.files, &t.code);
    let shown = shown_in(&model, 1, "w1");
    assert_eq!(
        shown,
        format!(
            "seams of src/kind.rs::Kind (graph sha256={graph}): 7 seams, 7 listed\n\
             hard 2\nsoft 1\nuse 2\nabi 0\nfile 2\n\
             HARD src/kind.rs:8 in <impl Kind>::tag: match on Kind\n\
             HARD src/use.rs:4 in hard: match on Kind\n\
             SOFT src/use.rs:11 in soft: match on Kind with a catch-all arm\n\
             USE src/calls.rs:1: refers to Kind\n\
             USE src/use.rs:1: refers to Kind\n\
             FILE native/k.c:0: the file is at file level (this build has no C-family parser) and writes the changed name\n\
             FILE src/calls.rs:0: line 4: a method call .tag() has no receiver type; it may reach a method of the changed symbol\n"
        )
    );
    let Disposition::SeamWalked {
        list,
        answer,
        seams: counted,
        listed,
        graph: got_graph,
        ..
    } = &dispositions(&run)[0]
    else {
        panic!("not a seam walk");
    };
    assert_eq!((*counted, *listed, *got_graph), (7, 7, graph));
    assert_eq!(decode_seams(&get(&rig, list)).unwrap(), all);
    assert_eq!(get(&rig, answer), shown.as_bytes());
    // The workspace is not read by a walk.
    assert!(t.files.asked.is_empty());

    // Under a bound of 3 the first three are listed and all are counted.
    let mut rig = Rig::new("code4-walk-bound");
    let narrow = plan(with_code(graph, 3));
    let mut model = HandBuilt::replies(vec![
        calling(vec![seams("w1", "src/kind.rs", "Kind")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_code(&mut rig, &narrow, &mut model, &mut t.files, &t.code);
    let shown = shown_in(&model, 1, "w1");
    assert!(
        shown.starts_with(&format!(
            "seams of src/kind.rs::Kind (graph sha256={graph}): 7 seams, 3 listed; the rest are over this plan's bound or in excluded paths\nhard 2\nsoft 1\nuse 0\nabi 0\nfile 0\n"
        )),
        "{shown}"
    );
    assert_eq!(shown.lines().count(), 6 + 3);
    let Disposition::SeamWalked {
        list,
        seams: counted,
        listed,
        ..
    } = &dispositions(&run)[0]
    else {
        panic!("not a seam walk");
    };
    assert_eq!((*counted, *listed), (7, 3));
    assert_eq!(decode_seams(&get(&rig, list)).unwrap(), all[..3]);

    // A seam in an excluded path is counted and not listed: the walk shows
    // no path a file read would refuse.
    let mut rig = Rig::new("code4-walk-excluded");
    let mut p = with_code(graph, 16);
    p.policy.workspace.as_mut().unwrap().exclusions = vec![Exclusion::Path(b"native".to_vec())];
    let excluding = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![seams("w1", "src/kind.rs", "Kind")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_code(&mut rig, &excluding, &mut model, &mut t.files, &t.code);
    let shown = shown_in(&model, 1, "w1");
    assert!(shown.contains("7 seams, 6 listed; the rest"), "{shown}");
    assert!(!shown.contains("native/k.c"), "{shown}");
    assert_eq!(code_faults(&run), []);
}

/// A port that answers a seam page longer than it was asked for.
struct Overlong<'a>(&'a MemoryCode);

impl CodePort for Overlong<'_> {
    fn graph_digest(&self) -> Digest32 {
        self.0.graph_digest()
    }
    fn c_family(&self) -> bool {
        self.0.c_family()
    }
    fn file(&self, path: &[u8]) -> Result<FileFact, CodeRefusal> {
        self.0.file(path)
    }
    fn symbols_of(&self, path: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        self.0.symbols_of(path)
    }
    fn seams(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<CodeSeam>, CodeRefusal> {
        self.0.seams(changed)
    }
    fn seam_page(
        &self,
        changed: &[(Vec<u8>, Vec<u8>)],
        _max: u32,
    ) -> Result<(Vec<CodeSeam>, u32), CodeRefusal> {
        let all = self.0.seams(changed)?;
        let total = all.len() as u32;
        Ok((all, total))
    }
    fn outside_digest(&self, path: &[u8], cuts: &[(u32, u32)]) -> Result<Digest32, CodeRefusal> {
        self.0.outside_digest(path, cuts)
    }
    fn bytes(&self, path: &[u8]) -> Result<Vec<u8>, CodeRefusal> {
        self.0.bytes(path)
    }
}

#[test]
fn a_seam_list_over_the_bound_stops_the_run() {
    let mut rig = Rig::new("code4-overlong");
    let mut t = tree(&BASE);
    let plan = plan(with_code(t.code.graph_digest(), 3));
    let mut model = HandBuilt::replies(vec![
        calling(vec![seams("w1", "src/kind.rs", "Kind")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let port = Overlong(&t.code);
    let abort = try_run(&mut rig, &plan, &mut model, &mut t.files, Some(&port))
        .expect_err("the run went on with a list over its bound");
    let e = abort.error.to_string();
    assert!(
        e.contains("the code graph listed more seams than it was asked for or than it counted"),
        "{e}"
    );
    assert!(e.contains("listed=7, max=3"), "{e}");
}

// ------------------------------------------------- the count of definitions

/// The graph `0` with another count of definitions for every name, as a
/// graph that counts wrongly would answer: hand-built, no file holds them.
struct Counting<'a>(&'a MemoryCode, u32);

impl CodePort for Counting<'_> {
    fn graph_digest(&self) -> Digest32 {
        self.0.graph_digest()
    }
    fn c_family(&self) -> bool {
        self.0.c_family()
    }
    fn file(&self, path: &[u8]) -> Result<FileFact, CodeRefusal> {
        self.0.file(path)
    }
    fn symbols_of(&self, path: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        self.0.symbols_of(path)
    }
    fn first_symbol(
        &self,
        path: &[u8],
        name: &[u8],
    ) -> Result<(Option<SymbolFact>, u32), CodeRefusal> {
        Ok((self.0.first_symbol(path, name)?.0, self.1))
    }
    fn seams(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<CodeSeam>, CodeRefusal> {
        self.0.seams(changed)
    }
    fn outside_digest(&self, path: &[u8], cuts: &[(u32, u32)]) -> Result<Digest32, CodeRefusal> {
        self.0.outside_digest(path, cuts)
    }
    fn bytes(&self, path: &[u8]) -> Result<Vec<u8>, CodeRefusal> {
        self.0.bytes(path)
    }
}

/// HAR-1: a count of definitions no readable file can hold is refused from
/// the port and from the record, and the largest one allowed is replayed
/// from the count alone.
#[test]
fn a_count_of_definitions_past_the_limit_is_refused_live_and_in_a_record() {
    let mut t = tree(&BASE);
    let plan = plan(with_code(t.code.graph_digest(), 3));
    let model = || {
        HandBuilt::replies(vec![
            calling(vec![sym("s1", "src/kind.rs", "Kind")]),
            calling(vec![finish("f1", "done")]),
        ])
    };
    // The port: one more than the limit stops the run, the limit does not.
    let mut rig = Rig::new("har1-count");
    let over = Counting(&t.code, MAX_SYMBOL_DEFINITIONS + 1);
    let abort = try_run(&mut rig, &plan, &mut model(), &mut t.files, Some(&over))
        .expect_err("the run went on with a count over the limit");
    let e = abort.error.to_string();
    assert!(
        e.contains("counted more definitions of a symbol than a readable file can hold"),
        "{e}"
    );
    assert!(e.contains("definitions=4194305, max=4194304"), "{e}");
    let at = Counting(&t.code, MAX_SYMBOL_DEFINITIONS);
    let run = try_run(&mut rig, &plan, &mut model(), &mut t.files, Some(&at)).unwrap();
    let ambiguous = |definitions| CodeFault::Ambiguous { definitions };
    assert_eq!(code_faults(&run), [ambiguous(MAX_SYMBOL_DEFINITIONS)]);
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.encode(), run.log.encode());

    // The record: the same run with its count edited and the chain made
    // anew. Below the limit replay finds the edit; above it no log is read.
    let two = Counting(&t.code, 2);
    let run = try_run(&mut rig, &plan, &mut model(), &mut t.files, Some(&two)).unwrap();
    assert_eq!(code_faults(&run), [ambiguous(2)]);
    let edited = |count: u32| {
        let mut kinds = kinds_of(&run.log);
        let mut found = 0;
        for kind in &mut kinds {
            let EntryKind::Turn(turn) = kind else {
                continue;
            };
            for call in &mut turn.calls {
                if let Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::Ambiguous { definitions },
                    ..
                }) = &mut call.disposition
                {
                    *definitions = count;
                    found += 1;
                }
            }
        }
        assert_eq!(found, 1);
        rechain(&run.log, &kinds)
    };
    let (bytes, head) = edited(MAX_SYMBOL_DEFINITIONS);
    let log = LoopLog::decode_verified(&bytes, head).unwrap();
    let e = replay_loop(&plan, &log, &rig.store).unwrap_err();
    assert!(e.to_string().contains("harness.loop.replay: "), "{e}");
    for count in [MAX_SYMBOL_DEFINITIONS + 1, 10_000_000, u32::MAX] {
        let (bytes, head) = edited(count);
        let e = LoopLog::decode_verified(&bytes, head)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("names more definitions than a readable file can hold")
                && e.contains(&format!("definitions={count}, max=4194304")),
            "{e}"
        );
    }
}

// ------------------------------------------------------------- hostile inputs

#[test]
fn hostile_symbol_calls_are_refused_naming_the_hole() {
    let big = format!(
        "pub fn big() {{\n{}}}\n",
        "    step();\n".repeat(MAX_SYMBOL_READ_BYTES as usize / 12 + 1)
    );
    let twins = "pub fn twin() -> u8 {\n    1\n}\n\npub fn twin() -> u8 {\n    2\n}\n";
    let mut files = BASE.to_vec();
    files.push((".env.rs", "pub fn secret() {}\n"));
    files.push(("src/big.rs", &big));
    files.push(("src/gone.rs", "pub fn gone() {}\n"));
    files.push(("src/raw.rs", "pub fn raw() {}\n"));
    files.push(("src/stale.rs", "pub fn stale() -> u8 {\n    1\n}\n"));
    files.push(("src/twins.rs", twins));
    files.sort();
    let code = code_of(&files);
    let graph = code.graph_digest();
    // The workspace as the run finds it: one file changed since the graph
    // was built, one gone, one no longer text.
    let stale_now = "pub fn stale() -> u8 {\n    2\n}\n";
    let now: Vec<(&str, &str)> = with_file(&files, "src/stale.rs", stale_now)
        .into_iter()
        .filter(|(p, _)| *p != "src/gone.rs" && *p != "src/raw.rs")
        .collect();
    let mut ws = Files::new(&now).with("src/raw.rs", vec![Ok(vec![0xff, 0xfe])]);
    let mut p = with_code(graph, 16);
    p.policy.workspace.as_mut().unwrap().exclusions = vec![Exclusion::Name(b".env.rs".to_vec())];
    let plan = plan(p);
    let mut rig = Rig::new("code4-hostile");
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            sym("h1", "src/kind.rs", "Nope"),
            sym("h2", "native/k.c", "Kind"),
            sym("h3", "docs/notes.md", "notes"),
            sym("h4", "src/stale.rs", "stale"),
            sym("h5", "src/big.rs", "big"),
            sym("h6", "src/twins.rs", "twin"),
            sym("h7", "src/gone.rs", "gone"),
            sym("h8", "src/raw.rs", "raw"),
            seams("h9", "src/kind.rs", "Nope"),
            seams("h10", "native/k.c", "Kind"),
        ]),
        calling(vec![
            sym("p1", ".env.rs", "secret"),
            sym("p2", "/etc/passwd", "root"),
            sym("p3", "src/../src/kind.rs", "Kind"),
            seams("p4", ".env.rs", "secret"),
            sym("p5", "src/kind.rs", "Kind"),
        ]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_code(&mut rig, &plan, &mut model, &mut ws, &code);
    let stale_key = {
        let mut pre = b"om-file-v1\0src/stale.rs\0".to_vec();
        pre.extend_from_slice(&COMMIT);
        pre.push(0);
        pre.extend_from_slice(stale_now.as_bytes());
        sha256(&pre)
    };
    let big_bytes = (big.len() - 1) as u32;
    assert!(big_bytes > MAX_SYMBOL_READ_BYTES);
    assert_eq!(
        code_faults(&run),
        [
            CodeFault::NoSuchSymbol,
            CodeFault::FileLevelOnly,
            CodeFault::NoSuchFile,
            CodeFault::Stale {
                key: stale_key,
                content: sha256(stale_now.as_bytes())
            },
            CodeFault::TooLarge { bytes: big_bytes },
            CodeFault::Ambiguous { definitions: 2 },
            CodeFault::File(PathFault::Missing),
            CodeFault::File(PathFault::NotText {
                content: sha256(&[0xff, 0xfe])
            }),
            CodeFault::NoSuchSymbol,
            CodeFault::FileLevelOnly,
        ]
    );
    // The loop's own path rule and the exclusions come first, as for a
    // file read, and the graph is not asked.
    let paths: Vec<PathFault> = dispositions(&run)
        .iter()
        .filter_map(|d| match d {
            Disposition::Refused(CallRefusal::PathRefused(f)) => Some(*f),
            _ => None,
        })
        .collect();
    assert_eq!(
        paths,
        [
            PathFault::Excluded,
            PathFault::Absolute,
            PathFault::DotDot,
            PathFault::Excluded
        ]
    );
    // The words name the hole and what to do instead.
    for (id, words) in [
        (
            "h1",
            "refused: no symbol src/kind.rs::Nope: the file holds no symbol of that name",
        ),
        ("h2", "the code graph holds this file at file level only"),
        ("h3", "the code graph was not built from this file"),
        ("h4", "is not the one the code graph was built from"),
        ("h5", "longer than 262144; read the file by lines"),
        ("h6", "the name has 2 definitions in the file"),
        ("h7", "refused: no symbol src/gone.rs::gone: "),
        ("h8", "refused: no symbol src/raw.rs::raw: "),
    ] {
        let text = shown_in(&model, 1, id);
        assert!(text.contains(words), "{id}: {text}");
    }
    // The stale file's text is kept, so the refusal can be checked later;
    // none of it was shown as the symbol.
    assert_eq!(
        get(&rig, &sha256(stale_now.as_bytes())),
        stale_now.as_bytes()
    );
    assert!(!shown_in(&model, 1, "h4").contains("pub fn stale"));
    // The workspace was asked only where the graph answered one definition
    // within the limit, and never for an excluded or malformed path.
    assert_eq!(
        ws.asked,
        [
            b"src/stale.rs".to_vec(),
            b"src/gone.rs".to_vec(),
            b"src/raw.rs".to_vec(),
            b"src/kind.rs".to_vec()
        ]
    );
    // The record replays with neither port, and the facts hold.
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.encode(), run.log.encode());
    facts(&run.log, &plan, &rig.store).unwrap();
}

// ------------------------------------------------------------------ the slice

#[test]
fn a_sliced_run_reads_only_its_interior_and_boundary_symbols() {
    let mut rig = Rig::new("code4-slice");
    let mut t = tree(&BASE);
    let graph = t.code.graph_digest();
    let slice = sliced(
        &t,
        "slice loop\ninterior-symbol src/kind.rs::<impl Kind>\nboundary-symbol src/kind.rs::Kind\ninterior src/free.rs\nslice report\ninterior src/use.rs\n",
        "loop",
    );
    let mut p = with_code(graph, 16);
    p.policy.slice = Some(slice);
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            // An interior symbol, a symbol inside it, a boundary symbol.
            sym("s1", "src/kind.rs", "<impl Kind>"),
            sym("s2", "src/kind.rs", "<impl Kind>::tag"),
            sym("s3", "src/kind.rs", "Kind"),
            // A symbol of a file the slice owns whole.
            sym("s4", "src/free.rs", "free"),
            // Another symbol of the same file, and one of another slice.
            sym("s5", "src/kind.rs", "count"),
            sym("s6", "src/use.rs", "hard"),
            // A name that starts like an owned one is not inside it.
            sym("s7", "src/kind.rs", "<impl Kind>x"),
            // The seam walk is scoped the same way.
            seams("s8", "src/kind.rs", "Kind"),
            seams("s9", "src/use.rs", "hard"),
            // A symbol rule gives no file-level read.
            read("s10", "src/kind.rs"),
            read("s11", "src/free.rs"),
        ]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_code(&mut rig, &plan, &mut model, &mut t.files, &t.code);
    let d = dispositions(&run);
    let kind = |d: &Disposition| match d {
        Disposition::SymbolRead { .. } => "read",
        Disposition::SeamWalked { .. } => "walked",
        Disposition::FileRead { .. } => "file",
        Disposition::Refused(CallRefusal::CodeRefused {
            fault: CodeFault::OutOfSlice,
            ..
        }) => "out-of-slice",
        Disposition::Refused(CallRefusal::PathRefused(PathFault::OutOfSlice)) => {
            "path-out-of-slice"
        }
        _ => "other",
    };
    assert_eq!(
        d[..11].iter().map(kind).collect::<Vec<_>>(),
        [
            "read",
            "read",
            "read",
            "read",
            "out-of-slice",
            "out-of-slice",
            "out-of-slice",
            "walked",
            "out-of-slice",
            "path-out-of-slice",
            "file"
        ]
    );
    assert!(shown_in(&model, 1, "s5").contains("outside this run's slice"));
    // An out-of-slice symbol is refused before the graph or the workspace
    // is asked: the workspace saw the four reads and the file read only.
    assert_eq!(t.files.asked.len(), 5);
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.head(), run.log.head());
    facts(&run.log, &plan, &rig.store).unwrap();
}

// ------------------------------------------------------ replay and determinism

fn full_run(tag: &str) -> (Rig, LoopPlan, LoopRun) {
    let mut rig = Rig::new(tag);
    let mut t = tree(&BASE);
    let plan = plan(with_code(t.code.graph_digest(), 4));
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            sym("y1", "src/kind.rs", "Kind"),
            seams("w1", "src/kind.rs", "Kind"),
            sym("y2", "src/kind.rs", "Nope"),
            read("r1", "src/use.rs"),
        ]),
        calling(vec![seams("w2", "src/kind.rs", "<impl Kind>::tag")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_code(&mut rig, &plan, &mut model, &mut t.files, &t.code);
    (rig, plan, run)
}

#[test]
fn a_code_run_is_byte_equal_twice_and_replays_with_no_port() {
    let (rig, plan, run) = full_run("code4-twice-a");
    let (_, plan_b, run_b) = full_run("code4-twice-b");
    assert_eq!(plan.encode(), plan_b.encode());
    assert_eq!(run.log.encode(), run_b.log.encode());
    assert_eq!(run.log.head(), run_b.log.head());
    // Replay holds no code graph and no workspace: the record answers.
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.encode(), run.log.encode());
    misses_every_file(&rig, &plan, &run);
    let f = facts(&run.log, &plan, &rig.store).unwrap();
    assert_eq!(f.head, run.log.head());
    // The log read back from its bytes replays too.
    let read_back = LoopLog::decode_verified(&run.log.encode(), run.log.head()).unwrap();
    assert_eq!(
        replay_loop(&plan, &read_back, &rig.store)
            .unwrap()
            .log
            .head(),
        run.log.head()
    );
}

#[test]
fn a_forged_symbol_receipt_is_refused_by_the_facts() {
    let (rig, plan, run) = full_run("code4-forged");
    let kinds = kinds_of(&run.log);
    let at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Turn(t) if !t.calls.is_empty()))
        .unwrap();
    let forge = |edit: &dyn Fn(&mut Vec<om_harness::ir::harness_loop::CallRecord>)| -> String {
        let mut altered = kinds.clone();
        let EntryKind::Turn(t) = &mut altered[at] else {
            unreachable!()
        };
        edit(&mut t.calls);
        let (bytes, head) = rechain(&run.log, &altered);
        let forged = LoopLog::decode_verified(&bytes, head).unwrap();
        facts(&forged, &plan, &rig.store)
            .expect_err("the forged record was accepted")
            .to_string()
    };
    // A span that is not the span of the stored content.
    let e = forge(&|calls| {
        let Disposition::SymbolRead { end, .. } = &mut calls[0].disposition else {
            unreachable!()
        };
        *end -= 1;
    });
    assert!(
        e.contains("a symbol read's content is not the text of its span"),
        "{e}"
    );
    // A key that is not the key of the stored file bytes.
    let e = forge(&|calls| {
        let Disposition::SymbolRead { key, .. } = &mut calls[0].disposition else {
            unreachable!()
        };
        *key = sha256(b"another file");
    });
    assert!(e.contains("a symbol read's key is not the key"), "{e}");
    // Another graph than the plan's.
    let e = forge(&|calls| {
        let Disposition::SymbolRead { graph, .. } = &mut calls[0].disposition else {
            unreachable!()
        };
        *graph = sha256(b"another graph");
    });
    assert!(e.contains("of a graph that is not the plan's"), "{e}");
    // A seam count that the stored list does not have.
    let e = forge(&|calls| {
        let Disposition::SeamWalked { listed, .. } = &mut calls[1].disposition else {
            unreachable!()
        };
        *listed += 1;
    });
    assert!(
        e.contains("a seam walk's list is not as long as its receipt says"),
        "{e}"
    );
    // A count of all seams that the shown text does not state.
    let e = forge(&|calls| {
        let Disposition::SeamWalked { seams, .. } = &mut calls[1].disposition else {
            unreachable!()
        };
        *seams += 1;
    });
    assert!(
        e.contains("a seam walk's answer is not the text of its stored seam list"),
        "{e}"
    );
    // A refusal swapped for another hole.
    let e = forge(&|calls| {
        calls[2].disposition = Disposition::Refused(CallRefusal::CodeRefused {
            fault: CodeFault::OutOfSlice,
            graph: plan.parts().policy.code.unwrap().graph,
        });
    });
    assert!(e.contains("a code refusal names the slice wrongly"), "{e}");
}

// --------------------------------------------------------------- before a run

#[test]
fn a_run_opens_only_with_the_graph_its_plan_names() {
    let mut t = tree(&BASE);
    let graph = t.code.graph_digest();
    let refused = |plan: &LoopPlan, files: &mut Files, code: Option<&dyn CodePort>| -> String {
        let mut rig = Rig::new("code4-open");
        let mut model = HandBuilt::replies(vec![calling(vec![finish("f1", "done")])]);
        let abort = try_run(&mut rig, plan, &mut model, files, code).expect_err("the run opened");
        assert!(model.requests.is_empty(), "the model was asked");
        assert!(abort.log.is_empty(), "an entry was minted");
        abort.error.to_string()
    };
    // Another graph than the plan's (here: the graph of a changed tree).
    let other = code_of(&with_file(&BASE, "src/free.rs", "pub fn free() {}\n"));
    let plan10 = plan(with_code(graph, 16));
    let e = refused(&plan10, &mut t.files, Some(&other));
    assert!(
        e.contains("the code graph port is not the graph the plan names"),
        "{e}"
    );
    // The plan says C-family files were read and the port did not read them.
    let mut p = with_code(graph, 16);
    p.policy.code.as_mut().unwrap().c_family = true;
    let e = refused(&plan(p), &mut t.files, Some(&t.code));
    assert!(
        e.contains("the code graph port is not the graph the plan names"),
        "{e}"
    );
    // A plan that names a graph, and no port.
    let e = refused(&plan10, &mut t.files, None);
    assert!(
        e.contains("the plan names a code graph and no code graph port was given"),
        "{e}"
    );
    // A port, and a plan that names none.
    let mut nine = with_work(parts(), None);
    nine.policy.prefix_stable = true;
    let e = refused(&plan(nine), &mut t.files, Some(&t.code));
    assert!(
        e.contains("a code graph port was given and the plan names no code graph"),
        "{e}"
    );
}
