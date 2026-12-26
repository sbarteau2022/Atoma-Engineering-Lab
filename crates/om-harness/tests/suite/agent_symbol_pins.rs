//! Packet CODE-PIN, symbol pins at a reset: under a plan whose resets pin
//! symbols (plan version 15), a reset hands in each reached file by the
//! symbols the record proves the run read in that file version, with their
//! spans and digests, instead of the whole file; or the whole file, the
//! case named (no symbol read, file level only, stale graph, no saving).
//!
//! Provenance: the replies are a hand-built protocol case (see `agent_kit`);
//! the workspace is `agent_graph::Files`, whose files are byte strings in
//! the test; the code graph is built from the same bytes by
//! `code_kit::code_of`, a real in-memory graph. The expected messages are
//! written here from their stated form, not by the code under test. Every
//! run below is a real run of the loop and every replay a real replay.

use super::agent_code::with_code;
use super::agent_graph::{handed_of, key_of, pinned_of, with_work, Files};
use super::agent_kit::replays;
use super::agent_kit::*;
use super::agent_reset::{big, get, kinds_of, rechain, restate, with_reset, GOAL};
use super::code_kit::{tree, Tree};
use super::slice_code::{CALLS_RS, FREE_RS, KIND_RS, USE_RS};
use om_harness::agent::code::CodePort;
use om_harness::agent::sitrep::facts;
use om_harness::ir::harness_loop::{
    EntryKind, FilePin, GraphPolicy, LoopOutcome, LoopPlan, Message, NativeCall, NoticeRole,
    PinRule, SymbolPin, ToolTarget, WholeWhy,
};
use om_harness::{run_loop_ports, sha256, EnginePort, LoopLog, LoopPorts, LoopRun, WorkspacePort};

// ------------------------------------------------------------------ fixtures

/// `KIND_RS` with a long function after it, so that its symbols are much
/// smaller than the whole file.
fn kind_big() -> String {
    format!(
        "{KIND_RS}\nfn filler() -> u32 {{\n{}    0\n}}\n",
        "    0 +\n".repeat(600)
    )
}

const MORE_V1: &str = "pub fn more() -> u32 {\n    3\n}\n";
const MORE_V2: &str = "pub fn more() -> u32 {\n    4\n}\n";
const CALLS_V2: &str =
    "use crate::kind::Kind;\n\npub fn calls(k: Kind) -> u8 {\n    k.tag() + 1\n}\n";
const K_C: &str = "int Kind = 1;\n";

/// The tree the code graph is built from (each file as the graph read it).
fn files_of(kind: &str) -> Vec<(&'static str, String)> {
    vec![
        ("native/k.c", K_C.to_string()),
        ("src/calls.rs", CALLS_RS.to_string()),
        ("src/free.rs", FREE_RS.to_string()),
        ("src/kind.rs", kind.to_string()),
        ("src/more.rs", MORE_V1.to_string()),
        ("src/use.rs", USE_RS.to_string()),
    ]
}

fn graph_tree(kind: &str) -> Tree {
    let owned = files_of(kind);
    let borrowed: Vec<(&str, &str)> = owned.iter().map(|(p, t)| (*p, t.as_str())).collect();
    tree(&borrowed)
}

/// The workspace the run reads: `src/calls.rs` answers the graph's bytes
/// once, then another version; `src/more.rs` answers another version than
/// the graph's every time.
fn workspace(kind: &str) -> Files {
    Files::new(&[
        ("native/k.c", K_C),
        ("src/free.rs", FREE_RS),
        ("src/kind.rs", kind),
        ("src/use.rs", USE_RS),
    ])
    .with(
        "src/calls.rs",
        vec![
            Ok(CALLS_RS.as_bytes().to_vec()),
            Ok(CALLS_V2.as_bytes().to_vec()),
        ],
    )
    .with("src/more.rs", vec![Ok(MORE_V2.as_bytes().to_vec())])
}

/// Reset at 500 permille, report 100 permille, a graph of depth 2 with the
/// file budget `budget`, the code graph `graph`, symbol pins `pins`.
fn pins_plan(graph: om_ir::digest::Digest32, budget: u16, pins: bool) -> LoopPlan {
    let mut p = with_work(
        with_reset(parts(), 500, 100, 3),
        Some(GraphPolicy {
            depth: 2,
            file_budget_permille: budget,
            symbol_pins: pins,
        }),
    );
    let code = with_code(graph, 16);
    p.tools.extend(
        code.tools
            .into_iter()
            .filter(|t| matches!(t.target, ToolTarget::SymbolRead | ToolTarget::SeamWalk)),
    );
    p.policy.code = code.policy.code;
    p.policy.prefix_stable = true;
    plan(p)
}

fn file_read(id: &str, path: &str) -> NativeCall {
    native(id, "file_read", &[("path", s(path))])
}

fn sym(id: &str, path: &str, name: &str) -> NativeCall {
    native(id, "symbol_read", &[("name", s(name)), ("path", s(path))])
}

fn run(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut HandBuilt,
    files: &mut Files,
    t: &Tree,
) -> LoopRun {
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        library: None,
        code: Some(&t.code as &dyn CodePort),
        verifier: None,
        memory: None,
        workspace: Some(files as &mut dyn WorkspacePort),
        turns: None,
        bus: None,
        regulator: None,
        journal: None,
    };
    let run = run_loop_ports(
        plan,
        model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .unwrap_or_else(|e| panic!("the run aborted: {}", e.error));
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    run
}

/// The calls of the first, big turn: every case of the rule.
fn every_case() -> Vec<NativeCall> {
    vec![
        // src/calls.rs: a symbol read of the graph's bytes, then the file
        // read answers another version: stale.
        sym("c1", "src/calls.rs", "calls"),
        file_read("c2", "src/calls.rs"),
        // src/kind.rs: read whole, then three symbols, one inside another,
        // and one of them twice: the two outermost are pinned.
        file_read("k1", "src/kind.rs"),
        sym("k2", "src/kind.rs", "<impl Kind>::tag"),
        sym("k3", "src/kind.rs", "Kind"),
        sym("k4", "src/kind.rs", "<impl Kind>"),
        sym("k5", "src/kind.rs", "Kind"),
        // src/free.rs: no symbol read.
        file_read("f1", "src/free.rs"),
        // native/k.c: the graph holds it at file level only.
        file_read("n1", "native/k.c"),
        sym("n2", "native/k.c", "Kind"),
        // src/more.rs: the symbol read is refused as stale, and the file
        // read is of that same version.
        sym("m1", "src/more.rs", "more"),
        file_read("m2", "src/more.rs"),
        // src/use.rs: a symbol read whose message is not smaller.
        file_read("u1", "src/use.rs"),
        sym("u2", "src/use.rs", "hard"),
    ]
}

/// The symbol message of `path` at `key`, from its stated form.
fn symbol_message(path: &str, text: &str, symbols: &[(&str, u32, u32, SymbolPin)]) -> Vec<u8> {
    let mut out = format!(
        "== file {path} at commit {} (key sha256={}, {} bytes, {} lines), {} symbols as read in this run; the rest of the file is not shown\n",
        "ab".repeat(20),
        key_of(path, text),
        text.len(),
        text.split_inclusive('\n').count(),
        symbols.len()
    );
    for (name, first, last, pin) in symbols {
        let cut = &text[pin.start as usize..pin.end as usize];
        out.push_str(&format!(
            "-- symbol {name} at bytes {}..{}, lines {first}..{last} (sha256={}, surface sha256={}, body sha256={})\n{cut}",
            pin.start,
            pin.end,
            sha256(cut.as_bytes()),
            pin.surface,
            pin.body
        ));
        if !cut.ends_with('\n') {
            out.push('\n');
        }
    }
    out.into_bytes()
}

/// The pin the graph gives for `name` in `path`: its span and digests, and
/// the content digest computed here from the span of `text`.
fn graph_pin(t: &Tree, path: &str, name: &str, text: &str) -> SymbolPin {
    let f = &t.code.symbol(path.as_bytes(), name.as_bytes()).unwrap()[0];
    SymbolPin {
        name: sha256(name.as_bytes()),
        start: f.start,
        end: f.end,
        content: sha256(&text.as_bytes()[f.start as usize..f.end as usize]),
        surface: f.surface,
        body: f.body,
    }
}

fn notices(messages: &[Message]) -> Vec<(u32, Vec<u8>)> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Notice {
                role: NoticeRole::Pinned(i),
                text,
            } => Some((*i, text.clone())),
            _ => None,
        })
        .collect()
}

fn report_of(messages: &[Message]) -> String {
    messages
        .iter()
        .find_map(|m| match m {
            Message::Notice {
                role: NoticeRole::Reset(_),
                text,
            } => Some(String::from_utf8(text.clone()).unwrap()),
            _ => None,
        })
        .expect("no report")
}

// --------------------------------------------------------------------- tests

/// Every case of the rule in one reset: the symbols read in the version
/// reached (outermost, each once, ascending, spans and digests as the graph
/// gives them, bytes the spans of the stored file), and the whole file for
/// each named fallback. The handed entry, the leading messages and the
/// report agree; the run replays and its facts verify.
#[test]
fn a_reset_pins_the_symbols_read_and_names_each_whole_file_case() {
    let mut rig = Rig::new("pins-cases");
    let kind = kind_big();
    let t = graph_tree(&kind);
    let plan = pins_plan(t.code.graph_digest(), 200, true);
    assert_eq!(&plan.encode()[12..14], &[15, 0]);
    let mut files = workspace(&kind);
    let mut model = HandBuilt::replies(vec![
        big(every_case()),
        calling(vec![restate("s1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run(&mut rig, &plan, &mut model, &mut files, &t);

    let handed = handed_of(&run);
    assert_eq!(handed.len(), 1);
    let (_, h) = &handed[0];
    // Canonical order, by path; each reached file pinned.
    let order = [
        ("native/k.c", K_C),
        ("src/calls.rs", CALLS_V2),
        ("src/free.rs", FREE_RS),
        ("src/kind.rs", kind.as_str()),
        ("src/more.rs", MORE_V2),
        ("src/use.rs", USE_RS),
    ];
    let keys: Vec<_> = order.iter().map(|(p, b)| key_of(p, b)).collect();
    assert_eq!(h.handed, keys);
    assert!(h.cut.is_empty());

    // src/kind.rs: Kind (lines 1..4) and <impl Kind> (lines 6..13), the
    // method inside it shown by it, Kind once.
    let kind_pins = vec![
        graph_pin(&t, "src/kind.rs", "Kind", &kind),
        graph_pin(&t, "src/kind.rs", "<impl Kind>", &kind),
    ];
    let kind_message = symbol_message(
        "src/kind.rs",
        &kind,
        &[
            ("Kind", 1, 4, kind_pins[0]),
            ("<impl Kind>", 6, 13, kind_pins[1]),
        ],
    );
    let whole = |p: &str, b: &str| pinned_of(p, b).len() as u64;
    let pins = h.pins.as_ref().expect("the entry has pins");
    let expected = vec![
        FilePin {
            whole_bytes: whole("native/k.c", K_C),
            pinned_bytes: whole("native/k.c", K_C),
            rule: PinRule::Whole(WholeWhy::FileLevelOnly),
        },
        FilePin {
            whole_bytes: whole("src/calls.rs", CALLS_V2),
            pinned_bytes: whole("src/calls.rs", CALLS_V2),
            rule: PinRule::Whole(WholeWhy::Stale),
        },
        FilePin {
            whole_bytes: whole("src/free.rs", FREE_RS),
            pinned_bytes: whole("src/free.rs", FREE_RS),
            rule: PinRule::Whole(WholeWhy::NoSymbolRead),
        },
        FilePin {
            whole_bytes: whole("src/kind.rs", &kind),
            pinned_bytes: kind_message.len() as u64,
            rule: PinRule::Symbols(kind_pins.clone()),
        },
        FilePin {
            whole_bytes: whole("src/more.rs", MORE_V2),
            pinned_bytes: whole("src/more.rs", MORE_V2),
            rule: PinRule::Whole(WholeWhy::Stale),
        },
        FilePin {
            whole_bytes: whole("src/use.rs", USE_RS),
            pinned_bytes: whole("src/use.rs", USE_RS),
            rule: PinRule::Whole(WholeWhy::NoSaving),
        },
    ];
    assert_eq!(pins, &expected);
    // The saving is real, and the use.rs case is no saving because its
    // symbol message is not smaller.
    assert!(kind_message.len() * 3 < pinned_of("src/kind.rs", &kind).len());
    let use_pin = graph_pin(&t, "src/use.rs", "hard", USE_RS);
    let use_message = symbol_message("src/use.rs", USE_RS, &[("hard", 3, 8, use_pin)]);
    assert!(use_message.len() >= pinned_of("src/use.rs", USE_RS).len());
    // The stored bytes of the pinned spans are those of the stored file.
    for p in &kind_pins {
        assert_eq!(
            get(&rig, &p.content),
            kind.as_bytes()[p.start as usize..p.end as usize]
        );
    }

    // The leading messages are exactly these, in that order.
    let sent = &model.requests[1].messages;
    let expected_messages: Vec<Vec<u8>> = order
        .iter()
        .map(|(p, b)| {
            if *p == "src/kind.rs" {
                kind_message.clone()
            } else {
                pinned_of(p, b)
            }
        })
        .collect();
    let got: Vec<Vec<u8>> = notices(sent).into_iter().map(|(_, t)| t).collect();
    assert_eq!(got, expected_messages);
    assert_eq!(
        h.file_bytes,
        expected_messages
            .iter()
            .map(|m| m.len() as u64)
            .sum::<u64>()
    );
    // The report names each file's rule and saving, first in its section.
    let report = report_of(sent);
    let section = report
        .split("== work graph")
        .nth(1)
        .expect("no work graph section");
    let lines: Vec<&str> = section.lines().skip(1).take(6).collect();
    let saved = whole("src/kind.rs", &kind) - kind_message.len() as u64;
    assert_eq!(
        lines,
        [
            format!(
                "  pinned native/k.c (key sha256={}): whole, the code graph holds it at file level only, {n} of {n} bytes, 0 saved",
                keys[0],
                n = whole("native/k.c", K_C)
            ),
            format!(
                "  pinned src/calls.rs (key sha256={}): whole, its symbols were read in another version (stale graph), {n} of {n} bytes, 0 saved",
                keys[1],
                n = whole("src/calls.rs", CALLS_V2)
            ),
            format!(
                "  pinned src/free.rs (key sha256={}): whole, no symbol of it was read, {n} of {n} bytes, 0 saved",
                keys[2],
                n = whole("src/free.rs", FREE_RS)
            ),
            format!(
                "  pinned src/kind.rs (key sha256={}): 2 symbols, {} of {} bytes, {saved} saved",
                keys[3],
                kind_message.len(),
                whole("src/kind.rs", &kind)
            ),
            format!(
                "  pinned src/more.rs (key sha256={}): whole, its symbols were read in another version (stale graph), {n} of {n} bytes, 0 saved",
                keys[4],
                n = whole("src/more.rs", MORE_V2)
            ),
            format!(
                "  pinned src/use.rs (key sha256={}): whole, its symbols would not be smaller, {n} of {n} bytes, 0 saved",
                keys[5],
                n = whole("src/use.rs", USE_RS)
            ),
        ]
    );
    // The facts verify, and the run replays with no port.
    facts(&run.log, &plan, &rig.store).unwrap();
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

/// The same run under the same graph with the switch off pins every file
/// whole, as before: no pins in the entry, the whole messages, no pin line.
#[test]
fn with_the_switch_off_the_same_run_pins_whole_files() {
    let mut rig = Rig::new("pins-off");
    let kind = kind_big();
    let t = graph_tree(&kind);
    let plan = pins_plan(t.code.graph_digest(), 200, false);
    assert_eq!(&plan.encode()[12..14], &[10, 0]);
    let mut files = workspace(&kind);
    let mut model = HandBuilt::replies(vec![
        big(every_case()),
        calling(vec![restate("s1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run(&mut rig, &plan, &mut model, &mut files, &t);
    let (_, h) = &handed_of(&run)[0];
    assert_eq!(h.pins, None);
    let sent = &model.requests[1].messages;
    assert_eq!(
        notices(sent)[3].1,
        pinned_of("src/kind.rs", &kind),
        "kind.rs is pinned whole"
    );
    assert!(!report_of(sent).contains("  pinned "));
    replays(&mut rig, &plan, &run);
}

/// The file budget is spent on the message pinned, in canonical order:
/// the symbol message of kind.rs fits a budget its whole file does not,
/// and the first file that does not fit and every one after it are cut.
/// With whole files the same budget cuts kind.rs and every file after it.
#[test]
fn the_budget_is_spent_on_the_message_pinned_and_cut_in_order() {
    let kind = kind_big();
    let t = graph_tree(&kind);
    let calls = || {
        vec![
            file_read("k1", "src/kind.rs"),
            sym("k2", "src/kind.rs", "Kind"),
            file_read("u1", "src/use.rs"),
            file_read("f1", "src/free.rs"),
        ]
    };
    let kind_pin = graph_pin(&t, "src/kind.rs", "Kind", &kind);
    let kind_message = symbol_message("src/kind.rs", &kind, &[("Kind", 1, 4, kind_pin)]);
    let free = pinned_of("src/free.rs", FREE_RS).len();
    let use_ = pinned_of("src/use.rs", USE_RS).len();
    // 2 permille of 100 000 tokens: 200 tokens, 800 bytes.
    let budget = 800;
    // free.rs first, then kind.rs's symbols fit; use.rs does not.
    assert!(
        free + kind_message.len() <= budget,
        "{free} {}",
        kind_message.len()
    );
    assert!(
        free + kind_message.len() + use_ > budget,
        "{free} {} {use_}",
        kind_message.len()
    );
    // Whole, kind.rs does not fit after free.rs.
    assert!(free + pinned_of("src/kind.rs", &kind).len() > budget);
    let (kf, kk, ku) = (
        key_of("src/free.rs", FREE_RS),
        key_of("src/kind.rs", &kind),
        key_of("src/use.rs", USE_RS),
    );
    for (pins, handed, cut) in [
        (true, vec![kf, kk], vec![ku]),
        (false, vec![kf], vec![kk, ku]),
    ] {
        let mut rig = Rig::new(if pins {
            "pins-budget"
        } else {
            "pins-budget-off"
        });
        let plan = pins_plan(t.code.graph_digest(), 2, pins);
        let mut files = workspace(&kind);
        let mut model = HandBuilt::replies(vec![
            big(calls()),
            calling(vec![restate("s1", GOAL, "", "")]),
            calling(vec![finish("f1", "done")]),
        ]);
        let run = run(&mut rig, &plan, &mut model, &mut files, &t);
        let (_, h) = &handed_of(&run)[0];
        assert_eq!(h.budget_bytes, budget as u64);
        assert_eq!((&h.handed, &h.cut), (&handed, &cut), "pins={pins}");
        if pins {
            assert_eq!(
                h.pins
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|p| p.pinned_bytes)
                    .collect::<Vec<_>>(),
                [free as u64, kind_message.len() as u64]
            );
            assert_eq!(h.file_bytes, (free + kind_message.len()) as u64);
            assert_eq!(
                notices(&model.requests[1].messages)[1].1,
                kind_message,
                "kind.rs by its symbol"
            );
        } else {
            assert_eq!(h.file_bytes, free as u64);
        }
        replays(&mut rig, &plan, &run);
    }
}

/// A handed entry whose pins are not the ones the record gives is refused
/// by the facts: a whole pin claimed for a symbol file, a symbol dropped,
/// and the reason of a whole pin changed.
#[test]
fn forged_pins_are_refused_by_the_facts() {
    let mut rig = Rig::new("pins-forged");
    let kind = kind_big();
    let t = graph_tree(&kind);
    let plan = pins_plan(t.code.graph_digest(), 200, true);
    let mut files = workspace(&kind);
    let mut model = HandBuilt::replies(vec![
        big(every_case()),
        calling(vec![restate("s1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run(&mut rig, &plan, &mut model, &mut files, &t);
    let kinds = kinds_of(&run.log);
    let at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Handed(_)))
        .unwrap();
    type Forge = fn(&mut Vec<FilePin>);
    let forges: [(&str, Forge); 3] = [
        ("kind.rs pinned whole", |p| {
            p[3].pinned_bytes = p[3].whole_bytes;
            p[3].rule = PinRule::Whole(WholeWhy::NoSymbolRead);
        }),
        ("a symbol of kind.rs dropped", |p| {
            if let PinRule::Symbols(s) = &mut p[3].rule {
                s.pop();
            }
        }),
        ("free.rs's reason changed", |p| {
            p[2].rule = PinRule::Whole(WholeWhy::FileLevelOnly)
        }),
    ];
    for (what, forge) in forges {
        let mut altered = kinds.clone();
        let EntryKind::Handed(h) = &mut altered[at] else {
            unreachable!()
        };
        let pins = h.pins.as_mut().unwrap();
        forge(pins);
        h.file_bytes = pins.iter().map(|p| p.pinned_bytes).sum();
        let (bytes, head) = rechain(&run.log, &altered);
        let forged = LoopLog::decode_verified(&bytes, head).unwrap();
        let e = facts(&forged, &plan, &rig.store).unwrap_err().to_string();
        assert!(
            e.contains("a handed entry is not the handing its reset's graph and file budget give"),
            "{what}: {e}"
        );
    }
    // The handed entry with its pins taken away is refused too.
    let mut altered = kinds.clone();
    let EntryKind::Handed(h) = &mut altered[at] else {
        unreachable!()
    };
    h.pins = None;
    let (bytes, head) = rechain(&run.log, &altered);
    let forged = LoopLog::decode_verified(&bytes, head).unwrap();
    assert!(facts(&forged, &plan, &rig.store).is_err());
}
