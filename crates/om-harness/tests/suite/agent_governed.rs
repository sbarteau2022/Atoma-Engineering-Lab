//! Packet GOV (ONE_MIND.md §8.4.51): a governed plan (version 22) shows its
//! loop decision points to a regulator port, records each shadow verdict as
//! a `Governed` entry, and runs its default whatever the verdict says.
//!
//! The worker sees nothing of it: the same script run with and without the
//! port sends byte-identical requests and writes the same reset reports
//! (which are also what `report_recall` reads and what the memory is given).
//! Replay gives each recorded verdict back and rebuilds the same chain.
//!
//! Provenance: the regulator here is a hand-built port (least tokens, its
//! own counter as the receipt); the real one over om-regulator is
//! `om_harness_model::regulate`, tested in om-harness-model. The replies,
//! verifier and memory are the hand-built ports of `agent_kit`,
//! `agent_policy` and `agent_reset`.

use super::agent_graph::{with_work, DEPTH_2};
use super::agent_kit::*;
use super::agent_policy::{commit, recall, with_memory, Notebook};
use super::agent_reset::{big, kinds_of, rechain, resets_of, restate, with_reset, GOAL};
use om_harness::agent::sitrep::facts;
use om_harness::agent::{trigger_options, LoopOption, LoopVerdict, RegulatorPort};
use om_harness::ir::harness_loop::{
    EntryKind, LoopOutcome, LoopPlan, LoopPlanParts, LoopPoint, Message, ModelReply,
};
use om_harness::{run_loop_ports, sha256, EnginePort, LoopLog, LoopPorts, LoopRun, MemoryPort};
use om_ir::digest::Digest32;
use om_ir::OmError;

/// Proposes the option with the fewest tokens (the lowest value on a tie)
/// and names its own count as the receipt. Records every point it was shown.
struct Least {
    shown: Vec<(u32, LoopPoint, u16, Vec<LoopOption>)>,
}

impl RegulatorPort for Least {
    fn decide(
        &mut self,
        point: LoopPoint,
        turn: u32,
        default: u16,
        options: &[LoopOption],
    ) -> Result<LoopVerdict, OmError> {
        self.shown.push((turn, point, default, options.to_vec()));
        let best = options
            .iter()
            .min_by_key(|o| (o.tokens, o.value))
            .expect("a point has an option");
        Ok(LoopVerdict {
            proposed: best.value,
            receipt: sha256(&(self.shown.len() as u64).to_le_bytes()),
        })
    }
}

fn governed(mut p: LoopPlanParts) -> LoopPlanParts {
    p.policy.governed = true;
    p
}

/// Two resets, a commit and a recall between them, then a finish.
fn script() -> Vec<ModelReply> {
    vec![
        calling(vec![commit("c1", "the parser fails on tabs")]),
        big(vec![echo("e1", "one")]),
        calling(vec![restate("r1", GOAL, "", "")]),
        calling(vec![recall("m1", "parser")]),
        big(vec![echo("e2", "two")]),
        calling(vec![restate("r2", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]
}

fn run(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut HandBuilt,
    regulator: Option<&mut Least>,
) -> Result<LoopRun, String> {
    let mut tools = EnginePort::new(&rig.engine);
    let mut notebook = Notebook::new();
    let ports = LoopPorts {
        memory: Some(&mut notebook as &mut dyn MemoryPort),
        regulator: regulator.map(|r| r as &mut dyn RegulatorPort),
        ..LoopPorts::default()
    };
    run_loop_ports(
        plan,
        model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .map_err(|e| e.error.to_string())
}

/// The text with every hex run of 32 or more digits and every entry
/// number and count replaced by `#`: what is left is what a reset report
/// says, without its citations.
fn blank(text: &[u8]) -> String {
    let t = String::from_utf8_lossy(text);
    let mut out = String::new();
    let mut hex = String::new();
    for c in t.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_hexdigit() {
            hex.push(c);
            continue;
        }
        out.push_str(if hex.len() >= 32 { "#" } else { &hex });
        hex.clear();
        out.push(c);
    }
    // Entry numbers: the digits after "entry ", the count before
    // " entries)", and a report's length.
    let mut kept = String::new();
    let mut rest = out.as_str();
    while let Some(c) = rest.chars().next() {
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        // A report's own length, "(N of M bytes", moves with its citations.
        let length = kept.ends_with('(') && rest[digits..].starts_with(" of ");
        if digits > 0
            && (kept.ends_with("entry ") || rest[digits..].starts_with(" entries)") || length)
        {
            kept.push('#');
            rest = &rest[digits..];
        } else {
            kept.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    kept
}

/// Every request of the two is the same but for its citations ([`blank`]).
fn same_but_for_citations(model: &HandBuilt, model_g: &HandBuilt) {
    assert_eq!(model.requests.len(), model_g.requests.len());
    for (i, (a, b)) in model.requests.iter().zip(&model_g.requests).enumerate() {
        assert_eq!(a.tools, b.tools, "request {i}");
        assert_eq!(a.messages.len(), b.messages.len(), "request {i}");
        for (j, (x, y)) in a.messages.iter().zip(&b.messages).enumerate() {
            match (x, y) {
                (Message::Notice { role: r, text: t }, Message::Notice { role: q, text: u }) => {
                    assert_eq!(r, q, "request {i} message {j}");
                    assert_eq!(blank(t), blank(u), "request {i} message {j}");
                }
                (
                    Message::ToolResult {
                        call_id: c,
                        text: t,
                    },
                    Message::ToolResult {
                        call_id: d,
                        text: u,
                    },
                ) => {
                    assert_eq!(c, d, "request {i} message {j}");
                    assert_eq!(blank(t), blank(u), "request {i} message {j}");
                }
                _ => assert_eq!(x, y, "request {i} message {j}"),
            }
        }
    }
}

/// No result is clipped: a clip falls where the citations' lengths put it,
/// which the governed entries shift.
fn base() -> LoopPlanParts {
    let mut p = with_memory(with_reset(parts(), 500, 100, 2));
    p.result_clip_bytes = 1 << 16;
    p
}

#[test]
fn a_governed_run_sends_what_the_ungoverned_run_sends_and_records_each_verdict() {
    let mut rig = Rig::new("gov-plain");
    let plain = plan(base());
    let mut model = HandBuilt::replies(script());
    let ran = run(&mut rig, &plain, &mut model, None).unwrap();
    assert_eq!(ran.outcome, LoopOutcome::Finished, "{:?}", ran.faults);

    let mut rig_g = Rig::new("gov-governed");
    let gov = plan(governed(base()));
    let mut model_g = HandBuilt::replies(script());
    let mut least = Least { shown: Vec::new() };
    let ran_g = run(&mut rig_g, &gov, &mut model_g, Some(&mut least)).unwrap();
    assert_eq!(ran_g.outcome, LoopOutcome::Finished, "{:?}", ran_g.faults);

    // Nothing of the governor reaches the worker: every request is the
    // same, and so is every reset report (what report_recall and the
    // memory are given).
    // A reset report cites the chain by entry number and digest, and the
    // plan by digest; those citations differ (the chain holds the Governed
    // entries, the plan is version 22). With them blanked every request is
    // the same: no verdict, point or option is rendered.
    same_but_for_citations(&model, &model_g);
    let texts = |r: &LoopRun| {
        resets_of(r)
            .iter()
            .map(|b| (b.number, b.turn))
            .collect::<Vec<_>>()
    };
    assert_eq!(texts(&ran), texts(&ran_g));
    assert_eq!(texts(&ran).len(), 2);

    // Each point the port was shown is one Governed entry, in order, with
    // the port's verdict; the reset points ran their default.
    let entries: Vec<_> = ran_g
        .log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Governed {
                turn,
                point,
                default,
                proposed,
                receipt,
            } => Some((*turn, *point, *default, *proposed, *receipt)),
            _ => None,
        })
        .collect();
    assert_eq!(entries.len(), least.shown.len());
    for (i, ((turn, point, default, _, receipt), shown)) in
        entries.iter().zip(&least.shown).enumerate()
    {
        assert_eq!((*turn, *point, *default), (shown.0, shown.1, shown.2));
        assert_eq!(*receipt, sha256(&(i as u64 + 1).to_le_bytes()));
    }
    let resets: Vec<_> = entries.iter().filter(|g| g.1 == LoopPoint::Reset).collect();
    assert!(resets.iter().any(|g| g.2 == 1), "a reset point that reset");
    assert!(
        resets.iter().any(|g| g.2 == 0),
        "a reset point that went on"
    );
    // Least tokens would keep no recalled entry: a verdict that differs
    // from the default, and the default ran (the recall answer was shown).
    assert!(
        entries
            .iter()
            .any(|g| g.1 == LoopPoint::Recall && g.2 == 2 && g.3 == 0),
        "{entries:?}"
    );
    // The recall point: one option per count of hits kept, 0 to all, and
    // the default is all.
    let recalls: Vec<_> = least
        .shown
        .iter()
        .filter(|s| s.1 == LoopPoint::Recall)
        .collect();
    assert_eq!(recalls.len(), 1);
    let (_, _, default, options) = recalls[0];
    // The commit and the first reset's report both hold "parser".
    assert_eq!(*default, 2);
    assert_eq!(
        options.iter().map(|o| o.value).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(options[0].tokens, 0);
    assert!(options[0].tokens < options[1].tokens && options[1].tokens < options[2].tokens);

    // The governed run replays from its record alone (the verdicts are given
    // back from the log); the ungoverned plan refuses its chain.
    replays(&mut rig_g, &gov, &ran_g);
    misses_every_file(&rig_g, &gov, &ran_g);
    // The audit refuses a Governed entry in the chain of an ungoverned plan,
    // and a reset point under a plan with no reset policy.
    let mut kinds = kinds_of(&ran.log);
    let at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Input { turn: 2, .. }))
        .unwrap();
    kinds.insert(
        at + 1,
        EntryKind::Governed {
            turn: 2,
            point: LoopPoint::Reset,
            default: 0,
            proposed: 0,
            receipt: sha256(b"a receipt"),
        },
    );
    let (bytes, head) = rechain(&ran.log, &kinds);
    let forged = LoopLog::decode_verified(&bytes, head).unwrap();
    let e = facts(&forged, &plain, &rig.store).unwrap_err().to_string();
    assert!(
        e.contains("a governed point under a plan that is not governed"),
        "{e}"
    );
}

#[test]
fn a_governed_plan_needs_a_regulator_and_no_other_plan_takes_one() {
    let mut rig = Rig::new("gov-ports");
    let gov = plan(governed(base()));
    let mut model = HandBuilt::replies(script());
    let e = run(&mut rig, &gov, &mut model, None).unwrap_err();
    assert!(
        e.contains("the plan is governed (version 22) and no regulator port was given"),
        "{e}"
    );
    let plain = plan(base());
    let mut model = HandBuilt::replies(script());
    let mut least = Least { shown: Vec::new() };
    let e = run(&mut rig, &plain, &mut model, Some(&mut least)).unwrap_err();
    assert!(
        e.contains("a regulator port was given and the plan is not governed"),
        "{e}"
    );
}

#[test]
fn a_governed_plan_is_version_22_and_round_trips_with_its_seal_option() {
    for sealed in [false, true] {
        let mut p = governed(base());
        p.policy.sealed = sealed;
        let g = plan(p);
        let bytes = g.encode();
        assert_eq!(bytes[12], 22);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert!(back.parts().policy.governed);
        assert_eq!(back.parts().policy.sealed, sealed);
        assert_eq!(back.encode(), bytes);
    }
    // A plan without the port keeps its bytes: the ungoverned plan's
    // version is not 22 and its bytes do not change with this packet.
    assert_ne!(plan(base()).encode()[12], 22);
}

// ------------------------------------------------------------- packet GOV-ACT

/// Chooses the option nearest under a request size, as an acting governor
/// would answer; hand-built, its receipt is a fixed digest.
struct Under(u64, Vec<(u32, LoopPoint, u16, Vec<LoopOption>)>);

impl RegulatorPort for Under {
    fn decide(
        &mut self,
        point: LoopPoint,
        turn: u32,
        default: u16,
        options: &[LoopOption],
    ) -> Result<LoopVerdict, OmError> {
        self.1.push((turn, point, default, options.to_vec()));
        let best = options
            .iter()
            .find(|o| o.tokens <= self.0)
            .expect("an option under the size");
        Ok(LoopVerdict {
            proposed: best.value,
            receipt: sha256(b"the acting receipt"),
        })
    }
}

/// A plan that resets at 800 permille of 100,000 tokens, which 60,010 never
/// reach; its governor may choose less.
fn acting_base() -> LoopPlanParts {
    let mut p = with_memory(with_reset(parts(), 800, 100, 2));
    p.result_clip_bytes = 1 << 16;
    p
}

fn acting(mut p: LoopPlanParts) -> LoopPlanParts {
    p.policy.acting = Some(sha256(b"the past runs"));
    governed(p)
}

fn acting_script(resets: bool) -> Vec<ModelReply> {
    let mut s = vec![
        calling(vec![commit("c1", "the parser fails on tabs")]),
        big(vec![echo("e1", "one")]),
    ];
    if resets {
        s.push(calling(vec![restate("r1", GOAL, "", "")]));
    }
    s.push(calling(vec![recall("m1", "parser")]));
    s.push(calling(vec![finish("f1", "done")]));
    s
}

fn run_acting(rig: &mut Rig, plan: &LoopPlan, model: &mut HandBuilt, under: &mut Under) -> LoopRun {
    let mut tools = EnginePort::new(&rig.engine);
    let mut notebook = Notebook::new();
    let ports = LoopPorts {
        memory: Some(&mut notebook as &mut dyn MemoryPort),
        regulator: Some(under as &mut dyn RegulatorPort),
        ..LoopPorts::default()
    };
    run_loop_ports(
        plan,
        model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .map_err(|e| e.error.to_string())
    .unwrap()
}

#[test]
fn the_governor_s_trigger_runs_and_the_worker_is_shown_nothing_of_it() {
    // The plan's own trigger: no reset, governed or not.
    let mut rig = Rig::new("act-kept");
    let act = plan(acting(acting_base()));
    let mut model = HandBuilt::replies(acting_script(false));
    let mut keeps = Under(u64::MAX, Vec::new());
    let ran = run_acting(&mut rig, &act, &mut model, &mut keeps);
    assert_eq!(ran.outcome, LoopOutcome::Finished, "{:?}", ran.faults);
    assert!(resets_of(&ran).is_empty());
    replays(&mut rig, &act, &ran);
    let ran_at = |ran: &LoopRun, rig: &Rig| {
        let f = facts(&ran.log, &act, &rig.store).unwrap();
        f.policy.reset.unwrap().trigger_permille
    };
    assert_eq!(ran_at(&ran, &rig), 800);

    // A lower one: the same plan resets, once 60,010 tokens pass it.
    let mut rig = Rig::new("act-lower");
    let mut model = HandBuilt::replies(acting_script(true));
    let mut lower = Under(50_000, Vec::new());
    let ran = run_acting(&mut rig, &act, &mut model, &mut lower);
    assert_eq!(ran.outcome, LoopOutcome::Finished, "{:?}", ran.faults);
    let at: Vec<_> = resets_of(&ran).iter().map(|r| r.turn).collect();
    assert_eq!(at, [3]);

    // One question, at turn 1, of the plan's trigger and lower ones only;
    // the shadow points (a reset now, the recall count) are not asked.
    let [(1, LoopPoint::Trigger, 800, options)] = &lower.1[..] else {
        panic!("{:?}", lower.1);
    };
    assert_eq!(options.len(), 16);
    assert_eq!((options[0].value, options[0].tokens), (800, 80_000));
    assert!(options.windows(2).all(|w| w[0].value > w[1].value));
    // The least still holds a full report (10,000) and a full reply (256).
    assert_eq!(options[15].value, 104);
    let chosen = options.iter().find(|o| o.tokens <= 50_000).unwrap().value;
    let kinds = kinds_of(&ran.log);
    let seen: Vec<_> = kinds
        .iter()
        .filter_map(|k| match k {
            EntryKind::Governed {
                turn,
                point,
                default,
                proposed,
                ..
            } => Some((*turn, *point, *default, *proposed)),
            _ => None,
        })
        .collect();
    assert_eq!(seen, [(1, LoopPoint::Trigger, 800, chosen)]);
    // The run's facts hold the trigger that ran, not the plan's.
    assert_eq!(ran_at(&ran, &rig), chosen);
    replays(&mut rig, &act, &ran);

    // What the worker is sent is what it would be sent had a person set that
    // trigger: the citations of the chain and the plan aside, no request
    // differs, so none says that a governor chose.
    let mut by_hand = acting_base();
    by_hand.policy.reset.as_mut().unwrap().trigger_permille = chosen;
    let mut rig_h = Rig::new("act-by-hand");
    let mut model_h = HandBuilt::replies(acting_script(true));
    let ran_h = run(&mut rig_h, &plan(by_hand), &mut model_h, None).unwrap();
    assert_eq!(ran_h.outcome, LoopOutcome::Finished);
    same_but_for_citations(&model_h, &model);
}

#[test]
fn a_forged_choice_or_another_point_in_an_acting_chain_is_refused() {
    let mut rig = Rig::new("act-forged");
    let act = plan(acting(acting_base()));
    let mut model = HandBuilt::replies(acting_script(true));
    let ran = run_acting(&mut rig, &act, &mut model, &mut Under(50_000, Vec::new()));
    let kinds = kinds_of(&ran.log);
    let at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Governed { .. }))
        .unwrap();
    let forge = |f: &dyn Fn(&mut EntryKind)| {
        let mut k = kinds.clone();
        f(&mut k[at]);
        let (bytes, head) = rechain(&ran.log, &k);
        LoopLog::decode_verified(&bytes, head).unwrap()
    };
    // Above the plan's own, not an option, another default, a shadow point.
    for (what, set) in [
        ("proposed", (LoopPoint::Trigger, 800, 850)),
        ("proposed", (LoopPoint::Trigger, 800, 799)),
        ("default", (LoopPoint::Trigger, 700, 104)),
        ("point", (LoopPoint::Reset, 1, 1)),
    ] {
        let log = forge(&|k| {
            if let EntryKind::Governed {
                point,
                default,
                proposed,
                ..
            } = k
            {
                (*point, *default, *proposed) = set;
            }
        });
        let e = facts(&log, &act, &rig.store).unwrap_err().to_string();
        assert!(e.contains("a governed point under a plan"), "{what}: {e}");
    }
    // The same choice, made at turn 2 and not before the first request.
    let mut k = kinds.clone();
    let mut later = k.remove(at);
    if let EntryKind::Governed { turn, .. } = &mut later {
        *turn = 2;
    }
    let first = k
        .iter()
        .position(|k| matches!(k, EntryKind::Turn(_)))
        .unwrap();
    k.insert(first + 1, later);
    let (bytes, head) = rechain(&ran.log, &k);
    let log = LoopLog::decode_verified(&bytes, head).unwrap();
    let e = facts(&log, &act, &rig.store).unwrap_err().to_string();
    assert!(e.contains("a governed point under a plan"), "turn: {e}");
    // The entry as it was, under a governed plan no governor acts on.
    let mut rig_s = Rig::new("act-under-shadow");
    let shadow = plan(governed(acting_base()));
    let mut model = HandBuilt::replies(acting_script(false));
    let mut least = Least { shown: Vec::new() };
    let ran_s = run(&mut rig_s, &shadow, &mut model, Some(&mut least)).unwrap();
    facts(&ran_s.log, &shadow, &rig_s.store).unwrap();
    let mut k = kinds_of(&ran_s.log);
    k.insert(at, kinds[at].clone());
    let (bytes, head) = rechain(&ran_s.log, &k);
    let log = LoopLog::decode_verified(&bytes, head).unwrap();
    let e = facts(&log, &shadow, &rig_s.store).unwrap_err().to_string();
    assert!(e.contains("a governed point under a plan"), "version: {e}");
    // Another option of the plan passes that check; the run it would have
    // made is another one, so it does not replay.
    let log = forge(&|k| {
        if let EntryKind::Governed { proposed, .. } = k {
            *proposed = 800;
        }
    });
    assert!(match om_harness::replay_loop(&act, &log, &rig.store) {
        Err(_) => true,
        Ok(again) => again.log.head() != log.head(),
    });
}

#[test]
fn an_acting_plan_is_version_23_and_needs_a_trigger_to_choose() {
    let act = plan(acting(acting_base()));
    let bytes = act.encode();
    assert_eq!(bytes[12], 23);
    let back = LoopPlan::decode(&bytes).unwrap();
    assert!(back.parts().policy.acting.is_some() && back.parts().policy.governed);
    assert_eq!(back.encode(), bytes);

    // It names the past runs its governor chooses from.
    let named = sha256(b"the past runs");
    assert_eq!(back.parts().policy.acting, Some(named));
    let mut unnamed = acting(acting_base());
    unnamed.policy.acting = Some(Digest32::ZERO);
    let e = LoopPlan::new(unnamed).unwrap_err().to_string();
    assert!(e.contains("names the past runs"), "{e}");

    let mut ungoverned = acting_base();
    ungoverned.policy.acting = Some(sha256(b"the past runs"));
    for p in [ungoverned, acting(with_memory(parts()))] {
        let e = LoopPlan::new(p).unwrap_err().to_string();
        assert!(e.contains("a plan its governor acts on"), "{e}");
    }
}

/// Every trigger the governor is offered is one a plan could ask for: after
/// a reset with a full report, a graph policy's full files and a full reply
/// the loop does not reset again at once.
#[test]
fn every_offered_trigger_leaves_room_for_the_files_a_graph_policy_pins() {
    for (graph, least) in [(None, 104), (Some(DEPTH_2), 304)] {
        let p = acting(with_work(acting_base(), graph));
        let options = trigger_options(&plan(p.clone()), 100_000);
        assert_eq!((options[0].value, options[15].value), (800, least));
        for o in options {
            let mut asked = p.clone();
            asked.policy.reset.as_mut().unwrap().trigger_permille = o.value;
            LoopPlan::new(asked).unwrap();
        }
    }
}
