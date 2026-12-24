//! What a replay of a version-20 run depends on beside its record: the rules
//! a call must pass and the sentences the model is told when it does not. A
//! replay works both out again with the code of today, so a change to either
//! is a new plan version, never an edit of version 20. A test that fails here
//! says that runs recorded before the change would no longer replay.
//!
//! `fixtures/run-v20` is a real run, as `om-loop` wrote it: the task
//! `dag-chunk-page-edges` of `evidence/harness/kit3/probe-2` (2026-12-24
//! 02:03Z to 02:07Z, built from commit 0f9d79e, a hosted 120B model), its plan, log,
//! head and store. The other files of its folder are not needed to replay it.
//!
//! Provenance: written in this repository (packet KIT-3, 2026-12-24).

use super::agent_held::turns;
use super::agent_kit::*;
use super::common::{hex, TempDir};
use om_harness::ir::harness::{Capability, CapabilitySet, Digest32};
use om_harness::ir::harness_loop::{
    ArgFault, ArgValue, CallArgs, LoopPlan, Message, NativeCall, NoticeRole, ParamDecl, ParamType,
    ToolTarget,
};
use om_harness::{replay_loop, run_loop, DirStore, LoopLog};
use std::path::PathBuf;

fn recorded(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/run-v20")
        .join(file)
}

fn recorded_plan() -> LoopPlan {
    LoopPlan::decode(&std::fs::read(recorded("plan.bin")).unwrap())
        .unwrap_or_else(|e| panic!("a recorded plan of version 20 no longer decodes: {e}"))
}

#[test]
fn a_recorded_run_replays_to_its_own_head() {
    let plan = recorded_plan();
    let head = hex(std::fs::read_to_string(recorded("loop.head"))
        .unwrap()
        .trim());
    let log = std::fs::read(recorded("loop.log")).unwrap();
    let log = LoopLog::decode_verified(&log, head).unwrap();
    // A replay may write, so it gets a copy of the store.
    let dir = TempDir::new("recorded");
    for file in std::fs::read_dir(recorded("store")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.path().join(file.file_name())).unwrap();
    }
    let mut store = DirStore::open(dir.path()).unwrap();
    let run = replay_loop(&plan, &log, &mut store)
        .unwrap_or_else(|e| panic!("a recorded run of version 20 no longer replays: {e}"));
    assert_eq!(run.log.head(), head);
}

/// Every description of `params`, at any depth, with a period at its end.
fn reword(params: &mut [ParamDecl]) {
    fn within(ty: &mut ParamType) {
        match ty {
            ParamType::Array {
                items,
                items_description,
                ..
            } => {
                items_description.push(b'.');
                within(items);
            }
            ParamType::Object { props } => reword(props),
            _ => {}
        }
    }
    for p in params {
        p.description.push(b'.');
        within(&mut p.ty);
    }
}

/// The plan holds what the model was told of each parameter, so a later
/// wording of it does not shut the plan out. What a call must be is held.
#[test]
fn a_recorded_plan_outlives_the_wording_of_its_tool_and_not_its_type() {
    let is_work = |t: &ToolTarget| matches!(t, ToolTarget::Work { .. });
    let with = |change: &dyn Fn(&mut Vec<ParamDecl>)| {
        let mut parts = recorded_plan().parts().clone();
        let tool = parts.tools.iter_mut().find(|t| is_work(&t.target));
        change(&mut tool.unwrap().offer.params);
        LoopPlan::new(parts)
    };
    let plan = with(&|p| reword(p)).unwrap();
    assert_ne!(plan, recorded_plan());
    assert_eq!(LoopPlan::decode(&plan.encode()).unwrap(), plan);

    type Change = fn(&mut Vec<ParamDecl>);
    let others: [(&str, Change); 4] = [
        ("a parameter left out", |p| drop(p.pop())),
        ("a parameter not required", |p| p[1].required = false),
        ("a longer list", |p| {
            let ParamType::Array { max_items, .. } = &mut p[2].ty else {
                panic!("{:?}", p[2]);
            };
            *max_items += 1;
        }),
        ("a member of a step left out", |p| {
            let ParamType::Array { items, .. } = &mut p[2].ty else {
                panic!("{:?}", p[2]);
            };
            let ParamType::Object { props } = &mut **items else {
                panic!("{items:?}");
            };
            let ParamType::Array { items, .. } = &mut props[0].ty else {
                panic!("{props:?}");
            };
            let ParamType::Object { props } = &mut **items else {
                panic!("{items:?}");
            };
            props.pop();
        }),
    ];
    for (what, change) in others {
        let e = with(&change).expect_err(what).to_string();
        assert!(e.contains("a work tool takes"), "{what}: {e}");
    }
}

/// Every sentence of a refusal under typed calls, as version 20 has them. A
/// run with no option of its own shows them to the model.
#[test]
fn the_refusals_of_version_20_keep_their_words() {
    let text = |max_bytes| ParamType::Str { max_bytes };
    let object = |props| ParamType::Object { props };
    let mut params: Vec<ParamDecl> = [
        ("flag", ParamType::Bool),
        ("free", ParamType::UncheckedObject),
        (
            "many",
            ParamType::Array {
                items: Box::new(object(vec![param("x", text(4), true)])),
                items_description: b"one".to_vec(),
                min_items: 1,
                max_items: 2,
            },
        ),
        ("mode", {
            let values = vec![b"on".to_vec(), b"off".to_vec()];
            ParamType::StrEnum { values }
        }),
        ("odd", ParamType::IntEnum { values: vec![1, 3] }),
        ("some", ParamType::Int { lo: 1, hi: 9 }),
        ("text", text(5)),
        ("wide", {
            let (min, max) = (Some(b"0.5".to_vec()), Some(b"2".to_vec()));
            ParamType::Number { min, max }
        }),
    ]
    .into_iter()
    .map(|(name, ty)| param(name, ty, false))
    .collect();
    params.push(param("yes", ParamType::Bool, true));
    let map = |members: &[(&str, ArgValue)]| {
        let members = members.iter().cloned();
        ArgValue::Map(members.map(|(k, v)| (k.into(), v)).collect())
    };
    // Of a call that does not pass its type only the values are read.
    let one = |name: &str, value| NativeCall {
        args: CallArgs::Parsed {
            values: vec![(name.into(), value)],
            forward: b"{}".to_vec(),
        },
        ..native("c", "typed", &[])
    };
    let list = |items: Vec<ArgValue>| one("many", ArgValue::List(items));
    let deep = (0..64).fold(map(&[]), |inner, _| map(&[("in", inner)]));
    let calls = vec![
        native("c", "nosuch", &[]),
        broken("c", "typed", "{", ArgFault::NotJson),
        broken("c", "typed", "[]", ArgFault::NotObject),
        broken("c", "typed", r#"{"a":1,"a":2}"#, ArgFault::DuplicateName),
        native("c", "typed", &[]),
        one("none", s("x")),
        one("flag", s("x")),
        one("free", s("x")),
        one("free", deep),
        one("mode", s("up")),
        one("odd", ArgValue::Int(2)),
        one("some", ArgValue::Int(10)),
        one("text", s("sixsix")),
        one("text", ArgValue::Str(vec![0xff])),
        one("wide", ArgValue::Int(3)),
        one("wide", ArgValue::Num(b"1e1234567".to_vec())),
        list(vec![]),
        list(vec![map(&[("x", s("a"))]); 3]),
        list(vec![s("x")]),
        list(vec![map(&[])]),
        list(vec![map(&[("x", s("a")), ("y", s("b"))])]),
        list(vec![map(&[("x", ArgValue::Null)])]),
    ];
    let count = calls.len() as u32;

    let mut p = parts();
    p.policy.typed_calls = true;
    let tool = om_harness::tool_id(b"typed", b"{}");
    p.tools.push(decl("typed", params, ToolTarget::Tool(tool)));
    p.capabilities = CapabilitySet::new(vec![Capability {
        executor: Digest32([9; 32]),
        tool,
        max_calls: 5,
        max_wall_millis: 5000,
        max_output_bytes: 1000,
    }])
    .unwrap();
    let plan = plan(p);
    let mut rig = Rig::new("recorded-words");
    let mut tools = HandBuiltTools::returning(Digest32([9; 32]), "never");
    let mut model = HandBuilt::replies(vec![
        calling(calls),
        calling(vec![native("c", "nosuch", &[])]),
        finish_reply(),
    ]);
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    assert!(tools.calls.is_empty());
    assert_eq!(turns(&run)[0].calls.len() as u32, count);
    let notices: Vec<&str> = model.requests[2]
        .messages
        .iter()
        .filter_map(|m| match m {
            Message::Notice {
                role: NoticeRole::Untyped,
                text,
            } => Some(std::str::from_utf8(text).unwrap()),
            _ => None,
        })
        .collect();
    assert_eq!(
        notices.join("\n\n") + "\n",
        include_str!("../fixtures/refusals-v20.txt"),
        "a recorded run that was told the old words no longer replays: give new words to a new plan version"
    );
}
