//! Rich records, written by the loop, the times log, the energy meter's chain
//! and the model-name writer, compiled, and every file of each report held to
//! the bytes kept under `tests/expected/`.
//!
//! The model and the tools are typed answers written here, and the loop's
//! clock moves only when one of them takes time: so a run's model time is the
//! sum of the time its replies took, its tool time that of its tool calls and
//! its waiting that of its retries, and the numbers asserted below are worked
//! out by hand from the scripts, not read off the output. In memory only: a
//! server's record of one call, a seal, a start from another run, the
//! coordinator's entries and the governed record.
//!
//! The kept page holds `{STYLE}` and `{SCRIPT}` where the two files stand.
//! `tests/expected/energy.log` was recorded once by `record_the_energy_log`,
//! on a fake powercap tree, so that a machine with no such tree reads it too.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

mod common;

use common::Temp;
use om_harness::ir::harness::{Budget, Capability, ToolCall};
use om_harness::ir::harness::{CapabilitySet, Command, Digest32, Ended, RefusalKind};
use om_harness::ir::harness_loop::{
    ArgFault, ArgValue, CallArgs, CallRef, Confinement, FinishVerifier, LoopBudget, LoopPlan,
    LoopPlanParts, LoopTexts, ModelFailureKind, ModelReply, ModelRequest, NativeCall, ParamDecl,
    ParamType, ProcessTool, RetryPolicy, RunPolicy, Sampling, StopReason, TokenCeiling, ToolDecl,
    ToolOffer, ToolTarget, Usage,
};
use om_harness::{
    run_loop, run_loop_verified, CallLimits, DirStore, Dispatched, Execution, LoopLog, ModelError,
    ModelPort, Origin, Reading, RunControl, ToolPort, TurnStart, VerifierPort, VerifyAnswer,
};
use om_harness_model::govern::{Review, Rollback, RolledBack, Verified};
use om_task::agent::{Agent, Recorded};
use om_task::prices::Prices;
use om_task::{order_of, By, Entry, Served, Task};
use om_times::{Call, How, Side, What, Writer};
use std::cell::Cell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// The loop's clock, in milliseconds.
type Now = Rc<Cell<u64>>;

fn pass(now: &Now, millis: u64) {
    now.set(now.get() + millis);
}

struct Clock(Now);

impl RunControl for Clock {
    fn read(&mut self) -> Reading {
        Reading {
            elapsed_millis: self.0.get(),
            cancelled: false,
        }
    }

    fn pause(&mut self, millis: u64) {
        pass(&self.0, millis);
    }
}

/// Replies in order, each after the time it takes.
struct Model(Now, VecDeque<(u64, Result<ModelReply, ModelError>)>);

impl ModelPort for Model {
    fn identity(&self) -> Digest32 {
        om_harness::sha256(b"scripted model")
    }

    fn context_window(&self) -> Option<u32> {
        Some(100_000)
    }

    fn complete(&mut self, _: &ModelRequest, _: u64) -> Result<ModelReply, ModelError> {
        let (took, answer) = self.1.pop_front().expect("a reply is scripted");
        pass(&self.0, took);
        answer
    }
}

/// Process calls answered in order, each after the time it takes.
struct Tools(Now, VecDeque<(u64, Dispatched)>);

impl ToolPort for Tools {
    fn resolve_tool(&mut self, _: &Capability) -> Result<Digest32, RefusalKind> {
        Err(RefusalKind::ExecutorNotAttached)
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        Ok(Digest32([5; 32]))
    }

    fn call_tool(&mut self, _: Digest32, _: &ToolCall, _: &CallLimits) -> Dispatched {
        panic!("no remote tool is planned")
    }

    fn call_process(&mut self, _: &Command, _: &Budget) -> Dispatched {
        let (took, answer) = self.1.pop_front().expect("a tool answer is scripted");
        pass(&self.0, took);
        answer
    }
}

/// Refuses the first finish and passes the next, 70 ms each.
struct Gate(Now, u32);

impl VerifierPort for Gate {
    fn verify(&mut self, _: &[u8], _: &[u8]) -> Result<VerifyAnswer, om_ir::OmError> {
        pass(&self.0, 70);
        self.1 += 1;
        Ok(match self.1 {
            1 => VerifyAnswer::Fail(b"one test fails".to_vec()),
            _ => VerifyAnswer::Pass(b"all tests pass".to_vec()),
        })
    }
}

fn param(name: &str, ty: ParamType, required: bool) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: b"d".to_vec(),
        required,
        default: None,
        format: None,
    }
}

fn text_of(max_bytes: u32) -> ParamType {
    ParamType::Str { max_bytes }
}

fn tool(name: &str, param: ParamDecl, target: ToolTarget) -> ToolDecl {
    ToolDecl {
        offer: ToolOffer {
            name: name.as_bytes().to_vec(),
            description: b"d".to_vec(),
            params: vec![param],
        },
        target,
    }
}

fn process(confinement: Confinement, max_calls: u32) -> ToolTarget {
    ToolTarget::Process(ProcessTool {
        program: b"/bin/sh".to_vec(),
        fixed_args: vec![b"-c".to_vec()],
        confinement,
        max_calls,
        wall_millis: 20_000,
        max_output_bytes: 4096,
    })
}

fn plan(verified: bool, max_turns: u32) -> LoopPlan {
    let forbidden = Confinement::DenyArguments(vec![b"forbidden".to_vec()]);
    let count = ParamType::Int { lo: 0, hi: 100 };
    LoopPlan::new(LoopPlanParts {
        system: b"s".to_vec(),
        task: b"t".to_vec(),
        tools: vec![
            tool(
                "finish",
                param("summary", text_of(64), false),
                ToolTarget::Finish,
            ),
            tool(
                "shell",
                param("script", text_of(64), true),
                process(Confinement::Unconfined, 6),
            ),
            tool(
                "guarded",
                param("text", text_of(64), true),
                process(forbidden, 9),
            ),
            tool(
                "counter",
                param("n", count, true),
                process(Confinement::Unconfined, 9),
            ),
        ],
        sampling: Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 64,
            seed: None,
        },
        budget: LoopBudget {
            max_turns,
            max_tool_calls: 40,
            tokens: TokenCeiling::Unlimited,
            wall_millis: 100_000,
            warn_remaining_millis: 0,
            summary_max_tokens: 1,
            idle_turn_limit: 5,
            repeat_limit: 9,
            model_call_wall_millis: 5_000,
            window_stop_permille: 900,
        },
        retry: RetryPolicy {
            max_attempts: 3,
            first_wait_millis: 150,
            max_wait_millis: 300,
        },
        texts: LoopTexts {
            time_warning: b"w".to_vec(),
            time_up: b"u".to_vec(),
            idle_continue: b"i".to_vec(),
            repeat_warning: b"r".to_vec(),
            truncated: b"t".to_vec(),
        },
        notices: Vec::new(),
        result_clip_bytes: 256,
        capabilities: CapabilitySet::empty(),
        archive: None,
        verifier: verified.then(|| FinishVerifier {
            name: b"engineering_verify".to_vec(),
        }),
        // The gated run reads its clock around each reply and call, as
        // `--hooks` does; the other does not.
        policy: RunPolicy {
            hooks: verified,
            ..Default::default()
        },
    })
    .unwrap()
}

fn call(name: &str, member: &str, value: ArgValue) -> NativeCall {
    let written = match &value {
        ArgValue::Str(s) => format!("\"{}\"", String::from_utf8_lossy(s)),
        ArgValue::Int(n) => n.to_string(),
        _ => unreachable!(),
    };
    let forward = format!("{{\"{member}\":{written}}}").into_bytes();
    NativeCall {
        call: CallRef {
            id: b"c".to_vec(),
            name: name.as_bytes().to_vec(),
            raw_arguments: forward.clone(),
        },
        args: CallArgs::Parsed {
            values: vec![(member.as_bytes().to_vec(), value)],
            forward,
        },
    }
}

fn said(text: &str) -> ArgValue {
    ArgValue::Str(text.as_bytes().to_vec())
}

fn reply(input: u32, output: u32, calls: Vec<NativeCall>) -> Result<ModelReply, ModelError> {
    Ok(ModelReply {
        text: b"text".to_vec(),
        stop: match calls.is_empty() {
            true => StopReason::Stop,
            false => StopReason::ToolCalls,
        },
        calls,
        truncated: false,
        usage: Usage {
            prompt_tokens: input,
            completion_tokens: output,
        },
        raw: Vec::new(),
        reasoning: None,
    })
}

fn done(ended: Ended) -> Dispatched {
    Dispatched::Done(Execution {
        ended,
        output: b"out".to_vec(),
    })
}

/// Four turns: a retried call, thirteen tool calls ending in every way a
/// process call can, a finish refused by the gate and one that passes it.
/// The model takes 300, 400, 200, 250 and 260 ms (1,410), the process calls
/// 10, 20, 500, 30, 40 and 5 ms (605), the one wait 150 ms and the gate 70 ms
/// twice.
fn alpha(dir: &Path) -> LoopPlan {
    alpha_at(dir, 0)
}

/// [`alpha`] on a loop's clock that already reads `start` when it begins.
fn alpha_at(dir: &Path, start: u64) -> LoopPlan {
    let now = Now::new(Cell::new(start));
    let shell = |script: &str| call("shell", "script", said(script));
    let first = (1..=5).map(|i| shell(&format!("s{i}"))).collect();
    let second = vec![
        shell("s6"),
        shell("s7"),
        call("nope", "script", said("x")),
        call("guarded", "text", said("forbidden")),
        call("counter", "n", ArgValue::Int(999)),
        NativeCall {
            call: CallRef {
                id: b"c".to_vec(),
                name: b"shell".to_vec(),
                raw_arguments: b"{".to_vec(),
            },
            args: CallArgs::Malformed(ArgFault::NotJson),
        },
    ];
    let finish = |text: &str| vec![call("finish", "summary", said(text))];
    let limited = ModelError::new(ModelFailureKind::RateLimited, "429");
    let mut model = Model(
        now.clone(),
        VecDeque::from([
            (300, Err(limited)),
            (400, reply(1_000, 10, first)),
            (200, reply(2_000, 20, second)),
            (250, reply(3_000, 30, finish("first"))),
            (260, reply(4_000, 40, finish("second"))),
        ]),
    );
    let answers = [
        (10, done(Ended::Exited(0))),
        (20, done(Ended::Exited(3))),
        (500, done(Ended::TimedOut)),
        (30, done(Ended::Signaled)),
        (40, done(Ended::OutputLimit)),
        (
            5,
            Dispatched::Failed(om_ir::OmError::Refused("gone".into())),
        ),
    ];
    let mut tools = Tools(now.clone(), VecDeque::from(answers));
    let plan = plan(true, 8);
    let mut store = DirStore::open(dir.join("store")).unwrap();
    let mut gate = Gate(now.clone(), 0);
    let run = run_loop_verified(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock(now),
        &mut store,
        &mut gate,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(model.1.is_empty() && tools.1.is_empty());
    keep(dir, &plan, &run.log);
    plan
}

/// Two turns with no call, so the run ends at its limit of turns: 80 and 90
/// ms of the model, 100 tokens in and 1 out each time.
fn beta(dir: &Path) -> LoopPlan {
    let now = Now::default();
    let mut model = Model(
        now.clone(),
        VecDeque::from([
            (80, reply(100, 1, Vec::new())),
            (90, reply(100, 1, Vec::new())),
        ]),
    );
    let mut tools = Tools(now.clone(), VecDeque::new());
    let plan = plan(false, 2);
    let mut store = DirStore::open(dir.join("store")).unwrap();
    let run = run_loop(&plan, &mut model, &mut tools, &mut Clock(now), &mut store)
        .unwrap_or_else(|e| panic!("{e}"));
    keep(dir, &plan, &run.log);
    plan
}

fn keep(dir: &Path, plan: &LoopPlan, log: &LoopLog) {
    std::fs::write(dir.join("plan.bin"), plan.encode()).unwrap();
    std::fs::write(dir.join("loop.log"), log.encode()).unwrap();
    std::fs::write(dir.join("loop.head"), format!("{}\n", log.head())).unwrap();
}

/// The run in `from` as a kill after its entry `entries` leaves it.
fn killed(from: &Path, dir: &Path, entries: usize) {
    std::fs::create_dir_all(dir.join("store")).unwrap();
    for file in std::fs::read_dir(from.join("store")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.join("store").join(file.file_name())).unwrap();
    }
    std::fs::copy(from.join("plan.bin"), dir.join("plan.bin")).unwrap();
    let head = std::fs::read_to_string(from.join("loop.head")).unwrap();
    let head = digest(head.trim());
    let log = LoopLog::read_verified(&from.join("loop.log"), head).unwrap();
    let last = log.entries()[entries - 1].digest();
    let bytes = std::fs::read(from.join("loop.log")).unwrap();
    let part = dir.join("loop.partial.log");
    let cut = (1..bytes.len()).find(|&n| {
        std::fs::write(&part, &bytes[..n]).unwrap();
        LoopLog::read_verified(&part, last).is_ok()
    });
    assert!(cut.is_some(), "no cut ends at entry {entries}");
    std::fs::write(dir.join("loop.partial.head"), format!("{last}\n")).unwrap();
}

fn digest(hex: &str) -> Digest32 {
    let byte = |i: usize| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    Digest32(std::array::from_fn(byte))
}

/// The wall clock at which each run's times log is said to be opened.
const OPENED: u64 = 1_700_000_000_000;

/// A times log of `calls` (sent in µs, how, pieces in µs, thinking, cached)
/// beside the run in `dir`, with the requests they name in its transcript
/// when the run closed.
type Timed = (u64, How, &'static [u64], Option<u64>, Option<u64>);

fn times(dir: &Path, plan: &LoopPlan, calls: &[Timed], closed: bool) {
    let mut log = Writer::create(dir, Side::Harness, om_harness::sha256(&plan.encode())).unwrap();
    if closed {
        std::fs::create_dir_all(dir.join("transcript")).unwrap();
    }
    // A frame is stamped when it is written, and no reading of a call may be
    // later: the latest here is 2.3 ms.
    std::thread::sleep(std::time::Duration::from_millis(5));
    for (n, (sent, how, pieces, thinking, cached)) in (1u32..).zip(calls) {
        let request = format!("request {n}");
        if closed {
            let file = dir.join("transcript").join(format!("{n:03}-request.json"));
            std::fs::write(file, &request).unwrap();
        }
        let call = Call {
            n,
            request: om_harness::sha256(request.as_bytes()),
            sent: sent * 1_000,
            answered: None,
            how: *how,
            cached: *cached,
            thinking: *thinking,
            pieces: pieces.iter().map(|p| p * 1_000).collect(),
        };
        log.append(&What::Call(call)).unwrap();
    }
    if closed {
        log.close().unwrap();
    }
}

/// [`Recorded::read`], with what the clock of the machine put into the times
/// log replaced: when it was opened, `after` ms past [`OPENED`], and its head.
fn read(dir: &Path, after: u64) -> Recorded {
    let mut r = Recorded::read(dir).unwrap();
    if let Some(t) = &mut r.times {
        t.unix_ms = OPENED + after;
        t.head = Digest32([4; 32]);
    }
    r
}

const ALPHA_CALLS: [Timed; 5] = [
    (5, How::NoReply, &[], None, None),
    (460, How::Streamed, &[520, 540, 600], Some(3), Some(40)),
    (1_500, How::Streamed, &[1_590, 1_591], Some(5), Some(60)),
    (1_800, How::Streamed, &[1_811], Some(7), Some(80)),
    (
        2_200,
        How::Streamed,
        &[2_230, 2_290, 2_300],
        Some(9),
        Some(100),
    ),
];

const BETA_CALLS: [Timed; 2] = [
    (1, How::AnsweredWhole, &[], None, Some(10)),
    (100, How::Streamed, &[170], None, None),
];

const LONG: &str = "gamma <&\"> a name far too long for a lane";

fn agent(name: &str, record: Result<Recorded, String>) -> Agent {
    Agent {
        name: name.into(),
        record,
    }
}

fn governed(rollback: bool) -> Verified {
    let review = |reviewer: &str, model: Option<&str>, accept| Review {
        reviewer: reviewer.into(),
        reviewer_model: model.map(str::to_string),
        dispatch_head: Digest32([2; 32]),
        accept,
        predictions: vec![
            (
                "P1".into(),
                om_harness_model::govern::Outcome::Held,
                "a.txt".into(),
            ),
            (
                "P2".into(),
                om_harness_model::govern::Outcome::Failed,
                "b.txt".into(),
            ),
            (
                "P3".into(),
                om_harness_model::govern::Outcome::Untested,
                "c.txt".into(),
            ),
        ],
        attempts: vec![("d.txt".into(), "tried".into())],
        findings: vec![
            (
                "F1".into(),
                true,
                "open".into(),
                "e.txt".into(),
                "words".into(),
            ),
            (
                "F2".into(),
                false,
                "open".into(),
                "f.txt".into(),
                "words".into(),
            ),
            (
                "F3".into(),
                true,
                "fixed".into(),
                "g.txt".into(),
                "words".into(),
            ),
        ],
        points: vec![("Q1".into(), true, "h.txt".into(), "why".into())],
    };
    Verified {
        head: Digest32([3; 32]),
        head_behind: false,
        prereg: "PR-<1>".into(),
        predictions: 3,
        dispatched: true,
        handbacks: 2,
        points: Vec::new(),
        reviews: vec![("r1".into(), false), ("r2".into(), true)],
        integrated: !rollback,
        claimed: vec!["P1".into(), "P2".into(), "P3".into()],
        reviewed: vec![review("r1", None, false), review("r2", Some("m"), true)],
        rollback: rollback.then(|| RolledBack {
            entry: 7,
            file: Rollback {
                by: "owner".into(),
                cause: "regression".into(),
                evidence: "why.txt".into(),
            },
            finished: false,
        }),
    }
}

fn expected() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected")
}

/// Every file of the report, held to the one kept under `expected/name`.
fn held(name: &str, task: &Task, prices: Option<&Prices>) -> String {
    let files = task.files_priced(prices).unwrap();
    let mut page = String::new();
    let at = expected().join(name);
    let mut wrong = Vec::new();
    let mut kept = Vec::new();
    for (file, bytes) in &files {
        let mut text = String::from_utf8(bytes.clone()).unwrap();
        if file == "index.html" {
            page = text.clone();
            for (mark, source) in [("{STYLE}", "page.css"), ("{SCRIPT}", "page.js")] {
                let source = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("src")
                    .join(source);
                text = text.replace(&std::fs::read_to_string(source).unwrap(), mark);
            }
        }
        // No file here ends in .json: the repository's check of a crate.
        let mut file = file.replace("agents/", "agent-").replace(".json", ".txt");
        file.retain(|c| c != '<' && c != '&' && c != '"' && c != '>');
        if std::fs::read_to_string(at.join(&file)).unwrap_or_default() != text {
            let got = std::env::temp_dir().join(format!("om-rich-{name}"));
            std::fs::create_dir_all(&got).unwrap();
            std::fs::write(got.join(&file), &text).unwrap();
            wrong.push(got.join(&file));
        }
        kept.push(file);
    }
    assert!(
        wrong.is_empty(),
        "not as kept under {}: {wrong:#?}",
        at.display()
    );
    assert_eq!(
        std::fs::read_dir(&at).unwrap().count(),
        kept.len(),
        "{kept:?}"
    );
    page
}

fn has(page: &str, wanted: &[&str]) {
    for want in wanted {
        assert!(page.contains(want), "not on the page: {want}");
    }
}

/// A coordinated dispatch of four: one that passed its gate, one that ran out
/// of turns, one that was killed and one that never ran; governed, rolled
/// back, priced, with an energy log.
#[test]
fn a_dispatch_of_every_ending() {
    let t = Temp::new("rich-dispatch");
    let dirs = ["alpha", "beta", "gamma"].map(|n| t.0.join(n));
    for d in &dirs {
        std::fs::create_dir_all(d).unwrap();
    }
    let [a, b, c] = &dirs;
    let plan_a = alpha(a);
    let plan_b = beta(b);
    // Up to the result of the third process call of the first turn.
    killed(a, c, 16);
    times(a, &plan_a, &ALPHA_CALLS, true);
    times(b, &plan_b, &BETA_CALLS, true);
    times(c, &plan_a, &ALPHA_CALLS[..2], false);
    let model = om_harness::sha256(b"scripted model");
    om_harness_model::meter::write_model_name(a, model, "m").unwrap();
    om_harness_model::meter::write_model_name(b, model, "other").unwrap();
    std::fs::copy(expected().join("energy.log"), a.join("energy.log")).unwrap();

    let mut first = read(a, 0);
    first.served.insert(
        (1, 2),
        Served {
            ticket: 8,
            first: Some(55_000),
            gaps: vec![3_000, 1_000, 2_000],
            ended: None,
            tokens: 10,
        },
    );
    first.seal = Ok(Digest32([9; 32]));
    let agents = vec![
        agent("alpha", Ok(first)),
        agent("beta", Ok(read(b, 500))),
        agent(LONG, Ok(read(c, 1_000))),
        agent("delta", Err("it did not run in this attempt".into())),
    ];
    let mut order = order_of(&agents);
    let said = |by, word: &str, about: Option<&str>| Entry {
        by,
        word: word.into(),
        about: about.map(str::to_string),
        receipt: Digest32([6; 32]),
    };
    order.insert(0, said(By::Coordinator, "sent_order", Some("beta")));
    order.insert(1, said(By::Coordinator, "read", Some("beta")));
    order.insert(2, said(By::Person, "sent_cancel", Some("<delta>")));
    order.push(said(By::Agent("delta".into()), "outbox_message", None));
    let task = Task {
        head: Digest32([1; 32]),
        merge: Some("not-run".into()),
        failed_slices: Some(vec!["beta".into()]),
        coordinator: Ok(Digest32([8; 32])),
        order,
        agents,
        governed: Ok(governed(true)),
    };
    // Of one million tokens: 2 dollars in, 10 out, half a dollar cached.
    let line = "model m read 2026-12-28 source https://example.org/p input 2000000 output 10000000 cached 500000 thinking in_output";
    let other = "model other read 2026-12-27 source https://example.org/o input 1000000 output 1000000 cached 1000000 thinking 3000000";
    let prices = Prices::parse(format!("om-prices v1\n{line}\n{other}\n").as_bytes()).unwrap();
    let page = held("dispatch", &task, Some(&prices));
    assert_eq!(task.files().unwrap(), task.files_priced(None).unwrap());

    // By hand, for alpha: input 1,000 + 2,000 + 3,000 + 4,000, of which the
    // cache gave 40 + 60 + 80 + 100; output 10 + 20 + 30 + 40.
    let (cost, _) = match &task.agents[0].record {
        Ok(r) => r.cost(Some(&prices)),
        Err(why) => panic!("{why}"),
    };
    assert_eq!(
        cost,
        Ok((10_000 - 280) * 2_000_000 + 280 * 500_000 + 100 * 10_000_000)
    );
    // The first piece came 60, 90, 11 and 30 µs after its request, so the
    // median by nearest rank is 30; the gaps are 20, 60, 1, 60 and 10 µs.
    // Thinking 3 + 5 + 7 + 9. The counter went from 1 J to 3.5 J.
    let files = task.files_priced(Some(&prices)).unwrap();
    let log = String::from_utf8(files["agents/alpha.json"].clone()).unwrap();
    has(
        &log,
        &[
            r#""time_to_first_token_ns": {"count": 4, "median": 30000, "p95": 90000, "longest": 90000}"#,
            r#""gap_between_pieces_ns": {"count": 5, "median": 20000, "p95": 60000, "longest": 60000}"#,
            r#""gap_between_token_steps_ns": {"count": 3, "median": 2000, "p95": 3000, "longest": 3000}"#,
            r#""tokens": {"input": 10000, "output": 100, "thinking": 24, "cached": 280}"#,
            r#""microjoules": 2500000"#,
            r#""model": 1410, "tools": 745, "waiting": 150, "loop_itself": 0"#,
        ],
    );
    has(
        &page,
        &[
            "<dt>Decisions</dt><dd>preregistration PR-&lt;1&gt;, 3 frozen predictions; 2 reviews, the last accept by r2; 6 findings, 2 blocking and open; integrated: no; rolled back by owner (regression), not finished</dd>",
            "failed: the dispatch's merge is not-run, not merged; slices not succeeded: beta",
            "4, of which 2 closed their record",
            // The energy of a dispatch is not added up: its agents overlap.
            "<dt>Energy</dt><dd>not known: each agent's counters read the whole machine",
        ],
    );
}

/// One run that passed and was not timed: an energy log, its model's name
/// and a price list stand beside what the loop wrote.
#[test]
fn a_run_alone_untimed_priced_and_metered() {
    let t = Temp::new("rich-alone");
    alpha(&t.0);
    let model = om_harness::sha256(b"scripted model");
    om_harness_model::meter::write_model_name(&t.0, model, "m").unwrap();
    std::fs::copy(expected().join("energy.log"), t.0.join("energy.log")).unwrap();
    let agents = vec![agent("loop", Ok(read(&t.0, 0)))];
    let task = Task {
        head: Digest32([1; 32]),
        merge: None,
        failed_slices: None,
        coordinator: Err("the task had no coordinator".into()),
        order: order_of(&agents),
        agents,
        governed: Err("the task was not governed".into()),
    };
    let list = "om-prices v1\nmodel m read 2026-12-28 source https://example.org/p input 3 output 5 thinking in_output\n";
    let prices = Prices::parse(list.as_bytes()).unwrap();
    let page = held("alone", &task, Some(&prices));
    // 13 calls: 5, then 6, then the two finishes. Passed: exit 0 and the
    // finish that passed. Form: the unknown tool, 999 of 100 and the broken
    // arguments. Right: the forbidden argument. Rule: the seventh process
    // call of six. Failed: exit 3, signal, output limit, no executor and the
    // refused finish. One timed out.
    has(
        &page,
        &[
            "<dt>Verdict</dt><dd>passed: every agent finished and a verifier passed its finish</dd>",
            "<dt>Tool calls</dt><dd>13<br>Passed: 2<br>Refused: form: 3<br>Refused: no right: 1<br>Refused: loop's rule: 1<br>Ran and failed: 5<br>Timed out: 1</dd>",
            "<dt>Tokens</dt><dd>input 10,000<br>output 100<br>",
            "<dt>Model calls</dt><dd>5</dd>",
            // 10,000 in at 3 pico-dollars and 100 out at 5.
            "<dt>Cost</dt><dd>0.000000030500 USD<br>m: price read 2026-12-28 at https://example.org/p</dd>",
            "<dt>Energy</dt><dd>2.500000 J<br>loop, rapl intel-rapl:0 package-0: 2.500000 J</dd>",
            // Model 1,410 ms, waiting 150, and tools 745: the calls' 605 and
            // the gate's two times 70, which it takes within the finish call.
            "<tr><td>loop</td><td class=\"n\">2.30 s</td><td class=\"n\">1.41 s</td><td class=\"n\">745 ms</td><td class=\"n\">150 ms</td><td class=\"n\">0</td></tr>",
            "<dt>Outcome</dt><dd>finished, 4 turns, 13 tool calls</dd>",
        ],
    );
}

/// Two runs that were not both timed, and a third that was started from a
/// turn of another: the lanes have their own zeros.
#[test]
fn a_dispatch_half_timed_with_a_run_started_from_a_turn() {
    let t = Temp::new("rich-half");
    let dirs = ["alpha", "beta"].map(|n| t.0.join(n));
    for d in &dirs {
        std::fs::create_dir_all(d).unwrap();
    }
    let [a, b] = &dirs;
    let plan_a = alpha(a);
    beta(b);
    times(a, &plan_a, &ALPHA_CALLS, true);
    let model = om_harness::sha256(b"scripted model");
    om_harness_model::meter::write_model_name(a, model, "m").unwrap();
    let mut first = read(a, 0);
    first.origin = Some(Origin {
        run: Digest32([2; 32]),
        turn: 2,
        start: TurnStart {
            entry: 9,
            shared: Digest32([3; 32]),
            calls: 2,
            elapsed: 850,
        },
    });
    let agents = vec![agent("alpha", Ok(first)), agent("beta", Ok(read(b, 0)))];
    let task = Task {
        head: Digest32([1; 32]),
        merge: Some("merged".into()),
        failed_slices: Some(Vec::new()),
        coordinator: Err("the task had no coordinator".into()),
        order: order_of(&agents),
        agents,
        governed: Ok(governed(false)),
    };
    let list = "om-prices v1\nmodel m read 2026-12-28 source https://example.org/p input 1 output 1 thinking in_output\n";
    let page = held(
        "half",
        &task,
        Some(&Prices::parse(list.as_bytes()).unwrap()),
    );
    has(
        &page,
        &[
            "failed: agent beta did not finish",
            "Not every agent was timed",
            "started from turn 2 of the run 0202020202020202020202020202020202020202020202020202020202020202",
        ],
    );
}

/// A task of the agents given: not a dispatch, so no merge, and not governed.
fn task_of(agents: Vec<Agent>) -> Task {
    Task {
        head: Digest32([1; 32]),
        merge: None,
        failed_slices: None,
        coordinator: Err("the task had no coordinator".into()),
        order: order_of(&agents),
        agents,
        governed: Err("the task was not governed".into()),
    }
}

fn file(task: &Task, name: &str) -> String {
    String::from_utf8(task.files().unwrap().remove(name).unwrap()).unwrap()
}

/// The part of the page from `from` to the next `to`.
fn part<'a>(page: &'a str, from: &str, to: &str) -> &'a str {
    let at = page.find(from).unwrap_or_else(|| panic!("no {from}"));
    let end = page[at..].find(to).unwrap();
    &page[at..at + end]
}

/// The run in `dir`, of [`alpha`]'s plan, timed and read.
fn timed_alpha(dir: &Path, start: u64, calls: &[Timed]) -> Recorded {
    std::fs::create_dir_all(dir).unwrap();
    let plan = alpha_at(dir, start);
    times(dir, &plan, calls, true);
    read(dir, 0)
}

/// The words a gate and an executor put on a call that the runs above do not.
#[test]
fn a_gated_call_and_a_returned_one_are_placed() {
    let t = Temp::new("rich-endings");
    alpha(&t.0);
    let mut r = read(&t.0, 0);
    let words = [
        ("ran", "tool_returned"),
        ("ran", "tool_returned"),
        ("gated", "executor_failed"),
        ("gated", "executor_failed"),
        ("gated", "executor_failed"),
        ("gated", "no_grant"),
        ("gated", "grant_exhausted"),
        ("gated", "executor_not_attached"),
        ("gated", "tool_not_offered"),
        ("refused", "finish_beside_others"),
        ("refused", "finish_beside_others"),
        ("refused", "finish_beside_others"),
        ("refused", "finish_beside_others"),
    ];
    assert_eq!(r.rows.tool_calls.len(), words.len());
    for (call, (disposition, detail)) in r.rows.tool_calls.iter_mut().zip(words) {
        call.disposition = disposition.into();
        call.detail = Some(detail.into());
    }
    let task = task_of(vec![agent("loop", Ok(r))]);
    has(
        &file(&task, "task.json"),
        &[
            r#""tool_calls_by_ending": {"passed": 2, "refused_for_form": 4, "refused_for_right": 4, "refused_by_rule": 0, "ran_and_failed": 3, "timed_out": 0}"#,
        ],
    );
    let mut task = task;
    let Ok(r) = &mut task.agents[0].record else {
        unreachable!()
    };
    r.rows.tool_calls[0].disposition = "gated".into();
    assert!(task.files().unwrap_err().contains("does not place"));
}

/// Why a call of a run started from a turn of another has no timing: the
/// earlier run's calls are in that run's log.
#[test]
fn a_call_with_no_timing_says_why() {
    let t = Temp::new("rich-untimed");
    let mut r = timed_alpha(&t.0, 0, &ALPHA_CALLS);
    r.origin = Some(Origin {
        run: Digest32([2; 32]),
        turn: 2,
        start: TurnStart {
            entry: 9,
            shared: Digest32([3; 32]),
            calls: 5,
            elapsed: 850,
        },
    });
    let why = |task: &Task, words: &str| {
        let log = file(task, "agents/loop.json");
        let words = format!(r#""first_token_ns": {{"absent": "{words}"#);
        log.matches(&words).count()
    };
    let mut task = task_of(vec![agent("loop", Ok(r))]);
    // Of five calls two are of turn 1, before the turn this run began at.
    assert_eq!(why(&task, "it was made by the run"), 2);
    assert_eq!(why(&task, "the loop could not ask"), 3);
    let Ok(r) = &mut task.agents[0].record else {
        unreachable!()
    };
    r.times = None;
    assert_eq!(why(&task, "the run was not timed"), 5);
}

/// Where the loop's clock began changes nothing a picture or a total shows,
/// and two agents' lanes stand by the machine's clock.
#[test]
fn the_pictures_do_not_depend_on_where_the_loops_clock_began() {
    let t = Temp::new("rich-shift");
    // The first request was sent 4 ms after the log was opened.
    const LATE: [Timed; 5] = [
        (4_000, How::NoReply, &[], None, None),
        (4_100, How::NoReply, &[], None, None),
        (4_200, How::NoReply, &[], None, None),
        (4_300, How::NoReply, &[], None, None),
        (4_400, How::NoReply, &[], None, None),
    ];
    let pictures = |name: &str, start: u64, opened: u64| {
        let late = timed_alpha(&t.0.join(format!("{name}-a")), start, &LATE);
        let mut early = timed_alpha(&t.0.join(format!("{name}-b")), 0, &ALPHA_CALLS);
        for r in early.times.iter_mut() {
            r.unix_ms = OPENED + opened;
        }
        let mut late = late;
        for r in late.times.iter_mut() {
            r.unix_ms += opened;
        }
        let task = task_of(vec![agent("late", Ok(late)), agent("early", Ok(early))]);
        let page = file(&task, "index.html");
        let lanes = part(&page, "What each agent was doing over time", "</svg>");
        let split = part(&page, "How each agent's time divides", "</table>");
        let from_to = part(&page, "<dt>From start to end</dt>", "<dt>Record</dt>");
        let json = file(&task, "task.json");
        let wall = part(&json, "\"wall\"", ",").to_string();
        (format!("{lanes}{split}{from_to}"), wall, page)
    };
    let (at_zero, wall, page) = pictures("zero", 0, 0);
    // The earlier start is the log's own opening, not 4 ms before it.
    let late = timed_alpha(&t.0.join("one"), 0, &LATE);
    has(
        &file(&task_of(vec![agent("late", Ok(late))]), "task.json"),
        &["\"started_unix\": 1700000000004"],
    );
    assert_eq!(pictures("later-clock", 5_000, 0).0, at_zero);
    assert_eq!(pictures("later-day", 0, 1_000_000).0, at_zero);
    // Each run takes 2,305 ms; one began 4 ms after the other.
    assert_eq!(wall, "\"wall\": 2309");
    assert_eq!(pictures("later-clock-2", 5_000, 0).1, wall);
    has(
        &page,
        &[
            // One clock for both, and two rows of 30 in the second picture.
            "The agents stand on one clock",
            "<svg viewBox=\"0 0 1000 92\" role=\"img\" aria-label=\"How each agent's time divides\"",
        ],
    );
}

/// A first token that came milliseconds after its request splits the bar of
/// the model call, and a lane that starts days later is marked in hours.
#[test]
fn the_timeline_splits_a_model_call_and_marks_hours() {
    let t = Temp::new("rich-timeline");
    const SLOW: [Timed; 5] = [
        (5, How::Streamed, &[3_005], None, None),
        (3_100, How::NoReply, &[], None, None),
        (3_200, How::NoReply, &[], None, None),
        (3_300, How::NoReply, &[], None, None),
        (3_400, How::NoReply, &[], None, None),
    ];
    let first = timed_alpha(&t.0.join("a"), 0, &SLOW);
    let mut second = timed_alpha(&t.0.join("b"), 0, &ALPHA_CALLS);
    for times in second.times.iter_mut() {
        times.unix_ms += 40 * 3_600_000;
    }
    let task = task_of(vec![agent("a", Ok(first)), agent("b", Ok(second))]);
    let page = file(&task, "index.html");
    let lanes = part(&page, "What each agent was doing over time", "</svg>");
    has(
        lanes,
        &[
            "<rect class=\"before\"",
            ">6 h 00 min</text>",
            ">36 h 00 min</text>",
        ],
    );
}

/// The marks of decisions no run above took.
#[test]
fn an_attempt_and_a_redesign_are_marked() {
    use om_telemetry::DecisionKind;
    let t = Temp::new("rich-marks");
    let mut r = timed_alpha(&t.0, 0, &ALPHA_CALLS);
    let on_clock: Vec<usize> = (0..r.rows.decisions.len())
        .filter(|i| r.rows.decisions[*i].input_seq.is_some())
        .collect();
    let [passed, failed, steer] = [on_clock[0], on_clock[1], on_clock[2]];
    for (i, kind, choice) in [
        (passed, DecisionKind::Attempt, "passed"),
        (failed, DecisionKind::Attempt, "failed"),
        (steer, DecisionKind::Redesign, "asked"),
    ] {
        r.rows.decisions[i].kind = kind;
        r.rows.decisions[i].choice = choice.into();
    }
    let task = task_of(vec![agent("loop", Ok(r))]);
    let page = file(&task, "index.html");
    for (told, class) in [("passed", "flag"), ("failed", "flag bad")] {
        let tip = format!("data-t=\"attempt: {told}&#10;");
        let mark = page.split("<path ").find(|m| m.contains(&tip));
        let class = format!("class=\"{class}\" ");
        assert!(
            mark.is_some_and(|m| m.starts_with(&class)),
            "{told}: {mark:?}"
        );
    }
    has(
        &page,
        &["data-what=\"steer\"><td>loop</td>", "<td>redesign: asked"],
    );
    has(
        &file(&task, "task.json"),
        &[r#""gate_passed": 1, "gate_failed": 1"#],
    );
}

/// What the page says of a run with no call, of two runs that are no
/// dispatch, and of a machine with no counter; and of no agent at all.
#[test]
fn the_page_of_the_rare_cases() {
    let t = Temp::new("rich-rare");
    let dirs = ["a", "b"].map(|n| t.0.join(n));
    let quiet = |dir: &Path| {
        std::fs::create_dir_all(dir).unwrap();
        beta(dir);
        read(dir, 0)
    };
    let mut first = quiet(&dirs[0]);
    first.energy = Ok(om_energy::Energy {
        beside: first.run().plan,
        unix_ms: 0,
        sources: Vec::new(),
        missing: Vec::new(),
        readings: Vec::new(),
        head: Digest32([0; 32]),
        closed: true,
        torn: 0,
    });
    let mut task = task_of(vec![
        agent("first", Ok(first)),
        agent("second", Ok(quiet(&dirs[1]))),
    ]);
    let page = file(&task, "index.html");
    has(
        &page,
        &[
            "<dt>Agents</dt><dd>2, of which 2 closed their record</dd>",
            "<dt>first</dt><dd>",
            "<dt>second</dt><dd>",
            "<dt>Tool calls</dt><dd>0<br>Passed: 0</dd>",
        ],
    );
    assert!(page.contains("first: not known: "), "{page}");
    // One finding more that blocks and is fixed than blocks and is open.
    let mut v = governed(false);
    v.reviewed[0].findings.retain(|f| f.0 != "F3");
    task.governed = Ok(v);
    has(
        &file(&task, "index.html"),
        &["5 findings, 2 blocking and open"],
    );
    task.agents.clear();
    task.governed = Err("the task was not governed".into());
    has(
        &file(&task, "index.html"),
        &["failed: the task has no agent"],
    );
}

/// A run of one model call has a dot and no line to draw.
#[test]
fn one_model_call_draws_no_line() {
    let t = Temp::new("rich-one");
    let now = Now::default();
    let mut model = Model(
        now.clone(),
        VecDeque::from([(80, reply(100, 1, Vec::new()))]),
    );
    let mut tools = Tools(now.clone(), VecDeque::new());
    let plan = plan(false, 1);
    let mut store = DirStore::open(t.0.join("store")).unwrap();
    let run = run_loop(&plan, &mut model, &mut tools, &mut Clock(now), &mut store).unwrap();
    keep(&t.0, &plan, &run.log);
    let task = task_of(vec![agent("loop", Ok(read(&t.0, 0)))]);
    let page = file(&task, "index.html");
    has(&page, &["Prompt tokens of each model call of loop"]);
    assert!(!page.contains("<path class=\"under\""));
}

/// A reply and a call that took no time on the loop's clock are read.
#[test]
fn a_stretch_of_no_time_is_not_a_clock_gone_back() {
    let t = Temp::new("rich-instant");
    let now = Now::default();
    let shell = call("shell", "script", said("s"));
    let mut model = Model(
        now.clone(),
        VecDeque::from([
            (0, reply(1, 1, vec![shell])),
            (
                0,
                reply(1, 1, vec![call("finish", "summary", said("done"))]),
            ),
        ]),
    );
    let mut tools = Tools(now.clone(), VecDeque::from([(0, done(Ended::Exited(0)))]));
    let plan = plan(true, 4);
    let mut store = DirStore::open(t.0.join("store")).unwrap();
    let mut gate = Gate(now.clone(), 1);
    let run = run_loop_verified(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock(now.clone()),
        &mut store,
        &mut gate,
    )
    .unwrap();
    keep(&t.0, &plan, &run.log);
    let task = task_of(vec![agent("loop", Ok(read(&t.0, 0)))]);
    has(
        &file(&task, "agents/loop.json"),
        &[r#""model": 0, "tools": 70, "waiting": 0, "loop_itself": 0"#],
    );
}

/// A times log with a call too few or too many for the chain's attempts, and
/// a transcript taken from a closed run that does not say it keeps none.
#[test]
fn a_times_log_that_does_not_fit_the_chain_is_refused() {
    let t = Temp::new("rich-fit");
    let six = [ALPHA_CALLS.as_slice(), &ALPHA_CALLS[4..]].concat();
    for (name, calls) in [("few", &ALPHA_CALLS[..4]), ("many", &six[..])] {
        let dir = t.0.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let plan = alpha(&dir);
        times(&dir, &plan, calls, true);
        std::fs::remove_dir_all(dir.join("transcript")).unwrap();
        let line = format!("{}\n", om_task::agent::NO_TRANSCRIPT);
        std::fs::write(dir.join("run.txt"), line).unwrap();
        let why = Recorded::read(&dir).err().unwrap();
        assert!(why.contains("one call for each model attempt"), "{why}");
    }
    let dir = t.0.join("silent");
    std::fs::create_dir_all(&dir).unwrap();
    let plan = alpha(&dir);
    times(&dir, &plan, &ALPHA_CALLS, true);
    std::fs::remove_dir_all(dir.join("transcript")).unwrap();
    let why = Recorded::read(&dir).err().unwrap();
    assert!(why.contains("not the transcript's requests"), "{why}");
}

/// A side file that stands beside another run.
#[test]
fn what_stands_beside_another_run_is_refused() {
    let t = Temp::new("rich-beside");
    let plan = alpha(&t.0);
    // The energy log kept here stands beside alpha's plan.
    let other = t.0.join("other");
    std::fs::create_dir_all(&other).unwrap();
    beta(&other);
    std::fs::copy(expected().join("energy.log"), other.join("energy.log")).unwrap();
    let why = Recorded::read(&other).err().unwrap();
    assert!(why.contains("another run's plan"), "{why}");
    let model = om_harness::sha256(b"another model");
    om_harness_model::meter::write_model_name(&t.0, model, "m").unwrap();
    let why = Recorded::read(&t.0).err().unwrap();
    assert!(why.contains("another model identity"), "{why}");

    times(&t.0, &plan, &ALPHA_CALLS, true);
    let beside = om_harness::sha256(&plan.encode());
    let read = |side, beside| om_task::run::times_beside(&t.0, side, beside);
    assert!(read(Side::Harness, beside).unwrap().is_some());
    assert!(read(Side::Harness, Digest32([0; 32])).is_err());
    assert!(read(Side::Server, beside).is_err());
}

/// Makes `tests/expected/energy.log` again: run by hand when the plan of
/// [`alpha`] changes, as the log stands beside that plan.
#[test]
fn record_the_energy_log() {
    if std::env::var_os("OM_RECORD_ENERGY").is_none() {
        return;
    }
    let t = Temp::new("rich-energy");
    let zone = t.0.join("sys/class/powercap/intel-rapl:0");
    std::fs::create_dir_all(&zone).unwrap();
    let write = |file: &str, text: &str| std::fs::write(zone.join(file), text).unwrap();
    write("name", "package-0\n");
    write("max_energy_range_uj", "65532000000\n");
    write("energy_uj", "1000000\n");
    let probe = om_energy::Probe {
        root: t.0.clone(),
        nvml: None,
    };
    let plan = om_harness::sha256(&plan(true, 8).encode());
    let hour = std::time::Duration::from_secs(3600);
    let meter = om_energy::Recorder::start(&t.0, plan, probe, hour).unwrap();
    write("energy_uj", "3500000\n");
    meter.stop().unwrap();
    std::fs::copy(t.0.join("energy.log"), expected().join("energy.log")).unwrap();
}
