//! The trace of `run_loop`, recorded through the real process executor.
//!
//! The replies are a hand-built protocol case: typed values written in the
//! test and handed to the loop in order. They are not a model's answer, and
//! nothing here is drawn from a random source. Every tool the case names is a
//! real program (`/bin/echo`, `/bin/sh`). The trace bytes come only from the
//! recorder. A looping run is one in which the loop dispatches the same
//! process tool again; a run that does not is one in which it does not.
//!
//! Provenance: written in this repository (first added in commit 3fda9ff,
//! 2026-12-14, "P7-02: chained trace of each agent-loop step.").

use om_harness::ir::harness::{Digest32, Ended};
use om_harness::ir::harness_loop::{
    ArgValue, CallArgs, CallRef, Confinement, Disposition, EntryKind, LoopBudget, LoopOutcome,
    LoopPlan, LoopPlanParts, LoopTexts, ModelReply, ModelRequest, NativeCall, ParamDecl, ParamType,
    ProcessTool, RetryPolicy, Sampling, StopReason, TokenCeiling, ToolDecl, ToolOffer, ToolTarget,
    Usage, YieldNext,
};
use om_harness::ir::trace::{
    GapReason, GapRecord, OutcomeClass, RecallKind, TokenEntry, TokenSource, TraceStep, Vocab,
    STEP_MAGIC,
};
use om_harness::trace::{
    attached, attached_with_tokens, decode_verified, equal_consecutive_outcomes, note_tokens,
    outcome_digest, read_verified, repeated_tool_call, stopped_falling, GapAt, Trace, TRACE_MAGIC,
    TRACE_VERSION, TRACE_VERSION_TOKENS,
};
use om_harness::{
    run_loop, DeliverableStore, DirStore, Engine, EnginePort, LoopRun, ModelError, ModelPort,
    ProcessConfig, ProcessExecutor, Reading, RunControl,
};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const SYSTEM: &str = "SYSTEM-PROMPT-NOT-IN-TRACE";
const TASK: &str = "TASK-TEXT-NOT-IN-TRACE";
const CLAIM: &str = "FINISH-CLAIM-NOT-IN-TRACE";
/// Appends one `x` in the process executor's working directory.
const MARK: &str = "printf x >> marker";
/// The wall budget `tests/suite/common.rs` gives a short command, so
/// `/bin/echo` and `/bin/sh` are not killed. The clock below stays at 0, so
/// this budget is not what ends the run.
const COMMAND_WALL_MILLIS: u64 = 20_000;

fn sha(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

fn argv_sha(args: &[&[u8]]) -> Digest32 {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(args.len() as u32).to_le_bytes());
    for arg in args {
        bytes.extend_from_slice(&(arg.len() as u32).to_le_bytes());
        bytes.extend_from_slice(arg);
    }
    sha(&bytes)
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("om-harness-trace-{}-{n}-{tag}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// A hand-built protocol case. Asked for more replies than it was given, it
/// panics, so a loop that should have stopped fails loudly.
struct Protocol {
    replies: VecDeque<ModelReply>,
}

impl Protocol {
    fn new(replies: Vec<ModelReply>) -> Protocol {
        Protocol {
            replies: replies.into(),
        }
    }
}

impl ModelPort for Protocol {
    fn identity(&self) -> Digest32 {
        sha(b"trace protocol case")
    }

    fn context_window(&self) -> Option<u32> {
        // allowed = window * 1000 / 1000. A reply reports 1 + 1 tokens and the
        // plan allows 1 output token, so needed is 3. Equal is still allowed.
        Some(3)
    }

    fn complete(&mut self, _: &ModelRequest, _: u64) -> Result<ModelReply, ModelError> {
        Ok(self
            .replies
            .pop_front()
            .expect("the protocol case has no reply left: the loop asked again"))
    }
}

/// A clock held at 0. The run's wall budget therefore does not end it.
struct Still;

impl RunControl for Still {
    fn read(&mut self) -> Reading {
        Reading {
            elapsed_millis: 0,
            cancelled: false,
        }
    }

    fn pause(&mut self, _: u64) {}
}

fn call(id: &str, name: &str, param: &str, value: &str) -> NativeCall {
    let forward = format!("{{\"{param}\":\"{value}\"}}");
    NativeCall {
        call: CallRef {
            id: id.as_bytes().to_vec(),
            name: name.as_bytes().to_vec(),
            raw_arguments: forward.clone().into_bytes(),
        },
        args: CallArgs::Parsed {
            values: vec![(
                param.as_bytes().to_vec(),
                ArgValue::Str(value.as_bytes().to_vec()),
            )],
            forward: forward.into_bytes(),
        },
    }
}

fn calling(id: &str, name: &str, param: &str, value: &str) -> ModelReply {
    ModelReply {
        text: Vec::new(),
        calls: vec![call(id, name, param, value)],
        stop: StopReason::ToolCalls,
        truncated: false,
        usage: Usage {
            prompt_tokens: 1,
            completion_tokens: 1,
        },
        raw: Vec::new(),
        reasoning: None,
    }
}

fn finish_reply() -> ModelReply {
    calling("call-finish-not-in-trace", "finish", "summary", CLAIM)
}

fn param(name: &str, max_bytes: u32) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Str { max_bytes },
        description: b"d".to_vec(),
        required: name != "summary",
        default: None,
        format: None,
    }
}

fn offer(name: &str, params: Vec<ParamDecl>) -> ToolOffer {
    ToolOffer {
        name: name.as_bytes().to_vec(),
        description: b"d".to_vec(),
        params,
    }
}

fn process(program: &str, fixed: &[&str], max_calls: u32) -> ToolTarget {
    ToolTarget::Process(ProcessTool {
        program: program.as_bytes().to_vec(),
        fixed_args: fixed.iter().map(|arg| arg.as_bytes().to_vec()).collect(),
        confinement: Confinement::Unconfined,
        max_calls,
        wall_millis: COMMAND_WALL_MILLIS,
        max_output_bytes: 1 << 20,
    })
}

/// `turns` is the number of replies. `process_calls` is how many of them
/// dispatch a process. The finish turn has to be allowed to start after those
/// calls, so the run's tool-call budget is one more than `process_calls`.
fn plan(turns: u32, process_calls: u32) -> LoopPlan {
    let text_limit = u32::try_from(CLAIM.len().max(MARK.len())).unwrap();
    let calls = process_calls.max(1);
    LoopPlan::new(LoopPlanParts {
        system: SYSTEM.as_bytes().to_vec(),
        task: TASK.as_bytes().to_vec(),
        tools: vec![
            ToolDecl {
                offer: offer("finish", vec![param("summary", text_limit)]),
                target: ToolTarget::Finish,
            },
            ToolDecl {
                offer: offer("echo", vec![param("text", text_limit)]),
                target: process("/bin/echo", &[], calls),
            },
            ToolDecl {
                offer: offer("shell", vec![param("script", text_limit)]),
                target: process("/bin/sh", &["-c"], calls),
            },
        ],
        sampling: Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 1,
            seed: None,
        },
        budget: LoopBudget {
            max_turns: turns,
            max_tool_calls: process_calls + 1,
            tokens: TokenCeiling::Unlimited,
            wall_millis: COMMAND_WALL_MILLIS,
            warn_remaining_millis: 0,
            summary_max_tokens: 1,
            idle_turn_limit: 1,
            repeat_limit: 2,
            model_call_wall_millis: 1,
            window_stop_permille: 1000,
        },
        retry: RetryPolicy {
            max_attempts: 1,
            first_wait_millis: 0,
            max_wait_millis: 0,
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
        capabilities: om_harness::ir::harness::CapabilitySet::empty(),
        archive: None,
        verifier: None,
        policy: Default::default(),
    })
    .unwrap_or_else(|e| panic!("the plan is not valid: {e}"))
}

struct Driven {
    _dir: TempDir,
    work: PathBuf,
    store: DirStore,
    run: LoopRun,
    plan: Digest32,
    head: Digest32,
    path: PathBuf,
    trace: Trace,
}

fn drive(tag: &str, replies: Vec<ModelReply>) -> Driven {
    let dir = TempDir::new(tag);
    let path = dir.path().join("trace");
    let (work, store, run, plan, head, trace) = run_at(&dir, &path, Digest32::ZERO, replies);
    Driven {
        _dir: dir,
        work,
        store,
        run,
        plan,
        head,
        path,
        trace,
    }
}

fn run_at(
    dir: &TempDir,
    path: &Path,
    held: Digest32,
    replies: Vec<ModelReply>,
) -> (PathBuf, DirStore, LoopRun, Digest32, Digest32, Trace) {
    let work = dir.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let mut store = DirStore::open(dir.path().join("store")).unwrap();
    let engine = Engine::with_executor(
        ProcessExecutor::new(ProcessConfig {
            working_dir: work.clone(),
            env: Vec::new(),
            // The output limit the harness tests give the process executor.
            max_output_bytes: 1 << 20,
        })
        .unwrap(),
    );
    let process_calls = replies
        .iter()
        .flat_map(|reply| &reply.calls)
        .filter(|call| call.call.name.as_slice() != b"finish")
        .count() as u32;
    let plan = plan(replies.len() as u32, process_calls);
    let plan_digest = sha(&plan.encode());
    let mut model = Protocol::new(replies);
    let mut clock = Still;
    let (run, head) = attached(path, held, plan_digest, || {
        let mut tools = EnginePort::new(&engine);
        run_loop(&plan, &mut model, &mut tools, &mut clock, &mut store)
    })
    .unwrap_or_else(|e| panic!("the trace was refused: {e}"));
    let run = run.unwrap_or_else(|e| panic!("the run aborted: {e}"));
    let trace = read_verified(path, head).unwrap();
    (work, store, run, plan_digest, head, trace)
}

fn class_of(disposition: &Disposition) -> OutcomeClass {
    match disposition {
        Disposition::Refused(_) => OutcomeClass::Refused,
        Disposition::Gated { kind, .. } => OutcomeClass::Gated(*kind),
        Disposition::Ran { ended, .. } => OutcomeClass::Ran(*ended),
        Disposition::ExecutorFailed { .. } => OutcomeClass::ExecutorFailed,
        Disposition::Finished { .. } => OutcomeClass::Finished,
        Disposition::FinishRefused { .. } => OutcomeClass::Refused,
        Disposition::Recalled { .. } => OutcomeClass::Recalled,
        Disposition::Noted { .. }
        | Disposition::Memory { .. }
        | Disposition::LibraryQueried { .. }
        | Disposition::Restated { .. }
        | Disposition::ReportRecalled { .. }
        | Disposition::FileRead { .. }
        | Disposition::GraphWalked { .. }
        | Disposition::SymbolRead { .. }
        | Disposition::SeamWalked { .. }
        | Disposition::Proposed { .. } => OutcomeClass::Recalled,
        Disposition::MemoryFailed { .. } | Disposition::LibraryFailed { .. } => {
            OutcomeClass::ExecutorFailed
        }
        Disposition::Yielded {
            next: YieldNext::SourceFailed,
            ..
        } => OutcomeClass::ExecutorFailed,
        Disposition::Yielded { .. } => OutcomeClass::Recalled,
    }
}

struct Expect {
    tool: &'static [u8],
    arguments: Digest32,
    outcome: OutcomeClass,
}

fn assert_reads_back(driven: &Driven, expected: &[Expect]) {
    assert_eq!(driven.run.outcome, LoopOutcome::Finished);
    assert_eq!(driven.trace.len(), expected.len());
    assert_eq!(driven.trace.head(), driven.head);
    assert_eq!(driven.trace.plan(), Some(driven.plan));
    let bytes = std::fs::read(&driven.path).unwrap();
    assert!(bytes.starts_with(TRACE_MAGIC));
    for secret in [
        SYSTEM,
        TASK,
        CLAIM,
        "call-echo-not-in-trace",
        "call-shell-not-in-trace",
        "call-finish-not-in-trace",
        MARK,
    ] {
        assert!(
            !bytes
                .windows(secret.len())
                .any(|window| window == secret.as_bytes()),
            "{secret} is in the trace file"
        );
    }

    let turns: Vec<_> = driven
        .run
        .log
        .entries()
        .iter()
        .filter_map(|entry| match &entry.body().kind {
            EntryKind::Turn(turn) if !turn.calls.is_empty() => Some((entry.digest(), turn)),
            _ => None,
        })
        .collect();
    assert_eq!(turns.len(), expected.len());
    let mut previous = Digest32::ZERO;
    for (i, expect) in expected.iter().enumerate() {
        let step = &driven.trace.steps()[i];
        let (receipt, turn) = turns[i];
        assert_eq!(turn.calls.len(), 1);
        let call = &turn.calls[0];
        assert_eq!(step.seq(), i as u64);
        assert_eq!(step.prev(), previous);
        assert_eq!(step.plan(), driven.plan);
        assert_eq!(step.tool_call(), sha(expect.tool));
        assert_eq!(step.tool_call(), call.name);
        assert_eq!(step.arguments(), expect.arguments);
        assert_eq!(step.arguments(), call.args);
        assert_eq!(step.outcome(), expect.outcome);
        assert_eq!(class_of(&call.disposition), expect.outcome);
        assert_eq!(step.receipt(), receipt);
        assert_eq!(step.regulator(), None);
        assert_eq!(step.digest(), sha(&step.body().encode()));
        match &call.disposition {
            Disposition::Ran { output, .. } => {
                assert_eq!(step.output(), Some(*output));
                let mut bytes = step.outcome().encode();
                bytes.extend_from_slice(&output.0);
                assert_eq!(outcome_digest(&step.outcome(), step.output()), sha(&bytes));
            }
            _ => {
                assert_eq!(step.output(), None);
                assert_eq!(
                    outcome_digest(&step.outcome(), None),
                    sha(&step.outcome().encode())
                );
            }
        }
        previous = step.digest();
    }
    assert_eq!(driven.trace.head(), previous);
    assert_eq!(
        read_verified(&driven.path, driven.head).unwrap(),
        driven.trace
    );
}

fn plain_replies() -> Vec<ModelReply> {
    vec![
        calling("call-echo-not-in-trace", "echo", "text", "alpha"),
        calling("call-shell-not-in-trace", "shell", "script", "exit 1"),
        finish_reply(),
    ]
}

fn plain_expected() -> Vec<Expect> {
    vec![
        Expect {
            tool: b"echo",
            arguments: argv_sha(&[b"alpha"]),
            outcome: OutcomeClass::Ran(Ended::Exited(0)),
        },
        Expect {
            tool: b"shell",
            arguments: argv_sha(&[b"-c", b"exit 1"]),
            outcome: OutcomeClass::Ran(Ended::Exited(1)),
        },
        Expect {
            tool: b"finish",
            arguments: sha(format!("{{\"summary\":\"{CLAIM}\"}}").as_bytes()),
            outcome: OutcomeClass::Finished,
        },
    ]
}

/// The same tool twice with other arguments: both calls exit 0 and return
/// different bytes. Not a loop.
fn varied_replies() -> Vec<ModelReply> {
    vec![
        calling("call-echo-not-in-trace", "echo", "text", "alpha"),
        calling("call-echo-not-in-trace-2", "echo", "text", "beta"),
        finish_reply(),
    ]
}

fn looping_replies() -> Vec<ModelReply> {
    vec![
        calling("call-shell-not-in-trace", "shell", "script", MARK),
        calling("call-shell-not-in-trace-2", "shell", "script", MARK),
        finish_reply(),
    ]
}

/// The first distance at which a tool-call digest occurs twice.
fn repeat_distance(trace: &Trace) -> u64 {
    let steps = trace.steps();
    for i in 1..steps.len() {
        for j in 0..i {
            if steps[i].tool_call() == steps[j].tool_call()
                && steps[i].arguments() == steps[j].arguments()
            {
                return (i - j) as u64;
            }
        }
    }
    panic!("the run did not repeat a tool call");
}

/// `n, n-1, ..., 1`, or the same series with the last value repeated so it is
/// not strictly less than the one before it. Built from the step count.
fn series(n: usize, stop: bool) -> Vec<i64> {
    let mut values: Vec<i64> = (0..n as i64).rev().map(|k| k + 1).collect();
    if stop {
        let last = values.len() - 1;
        values[last] = values[last - 1];
    }
    values
}

fn step_at(bytes: &[u8], offset: usize) -> u64 {
    let header = TRACE_MAGIC.len() + 2;
    if offset < header {
        return 0;
    }
    let mut pos = header;
    let mut step = 0u64;
    while pos + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let end = pos + 4 + len + 32;
        if offset < end {
            return step;
        }
        pos = end;
        step += 1;
    }
    step
}

#[test]
fn a_run_through_the_process_executor_reads_back_equal() {
    let driven = drive("read-back", plain_replies());
    assert_reads_back(&driven, &plain_expected());
    let echo = driven
        .run
        .log
        .entries()
        .iter()
        .find_map(|entry| match &entry.body().kind {
            EntryKind::Turn(turn) => turn.calls.first(),
            _ => None,
        })
        .unwrap();
    let Disposition::Ran { output, ended, .. } = &echo.disposition else {
        panic!("echo did not run: {:?}", echo.disposition);
    };
    assert_eq!(*ended, Ended::Exited(0));
    assert_eq!(
        driven.store.get(output).unwrap().as_deref(),
        Some(&b"alpha\n"[..])
    );
}

#[test]
fn one_flipped_byte_anywhere_is_refused_with_the_step_index() {
    let driven = drive("flip", plain_replies());
    let bytes = std::fs::read(&driven.path).unwrap();
    assert_eq!(
        step_at(&bytes, bytes.len() - 1) + 1,
        driven.trace.len() as u64
    );
    for offset in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[offset] ^= 0xff;
        let OmError::Refused(text) = decode_verified(&bad, driven.head).unwrap_err() else {
            panic!("a flipped byte was not refused");
        };
        let step = step_at(&bytes, offset);
        assert!(
            text.contains(&format!("step={step},")),
            "offset {offset}, step {step}: {text}"
        );
    }
}

#[test]
fn a_truncated_file_is_refused() {
    let driven = drive("truncate", plain_replies());
    let bytes = std::fs::read(&driven.path).unwrap();
    for len in 0..bytes.len() {
        assert!(
            decode_verified(&bytes[..len], driven.head).is_err(),
            "a trace cut to {len} bytes was accepted"
        );
    }
    let mut pos = TRACE_MAGIC.len() + 2;
    let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4 + len + 32;
    let err = decode_verified(&bytes[..pos + 1], driven.head).unwrap_err();
    let OmError::Refused(text) = err else {
        panic!("not a refusal");
    };
    assert!(text.contains("step=1,"), "{text}");

    let cut = driven._dir.path().join("cut");
    std::fs::write(&cut, &bytes[..pos + 1]).unwrap();
    let err = attached(&cut, driven.head, driven.plan, || {
        panic!("a broken trace must not be appended")
    })
    .unwrap_err();
    let OmError::Refused(text) = err else {
        panic!("not a refusal");
    };
    assert!(text.contains("step=1,"), "{text}");

    // Cut at a frame boundary: every remaining link is valid, and only the
    // head the caller holds can tell that steps are gone.
    let whole = driven._dir.path().join("whole-frames");
    std::fs::write(&whole, &bytes[..pos]).unwrap();
    let err = attached(&whole, driven.head, driven.plan, || {
        panic!("a trace that lost steps must not be appended")
    })
    .unwrap_err();
    let OmError::Refused(text) = err else {
        panic!("not a refusal");
    };
    assert!(text.contains("not the head the caller holds"), "{text}");

    let absent = driven._dir.path().join("absent");
    let err = attached(&absent, driven.head, driven.plan, || {
        panic!("a held head with no file must not start a new chain")
    })
    .unwrap_err();
    let OmError::Refused(text) = err else {
        panic!("not a refusal");
    };
    assert!(text.contains("the trace file is missing"), "{text}");
    assert!(!absent.exists());
}

/// A last frame rewritten with a correct digest of its own, so that only the
/// chain can refuse it: once with a wrong `prev`, once with a wrong `seq`.
#[test]
fn a_reforged_frame_with_a_valid_digest_is_refused_by_the_chain() {
    let driven = drive("reforge", plain_replies());
    let bytes = std::fs::read(&driven.path).unwrap();
    let mut pos = TRACE_MAGIC.len() + 2;
    let mut last = pos;
    while pos < bytes.len() {
        last = pos;
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4 + len + 32;
    }
    let len = u32::from_le_bytes(bytes[last..last + 4].try_into().unwrap()) as usize;
    let body = TraceStep::decode(&bytes[last + 4..last + 4 + len], 0).unwrap();
    let index = driven.trace.len() - 1;
    assert_eq!(body.seq, index as u64);

    let reforge = |step: TraceStep| {
        let body = step.encode();
        let digest = sha(&body);
        let mut out = bytes[..last].to_vec();
        out.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(&digest.0);
        (out, digest)
    };

    let (same, head) = reforge(body.clone());
    assert_eq!(same, bytes);
    assert_eq!(decode_verified(&same, head).unwrap(), driven.trace);

    let (unlinked, head) = reforge(TraceStep {
        prev: Digest32::ZERO,
        ..body.clone()
    });
    let OmError::Refused(text) = decode_verified(&unlinked, head).unwrap_err() else {
        panic!("not a refusal");
    };
    assert!(
        text.contains("does not link") && text.contains(&format!("step={index},")),
        "{text}"
    );

    let (renumbered, head) = reforge(TraceStep {
        seq: body.seq + 1,
        ..body
    });
    let OmError::Refused(text) = decode_verified(&renumbered, head).unwrap_err() else {
        panic!("not a refusal");
    };
    assert!(
        text.contains("sequence number") && text.contains(&format!("step={index},")),
        "{text}"
    );
}

#[test]
fn a_resumed_run_appends_to_the_same_chain() {
    let dir = TempDir::new("resume");
    let path = dir.path().join("trace");
    let (work, store, run, plan1, head, trace) = run_at(
        &dir,
        &path,
        Digest32::ZERO,
        vec![
            calling("call-echo-not-in-trace", "echo", "text", "one"),
            finish_reply(),
        ],
    );
    let Disposition::Ran { output, .. } = &run
        .log
        .entries()
        .iter()
        .find_map(|entry| match &entry.body().kind {
            EntryKind::Turn(turn) => turn.calls.first(),
            _ => None,
        })
        .unwrap()
        .disposition
    else {
        panic!("the first process did not run");
    };
    assert_eq!(store.get(output).unwrap().as_deref(), Some(&b"one\n"[..]));
    let prefix = std::fs::read(&path).unwrap();
    assert_eq!(trace.len(), 2);
    drop(work);
    drop(store);

    let (work, store, _, plan2, head2, resumed) = run_at(
        &dir,
        &path,
        head,
        vec![
            calling("call-echo-not-in-trace", "echo", "text", "two"),
            finish_reply(),
        ],
    );
    assert_eq!(plan1, plan2);
    let whole = std::fs::read(&path).unwrap();
    assert!(
        whole.starts_with(&prefix),
        "the resumed run rewrote the chain"
    );
    assert!(whole.len() > prefix.len());
    assert_eq!(resumed.len(), 4);
    assert_eq!(resumed.plan(), Some(plan1));
    assert_eq!(resumed.steps()[2].plan(), plan1);
    assert_eq!(resumed.steps()[2].prev(), head);
    assert_eq!(resumed.steps()[2].seq(), 2);
    assert_eq!(resumed.steps()[0].arguments(), argv_sha(&[b"one"]));
    assert_eq!(resumed.steps()[2].arguments(), argv_sha(&[b"two"]));
    assert_eq!(resumed.steps()[2].tool_call(), sha(b"echo"));
    assert_eq!(resumed.head(), head2);
    assert_ne!(head2, head);
    let _ = (work, store);
}

#[test]
fn repeated_tool_call_within_a_window_fires_on_a_loop_and_not_otherwise() {
    let looping = drive("loop-tool", looping_replies());
    assert_eq!(
        std::fs::read(looping.work.join("marker")).unwrap(),
        b"xx",
        "the loop did not run the process twice"
    );
    let window = repeat_distance(&looping.trace);
    assert!(window >= 1);
    assert_eq!(repeated_tool_call(&looping.trace, window), Some(window));
    assert_eq!(repeated_tool_call(&looping.trace, window - 1), None);

    let plain = drive("plain-tool", plain_replies());
    assert_eq!(
        repeated_tool_call(&plain.trace, plain.trace.len() as u64),
        None
    );

    let varied = drive("varied-tool", varied_replies());
    assert_eq!(
        varied.trace.steps()[0].tool_call(),
        varied.trace.steps()[1].tool_call()
    );
    assert_ne!(
        varied.trace.steps()[0].arguments(),
        varied.trace.steps()[1].arguments()
    );
    assert_eq!(
        repeated_tool_call(&varied.trace, varied.trace.len() as u64),
        None
    );
}

#[test]
fn equal_consecutive_outcome_digests_fire_on_a_loop_and_not_otherwise() {
    let looping = drive("loop-outcome", looping_replies());
    assert_eq!(std::fs::read(looping.work.join("marker")).unwrap(), b"xx");
    let of = |trace: &Trace, i: usize| {
        let step = &trace.steps()[i];
        outcome_digest(&step.outcome(), step.output())
    };
    assert_eq!(of(&looping.trace, 0), of(&looping.trace, 1));
    assert_eq!(
        looping.trace.steps()[0].outcome(),
        OutcomeClass::Ran(Ended::Exited(0))
    );
    assert_eq!(equal_consecutive_outcomes(&looping.trace), Some(1));

    let plain = drive("plain-outcome", plain_replies());
    assert_ne!(of(&plain.trace, 0), of(&plain.trace, 1));
    assert_eq!(equal_consecutive_outcomes(&plain.trace), None);

    let varied = drive("varied-outcome", varied_replies());
    assert_eq!(
        varied.trace.steps()[0].outcome(),
        OutcomeClass::Ran(Ended::Exited(0))
    );
    assert_eq!(
        varied.trace.steps()[0].outcome(),
        varied.trace.steps()[1].outcome()
    );
    assert_ne!(
        varied.trace.steps()[0].output(),
        varied.trace.steps()[1].output()
    );
    assert_eq!(equal_consecutive_outcomes(&varied.trace), None);
}

#[test]
fn a_supplied_scalar_that_stopped_falling_fires_and_a_falling_one_does_not() {
    let looping = drive("loop-scalar", looping_replies());
    assert_eq!(std::fs::read(looping.work.join("marker")).unwrap(), b"xx");
    let n = looping.trace.len();
    assert!(n >= 2);
    assert_eq!(
        stopped_falling(&looping.trace, &series(n, true)).unwrap(),
        Some((n - 1) as u64)
    );
    assert_eq!(
        stopped_falling(&looping.trace, &series(n, false)).unwrap(),
        None
    );

    let plain = drive("plain-scalar", plain_replies());
    let n = plain.trace.len();
    assert_eq!(
        stopped_falling(&plain.trace, &series(n, false)).unwrap(),
        None
    );
    let OmError::Refused(text) = stopped_falling(&plain.trace, &[1i64]).unwrap_err() else {
        panic!("a series of the wrong length was accepted");
    };
    assert!(
        text.contains(&format!("steps={n}")) && text.contains("scalars=1"),
        "{text}"
    );
}

#[test]
fn a_second_run_with_another_plan_is_refused() {
    let dir = TempDir::new("other-plan");
    let path = dir.path().join("trace");
    let (_, _, _, plan1_digest, head, trace) = run_at(
        &dir,
        &path,
        Digest32::ZERO,
        vec![
            calling("call-echo-not-in-trace", "echo", "text", "one"),
            finish_reply(),
        ],
    );

    let mut parts = plan(2, 1).parts().clone();
    parts.task = b"OTHER-TASK-NOT-IN-TRACE".to_vec();
    let other_plan = LoopPlan::new(parts).unwrap();
    let other_digest = sha(&other_plan.encode());
    assert_ne!(other_digest, plan1_digest);

    // Refused at attach before the closure is called.
    let err = attached(&path, head, other_digest, || {
        panic!("an attach for another plan must not run")
    })
    .unwrap_err();
    let OmError::Refused(text) = err else {
        panic!("not a refusal");
    };
    assert!(
        text.contains("another plan") && text.contains(&path.display().to_string()),
        "{text}"
    );
    assert_eq!(read_verified(&path, head).unwrap(), trace);

    // Refused in record_turn if the loop's Open entry has another plan digest.
    let work = dir.path().join("work2");
    std::fs::create_dir_all(&work).unwrap();
    let mut store = DirStore::open(dir.path().join("store")).unwrap();
    let engine = Engine::with_executor(
        ProcessExecutor::new(ProcessConfig {
            working_dir: work,
            env: Vec::new(),
            max_output_bytes: 1 << 20,
        })
        .unwrap(),
    );
    let mut model = Protocol::new(vec![
        calling("call-echo-not-in-trace", "echo", "text", "two"),
        finish_reply(),
    ]);
    let mut clock = Still;
    let (res, _) = attached(&path, head, plan1_digest, || {
        let mut tools = EnginePort::new(&engine);
        run_loop(&other_plan, &mut model, &mut tools, &mut clock, &mut store)
    })
    .unwrap();
    let abort = res.unwrap_err();
    let OmError::Refused(text) = abort.error else {
        panic!("not a refusal");
    };
    assert!(text.contains("differs from the attached trace"), "{text}");
    assert_eq!(read_verified(&path, head).unwrap(), trace);

    // Refused by the chain reader if a step in the file carries another plan.
    let bytes = std::fs::read(&path).unwrap();
    let mut pos = TRACE_MAGIC.len() + 2;
    let mut last = pos;
    while pos < bytes.len() {
        last = pos;
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4 + len + 32;
    }
    let len = u32::from_le_bytes(bytes[last..last + 4].try_into().unwrap()) as usize;
    let body = TraceStep::decode(&bytes[last + 4..last + 4 + len], 0).unwrap();
    let reforged_body = TraceStep {
        plan: other_digest,
        ..body
    }
    .encode();
    let reforged_head = sha(&reforged_body);
    let mut mixed = bytes[..last].to_vec();
    mixed.extend_from_slice(&u32::try_from(reforged_body.len()).unwrap().to_le_bytes());
    mixed.extend_from_slice(&reforged_body);
    mixed.extend_from_slice(&reforged_head.0);
    let OmError::Refused(text) = decode_verified(&mixed, reforged_head).unwrap_err() else {
        panic!("not a refusal");
    };
    assert!(
        text.contains("plan digest differs") && text.contains("step=1,"),
        "{text}"
    );
}

struct PausingModel {
    inner: Protocol,
    calls: usize,
    on_second_call: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
}

impl ModelPort for PausingModel {
    fn identity(&self) -> Digest32 {
        self.inner.identity()
    }

    fn context_window(&self) -> Option<u32> {
        self.inner.context_window()
    }

    fn complete(&mut self, req: &ModelRequest, wall: u64) -> Result<ModelReply, ModelError> {
        self.calls += 1;
        if self.calls == 2 {
            if let Some((tx, rx)) = self.on_second_call.take() {
                tx.send(()).unwrap();
                rx.recv().unwrap();
            }
        }
        self.inner.complete(req, wall)
    }
}

#[test]
fn a_second_writer_on_the_same_file_is_refused_naming_the_path() {
    let dir = TempDir::new("second-writer");
    let path = dir.path().join("trace");
    let (tx_entered, rx_entered) = std::sync::mpsc::channel();
    let (tx_release, rx_release) = std::sync::mpsc::channel();
    let path_for_thread = path.clone();
    let dir_path = dir.path().to_path_buf();

    let the_plan = plan(2, 1);
    let plan_digest = sha(&the_plan.encode());

    let handle = std::thread::spawn(move || {
        let work = dir_path.join("work1");
        std::fs::create_dir_all(&work).unwrap();
        let mut store = DirStore::open(dir_path.join("store1")).unwrap();
        let engine = Engine::with_executor(
            ProcessExecutor::new(ProcessConfig {
                working_dir: work,
                env: Vec::new(),
                max_output_bytes: 1 << 20,
            })
            .unwrap(),
        );
        let mut model = PausingModel {
            inner: Protocol::new(vec![
                calling("call-echo-not-in-trace", "echo", "text", "first"),
                finish_reply(),
            ]),
            calls: 0,
            on_second_call: Some((tx_entered, rx_release)),
        };
        let mut clock = Still;
        let (res, head) = attached(&path_for_thread, Digest32::ZERO, plan_digest, || {
            let mut tools = EnginePort::new(&engine);
            run_loop(&the_plan, &mut model, &mut tools, &mut clock, &mut store)
        })
        .unwrap();
        (res.unwrap(), head)
    });

    rx_entered.recv().unwrap();
    let bytes_so_far = std::fs::read(&path).unwrap();
    let current_head = Digest32(bytes_so_far[bytes_so_far.len() - 32..].try_into().unwrap());
    let err = attached(&path, current_head, plan_digest, || {
        panic!("the second writer must not run")
    })
    .unwrap_err();
    let OmError::Refused(text) = err else {
        panic!("not a refusal");
    };
    assert!(
        text.contains(&path.display().to_string()) && text.contains("already attached"),
        "{text}"
    );

    tx_release.send(()).unwrap();
    let (_, head1) = handle.join().unwrap();

    // Once the first attachment drops, resuming on the same file succeeds.
    let (_, _, _, _, head2, resumed) = run_at(
        &dir,
        &path,
        head1,
        vec![
            calling("call-echo-not-in-trace", "echo", "text", "second"),
            finish_reply(),
        ],
    );
    assert_ne!(head2, head1);
    assert_eq!(resumed.len(), 4);
}

#[test]
fn a_version_1_trace_file_is_refused_by_name() {
    let dir = TempDir::new("v1-file");
    let mut v1_step = Vec::new();
    v1_step.extend_from_slice(STEP_MAGIC);
    v1_step.extend_from_slice(&1u16.to_le_bytes());
    v1_step.extend_from_slice(&Digest32::ZERO.0);
    v1_step.extend_from_slice(&0u64.to_le_bytes());
    v1_step.extend_from_slice(&[1; 32]);
    v1_step.extend_from_slice(&[2; 32]);
    v1_step.push(0x05); // finished
    v1_step.push(0x01); // output none
    v1_step.extend_from_slice(&[3; 32]);
    v1_step.push(0x01); // regulator none

    let OmError::Refused(text) = TraceStep::decode(&v1_step, 0).unwrap_err() else {
        panic!("version 1 step was not refused");
    };
    assert!(
        text.contains("version=1") && text.contains("supported=2"),
        "{text}"
    );

    let step_digest = sha(&v1_step);
    let mut v1_file = Vec::new();
    v1_file.extend_from_slice(TRACE_MAGIC);
    v1_file.extend_from_slice(&TRACE_VERSION.to_le_bytes());
    v1_file.extend_from_slice(&u32::try_from(v1_step.len()).unwrap().to_le_bytes());
    v1_file.extend_from_slice(&v1_step);
    v1_file.extend_from_slice(&step_digest.0);

    let OmError::Refused(text) = decode_verified(&v1_file, step_digest).unwrap_err() else {
        panic!("version 1 trace file was not refused");
    };
    assert!(
        text.contains("version=1") && text.contains("supported=2"),
        "{text}"
    );

    let v1_path = dir.path().join("v1.trace");
    std::fs::write(&v1_path, &v1_file).unwrap();
    let OmError::Refused(text) = attached(&v1_path, step_digest, Digest32([5; 32]), || {
        panic!("a version 1 trace file must not be attached")
    })
    .unwrap_err() else {
        panic!("version 1 trace attach was not refused");
    };
    assert!(
        text.contains("version=1") && text.contains("supported=2"),
        "{text}"
    );
}

#[test]
fn recorded_loop_scalars_do_not_fit_stopped_falling() {
    fn turn_scalars(driven: &Driven) -> (Vec<u64>, Vec<u32>, Vec<u64>) {
        let mut prev_tokens = 0u64;
        let mut token_diffs = Vec::new();
        let mut idle_turns = Vec::new();
        let mut request_lens = Vec::new();
        for entry in driven.run.log.entries() {
            if let EntryKind::Turn(turn) = &entry.body().kind {
                if !turn.calls.is_empty() {
                    token_diffs.push(turn.tokens_total - prev_tokens);
                    prev_tokens = turn.tokens_total;
                    idle_turns.push(turn.idle_turns);
                    request_lens.push(turn.request_len);
                }
            }
        }
        assert_eq!(token_diffs.len(), driven.trace.len());
        assert!(driven.trace.steps().iter().all(|s| s.regulator().is_none()));
        (token_diffs, idle_turns, request_lens)
    }

    let plain = drive("recorded-plain", plain_replies());
    let (plain_diffs, plain_idle, plain_req) = turn_scalars(&plain);
    // On a real non-looping run through ProcessExecutor, none of the recorded
    // scalars fall: stopped_falling false-alarms at step 1 on all three.
    assert_eq!(plain_diffs, vec![2, 2, 2]);
    assert_eq!(plain_idle, vec![0, 0, 0]);
    assert!(plain_req.windows(2).all(|w| w[1] > w[0]));
    assert_eq!(
        stopped_falling(&plain.trace, &plain_diffs).unwrap(),
        Some(1)
    );
    assert_eq!(stopped_falling(&plain.trace, &plain_idle).unwrap(), Some(1));
    assert_eq!(stopped_falling(&plain.trace, &plain_req).unwrap(), Some(1));

    let looping = drive("recorded-loop", looping_replies());
    assert_eq!(std::fs::read(looping.work.join("marker")).unwrap(), b"xx");
    let (loop_diffs, loop_idle, loop_req) = turn_scalars(&looping);
    assert_eq!(
        stopped_falling(&looping.trace, &loop_diffs).unwrap(),
        Some(1)
    );
    assert_eq!(
        stopped_falling(&looping.trace, &loop_idle).unwrap(),
        Some(1)
    );
    assert_eq!(stopped_falling(&looping.trace, &loop_req).unwrap(), Some(1));
}

// ------------------------------------------------------------------ tokens
// Packet A-0: the recorder keeps the token ids of each step, where each came
// from, and the gap records of recall misses (ONE_MIND.md section 6,
// PR-RECALL-1, precondition (b) and (c)).

const VOCAB_SIZE: u32 = 1000;

fn vocab() -> Vocab {
    Vocab::new(sha(b"test vocabulary, 1000 ids"), VOCAB_SIZE).unwrap()
}

fn rec(n: u8) -> Digest32 {
    Digest32([n; 32])
}

fn generated(id: u32) -> TokenEntry {
    TokenEntry {
        id,
        source: TokenSource::Generated,
    }
}

fn recalled(id: u32, kind: RecallKind, record: u8) -> TokenEntry {
    TokenEntry {
        id,
        source: TokenSource::Recalled {
            kind,
            record: rec(record),
        },
    }
}

fn gap(id: u32, asked: RecallKind, reason: GapReason) -> TokenEntry {
    TokenEntry {
        id,
        source: TokenSource::Gap(GapRecord { asked, reason }),
    }
}

/// The scripted tokens of the three-turn case of `plain_replies`.
fn plain_tokens() -> Vec<Vec<TokenEntry>> {
    vec![
        vec![
            generated(5),
            recalled(17, RecallKind::ExactPrefix, 0xa1),
            gap(18, RecallKind::DagPath, GapReason::Empty),
        ],
        vec![
            gap(999, RecallKind::ExactPrefix, GapReason::Rejected),
            recalled(3, RecallKind::HeldBridged, 0xb2),
        ],
        vec![generated(1)],
    ]
}

/// A hand-built model that notes, inside `complete`, the tokens it is
/// scripted to have emitted with each reply, as a real port will.
struct TokenProtocol {
    inner: Protocol,
    tokens: VecDeque<Vec<TokenEntry>>,
    recorded: Vec<bool>,
}

impl ModelPort for TokenProtocol {
    fn identity(&self) -> Digest32 {
        self.inner.identity()
    }

    fn context_window(&self) -> Option<u32> {
        self.inner.context_window()
    }

    fn complete(&mut self, req: &ModelRequest, wall: u64) -> Result<ModelReply, ModelError> {
        let reply = self.inner.complete(req, wall)?;
        let tokens = self.tokens.pop_front().expect("no scripted tokens left");
        self.recorded.push(note_tokens(&tokens).unwrap());
        Ok(reply)
    }
}

struct TokenRun {
    run: LoopRun,
    plan: Digest32,
    head: Digest32,
    trace: Trace,
    recorded: Vec<bool>,
    _store: DirStore,
    _work: PathBuf,
}

/// `run_at` with a model that notes tokens. `vocab` `Some` attaches the file
/// with tokens, `None` attaches it plain, and the model notes them anyway.
fn run_tokens_at(
    dir: &TempDir,
    path: &Path,
    held: Digest32,
    vocab: Option<Vocab>,
    replies: Vec<ModelReply>,
    tokens: Vec<Vec<TokenEntry>>,
) -> TokenRun {
    let process_calls = replies
        .iter()
        .flat_map(|reply| &reply.calls)
        .filter(|call| call.call.name.as_slice() != b"finish")
        .count() as u32;
    let loop_plan = plan(replies.len() as u32, process_calls);
    run_tokens_plan(dir, path, held, vocab, loop_plan, replies, tokens)
}

fn run_tokens_plan(
    dir: &TempDir,
    path: &Path,
    held: Digest32,
    vocab: Option<Vocab>,
    plan: LoopPlan,
    replies: Vec<ModelReply>,
    tokens: Vec<Vec<TokenEntry>>,
) -> TokenRun {
    let work = dir.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let mut store = DirStore::open(dir.path().join("store")).unwrap();
    let engine = Engine::with_executor(
        ProcessExecutor::new(ProcessConfig {
            working_dir: work.clone(),
            env: Vec::new(),
            max_output_bytes: 1 << 20,
        })
        .unwrap(),
    );
    let plan_digest = sha(&plan.encode());
    let mut model = TokenProtocol {
        inner: Protocol::new(replies),
        tokens: tokens.into(),
        recorded: Vec::new(),
    };
    let mut clock = Still;
    let work_run = || {
        let mut tools = EnginePort::new(&engine);
        run_loop(&plan, &mut model, &mut tools, &mut clock, &mut store)
    };
    let (run, head) = match vocab {
        Some(vocab) => attached_with_tokens(path, held, plan_digest, vocab, work_run),
        None => attached(path, held, plan_digest, work_run),
    }
    .unwrap_or_else(|e| panic!("the trace was refused: {e}"));
    let run = run.unwrap_or_else(|e| panic!("the run aborted: {e}"));
    let trace = read_verified(path, head).unwrap();
    TokenRun {
        run,
        plan: plan_digest,
        head,
        trace,
        recorded: model.recorded,
        _store: store,
        _work: work,
    }
}

fn token_header(vocab: Vocab) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(TRACE_MAGIC);
    out.extend_from_slice(&TRACE_VERSION_TOKENS.to_le_bytes());
    out.extend_from_slice(&vocab.encode());
    out
}

fn frame(body: &[u8]) -> (Vec<u8>, Digest32) {
    let digest = sha(body);
    let mut out = Vec::new();
    out.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&digest.0);
    (out, digest)
}

fn forged_step(prev: Digest32, tokens: Option<Vec<TokenEntry>>) -> TraceStep {
    TraceStep {
        prev,
        seq: 0,
        plan: rec(5),
        tool_call: rec(1),
        arguments: rec(2),
        outcome: OutcomeClass::Finished,
        output: None,
        receipt: rec(3),
        regulator: None,
        tokens,
    }
}

/// A token file of one hand-made body, with a valid frame digest and a first
/// `prev` that is the header's hash, so that only the reader's own rules can
/// refuse it. `patch` edits the body before it is sealed.
fn forged_token_file(
    vocab: Vocab,
    tokens: Option<Vec<TokenEntry>>,
    patch: impl FnOnce(&mut Vec<u8>),
) -> (Vec<u8>, Digest32) {
    let header = token_header(vocab);
    let mut body = forged_step(sha(&header), tokens).encode();
    patch(&mut body);
    let (frame, digest) = frame(&body);
    let mut file = header;
    file.extend_from_slice(&frame);
    (file, digest)
}

fn refusal(result: Result<Trace, OmError>) -> String {
    let OmError::Refused(text) = result.unwrap_err() else {
        panic!("not a refusal");
    };
    text
}

fn refused_text<T>(result: Result<T, OmError>) -> String {
    match result {
        Err(OmError::Refused(text)) => text,
        Err(other) => panic!("not a refusal: {other}"),
        Ok(_) => panic!("not refused"),
    }
}

#[test]
fn a_recorded_process_run_carries_tokens_end_to_end() {
    let dir = TempDir::new("tokens-e2e");
    let path = dir.path().join("trace");
    let mut replies = plain_replies();
    // The middle turn dispatches two process calls: the first step of a turn
    // holds its tokens, the second an empty record.
    replies[1] = ModelReply {
        calls: vec![
            call("call-shell-not-in-trace", "shell", "script", "exit 1"),
            call("call-echo-not-in-trace", "echo", "text", "beta"),
        ],
        ..replies[1].clone()
    };
    let run = run_tokens_at(
        &dir,
        &path,
        Digest32::ZERO,
        Some(vocab()),
        replies,
        plain_tokens(),
    );
    assert_eq!(run.run.outcome, LoopOutcome::Finished);
    assert_eq!(run.recorded, vec![true, true, true]);

    let trace = &run.trace;
    assert_eq!(trace.vocab(), Some(vocab()));
    assert_eq!(trace.len(), 4);
    assert_eq!(trace.head(), run.head);
    assert_eq!(trace.plan(), Some(run.plan));
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.starts_with(&token_header(vocab())));

    // The tokens are on the steps they were emitted for, in order.
    let scripted = plain_tokens();
    let steps = trace.steps();
    assert_eq!(steps[0].tokens().unwrap(), &scripted[0][..]);
    assert_eq!(steps[1].tokens().unwrap(), &scripted[1][..]);
    assert_eq!(steps[2].tokens().unwrap(), &[][..]);
    assert_eq!(steps[3].tokens().unwrap(), &scripted[2][..]);

    // The rest of the step is what a tokenless trace holds for the same run.
    assert_eq!(steps[0].tool_call(), sha(b"echo"));
    assert_eq!(steps[1].tool_call(), sha(b"shell"));
    assert_eq!(steps[2].tool_call(), sha(b"echo"));
    assert_eq!(steps[3].tool_call(), sha(b"finish"));
    assert_eq!(steps[1].outcome(), OutcomeClass::Ran(Ended::Exited(1)));
    assert_eq!(steps[1].receipt(), steps[2].receipt());
    assert_ne!(steps[0].receipt(), steps[1].receipt());

    // The chain starts at the hash of the header and every digest is the hash
    // of the step's bytes.
    assert_eq!(steps[0].prev(), sha(&token_header(vocab())));
    let mut previous = steps[0].prev();
    for (i, step) in steps.iter().enumerate() {
        assert_eq!(step.seq(), i as u64);
        assert_eq!(step.prev(), previous);
        assert_eq!(step.digest(), sha(&step.body().encode()));
        previous = step.digest();
    }

    // The gap records are the two misses, with the step each is on.
    assert_eq!(
        trace.gaps(),
        vec![
            GapAt {
                step: steps[0].digest(),
                position: 2,
                record: GapRecord {
                    asked: RecallKind::DagPath,
                    reason: GapReason::Empty
                },
            },
            GapAt {
                step: steps[1].digest(),
                position: 0,
                record: GapRecord {
                    asked: RecallKind::ExactPrefix,
                    reason: GapReason::Rejected
                },
            },
        ]
    );
    let all: Vec<&TokenEntry> = steps.iter().flat_map(|s| s.tokens().unwrap()).collect();
    assert_eq!(all.len(), 6);
    let recalls = all
        .iter()
        .filter(|t| matches!(t.source, TokenSource::Recalled { .. }))
        .count();
    assert_eq!(recalls, 2);

    // No prompt text is in the file.
    for secret in [SYSTEM, TASK, CLAIM, MARK] {
        assert!(
            !bytes
                .windows(secret.len())
                .any(|window| window == secret.as_bytes()),
            "{secret} is in the trace file"
        );
    }
    assert_eq!(read_verified(&path, run.head).unwrap(), run.trace);
}

#[test]
fn a_resumed_token_run_appends_and_keeps_the_vocabulary() {
    let dir = TempDir::new("tokens-resume");
    let path = dir.path().join("trace");
    let first = run_tokens_at(
        &dir,
        &path,
        Digest32::ZERO,
        Some(vocab()),
        vec![
            calling("call-echo-not-in-trace", "echo", "text", "one"),
            finish_reply(),
        ],
        vec![vec![generated(1), generated(2)], vec![generated(3)]],
    );
    let prefix = std::fs::read(&path).unwrap();
    let second = run_tokens_at(
        &dir,
        &path,
        first.head,
        Some(vocab()),
        vec![
            calling("call-echo-not-in-trace", "echo", "text", "two"),
            finish_reply(),
        ],
        vec![vec![generated(4)], vec![generated(5), generated(6)]],
    );
    assert!(std::fs::read(&path).unwrap().starts_with(&prefix));
    assert_eq!(second.trace.len(), 4);
    assert_eq!(second.trace.steps()[2].prev(), first.head);
    assert_eq!(second.trace.vocab(), Some(vocab()));
    assert_eq!(
        second.trace.steps()[3].tokens().unwrap(),
        &[generated(5), generated(6)][..]
    );
}

/// The version 2 step layout of packet G-2, written out field by field from
/// its documentation and not from the encoder under test.
fn version_2_bytes(step: &om_harness::trace::Step) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"om-trace-step");
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&step.prev().0);
    out.extend_from_slice(&step.seq().to_le_bytes());
    out.extend_from_slice(&step.plan().0);
    out.extend_from_slice(&step.tool_call().0);
    out.extend_from_slice(&step.arguments().0);
    match step.outcome() {
        OutcomeClass::Refused => out.push(0x01),
        OutcomeClass::Gated(_) => panic!("the case has no gated call"),
        OutcomeClass::Ran(ended) => {
            out.push(0x03);
            match ended {
                Ended::Exited(code) => {
                    out.push(0x01);
                    out.extend_from_slice(&code.to_le_bytes());
                }
                other => panic!("the case does not end as {other:?}"),
            }
        }
        OutcomeClass::ExecutorFailed => out.push(0x04),
        OutcomeClass::Finished => out.push(0x05),
        OutcomeClass::Answered => panic!("a tokenless trace has no answered step"),
        OutcomeClass::Recalled => panic!("the case has no recall"),
    }
    match step.output() {
        None => out.push(0x01),
        Some(output) => {
            out.push(0x02);
            out.extend_from_slice(&output.0);
        }
    }
    out.extend_from_slice(&step.receipt().0);
    match step.regulator() {
        None => out.push(0x01),
        Some(head) => {
            out.push(0x02);
            out.extend_from_slice(&head.0);
        }
    }
    out
}

#[test]
fn a_run_that_records_no_tokens_keeps_every_digest_it_had_before() {
    // Plain: a model that notes tokens into a trace that records none.
    let dir = TempDir::new("tokens-none");
    let path = dir.path().join("trace");
    let run = run_tokens_at(
        &dir,
        &path,
        Digest32::ZERO,
        None,
        plain_replies(),
        plain_tokens(),
    );
    assert_eq!(run.recorded, vec![false, false, false]);
    assert_eq!(run.trace.vocab(), None);
    // Every step is the version 2 bytes of packet G-2, its digest the hash of
    // those bytes, and the first `prev` is zero: the digests are the ones the
    // recorder wrote before packet A-0.
    let mut previous = Digest32::ZERO;
    for step in run.trace.steps() {
        assert_eq!(step.tokens(), None);
        let old = version_2_bytes(step);
        assert_eq!(step.body().encode(), old);
        assert_eq!(step.digest(), sha(&old));
        assert_eq!(step.prev(), previous);
        previous = step.digest();
    }
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes[TRACE_MAGIC.len()..][..2], TRACE_VERSION.to_le_bytes());
    assert_eq!(
        bytes.len(),
        TRACE_MAGIC.len()
            + 2
            + run
                .trace
                .steps()
                .iter()
                .map(|s| 4 + s.body().encode().len() + 32)
                .sum::<usize>()
    );
    assert!(run.trace.gaps().is_empty());

    // A model that notes nothing leaves the same shape of file.
    let driven = drive("tokens-none-plain", plain_replies());
    assert_eq!(std::fs::read(&driven.path).unwrap().len(), bytes.len());
    assert_eq!(driven.trace.len(), run.trace.len());

    // Recording tokens changes every step digest of the same run.
    let dir2 = TempDir::new("tokens-some");
    let with = run_tokens_at(
        &dir2,
        &dir2.path().join("trace"),
        Digest32::ZERO,
        Some(vocab()),
        plain_replies(),
        plain_tokens(),
    );
    for (before, after) in run.trace.steps().iter().zip(with.trace.steps()) {
        assert_ne!(before.digest(), after.digest());
    }
}

#[test]
fn a_token_id_not_below_the_vocabulary_size_is_refused_when_noted_and_when_read() {
    let dir = TempDir::new("tokens-bound");
    let path = dir.path().join("trace");
    let (noted, head) = attached_with_tokens(&path, Digest32::ZERO, rec(5), vocab(), || {
        let ok = note_tokens(&[]);
        let bad = note_tokens(&[generated(0), generated(VOCAB_SIZE)]);
        let zero = note_tokens(&[recalled(1, RecallKind::DagPath, 0)]);
        (ok, bad, zero)
    })
    .unwrap();
    assert_eq!(head, Digest32::ZERO);
    assert!(noted.0.unwrap());
    let text = refused_text(noted.1);
    assert!(
        text.contains("not below the vocabulary size")
            && text.contains("position=1, id=1000, vocab_size=1000"),
        "{text}"
    );
    let text = refused_text(noted.2);
    assert!(text.contains("names no record"), "{text}");

    // A file whose frame digest is right and whose chain is right, but whose
    // step holds an id at the bound, is refused by the reader at step 0.
    let (inside, head) = forged_token_file(vocab(), Some(vec![generated(VOCAB_SIZE - 1)]), |_| {});
    let trace = decode_verified(&inside, head).unwrap();
    assert_eq!(trace.steps()[0].tokens().unwrap()[0].id, VOCAB_SIZE - 1);
    let (outside, head) = forged_token_file(vocab(), Some(vec![generated(VOCAB_SIZE)]), |_| {});
    let text = refusal(decode_verified(&outside, head));
    assert!(
        text.contains("step=0,")
            && text.contains("not below the vocabulary size")
            && text.contains("id=1000, vocab_size=1000"),
        "{text}"
    );
    // The bound is the header's, so it cannot be widened without breaking the
    // chain that starts at the header's hash.
    let wide = Vocab::new(vocab().digest, VOCAB_SIZE + 1).unwrap();
    let mut widened = outside.clone();
    widened[TRACE_MAGIC.len() + 2 + 32..][..4].copy_from_slice(&wide.size.to_le_bytes());
    let text = refusal(decode_verified(&widened, head));
    assert!(text.contains("does not link"), "{text}");
}

#[test]
fn a_gap_without_a_reason_in_a_trace_file_is_refused() {
    let tokens = Some(vec![
        generated(1),
        gap(2, RecallKind::DagPath, GapReason::Empty),
    ]);
    let (good, head) = forged_token_file(vocab(), tokens.clone(), |_| {});
    let trace = decode_verified(&good, head).unwrap();
    assert_eq!(trace.gaps().len(), 1);
    let (bad, head) = forged_token_file(vocab(), tokens, |body| {
        let last = body.len() - 1;
        assert_eq!(body[last], 0x01);
        body[last] = 0x00;
    });
    let text = refusal(decode_verified(&bad, head));
    assert!(
        text.contains("step=0,") && text.contains("a gap record names no reason"),
        "{text}"
    );
}

#[test]
fn old_and_new_trace_versions_are_read_and_refused_by_name() {
    // Version 1 file, version 2 steps: reads as before, no tokens, no
    // vocabulary.
    let driven = drive("tokens-old", plain_replies());
    assert_eq!(driven.trace.vocab(), None);
    assert!(driven.trace.steps().iter().all(|s| s.tokens().is_none()));
    assert!(driven.trace.gaps().is_empty());

    // A version 1 file holding a step with tokens is refused by name.
    let step = forged_step(Digest32::ZERO, Some(vec![generated(1)])).encode();
    let (frame_bytes, head) = frame(&step);
    let mut v1_with_tokens = Vec::new();
    v1_with_tokens.extend_from_slice(TRACE_MAGIC);
    v1_with_tokens.extend_from_slice(&TRACE_VERSION.to_le_bytes());
    v1_with_tokens.extend_from_slice(&frame_bytes);
    let text = refusal(decode_verified(&v1_with_tokens, head));
    assert!(
        text.contains("step=0,") && text.contains("with the vocabulary its trace binds"),
        "{text}"
    );

    // A version 2 file holding a step with no token record is refused.
    let header = token_header(vocab());
    let step = forged_step(sha(&header), None).encode();
    let (frame_bytes, head) = frame(&step);
    let mut v2_without = header;
    v2_without.extend_from_slice(&frame_bytes);
    let text = refusal(decode_verified(&v2_without, head));
    assert!(
        text.contains("step=0,") && text.contains("holds no token record"),
        "{text}"
    );

    // A file of a version this build does not know.
    let mut v3 = token_header(vocab());
    v3[TRACE_MAGIC.len()..][..2].copy_from_slice(&3u16.to_le_bytes());
    let text = refusal(decode_verified(&v3, Digest32::ZERO));
    assert!(
        text.contains("version=3") && text.contains("supported=1,2"),
        "{text}"
    );
    // A version 2 header cut inside the vocabulary binding.
    let cut = token_header(vocab());
    let text = refusal(decode_verified(&cut[..cut.len() - 1], Digest32::ZERO));
    assert!(text.contains("field=vocabulary"), "{text}");
    // A version 2 header that binds an all-zero vocabulary digest.
    let mut zero = token_header(vocab());
    zero[TRACE_MAGIC.len() + 2..][..32].fill(0);
    let text = refusal(decode_verified(&zero, Digest32::ZERO));
    assert!(text.contains("all zero"), "{text}");
    // An empty version 2 file reads, with its vocabulary and no steps.
    let empty = decode_verified(&token_header(vocab()), Digest32::ZERO).unwrap();
    assert_eq!(empty.vocab(), Some(vocab()));
    assert!(empty.is_empty());

    // Attaching: a plain attach of a token file, a token attach of a plain
    // file, and a token attach under another vocabulary are each refused.
    let dir = TempDir::new("tokens-attach");
    let token_path = dir.path().join("token-trace");
    let (_, head) =
        attached_with_tokens(&token_path, Digest32::ZERO, rec(5), vocab(), || ()).unwrap();
    assert_eq!(head, Digest32::ZERO);
    let text = refused_text(attached(&token_path, head, rec(5), || {
        panic!("must not run")
    }));
    assert!(
        text.contains("records tokens and is attached without a vocabulary"),
        "{text}"
    );
    let other = Vocab::new(rec(77), VOCAB_SIZE).unwrap();
    let text = refused_text(attached_with_tokens(
        &token_path,
        head,
        rec(5),
        other,
        || panic!("must not run"),
    ));
    assert!(text.contains("binds another vocabulary"), "{text}");
    let text = refused_text(attached_with_tokens(
        &driven.path,
        driven.head,
        driven.plan,
        vocab(),
        || panic!("must not run"),
    ));
    assert!(
        text.contains("records no tokens and cannot be given any"),
        "{text}"
    );
}

#[test]
fn an_edited_vocabulary_binding_breaks_the_chain() {
    let dir = TempDir::new("tokens-rebind");
    let path = dir.path().join("trace");
    let run = run_tokens_at(
        &dir,
        &path,
        Digest32::ZERO,
        Some(vocab()),
        plain_replies(),
        plain_tokens(),
    );
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(decode_verified(&bytes, run.head).unwrap(), run.trace);
    for at in [TRACE_MAGIC.len() + 2, TRACE_MAGIC.len() + 2 + 32] {
        let mut edited = bytes.clone();
        edited[at] ^= 1;
        let text = refusal(decode_verified(&edited, run.head));
        assert!(
            text.contains("step=0,") && text.contains("does not link"),
            "at={at}: {text}"
        );
    }
}

#[test]
fn tokens_noted_after_the_last_step_end_the_attachment_in_a_refusal() {
    let dir = TempDir::new("tokens-left");
    let path = dir.path().join("trace");
    let text = refused_text(attached_with_tokens(
        &path,
        Digest32::ZERO,
        rec(5),
        vocab(),
        || {
            assert!(note_tokens(&[generated(1)]).unwrap());
        },
    ));
    assert!(
        text.contains("no step carries them") && text.contains("tokens=1"),
        "{text}"
    );
    // Outside any attachment nothing is kept and nothing fails.
    assert!(!note_tokens(&[generated(1)]).unwrap());
}

/// A reply that makes no tool call: an answer.
fn answer(text: &str) -> ModelReply {
    ModelReply {
        text: text.as_bytes().to_vec(),
        calls: Vec::new(),
        stop: StopReason::Stop,
        truncated: false,
        usage: Usage {
            prompt_tokens: 1,
            completion_tokens: 1,
        },
        raw: Vec::new(),
        reasoning: None,
    }
}

fn plan_with_idle_limit(replies: &[ModelReply], idle_turn_limit: u32) -> LoopPlan {
    let process_calls = replies
        .iter()
        .flat_map(|reply| &reply.calls)
        .filter(|call| call.call.name.as_slice() != b"finish")
        .count() as u32;
    let mut parts = plan(replies.len() as u32, process_calls).parts().clone();
    parts.budget.idle_turn_limit = idle_turn_limit;
    LoopPlan::new(parts).unwrap()
}

#[test]
fn a_run_whose_last_turn_has_no_tool_call_records_all_its_tokens() {
    let dir = TempDir::new("tokens-answer-last");
    let path = dir.path().join("trace");
    let replies = vec![
        calling("call-echo-not-in-trace", "echo", "text", "alpha"),
        answer("FINAL-ANSWER-NOT-IN-TRACE"),
    ];
    let loop_plan = plan_with_idle_limit(&replies, 1);
    let tokens = vec![
        vec![generated(5), recalled(17, RecallKind::ExactPrefix, 0xa1)],
        vec![
            generated(40),
            recalled(41, RecallKind::DagPath, 0xc3),
            gap(42, RecallKind::HeldBridged, GapReason::Rejected),
        ],
    ];
    let run = run_tokens_plan(
        &dir,
        &path,
        Digest32::ZERO,
        Some(vocab()),
        loop_plan,
        replies,
        tokens.clone(),
    );
    assert_eq!(run.run.outcome, LoopOutcome::IdleLimit);
    assert_eq!(run.recorded, vec![true, true]);
    let steps = run.trace.steps();
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].outcome(), OutcomeClass::Ran(Ended::Exited(0)));
    assert_eq!(steps[1].outcome(), OutcomeClass::Answered);
    assert_eq!(steps[1].tool_call(), Digest32::ZERO);
    assert_eq!(steps[1].arguments(), Digest32::ZERO);
    assert_eq!(steps[1].output(), None);
    assert_eq!(steps[0].tokens().unwrap(), &tokens[0][..]);
    assert_eq!(steps[1].tokens().unwrap(), &tokens[1][..]);
    // Its receipt is its own turn's, and its gap is counted.
    assert_ne!(steps[0].receipt(), steps[1].receipt());
    assert_eq!(run.trace.gaps().len(), 1);
    assert_eq!(run.trace.gaps()[0].step, steps[1].digest());
    assert_eq!(run.trace.gaps()[0].position, 2);
    let bytes = std::fs::read(&path).unwrap();
    assert!(!bytes
        .windows(b"FINAL-ANSWER-NOT-IN-TRACE".len())
        .any(|w| w == b"FINAL-ANSWER-NOT-IN-TRACE"));
    assert_eq!(read_verified(&path, run.head).unwrap(), run.trace);

    // The same run recorded without tokens writes no step for the answer
    // turn, as before.
    let dir2 = TempDir::new("tokens-answer-last-plain");
    let replies = vec![
        calling("call-echo-not-in-trace", "echo", "text", "alpha"),
        answer("FINAL-ANSWER-NOT-IN-TRACE"),
    ];
    let loop_plan = plan_with_idle_limit(&replies, 1);
    let plain = run_tokens_plan(
        &dir2,
        &dir2.path().join("trace"),
        Digest32::ZERO,
        None,
        loop_plan,
        replies,
        tokens,
    );
    assert_eq!(plain.trace.len(), 1);
}

#[test]
fn a_middle_turn_with_no_tool_call_keeps_its_own_tokens() {
    let dir = TempDir::new("tokens-answer-middle");
    let path = dir.path().join("trace");
    let replies = vec![
        calling("call-echo-not-in-trace", "echo", "text", "alpha"),
        answer("MIDDLE-NOT-IN-TRACE"),
        finish_reply(),
    ];
    let loop_plan = plan_with_idle_limit(&replies, 2);
    let tokens = vec![
        vec![generated(1), generated(2)],
        vec![gap(3, RecallKind::DagPath, GapReason::Empty)],
        vec![generated(4)],
    ];
    let run = run_tokens_plan(
        &dir,
        &path,
        Digest32::ZERO,
        Some(vocab()),
        loop_plan,
        replies,
        tokens.clone(),
    );
    assert_eq!(run.run.outcome, LoopOutcome::Finished);
    let steps = run.trace.steps();
    assert_eq!(steps.len(), 3);
    let classes: Vec<OutcomeClass> = steps.iter().map(|s| s.outcome()).collect();
    assert_eq!(
        classes,
        vec![
            OutcomeClass::Ran(Ended::Exited(0)),
            OutcomeClass::Answered,
            OutcomeClass::Finished
        ]
    );
    // Each turn's tokens are on that turn's step, under that turn's receipt.
    for (step, expected) in steps.iter().zip(&tokens) {
        assert_eq!(step.tokens().unwrap(), &expected[..]);
    }
    assert_ne!(steps[0].receipt(), steps[1].receipt());
    assert_ne!(steps[1].receipt(), steps[2].receipt());
    assert_eq!(run.trace.gaps().len(), 1);
    assert_eq!(run.trace.gaps()[0].step, steps[1].digest());
}
