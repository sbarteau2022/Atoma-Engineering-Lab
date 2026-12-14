//! The trace of `run_loop`, recorded through the real process executor.
//!
//! The replies are a hand-built protocol case: typed values written in the
//! test and handed to the loop in order. They are not a model's answer, and
//! nothing here is drawn from a random source. Every tool the case names is a
//! real program (`/bin/echo`, `/bin/sh`). The trace bytes come only from the
//! recorder. A looping run is one in which the loop dispatches the same
//! process tool again; a run that does not is one in which it does not.

use om_harness::trace::{
    attached, decode_verified, equal_consecutive_outcomes, outcome_digest, read_verified,
    repeated_tool_call, stopped_falling, Trace, TRACE_MAGIC,
};
use om_harness::{
    run_loop, DeliverableStore, DirStore, Engine, EnginePort, LoopRun, ModelError, ModelPort,
    ProcessConfig, ProcessExecutor, Reading, RunControl,
};
use om_ir::harness::{Digest32, Ended};
use om_ir::harness_loop::{
    ArgValue, CallArgs, CallRef, Confinement, Disposition, EntryKind, LoopBudget, LoopOutcome,
    LoopPlan, LoopPlanParts, LoopTexts, ModelReply, ModelRequest, NativeCall, ParamDecl, ParamType,
    ProcessTool, RetryPolicy, Sampling, StopReason, TokenCeiling, ToolDecl, ToolOffer, ToolTarget,
    Usage,
};
use om_ir::trace::{OutcomeClass, TraceStep};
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
        capabilities: om_ir::harness::CapabilitySet::empty(),
    })
    .unwrap_or_else(|e| panic!("the plan is not valid: {e}"))
}

struct Driven {
    _dir: TempDir,
    work: PathBuf,
    store: DirStore,
    run: LoopRun,
    head: Digest32,
    path: PathBuf,
    trace: Trace,
}

fn drive(tag: &str, replies: Vec<ModelReply>) -> Driven {
    let dir = TempDir::new(tag);
    let path = dir.path().join("trace");
    let (work, store, run, head, trace) = run_at(&dir, &path, Digest32::ZERO, replies);
    Driven {
        _dir: dir,
        work,
        store,
        run,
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
) -> (PathBuf, DirStore, LoopRun, Digest32, Trace) {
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
    let mut model = Protocol::new(replies);
    let mut clock = Still;
    let (run, head) = attached(path, held, || {
        let mut tools = EnginePort::new(&engine);
        run_loop(&plan, &mut model, &mut tools, &mut clock, &mut store)
    })
    .unwrap_or_else(|e| panic!("the trace was refused: {e}"));
    let run = run.unwrap_or_else(|e| panic!("the run aborted: {e}"));
    let trace = read_verified(path, head).unwrap();
    (work, store, run, head, trace)
}

fn class_of(disposition: &Disposition) -> OutcomeClass {
    match disposition {
        Disposition::Refused(_) => OutcomeClass::Refused,
        Disposition::Gated { kind, .. } => OutcomeClass::Gated(*kind),
        Disposition::Ran { ended, .. } => OutcomeClass::Ran(*ended),
        Disposition::ExecutorFailed { .. } => OutcomeClass::ExecutorFailed,
        Disposition::Finished { .. } => OutcomeClass::Finished,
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
    let err = attached(&cut, driven.head, || {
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
    let err = attached(&whole, driven.head, || {
        panic!("a trace that lost steps must not be appended")
    })
    .unwrap_err();
    let OmError::Refused(text) = err else {
        panic!("not a refusal");
    };
    assert!(text.contains("not the head the caller holds"), "{text}");

    let absent = driven._dir.path().join("absent");
    let err = attached(&absent, driven.head, || {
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

    let (same, head) = reforge(body);
    assert_eq!(same, bytes);
    assert_eq!(decode_verified(&same, head).unwrap(), driven.trace);

    let (unlinked, head) = reforge(TraceStep {
        prev: Digest32::ZERO,
        ..body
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
    let (work, store, run, head, trace) = run_at(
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

    let (work, store, _, head2, resumed) = run_at(
        &dir,
        &path,
        head,
        vec![
            calling("call-echo-not-in-trace", "echo", "text", "two"),
            finish_reply(),
        ],
    );
    let whole = std::fs::read(&path).unwrap();
    assert!(
        whole.starts_with(&prefix),
        "the resumed run rewrote the chain"
    );
    assert!(whole.len() > prefix.len());
    assert_eq!(resumed.len(), 4);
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
