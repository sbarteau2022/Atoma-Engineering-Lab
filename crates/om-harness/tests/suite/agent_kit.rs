//! Kit for the loop tests.
//!
//! Two things here are hand-built and are said to be so wherever they are
//! used:
//!
//! - [`HandBuilt`] is a **hand-built protocol case**: typed replies written in
//!   the test and handed to the loop in order. It is not a model, nothing in
//!   these tests calls what it says a model's answer, and it exists to drive
//!   the loop's state machine through cases (a budget stop, a refusal) that a
//!   real endpoint would reach only by luck. The loop against a real endpoint
//!   is the `#[ignore]`d test in `om-harness-model`.
//! - [`HandBuiltTools`] is the same for the tool port: typed answers for the
//!   capability-accounting cases. Real tool execution is tested through the
//!   real process executor here and through the real MCP server in
//!   `om-harness-model`.
//!
//! Provenance: written in this repository (first added in commit 5a99349,
//! 2026-12-13, "Add the agent loop to om-harness with typed loop records in
//! om-ir").

use super::common::{executor, store, TempDir};
use om_harness::ir::harness::{
    Budget, Capability, CapabilitySet, Command, Digest32, Ended, RefusalKind, ToolCall,
};
use om_harness::ir::harness_loop::{
    ArgFault, ArgValue, CallArgs, CallRef, Confinement, LoopBudget, LoopPlan, LoopPlanParts,
    LoopTexts, ModelReply, ModelRequest, NativeCall, ParamDecl, ParamType, ProcessTool,
    RetryPolicy, Sampling, StopReason, TokenCeiling, ToolDecl, ToolOffer, ToolTarget, Usage,
};
use om_harness::{
    replay_loop, run_loop, DirStore, Dispatched, Engine, EnginePort, Execution, LoopRun,
    ModelError, ModelPort, Reading, RunControl, ToolPort,
};
use om_harness::{CallLimits, Executor};
use std::collections::{BTreeMap, VecDeque};

// ------------------------------------------------------- the hand-built model

/// A hand-built protocol case: the replies are typed values written in the
/// test, served in order. Asked for more than it has, it panics, so a loop
/// that calls the model when it should have stopped fails loudly.
pub struct HandBuilt {
    pub identity: Digest32,
    pub window: Option<u32>,
    pub script: VecDeque<Result<ModelReply, ModelError>>,
    pub requests: Vec<ModelRequest>,
    pub walls: Vec<u64>,
}

impl HandBuilt {
    pub fn new(script: Vec<Result<ModelReply, ModelError>>) -> HandBuilt {
        HandBuilt {
            identity: Digest32([7; 32]),
            window: Some(100_000),
            script: script.into(),
            requests: Vec::new(),
            walls: Vec::new(),
        }
    }

    pub fn replies(replies: Vec<ModelReply>) -> HandBuilt {
        HandBuilt::new(replies.into_iter().map(Ok).collect())
    }

    /// The text of the tool result for call `id` in the last request.
    pub fn shown(&self, id: &str) -> String {
        let last = self.requests.last().expect("no request was made");
        for message in last.messages.iter().rev() {
            if let om_harness::ir::harness_loop::Message::ToolResult { call_id, text } = message {
                if call_id == id.as_bytes() {
                    return String::from_utf8(text.clone()).unwrap();
                }
            }
        }
        panic!("no tool result for call {id} in the last request");
    }
}

impl ModelPort for HandBuilt {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn context_window(&self) -> Option<u32> {
        self.window
    }

    fn complete(
        &mut self,
        request: &ModelRequest,
        wall_millis: u64,
    ) -> Result<ModelReply, ModelError> {
        self.requests.push(request.clone());
        self.walls.push(wall_millis);
        self.script
            .pop_front()
            .expect("the hand-built case has no reply left: the loop asked the model again")
    }
}

// ----------------------------------------------------------- the run control

/// A clock the test sets. Each read advances by `step` unless `at` gives the
/// reading by its number (the last value repeats).
pub struct Clock {
    pub now: u64,
    pub step: u64,
    pub at: Vec<u64>,
    pub cancel_from_read: Option<usize>,
    pub reads: usize,
    pub pauses: Vec<u64>,
}

impl Clock {
    pub fn ticking(step: u64) -> Clock {
        Clock {
            now: 0,
            step,
            at: Vec::new(),
            cancel_from_read: None,
            reads: 0,
            pauses: Vec::new(),
        }
    }

    pub fn at(readings: &[u64]) -> Clock {
        let mut c = Clock::ticking(0);
        c.at = readings.to_vec();
        c
    }
}

impl RunControl for Clock {
    fn read(&mut self) -> Reading {
        self.reads += 1;
        let elapsed = if self.at.is_empty() {
            self.now += self.step;
            self.now
        } else {
            self.at[(self.reads - 1).min(self.at.len() - 1)]
        };
        Reading {
            elapsed_millis: elapsed,
            cancelled: self.cancel_from_read.is_some_and(|n| self.reads >= n),
        }
    }

    fn pause(&mut self, millis: u64) {
        self.pauses.push(millis);
    }
}

// ------------------------------------------------------------------- replies

pub fn usage(prompt: u32, completion: u32) -> Usage {
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
    }
}

pub fn reply(text: &str, calls: Vec<NativeCall>, stop: StopReason, u: Usage) -> ModelReply {
    ModelReply {
        text: text.as_bytes().to_vec(),
        calls,
        stop,
        truncated: stop == StopReason::Length,
        usage: u,
        raw: Vec::new(),
        reasoning: None,
    }
}

/// A reply that only talks.
pub fn say(text: &str) -> ModelReply {
    reply(text, Vec::new(), StopReason::Stop, usage(10, 5))
}

/// A reply that calls.
pub fn calling(calls: Vec<NativeCall>) -> ModelReply {
    reply("", calls, StopReason::ToolCalls, usage(10, 5))
}

/// A reply with these token counts.
pub fn calling_with(calls: Vec<NativeCall>, u: Usage) -> ModelReply {
    reply("", calls, StopReason::ToolCalls, u)
}

/// A call whose arguments are a strict JSON object of these members. The
/// members are written in name order, compact, as a tool server is sent them.
pub fn native(id: &str, name: &str, members: &[(&str, ArgValue)]) -> NativeCall {
    let mut values: Vec<(Vec<u8>, ArgValue)> = members
        .iter()
        .map(|(n, v)| (n.as_bytes().to_vec(), v.clone()))
        .collect();
    values.sort_by(|a, b| a.0.cmp(&b.0));
    let mut forward = String::from("{");
    for (i, (n, v)) in values.iter().enumerate() {
        if i > 0 {
            forward.push(',');
        }
        forward.push_str(&format!("\"{}\":", String::from_utf8_lossy(n)));
        match v {
            ArgValue::Str(s) => forward.push_str(&format!("\"{}\"", String::from_utf8_lossy(s))),
            ArgValue::Int(n) => forward.push_str(&n.to_string()),
            ArgValue::Bool(b) => forward.push_str(&b.to_string()),
            ArgValue::Null => forward.push_str("null"),
            ArgValue::Other(_) => forward.push_str("1.5"),
            ArgValue::Num(text) => forward.push_str(&String::from_utf8_lossy(text)),
            ArgValue::List(_) | ArgValue::Map(_) => {
                panic!("native() writes scalar members only; a list or map member needs its own forward bytes")
            }
        }
    }
    forward.push('}');
    NativeCall {
        call: CallRef {
            id: id.as_bytes().to_vec(),
            name: name.as_bytes().to_vec(),
            raw_arguments: forward.clone().into_bytes(),
        },
        args: CallArgs::Parsed {
            values,
            forward: forward.into_bytes(),
        },
    }
}

pub fn s(text: &str) -> ArgValue {
    ArgValue::Str(text.as_bytes().to_vec())
}

/// A call whose arguments the edge could not read.
pub fn broken(id: &str, name: &str, raw: &str, fault: ArgFault) -> NativeCall {
    NativeCall {
        call: CallRef {
            id: id.as_bytes().to_vec(),
            name: name.as_bytes().to_vec(),
            raw_arguments: raw.as_bytes().to_vec(),
        },
        args: CallArgs::Malformed(fault),
    }
}

pub fn finish(id: &str, summary: &str) -> NativeCall {
    native(id, "finish", &[("summary", s(summary))])
}

pub fn finish_reply() -> ModelReply {
    calling(vec![native("fin", "finish", &[])])
}

pub fn echo(id: &str, text: &str) -> NativeCall {
    native(id, "echo", &[("text", s(text))])
}

/// `/bin/sh -c <script>`, in the rig's working directory.
pub fn shell(id: &str, script: &str) -> NativeCall {
    native(id, "shell", &[("script", s(script))])
}

// ---------------------------------------------------------------------- plan

pub fn param(name: &str, ty: ParamType, required: bool) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: format!("the {name}").into_bytes(),
        required,
        default: None,
        format: None,
    }
}

pub fn offer(name: &str, params: Vec<ParamDecl>) -> ToolOffer {
    ToolOffer {
        name: name.as_bytes().to_vec(),
        description: format!("the {name} tool").into_bytes(),
        params,
    }
}

pub fn decl(name: &str, params: Vec<ParamDecl>, target: ToolTarget) -> ToolDecl {
    ToolDecl {
        offer: ToolOffer {
            name: name.as_bytes().to_vec(),
            description: format!("the {name} tool").into_bytes(),
            params,
        },
        target,
    }
}

fn process(
    program: &str,
    fixed: &[&str],
    confinement: Confinement,
    max_calls: u32,
    wall: u64,
) -> ToolTarget {
    ToolTarget::Process(ProcessTool {
        program: program.as_bytes().to_vec(),
        fixed_args: fixed.iter().map(|a| a.as_bytes().to_vec()).collect(),
        confinement,
        max_calls,
        wall_millis: wall,
        max_output_bytes: 4096,
    })
}

/// finish, echo, shell, guarded, counter.
pub fn tools() -> Vec<ToolDecl> {
    vec![
        ToolDecl {
            offer: offer(
                "finish",
                vec![param("summary", ParamType::Str { max_bytes: 1000 }, false)],
            ),
            target: ToolTarget::Finish,
        },
        ToolDecl {
            offer: offer(
                "echo",
                vec![param("text", ParamType::Str { max_bytes: 200 }, true)],
            ),
            target: process("/bin/echo", &[], Confinement::Unconfined, 100, 20_000),
        },
        ToolDecl {
            offer: offer(
                "shell",
                vec![param("script", ParamType::Str { max_bytes: 1000 }, true)],
            ),
            target: process("/bin/sh", &["-c"], Confinement::Unconfined, 100, 20_000),
        },
        ToolDecl {
            offer: offer(
                "guarded",
                vec![param("text", ParamType::Str { max_bytes: 200 }, true)],
            ),
            target: process(
                "/bin/echo",
                &[],
                Confinement::DenyArguments(vec![b"forbidden".to_vec()]),
                100,
                20_000,
            ),
        },
        ToolDecl {
            offer: offer(
                "counter",
                vec![
                    param("flag", ParamType::Bool, true),
                    param("n", ParamType::Int { lo: 0, hi: 100 }, true),
                ],
            ),
            target: process("/bin/echo", &[], Confinement::Unconfined, 100, 20_000),
        },
    ]
}

pub fn parts() -> LoopPlanParts {
    LoopPlanParts {
        system: b"You are a worker.".to_vec(),
        task: b"Do the task.".to_vec(),
        tools: tools(),
        sampling: Sampling {
            temperature_milli: 200,
            top_p_milli: 950,
            max_output_tokens: 256,
            seed: None,
        },
        budget: LoopBudget {
            max_turns: 20,
            max_tool_calls: 50,
            tokens: TokenCeiling::Unlimited,
            wall_millis: 60_000,
            warn_remaining_millis: 10_000,
            summary_max_tokens: 64,
            idle_turn_limit: 3,
            repeat_limit: 3,
            model_call_wall_millis: 5_000,
            window_stop_permille: 900,
        },
        retry: RetryPolicy {
            max_attempts: 4,
            first_wait_millis: 100,
            max_wait_millis: 300,
        },
        texts: LoopTexts {
            time_warning: b"Time is nearly up.".to_vec(),
            time_up: b"Time is up. Summarise.".to_vec(),
            idle_continue: b"No call was made. Continue or finish.".to_vec(),
            repeat_warning: b"You repeated yourself.".to_vec(),
            truncated: b"Your reply was cut off.".to_vec(),
        },
        notices: Vec::new(),
        result_clip_bytes: 4096,
        capabilities: CapabilitySet::empty(),
        archive: None,
        verifier: None,
        policy: Default::default(),
    }
}

pub fn plan(p: LoopPlanParts) -> LoopPlan {
    LoopPlan::new(p).unwrap()
}

// ----------------------------------------------------------------------- rig

/// A temporary directory, a store in it and an engine whose process executor
/// runs there.
pub struct Rig {
    pub dir: TempDir,
    pub store: DirStore,
    pub engine: Engine,
}

impl Rig {
    pub fn new(tag: &str) -> Rig {
        let dir = TempDir::new(tag);
        let work = dir.path().join("work");
        std::fs::create_dir_all(&work).unwrap();
        let store = store(dir.path(), "loop");
        let engine = Engine::with_executor(executor(&work));
        Rig { dir, store, engine }
    }

    pub fn work(&self) -> std::path::PathBuf {
        self.dir.path().join("work")
    }

    pub fn marker(&self, name: &str) -> bool {
        self.work().join(name).exists()
    }

    pub fn run(&mut self, plan: &LoopPlan, model: &mut HandBuilt, clock: &mut Clock) -> LoopRun {
        let mut tools = EnginePort::new(&self.engine);
        run_loop(plan, model, &mut tools, clock, &mut self.store).unwrap()
    }
}

pub fn replays(rig: &mut Rig, plan: &LoopPlan, run: &LoopRun) {
    let again = replay_loop(plan, &run.log, &rig.store)
        .unwrap_or_else(|e| panic!("the run does not replay: {e}"));
    assert_eq!(again.log.encode(), run.log.encode());
    assert_eq!(again.log.head(), run.log.head());
}

/// The names and the bytes of the files in the rig's store.
pub fn stored(rig: &Rig) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(rig.dir.path().join("store-loop"))
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            let name = entry.file_name().into_string().unwrap();
            (name, std::fs::read(entry.path()).unwrap())
        })
        .collect()
}

/// The kinds of bytes the loop stores and replay does not miss: none. The
/// record also names digests of texts the loop never stores (a call's id,
/// name and arguments, and what the model was shown), so a file that some
/// other writer left under one of them is not missed either.
pub const NOT_MISSED: [&str; 0] = [];

/// HAR-2: each file of the store of a rig that made this one run is missed.
pub fn misses_every_file(rig: &Rig, plan: &LoopPlan, run: &LoopRun) {
    let passed: Vec<String> = unnoticed(rig, plan, run)
        .iter()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .collect();
    assert_eq!(passed, NOT_MISSED);
}

/// Takes each stored file away in turn and replays the run: the bytes of
/// the files replay did not miss. Every other one must be refused by its
/// digest, and no replay may put a file back or change another.
pub fn unnoticed(rig: &Rig, plan: &LoopPlan, run: &LoopRun) -> Vec<Vec<u8>> {
    let all = stored(rig);
    let mut passed = Vec::new();
    for (name, bytes) in &all {
        let path = rig.dir.path().join("store-loop").join(name);
        std::fs::remove_file(&path).unwrap();
        let answer = replay_loop(plan, &run.log, &rig.store);
        let mut left = stored(rig);
        assert!(!left.contains_key(name), "replay put {name} back");
        std::fs::write(&path, bytes).unwrap();
        left.insert(name.clone(), bytes.clone());
        assert!(left == all, "replay changed the store without {name}");
        match answer {
            Ok(_) => passed.push(bytes.clone()),
            Err(e) => {
                let e = e.to_string();
                assert!(e.contains(name) && e.contains("entry="), "{name}: {e}");
            }
        }
    }
    passed
}

// ------------------------------------------------------------- hand-built tools

/// A hand-built protocol case for the tool port: resolution and results are
/// typed values written in the test. Used for the capability accounting
/// cases; the real tool execution is in `om-harness-model`'s tests.
pub struct HandBuiltTools {
    pub resolution: Result<Digest32, RefusalKind>,
    pub answer: Result<(Ended, Vec<u8>), String>,
    pub calls: Vec<(Vec<u8>, CallLimits)>,
}

impl HandBuiltTools {
    pub fn returning(executor: Digest32, text: &str) -> HandBuiltTools {
        HandBuiltTools {
            resolution: Ok(executor),
            answer: Ok((Ended::ToolReturned, text.as_bytes().to_vec())),
            calls: Vec::new(),
        }
    }
}

impl ToolPort for HandBuiltTools {
    fn resolve_tool(&mut self, _grant: &Capability) -> Result<Digest32, RefusalKind> {
        self.resolution
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        Err(RefusalKind::ExecutorNotAttached)
    }

    fn call_tool(
        &mut self,
        _executor: Digest32,
        call: &ToolCall,
        limits: &CallLimits,
    ) -> Dispatched {
        self.calls.push((call.args.clone(), *limits));
        match &self.answer {
            Ok((ended, output)) => Dispatched::Done(Execution {
                ended: *ended,
                output: output.clone(),
            }),
            Err(why) => Dispatched::Failed(om_ir::OmError::Refused(why.clone())),
        }
    }

    fn call_process(&mut self, _command: &Command, _budget: &Budget) -> Dispatched {
        Dispatched::Failed(om_ir::OmError::Refused("no process here".to_string()))
    }
}

/// Keeps the trait in scope for `identity()` calls in tests.
pub fn identity_of(e: &dyn Executor) -> Digest32 {
    e.identity()
}
