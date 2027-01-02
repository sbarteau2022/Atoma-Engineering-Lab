//! A closed run folder made by the loop itself, for the tests of what reads
//! one: a scripted model, one `finish`, and the clock the test gives.
//!
//! Provenance: written in this repository (2027-01-02, crate audit). No source
//! file is carried; the plan follows `om-harness/tests/trace.rs`.

// Each test file uses the part it needs.
#![allow(dead_code)]

use om_harness::ir::harness::{CapabilitySet, Digest32};
use om_harness::ir::harness_loop::{
    ArgValue, CallArgs, CallRef, LoopBudget, LoopPlan, LoopPlanParts, LoopTexts, ModelReply,
    ModelRequest, NativeCall, ParamDecl, ParamType, RetryPolicy, RunPolicy, Sampling, StopReason,
    TokenCeiling, ToolDecl, ToolOffer, ToolTarget, Usage,
};
use om_harness::{
    run_loop, DirStore, Engine, EnginePort, ModelError, ModelPort, ProcessConfig, ProcessExecutor,
    Reading, RunControl,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A folder of this test's own, removed when it goes.
pub struct Temp(pub PathBuf);

impl Temp {
    pub fn new(tag: &str) -> Temp {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let at = std::env::temp_dir().join(format!("om-run-{}-{n}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&at);
        std::fs::create_dir_all(&at).unwrap();
        Temp(at)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Answers with calls of a tool that is not offered, `left` of them, and
/// `finish` after.
struct Script {
    left: u32,
}

impl ModelPort for Script {
    fn identity(&self) -> Digest32 {
        om_harness::sha256(b"scripted model")
    }

    fn context_window(&self) -> Option<u32> {
        Some(4096)
    }

    fn complete(&mut self, _: &ModelRequest, _: u64) -> Result<ModelReply, ModelError> {
        let raw = b"{\"summary\":\"done\"}".to_vec();
        let name = if self.left > 0 { "nope" } else { "finish" };
        self.left = self.left.saturating_sub(1);
        Ok(ModelReply {
            text: Vec::new(),
            calls: vec![NativeCall {
                call: CallRef {
                    id: b"c1".to_vec(),
                    name: name.as_bytes().to_vec(),
                    raw_arguments: raw.clone(),
                },
                args: CallArgs::Parsed {
                    values: vec![(b"summary".to_vec(), ArgValue::Str(b"done".to_vec()))],
                    forward: raw,
                },
            }],
            stop: StopReason::ToolCalls,
            truncated: false,
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 10,
            },
            raw: Vec::new(),
            reasoning: None,
        })
    }
}

/// The readings in turn; the last one from then on.
struct Clock<'a>(&'a [u64], usize);

impl RunControl for Clock<'_> {
    fn read(&mut self) -> Reading {
        let elapsed_millis = self.0[self.1.min(self.0.len() - 1)];
        self.1 += 1;
        Reading {
            elapsed_millis,
            cancelled: false,
        }
    }

    fn pause(&mut self, _: u64) {}
}

fn plan(sealed: bool) -> LoopPlan {
    let summary = ParamDecl {
        name: b"summary".to_vec(),
        ty: ParamType::Str { max_bytes: 64 },
        description: b"d".to_vec(),
        required: false,
        default: None,
        format: None,
    };
    LoopPlan::new(LoopPlanParts {
        system: b"s".to_vec(),
        task: b"t".to_vec(),
        tools: vec![ToolDecl {
            offer: ToolOffer {
                name: b"finish".to_vec(),
                description: b"d".to_vec(),
                params: vec![summary],
            },
            target: ToolTarget::Finish,
        }],
        sampling: Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 64,
            seed: None,
        },
        budget: LoopBudget {
            max_turns: 2,
            max_tool_calls: 2,
            tokens: TokenCeiling::Unlimited,
            wall_millis: 20_000,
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
        capabilities: CapabilitySet::empty(),
        archive: None,
        verifier: None,
        policy: RunPolicy {
            sealed,
            ..Default::default()
        },
    })
    .unwrap()
}

/// Runs the loop once into `dir` (made here) and leaves what `om-loop` leaves
/// of a run with no times log: `plan.bin`, `store/`, `loop.log`, `loop.head`.
/// Returns the digest of the plan.
pub fn run(dir: &Path, clock: &[u64]) -> Digest32 {
    run_after(0, dir, clock)
}

/// [`run`], with `before` replies that call a tool not offered first.
pub fn run_after(before: u32, dir: &Path, clock: &[u64]) -> Digest32 {
    run_of(plan(false), before, dir, clock)
}

/// [`run`] of a plan made to be sealed (`om-loop --seal`).
pub fn run_sealed(dir: &Path, clock: &[u64]) -> Digest32 {
    run_of(plan(true), 0, dir, clock)
}

fn run_of(plan: LoopPlan, before: u32, dir: &Path, clock: &[u64]) -> Digest32 {
    std::fs::create_dir_all(dir.join("work")).unwrap();
    let mut store = DirStore::open(dir.join("store")).unwrap();
    let engine = Engine::with_executor(
        ProcessExecutor::new(ProcessConfig {
            working_dir: dir.join("work"),
            env: Vec::new(),
            max_output_bytes: 1 << 20,
        })
        .unwrap(),
    );
    let done = run_loop(
        &plan,
        &mut Script { left: before },
        &mut EnginePort::new(&engine),
        &mut Clock(clock, 0),
        &mut store,
    )
    .unwrap_or_else(|e| panic!("the run aborted: {e}"));
    std::fs::write(dir.join("plan.bin"), plan.encode()).unwrap();
    std::fs::write(dir.join("loop.log"), done.log.encode()).unwrap();
    std::fs::write(dir.join("loop.head"), format!("{}\n", done.log.head())).unwrap();
    om_harness::sha256(&plan.encode())
}

/// An energy log beside the run in `dir`; its head.
pub fn energy(dir: &Path, plan: Digest32) -> Digest32 {
    om_harness_model::meter::start_energy(dir, plan)
        .unwrap()
        .stop()
        .unwrap()
}

/// A named pipe at `path`.
pub fn pipe(path: &Path) {
    let made = std::process::Command::new("mkfifo").arg(path).status();
    assert!(made.unwrap().success(), "{}", path.display());
}

/// What `f` answers, which must be within ten seconds: a reader that waits on
/// a pipe never does.
pub fn soon<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .expect("no answer: something waits on a pipe")
}
