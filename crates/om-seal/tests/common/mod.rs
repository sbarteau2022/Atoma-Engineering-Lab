//! A harness run written by `run_loop`, joined to the recorded server runs
//! under `tests/fixtures/`.
//!
//! Each fixture is one server run and the request it served, both written by
//! this repository's own crates: om-server on its CPU reference executor and
//! the harness model port, over the test model of om-harness-model's
//! `seal_e2e.rs` (two separate runs, captured 2026-12-28; the logs a seal does
//! not read were left out).
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-seal).

#![allow(dead_code)]

use om_harness::ir::harness::{Budget, Capability, CapabilitySet, Command, RefusalKind, ToolCall};
use om_harness::ir::harness_loop::*;
use om_harness::{
    run_loop, CallLimits, DirStore, Dispatched, ModelError, ModelPort, Reading, RunControl,
    ToolPort,
};
use om_ir::digest::Digest32;
use om_seal::{LoopRun, ServerRun};
use std::path::{Path, PathBuf};

pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("om-seal-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

pub fn server_dir(name: &str) -> PathBuf {
    fixture(name).join("server")
}

pub fn server(name: &str) -> ServerRun {
    ServerRun::open(&server_dir(name)).unwrap()
}

/// One model call of the run: what the port says served it, and the request
/// the transcript holds for it.
#[derive(Clone)]
pub struct Call {
    pub at: Option<(Digest32, u64)>,
    pub request_id: Option<u64>,
    pub request: Vec<u8>,
}

/// The call the server of fixture `name` served.
pub fn served_by(name: &str) -> Call {
    let s = server(name);
    let frame = &s.edge.frames[0];
    Call {
        at: Some((s.id.record, frame.ticket)),
        request_id: Some(frame.edge_id),
        request: std::fs::read(fixture(name).join("request.bin")).unwrap(),
    }
}

/// A call to a server that names no run record.
pub fn unrecorded() -> Call {
    Call {
        at: None,
        request_id: None,
        request: b"{}".to_vec(),
    }
}

struct Port {
    calls: Vec<Call>,
    made: usize,
    dir: PathBuf,
}

impl ModelPort for Port {
    fn identity(&self) -> Digest32 {
        Digest32([2; 32])
    }
    fn context_window(&self) -> Option<u32> {
        Some(8192)
    }
    fn served_id(&self) -> Option<u64> {
        self.calls[self.made - 1].request_id
    }
    fn served_at(&self) -> Option<(Digest32, u64)> {
        self.calls[self.made - 1].at
    }
    fn complete(&mut self, _: &ModelRequest, _: u64) -> Result<ModelReply, ModelError> {
        self.made += 1;
        let request = &self.calls[self.made - 1].request;
        let name = format!("{:03}-request.json", self.made);
        std::fs::write(self.dir.join(name), request).unwrap();
        // A call of a tool that is not offered, so the run takes another turn.
        let args = format!("{{\"n\":{}}}", self.made).into_bytes();
        Ok(ModelReply {
            text: Vec::new(),
            calls: vec![NativeCall {
                call: CallRef {
                    id: format!("c{}", self.made).into_bytes(),
                    name: b"nothing".to_vec(),
                    raw_arguments: args.clone(),
                },
                args: CallArgs::Parsed {
                    values: vec![(b"n".to_vec(), ArgValue::Int(self.made as i64))],
                    forward: args,
                },
            }],
            stop: StopReason::ToolCalls,
            truncated: false,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
            },
            raw: Vec::new(),
            reasoning: None,
        })
    }
}

struct NoTools;

impl ToolPort for NoTools {
    fn resolve_tool(&mut self, _: &Capability) -> Result<Digest32, RefusalKind> {
        Ok(Digest32([1; 32]))
    }
    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        Ok(Digest32([1; 32]))
    }
    fn call_tool(&mut self, _: Digest32, _: &ToolCall, _: &CallLimits) -> Dispatched {
        unreachable!("no tool that runs is offered")
    }
    fn call_process(&mut self, _: &Command, _: &Budget) -> Dispatched {
        unreachable!("no process is offered")
    }
}

struct Control {
    now: u64,
    cancelled: bool,
}

impl RunControl for Control {
    fn read(&mut self) -> Reading {
        self.now += 1;
        Reading {
            elapsed_millis: self.now,
            cancelled: self.cancelled,
        }
    }
    fn pause(&mut self, _: u64) {}
}

fn plan(turns: u32) -> LoopPlan {
    LoopPlan::new(LoopPlanParts {
        system: b"w".to_vec(),
        task: b"ab".to_vec(),
        tools: vec![ToolDecl {
            offer: ToolOffer {
                name: b"finish".to_vec(),
                description: b"finish".to_vec(),
                params: Vec::new(),
            },
            target: ToolTarget::Finish,
        }],
        sampling: Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 1,
            seed: None,
        },
        budget: LoopBudget {
            max_turns: turns,
            max_tool_calls: 100,
            tokens: TokenCeiling::Unlimited,
            wall_millis: 86_400_000,
            warn_remaining_millis: 1,
            summary_max_tokens: 1,
            idle_turn_limit: 1000,
            repeat_limit: 1000,
            model_call_wall_millis: 60_000,
            window_stop_permille: 1000,
        },
        retry: RetryPolicy {
            max_attempts: 1,
            first_wait_millis: 1,
            max_wait_millis: 1,
        },
        texts: LoopTexts {
            time_warning: b"a".to_vec(),
            time_up: b"b".to_vec(),
            idle_continue: b"c".to_vec(),
            repeat_warning: b"d".to_vec(),
            truncated: b"e".to_vec(),
        },
        notices: Vec::new(),
        result_clip_bytes: 4096,
        capabilities: CapabilitySet::empty(),
        archive: None,
        verifier: None,
        policy: RunPolicy {
            sealed: true,
            ..RunPolicy::default()
        },
    })
    .unwrap()
}

/// Writes under `out` the folder of a sealed harness run that makes `calls`
/// in order (none: the run is cancelled before its first call).
pub fn write_loop(out: &Path, calls: &[Call]) {
    std::fs::create_dir_all(out.join("transcript")).unwrap();
    let plan = plan(calls.len().max(1) as u32);
    let mut port = Port {
        calls: calls.to_vec(),
        made: 0,
        dir: out.join("transcript"),
    };
    let mut control = Control {
        now: 0,
        cancelled: calls.is_empty(),
    };
    let mut store = DirStore::open(out.join("store")).unwrap();
    let ran = run_loop(&plan, &mut port, &mut NoTools, &mut control, &mut store).unwrap();
    assert_eq!(port.made, calls.len(), "{:?}", ran.outcome);
    std::fs::write(out.join("plan.bin"), plan.encode()).unwrap();
    std::fs::write(out.join("loop.log"), ran.log.encode()).unwrap();
    std::fs::write(out.join("loop.head"), format!("{}\n", ran.log.head())).unwrap();
}

pub fn loop_run(dir: &TempDir, calls: &[Call]) -> LoopRun {
    let out = dir.0.join("loop");
    write_loop(&out, calls);
    LoopRun::open(&out).unwrap()
}
