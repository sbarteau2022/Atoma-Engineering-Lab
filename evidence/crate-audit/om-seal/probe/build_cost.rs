//! A2 (evidence/crate-audit/om-seal/PREREG.txt): the time to build a seal
//! body at 1,000 and 4,000 calls, over records the crates' own writers made:
//! this repository's server (CPU reference executor) and `run_loop`. Every
//! call sends the server the same first request, so the prompt stays small;
//! the reply the loop reads is one call of a tool that does not exist, so the
//! run goes on to the next turn.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-seal).

use super::common::*;
use super::reference_model::{template, vocabulary, write_model};
use om_harness::ir::harness::{Budget, Capability, CapabilitySet, Command, RefusalKind, ToolCall};
use om_harness::ir::harness_loop::*;
use om_harness::{
    run_loop, CallLimits, DirStore, Dispatched, ModelError, ModelPort, Reading, RunControl,
    ToolPort,
};
use om_ir::digest::Digest32;
use om_harness_model::{ExchangeOutcome, HttpConfig, HttpModelPort};
use om_seal::{build, LoopRun, ServerRun};
use om_server::backend::PrefixChoice;
use om_server::reference::{attach, start as start_reference, ReferenceConfig};
use om_server::{serve, ServerConfig, TextEdge};
use std::sync::Arc;
use std::time::Instant;

struct Same {
    inner: HttpModelPort,
    first: Option<ModelRequest>,
    calls: u32,
    requests: u32,
    dir: std::path::PathBuf,
}

impl ModelPort for Same {
    fn identity(&self) -> Digest32 {
        self.inner.identity()
    }
    fn context_window(&self) -> Option<u32> {
        self.inner.context_window()
    }
    fn served_id(&self) -> Option<u64> {
        self.inner.served_id()
    }
    fn served_at(&self) -> Option<(Digest32, u64)> {
        self.inner.served_at()
    }
    fn complete(&mut self, request: &ModelRequest, wall: u64) -> Result<ModelReply, ModelError> {
        let first = self.first.get_or_insert_with(|| request.clone());
        // The reference executor's text is noise, which the port may refuse to
        // read; the server has served the request all the same.
        let _ = self.inner.complete(first, wall);
        for x in self.inner.take_exchanges() {
            assert!(matches!(
                x.outcome,
                ExchangeOutcome::Response { status: 200, .. }
            ));
            let p = self
                .dir
                .join(format!("{:03}-request.json", self.requests + 1));
            std::fs::write(&p, &x.request).unwrap();
            self.requests += 1;
        }
        self.calls += 1;
        let args = format!("{{\"n\":{}}}", self.calls).into_bytes();
        Ok(ModelReply {
            text: Vec::new(),
            calls: vec![NativeCall {
                call: CallRef {
                    id: format!("c{}", self.calls).into_bytes(),
                    name: b"nothing".to_vec(),
                    raw_arguments: args.clone(),
                },
                args: CallArgs::Parsed {
                    values: vec![(b"n".to_vec(), ArgValue::Int(i64::from(self.calls)))],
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
        unreachable!("no tool is offered that runs")
    }
    fn call_process(&mut self, _: &Command, _: &Budget) -> Dispatched {
        unreachable!("no process is offered")
    }
}

struct Clock(u64);
impl RunControl for Clock {
    fn read(&mut self) -> Reading {
        self.0 += 1;
        Reading {
            elapsed_millis: self.0,
            cancelled: false,
        }
    }
    fn pause(&mut self, _: u64) {}
}

#[test]
fn cost_of_building_a_body() {
    for n in [1000u32, 4000] {
        measure(n);
    }
}

fn measure(n: u32) {
    let dir = TempDir::new("seal-cost");
    let model = dir.path().join("model");
    let run_dir = dir.path().join("server-run");
    let out = dir.path().join("loop");
    std::fs::create_dir_all(&model).unwrap();
    std::fs::create_dir_all(out.join("transcript")).unwrap();
    write_model(&model);
    let (identity, spec) = attach(
        om_discover::discover(&model).unwrap(),
        &vocabulary(),
        &template(),
    )
    .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (backend, engine) = {
        let _g = rt.enter();
        let cfg = ReferenceConfig {
            prefix: PrefixChoice::Pages,
            ..ReferenceConfig::default()
        };
        start_reference(identity, spec, cfg, &run_dir).unwrap()
    };
    let text = Arc::new(TextEdge::new(
        om_transduce::compile(&vocabulary()).unwrap(),
        template(),
        vec![259],
    ));
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let cfg = ServerConfig {
        text: Some(text),
        ..ServerConfig::default()
    };
    let server = rt.spawn(serve(listener, engine, cfg, async move {
        let _ = stopped.await;
    }));

    let mut config = HttpConfig::new(&format!("http://{addr}"), "reference");
    config.context_window = Some(8192);
    let (inner, _) = HttpModelPort::connect(config).unwrap();
    let mut port = Same {
        inner,
        first: None,
        calls: 0,
        requests: 0,
        dir: out.join("transcript"),
    };
    let plan = LoopPlan::new(LoopPlanParts {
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
            max_turns: n,
            max_tool_calls: 100_000,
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
    .unwrap();
    let mut store = DirStore::open(out.join("store")).unwrap();
    let t = Instant::now();
    let ran = run_loop(&plan, &mut port, &mut NoTools, &mut Clock(0), &mut store).unwrap();
    eprintln!("A2 n={n} run_loop_ms={} outcome={:?}", t.elapsed().as_millis(), ran.outcome);
    let _ = stop.send(());
    rt.block_on(server).unwrap().unwrap();
    rt.block_on(backend.shutdown()).unwrap();

    std::fs::write(out.join("plan.bin"), plan.encode()).unwrap();
    std::fs::write(out.join("loop.log"), ran.log.encode()).unwrap();
    std::fs::write(out.join("loop.head"), format!("{}\n", ran.log.head())).unwrap();
    let t = Instant::now();
    let run = LoopRun::open(&out).unwrap();
    eprintln!("A2 n={n} open_ms={}", t.elapsed().as_millis());
    let servers = vec![ServerRun::open(&run_dir).unwrap()];
    let mut took = Vec::new();
    let mut body = None;
    for _ in 0..5 {
        let t = Instant::now();
        body = Some(build(&run, &servers).unwrap());
        took.push(t.elapsed().as_micros());
    }
    took.sort_unstable();
    let body = body.unwrap();
    let served = body.calls.iter().filter(|c| c.at.is_some()).count();
    let closed = body
        .calls
        .iter()
        .filter(|c| c.at.as_ref().is_some_and(|a| a.core.is_some()))
        .count();
    eprintln!(
        "A2 n={n} calls={} served={served} closed={closed} frames={} build_us_median={} all={took:?} digest={}",
        body.calls.len(),
        servers[0].edge.frames.len(),
        took[2],
        body.digest()
    );
}
