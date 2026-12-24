//! The whole loop over a real socket: the HTTP model port, the loop, the real
//! process executor and a real MCP server process, with the protocol peer
//! serving fixtures.
//!
//! **What the peer is.** It is a protocol conformance peer, not a model. The
//! test chooses, line by line, which fixture each connection gets; the peer
//! decides nothing. Every test here that drives a run with it is a
//! hand-built protocol case (what the loop does when a reply of this shape
//! arrives), and says so by using the fixture names. The loop against a real
//! endpoint is `real_endpoint.rs` (ignored unless the endpoint is named).
//!
//! What is real: the TCP exchange, the request bytes the peer logs, the
//! process the shell tool starts, the MCP server program the echo, sleep and
//! fail tools talk to, the store and the log files.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

use super::common::*;
use om_harness::ir::harness::{Capability, CapabilitySet, Digest32, Ended, RefusalKind, ToolId};
use om_harness::ir::harness_loop::{
    CallRefusal, Confinement, Disposition, EntryKind, LoopBudget, LoopOutcome, LoopPlan,
    LoopPlanParts, LoopTexts, ModelFailureKind, ParamDecl, ParamType, ProcessTool, RetryPolicy,
    Sampling, SchemaWhy, SummaryLabel, TokenCeiling, ToolDecl, ToolOffer, ToolTarget, TurnBody,
};
use om_harness::{
    replay_loop, run_loop, DirStore, Engine, EnginePort, Executor, FaultSite, LoopLog, LoopRun,
    ProcessConfig, ProcessExecutor, ToolExecutor,
};
use om_harness_mcp::{file_sha256, mcp_tool_id, McpClient, McpConfig};
use om_harness_model::{HttpConfig, HttpModelPort, WallClock};

const ECHO_SCHEMA: &[u8] =
    br#"{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}"#;
const SLEEP_SCHEMA: &[u8] =
    br#"{"type":"object","properties":{"ms":{"type":"integer","minimum":0}},"required":["ms"]}"#;

fn param(name: &str, ty: ParamType, required: bool) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: format!("the {name}").into_bytes(),
        required,
        default: None,
        format: None,
    }
}

fn offer(name: &str, params: Vec<ParamDecl>) -> ToolOffer {
    ToolOffer {
        name: name.as_bytes().to_vec(),
        description: format!("the {name} tool").into_bytes(),
        params,
    }
}

/// What a test may change about the world it runs in.
struct Shape {
    echo_calls: u32,
    sleep_wall: u64,
    model_call_wall: u64,
    max_attempts: u32,
    tokens: TokenCeiling,
    max_turns: u32,
}

impl Default for Shape {
    fn default() -> Shape {
        Shape {
            echo_calls: 10,
            sleep_wall: 5_000,
            model_call_wall: 5_000,
            max_attempts: 4,
            tokens: TokenCeiling::Unlimited,
            max_turns: 20,
        }
    }
}

/// A plan, an engine with a real process executor and a real MCP executor,
/// and a store, all in one temporary directory.
struct World {
    dir: TempDir,
    plan: LoopPlan,
    engine: Engine,
    store: DirStore,
}

impl World {
    fn new(shape: Shape) -> World {
        let dir = TempDir::new("loop-e2e");
        let work = dir.path().join("work");
        std::fs::create_dir_all(&work).unwrap();
        let mut config = McpConfig::new(
            mcp_server_path(),
            file_sha256(&mcp_server_path()).unwrap(),
            work.clone(),
        );
        config.startup_millis = 20_000;
        let mcp = McpClient::start(config).unwrap();
        let echo_id = mcp.tool_id_of("echo").unwrap();
        let sleep_id = mcp.tool_id_of("sleep").unwrap();
        let fail_id = mcp.tool_id_of("fail").unwrap();
        // The identity a grant names is the one the schema's canonical form
        // gives; the server's listing must agree with it.
        assert_eq!(echo_id, mcp_tool_id("echo", ECHO_SCHEMA).unwrap());
        assert_eq!(sleep_id, mcp_tool_id("sleep", SLEEP_SCHEMA).unwrap());
        let tools_exec = ToolExecutor::new(mcp).unwrap();
        let tools_identity = tools_exec.identity();
        let process = ProcessExecutor::new(ProcessConfig {
            working_dir: work,
            env: vec![(b"PATH".to_vec(), b"/usr/bin:/bin".to_vec())],
            max_output_bytes: 1 << 20,
        })
        .unwrap();
        let engine = Engine::with_executor(process).attach(tools_exec).unwrap();
        let grant = |tool: ToolId, max_calls: u32, wall: u64| Capability {
            executor: tools_identity,
            tool,
            max_calls,
            max_wall_millis: wall,
            max_output_bytes: 10_000,
        };
        let capabilities = CapabilitySet::new(vec![
            grant(echo_id, shape.echo_calls, 5_000),
            grant(sleep_id, 10, shape.sleep_wall),
            grant(fail_id, 10, 5_000),
        ])
        .unwrap();
        let tools = vec![
            ToolDecl {
                offer: offer(
                    "finish",
                    vec![param("summary", ParamType::Str { max_bytes: 1000 }, false)],
                ),
                target: ToolTarget::Finish,
            },
            ToolDecl {
                offer: offer(
                    "shell",
                    vec![param("script", ParamType::Str { max_bytes: 1000 }, true)],
                ),
                target: ToolTarget::Process(ProcessTool {
                    program: b"/bin/sh".to_vec(),
                    fixed_args: vec![b"-c".to_vec()],
                    confinement: Confinement::Unconfined,
                    max_calls: 10,
                    wall_millis: 10_000,
                    max_output_bytes: 4096,
                }),
            },
            ToolDecl {
                offer: offer(
                    "echo",
                    vec![param("text", ParamType::Str { max_bytes: 200 }, true)],
                ),
                target: ToolTarget::Tool(echo_id),
            },
            ToolDecl {
                offer: offer(
                    "sleep",
                    vec![param("ms", ParamType::Int { lo: 0, hi: 60_000 }, true)],
                ),
                target: ToolTarget::Tool(sleep_id),
            },
            ToolDecl {
                offer: offer("fail", Vec::new()),
                target: ToolTarget::Tool(fail_id),
            },
        ];
        let plan = LoopPlan::new(LoopPlanParts {
            system: b"You are a worker.".to_vec(),
            task: b"Do the task.".to_vec(),
            tools,
            sampling: Sampling {
                temperature_milli: 200,
                top_p_milli: 950,
                max_output_tokens: 256,
                seed: Some(3),
            },
            budget: LoopBudget {
                max_turns: shape.max_turns,
                max_tool_calls: 50,
                tokens: shape.tokens,
                wall_millis: 120_000,
                warn_remaining_millis: 10_000,
                summary_max_tokens: 64,
                idle_turn_limit: 3,
                repeat_limit: 3,
                model_call_wall_millis: shape.model_call_wall,
                window_stop_permille: 900,
            },
            retry: RetryPolicy {
                max_attempts: shape.max_attempts,
                first_wait_millis: 10,
                max_wait_millis: 30,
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
            capabilities,
            archive: None,
            verifier: None,
            policy: Default::default(),
        })
        .unwrap();
        let store = DirStore::open(dir.path().join("store")).unwrap();
        World {
            dir,
            plan,
            engine,
            store,
        }
    }

    /// Runs the plan against the peer with the real clock.
    fn run(&mut self, peer: &Peer) -> (LoopRun, HttpModelPort) {
        let mut port = port_for(peer);
        let run = self.run_with(&mut port, &mut WallClock::new(None));
        (run, port)
    }

    fn run_with(&mut self, port: &mut HttpModelPort, clock: &mut WallClock) -> LoopRun {
        let mut tools = EnginePort::new(&self.engine);
        run_loop(&self.plan, port, &mut tools, clock, &mut self.store).unwrap()
    }
}

fn turns(run: &LoopRun) -> Vec<TurnBody> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.clone()),
            _ => None,
        })
        .collect()
}

/// The text shown for call `id` in the nth request the peer received, read
/// with an independent JSON implementation.
fn shown_in(peer: &Peer, request: usize, id: &str) -> String {
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(request)).unwrap();
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == id)
        .unwrap_or_else(|| panic!("no tool message for {id} in request {request}"))["content"]
        .as_str()
        .unwrap()
        .to_string()
}

fn replays_to_the_same_chain(world: &mut World, run: &LoopRun) {
    let again = replay_loop(&world.plan, &run.log, &mut world.store).unwrap();
    assert_eq!(again.log.head(), run.log.head());
    assert_eq!(again.outcome, run.outcome);
}

#[test]
fn a_run_over_a_real_socket_with_a_real_process_and_a_real_mcp_server_finishes_and_replays() {
    // Hand-built protocol case: three fixtures, in order.
    let peer = Peer::start(&[
        "call\tc1\techo\t{\"text\":\"from fixture\"}",
        "call\tc2\tshell\t{\"script\":\"echo hi from sh\"}",
        "finish-call",
    ]);
    let mut world = World::new(Shape::default());
    let (run, mut port) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(run.turns, 3);
    assert_eq!(run.tool_calls, 2);
    assert_eq!(
        run.summary,
        Some((SummaryLabel::FinishClaim, b"fixture done".to_vec()))
    );
    // Tokens as the fixtures reported them: 20+9, 20+9, 12+6.
    assert_eq!(run.tokens, 29 + 29 + 18);

    let t = turns(&run);
    assert!(matches!(
        t[0].calls[0].disposition,
        Disposition::Ran {
            ended: Ended::ToolReturned,
            ..
        }
    ));
    assert!(matches!(
        t[1].calls[0].disposition,
        Disposition::Ran {
            ended: Ended::Exited(0),
            ..
        }
    ));

    // What the model was shown, as the peer received it.
    let first = shown_in(&peer, 2, "c1");
    assert!(first.contains("from fixture"), "{first}");
    let second = shown_in(&peer, 3, "c2");
    assert!(second.contains("exit_code=0"), "{second}");
    assert!(second.contains("hi from sh"), "{second}");

    // The assistant message the loop sends back carries the arguments exactly
    // as they arrived.
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(2)).unwrap();
    let assistant = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "assistant")
        .unwrap();
    assert_eq!(
        assistant["tool_calls"][0]["function"]["arguments"],
        "{\"text\":\"from fixture\"}"
    );
    assert_eq!(assistant["tool_calls"][0]["id"], "c1");
    // The tools offered carry the declared schema.
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 5);

    // Every exchange is kept and none is lost.
    assert_eq!(port.take_exchanges().len(), 3);
    replays_to_the_same_chain(&mut world, &run);
    // The log survives a trip through a file.
    let path = world.dir.path().join("loop.log");
    let head = run.log.write_new(&path).unwrap();
    let read = LoopLog::read_verified(&path, head).unwrap();
    assert_eq!(read.head(), run.log.head());
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn a_busy_server_is_retried_by_the_loop_and_the_attempt_is_recorded() {
    let peer = Peer::start(&["http\t503", "http\t429", "finish-call"]);
    let mut world = World::new(Shape::default());
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    let t = turns(&run);
    assert_eq!(
        t[0].failures,
        vec![ModelFailureKind::ServerError, ModelFailureKind::RateLimited]
    );
    // Each failed try has the client's words beside the chain.
    assert_eq!(run.faults.len(), 2);
    for (fault, (attempt, status)) in run.faults.iter().zip([(1u32, "503"), (2, "429")]) {
        assert_eq!(fault.turn, 1);
        assert_eq!(fault.site, FaultSite::ModelCall { attempt });
        assert!(fault.text.contains(status), "{}", fault.text);
    }
    // Three requests went out for one turn, and they are the same request.
    assert_eq!(peer.request_body(1), peer.request_body(2));
    assert_eq!(peer.request_body(2), peer.request_body(3));
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn retries_stop_at_the_plans_attempts_and_the_outcome_names_the_failure() {
    let peer = Peer::start(&["http\t503", "http\t503", "http\t503", "finish-call"]);
    let mut world = World::new(Shape {
        max_attempts: 3,
        ..Shape::default()
    });
    let (run, mut port) = world.run(&peer);
    assert_eq!(
        run.outcome,
        LoopOutcome::ModelFailed(ModelFailureKind::ServerError)
    );
    assert_eq!(port.take_exchanges().len(), 3);
    // The fourth fixture was never asked for.
    assert!(!peer
        .dir
        .path()
        .join("requests")
        .join("request-4.bin")
        .exists());
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn failures_that_retrying_cannot_mend_end_the_run_at_once_with_their_kind() {
    for (fixture, kind) in [
        ("http\t401", ModelFailureKind::Auth),
        ("http\t404", ModelFailureKind::Unsupported),
        ("http\t400", ModelFailureKind::BadRequest),
        ("http-400-context", ModelFailureKind::ContextLength),
        ("malformed-json", ModelFailureKind::Malformed),
        ("wrong-content-type", ModelFailureKind::Malformed),
    ] {
        let peer = Peer::start(&[fixture, "finish-call"]);
        let mut world = World::new(Shape::default());
        let (run, mut port) = world.run(&peer);
        assert_eq!(run.outcome, LoopOutcome::ModelFailed(kind), "{fixture}");
        assert_eq!(port.take_exchanges().len(), 1, "{fixture}: no retry");
        assert_eq!(turns(&run)[0].failures, vec![kind], "{fixture}");
        replays_to_the_same_chain(&mut world, &run);
    }
}

#[test]
fn a_reply_slower_than_the_call_wall_is_a_timeout_and_is_retried() {
    // The peer serves one connection at a time and holds the first until our
    // wall closes it, so the retry never waits on a clock of the peer's.
    let peer = Peer::start(&["hold", "finish-call"]);
    let mut world = World::new(Shape {
        model_call_wall: 2_000,
        ..Shape::default()
    });
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(turns(&run)[0].failures, vec![ModelFailureKind::TimedOut]);
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn a_call_that_breaks_the_declared_schema_is_refused_and_never_reaches_a_server() {
    // Hand-built protocol cases: a wrong type, a missing field, an unknown
    // field, an unknown tool, arguments that are not JSON.
    let peer = Peer::start(&[
        "call\ta\techo\t{\"text\":5}",
        "call\tb\techo\t{}",
        "call\tc\techo\t{\"text\":\"x\",\"extra\":1}",
        "call\td\tnope\t{}",
        "call\te\techo\tnot json",
        "finish-call",
    ]);
    let mut world = World::new(Shape::default());
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(run.tool_calls, 0, "nothing was handed to an executor");
    let t = turns(&run);
    let why = |i: usize| match t[i].calls[0].disposition {
        Disposition::Refused(r) => r,
        ref other => panic!("turn {i}: {other:?}"),
    };
    assert!(matches!(
        why(0),
        CallRefusal::Schema {
            why: SchemaWhy::WrongType,
            ..
        }
    ));
    assert!(matches!(
        why(1),
        CallRefusal::Schema {
            why: SchemaWhy::Missing,
            ..
        }
    ));
    assert!(matches!(
        why(2),
        CallRefusal::Schema {
            why: SchemaWhy::Unknown,
            ..
        }
    ));
    assert_eq!(why(3), CallRefusal::UnknownTool);
    assert!(matches!(why(4), CallRefusal::ArgsMalformed(_)));
    // The model is told which field and why.
    let shown = shown_in(&peer, 2, "a");
    assert!(
        shown.contains("field=\"text\"") || shown.contains("field=text"),
        "{shown}"
    );
    assert!(shown.contains("of the wrong type"), "{shown}");
    assert!(shown_in(&peer, 4, "c").contains("not a declared parameter"));
    assert!(shown_in(&peer, 5, "d").contains("no tool of this name"));
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn a_grant_used_up_is_refused_and_the_model_is_told() {
    let peer = Peer::start(&[
        "call\ta\techo\t{\"text\":\"one\"}",
        "call\tb\techo\t{\"text\":\"two\"}",
        "finish-call",
    ]);
    let mut world = World::new(Shape {
        echo_calls: 1,
        ..Shape::default()
    });
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(run.tool_calls, 1);
    let t = turns(&run);
    assert!(matches!(t[0].calls[0].disposition, Disposition::Ran { .. }));
    assert!(matches!(
        t[1].calls[0].disposition,
        Disposition::Gated {
            kind: RefusalKind::GrantExhausted,
            ..
        }
    ));
    assert!(shown_in(&peer, 3, "b").contains("used up"));
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn a_tool_that_reports_an_error_is_fed_back_as_a_failure_with_its_words() {
    let peer = Peer::start(&["call\ta\tfail\t{}", "finish-call"]);
    let mut world = World::new(Shape::default());
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Ran {
            ended: Ended::ToolFailed,
            ..
        }
    ));
    let shown = shown_in(&peer, 2, "a");
    assert!(shown.contains("the tool reported an error"), "{shown}");
    assert!(shown.contains("failed on purpose"), "{shown}");
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn a_tool_call_past_the_grants_wall_is_cut_and_recorded_as_a_timeout() {
    let peer = Peer::start(&["call\ta\tsleep\t{\"ms\":3000}", "finish-call"]);
    let mut world = World::new(Shape {
        sleep_wall: 300,
        ..Shape::default()
    });
    let started = std::time::Instant::now();
    let (run, _) = world.run(&peer);
    assert!(
        started.elapsed() < std::time::Duration::from_millis(2900),
        "the call was not cut at the grant's wall"
    );
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Ran {
            ended: Ended::TimedOut,
            ..
        }
    ));
    assert!(shown_in(&peer, 2, "a").contains("timed out"));
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn the_arguments_reach_the_tool_as_the_model_wrote_them_with_escapes_decoded_once() {
    // The arguments text holds a \u escape and a \n escape; the server must
    // see the characters, and the echo must give them back.
    let peer = Peer::start(&[
        "call\ta\techo\t{\"text\":\"caf\\u00e9\\nline\"}",
        "finish-call",
    ]);
    let mut world = World::new(Shape::default());
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    let shown = shown_in(&peer, 2, "a");
    let result: serde_json::Value = serde_json::from_str(&shown).unwrap_or_else(|e| {
        panic!("the shown MCP result is not JSON ({e}): {shown}");
    });
    assert_eq!(result["content"][0]["text"], "caf\u{e9}\nline");
    // The raw arguments are echoed back to the endpoint unchanged.
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(2)).unwrap();
    let assistant = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "assistant")
        .unwrap();
    assert_eq!(
        assistant["tool_calls"][0]["function"]["arguments"],
        "{\"text\":\"caf\\u00e9\\nline\"}"
    );
}

#[test]
fn a_reply_cut_by_the_output_limit_is_reported_as_cut_and_no_call_in_it_runs() {
    let peer = Peer::start(&["length", "finish-call"]);
    let mut world = World::new(Shape::default());
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(2)).unwrap();
    let last = body["messages"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(last["role"], "user");
    assert_eq!(last["content"], "Your reply was cut off.");
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn the_token_ceiling_counts_what_the_endpoint_reported() {
    // The call fixture reports 20 + 9 = 29 tokens; the ceiling is 25.
    let peer = Peer::start(&["call\ta\techo\t{\"text\":\"x\"}", "finish-call"]);
    let mut world = World::new(Shape {
        tokens: TokenCeiling::Limit(25),
        ..Shape::default()
    });
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::TokenCeiling);
    assert_eq!(run.tool_calls, 0);
    assert_eq!(run.tokens, 29);
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn a_cancel_file_ends_the_run_before_any_request_is_made() {
    let peer = Peer::start(&["finish-call"]);
    let mut world = World::new(Shape::default());
    let cancel = world.dir.path().join("cancel");
    std::fs::write(&cancel, b"stop").unwrap();
    let mut port = port_for(&peer);
    let run = world.run_with(&mut port, &mut WallClock::new(Some(cancel)));
    assert_eq!(run.outcome, LoopOutcome::Cancelled);
    assert!(port.take_exchanges().is_empty());
    assert!(!peer
        .dir
        .path()
        .join("requests")
        .join("request-1.bin")
        .exists());
    replays_to_the_same_chain(&mut world, &run);
}

#[test]
fn a_port_with_no_context_window_does_not_open_a_run() {
    let peer = Peer::start(&["models-none", "finish-call"]);
    let (mut port, note) =
        HttpModelPort::connect(HttpConfig::new(&peer.base(), "peer-model")).unwrap();
    assert!(
        note.contains("no context window") || note.contains("not report"),
        "{note}"
    );
    let mut world = World::new(Shape::default());
    let mut tools = EnginePort::new(&world.engine);
    let err = run_loop(
        &world.plan,
        &mut port,
        &mut tools,
        &mut WallClock::new(None),
        &mut world.store,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("context window"), "{err}");
    assert!(err.starts_with("harness.loop"), "{err}");
}

#[test]
fn a_run_cannot_be_replayed_against_another_plan_or_with_a_store_that_lost_bytes() {
    let peer = Peer::start(&["call\ta\techo\t{\"text\":\"x\"}", "finish-call"]);
    let mut world = World::new(Shape::default());
    let (run, _) = world.run(&peer);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    // An empty store holds none of the bytes the log names.
    let mut empty = DirStore::open(world.dir.path().join("elsewhere")).unwrap();
    let err = replay_loop(&world.plan, &run.log, &mut empty)
        .unwrap_err()
        .to_string();
    assert!(err.starts_with("harness.loop"), "{err}");
    // Another plan (one more turn allowed) is not this run's plan.
    let other = World::new(Shape {
        max_turns: 21,
        ..Shape::default()
    });
    let err = replay_loop(&other.plan, &run.log, &mut world.store)
        .unwrap_err()
        .to_string();
    assert!(err.contains("plan"), "{err}");
}

#[test]
fn a_ports_identity_is_never_the_zero_digest() {
    // A port's identity is never the zero digest, which is how a receipt says
    // no executor ran.
    let peer = Peer::start(&["finish-call"]);
    let port = port_for(&peer);
    assert_ne!(om_harness::ModelPort::identity(&port), Digest32::ZERO);
}
