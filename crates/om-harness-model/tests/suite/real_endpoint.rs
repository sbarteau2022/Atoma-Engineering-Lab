//! The loop against a real OpenAI-compatible endpoint.
//!
//! These tests are `#[ignore]`d: nothing on a build machine is a model. Run
//! them where one is served:
//!
//! ```text
//! OM_MODEL_ENDPOINT=http://127.0.0.1:8080 OM_MODEL_NAME=<name> \
//!   cargo test --offline -p om-harness-model --test suite -- --ignored real_endpoint
//! ```
//!
//! `OM_MODEL_CONTEXT_WINDOW` (a number) is read when set, for servers that do
//! not report one in `/v1/models`. When either required variable is absent
//! the test panics, naming both: an ignored test that runs and quietly
//! passes without an endpoint would be a lie about what was tested.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

use super::common::*;
use om_harness::ir::harness::CapabilitySet;
use om_harness::ir::harness_loop::{
    Confinement, EntryKind, LoopBudget, LoopOutcome, LoopPlan, LoopPlanParts, LoopTexts, Message,
    ModelRequest, ParamDecl, ParamType, ProcessTool, RetryPolicy, Sampling, TokenCeiling, ToolDecl,
    ToolOffer, ToolTarget,
};
use om_harness::{
    replay_loop, run_loop, DirStore, Engine, EnginePort, LoopLog, ModelPort, ProcessConfig,
    ProcessExecutor,
};
use om_harness_model::{HttpConfig, HttpModelPort, WallClock};

fn endpoint() -> (String, String, Option<u32>) {
    endpoint_from(|name| std::env::var(name).ok())
}

fn endpoint_from(read: impl Fn(&str) -> Option<String>) -> (String, String, Option<u32>) {
    let get = |name: &str| read(name).filter(|v| !v.is_empty());
    let (Some(url), Some(model)) = (get("OM_MODEL_ENDPOINT"), get("OM_MODEL_NAME")) else {
        panic!(
            "these tests need a real endpoint: set OM_MODEL_ENDPOINT (for example \
             http://127.0.0.1:8080) and OM_MODEL_NAME (the model name the server expects); \
             at least one of the two is not set"
        );
    };
    let window = get("OM_MODEL_CONTEXT_WINDOW").map(|v| {
        v.parse::<u32>()
            .unwrap_or_else(|_| panic!("OM_MODEL_CONTEXT_WINDOW is not a number: {v:?}"))
    });
    (url, model, window)
}

fn connect() -> HttpModelPort {
    let (url, model, window) = endpoint();
    let mut config = HttpConfig::new(&url, &model);
    config.context_window = window;
    if std::env::var_os("OM_MODEL_API_KEY").is_some() {
        config.bearer = Some(
            om_hosted::endpoint::Secret::from_env("OM_MODEL_API_KEY")
                .unwrap_or_else(|e| panic!("OM_MODEL_API_KEY: {e}")),
        );
    }
    HttpModelPort::connect(config)
        .unwrap_or_else(|e| panic!("cannot reach the endpoint named by OM_MODEL_ENDPOINT: {e}"))
        .0
}

fn tool(name: &str, param: &str, required: bool, target: ToolTarget) -> ToolDecl {
    ToolDecl {
        offer: ToolOffer {
            name: name.as_bytes().to_vec(),
            description: format!("the {name} tool").into_bytes(),
            params: vec![ParamDecl {
                name: param.as_bytes().to_vec(),
                ty: ParamType::Str { max_bytes: 2000 },
                description: format!("the {param}").into_bytes(),
                required,
                default: None,
                format: None,
            }],
        },
        target,
    }
}

fn plan(task: &str) -> LoopPlan {
    LoopPlan::new(LoopPlanParts {
        system: b"You are a careful assistant. Use the tools by making tool calls. When you are done, call finish on its own.".to_vec(),
        task: task.as_bytes().to_vec(),
        tools: vec![
            tool("finish", "summary", false, ToolTarget::Finish),
            tool(
                "shell",
                "script",
                true,
                ToolTarget::Process(ProcessTool {
                    program: b"/bin/sh".to_vec(),
                    fixed_args: vec![b"-c".to_vec()],
                    confinement: Confinement::Unconfined,
                    max_calls: 10,
                    wall_millis: 20_000,
                    max_output_bytes: 8192,
                }),
            ),
        ],
        sampling: Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 1024,
            seed: Some(1),
        },
        budget: LoopBudget {
            max_turns: 8,
            max_tool_calls: 10,
            tokens: TokenCeiling::Limit(200_000),
            wall_millis: 300_000,
            warn_remaining_millis: 30_000,
            summary_max_tokens: 256,
            idle_turn_limit: 3,
            repeat_limit: 3,
            model_call_wall_millis: 240_000,
            window_stop_permille: 900,
        },
        retry: RetryPolicy {
            max_attempts: 3,
            first_wait_millis: 1000,
            max_wait_millis: 10_000,
        },
        texts: LoopTexts {
            time_warning: b"Notice: little time is left.".to_vec(),
            time_up: b"Time is up. Reply with a short summary.".to_vec(),
            idle_continue: b"You made no tool call. Make one, or call finish.".to_vec(),
            repeat_warning: b"You repeated the same call. Try something else.".to_vec(),
            truncated: b"Your reply was cut off. Reply more briefly.".to_vec(),
        },
        notices: Vec::new(),
        result_clip_bytes: 8192,
        capabilities: CapabilitySet::empty(),
        archive: None,
        verifier: None,
        policy: Default::default(),
    })
    .unwrap()
}

#[test]
#[ignore = "needs a real endpoint: OM_MODEL_ENDPOINT and OM_MODEL_NAME"]
fn one_completion_against_the_real_endpoint_is_read_into_the_typed_form() {
    let mut port = connect();
    assert!(
        port.context_window().is_some(),
        "the endpoint reported no context window; set OM_MODEL_CONTEXT_WINDOW"
    );
    let request = ModelRequest {
        messages: vec![
            Message::System(b"Answer in one short sentence.".to_vec()),
            Message::User(b"What is two plus two?".to_vec()),
        ],
        tools: Vec::new(),
        sampling: Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 64,
            seed: Some(1),
        },
    };
    let reply = port
        .complete(&request, 120_000)
        .unwrap_or_else(|e| panic!("the real endpoint failed: {e:?}"));
    assert!(!reply.raw.is_empty());
    assert!(
        reply.usage.prompt_tokens > 0,
        "the endpoint reported no prompt tokens"
    );
    let exchanges = port.take_exchanges();
    assert_eq!(exchanges.len(), 1);
}

#[test]
#[ignore = "needs a real endpoint: OM_MODEL_ENDPOINT and OM_MODEL_NAME"]
fn the_whole_loop_against_the_real_endpoint_ends_in_one_outcome_that_replays() {
    let mut port = connect();
    let dir = TempDir::new("real-endpoint");
    let work = dir.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let executor = ProcessExecutor::new(ProcessConfig {
        working_dir: work,
        env: vec![(b"PATH".to_vec(), b"/usr/bin:/bin:/usr/local/bin".to_vec())],
        max_output_bytes: 1 << 20,
    })
    .unwrap();
    let engine = Engine::with_executor(executor);
    let mut store = DirStore::open(dir.path().join("store")).unwrap();
    let plan = plan(
        "Write the word hello into a file named hello.txt using the shell tool, \
         then read it back with the shell tool, then call finish with a one line summary.",
    );
    let mut tools = EnginePort::new(&engine);
    let run = run_loop(
        &plan,
        &mut port,
        &mut tools,
        &mut WallClock::new(None),
        &mut store,
    )
    .unwrap_or_else(|e| panic!("the loop could not open or run: {e}"));
    // Whatever the model did, the run ended in one recorded outcome; a model
    // failure is the one thing this test does not accept, because it means
    // the client or the endpoint, not the model's choices, broke the run.
    assert!(
        !matches!(run.outcome, LoopOutcome::ModelFailed(_)),
        "the endpoint or the client failed: {:?}",
        run.outcome
    );
    assert_eq!(run.log.closed(), Some(run.outcome));
    let closes = run
        .log
        .entries()
        .iter()
        .filter(|e| matches!(e.body().kind, EntryKind::Close { .. }))
        .count();
    assert_eq!(closes, 1, "exactly one outcome");
    // The log verifies from its file and replays to the same chain.
    let path = dir.path().join("loop.log");
    let head = run.log.write_new(&path).unwrap();
    let read = LoopLog::read_verified(&path, head).unwrap();
    let again = replay_loop(&plan, &read, &mut store).unwrap();
    assert_eq!(again.log.head(), head);
    // The exchanges are the bytes the transcript would hold.
    let exchanges = port.take_exchanges();
    assert!(!exchanges.is_empty());
    println!(
        "real endpoint run: outcome={:?} turns={} tool_calls={} tokens={} exchanges={}",
        run.outcome,
        run.turns,
        run.tool_calls,
        run.tokens,
        exchanges.len()
    );
}

#[test]
#[should_panic(expected = "OM_MODEL_ENDPOINT")]
fn without_the_variables_the_ignored_tests_fail_naming_the_endpoint_variable() {
    endpoint_from(|_| None);
}

#[test]
#[should_panic(expected = "OM_MODEL_NAME")]
fn without_the_variables_the_ignored_tests_fail_naming_the_name_variable() {
    endpoint_from(|name| (name == "OM_MODEL_ENDPOINT").then(|| "http://x".to_string()));
}

#[test]
fn with_the_variables_the_endpoint_is_read_as_stated() {
    let (url, model, window) = endpoint_from(|name| match name {
        "OM_MODEL_ENDPOINT" => Some("http://127.0.0.1:1".to_string()),
        "OM_MODEL_NAME" => Some("m".to_string()),
        "OM_MODEL_CONTEXT_WINDOW" => Some("4096".to_string()),
        _ => None,
    });
    assert_eq!(
        (url.as_str(), model.as_str(), window),
        ("http://127.0.0.1:1", "m", Some(4096))
    );
}

#[test]
#[should_panic(expected = "not a number")]
fn a_window_that_is_not_a_number_is_refused_loudly() {
    endpoint_from(|name| match name {
        "OM_MODEL_ENDPOINT" => Some("http://127.0.0.1:1".to_string()),
        "OM_MODEL_NAME" => Some("m".to_string()),
        "OM_MODEL_CONTEXT_WINDOW" => Some("big".to_string()),
        _ => None,
    });
}
