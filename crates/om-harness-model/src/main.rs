//! `om-loop`, the harness command: runs the agent loop on a task against a
//! served chat route (`om-server`, or another OpenAI-compatible endpoint) and
//! writes down everything that happened.
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried. Until 2026-12-17 it was the example `om-loop-record`; the
//! runs in `evidence/m1/harness/` name it so.
//!
//! ```text
//! om-loop --endpoint http://HOST:PORT --model NAME --out DIR
//!                (--token-ceiling N | --tokens-unlimited)
//!                [--context-window N] [--api-key-env VAR]
//!                [--max-turns N] [--max-tool-calls N] [--wall-seconds N]
//!                [--model-call-seconds N] [--max-output-tokens N]
//!                [--temperature-milli N] [--seed N] [--cancel-file PATH]
//!                [--no-executor] [--no-lane] TASKFILE
//! ```
//!
//! `TASKFILE` is the task text (UTF-8), message 1 of the run. The plan this
//! recorder builds is fixed and small: the tool `finish` and one tool,
//! `shell`, which runs `/bin/sh -c <script>` with an empty environment but
//! `PATH` in a scratch directory (`DIR/work`). `shell` is declared
//! **unconfined** (contract C102 a): it is a real shell, not a sandbox, so run
//! the recorder only where a model with a shell is acceptable. The token
//! ceiling must be stated, a number or explicitly unlimited (C50 b). The
//! endpoint's context window comes from `--context-window` or from the
//! endpoint's `/v1/models`, where `om-server` reports it; the run does not
//! open without one (C103 a).
//!
//! What it asks when not told otherwise is what `om-server` serves:
//! temperature 0, the only one served until sampled replies exist, and replies
//! of at most a quarter of the context window or 2048 tokens, whichever is
//! less, so that the window also holds the task and the turns.
//!
//! `--no-executor` gives the engine nothing to run a call with: every `shell`
//! call is refused at the gate (G-HAR-1). The plan is the same.
//!
//! Every call is sent in a lane (packet SC-3, `om_harness_model::run_lane`):
//! interactive, with the run's workflow id taken from the plan digest. This
//! loop is the root agent; fan-out to sub-agents, whose calls would be
//! background, is not built. `--no-lane` sends no `lane` member, for an
//! endpoint that refuses members it does not know (`om-server` reads it,
//! `om-server relay` drops it, OpenAI's own API refuses it).
//!
//! `--api-key-env VAR` names an environment variable holding a bearer token
//! (the token itself never appears on a command line or in the output).
//!
//! # What it writes under DIR
//!
//! - `plan.bin`: the plan's canonical bytes (its digest is in the log's first
//!   entry);
//! - `transcript/NNN-request.json` and `NNN-response.body`: the exact bytes
//!   sent and received, one pair per HTTP exchange in order, `NNN-response.meta`
//!   with the status and content type (or why no response came), and
//!   `transcript.sha256` with the SHA-256 of every one of those files;
//! - `store/`: the content-addressed store of the run (requests, replies, tool
//!   outputs, the summary), which replay reads;
//! - `loop.log` and `loop.head`: the chained loop log and its head digest in
//!   hex, which a later reader must hold to verify the log;
//! - `run.txt`: the outcome and counts, the result of the replay check,
//!   whether the run may open a goal of the frontier loop
//!   (`om_frontier::entry_reason`; this command does not open one), and
//!   the words of each failed model call or tool dispatch (the log records
//!   those by kind only).
//!
//! After the run it reads the log back against its head and replays it; both
//! must succeed or the recorder exits non-zero. The loop's outcome (even a
//! budget stop or a model failure) is a recorded result, not a failure of the
//! recorder.
//!
//! # A run that could not finish
//!
//! When the loop ends in an error and not in an outcome (the store refused a
//! write, the endpoint named no context window), the recorder exits non-zero
//! and leaves what the run had made: `plan.bin`, the transcript and
//! `transcript.sha256`, `store/`, and a `run.txt` that says `outcome: none`,
//! the error, and the words of each failure before it. The entries minted
//! before the error are in `loop.partial.log` with their head in
//! `loop.partial.head`; that chain has no closing entry and replay refuses
//! it. `loop.log` and `loop.head` are written only for a finished run.
//!
//! # What these files can hold
//!
//! `run.txt` and `transcript/` hold the endpoint's own words, exactly as
//! sent: an error body is copied whole. A server that repeats part of a
//! credential in an error puts it into these files. The bearer token this
//! recorder sends is never written by the recorder itself; read the files
//! before sharing them.

use om_frontier::{entry_reason, EntryReason};
use om_harness::{
    replay_loop, run_loop, sha256, DirStore, Engine, EnginePort, LoopFault, LoopLog, ModelPort,
    ProcessConfig, ProcessExecutor,
};
use om_harness_model::{run_lane, ExchangeOutcome, HttpConfig, HttpModelPort, WallClock};
use om_ir::harness::CapabilitySet;
use om_ir::harness_loop::{
    Confinement, EntryKind, LoopBudget, LoopPlan, LoopPlanParts, LoopTexts, ParamDecl, ParamType,
    ProcessTool, RetryPolicy, Sampling, TokenCeiling, ToolDecl, ToolOffer, ToolTarget,
};
use om_ir::lane::Lane;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

struct Args {
    endpoint: String,
    model: String,
    out: PathBuf,
    task: PathBuf,
    context_window: Option<u32>,
    api_key_env: Option<String>,
    tokens: TokenCeiling,
    max_turns: u32,
    max_tool_calls: u32,
    wall_seconds: u64,
    model_call_seconds: u64,
    max_output_tokens: Option<u32>,
    temperature_milli: u16,
    seed: Option<u64>,
    cancel_file: Option<PathBuf>,
    no_executor: bool,
    no_lane: bool,
}

fn usage(why: &str) -> ExitCode {
    eprintln!("om-loop: {why}");
    eprintln!(
        "usage: om-loop --endpoint URL --model NAME --out DIR (--token-ceiling N | --tokens-unlimited) \
         [--context-window N] [--api-key-env VAR] [--max-turns N] [--max-tool-calls N] [--wall-seconds N] \
         [--model-call-seconds N] [--max-output-tokens N] [--temperature-milli N] [--seed N] \
         [--cancel-file PATH] [--no-executor] [--no-lane] TASKFILE"
    );
    ExitCode::from(2)
}

fn parse_args() -> Result<Args, String> {
    let mut endpoint = None;
    let mut model = None;
    let mut out = None;
    let mut task = None;
    let mut context_window = None;
    let mut api_key_env = None;
    let mut tokens = None;
    let mut max_turns = 30u32;
    let mut max_tool_calls = 200u32;
    let mut wall_seconds = 600u64;
    let mut model_call_seconds = 300u64;
    let mut max_output_tokens = None;
    let mut temperature_milli = 0u16;
    let mut seed = None;
    let mut cancel_file = None;
    let mut no_executor = false;
    let mut no_lane = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        fn num<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
            v.parse()
                .map_err(|_| format!("{name} needs a number, got {v:?}"))
        }
        match a.as_str() {
            "--endpoint" => endpoint = Some(value("--endpoint")?),
            "--model" => model = Some(value("--model")?),
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--context-window" => {
                context_window = Some(num("--context-window", value("--context-window")?)?)
            }
            "--api-key-env" => api_key_env = Some(value("--api-key-env")?),
            "--token-ceiling" => {
                let n: u64 = num("--token-ceiling", value("--token-ceiling")?)?;
                tokens = Some(TokenCeiling::Limit(n));
            }
            "--tokens-unlimited" => tokens = Some(TokenCeiling::Unlimited),
            "--max-turns" => max_turns = num("--max-turns", value("--max-turns")?)?,
            "--max-tool-calls" => {
                max_tool_calls = num("--max-tool-calls", value("--max-tool-calls")?)?
            }
            "--wall-seconds" => wall_seconds = num("--wall-seconds", value("--wall-seconds")?)?,
            "--model-call-seconds" => {
                model_call_seconds = num("--model-call-seconds", value("--model-call-seconds")?)?
            }
            "--max-output-tokens" => {
                max_output_tokens = Some(num("--max-output-tokens", value("--max-output-tokens")?)?)
            }
            "--temperature-milli" => {
                temperature_milli = num("--temperature-milli", value("--temperature-milli")?)?
            }
            "--seed" => seed = Some(num("--seed", value("--seed")?)?),
            "--no-executor" => no_executor = true,
            "--no-lane" => no_lane = true,
            "--cancel-file" => cancel_file = Some(PathBuf::from(value("--cancel-file")?)),
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => {
                if task.replace(PathBuf::from(other)).is_some() {
                    return Err("more than one task file".to_string());
                }
            }
        }
    }
    Ok(Args {
        endpoint: endpoint.ok_or("--endpoint is required")?,
        model: model.ok_or("--model is required")?,
        out: out.ok_or("--out is required")?,
        task: task.ok_or("a task file is required")?,
        context_window,
        api_key_env,
        tokens: tokens.ok_or(
            "state the token ceiling: --token-ceiling N, or --tokens-unlimited to say there is none",
        )?,
        max_turns,
        max_tool_calls,
        wall_seconds,
        model_call_seconds,
        max_output_tokens,
        temperature_milli,
        seed,
        cancel_file,
        no_executor,
        no_lane,
    })
}

/// The longest reply asked for when none is stated: a quarter of the window,
/// at most 2048 tokens. With no window the run does not open.
fn default_max_output(window: Option<u32>) -> u32 {
    window.map_or(2048, |w| (w / 4).clamp(1, 2048))
}

fn plan_for(args: &Args, task: Vec<u8>, max_output_tokens: u32) -> Result<LoopPlan, String> {
    let wall = args.wall_seconds * 1000;
    let finish = ToolDecl {
        offer: ToolOffer {
            name: b"finish".to_vec(),
            description: b"End the task. Call it alone, after you have seen the results you need. Its summary is your claim about what you did; it is not checked here.".to_vec(),
            params: vec![ParamDecl {
                name: b"summary".to_vec(),
                ty: ParamType::Str { max_bytes: 8192 },
                description: b"What you did and what you found.".to_vec(),
                required: false,
            }],
        },
        target: ToolTarget::Finish,
    };
    let shell = ToolDecl {
        offer: ToolOffer {
            name: b"shell".to_vec(),
            description: b"Run a shell script with /bin/sh -c in a scratch directory. The result starts with exit_code=N, then the script's standard output.".to_vec(),
            params: vec![ParamDecl {
                name: b"script".to_vec(),
                ty: ParamType::Str { max_bytes: 16384 },
                description: b"The shell script to run.".to_vec(),
                required: true,
            }],
        },
        target: ToolTarget::Process(ProcessTool {
            program: b"/bin/sh".to_vec(),
            fixed_args: vec![b"-c".to_vec()],
            confinement: Confinement::Unconfined,
            max_calls: args.max_tool_calls,
            wall_millis: 30_000.min(wall),
            max_output_bytes: 1 << 20,
        }),
    };
    LoopPlan::new(LoopPlanParts {
        system: b"You are a careful assistant working in a scratch directory. Use the tools by making tool calls. When you are done, call finish on its own.".to_vec(),
        task,
        tools: vec![finish, shell],
        sampling: Sampling {
            temperature_milli: args.temperature_milli,
            top_p_milli: 950,
            max_output_tokens,
            seed: args.seed,
        },
        budget: LoopBudget {
            max_turns: args.max_turns,
            max_tool_calls: args.max_tool_calls,
            tokens: args.tokens,
            wall_millis: wall,
            warn_remaining_millis: (wall / 5).min(30_000),
            summary_max_tokens: 512.min(max_output_tokens),
            idle_turn_limit: 3,
            repeat_limit: 3,
            model_call_wall_millis: args.model_call_seconds * 1000,
            window_stop_permille: 900,
        },
        retry: RetryPolicy {
            max_attempts: 6,
            first_wait_millis: 2000,
            max_wait_millis: 60_000,
        },
        texts: LoopTexts {
            time_warning: b"Notice: little time is left. Finish soon.".to_vec(),
            time_up: b"The time budget is spent. Reply with a short summary of where you got to. No more tool calls.".to_vec(),
            idle_continue: b"You made no tool call. Make one, or call finish if you are done.".to_vec(),
            repeat_warning: b"Notice: you have repeated the same call several times with the same result. Try something different or finish.".to_vec(),
            truncated: b"Your last reply was cut off by the output limit and no call in it was run. Reply more briefly.".to_vec(),
        },
        notices: Vec::new(),
        result_clip_bytes: 16384,
        capabilities: CapabilitySet::empty(),
        archive: None,
        verifier: None,
    })
    .map_err(|e| e.to_string())
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// The words of each failure the chain records by kind only.
/// A lane as `run.txt` and the console show it.
fn lane_text(lane: &Lane) -> String {
    format!(
        "class={} agent={} workflow={}",
        lane.class.rank(),
        lane.agent.map_or("none".to_string(), |a| a.to_string()),
        lane.workflow.map_or("none".to_string(), |w| w.to_string())
    )
}

fn fault_lines(faults: &[LoopFault]) -> String {
    let mut text = format!("faults: {}\n", faults.len());
    for fault in faults {
        text.push_str(&format!(
            "fault: turn={} site={:?} text={}\n",
            fault.turn, fault.site, fault.text
        ));
    }
    text
}

/// Whether the closed run may open a goal of the frontier loop, and why.
fn frontier_line(log: &LoopLog) -> &'static str {
    match entry_reason(log) {
        None => "this run opens no goal",
        Some(EntryReason::CheckerPastBudget) => {
            "may open a goal (a finish was refused and the run ended without one)"
        }
        Some(EntryReason::RepeatLimit) => {
            "may open a goal (calls were repeated and the run ended without a finish)"
        }
        Some(_) => "may open a goal",
    }
}

fn run(args: Args) -> Result<(), String> {
    let task = fs::read(&args.task)
        .map_err(|e| format!("cannot read the task file {}: {e}", args.task.display()))?;
    if std::str::from_utf8(&task).is_err() {
        return Err("the task file is not UTF-8".to_string());
    }
    fs::create_dir_all(&args.out)
        .map_err(|e| format!("cannot create {}: {e}", args.out.display()))?;
    let out = fs::canonicalize(&args.out).map_err(|e| e.to_string())?;
    for existing in [
        "loop.log",
        "loop.head",
        "loop.partial.log",
        "loop.partial.head",
        "run.txt",
        "plan.bin",
        "transcript.sha256",
    ] {
        if out.join(existing).exists() {
            return Err(format!(
                "{} already holds {existing}; use an empty directory",
                out.display()
            ));
        }
    }
    // A transcript left by an earlier attempt would be mixed with this one's
    // files, and its higher-numbered files would be in no checksum list.
    if let Ok(mut entries) = fs::read_dir(out.join("transcript")) {
        if entries.next().is_some() {
            return Err(format!(
                "{} already holds transcript files; use an empty directory",
                out.display()
            ));
        }
    }
    let work = out.join("work");
    let transcript = out.join("transcript");
    for dir in [&work, &transcript] {
        fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    let bearer = match &args.api_key_env {
        Some(var) => Some(std::env::var(var).map_err(|_| format!("{var} is not set"))?),
        None => None,
    };
    let mut config = HttpConfig::new(&args.endpoint, &args.model);
    config.bearer = bearer;
    config.context_window = args.context_window;
    let (mut port, note) = HttpModelPort::connect(config).map_err(|e| e.to_string())?;
    println!("endpoint: {note}");
    let max_output_tokens = args
        .max_output_tokens
        .unwrap_or_else(|| default_max_output(port.context_window()));
    let plan = plan_for(&args, task, max_output_tokens)?;
    write(&out.join("plan.bin"), &plan.encode())?;
    // Before the loop opens: it records the port's identity, which names the
    // lane.
    if args.no_lane {
        println!("lane: none sent (--no-lane)");
    } else {
        let lane = run_lane(&sha256(&plan.encode())).map_err(|e| e.to_string())?;
        port.set_lane(lane);
        println!("lane: {}", lane_text(&lane));
    }

    let engine = if args.no_executor {
        Engine::without_executor()
    } else {
        let executor = ProcessExecutor::new(ProcessConfig {
            working_dir: work.clone(),
            env: vec![(b"PATH".to_vec(), b"/usr/bin:/bin:/usr/local/bin".to_vec())],
            max_output_bytes: 1 << 20,
        })
        .map_err(|e| e.to_string())?;
        Engine::with_executor(executor)
    };
    let mut store = DirStore::open(out.join("store")).map_err(|e| e.to_string())?;
    let mut clock = WallClock::new(args.cancel_file.clone());
    let mut tools = EnginePort::new(&engine);

    let ran = run_loop(&plan, &mut port, &mut tools, &mut clock, &mut store);

    // The transcript: one pair per HTTP exchange, in order. It is written
    // before the loop's own result is looked at, so a loop that could not
    // run still leaves what was sent and received.
    let exchanges = port.take_exchanges();
    let mut sums = String::new();
    for (i, ex) in exchanges.iter().enumerate() {
        let n = i + 1;
        let req_name = format!("{n:03}-request.json");
        write(&transcript.join(&req_name), &ex.request)?;
        sums.push_str(&format!("{}  {req_name}\n", sha256(&ex.request)));
        let (body, meta): (&[u8], String) = match &ex.outcome {
            ExchangeOutcome::Response {
                status,
                content_type,
                body,
            } => (
                body,
                format!("status={status}\ncontent-type={content_type:?}\n"),
            ),
            ExchangeOutcome::Failed(why) => (b"", format!("no response: {why}\n")),
        };
        let body_name = format!("{n:03}-response.body");
        let meta_name = format!("{n:03}-response.meta");
        write(&transcript.join(&body_name), body)?;
        write(&transcript.join(&meta_name), meta.as_bytes())?;
        sums.push_str(&format!("{}  {body_name}\n", sha256(body)));
        sums.push_str(&format!("{}  {meta_name}\n", sha256(meta.as_bytes())));
    }
    write(&out.join("transcript.sha256"), sums.as_bytes())?;
    let run = match ran {
        Ok(run) => run,
        Err(abort) => {
            // What the run had made goes to disk before the recorder fails.
            let mut text = String::new();
            text.push_str("outcome: none (the loop ended in an error, not in an outcome)\n");
            text.push_str(&format!("error: {}\n", abort.error));
            text.push_str(&format!("turns_with_a_receipt: {}\n", abort.turns));
            text.push_str(&format!("entries_minted: {}\n", abort.log.len()));
            text.push_str(&format!("http_exchanges: {}\n", exchanges.len()));
            text.push_str(&format!("plan_digest: {}\n", sha256(&plan.encode())));
            if !abort.log.is_empty() {
                let head = abort
                    .log
                    .write_new(&out.join("loop.partial.log"))
                    .map_err(|e| e.to_string())?;
                write(
                    &out.join("loop.partial.head"),
                    format!("{head}\n").as_bytes(),
                )?;
                text.push_str(&format!(
                    "partial_log_head: {head} (no closing entry; replay refuses it)\n"
                ));
            }
            text.push_str(&fault_lines(&abort.faults));
            write(&out.join("run.txt"), text.as_bytes())?;
            print!("{text}");
            println!("written under {}", out.display());
            return Err(format!("the loop could not finish: {}", abort.error));
        }
    };

    let head = run
        .log
        .write_new(&out.join("loop.log"))
        .map_err(|e| e.to_string())?;
    write(&out.join("loop.head"), format!("{head}\n").as_bytes())?;

    // The log read back against its head, and replayed.
    let read = LoopLog::read_verified(&out.join("loop.log"), head)
        .map_err(|e| format!("the log just written does not verify: {e}"))?;
    let replay = replay_loop(&plan, &read, &mut store);
    let replay_text = match &replay {
        Ok(again) if again.log.head() == head => "replay: the same chain".to_string(),
        Ok(_) => "replay: a different head".to_string(),
        Err(e) => format!("replay: refused: {e}"),
    };

    let mut text = String::new();
    text.push_str(&format!("outcome: {:?}\n", run.outcome));
    text.push_str(&format!("turns: {}\n", run.turns));
    text.push_str(&format!("tool_calls: {}\n", run.tool_calls));
    text.push_str(&format!("tokens_reported: {}\n", run.tokens));
    text.push_str(&format!("http_exchanges: {}\n", exchanges.len()));
    text.push_str(&format!("log_head: {head}\n"));
    text.push_str(&format!("plan_digest: {}\n", sha256(&plan.encode())));
    text.push_str(&format!(
        "lane: {}\n",
        port.lane().map_or("none".to_string(), |l| lane_text(&l))
    ));
    text.push_str(&format!("{replay_text}\n"));
    text.push_str(&format!("frontier: {}\n", frontier_line(&run.log)));
    if let Some((label, bytes)) = &run.summary {
        text.push_str(&format!(
            "summary ({label:?}): {}\n",
            String::from_utf8_lossy(bytes)
        ));
    }
    let failures: usize = run
        .log
        .entries()
        .iter()
        .map(|e| match &e.body().kind {
            EntryKind::Turn(t) => t.failures.len(),
            _ => 0,
        })
        .sum();
    text.push_str(&format!("failed_attempts: {failures}\n"));
    text.push_str(&fault_lines(&run.faults));
    write(&out.join("run.txt"), text.as_bytes())?;
    print!("{text}");
    println!("written under {}", out.display());
    if replay.is_err() || replay.is_ok_and(|r| r.log.head() != head) {
        return Err("the replay check failed (see run.txt)".to_string());
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(why) => return usage(&why),
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("om-loop: {why}");
            ExitCode::from(1)
        }
    }
}
