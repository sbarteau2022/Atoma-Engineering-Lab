//! One task, start to end: the plan the loop runs, the ports it runs on, and
//! the words `done` carries.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. The loop is `om-harness`'s, unchanged.
//!
//! The run stops `margin` before the evaluator would stop it: the loop
//! then asks for a summary, which has until `CLOSING` before the end (a
//! twentieth of the limit, where that is less). What the task leaves in its
//! container counts whatever `done` says.

use crate::delegate::Packet;
use crate::deliverables::{self, FinishCheck, Watch, FINISH_CHECK};
use crate::egress::Proxies;
use crate::mcp::McpClient;
use crate::model::{Settings, StreamPort};
use crate::session::{Session, Task};
use crate::tools::{PleTools, Seat};
use om_harness::ir::harness::{Capability, CapabilitySet};
use om_harness::ir::harness_loop::{
    ArchivePolicy, FinishVerifier, LoopBudget, LoopPlan, LoopPlanParts, LoopTexts, ParamDecl,
    ParamType, RetryPolicy, RunPolicy, Sampling, TokenCeiling, ToolDecl, ToolOffer, ToolTarget,
};
use om_harness::{
    run_loop, run_loop_verified, DirStore, Engine, EnginePort, Executor, LoopLog, ModelPort,
    Reading, RunControl, ToolExecutor,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Time kept at the very end to send `done`.
const CLOSING: Duration = Duration::from_secs(15);
/// A task that states no limit still gets one.
const NO_LIMIT: Duration = Duration::from_secs(12 * 3600);
const MAX_TURNS: u32 = 1000;
const MAX_TOOL_CALLS: u32 = 10_000;
/// A longer list of applications' tools is left out of the prompt; the model
/// finds them with `mcp_find`.
const MAX_CATALOGUE_BYTES: usize = 60_000;

const SYSTEM: &str = "\
You are a senior engineer finishing a real piece of engineering work on your own, inside the task's Linux container. \
Nobody can answer questions: decide, state your assumption, and go on. Act through tool calls.

How to work:
1. Read the whole task and list every deliverable, with its path, format, units and acceptance criteria. Look at every input file the task names before you rely on it; open drawings and pictures if you can look at them, and otherwise extract their text and geometry with programs.
2. Never do arithmetic in your head. Enter each value you read as a given in the calc tool, with its source, and work every engineering quantity there as a line with its unit; recheck each result you hand in by a second route, and run open before you finish. Use programs for data handling, geometry and files; keep scripts in files so they can be fixed and run again. Check units, signs, coordinate systems and orders of magnitude.
3. Use the standards, tools and applications the task names. If one is missing, look for it before you replace it, and say so when you do.
4. Write a first complete version of each deliverable early, at the exact path asked for, then improve it. Work that is not in the named file does not count.
5. Before you end, open each deliverable again as its reader would: it exists, it parses, it is complete, its numbers agree with each other and with the inputs, and it meets each criterion of the task. Fix what does not.

Long commands: give bash a timeout, or start them in the background with their output in a file. \
Long tasks: older messages may be archived, so keep your findings, decisions and remaining steps in a notes file outside the deliverables' folder and read it when you lose the thread. \
Do not repeat a call that failed without changing something. Never invent data, results or citations; if something could not be done, say so in the deliverable and in your summary.

When everything is done and checked, call finish on its own. Its summary is the final answer a grader reads: give the results asked for with their values and units, the files written, the key assumptions and anything left undone.";

/// Added to [`SYSTEM`] for a lead that may give work out.
const LEAD: &str = "

You lead this task and can give work to subagents with the delegate tool. Use it when parts are large and independent, for example reading separate groups of documents, computing separate quantities, or an independent check of your key results by someone who has not seen your numbers. Do small or tightly linked work yourself: every subagent reads its inputs again and costs as much as you do. \
First read the task and settle what governs, then write each brief so that it stands alone: the exact inputs, the values and conventions already decided, the output file and its format, and how you will check it. Give each file one owner. \
You stay responsible for the whole. Check what comes back against the inputs, resolve disagreements by going to the source, and put the deliverables together yourself.";

/// Said to a subagent in place of [`LEAD`].
const CHILD: &str = "

You are one of several engineers on this task and have been given one packet of it. Do that packet and nothing else; the lead puts the whole together. Write only to the paths the packet gives you and your scratch folder, with commands as well as with the file tools. \
Do not take a value of the brief on trust when the inputs can show it wrong: say so in your report. \
Your finish summary is your report and all the lead sees of your work, so keep it under 700 words: the results with values, units and the document each rests on, the files written, how you checked them, and what is doubtful or undone.";

/// How long before the end of the task the work stops.
fn margin(limit: Duration) -> Duration {
    (limit / 5).min(Duration::from_secs(90))
}

/// The clock of one run, and whether the evaluator has ended the task.
struct Clock {
    session: Session,
    started: Instant,
    /// When the work stops and the summary is asked for.
    work_ends: Instant,
    cutoff: Instant,
}

impl RunControl for Clock {
    fn read(&mut self) -> Reading {
        Reading {
            elapsed_millis: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            cancelled: self.session.over(),
        }
    }

    fn pause(&mut self, millis: u64) {
        let now = Instant::now();
        // A wait before a retry never eats the time kept for the summary:
        // it stops when the work does, and after that takes a tenth of what
        // is left at most.
        let end = if now < self.work_ends {
            self.work_ends
        } else {
            now + self.cutoff.saturating_duration_since(now) / 10
        };
        let until = (now + Duration::from_millis(millis)).min(end);
        while !self.session.over() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            std::thread::sleep(left.min(Duration::from_millis(200)));
        }
    }
}

fn param(name: &str, ty: ParamType, description: &str) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: description.as_bytes().to_vec(),
        required: true,
        default: None,
        format: None,
    }
}

fn finish_tool() -> ToolDecl {
    ToolDecl {
        offer: ToolOffer {
            name: b"finish".to_vec(),
            description: b"End the task. Call it alone, once every deliverable is written and checked. Nothing can be changed after it.".to_vec(),
            params: vec![ParamDecl {
                required: false,
                ..param(
                    "summary",
                    ParamType::Str { max_bytes: 32_768 },
                    "The final answer: the results with values and units, the files written, the assumptions, anything left undone. Always give it.",
                )
            }],
        },
        target: ToolTarget::Finish,
    }
}

fn recall_tool() -> ToolDecl {
    let number = |lo| ParamType::Int { lo, hi: 1_000_000 };
    ToolDecl {
        offer: ToolOffer {
            name: b"recall".to_vec(),
            description: b"Read back one archived message exactly as it was. The archive notices say which archives exist and how many messages each holds.".to_vec(),
            params: vec![
                param("archive", number(1), "The archive number, from 1."),
                param("message", number(0), "The message in that archive, from 0."),
            ],
        },
        target: ToolTarget::Recall,
    }
}

/// The task as the model reads it.
fn task_text(task: &Task, packet: Option<&Packet>, tools: &PleTools, work: Duration) -> String {
    let mut text = match packet {
        None => task.instruction.clone(),
        Some(packet) => format!(
            "Your packet, {:?}:\n\n{}\n\nYou may write: {}\nYour scratch folder: {}\n\n---\nThe whole task it is part of, for context only:\n\n{}",
            packet.name,
            packet.brief,
            match packet.owns.as_slice() {
                [] => "nothing in the working directory; report what you find".to_string(),
                owns => owns.join(", "),
            },
            packet.scratch(),
            task.instruction
        ),
    };
    text.push_str(&format!(
        "\n\n---\nWorking directory: {}\nTime for the work: about {} minutes.\n",
        task.workdir,
        work.as_secs() / 60
    ));
    let catalogue = tools.catalogue();
    if catalogue.len() > MAX_CATALOGUE_BYTES {
        text.push_str("The task has its own applications with many tools; find them with mcp_find and call them with mcp_call.\n");
    } else if !catalogue.is_empty() {
        text.push_str("The task's own applications and their tools (see mcp_find for arguments, call them with mcp_call):\n");
        text.push_str(&catalogue);
    }
    text
}

fn plan(
    system: String,
    task: String,
    settings: &Settings,
    work: Duration,
    mut tools: Vec<ToolDecl>,
    capabilities: CapabilitySet,
    verifier: Option<FinishVerifier>,
) -> Result<LoopPlan, String> {
    let wall_millis = u64::try_from(work.as_millis())
        .unwrap_or(u64::MAX)
        .clamp(1_000, 86_400_000);
    tools.insert(0, finish_tool());
    tools.push(recall_tool());
    let max_output_tokens = settings.max_output;
    LoopPlan::new(LoopPlanParts {
        system: system.into_bytes(),
        task: task.into_bytes(),
        tools,
        // Neither is sent: the port leaves both to the endpoint.
        sampling: Sampling {
            temperature_milli: 1000,
            top_p_milli: 1000,
            max_output_tokens,
            seed: None,
        },
        budget: LoopBudget {
            max_turns: MAX_TURNS,
            max_tool_calls: MAX_TOOL_CALLS,
            tokens: TokenCeiling::Unlimited,
            wall_millis,
            warn_remaining_millis: (wall_millis / 5).min(600_000),
            summary_max_tokens: 8192.min(max_output_tokens),
            idle_turn_limit: 3,
            repeat_limit: 3,
            model_call_wall_millis: 25 * 60 * 1000,
            window_stop_permille: 950,
        },
        retry: RetryPolicy {
            max_attempts: 14,
            first_wait_millis: 2000,
            max_wait_millis: 60_000,
        },
        texts: LoopTexts {
            time_warning: b"Notice: little time is left. Make sure every deliverable is written at its path, check them, then call finish.".to_vec(),
            time_up: b"The time is up and no more calls are made. Reply with the final answer: the results with values and units, the files written, the assumptions, anything left undone.".to_vec(),
            idle_continue: b"You made no tool call. Go on with the work by making one, or call finish with the final answer if every deliverable is written and checked.".to_vec(),
            repeat_warning: b"Notice: you have repeated the same call several times with the same result. Try something different.".to_vec(),
            truncated: b"Your last reply was cut off by the output limit and no call in it was run. Go on in smaller steps; write a long file in parts.".to_vec(),
        },
        notices: Vec::new(),
        result_clip_bytes: 30_000,
        capabilities,
        archive: Some(ArchivePolicy {
            trigger_permille: 800,
            keep_recent_turns: 10,
            pointer_text: b"Earlier messages of this task were archived unchanged to keep the context small. Use recall to read one back.".to_vec(),
        }),
        verifier,
        policy: RunPolicy {
            hooks: true,
            prefix_stable: true,
            ..RunPolicy::default()
        },
    })
    .map_err(|e| e.to_string())
}

/// What every agent of one task shares.
pub struct Desk {
    pub session: Session,
    pub task: Task,
    pub settings: Settings,
    pub key: String,
    pub proxies: Proxies,
    /// The directory of the task's records, one below it for each run.
    pub records: PathBuf,
    /// Whether the records outlive the task, so each run's plan and log are
    /// written beside its store.
    pub keep: bool,
    /// Runs opened so far.
    pub runs: AtomicU64,
}

/// Writes a run's plan, log and the log's head beside its store, under the
/// names and in the form `om-harness-model` reads a run back by. A record is
/// evidence and not the work: what cannot be written is said in the log.
fn keep_run(session: &Session, dir: &Path, plan: &LoopPlan, log: &LoopLog) {
    let files = [
        ("plan.bin", plan.encode()),
        ("loop.log", log.encode()),
        ("loop.head", format!("{}\n", log.head()).into_bytes()),
    ];
    for (name, bytes) in files {
        if let Err(e) = std::fs::write(dir.join(name), bytes) {
            session.log(&format!("om-ple: the record's {name} was not kept: {e}"));
        }
    }
}

/// Runs the task and gives the final answer. An `Err` is a run that made no
/// answer, in words.
pub fn run_task(desk: Desk) -> Result<String, String> {
    let limit = desk
        .task
        .limits
        .agent_timeout_sec
        .map_or(NO_LIMIT, Duration::from_secs)
        .min(Duration::from_secs(86_400));
    run_agent(&Arc::new(desk), None, limit)
}

/// Runs one agent for at most `limit`: the lead, or a subagent on `packet`.
pub fn run_agent(
    desk: &Arc<Desk>,
    packet: Option<&Packet>,
    limit: Duration,
) -> Result<String, String> {
    let started = Instant::now();
    let (task, settings) = (&desk.task, &desk.settings);
    let session = &match packet {
        Some(packet) => desk.session.for_child(&packet.name),
        None => desk.session.clone(),
    };
    let leads = packet.is_none() && settings.subagents > 0;
    let work = limit - margin(limit);
    let cutoff = started + limit.saturating_sub(CLOSING.min(limit / 20));

    let mut servers = Vec::new();
    let mut lost = String::new();
    for server in &task.mcp_servers {
        match McpClient::open(session.clone(), server.clone()) {
            Ok(client) => servers.push(client),
            Err(e) => {
                let said = format!("the application {:?} did not answer: {e}", server.name);
                session.log(&format!("om-ple: {said}"));
                lost.push_str(&format!("Note: {said}\n"));
            }
        }
    }
    // The lead watches the files the task asks for (packet DELIV-1); a path
    // that holds something already is an input. A subagent writes what its packet says.
    let deliverables = match packet {
        Some(_) => Vec::new(),
        None => {
            let named = deliverables::named(&task.instruction, &task.workdir);
            deliverables::missing(session, &named).unwrap_or_else(|e| {
                session.log(&format!("om-ple: {e}"));
                named
            })
        }
    };
    let watch = (!deliverables.is_empty()).then(|| Watch::new(deliverables.clone(), started, work));
    let transport = PleTools::new(
        session.clone(),
        task.limits,
        &task.workdir,
        servers,
        Seat {
            images: settings.images,
            ends: started + work,
            packet: packet.cloned(),
            desk: leads.then(|| desk.clone()),
            watch,
        },
    )?;
    let mut task_text = task_text(task, packet, &transport, work) + &lost;
    if !deliverables.is_empty() {
        task_text.push_str(&format!(
            "Files the task asks for, which do not exist yet: {}. Write a first complete version of each within the first quarter of the time, then improve it; the harness checks, and refuses a finish while one is missing.\n",
            deliverables.join(", ")
        ));
    }
    let declared = transport.declarations();
    let shelf = transport.shelf();
    let walls = transport.walls();
    let executor = ToolExecutor::new(transport).map_err(|e| e.to_string())?;
    let grants = executor
        .tools()
        .iter()
        .zip(walls)
        .map(|(tool, max_wall_millis)| Capability {
            executor: executor.identity(),
            tool: *tool,
            max_calls: MAX_TOOL_CALLS,
            max_wall_millis,
            max_output_bytes: 16 << 20,
        })
        .collect();
    let grants = CapabilitySet::new(grants).map_err(|e| e.to_string())?;
    let system = match packet {
        Some(_) => [SYSTEM, CHILD].concat(),
        None if leads => [SYSTEM, LEAD].concat(),
        None => SYSTEM.to_string(),
    };
    let verifier = (!deliverables.is_empty()).then(|| FinishVerifier {
        name: FINISH_CHECK.to_vec(),
    });
    let gated = verifier.is_some();
    let plan = plan(
        system, task_text, settings, work, declared, grants, verifier,
    )?;

    let mut model = StreamPort::new(
        settings.clone(),
        &desk.key,
        &desk.proxies,
        session.clone(),
        shelf,
        Some(cutoff),
    )?;
    let engine = Engine::without_executor()
        .attach(executor)
        .map_err(|e| e.to_string())?;
    let mut tools = EnginePort::new(&engine);
    let mut clock = Clock {
        session: session.clone(),
        started,
        work_ends: started + work,
        cutoff,
    };
    let run = desk.runs.fetch_add(1, Ordering::Relaxed);
    let record = desk.records.join(run.to_string());
    let mut store = DirStore::open(record.join("store")).map_err(|e| e.to_string())?;
    session.log(&format!(
        "om-ple: run opens (model={}, identity={}, work_sec={}, tools={})",
        settings.model,
        model.identity(),
        work.as_secs(),
        plan.parts().tools.len()
    ));
    let ran = if gated {
        let mut check = FinishCheck::new(session.clone(), deliverables.clone());
        run_loop_verified(
            &plan, &mut model, &mut tools, &mut clock, &mut store, &mut check,
        )
    } else {
        run_loop(&plan, &mut model, &mut tools, &mut clock, &mut store)
    };
    if desk.keep {
        let log = ran.as_ref().map_or_else(|abort| &abort.log, |run| &run.log);
        keep_run(session, &record, &plan, log);
    }
    let run = ran.map_err(|e| e.to_string())?;
    session.log(&format!(
        "om-ple: run closes (outcome={:?}, turns={}, tool_calls={}, tokens={}, faults={})",
        run.outcome,
        run.turns,
        run.tool_calls,
        run.tokens,
        run.faults.len()
    ));
    match run.summary {
        Some((_, bytes)) if !bytes.is_empty() => Ok(String::from_utf8_lossy(&bytes).into_owned()),
        _ => Err(format!(
            "the run ended with no summary (outcome={:?}, turns={}); what it wrote is in the working directory.{}",
            run.outcome,
            run.turns,
            deliverables::status(session, &deliverables)
        )),
    }
}
