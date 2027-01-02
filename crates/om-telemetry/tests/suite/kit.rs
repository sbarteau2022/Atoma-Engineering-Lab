//! Run folders for the tests: made by the real loop, laid out as `om-loop`
//! lays them out (`plan.bin`, `loop.log`, `loop.head`, `run.txt`, `store/`).
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18); the
//! hand-built model and clock follow `crates/om-harness/tests/suite/agent_kit.rs`.

use om_harness::ir::harness::{CapabilitySet, Digest32};
use om_harness::ir::harness_loop::{
    ArchivePolicy, ArgValue, CallArgs, CallRef, Confinement, FinishVerifier, LaterTool, LoopBudget,
    LoopPlan, LoopPlanParts, LoopTexts, ModelFailureKind, ModelReply, ModelRequest, NativeCall,
    ParamDecl, ParamType, ProcessTool, RetryPolicy, Sampling, StopReason, TokenCeiling, ToolDecl,
    ToolOffer, ToolTarget, TurnPolicy, TurnSource, Usage,
};
use om_harness::{
    run_loop, run_loop_verified, sha256, DirStore, Engine, EnginePort, LoopRun, ModelError,
    ModelPort, ProcessConfig, ProcessExecutor, Reading, RunControl, VerifierPort, VerifyAnswer,
};
use om_ir::OmError;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A directory removed when dropped.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "om-telemetry-test-{}-{n}-{tag}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).ok();
    }
}

pub fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// A run recorded on a real model, in `evidence/m1/harness/`.
pub fn evidence(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/m1/harness")
        .join(name)
}

/// The three runs recorded on a real model.
pub fn recorded_runs() -> Vec<PathBuf> {
    ["three-step", "finish-beside", "no-executor"]
        .into_iter()
        .map(evidence)
        .collect()
}

// ------------------------------------------------------------ hand-built model

pub struct Scripted {
    script: VecDeque<Result<ModelReply, ModelError>>,
}

impl Scripted {
    pub fn new(script: Vec<Result<ModelReply, ModelError>>) -> Scripted {
        Scripted {
            script: script.into(),
        }
    }
}

impl ModelPort for Scripted {
    fn identity(&self) -> Digest32 {
        Digest32([7; 32])
    }

    fn context_window(&self) -> Option<u32> {
        Some(1000)
    }

    fn complete(&mut self, _request: &ModelRequest, _wall: u64) -> Result<ModelReply, ModelError> {
        self.script
            .pop_front()
            .expect("the hand-built case has no reply left")
    }
}

pub struct Ticking {
    now: u64,
    step: u64,
}

impl RunControl for Ticking {
    fn read(&mut self) -> Reading {
        self.now += self.step;
        Reading {
            elapsed_millis: self.now,
            cancelled: false,
        }
    }

    fn pause(&mut self, _millis: u64) {}
}

struct Verifier(VecDeque<VerifyAnswer>);

impl VerifierPort for Verifier {
    fn verify(&mut self, _name: &[u8], _summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        self.0
            .pop_front()
            .ok_or_else(|| OmError::Refused("the scripted verifier was asked again".to_string()))
    }
}

pub fn usage(prompt: u32, completion: u32) -> Usage {
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
    }
}

pub fn calling(calls: Vec<NativeCall>, u: Usage) -> ModelReply {
    ModelReply {
        text: Vec::new(),
        calls,
        stop: StopReason::ToolCalls,
        truncated: false,
        usage: u,
        raw: Vec::new(),
        reasoning: None,
    }
}

/// A call whose arguments are strict JSON of these string members.
pub fn call(id: &str, name: &str, members: &[(&str, &str)]) -> NativeCall {
    let mut values: Vec<(Vec<u8>, ArgValue)> = members
        .iter()
        .map(|(n, v)| (n.as_bytes().to_vec(), ArgValue::Str(v.as_bytes().to_vec())))
        .collect();
    values.sort_by(|a, b| a.0.cmp(&b.0));
    let body: Vec<String> = members
        .iter()
        .map(|(n, v)| (*n, *v))
        .collect::<std::collections::BTreeMap<_, _>>()
        .into_iter()
        .map(|(n, v)| format!("\"{n}\":\"{v}\""))
        .collect();
    let forward = format!("{{{}}}", body.join(","));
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

pub fn recall_call(id: &str, archive: i64, message: i64) -> NativeCall {
    let forward = format!("{{\"archive\":{archive},\"message\":{message}}}");
    NativeCall {
        call: CallRef {
            id: id.as_bytes().to_vec(),
            name: b"recall".to_vec(),
            raw_arguments: forward.clone().into_bytes(),
        },
        args: CallArgs::Parsed {
            values: vec![
                (b"archive".to_vec(), ArgValue::Int(archive)),
                (b"message".to_vec(), ArgValue::Int(message)),
            ],
            forward: forward.into_bytes(),
        },
    }
}

fn str_param(name: &str, required: bool) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Str { max_bytes: 1000 },
        description: format!("the {name}").into_bytes(),
        required,
        default: None,
        format: None,
    }
}

fn int_param(name: &str, hi: i64) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Int { lo: 0, hi },
        description: format!("the {name}").into_bytes(),
        required: true,
        default: None,
        format: None,
    }
}

fn echo_tool(name: &str, confinement: Confinement) -> ToolDecl {
    ToolDecl {
        offer: ToolOffer {
            name: name.as_bytes().to_vec(),
            description: format!("the {name} tool").into_bytes(),
            params: vec![str_param("text", true)],
        },
        target: ToolTarget::Process(ProcessTool {
            program: b"/bin/echo".to_vec(),
            fixed_args: Vec::new(),
            confinement,
            max_calls: 100,
            wall_millis: 20_000,
            max_output_bytes: 4096,
        }),
    }
}

/// finish, echo and guarded (echo that refuses the argument `forbidden`).
pub fn parts() -> LoopPlanParts {
    LoopPlanParts {
        system: b"You are a worker.".to_vec(),
        task: b"Do the task.".to_vec(),
        tools: vec![
            ToolDecl {
                offer: ToolOffer {
                    name: b"finish".to_vec(),
                    description: b"end the task".to_vec(),
                    params: vec![str_param("summary", false)],
                },
                target: ToolTarget::Finish,
            },
            echo_tool("echo", Confinement::Unconfined),
            echo_tool(
                "guarded",
                Confinement::DenyArguments(vec![b"forbidden".to_vec()]),
            ),
        ],
        sampling: Sampling {
            temperature_milli: 200,
            top_p_milli: 950,
            max_output_tokens: 256,
            seed: None,
        },
        budget: LoopBudget {
            max_turns: 40,
            max_tool_calls: 50,
            tokens: TokenCeiling::Unlimited,
            wall_millis: 600_000,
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

pub fn with_archive(mut p: LoopPlanParts) -> LoopPlanParts {
    p.tools.push(ToolDecl {
        offer: ToolOffer {
            name: b"recall".to_vec(),
            description: b"read back an archived message exactly".to_vec(),
            params: vec![int_param("archive", 1000), int_param("message", 65535)],
        },
        target: ToolTarget::Recall,
    });
    p.archive = Some(ArchivePolicy {
        trigger_permille: 600,
        keep_recent_turns: 2,
        pointer_text: b"Earlier messages were archived unchanged.".to_vec(),
    });
    p
}

pub fn with_verifier(mut p: LoopPlanParts) -> LoopPlanParts {
    p.verifier = Some(FinishVerifier {
        name: b"engineering_verify".to_vec(),
    });
    p
}

// ---------------------------------------------------------------- run folders

fn hex(d: &Digest32) -> String {
    format!("{d}\n")
}

/// Runs the real loop and writes the folder as `om-loop` writes it.
fn record_with(
    root: &Path,
    name: &str,
    parts: LoopPlanParts,
    script: Vec<Result<ModelReply, ModelError>>,
    verdicts: Option<Vec<VerifyAnswer>>,
    step: u64,
) -> (PathBuf, LoopRun) {
    let folder = root.join(name);
    let work = folder.join("work");
    fs::create_dir_all(&work).unwrap();
    let plan = LoopPlan::new(parts).unwrap();
    let engine = Engine::with_executor(
        ProcessExecutor::new(ProcessConfig {
            working_dir: work,
            env: vec![(b"PATH".to_vec(), b"/usr/bin:/bin".to_vec())],
            max_output_bytes: 1 << 20,
        })
        .unwrap(),
    );
    let mut store = DirStore::open(folder.join("store")).unwrap();
    let mut model = Scripted::new(script);
    let mut tools = EnginePort::new(&engine);
    let mut clock = Ticking { now: 0, step };
    let run = match verdicts {
        None => run_loop(&plan, &mut model, &mut tools, &mut clock, &mut store),
        Some(v) => run_loop_verified(
            &plan,
            &mut model,
            &mut tools,
            &mut clock,
            &mut store,
            &mut Verifier(v.into()),
        ),
    }
    .unwrap_or_else(|abort| panic!("the loop could not finish: {}", abort.error));
    fs::write(folder.join("plan.bin"), plan.encode()).unwrap();
    let head = run.log.write_new(&folder.join("loop.log")).unwrap();
    fs::write(folder.join("loop.head"), hex(&head)).unwrap();
    fs::write(
        folder.join("run.txt"),
        format!("outcome: {:?}\nlog_head: {head}\n", run.outcome),
    )
    .unwrap();
    assert_eq!(
        sha256(&plan.encode()),
        sha256(&fs::read(folder.join("plan.bin")).unwrap())
    );
    (folder, run)
}

/// A shell-free run: an echo, then a finish.
pub fn echo_then_finish(root: &Path, name: &str) -> PathBuf {
    record_with(
        root,
        name,
        parts(),
        vec![
            Ok(calling(
                vec![call("e1", "echo", &[("text", "alpha")])],
                usage(10, 5),
            )),
            Ok(calling(
                vec![call("f", "finish", &[("summary", "done")])],
                usage(20, 5),
            )),
        ],
        None,
        10,
    )
    .0
}

/// A failed model call retried; a call to a tool the plan does not offer; a
/// call the tool's deny list refuses; a call past the run's call budget.
pub fn retries_and_refusals(root: &Path, name: &str) -> PathBuf {
    let mut p = parts();
    p.budget.max_tool_calls = 1;
    record_with(
        root,
        name,
        p,
        vec![
            Err(ModelError::new(ModelFailureKind::RateLimited, "slow down")),
            Ok(calling(
                vec![
                    call("u1", "nope", &[("text", "x")]),
                    call("g1", "guarded", &[("text", "forbidden")]),
                    call("e1", "echo", &[("text", "one")]),
                    call("e2", "echo", &[("text", "two")]),
                ],
                usage(30, 9),
            )),
            Ok(calling(
                vec![call("f", "finish", &[("summary", "done")])],
                usage(60, 4),
            )),
        ],
        None,
        7,
    )
    .0
}

/// A model that fails in a way that is not retried: the run ends with the
/// outcome `model_failed_auth`.
pub fn model_fails(root: &Path, name: &str) -> PathBuf {
    record_with(
        root,
        name,
        parts(),
        vec![Err(ModelError::new(ModelFailureKind::Auth, "401"))],
        None,
        5,
    )
    .0
}

/// A `finish` the verifier refuses, then one it passes.
pub fn verified_finish(root: &Path, name: &str) -> PathBuf {
    record_with(
        root,
        name,
        with_verifier(parts()),
        vec![
            Ok(calling(
                vec![call("f1", "finish", &[("summary", "first")])],
                usage(10, 3),
            )),
            Ok(calling(
                vec![call("f2", "finish", &[("summary", "second")])],
                usage(20, 3),
            )),
        ],
        Some(vec![
            VerifyAnswer::Fail(b"not yet".to_vec()),
            VerifyAnswer::Pass(b"checked".to_vec()),
        ]),
        9,
    )
    .0
}

/// Four echoes, the last reporting a large prompt: the loop archives, recalls
/// one archived result and finishes (packet PH-1).
pub fn archived(root: &Path, name: &str) -> PathBuf {
    record_with(
        root,
        name,
        with_archive(parts()),
        vec![
            Ok(calling(
                vec![call("e1", "echo", &[("text", "alpha")])],
                usage(100, 5),
            )),
            Ok(calling(
                vec![call("e2", "echo", &[("text", "beta")])],
                usage(150, 5),
            )),
            Ok(calling(
                vec![call("e3", "echo", &[("text", "gamma")])],
                usage(200, 5),
            )),
            Ok(calling(
                vec![call("e4", "echo", &[("text", "delta")])],
                usage(500, 5),
            )),
            Ok(calling(vec![recall_call("r1", 1, 1)], usage(300, 5))),
            Ok(calling(
                vec![call("f", "finish", &[("summary", "done")])],
                usage(320, 5),
            )),
        ],
        None,
        10,
    )
    .0
}

/// The first `keep` entries of a finished folder's chain, as the partial
/// chain of a run that was cut off (`loop.partial.log` and its head).
pub fn cut_off(from: &Path, to: &Path, keep: usize) {
    copy_dir(from, to);
    fs::remove_file(to.join("loop.log")).unwrap();
    fs::remove_file(to.join("loop.head")).unwrap();
    let bytes = fs::read(from.join("loop.log")).unwrap();
    let mut pos = 13; // "om-loop-log" and the u16 version
    let mut last = Digest32::ZERO;
    for _ in 0..keep {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let digest_at = pos + 4 + len;
        last = Digest32(bytes[digest_at..digest_at + 32].try_into().unwrap());
        pos = digest_at + 32;
    }
    fs::write(to.join("loop.partial.log"), &bytes[..pos]).unwrap();
    fs::write(to.join("loop.partial.head"), hex(&last)).unwrap();
}

/// One of each scenario, plus the three recorded runs; the folders of the
/// generated ones are under `root`.
pub fn all_folders(root: &Path) -> Vec<PathBuf> {
    let finished = echo_then_finish(root, "echo-then-finish");
    cut_off(&finished, &root.join("cut-off"), 4);
    let mut all = vec![
        finished,
        retries_and_refusals(root, "retries-and-refusals"),
        model_fails(root, "model-fails"),
        verified_finish(root, "verified-finish"),
        archived(root, "archived"),
        root.join("cut-off"),
    ];
    all.extend(recorded_runs());
    all
}

/// A model that is rate limited until the plan's four attempts are spent.
pub fn model_gives_up(root: &Path, name: &str) -> PathBuf {
    let refused = || Err(ModelError::new(ModelFailureKind::RateLimited, "slow down"));
    record_with(
        root,
        name,
        parts(),
        vec![refused(), refused(), refused(), refused()],
        None,
        5,
    )
    .0
}

/// A session of three user turns, listed: `guarded` is offered from the
/// second and `echo` from the third. Each turn is handed back by the yield
/// tool.
pub fn later_tools(root: &Path, name: &str) -> PathBuf {
    let mut p = parts();
    p.tools.push(ToolDecl {
        offer: ToolOffer {
            name: b"yield_turn".to_vec(),
            description: b"hand the turn back to the user".to_vec(),
            params: vec![str_param("reply", false)],
        },
        target: ToolTarget::Yield,
    });
    p.policy.prefix_stable = true;
    p.policy.turns = Some(TurnPolicy {
        source: TurnSource::Listed(vec![b"again".to_vec(), b"once more".to_vec()]),
        text_yields: false,
        later_tools: [("echo", 3), ("guarded", 2)]
            .map(|(name, from_turn)| LaterTool {
                name: name.as_bytes().to_vec(),
                from_turn,
            })
            .to_vec(),
        no_finish: false,
    });
    let yielding = |id: &str| {
        Ok(calling(
            vec![call(id, "yield_turn", &[("reply", "done")])],
            usage(10, 3),
        ))
    };
    record_with(
        root,
        name,
        p,
        vec![yielding("y1"), yielding("y2"), yielding("y3")],
        None,
        5,
    )
    .0
}
