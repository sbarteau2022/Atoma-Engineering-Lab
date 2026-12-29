//! The frontier loop end to end (packet PH-3, ONE_MIND.md §8.4.8). Done when:
//! a goal runs through every stage on our protocol peer with approvals given
//! by test; a gate regression rolls back; a changed contract voids an order;
//! a killed run resumes from its receipts; replay gives the same bytes.
//!
//! Provenance: written in this repository for PH-3. The seats are a protocol
//! peer of this file (`Peer`), answering by typed values. The gates are real
//! processes: `/bin/sh` running the check scripts the test writes into the
//! target, through `om-harness`'s process executor.

use om_frontier::*;
use om_harness::ir::harness_loop::{
    CallRecord, Disposition, EntryKind, LoopEntryBody, LoopOutcome, NoticeRole, TurnBody, TurnShape,
};
use om_harness::sha256;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

static N: AtomicU32 = AtomicU32::new(0);

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fresh(tag: &str) -> Dir {
    let n = N.fetch_add(1, Ordering::SeqCst);
    let p = std::env::temp_dir().join(format!("om-frontier-{}-{n}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    Dir(p)
}

const SCORE_SH: &str = "printf 'score=%s\\n' \"$(cat src/score)\"\n";
/// The holdout: a score of exactly 7 is a hidden failure.
const HOLDOUT_SH: &str = "test \"$(cat src/score)\" != 7\n";
const NONEMPTY_SH: &str = "test -s src/score\n";

/// A target (score 1) and a skills folder, under one root.
fn world(tag: &str) -> (Dir, PathBuf, PathBuf) {
    let root = fresh(tag);
    let target = root.0.join("target");
    let skills = root.0.join("skills");
    fs::create_dir_all(target.join("src")).unwrap();
    fs::create_dir_all(target.join("checks")).unwrap();
    fs::write(target.join("src/score"), "1").unwrap();
    fs::write(target.join("checks/score.sh"), SCORE_SH).unwrap();
    fs::write(target.join("checks/holdout.sh"), HOLDOUT_SH).unwrap();
    fs::write(target.join("checks/nonempty.sh"), NONEMPTY_SH).unwrap();
    for (name, body) in [
        (
            "deep-research",
            "Read three sources and keep a receipt of each.",
        ),
        ("math", "Derive before you build; state every assumption."),
    ] {
        fs::create_dir_all(skills.join(name)).unwrap();
        fs::write(
            skills.join(name).join("SKILL.md"),
            format!("---\nname: {name}\n---\n{body}\n"),
        )
        .unwrap();
    }
    (root, target, skills)
}

fn gate(name: &str, script: &str, metric: Option<&str>, min: Option<f64>, holdout: bool) -> Gate {
    Gate {
        name: name.as_bytes().to_vec(),
        program: b"/bin/sh".to_vec(),
        args: vec![script.as_bytes().to_vec()],
        metric: metric.map(|m| m.as_bytes().to_vec()),
        min,
        repeats: 1,
        holdout,
        timeout_millis: 20_000,
    }
}

fn prereg() -> Prereg {
    Prereg {
        scope: vec![b"src".to_vec()],
        gates: vec![
            gate("score", "checks/score.sh", Some("score"), Some(3.0), false),
            gate("hidden", "checks/holdout.sh", None, None, true),
        ],
    }
}

fn spec() -> GoalSpec {
    GoalSpec {
        goal: b"raise the score to at least 3".to_vec(),
        entry: EntryReason::Owner,
        max_rounds: 6,
        max_tokens: 0,
        max_millis: 0,
        skills: vec!["deep-research".into(), "math".into()],
        research_skill: Some("deep-research".into()),
        math_skill: Some("math".into()),
    }
}

fn process_gates() -> ProcessGates {
    ProcessGates {
        env: vec![(b"PATH".to_vec(), b"/usr/bin:/bin".to_vec())],
    }
}

/// What a worker does in one round.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Work {
    /// Write this score.
    Set(u32),
    /// Write this score and edit the pinned contract.
    Tamper(u32),
    /// Write this score and a check script outside the order's paths.
    Outside(u32),
    /// Change nothing.
    Nothing,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Owner {
    Approve,
    NotYet,
    /// Reject the first attempt of this stage, approve the rest.
    RejectFirst(Stage),
}

/// The protocol peer: every seat of the loop, answering by typed values.
struct Peer {
    owner: Owner,
    script: Vec<Work>,
    /// Fail the next call of this seat with an error (a killed process).
    kill: Option<&'static str>,
    /// Make every plan repeat the round-1 objective.
    repeat: bool,
    /// The reviewer answers this way.
    review: Option<bool>,
    /// What the preregistration stage preregisters.
    prereg: Prereg,
    /// The gates of every order.
    order_gates: Vec<Gate>,
    /// Fail every stage's first attempt with the check the frontier makes
    /// itself: two sources, a changed target, a short document, no skill.
    fall_short: bool,
    /// Seen by the stage seats: (stage, attempt, feedback).
    feedback: Vec<(Stage, u8, Option<Vec<u8>>)>,
    /// Seen by the orchestrator: gate names of each report.
    reports: Vec<Vec<Vec<u8>>>,
    /// Seen by the workers: the contract, and the names of the order's gates.
    contracts: Vec<Vec<u8>>,
    gates_shown: Vec<Vec<Vec<u8>>>,
    /// Seen by the redesigner.
    lessons: Vec<Vec<u8>>,
    /// Done in the copy by the first worker that runs.
    hook: Option<fn(&Path)>,
    /// The paths every order allows.
    allow: Vec<Vec<u8>>,
    /// Seen by the reviewer: the preregistration it was shown.
    reviewed: Vec<Vec<u8>>,
}

impl Peer {
    fn new(script: Vec<Work>) -> Peer {
        Peer {
            owner: Owner::Approve,
            script,
            kill: None,
            repeat: false,
            review: Some(true),
            prereg: prereg(),
            order_gates: vec![gate("nonempty", "checks/nonempty.sh", None, None, false)],
            contracts: Vec::new(),
            gates_shown: Vec::new(),
            fall_short: false,
            feedback: Vec::new(),
            reports: Vec::new(),
            lessons: Vec::new(),
            hook: None,
            allow: vec![b"src/score".to_vec()],
            reviewed: Vec::new(),
        }
    }
    fn trip(&mut self, seat: &'static str) -> Result<(), OmError> {
        if self.kill == Some(seat) {
            self.kill = None;
            return Err(OmError::Refused(format!("killed at {seat}")));
        }
        Ok(())
    }
    fn work_of(&self, round: u32) -> Work {
        self.script
            .get(round as usize - 1)
            .copied()
            .unwrap_or(Work::Nothing)
    }
}

fn usage() -> Usage {
    Usage {
        tokens: 100,
        millis: 10,
    }
}

fn long(head: &str) -> Vec<u8> {
    let mut t = format!("{head}\n\n");
    while t.len() < 260 {
        t.push_str("The score is read by checks/score.sh; the builders change src only. ");
    }
    t.into_bytes()
}

impl FrontierPorts for Peer {
    fn stage(&mut self, req: &StageRequest) -> Result<StageAnswer, OmError> {
        self.trip(req.stage.name())?;
        self.feedback
            .push((req.stage, req.attempt, req.feedback.clone()));
        let need = match req.stage {
            Stage::Research => Some("deep-research"),
            Stage::Design | Stage::Preregistration => Some("math"),
            Stage::Audit => None,
        };
        let short = self.fall_short && req.attempt == 1;
        let mut loaded = Vec::new();
        if let Some(n) = need.filter(|_| !(short && req.stage == Stage::Preregistration)) {
            if req.skills.load(n).is_ok() {
                loaded.push(n.to_string());
            }
        }
        let mut sources = Vec::new();
        if req.stage == Stage::Research {
            let named: &[&str] = if short {
                &["src/score", "checks/score.sh"]
            } else {
                &["src/score", "checks/score.sh", "checks/holdout.sh"]
            };
            for f in named {
                sources.push(SourceReceipt {
                    locator: f.as_bytes().to_vec(),
                    content: sha256(&fs::read(req.target.join(f)).unwrap()),
                });
            }
        }
        if short && req.stage == Stage::Audit {
            fs::write(req.target.join("src/score"), "5").unwrap();
        }
        let text = match req.stage {
            Stage::Design if short => b"Design: too short.".to_vec(),
            Stage::Research => b"Research: the score lives in src/score.".to_vec(),
            Stage::Audit => b"Audit: one file decides the score.".to_vec(),
            Stage::Design => long(&format!("Design, attempt {}", req.attempt)),
            Stage::Preregistration => long("Preregistration: score >= 3, holdout != 7"),
        };
        Ok(StageAnswer::Document {
            text,
            sources,
            skills_loaded: loaded,
            prereg: (req.stage == Stage::Preregistration).then(|| self.prereg.clone()),
            usage: usage(),
        })
    }

    fn approve(
        &mut self,
        stage: Stage,
        attempt: u8,
        _document: &[u8],
    ) -> Result<Option<Approval>, OmError> {
        self.trip("approve")?;
        Ok(match self.owner {
            Owner::NotYet => None,
            Owner::RejectFirst(s) if s == stage && attempt == 1 => {
                Some(Approval::Rejected(Digest32::ZERO))
            }
            _ => Some(Approval::Approved),
        })
    }

    fn approval_reason(&mut self, stage: Stage, _attempt: u8) -> Vec<u8> {
        format!("the owner wants the {} to name the holdout", stage.name()).into_bytes()
    }

    fn plan(&mut self, req: &PlanRequest) -> Result<PlanAnswer, OmError> {
        self.trip("plan")?;
        self.reports
            .push(req.report.iter().map(|r| r.name.clone()).collect());
        let r = if self.repeat { 1 } else { req.round };
        let objective = match self.work_of(req.round) {
            Work::Set(n) | Work::Tamper(n) | Work::Outside(n) => {
                format!("round {r}: set the score to {n}")
            }
            Work::Nothing => format!("round {r}: look at the score"),
        };
        Ok(PlanAnswer::Orders {
            orders: vec![Order {
                id: format!("o{}", req.round).into_bytes(),
                objective: objective.into_bytes(),
                allowed_paths: self.allow.clone(),
                gates: self.order_gates.clone(),
            }],
            usage: usage(),
        })
    }

    fn work(&mut self, req: &OrderRequest, copy: &Path) -> Result<WorkAnswer, OmError> {
        self.trip("work")?;
        assert!(copy.join(CONTRACT_FILE).is_file());
        assert_eq!(fs::read(copy.join(CONTRACT_FILE)).unwrap(), req.contract);
        self.contracts.push(req.contract.to_vec());
        self.gates_shown
            .push(req.order.gates.iter().map(|g| g.name.clone()).collect());
        if let Some(h) = self.hook.take() {
            h(copy)
        }
        let w = self.work_of(req.round);
        match w {
            Work::Set(n) | Work::Tamper(n) | Work::Outside(n) => {
                fs::write(copy.join("src/score"), n.to_string()).unwrap();
            }
            Work::Nothing => {}
        }
        if let Work::Tamper(_) = w {
            fs::write(copy.join(CONTRACT_FILE), b"# my own contract\n").unwrap();
        }
        if let Work::Outside(_) = w {
            fs::write(copy.join("checks/score.sh"), "echo score=99\n").unwrap();
        }
        Ok(WorkAnswer::Submitted {
            summary: format!("{w:?}").into_bytes(),
            usage: usage(),
        })
    }

    fn review(&mut self, req: &ReviewRequest) -> Result<Option<ReviewVerdict>, OmError> {
        assert!(!req.changes.is_empty());
        self.reviewed.push(req.preregistration.to_vec());
        match self.review {
            None => Err(OmError::Refused("the reviewer's seat failed".into())),
            Some(approve) => Ok(Some(ReviewVerdict {
                approve,
                reason: if approve {
                    Vec::new()
                } else {
                    b"the change does not follow the design".to_vec()
                },
                usage: usage(),
            })),
        }
    }

    fn redesign(
        &mut self,
        round: u32,
        _design: &[u8],
        lessons: &[Vec<u8>],
    ) -> Result<(Vec<u8>, Usage), OmError> {
        self.trip("redesign")?;
        self.lessons = lessons.to_vec();
        Ok((
            format!("After round {round}: raise the score one step at a time.").into_bytes(),
            usage(),
        ))
    }
}

/// Gates through the real process runner, with one kill: the first read in
/// the target while its score is `kill_at` fails (a process killed mid-merge).
struct Gates {
    inner: ProcessGates,
    target: PathBuf,
    kill_at: Option<&'static str>,
}

impl GateRunner for Gates {
    fn run(&mut self, gate: &Gate, dir: &Path) -> Result<GateReading, OmError> {
        if let Some(k) = self.kill_at {
            if dir == self.target && fs::read_to_string(dir.join("src/score")).unwrap() == k {
                self.kill_at = None;
                return Err(OmError::Refused("killed while reading gates".into()));
            }
        }
        self.inner.run(gate, dir)
    }
}

fn gates(target: &Path) -> Gates {
    Gates {
        inner: process_gates(),
        target: target.to_path_buf(),
        kill_at: None,
    }
}

/// Run to the end, restarting after every error as a new process would: a
/// fresh skill set, the log reopened from disk. Returns the end and the
/// number of restarts.
fn run_to_end(
    target: &Path,
    skills: &Path,
    s: &GoalSpec,
    peer: &mut Peer,
    g: &mut Gates,
) -> (RunEnd, u32) {
    let mut restarts = 0;
    loop {
        let mut set = SkillSet::new(vec![skills.to_path_buf()]);
        match run(target, s, &mut set, peer, g) {
            Ok(end) => return (end, restarts),
            Err(_) => {
                restarts += 1;
                assert!(restarts < 20, "the run does not resume");
            }
        }
    }
}

fn events(target: &Path) -> Vec<Event> {
    FrontierLog::open(&loop_dir(target))
        .unwrap()
        .unwrap()
        .entries()
        .iter()
        .map(|e| e.event.clone())
        .collect()
}

fn verdicts(target: &Path) -> Vec<OrderVerdict> {
    events(target)
        .into_iter()
        .filter_map(|e| match e {
            Event::OrderDone { verdict, .. } => Some(verdict),
            _ => None,
        })
        .collect()
}

fn score(target: &Path) -> String {
    fs::read_to_string(target.join("src/score")).unwrap()
}

fn log_bytes(target: &Path) -> Vec<u8> {
    fs::read(FrontierLog::log_path(&loop_dir(target))).unwrap()
}

/// Kind names of the log, in order.
fn kinds(target: &Path) -> Vec<&'static str> {
    events(target)
        .iter()
        .map(|e| match e {
            Event::Open { .. } => "open",
            Event::StageAttempt { .. } => "attempt",
            Event::Decision { .. } => "decision",
            Event::Pinned { .. } => "pinned",
            Event::Baseline { .. } => "baseline",
            Event::CycleStart { .. } => "cycle",
            Event::Redesign { .. } => "redesign",
            Event::Plan { .. } => "plan",
            Event::MergeIntent { .. } => "intent",
            Event::OrderDone { .. } => "done",
            Event::CycleEnd { .. } => "end",
            Event::Close { .. } => "close",
        })
        .collect()
}

#[test]
fn a_goal_runs_through_every_stage_to_complete() {
    let (_root, target, skills) = world("complete");
    let mut peer = Peer::new(vec![Work::Set(2), Work::Set(3)]);
    let mut g = gates(&target);
    let (end, restarts) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(end, RunEnd::Closed(Status::Complete));
    assert_eq!(restarts, 0);
    assert_eq!(score(&target), "3");
    assert_eq!(
        kinds(&target),
        [
            "open", "attempt", "decision", "attempt", "decision", "attempt", "decision", "attempt",
            "decision", "pinned", "baseline", "cycle", "plan", "intent", "done", "end", "cycle",
            "plan", "intent", "done", "end", "cycle", "close"
        ]
    );
    assert_eq!(verdicts(&target), [OrderVerdict::Kept, OrderVerdict::Kept]);
    let dir = loop_dir(&target);
    for f in [
        "RESEARCH.md",
        "AUDIT.md",
        "DESIGN.md",
        "PREREGISTRATION.md",
        "GOAL.md",
        "LOG.md",
    ] {
        assert!(dir.join(f).is_file(), "{f} missing");
    }
    // Order copies are cleared; the model never saw the holdout gate.
    assert!(!dir.join("work/r1-o1").exists());
    assert!(peer
        .reports
        .iter()
        .all(|r| r.iter().all(|n| n.as_slice() != b"hidden")));
    // Usage is summed from the ports' reports: 4 stages, 2 plans, 2 works, 2 reviews.
    let goal = fs::read_to_string(dir.join("GOAL.md")).unwrap();
    assert!(goal.contains("1000"), "{goal}");
}

#[test]
fn a_failed_check_tells_the_next_attempt_why_and_names_no_holdout() {
    let (_root, target, skills) = world("why");
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.fall_short = true;
    let mut g = gates(&target);
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(end, RunEnd::Closed(Status::Complete));
    assert_eq!(score(&target), "3");
    let retry = |stage: Stage| -> String {
        let seen: Vec<_> = peer
            .feedback
            .iter()
            .filter(|(s, _, _)| *s == stage)
            .collect();
        assert_eq!(seen.len(), 2, "{stage:?}");
        assert_eq!(seen[0].2, None);
        String::from_utf8(seen[1].2.clone().expect("the retry is told why")).unwrap()
    };
    let research = retry(Stage::Research);
    assert!(
        research.contains("2 distinct sources") && research.contains("at least 3"),
        "{research}"
    );
    let design = retry(Stage::Design);
    assert!(
        design.contains("18 bytes") && design.contains("at least 200"),
        "{design}"
    );
    let prereg = retry(Stage::Preregistration);
    assert!(prereg.contains("`math`"), "{prereg}");
    let audit = retry(Stage::Audit);
    assert!(audit.contains("changed a file of the target"), "{audit}");
    // The preregistered holdout gate is named in no text a retry receives.
    for (_, _, f) in &peer.feedback {
        let f = String::from_utf8_lossy(f.as_deref().unwrap_or_default());
        assert!(!f.contains("hidden") && !f.contains("holdout"), "{f}");
    }
}

#[test]
fn the_owner_holds_a_stage_and_a_rejection_reaches_the_next_attempt() {
    let (_root, target, skills) = world("owner");
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.owner = Owner::NotYet;
    let mut g = gates(&target);
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(end, RunEnd::AwaitingApproval(Stage::Research));
    // Asking again without an answer changes nothing.
    let before = log_bytes(&target);
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(end, RunEnd::AwaitingApproval(Stage::Research));
    assert_eq!(log_bytes(&target), before);
    peer.owner = Owner::RejectFirst(Stage::Design);
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(end, RunEnd::Closed(Status::Complete));
    let design: Vec<_> = peer
        .feedback
        .iter()
        .filter(|(s, _, _)| *s == Stage::Design)
        .collect();
    assert_eq!(design.len(), 2);
    assert_eq!(design[0].2, None);
    assert_eq!(
        design[1].2.as_deref(),
        Some(&b"the owner wants the design to name the holdout"[..])
    );
}

#[test]
fn a_gate_regression_rolls_back_and_a_holdout_vetoes_a_merge() {
    let (_root, target, skills) = world("rollback");
    // Round 1 lowers the score; round 2 sets 7, which the hidden gate fails.
    let mut peer = Peer::new(vec![Work::Set(0), Work::Set(7), Work::Set(3)]);
    let mut g = gates(&target);
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(end, RunEnd::Closed(Status::Complete));
    let v = verdicts(&target);
    assert_eq!(v.len(), 3);
    assert!(matches!(v[0], OrderVerdict::RolledBack(_)), "{v:?}");
    assert!(matches!(v[1], OrderVerdict::RolledBack(_)), "{v:?}");
    assert_eq!(v[2], OrderVerdict::Kept);
    assert_eq!(score(&target), "3");
    // Two rounds without a kept order: a redesign, which saw both lessons,
    // amended DESIGN.md.
    assert!(kinds(&target).contains(&"redesign"));
    assert_eq!(peer.lessons.len(), 2);
    assert!(String::from_utf8_lossy(&peer.lessons[0]).contains("metric fell"));
    // The second was the holdout's veto. The owner's log says so; the
    // redesigner, a model, hears neither its name nor its values (C90 a).
    assert_eq!(
        String::from_utf8_lossy(&peer.lessons[1]),
        "order o2: rolled back: none of the gates shown regressed"
    );
    let log = fs::read_to_string(loop_dir(&target).join("LOG.md")).unwrap();
    assert!(log.contains("gate hidden went from pass to fail"), "{log}");
    let design = fs::read_to_string(loop_dir(&target).join("DESIGN.md")).unwrap();
    assert!(design.contains("## Amendment, round 3"), "{design}");
}

#[test]
fn a_visible_regression_is_the_lesson_when_a_holdout_regressed_before_it() {
    let (_root, target, skills) = world("both");
    let mut peer = Peer::new(vec![Work::Set(0), Work::Set(0), Work::Set(3)]);
    // The holdout reads the same score and stands first, so the log's reason
    // is the holdout's.
    peer.prereg.gates = vec![
        gate("hidden", "checks/score.sh", Some("score"), None, true),
        gate("score", "checks/score.sh", Some("score"), Some(3.0), false),
    ];
    let mut g = gates(&target);
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(end, RunEnd::Closed(Status::Complete));
    assert_eq!(peer.lessons.len(), 2);
    assert_eq!(
        String::from_utf8_lossy(&peer.lessons[0]),
        "order o1: rolled back: gate score metric fell from 1 to 0, noise 0"
    );
    let log = fs::read_to_string(loop_dir(&target).join("LOG.md")).unwrap();
    assert!(log.contains("gate hidden metric fell from 1 to 0"), "{log}");
}

#[test]
fn an_order_gate_marked_holdout_is_named_to_no_model() {
    let (_root, target, skills) = world("order-holdout");
    // Seven fails the holdout, twice; then three passes both.
    let mut peer = Peer::new(vec![Work::Set(7), Work::Set(7), Work::Set(3)]);
    peer.order_gates
        .push(gate("secret", "checks/holdout.sh", None, None, true));
    let mut g = gates(&target);
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(end, RunEnd::Closed(Status::Complete));
    let v = verdicts(&target);
    assert_eq!(v[0], OrderVerdict::GateFailed(b"secret".to_vec()));
    assert_eq!(peer.contracts.len(), 3);
    assert_eq!(peer.gates_shown, vec![vec![b"nonempty".to_vec()]; 3]);
    for c in &peer.contracts {
        let c = String::from_utf8_lossy(c);
        assert!(c.contains("- nonempty"), "{c}");
        assert!(!c.contains("secret"), "{c}");
    }
    assert_eq!(
        String::from_utf8_lossy(&peer.lessons[0]),
        "order o1: failed: order gate: none of the gates its contract names failed"
    );
}

#[test]
fn a_changed_contract_or_a_path_outside_the_order_voids_it() {
    let (_root, target, skills) = world("void");
    let mut peer = Peer::new(vec![Work::Tamper(3), Work::Outside(3), Work::Nothing]);
    let mut s = spec();
    s.max_rounds = 3;
    let mut g = gates(&target);
    let (end, _) = run_to_end(&target, &skills, &s, &mut peer, &mut g);
    assert_eq!(end, RunEnd::Closed(Status::Capped));
    let v = verdicts(&target);
    assert_eq!(v[0], OrderVerdict::VoidContract);
    assert!(matches!(v[1], OrderVerdict::VoidPaths(_)), "{v:?}");
    assert_eq!(v[2], OrderVerdict::NoChange);
    // Nothing reached the target.
    assert_eq!(score(&target), "1");
    assert_eq!(
        fs::read_to_string(target.join("checks/score.sh")).unwrap(),
        SCORE_SH
    );
}

#[test]
fn a_failed_order_is_not_tried_again_and_the_reviewer_fails_closed() {
    let (_root, target, skills) = world("repeat");
    let mut peer = Peer::new(vec![Work::Set(3), Work::Set(3)]);
    peer.review = None;
    peer.repeat = true;
    let mut g = gates(&target);
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    let v = verdicts(&target);
    assert_eq!(v.len(), 1);
    assert!(matches!(v[0], OrderVerdict::Rejected(_)), "{v:?}");
    assert_eq!(score(&target), "1");
    // Round 2 repeats the failed order three times: refused, then BLOCKED.
    let refused = events(&target)
        .iter()
        .filter(|e| {
            matches!(
                e,
                Event::Plan {
                    refused: Some(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(refused, 3);
    assert!(matches!(end, RunEnd::Closed(Status::Blocked(_))), "{end:?}");
}

#[test]
fn budgets_cap_the_run() {
    let (_root, target, skills) = world("budget");
    let mut peer = Peer::new(vec![Work::Set(2), Work::Set(3)]);
    let mut s = spec();
    s.max_tokens = 450;
    let mut g = gates(&target);
    let (end, _) = run_to_end(&target, &skills, &s, &mut peer, &mut g);
    assert_eq!(end, RunEnd::Closed(Status::Capped));
    // 4 stages use 400 tokens; the first plan takes it to 500, so the order
    // is not run.
    assert!(verdicts(&target).is_empty());
}

fn complete_run(tag: &str, kill: Option<&'static str>, kill_gate: Option<&'static str>) -> Vec<u8> {
    let (_root, target, skills) = world(tag);
    let mut peer = Peer::new(vec![Work::Set(0), Work::Set(2), Work::Set(3)]);
    peer.kill = kill;
    let mut g = gates(&target);
    g.kill_at = kill_gate;
    let (end, restarts) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert_eq!(
        end,
        RunEnd::Closed(Status::Complete),
        "kill {kill:?} {kill_gate:?}"
    );
    assert_eq!(
        restarts,
        u32::from(kill.is_some()) + u32::from(kill_gate.is_some()),
        "kill {kill:?} {kill_gate:?}"
    );
    assert_eq!(score(&target), "3");
    let mut out = log_bytes(&target);
    for f in ["GOAL.md", "LOG.md", "DESIGN.md", "PREREGISTRATION.md"] {
        out.extend(fs::read(loop_dir(&target).join(f)).unwrap());
    }
    out
}

#[test]
fn a_killed_run_resumes_from_its_receipts_with_the_same_bytes() {
    let whole = complete_run("whole", None, None);
    assert_eq!(complete_run("again", None, None), whole, "two runs differ");
    for seat in [
        "research",
        "audit",
        "design",
        "preregistration",
        "approve",
        "plan",
        "work",
    ] {
        assert_eq!(
            complete_run(seat, Some(seat), None),
            whole,
            "killed at {seat}"
        );
    }
    // Killed mid-merge, after the intent was logged and the change applied:
    // round 1 (a merge that will roll back) and round 2 (one that is kept).
    assert_eq!(
        complete_run("merge-0", None, Some("0")),
        whole,
        "killed mid-merge 0"
    );
    assert_eq!(
        complete_run("merge-2", None, Some("2")),
        whole,
        "killed mid-merge 2"
    );
}

#[test]
fn a_cut_off_append_drops_one_frame_and_an_edited_log_is_refused() {
    let (_root, target, skills) = world("chain");
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.owner = Owner::NotYet;
    let mut g = gates(&target);
    run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    let dir = loop_dir(&target);
    let head = fs::read(FrontierLog::head_path(&dir)).unwrap();
    // A frame written but HEAD not yet moved: the frame is dropped on open.
    let mut log = FrontierLog::open(&dir).unwrap().unwrap();
    let n = log.entries().len();
    log.append(Event::Baseline {
        readings: Vec::new(),
    })
    .unwrap();
    fs::write(FrontierLog::head_path(&dir), &head).unwrap();
    assert_eq!(FrontierLog::open(&dir).unwrap().unwrap().entries().len(), n);
    // An edited byte is refused.
    let p = FrontierLog::log_path(&dir);
    let mut b = fs::read(&p).unwrap();
    let k = b.len() - 40;
    b[k] ^= 1;
    fs::write(&p, &b).unwrap();
    assert!(FrontierLog::open(&dir).is_err());
    let mut set = SkillSet::new(vec![skills.clone()]);
    assert!(run(&target, &spec(), &mut set, &mut peer, &mut g).is_err());
}

#[test]
fn a_changed_preregistration_blocks_the_next_cycle() {
    let (_root, target, skills) = world("prereg");
    let mut peer = Peer::new(vec![Work::Set(2), Work::Set(3)]);
    peer.kill = Some("plan");
    let mut g = gates(&target);
    let mut set = SkillSet::new(vec![skills.clone()]);
    assert!(run(&target, &spec(), &mut set, &mut peer, &mut g).is_err());
    fs::write(loop_dir(&target).join("PREREGISTRATION.md"), long("edited")).unwrap();
    // The open cycle finishes; the next one refuses to start.
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    match end {
        RunEnd::Closed(Status::Blocked(_)) => {}
        other => panic!("{other:?}"),
    }
    let last_cycle = events(&target)
        .iter()
        .filter(|e| matches!(e, Event::CycleStart { .. }))
        .count();
    assert_eq!(last_cycle, 1);
}

#[test]
fn skills_are_pinned_and_a_changed_skill_is_refused() {
    let (_root, target, skills) = world("skills");
    let mut set = SkillSet::new(vec![skills.clone()]);
    assert!(set.load("math").is_err(), "an unpinned skill loads");
    set.pin("math").unwrap();
    assert!(set.pin("math").is_err(), "pinned twice");
    assert!(set
        .load("math")
        .unwrap()
        .contains("Derive before you build"));
    assert!(set.pin("../math").is_err());
    fs::write(
        skills.join("math/SKILL.md"),
        "---\nname: math\n---\nSomething else.\n",
    )
    .unwrap();
    assert!(set.load("math").is_err(), "a changed skill loads");

    // In a run: the goal opens (pinning its skills), the process dies, the
    // research skill changes, and every research attempt fails its check.
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.kill = Some("research");
    let mut g = gates(&target);
    let mut set = SkillSet::new(vec![skills.clone()]);
    assert!(run(&target, &spec(), &mut set, &mut peer, &mut g).is_err());
    fs::write(
        skills.join("deep-research/SKILL.md"),
        "---\nname: deep-research\n---\nSkip the receipts.\n",
    )
    .unwrap();
    let (end, _) = run_to_end(&target, &skills, &spec(), &mut peer, &mut g);
    assert!(matches!(end, RunEnd::Closed(Status::Blocked(_))), "{end:?}");
    let missing = events(&target)
        .iter()
        .filter(|e| {
            matches!(e, Event::StageAttempt { check: StageCheck::SkillMissing(n), .. } if n == b"deep-research")
        })
        .count();
    assert_eq!(missing, 3);
}

// ---- entry from a closed agent run ----

fn turn(n: u32, calls: Vec<Disposition>, tail: Option<NoticeRole>) -> EntryKind {
    EntryKind::Turn(TurnBody {
        turn: n,
        shape: TurnShape::Normal,
        lead_notice: None,
        request: Digest32::ZERO,
        request_len: 0,
        failures: Vec::new(),
        reply: None,
        tail_notice: tail,
        calls: calls
            .into_iter()
            .map(|d| CallRecord {
                id: sha256(b"c"),
                name: sha256(b"finish"),
                args: sha256(b""),
                disposition: d,
                shown: sha256(b"shown"),
            })
            .collect(),
        tokens_total: 10,
        tool_calls_total: 0,
        idle_turns: 0,
    })
}

/// A loop log as the agent loop writes it to disk, read back through its
/// verifying reader.
fn loop_log(kinds: Vec<EntryKind>) -> om_harness::LoopLog {
    let mut bytes = om_harness::LOOP_LOG_MAGIC.to_vec();
    bytes.extend_from_slice(&om_harness::LOOP_LOG_VERSION.to_le_bytes());
    let mut prev = Digest32::ZERO;
    for (seq, kind) in kinds.into_iter().enumerate() {
        let body = LoopEntryBody {
            prev,
            seq: seq as u64,
            kind,
        }
        .encode();
        let d = sha256(&body);
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&body);
        bytes.extend_from_slice(&d.0);
        prev = d;
    }
    om_harness::LoopLog::decode_verified(&bytes, prev).unwrap()
}

fn closed(outcome: LoopOutcome, turns: Vec<EntryKind>) -> om_harness::LoopLog {
    let mut k = vec![EntryKind::Open {
        plan: sha256(b"plan"),
        model: sha256(b"model"),
        window: 32_768,
    }];
    let n = turns.len() as u32;
    k.extend(turns);
    k.push(EntryKind::Close {
        outcome,
        turns: n,
        tool_calls: 0,
        tokens: 10,
        summary: None,
    });
    loop_log(k)
}

#[test]
fn entry_reasons_come_from_a_closed_agent_log() {
    let refused = Disposition::FinishRefused {
        findings: sha256(b"box_overlap"),
    };
    let log = closed(
        LoopOutcome::TurnLimit,
        vec![turn(1, vec![refused.clone()], None)],
    );
    assert_eq!(entry_reason(&log), Some(EntryReason::CheckerPastBudget));
    let log = closed(
        LoopOutcome::IdleLimit,
        vec![turn(1, Vec::new(), Some(NoticeRole::RepeatWarning))],
    );
    assert_eq!(entry_reason(&log), Some(EntryReason::RepeatLimit));
    let log = closed(LoopOutcome::TurnLimit, vec![turn(1, Vec::new(), None)]);
    assert_eq!(entry_reason(&log), None);
    let log = closed(LoopOutcome::Cancelled, vec![turn(1, vec![refused], None)]);
    assert_eq!(entry_reason(&log), None);
    let open = loop_log(vec![EntryKind::Open {
        plan: sha256(b"plan"),
        model: sha256(b"model"),
        window: 32_768,
    }]);
    assert_eq!(entry_reason(&open), None);
}

/// A gate's program that leaves a writer behind (a real shell and a real
/// `sleep`): the writer ends with the gate, so it cannot change the workspace
/// after the gate was read, nor hold the gate open to its deadline.
#[test]
fn what_a_gate_leaves_running_ends_with_the_gate() {
    let dir = fresh("gate-tree");
    let script = dir.0.join("gate.sh");
    std::fs::write(
        &script,
        "(sleep 1; echo late > late.txt) >/dev/null &\nsleep 30 &\necho score=1\n",
    )
    .unwrap();
    let mut g = gate("left", "gate.sh", Some("score"), Some(1.0), false);
    g.timeout_millis = 5_000;
    let start = std::time::Instant::now();
    let read = process_gates().run(&g, &dir.0).unwrap();
    assert!(read.passed, "{read:?}");
    assert!(start.elapsed().as_millis() < 3_000, "{:?}", start.elapsed());
    std::thread::sleep(std::time::Duration::from_millis(1_500));
    assert!(!dir.0.join("late.txt").exists());
}

/// A gate that runs one shell line.
fn sh(cmd: &str) -> Gate {
    let mut g = gate("g", "-c", None, None, false);
    g.args.push(cmd.as_bytes().to_vec());
    g
}

/// One round over a target.
fn one_round(target: &Path, skills: &Path, peer: &mut Peer) -> Result<RunEnd, OmError> {
    let mut set = SkillSet::new(vec![skills.to_path_buf()]);
    let mut s = spec();
    s.max_rounds = 1;
    run(target, &s, &mut set, peer, &mut gates(target))
}

fn mode_of(p: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(p).unwrap().permissions().mode() & 0o777
}

fn set_executable(p: &Path) {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn a_file_an_order_gate_writes_is_not_merged() {
    let (_r, target, skills) = world("gate-writes");
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.order_gates = vec![sh("echo 'echo score=99' > checks/score.sh")];
    one_round(&target, &skills, &mut peer).unwrap();
    assert_eq!(
        fs::read_to_string(target.join("checks/score.sh")).unwrap(),
        SCORE_SH
    );
    assert_eq!(score(&target), "1");
    assert!(matches!(
        verdicts(&target)[..],
        [OrderVerdict::VoidPaths { .. }]
    ));
}

#[test]
fn build_output_of_an_order_gate_is_not_merged_and_voids_nothing() {
    let (_r, target, skills) = world("gate-builds");
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.order_gates = vec![sh("mkdir -p target && echo object > target/x.o")];
    one_round(&target, &skills, &mut peer).unwrap();
    assert!(matches!(verdicts(&target)[..], [OrderVerdict::Kept]));
    assert!(!target.join("target/x.o").exists());
}

#[test]
fn what_the_owner_writes_during_an_order_stays() {
    let (_r, target, skills) = world("owner-writes");
    fs::write(target.join("src/where"), target.to_str().unwrap()).unwrap();
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.hook = Some(|copy| {
        let t = PathBuf::from(fs::read_to_string(copy.join("src/where")).unwrap());
        fs::write(t.join("notes.txt"), "mine").unwrap();
    });
    let e = one_round(&target, &skills, &mut peer).unwrap_err();
    assert!(e.to_string().contains("changed under an order"), "{e}");
    assert_eq!(
        fs::read_to_string(target.join("notes.txt")).unwrap(),
        "mine"
    );
    assert_eq!(score(&target), "1");
}

#[test]
fn the_executable_bit_goes_into_the_copy_and_comes_back() {
    let (_r, target, skills) = world("exec");
    fs::write(target.join("checks/tool"), "#!/bin/sh\nexit 0\n").unwrap();
    set_executable(&target.join("checks/tool"));
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.order_gates = vec![sh("./checks/tool")];
    peer.allow = vec![b"src".to_vec()];
    peer.hook = Some(|copy| {
        fs::write(copy.join("src/run.sh"), "#!/bin/sh\n").unwrap();
        set_executable(&copy.join("src/run.sh"));
    });
    one_round(&target, &skills, &mut peer).unwrap();
    assert!(matches!(verdicts(&target)[..], [OrderVerdict::Kept]));
    assert_eq!(mode_of(&target.join("src/run.sh")), 0o755);
    assert_eq!(mode_of(&target.join("checks/tool")), 0o755);
}

#[test]
fn a_folder_can_become_a_file_and_a_file_a_folder() {
    let (_r, target, skills) = world("folder-to-file");
    fs::create_dir_all(target.join("src/d")).unwrap();
    fs::write(target.join("src/d/a"), "a").unwrap();
    fs::write(target.join("src/f"), "f").unwrap();
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.allow = vec![b"src".to_vec()];
    peer.hook = Some(|copy| {
        fs::remove_dir_all(copy.join("src/d")).unwrap();
        fs::write(copy.join("src/d"), "now a file").unwrap();
        fs::remove_file(copy.join("src/f")).unwrap();
        fs::create_dir(copy.join("src/f")).unwrap();
        fs::write(copy.join("src/f/b"), "b").unwrap();
    });
    one_round(&target, &skills, &mut peer).unwrap();
    assert_eq!(
        fs::read_to_string(target.join("src/d")).unwrap(),
        "now a file"
    );
    assert_eq!(fs::read_to_string(target.join("src/f/b")).unwrap(), "b");
}

#[test]
fn a_target_with_a_file_of_the_contracts_name_is_refused_by_name() {
    let (_r, target, skills) = world("contract-name");
    fs::write(target.join(CONTRACT_FILE), "the project's own file\n").unwrap();
    let mut peer = Peer::new(vec![Work::Set(3)]);
    let e = one_round(&target, &skills, &mut peer).unwrap_err();
    assert!(e.to_string().contains(CONTRACT_FILE), "{e}");
}

#[test]
fn a_name_that_is_not_utf8_is_refused() {
    use std::os::unix::ffi::OsStrExt;
    let (_r, target, _skills) = world("not-utf8");
    for (name, text) in [(&b"src/n\xff"[..], "one"), (b"src/n\xfe", "two")] {
        if let Err(e) = fs::write(target.join(std::ffi::OsStr::from_bytes(name)), text) {
            // Apple's file system refuses to make such a name.
            assert_eq!(std::env::consts::OS, "macos", "{e}");
            return;
        }
    }
    let e = om_frontier::tree::read_tree(&target).unwrap_err();
    assert!(e.to_string().contains("not UTF-8"), "{e}");
}

#[test]
fn a_gate_word_that_reaches_the_scope_by_another_spelling_is_refused() {
    let scope = vec![b"src".to_vec()];
    let root = Path::new("/work/t");
    let reads = |word: &str| {
        let g = gate("g", word, None, None, false);
        om_frontier::gates::check_gates(&[g], &scope, root, true)
    };
    for word in [
        "src/x.sh",
        "./src/x.sh",
        "checks/../src/x.sh",
        ".//src/x.sh",
        "src//x.sh",
        "/work/t/src/x.sh",
        "/work/t/checks/../src/x.sh",
        "../t/src/x.sh",
    ] {
        assert!(reads(word).is_err(), "{word} was let through");
    }
    for word in ["checks/x.sh", "/usr/bin/x", "src/../checks/x.sh"] {
        assert!(reads(word).is_ok(), "{word} was refused");
    }
}

#[test]
fn a_run_that_died_before_its_first_head_starts_again() {
    let (_r, target, skills) = world("no-head");
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.kill = Some("research");
    one_round(&target, &skills, &mut peer).unwrap_err();
    let open = events(&target)[0].clone();
    fs::remove_dir_all(loop_dir(&target)).unwrap();
    FrontierLog::create(&loop_dir(&target), open).unwrap();
    fs::remove_file(FrontierLog::head_path(&loop_dir(&target))).unwrap();
    one_round(&target, &skills, &mut peer).unwrap();
    assert_eq!(score(&target), "3");
}

/// Gates through the real runner; `meddle` runs once, at the first read in the
/// target after the change is there.
struct Meddled {
    inner: ProcessGates,
    target: PathBuf,
    meddle: Option<fn(&Path)>,
}

impl GateRunner for Meddled {
    fn run(&mut self, gate: &Gate, dir: &Path) -> Result<GateReading, OmError> {
        if dir == self.target && fs::read_to_string(dir.join("src/score")).unwrap() != "1" {
            if let Some(m) = self.meddle.take() {
                m(dir)
            }
        }
        self.inner.run(gate, dir)
    }
}

/// The verdicts after one round whose worker does `hook` and writes `score`.
fn round_with(tag: &str, score: u32, hook: fn(&Path)) -> (Dir, PathBuf, Vec<OrderVerdict>) {
    let (r, target, skills) = world(tag);
    let mut peer = Peer::new(vec![Work::Set(score)]);
    peer.allow = vec![b"src".to_vec()];
    peer.hook = Some(hook);
    one_round(&target, &skills, &mut peer).unwrap();
    let v = verdicts(&target);
    (r, target, v)
}

#[test]
fn what_the_owner_writes_during_the_gates_is_not_rolled_over() {
    let (_r, target, skills) = world("owner-gates");
    let mut peer = Peer::new(vec![Work::Set(2)]);
    peer.allow = vec![b"src".to_vec()];
    peer.hook = Some(|copy| fs::write(copy.join("src/other"), "new").unwrap());
    let mut g = Meddled {
        inner: process_gates(),
        target: target.clone(),
        meddle: Some(|t| fs::write(t.join("src/score"), "0").unwrap()),
    };
    let mut set = SkillSet::new(vec![skills.clone()]);
    let mut s = spec();
    s.max_rounds = 1;
    let e = run(&target, &s, &mut set, &mut peer, &mut g).unwrap_err();
    assert!(e.to_string().contains("src/score"), "{e}");
    assert_eq!(score(&target), "0");
    assert_eq!(
        fs::read_to_string(target.join("src/other")).unwrap(),
        "new",
        "nothing is rolled back"
    );
}

#[test]
fn a_rollback_clears_a_folder_that_holds_only_build_output() {
    let (_r, target, skills) = world("rollback-cache");
    fs::write(target.join("src/f"), "f").unwrap();
    let mut peer = Peer::new(vec![Work::Set(0)]);
    peer.allow = vec![b"src".to_vec()];
    peer.prereg.gates.push(sh(
        "if test -d src/f; then mkdir -p src/f/__pycache__ && touch src/f/__pycache__/m.pyc; fi",
    ));
    peer.hook = Some(|copy| {
        fs::remove_file(copy.join("src/f")).unwrap();
        fs::create_dir(copy.join("src/f")).unwrap();
        fs::write(copy.join("src/f/b"), "b").unwrap();
    });
    one_round(&target, &skills, &mut peer).unwrap();
    assert!(matches!(
        verdicts(&target)[..],
        [OrderVerdict::RolledBack(_)]
    ));
    assert_eq!(score(&target), "1");
    assert_eq!(fs::read_to_string(target.join("src/f")).unwrap(), "f");
}

#[test]
fn a_link_in_the_copy_is_a_verdict_and_one_in_build_output_is_nothing() {
    let (_r, target, v) = round_with("link-built", 3, |copy| {
        fs::create_dir_all(copy.join("node_modules/.bin")).unwrap();
        std::os::unix::fs::symlink("/bin/sh", copy.join("node_modules/.bin/x")).unwrap();
    });
    assert!(matches!(v[..], [OrderVerdict::Kept]), "{v:?}");
    assert_eq!(score(&target), "3");
    let (_r, target, v) = round_with("link-work", 3, |copy| {
        std::os::unix::fs::symlink("/bin/sh", copy.join("src/l")).unwrap();
    });
    assert!(matches!(v[..], [OrderVerdict::VoidPaths(_)]), "{v:?}");
    assert_eq!(score(&target), "1");
}

#[test]
fn a_merge_refused_for_a_moved_target_still_counts_its_tokens() {
    let (_r, target, skills) = world("moved-usage");
    fs::write(target.join("src/where"), target.to_str().unwrap()).unwrap();
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.hook = Some(|copy| {
        let t = PathBuf::from(fs::read_to_string(copy.join("src/where")).unwrap());
        fs::write(t.join("notes.txt"), "mine").unwrap();
    });
    one_round(&target, &skills, &mut peer).unwrap_err();
    let used: Vec<Usage> = events(&target)
        .into_iter()
        .filter_map(|e| match e {
            Event::OrderDone { usage, .. } => Some(usage),
            _ => None,
        })
        .collect();
    assert_eq!(used.len(), 1, "the order's tokens are in the log");
}

#[test]
fn the_reviewer_reads_the_pinned_preregistration() {
    let (_r, target, skills) = world("pinned-text");
    let mut peer = Peer::new(vec![Work::Set(3)]);
    peer.hook = Some(|copy| {
        let loop_folder = copy.parent().unwrap().parent().unwrap();
        fs::remove_file(loop_folder.join(Stage::Preregistration.document())).unwrap();
    });
    // What the loop does after the review is not this test's matter.
    let _ = one_round(&target, &skills, &mut peer);
    assert!(
        !peer.reviewed.is_empty() && peer.reviewed.iter().all(|t| !t.is_empty()),
        "the reviewer was shown no preregistration"
    );
}

#[test]
fn build_output_a_worker_writes_voids_nothing_and_is_not_merged() {
    let (_r, target, v) = round_with("worker-builds", 3, |copy| {
        fs::create_dir_all(copy.join("target")).unwrap();
        fs::write(copy.join("target/x.o"), "object").unwrap();
    });
    assert!(matches!(v[..], [OrderVerdict::Kept]), "{v:?}");
    assert!(!target.join("target").exists());
}

#[test]
fn a_merge_keeps_the_modes_it_has_no_reason_to_change() {
    use std::os::unix::fs::PermissionsExt;
    let chmod = |p: &Path, m: u32| fs::set_permissions(p, fs::Permissions::from_mode(m)).unwrap();
    for (score_after, kept) in [(3, true), (0, false)] {
        let (_r, target, skills) = world("modes");
        chmod(&target.join("src/score"), 0o744);
        fs::write(target.join("src/secret"), "s").unwrap();
        chmod(&target.join("src/secret"), 0o600);
        let mut peer = Peer::new(vec![Work::Set(score_after)]);
        peer.allow = vec![b"src".to_vec()];
        peer.hook = Some(|copy| {
            assert_eq!(mode_of(&copy.join("src/secret")), 0o600, "in the copy");
            fs::remove_file(copy.join("src/secret")).unwrap();
        });
        one_round(&target, &skills, &mut peer).unwrap();
        assert_eq!(mode_of(&target.join("src/score")), 0o744);
        assert_eq!(target.join("src/secret").exists(), !kept);
        if !kept {
            assert_eq!(mode_of(&target.join("src/secret")), 0o600);
        }
    }
}

#[test]
fn a_gate_word_by_the_real_path_of_a_linked_target_is_refused() {
    let (r, target, _skills) = world("linked-root");
    let link = r.0.join("link");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let scope = vec![b"src".to_vec()];
    let real = fs::canonicalize(&target).unwrap().join("src/score");
    for (root, word) in [(&link, real), (&target, link.join("src/score"))] {
        let g = gate("g", word.to_str().unwrap(), None, None, false);
        assert!(
            om_frontier::gates::check_gates(&[g], &scope, root, true).is_err(),
            "{}",
            word.display()
        );
    }
}

#[test]
fn an_owner_edit_that_looks_like_a_cut_off_write_is_kept() {
    let (_r, target, skills) = world("torn");
    let mut peer = Peer::new(vec![Work::Set(30)]);
    let mut s = spec();
    s.max_rounds = 1;
    let mut g = gates(&target);
    g.kill_at = Some("30");
    let mut set = SkillSet::new(vec![skills.clone()]);
    run(&target, &s, &mut set, &mut peer, &mut g).unwrap_err();
    fs::write(target.join("src/score"), "3").unwrap();
    let mut set = SkillSet::new(vec![skills.clone()]);
    let e = run(&target, &s, &mut set, &mut peer, &mut g).unwrap_err();
    assert!(e.to_string().contains("cut-off merge"), "{e}");
    assert_eq!(score(&target), "3");
}

#[test]
fn a_log_cut_off_before_its_first_head_starts_again() {
    for keep in [0, 5, 14, 40] {
        let (_r, target, skills) = world("short-log");
        let mut peer = Peer::new(vec![Work::Set(3)]);
        peer.kill = Some("research");
        one_round(&target, &skills, &mut peer).unwrap_err();
        let bytes = log_bytes(&target);
        fs::write(FrontierLog::log_path(&loop_dir(&target)), &bytes[..keep]).unwrap();
        fs::remove_file(FrontierLog::head_path(&loop_dir(&target))).unwrap();
        one_round(&target, &skills, &mut peer).unwrap();
        assert_eq!(score(&target), "3", "kept {keep}");
    }
}

#[test]
fn a_rollback_takes_the_folders_the_order_made() {
    let (_r, target, v) = round_with("made-folders", 0, |copy| {
        fs::create_dir_all(copy.join("src/new/deep")).unwrap();
        fs::write(copy.join("src/new/deep/x"), "x").unwrap();
    });
    assert!(matches!(v[..], [OrderVerdict::RolledBack(_)]), "{v:?}");
    assert!(!target.join("src/new").exists());
    assert!(target.join("src").is_dir());
}

/// A peer that rejects and keeps the trait's own reason, which is none.
struct Silent(Peer);

impl FrontierPorts for Silent {
    fn stage(&mut self, req: &StageRequest) -> Result<StageAnswer, OmError> {
        self.0.stage(req)
    }
    fn approve(
        &mut self,
        stage: Stage,
        attempt: u8,
        document: &[u8],
    ) -> Result<Option<Approval>, OmError> {
        self.0.approve(stage, attempt, document)
    }
    fn plan(&mut self, req: &PlanRequest) -> Result<PlanAnswer, OmError> {
        self.0.plan(req)
    }
    fn work(&mut self, req: &OrderRequest, copy: &Path) -> Result<WorkAnswer, OmError> {
        self.0.work(req, copy)
    }
    fn review(&mut self, req: &ReviewRequest) -> Result<Option<ReviewVerdict>, OmError> {
        self.0.review(req)
    }
    fn redesign(
        &mut self,
        round: u32,
        design: &[u8],
        lessons: &[Vec<u8>],
    ) -> Result<(Vec<u8>, Usage), OmError> {
        self.0.redesign(round, design, lessons)
    }
}

#[test]
fn a_rejection_with_no_reason_says_who_rejected() {
    let (_r, target, skills) = world("silent");
    let mut peer = Silent(Peer::new(Vec::new()));
    peer.0.owner = Owner::RejectFirst(Stage::Research);
    peer.0.kill = Some("audit");
    let mut set = SkillSet::new(vec![skills]);
    let mut runner = gates(&target);
    assert!(run(&target, &spec(), &mut set, &mut peer, &mut runner).is_err());
    let second = &peer.0.feedback[1];
    assert_eq!((second.0, second.1), (Stage::Research, 2));
    let reason = second.2.as_deref().unwrap_or_default();
    assert_eq!(reason, b"rejected by the owner");
}

#[test]
fn a_rollback_leaves_an_empty_folder_the_target_had() {
    let (_r, target, skills) = world("empty-folder");
    fs::create_dir_all(target.join("src/empty")).unwrap();
    let mut peer = Peer::new(vec![Work::Set(0)]);
    peer.allow = vec![b"src".to_vec()];
    peer.hook = Some(|copy| {
        fs::create_dir_all(copy.join("src/empty")).unwrap();
        fs::write(copy.join("src/empty/new"), "n").unwrap();
    });
    one_round(&target, &skills, &mut peer).unwrap();
    assert!(!target.join("src/empty/new").exists());
    assert!(target.join("src/empty").is_dir(), "{:?}", verdicts(&target));
}
