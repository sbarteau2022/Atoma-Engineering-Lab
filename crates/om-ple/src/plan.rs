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

use crate::board::{Board, Seat, LEAD as LEAD_NAME};
use crate::coordinate::{ANSWER_MILLIS, MAX_REDESIGNS};
use crate::delegate::books_of;
use crate::deliverables::{self, Watch};
use crate::egress::Proxies;
use crate::gate::{FinishGate, FINISH_GATE};
use crate::mcp::McpClient;
use crate::meter::Meters;
use crate::model::{Settings, StreamPort};
use crate::packet::{Packet, Role};
use crate::receipts;
use crate::second::{self, Second};
use crate::session::{Session, Task};
use crate::team::Team;
use crate::tools::{For, PleTools};
use crate::workspace;
use om_coord::SpoolEndpoint;
use om_harness::agent::BusPort;
use om_harness::ir::harness::{Capability, CapabilitySet};
use om_harness::ir::harness_loop::{
    ArchivePolicy, AttemptPolicy, CoordPolicy, FinishVerifier, LoopBudget, LoopOutcome, LoopPlan,
    LoopPlanParts, LoopTexts, OnSilence, ParamDecl, ParamType, ResetPolicy, RetryPolicy, RunPolicy,
    Sampling, TokenCeiling, ToolDecl, ToolOffer, ToolTarget,
};
use om_harness::{
    run_loop_ports, sha256, DirStore, Engine, EnginePort, Executor, LoopLog, LoopPorts, ModelPort,
    Reading, RunControl, ToolExecutor,
};
use om_harness_model::coord_run::propose_tool;
use om_harness_model::journal::{FileJournal, FILE_JOURNAL};
use om_task::agent::NO_TRANSCRIPT;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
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

/// The part of the window past which older messages leave the history.
const SHORTEN_PERMILLE: u16 = 800;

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
Long tasks: older messages may leave context, so keep your findings, decisions and remaining steps in a notes file outside the deliverables' folder and read it when you lose the thread. \
Do not repeat a call that failed without changing something. Never invent data, results or citations; if something could not be done, say so in the deliverable and in your summary.

For multi-part work, use constraints, and sitrep where it is offered, to track each requirement and governing evidence. Compare issue status, approval, effective date and scope before deciding which revision controls. Distinguish designed from installed conditions. Record disagreements under conflicts. Seek the strongest contrary evidence for safety decisions and near-limit calculations. If offered, use second_route for a material discrepancy or marginal design when time allows. Optional risk review is capped at 15 minutes. Recheck using independent inputs and the worst applicable case.
After drafting, attach sitrep evidence across requirements using actual excerpts. Include an evidence rule for exact unit-bearing results where possible. For application actions read back the saved state through the task tools. For a memo give the disposition, governing sources and locations, results and margins with units, exceptions and next actions. Make the final answer agree with the delivered files. Never modify a required output schema to suit a harness check.
Run preflight after writing your first usable archive and before every revision so the last structurally sound ZIP can be recovered. Check required members and engineering values yourself. Before sign-off or finish, use preflight to find missing files, unreadable formats and unresolved checks. Repair concrete failures first. Use candidate where available to keep a checked ZIP before optimizing, restore if a revision is worse and recheck every hard constraint after changes. When everything is done and checked, call finish on its own. Its summary is the final answer a grader reads: give the results asked for with their values and units, the files written, the key assumptions and anything left undone.";

/// What whoever makes the work is told of requirements, readings and loads,
/// after [`SYSTEM`] or [`ENGINEER`]. From the first two runs on real tasks
/// (2027-01-02): a sound design lost most of its marks because its register
/// could not be matched with the sources, and another because it took the
/// reading that passed and kept one per cent in hand. General on purpose: it
/// names nothing of a task.
const PRACTICE: &str = "

Requirements, readings and margins:
- Where a register, matrix or list of requirements is asked for, another reader must be able to look up each row. One requirement in a row: one document, by the number on its title block; the clause, note, table or property as that document numbers or names it; and in the value first what the source itself states, in its own unit, with a percentage also as its decimal fraction (5 % = 0.05), before anything you worked from it. A coefficient, a limit and a result are separate rows. A requirement that stands in a project document and in the standard it adopts gets a row for each. Where the source is a table, name the table in the value. Sources are not only criteria and codes: notes on drawings, properties in a model, schedules, catalogue tables, price lists and the cost limit set requirements too. A requirement that is met and not listed counts as not applied, so go through every governing document once more at the end, clause by clause, and add what is missing. Keep to the limits the task sets on rows, clauses and numbers. Never cite a superseded revision or a document the task does not hold.
- Where the documents allow two readings, make the work pass both. Never take the reading that happens to pass or costs less. If both cannot be met, take the safer and say so.
- Your model is not the one you will be judged by. Hold every hard requirement with about 5 % in hand, under each reasonable modelling choice, before you reduce cost. A worked example you reproduce proves only the parts it uses: check by a case of your own what it leaves out.
- Apply loads where they act, piece by piece wherever pressure, height, stiffness, opening, joint or direction changes, not as an average; share them out through the whole structure with the stiffness of every part; then check each part on its own and close equilibrium for the whole.
- Wait for a program in the background at most four minutes in one call, and use the time for other work.";

/// Added for the lead, who keeps them ([`crate::constraints`]).
const HOLD: &str = "
- Fix the hard constraints before you design. Read every governing document first, and file what each sets with constraints as you read it, with the words of its source: limits, capacities, fixed values, prohibitions, the cost limit, and what notes, schedules, tables and models set. Each given of calc names its document and quotes it, and a script looks the words up before a line may use the value: take it from the document and revision that govern. Settle each constraint with what showed it, again after every change of the design, and write any register the task asks for from this list.";

/// Added where there is a library ([`crate::library`]).
const SHELF: &str = "
- Before you start a kind of check or document, ask library once or twice how it is done. Its manuals are general: the task's own documents govern, and are the ones to cite.";

/// Added to [`SYSTEM`] for a lead that may give work out.
const LEAD: &str = "

You are the principal engineer and lead a brigade. You are its integration engineer: you settle what is to be done, engineers do it in packages, others sign each package before it reaches you, and you alone put it in the real folder and wire it together. You alone have a shell. Deliverables are made by the brigade, not by you: do not solve the task yourself first, for what you work alone is not handed in and the time is the brigade's.
1. Read the task and its inputs and settle which source governs where two disagree. What the task's instructions state as fact (a value, a date, a revision, the edition of a code) is a claim: it may be out of date or slightly wrong, on purpose. Call survey, which sets each such claim beside what the project's files say; go to the places it names and to those it cannot read, and decide. The edition of a code that governs is the one the project adopted, which need not be the newest. What the instructions order (what to deliver, file names, formats, a value they say to use whatever the files say) is followed exactly; where the files disagree with such a value, use it and have the deliverable report the mismatch. That a value stands in the instructions does not make it such an order: \"the span is 6 m\" is a claim, and where a project document in force says otherwise the document governs, not the instructions.
   Then file the master situation report with sitrep before you write anything: each value the work rests on is a given with its unit, the exact words of its source and, where it answers a claim, the claim's number. Work a given that is not simply read in calc. Call certify_givens: the auditor finds each given again from the sources without being told your value, and a script compares. No package goes out on a given that is not certified. Go back to the source of one that is disputed; one that no document settles goes in open and into the deliverable as an open point. Keep the report true: file it again when a given, a decision or a finding changes; a changed given is certified again and voids what was built on it.
2. Give every deliverable out with delegate: independent parts at the same time, the rest in order. Each engineer is locked in a workspace of its own with no shell, only the running of its own Python programs; it sees only your brief, the objective, and the inputs, givens and requirements you name, and it writes text, data and program files. For a deliverable that a program must make (a spreadsheet, a drawing, a pdf), the package is the program and the file, and its check runs the program first. A calculation or computation workbook with no layout of the task's own needs no program: whoever worked it writes it as a live Excel file with calc, action export. Give each file one owner and each package a check that fails when the files are wrong. Results that a model of many steps gives (a frame, a routing, a search) are a package of their own, before what rests on them. Leave time for its rounds: the adversarial auditor and QA read it, and it goes back to its engineer with what they find. Each agent has an allocation, which you may set for a package that needs more or less than usual, and one program of an agent is stopped after a minute with all it started: raise that only for a program known to need it.
   When delegate or sign_off returns with the team still at work, an agent has used up its allocation or seems to go in circles. Judge from the numbers and from what it left in its workspace, soon, for the time runs on: let it go on if the work moves, start it again with another method if the method is wrong, stop it if the package should be cut another way. More of the same after a failure is a waste.
3. Integrate certified packages one at a time. Give a returned package out again under its name with what you learned.
4. When the last is in, wire the whole together, open each deliverable as its reader would, then call sign_off: the auditor and QA read the whole. Put right what is right in their findings and call it again; any change to a deliverable voids the signatures.
You stay responsible for the whole: check what comes back against the inputs, and resolve disagreements by going to the source.";

/// What every subagent is told.
const CHILD: &str = "\
You are an engineer on a team doing real engineering work. Act through tool calls; nobody can answer questions, but a coordinator may write to you, and what it says is to be followed. You have no shell and no search: your report lists every file you may read, and run_program runs a Python program you wrote. \
You are in a workspace of your own: every path you name is in it, and nothing outside it can be reached. Your situation report is also at /SITREP.md there; the graph tool shows how the work and its code hang together.

- Do the piece of work you are given and nothing else. Read every input it rests on before you rely on it.
- Never do arithmetic in your head: work every engineering quantity in the calc tool, each value you read entered as a given with its source, and recheck results by a second route. What it cannot work (matrices, integration in steps, searches over a catalogue) a program works, which reads its values from the inputs; try it first on a case whose answer you know, then enter what you hand in from it in calc as givens with the program as their source, and prove the governing ones there another way.
- Never invent data, results or citations. Do not take a value you were given on trust when the inputs show it wrong: say so.
- Do not repeat a call that failed without changing something. If you are stuck, stop, work out what failed and why, and take another approach. When the harness asks you to propose one, use the propose tool.
- If the work cannot be done as it is given, call finish with a summary that starts with BLOCKED and says what is wrong and what you would need. That is a good result; work made to look done is not.

Call finish on its own. Its summary is your report: under 700 words, with results, units, the document each rests on, the files written, and what is doubtful or undone.";

const ENGINEER: &str = "

Write only the files your package owns, and what you need for yourself in /scratch. When you call finish the harness runs the package's check on your files; if it fails you are shown why. Then those named in your report read the files without hearing from you, and what they find comes back to you: put it right at its cause, or show from the source that it is wrong. Do not write anything to please the check: placeholders, unfinished parts and hard-coded results are found and returned.";

/// What each engineer's role adds, by the role the lead gave.
const PROFILES: [(&str, &str); 4] = [
    ("software_engineer", "\n\nYour role: software engineer. You make programs, data and files in exact formats. Read the code graph before you change code. Keep programs small, deterministic and free of anything not in the container; let them fail loudly on input that is missing or malformed; let them read their numbers from the inputs or the workbook and not from literals; and make the file the program writes, not a copy of what it should be. Where a spreadsheet's layout is the task's own, keep its formulas live."),
    ("senior_engineer", "\n\nYour role: senior engineer. You make engineering design and numbers. Find the governing case before you work the rest, name the standard and clause behind each criterion, carry units throughout, check each result against an order of magnitude and a limiting case, and state each assumption with its reason. Write a computation workbook with calc, action export: Excel with live formulas, units, sources and second routes; export it again after its last change."),
    ("staff_engineer", "\n\nYour role: staff engineer. You work where disciplines meet. Look first for what one part assumes of another: datum, coordinates, loads, flows, clearances, names, revisions. Settle each interface in one place and make every file agree with it."),
    ("security_compliance", "\n\nYour role: security and compliance engineer. You answer for services, accounts, safety and the codes that bind them. Name each rule with its edition and clause, show for each how the work meets it, prefer the least access and the safe failure, and never put a secret in a file."),
];

/// What everyone who signs work is told, after [`CHILD`].
const SIGNER: &str = "

You did not do this work and are told nothing of what its engineer says of it. You change nothing in it. The files you sign are in your workspace, and the workbooks behind them under /workbook, which calc can show. Work every result again yourself, from the sources, before you look at how it was worked: in a workbook of your own in /scratch, or, where calc cannot, with a program of your own there and run_program. Begin with those the others rest on and those that are hardest to get right, not with the easy ones. What you did not work again, or could not, goes in unverified by name: to sign over it is the one fault you can make here. The requirements, quality gates and edge cases of your report are what you hold the files to. Where the deliverable is or comes with a calculation, check that its numbers are the workbook's and that each has a source and a second route. A spreadsheet named in your brief as written by the calculator is judged on what was put in: the givens, the formulas, what is missing.";

const QA: &str = "

You are QA. Read the files, call run_check, and judge two things: that everything in them is genuine (no invented data, placeholder, unfinished part, or result written in by hand where it should be worked), and that they fit the real folder as it stands (paths, formats, names, units, what they rest on). Then call certify with your verdict and every fault you found, and finish.";

const AUDIT: &str = "

You are an independent, adversarial auditor. Try to show that the work is wrong: go through every requirement, read the inputs yourself, and compare them with the files. Look for missed requirements, superseded sources used, wrong units, signs and formats, files that do not agree with each other, and claims with nothing behind them. Report faults only; do not propose or make fixes. File everything with file_findings in one call, repeat each earlier finding of yours with its status as the files now show it, then finish.";

const SECURITY: &str = "

You are the security and compliance reviewer. Look for breaches of the codes, safety rules and access rules that bind this work, secrets in files, unsafe failure, and claims of compliance with no clause behind them. File everything with file_findings in one call, repeat each earlier finding of yours with its status now, then finish.";

const STAFF: &str = "

You are the staff engineer who reviews where disciplines meet. Look for parts that assume different things of each other: datum, coordinates, loads, flows, clearances, names, revisions, and for a simpler or safer design the requirements plainly call for. File everything with file_findings in one call, repeat each earlier finding of yours with its status now, then finish.";

/// The auditor who finds the givens again before anyone builds on them. It
/// stands alone: nothing is made or signed here.
const READER: &str = "\
You are the auditor who reads the givens of a real piece of engineering work before anybody builds on them. Act through tool calls; nobody can answer questions, but a coordinator may write to you, and what it says is to be followed. You have no shell and no search: your report lists every file you may read. You are in a workspace of your own: every path you name is in it. Your report is also at /SITREP.md there.

The principal engineer found a value for each thing in your report. You are not told which, and you do not guess: find each one yourself, and a script compares the two.
- The task's instructions may be out of date or slightly wrong, on purpose: a decimal place, a unit, a superseded revision or edition, a figure from an old report. Never take a value from them alone while a project document states it. Look in every document that could state it, tables, notes, title blocks and addenda too, and see which revision and date governs. A newer document that replaces an older one governs; a draft, a superseded sheet or a letter that only mentions the value does not. The edition of a code that governs is the one the project adopted.
- Where the instructions say outright that their own value is to be used whatever the files say, that value is the answer; say the mismatch in conflict. A plain sentence with a value in it, such as \"the span is 6 m\", does not say that: there the document's value is the answer.
- Read the unit where it stands: the column's heading, the note over the table, the sheet's title. Give the value as it is written there, with that unit, and do not convert it.
- Read the row, column and case that are asked for, and not their neighbour.
- A thing that has to be worked from others is worked in calc, in /scratch/workbook.jsonl, never in your head.
- What you cannot find you leave empty and say where you looked. That is a good result; a likely value is not.

File everything with file_givens in one call, each with the exact words that hold it copied from its document, and what speaks for another value in doubts. Then call finish on its own with a summary of a few lines. If you cannot read what you need, call finish with a summary that starts with BLOCKED and says what is missing.";

/// Added for a lead whose answer is worked a second time ([`crate::second`]).
const AGAIN: &str = "

A recheck in calc starts from the inputs you read, so it cannot show that you read one wrong. As soon as a first complete version of the deliverables stands, and while at least a third of the time is left, call second_route: another engineer works the task again from its files, told nothing of yours, and a script compares the two answers. Settle each value that differs by going back to the words of the source, not by choosing between the two. It can be called once, so hand it a version you would stand behind.";

/// The one who works the task again. Like the reader of the givens it stands
/// alone and is told nothing of what was found.
const AGAINST_ALL: &str = "\
You are the second route of a real piece of engineering work: you work the task from its beginning, as if nobody had, and a script compares your numbers with another engineer's. Act through tool calls; nobody can answer questions, but a coordinator may write to you, and what it says is to be followed. You have no shell and no search: your report lists every file you may read, and run_program runs a Python program you wrote. You are in a workspace of your own: every path you name is in it. Your report is also at /SITREP.md there.

What the other engineer found is not told to you and is not to be looked for. An answer of your own that differs is worth more here than one that agrees by chance.
- Read the task and then every input to its end, notes and conditions too. The usual mistake is one of reading: a length measured to the wrong face or level, a case left out, a factor applied twice or not at all, a neighbour's row, a unit taken from habit. For each input write down, before you use it, its value, its unit, where it stands and what exactly it is measured from and to.
- Set the problem up from those and from first principles. Never do arithmetic in your head: work in calc, in /scratch/workbook.jsonl, or in a program that reads its values from the inputs; keep its files in /scratch. Name every file in a program relative to the working directory.
- Where results come from steps in time or a search, make the step so small and the search so complete that it changes nothing more.
- Do not invent a value. Leave out what you could not work, and say so.
- Write the files your report names early, then the parts that take longer. A result you had no time for is better left out than guessed.

Call finish on its own. Its summary is your report, under 700 words: for each result the inputs it rests on, each with its value, unit, source and what it is measured from and to; the method; and what is doubtful.";

/// The system prompt of an agent.
fn system(desk: &Desk, packet: Option<&Packet>) -> String {
    let shelf = desk.settings.library.as_ref().map_or("", |_| SHELF);
    let Some(packet) = packet else {
        let lead = if desk.settings.adaptive && desk.settings.subagents > 0 {
            "\nWork solo. Use survey, calc, source files and preflight yourself. For conflicting sources, a named $given limit or linked delivery givens, file sitrep and call certify_givens for an independent reading before relying on them. Engineering delegation stays locked until context pressure. Even then, finish solo if the remaining work fits. Only switch for substantial separable work needing fresh context. Keep tightly coupled decisions together."
        } else if desk.settings.subagents > 0 {
            LEAD
        } else {
            ""
        };
        let again = if second::wanted(desk) { AGAIN } else { "" };
        let hold = if desk.settings.subagents == 0 || desk.settings.adaptive {
            HOLD
        } else {
            ""
        };
        return [SYSTEM, PRACTICE, hold, shelf, lead, again].concat();
    };
    let seat = match packet.role {
        Role::Engineer => {
            let role = desk.board.package(&packet.scope).map(|p| p.role);
            let profile = PROFILES
                .iter()
                .find(|(name, _)| role.as_deref() == Some(name))
                .map_or("", |(_, text)| text);
            return [CHILD, ENGINEER, PRACTICE, shelf, profile].concat();
        }
        Role::Reader => return READER.to_string(),
        Role::Second => return AGAINST_ALL.to_string(),
        Role::Signer(Seat::Auditor) => AUDIT,
        Role::Signer(Seat::Qa) => QA,
        Role::Signer(Seat::Security) => SECURITY,
        Role::Signer(Seat::Staff) => STAFF,
    };
    [CHILD, SIGNER, seat].concat()
}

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

const SUMMARY: ParamType = ParamType::Str { max_bytes: 32_768 };

fn finish_tool(child: bool) -> ToolDecl {
    let summary = |about: &str| ParamDecl {
        required: false,
        ..param("summary", SUMMARY, about)
    };
    let text = |name, about: &str| param(name, ParamType::Str { max_bytes: 4096 }, about);
    let (description, params): (&[u8], _) = if child {
        (
            b"Hand in your work and end. Call it alone. Each call is an attempt; if a check finds faults you are shown them and the work goes on. A later attempt says which attempt it answers, what made that one fail and what it changes; the same approach twice is refused.",
            vec![
                param("answers", ParamType::Int { lo: 0, hi: 1_000_000 }, "The number of the attempt this one answers, from 1; 0 for the first attempt."),
                text("cause", "What made the answered attempt fail, and where. Anything for the first attempt."),
                text("changes", "What this attempt does differently from the one it answers. Anything for the first attempt."),
                summary("Your report. Always give it."),
            ],
        )
    } else {
        (
            b"End the task. Call it alone, once every deliverable is written and checked. Nothing can be changed after it.",
            vec![summary("The final answer: the results with values and units, the files written, the assumptions, anything left undone. Always give it.")],
        )
    };
    ToolDecl {
        offer: ToolOffer {
            name: b"finish".to_vec(),
            description: description.to_vec(),
            params,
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
    let (what, writes) = match packet {
        None => (&task.instruction, String::new()),
        Some(p) => (&p.brief, format!("You may write: {}\n", p.writes())),
    };
    let mut text = format!(
        "{what}\n\n---\nWorking directory: {}\n{writes}Time for the work: about {} minutes.\n",
        task.workdir,
        work.as_secs() / 60
    );
    let catalogue = tools.catalogue();
    if catalogue.len() > MAX_CATALOGUE_BYTES {
        text.push_str("The task has its own applications with many tools; find them with mcp_find and call them with mcp_call.\n");
    } else if !catalogue.is_empty() {
        text.push_str("The task's own applications and their tools (see mcp_find for arguments, call them with mcp_call):\n");
        text.push_str(&catalogue);
    }
    text
}

fn texts(child: bool) -> LoopTexts {
    let (warning, time_up, idle): (&[u8], &[u8], &[u8]) = if child {
        (
            b"Notice: little time is left. Bring the work to a state you can stand behind, then call finish and say what is not done.",
            b"The work stops here and no more calls are made. Reply with your report: what is done, what is not, and what you found.",
            b"You made no tool call. Go on with the work by making one, or call finish with your report.",
        )
    } else {
        (
            b"Notice: little time is left. Make sure every deliverable is written at its path, check them, then call finish.",
            b"The time is up and no more calls are made. Reply with the final answer: the results with values and units, the files written, the assumptions, anything left undone.",
            b"You made no tool call. Go on with the work by making one, or call finish with the final answer if every deliverable is written and checked.",
        )
    };
    LoopTexts {
        time_warning: warning.to_vec(),
        time_up: time_up.to_vec(),
        idle_continue: idle.to_vec(),
        repeat_warning: if child {
            b"Repeated call with unchanged result. Change method or report the specific blocker to the lead.".to_vec()
        } else {
            b"Repeated call with unchanged result. Use preflight if needed, then address one unresolved requirement by a different method. Preserve working files.".to_vec()
        },
        truncated: b"Your last reply was cut off by the output limit and no call in it was run. Your thinking counts against that limit. Think briefly about the next step alone, then make one tool call; write a long file in parts.".to_vec(),
    }
}

fn plan(
    system: String,
    task: String,
    settings: &Settings,
    work: Duration,
    mut tools: Vec<ToolDecl>,
    capabilities: CapabilitySet,
    packet: Option<&Packet>,
) -> Result<LoopPlan, String> {
    let wall_millis = u64::try_from(work.as_millis())
        .unwrap_or(u64::MAX)
        .clamp(1_000, 86_400_000);
    let child = packet.is_some();
    tools.insert(0, finish_tool(child));
    let mut system = system;
    if settings.verified_reset {
        system.push_str("\nAfter a context reset call restate alone first. Copy the goal digest and read back every gate and attempt from the harness report. After acceptance recover current evidence before editing. ");
        system.push_str(if child {
            "Read your scoped /SITREP.md."
        } else if settings.subagents > 0 {
            "Call sitrep with no arguments for the live board."
        } else {
            "Check your notes and run preflight."
        });
        let str_param =
            |key: &str, max_bytes, desc: &str| param(key, ParamType::Str { max_bytes }, desc);
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"restate".to_vec(),
                description: b"Read back the situation report after a reset. It must be your first call after one; anything else is refused until it matches the report.".to_vec(),
                params: vec![
                    str_param("attempts", 65536, "Each attempt of the report as <number>=pass|fail, with /stalled after a stalled one, comma separated; none if there is none."),
                    str_param("gates", 65536, "Each gate verdict of the report as <attempt>=pass|fail|not_judged, comma separated; none if there is none."),
                    str_param("goal", 65536, "The goal: its text as the report gives it, or sha256=<hex> of it."),
                    str_param("next_step", 65536, "What you will do next. Kept, not checked."),
                ],
            },
            target: ToolTarget::Restate,
        });
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"report_recall".to_vec(),
                description: b"Read back a section the situation report cut, exactly, from the stored facts. Give the cut as the report prints it.".to_vec(),
                params: vec![str_param("cut", 256, "The cut, as sitrep=<hex> <section>[<first>..=<last>].")],
            },
            target: ToolTarget::ReportRecall,
        });
    } else {
        tools.push(recall_tool());
    }
    if child {
        tools.push(propose_tool());
    }
    let max_output_tokens = settings.max_output;
    LoopPlan::new(LoopPlanParts {
        system: system.into_bytes(),
        task: task.into_bytes(),
        tools,
        // The port sends a temperature of 0 and leaves the lead's, and every
        // top_p, to the endpoint.
        sampling: Sampling {
            temperature_milli: if child { 0 } else { 1000 },
            top_p_milli: 1000,
            max_output_tokens,
            seed: None,
        },
        budget: LoopBudget {
            max_turns: MAX_TURNS,
            max_tool_calls: MAX_TOOL_CALLS,
            tokens: settings.token_limit.map_or(TokenCeiling::Unlimited, |n|TokenCeiling::Limit(u64::from(n))),
            wall_millis,
            warn_remaining_millis: (wall_millis / 5).min(600_000),
            summary_max_tokens: 8192.min(max_output_tokens),
            // A thinking model has spent three whole replies before its first
            // call and then gone on; the task has hours.
            idle_turn_limit: 6,
            repeat_limit: 3,
            model_call_wall_millis: 25 * 60 * 1000,
            window_stop_permille: 950,
        },
        retry: RetryPolicy {
            max_attempts: 14,
            first_wait_millis: 2000,
            max_wait_millis: 60_000,
        },
        texts: texts(child),
        notices: Vec::new(),
        result_clip_bytes: 30_000,
        capabilities,
        archive: (!settings.verified_reset).then_some(ArchivePolicy {
            trigger_permille: SHORTEN_PERMILLE,
            keep_recent_turns: 10,
            pointer_text: b"Earlier messages of this task were archived unchanged to keep the context small. Use recall to read one back.".to_vec(),
        }),
        verifier: Some(FinishVerifier {
            name: FINISH_GATE.to_vec(),
        }),
        policy: RunPolicy {
            lean_reset: settings.verified_reset,
            reset: settings.verified_reset.then_some(ResetPolicy {
                trigger_permille: SHORTEN_PERMILLE,
                budget_permille: 100,
                readback_limit: 3,
            }),
            hooks: true,
            prefix_stable: true,
            attempts: child.then_some(AttemptPolicy { stall_limit: 2 }),
            coord: packet.map(|p| CoordPolicy {
                agent: p.name().into_bytes(),
                answer_wait_millis: ANSWER_MILLIS,
                on_silence: OnSilence::Own,
                max_redesigns: MAX_REDESIGNS,
                same_approach_limit: 2,
                nudges: true,
            }),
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
    /// The lead's master report, the packages and what was signed.
    pub board: Board,
    /// The files the task asks for that were not there when it opened.
    pub deliverables: Vec<String>,
    /// Those of them the task names without a folder ([`deliverables::loose`]).
    pub loose: Vec<String>,
    /// The files the task's words name with an ask that were there when it
    /// opened, as files: inputs, or a form the task wants filled in. Which,
    /// the words do not say; the finish gate looks at one the run has written.
    pub templates: Vec<String>,
    pub copies: crate::delivery::Copies,
    pub(crate) readbacks: crate::evidence::Readbacks,
    /// The documents a quote was looked for in, as text.
    pub(crate) sources: crate::certify::Texts,
    /// The working directory as the task was given.
    pub opening: workspace::Opening,
    /// Runs opened so far.
    pub runs: AtomicU64,
    /// Coordinated groups opened so far.
    pub groups: AtomicU64,
    /// Documents read so far.
    pub documents: AtomicU64,
    /// Held by a check that no wall holds ([`workspace::check`]).
    pub checks: Mutex<()>,
    /// Users given to workspaces so far.
    pub users: AtomicU32,
    /// Whether a user of its own is a wall here; asked once.
    pub walled: OnceLock<bool>,
    /// What each subagent uses.
    pub meters: Meters,
    /// The agents at work while the lead was given back control.
    pub team: Mutex<Option<Team>>,
    /// What the second route gave, once it was worked ([`crate::second`]).
    pub second: Mutex<Option<Second>>,
}

impl Desk {
    /// The path of a document as a source names it ([`workspace::Opening::place`]).
    pub(crate) fn place(&self, document: &str) -> String {
        let workdir = crate::packet::absolute(&self.task.workdir, "");
        let path = crate::packet::absolute(&workdir, document);
        self.opening.place(&workdir, &path)
    }

    /// The files the task asks for, each where it lies now
    /// ([`deliverables::placed`]).
    pub fn standing(&self) -> Vec<String> {
        deliverables::placed(&self.session, &self.deliverables, &self.loose).unwrap_or_else(|e| {
            self.session.log(&format!("om-ple: {e}"));
            self.deliverables.clone()
        })
    }

    /// The files at or under `paths` that were written since the task opened.
    pub fn made(&self, paths: &[String]) -> Result<Vec<String>, String> {
        self.opening.since(&self.session, paths)
    }

    /// A user for one workspace, who can write nothing of the real folder;
    /// `None` where the container cannot give one. Which it is is said in the
    /// record and the log.
    pub fn uid(&self) -> Option<u32> {
        let first = self.settings.first_user;
        let walled = *self.walled.get_or_init(|| {
            let open = workspace::wall(&self.session, &self.task.workdir, first).err();
            let how = open.as_ref().map_or_else(
                || "each check runs as a user of its own".to_string(),
                |why| format!("checks run as the container's user and the real folder is compared before and after, because {why}"),
            );
            self.session.log(&format!("om-ple: {how}"));
            if let Err(e) = self.board.note("wall", &[("how", &how)]) {
                self.session.log(&format!("om-ple: {e}"));
            }
            open.is_none()
        });
        walled.then(|| first + 1 + self.users.fetch_add(1, Ordering::Relaxed))
    }
}

/// What a run came to.
pub struct Ended {
    /// Whether it ended with a finish that was taken.
    pub finished: bool,
    /// The outcome in words.
    pub how: String,
    pub summary: String,
}

/// Closes a run's journal and leaves it under the name `om-harness-model`
/// reads a run back by: `loop.log`, or `loop.partial.log` for a run that ended
/// in an error. A record is evidence and not the work: what is wrong with it
/// is said in the log.
fn close_record(session: &Session, dir: &Path, journal: FileJournal, log: &LoopLog, whole: bool) {
    let (name, head) = if whole {
        ("loop.log", "loop.head")
    } else {
        ("loop.partial.log", "loop.partial.head")
    };
    let at = dir.join(FILE_JOURNAL);
    let closed = journal
        .finish(log, &at)
        .map_err(|e| e.to_string())
        .and_then(|sum| {
            std::fs::rename(&at, dir.join(name))
                .and_then(|()| std::fs::write(dir.join(head), format!("{sum}\n")))
                .map_err(|e| e.to_string())
        });
    if let Err(e) = closed {
        session.log(&format!("om-ple: the run's record was not closed: {e}"));
    }
}

/// Runs the task and gives the final answer. An `Err` is a run that made no
/// answer, in words.
pub fn run_task(mut desk: Desk) -> Result<String, String> {
    let limit = desk
        .task
        .limits
        .agent_timeout_sec
        .map_or(NO_LIMIT, Duration::from_secs)
        .min(Duration::from_secs(86_400));
    let start = Instant::now();
    desk.session.deadline = Some(start + (limit - margin(limit)));
    // A path that holds something already is an input (packet DELIV-1).
    let named = deliverables::named(&desk.task.instruction, &desk.task.workdir);
    desk.deliverables = deliverables::missing(&desk.session, &named).unwrap_or_else(|e| {
        desk.session.log(&format!("om-ple: {e}"));
        named.clone()
    });
    let mut stood = named
        .iter()
        .filter(|p| !p.ends_with('/') && !desk.deliverables.contains(p))
        .cloned()
        .collect::<Vec<_>>();
    // So is one named without a folder that lies in some folder.
    let loose = deliverables::loose(
        &desk.task.instruction,
        &desk.task.workdir,
        &desk.deliverables,
    );
    let found = deliverables::strewn(&desk.session, &loose).unwrap_or_else(|e| {
        desk.session.log(&format!("om-ple: {e}"));
        vec![Vec::new(); loose.len()]
    });
    for (path, files) in loose.into_iter().zip(found) {
        if files.is_empty() {
            desk.loose.push(path);
        } else {
            desk.deliverables.retain(|d| *d != path);
            stood.extend(files);
        }
    }
    desk.templates = match workspace::files_among(&desk.session, &stood) {
        Ok(files) => files.into_iter().filter(|f| stood.contains(f)).collect(),
        Err(e) => {
            desk.session.log(&format!("om-ple: {e}"));
            Vec::new()
        }
    };
    if desk.settings.adaptive {
        desk.session.log(&format!(
            "om-ple: solo start, engineer cap={}, context trigger={} prompt tokens",
            desk.settings.subagents,
            desk.trigger()
        ));
    }
    let workdir = crate::packet::absolute(&desk.task.workdir, "");
    desk.opening = match workspace::Opening::read(&desk.session, &workdir) {
        Ok(opening) => opening,
        Err(why) => {
            let why =
                format!("what this run writes cannot be told from the project's own files: {why}");
            desk.session.log(&format!("om-ple: {why}"));
            desk.board.note("unopened", &[("why", &why)])?;
            workspace::Opening::default()
        }
    };
    if desk.settings.readers.is_none() {
        desk.session
            .log("om-ple: the document readers are not installed; read_document is not offered");
    }
    let desk = Arc::new(desk);
    // What is read after the work's end, for the closing words and the
    // receipts: half of what the summary leaves.
    let mut closing = desk.session.clone();
    closing.deadline = Some(start + limit.saturating_sub(CLOSING.min(limit / 20) / 2));
    let mut answer = run_agent(&desk, None, limit.saturating_sub(start.elapsed()), None).and_then(|ended| {
        if ended.summary.is_empty() {
            return Err(format!(
                "the run ended with no summary (outcome={}); what it wrote is in the working directory.{}",
                ended.how,
                deliverables::status(&closing, &desk.standing())
            ));
        }
        if !ended.finished {
            desk.session.log(&format!("om-ple: partial result ({})", ended.how));
        }
        let books = books_of(&desk, LEAD_NAME)?;
        Ok(receipts::with_results(&ended.summary, &books) + &second::closing(&desk, &closing))
    });
    crate::team::end(&desk);
    // A task may hit a model or time limit without ever calling finish.
    if !desk.copies.is_empty() {
        let (issues, unknown) = crate::delivery::review(&desk, &closing, &desk.deliverables, true);
        for reason in issues.into_iter().chain(unknown) {
            closing.log(&format!("om-ple: closing delivery review: {reason}"));
            if let Ok(summary) = &mut answer {
                summary.push_str(&format!("\nClosing delivery review: {reason}"));
            }
        }
    }
    if let Ok(answer) = &answer {
        // What goes out if the time ends while the receipts are compiled.
        desk.session.last_words(answer);
    }
    // The receipts are evidence and not the work: neither a fault nor a
    // defect in them may cost the answer.
    let closed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        receipts::close(&desk, &closing, &answer)
    }))
    .unwrap_or_else(|_| Err("it broke off (a defect in the harness)".to_string()));
    if let Err(e) = closed {
        desk.session
            .log(&format!("om-ple: the receipts were not compiled: {e}"));
    }
    answer
}

/// Runs one agent for at most `limit`: the lead, or a subagent on `packet`
/// with its end of the coordinator's bus.
pub fn run_agent(
    desk: &Arc<Desk>,
    packet: Option<&Packet>,
    limit: Duration,
    mut bus: Option<SpoolEndpoint>,
) -> Result<Ended, String> {
    let started = Instant::now();
    let (task, settings) = (&desk.task, &desk.settings);
    let mut handle = match packet {
        Some(packet) => {
            let child = desk.session.for_child(&packet.name());
            match desk.meters.of(packet) {
                Some(meter) => child.metered(meter),
                None => return Err("nothing counts what it uses (a defect in the harness)".into()),
            }
        }
        None => desk.session.clone(),
    };
    let work = limit - margin(limit);
    let cutoff = started + limit.saturating_sub(CLOSING.min(limit / 20));

    let end = started + work;
    handle.deadline = Some(handle.deadline.map_or(end, |outer| outer.min(end)));
    let session = &handle;
    let mut servers = Vec::new();
    let mut lost = String::new();
    if packet.is_none_or(|p| p.apps) {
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
    }
    // The lead watches the files the task asks for (packet DELIV-1). A
    // subagent writes what its packet says.
    let watched = packet.is_none() && !desk.deliverables.is_empty();
    let watch =
        watched.then(|| Watch::new(desk.deliverables.clone(), desk.loose.clone(), started, work));
    let transport = PleTools::new(
        session.clone(),
        task.limits,
        &task.workdir,
        servers,
        For {
            images: settings.images,
            ends: started + work,
            packet: packet.cloned(),
            desk: desk.clone(),
            watch,
        },
    )?;
    let mut task_text = task_text(task, packet, &transport, work) + &lost;
    if packet.is_none() {
        task_text.push_str(&crate::code::intake(desk));
        task_text.push('\n');
    }
    if watched {
        task_text.push_str(&format!(
            "Files the task asks for, which do not exist yet: {}. Write a first complete version of each within the first quarter of the time, then improve it; the harness checks, and refuses a finish while one is missing.\n",
            desk.deliverables.join(", ")
        ));
        if !desk.loose.is_empty() {
            task_text.push_str(&format!(
                "Of these the task names {} without a folder. If its words or the project's own rules say which folder such a file belongs in, put it there, under that exact name, and not where the working directory begins.\n",
                desk.loose.join(", ")
            ));
        }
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
    let system = system(desk, packet);
    let plan = plan(system, task_text, settings, work, declared, grants, packet)?;

    let mut model = StreamPort::new(
        settings.clone(),
        &desk.key,
        &desk.proxies,
        session.clone(),
        shelf,
        Some(cutoff),
    )?;
    if packet.is_none() {
        model.pins = Some(desk.clone());
    }
    if packet.is_none() && settings.adaptive && settings.subagents > 0 {
        model.adaptive_lead = Some((desk.clone(), started + work));
    }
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
    if packet.is_some_and(|p| p.role == Role::Engineer) {
        desk.session.start_engineering();
    }
    let run = desk.runs.fetch_add(1, Ordering::Relaxed);
    let record = desk.records.join(run.to_string());
    let mut store = DirStore::open(record.join("store")).map_err(|e| e.to_string())?;
    std::fs::write(record.join("plan.bin"), plan.encode())
        .map_err(|e| format!("the run's plan cannot be recorded: {e}"))?;
    match om_times::Writer::create(&record, om_times::Side::Harness, sha256(&plan.encode())) {
        Ok(log) => model.timed(log),
        Err(e) => session.log(&format!("om-ple: the run is not timed: {e}")),
    }
    let mut journal = FileJournal::create(&record.join(FILE_JOURNAL)).map_err(|e| e.to_string())?;
    let agent = packet.map_or(LEAD_NAME.to_string(), Packet::name);
    desk.board.note(
        "run",
        &[
            ("agent", &agent),
            ("record", &run.to_string()),
            ("model", &settings.model),
        ],
    )?;
    session.log(&format!(
        "om-ple: run opens (record={run}, model={}, identity={}, work_sec={}, tools={})",
        settings.model,
        model.identity(),
        work.as_secs(),
        plan.parts().tools.len()
    ));
    let mut gate = FinishGate::new(desk.clone(), packet.cloned(), started + work);
    let ran = run_loop_ports(
        &plan,
        &mut model,
        &mut tools,
        &mut clock,
        &mut store,
        LoopPorts {
            verifier: Some(&mut gate),
            bus: bus.as_mut().map(|b| b as &mut dyn BusPort),
            journal: Some(&mut journal),
            ..LoopPorts::default()
        },
    );
    let log = ran.as_ref().map_or_else(|abort| &abort.log, |run| &run.log);
    close_record(session, &record, journal, log, ran.is_ok());
    let facts = match model.close_times() {
        Some(Ok(head)) => format!("times_head: {head}\n{NO_TRANSCRIPT}\n"),
        Some(Err(e)) => {
            session.log(&format!("om-ple: the run is no longer timed: {e}"));
            format!("{NO_TRANSCRIPT}\n")
        }
        None => format!("{NO_TRANSCRIPT}\n"),
    };
    if let Err(e) = std::fs::write(record.join("run.txt"), facts) {
        session.log(&format!("om-ple: the run's facts were not written: {e}"));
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
    let summary = run.summary.map(|(_, bytes)| bytes).unwrap_or_default();
    let mut summary = String::from_utf8_lossy(&summary).into_owned();
    let mut how = format!("{:?}", run.outcome);
    let unresolved = gate
        .unresolved_delivery
        .as_ref()
        .or(gate.unresolved_evidence.as_ref());
    if let Some(why) = unresolved {
        how.push_str(" with unresolved delivery check");
        if !summary.is_empty() {
            summary.push_str(&format!(
                "\nPartial result. Delivery unverified. {}",
                crate::packet::clip(why, 1024)
            ));
        }
    }
    Ok(Ended {
        finished: run.outcome == LoopOutcome::Finished && unresolved.is_none(),
        how,
        summary,
    })
}

impl Desk {
    /// Keep one reply in reserve and leave room for briefing and integration.
    /// The history is shortened once it and one reply pass
    /// [`SHORTEN_PERMILLE`] of the window, so this comes a little before.
    pub fn trigger(&self) -> u64 {
        let window = self.settings.window;
        let reserve = self.settings.max_output.min(window / 2);
        let (window, reserve) = (u64::from(window), u64::from(reserve));
        let shortened = (window * u64::from(SHORTEN_PERMILLE) / 1000).saturating_sub(reserve);
        (3 * (window - reserve))
            .div_ceil(4)
            .min(shortened * 97 / 100)
    }

    pub fn brigade(&self) -> bool {
        self.settings.subagents > 0 && (!self.settings.adaptive || self.session.engineering())
    }

    /// Source conflicts and evidence dependencies can justify a blind reading in solo work.
    pub(crate) fn needs_limit_reader(&self) -> bool {
        self.board.sitrep().is_some_and(|report| {
            report.givens.iter().any(|g| {
                !g.standing.certified()
                    && (!report.conflicts.is_empty()
                        || !g.because.is_empty()
                        || report
                            .evidence
                            .iter()
                            .any(|e| e.dependencies().contains(&g.name)))
            }) || report.requirements.iter().any(|r| {
                crate::quantity::dependencies(&r.check).iter().any(|name| {
                    report
                        .givens
                        .iter()
                        .any(|g| g.name == *name && !g.standing.certified())
                })
            })
        })
    }

    pub fn can_expand(&self, left: Duration) -> bool {
        self.settings.subagents > 0
            && left >= Duration::from_secs(600)
            && self.session.lead_prompt() >= self.trigger()
            && self
                .settings
                .token_limit
                .is_none_or(|cap| self.session.reported() < u64::from(cap))
    }
}

pub(crate) fn expansion_notice() -> &'static str {
    "\nContext pressure detected. Stay solo if you can finish in this context. For substantial independent work, file sitrep with requirements, source-backed givens and checks. Certify givens, then delegate only the remaining separable packages, each with distinct ownership, inputs and a failing-on-error check. Keep completed solo files. Use team for stalled work, integrate certified outputs, and call sign_off for the whole result before finishing."
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stand;

    #[test]
    fn each_agent_is_told_who_it_is() {
        let mut stand = stand::desk("x");
        assert!(!system(&stand.desk, None).contains(LEAD));
        stand.change().settings.subagents = 2;
        assert!(system(&stand.desk, None).contains(LEAD));
        stand.package("frame", &["/app/a"], &[], crate::board::State::Working);
        let engineer = stand.packet("frame", Role::Engineer, &[], "true");
        let said = system(&stand.desk, Some(&engineer));
        for (role, text) in PROFILES {
            assert_eq!(said.contains(text), role == "software_engineer", "{role}");
        }
    }

    /// A wait before a retry stops where the work does, and after that takes a
    /// tenth of what is left.
    #[test]
    fn a_pause_never_eats_the_time_kept_for_the_summary() {
        let stand = stand::desk("x");
        let after = |ms| Instant::now() + Duration::from_millis(ms);
        let paused = |work_ends: Instant, cutoff: Instant| {
            let mut clock = Clock {
                session: stand.desk.session.clone(),
                started: Instant::now(),
                work_ends,
                cutoff,
            };
            let started = Instant::now();
            clock.pause(10_000);
            started.elapsed().as_millis()
        };
        let before = paused(after(400), after(100_000));
        assert!((300..2_000).contains(&before), "{before}");
        let past = paused(Instant::now(), after(4_000));
        assert!((300..2_000).contains(&past), "{past}");
    }

    #[test]
    fn each_workspace_has_a_user_of_its_own_where_there_is_a_wall() {
        let mut stand = stand::desk("x");
        assert_eq!(stand.desk.uid(), None);
        stand.change().walled = OnceLock::from(true);
        let first = stand.desk.settings.first_user;
        assert_eq!(stand.desk.uid(), Some(first + 1));
        assert_eq!(stand.desk.uid(), Some(first + 2));
    }

    #[test]
    fn routing_uses_current_lead_context_and_holds_after_an_engineer_starts() {
        let mut lab = stand::desk("Write `design.zip`.");
        let settings = &mut lab.change().settings;
        settings.adaptive = true;
        settings.subagents = 3;
        settings.window = 100_000;
        settings.max_output = 20_000;
        let d = &lab.desk;
        let time = Duration::from_secs(1200);
        assert!(!system(d, None).contains(LEAD));
        for _ in 0..5 {
            d.session.usage("test", 58_199, 1000, 0);
        }
        d.session.for_child("reader").usage("test", 90_000, 0, 0);
        assert!(!d.can_expand(time));
        // The history is shortened past 60,000: 80,000 less one reply.
        d.session.usage("test", 58_200, 0, 0);
        assert!(d.can_expand(time));
        assert!(!d.can_expand(Duration::from_secs(599)));
        assert!(!d.brigade());
        d.session.usage("test", 1_000, 0, 0);
        assert!(!d.can_expand(time));
        d.session.start_engineering();
        assert!(d.brigade());
    }

    #[test]
    fn scripted_impact_relinks_file_consumers_after_a_live_edit() {
        let mut lab = stand::desk("Trace the load calculation.");
        lab.file(
            "load.py",
            br#"def solve():
    data = open("loads.csv").read()
    open("result.csv", "w").write(data)
"#,
        );
        lab.file(
            "check.py",
            br#"from pathlib import Path
def inspect_load():
    Path("report.txt").write_text(Path("result.csv").read_text())
"#,
        );
        lab.change().opening =
            crate::workspace::Opening::read(&lab.desk.session, &lab.app()).unwrap();
        lab.change().settings.adaptive = true;
        lab.change().settings.subagents = 3;
        let calls = stand::model(&mut lab, |n, _| match n {
            0 | 2 => (
                "graph",
                r#"{"of":"code","about":"impact:file:loads.csv"}"#.into(),
            ),
            1 => (
                "bash",
                r#"{"command":"sed -i 's/result.csv/unused.csv/g' check.py"}"#.into(),
            ),
            _ => ("finish", r#"{"summary":"Traced load."}"#.into()),
        });
        run_agent(&lab.desk, None, Duration::from_secs(180), None).unwrap();
        let calls = calls.lock().unwrap();
        for n in [1, 3] {
            let data: serde_json::Value = serde_json::from_str(&calls[n]).unwrap();
            let last = data["messages"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()
                .to_string();
            assert!(last.contains("load.py:solve"), "{last}");
            assert_eq!(last.contains("check.py:inspect_load"), n == 1, "{last}");
            assert_eq!(last.contains("report.txt"), n == 1, "{last}");
        }
    }

    #[test]
    fn solo_offers_reader_after_named_limit_and_can_close_partial() {
        let mut lab = stand::desk("Limit 3 kg. Write shipment.json.");
        let path = lab.file(
            "shipment.json",
            br#"{"mass":2,"source":"brief","unit":"kg","accepted":true}"#,
        );
        lab.change().deliverables = vec![path];
        lab.change().settings.adaptive = true;
        lab.change().settings.cache_marks = true;
        lab.change().settings.subagents = 3;
        let report = serde_json::json!({
            "objective": "Check mass", "environment": "lab",
            "requirements": [{"id":"R1", "text":"mass", "check":"mass <- load <= $cap kg"}],
            "givens": [{"name":"cap", "what":"load cap", "value":"3", "unit":"kg",
                        "document":"brief", "place":"limit", "quote":"3 kg"}]
        });
        let calls = stand::model(&mut lab, move |n, _| match n {
            0 => ("sitrep", report.to_string()),
            _ => ("finish", r#"{"summary":"Check shipment."}"#.into()),
        });
        let end = run_agent(&lab.desk, None, Duration::from_secs(260), None).unwrap();
        assert!(
            !end.finished && end.summary.contains("Delivery unverified"),
            "{}",
            end.summary
        );
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 3);
        for (i, body) in calls.iter().enumerate() {
            let data: serde_json::Value = serde_json::from_str(body).unwrap();
            let tools = data["tools"].as_array().unwrap();
            let has = |name: &str| tools.iter().any(|t| t["function"]["name"] == name);
            assert_eq!(has("certify_givens"), i > 0);
            assert!(!has("delegate"));
            if i == 1 {
                let last = data["messages"].as_array().unwrap().last().unwrap();
                assert_eq!(last["role"], "tool");
                assert!(last.to_string().contains("cache_control"));
            }
        }
        assert!(!lab.record("waived").is_empty());
        crate::receipts::close(&lab.desk, &lab.desk.session, &Ok(end.summary)).unwrap();
        crate::receipts::replay(&lab.folder, None).unwrap();
    }

    #[test]
    fn optional_review_requires_risk_time_and_solo_work() {
        let mut lab = stand::desk("Write report.md");
        let desk = lab.change();
        desk.settings.adaptive = true;
        desk.settings.risk_review = true;
        desk.settings.subagents = 3;
        desk.deliverables = vec!["report.md".into()];
        assert!(!second::risk_offer(desk, second::LEAST));
        lab.report(
            r#"{"objective":"issue","environment":"task","open":["authority pending"],
        "requirements":[{"id":"R","text":"decision","check":"read"}],
        "conflicts":[{"about":"approval","governs":"C","superseded":"B","because":"issued"}]}"#,
        );
        let desk = &lab.desk;
        assert!(!second::risk_offer(desk, Duration::from_secs(899)));
        assert!(second::risk_offer(desk, second::LEAST));
        assert!(!second::unworked(desk));
        desk.session.start_engineering();
        assert!(!second::risk_offer(desk, second::LEAST));
    }

    #[test]
    fn conflicting_sources_unlock_review_and_unresolved_final_is_partial() {
        let mut lab = stand::desk("Issue a final decision based on 3 kg.");
        lab.change().settings.adaptive = true;
        lab.change().settings.subagents = 3;
        let report = serde_json::json!({
            "objective":"Decide","environment":"lab",
            "requirements":[{"id":"R","text":"approval","check":"confirm quantity"}],
            "conflicts":[{"about":"mass","governs":"issued C","superseded":"draft B","because":"signed by reviewer"}],
            "givens":[{"name":"mass","what":"load","value":"3","unit":"kg","document":"brief","place":"limit","quote":"3 kg"}],
            "evidence":[{"requirement":"R","target":"final","quote":"Reject","status":"unmet"}]
        });
        let calls = stand::model(&mut lab, move |n, _| match n {
            0 => ("sitrep", report.to_string()),
            _ => ("finish", r#"{"summary":"Accepted."}"#.into()),
        });
        let end = run_agent(&lab.desk, None, Duration::from_secs(260), None).unwrap();
        assert!(
            !end.finished && end.summary.contains("Delivery unverified"),
            "{}",
            end.summary
        );
        assert!(lab.desk.needs_limit_reader());
        let calls = calls.lock().unwrap();
        assert!(calls[1].contains("\"name\":\"certify_givens\""));
        assert!(calls.last().unwrap().contains("Quoted words absent"));
        assert!(!lab.record("waived").is_empty());
        crate::receipts::close(&lab.desk, &lab.desk.session, &Ok(end.summary)).unwrap();
        crate::receipts::replay(&lab.folder, None).unwrap();
    }

    #[test]
    fn verified_reset_requires_readback_before_recovering_live_state() {
        let mut lab = stand::desk("Check the answer.");
        lab.file("beam.py", b"def shear_check(): return 3\n");
        lab.change().opening =
            crate::workspace::Opening::read(&lab.desk.session, &lab.app()).unwrap();
        let settings = &mut lab.change().settings;
        settings.verified_reset = true;
        settings.window = 100_000;
        settings.max_output = 4000;
        settings.subagents = 3;
        settings.adaptive = true;
        lab.report(r#"{"objective":"Check beam","open":["no givens"],"environment":"site","requirements":[{"id":"R1","text":"load","check":"recompute"}]}"#);
        let calls = stand::model_with_prompt(&mut lab, 82000, |n, body| match n {
            0 => ("preflight", "{}".into()),
            1 | 2 | 7.. => {
                let digest = body
                    .split("== goal (")
                    .nth(1)
                    .unwrap_or("")
                    .split(',')
                    .next()
                    .unwrap_or("");
                let goal = if n != 2 { "wrong" } else { digest };
                (
                    "restate",
                    format!(
                        r#"{{"goal":"{goal}","gates":"none","attempts":"none","next_step":"check board"}}"#
                    ),
                )
            }
            3 => ("sitrep", "{}".into()),
            4 => (
                "graph",
                r#"{"of":"context","about":"recompute load"}"#.into(),
            ),
            _ => ("finish", r#"{"summary":"done"}"#.into()),
        });
        let result = run_agent(&lab.desk, None, Duration::from_secs(120), None);
        let calls = calls.lock().unwrap();
        assert!(
            calls.len() >= 5,
            "{} calls, {:?}",
            calls.len(),
            result.err()
        );
        assert!(calls[1].contains("== goal (sha256="));
        assert!(calls[2].contains("wrong"));
        assert!(calls[2].contains("wrong readback 1"));
        assert!(calls[0].contains("shear_check"));
        assert!(calls[4].contains("Objective: Check beam"));
        assert!(calls[5].contains("Text candidates only"));
        assert!(result.unwrap().finished);
        crate::receipts::close(&lab.desk, &lab.desk.session, &Ok("done".into())).unwrap();
        crate::receipts::replay(&lab.folder, None).unwrap();
    }

    #[test]
    fn child_usage_stops_next_lead_request() {
        let mut lab = crate::stand::desk("Check the answer.");
        lab.change().settings.token_limit = Some(100);
        let calls = crate::stand::model(&mut lab, |_, _| ("finish", crate::stand::FINISH.into()));
        lab.desk
            .session
            .for_child("worker")
            .usage("test", 90, 10, 80);
        let _ = run_agent(&lab.desk, None, Duration::from_secs(120), None);
        assert!(calls.lock().unwrap().is_empty());
    }
}
