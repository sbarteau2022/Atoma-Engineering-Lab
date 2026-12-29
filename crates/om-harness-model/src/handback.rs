//! The handback of a governed subagent (packet GOVERN-2, ONE_MIND.md
//! §8.4.69): what ties `om-loop dispatch --prereg` to the contract of packet
//! WHY-1 (§3.6.5; the records and the check are
//! `om_contract`'s and `om_code::contract`'s).
//!
//! # The run option
//!
//! ```text
//! om-loop --verifier handback --contract FILE --contract-base DIR --contract-brief FILE ...
//! ```
//!
//! The dispatcher gives all four to each child of a governed dispatch. FILE is
//! the contract issued for the slice, DIR the pristine copy of the base tree,
//! and the brief is put behind the task. The run's `finish` is then its
//! handback: the summary is the text of an `om-handback v3`, and the checker
//! ([`HandbackVerifier`]) holds it against the two trees. What is wrong is
//! shown to the model and the run goes on.
//!
//! # A contract follows what was changed
//!
//! A slice may own symbols, and is given the contract over them. It may own
//! whole files, and then nobody can say beforehand what it will change. So a
//! handback always answers the contract *over what was to change and what did*
//! ([`om_code::contract::issue_over`]): the first contract, issued again with
//! every symbol that changed and that it does not name. A `finish` that
//! answers the first one after such a change is shown the second. The rule
//! needs nothing but the two trees, so the dispatcher, the integration and a
//! later `govern verify` reach the same contract without asking the child.
//!
//! # What nobody here believes
//!
//! The child's word. [`answer`] is called by the child's own checker, on the
//! summary of its `finish`; by the dispatcher when the child has ended; and
//! again by `om-loop govern` (`show`, `review`, `integrate`, `verify`). Each
//! call reads the trees; the dispatcher and `govern` take the text from the
//! child's sealed log ([`of_run`]). A file of a tree
//! is read only as its manifest has it ([`HeldTree`]): one that changed since
//! is no file.
//!
//! # Left out, and stated
//!
//! A tree the code graph does not read (no Cargo package, a layout its reader
//! does not take) is held file by file: its contract names no place, every
//! file that differs is named in an `also` line, and the missing graph is a
//! [`Point`] of its own, which a reviewer rules on.
//!
//! The three callers share one checker, so a fault in it is a fault in all
//! three. A file whose path is not UTF-8 cannot be named in a contract, and a
//! tree that holds one is refused. No place may be left unread: a slice with
//! more places than its child can answer has to be cut smaller.
//!
//! Provenance: written in this repository (packet GOVERN-2, 2026-12-24). No
//! code from other repositories.

use crate::govern::Prediction;
use crate::slice_command::manifest_of;
use crate::tree::read_file;
use crate::workspace::DirWorkspace;
use om_code::contract::{ask_of, check, crossings, issue, issue_over, moved, Ask, Crossing, Tree};
use om_code::port::LinkedCode;
use om_contract::{open_points, path_word, Bound, Contract, Ends, Handback, Place, Side, Verdict};
use om_harness::agent::code::{CodePort, FileFact, FileLevel};
use om_harness::agent::sitrep;
use om_harness::agent::slice::Manifest;
use om_harness::agent::workspace::READ_LIMIT;
use om_harness::ir::harness_loop::{Disposition, EntryKind, Exclusion, LoopPlan};
use om_harness::{sha256, DeliverableStore, DirStore, LoopLog, VerifierPort, VerifyAnswer};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// The checker's name in a plan and on the command line.
pub const HANDBACK: &str = "handback";
/// The largest handback a `finish` may carry.
pub const MAX_HANDBACK_BYTES: u32 = 256 * 1024;
/// What of a contract's table one finding shows: a finding is cut at the
/// loop's `result_clip_bytes`, and a table cut in the middle helps nobody.
const TABLE_BYTES: usize = 11 * 1024;
/// The most wrong points one finding names.
const POINTS_SHOWN: usize = 24;
/// What of an earlier run's report a brief holds.
const REPORT_BYTES: usize = 24 * 1024;
/// How far from the goal and the open items the earlier run's graph is walked.
const CONTEXT_DEPTH: u32 = 4;

// ------------------------------------------------------------------ trees

/// A folder with its manifest and its graph. Every byte read from it is the
/// manifest's or is not there.
pub struct HeldTree {
    dir: PathBuf,
    manifest: Manifest,
    paths: BTreeSet<String>,
    code: LinkedCode,
    /// Why the tree gave no code graph, where it gave none: it is then read as
    /// a tree with no crate, file by file.
    no_graph: Option<String>,
}

impl HeldTree {
    /// Refused when a path is not UTF-8, or a file the graph reads is not
    /// what the manifest holds. A tree the graph does not read opens, with
    /// [`HeldTree::no_graph`] saying why.
    pub fn open(dir: &Path, manifest: Manifest) -> Result<HeldTree, String> {
        let mut paths = BTreeSet::new();
        for e in &manifest.entries {
            let path = std::str::from_utf8(&e.path).map_err(|_| {
                format!(
                    "the path {} is not UTF-8, and no contract can name it",
                    String::from_utf8_lossy(&e.path)
                )
            })?;
            paths.insert(path.to_string());
        }
        let mut lost = None;
        let read = |p: &str| {
            held(dir, &manifest, p).ok_or_else(|| "it is not what the manifest holds".to_string())
        };
        let built = LinkedCode::build(&paths, &manifest.commit, &mut |p| {
            read(p).inspect_err(|_| lost = Some(p.to_string()))
        });
        // A file that is not the manifest's is a fault of the tree; anything
        // else is a tree the graph does not read.
        if let Some(p) = lost {
            return Err(format!("{p} changed while the tree was read"));
        }
        let (code, no_graph) = match built {
            Ok(code) => (code, None),
            Err(why) => {
                let root = "Cargo.toml".to_string();
                let none = b"[workspace]\nmembers = []\n";
                let code =
                    LinkedCode::build(&BTreeSet::from([root]), &manifest.commit, &mut |_| {
                        Ok(none.to_vec())
                    })
                    .map_err(|e| e.to_string())?;
                (code, Some(why.to_string()))
            }
        };
        Ok(HeldTree {
            dir: dir.to_path_buf(),
            manifest,
            paths,
            code,
            no_graph,
        })
    }

    /// Why the tree has no code graph, if it has none.
    pub fn no_graph(&self) -> Option<&str> {
        self.no_graph.as_deref()
    }

    /// The same tree in another place: a copy whose manifest was proven.
    pub fn at(mut self, dir: &Path) -> HeldTree {
        self.dir = dir.to_path_buf();
        self
    }

    /// The tree as it stands, under these exclusions.
    pub fn now(dir: &Path, commit: &[u8], exclusions: &[Exclusion]) -> Result<HeldTree, String> {
        let mut ws = DirWorkspace::open(dir)?;
        let manifest = manifest_of(&mut ws, commit, exclusions)?;
        HeldTree::open(dir, manifest)
    }
}

/// The bytes of a file the manifest names, if they are still the ones it has.
fn held(dir: &Path, m: &Manifest, path: &str) -> Option<Vec<u8>> {
    let e = m.get(path.as_bytes())?;
    let full = dir.join(path);
    read_file(&full, READ_LIMIT)
        .ok()
        .filter(|b| sha256(b) == e.content)
}

impl Tree for HeldTree {
    fn code(&self) -> &LinkedCode {
        &self.code
    }
    fn paths(&self) -> &BTreeSet<String> {
        &self.paths
    }
    fn read(&self, path: &str) -> Option<Vec<u8>> {
        held(&self.dir, &self.manifest, path)
    }
    fn runs(&self, path: &str) -> Option<bool> {
        use std::os::unix::fs::PermissionsExt;
        self.manifest.get(path.as_bytes())?;
        let meta = self.dir.join(path).symlink_metadata().ok()?;
        meta.is_file()
            .then(|| meta.permissions().mode() & 0o111 != 0)
    }
}

// ---------------------------------------------------------------- the check

/// A handback that was taken, with the contract it answers.
#[derive(Clone, Debug)]
pub struct Taken {
    pub contract: Contract,
    pub handback: Handback,
    pub verdict: Verdict,
}

/// What [`answer`] found.
#[derive(Clone, Debug)]
pub enum Answered {
    Taken(Box<Taken>),
    /// Every point that is wrong, and what of the contract to show beside
    /// them: from which place on.
    Refused {
        wrong: Vec<String>,
        contract: Contract,
        /// The first place, counted from 1, of the contract table shown with
        /// the findings; `None` shows no table.
        show_from: Option<usize>,
    },
}

/// The text of a handback with its last line feed: a model that ends its
/// summary without one is not asked again for that.
pub fn normal(text: &str) -> String {
    let mut t = text.trim_end_matches('\n').to_string();
    t.push('\n');
    t
}

/// Holds `text`, handed in for `sent`, against the contract issued as
/// `issued` over `base`. An error is the harness's, never the subagent's: a
/// contract that is not the one this base gives.
pub fn answer(
    base: &HeldTree,
    issued: &Contract,
    sent: &HeldTree,
    text: &str,
) -> Result<Answered, String> {
    let ask = ask_of(issued);
    if issue(&base.code, &ask)? != *issued {
        return Err("the contract is not the one this base tree gives for its symbols".into());
    }
    if let (None, Some(why)) = (&base.no_graph, &sent.no_graph) {
        let wrong = vec![format!(
            "the tree you were given has a code graph and yours has none: {why}"
        )];
        return Ok(Answered::Refused {
            wrong,
            contract: issued.clone(),
            show_from: None,
        });
    }
    let contract = issue_over(&base.code, &ask, &moved(&base.code, &sent.code))?;
    let grown = contract != *issued;
    let refused = |wrong: Vec<String>, contract: Contract, show_from: Option<usize>| {
        Ok(Answered::Refused {
            wrong,
            contract,
            show_from,
        })
    };
    let again = || {
        let new = contract.touched.iter();
        let new: Vec<String> = new
            .filter(|t| !issued.touched.contains(t))
            .map(|(p, n)| format!("{p} {n}"))
            .collect();
        format!(
            "you changed {}, which the contract you were given does not name: it is issued again \
             below, over what you changed, and that is the one to answer",
            new.join(", ")
        )
    };
    let handback = match Handback::parse(&normal(text)) {
        Ok(h) => h,
        Err(e) => {
            let mut wrong = vec![e.to_string()];
            if grown {
                wrong.push(again());
            }
            return refused(wrong, contract, grown.then_some(1));
        }
    };
    if handback.contract != contract.digest() {
        let why = if grown && handback.contract == issued.digest() {
            again()
        } else {
            format!(
                "it answers the contract {}, and the one to answer is {}",
                handback.contract,
                contract.digest()
            )
        };
        return refused(vec![why], contract, Some(1));
    }
    let (verdict, _) = check(&contract, &handback, base, sent)?;
    if verdict.wrong.is_empty() {
        return Ok(Answered::Taken(Box::new(Taken {
            contract,
            handback,
            verdict,
        })));
    }
    // A handback that stops early is shown the places it did not reach.
    let left = Some(handback.places.len() + 1).filter(|n| *n <= contract.places.len());
    refused(verdict.wrong, contract, left)
}

// ---------------------------------------------------------------- the texts

/// One place as a reader needs it: what to open and what to quote.
fn place_line(n: usize, p: &Place) -> String {
    let what = match (p.side, p.sites.as_slice()) {
        (Side::Dependency, _) => format!(
            "`{}` in {}, which the change leans on: quote one whole line of code of it that does \
             not write its name",
            p.within, p.path
        ),
        (Side::Caller, []) if p.writes.is_empty() => {
            format!("the file {}: quote one whole line of it", p.path)
        }
        (Side::Caller, []) => format!(
            "the file {}: quote one whole line of it that writes {}",
            p.path,
            p.writes.join(" or ")
        ),
        (Side::Caller, sites) => {
            let lines: Vec<String> = sites.iter().map(|s| s.line.to_string()).collect();
            let within = match p.within.as_str() {
                "-" => "outside every symbol".to_string(),
                w => format!("in `{w}`"),
            };
            let (word, each) = match lines.len() {
                1 => ("line", "quote it whole"),
                _ => ("lines", "quote each whole, in this order"),
            };
            format!("{} {word} {} {within}: {each}", p.path, lines.join(", "))
        }
    };
    format!("place {n}: {} {what}\n", p.side.name())
}

/// The contract as its reader needs it, places from number `from` on, as
/// many as fit in `room` bytes.
pub fn table(c: &Contract, from: usize, room: usize) -> String {
    let mut o = format!("contract {}\n", c.digest());
    for (path, name) in &c.touched {
        let _ = writeln!(o, "to change: {} {name}", path_word(path));
    }
    let mut shown = from.saturating_sub(1);
    for (n, p) in c.places.iter().enumerate().skip(shown) {
        let line = place_line(n + 1, p);
        if o.len() + line.len() > room && shown >= from {
            break;
        }
        o.push_str(&line);
        shown = n + 1;
    }
    if shown < c.places.len() {
        let _ = writeln!(
            o,
            "places {} to {} are shown when the ones before them are answered",
            shown + 1,
            c.places.len()
        );
    }
    for (n, r) in c.context.iter().enumerate() {
        let _ = writeln!(o, "context {}: {r}", n + 1);
    }
    let _ = writeln!(
        o,
        "the graph could not resolve {} names in what you change, and left out {} files that write \
         one of them and cannot reach it",
        c.unresolved, c.untied
    );
    o
}

/// How a handback is written. Part of every brief.
const FORM: &str = "\
The summary of your finish is your handback: plain lines, in this order, nothing else.

om-handback v3
contract DIGEST
place 1 holds
quote THE WHOLE LINE, without the spaces before and after it
because WHY YOUR CHANGE LEAVES IT TRUE, in three words or more
place 2 changed
context 1 uses
because WHAT YOU DID ABOUT IT
also PATH
because WHAT ELSE CHANGED IN THAT FILE AND WHY
untouched PATH SYMBOL
because WHY IT NEEDED NO CHANGE
end

- One `place` for every place of the contract, by its number. `holds`: you opened it and it stays
  true; one `quote` for each line named. `changed`: your change edits it. The same reason as place
  4's is written `because as 4`.
- One `context` for every node: `uses`, `meets` (it speaks against the work) or `sets-aside`.
- One `also` for every file that differs in anything but the symbols to change: a new file, a
  document, a `use`, a comment elsewhere, two items that changed places. In the order of their
  paths. A space in a path is written `%20`.
- One `untouched` for every symbol listed as `to change` that you did not change.
- Leave out the lines you have nothing for. The orchestrator compares all of it with the two trees.

If something stops you, that is a question and not an end. Say what kind of limit it is and why it
holds, try another way against it, and put what you found between the last `untouched` and `end`:

bound NAME
kind measured | derived | frozen | resource
goal WHAT WAS WANTED
claim WHAT THE LIMIT SAYS CANNOT BE HAD
null CRIES/WORLDS PATH        (measured: how often the test cries where nothing is there)
power SEEN/WORLDS PATH        (measured: how often it sees what was planted)
assume held | broken | untested PREMISE        (derived: every premise)
cause instrument | question | assumption | representation | redundant | resource | law
why WHY IT HOLDS
evidence SHA256 PATH          (a file of your tree)
applies WHERE ELSE THE REASON HOLDS
there WHAT IT SAYS THERE
redesign CAUSE IT ATTACKS
approach WHAT IS DONE INSTEAD
predicts WHAT IT WILL SHOW
fails-if WHAT WOULD REFUTE IT
found-on THE DATA THAT SUGGESTED IT
judged-on OTHER DATA IT IS JUDGED ON
state proposed | kept PATH | refuted PATH
ends iterate N | owner QUESTION? | law
";

/// What the dispatcher puts behind a slice's task: the contract, what was
/// predicted, the failed run before it, and how to finish.
pub fn brief(
    c: &Contract,
    no_graph: Option<&str>,
    id: &str,
    design: &str,
    predictions: &[Prediction],
    before: &str,
) -> String {
    let mut o = String::from("\n\n# The contract of this task\n\n");
    o.push_str(&table(c, 1, usize::MAX));
    if let Some(why) = no_graph {
        let _ = writeln!(
            o,
            "This tree has no code graph ({why}), so no place can be named: look yourself for what \
             uses each file you change, and say what you found in its `also` line. The reviewer \
             rules on it."
        );
    } else if c.touched.is_empty() {
        o.push_str(
            "You are given whole files, so nothing is named to change yet. Before you change a \
             symbol, read who uses it and what it leans on. When you finish, the contract is \
             issued again over what you changed, and you answer that one.\n",
        );
    }
    if no_graph.is_none() {
        o.push_str(
            "The graph holds symbols of the packages' source files alone. For a script, a document \
             or a manifest you change, look yourself for what uses it, and say what you found in \
             its `also` line. The reviewer rules on it.\n",
        );
    }
    let _ = write!(o, "\n# What was predicted ({id})\n\n{design}\n");
    for p in predictions {
        let _ = writeln!(
            o,
            "{id}:{}: {} It is refuted if {}.",
            p.id, p.prediction, p.falsified_if
        );
    }
    if !before.is_empty() {
        let _ = write!(o, "\n# The attempt before this one\n\n{before}\n");
    }
    let _ = write!(o, "\n# How to finish\n\n{FORM}");
    // The brief is part of the run's goal, and the harness refuses to reset a
    // run whose goal holds a line its own report could be mistaken for. The
    // earlier run's report is made of such lines.
    let quoted = |l: &str| match l.starts_with("== ") || l.starts_with("SITUATION REPORT") {
        true => format!("  {l}\n"),
        false => format!("{l}\n"),
    };
    o.lines().map(quoted).collect()
}

/// The findings a model is shown, or what the dispatcher says of a slice.
pub fn findings(wrong: &[String], c: &Contract, show_from: Option<usize>) -> String {
    let mut o = format!("the handback is not taken: {} points\n", wrong.len());
    for w in wrong.iter().take(POINTS_SHOWN) {
        let _ = writeln!(o, "wrong: {w}");
    }
    if wrong.len() > POINTS_SHOWN {
        let _ = writeln!(o, "and {} more", wrong.len() - POINTS_SHOWN);
    }
    if let Some(from) = show_from {
        let _ = write!(o, "\n{}", table(c, from, TABLE_BYTES));
    }
    o
}

fn receipt(t: &Taken) -> String {
    let v = &t.verdict;
    format!(
        "handback taken\ncontract {}\nhandback {}\nplaces {}: changed {}, held {} for {} reasons\ncontext {}\nalso {}\nuntouched {}\nbounds {}\n",
        t.contract.digest(),
        sha256(t.handback.render().as_bytes()),
        t.contract.places.len(),
        v.changed,
        v.held,
        v.reasons,
        t.contract.context.len(),
        t.handback.also.len(),
        v.untouched.len(),
        t.handback.bounds.len()
    )
}

// -------------------------------------------------------------- the checker

/// The finish checker of a governed subagent's run.
pub struct HandbackVerifier {
    base: HeldTree,
    contract: Contract,
    work: PathBuf,
    commit: Vec<u8>,
    exclusions: Vec<Exclusion>,
}

impl HandbackVerifier {
    /// Reads the contract and the base tree. Refused where the contract is not
    /// the one this base gives: the child would answer for another tree.
    pub fn open(
        contract: &Path,
        base: &Path,
        work: &Path,
        commit: &[u8],
        exclusions: &[Exclusion],
    ) -> Result<HandbackVerifier, String> {
        let text = std::fs::read_to_string(contract)
            .map_err(|e| format!("cannot read the contract {}: {e}", contract.display()))?;
        let contract = Contract::parse(&text).map_err(|e| e.to_string())?;
        let base = HeldTree::now(base, commit, exclusions)?;
        if issue(&base.code, &ask_of(&contract))? != contract {
            return Err(
                "--contract is not the one --contract-base gives for its symbols".to_string(),
            );
        }
        Ok(HandbackVerifier {
            base,
            contract,
            work: work.to_path_buf(),
            commit: commit.to_vec(),
            exclusions: exclusions.to_vec(),
        })
    }

    /// The `run.txt` line.
    pub fn line(&self) -> String {
        format!(
            "contract: {HANDBACK} sha256={} to-change={} places={} context={}\n",
            self.contract.digest(),
            self.contract.touched.len(),
            self.contract.places.len(),
            self.contract.context.len()
        )
    }
}

impl VerifierPort for HandbackVerifier {
    fn verify(&mut self, name: &[u8], summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        let refuse = |why: String| OmError::Refused(format!("harness.handback: {why}"));
        if name != HANDBACK.as_bytes() {
            return Err(refuse(format!(
                "this checker is {HANDBACK}, asked as {:?}",
                String::from_utf8_lossy(name)
            )));
        }
        if !self.work.is_dir() {
            return Err(refuse(format!("{} is no folder", self.work.display())));
        }
        // What stands in the child's tree is the child's to mend.
        let sent = match HeldTree::now(&self.work, &self.commit, &self.exclusions) {
            Ok(sent) => sent,
            Err(why) => {
                let why = format!("your tree cannot be handed back as it is: {why}\n");
                return Ok(VerifyAnswer::Fail(why.into_bytes()));
            }
        };
        let text = String::from_utf8_lossy(summary);
        Ok(
            match answer(&self.base, &self.contract, &sent, &text).map_err(refuse)? {
                Answered::Taken(t) => VerifyAnswer::Pass(receipt(&t).into_bytes()),
                Answered::Refused {
                    wrong,
                    contract,
                    show_from,
                } => VerifyAnswer::Fail(findings(&wrong, &contract, show_from).into_bytes()),
            },
        )
    }
}

// ------------------------------------------------------------ a sealed run

/// The handback the sealed log of a run ends with. Refused when its plan names
/// another checker or none: then nothing held its finish.
pub fn of_run(run: &Path) -> Result<String, String> {
    let read = |name: &str| {
        std::fs::read(run.join(name)).map_err(|e| format!("cannot read the run's {name}: {e}"))
    };
    let plan = LoopPlan::decode(&read("plan.bin")?).map_err(|e| e.to_string())?;
    let checker = plan.parts().verifier.as_ref().map(|v| v.name.as_slice());
    if checker != Some(HANDBACK.as_bytes()) {
        return Err(format!(
            "the run's plan names the finish checker {}, not {HANDBACK}",
            checker.map_or("none".into(), String::from_utf8_lossy)
        ));
    }
    let head = String::from_utf8_lossy(&read("loop.head")?).into_owned();
    let head = crate::dispatch::digest_from_hex(head.trim())
        .ok_or_else(|| "the run's loop.head is not a digest".to_string())?;
    let log = LoopLog::read_verified(&run.join("loop.log"), head).map_err(|e| e.to_string())?;
    let mut found = None;
    for entry in log.entries() {
        let EntryKind::Turn(turn) = &entry.body().kind else {
            continue;
        };
        for call in &turn.calls {
            if let Disposition::Finished {
                summary,
                pass: Some(_),
            } = call.disposition
            {
                found = Some(summary);
            }
        }
    }
    let summary = found.ok_or_else(|| "the run has no finish its checker took".to_string())?;
    let store = DirStore::open(run.join("store")).map_err(|e| e.to_string())?;
    let bytes = store
        .get(&summary)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "the run's store does not hold its handback".to_string())?;
    if sha256(&bytes) != summary {
        return Err("the run's store holds another text than its handback".to_string());
    }
    let text = String::from_utf8(bytes).map_err(|_| "the handback is not UTF-8".to_string())?;
    Ok(normal(&text))
}

/// Holds the handback a finished run ended with against the trees, whatever
/// its own checker answered: `own` is the tree it submitted. The dispatcher and
/// `om-loop govern` both take a handback through this and nothing else.
pub fn take(
    base: &HeldTree,
    issued: &Contract,
    own: &HeldTree,
    run: &Path,
) -> Result<Taken, String> {
    match answer(base, issued, own, &of_run(run)?)? {
        Answered::Taken(t) => Ok(*t),
        Answered::Refused { wrong, .. } => Err(format!(
            "{} points of the handback are wrong: {}",
            wrong.len(),
            wrong.join("; ")
        )),
    }
}

/// The nodes of a failed run its next attempt has to answer, and what they
/// say. A run whose record does not open is still a failure to take account
/// of, and the reason it did not open is said.
pub fn before(run: &Path) -> (Vec<String>, String) {
    let nodes = crate::context_command::context(run, CONTEXT_DEPTH);
    let report = sitrep::facts_from_folder(run)
        .and_then(|f| sitrep::render(&f, REPORT_BYTES))
        .map(|r| r.text);
    match (nodes, report) {
        (Ok(lines), Ok(text)) => {
            let nodes = lines.lines().filter_map(|l| l.strip_prefix("context "));
            (nodes.map(str::to_string).collect(), text)
        }
        (Err(e), _) => (Vec::new(), format!("Its record does not open: {e}")),
        (_, Err(e)) => (Vec::new(), format!("Its report cannot be written: {e}")),
    }
}

// ----------------------------------------------------- what is left to rule on

/// Something a handback leaves for a reader, which an accept has to rule on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Point {
    /// `SLICE:KIND:N`, `graph:1` or `prediction:ID`.
    pub id: String,
    pub text: String,
}

/// A bound that goes on after the work lands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Next {
    pub slice: String,
    pub bound: Digest32,
    pub text: String,
}

fn bound_text(b: &Bound) -> String {
    let ends = match &b.ends {
        Ends::Law => "a law".to_string(),
        Ends::Owner(q) => format!("a question to the owner: {q}"),
        Ends::Iterate(n) => match b.redesigns.get((*n as usize).wrapping_sub(1)) {
            Some(r) => format!("it goes on with: {}", r.approach),
            None => format!("it goes on with redesign {n}"),
        },
    };
    let open = open_points(b);
    let open = if open.is_empty() {
        String::new()
    } else {
        format!("; open: {}", open.join("; "))
    };
    format!("bound {}: {}; {ends}{open}", b.name, b.claim)
}

/// What one slice leaves to rule on, given the merge it went into.
pub fn points(
    slice: &str,
    t: &Taken,
    base: &HeldTree,
    own: &HeldTree,
    merged: &HeldTree,
) -> Result<Vec<Point>, String> {
    let mut out = Vec::new();
    let mut add = |kind: &str, texts: Vec<String>| {
        for (n, text) in texts.into_iter().enumerate() {
            out.push(Point {
                id: format!("{slice}:{kind}:{}", n + 1),
                text,
            });
        }
    };
    let place = |n: usize| {
        t.contract
            .places
            .get(n)
            .map_or(format!("place {}", n + 1), |p| {
                format!("place {}, {} {} {}", n + 1, p.side.name(), p.path, p.within)
            })
    };
    let still = t.handback.untouched.iter();
    add(
        "untouched",
        still
            .map(|(p, n, because)| format!("{p} {n} was to change and did not: {because}"))
            .collect(),
    );
    let said = t.verdict.reworded.iter();
    add(
        "reworded",
        said.map(|(p, n)| {
            format!("{p} {n} was to change, and only a comment or a line break of it did")
        })
        .collect(),
    );
    add("outside", outside(base, own));
    add("bound", t.handback.bounds.iter().map(bound_text).collect());
    let crossed = match merged.no_graph() {
        None => crossings(&t.contract, base, own, merged)?,
        Some(_) => Vec::new(),
    };
    add(
        "crossing",
        crossed
            .into_iter()
            .map(|c| match c {
                Crossing::Moved { place: n } => format!(
                    "{}: answered as this slice's tree had it, and another slice changed it",
                    place((n as usize).saturating_sub(1))
                ),
                Crossing::Added { side, path, within } => format!(
                    "{} {path} {within}: tied to this change, and written by another slice",
                    side.name()
                ),
                Crossing::Gone { path, name } => {
                    format!("{path}: another slice names {name}, which this change took away")
                }
            })
            .collect(),
    );
    Ok(out)
}

/// The files a slice changed that the graph of its tree holds no symbols of,
/// in one text: nobody was told what else uses them. None where the tree has
/// no graph at all, which [`without_graph`] says.
fn outside(base: &HeldTree, own: &HeldTree) -> Vec<String> {
    if base.no_graph.is_some() {
        return Vec::new();
    }
    let blind = |t: &HeldTree, p: &str| {
        let level = |f: FileFact| f.level == FileLevel::Symbols;
        t.paths.contains(p) && !t.code.file(p.as_bytes()).is_ok_and(level)
    };
    let of = |t: &HeldTree, p: &str| t.manifest.get(p.as_bytes()).map(|e| e.content);
    let all = base.paths.union(&own.paths);
    let changed = all.filter(|p| of(base, p) != of(own, p) && (blind(base, p) || blind(own, p)));
    let named: Vec<&str> = changed.map(String::as_str).collect();
    if named.is_empty() {
        return Vec::new();
    }
    vec![format!(
        "the graph holds no symbols of {}: no contract could say what else uses what changed there",
        named.join(", ")
    )]
}

/// What a dispatch leaves to rule on because a tree has no code graph: nobody
/// was told what else uses the files that changed.
pub fn without_graph(base: &HeldTree, merged: &HeldTree) -> Vec<Point> {
    let text = match (base.no_graph(), merged.no_graph()) {
        (Some(why), _) => format!(
            "this tree has no code graph ({why}): no contract could say what else uses the changed files"
        ),
        (None, Some(why)) => format!(
            "the merged tree has no code graph ({why}): what one slice changed under another's answer was not looked for"
        ),
        (None, None) => return Vec::new(),
    };
    vec![Point {
        id: "graph:1".to_string(),
        text,
    }]
}

/// The predictions no slice's handback says it uses or meets.
pub fn untaken(id: &str, predictions: &[Prediction], all: &[(String, Taken)]) -> Vec<Point> {
    use om_contract::Taken as How;
    let takes = |t: &Taken, node: &str| {
        let nodes = t.contract.context.iter().zip(&t.handback.context);
        nodes
            .filter(|(r, _)| *r == node)
            .any(|(_, (how, _))| *how != How::SetsAside)
    };
    predictions
        .iter()
        .filter(|p| {
            let node = format!("{id}:{}", p.id);
            !all.iter().any(|(_, t)| takes(t, &node))
        })
        .map(|p| Point {
            id: format!("prediction:{}", p.id),
            text: format!("every slice sets {} aside: {}", p.id, p.prediction),
        })
        .collect()
}

/// The bounds of a handback that go on.
pub fn next(slice: &str, h: &Handback) -> Vec<Next> {
    h.bounds
        .iter()
        .filter(|b| b.ends != Ends::Law)
        .map(|b| Next {
            slice: slice.to_string(),
            bound: b.digest(),
            text: bound_text(b),
        })
        .collect()
}

/// What a slice's contract is asked for with.
pub fn ask_for(
    slice: &str,
    id: &str,
    commit: &str,
    touched: Vec<(String, String)>,
    predictions: &[Prediction],
    earlier: Vec<String>,
) -> Ask {
    let mut context: Vec<String> = predictions
        .iter()
        .map(|p| format!("{id}:{}", p.id))
        .collect();
    context.extend(earlier);
    Ask {
        packet: format!("{id}/{slice}"),
        base: commit.to_string(),
        touched,
        context,
        may_leave: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contract(places: usize) -> Contract {
        let place = |n: usize| Place {
            side: Side::Caller,
            class: "use".into(),
            path: format!("src/file_{n}.rs"),
            within: "f".into(),
            sites: vec![],
            writes: vec!["g".into()],
        };
        Contract {
            packet: "P/s".into(),
            base: "c0".into(),
            graph: Digest32([1; 32]),
            may_leave: 0,
            unresolved: 0,
            untied: 0,
            touched: vec![("src/a.rs".into(), "g".into())],
            places: (1..=places).map(place).collect(),
            context: vec!["P:P1".into()],
        }
    }

    #[test]
    fn a_table_is_shown_in_parts_that_leave_nothing_out() {
        let c = contract(400);
        let mut from = 1;
        let mut seen = Vec::new();
        while from <= 400 {
            let t = table(&c, from, TABLE_BYTES);
            assert!(t.len() < 16 * 1024, "{}", t.len());
            assert!(t.contains("context 1: P:P1") && t.contains("to change: src/a.rs g"));
            let of = |l: &str| l.strip_prefix("place ")?.split_once(':')?.0.parse().ok();
            let part: Vec<usize> = t.lines().filter_map(of).collect();
            assert_eq!(part.first(), Some(&from));
            from = part.last().unwrap() + 1;
            let rest = format!("places {from} to 400 are shown when");
            assert_eq!(t.contains(&rest), from <= 400, "{from}");
            seen.extend(part);
        }
        assert_eq!(seen, (1..=400).collect::<Vec<_>>());
        // One place is shown however little room there is.
        assert!(table(&c, 7, 1).contains("place 7: "));
        assert!(table(&c, 1, usize::MAX).contains("place 400: "));
    }

    #[test]
    fn a_brief_holds_no_line_the_harness_reads_as_its_own() {
        let p = Prediction {
            id: "P1".into(),
            prediction: "it holds".into(),
            falsified_if: "it does not".into(),
        };
        let report = "SITUATION REPORT v1\n== gates\nnone\n";
        let b = brief(&contract(2), None, "PR-X", "== not a heading", &[p], report);
        for l in b.lines() {
            assert!(
                !l.starts_with("== ") && !l.starts_with("SITUATION REPORT"),
                "{l}"
            );
        }
        assert!(b.contains("\n  == gates\nnone\n") && b.contains("\n  == not a heading\n"));
        assert!(b.contains("PR-X:P1: it holds It is refuted if it does not."));
        assert!(!b.contains("whole files") && !b.contains("no code graph"));
        let b = brief(&contract(0), Some("no package"), "PR-X", "d", &[], "");
        assert!(b.contains("This tree has no code graph (no package)"));
        assert!(!b.contains("The attempt before this one"));
    }

    #[test]
    fn findings_name_so_many_points_and_count_the_rest() {
        let wrong: Vec<String> = (1..=30).map(|n| format!("point {n}")).collect();
        let f = findings(&wrong, &contract(1), None);
        assert!(f.starts_with("the handback is not taken: 30 points\nwrong: point 1\n"));
        assert!(f.contains("wrong: point 24\nand 6 more\n") && !f.contains("place 1"));
        assert!(findings(&wrong[..1], &contract(1), Some(1)).contains("place 1: caller the file"));
        assert_eq!(normal("a\nb"), "a\nb\n");
        assert_eq!(normal("a\n\n\n"), "a\n");
    }
}
