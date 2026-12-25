//! `om-loop kit` (packet KIT-1, ONE_MIND.md §8.4.42): the agent's own
//! skills and tools, which the agent writes, edits and updates, and which
//! change only on an independent accept.
//!
//! ```text
//! om-loop kit init KIT
//! om-loop kit check DIR
//! om-loop ... --kit KIT                      a run offers the kit, and a draft of it
//! om-loop kit propose KIT RUN_OUT --author NAME
//! om-loop kit trial KIT PROPOSAL --runner NAME --template FILE --task-set FILE --out OUT ...
//! om-loop kit review KIT PROPOSAL FILE
//! om-loop kit apply KIT PROPOSAL
//! om-loop kit revert KIT --to DIGEST --by NAME --reason TEXT
//! om-loop kit verify KIT
//! ```
//!
//! # What a kit is
//!
//! A directory `KIT` whose `live/` holds `skills/NAME/SKILL.md` and
//! `tools/NAME/TOOL.md` + `tools/NAME/plan.json`, and nothing else
//! ([`read_tree`]). `SKILL.md` and `TOOL.md` open with the front matter of the
//! Agent Skills format (`name:` equal to the folder, `description:`).
//! `plan.json` is one [`KitTool`]: the tool's parameters and a typed work plan
//! (packet KIT-3, ONE_MIND.md §8.4.43), read by the strict reader that reads a
//! model's calls. A call runs the plan under the gates of
//! [`crate::work_run`], with the call's texts as `$ARG_name`.
//! The kit's identity is the digest of its files ([`manifest_digest`]).
//! Beside `live/`: `versions/DIGEST/` (every kit that was ever live, kept),
//! `proposals/DIGEST/`, `reviews/`, `evidence/`, and the ledger
//! `kit.record` / `kit.head` (the layout of the governed record, under its
//! own header and domain, and like it the record is written before its head).
//!
//! # The cycle
//!
//! 1. **Run.** `om-loop --kit KIT` refuses a kit whose `live/` is not the
//!    version its ledger says is live. It copies the kit to `OUT/kit`
//!    (the jail reads it; nothing writes it) and to `OUT/kit-draft` (the
//!    jail may write it), and offers the tool `skill` (the skills by name,
//!    and how to change the kit) and one tool per kit tool. The
//!    agent writes, edits and deletes skills and tools in the draft with its
//!    ordinary tools, and writes
//!    `PROPOSAL.md`: a `**Design.**` line and a `**Predictions.**` table
//!    with a falsifier per row (the governed shape of §8.4.36). Nothing
//!    the run does changes the kit.
//! 2. **Propose.** `kit propose` binds the draft, its base, the author and
//!    the run's model in the ledger, and keeps the files under
//!    `proposals/DIGEST/`.
//! 3. **Trial** (packet KIT-2, [`crate::kit_trial`]). `kit trial` runs the
//!    proposal's kit against the live kit in a dedicated workspace: the
//!    same task set, model, budgets and gates, every run in its own fresh
//!    copy, and writes a receipt of every run's chain head and gate. The
//!    verdict is fixed in code; the runner may not be the author.
//! 4. **Review.** `kit review` takes a review file of the §8.4.36 format
//!    (its `dispatch-head` line names the proposal). A reviewer that is the
//!    author, or runs on the author's model, is refused as self-approval;
//!    an accept needs every prediction decided, an attempt to break the
//!    change, and no blocking finding open. The file and its evidence are
//!    kept by digest. An accept also needs the proposal's latest trial to
//!    have run on the live kit and been worthy, and must cite its receipt.
//! 5. **Apply.** `kit apply` needs the latest review of the proposal to be
//!    an accept written after its latest trial, that trial worthy and on
//!    the live kit, and the live kit to still be the proposal's base. It writes
//!    its intent, swaps `live/` for the new version and writes `applied`;
//!    killed in between, the next `kit` command finishes it.
//! 6. **Revert.** `kit revert` puts back any version that was live before,
//!    with who and why in the ledger (G-HAR-5).
//!
//! # What the agent cannot change
//!
//! The kit holds skills and tool plans only. The jail, the run's flags,
//! the gates and these checks are the harness's code and its command line;
//! no file the agent can write reaches them. A kit tool's scripts run in a
//! jail that grants no more than the `shell` tool's, so a tool the agent
//! wrote can do nothing the agent could not already do by hand; `--kit` is
//! refused beside `--unjailed-shell`.
//!
//! # The frontier, read 2026-12-23, and what is taken
//!
//! - Voyager (Wang et al., 2023): a skill library of programs, each stored
//!   only after it was verified, retrieved by description. Taken: skills
//!   offered by name and description; stored only after a check, here an
//!   independent review instead of the agent's own.
//! - Darwin Gödel Machine (Zhang et al., arXiv 2505.22954, 2025): an agent
//!   that edits its own tools is run sandboxed, and every version is kept
//!   in an archive. Taken: the jail, and `versions/` with revert.
//! - SkillRevise (arXiv 2606.01139): skills revised against a fixed
//!   verifier, not the reviser's own judgment. Taken: the reviewer is not
//!   the author.
//! - Agent Skills (Anthropic, 2025): `SKILL.md` with `name` and
//!   `description` front matter. Taken as the file format.
//!
//! Left out, and stated: identities are declared names (as in §8.4.36);
//! evidence is bound by digest, not judged; whether a change helps is
//! measured by the trial's gates and tokens, with no statistics.
//!
//! Provenance: written in this repository (packet KIT-1, 2026-12-23). No
//! code from other repositories.

use crate::dispatch::digest_from_hex;
use crate::govern::{
    check_name, evidence_paths, head_file, parse_governed_block, parse_record_in, parse_review,
    read_bounded, record_text_in, write_durable, Governed, HeadFile, Outcome, Review, HEAD_BEHIND,
};
use crate::wire::parse_arguments_typed;
use crate::work_tool::{class, types, WorkTool, RULES};
use om_harness::ir::harness_loop::{check_offer, CallArgs};
use om_harness::ir::work_plan::{Class, KitTool, Order, Param, Solution, Step, WorkPlan};
use om_harness::sha256;
use om_ir::digest::Digest32;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The first line of a kit's ledger.
pub const RECORD_HEADER: &str = "om-kit record v1";
const ENTRY_DOMAIN: &[u8] = b"om-kit-entry-v1";
const MANIFEST_DOMAIN: &[u8] = b"om-kit-manifest-v1";
const PROPOSAL_DOMAIN: &[u8] = b"om-kit-proposal-v1";
/// The file of a draft that says what a change is for.
pub const PROPOSAL_FILE: &str = "PROPOSAL.md";
/// What `om-loop --kit` writes in OUT: the base and the run's model.
pub const RUN_FILE: &str = "kit.txt";
const RUN_HEADER: &str = "om-kit run v1";
/// Where a run's kit and draft are, relative to the shell's directory
/// (`OUT/work`). The plan binds no absolute path.
pub const RUN_KIT: &str = "kit";
pub const RUN_DRAFT: &str = "kit-draft";
/// Bounds of one kit.
pub const MAX_SKILLS: usize = 64;
pub const MAX_TOOLS: usize = 32;
pub const MAX_KIT_FILE: u64 = 64 << 10;
/// The tool names a kit may not take: the loop's own and the kit's.
pub const RESERVED_TOOLS: [&str; 5] = ["finish", "load_pack", "shell", "skill", "work"];
/// The file of a tool that says what it does.
const PLAN_FILE: &str = "plan.json";

// ---------------------------------------------------------------- the tree

/// A kit's files, by relative path, sorted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    pub files: Vec<(String, Vec<u8>)>,
    /// `PROPOSAL.md`, when the tree is a draft that has one.
    pub proposal: Option<Vec<u8>>,
}

/// A skill or a tool, as its front matter declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub description: String,
    pub body: String,
}

fn skill_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn tool_name(name: &str) -> bool {
    let b = name.as_bytes();
    (1..=48).contains(&b.len())
        && b[0].is_ascii_lowercase()
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
}

fn text_of(path: &str, bytes: &[u8]) -> Result<String, String> {
    let text = String::from_utf8(bytes.to_vec())
        .map_err(|_| format!("the kit file {path} is not UTF-8"))?;
    if text.contains('\r') || text.contains('\0') {
        return Err(format!(
            "the kit file {path} holds a carriage return or a NUL byte"
        ));
    }
    Ok(text)
}

/// The front matter of a `SKILL.md` or `TOOL.md`: `---`, `name: NAME`,
/// `description: TEXT`, `---`, then the body.
pub fn entry_of(path: &str, folder: &str, bytes: &[u8]) -> Result<Entry, String> {
    let text = text_of(path, bytes)?;
    let fault = |why: &str| format!("the kit file {path}: {why}");
    let Some(rest) = text.strip_prefix("---\n") else {
        return Err(fault("it does not open with a `---` front matter line"));
    };
    let (front, body) = match rest.find("\n---\n") {
        Some(end) => (&rest[..end], &rest[end + 5..]),
        None => match rest.strip_suffix("\n---") {
            Some(front) => (front, ""),
            None => return Err(fault("its front matter has no closing `---` line")),
        },
    };
    let (mut name, mut description) = (None, None);
    for line in front.lines() {
        if let Some(v) = line.strip_prefix("name:") {
            if name.replace(v.trim().to_string()).is_some() {
                return Err(fault("its front matter names `name` twice"));
            }
        } else if let Some(v) = line.strip_prefix("description:") {
            if description.replace(v.trim().to_string()).is_some() {
                return Err(fault("its front matter names `description` twice"));
            }
        }
    }
    let name = name.ok_or_else(|| fault("its front matter has no `name:` line"))?;
    if name != folder {
        return Err(fault(&format!(
            "its front matter says name {name:?}, and its folder is {folder:?}"
        )));
    }
    let description =
        description.ok_or_else(|| fault("its front matter has no `description:` line"))?;
    if description.is_empty() || description.len() > 1024 {
        return Err(fault("its description is empty or longer than 1024 bytes"));
    }
    let body = body.trim().to_string();
    Ok(Entry {
        name,
        description,
        body,
    })
}

/// The tool a `plan.json` holds: strict JSON, then the types, as a model's
/// call is read.
pub fn tool_of(path: &str, bytes: &[u8]) -> Result<KitTool, String> {
    let fault = |why: String| format!("the kit file {path}: {why}");
    match parse_arguments_typed(bytes) {
        CallArgs::Malformed(m) => Err(fault(m.says().to_string())),
        CallArgs::Parsed { values, .. } => {
            KitTool::from_args(&values).map_err(|m| fault(m.to_string()))
        }
    }
}

/// The tool `name` as a run offers it, from its `TOOL.md` and `plan.json`
/// (each a path and its bytes), held to what a run's plan takes: a kit that
/// was accepted must not be the reason a run cannot start.
fn offered(
    name: &str,
    (text_path, text): &(String, Vec<u8>),
    (plan_path, plan): &(String, Vec<u8>),
) -> Result<WorkTool, String> {
    let entry = entry_of(text_path, name, text)?;
    let kit = tool_of(plan_path, plan)?;
    let mut description = entry.description;
    if !entry.body.is_empty() {
        description.push_str("\n\n");
        description.push_str(&entry.body);
    }
    let does = match class(&kit)? {
        Class::Look => "it changes nothing".to_string(),
        Class::Change => format!("it may change {}", kit.plan.scope.join(", ")),
    };
    description.push_str(&format!(
        " (From your kit: ../{RUN_KIT}/{plan_path}; {does}.)"
    ));
    let tool = WorkTool::of_kit(name, description, kit);
    check_offer(0, &tool.offer)
        .map_err(|(what, detail)| format!("the kit's tools/{name}: {what} ({detail})"))?;
    Ok(tool)
}

fn names_in(dir: &Path, what: &str) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    for e in fs::read_dir(dir).map_err(|e| format!("cannot list {}: {e}", dir.display()))? {
        let e = e.map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
        let name = e
            .file_name()
            .into_string()
            .map_err(|_| format!("a name under {} is not UTF-8", dir.display()))?;
        let meta = fs::symlink_metadata(e.path())
            .map_err(|err| format!("cannot read {}: {err}", e.path().display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("{what}{name} is a symbolic link; a kit holds none"));
        }
        names.push(name);
    }
    names.sort();
    Ok(names)
}

fn kit_file(dir: &Path, rel: &str) -> Result<Vec<u8>, String> {
    let path = dir.join(rel);
    let meta = fs::symlink_metadata(&path).map_err(|e| format!("cannot read {rel}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("the kit's {rel} is not a regular file"));
    }
    if meta.len() > MAX_KIT_FILE {
        return Err(format!(
            "the kit's {rel} is {} bytes, more than {MAX_KIT_FILE}",
            meta.len()
        ));
    }
    fs::read(&path).map_err(|e| format!("cannot read {rel}: {e}"))
}

/// Reads and checks a kit directory: `skills/` and `tools/` only (and
/// `PROPOSAL.md` when `draft`), each skill a folder holding exactly
/// `SKILL.md`, each tool a folder holding exactly `TOOL.md` and `plan.json`, no
/// links, no file over [`MAX_KIT_FILE`], text in UTF-8 with LF only, and
/// names as [`entry_of`] and the bounds say. Every refusal names the file.
pub fn read_tree(dir: &Path, draft: bool) -> Result<Tree, String> {
    let meta =
        fs::symlink_metadata(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    if !meta.is_dir() {
        return Err(format!("{} is not a directory", dir.display()));
    }
    let mut files = Vec::new();
    let mut proposal = None;
    for top in names_in(dir, "")? {
        match top.as_str() {
            "skills" | "tools" | "packs" => {
                if !fs::symlink_metadata(dir.join(&top)).is_ok_and(|m| m.is_dir()) {
                    return Err(format!("the kit's {top} is not a directory"));
                }
            }
            PROPOSAL_FILE if draft => {
                let bytes = kit_file(dir, PROPOSAL_FILE)?;
                text_of(PROPOSAL_FILE, &bytes)?;
                proposal = Some(bytes);
            }
            other => {
                return Err(format!(
                    "the kit holds {other}; a kit holds only skills/, tools/ and packs/{}",
                    if draft { " (and PROPOSAL.md)" } else { "" }
                ))
            }
        }
    }
    for (kind, wanted, limit) in [
        ("skills", &["SKILL.md"][..], MAX_SKILLS),
        ("tools", &["TOOL.md", PLAN_FILE][..], MAX_TOOLS),
        ("packs", &["PACK.md"][..], crate::kit_pack::MAX_PACKS),
    ] {
        let root = dir.join(kind);
        if !root.exists() {
            continue;
        }
        let names = names_in(&root, &format!("{kind}/"))?;
        if names.len() > limit {
            return Err(format!(
                "the kit holds {} {kind}, more than {limit}",
                names.len()
            ));
        }
        for name in names {
            let ok = if kind == "skills" || kind == "packs" {
                skill_name(&name)
            } else {
                tool_name(&name) && !RESERVED_TOOLS.contains(&name.as_str())
            };
            if !ok {
                return Err(format!(
                    "{kind}/{name}: {}",
                    if kind == "skills" || kind == "packs" {
                        "a skill's or pack's name is 1 to 64 bytes of [A-Za-z0-9._-]"
                    } else {
                        "a tool's name is 1 to 48 bytes of [a-z0-9_] starting with a letter, and not finish, load_pack, shell, skill or work"
                    }
                ));
            }
            let folder = root.join(&name);
            if !fs::symlink_metadata(&folder).is_ok_and(|m| m.is_dir()) {
                return Err(format!("{kind}/{name} is not a directory"));
            }
            let inside = names_in(&folder, &format!("{kind}/{name}/"))?;
            if kind == "tools" && inside.iter().any(|f| f == "run") {
                return Err(format!(
                    "tools/{name}/run: a tool is no longer one script; write {PLAN_FILE}, a typed plan (ONE_MIND.md §8.4.43)"
                ));
            }
            if inside != wanted {
                return Err(format!(
                    "{kind}/{name} holds {inside:?}; it must hold exactly {wanted:?}"
                ));
            }
            for file in wanted {
                let rel = format!("{kind}/{name}/{file}");
                let bytes = kit_file(dir, &rel)?;
                files.push((rel, bytes));
            }
            // The files just read, in the order of `wanted`.
            match &files[files.len() - wanted.len()..] {
                [text, plan] => drop(offered(&name, text, plan)?),
                texts => {
                    for (rel, bytes) in texts {
                        if kind == "packs" {
                            crate::kit_pack::pack_of(rel, &name, bytes)?;
                        } else {
                            entry_of(rel, &name, bytes)?;
                        }
                    }
                }
            }
        }
    }
    files.sort();
    crate::kit_pack::check_refs(&files)?;
    Ok(Tree { files, proposal })
}

fn put(b: &mut Vec<u8>, bytes: &[u8]) {
    b.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    b.extend_from_slice(bytes);
}

/// A kit's identity: the domain, then each file's path and the SHA-256 of
/// its bytes, in path order. `PROPOSAL.md` is not part of it.
pub fn manifest_digest(tree: &Tree) -> Digest32 {
    let mut b = Vec::new();
    put(&mut b, MANIFEST_DOMAIN);
    b.extend_from_slice(&(tree.files.len() as u64).to_le_bytes());
    for (path, bytes) in &tree.files {
        put(&mut b, path.as_bytes());
        b.extend_from_slice(&sha256(bytes).0);
    }
    sha256(&b)
}

/// The skills and tools of a tree, in name order.
pub fn entries(tree: &Tree) -> (Vec<Entry>, Vec<Entry>) {
    let mut skills = Vec::new();
    let mut tools = Vec::new();
    for (path, bytes) in &tree.files {
        let parts: Vec<&str> = path.split('/').collect();
        match parts.as_slice() {
            ["skills", name, "SKILL.md"] => {
                skills.push(entry_of(path, name, bytes).expect("checked by read_tree"))
            }
            ["tools", name, "TOOL.md"] => {
                tools.push(entry_of(path, name, bytes).expect("checked by read_tree"))
            }
            _ => {}
        }
    }
    (skills, tools)
}

pub(crate) fn write_tree(dir: &Path, tree: &Tree) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for (rel, bytes) in &tree.files {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        write_durable(&path, bytes)?;
    }
    for top in ["skills", "tools"] {
        fs::create_dir_all(dir.join(top))
            .map_err(|e| format!("cannot create {}: {e}", dir.join(top).display()))?;
    }
    Ok(())
}

pub(crate) fn remove_dir(dir: &Path) -> Result<(), String> {
    match fs::remove_dir_all(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("cannot remove {}: {e}", dir.display())),
    }
}

// ---------------------------------------------------------------- the ledger

fn record_path(kit: &Path) -> PathBuf {
    kit.join("kit.record")
}

fn read_bodies(kit: &Path) -> Result<Vec<String>, String> {
    read_record(kit).map(|(bodies, _)| bodies)
}

/// The entries, and what the head file says.
fn read_record(kit: &Path) -> Result<(Vec<String>, HeadFile), String> {
    let text = fs::read(record_path(kit)).map_err(|e| {
        format!(
            "{} is not a kit: cannot read kit.record: {e} (start one with `om-loop kit init`)",
            kit.display()
        )
    })?;
    let (bodies, head) = parse_record_in(RECORD_HEADER, ENTRY_DOMAIN, "the kit's ledger", &text)?;
    let file = head_file(ENTRY_DOMAIN, &bodies, head, &kit.join("kit.head"))
        .map_err(|e| format!("cannot read kit.head: {e}"))?
        .ok_or_else(|| format!("the kit's ledger head {head} is not the one kit.head holds"))?;
    Ok((bodies, file))
}

pub(crate) fn append(kit: &Path, body: String) -> Result<Digest32, String> {
    let mut bodies = if record_path(kit).exists() {
        read_bodies(kit)?
    } else {
        Vec::new()
    };
    bodies.push(body);
    let (text, head) = record_text_in(RECORD_HEADER, ENTRY_DOMAIN, &bodies);
    write_durable(&record_path(kit), text.as_bytes())?;
    write_durable(&kit.join("kit.head"), format!("{head}\n").as_bytes())?;
    Ok(head)
}

pub(crate) fn lines<'a>(body: &'a str, key: &str) -> Vec<&'a str> {
    body.lines()
        .filter_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix(' ')))
        .collect()
}

pub(crate) fn one<'a>(body: &'a str, key: &str) -> Result<&'a str, String> {
    match lines(body, key).as_slice() {
        [v] => Ok(v),
        [] => Err(format!("a kit ledger entry holds no `{key}` line")),
        _ => Err(format!("a kit ledger entry holds two `{key}` lines")),
    }
}

pub(crate) fn digest_line(body: &str, key: &str) -> Result<Digest32, String> {
    let v = one(body, key)?;
    digest_from_hex(v).ok_or_else(|| format!("the ledger's `{key}` {v:?} is not a digest"))
}

/// A proposal as the ledger binds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proposal {
    pub digest: Digest32,
    pub base: Digest32,
    pub kit: Digest32,
    pub proposal_file: Digest32,
    pub author: String,
    pub author_model: String,
    pub run_log: Option<Digest32>,
    pub governed: Governed,
}

/// The digest a proposal is known by.
pub fn proposal_digest(
    base: Digest32,
    kit: Digest32,
    proposal_file: Digest32,
    author: &str,
    author_model: &str,
) -> Digest32 {
    let mut b = Vec::new();
    put(&mut b, PROPOSAL_DOMAIN);
    b.extend_from_slice(&base.0);
    b.extend_from_slice(&kit.0);
    b.extend_from_slice(&proposal_file.0);
    put(&mut b, author.as_bytes());
    put(&mut b, author_model.as_bytes());
    sha256(&b)
}

/// The ledger, read: what is live, what each entry did, what is pending.
#[derive(Clone, Debug)]
pub struct Ledger {
    pub bodies: Vec<String>,
    /// The live version once every finished entry is applied.
    pub live: Digest32,
    /// Every version that was ever live, in order.
    pub history: Vec<Digest32>,
    pub proposals: Vec<Proposal>,
    /// Every review, in order.
    pub reviews: Vec<ReviewEntry>,
    /// Every trial (`kit trial`), in order.
    pub trials: Vec<TrialEntry>,
    /// An intent with no done entry: (from, to, proposal or none).
    pub pending: Option<(Digest32, Digest32, Option<Digest32>)>,
}

/// A review in the ledger.
#[derive(Clone, Debug)]
pub struct ReviewEntry {
    pub proposal: Digest32,
    pub accept: bool,
    pub file: Digest32,
    /// The ledger entry's index.
    pub at: usize,
    /// Every evidence digest the review cites.
    pub cites: Vec<Digest32>,
}

/// A trial in the ledger (`kit trial`, [`crate::kit_trial`]).
#[derive(Clone, Debug)]
pub struct TrialEntry {
    pub proposal: Digest32,
    /// The live kit the trial's baseline arm ran.
    pub base: Digest32,
    /// The digest of the trial's receipt, kept under `evidence/`.
    pub file: Digest32,
    pub runner: String,
    pub worthy: bool,
    pub at: usize,
}

/// Whether proposal `p` may become live on top of `live`: its latest trial
/// ran against `live` and was worthy, and its latest review is an accept
/// recorded after that trial that cites the trial's receipt.
pub fn cleared(
    l_trials: &[TrialEntry],
    l_reviews: &[ReviewEntry],
    p: Digest32,
    live: Digest32,
) -> Result<(), String> {
    let Some(t) = l_trials.iter().rev().find(|t| t.proposal == p) else {
        return Err(format!(
            "the proposal {p} has no trial: run `om-loop kit trial` against the baseline first"
        ));
    };
    if t.base != live {
        return Err(format!(
            "the proposal {p}'s latest trial ran against {}, and {live} is live: run the trial again",
            t.base
        ));
    }
    if !t.worthy {
        return Err(format!(
            "the proposal {p}'s latest trial ({}) did not show it worthy",
            t.file
        ));
    }
    match l_reviews.iter().rev().find(|r| r.proposal == p) {
        None => Err(format!("the proposal {p} has no review")),
        Some(r) if !r.accept => Err(format!("the latest review of {p} is a reject")),
        Some(r) if r.at < t.at => Err(format!(
            "the latest accept of {p} was written before its latest trial; review the trial's receipt"
        )),
        Some(r) if !r.cites.contains(&t.file) => Err(format!(
            "the accept of {p} does not cite the trial's receipt {}",
            t.file
        )),
        Some(_) => Ok(()),
    }
}

pub(crate) fn kind(body: &str) -> Result<&str, String> {
    one(body, "kind")
}

/// Reads the ledger and replays it.
pub fn ledger(kit: &Path) -> Result<Ledger, String> {
    let bodies = read_bodies(kit)?;
    if kind(&bodies[0])? != "init" {
        return Err("the kit's ledger does not open with its init entry".to_string());
    }
    let mut live = digest_line(&bodies[0], "kit")?;
    let mut history = vec![live];
    let mut proposals: Vec<Proposal> = Vec::new();
    let mut reviews: Vec<ReviewEntry> = Vec::new();
    let mut trials: Vec<TrialEntry> = Vec::new();
    let mut pending: Option<(Digest32, Digest32, Option<Digest32>)> = None;
    for (i, b) in bodies.iter().enumerate().skip(1) {
        let at = |why: String| format!("the kit's ledger entry {}: {why}", i + 1);
        let k = kind(b).map_err(at)?;
        if pending.is_some() && !matches!(k, "applied" | "reverted") {
            return Err(at(format!(
                "a {k} entry follows an intent that was not finished"
            )));
        }
        match k {
            "proposed" => {
                let mut predictions = Vec::new();
                for p in lines(b, "prediction") {
                    let mut it = p.splitn(3, ' ');
                    let (Some(id), Some(pred), Some(fals)) = (it.next(), it.next(), it.next())
                    else {
                        return Err(at("a prediction line is not `ID HEX HEX`".to_string()));
                    };
                    predictions.push((id.to_string(), pred.to_string(), fals.to_string()));
                }
                let p = Proposal {
                    digest: digest_line(b, "proposal").map_err(at)?,
                    base: digest_line(b, "base").map_err(at)?,
                    kit: digest_line(b, "kit").map_err(at)?,
                    proposal_file: digest_line(b, "proposal-file").map_err(at)?,
                    author: one(b, "author").map_err(at)?.to_string(),
                    author_model: one(b, "author-model").map_err(at)?.to_string(),
                    run_log: match one(b, "run-log").map_err(at)? {
                        "none" => None,
                        h => Some(
                            digest_from_hex(h)
                                .ok_or_else(|| at("the run-log is not a digest".to_string()))?,
                        ),
                    },
                    // The text is the stored PROPOSAL.md's; `verify` reads
                    // it back. Here only the ids are needed.
                    governed: Governed {
                        design: String::new(),
                        predictions: predictions
                            .into_iter()
                            .map(|(id, _, _)| crate::govern::Prediction {
                                id,
                                prediction: String::new(),
                                falsified_if: String::new(),
                            })
                            .collect(),
                    },
                };
                if p.digest
                    != proposal_digest(p.base, p.kit, p.proposal_file, &p.author, &p.author_model)
                {
                    return Err(at(
                        "the proposal's digest is not of what it binds".to_string()
                    ));
                }
                if proposals.iter().any(|q| q.digest == p.digest) {
                    return Err(at("the proposal is recorded twice".to_string()));
                }
                proposals.push(p);
            }
            "review" => {
                let p = digest_line(b, "proposal").map_err(at)?;
                if !proposals.iter().any(|q| q.digest == p) {
                    return Err(at(
                        "a review of a proposal the ledger does not hold".to_string()
                    ));
                }
                let accept = match one(b, "verdict").map_err(at)? {
                    "accept" => true,
                    "reject" => false,
                    v => return Err(at(format!("the verdict {v:?}"))),
                };
                let mut cites = Vec::new();
                for l in lines(b, "prediction")
                    .into_iter()
                    .chain(lines(b, "attempt"))
                    .chain(lines(b, "finding"))
                {
                    let hex = l.rsplit(' ').next().unwrap_or("");
                    cites.push(digest_from_hex(hex).ok_or_else(|| {
                        at("a review's evidence is not named by digest".to_string())
                    })?);
                }
                reviews.push(ReviewEntry {
                    proposal: p,
                    accept,
                    file: digest_line(b, "review-file").map_err(at)?,
                    at: i,
                    cites,
                });
            }
            "trial" => {
                let p = digest_line(b, "proposal").map_err(at)?;
                if !proposals.iter().any(|q| q.digest == p) {
                    return Err(at(
                        "a trial of a proposal the ledger does not hold".to_string()
                    ));
                }
                let base = digest_line(b, "base").map_err(at)?;
                if base != live {
                    return Err(at("a trial against a kit that was not live".to_string()));
                }
                let worthy = match one(b, "verdict").map_err(at)? {
                    "worthy" => true,
                    "unworthy" | "void" => false,
                    v => return Err(at(format!("the verdict {v:?}"))),
                };
                trials.push(TrialEntry {
                    proposal: p,
                    base,
                    file: digest_line(b, "trial-file").map_err(at)?,
                    runner: one(b, "runner").map_err(at)?.to_string(),
                    worthy,
                    at: i,
                });
            }
            "applying" => {
                let from = digest_line(b, "from").map_err(at)?;
                let to = digest_line(b, "to").map_err(at)?;
                let p = digest_line(b, "proposal").map_err(at)?;
                if from != live {
                    return Err(at("an apply from a version that was not live".to_string()));
                }
                let Some(q) = proposals.iter().find(|q| q.digest == p) else {
                    return Err(at(
                        "an apply of a proposal the ledger does not hold".to_string()
                    ));
                };
                if q.kit != to || q.base != from {
                    return Err(at("an apply that is not its proposal's change".to_string()));
                }
                cleared(&trials, &reviews, p, from)
                    .map_err(|why| at(format!("an apply that was not cleared: {why}")))?;
                pending = Some((from, to, Some(p)));
            }
            "reverting" => {
                let from = digest_line(b, "from").map_err(at)?;
                let to = digest_line(b, "to").map_err(at)?;
                if from != live || !history.contains(&to) || to == live {
                    return Err(at(
                        "a revert that is not from the live version to an earlier one".to_string(),
                    ));
                }
                one(b, "by").map_err(at)?;
                one(b, "reason").map_err(at)?;
                pending = Some((from, to, None));
            }
            "applied" | "reverted" => {
                let Some((from, to, p)) = pending.take() else {
                    return Err(at(format!("a {k} entry with no intent before it")));
                };
                if (k == "applied") != p.is_some()
                    || digest_line(b, "from").map_err(at)? != from
                    || digest_line(b, "to").map_err(at)? != to
                {
                    return Err(at(format!("a {k} entry that is not its intent's")));
                }
                live = to;
                if !history.contains(&to) {
                    history.push(to);
                }
            }
            other => return Err(at(format!("the kind {other:?}"))),
        }
    }
    Ok(Ledger {
        bodies,
        live,
        history,
        proposals,
        reviews,
        trials,
        pending,
    })
}

// ---------------------------------------------------------------- live

fn version_dir(kit: &Path, d: Digest32) -> PathBuf {
    kit.join("versions").join(d.to_string())
}

/// The kit of `version`, read from `versions/` and checked against its
/// digest.
pub(crate) fn version(kit: &Path, d: Digest32) -> Result<Tree, String> {
    let tree =
        read_tree(&version_dir(kit, d), false).map_err(|e| format!("the kept version {d}: {e}"))?;
    if manifest_digest(&tree) != d {
        return Err(format!(
            "the kept version {d} is not the kit it is named after"
        ));
    }
    Ok(tree)
}

/// Makes `live/` the version `to`: a fresh copy beside it, then two
/// renames. Any leftover of an interrupted swap is cleared first, so it can
/// be run again after a crash at any point.
fn swap_live(kit: &Path, to: Digest32) -> Result<(), String> {
    let tree = version(kit, to)?;
    let live = kit.join("live");
    let next = kit.join("live.next");
    let old = kit.join("live.old");
    remove_dir(&next)?;
    write_tree(&next, &tree)?;
    if live.exists() {
        remove_dir(&old)?;
        fs::rename(&live, &old).map_err(|e| format!("cannot move live aside: {e}"))?;
    }
    fs::rename(&next, &live).map_err(|e| format!("cannot put the new live in place: {e}"))?;
    remove_dir(&old)?;
    fs::File::open(kit)
        .and_then(|d| d.sync_all())
        .map_err(|e| format!("cannot sync {}: {e}", kit.display()))
}

/// Finishes an intent the ledger holds with no done entry.
fn finish_pending(kit: &Path, l: &Ledger) -> Result<Option<String>, String> {
    let Some((from, to, p)) = l.pending else {
        return Ok(None);
    };
    swap_live(kit, to)?;
    let k = if p.is_some() { "applied" } else { "reverted" };
    append(kit, format!("kind {k}\nfrom {from}\nto {to}"))?;
    Ok(Some(format!(
        "finished an interrupted {}: live is {to}",
        if p.is_some() { "apply" } else { "revert" }
    )))
}

/// The live kit, checked against the ledger: refused when `live/` is not
/// the version the ledger says is live (changed outside the ledger), or an
/// intent is unfinished.
pub fn open_live(kit: &Path) -> Result<(Tree, Digest32), String> {
    let l = ledger(kit)?;
    if l.pending.is_some() {
        return Err(format!(
            "the kit {} has an unfinished apply or revert; run `om-loop kit verify` or the command again",
            kit.display()
        ));
    }
    let tree = read_tree(&kit.join("live"), false)?;
    let d = manifest_digest(&tree);
    if d != l.live {
        return Err(format!(
            "the kit's live/ is {d}, and its ledger says {} is live: it was changed outside the ledger",
            l.live
        ));
    }
    Ok((tree, d))
}

// ---------------------------------------------------------------- commands

/// `kit init KIT`: an empty kit, version 1 in the ledger.
pub fn init(kit: &Path) -> Result<String, String> {
    if kit.exists()
        && fs::read_dir(kit)
            .map_err(|e| format!("cannot list {}: {e}", kit.display()))?
            .next()
            .is_some()
    {
        return Err(format!("{} is not empty", kit.display()));
    }
    let d = init_tree(
        kit,
        &Tree {
            files: Vec::new(),
            proposal: None,
        },
    )?;
    Ok(format!("kit: {d} (empty)"))
}

/// A new kit at `kit` (which must not hold files) whose first version is
/// `tree`. `kit init` uses it with the empty tree; `kit trial` lays out each
/// arm's kit with it.
pub(crate) fn init_tree(kit: &Path, tree: &Tree) -> Result<Digest32, String> {
    let d = manifest_digest(tree);
    write_tree(&version_dir(kit, d), tree)?;
    write_tree(&kit.join("live"), tree)?;
    append(kit, format!("kind init\nkit {d}"))?;
    Ok(d)
}

fn run_file(run_out: &Path) -> Result<(Digest32, String), String> {
    let text = fs::read_to_string(run_out.join(RUN_FILE)).map_err(|e| {
        format!(
            "{} is not a run with a kit: cannot read {RUN_FILE}: {e}",
            run_out.display()
        )
    })?;
    let mut it = text.lines();
    if it.next() != Some(RUN_HEADER) {
        return Err(format!("{RUN_FILE} does not start `{RUN_HEADER}`"));
    }
    let base = it
        .next()
        .and_then(|l| l.strip_prefix("kit "))
        .and_then(digest_from_hex)
        .ok_or_else(|| format!("{RUN_FILE}'s second line is not `kit HEX`"))?;
    let model = it
        .next()
        .and_then(|l| l.strip_prefix("model "))
        .ok_or_else(|| format!("{RUN_FILE}'s third line is not `model NAME`"))?;
    Ok((base, model.to_string()))
}

/// `kit propose KIT RUN_OUT --author NAME`.
pub fn propose(kit: &Path, run_out: &Path, author: &str) -> Result<String, String> {
    check_name("the author", author)?;
    let l = ledger(kit)?;
    let (base, model) = run_file(run_out)?;
    check_name("the run's model", &model)?;
    if !l.history.contains(&base) {
        return Err(format!(
            "the run's kit {base} was never live in this kit; propose to the kit the run used"
        ));
    }
    let tree = read_tree(&run_out.join(RUN_DRAFT), true)
        .map_err(|e| format!("the draft {}: {e}", run_out.join(RUN_DRAFT).display()))?;
    let Some(text) = &tree.proposal else {
        return Err(format!(
            "the draft has no {PROPOSAL_FILE}: a change says what it is for and what would show it wrong"
        ));
    };
    let governed = parse_governed_block(&String::from_utf8_lossy(text))
        .map_err(|e| format!("the draft's {PROPOSAL_FILE}: {e}"))?;
    let new = manifest_digest(&tree);
    if new == base {
        return Err("the draft changes nothing in the kit".to_string());
    }
    let pf = sha256(text);
    let digest = proposal_digest(base, new, pf, author, &model);
    if l.proposals.iter().any(|p| p.digest == digest) {
        return Err(format!("the proposal {digest} is already recorded"));
    }
    let run_log = match fs::read_to_string(run_out.join("loop.head")) {
        Ok(h) => digest_from_hex(h.trim())
            .ok_or_else(|| "the run's loop.head is not a digest".to_string())?
            .to_string(),
        Err(_) => "none".to_string(),
    };
    let dir = kit.join("proposals").join(digest.to_string());
    remove_dir(&dir)?;
    write_tree(&dir, &tree)?;
    write_durable(&dir.join(PROPOSAL_FILE), text)?;
    let mut body = format!(
        "kind proposed\nproposal {digest}\nbase {base}\nkit {new}\nproposal-file {pf}\nauthor {author}\nauthor-model {model}\nrun-log {run_log}"
    );
    for p in &governed.predictions {
        body.push_str(&format!(
            "\nprediction {} {} {}",
            p.id,
            sha256(p.prediction.as_bytes()),
            sha256(p.falsified_if.as_bytes())
        ));
    }
    append(kit, body)?;
    let (skills, tools) = entries(&tree);
    Ok(format!(
        "proposal: {digest}\nbase: {base}\nkit: {new} (skills={} tools={})\npredictions: {}",
        skills.len(),
        tools.len(),
        governed.predictions.len()
    ))
}

/// The stored proposal's tree and PROPOSAL.md, checked against the ledger.
pub(crate) fn stored_proposal(kit: &Path, p: &Proposal) -> Result<(Tree, Governed), String> {
    let dir = kit.join("proposals").join(p.digest.to_string());
    let tree =
        read_tree(&dir, true).map_err(|e| format!("the stored proposal {}: {e}", p.digest))?;
    if manifest_digest(&tree) != p.kit {
        return Err(format!(
            "the stored proposal {} is not the kit its ledger entry binds",
            p.digest
        ));
    }
    let text = tree
        .proposal
        .as_ref()
        .ok_or_else(|| format!("the stored proposal {} has no {PROPOSAL_FILE}", p.digest))?;
    if sha256(text) != p.proposal_file {
        return Err(format!(
            "the stored proposal {}'s {PROPOSAL_FILE} is not the bytes the ledger binds",
            p.digest
        ));
    }
    let governed = parse_governed_block(&String::from_utf8_lossy(text))?;
    let ids: Vec<&str> = governed.predictions.iter().map(|q| q.id.as_str()).collect();
    let bound: Vec<&str> = p
        .governed
        .predictions
        .iter()
        .map(|q| q.id.as_str())
        .collect();
    if ids != bound {
        return Err(format!(
            "the stored proposal {}'s predictions are not the ones the ledger binds",
            p.digest
        ));
    }
    Ok((tree, governed))
}

/// The rules a review is held to: independence from the author and the
/// author's model, every prediction decided, and what an accept needs.
pub fn judge(review: &Review, p: &Proposal, governed: &Governed) -> Result<(), String> {
    if review.dispatch_head != p.digest {
        return Err(format!(
            "the review is of {}, and this proposal is {}",
            review.dispatch_head, p.digest
        ));
    }
    if review.reviewer == p.author {
        return Err(format!(
            "self-approval refused: the reviewer {} wrote this change",
            review.reviewer
        ));
    }
    if review.reviewer_model.as_deref() == Some(p.author_model.as_str()) {
        return Err(format!(
            "self-approval refused: the reviewer's model {} is the model that wrote this change",
            p.author_model
        ));
    }
    if let Some((id, _, _, _)) = review.points.first() {
        return Err(format!(
            "the review rules on the point {id}, and a kit proposal leaves none (they come from a governed dispatch's handbacks)"
        ));
    }
    for q in &governed.predictions {
        if !review.predictions.iter().any(|(id, _, _)| id == &q.id) {
            return Err(format!(
                "the review does not decide the prediction {}",
                q.id
            ));
        }
    }
    for (id, _, _) in &review.predictions {
        if !governed.predictions.iter().any(|q| &q.id == id) {
            return Err(format!(
                "the review decides {id}, which the proposal does not predict"
            ));
        }
    }
    if review.accept {
        if let Some((id, _, _)) = review
            .predictions
            .iter()
            .find(|(_, o, _)| *o == Outcome::Untested)
        {
            return Err(format!(
                "an accept needs every prediction decided; {id} is untested"
            ));
        }
        if review.attempts.is_empty() {
            return Err("an accept needs at least one attempt to break the change".to_string());
        }
        if let Some(f) = review.findings.iter().find(|f| f.1 && f.2 == "open") {
            return Err(format!(
                "an accept with the blocking finding {} still open",
                f.0
            ));
        }
    }
    Ok(())
}

pub(crate) fn find<'a>(l: &'a Ledger, text: &str) -> Result<&'a Proposal, String> {
    let d = digest_from_hex(text).ok_or_else(|| format!("{text:?} is not a proposal digest"))?;
    l.proposals
        .iter()
        .find(|p| p.digest == d)
        .ok_or_else(|| format!("the kit holds no proposal {d}"))
}

fn applied(l: &Ledger, p: Digest32) -> bool {
    l.bodies
        .iter()
        .any(|b| kind(b) == Ok("applying") && digest_line(b, "proposal").is_ok_and(|q| q == p))
}

/// `kit review KIT PROPOSAL FILE`.
pub fn review(kit: &Path, proposal: &str, file: &Path) -> Result<String, String> {
    let l = ledger(kit)?;
    let p = find(&l, proposal)?;
    if applied(&l, p.digest) {
        return Err("the proposal is already applied; a review now changes nothing".to_string());
    }
    let (_, governed) = stored_proposal(kit, p)?;
    let bytes = read_bounded(file)?;
    let text =
        String::from_utf8(bytes.clone()).map_err(|_| format!("{} is not UTF-8", file.display()))?;
    let r = parse_review(&text)?;
    judge(&r, p, &governed)?;
    let base = file.parent().unwrap_or(Path::new("."));
    let mut read = Vec::new();
    for e in evidence_paths(&r) {
        let b = read_bounded(&base.join(e)).map_err(|err| format!("the evidence {e}: {err}"))?;
        read.push((e.to_string(), sha256(&b), b));
    }
    if r.accept {
        // An accept is of the trial's receipts: the latest trial must have
        // run on the live kit and shown the change worthy, and the review
        // must cite its receipt.
        let probe = ReviewEntry {
            proposal: p.digest,
            accept: true,
            file: Digest32::ZERO,
            at: l.bodies.len(),
            cites: read.iter().map(|(_, d, _)| *d).collect(),
        };
        let mut all = l.reviews.clone();
        all.push(probe);
        cleared(&l.trials, &all, p.digest, l.live).map_err(|e| format!("accept refused: {e}"))?;
    }
    let mut stored = Vec::new();
    for (e, d, b) in read {
        write_durable(&kit.join("evidence").join(d.to_string()), &b)?;
        stored.push((e, d));
    }
    let fd = sha256(&bytes);
    write_durable(&kit.join("reviews").join(format!("{fd}.txt")), &bytes)?;
    append(kit, review_body(&r, p.digest, fd, &stored))?;
    Ok(format!(
        "review: {} by {} of {}",
        if r.accept { "accept" } else { "reject" },
        r.reviewer,
        p.digest
    ))
}

fn review_body(r: &Review, p: Digest32, file: Digest32, ev: &[(String, Digest32)]) -> String {
    let d = |path: &str| {
        ev.iter()
            .find(|(q, _)| q == path)
            .map(|(_, d)| *d)
            .expect("every evidence path was stored")
    };
    let mut b = format!(
        "kind review\nproposal {p}\nreviewer {}\nreviewer-model {}\nverdict {}\nreview-file {file}",
        r.reviewer,
        r.reviewer_model.as_deref().unwrap_or("none"),
        if r.accept { "accept" } else { "reject" }
    );
    for (id, o, path) in &r.predictions {
        b.push_str(&format!("\nprediction {id} {} {}", o.word(), d(path)));
    }
    for (path, _) in &r.attempts {
        b.push_str(&format!("\nattempt {}", d(path)));
    }
    for (id, blocking, disp, path, _) in &r.findings {
        b.push_str(&format!(
            "\nfinding {id} {} {disp} {}",
            if *blocking { "blocking" } else { "minor" },
            d(path)
        ));
    }
    b
}

/// The checks before an apply; returns the proposal's kit tree.
fn ready_to_apply(kit: &Path, l: &Ledger, p: &Proposal) -> Result<Tree, String> {
    match l.reviews.iter().rev().find(|r| r.proposal == p.digest) {
        None => return Err(format!("the proposal {} has no review", p.digest)),
        Some(r) if !r.accept => {
            return Err(format!("the latest review of {} is a reject", p.digest))
        }
        Some(_) => {}
    }
    if applied(l, p.digest) {
        return Err(format!("the proposal {} is already applied", p.digest));
    }
    if p.base != l.live {
        return Err(format!(
            "the kit moved since the proposal: its base is {}, and {} is live; propose again from a run on the live kit",
            p.base, l.live
        ));
    }
    cleared(&l.trials, &l.reviews, p.digest, l.live)?;
    open_live(kit)?;
    let (mut tree, _) = stored_proposal(kit, p)?;
    tree.proposal = None;
    Ok(tree)
}

/// Keeps `tree`, the kit `d`, under `versions/`. What stands there of a kit
/// that was never live can be the part an apply had written when it was
/// stopped, so it is written again. A kit that was live is the ledger's
/// evidence: damaged, it is refused.
fn keep_version(kit: &Path, l: &Ledger, d: Digest32, tree: &Tree) -> Result<(), String> {
    let kept = version_dir(kit, d);
    if !kept.exists() || (!l.history.contains(&d) && version(kit, d).is_err()) {
        remove_dir(&kept)?;
        write_tree(&kept, tree)?;
    }
    version(kit, d).map(|_| ())
}

/// `kit apply KIT PROPOSAL`.
pub fn apply(kit: &Path, proposal: &str) -> Result<String, String> {
    let mut note = String::new();
    let l = ledger(kit)?;
    let asked = find(&l, proposal)?.digest;
    if let Some(n) = finish_pending(kit, &l)? {
        // The interrupted apply was this one: finishing it is the apply.
        if matches!(l.pending, Some((_, _, Some(p))) if p == asked) {
            return Ok(n);
        }
        note = format!("{n}\n");
    }
    let l = ledger(kit)?;
    let p = find(&l, proposal)?.clone();
    let tree = ready_to_apply(kit, &l, &p)?;
    keep_version(kit, &l, p.kit, &tree)?;
    append(
        kit,
        format!(
            "kind applying\nproposal {}\nfrom {}\nto {}",
            p.digest, p.base, p.kit
        ),
    )?;
    swap_live(kit, p.kit)?;
    append(kit, format!("kind applied\nfrom {}\nto {}", p.base, p.kit))?;
    Ok(format!("{note}applied: {} -> live {}", p.digest, p.kit))
}

/// For the crash test: an apply killed after its intent and after `live/`
/// was moved aside, before the new version was put in place.
#[doc(hidden)]
pub fn apply_killed_midway(kit: &Path, proposal: &str) -> Result<(), String> {
    let l = ledger(kit)?;
    let p = find(&l, proposal)?.clone();
    let tree = ready_to_apply(kit, &l, &p)?;
    keep_version(kit, &l, p.kit, &tree)?;
    append(
        kit,
        format!(
            "kind applying\nproposal {}\nfrom {}\nto {}",
            p.digest, p.base, p.kit
        ),
    )?;
    write_tree(&kit.join("live.next"), &tree)?;
    fs::rename(kit.join("live"), kit.join("live.old")).map_err(|e| e.to_string())
}

/// `kit revert KIT --to DIGEST --by NAME --reason TEXT`.
pub fn revert(kit: &Path, to: &str, by: &str, reason: &str) -> Result<String, String> {
    check_name("--by", by)?;
    if reason.trim().is_empty() || reason.contains('\n') {
        return Err("--reason is one line of text".to_string());
    }
    let mut note = String::new();
    let l = ledger(kit)?;
    if let Some(n) = finish_pending(kit, &l)? {
        note = format!("{n}\n");
    }
    let l = ledger(kit)?;
    let to = digest_from_hex(to).ok_or_else(|| format!("{to:?} is not a digest"))?;
    if to == l.live {
        return Err(format!("{to} is already live"));
    }
    if !l.history.contains(&to) {
        return Err(format!(
            "{to} was never live in this kit; a revert puts back a version that was"
        ));
    }
    open_live(kit)?;
    version(kit, to)?;
    let from = l.live;
    append(
        kit,
        format!("kind reverting\nfrom {from}\nto {to}\nby {by}\nreason {reason}"),
    )?;
    swap_live(kit, to)?;
    append(kit, format!("kind reverted\nfrom {from}\nto {to}"))?;
    Ok(format!("{note}reverted: live {from} -> {to} by {by}"))
}

/// `kit verify KIT`: the ledger's chain and its replay, `live/` against the
/// live version, every kept version against its name, every proposal's
/// files, and every review's file and evidence by digest and against the
/// rules again.
pub fn verify(kit: &Path) -> Result<String, String> {
    let l = ledger(kit)?;
    if l.pending.is_some() {
        return Err(
            "an apply or revert was interrupted; `kit apply` or `kit revert` finishes it first"
                .to_string(),
        );
    }
    let (tree, live) = open_live(kit)?;
    for v in &l.history {
        version(kit, *v)?;
    }
    let mut governed = Vec::new();
    for p in &l.proposals {
        governed.push(stored_proposal(kit, p)?.1);
    }
    let mut n = 0;
    for b in l.bodies.iter().filter(|b| kind(b) == Ok("review")) {
        let fd = digest_line(b, "review-file")?;
        let bytes = fs::read(kit.join("reviews").join(format!("{fd}.txt")))
            .map_err(|e| format!("the review {fd}: {e}"))?;
        if sha256(&bytes) != fd {
            return Err(format!(
                "the stored review {fd} is not the bytes it is named after"
            ));
        }
        let r = parse_review(&String::from_utf8_lossy(&bytes))?;
        let pd = digest_line(b, "proposal")?;
        let i = l
            .proposals
            .iter()
            .position(|p| p.digest == pd)
            .expect("checked by ledger");
        judge(&r, &l.proposals[i], &governed[i])?;
        if one(b, "reviewer")? != r.reviewer
            || one(b, "verdict")? != if r.accept { "accept" } else { "reject" }
        {
            return Err(format!(
                "the ledger's review entry is not what the stored review {fd} says"
            ));
        }
        for line in lines(b, "prediction")
            .into_iter()
            .chain(lines(b, "attempt"))
            .chain(lines(b, "finding"))
        {
            let hex = line.rsplit(' ').next().unwrap_or("");
            let d = digest_from_hex(hex).ok_or_else(|| format!("{hex:?} is not a digest"))?;
            let e = fs::read(kit.join("evidence").join(hex))
                .map_err(|err| format!("the evidence {hex}: {err}"))?;
            if sha256(&e) != d {
                return Err(format!(
                    "the stored evidence {hex} is not the bytes it is named after"
                ));
            }
        }
        n += 1;
    }
    for (t, b) in l.trials.iter().map(|t| (t, &l.bodies[t.at])) {
        let bytes = fs::read(kit.join("evidence").join(t.file.to_string()))
            .map_err(|e| format!("the trial receipt {}: {e}", t.file))?;
        if sha256(&bytes) != t.file {
            return Err(format!(
                "the stored trial receipt {} is not the bytes it is named after",
                t.file
            ));
        }
        let r = crate::kit_trial::parse_receipt(&String::from_utf8_lossy(&bytes))
            .map_err(|e| format!("the trial receipt {}: {e}", t.file))?;
        if r.proposal != t.proposal
            || r.base != t.base
            || r.runner != t.runner
            || one(b, "verdict")? != r.verdict
        {
            return Err(format!(
                "the ledger's trial entry is not what its receipt {} says",
                t.file
            ));
        }
    }
    let (skills, tools) = entries(&tree);
    let behind = match read_record(kit)?.1 {
        HeadFile::Behind => format!("\n{HEAD_BEHIND}; the next entry sets it right"),
        HeadFile::Last => String::new(),
    };
    Ok(format!(
        "kit: verified\nlive: {live} (skills={} tools={})\nversions: {}\nproposals: {}\nreviews: {n}\ntrials: {}\nentries: {}{behind}",
        skills.len(),
        tools.len(),
        l.history.len(),
        l.proposals.len(),
        l.trials.len(),
        l.bodies.len()
    ))
}

// ---------------------------------------------------------------- the run

/// The kit a run was handed, checked.
#[derive(Clone, Debug)]
pub struct RunKit {
    pub digest: Digest32,
    pub tree: Tree,
    /// The packs `--pack` chose (packet PACK-1), in its order.
    pub chosen: Vec<crate::kit_pack::Pack>,
}

impl RunKit {
    pub fn open(kit: &Path, packs: &[String]) -> Result<RunKit, String> {
        let (tree, digest) = open_live(kit).map_err(|e| format!("--kit: {e}"))?;
        let chosen = crate::kit_pack::chosen(&tree, packs)?;
        Ok(RunKit {
            digest,
            tree,
            chosen,
        })
    }

    /// The MCP tools of the chosen packs, in their order, each once.
    pub fn pack_mcp(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for n in self.chosen.iter().flat_map(|p| &p.mcp) {
            if !out.contains(n) {
                out.push(n.clone());
            }
        }
        out
    }

    /// Writes OUT/kit (read by the jail), OUT/kit-draft (written by it)
    /// and OUT/kit.txt. Returns the two directories, absolute (the jail
    /// grants absolute paths only).
    pub fn lay_out(&self, out: &Path, model: &str) -> Result<(PathBuf, PathBuf), String> {
        let kit = out.join(RUN_KIT);
        let draft = out.join(RUN_DRAFT);
        for d in [&kit, &draft] {
            if d.exists() {
                return Err(format!(
                    "{} already exists; use an empty directory",
                    d.display()
                ));
            }
            write_tree(d, &self.tree)?;
        }
        let (skills, _) = entries(&self.tree);
        crate::kit_pack::lay_out(out, &self.tree, &skills)?;
        write_durable(
            &out.join(RUN_FILE),
            format!("{RUN_HEADER}\nkit {}\nmodel {model}\n", self.digest).as_bytes(),
        )?;
        let abs = |d: &Path| {
            fs::canonicalize(d).map_err(|e| format!("cannot resolve {}: {e}", d.display()))
        };
        Ok((abs(&kit)?, abs(&draft)?))
    }

    /// The tools a run with this kit offers: `skill`, then one per kit
    /// tool.
    pub fn tools(&self) -> Result<Vec<WorkTool>, String> {
        let (skills, tools) = entries(&self.tree);
        let names = skills.into_iter().map(|s| s.name).collect();
        let description = "Read one of your skills: instructions written for a kind of task by you or an earlier run. The system message lists them.";
        let skill = WorkTool::of_kit("skill", description.to_string(), skill_tool(names));
        let packs = crate::kit_pack::packs(&self.tree);
        let load = (!packs.is_empty()).then(|| {
            let description = "Load one of your packs whole: its practice, the bodies of its skills and the names of its tools. The system message lists them.";
            let names = packs.iter().map(|p| p.entry.name.clone()).collect();
            WorkTool::of_kit(crate::kit_pack::LOAD_PACK, description.to_string(), pack_tool(names))
        });
        // Packet PACK-1: with packs chosen, their kit tools in place of all.
        let kept: Option<Vec<&String>> =
            (!self.chosen.is_empty()).then(|| self.chosen.iter().flat_map(|p| &p.tools).collect());
        let tools: Vec<_> = tools
            .into_iter()
            .filter(|t| kept.as_ref().is_none_or(|k| k.contains(&&t.name)))
            .collect();
        let file = |path: String| {
            let found = self.tree.files.iter().find(|(p, _)| *p == path);
            found.ok_or_else(|| format!("--kit: the kit has no {path}"))
        };
        let kit = tools.iter().map(|t| {
            let text = file(format!("tools/{}/TOOL.md", t.name))?;
            let plan = file(format!("tools/{}/{PLAN_FILE}", t.name))?;
            offered(&t.name, text, plan)
        });
        std::iter::once(Ok(skill))
            .chain(load.map(Ok))
            .chain(kit)
            .collect()
    }

    /// What the system message says of the kit: the skills there are, and
    /// how the agent changes its kit. `beside_work` says whether the message
    /// tells the types and the gates of a plan already.
    pub fn system(&self, beside_work: bool) -> String {
        let (skills, _) = entries(&self.tree);
        let packs = crate::kit_pack::packs(&self.tree);
        let mut text = String::from("Your kit is at ../kit, read-only.");
        if !packs.is_empty() {
            // Packet PACK-1: a pack's skills are told by the pack.
            text.push_str(" Your packs, each loaded whole by the tool `load_pack`:");
            for p in &packs {
                text.push_str(&format!("\n- {}: {}", p.entry.name, p.entry.description));
            }
            text.push('\n');
        }
        let packed: Vec<&String> = packs.iter().flat_map(|p| &p.skills).collect();
        let loose: Vec<&Entry> = skills
            .iter()
            .filter(|s| !packed.contains(&&s.name))
            .collect();
        text.push_str(if packs.is_empty() {
            " Your skills, which the tool `skill` reads:"
        } else {
            "Your other skills, which the tool `skill` reads:"
        });
        if loose.is_empty() {
            text.push_str(if packs.is_empty() {
                " none yet."
            } else {
                " none."
            });
        }
        for s in &loose {
            text.push_str(&format!("\n- {}: {}", s.name, s.description));
        }
        text.push_str("\n\n");
        text.push_str(&changing_it(beside_work));
        if !packs.is_empty() {
            text.push_str(" A pack is packs/NAME/PACK.md, whose front matter also has the lists `skills:` and `tools:` (of your kit), `mcp:` (tools of the run's MCP server) and `calc:` (the ones it calculates with), comma separated, and whose body is its practice.");
        }
        text
    }

    /// The `kit:` line of run.txt.
    pub fn line(&self) -> String {
        let (skills, tools) = entries(&self.tree);
        let packs = crate::kit_pack::packs(&self.tree);
        let mut line = format!(
            "kit: {} skills={} tools={} draft={RUN_DRAFT}\n",
            self.digest,
            skills.len(),
            tools.len()
        );
        if !packs.is_empty() {
            let chosen: Vec<&str> = self.chosen.iter().map(|p| p.entry.name.as_str()).collect();
            line.push_str(&format!(
                "kit_packs: {} chosen={} rendered={}\n",
                packs.len(),
                if chosen.is_empty() {
                    "none (every kit tool offered)".to_string()
                } else {
                    chosen.join(",")
                },
                crate::kit_pack::RUN_PACKS
            ));
        }
        line
    }
}

fn changing_it(beside_work: bool) -> String {
    let (plan, kit) = types();
    let told = match beside_work {
        true => "Its plan is a WorkPlan and runs as one you send does".to_string(),
        false => format!("{plan}\n\n{RULES}\n"),
    };
    format!(
        "To add, change or remove a skill or a tool of your kit, change the copy at ../kit-draft: skills/NAME/SKILL.md, or tools/NAME/TOOL.md and tools/NAME/plan.json. Each .md opens with front matter `---`, `name: NAME`, `description: TEXT`, `---`. plan.json is one JSON object, a KitTool:\n\n{kit}\n\n{told}; its scripts read each parameter as $ARG_name. Try the steps of a new tool with your own tools first. Then write ../kit-draft/PROPOSAL.md: a line `**Design.** what the change is and why`, and a `**Predictions.**` table `| Id | Prediction | Falsified if |` with rows P1, P2, ... A change takes effect only after someone other than you tries it against the kit of now, reviews it and accepts it, in a later run."
    )
}

/// The `skill` tool: a look at the named skill's file. With no skill there is
/// none to name.
fn pack_tool(names: Vec<String>) -> KitTool {
    let name = Param {
        name: "name".to_string(),
        about: "The pack's name.".to_string(),
        one_of: names,
    };
    KitTool {
        params: vec![name],
        plan: WorkPlan {
            order: Order::OneAtATime,
            scope: Vec::new(),
            solutions: vec![Solution {
                steps: vec![Step::Read {
                    run: format!("cat -- \"../{}/$ARG_name.md\"", crate::kit_pack::RUN_PACKS),
                }],
            }],
        },
    }
}

fn skill_tool(names: Vec<String>) -> KitTool {
    let (params, run) = if names.is_empty() {
        (Vec::new(), "echo 'You have no skills yet.'")
    } else {
        let name = Param {
            name: "name".to_string(),
            about: "The skill's name.".to_string(),
            one_of: names,
        };
        (vec![name], "cat -- \"../kit/skills/$ARG_name/SKILL.md\"")
    };
    KitTool {
        params,
        plan: WorkPlan {
            order: Order::OneAtATime,
            scope: Vec::new(),
            solutions: vec![Solution {
                steps: vec![Step::Read {
                    run: run.to_string(),
                }],
            }],
        },
    }
}

// ---------------------------------------------------------------- command

fn usage() -> ExitCode {
    eprintln!(
        "usage: om-loop kit init KIT\n       om-loop kit check DIR\n       om-loop kit propose KIT RUN_OUT --author NAME\n       om-loop kit trial KIT PROPOSAL --runner NAME --template FILE --task-set FILE --out OUT [--repo DIR] [--repeats N] [--parallel N]\n       om-loop kit review KIT PROPOSAL FILE\n       om-loop kit apply KIT PROPOSAL\n       om-loop kit revert KIT --to DIGEST --by NAME --reason TEXT\n       om-loop kit verify KIT"
    );
    ExitCode::from(2)
}

fn done(r: Result<String, String>) -> ExitCode {
    match r {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("om-loop kit: {e}");
            ExitCode::from(1)
        }
    }
}

/// `om-loop kit ...`.
pub fn kit_command(args: &[String]) -> ExitCode {
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["init", kit] => done(init(Path::new(kit))),
        ["check", dir] => done(read_tree(Path::new(dir), true).map(|t| {
            let (s, tl) = entries(&t);
            let mut text = format!(
                "kit: {} skills={} tools={}",
                manifest_digest(&t),
                s.len(),
                tl.len()
            );
            if let Some(p) = &t.proposal {
                match parse_governed_block(&String::from_utf8_lossy(p)) {
                    Ok(g) => {
                        text.push_str(&format!("\nproposal: {} predictions", g.predictions.len()))
                    }
                    Err(e) => text.push_str(&format!("\nproposal: not of the governed shape: {e}")),
                }
            }
            text
        })),
        ["propose", kit, run, "--author", author] => {
            done(propose(Path::new(kit), Path::new(run), author))
        }
        ["review", kit, p, file] => done(review(Path::new(kit), p, Path::new(file))),
        ["apply", kit, p] => done(apply(Path::new(kit), p)),
        ["revert", kit, "--to", to, "--by", by, "--reason", reason] => {
            done(revert(Path::new(kit), to, by, reason))
        }
        ["verify", kit] => done(verify(Path::new(kit))),
        ["trial", kit, p, rest @ ..] => crate::kit_trial::trial_command(kit, p, rest),
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-kit-unit-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn w(root: &Path, rel: &str, text: &str) {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    /// A run stopped after the record and before its head leaves a folder
    /// that is still read, whole, and that the next entry sets right. Every
    /// other head is refused: two entries behind, ahead of a record that was
    /// cut, missing, or no digest.
    #[test]
    fn a_stop_between_the_record_and_its_head_is_read_and_repaired() {
        let d = tmp("stopped");
        let head = d.join("kit.head");
        let text_of = |bodies: &[String]| record_text_in(RECORD_HEADER, ENTRY_DOMAIN, bodies);
        let mut bodies = Vec::new();
        for n in 1..=3 {
            let before = bodies.clone();
            let body = format!("kind test\nn {n}");
            bodies.push(body.clone());
            append(&d, body).unwrap();
            let (_, whole) = text_of(&bodies);
            assert_eq!(fs::read_to_string(&head).unwrap(), format!("{whole}\n"));
            // The same entry, stopped before its head was written.
            if before.is_empty() {
                fs::remove_file(&head).unwrap();
            } else {
                fs::write(&head, format!("{}\n", text_of(&before).1)).unwrap();
            }
            assert_eq!(read_bodies(&d).unwrap(), bodies, "entry {n}");
        }
        let one = text_of(&bodies[..1]).1.to_string();
        let zero = "0".repeat(64);
        for wrong in [one.as_str(), zero.as_str(), "", "no digest"] {
            fs::write(&head, wrong).unwrap();
            let why = read_bodies(&d).unwrap_err();
            assert!(why.contains("the kit's ledger head"), "{wrong:?}: {why}");
            assert!(append(&d, "kind test\nn 4".into()).is_err(), "{wrong:?}");
        }
        fs::remove_file(&head).unwrap();
        assert!(read_bodies(&d).unwrap_err().contains("cannot read"));
        // The record lost its last entry: the head is ahead of it.
        fs::write(&head, format!("{}\n", text_of(&bodies).1)).unwrap();
        fs::write(record_path(&d), text_of(&bodies[..2]).0).unwrap();
        assert!(read_bodies(&d).is_err());
        // One entry, and a head that names nothing of it.
        fs::write(record_path(&d), text_of(&bodies[..1]).0).unwrap();
        for wrong in [zero.as_str(), ""] {
            fs::write(&head, wrong).unwrap();
            assert!(read_bodies(&d).is_err(), "{wrong:?}");
        }
        let _ = fs::remove_dir_all(&d);
    }

    /// An apply stopped while it wrote `versions/DIGEST` left part of a kit
    /// under that name: the next apply writes it again. A version that was
    /// live is not written over.
    #[test]
    fn a_version_cut_off_is_written_again_and_a_damaged_live_one_is_refused() {
        let d = tmp("cut-off");
        let k = d.join("kit");
        init(&k).unwrap();
        let l = ledger(&k).unwrap();
        pack_kit(&d.join("draft"));
        let tree = read_tree(&d.join("draft"), false).unwrap();
        let digest = manifest_digest(&tree);
        let kept = version_dir(&k, digest);
        for part in [
            None,
            Some("skills/half/SKILL.md"),
            Some("skills/half/.tmp-SKILL.md"),
        ] {
            fs::create_dir_all(&kept).unwrap();
            if let Some(p) = part {
                w(&kept, p, "cut");
            }
            assert!(version(&k, digest).is_err(), "{part:?}");
            keep_version(&k, &l, digest, &tree).unwrap();
            assert_eq!(manifest_digest(&version(&k, digest).unwrap()), digest);
            remove_dir(&kept).unwrap();
        }
        let live = version(&k, l.live).unwrap();
        w(&version_dir(&k, l.live), "skills/half/SKILL.md", "cut");
        assert!(keep_version(&k, &l, l.live, &live).is_err());
        let _ = fs::remove_dir_all(&d);
    }

    /// Packet PACK-1: a kit with a pack, `structural`, whose skill and one
    /// tool it names, and a tool no pack holds.
    fn pack_kit(d: &Path) {
        w(
            d,
            "skills/beams/SKILL.md",
            "---\nname: beams\ndescription: Size a beam.\n---\nUse span.\n",
        );
        w(
            d,
            "skills/notes/SKILL.md",
            "---\nname: notes\ndescription: Keep notes.\n---\n",
        );
        let plan = r#"{"params":[],"plan":{"order":"one_at_a_time","scope":[],"solutions":[{"steps":[{"kind":"read","run":"echo hi"}]}]}}"#;
        for t in ["span", "greet"] {
            w(
                d,
                &format!("tools/{t}/TOOL.md"),
                &format!("---\nname: {t}\ndescription: The tool {t}.\n---\n"),
            );
            w(d, &format!("tools/{t}/plan.json"), plan);
        }
        w(
            d,
            "packs/structural/PACK.md",
            "---\nname: structural\ndescription: Beams and frames.\nskills: beams\ntools: span\nmcp: excel_v2\ncalc: span\n---\nCheck units first.\n",
        );
    }

    #[test]
    fn a_pack_loads_its_silo_and_a_chosen_pack_narrows_the_kit_tools() {
        let d = tmp("pack");
        pack_kit(&d);
        let tree = read_tree(&d, false).unwrap();
        let all = RunKit {
            digest: manifest_digest(&tree),
            tree: tree.clone(),
            chosen: Vec::new(),
        };
        let names = |k: &RunKit| -> Vec<String> {
            k.tools()
                .unwrap()
                .into_iter()
                .map(|t| String::from_utf8(t.offer.name).unwrap())
                .collect()
        };
        assert_eq!(names(&all), ["skill", "load_pack", "greet", "span"]);
        let text = all.system(false);
        assert!(text.contains("\n- structural: Beams and frames."), "{text}");
        assert!(
            text.contains("other skills") && text.contains("\n- notes: Keep notes."),
            "{text}"
        );
        assert!(!text.contains("- beams:"), "{text}");
        assert!(
            all.line().contains("kit_packs: 1 chosen=none"),
            "{}",
            all.line()
        );
        let chosen = RunKit {
            chosen: crate::kit_pack::chosen(&tree, &["structural".to_string()]).unwrap(),
            ..all.clone()
        };
        assert_eq!(names(&chosen), ["skill", "load_pack", "span"]);
        assert_eq!(chosen.pack_mcp(), ["excel_v2"]);
        assert!(crate::kit_pack::chosen(&tree, &["civil".to_string()])
            .unwrap_err()
            .contains("no such pack"));
        // The rendering `load_pack` reads, made when the run lays out.
        let out = tmp("pack-out");
        chosen.lay_out(&out, "m").unwrap();
        let shown = fs::read_to_string(out.join("kit-packs/structural.md")).unwrap();
        assert_eq!(
            shown,
            "pack structural: Beams and frames.\n\nCheck units first.\n\n[skill beams] Size a beam.\nUse span.\n\nTools of this pack: span, excel_v2.\nCalculate with span: do no arithmetic in your head.\n"
        );
        // A pack naming a skill or kit tool the kit lacks is refused.
        w(
            &d,
            "packs/civil/PACK.md",
            "---\nname: civil\ndescription: Soils.\nskills: soils\n---\n",
        );
        assert!(read_tree(&d, false)
            .unwrap_err()
            .contains("no skill \"soils\""));
        w(
            &d,
            "packs/civil/PACK.md",
            "---\nname: civil\ndescription: Soils.\ntools: excel_v2\n---\n",
        );
        assert!(read_tree(&d, false).unwrap_err().contains("goes in `mcp`"));
    }

    #[test]
    fn a_kit_without_packs_is_told_as_before() {
        let d = tmp("nopack");
        w(
            &d,
            "skills/notes/SKILL.md",
            "---\nname: notes\ndescription: Keep notes.\n---\n",
        );
        let tree = read_tree(&d, false).unwrap();
        let k = RunKit {
            digest: manifest_digest(&tree),
            tree,
            chosen: Vec::new(),
        };
        let names: Vec<String> = k
            .tools()
            .unwrap()
            .into_iter()
            .map(|t| String::from_utf8(t.offer.name).unwrap())
            .collect();
        assert_eq!(names, ["skill"]);
        assert!(k
            .system(false)
            .starts_with("Your kit is at ../kit, read-only. Your skills, which the tool `skill` reads:\n- notes: Keep notes."));
        assert!(!k.line().contains("kit_packs"));
    }

    #[test]
    fn a_tree_holds_skills_and_tools_and_nothing_else() {
        let d = tmp("tree");
        w(
            &d,
            "skills/review/SKILL.md",
            "---\nname: review\ndescription: How to review.\n---\nRead it twice.\n",
        );
        w(
            &d,
            "tools/greet/TOOL.md",
            "---\nname: greet\ndescription: Says hello.\n---\n",
        );
        let greet = |text: &str| {
            format!(
                r#"{{"params":[{{"name":"who","about":"Whom to greet.","one_of":[]}}],"plan":{{"order":"one_at_a_time","scope":[],"solutions":[{{"steps":[{{"kind":"read","run":"echo {text} $ARG_who"}}]}}]}}}}"#
            )
        };
        w(&d, "tools/greet/plan.json", &greet("hello"));
        let t = read_tree(&d, false).unwrap();
        assert_eq!(t.files.len(), 3);
        let (s, tl) = entries(&t);
        assert_eq!(
            (s[0].name.as_str(), tl[0].description.as_str()),
            ("review", "Says hello.")
        );
        // Order of creation does not move the digest; a byte does.
        let a = manifest_digest(&t);
        w(&d, "tools/greet/plan.json", &greet("hi"));
        assert_ne!(manifest_digest(&read_tree(&d, false).unwrap()), a);

        w(&d, "PROPOSAL.md", "x\n");
        assert!(read_tree(&d, false).unwrap_err().contains("PROPOSAL.md"));
        assert!(read_tree(&d, true).unwrap().proposal.is_some());
        fs::remove_file(d.join("PROPOSAL.md")).unwrap();

        // A plan that is not typed is refused where it is, and so is the form
        // of before.
        w(
            &d,
            "tools/greet/plan.json",
            &greet("hi").replace("run", "ran"),
        );
        let e = read_tree(&d, false).unwrap_err();
        let at = "the kit file tools/greet/plan.json: plan.solutions[0].steps[0].";
        assert!(e.starts_with(at), "{e}");
        w(&d, "tools/greet/plan.json", "{");
        let e = read_tree(&d, false).unwrap_err();
        assert!(e.starts_with("the kit file tools/greet/plan.json: "), "{e}");
        w(&d, "tools/greet/plan.json", &greet("hi"));
        w(&d, "tools/greet/run", "echo hello\n");
        let e = read_tree(&d, false).unwrap_err();
        assert!(
            e.contains("tools/greet/run: a tool is no longer one script"),
            "{e}"
        );
        fs::remove_file(d.join("tools/greet/run")).unwrap();

        // What a run's plan would refuse is refused here.
        let long = format!(
            "---\nname: greet\ndescription: Says hello.\n---\n{}\n",
            "x".repeat(1024)
        );
        w(&d, "tools/greet/TOOL.md", &long);
        let e = read_tree(&d, false).unwrap_err();
        assert!(
            e.starts_with("the kit's tools/greet: a tool description is too long"),
            "{e}"
        );
        w(
            &d,
            "tools/greet/TOOL.md",
            "---\nname: greet\ndescription: Says hello.\n---\n",
        );

        w(&d, "tools/greet/extra", "x\n");
        assert!(read_tree(&d, false).unwrap_err().contains("exactly"));
        fs::remove_file(d.join("tools/greet/extra")).unwrap();

        w(
            &d,
            "tools/shell/TOOL.md",
            "---\nname: shell\ndescription: x\n---\n",
        );
        w(&d, "tools/shell/plan.json", &greet("hi"));
        assert!(read_tree(&d, false)
            .unwrap_err()
            .contains("not finish, load_pack, shell, skill or work"));
        fs::remove_dir_all(d.join("tools/shell")).unwrap();
        // The refusal names every reserved name, load_pack included.
        w(
            &d,
            "tools/load_pack/TOOL.md",
            "---\nname: load_pack\ndescription: x\n---\n",
        );
        w(&d, "tools/load_pack/plan.json", &greet("hi"));
        let e = read_tree(&d, false).unwrap_err();
        assert!(e.starts_with("tools/load_pack: "), "{e}");
        for reserved in RESERVED_TOOLS {
            assert!(e.contains(reserved), "{reserved}: {e}");
        }
        fs::remove_dir_all(d.join("tools/load_pack")).unwrap();

        w(
            &d,
            "skills/other/SKILL.md",
            "---\nname: review\ndescription: x\n---\n",
        );
        assert!(read_tree(&d, false).unwrap_err().contains("its folder is"));
        fs::remove_dir_all(d.join("skills/other")).unwrap();

        std::os::unix::fs::symlink("/etc/passwd", d.join("skills/review/link")).unwrap();
        assert!(read_tree(&d, false).unwrap_err().contains("symbolic link"));
        fs::remove_file(d.join("skills/review/link")).unwrap();

        w(&d, "notes.txt", "x\n");
        assert!(read_tree(&d, true).unwrap_err().contains("notes.txt"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_largest_kit_is_one_a_run_can_offer() {
        let name = |i: usize| format!("{:x<64}", format!("s{i:02}"));
        let names: Vec<String> = (0..MAX_SKILLS).map(name).collect();
        let skill = WorkTool::of_kit("skill", String::new(), skill_tool(names));
        check_offer(0, &skill.offer).unwrap();
    }

    fn proposal() -> (Proposal, Governed) {
        let g = parse_governed_block(
            "**Design.** add greet\n\n**Predictions.**\n\n| Id | Prediction | Falsified if |\n|---|---|---|\n| P1 | it greets | it does not |\n",
        )
        .unwrap();
        let p = Proposal {
            digest: Digest32([7; 32]),
            base: Digest32([1; 32]),
            kit: Digest32([2; 32]),
            proposal_file: Digest32([3; 32]),
            author: "agent-a".to_string(),
            author_model: "qwen".to_string(),
            run_log: None,
            governed: g.clone(),
        };
        (p, g)
    }

    fn review_text(
        reviewer: &str,
        model: &str,
        verdict: &str,
        outcome: &str,
        attempt: bool,
    ) -> String {
        let mut t = format!(
            "om-govern review v1\nreviewer {reviewer}\nreviewer-model {model}\ndispatch-head {}\nverdict {verdict}\nprediction P1 {outcome} e.txt\n",
            Digest32([7; 32])
        );
        if attempt {
            t.push_str("attempt e.txt ran it with an empty input\n");
        }
        t
    }

    #[test]
    fn the_review_rules_refuse_self_approval_and_an_unfinished_accept() {
        let (p, g) = proposal();
        let ok = parse_review(&review_text("reviewer-b", "other", "accept", "held", true)).unwrap();
        judge(&ok, &p, &g).unwrap();
        for (text, why) in [
            (
                review_text("agent-a", "other", "accept", "held", true),
                "wrote this change",
            ),
            (
                review_text("reviewer-b", "qwen", "accept", "held", true),
                "the model that wrote",
            ),
            (
                review_text("reviewer-b", "other", "accept", "untested", true),
                "untested",
            ),
            (
                review_text("reviewer-b", "other", "accept", "held", false),
                "attempt",
            ),
            (
                review_text("reviewer-b", "other", "accept", "held", true)
                    + "point x:bound:1 settled e.txt it was read on the merge\n",
                "a kit proposal leaves none",
            ),
        ] {
            let r = parse_review(&text).unwrap();
            assert!(judge(&r, &p, &g).unwrap_err().contains(why), "{why}");
        }
        // A reject needs no attempt and may leave a prediction untested.
        let r = parse_review(&review_text(
            "reviewer-b",
            "none",
            "reject",
            "untested",
            false,
        ))
        .unwrap();
        judge(&r, &p, &g).unwrap();
    }
}
