//! `om-loop dispatch` (packet DISPATCH, R22 card sections 12, 14 and 20):
//! the dispatcher. Given a workspace, a decomposition that passes the
//! dispatch check and a run template, it gives each slice its own proven
//! copy of the workspace, starts one real `om-loop` run per slice as a
//! child process of this same program, collects each slice's result
//! through the submission check, merges them with the seam check into a
//! new directory, and writes a chained record that `om-loop dispatch
//! verify` proves again with no model and no child started.
//!
//! ```text
//! om-loop dispatch --workspace DIR --workspace-commit HEX [--workspace-exclude PATH]...
//!                  [--workspace-exclude-name NAME]... [--workspace-no-default-excludes]
//!                  --decomposition FILE --template FILE --out OUT
//!                  [--parallel N] [--stop-on-failure]
//! om-loop dispatch --retry-failed PREV --workspace DIR --out OUT [--template FILE]
//!                  [--parallel N] [--stop-on-failure] [--repeat-same-plan]
//! om-loop dispatch --from PREV --from-agent NAME --from-turn N --workspace DIR --out OUT
//!                  [--parallel N] [--stop-on-failure]
//! om-loop dispatch verify OUT
//! ```
//!
//! The first two forms take `--prereg ID --prereg-root DIR --author NAME`
//! (packets GOVERN-1 and GOVERN-2: [`crate::govern`], [`crate::handback`]):
//! the claim is recorded first, each child is given the contract of its slice
//! and finishes with a handback, and a slice whose handback the dispatcher
//! does not take fails at `handback`.
//!
//! They take `--coord FILE` too (packet COORD-3, below). The third starts a
//! finished team run again from a turn of one of its agents (packet
//! TEAM-STEP, `dispatch/again.rs`).
//!
//! Exit codes: 0, every slice finished and the merge was written; 3, the
//! record was written and a slice failed or the merge was refused (retry
//! with `--retry-failed`); 1, refused before a record was written, or
//! `verify` failed (the message names what); 2, a usage error.
//!
//! # The run template
//!
//! A text of our own, in the style of the turns file
//! ([`crate::turns_file`]), no JSON:
//!
//! ```text
//! template = "om-loop dispatch template v" 2 LF setting* task+
//! setting  = "wall-seconds " n LF        once: each child's wall, in seconds (1 ..= 86400)
//!          | "arg " text LF               one argument of every child's command line, in order
//! task     = "task " name " " len LF bytes LF
//! ```
//!
//! `text` is UTF-8 with no control byte; `name` is a slice name of the
//! decomposition (1 to 64 bytes of `[A-Za-z0-9_-]`), every slice exactly
//! once; `len` is a decimal with no leading zero (1 to 1 MiB) and `bytes`
//! exactly that many bytes of UTF-8, the slice's task. Every refusal names
//! the byte offset. The arguments are held to a list of the run options a
//! dispatched run may take (endpoint, model, budgets, sampling and the
//! plan policies). Refused, each with its reason: the options the
//! dispatcher sets itself (`--out`, `--workspace*`, `--slice*`, the task
//! file), the ones that name a path or a program on the dispatcher's
//! machine that every child would share (`--memory`, `--cancel-file`,
//! `--turns`, `--turns-tool`, `--mcp-*`, `--text-yields`), and every
//! option not in the list. A child has the library tool (packet LIB-PORT)
//! only when the template names the library (`arg --library`, `arg URL`,
//! `arg --library-collection`, `arg NAME`, and optionally `--library-hits`,
//! `--library-bytes`, `--library-timeout-ms`, `--key-env`): the dispatcher
//! adds no library option of its own, so with a template that names none
//! no child's plan declares the tool and no child can reach the hosted
//! library. The tool reads; nothing in a run writes to the library, and
//! `om-loop library` (the write-back) is a subcommand, not a run option.
//! `--ca` is refused: it is a path on this machine.
//!
//! The version in the first line is 2. Version 1 was the template of before
//! 2026-12-24, whose children ran in the jail of 2026-12-23 (HARDEN-1
//! finding H-7). That jail is gone (2026-12-25), so a version 1 template is
//! refused by name: its runs cannot be repeated as they were registered.
//! A record made with one still verifies: a record holds its approach
//! digests, and verifying compares the template's bytes with their digest
//! and never reads them as a template.
//!
//! # What a child is
//!
//! Each child is `current_exe()` started with exactly
//!
//! ```text
//! <template args> --out slices/NAME/run --workspace slices/NAME/run/work
//! --workspace-commit HEX [exclusion flags] --slice plan/decomposition.txt
//! --slice-name NAME [--code] slices/NAME/task.txt
//! ```
//!
//! with its working directory the dispatch's OUT, so the argument list
//! names no absolute path and is the list a person types by hand from OUT
//! to get the same run. `--code` is added when the decomposition names
//! symbols (version 2) and the template does not give it; such a child
//! builds its own graph of its copy, as `--slice` requires. The list is in
//! the record, one `arg` line each.
//!
//! # The slice's copy
//!
//! A plain copy, file by file, of the files the base manifest lists, read
//! through the workspace port (so its symbolic-link and identity rules
//! hold for every byte copied) and written with the source's permission
//! bits. Identity is proven, not assumed: the copy's own manifest, built
//! under the run's exclusions and commit, must have the base's digest, or
//! the dispatch stops naming both. The copy is the child's `run/work`,
//! which is also the working directory of the child's `shell` tool, so a
//! slice's edits land in its own copy and nowhere else the dispatcher
//! reads.
//!
//! Why a copy and not a git worktree or a reflink: the workspace port
//! needs only a directory of regular files with no symbolic link, and the
//! manifest is defined by the files the exclusions leave in. A git
//! worktree would carry every tracked file, excluded ones included (a key
//! file the default set refuses), plus a `.git` link into the base
//! repository that a child's unconfined shell could write through; and it
//! requires the workspace to be a git repository at a commit, which the
//! port never checks. A reflink is not in the standard library, is
//! file-system specific, and would save only disk space on trees this
//! size. The copy carries exactly the manifest.
//!
//! A pristine copy of the base is kept at OUT/base (proven the same way);
//! every slice copy is made from it, the version 2 graph checks read it,
//! and `verify` reads it, so nothing after the start depends on the live
//! workspace except the one check that it has not moved: at the merge the
//! live workspace's manifest is built again and must still be the base,
//! or the merge is refused and recorded as refused.
//!
//! # A slice's result
//!
//! A slice succeeds when its child exits 0, its `run.txt` says `outcome:
//! Finished`, its `loop.log` verifies against its `loop.head`, and the
//! manifest of its copy passes the submission check of its slice
//! ([`crate::slice_command::submit_tree`], the same code `om-loop slice
//! submit` runs). Otherwise it fails, and the record says where (the
//! site) and why (the cause) in the child's own words: `spawn` (the child
//! could not start, or its copy could not be made), `child-exit` (a
//! non-zero exit: the cause is the child's `run.txt` `error:` line or its
//! last line on standard error), `child-wall` (stopped at the template's
//! wall), `run-record` (the child's record does not verify),
//! `run-outcome` (the run closed with another outcome, named as the run
//! names it: `TimeBudget`, `ModelFailed(..)`, ...), `submission` (the copy
//! changed a path outside the slice's interior; the cause is the
//! submission check's refusal), and `stopped` (killed or never started
//! because another slice failed under `--stop-on-failure`). A failure does
//! not stop the others unless `--stop-on-failure`.
//!
//! The merge is made only when every slice succeeded: a merge that left a
//! failed slice out would be a tree no decomposition describes. It is
//! [`crate::slice_command::merge_trees`] (the merge and, for version 2,
//! the splice proof in the graph of the merged tree), written to
//! OUT/merged, never to the base, and its manifest must be the merge's.
//!
//! # The record
//!
//! `dispatch.record` is a chain of entries, `dispatch.head` its head in
//! hex:
//!
//! ```text
//! record = "om-dispatch record v2" LF entry+
//! entry  = "entry " n " " prev-hex " " len LF body LF
//! digest = SHA-256("om-dispatch-entry-v2" 0 n:u32le prev:32 len:u32le body)
//! ```
//!
//! Version 2 (packet DISPATCH-ID) is version 1's layout with a head that
//! does not depend on where OUT is: each child is started with
//! `--executor-label slices/NAME/run/work`, so its shell executor's
//! identity binds the slice's path under OUT (the executor's scheme
//! `om-harness-process-executor-v2`) and not OUT's absolute path, and
//! `previous.path` names the earlier attempt relative to the directory
//! that holds OUT. The same dispatch at two OUT directories gives the same
//! head, and a tree of attempts that is moved whole still verifies. A
//! version 1 record is refused by name, never read as version 2: its
//! header and its entry domain are both other texts, so a version 1 chain
//! does not verify under a version 2 header either.
//!
//! `n` counts from 1, `prev` is the digest of the entry before (32 zero
//! bytes for the first) and the head is the last entry's digest. Each body
//! is `key value` lines. Entry 1 is the plan: attempt number, the previous
//! attempt's head, the decomposition's, base manifest's and template's
//! digests, commit, exclusion flags, child wall, the program's SHA-256, the
//! version 2 graph's digest, each slice with its resolved digest, its
//! task's digest and its approach digest, and whether the caller declared
//! a repeat. Then one entry per slice in name order: its copy's digest,
//! its child's arguments, and its status with, when it ran, the exit code,
//! the run's outcome, its log head and plan digest, and the submission's
//! manifest digest and change set digest; or its site and cause. The last
//! is the merge: status, the live base's manifest at merge time, the
//! merged manifest's digest, the digests of the merge text and of the full
//! seam list, and the written tree's manifest digest.
//!
//! Nothing clock-derived is digested: a timeout is recorded as the
//! template's wall, a constant of the plan, never as a time measured; the
//! parallelism and `--stop-on-failure` are not in the plan's bytes either
//! (they schedule, they do not decide what a slice does), and are written
//! to the undigested `dispatch.txt`. Each child's own record carries what
//! the run records carry by their own rules.
//!
//! # What `verify` proves
//!
//! `om-loop dispatch verify OUT` reads the record and proves its head
//! again; checks the plan files against the plan's digests and OUT/base
//! against the base; for every slice that succeeded reads the child's
//! `loop.log` against its recorded head, decodes its `plan.bin` against
//! its recorded digest and replays the run from its store (no model),
//! rebuilds the manifest of its copy and requires the recorded
//! submission, and runs the submission check again for the recorded
//! change set; for a carried slice it verifies the earlier attempt
//! (`previous.path`, undigested, a path relative to the directory that
//! holds OUT, must lead to the attempt whose head the plan names and
//! whose number is one less, so a path that leads back to the attempt
//! itself is refused); and it runs the merge again from the submissions and
//! requires the recorded merged digest, merge text and seams, and the
//! manifest of OUT/merged. The record must also hold one entry for each
//! slice of the plan, and the plan each slice of the decomposition. It
//! starts no child and asks no model.
//!
//! The merged tree is written with each file's permission bits taken from
//! the tree its bytes came from (for a spliced file, the first tree that
//! holds the path: the base). A manifest digests content and paths, not
//! modes, so `verify` does not prove the permission bits.
//!
//! # A coordinated dispatch (packet COORD-3)
//!
//! `--coord FILE` makes the dispatcher the coordinator of its children
//! (card `evidence/review/coord-r22.txt` sections 3.4 and 5). FILE is the
//! coordinator policy file of [`crate::coord_run::parse_dispatch_coord`]
//! (text, `key value` lines in a fixed order, no JSON): the monitor's
//! thresholds, the answerer (the rule, a person on the seat, or a model
//! other than the children's), the spend envelope (none, or the one over a
//! past-runs file given with `--past-runs FILE` and kept at
//! `plan/past-runs.txt`; [`crate::coord_sources`]), the brigade's redesign
//! bound, and each child's wait, silence rule, redesign bounds and nudges.
//! Before any copy
//! the children's settings are held to the rules a run holds them to,
//! against the template's arguments (a child with nudges off needs
//! `--stall-limit`); a template that gives a `--coord-*` option itself is
//! refused. Each child that runs here is given, before its task file,
//!
//! ```text
//! --coord-agent NAME --coord-spool spool --coord-wait-ms N
//! --coord-on-silence own|close --coord-max-redesigns N
//! --coord-same-approach N [--coord-nudges]
//! ```
//!
//! (NAME its slice's name, `spool` OUT/spool, relative as every child
//! argument is), and the dispatcher opens `om_coord::Coordinator`
//! over those slices on the spool's coordinator side, with its store at
//! OUT/coord/store, and pumps it at every look at the children (every 10
//! ms): it reads each child's tap, steps the monitor, takes the proposals
//! and the done messages and answers them. A pump that fails stops every
//! child and the dispatch, naming the coordinator. After the last child it
//! pumps once more, closes the coordinator and writes its chain to
//! OUT/coord/coord.log and its head to OUT/coord/coord.head.
//!
//! The record of a coordinated dispatch is version 3: header `om-dispatch
//! record v3`, entry domain `om-dispatch-entry-v3`, the plan with one line
//! more (`coord` and the policy file's SHA-256; the file is OUT/plan/coord.txt)
//! and, between the last slice and the merge, the coordinator's entry:
//! `kind coordinator`, the file's and the encoded policy's digests, one
//! `agent` line per child it coordinated, its chain's `head`, `entries`,
//! `sent`, `took` and the number of its `faults` (their words are in
//! `dispatch.txt`). A dispatch without `--coord` writes version 2, byte for
//! byte as before; this build reads both, and refuses a version 2 record
//! that names a policy and a version 3 one that does not.
//!
//! `verify` of a version 3 record also proves the coordinator: the policy
//! file is the plan's and encodes the recorded policy, the chain verifies
//! against the recorded head, each agent's tap (OUT/spool/NAME/tap.log) reads
//! back as a verified loop chain and, for a slice that succeeded, ends at
//! the head of the child's own `loop.log`, and `replay_coordinator`
//! rebuilds every decision from the policy, the coordinator's store and
//! the taps with the recorded counts. Every failure is named `the
//! coordinator:` with the file or the agent.
//!
//! # Fail forward (R22 card section 12)
//!
//! `--retry-failed PREV` verifies PREV, then starts only the slices that
//! did not succeed there, in a new OUT whose plan names PREV's head as its
//! previous attempt; the slices that succeeded are carried by reference
//! (their submission digest and PREV's head), never copied or run again,
//! and PREV is never written to. The template may be replaced with
//! `--template`. A slice that ran and failed in PREV is refused if its
//! approach digest (SHA-256 of the template's settings and arguments and
//! the slice's task) is byte for byte the one it failed with, naming the
//! slice and PREV's head, unless the caller passes `--repeat-same-plan`,
//! which is then recorded in the plan. A slice PREV never started may run
//! unchanged.
//!
//! # The frontier, read 2026-12-21, and what is taken
//!
//! - Claude Code's worktree isolation
//!   (<https://code.claude.com/docs/en/worktrees>, read 2026-12-21): each
//!   subagent gets a git worktree of tracked files on its own branch;
//!   gitignored files are copied only by an opt-in list; a worktree with
//!   no changes is removed, one with changes kept; it notes that a
//!   command can still write into the main checkout with `cp` or a shell
//!   redirect. Taken: one isolated tree per agent, kept after the run.
//!   Refused: the git worktree itself (see the copy, above) and a merge by
//!   git branch, because our merge is by slice ownership with the seams
//!   named, and the record must prove each tree's bytes by digest.
//! - "Parallel agent conflicts: semantic merges, shared state, and
//!   isolation" (<https://flaviocopes.com/parallel-agent-conflicts/>, read
//!   2026-12-21, stored copy of 2026-12-20): a git merge can exit 0 and
//!   still break the program when one branch changes a signature another
//!   calls; shared runtime state (ports, databases) collides across
//!   worktrees; it recommends explicit file ownership, a serialized
//!   integration gate, and two or three concurrent writers at most.
//!   Taken: ownership is the decomposition's and is checked twice (at
//!   dispatch and at submission); the seams that moved are named at merge
//!   (and computed by the code graph for version 2), which is the
//!   semantic-merge case that article shows git missing; concurrency is
//!   bounded and defaults to 1; shared state a child would write
//!   (`--memory`, a cancel file) is refused in the template. Not taken: a
//!   test gate after the merge, which is the caller's (this command
//!   proves the merge as bytes and symbols, not as a build).
//!
//! What both leave out and this command keeps: a replayable record of
//! every sub-run and of the merge, proven again without a model, and a
//! retry that is refused when it repeats the failed approach.
//!
//! Provenance: written in this repository (packet DISPATCH, 2026-12-21).
//! No code from other repositories.

use crate::coord_run::{parse_dispatch_coord, DispatchCoord, DISPATCH_SPOOL};
use crate::coord_sources::{self, PAST_RUNS_FILE};
use crate::handback::{ask_for, before, brief, take, HeldTree, HANDBACK};
use crate::record_lines::CommandFolder;
use crate::regulate::{verify_coord_governed, ShadowRegulator};
use crate::slice_command::{
    canonical_exclusions, check_tree, commit_hex, exclusion_flag, manifest_of, merge_trees,
    submit_tree, tree_graph, TreeSubmission, WORKSPACE_NAME,
};
use crate::tree::{read_named, read_record, read_record_text, read_what};
use crate::workspace::DirWorkspace;
use om_code::contract::{issue, Tree};
use om_code::port::LinkedCode;
use om_contract::Contract;
use om_coord::{
    patiently, read_recorded_tap, replay_coordinator, CoordLog, Coordinator, DeliveryState, Fault,
    Journal, ModelAnswerer, SpoolCoordinator,
};
use om_harness::agent::code::CodePort;
use om_harness::agent::slice::{Decomposition, Manifest, Merged};
use om_harness::agent::workspace::READ_LIMIT;
use om_harness::agent::RegulatorPort;
use om_harness::ir::harness_loop::bus::CoordKind;
use om_harness::ir::harness_loop::{valid_name, EntryKind, Exclusion, LoopPlan};
use om_harness::{replay_loop, sha256, DirStore, LoopLog, WorkspacePort};
use om_ir::digest::{hex, Digest32};
use std::collections::VecDeque;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

mod again;
pub mod plan;

/// The first line of a run template.
pub const TEMPLATE_HEADER: &[u8] = b"om-loop dispatch template v2\n";
/// The first line of a template of the version before: refused by name (the
/// module docs).
const TEMPLATE_HEADER_V1: &[u8] = b"om-loop dispatch template v1\n";
/// The first line of a dispatch record.
pub const RECORD_HEADER: &str = "om-dispatch record v2";
/// The first line of a record of the version before (packet DISPATCH-ID):
/// refused by name.
const RECORD_HEADER_V1: &str = "om-dispatch record v1";
/// The domain of an entry's digest.
const ENTRY_DOMAIN: &[u8] = b"om-dispatch-entry-v2";
/// The first line of a coordinated dispatch's record (packet COORD-3).
pub const RECORD_HEADER_COORD: &str = "om-dispatch record v3";
/// The domain of an entry's digest in a coordinated dispatch's record.
const ENTRY_DOMAIN_COORD: &[u8] = b"om-dispatch-entry-v3";
/// The domain of a run content digest.
const CONTENT_DOMAIN: &[u8] = b"om-dispatch-run-content-v1";
/// The domain of an approach digest.
const APPROACH_DOMAIN: &[u8] = b"om-dispatch-approach-v2";
/// A task's largest length.
pub const MAX_TASK_BYTES: u64 = 1 << 20;
/// The largest child wall.
pub const MAX_WALL_SECONDS: u64 = 86_400;
/// The longest cause kept in a record.
const MAX_CAUSE_BYTES: usize = 512;
/// The most children at once.
pub const MAX_PARALLEL: usize = 64;
/// How often running children are looked at.
const POLL: Duration = Duration::from_millis(10);
/// A coordinated dispatch's policy file, its coordinator's chain and head,
/// and its coordinator's store, under OUT (packet COORD-3).
const COORD_FILE: &str = "plan/coord.txt";
const COORD_LOG: &str = "coord/coord.log";
const COORD_HEAD: &str = "coord/coord.head";
const COORD_STORE: &str = "coord/store";
/// The coordinator's folder: its regulator log too, when governed.
const COORD_DIR: &str = "coord";

/// Run options that take a value and that a dispatched run may take.
pub const VALUE_OPTIONS: &[&str] = &[
    "--endpoint",
    "--model",
    "--context-window",
    "--api-key-env",
    "--token-ceiling",
    "--max-turns",
    "--max-tool-calls",
    "--wall-seconds",
    "--model-call-seconds",
    "--max-output-tokens",
    "--temperature-milli",
    "--seed",
    "--archive-trigger-permille",
    "--archive-keep-turns",
    "--verifier",
    "--judge",
    "--campaign",
    "--build-tool",
    "--stall-limit",
    "--reset-trigger-permille",
    "--reset-budget-permille",
    "--readback-limit",
    "--graph-depth",
    "--graph-file-budget-permille",
    "--code-max-seams",
    "--summary-grace-seconds",
    // Packet LIB-PORT: a child has the library tool only when the template
    // names the library. These name a host and a variable, not a path.
    "--library",
    "--library-collection",
    "--library-hits",
    "--library-bytes",
    "--library-timeout-ms",
    "--key-env",
    // Finding F-C1: paths a child's jailed shell may also read or change
    // (a toolchain); every child gets the same.
    "--shell-read",
    "--shell-write",
    // The name of a variable, whose value every child reads from the
    // dispatcher's environment.
    "--shell-env",
    "--work-seconds",
];

/// Run options with no value that a dispatched run may take.
pub const FLAG_OPTIONS: &[&str] = &[
    "--tokens-unlimited",
    "--no-executor",
    "--no-lane",
    "--hooks",
    "--tap",
    "--keep-steps",
    "--whole-replies",
    "--unjailed-shell",
    "--offline-shell",
    "--shell-gpu",
    "--work-plans",
    "--rerun-checks",
    "--code",
];

/// Run options a template may not give, and why.
const REFUSED_OPTIONS: &[(&str, &str)] = &[
    ("--out", "the dispatcher gives each child its own output directory"),
    ("--executor-label", "the dispatcher gives each child its label, the slice's path under the output directory"),
    ("--workspace", "the dispatcher gives each child its own copy"),
    ("--workspace-commit", "the dispatcher gives the commit of the base"),
    ("--workspace-exclude", "the exclusions are the dispatch's, given to every child"),
    ("--workspace-exclude-name", "the exclusions are the dispatch's, given to every child"),
    ("--workspace-no-default-excludes", "the exclusions are the dispatch's, given to every child"),
    ("--slice", "the dispatcher scopes each child to its slice"),
    ("--slice-name", "the dispatcher scopes each child to its slice"),
    ("--from", "a run is started from a turn of one run by itself, not by a dispatch"),
    ("--from-turn", "a run is started from a turn of one run by itself, not by a dispatch"),
    ("--memory", "one memory shard written by every child would make each run depend on the others' order"),
    ("--memory-recall-k", "the template gives no memory"),
    ("--cancel-file", "a cancel file would be shared by every child; the dispatcher stops a child at its wall"),
    ("--turns", "user turns are per task, not per dispatch; not built for a dispatch"),
    ("--turns-tool", "a turn source is a program every child would share; not built for a dispatch"),
    ("--text-yields", "needs a turn source, which a dispatch does not give"),
    ("--mcp-server", "an MCP server is a program on this machine every child would start; not built for a dispatch"),
    ("--mcp-server-sha256", "an MCP server is not built for a dispatch"),
    ("--mcp-tool", "an MCP server is not built for a dispatch"),
    ("--mcp-arg", "an MCP server is not built for a dispatch"),
    ("--mcp-env", "an MCP server is not built for a dispatch"),
    ("--mcp-env-from", "an MCP server is not built for a dispatch"),
    ("--mcp-url", "an MCP server is not built for a dispatch"),
    ("--mcp-key-env", "an MCP server is not built for a dispatch"),
    ("--coord-agent", "the dispatcher gives each child its coordination from --coord"),
    ("--coord-spool", "the dispatcher gives each child its coordination from --coord"),
    ("--coord-wait-ms", "the dispatcher gives each child its coordination from --coord"),
    ("--coord-on-silence", "the dispatcher gives each child its coordination from --coord"),
    ("--coord-max-redesigns", "the dispatcher gives each child its coordination from --coord"),
    ("--coord-same-approach", "the dispatcher gives each child its coordination from --coord"),
    ("--coord-nudges", "the dispatcher gives each child its coordination from --coord"),
    ("--gate", "a gate is per task: `om-loop arms --task-set` gives each task its own, and a dispatch gives none"),
    ("--ca", "a trust root file is a path on this machine and a child's argument list names none; a dispatched run reaches a library the platform's roots cover, or a loopback one"),
];

/// A digest from 64 lowercase hex digits.
pub fn digest_from_hex(text: &str) -> Option<Digest32> {
    om_ir::digest::unhex(text).map(Digest32)
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

// ------------------------------------------------------------------ template

/// A parsed run template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    pub wall_seconds: u64,
    pub args: Vec<String>,
    /// By slice name, ascending.
    pub tasks: Vec<(Vec<u8>, Vec<u8>)>,
}

fn template_fault(what: &str, at: usize) -> String {
    format!("the run template: {what} (offset={at})")
}

/// A decimal with no sign and no leading zero, at most 19 digits. `0` is one:
/// a caller that takes no zero refuses it itself.
pub(crate) fn decimal(field: &[u8]) -> Option<u64> {
    let ok = !field.is_empty()
        && field.iter().all(u8::is_ascii_digit)
        && (field == b"0" || field[0] != b'0')
        && field.len() <= 19;
    if !ok {
        return None;
    }
    Some(field.iter().fold(0u64, |v, d| v * 10 + u64::from(d - b'0')))
}

/// Checks a template's argument list against the options a dispatched run
/// may take.
pub fn check_template_args(args: &[String]) -> Result<(), String> {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some((_, why)) = REFUSED_OPTIONS.iter().find(|(o, _)| *o == a) {
            return Err(format!("the run template may not give {a}: {why}"));
        }
        if VALUE_OPTIONS.contains(&a) {
            if i + 1 >= args.len() {
                return Err(format!("the run template gives {a} with no value"));
            }
            i += 2;
        } else if FLAG_OPTIONS.contains(&a) {
            i += 1;
        } else if a.starts_with("--") {
            return Err(format!(
                "the run template gives {a}, which is not an option a dispatched run may take"
            ));
        } else {
            return Err(format!(
                "the run template gives the argument {a:?} where an option is expected (the task file is the dispatcher's)"
            ));
        }
    }
    Ok(())
}

/// The value a run of these template arguments takes for `option`: the last
/// one given, as the command line reads it.
pub(crate) fn template_value<'a>(args: &'a [String], option: &str) -> Option<&'a str> {
    let mut rest = args.iter();
    let mut value = None;
    while let Some(a) = rest.next() {
        if VALUE_OPTIONS.contains(&a.as_str()) {
            let given = rest.next();
            if a == option {
                value = given.map(String::as_str);
            }
        }
    }
    value
}

/// The arguments of the child that runs slice `name`, up to what only its
/// dispatch knows: the template's settings, its own folders and its scope.
/// `code` says that the decomposition needs the code graph. `template check`
/// reads a coordinated plan by the same list.
fn child_args(template: &[String], scope: &Scope, name: &str, code: bool) -> Vec<String> {
    let has = |flag: &str| template.iter().any(|a| a == flag);
    let mut args = template.to_vec();
    let work = format!("slices/{name}/run/work");
    args.extend(["--out".to_string(), format!("slices/{name}/run")]);
    args.extend(["--workspace".to_string(), work.clone()]);
    // Packet DISPATCH-ID: the child's shell executor is named by its scratch
    // directory's path under OUT, not by where OUT is.
    if !has("--no-executor") {
        args.extend(["--executor-label".to_string(), work]);
    }
    args.extend(scope.flags());
    args.extend([
        "--slice".to_string(),
        "plan/decomposition.txt".to_string(),
        "--slice-name".to_string(),
        name.to_string(),
    ]);
    if code && !has("--code") {
        args.push("--code".to_string());
    }
    args
}

/// Reads a run template (the module docs).
pub fn parse_template(bytes: &[u8]) -> Result<Template, String> {
    parse_template_of(bytes, true)
}

/// Reads a run template whose tasks are given elsewhere (packet COORD-4:
/// `om-loop arms --task-set`): the same grammar with no `task` line; one is
/// refused.
pub fn parse_template_settings(bytes: &[u8]) -> Result<Template, String> {
    parse_template_of(bytes, false)
}

/// What a template run alone may not give, beside [`REFUSED_OPTIONS`]
/// (packet EDGE-5): whoever asks for such a run is not the person who starts
/// it, so it is handed nothing of that person's account.
const REFUSED_ALONE: &[(&str, &str)] = &[
    (
        "--api-key-env",
        "the run would be given a variable of whoever starts it",
    ),
    (
        "--key-env",
        "the run would be given a variable of whoever starts it",
    ),
    (
        "--shell-env",
        "a command would be given a variable of whoever starts it",
    ),
    (
        "--unjailed-shell",
        "a command would have all that the account of whoever starts it has",
    ),
];

/// Reads a template that is run alone, with no dispatch around it (`om-loop
/// template`): settings and no task, and none of
/// [`REFUSED_ALONE`].
pub fn parse_template_alone(bytes: &[u8]) -> Result<Template, String> {
    let template = parse_template_settings(bytes)?;
    hands_nothing_over(&template)?;
    Ok(template)
}

/// Refuses a template a request may not start: with one of [`REFUSED_ALONE`].
fn hands_nothing_over(template: &Template) -> Result<(), String> {
    let gives = |o: &str| template.args.iter().any(|a| a == o);
    match REFUSED_ALONE.iter().find(|(o, _)| gives(o)) {
        Some((o, why)) => Err(format!("a run template run alone may not give {o}: {why}")),
        None => Ok(()),
    }
}

fn parse_template_of(bytes: &[u8], tasks_here: bool) -> Result<Template, String> {
    if bytes.starts_with(TEMPLATE_HEADER_V1) {
        return Err(template_fault(
            "the template is of version 1, whose children ran in the jail of 2026-12-23; that jail is gone, so its runs cannot be repeated as they were registered. Write \"om-loop dispatch template v2\" in the first line to run it in the jail of today, as a new approach",
            0,
        ));
    }
    if !bytes.starts_with(TEMPLATE_HEADER) {
        return Err(template_fault(
            "the file does not begin with the line \"om-loop dispatch template v2\"",
            0,
        ));
    }
    let mut at = TEMPLATE_HEADER.len();
    let mut wall: Option<u64> = None;
    let mut args: Vec<String> = Vec::new();
    let mut tasks: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    while at < bytes.len() {
        let Some(len) = bytes[at..].iter().position(|b| *b == b'\n') else {
            return Err(template_fault("a line does not end in a line feed", at));
        };
        let line = &bytes[at..at + len];
        let next = at + len + 1;
        if let Some(rest) = line.strip_prefix(b"task ") {
            if !tasks_here {
                return Err(template_fault(
                    "a task line is given, and the task set gives the tasks",
                    at,
                ));
            }
            let mut parts = rest.splitn(2, |b| *b == b' ');
            let (Some(name), Some(n)) = (parts.next(), parts.next()) else {
                return Err(template_fault("a task line is not `task NAME LEN`", at));
            };
            if !valid_name(name) {
                return Err(template_fault(
                    "a task's name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                    at,
                ));
            }
            let Some(n) = decimal(n).filter(|n| (1..=MAX_TASK_BYTES).contains(n)) else {
                return Err(template_fault(
                    "a task's length is not a decimal from 1 to 1048576 with no leading zero",
                    at,
                ));
            };
            let end = next + n as usize;
            if end > bytes.len() {
                return Err(template_fault("a task is cut short", next));
            }
            let text = &bytes[next..end];
            if std::str::from_utf8(text).is_err() {
                return Err(template_fault("a task is not UTF-8", next));
            }
            if bytes.get(end) != Some(&b'\n') {
                return Err(template_fault(
                    "a task's bytes are not followed by a line feed",
                    end,
                ));
            }
            if tasks.iter().any(|(t, _)| t.as_slice() == name) {
                return Err(template_fault("a slice is given two tasks", at));
            }
            tasks.push((name.to_vec(), text.to_vec()));
            at = end + 1;
            continue;
        }
        if !tasks.is_empty() {
            return Err(template_fault("a setting follows a task", at));
        }
        let Ok(line) = std::str::from_utf8(line) else {
            return Err(template_fault("a line is not UTF-8", at));
        };
        if let Some(v) = line.strip_prefix("wall-seconds ") {
            if wall.is_some() {
                return Err(template_fault("wall-seconds is given twice", at));
            }
            wall = Some(
                decimal(v.as_bytes())
                    .filter(|w| (1..=MAX_WALL_SECONDS).contains(w))
                    .ok_or_else(|| {
                        template_fault(
                            "wall-seconds is not a decimal from 1 to 86400 with no leading zero",
                            at,
                        )
                    })?,
            );
        } else if let Some(v) = line.strip_prefix("arg ") {
            if v.is_empty() || v.chars().any(char::is_control) {
                return Err(template_fault(
                    "an argument is empty or holds a control character",
                    at,
                ));
            }
            args.push(v.to_string());
        } else {
            return Err(template_fault(
                "a line is not `wall-seconds N`, `arg TEXT` or `task NAME LEN`",
                at,
            ));
        }
        at = next;
    }
    let Some(wall_seconds) = wall else {
        return Err(template_fault("wall-seconds is not given", at));
    };
    if tasks.is_empty() && tasks_here {
        return Err(template_fault("no task is given", at));
    }
    check_template_args(&args)?;
    tasks.sort();
    Ok(Template {
        wall_seconds,
        args,
        tasks,
    })
}

impl Template {
    /// The task of slice `name`.
    pub fn task(&self, name: &[u8]) -> Option<&[u8]> {
        self.tasks
            .iter()
            .find(|(n, _)| n.as_slice() == name)
            .map(|(_, t)| t.as_slice())
    }

    /// The approach digest of slice `name`: the settings, the arguments
    /// and its task. `None` when the template gives it no task.
    pub fn approach(&self, name: &[u8]) -> Option<Digest32> {
        let task = self.task(name)?;
        let mut b = Vec::new();
        put_bytes(&mut b, APPROACH_DOMAIN);
        b.extend_from_slice(&self.wall_seconds.to_le_bytes());
        b.extend_from_slice(&(self.args.len() as u32).to_le_bytes());
        for a in &self.args {
            put_bytes(&mut b, a.as_bytes());
        }
        put_bytes(&mut b, task);
        Some(sha256(&b))
    }
}

/// Every slice of `d` must have exactly one task and every task a slice.
fn tasks_cover(d: &Decomposition, t: &Template) -> Result<(), String> {
    for s in &d.slices {
        if t.task(&s.name).is_none() {
            return Err(format!(
                "the run template gives no task for slice {:?}",
                String::from_utf8_lossy(&s.name)
            ));
        }
    }
    for (name, _) in &t.tasks {
        if d.slice(name).is_none() {
            return Err(format!(
                "the run template gives a task for {:?}, which names no slice of the decomposition",
                String::from_utf8_lossy(name)
            ));
        }
    }
    Ok(())
}

/// What a dispatch's files settle among themselves, before anything of the
/// machine is looked at.
fn agree(
    d: &Decomposition,
    template: &Template,
    coord: Option<&DispatchCoord>,
) -> Result<(), String> {
    let verifier = |name: &str| {
        let mut given = template.args.windows(2);
        given.any(|w| w[0] == "--verifier" && w[1] == name)
    };
    // Packet COORD-4: the test command needs a gate per task, which a
    // dispatch does not give.
    if verifier(crate::gate::TEST_COMMAND) {
        return Err(
            "the run template gives --verifier test_command: its gate is per task, and a dispatch gives none (om-loop arms --task-set does)"
                .to_string(),
        );
    }
    if verifier(HANDBACK) {
        return Err(format!(
            "the run template gives --verifier {HANDBACK}: a contract is issued by a governed dispatch (--prereg, --prereg-root, --author), which gives it to each child"
        ));
    }
    tasks_cover(d, template)?;
    // Packet COORD-3: the children's coordination is held to the rules a
    // run holds it to, against the template's arguments.
    let Some(dc) = coord else { return Ok(()) };
    // Finding 1 of the outside review: no self-approval.
    if let Some(a) = &dc.answerer_endpoint {
        a.check_not_the_children_s(&template.args)?;
    }
    d.slices
        .iter()
        .try_for_each(|s| dc.check_against(&template.args, &String::from_utf8_lossy(&s.name)))
}

// -------------------------------------------------------------------- record

fn entry_digest_in(domain: &[u8], n: u32, prev: Digest32, body: &[u8]) -> Digest32 {
    let mut b = Vec::with_capacity(body.len() + 96);
    put_bytes(&mut b, domain);
    b.extend_from_slice(&n.to_le_bytes());
    b.extend_from_slice(&prev.0);
    put_bytes(&mut b, body);
    sha256(&b)
}

/// The record's text and its head (version 2, a dispatch with no
/// coordinator).
pub fn record_text(bodies: &[String]) -> (String, Digest32) {
    record_text_of(false, bodies)
}

/// The record's text and its head: version 3 when `coordinated` (packet
/// COORD-3), version 2 otherwise.
pub fn record_text_of(coordinated: bool, bodies: &[String]) -> (String, Digest32) {
    let (header, domain) = layout(coordinated);
    record_text_in(header, domain, bodies)
}

/// The header line and the digest domain of a dispatch record.
fn layout(coordinated: bool) -> (&'static str, &'static [u8]) {
    match coordinated {
        true => (RECORD_HEADER_COORD, ENTRY_DOMAIN_COORD),
        false => (RECORD_HEADER, ENTRY_DOMAIN),
    }
}

/// Reads a record of version 2 or 3 and proves its chain: the bodies and
/// the head.
pub fn parse_record(text: &[u8]) -> Result<(Vec<String>, Digest32), String> {
    parse_record_of(text).map(|(_, bodies, head)| (bodies, head))
}

/// Reads a record and proves its chain: whether it is a coordinated
/// dispatch's (version 3), the bodies and the head.
pub fn parse_record_of(text: &[u8]) -> Result<(bool, Vec<String>, Digest32), String> {
    if text.starts_with(format!("{RECORD_HEADER_V1}\n").as_bytes()) {
        return Err(
            "the record: it is a version 1 record, whose head binds its output directory's absolute path; this build reads versions 2 and 3 and converts nothing (offset=0)"
                .to_string(),
        );
    }
    let coordinated = text.starts_with(format!("{RECORD_HEADER_COORD}\n").as_bytes());
    let (header, domain) = layout(coordinated);
    let (bodies, head) = parse_record_in(header, domain, "the record", text)?;
    Ok((coordinated, bodies, head))
}

/// A record of this layout under its own header line and digest domain
/// (`om-loop kit` keeps its ledger in it too).
pub(crate) fn record_text_in(header: &str, domain: &[u8], bodies: &[String]) -> (String, Digest32) {
    let mut text = format!("{header}\n");
    let mut prev = Digest32([0; 32]);
    for (i, body) in bodies.iter().enumerate() {
        let n = i as u32 + 1;
        text.push_str(&format!("entry {n} {prev} {}\n{body}\n", body.len()));
        prev = entry_digest_in(domain, n, prev, body.as_bytes());
    }
    (text, prev)
}

/// Reads a record of this layout and proves its chain; `what` names it in
/// a refusal.
pub(crate) fn parse_record_in(
    header: &str,
    domain: &[u8],
    what: &str,
    text: &[u8],
) -> Result<(Vec<String>, Digest32), String> {
    let fault = |why: &str, at: usize| format!("{what}: {why} (offset={at})");
    let header = format!("{header}\n");
    if !text.starts_with(header.as_bytes()) {
        return Err(fault("it does not begin with its header line", 0));
    }
    let mut at = header.len();
    let mut prev = Digest32([0; 32]);
    let mut bodies = Vec::new();
    while at < text.len() {
        let n = bodies.len() as u32 + 1;
        let Some(len) = text[at..].iter().position(|b| *b == b'\n') else {
            return Err(fault("an entry line does not end in a line feed", at));
        };
        let line = std::str::from_utf8(&text[at..at + len])
            .map_err(|_| fault("an entry line is not UTF-8", at))?;
        let parts: Vec<&str> = line.split(' ').collect();
        let ["entry", k, p, l] = parts.as_slice() else {
            return Err(fault("a line is not `entry N PREV LEN`", at));
        };
        if decimal(k.as_bytes()) != Some(u64::from(n)) {
            return Err(fault(&format!("entry {n} is not numbered {n}"), at));
        }
        if digest_from_hex(p) != Some(prev) {
            return Err(fault(
                &format!("entry {n} does not name the digest of the entry before it"),
                at,
            ));
        }
        let Some(l) = decimal(l.as_bytes()) else {
            return Err(fault(&format!("entry {n}'s length is not a decimal"), at));
        };
        let start = at + len + 1;
        let end = start.saturating_add(l as usize);
        if end >= text.len() || text[end] != b'\n' {
            return Err(fault(
                &format!("entry {n}'s body is cut short or not followed by a line feed"),
                start,
            ));
        }
        let body = std::str::from_utf8(&text[start..end])
            .map_err(|_| fault(&format!("entry {n}'s body is not UTF-8"), start))?;
        prev = entry_digest_in(domain, n, prev, body.as_bytes());
        bodies.push(body.to_string());
        at = end + 1;
    }
    if bodies.is_empty() {
        return Err(fault("it holds no entry", at));
    }
    Ok((bodies, prev))
}

/// The `key value` lines of an entry body.
struct Body(Vec<(String, String)>);

impl Body {
    fn parse(text: &str) -> Body {
        Body(
            text.lines()
                .map(|l| match l.split_once(' ') {
                    Some((k, v)) => (k.to_string(), v.to_string()),
                    None => (l.to_string(), String::new()),
                })
                .collect(),
        )
    }

    fn get(&self, key: &str) -> Result<&str, String> {
        let mut it = self.0.iter().filter(|(k, _)| k == key);
        match (it.next(), it.next()) {
            (Some((_, v)), None) => Ok(v),
            (None, _) => Err(format!("an entry holds no `{key}` line")),
            (Some(_), Some(_)) => Err(format!("an entry holds two `{key}` lines")),
        }
    }

    fn all(&self, key: &str) -> Vec<&str> {
        self.0
            .iter()
            .filter(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
            .collect()
    }

    fn digest(&self, key: &str) -> Result<Digest32, String> {
        let v = self.get(key)?;
        digest_from_hex(v).ok_or_else(|| format!("the `{key}` line is not a digest: {v:?}"))
    }
}

/// One line of the cause: no line break, at most 512 bytes.
fn cause_line(text: &str) -> String {
    let flat: String = text
        .trim()
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let mut end = flat.len().min(MAX_CAUSE_BYTES);
    while !flat.is_char_boundary(end) {
        end -= 1;
    }
    flat[..end].to_string()
}

// ------------------------------------------------------------------ the plan

/// The workspace settings of a dispatch.
#[derive(Clone, Debug)]
struct Scope {
    commit: Vec<u8>,
    no_defaults: bool,
    declared: Vec<Exclusion>,
    exclusions: Vec<Exclusion>,
}

impl Scope {
    fn new(commit: Vec<u8>, declared: Vec<Exclusion>, no_defaults: bool) -> Result<Scope, String> {
        let mut declared = declared;
        declared.sort();
        declared.dedup();
        let exclusions = canonical_exclusions(declared.clone(), no_defaults)?;
        Ok(Scope {
            commit,
            no_defaults,
            declared,
            exclusions,
        })
    }

    /// The flags each child is given.
    fn flags(&self) -> Vec<String> {
        let mut out = vec!["--workspace-commit".to_string(), hex(&self.commit)];
        if self.no_defaults {
            out.push("--workspace-no-default-excludes".to_string());
        }
        for e in &self.declared {
            match e {
                Exclusion::Path(p) => {
                    out.push("--workspace-exclude".to_string());
                    out.push(String::from_utf8_lossy(p).into_owned());
                }
                Exclusion::Name(n) => {
                    out.push("--workspace-exclude-name".to_string());
                    out.push(String::from_utf8_lossy(n).into_owned());
                }
                Exclusion::NamePrefix(_) | Exclusion::NameSuffix(_) => {}
            }
        }
        out
    }

    fn lines(&self) -> String {
        let mut out = format!(
            "commit {}\ndefault-excludes {}\n",
            hex(&self.commit),
            if self.no_defaults { "no" } else { "yes" }
        );
        for e in &self.declared {
            match e {
                Exclusion::Path(p) => {
                    out.push_str(&format!("exclude-path {}\n", String::from_utf8_lossy(p)))
                }
                Exclusion::Name(n) => {
                    out.push_str(&format!("exclude-name {}\n", String::from_utf8_lossy(n)))
                }
                Exclusion::NamePrefix(_) | Exclusion::NameSuffix(_) => {}
            }
        }
        out
    }

    fn from_body(b: &Body) -> Result<Scope, String> {
        let commit = commit_hex(b.get("commit")?)?;
        let no_defaults = match b.get("default-excludes")? {
            "yes" => false,
            "no" => true,
            other => return Err(format!("the plan's default-excludes is {other:?}")),
        };
        let mut declared = Vec::new();
        for p in b.all("exclude-path") {
            declared.push(exclusion_flag("--workspace-exclude", p.to_string())?);
        }
        for n in b.all("exclude-name") {
            declared.push(exclusion_flag("--workspace-exclude-name", n.to_string())?);
        }
        Scope::new(commit, declared, no_defaults)
    }

    fn manifest(&self, dir: &Path) -> Result<Manifest, String> {
        let mut ws = DirWorkspace::open(dir)?;
        manifest_of(&mut ws, &self.commit, &self.exclusions)
    }
}

/// A slice's fate in one attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Fate {
    /// Ran here and succeeded.
    Ok {
        exit: i32,
        outcome: String,
        log_head: Digest32,
        content: Digest32,
        plan: Digest32,
        submission: Digest32,
        changes: Digest32,
    },
    /// Succeeded in the attempt whose head is `from` (or one before it).
    Carried {
        from: Digest32,
        submission: Digest32,
        changes: Digest32,
    },
    /// Did not succeed.
    Failed {
        status: &'static str,
        site: &'static str,
        cause: String,
        exit: Option<i32>,
        outcome: Option<String>,
        log_head: Option<Digest32>,
        content: Option<Digest32>,
    },
}

struct SliceRun {
    name: Vec<u8>,
    resolved: Digest32,
    task: Digest32,
    approach: Digest32,
    args: Vec<String>,
    copy: Option<Digest32>,
    fate: Option<Fate>,
    /// Processes besides the child that were still alive when its tree was
    /// ended (finding H-04); reported in the summary, not in the record.
    strays: u32,
    /// What the end check of the child's run folder found once the child's
    /// tree was ended ([`child_folder`]): a line of the summary, empty when
    /// the folder stood closed.
    folder: String,
}

/// The fate of a slice whose process tree could not be ended: a failure, so
/// no slice is judged or merged while something of it may still write.
fn tree_failed(exit: Option<i32>, why: &str) -> Fate {
    Fate::Failed {
        status: "failed",
        site: "process-tree",
        cause: cause_line(why),
        exit,
        outcome: None,
        log_head: None,
        content: None,
    }
}

impl SliceRun {
    fn name(&self) -> String {
        String::from_utf8_lossy(&self.name).into_owned()
    }

    fn body(&self) -> String {
        let mut out = format!("kind slice\nname {}\n", self.name());
        if let Some(Fate::Carried {
            from,
            submission,
            changes,
        }) = &self.fate
        {
            out.push_str(&format!(
                "status carried\nfrom {from}\nsubmission {submission}\nchanges {changes}\n"
            ));
            return out;
        }
        out.push_str(&format!(
            "resolved {}\ntask {}\ncopy {}\n",
            self.resolved,
            self.task,
            self.copy.map_or("none".to_string(), |d| d.to_string())
        ));
        for a in &self.args {
            out.push_str(&format!("arg {a}\n"));
        }
        match &self.fate {
            Some(Fate::Ok {
                exit,
                outcome,
                content,
                plan,
                submission,
                changes,
                ..
            }) => out.push_str(&format!(
                "status ok\nexit {exit}\noutcome {outcome}\nrun-content {content}\nplan {plan}\nsubmission {submission}\nchanges {changes}\n"
            )),
            Some(Fate::Failed {
                status,
                site,
                cause,
                exit,
                outcome,
                content,
                ..
            }) => out.push_str(&format!(
                "status {status}\nfailed-at {site}\ncause {cause}\nexit {}\noutcome {}\nrun-content {}\n",
                exit.map_or("none".to_string(), |e| e.to_string()),
                outcome.as_deref().unwrap_or("none"),
                content.map_or("none".to_string(), |d| d.to_string())
            )),
            Some(Fate::Carried { .. }) | None => {
                out.push_str("status not-started\nfailed-at stopped\ncause never started\n")
            }
        }
        out
    }
}

struct PlanFacts<'a> {
    attempt: u32,
    previous: Option<Digest32>,
    decomposition: Digest32,
    base: Digest32,
    scope: &'a Scope,
    template: Digest32,
    wall: u64,
    program: Digest32,
    code: Option<Digest32>,
    repeat: bool,
    /// Packet COORD-3: the digest of the coordinator policy file.
    coord: Option<Digest32>,
    /// Packet TEAM-STEP: the digest of `from.txt`.
    from: Option<Digest32>,
}

fn plan_body(p: &PlanFacts<'_>, slices: &[SliceRun]) -> String {
    let mut out = format!(
        "kind plan\nattempt {}\nprevious {}\ndecomposition {}\nbase {}\nworkspace {}\n{}template {}\nchild-wall-seconds {}\nprogram {}\ncode {}\n",
        p.attempt,
        p.previous.map_or("none".to_string(), |d| d.to_string()),
        p.decomposition,
        p.base,
        String::from_utf8_lossy(WORKSPACE_NAME),
        p.scope.lines(),
        p.template,
        p.wall,
        p.program,
        p.code.map_or("none".to_string(), |d| d.to_string()),
    );
    for s in slices {
        let how = match s.fate {
            Some(Fate::Carried { .. }) => "carry",
            Some(_) | None => "run",
        };
        out.push_str(&format!(
            "slice {} {} {} {} {how}\n",
            s.name(),
            s.resolved,
            s.task,
            s.approach
        ));
    }
    out.push_str(&format!(
        "repeat {}\n",
        if p.repeat { "declared" } else { "no" }
    ));
    // Packet COORD-3: only a coordinated plan has the line, so a plan of a
    // dispatch with no coordinator keeps its bytes.
    if let Some(c) = p.coord {
        out.push_str(&format!("coord {c}\n"));
    }
    if let Some(f) = p.from {
        out.push_str(&format!("from {f}\n"));
    }
    out
}

// --------------------------------------------------------------- the copies

/// Puts `bytes` at `to`, its folders made, with the permission bits of
/// `like`.
pub(crate) fn put_as(to: &Path, bytes: &[u8], like: Option<&Path>) -> Result<(), String> {
    let cannot =
        |what: &str, at: &Path, e: std::io::Error| format!("cannot {what} {}: {e}", at.display());
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent).map_err(|e| cannot("create", parent, e))?;
    }
    fs::write(to, bytes).map_err(|e| cannot("write", to, e))?;
    if let Some(like) = like {
        let meta = fs::metadata(like).map_err(|e| cannot("read the permissions of", like, e))?;
        fs::set_permissions(to, meta.permissions())
            .map_err(|e| cannot("set the permissions of", to, e))?;
    }
    Ok(())
}

/// Copies the files `m` lists from `from` to `to` (which must not hold
/// anything yet), reading each through the workspace port, and proves the
/// copy: its manifest under `scope` must be `m`.
fn copy_tree(from: &Path, m: &Manifest, to: &Path, scope: &Scope) -> Result<Digest32, String> {
    let mut src = DirWorkspace::open(from)?;
    for e in &m.entries {
        let rel = String::from_utf8_lossy(&e.path).into_owned();
        let bytes = src
            .read(&e.path, READ_LIMIT)
            .map_err(|f| format!("cannot copy {rel}: {f:?}"))?;
        put_as(&to.join(&rel), &bytes, Some(&src.root().join(&rel)))?;
    }
    fs::create_dir_all(to).map_err(|e| format!("cannot create {}: {e}", to.display()))?;
    let copy = scope.manifest(to)?;
    if copy.digest() != m.digest() {
        return Err(format!(
            "the copy at {} is not the base: its manifest is {}, the base's {}",
            to.display(),
            copy.digest(),
            m.digest()
        ));
    }
    Ok(copy.digest())
}

/// Writes the merged tree to `to`: each path from the spliced bytes or
/// from the tree whose manifest holds it under the same key, and proves
/// it: its manifest must be the merged one.
fn write_merged(
    merged: &Merged,
    trees: &[(&Manifest, PathBuf)],
    to: &Path,
    scope: &Scope,
) -> Result<Digest32, String> {
    let mut opened: Vec<(&Manifest, DirWorkspace)> = Vec::new();
    for (m, dir) in trees {
        opened.push((m, DirWorkspace::open(dir)?));
    }
    for e in &merged.manifest.entries {
        let rel = String::from_utf8_lossy(&e.path).into_owned();
        // The file whose permission bits the merged file keeps: the tree
        // its bytes come from, or for a spliced file the first tree that
        // holds the path at all (the base comes first).
        let (bytes, from) = match merged.spliced.iter().find(|(p, _)| p == &e.path) {
            Some((_, b)) => {
                let from = trees
                    .iter()
                    .find(|(m, _)| m.get(&e.path).is_some())
                    .map(|(_, dir)| dir.join(&rel));
                (b.clone(), from)
            }
            None => {
                let Some(i) = opened
                    .iter()
                    .position(|(m, _)| m.get(&e.path).map(|x| x.key) == Some(e.key))
                else {
                    return Err(format!("no tree of the merge holds {rel} as merged"));
                };
                let bytes = opened[i]
                    .1
                    .read(&e.path, READ_LIMIT)
                    .map_err(|f| format!("cannot read {rel} for the merged tree: {f:?}"))?;
                (bytes, Some(trees[i].1.join(&rel)))
            }
        };
        put_as(&to.join(&rel), &bytes, from.as_deref())?;
    }
    fs::create_dir_all(to).map_err(|e| format!("cannot create {}: {e}", to.display()))?;
    let written = scope.manifest(to)?;
    if written.digest() != merged.manifest.digest() {
        return Err(format!(
            "the merged tree written is not the merge: its manifest is {}, the merge's {}",
            written.digest(),
            merged.manifest.digest()
        ));
    }
    Ok(written.digest())
}

// ---------------------------------------------------------------- children

/// What a finished child's `run.txt` says.
fn run_txt_line(dir: &Path, key: &str) -> Option<String> {
    let text = read_record_text(&dir.join("run.txt")).ok()?;
    text.lines()
        .find_map(|l| l.strip_prefix(&format!("{key}: ")))
        .map(str::to_string)
}

/// How the lines begin that a child says as it starts, whatever comes after:
/// none of them is why it ended.
pub const SAID_AT_START: [&str; 2] = ["shell-network: ", "control-files: "];

/// Why a child that left no `run.txt` ended: its last line that names this
/// program as the speaker (a refused option is said before the usage text),
/// or its last line.
fn last_line(path: &Path) -> String {
    read_record_text(path)
        .ok()
        .and_then(|t| {
            let mut lines = t.lines().rev().filter(|l| !l.trim().is_empty());
            let last = lines.clone().next();
            let cause = |l: &&str| {
                l.strip_prefix("om-loop: ").is_some_and(|said| {
                    !said.starts_with("warning: ")
                        && !SAID_AT_START.iter().any(|s| said.starts_with(s))
                })
            };
            let said = lines.find(cause);
            said.or(last).map(str::to_string)
        })
        .unwrap_or_else(|| "the child wrote nothing on standard error".to_string())
}

/// The run content of a child's log: SHA-256 over its entries, in order,
/// each encoded with the link to the entry before it zeroed and the
/// elapsed time of every clock reading (`Input`) zeroed; everything else
/// as recorded. Two runs that differ only in their clock readings have the
/// same content and different log heads: the readings are in the run's
/// record by its own rule (ONE_MIND 3.6, contract C36), and the dispatch
/// record digests this content so that it holds no clock reading.
pub fn run_content(log: &LoopLog) -> Digest32 {
    let mut b = Vec::new();
    put_bytes(&mut b, CONTENT_DOMAIN);
    b.extend_from_slice(&(log.entries().len() as u64).to_le_bytes());
    for e in log.entries() {
        let mut body = e.body().clone();
        body.prev = Digest32([0; 32]);
        if let EntryKind::Input { elapsed_millis, .. } = &mut body.kind {
            *elapsed_millis = 0;
        }
        put_bytes(&mut b, &body.encode());
    }
    sha256(&b)
}

/// The child's log head, read back and verified, and its run content.
fn child_head(run: &Path) -> Result<(Digest32, Digest32), String> {
    let text = read_record_text(&run.join("loop.head"))
        .map_err(|e| format!("the child left no loop.head: {e}"))?;
    let head = digest_from_hex(text.trim())
        .ok_or_else(|| "the child's loop.head is not a digest".to_string())?;
    let log = LoopLog::read_verified(&run.join("loop.log"), head)
        .map_err(|e| format!("the child's loop.log does not verify against its head: {e}"))?;
    Ok((head, run_content(&log)))
}

/// Everything a dispatch needs to judge a slice once its child ended.
/// What a governed dispatch holds its slices to (packet GOVERN-2).
struct Governing {
    /// The base tree as the dispatcher read it, never as a child left it.
    base: HeldTree,
    /// Each slice's contract, as issued.
    issued: Vec<(String, Contract)>,
}

impl Governing {
    /// The dispatcher's own check of a slice's handback: the text its sealed
    /// log ends with, against both trees.
    fn check(&self, name: &str, run: &Path, sent: &Manifest) -> Result<(), String> {
        let (_, issued) = self
            .issued
            .iter()
            .find(|(n, _)| n == name)
            .ok_or_else(|| "no contract was issued for it".to_string())?;
        let own = HeldTree::open(&run.join("work"), sent.clone())?;
        take(&self.base, issued, &own, run).map(|_| ())
    }
}

struct Judge<'a> {
    out: &'a Path,
    d: &'a Decomposition,
    base: &'a Manifest,
    code: Option<&'a LinkedCode>,
    scope: &'a Scope,
    govern: Option<&'a Governing>,
}

impl Judge<'_> {
    fn judge(&self, name: &[u8], code: Option<i32>) -> Fate {
        let rel = format!("slices/{}", String::from_utf8_lossy(name));
        let run = self.out.join(&rel).join("run");
        let outcome = run_txt_line(&run, "outcome");
        let fail =
            |site: &'static str, cause: String, read: Option<(Digest32, Digest32)>| Fate::Failed {
                status: "failed",
                site,
                cause: cause_line(&cause),
                exit: code,
                outcome: outcome.clone(),
                log_head: read.map(|r| r.0),
                content: read.map(|r| r.1),
            };
        let Some(0) = code else {
            // No exit code: it did not end by itself, and nothing it wrote
            // says why.
            let cause = match code {
                None => "the child was ended by a signal".to_string(),
                Some(_) => run_txt_line(&run, "error")
                    .unwrap_or_else(|| last_line(&self.out.join(&rel).join("child.stderr"))),
            };
            return fail("child-exit", cause, None);
        };
        let (head, content) = match child_head(&run) {
            Ok(h) => h,
            Err(why) => return fail("run-record", why, None),
        };
        if run_txt_line(&run, "log_head").as_deref() != Some(head.to_string().as_str()) {
            return fail(
                "run-record",
                "the child's run.txt names another log head than its loop.head".to_string(),
                Some((head, content)),
            );
        }
        let plan = match read_record(&run.join("plan.bin")) {
            Ok(b) => sha256(&b),
            Err(e) => {
                return fail(
                    "run-record",
                    format!("the child left no plan.bin: {e}"),
                    Some((head, content)),
                )
            }
        };
        match outcome.as_deref() {
            Some("Finished") => {}
            Some(other) => {
                return fail(
                    "run-outcome",
                    format!("the run closed {other}, not Finished"),
                    Some((head, content)),
                )
            }
            None => {
                return fail(
                    "run-record",
                    "the child's run.txt holds no outcome line".to_string(),
                    Some((head, content)),
                )
            }
        }
        let work = run.join("work");
        let submitted = match self.scope.manifest(&work) {
            Ok(m) => m,
            Err(why) => return fail("submission", why, Some((head, content))),
        };
        let set = match submit_tree(self.d, self.base, self.code, name, &submitted, Some(&work)) {
            Ok((_, set)) => set,
            Err(why) => return fail("submission", why, Some((head, content))),
        };
        // Packet GOVERN-2: the child's own checker passed its finish, or the
        // run would not have ended Finished. That is the child's word.
        if let Some(g) = self.govern {
            if let Err(why) = g.check(&String::from_utf8_lossy(name), &run, &submitted) {
                return fail("handback", why, Some((head, content)));
            }
        }
        Fate::Ok {
            exit: 0,
            outcome: "Finished".to_string(),
            log_head: head,
            content,
            plan,
            submission: submitted.digest(),
            changes: sha256(set.text().as_bytes()),
        }
    }
}

/// Second review, finding HV2-4. The end check of a child's run folder,
/// asked here once the child's whole tree is ended and before anything of
/// the run is read. A child that ends by itself closes its own folder; one
/// stopped at its wall, stopped for another slice's failure, or ended by a
/// signal or a panic did not get to, and a command of its model may have
/// opened the folder (`chmod 755 ..`; no jail governs a mode). The answer is
/// a line of the summary: empty when the folder stood closed, and saying so
/// when it could not be closed. `folder` is the dispatch's own; it keeps
/// the line for a way out that writes no summary (finding H4-1).
fn child_folder(folder: &mut CommandFolder, name: &str) -> String {
    let rel = format!("slices/{name}/run");
    let dir = folder.out().join(&rel);
    folder.child(&dir, &rel)
}

struct Running {
    index: usize,
    child: Child,
    /// Finding H-04: the child leads its own session, and everything it
    /// started is ended with it.
    tree: om_jail::tree::Tree,
    deadline: Instant,
}

impl Running {
    /// Ends the child's whole tree and checks it gone (`om_jail::tree`).
    fn end(&mut self) -> Result<om_jail::tree::Ended, String> {
        self.tree.end(&mut self.child, om_jail::tree::END_BOUND)
    }
}

/// What stops the children before each has ended by itself.
#[derive(Clone, Copy)]
struct Stops<'a> {
    /// The failure of one of them.
    on_failure: bool,
    /// A file that is there (packet EDGE-5): looked for at every look at the
    /// children.
    asked: Option<&'a Path>,
}

/// Runs the slices of `slices` that have no fate yet, at most `parallel`
/// at once, each in its own copy of OUT/base. `pump` (packet COORD-3, the
/// coordinator) is called at every look at the children; an error from it
/// stops every running child and is returned. `folder` is the dispatch's
/// own folder, OUT.
fn run_children(
    judge: &Judge<'_>,
    slices: &mut [SliceRun],
    parallel: usize,
    stops: Stops<'_>,
    wall: u64,
    mut pump: Option<&mut dyn FnMut() -> Result<(), String>>,
    folder: &mut CommandFolder,
) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot name this program: {e}"))?;
    let mut pending: VecDeque<usize> = (0..slices.len())
        .filter(|i| slices[*i].fate.is_none())
        .collect();
    let mut running: Vec<Running> = Vec::new();
    // Why the rest is stopped.
    let mut stop: Option<String> = None;
    let failed_one = |name: String| format!("slice {name} failed (--stop-on-failure)");
    loop {
        if stop.is_none() && stops.asked.is_some_and(Path::exists) {
            stop = Some("it was asked to close".to_string());
        }
        while running.len() < parallel && stop.is_none() {
            let Some(i) = pending.pop_front() else { break };
            // Review of the second round's fixes, finding H4-1: OUT is
            // closed again before the child's folder is made under it. A
            // child's command can open it (`chmod 777` on its path), and
            // `keep` below refuses under a directory every account can
            // write: the next child then failed at its spawn. A folder that
            // was removed or cannot be closed ends the dispatch; it is not
            // one slice's failure.
            folder.before_a_run()?;
            let s = &mut slices[i];
            let rel = PathBuf::from("slices").join(s.name());
            let dir = judge.out.join(&rel);
            let started = (|| -> Result<_, String> {
                // Second review, finding HV2-5: the child's run folder is
                // made closed here, before the copy is put in it. Made by
                // the copy it had the umask's mode, and every child would
                // record that its folder had stood open.
                folder.run(&dir.join("run"))?;
                let work = dir.join("run").join("work");
                // A child that goes on from a turn puts its files back
                // itself, and began with the base (packet TEAM-STEP).
                if s.copy.is_none() {
                    s.copy = Some(copy_tree(
                        &judge.out.join("base"),
                        judge.base,
                        &work,
                        judge.scope,
                    )?);
                }
                let stdout = fs::File::create(dir.join("child.stdout"))
                    .map_err(|e| format!("cannot create the child's stdout file: {e}"))?;
                let stderr = fs::File::create(dir.join("child.stderr"))
                    .map_err(|e| format!("cannot create the child's stderr file: {e}"))?;
                let mut command = Command::new(&exe);
                command
                    .args(&s.args)
                    .current_dir(judge.out)
                    .env(crate::shell::LEAD_VAR, &folder.lead)
                    .stdin(Stdio::null())
                    .stdout(stdout)
                    .stderr(stderr);
                om_jail::tree::start(&mut command)
                    .map_err(|e| format!("cannot start the child: {e}"))
            })();
            match started {
                Ok((child, tree)) => running.push(Running {
                    index: i,
                    tree,
                    child,
                    deadline: Instant::now() + Duration::from_secs(wall),
                }),
                Err(why) => {
                    s.fate = Some(Fate::Failed {
                        status: "failed",
                        site: "spawn",
                        cause: cause_line(&why),
                        exit: None,
                        outcome: None,
                        log_head: None,
                        content: None,
                    });
                    if stops.on_failure {
                        stop = Some(failed_one(s.name()));
                    }
                }
            }
        }
        if running.is_empty() && (pending.is_empty() || stop.is_some()) {
            break;
        }
        std::thread::sleep(POLL);
        if let Some(pump) = pump.as_mut() {
            if let Err(mut why) = pump() {
                for mut r in running.drain(..) {
                    // The coordinator's fault is the one returned; a child
                    // whose tree cannot be ended is named beside it.
                    if let Err(e) = r.end() {
                        return Err(format!(
                            "{why}; and slice {} could not be stopped: {e}",
                            slices[r.index].name()
                        ));
                    }
                    // No summary is written on this way out: what the end
                    // check of the stopped child's folder found is said
                    // beside the fault.
                    let rel = format!("slices/{}/run", slices[r.index].name());
                    let line = folder.stopped(&judge.out.join(&rel), &rel);
                    if !line.is_empty() {
                        why = format!("{why}; {}", line.trim_end());
                    }
                }
                return Err(why);
            }
        }
        let mut k = 0;
        while k < running.len() {
            let r = &mut running[k];
            let ended = r
                .child
                .try_wait()
                .map_err(|e| format!("cannot wait for a child: {e}"))?;
            let fate = match ended {
                // Finding H-04: what the child left running is ended and
                // checked gone before the slice is judged, so nothing writes
                // into its copy after the judge read it.
                Some(status) => Some(match r.end() {
                    Ok(e) => {
                        slices[r.index].strays = e.strays;
                        slices[r.index].folder = child_folder(folder, &slices[r.index].name());
                        judge.judge(&slices[r.index].name, status.code())
                    }
                    Err(why) => tree_failed(status.code(), &why),
                }),
                None if Instant::now() >= r.deadline => Some(match r.end() {
                    Ok(e) => {
                        slices[r.index].strays = e.strays;
                        slices[r.index].folder = child_folder(folder, &slices[r.index].name());
                        Fate::Failed {
                            status: "failed",
                            site: "child-wall",
                            cause: format!("stopped at the template's wall of {wall} s"),
                            exit: None,
                            outcome: None,
                            log_head: None,
                            content: None,
                        }
                    }
                    Err(why) => tree_failed(None, &why),
                }),
                None => None,
            };
            match fate {
                Some(f) => {
                    let failed = matches!(f, Fate::Failed { .. });
                    let r = running.swap_remove(k);
                    slices[r.index].fate = Some(f);
                    if failed && stops.on_failure && stop.is_none() {
                        stop = Some(failed_one(slices[r.index].name()));
                    }
                }
                None => k += 1,
            }
        }
        if let Some(why) = &stop {
            for mut r in running.drain(..) {
                let e = r
                    .end()
                    .map_err(|why| format!("cannot stop a child: {why}"))?;
                slices[r.index].strays = e.strays;
                slices[r.index].folder = child_folder(folder, &slices[r.index].name());
                slices[r.index].fate = Some(Fate::Failed {
                    status: "stopped",
                    site: "stopped",
                    cause: format!("stopped because {why}"),
                    exit: None,
                    outcome: None,
                    log_head: None,
                    content: None,
                });
            }
        }
    }
    if let Some(why) = &stop {
        for i in pending {
            slices[i].fate = Some(Fate::Failed {
                status: "not-started",
                site: "stopped",
                cause: format!("not started because {why}"),
                exit: None,
                outcome: None,
                log_head: None,
                content: None,
            });
        }
    }
    // Every child was ended with what it started. What a slice still left is
    // an orphan of this process, and none may outlive the dispatch's
    // judgement.
    om_jail::tree::sweep_orphans(om_jail::tree::END_BOUND)
        .map_err(|why| format!("the slices left processes that cannot be ended: {why}"))?;
    Ok(())
}

// ------------------------------------------------------------- the dispatch

/// What a dispatch command is asked.
struct Request {
    out: PathBuf,
    workspace: PathBuf,
    parallel: usize,
    stop_on_failure: bool,
    /// Ends the children once it is there; the dispatch still closes its
    /// record. Given by a coordinated plan ([`plan`]).
    cancel: Option<PathBuf>,
    repeat: bool,
    /// `--coord FILE` (packet COORD-3): the file's bytes and what they say.
    coord: Option<(Vec<u8>, DispatchCoord)>,
    /// `--prereg ID` (packet GOVERN-1): the governed claim, opened in OUT
    /// before any copy or child.
    govern: Option<crate::govern::Claim>,
}

/// What a dispatch starts from: a first attempt's inputs, or a verified
/// earlier attempt.
struct Start {
    attempt: u32,
    previous: Option<(Digest32, PathBuf)>,
    decomposition_bytes: Vec<u8>,
    template_bytes: Vec<u8>,
    scope: Scope,
    /// From the earlier attempt: each slice's fate there, and its approach.
    earlier: Vec<(Vec<u8>, Fate, Digest32)>,
    /// Packet TEAM-STEP: the finished team run it goes on from.
    again: Option<again::Again>,
}

/// Review finding HC-2 (2026-12-24). A dispatch, an arms run and a kit trial
/// write each task's text, the template, the copies of the workspace and
/// the children's output into OUT, and made it with the process's umask:
/// only each child's own run folder was closed, by the child. OUT is now
/// this account's own directory that no other account can enter
/// ([`om_private::keep_empty`]), made closed or closed before the
/// first write. A link at the name, another account's directory and a shared
/// (sticky) one are refused, and so is one that holds anything, before its
/// mode is touched and again once it is closed.
pub(crate) fn new_or_empty(out: &Path, what: &str) -> Result<(), String> {
    use om_private::NotKept;
    match om_private::keep_empty(out) {
        Ok(_) => Ok(()),
        Err(NotKept::Holds) => Err(format!(
            "{} already holds files; {what} writes to a new or empty directory",
            out.display()
        )),
        Err(NotKept::Refused(why)) => Err(why),
    }
}

/// Packet GOVERN-2: what the run template of a governed dispatch may not
/// give. A governed slice's finish is its handback, and its commands run in
/// the jail: a child that can write beside its copy can write what it is held
/// against, the base, the contracts and the other slices' work.
///
/// A `--shell-write` is refused when it names, holds or lies in OUT or the
/// live workspace, by the name given and by the one its links lead to.
fn governed_template(template: &Template, workspace: &Path, out: &Path) -> Result<(), String> {
    let args = &template.args;
    let gives = |flag: &str| args.iter().any(|a| a == flag);
    if gives("--verifier") {
        return Err(
            "the run template gives --verifier, and a governed slice's finish is checked by its handback: leave it out"
                .to_string(),
        );
    }
    if gives("--unjailed-shell") {
        return Err(
            "the run template gives --unjailed-shell, and a governed slice's shell runs in the jail: a child that can write beside its copy can write what it is held against"
                .to_string(),
        );
    }
    let kept: Vec<PathBuf> = [workspace, out].into_iter().flat_map(names_of).collect();
    for w in args.windows(2).filter(|w| w[0] == "--shell-write") {
        let given = names_of(Path::new(&w[1]));
        if given
            .iter()
            .any(|g| kept.iter().any(|k| g.starts_with(k) || k.starts_with(g)))
        {
            return Err(format!(
                "the run template gives --shell-write {}, which reaches the workspace or OUT: a governed child does not write what it is held against",
                w[1]
            ));
        }
    }
    Ok(())
}

/// `path` as an absolute name, and as the name its links lead to: of the
/// path itself, or of the nearest folder above it that exists.
fn names_of(path: &Path) -> Vec<PathBuf> {
    let name = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let real = name.ancestors().find_map(|above| {
        let real = fs::canonicalize(above).ok()?;
        let rest = name.strip_prefix(above).ok()?;
        Some(if rest.as_os_str().is_empty() {
            real
        } else {
            real.join(rest)
        })
    });
    std::iter::once(name).chain(real).collect()
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// The dispatch. `Ok(true)` when every slice succeeded and the merge was
/// written; `Ok(false)` when the record was written with a failure.
///
/// Review of the second round's fixes, finding H4-1: once OUT is taken,
/// every way out closes it and says what the end check found
/// ([`CommandFolder::to_the_end`]). A coordinator's fault, a child that
/// cannot be stopped and a record that cannot be written left OUT as the
/// children's commands had made it.
///
/// Packet AGG-1: then the whole dispatch's report is compiled
/// ([`crate::aggregate::at_close`]), slices and coordinator in one.
fn dispatch(req: &Request, start: Start) -> Result<(bool, String), String> {
    let result = CommandFolder::to_the_end("dispatch", |slot| dispatch_in(req, start, slot));
    crate::aggregate::at_close(&req.out, false, result)
}

/// [`dispatch`], with the slot its folder goes into as soon as OUT is
/// taken.
fn dispatch_in(
    req: &Request,
    start: Start,
    slot: &mut Option<CommandFolder>,
) -> Result<(bool, String), String> {
    let d = Decomposition::parse(&start.decomposition_bytes).map_err(|e| e.to_string())?;
    let template = parse_template(&start.template_bytes)?;
    // Packet GOVERN-2: without a claim there is no contract to answer.
    if req.govern.is_some() {
        governed_template(&template, &req.workspace, &req.out)?;
    }
    agree(&d, &template, req.coord.as_ref().map(|(_, dc)| dc))?;
    if let Some(again) = &start.again {
        again.outside(&req.out)?;
    }
    // The live workspace must be the decomposition's base, and the check
    // must pass, before anything is copied.
    let base = start.scope.manifest(&req.workspace)?;
    let code = tree_graph(&d, &base, Some(&req.workspace))?;
    let checked = check_tree(&d, &base, code.as_ref())?;
    // Packet GOVERN-2: every slice's contract is issued before anything is
    // written, and packet GOVERN-1's claim, which binds them with the frozen
    // predictions and the authors, is the first thing that is.
    let mut briefs: Vec<(String, String)> = Vec::new();
    let mut governing = match &req.govern {
        None => None,
        Some(claim) => Some(govern_slices(
            &req.workspace,
            claim,
            &d,
            &base,
            &start,
            &mut briefs,
        )?),
    };
    let claim = req
        .govern
        .as_ref()
        .zip(governing.as_ref())
        .map(|(claim, g)| {
            let mut claim = claim.clone();
            claim.contracts = g
                .issued
                .iter()
                .map(|(n, c)| (n.clone(), c.digest()))
                .collect();
            claim
        });
    // Fail forward: a slice that failed may not run again unchanged.
    let mut slices: Vec<SliceRun> = Vec::new();
    let mut names: Vec<&Vec<u8>> = d.slices.iter().map(|s| &s.name).collect();
    names.sort();
    for name in names {
        let resolved = checked
            .slice(name)
            .ok_or_else(|| "the dispatch check resolved no such slice".to_string())?
            .digest();
        let task = template
            .task(name)
            .ok_or_else(|| "the template gives no such task".to_string())?;
        let approach = template
            .approach(name)
            .ok_or_else(|| "the template gives no such task".to_string())?;
        let mut fate = None;
        if let Some((_, earlier, was)) = start.earlier.iter().find(|(n, _, _)| n == name) {
            let (prev_head, _) = start
                .previous
                .as_ref()
                .ok_or_else(|| "an earlier fate with no earlier attempt".to_string())?;
            match earlier {
                Fate::Ok {
                    submission,
                    changes,
                    ..
                }
                | Fate::Carried {
                    submission,
                    changes,
                    ..
                } => {
                    fate = Some(Fate::Carried {
                        from: *prev_head,
                        submission: *submission,
                        changes: *changes,
                    })
                }
                Fate::Failed { status, .. } if *status == "not-started" => {}
                Fate::Failed { .. } if *was == approach && !req.repeat => {
                    return Err(format!(
                        "slice {} would be retried with the approach it failed with in the attempt {prev_head} (approach {approach}): change its task or the template's settings, or pass --repeat-same-plan to say you are repeating the same thing",
                        String::from_utf8_lossy(name)
                    ));
                }
                Fate::Failed { .. } => {}
            }
        }
        let n = String::from_utf8_lossy(name).into_owned();
        let code = d.code.is_some();
        let mut args = child_args(&template.args, &start.scope, &n, code);
        // Packet COORD-3: the child is the agent of its slice's name on the
        // spool under OUT.
        if let Some((_, dc)) = &req.coord {
            args.extend(dc.child_args(&n, Path::new(DISPATCH_SPOOL)));
        }
        // Packet GOVERN-2: the child's finish is its handback.
        if governing.is_some() {
            args.extend([
                "--verifier".to_string(),
                HANDBACK.to_string(),
                "--contract".to_string(),
                format!("slices/{n}/contract.txt"),
                "--contract-base".to_string(),
                "base".to_string(),
                "--contract-brief".to_string(),
                format!("slices/{n}/brief.txt"),
            ]);
        }
        args.push(format!("slices/{n}/task.txt"));
        slices.push(SliceRun {
            name: name.clone(),
            resolved,
            task: sha256(task),
            approach,
            args,
            copy: None,
            fate,
            strays: 0,
            folder: String::new(),
        });
    }
    if slices.iter().all(|s| s.fate.is_some()) {
        return Err(
            "every slice already succeeded in the earlier attempt: nothing to retry".to_string(),
        );
    }

    // From here on files are written, into this account's own closed
    // directory (finding HC-2).
    new_or_empty(&req.out, "a dispatch")?;
    let out = fs::canonicalize(&req.out).map_err(|e| e.to_string())?;
    let kept = match slot {
        Some(kept) => kept,
        None => slot.insert(CommandFolder::taken(&out)?),
    };
    kept.lead = crate::shell::lead_of(&template.args)?;
    // Packet GOVERN-1: a governed dispatch records its frozen predictions,
    // its authors and (GOVERN-2) its contracts before anything else is
    // written or started.
    if let (Some(claim), Some(g)) = (&claim, &governing) {
        crate::govern::open_record(&out, claim, &g.issued)?;
    }
    // Second review, finding HV2-8: each child holds the credential the
    // template names, and each child's own warning goes to a file under
    // OUT. The dispatcher says it once, where the operator reads, and keeps
    // the children's line for its summary.
    let reach = crate::record_lines::children_s_reach(
        "dispatch",
        &crate::record_lines::Reach::of_template(&template.args),
    );
    write(
        &out.join("plan/decomposition.txt"),
        &start.decomposition_bytes,
    )?;
    write(&out.join("plan/base.manifest"), base.text().as_bytes())?;
    write(&out.join("plan/template.txt"), &start.template_bytes)?;
    if let Some((bytes, dc)) = &req.coord {
        write(&out.join(COORD_FILE), bytes)?;
        // Finding 4: the past runs of the envelope, kept beside the policy.
        if let Some(past) = &dc.past_runs {
            write(&out.join(PAST_RUNS_FILE), past)?;
        }
    }
    if let Some((_, path)) = &start.previous {
        // Packet DISPATCH-ID: relative to the directory that holds OUT, so
        // the attempts can be moved together.
        let rel = relative_from(out.parent().unwrap_or(&out), path);
        let mut line = rel.as_os_str().as_bytes().to_vec();
        line.push(b'\n');
        write(&out.join("previous.path"), &line)?;
    }
    copy_tree(&req.workspace, &base, &out.join("base"), &start.scope)?;
    for s in &slices {
        if s.fate.is_none() {
            let task = template.task(&s.name).unwrap_or_default();
            write(&out.join("slices").join(s.name()).join("task.txt"), task)?;
        }
    }
    if let Some(g) = governing.take() {
        for (n, brief) in &briefs {
            let dir = out.join("slices").join(n);
            write(&dir.join("brief.txt"), brief.as_bytes())?;
            if let Some((_, c)) = g.issued.iter().find(|(of, _)| of == n) {
                write(&dir.join("contract.txt"), c.render().as_bytes())?;
            }
        }
        // From here on the base is read from its proven copy.
        governing = Some(Governing {
            base: g.base.at(&out.join("base")),
            issued: g.issued,
        });
    }
    let program = std::env::current_exe()
        .and_then(fs::read)
        .map(|b| sha256(&b))
        .map_err(|e| format!("cannot read this program to take its digest: {e}"))?;
    let judge = Judge {
        out: &out,
        d: &d,
        base: &base,
        code: code.as_ref(),
        scope: &start.scope,
        govern: governing.as_ref(),
    };
    // Packet COORD-3: the coordinator over the slices that run here, on
    // the spool under OUT, pumped at every look at the children.
    let agents: Vec<Vec<u8>> = slices
        .iter()
        .filter(|s| s.fate.is_none())
        .map(|s| s.name.clone())
        .collect();
    if let Some(again) = &start.again {
        again.lay(&out, &judge, &mut slices)?;
    }
    // Second review, finding HV2-4: OUT was closed when the dispatch began,
    // and a child's command can open it meanwhile (`chmod 755` on its
    // path; a jail does not govern a mode). It is looked at again as soon
    // as the children ended, before the first write that follows, and the
    // answer is a line of the summary.
    //
    // What this process writes and reads under OUT from there on goes by
    // the way it holds when OUT's name is not safe to use, and the
    // coordinator's side goes by it from the start.
    let held = om_private::hold(&out)?.0;
    let side_of = held.way().unwrap_or_else(|| out.clone());
    let stops = Stops {
        on_failure: req.stop_on_failure,
        asked: req.cancel.as_deref(),
    };
    let (coord_body, (folder_line, unkept)) = match &req.coord {
        None => {
            run_children(
                &judge,
                &mut slices,
                req.parallel,
                stops,
                template.wall_seconds,
                None,
                kept,
            )?;
            (None, kept.at_the_end())
        }
        Some((bytes, dc)) => {
            let coord_err = |e: om_ir::OmError| format!("the coordinator: {e}");
            let store = DirStore::open(side_of.join(COORD_STORE)).map_err(coord_err)?;
            // A coordinator that goes on, or the store of a new one.
            let (stood, mut side) = match &start.again {
                Some(again) => {
                    let (c, side) = again
                        .coordinator(&side_of, dc.coordinator, &agents, store)
                        .map_err(coord_err)?;
                    (Ok(c), side)
                }
                None => {
                    let side = SpoolCoordinator::open(&side_of.join(DISPATCH_SPOOL), &agents);
                    (Err(store), side.map_err(coord_err)?)
                }
            };
            // Packet EDGE-4: the seat queue, for a policy with the seat on.
            if dc.coordinator.seat {
                side = side.with_seat().map_err(coord_err)?;
            }
            // Packet GOV-5: the Shadow regulator of a governed coordinator,
            // its log beside the chain.
            let mut regulator = if dc.governed {
                Some(ShadowRegulator::create(&side_of.join(COORD_DIR)).map_err(coord_err)?)
            } else {
                None
            };
            // Findings H-01/H-03: each entry is on disk before it is acted
            // on; `dispatch recover-coord OUT` finishes a coordinator that
            // died.
            // Finding 1: the coordinator's own model answers, when the
            // policy says so. Its port lives as long as the coordinator. A
            // run gone on from a turn has none (refused in again.rs).
            let mut answerer_port = match &dc.answerer_endpoint {
                Some(a) => Some(a.connect()?),
                None => None,
            };
            let model = match (&dc.answerer_endpoint, answerer_port.as_mut()) {
                (Some(a), Some(p)) => Some(ModelAnswerer::new(p, a.sampling(), dc.wait_ms)),
                _ => None,
            };
            let mut coordinator = match stood {
                Ok(coordinator) => coordinator,
                Err(store) => Coordinator::open_journaled(
                    dc.coordinator,
                    &agents,
                    store,
                    model,
                    &side_of.join(COORD_LOG),
                )
                .map_err(coord_err)?,
            };
            if let Some(r) = regulator.as_mut() {
                coordinator.govern(r).map_err(coord_err)?;
            }
            {
                let mut pump = || -> Result<(), String> {
                    coordinator.pump(&mut side).map(|_| ()).map_err(coord_err)
                };
                run_children(
                    &judge,
                    &mut slices,
                    req.parallel,
                    stops,
                    template.wall_seconds,
                    Some(&mut pump),
                    kept,
                )?;
            }
            let folder = kept.at_the_end();
            // What the last children sealed after the last look.
            coordinator.pump_rest(&mut side).map_err(coord_err)?;
            let closed = coordinator.close().map_err(coord_err)?;
            // The journal is the chain's log file: every entry, `Close`
            // last, is on disk.
            let head = closed.log.head();
            write(&side_of.join(COORD_HEAD), format!("{head}\n").as_bytes())?;
            let mut body = format!(
                "kind coordinator\nfile {}\npolicy {}\n",
                sha256(bytes),
                sha256(&dc.coordinator.encode().map_err(coord_err)?)
            );
            for a in &agents {
                body.push_str(&format!("agent {}\n", String::from_utf8_lossy(a)));
            }
            body.push_str(&format!(
                "head {head}\nentries {}\nsent {}\ntook {}\nfaults {}\n",
                closed.log.len(),
                closed.sent,
                closed.took,
                closed.faults.len()
            ));
            if dc.governed {
                let kinds: Vec<_> = closed
                    .log
                    .entries()
                    .iter()
                    .map(|e| &e.body().kind)
                    .collect();
                let g =
                    verify_coord_governed(&side_of.join(COORD_DIR), &kinds).map_err(coord_err)?;
                body.push_str(&format!("governed {} {}\n", g.verdicts, g.moved));
            }
            (Some((body, closed.faults)), folder)
        }
    };

    let out = kept.way()?;

    // The merge, only when every slice succeeded.
    let failed: Vec<String> = slices
        .iter()
        .filter(|s| matches!(s.fate, Some(Fate::Failed { .. }) | None))
        .map(SliceRun::name)
        .collect();
    let merge_body = if !failed.is_empty() {
        format!(
            "kind merge\nstatus not-run\ncause slices failed: {}\n",
            failed.join(" ")
        )
    } else {
        let live = start.scope.manifest(&req.workspace)?;
        if live.digest() != base.digest() {
            format!(
                "kind merge\nstatus refused\ncause the base workspace changed after the copy: its manifest is {}, the base's {}\nbase-at-merge {}\n",
                live.digest(),
                base.digest(),
                live.digest()
            )
        } else {
            let mut subs = Vec::new();
            for s in &slices {
                subs.push(submission_of(
                    &out,
                    start.previous.as_ref().map(|p| p.1.as_path()),
                    s,
                    &start.scope,
                )?);
            }
            let trees: Vec<TreeSubmission> = subs
                .iter()
                .map(|(name, m, dir)| TreeSubmission {
                    slice: name.clone(),
                    manifest: m.clone(),
                    dir: Some(dir.clone()),
                })
                .collect();
            match merge_trees(&d, &base, Some(&out.join("base")), code.as_ref(), &trees) {
                Ok(merged) => {
                    let mut sources: Vec<(&Manifest, PathBuf)> = vec![(&base, out.join("base"))];
                    for (_, m, dir) in &subs {
                        sources.push((m, dir.clone()));
                    }
                    let tree = write_merged(&merged, &sources, &out.join("merged"), &start.scope)?;
                    let text = merged.text();
                    let seams = merged.seams_text();
                    write(
                        &out.join("merge.txt"),
                        format!("{text}== merged manifest\n{}", merged.manifest.text()).as_bytes(),
                    )?;
                    write(&out.join("seams.txt"), seams.as_bytes())?;
                    format!(
                        "kind merge\nstatus merged\nbase-at-merge {}\nmerged {}\ntext {}\nseams {}\ntree {tree}\n",
                        live.digest(),
                        merged.manifest.digest(),
                        sha256(text.as_bytes()),
                        sha256(seams.as_bytes())
                    )
                }
                Err(why) => format!(
                    "kind merge\nstatus refused\ncause {}\nbase-at-merge {}\n",
                    cause_line(&why),
                    live.digest()
                ),
            }
        }
    };
    let facts = PlanFacts {
        attempt: start.attempt,
        previous: start.previous.as_ref().map(|p| p.0),
        decomposition: d.digest(),
        base: base.digest(),
        scope: &start.scope,
        template: sha256(&start.template_bytes),
        wall: template.wall_seconds,
        program,
        code: code.as_ref().map(|c| c.graph_digest()),
        repeat: req.repeat,
        coord: req.coord.as_ref().map(|(bytes, _)| sha256(bytes)),
        from: start.again.as_ref().map(again::Again::digest),
    };
    let mut bodies = vec![plan_body(&facts, &slices)];
    bodies.extend(slices.iter().map(SliceRun::body));
    if let Some((body, _)) = &coord_body {
        bodies.push(body.clone());
    }
    bodies.push(merge_body.clone());
    let (text, head) = record_text_of(coord_body.is_some(), &bodies);
    write(&out.join("dispatch.record"), text.as_bytes())?;
    write(&out.join("dispatch.head"), format!("{head}\n").as_bytes())?;
    let mut summary = format!(
        "dispatch attempt {} head {head}\nparallel {}\nstop-on-failure {}\n",
        start.attempt,
        req.parallel,
        if req.stop_on_failure { "yes" } else { "no" }
    );
    if let Some(again) = &start.again {
        for line in again.summary().lines() {
            summary.push_str(&format!("from {line}\n"));
        }
    }
    for s in &slices {
        let line = match &s.fate {
            Some(Fate::Ok { log_head, .. }) => format!("ok log_head={log_head}"),
            Some(Fate::Carried { from, .. }) => format!("carried from={from}"),
            Some(Fate::Failed {
                status,
                site,
                cause,
                ..
            }) => format!("{status} at={site} cause={cause}"),
            None => "not-started".to_string(),
        };
        let strays = if s.strays > 0 {
            format!(" strays-ended={}", s.strays)
        } else {
            String::new()
        };
        summary.push_str(&format!("slice {}: {line}{strays}\n", s.name()));
        summary.push_str(&s.folder);
    }
    if let Some((body, faults)) = &coord_body {
        summary.push_str(&format!(
            "coordinator: {}\n",
            body.lines()
                .filter(|l| !l.starts_with("kind ") && !l.starts_with("agent "))
                .collect::<Vec<_>>()
                .join(" ")
        ));
        for f in faults {
            summary.push_str(&format!("coordinator fault: {}\n", cause_line(f)));
        }
    }
    let merged = merge_body.contains("status merged");
    summary.push_str(&format!(
        "merge: {}\n",
        merge_body
            .lines()
            .filter(|l| !l.starts_with("kind "))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    // Packet GOVERN-1: the dispatch's head and outcome close the claim, and
    // packet GOVERN-2's answers and open points with them. A dispatch whose
    // folder stood open to other accounts is an error below, and its claim
    // stays open: `govern verify` says so.
    if let (Some(claim), None) = (&claim, &unkept) {
        summary.push_str(
            &crate::govern::record_dispatched(&out, claim)
                .map_err(|e| format!("the governed record: {e}"))?,
        );
    }
    // Findings HV2-8 and HV2-4: who can read the children's credential, and
    // what the end check of OUT found. Both are empty for a dispatch that
    // names no credential and whose folder stood closed, so its summary is
    // byte for byte the one of before. Finding H4-1: the lines kept when
    // OUT was closed before a child stand before the end check's line.
    summary.push_str(&reach);
    summary.push_str(&folder_line);
    write(&out.join("dispatch.txt"), summary.as_bytes())?;
    kept.recorded();
    if let Some(unkept) = unkept {
        return Err(unkept.error("the dispatch's folder", "dispatch.txt"));
    }
    Ok((merged && failed.is_empty(), summary))
}

/// The contracts of a governed dispatch (packet GOVERN-2), and the brief of
/// every slice that runs here. A slice's named symbols are what is to change;
/// one of whole files names none yet. A slice that failed before answers for
/// that run too; one that is carried brings the contract it was issued.
fn govern_slices(
    workspace: &Path,
    claim: &crate::govern::Claim,
    d: &Decomposition,
    base: &Manifest,
    start: &Start,
    briefs: &mut Vec<(String, String)>,
) -> Result<Governing, String> {
    let tree = HeldTree::open(workspace, base.clone())?;
    let mut issued = Vec::new();
    for s in &d.slices {
        let n = String::from_utf8_lossy(&s.name).into_owned();
        let at = |why: String| format!("slice {n}: {why}");
        let earlier = start.earlier.iter().find(|(name, _, _)| *name == s.name);
        let prev = start.previous.as_ref().map(|p| p.1.as_path());
        let mut nodes = Vec::new();
        let mut text = String::new();
        match (earlier, prev) {
            (Some((_, Fate::Ok { .. } | Fate::Carried { .. }, _)), Some(prev)) => {
                let c = crate::govern::issued_before(prev, claim, &n).map_err(at)?;
                issued.push((n, c));
                continue;
            }
            (Some((_, Fate::Failed { status, cause, .. }, _)), Some(prev))
                if *status != "not-started" =>
            {
                nodes.push(format!("attempt:{}:{n}", start.attempt - 1));
                let (more, report) = before(&prev.join("slices").join(&n).join("run"));
                nodes.extend(more);
                text = format!(
                    "attempt:{}:{n} failed. {cause}\n\n{report}",
                    start.attempt - 1
                );
            }
            _ => {}
        }
        let mut touched = Vec::new();
        for rule in &s.interior_symbols {
            let utf8 = |b: &[u8]| {
                String::from_utf8(b.to_vec())
                    .map_err(|_| at("a symbol rule is not UTF-8".to_string()))
            };
            touched.push((utf8(&rule.path)?, utf8(&rule.name)?));
        }
        let predictions = &claim.governed.predictions;
        let ask = ask_for(
            &n,
            &claim.id,
            &hex(&base.commit),
            touched,
            predictions,
            nodes,
        );
        let c = issue(tree.code(), &ask).map_err(at)?;
        c.issued_text().map_err(|e| at(e.to_string()))?;
        briefs.push((
            n.clone(),
            brief(
                &c,
                tree.no_graph(),
                &claim.id,
                &claim.governed.design,
                predictions,
                &text,
            ),
        ));
        issued.push((n, c));
    }
    issued.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(Governing { base: tree, issued })
}

/// A succeeded slice's submitted manifest and tree: its own copy when it
/// ran here, else the earlier attempt's (followed back through each
/// attempt's `previous.path`).
fn submission_of(
    out: &Path,
    previous: Option<&Path>,
    s: &SliceRun,
    scope: &Scope,
) -> Result<(Vec<u8>, Manifest, PathBuf), String> {
    match &s.fate {
        Some(Fate::Ok { submission, .. }) => {
            let dir = out.join("slices").join(s.name()).join("run").join("work");
            let m = scope.manifest(&dir)?;
            if m.digest() != *submission {
                return Err(format!(
                    "slice {}: the submitted tree is not the recorded submission",
                    s.name()
                ));
            }
            Ok((s.name.clone(), m, dir))
        }
        Some(Fate::Carried { submission, .. }) => {
            let prev = previous
                .ok_or_else(|| format!("slice {}: carried with no earlier attempt", s.name()))?;
            carried_tree(prev, &s.name, *submission)
        }
        Some(Fate::Failed { .. }) | None => Err(format!("slice {} did not succeed", s.name())),
    }
}

/// The tree of slice `name` in the attempt at `dir` (or one before it)
/// whose submission is `submission`.
fn carried_tree(
    dir: &Path,
    name: &[u8],
    submission: Digest32,
) -> Result<(Vec<u8>, Manifest, PathBuf), String> {
    let (bodies, _) = parse_record(
        &read_record(&dir.join("dispatch.record"))
            .map_err(|e| format!("cannot read the earlier attempt's record: {e}"))?,
    )?;
    let plan = Body::parse(&bodies[0]);
    let scope = Scope::from_body(&plan)?;
    for body in &bodies[1..] {
        let b = Body::parse(body);
        if b.get("kind")? != "slice" || b.get("name")?.as_bytes() != name {
            continue;
        }
        let status = b.get("status")?;
        if !matches!(status, "ok" | "carried") {
            return Err(format!(
                "slice {}: carried from an attempt where it is {status}",
                String::from_utf8_lossy(name)
            ));
        }
        if b.digest("submission")? != submission {
            return Err(format!(
                "slice {}: the earlier attempt holds another submission",
                String::from_utf8_lossy(name)
            ));
        }
        return match status {
            "ok" => {
                let tree = dir
                    .join("slices")
                    .join(String::from_utf8_lossy(name).as_ref())
                    .join("run")
                    .join("work");
                let m = scope.manifest(&tree)?;
                if m.digest() != submission {
                    return Err(format!(
                        "slice {}: the submitted tree is not the recorded submission",
                        String::from_utf8_lossy(name)
                    ));
                }
                Ok((name.to_vec(), m, tree))
            }
            _ => carried_tree(&previous_dir(dir)?, name, submission),
        };
    }
    Err(format!(
        "slice {}: the earlier attempt holds no such slice",
        String::from_utf8_lossy(name)
    ))
}

/// The path of `target` as seen from the directory `from` (both absolute
/// and resolved): one `..` for each component of `from` past what the two
/// share, then the rest of `target`; `.` when they are the same directory.
fn relative_from(from: &Path, target: &Path) -> PathBuf {
    let a: Vec<_> = from.components().collect();
    let b: Vec<_> = target.components().collect();
    let shared = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let mut out = PathBuf::new();
    for _ in shared..a.len() {
        out.push("..");
    }
    for part in &b[shared..] {
        out.push(part);
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

/// The earlier attempt of the attempt at `dir`: its `previous.path`, a
/// path relative to the directory that holds `dir` (record version 2).
fn previous_dir(dir: &Path) -> Result<PathBuf, String> {
    let bytes = read_record(&dir.join("previous.path")).map_err(|e| {
        format!(
            "the attempt at {} names an earlier attempt and has no previous.path: {e}",
            dir.display()
        )
    })?;
    let text = bytes.strip_suffix(b"\n").unwrap_or(&bytes);
    if text.is_empty() {
        return Err(format!(
            "the previous.path of the attempt at {} is empty",
            dir.display()
        ));
    }
    let rel = Path::new(std::ffi::OsStr::from_bytes(text));
    if rel.is_absolute() {
        return Err(format!(
            "the previous.path of the attempt at {} is absolute; a version 2 attempt names the earlier one relative to the directory that holds it",
            dir.display()
        ));
    }
    let here =
        fs::canonicalize(dir).map_err(|e| format!("cannot resolve {}: {e}", dir.display()))?;
    Ok(here.parent().unwrap_or(&here).join(rel))
}

// ------------------------------------------------------------------- verify

/// What `verify` found.
pub struct Verified {
    pub head: Digest32,
    pub attempt: u32,
    pub slices: Vec<(String, String)>,
    pub merge: String,
    /// Packet COORD-3: the coordinator's head and what its replay counted,
    /// for a coordinated dispatch.
    pub coordinator: Option<String>,
    /// Each slice that succeeded: its name, its submitted manifest and the
    /// tree it is of, here or in an earlier attempt (packet GOVERN-2).
    pub trees: Vec<(String, Manifest, PathBuf)>,
}

/// Proves a dispatch directory again (the module docs). Every refusal
/// names the slice or the file.
pub fn verify(dir: &Path) -> Result<Verified, String> {
    verify_attempt(dir, None)
}

/// `verify` of an attempt that must be numbered `want` when given: an
/// earlier attempt is the one before, so the walk through `previous.path`
/// ends, even when a `previous.path` leads back to a later attempt or to
/// itself.
fn verify_attempt(dir: &Path, want: Option<u32>) -> Result<Verified, String> {
    let text = read_record(&dir.join("dispatch.record"))
        .map_err(|e| format!("cannot read dispatch.record: {e}"))?;
    let (coordinated, bodies, head) = parse_record_of(&text)?;
    let head_text = read_record_text(&dir.join("dispatch.head"))
        .map_err(|e| format!("cannot read dispatch.head: {e}"))?;
    if digest_from_hex(head_text.trim()) != Some(head) {
        return Err(format!(
            "the record's head {head} is not the one dispatch.head holds"
        ));
    }
    let plan = Body::parse(&bodies[0]);
    if plan.get("kind")? != "plan" {
        return Err("the record's first entry is not the plan".to_string());
    }
    let scope = Scope::from_body(&plan)?;
    let attempt = decimal(plan.get("attempt")?.as_bytes())
        .ok_or_else(|| "the plan's attempt is not a number".to_string())? as u32;
    if let Some(want) = want {
        if attempt != want {
            return Err(format!(
                "the attempt at {} is attempt {attempt}, not the attempt {want} before the one that names it",
                dir.display()
            ));
        }
    }
    // The plan files.
    let d_bytes = read_record(&dir.join("plan/decomposition.txt"))
        .map_err(|e| format!("cannot read plan/decomposition.txt: {e}"))?;
    let d = Decomposition::parse(&d_bytes).map_err(|e| e.to_string())?;
    if d.digest() != plan.digest("decomposition")? {
        return Err("plan/decomposition.txt is not the plan's decomposition".to_string());
    }
    let base = Manifest::parse(
        &read_record(&dir.join("plan/base.manifest"))
            .map_err(|e| format!("cannot read plan/base.manifest: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    if base.digest() != plan.digest("base")? {
        return Err("plan/base.manifest is not the plan's base".to_string());
    }
    let t_bytes = read_record(&dir.join("plan/template.txt"))
        .map_err(|e| format!("cannot read plan/template.txt: {e}"))?;
    if sha256(&t_bytes) != plan.digest("template")? {
        return Err("plan/template.txt is not the plan's template".to_string());
    }
    if scope.manifest(&dir.join("base"))?.digest() != base.digest() {
        return Err("the base copy is not the plan's base".to_string());
    }
    let code = tree_graph(&d, &base, Some(&dir.join("base")))?;
    let names: Vec<&[u8]> = d.slices.iter().map(|s| s.name.as_slice()).collect();
    again::check(dir, &bodies, &names)?;
    let previous = match plan.get("previous")? {
        "none" => None,
        p => {
            let want = digest_from_hex(p)
                .ok_or_else(|| "the plan's previous is not a digest".to_string())?;
            let before = attempt
                .checked_sub(1)
                .filter(|n| *n >= 1)
                .ok_or_else(|| "attempt 1 names an earlier attempt".to_string())?;
            let prev = previous_dir(dir)?;
            let earlier = verify_attempt(&prev, Some(before))
                .map_err(|e| format!("the earlier attempt does not verify: {e}"))?;
            if earlier.head != want {
                return Err(format!(
                    "previous.path leads to the attempt {}, not the {want} the plan names",
                    earlier.head
                ));
            }
            Some(prev)
        }
    };
    let last = bodies.len() - 1;
    // Packet COORD-3: a version 3 record names its policy file in the plan
    // and holds the coordinator's entry just before the merge; version 2
    // has neither.
    let coord_digest = match (coordinated, plan.all("coord").as_slice()) {
        (false, []) => None,
        (true, [c]) => {
            Some(digest_from_hex(c).ok_or_else(|| "the plan's coord is not a digest".to_string())?)
        }
        (false, _) => {
            return Err("a version 2 record whose plan names a coordinator policy".to_string())
        }
        (true, _) => {
            return Err(
                "a version 3 record whose plan names no coordinator policy, or two".to_string(),
            )
        }
    };
    let slices_end = last.saturating_sub(usize::from(coordinated));
    if slices_end < 2 {
        return Err("the record holds no slice entry".to_string());
    }
    let mut report = Vec::new();
    let mut subs: Vec<(Vec<u8>, Manifest, PathBuf)> = Vec::new();
    let mut loop_heads: Vec<(String, Digest32)> = Vec::new();
    for body in &bodies[1..slices_end] {
        let b = Body::parse(body);
        if b.get("kind")? != "slice" {
            return Err("an entry between the plan and the merge is not a slice".to_string());
        }
        let name = b.get("name")?.to_string();
        let at = |why: String| format!("slice {name}: {why}");
        let status = b.get("status")?.to_string();
        match status.as_str() {
            "ok" => {
                let run = dir.join("slices").join(&name).join("run");
                if !run.is_dir() {
                    return Err(at("the child's run directory is missing".to_string()));
                }
                let held = read_record_text(&run.join("loop.head"))
                    .map_err(|e| at(format!("cannot read loop.head: {e}")))?;
                let head = digest_from_hex(held.trim())
                    .ok_or_else(|| at("the child's loop.head is not a digest".to_string()))?;
                let log = LoopLog::read_verified(&run.join("loop.log"), head)
                    .map_err(|e| at(format!("the child's record does not verify: {e}")))?;
                let plan_bytes = read_record(&run.join("plan.bin"))
                    .map_err(|e| at(format!("cannot read plan.bin: {e}")))?;
                if sha256(&plan_bytes) != b.digest("plan").map_err(at)? {
                    return Err(at(
                        "the child's plan.bin is not the recorded plan".to_string()
                    ));
                }
                let child_plan = LoopPlan::decode(&plan_bytes)
                    .map_err(|e| at(format!("the child's plan does not decode: {e}")))?;
                let store = DirStore::open_recorded(run.join("store"))
                    .map_err(|e| at(format!("cannot open the child's store: {e}")))?;
                // `replay_loop` returns only a run whose log equals `log`
                // (it refuses at the first difference), so its head is
                // `head` and needs no second comparison.
                replay_loop(&child_plan, &log, &store)
                    .map_err(|e| at(format!("the child's run does not replay: {e}")))?;
                if run_content(&log) != b.digest("run-content").map_err(at)? {
                    return Err(at(
                        "the child's run is not the recorded run (its content differs)".to_string(),
                    ));
                }
                let work = run.join("work");
                let m = scope.manifest(&work).map_err(at)?;
                if m.digest() != b.digest("submission").map_err(at)? {
                    return Err(at(
                        "the submitted tree is not the recorded submission".to_string()
                    ));
                }
                let (_, set) =
                    submit_tree(&d, &base, code.as_ref(), name.as_bytes(), &m, Some(&work))
                        .map_err(at)?;
                if sha256(set.text().as_bytes()) != b.digest("changes").map_err(at)? {
                    return Err(at("the change set is not the recorded one".to_string()));
                }
                subs.push((name.as_bytes().to_vec(), m, work));
                loop_heads.push((name.clone(), head));
                report.push((name, format!("ok, replayed to {head}")));
            }
            "carried" => {
                let prev = previous
                    .as_ref()
                    .ok_or_else(|| at("carried with no earlier attempt".to_string()))?;
                let submission = b.digest("submission").map_err(at)?;
                let found = carried_tree(prev, name.as_bytes(), submission).map_err(at)?;
                subs.push(found);
                report.push((name, format!("carried, submission {submission}")));
            }
            other => {
                report.push((name, other.to_string()));
            }
        }
    }
    let coordinator = match coord_digest {
        None => None,
        Some(file) => Some(verify_coordinator(
            dir,
            &Body::parse(&bodies[slices_end]),
            file,
            &loop_heads,
        )?),
    };
    let merge = Body::parse(&bodies[last]);
    if merge.get("kind")? != "merge" {
        return Err("the record's last entry is not the merge".to_string());
    }
    let merge_status = merge.get("status")?.to_string();
    if merge_status == "merged" {
        if subs.len() + 1 != slices_end {
            return Err("the merge is recorded although a slice did not succeed".to_string());
        }
        let trees: Vec<TreeSubmission> = subs
            .iter()
            .map(|(n, m, dir)| TreeSubmission {
                slice: n.clone(),
                manifest: m.clone(),
                dir: Some(dir.clone()),
            })
            .collect();
        let merged = merge_trees(&d, &base, Some(&dir.join("base")), code.as_ref(), &trees)?;
        if merged.manifest.digest() != merge.digest("merged")? {
            return Err("the merge made again is not the recorded merge".to_string());
        }
        if sha256(merged.text().as_bytes()) != merge.digest("text")? {
            return Err("the merge text made again is not the recorded one".to_string());
        }
        if sha256(merged.seams_text().as_bytes()) != merge.digest("seams")? {
            return Err("the seams made again are not the recorded ones".to_string());
        }
        let written = scope.manifest(&dir.join("merged"))?;
        if written.digest() != merge.digest("tree")? || written.digest() != merged.manifest.digest()
        {
            return Err(format!(
                "the merged tree is not the recorded merge: its manifest is {}",
                written.digest()
            ));
        }
    }
    // One entry for each slice, none missing and none twice, and the plan
    // lists the same: every slice of a dispatch is recorded, started or not.
    let mut all = names.clone();
    all.sort_unstable();
    let listed = plan.all("slice");
    let listed = listed.iter().map(|l| l.split(' ').next().unwrap_or(l));
    let entered = report.iter().map(|(n, _)| n.as_bytes());
    let listed = listed.map(str::as_bytes);
    if !entered.eq(all.iter().copied()) || !listed.eq(all.iter().copied()) {
        return Err("the record does not hold one entry for each slice of its plan".to_string());
    }
    Ok(Verified {
        head,
        attempt,
        slices: report,
        merge: merge_status,
        coordinator,
        trees: subs
            .into_iter()
            .map(|(n, m, dir)| (String::from_utf8_lossy(&n).into_owned(), m, dir))
            .collect(),
    })
}

/// Packet COORD-3: proves a coordinated dispatch's coordinator again. The
/// policy file is the plan's; the coordinator's chain verifies against the
/// head its entry names; each agent's tap reads back as a verified chain
/// and, for a slice that succeeded, is the child's own `loop.log`; and
/// `replay_coordinator` rebuilds every decision from the policy, the
/// coordinator's store and the taps, with the counts the entry records.
fn verify_coordinator(
    dir: &Path,
    entry: &Body,
    file: Digest32,
    loop_heads: &[(String, Digest32)],
) -> Result<String, String> {
    let at = |why: String| format!("the coordinator: {why}");
    if entry.get("kind")? != "coordinator" {
        return Err(
            "the entry before the merge of a version 3 record is not the coordinator".to_string(),
        );
    }
    let bytes = read_record(&dir.join(COORD_FILE))
        .map_err(|e| at(format!("cannot read {COORD_FILE}: {e}")))?;
    if sha256(&bytes) != file || entry.digest("file").map_err(at)? != file {
        return Err(at(format!("{COORD_FILE} is not the plan's policy file")));
    }
    let mut dc = parse_dispatch_coord(&bytes).map_err(at)?;
    if dc.needs_past_runs() {
        dc.bind_past_runs(coord_sources::read_kept(dir).map_err(at)?)
            .map_err(at)?;
    }
    let encoded = dc.coordinator.encode().map_err(|e| at(e.to_string()))?;
    if sha256(&encoded) != entry.digest("policy").map_err(at)? {
        return Err(at(
            "the policy file's policy is not the recorded one".to_string()
        ));
    }
    let head = entry.digest("head").map_err(at)?;
    let held = read_record_text(&dir.join(COORD_HEAD))
        .map_err(|e| at(format!("cannot read {COORD_HEAD}: {e}")))?;
    if digest_from_hex(held.trim()) != Some(head) {
        return Err(at(format!("{COORD_HEAD} is not the recorded head {head}")));
    }
    let log = CoordLog::read_verified(&dir.join(COORD_LOG), head)
        .map_err(|e| at(format!("{COORD_LOG} does not verify: {e}")))?;
    let store = DirStore::open_recorded(dir.join(COORD_STORE))
        .map_err(|e| at(format!("cannot open {COORD_STORE}: {e}")))?;
    let spool = dir.join(DISPATCH_SPOOL);
    let mut taps: Vec<(Vec<u8>, LoopLog)> = Vec::new();
    let mut lost = String::new();
    for agent in entry.all("agent") {
        let tap = read_recorded_tap(&spool, agent.as_bytes(), &log)
            .map_err(|e| at(format!("agent {agent}: {e}")))?;
        if tap.left_over > 0 {
            lost.push_str(&format!(
                ", agent {agent} has {} bytes in its tap that were never read",
                tap.left_over
            ));
        }
        let why = log.lost(agent.as_bytes());
        let lh = loop_heads.iter().find(|(n, _)| n == agent);
        if let (Some(t), Some((_, h))) = (&tap.chain, lh) {
            let own = dir.join("slices").join(agent).join("run/loop.log");
            let same = log.as_its_own(agent.as_bytes(), t, *h, || LoopLog::read_verified(&own, *h));
            if !same.map_err(|e| at(e.to_string()))? {
                return Err(at(format!(
                    "agent {agent}: its tap ends at {}, and its run's log, which ends at {h}, \
                     does not go that way",
                    t.head()
                )));
            }
        }
        // An agent may outlive the coordinator that watched it, and end well.
        let short = lh.is_some_and(|(_, h)| tap.chain.as_ref().map(LoopLog::head) != Some(*h));
        if let Some(why) = why {
            lost.push_str(&format!(", agent {agent} not watched to its end: {why}"));
        } else if short {
            lost.push_str(&format!(
                ", agent {agent} ran on after its coordinator's last look"
            ));
        }
        if let Some(t) = tap.chain {
            taps.push((agent.as_bytes().to_vec(), t));
        }
    }
    let chains: Vec<(&[u8], &LoopLog)> = taps.iter().map(|(a, l)| (a.as_slice(), l)).collect();
    let replayed = replay_coordinator(&log, &dc.coordinator, &store, &chains)
        .map_err(|e| at(format!("its chain does not replay: {e}")))?;
    if !replayed.closed {
        return Err(at(format!(
            "its chain stops before its close (entries={})",
            replayed.entries
        )));
    }
    for (key, value) in [
        ("entries", replayed.entries as u64),
        ("sent", u64::from(replayed.sent)),
        ("took", u64::from(replayed.took)),
    ] {
        let recorded = decimal(entry.get(key)?.as_bytes());
        if recorded != Some(value) {
            return Err(at(format!(
                "the replay counts {key} {value}, the record {}",
                entry.get(key)?
            )));
        }
    }
    let mut said = format!(
        "replayed to {head}, entries {}, sent {}, took {}",
        replayed.entries, replayed.sent, replayed.took
    );
    said.push_str(&lost);
    if dc.governed {
        let kinds: Vec<_> = log.entries().iter().map(|e| &e.body().kind).collect();
        let g = verify_coord_governed(&dir.join(COORD_DIR), &kinds)
            .map_err(|e| at(format!("its regulator log: {e}")))?;
        let recorded = entry.get("governed")?;
        if recorded != format!("{} {}", g.verdicts, g.moved) {
            return Err(at(format!(
                "the regulator log holds {} verdicts, {} moved; the record says {recorded}",
                g.verdicts, g.moved
            )));
        }
        said.push_str(&format!(
            ", governed {} verdicts, {} would have waited",
            g.verdicts, g.moved
        ));
    }
    Ok(said)
}

// ------------------------------------------------------------------ command

fn usage(why: &str) -> ExitCode {
    eprintln!("om-loop dispatch: {why}");
    eprintln!(
        "usage: om-loop dispatch --workspace DIR --workspace-commit HEX [--workspace-exclude PATH...] \
         [--workspace-exclude-name NAME...] [--workspace-no-default-excludes] --decomposition FILE \
         --template FILE --out OUT [--parallel N] [--stop-on-failure] [--coord FILE [--past-runs FILE]]\n       \
         om-loop dispatch --retry-failed PREV --workspace DIR --out OUT [--template FILE] [--parallel N] \
         [--stop-on-failure] [--repeat-same-plan] [--coord FILE [--past-runs FILE]]\n       \
         om-loop dispatch --from PREV --from-agent NAME --from-turn N --workspace DIR --out OUT \
         [--parallel N] [--stop-on-failure]\n       \
         om-loop dispatch verify OUT\n       \
         om-loop dispatch recover-coord OUT"
    );
    ExitCode::from(2)
}

/// The earlier attempt's facts for `--retry-failed`.
fn earlier(prev: &Path) -> Result<Start, String> {
    let verified = verify(prev)
        .map_err(|e| format!("--retry-failed: {} does not verify: {e}", prev.display()))?;
    let (bodies, _) = parse_record(&read_what(&prev.join("dispatch.record"), "record")?)?;
    let plan = Body::parse(&bodies[0]);
    let scope = Scope::from_body(&plan)?;
    let mut approaches: Vec<(String, Digest32)> = Vec::new();
    for line in plan.all("slice") {
        let parts: Vec<&str> = line.split(' ').collect();
        let [name, _, _, approach, _] = parts.as_slice() else {
            return Err(format!(
                "the earlier plan's slice line {line:?} is malformed"
            ));
        };
        let a = digest_from_hex(approach)
            .ok_or_else(|| format!("the earlier plan's slice line {line:?} is malformed"))?;
        approaches.push((name.to_string(), a));
    }
    let mut fates = Vec::new();
    for body in &bodies[1..] {
        let b = Body::parse(body);
        // Packet COORD-3: a coordinated attempt's coordinator entry is not a
        // slice.
        if b.get("kind")? != "slice" {
            continue;
        }
        let name = b.get("name")?.to_string();
        let fate = match b.get("status")? {
            "ok" => Fate::Ok {
                exit: 0,
                outcome: "Finished".to_string(),
                log_head: b.digest("run-content")?,
                content: b.digest("run-content")?,
                plan: b.digest("plan")?,
                submission: b.digest("submission")?,
                changes: b.digest("changes")?,
            },
            "carried" => Fate::Carried {
                from: b.digest("from")?,
                submission: b.digest("submission")?,
                changes: b.digest("changes")?,
            },
            "not-started" => Fate::Failed {
                status: "not-started",
                site: "stopped",
                cause: String::new(),
                exit: None,
                outcome: None,
                log_head: None,
                content: None,
            },
            _ => Fate::Failed {
                status: "failed",
                site: "",
                // Packet GOVERN-2: what the next attempt is told of it.
                cause: format!("At {}: {}", b.get("failed-at")?, b.get("cause")?),
                exit: None,
                outcome: None,
                log_head: None,
                content: None,
            },
        };
        let approach = approaches
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, a)| *a)
            .ok_or_else(|| format!("the earlier plan lists no slice {name}"))?;
        fates.push((name.into_bytes(), fate, approach));
    }
    let prev_canon = fs::canonicalize(prev).map_err(|e| e.to_string())?;
    Ok(Start {
        attempt: verified.attempt + 1,
        previous: Some((verified.head, prev_canon)),
        decomposition_bytes: read_what(&prev.join("plan/decomposition.txt"), "decomposition")?,
        template_bytes: read_what(&prev.join("plan/template.txt"), "template")?,
        scope,
        earlier: fates,
        again: None,
    })
}

/// `om-loop dispatch recover-coord OUT` (findings H-01 and H-03): the
/// coordinator of a dispatch whose dispatcher died, finished from what is on
/// disk. Its journal (`coord/coord.log`, a torn last frame cut off and kept
/// beside it; refused while a live coordinator holds it), its
/// store and the agents' taps rebuild every decision; the operation the dead
/// process began runs to its end; every persisted message whose place in
/// its agent's down queue is empty is written there, none twice; the chain
/// is closed and its head written to `coord/coord.head`. `coord/recovery.txt`
/// says what was found and the state each message reached (persisted,
/// delivered, acknowledged by the agent's chain). A tap is read as far as the
/// journal read it; then the coordinator takes its last look at every agent,
/// and what is broken behind that part loses its agent there. An agent of
/// which the read part itself is gone or changed is lost too, and the others
/// go on: only when the journal ends inside a nudge to that agent, which its
/// tap alone can finish, is recovery refused. Refused when the head file
/// exists: that coordinator closed. When this process cannot read a tap for
/// 10 s it is refused too, before the journal is cut or written.
fn recover_coord(out: &Path) -> Result<String, String> {
    let at = |why: String| format!("recover-coord: {why}");
    let bytes = read_record(&out.join(COORD_FILE))
        .map_err(|e| at(format!("cannot read {COORD_FILE}: {e}")))?;
    let mut dc = parse_dispatch_coord(&bytes).map_err(at)?;
    if dc.needs_past_runs() {
        dc.bind_past_runs(coord_sources::read_kept(out).map_err(at)?)
            .map_err(at)?;
    }
    let journal = out.join(COORD_LOG);
    let opened = CoordLog::read_so_far(&journal).map_err(|e| at(e.to_string()))?;
    let agents: Vec<Vec<u8>> = match opened.entries().first().map(|e| &e.body().kind) {
        Some(CoordKind::Open { agents, .. }) => agents.clone(),
        _ => {
            return Err(at(format!(
                "{COORD_LOG} holds no open entry: the coordinator died before it began, and no \
                 message can have gone down"
            )))
        }
    };
    let spool = out.join(DISPATCH_SPOOL);
    // What the chain read of each tap, and what is to be said of the rest.
    // An error of this process says nothing of a tap, and an agent lost by it
    // could not be had back: it ends the recovery, which can be run again.
    let read = |log: &CoordLog| {
        let (mut taps, mut notes) = (Vec::new(), String::new());
        for a in &agents {
            let of = String::from_utf8_lossy(a);
            match patiently(|| read_recorded_tap(&spool, a, log)) {
                Ok(tap) => {
                    // An agent that died writing an entry left the start of a frame.
                    if tap.left_over > 0 {
                        notes.push_str(&format!("tap_left_over {of} {}\n", tap.left_over));
                    }
                    taps.extend(tap.chain.map(|t| (a.clone(), t)));
                }
                Err(Fault::Theirs(why)) => notes.push_str(&format!("tap_gone {of} {why}\n")),
                Err(ours) => return Err(om_ir::OmError::from(ours)),
            }
        }
        Ok((taps, notes))
    };
    // Held before the taps are read and the regulator's log is begun again:
    // a live coordinator reads on, and writes that log.
    // One that closed meanwhile has written its head.
    let (journal, whole, (taps, at_first)) = Journal::recover_with(&journal, |log| {
        if out.join(COORD_HEAD).exists() {
            return Err(om_ir::OmError::Refused(format!(
                "{COORD_HEAD} exists: this coordinator closed, and there is nothing to recover"
            )));
        }
        read(log)
    })
    .map_err(|e| at(e.to_string()))?;
    let lost_entries = whole.lost_entries();
    let chains: Vec<(&[u8], &LoopLog)> = taps.iter().map(|(a, l)| (a.as_slice(), l)).collect();
    let store = DirStore::open(out.join(COORD_STORE)).map_err(|e| at(e.to_string()))?;
    // Packet GOV-5: a governed coordinator is recovered with a fresh
    // regulator, which decides every nudge of the journal again; each
    // verdict must mint the journal's own entry.
    let mut regulator = if dc.governed {
        Some(ShadowRegulator::restart(&out.join(COORD_DIR)).map_err(|e| at(e.to_string()))?)
    } else {
        None
    };
    // Finding 1: a model answerer is opened again from the kept policy
    // file; the answers the journal holds are taken from it, not asked again.
    let mut answerer_port = match &dc.answerer_endpoint {
        Some(a) => Some(a.connect().map_err(at)?),
        None => None,
    };
    let model = match (&dc.answerer_endpoint, answerer_port.as_mut()) {
        (Some(a), Some(p)) => Some(ModelAnswerer::new(p, a.sampling(), dc.wait_ms)),
        _ => None,
    };
    let (mut c, found) = Coordinator::recover_held(
        (journal, whole),
        dc.coordinator,
        &agents,
        store,
        model,
        &chains,
        regulator.as_mut().map(|r| r as &mut dyn RegulatorPort),
    )
    .map_err(|e| at(format!("{e}\n{at_first}").trim_end().to_string()))?;
    let (mut side, stale) =
        SpoolCoordinator::reopen(&spool, &c.positions()).map_err(|e| at(e.to_string()))?;
    if dc.coordinator.seat {
        side = side
            .reopen_seat(c.seat_taken())
            .map_err(|e| at(e.to_string()))?;
    }
    let reconciled = c.reconcile(&mut side).map_err(|e| at(e.to_string()))?;
    c.pump_rest(&mut side).map_err(|e| at(e.to_string()))?;
    let (taps, left_over) = read(c.log()).map_err(|e| at(e.to_string()))?;
    let chains: Vec<(&[u8], &LoopLog)> = taps.iter().map(|(a, l)| (a.as_slice(), l)).collect();
    let mut on_disk = |agent: &[u8], seq: u32, message: Digest32| -> Result<bool, om_ir::OmError> {
        Ok(spool
            .join(String::from_utf8_lossy(agent).as_ref())
            .join("down")
            .join(om_coord::spool::file_name(u64::from(seq), &message))
            .is_file())
    };
    let states = c
        .delivery(&chains, &mut on_disk)
        .map_err(|e| at(e.to_string()))?;
    let closed = c.close().map_err(|e| at(e.to_string()))?;
    let head = closed.log.head();
    let mut report = format!(
        "recovered {COORD_LOG}\nentries_on_disk {}\ntorn_bytes {}\ncompleted {}\n\
         stale_tmp_removed {stale}\nsent_again {}\nalready_there {}\nhead {head}\n",
        found.entries_on_disk,
        found.torn_bytes,
        found.completed,
        reconciled.sent_again,
        reconciled.already_there,
    );
    if let Some(kept) = found.torn_kept.as_deref().and_then(Path::file_name) {
        report.push_str(&format!("torn_kept coord/{}\n", kept.to_string_lossy()));
    }
    if let Some(most) = lost_entries {
        report.push_str(&format!(
            "warning {} bytes were cut off the journal, more than its longest entry: up to {most} \
             entries may be gone, and with them what was sent and taken\n",
            found.torn_bytes
        ));
    }
    for m in &states {
        let state = match m.state {
            DeliveryState::Persisted => "persisted",
            DeliveryState::Delivered => "delivered",
            DeliveryState::Acknowledged => "acknowledged",
        };
        report.push_str(&format!(
            "message {} {} {} {state}\n",
            String::from_utf8_lossy(&m.agent),
            m.seq,
            m.message
        ));
    }
    // What is not as it was found: the coordinator has read on since.
    for line in at_first.lines().filter(|l| !left_over.contains(l)) {
        report.push_str(&format!("at_first {line}\n"));
    }
    report.push_str(&left_over);
    for fault in &closed.faults {
        report.push_str(&format!("fault {fault}\n"));
    }
    write(&out.join("coord/recovery.txt"), report.as_bytes())?;
    write(&out.join(COORD_HEAD), format!("{head}\n").as_bytes())?;
    Ok(report)
}

/// `om-loop dispatch ...` (the arguments after `dispatch`).
pub fn dispatch_command(args: &[String]) -> ExitCode {
    if args.first().map(String::as_str) == Some("recover-coord") {
        let [_, dir] = args else {
            return usage("recover-coord takes one directory");
        };
        return match recover_coord(Path::new(dir)) {
            Ok(report) => {
                print!("{report}");
                ExitCode::SUCCESS
            }
            Err(why) => {
                eprintln!("om-loop dispatch {why}");
                ExitCode::from(1)
            }
        };
    }
    if args.first().map(String::as_str) == Some("verify") {
        let [_, dir] = args else {
            return usage("verify takes one directory");
        };
        return match verify(Path::new(dir)) {
            Ok(v) => {
                println!("dispatch verified: head {} attempt {}", v.head, v.attempt);
                for (name, what) in &v.slices {
                    println!("slice {name}: {what}");
                }
                println!("merge: {}", v.merge);
                if let Some(c) = &v.coordinator {
                    println!("coordinator: {c}");
                }
                ExitCode::SUCCESS
            }
            Err(why) => {
                eprintln!("om-loop dispatch verify: {why}");
                ExitCode::from(1)
            }
        };
    }
    let mut workspace: Option<PathBuf> = None;
    let mut commit: Option<Vec<u8>> = None;
    let mut declared = Vec::new();
    let mut no_defaults = false;
    let mut decomposition: Option<PathBuf> = None;
    let mut template: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut parallel = 1usize;
    let mut stop_on_failure = false;
    let mut retry: Option<PathBuf> = None;
    let mut repeat = false;
    let mut coord: Option<PathBuf> = None;
    let mut prereg: Option<String> = None;
    let mut prereg_root: Option<PathBuf> = None;
    let mut author: Option<String> = None;
    let mut past_runs: Option<PathBuf> = None;
    let (mut from, mut from_agent, mut from_turn) = (None::<PathBuf>, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        let step: Result<(), String> = match a.as_str() {
            "--workspace" => value(a).map(|v| workspace = Some(v.into())),
            "--workspace-commit" => value(a)
                .and_then(|v| commit_hex(&v))
                .map(|c| commit = Some(c)),
            "--workspace-exclude" | "--workspace-exclude-name" => value(a)
                .and_then(|v| exclusion_flag(a, v))
                .map(|e| declared.push(e)),
            "--workspace-no-default-excludes" => {
                no_defaults = true;
                Ok(())
            }
            "--decomposition" => value(a).map(|v| decomposition = Some(v.into())),
            "--template" => value(a).map(|v| template = Some(v.into())),
            "--out" => value(a).map(|v| out = Some(v.into())),
            "--parallel" => value(a).and_then(|v| match v.parse::<usize>() {
                Ok(n) if (1..=MAX_PARALLEL).contains(&n) => {
                    parallel = n;
                    Ok(())
                }
                _ => Err(format!(
                    "--parallel needs a number from 1 to {MAX_PARALLEL}, got {v:?}"
                )),
            }),
            "--stop-on-failure" => {
                stop_on_failure = true;
                Ok(())
            }
            "--retry-failed" => value(a).map(|v| retry = Some(v.into())),
            "--repeat-same-plan" => {
                repeat = true;
                Ok(())
            }
            "--coord" => value(a).map(|v| coord = Some(v.into())),
            "--past-runs" => value(a).map(|v| past_runs = Some(v.into())),
            "--prereg" => value(a).map(|v| prereg = Some(v)),
            "--prereg-root" => value(a).map(|v| prereg_root = Some(v.into())),
            "--author" => value(a).map(|v| author = Some(v)),
            "--from" => value(a).map(|v| from = Some(v.into())),
            "--from-agent" => value(a).map(|v| from_agent = Some(v)),
            "--from-turn" => value(a).and_then(|v| match v.parse::<u32>() {
                Ok(n) if n >= 1 => {
                    from_turn = Some(n);
                    Ok(())
                }
                _ => Err(format!("--from-turn needs a turn's number, got {v:?}")),
            }),
            other => Err(format!("unknown argument {other:?}")),
        };
        if let Err(why) = step {
            return usage(&why);
        }
    }
    let (Some(workspace), Some(out)) = (workspace, out) else {
        return usage("--workspace and --out are required");
    };
    let again = match (from, from_agent, from_turn) {
        (None, None, None) => None,
        (Some(prev), Some(agent), Some(turn)) => Some(again::Asked { prev, agent, turn }),
        _ => return usage("--from, --from-agent and --from-turn come together"),
    };
    let mut policy = None;
    let given = [
        commit.is_some(),
        decomposition.is_some(),
        template.is_some(),
        !declared.is_empty(),
        no_defaults,
        coord.is_some(),
        retry.is_some(),
        repeat,
        prereg.is_some(),
    ];
    if again.is_some() && given.contains(&true) {
        return usage("--from takes the plan, the settings and the coordinator of the run it goes on from; give only --workspace, --out, --parallel and --stop-on-failure");
    }
    let start = match (&retry, &again) {
        (_, Some(asked)) => again::Again::open(asked).map(|(start, of)| {
            policy = of;
            // They are run as they stand, and PREV may be someone else's.
            if let Ok(t) = parse_template(&start.template_bytes) {
                eprintln!("om-loop dispatch: the settings of --from: {:?}", t.args);
            }
            start
        }),
        (None, None) => {
            if repeat {
                return usage("--repeat-same-plan belongs to --retry-failed");
            }
            let (Some(commit), Some(decomposition), Some(template)) =
                (commit, decomposition, template)
            else {
                return usage(
                    "a first attempt needs --workspace-commit, --decomposition and --template",
                );
            };
            (|| {
                Ok(Start {
                    attempt: 1,
                    previous: None,
                    decomposition_bytes: read_named(&decomposition, "decomposition")?,
                    template_bytes: read_named(&template, "run template")?,
                    scope: Scope::new(commit, declared, no_defaults)?,
                    earlier: Vec::new(),
                    again: None,
                })
            })()
        }
        (Some(prev), None) => {
            if commit.is_some() || decomposition.is_some() || !declared.is_empty() || no_defaults {
                return usage(
                    "--retry-failed takes the commit, the exclusions and the decomposition of the earlier attempt; give only --workspace, --out and optionally --template",
                );
            }
            earlier(prev).and_then(|mut s| {
                if let Some(t) = &template {
                    s.template_bytes = read_named(t, "run template")?;
                }
                Ok(s)
            })
        }
    };
    let start: Start = match start {
        Ok(s) => s,
        Err(why) => {
            eprintln!("om-loop dispatch: {why}");
            return ExitCode::from(1);
        }
    };
    // Packet COORD-3: the coordinator policy file, read and checked before
    // anything is written.
    if coord.is_none() && past_runs.is_some() {
        return usage("--past-runs belongs to --coord");
    }
    let coord = match coord {
        None => policy,
        Some(path) => match read_named(&path, "coordinator policy file")
            .and_then(|b| parse_dispatch_coord(&b).map(|dc| (b, dc)))
            .and_then(|(b, mut dc)| {
                // Finding 4: the past runs of `envelope past`.
                match (&past_runs, dc.envelope_from.is_some()) {
                    (Some(p), true) => dc.bind_past_runs(read_named(p, "past-runs file")?)?,
                    (None, true) => {
                        return Err("the coordinator policy's envelope is `past`: give the file with --past-runs FILE".to_string())
                    }
                    (Some(_), false) => {
                        return Err("--past-runs is given and the coordinator policy's envelope is `none`".to_string())
                    }
                    (None, false) => {}
                }
                Ok((b, dc))
            })
        {
            Ok(c) => Some(c),
            Err(why) => {
                eprintln!("om-loop dispatch: {why}");
                return ExitCode::from(1);
            }
        },
    };
    // Packet GOVERN-1: the governed claim, checked before anything is
    // written. All three flags or none.
    let govern = match (prereg, prereg_root, author) {
        (None, None, None) => None,
        (Some(id), Some(root), Some(author)) => {
            match crate::govern::claim_for(
                &id,
                &root,
                &author,
                &start.template_bytes,
                &start.decomposition_bytes,
            ) {
                Ok(c) => Some(c),
                Err(why) => {
                    eprintln!("om-loop dispatch: {why}");
                    return ExitCode::from(1);
                }
            }
        }
        _ => {
            return usage("a governed dispatch needs --prereg, --prereg-root and --author together")
        }
    };
    let req = Request {
        out,
        workspace,
        parallel,
        stop_on_failure,
        cancel: None,
        repeat,
        coord,
        govern,
    };
    let result = dispatch(&req, start);
    match result {
        Ok((true, summary)) => {
            print!("{summary}");
            ExitCode::SUCCESS
        }
        Ok((false, summary)) => {
            print!("{summary}");
            eprintln!(
                "om-loop dispatch: the record is written and the dispatch did not merge; see dispatch.txt, retry with --retry-failed"
            );
            ExitCode::from(3)
        }
        Err(why) => {
            eprintln!("om-loop dispatch: {why}");
            ExitCode::from(crate::aggregate::exit_code(&why))
        }
    }
}

/// What packet GOVERN-1 needs of a verified dispatch to integrate it: its
/// head, its base and merged manifests, and the scope that builds the
/// manifest of a live directory the same way.
pub(crate) struct Landing {
    pub head: Digest32,
    pub merge: String,
    pub base: Manifest,
    pub merged: Option<Manifest>,
    pub trees: Vec<(String, Manifest, PathBuf)>,
    scope: Scope,
}

/// Verifies OUT (the whole of [`verify`]) and reads what integration needs.
pub(crate) fn landing(out: &Path) -> Result<Landing, String> {
    let v = verify(out)?;
    let (bodies, _) = parse_record(&read_what(&out.join("dispatch.record"), "record")?)?;
    let scope = Scope::from_body(&Body::parse(&bodies[0]))?;
    let base = Manifest::parse(&read_what(
        &out.join("plan/base.manifest"),
        "base manifest",
    )?)
    .map_err(|e| e.to_string())?;
    let merged = if v.merge == "merged" {
        Some(scope.manifest(&out.join("merged"))?)
    } else {
        None
    };
    Ok(Landing {
        head: v.head,
        merge: v.merge,
        base,
        merged,
        trees: v.trees,
        scope,
    })
}

impl Landing {
    /// The manifest of a live directory under the dispatch's commit and
    /// exclusions.
    pub(crate) fn live(&self, dir: &Path) -> Result<Manifest, String> {
        self.scope.manifest(dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory of this test's own, removed first if a crashed
    /// earlier run left it.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("om-dispatch-unit-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The dispatcher's own check of a handback: a slice it issued no
    /// contract for is refused, and so is a run folder with no sealed record.
    #[test]
    fn a_handback_is_checked_against_its_own_contract_and_run() {
        let dir = scratch("governing");
        let (work, commit) = (dir.join("work"), [7; 20]);
        fs::create_dir(&work).unwrap();
        let contract = Contract {
            packet: "P/s".into(),
            base: "c0".into(),
            graph: om_ir::digest::Digest32([1; 32]),
            may_leave: 0,
            unresolved: 0,
            untied: 0,
            touched: vec![],
            places: vec![],
            context: vec![],
        };
        let checker = Governing {
            base: HeldTree::now(&work, &commit, &[]).unwrap(),
            issued: vec![("a".into(), contract)],
        };
        let mut port = crate::workspace::DirWorkspace::open(&work).unwrap();
        let sent = crate::slice_command::manifest_of(&mut port, &commit, &[]).unwrap();
        let other = checker.check("b", &dir, &sent).unwrap_err();
        assert!(other.contains("no contract was issued"), "{other}");
        let unsealed = checker.check("a", &dir, &sent).unwrap_err();
        assert!(!unsealed.contains("no contract"), "{unsealed}");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The one reader of a plain number, which the template, the task set, the
    /// gate file, the turns file and the coordination policy share.
    #[test]
    fn a_decimal_has_one_spelling() {
        for (text, n) in [
            ("0", 0),
            ("7", 7),
            ("10", 10),
            ("9999999999999999999", 9_999_999_999_999_999_999),
        ] {
            assert_eq!(decimal(text.as_bytes()), Some(n), "{text}");
        }
        for bad in [
            "",
            "00",
            "01",
            "+1",
            "-1",
            " 1",
            "1 ",
            "1_0",
            "0x1",
            "\u{661}",
            "10000000000000000000",
        ] {
            assert_eq!(decimal(bad.as_bytes()), None, "{bad:?}");
        }
    }

    /// Review 1 of om-coord, finding 3, and review 2, findings 1, 2 and 5.
    /// The coordinator died after the tap of `a` broke, more than one look's
    /// share of entries came from `b`, and the tap of `c` is gone. Recovery
    /// reads `b` to its end and says what it lost. `verify` takes the record,
    /// says which bytes nobody read, and refuses it when a recorded tap is
    /// gone or changed, or is no beginning of the agent's own log.
    #[test]
    fn a_coordinator_is_recovered_and_verified_beside_the_broken_tap_of_a_lost_agent() {
        use om_harness::ir::harness_loop::{EntryKind, InputPoint, LoopEntryBody};
        let out = scratch("lost");
        fs::create_dir_all(out.join("plan")).unwrap();
        let policy = "om-loop dispatch coord v1\nrepeat-window 16\nrepeat-count 3\n\
                      failing-streak 16\ngrace-turns 8\nenvelope none\nanswerer rule\n\
                      redesign-bound 4\nwait-ms 0\non-silence own\nmax-redesigns 2\n\
                      same-approach 2\nnudges off\n";
        fs::write(out.join(COORD_FILE), policy).unwrap();
        let dc = parse_dispatch_coord(policy.as_bytes()).unwrap();
        let agents = [b"a".to_vec(), b"b".to_vec(), b"c".to_vec()];
        // The frames of a chain of `n` entries, and its head.
        let chain = |plan: u8, n: u64| {
            let (mut bytes, mut prev) = (Vec::new(), Digest32::ZERO);
            for seq in 0..n {
                let kind = match seq {
                    0 => EntryKind::Open {
                        plan: Digest32([plan; 32]),
                        model: Digest32([9; 32]),
                        window: 1000,
                    },
                    _ => EntryKind::Input {
                        turn: 1,
                        point: InputPoint::TurnStart,
                        elapsed_millis: seq,
                        cancelled: false,
                    },
                };
                let body = LoopEntryBody { prev, seq, kind }.encode();
                prev = sha256(&body);
                bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
                bytes.extend_from_slice(&body);
                bytes.extend_from_slice(&prev.0);
            }
            (bytes, prev)
        };
        let spool = out.join(DISPATCH_SPOOL);
        let tap = |agent: &str| spool.join(agent).join("tap.log");
        let garbage = |agent: &str| {
            let whole = fs::read(tap(agent)).unwrap();
            fs::write(tap(agent), [&whole[..], &[0; 40]].concat()).unwrap();
        };
        let mut side = SpoolCoordinator::open(&spool, &agents).unwrap();
        fs::write(tap("a"), chain(1, 1).0).unwrap();
        fs::write(tap("b"), chain(2, 1).0).unwrap();
        fs::write(tap("c"), chain(3, 1).0).unwrap();
        let store = DirStore::open(out.join(COORD_STORE)).unwrap();
        let journal = out.join(COORD_LOG);
        let mut c =
            Coordinator::open_journaled(dc.coordinator, &agents, store, None, &journal).unwrap();
        c.pump(&mut side).unwrap();
        garbage("a");
        c.pump(&mut side).unwrap();
        let (head, entries) = (c.head(), c.log().len());
        drop(c);

        // The log of an agent's own run, of `long` entries.
        let own = |name: &str, plan: u8, long: u64| {
            let (frames, head) = chain(plan, long);
            let run = out.join("slices").join(name).join("run");
            fs::create_dir_all(&run).unwrap();
            let mut bytes = om_harness::agent::LOOP_LOG_MAGIC.to_vec();
            bytes.extend_from_slice(&om_harness::agent::LOOP_LOG_VERSION.to_le_bytes());
            bytes.extend_from_slice(&frames);
            fs::write(run.join("loop.log"), bytes).unwrap();
            head
        };
        let verified_as = |head: Digest32, entries: usize, name: &str, plan: u8, long: u64| {
            fs::write(out.join(COORD_HEAD), format!("{head}\n")).unwrap();
            let entry = Body::parse(&format!(
                "kind coordinator\nfile {}\npolicy {}\nagent a\nagent b\nagent c\nhead {head}\n\
                 entries {entries}\nsent 0\ntook 0\n",
                sha256(policy.as_bytes()),
                sha256(&dc.coordinator.encode().unwrap()),
            ));
            let own = [(name.to_string(), own(name, plan, long))];
            verify_coordinator(&out, &entry, sha256(policy.as_bytes()), &own)
        };
        let verified = |head, entries, plan| verified_as(head, entries, "a", plan, 3);
        let e = verified(head, entries, 1).unwrap_err();
        assert!(e.contains("stops before its close"), "{e}");
        let e = recover_coord(&out).unwrap_err();
        assert!(e.contains("this coordinator closed"), "{e}");
        fs::remove_file(out.join(COORD_HEAD)).unwrap();

        // More than two looks take (`LOOK_FRAMES` is 512).
        let more = 1200;
        fs::write(tap("b"), chain(2, 1 + more).0).unwrap();
        let read = fs::read(tap("c")).unwrap();
        fs::remove_file(tap("c")).unwrap();
        let report = recover_coord(&out).unwrap();
        for said in [
            "\ntap_left_over a 40\n",
            "\ntap_gone c ",
            "\nfault agent a: not watched any more: ",
            "\nfault agent c: not watched any more: what was read of its tap is not there",
        ] {
            assert!(report.contains(said), "{said}: {report}");
        }
        assert!(!report.contains("agent b"), "{report}");
        let log = CoordLog::read_so_far(&journal).unwrap();
        assert_eq!(log.read_of(b"b"), Some((1 + more, chain(2, 1 + more).1)));
        assert!(log.lost(b"c").is_some() && log.lost(b"b").is_none());

        // The tap of c is evidence, and it is not there.
        let e = verified(log.head(), log.len(), 1).unwrap_err();
        assert!(e.contains("agent c"), "{e}");
        fs::write(tap("c"), read).unwrap();
        garbage("b");
        let said = verified(log.head(), log.len(), 1).unwrap();
        for part in [
            "agent a not watched to its end: ",
            "agent a has 40 bytes in its tap that were never read",
            "agent b has 40 bytes",
        ] {
            assert!(said.contains(part), "{part}: {said}");
        }
        let e = verified(log.head(), log.len(), 7).unwrap_err();
        assert!(e.contains("agent a: its tap ends at"), "{e}");
        // Review 3, finding 4: b was not lost, and ran on after the last look.
        let of_b = |plan, long| verified_as(log.head(), log.len(), "b", plan, long);
        let said = of_b(2, 1 + more + 3).unwrap();
        let ran_on = "agent b ran on after its coordinator's last look";
        assert!(said.contains(ran_on), "{said}");
        assert!(!of_b(2, 1 + more).unwrap().contains(ran_on));
        // Of a run that ended before what was read, or another one.
        for (plan, long) in [(2, more), (7, 1 + more + 3)] {
            let e = of_b(plan, long).unwrap_err();
            assert!(e.contains("agent b: its tap ends at"), "{e}");
        }
        let mut changed = fs::read(tap("b")).unwrap();
        changed[20] ^= 1;
        fs::write(tap("b"), changed).unwrap();
        let e = verified(log.head(), log.len(), 1).unwrap_err();
        assert!(e.contains("agent b"), "{e}");
        fs::remove_dir_all(&out).unwrap();
    }

    /// Packet GOVERN-2: a governed child has no way to what it is held
    /// against through `--shell-write`, by a name or by a link; a folder
    /// elsewhere, one beside OUT with a longer name included, is its to use.
    #[test]
    fn a_governed_template_grants_no_way_to_what_the_child_is_held_against() {
        let dir = std::env::temp_dir().join(format!("om-governed-tpl-{}", std::process::id()));
        let (tree, out) = (dir.join("tree"), dir.join("runs/out"));
        for d in [&tree.join("src"), &dir.join("runs"), &dir.join("cache")] {
            fs::create_dir_all(d).unwrap();
        }
        std::os::unix::fs::symlink(&dir, dir.join("cache/up")).unwrap();
        let says = |args: &[&str]| {
            let args: String = args.iter().map(|a| format!("arg {a}\n")).collect();
            let text =
                format!("om-loop dispatch template v2\nwall-seconds 30\n{args}task a 2\nhi\n");
            let t = parse_template(text.as_bytes()).unwrap();
            governed_template(&t, &tree, &out)
        };
        let to = |p: &str| dir.join(p).display().to_string();
        assert_eq!(says(&[]), Ok(()));
        for p in ["cache", "runs/out2", "elsewhere/new"] {
            assert_eq!(says(&["--shell-write", &to(p)]), Ok(()), "{p}");
        }
        for p in [
            "tree",
            "tree/src",
            "runs/out",
            "runs/out/plan",
            "runs",
            "",
            "cache/up/tree",
        ] {
            let e = says(&["--shell-write", &to(p)]).unwrap_err();
            assert!(e.contains("reaches the workspace or OUT"), "{p}: {e}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_copy_is_proven_against_the_manifest_it_was_asked_for() {
        use std::os::unix::fs::PermissionsExt;
        let root = scratch("copy");
        let base = root.join("base");
        fs::create_dir_all(base.join("src")).unwrap();
        fs::write(base.join("src/a.rs"), b"fn a() {}\n").unwrap();
        fs::write(base.join("run.py"), b"print(1)\n").unwrap();
        fs::set_permissions(base.join("run.py"), fs::Permissions::from_mode(0o755)).unwrap();
        let scope = Scope::new(vec![7u8; 20], Vec::new(), false).unwrap();
        let m = scope.manifest(&base).unwrap();

        let to = root.join("copy");
        let digest = copy_tree(&base, &m, &to, &scope).unwrap();
        assert_eq!(digest, m.digest());
        assert_eq!(fs::read(to.join("src/a.rs")).unwrap(), b"fn a() {}\n");
        let mode = fs::metadata(to.join("run.py"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o755, "the copy keeps the permission bits");

        // A tree whose files are the manifest's paths with other content:
        // every read succeeds, and the copy's own manifest refuses it.
        let other = root.join("other");
        fs::create_dir_all(other.join("src")).unwrap();
        fs::write(other.join("src/a.rs"), b"fn b() {}\n").unwrap();
        fs::write(other.join("run.py"), b"print(1)\n").unwrap();
        let err = copy_tree(&other, &m, &root.join("copy2"), &scope).unwrap_err();
        assert!(err.contains("is not the base"), "{err}");
        // A path the manifest lists and the tree lacks.
        fs::remove_file(other.join("src/a.rs")).unwrap();
        let err = copy_tree(&other, &m, &root.join("copy3"), &scope).unwrap_err();
        assert!(err.contains("cannot copy src/a.rs"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }

    fn tpl(body: &str) -> Vec<u8> {
        format!("om-loop dispatch template v2\n{body}").into_bytes()
    }

    #[test]
    fn a_template_reads_its_settings_args_and_tasks() {
        let t = parse_template(&tpl(
            "wall-seconds 30\narg --model\narg m\narg --tokens-unlimited\ntask b 2\nhi\ntask a 3\na\nb\n",
        ))
        .unwrap();
        assert_eq!(t.wall_seconds, 30);
        assert_eq!(t.args, ["--model", "m", "--tokens-unlimited"]);
        assert_eq!(
            t.tasks,
            [
                (b"a".to_vec(), b"a\nb".to_vec()),
                (b"b".to_vec(), b"hi".to_vec())
            ]
        );
        assert_ne!(t.approach(b"a"), t.approach(b"b"));
        let mut other = t.clone();
        other.wall_seconds = 31;
        assert_ne!(t.approach(b"a"), other.approach(b"a"));
        let mut other = t.clone();
        other.args.push("--hooks".to_string());
        assert_ne!(t.approach(b"a"), other.approach(b"a"));
        assert_eq!(t.approach(b"c"), None);
    }

    #[test]
    fn a_template_fault_is_refused_naming_it() {
        let cases: &[(&str, &str)] = &[
            ("task a 2\nhi\n", "wall-seconds is not given"),
            (
                "wall-seconds 0\ntask a 2\nhi\n",
                "wall-seconds is not a decimal from 1",
            ),
            (
                "wall-seconds 86401\ntask a 2\nhi\n",
                "wall-seconds is not a decimal from 1",
            ),
            (
                "wall-seconds 05\ntask a 2\nhi\n",
                "wall-seconds is not a decimal from 1",
            ),
            (
                "wall-seconds 5\nwall-seconds 5\ntask a 2\nhi\n",
                "wall-seconds is given twice",
            ),
            ("wall-seconds 5\n", "no task is given"),
            (
                "wall-seconds 5\ntask a 3\nhi\n",
                "a task's bytes are not followed by a line feed",
            ),
            ("wall-seconds 5\ntask a 9\nhi\n", "a task is cut short"),
            (
                "wall-seconds 5\ntask a 2\nhi\ntask a 2\nho\n",
                "a slice is given two tasks",
            ),
            (
                "wall-seconds 5\ntask a 2\nhi\narg --hooks\n",
                "a setting follows a task",
            ),
            ("wall-seconds 5\ntask a/b 2\nhi\n", "a task's name is not"),
            ("wall-seconds 5\ntask a 0\n\n", "a task's length is not"),
            (
                "wall-seconds 5\narg \ntask a 2\nhi\n",
                "an argument is empty",
            ),
            (
                "wall-seconds 5\narg a\tb\ntask a 2\nhi\n",
                "holds a control character",
            ),
            (
                "wall-seconds 5\nflag x\ntask a 2\nhi\n",
                "a line is not `wall-seconds N`",
            ),
            (
                "wall-seconds 5\ntask a 2\nhi",
                "a task's bytes are not followed",
            ),
            ("wall-seconds 5", "a line does not end in a line feed"),
            (
                "wall-seconds 5\narg --out\narg x\ntask a 2\nhi\n",
                "may not give --out",
            ),
            (
                "wall-seconds 5\narg --memory\narg x\ntask a 2\nhi\n",
                "may not give --memory",
            ),
            (
                "wall-seconds 5\narg --model\ntask a 2\nhi\n",
                "gives --model with no value",
            ),
            (
                "wall-seconds 5\narg --frobnicate\ntask a 2\nhi\n",
                "not an option a dispatched run may take",
            ),
            (
                "wall-seconds 5\narg task.txt\ntask a 2\nhi\n",
                "where an option is expected",
            ),
        ];
        for (body, words) in cases {
            let e = parse_template(&tpl(body)).unwrap_err();
            assert!(e.contains(words), "{body:?}: {e}");
        }
        let e = parse_template(b"om-loop dispatch template v3\n").unwrap_err();
        assert!(e.contains("does not begin with"), "{e}");
        let mut bad = tpl("wall-seconds 5\ntask a 2\n");
        bad.extend_from_slice(b"\xff\xfe\n");
        let e = parse_template(&bad).unwrap_err();
        assert!(e.contains("a task is not UTF-8"), "{e}");
    }

    /// What a child said as it started is not why it ended.
    #[test]
    fn the_last_line_is_no_line_of_the_start() {
        let path = std::env::temp_dir().join(format!("om-last-line-{}", std::process::id()));
        let start = SAID_AT_START
            .map(|s| format!("om-loop: {s}open\n"))
            .concat();
        let last = |text: &str| {
            fs::write(&path, format!("{start}{text}")).unwrap();
            last_line(&path)
        };
        assert_eq!(last("thread 'main' panicked\nat a.rs:1\n"), "at a.rs:1");
        assert_eq!(last("om-loop: no --out\nusage\n"), "om-loop: no --out");
        fs::remove_file(&path).unwrap();
    }

    /// A template of version 1 is refused by name, whatever it holds: the
    /// jail its children ran in is gone. The digest of an approach is the
    /// one a version 2 template always had, so a record made with one is
    /// still named by it.
    #[test]
    fn a_template_of_version_1_is_refused_and_an_approach_keeps_its_digest() {
        let body = "wall-seconds 30\narg --model\narg m\ntask a 2\nhi\n";
        for rest in [body, "", "arg --offline-shell\n"] {
            let old = format!("om-loop dispatch template v1\n{rest}");
            for e in [
                parse_template(old.as_bytes()).unwrap_err(),
                parse_template_settings(old.as_bytes()).unwrap_err(),
            ] {
                assert!(
                    e.contains("version 1") && e.contains("dispatch template v2"),
                    "{e}"
                );
            }
        }
        let t = parse_template(&tpl(body)).unwrap();
        let mut b = Vec::new();
        put_bytes(&mut b, b"om-dispatch-approach-v2");
        b.extend_from_slice(&30u64.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        put_bytes(&mut b, b"--model");
        put_bytes(&mut b, b"m");
        put_bytes(&mut b, b"hi");
        assert_eq!(t.approach(b"a"), Some(sha256(&b)));
    }

    /// What a template may say of its children's shell, and an option that
    /// started a run on an older plan or in the first jail is not known.
    #[test]
    fn a_template_picks_its_children_s_shell_and_no_retired_option() {
        let with = |args: &[&str]| {
            let args: String = args.iter().map(|a| format!("arg {a}\n")).collect();
            parse_template(&tpl(&format!("wall-seconds 30\n{args}task a 2\nhi\n")))
        };
        for args in [
            &["--offline-shell"][..],
            &["--unjailed-shell"],
            &["--shell-gpu"],
            &["--shell-env", "https_proxy"],
        ] {
            assert_eq!(with(args).unwrap().args, args);
        }
        for option in [
            "--no-builtin-tools",
            "--jail-v1-shell",
            "--unsupervised-shell",
            "--legacy-history",
            "--pre-live-plan",
            "--pre-typed-calls",
            "--pre-pipefail-shell",
            "--pre-wall-read-plan",
        ] {
            let e = with(&[option]).unwrap_err();
            assert!(e.contains(option), "{e}");
        }
    }

    #[test]
    fn a_template_value_option_takes_the_next_argument_whatever_it_is() {
        // `--campaign --hooks` gives the campaign the name "--hooks".
        check_template_args(&["--campaign".to_string(), "--out".to_string()]).unwrap();
        check_template_args(&["--hooks".to_string(), "--out".to_string(), "x".to_string()])
            .unwrap_err();
        for o in VALUE_OPTIONS.iter().chain(FLAG_OPTIONS) {
            assert!(!REFUSED_OPTIONS.iter().any(|(r, _)| r == o), "{o}");
        }
    }

    #[test]
    fn a_record_reads_back_to_its_head_and_refuses_each_fault() {
        let bodies = vec!["kind plan\na 1\n".to_string(), "kind merge\n".to_string()];
        let (text, head) = record_text(&bodies);
        let (read, again) = parse_record(text.as_bytes()).unwrap();
        assert_eq!(read, bodies);
        assert_eq!(again, head);
        let (_, other) = record_text(&["kind plan\na 2\n".to_string(), "kind merge\n".to_string()]);
        assert_ne!(other, head);
        let (_, one) = record_text(&bodies[..1]);
        assert_ne!(one, head);
        // A length is a plain decimal: the same number written another way
        // is refused, though the chain it gives is the same.
        for other in ["+", "0"] {
            let line = format!(" {}\n", bodies[0].len());
            let written = text.replacen(&line, &format!(" {other}{}\n", bodies[0].len()), 1);
            assert_ne!(written, text);
            assert!(parse_record(written.as_bytes()).is_err(), "{other}");
        }
        // Packet COORD-3: the same bodies as version 3 read back as version
        // 3, with another head.
        let (v3, v3_head) = record_text_of(true, &bodies);
        assert!(v3.starts_with("om-dispatch record v3\n"));
        assert_eq!(
            parse_record_of(v3.as_bytes()).unwrap(),
            (true, bodies.clone(), v3_head)
        );
        assert_ne!(v3_head, head);
        assert!(!parse_record_of(text.as_bytes()).unwrap().0);
        let faults: &[(String, &str)] = &[
            (
                text.replacen("entry 2", "entry 3", 1),
                "entry 2 is not numbered 2",
            ),
            (
                text.replacen("om-dispatch record v2", "om-dispatch record v4", 1),
                "it does not begin with its header line",
            ),
            // Packet COORD-3: a version 2 chain under the version 3 header
            // does not verify (its entry domain is another text).
            (
                text.replacen("om-dispatch record v2", "om-dispatch record v3", 1),
                "entry 2 does not name the digest",
            ),
            (
                text.replacen("om-dispatch record v2", "om-dispatch record v1", 1),
                "it is a version 1 record",
            ),
            (
                text.replacen("a 1", "a 2", 1),
                "entry 2 does not name the digest",
            ),
            (
                text.replacen(" 14\n", " 15\n", 1),
                "entry 1's body is cut short",
            ),
            (text.replacen(" 14\n", " x\n", 1), "length is not a decimal"),
            (format!("{RECORD_HEADER}\n"), "it holds no entry"),
            (
                text.replacen("entry 1 ", "entry  1 ", 1),
                "is not `entry N PREV LEN`",
            ),
            (
                text.trim_end_matches('\n').to_string(),
                "cut short or not followed",
            ),
        ];
        for (bad, words) in faults {
            let e = parse_record(bad.as_bytes()).unwrap_err();
            assert!(e.contains(words), "{words}: {e}");
        }
        // Byte faults the text cases cannot hold.
        let mut cut = text.clone().into_bytes();
        cut.extend_from_slice(b"entry 3");
        let mut bad_line = text.clone().into_bytes();
        let first_line = bad_line.iter().position(|b| *b == b'\n').unwrap() + 1;
        bad_line[first_line] = 0xff;
        let mut bad_body = text.clone().into_bytes();
        let i = bad_body.windows(4).position(|w| w == b"kind").unwrap();
        bad_body[i] = 0xff;
        for (bad, words) in [
            (cut, "an entry line does not end in a line feed"),
            (bad_line, "an entry line is not UTF-8"),
            (bad_body, "entry 1's body is not UTF-8"),
        ] {
            let e = parse_record(&bad).unwrap_err();
            assert!(e.contains(words), "{words}: {e}");
        }
    }

    /// Packet DISPATCH-ID: a version 1 record, chained as version 1 chained
    /// it, is refused by name; under a version 2 header its chain does not
    /// verify, so it is never read as version 2.
    #[test]
    fn a_version_1_record_is_refused_by_name_and_never_read_as_version_2() {
        let bodies = ["kind plan\na 1\n", "kind merge\n"];
        let v1_digest = |n: u32, prev: Digest32, body: &[u8]| {
            let mut b = Vec::new();
            put_bytes(&mut b, b"om-dispatch-entry-v1");
            b.extend_from_slice(&n.to_le_bytes());
            b.extend_from_slice(&prev.0);
            put_bytes(&mut b, body);
            sha256(&b)
        };
        let mut v1 = "om-dispatch record v1\n".to_string();
        let mut prev = Digest32([0; 32]);
        for (i, body) in bodies.iter().enumerate() {
            let n = i as u32 + 1;
            v1.push_str(&format!("entry {n} {prev} {}\n{body}\n", body.len()));
            prev = v1_digest(n, prev, body.as_bytes());
        }
        let e = parse_record(v1.as_bytes()).unwrap_err();
        assert_eq!(
            e,
            "the record: it is a version 1 record, whose head binds its output directory's absolute path; this build reads versions 2 and 3 and converts nothing (offset=0)"
        );
        let relabelled = v1.replacen("record v1", "record v2", 1);
        let e = parse_record(relabelled.as_bytes()).unwrap_err();
        assert!(
            e.contains("entry 2 does not name the digest of the entry before it"),
            "{e}"
        );
        // The same bodies as version 2 have another head.
        let owned: Vec<String> = bodies.iter().map(|b| b.to_string()).collect();
        assert_ne!(record_text(&owned).1, prev);
        assert_eq!(RECORD_HEADER, "om-dispatch record v2");
    }

    /// Packet DISPATCH-ID: the earlier attempt is named from the directory
    /// that holds the later one.
    #[test]
    fn an_earlier_attempt_is_named_relative_to_the_directory_that_holds_the_later_one() {
        let rel = |from: &str, to: &str| relative_from(Path::new(from), Path::new(to));
        assert_eq!(rel("/a/b", "/a/b/first"), PathBuf::from("first"));
        assert_eq!(rel("/a/b", "/a/c/first"), PathBuf::from("../c/first"));
        assert_eq!(rel("/a/b/c", "/x"), PathBuf::from("../../../x"));
        assert_eq!(rel("/a/b", "/a"), PathBuf::from(".."));
        assert_eq!(rel("/a/b", "/a/b"), PathBuf::from("."));
        assert_eq!(rel("/", "/first"), PathBuf::from("first"));
        // A name that only begins like the shared part is not shared.
        assert_eq!(rel("/a/bc", "/a/b/first"), PathBuf::from("../b/first"));
    }

    #[test]
    fn a_template_may_not_give_the_executor_label() {
        let e =
            check_template_args(&["--executor-label".to_string(), "x".to_string()]).unwrap_err();
        assert!(
            e.contains("--executor-label")
                && e.contains("the dispatcher gives each child its label"),
            "{e}"
        );
    }

    #[test]
    fn a_cause_is_one_line_of_at_most_512_bytes() {
        assert_eq!(cause_line(" a\nb\tc "), "a b c");
        let long = format!("a{}", "é".repeat(400));
        let c = cause_line(&long);
        assert!(c.len() <= MAX_CAUSE_BYTES && c.len() >= MAX_CAUSE_BYTES - 1);
        assert!(c.chars().skip(1).all(|x| x == 'é'));
    }

    #[test]
    fn the_scope_gives_each_child_the_dispatch_exclusions() {
        let s = Scope::new(
            vec![0xab; 20],
            vec![
                Exclusion::Name(b"target".to_vec()),
                Exclusion::Path(b"docs/private".to_vec()),
            ],
            true,
        )
        .unwrap();
        assert_eq!(
            s.flags(),
            [
                "--workspace-commit",
                &"ab".repeat(20),
                "--workspace-no-default-excludes",
                "--workspace-exclude",
                "docs/private",
                "--workspace-exclude-name",
                "target"
            ]
        );
        let back = Scope::from_body(&Body::parse(&s.lines())).unwrap();
        assert_eq!(back.exclusions, s.exclusions);
        assert_eq!(back.flags(), s.flags());
        let d = Scope::new(vec![0xab; 20], Vec::new(), false).unwrap();
        assert_eq!(d.exclusions, Exclusion::defaults());
        assert_eq!(d.flags().len(), 2);
    }
}
