# om-freeze: SITREP

Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-freeze/PREREG.txt`.

**Goal.** The checks that block a merge: `verify` (frozen blocks), `check holes, boundary, doc, prov syn, intake parity, claims, wiring`, the freezer and the facts sheet.

**Dependents.** None in Rust. CI (`gate.yml`) runs `verify` and the seven checks with the full history. §8.7 kind: tool.

**Compatibility.** `preregistrations.freeze` lines. No fix below changes them.

**Trust boundary.** The tree under check is written by the author whose change the gate judges.

Each finding was planted in a small repository built for it, and the gate printed `ok` unless said. On the real tree all eight pass. Looked for there: no tracked link or `target` folder, no `cfg(all(test` or `cfg(any(`, all 56 ledger rows in the first table, no forbidden word outside the word list by a fuller reading of the Rust sources, and no manifest line of the forms of FZ-3. Other forms were not searched for; FZ-10 and FZ-11 do apply to files there.

| Id | Severity | What passes that should be refused | Root cause |
|---|---|---|---|
| FZ-1 | high | claims: a `## 9. ` quoted earlier in prose with a table after it is read as the ledger, so a claim on an invented row passes. A claim row with two cells, or without the leading pipe, is skipped. A heading `### 9.1.` gives no claims and passes. A label `MEASUREDNOT` passes. | Header found by substring; unread rows skipped |
| FZ-2 | high | doc: a ledger row after a blank line, or after an indented row, is not checked at all. | Only the first run of `\|` lines is read |
| FZ-3 | high | boundary: `serde_json` declared as a top-level `dependencies = {..}` table, as `dependencies.serde_json = "1"` above `[package]`, or with a `\u005f` escape in the key or the `package` name (cargo reads it as `serde_json`). | A partial TOML reader that ignores what it does not know |
| FZ-4 | high | prov syn: a forbidden word after the char literal `'"'`, after a raw string holding a quote, or after a string that runs over lines, followed by `/*` in text, is not seen. | A line scanner that does not know these forms |
| FZ-5 | high | Every walk skips links and every folder named `target` at any depth: a source under `src/target/`, a linked `.rs`, `.json` or `.md`, a linked root file or folder, a linked or non-UTF-8 crate folder all pass prov syn, boundary and doc. `.RS`, `.JSON` and `.Py` pass too. | `files::walk_files` and `check_doc_with` act only on plain files and folders |
| FZ-6 | high outside CI | verify in a clone of depth 2 passes a frozen block that was edited, its line dropped in one commit and entered again in the next; the full history refuses it. | History is read without asking whether it is all there |
| FZ-7 | medium | verify accepts an entry whose commit is not an ancestor of HEAD, and a rewritten date of a frozen entry. | Neither is compared |
| FZ-8 | medium | doc: with `GIT_DIR` set, a ledger commit of another repository passes. | `run_git` does not clear the variables `freeze::git` clears |
| FZ-9 | medium | wiring: a module whose only caller is under `#[cfg(all(test, unix))]`, `#[cfg(any())]` or an unused `macro_rules!` counts as wired; so does a dependency that is `optional` and never turned on. A comment holding `]` in `members` stops the gate with a file error (refuses, wrongly). | Text matching of one exact attribute; features ignored |
| FZ-10 | medium | intake: an empty manifest passes; a manifest may list a file outside its copy, or a link out of it; a file in the copy that no line lists is not seen. The real tree has 24 such files in `sandbox/mlx-executor` and 10 in `sandbox/discover`. | Only listed lines are checked, and their paths are not bounded |
| FZ-11 | low | doc: one reason phrase anywhere in an Evidence cell excuses every path in it. Markdown outside `crates/` and the root (`native/PLAN.md`, `scripts/PLAN.md`) passes, though G-DOC-1 says "in the repo". | Narrower checks than the gate's words |
| FZ-12 | low | claims panics, not refuses, on a document whose §9 ends in `## ` at the last byte. | `bytes[candidate + 3]` under `<=` |

**Redundant.** Six readers of "the section under this heading" and two readers of the ledger table that disagree. One reader that refuses what it cannot read closes FZ-1, FZ-2 and FZ-12 and removes code.

**For the owner.** (1) FZ-10: may a copy hold files its manifest does not list (harnesses added here)? Refusing them needs manifest lines or a named folder. (2) FZ-11: does G-DOC-1 mean the whole repository? (3) FZ-7: an entry's date is not evidence today. (4) §5.1's gate texts may need a line each once the gates refuse more; ONE_MIND is the orchestrator's.

## After the fix (2026-12-29)

FZ-1 to FZ-10 and FZ-12 are closed; `tests/planted.rs` plants each and was seen failing on the code before. One reader (`files::section`, `files::table`) takes the place of the six section finders, and one lexer (`files::blank`) serves prov syn and wiring. `introducing_commit` was only called by tests and moved into them.

What the gates refuse now that they passed before: a link anywhere they walk or at the root; two headings of one number; a table row that does not open and close with `|`; a ledger or claim row without its cells; a manifest with no entry, a path that leaves the copy, or a file in the copy that no line lists outside `harness/` and `parity/`; a dependency written with an escape or as a whole table in one value; `verify` in a shallow clone, with an entry whose commit is not in the history of HEAD, or with any field of an entry changed. All eight checks pass on the tree.

**Limits.**
- FZ-11 stays. One reason phrase excuses every path of its Evidence cell. Markdown is scanned in `crates/` and the root only: widening would refuse files under `third_party/` and `scripts/` that are neither plans nor evidence.
- Files under `harness/` and `parity/` of a copy are not listed in its manifest and are held to nothing.
- A `target` folder outside `src`, `tests`, `benches` and `examples` is not read only when git ignores it.
- The `cfg` reading decides only what the words alone decide: `feature = ...` and the like count as compiled. A `macro_rules!` body counts when it is called from outside every macro body, or from the body of one that counts, by name alone.
- prov syn reads shell and Python line by line, as before.

Predictions: A1 held. A2 failed: `src` grew from 5160 to 5255 lines; the shared reader removed the copies, and the lexer, the new refusals and their messages cost more than it saved. A3 held (under 40 lines, no manifest refused). A4 failed at first (`check prov syn` 17 % slower with the new lexer) and holds after the lexer skips bytes that start nothing (faster than before).

Math: `src` has no floating point; the crate denies it outside tests. The list in `scripts/checks/crate_math.toml` needs an empty `[om-freeze]` section, which is the orchestrator's file.

## Fix round after the review of 2026-12-29

`tests/planted.rs` holds one test or more for each finding, each seen failing before. One fence rule (CommonMark) serves the section and the table readers; every line directly under a table row is a row; a document without §9.1 is refused. `verify` reads every version of the freeze file that any commit made, side branches and merges included, in one listing, and takes no replaced object or graft.

Two lists in the code excuse named paths, both to be emptied:
- `prov::PROVENANCE_OWED`: two files the wider scan came to read that have no Provenance line and are not this crate's.
- `intake::OWN_RECORDS`: `sandbox/crate-audit` and `sandbox/tokenizer`, which hold files of our own and have no §4.6 row.

Limit: `freeze_commit`, which picks the commit a new entry records, still walks first parents. It decides what is written, not what is accepted: `verify` checks the block at the recorded commit.
