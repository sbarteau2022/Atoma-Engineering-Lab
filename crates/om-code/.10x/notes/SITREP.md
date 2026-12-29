# om-code: SITREP

Crate 32 to 37 group, set F. Written 2026-12-29 on `e5ce33f2`; CD-1 to CD-15 are fixed in the commit that brought this text. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file (made from the graph built at `bf1cc8ba`; no file of this crate differs from that commit). Predictions: `evidence/crate-audit/om-code/PREREG.txt`; what they became: `RESULTS.txt` beside it.

**Goal.** Read source files without compiling them: per file the symbols, paths, matches and holes (Rust by `syn`; C family by tree-sitter under the feature `c-family`), then link a workspace into one graph that keeps proven and claimed links apart. It answers symbol reads and seam walks in `om-loop`, and issues and checks the contract a subagent works under.
**Dependents.** om-harness-model. CI job `code-c-family` builds the feature.
**Compatibility.** The encodings of unit facts and of the linked graph, their digests, the lines the `om-code` binary prints, the contract text, the public names om-harness-model uses. A tree that links today must give the same graph digest.
**Trust boundary.** Every source file and every `Cargo.toml` of the tree read is text that anyone who can write to the tree chose. A graph file given to `seams` and `edges` is also outside input.

Each proof below is a run of the release or debug `om-code` binary on a generated input; times are of this shared machine of 4 cores.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| CD-1 | high | The bound that should keep `syn` from recursing too deeply does not hold. `unit` aborts with a stack overflow on the 256 MiB parse thread: `fn f() { let _ = \|_,\| \|_,\| ... 0; }` at 64,000 closures (320 KB, debug build) and 128,000 (640 KB, release); `a={}=a={}=...0` at the same counts; `return \|a,\| ...` at 64,000 in both builds; `{}+{}+...0` at 1,024,000 in release. The module comment of `bounds.rs` and ONE_MIND's ledger say nesting is bounded | the pre-scan starts a new count at every `,` outside angle brackets and after a brace group, though a closure's parameter list and an operator after a block both go on with the same expression |
| CD-2 | high | `link` aborts with a stack overflow on a chain of renames, `use a1 as a0; use a2 as a1; ...`: fine at 4,000 lines, abort at 16,000 (330 KB) | the bound on how far re-exports are followed is applied to the answer, not to the recursion that finds it |
| CD-3 | medium | `link` aborts with a stack overflow on a `Cargo.toml` value of 100,000 nested arrays | the value reader recurses with no depth bound |
| CD-4 | high | 920 bytes make `link` take 11 s and 1.5 GB: 18 files, each declaring the next one twice by `#[path]`. Every further level doubles it | a file is placed once for each way to reach it; only the depth is bounded |
| CD-5 | medium | 11 modules that glob each other (2.5 KB) and one unknown name take 20 s; 10 take 1.3 s | what is found inside a cycle of globs is not remembered |
| CD-6 | medium | 4,000 modules globbed into one scope and 4,000 unknown names (205 KB) take 31 s and 3.6 GB | each name walks every glob again and keeps what it walked |
| CD-7 | medium | C family: one declaration of many names is read in more than quadratic time. `int f0(void),f1(void),...;` of 2,000 names (23 KB) takes 9 s, of 8,000 (95 KB) over 60 s, under the 1 MiB bound of a unit | for each name a list of all the others is made and searched linearly at every node of the whole declaration |
| CD-8 | medium | `#[cfg(unix)] mod s;` with `#[cfg(windows)] mod s;` fails the whole link: "two placements give the symbol s::f the same identity and span" | two placements of one file at one path are kept as two |
| CD-9 | low | A dependency whose library name differs from its package name is not found: `alib::f()` is unresolved and `a_pkg::f()`, which the compiler refuses, is a proven link. No crate of this repository is shaped so | the extern prelude takes the dependency's key where cargo takes the `[lib] name` |
| CD-10 | low | Rust modules nested 60 deep over 20,000 functions take 6.5 s where the flat file takes 0.4 s | each enclosing module renders its whole body again; the C family has a bound on symbol depth and Rust has only the delimiter bound |
| CD-11 | low | `link::path_text`, `symbol_id`, `rust_unit` and `c_family_unit` are public and named by nothing outside the crate | left wide |
| CD-12 | medium | `use` names that import each other in a cycle with two ways on are followed once for every path: k names, each imported from the next two, take 0.9 s at 20, 10 s at 25, over 30 s at 30 | the cause of CD-5 for renames: what is found inside a cycle is not remembered |
| CD-13 | medium | `index`, `link` and `contract` followed a link where a listed file should be, out of the tree or to a pipe or a device, while the evidence reader of the same command refused one. A tree under review could make the check hang or read until memory ran out | two readers of one tree, one of them `std::fs::read` |
| CD-14 | low | `contract::seen` panics when the bytes read for a file are shorter than the ones the graph was built from | spans of one reading used on another |
| CD-15 | low | `CodeGraph::check` takes quadratic time on one long parent chain: 200,000 symbols are not checked in 10 s (a debug build) | each step of a walk searches the walk so far |

**What was done.** CD-1 to CD-3: one constant, `bounds::MAX_DEPTH` (128), for delimiter nesting, manifest value nesting and how deep one import or glob is followed into the next; past it a typed refusal. The token scan no longer starts a new count at a comma of a closure's parameters or after a block that the expression goes on past. CD-4: a bound on placements, a typed error. CD-5, CD-6, CD-12: results found inside a cycle are kept until the walk that found them ends; a glob of a module that neither globs nor binds the name is skipped. CD-7: skip sets are hash sets, and one declaration makes at most `MAX_C_DECLARATORS` (1024) symbols, past which the file is at file level; a cap and not a linear reading, because the recorded surface digest of each name holds the commas of all the others. CD-8: the second placement of a unit at a path is dropped. CD-9: the `[lib] name`. CD-10: an inline module's body digest is fed by its items as they are rendered. CD-11: narrowed. CD-13: one reader for every listed file of a tree (`contract_command::plain`); in `check` a listed path of the submitted tree that is no plain file is left out of its graph and reported as a difference, as before. CD-14: such a file is compared whole. CD-15: each symbol is walked once.

**Left as it is.** Names bound somewhere and globbed in many places still cost names times globs (CD-6). A module nested inside a function body is still rendered once for each module around it, within the depth bound (CD-10).

**What the faults reach.** `LinkedCode::build` runs `link` inside `om-loop`, also over the tree a subagent sent back. An abort there takes nothing: the handback is not accepted. It does stop the run. The smallest stack `om-harness-model` links on is that of a spawned thread, 2 MiB by default; the tests of the depth bound link on one.

**Math.** One float, the percentage that `link` prints (`main.rs`, `pct`). It decides nothing and is not encoded.

**Kept and why.** The reader of the TOML subset (no TOML dependency; it refuses what it does not know). `om-freeze` has its own manifest splitter for its boundary check: that one looks for names and keeps no values, and joining them would tie a check tool to this crate. The refusal of C-family files in a build without the feature. After CD-11 the compiler named no code that only tests reach, but for the private `segs_text`, which only `path_text` had called; both are gone.

**Run.** `cargo test -p om-code`: 165 passed, 0 failed, 1 ignored. With `--features c-family`: 212 passed, 0 failed, 1 ignored. Clippy with `-D warnings` clean with and without the feature. The tree at `e5ce33f2` links to the same graph bytes and indexes to the same facts before and after, and so do four older commits that hold recorded measurements (`99b69a3`, `16de2c2`, `5827e91`, `3c874dc`). The deepest delimiter nesting of a tracked file is 16 of 128 (`om-harness-model/src/acp.rs`); the longest chain is 1,999 of 4,096.

**Read.** All tests of the crate were read after the list above was made: none asserts nothing and none repeats another. `common.rs` builds a workspace in two helpers that overlap, and `oracle.rs` and `seam.rs` list the same enums; both left.

**Open questions for the owner.** None.
