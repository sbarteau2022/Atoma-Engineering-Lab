# om-code: SITREP

Crate 32 to 37 group, set F. Written 2026-12-29 on `e5ce33f2`, before any fix. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file (made from the graph built at `bf1cc8ba`; no file of this crate differs from that commit). Predictions: `evidence/crate-audit/om-code/PREREG.txt`.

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
| CD-11 | low | `link::path_text`, `link::segs_text`, `symbol_id`, `rust_unit` and `c_family_unit` are public and named by nothing outside the crate | left wide |

**What the faults reach.** `LinkedCode::build` runs `link` inside `om-loop`, also over the tree a subagent sent back. An abort there takes nothing: the handback is not accepted. It does stop the run.

**Math.** One float, the percentage that `link` prints (`main.rs`, `pct`). It decides nothing and is not encoded.

**Kept and why.** The reader of the TOML subset (no TOML dependency; it refuses what it does not know). `om-freeze` has its own manifest splitter for its boundary check: that one looks for names and keeps no values, and joining them would tie a check tool to this crate. The refusal of C-family files in a build without the feature. Nothing was found dead.

**Run.** `cargo test -p om-code --features c-family`: 195 passed, 0 failed, 1 ignored. Clippy with `-D warnings` clean with and without the feature.

**Not read or not shown.** Of the tests only `hostile.rs` was read whole; its families of chains never put a comma inside a closure's parameters or an operator after a block, which is why CD-1 passes them.

**Open questions for the owner.** None needs an answer before the fixes. Two change what is refused: CD-1's fix may refuse a long expression that parses today (no tracked file may be among them), and CD-4's needs a bound on placements, as a typed error.
