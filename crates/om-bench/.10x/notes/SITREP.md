# om-bench: SITREP

Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-bench/PREREG.txt`.

**Goal.** The measurements behind the geometry of an address: PR-MEM-3 hyperbolicity with its controls, code-graph extractor and reader (`mem3`), the curvature fits of PR-SIG-1 (`signature`) and the width fits of PR-DIM-1 (`dims`). It is not a timing benchmark: it has no clocks, percentiles or pairing.

**Dependents.** `om-reuse`. §8.7 kind: tool.

**Compatibility.** The `om-edges 1` file, the `om-bench mem3 raw 1` and `om-bench dim raw 1` lines, and the recorded files under `evidence/mem3` and `evidence/mem`. No recorded result is to change.

**Trust boundary.** Untrusted: edge files, raw files given to a reader, and the source trees the extractor reads.

Each finding below was run unless it says otherwise.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| BE-1 | high for the gate | A NaN lets the reader open K-CODE. In a copy of `run-v4`, corpus `h` set to 999 reads FLATTER, K-CODE closed. With every random `h` also set to NaN it reads TREE-LIKE, K-CODE open: the band is empty and every value is "below" it. | `f64::min` and `max` skip NaN; `parse_measure` accepts it |
| BE-2 | medium | A second `corpus` section replaces the first (999 first, the true block appended: TREE-LIKE). | `parse_raw` does not refuse a repeat |
| BE-3 | medium | `dim read` decides on one graph, or on one graph given three times: joined-c2 three times prints `decision WIDEN H8`. The block requires all three graphs. The recorded reading used three different files and is not affected. | `read` checks neither the count nor that the digests differ |
| BE-4 | medium | A 28 byte edge file (`nodes 4294967295`) aborts the process on its first allocation (exit 134). | One list per node before any bound |
| BE-5 | medium | `use ` followed by 200,000 `{` in a source file overflows the stack and aborts the extractor. | Unbounded recursion in the `use` tree parser |
| BE-6 | medium, recorded method | A swap of two edges that share a node can give back the same graph and is counted as accepted: 94 of 3,000 accepted swaps on the recorded `code-elle-worker` component. The matched control is mixed a little less than the block's "10 x edges accepted swaps". | `try_double_edge_swap` removes the old edges before testing that the new ones are not them |
| BE-7 | low, recorded method | TypeScript edges: `export const API = "./b"` counts as an import; an apostrophe in JSX text or a quote in a regular expression hides the next import; a dynamic `import(...)` that stands alone is missed (found with the planted faults; the module comment had said it was read). | A scanner that does not know these forms; bytes pushed as characters |
| BE-8 | low | `extract_checkout` follows a tracked link and reads its target (edge found through `a.ts -> real.txt`); `extract_commit_tree` reads the link's text (that half read from `git show`, not run). One commit can give two edge files. | Two readers of one tree |

**Kept.** `h` is two divisions of whole numbers, the same on every machine. The fits use `f64` with `acosh` and `exp` from the platform and are recorded per machine.

**For the owner.** BE-1 to BE-5 can be fixed with every recorded output unchanged (predicted, not yet checked). BE-6 and BE-7 change what a new run would build from the same input, so they change a recorded method: proposed to leave the code, and record both as known limits of the frozen blocks.

## After the fix

BE-1 to BE-5 and BE-8 are fixed, each with a test that failed before. BE-6 and BE-7 are stated in the module docs as limits, but for the non-ASCII path of BE-7, fixed in the round below. `dim read` now needs three graphs with different `edge_file_sha256` lines; an edge file declares at most 1,048,576 nodes. `prediction_block` moved into its test.

Predictions: A1 held and A2 held. Old and new give the same bytes for `mem3 read` of both recorded runs, `dim read` (equal to `evidence/mem/dim1/read.txt`), `sig read`, `mem3 extract-code` of this repository at `f031097f`, `mem3 measure` of the ten recorded graphs and `mem3 controls` of one (A3). A4 held: with the no-op swaps refused in a scratch build, 20 of 20 random controls of `code-elle-worker` differ and it still reads TREE-LIKE.

**Math.** The crate computes with `f64` and the platform's `acosh` and `exp`. It cannot state the float lint that `crate_math.toml` asks of a listed crate, so it is not certified and not listed.

## Fix round after the review of 2026-12-29

Fixed, each with a test that failed before: the readers refuse numbers no graph or fit can give and a repeated key, `mem3 read` counts the component in the edge file, `dim read` takes a digest only as 64 lowercase hex digits, the extractor reads names of any alphabet and does not panic on them, and its `git` takes no replaced object. `mem3 read` of both recorded runs and `dim read` print the same bytes as before.

`corpus_code::extract_sources` is public for the crate's integration tests only.
