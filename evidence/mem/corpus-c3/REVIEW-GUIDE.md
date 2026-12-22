# Reading guide for the corpus c3 refactor diffs (for the independent reader)

**Update 2026-12-22 23:30Z:** six splits listed below are no longer in the code (s004, s031, s035, s038, s068, s078): main rewrote their functions and the four files were taken from main. 72 diffs remain, 31 of them splits. The `om-server` argument parser note below no longer applies. The counts under "look at first" were taken with all 78 in.

Written by the author of the merge, 2026-12-22. It is a map, not a review: nothing here says a diff is correct.
The code change is commit `642fd716` (78 diffs squashed) plus the follow-ups named at the end. Each session's own
diff against the pin is `evidence/mem/corpus-c3/diffs/sNNN.patch`, its task and files are in `APPLIED.txt`.
A `*` marks a diff whose conflict hunks were resolved by hand; those deserve the closest read.

## What was checked, and what was not

Checked on every touched crate after all 78 were in: `cargo check --all-targets`, the crate's tests
(2,594 passed, 0 failed, 21 ignored), `clippy -D warnings`, `fmt --check`; the workspace compiles on all
targets; CI's feature builds (`edge`, `c-family`, `upstream-tls`, `tls,edge`) pass clippy; the gate's
`om-freeze` checks and `verify` pass. CI was green on `fa804bf6` and `fcfc8487`.

Not checked: no person or independent agent has read any diff for behaviour. Passing tests are the only
evidence that behaviour is unchanged.

## Suggested order: three passes

**Pass A, 32 dedupes that touch only test code** (lowest risk; the question is whether a test still asserts
what it did).

| Crate | Sessions |
| --- | --- |
| om-harness-model | s005 s016* s019* s021 s029* s042* s050* s059 s071* s074* s089* |
| om-drive | s009 s017 s023* s026* s027* s053 s079* s096* |
| om-server | s001 s012 s013 s030* s037* s076 |
| om-harness | s007 s011 s082* s095 |
| om-intel | s036 s058* |
| om-discover, om-intel | s075 |

**Pass B, 9 dedupes that touch non-test code** (a duplicated function replaced by one shared copy; the
question is whether the two copies were really identical).

| Crate | Sessions |
| --- | --- |
| om-drive | s002 s039* |
| om-freeze | s067 s087* |
| om-harness | s028 s052* |
| om-harness, om-ir | s057 |
| om-core | s015 |
| om-sched | s006 |

**Pass C, 37 splits of one long function into helpers** (the question is whether order of effects, early
returns and error paths are the same).

| Crate | Sessions |
| --- | --- |
| om-harness | s044 s045 s049 s051 s054 s091 |
| om-ir | s020 s024 s048 s055 s093 |
| om-sched | s031 s046 s061 s068 |
| om-server | s035 s038 s060 s088 |
| om-discover | s004 s008 s010 |
| om-frontier | s014 s025 s056 |
| om-reuse | s043 s077 s094 |
| om-code | s003 s070 |
| om-bench | s040 |
| om-drive | s078 |
| om-engine-sys | s065 |
| om-freeze | s041 |
| om-intel | s072 |
| om-regulator | s086 |
| om-torus | s063 |

## Things a reader should look at first (found by counting, not by reading)

- **Assertion lines.** Across `642fd716`, 38 lines starting with `assert` are removed and 14 added; no
  `#[test]` is removed or added. The difference should be assertions that moved into a shared helper. A
  reader should confirm none was dropped, above all in the hand-merged test dedupes.
- **Public surface grew.** About 20 new `pub fn` or `pub struct` items appear in non-test code, mostly helpers
  of splits (`om-freeze`: `check_ledger_*`, `parse_ledger_table`, `ledger_columns`, `LedgerRowContext`,
  `git_is_shallow`, `workspace_root`; `om-reuse`: `parse_mem1_args`, `run_mem1_seeds`, `print_mem1_*`;
  also `tagged`, `put_bytes`, `hex_lower`, `argv_digest`). A helper of a split should usually be private.
- **Five new `#[allow(clippy::too_many_arguments)]`.** A split that needs this attribute moved a long
  function's locals into a long parameter list; whether that is an improvement is a judgement.
- **`om-server` argument parser.** s035 turned the flag parser's locals into fields of a
  struct. Main's `--efe-beta` arm, added later, was repointed at those fields by hand (`1647ac18`).
- **`om-reuse` is touched** (s043, s077, s094). R-051's numbers came from the binary built before this
  change; a reader may want `om-reuse mem2d` rerun on c3 to confirm identical output (about 40 minutes).

## Changes made by hand, outside any session's diff

- `om-server/tests/text_routes.rs`, `transport.rs`: a second `mod common;` removed, imports repointed.
- Six `om-harness/tests/suite/agent_*.rs` files: `replays` imported from `agent_kit`.
- `om-drive/tests/common/mod.rs`: a duplicated `background` removed.
- `om-harness-model/tests/suite/loop2_options.rs`: `DirStore` import restored under `cfg(feature = "edge")` (`0fcf802c`).
- Provenance lines added to `om-freeze/tests/common/mod.rs` and `om-server/tests/common/serve.rs`; three
  unused helper modules under `om-intel/tests/` removed (`fa804bf6`).
- Unused imports removed by `cargo fix` after the hand merges.

## Left out, for the record

16 splits whose function changed on main after the pin, and s062 and s085, which failed their own clippy or
fmt. They are listed in `APPLIED.txt`.
