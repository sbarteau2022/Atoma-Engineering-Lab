# om-private: SITREP

Crate 11 of the sweep. Written 2026-12-28 on `27b130ec`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-private/PREREG.txt`.

**Goal.** One rule for files and folders only their owner's account can reach, with every answer true on every system it compiles for.
**Dependents.** om-ares, om-core, om-drive, om-gate, om-harness-model, om-mind, om-ple, om-report, om-seal, om-server, om-times.
**Compatibility.** The public functions, their types and the meaning of each answer stay. Refusal words that a dependent's test reads stay.
**Trust boundary.** Other accounts of the machine, and commands the process itself ran as the same user. Not root.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| PRI-1 | medium | on macOS a folder or file can carry an access list that gives another account rights while its mode reads 0700 or 0600, and a folder's list is inherited by what is made in it; the crate looks at the mode alone | the mode is not the whole of who may read there (on Linux the mask shows in the group bits) | P1 |
| PRI-2 | medium | on a system that is not Unix every check answers yes without looking (about 90 lines) | the crate compiles where it has nothing to offer; the project's rule is to fail loud | P1 |
| PRI-3 | low | random bytes come from a device file with a check that it is one; it fails where no file can be opened or `/dev` is bare | older than the one system call both systems have (`getentropy`) | P1 |
| PRI-4 | low | who owns a file, its kind, its second names and its mode are asked in four places with four wordings (`own`, `open_own`, `append_own`, `this_account_s`) | grew by review finding | P1 |
| PRI-5 | low | one source file of 1,421 lines for three jobs: folders, files, the process | grew by packet | P1 |
| PRI-6 | none | a folder above that a group may write is taken | a stated choice (crate doc): many systems give every user a group of their own, and the rule cannot tell such a group from a shared one | none |

**Math.** None. Whole numbers only.

**Found later** (while fixing, and by the review):

| Id | Severity | Finding |
|---|---|---|
| PRI-7 | medium | the way to a new folder was looked at before the folder was made and not after, so a parent swapped in between was not seen |
| PRI-8 | medium | on Linux an access list on a folder above can let another account rename the record away; the mode does not name it |
