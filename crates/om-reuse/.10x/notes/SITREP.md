# om-reuse: SITREP

Crate of the sweep, set E. Written 2026-12-29 on `e5ce33f2`, rewritten the same day after every line was read. Decisions and results go into
ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-reuse/PREREG.txt`.

**Goal.** The offline programs behind the memory preregistrations: a corpus made from recorded sessions, and the simulators and lookup arms run on it. No served path runs them.
**Dependents.** none (a binary).
**Compatibility.** The corpus file and the printed lines that records under evidence/ quote. ONE_MIND's frozen blocks name the commands, so every command stays.
**Trust boundary.** Corpus files, recorded sessions, a code repository and the arguments, all local.

| Id | Severity | Finding (each seen by running the program, unless said) | Root cause | Packet |
|---|---|---|---|---|
| REU-1 | low | the corpus reader cuts numbers to 32 bits without a word: a token id of 4294967297 and a span end of 4294967298 are accepted | `as` casts in corpus.rs | P1 |
| REU-2 | low | `mem4-sched --budget-gb 18446744074` runs as a budget of 290448384 bytes; `mem1 --slots 4294967296` prints slots=0; a `--mean-gap-ms` or `--prefill-us` near 2^63 wraps to another schedule, all with exit 0 | unchecked products and casts | P1 |
| REU-3 | low | `mem4` panics on a corpus with no session, `mem1` on a session with no request, `mem2 --arms` when no held session has a scored lookup; `pieces` prints NaN for 0 tokens and a negative time for a negative fit | cases not asked | P1 |
| REU-4 | closed | which commands stay: all of them (the record must run again) | | |
| REU-5 | low | the BM25 weight is written twice, the SHA-256 and hex helpers twice, the bootstrap, the excluded-session block and the guards several times over | copies | P1 |
| REU-6 | medium | a reply body that is cut or gone is left out without a word by mem2 and the tools on the same reader, and the printed numbers move: on c1, one reply of s01 cut to 40 bytes turns `budget 2048`, 5 lookups, into `budget 3072`, 4 lookups, exit 0 | reads.rs takes "cannot read" for "the call was refused"; the relay's record, which says which calls were answered, is not read. The corpus command notices, by counting against the telemetry | P1 |
| REU-7 | low | an option a command does not know is ignored (`mem1 --capacty 1000` runs on the default), a value that is not a number is replaced by the default (`mem4-sched --in-turn x`, `--piece 5x2`), `corpus` takes a split word `dve` as held, drops a folder written after an unknown flag, and writes an empty corpus from no folder | each command reads its own arguments, loosely | P1 |
| REU-8 | low | `sig2 run --only nope` exits 0 having done nothing; `sig2 read` takes a raw file without its component_nodes line as 0 nodes and prints a reading | cases not asked | P1 |

Suspected, not proved, not counted: the ln, log2, powi and cos of the platform enter mem2, mem2c, mem2x and helix0, so another machine might print other digits.

**Seen beside the faults, not this crate's to fix.** Corpus c1 no longer rebuilds byte for byte from its sessions (PR-MEM-1 says it does): tool results that hold the text of a chat marker are now read as plain text by the server's chat reader. The recorded analyses read the committed corpus.txt.gz, which stays. Corpus c3-24 and c3-b rebuild byte for byte.

**Frozen text against code.** PR-MEM-1, 2, 2B, 2C, 2D, PATH-1 and PR-SIG-2 and the piece plan were compared with their arms. No arm was found that computes something else than its text. PR-MEM-2E is a draft. In PR-SIG-2 the wording of the typed rewiring can be read two ways; the committed control files settle which was run.

**Math.** The scheduler runs (mem4_sched) are integers. The arms, the simulators, the fits and the bootstrap use f64. No result decides anything at run time; they decide the verdicts written in the preregistrations.

**Read.** All of the source and its inline tests.
