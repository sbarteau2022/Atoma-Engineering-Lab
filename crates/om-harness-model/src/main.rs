//! `om-loop`, the harness command: runs the agent loop on a task against a
//! served chat route (`om-server`, or another OpenAI-compatible endpoint) and
//! writes down everything that happened.
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried. Until 2026-12-17 it was the example `om-loop-record`; the
//! runs in `evidence/m1/harness/` name it so.
//!
//! ```text
//! om-loop --endpoint http://HOST:PORT --model NAME --out DIR
//!                (--token-ceiling N | --tokens-unlimited)
//!                [--context-window N] [--api-key-env VAR]
//!                [--max-turns N] [--max-tool-calls N] [--wall-seconds N]
//!                [--shell-seconds N]
//!                [--model-call-seconds N] [--max-output-tokens N]
//!                [--temperature-milli N] [--seed N] [--cancel-file PATH]
//!                [--no-executor] [--executor-label LABEL] [--no-lane]
//!                [--archive-trigger-permille N --archive-keep-turns N]
//!                [--verifier engineering_verify]
//!                [--mcp-server PATH --mcp-server-sha256 HEX --mcp-tool NAME...
//!                 [--mcp-arg VALUE...] [--mcp-env KEY=VALUE...] [--mcp-env-from KEY=VAR...]
//!                 [--turns-tool NAME]
//!                 [--mcp-tool-from-turn NAME=N...]]
//!                [--mcp-url URL [--mcp-key-env VAR] --mcp-tool NAME...] [--judge NAME...] [--campaign NAME]
//!                [--hooks] [--tap [--whole-replies]] [--keep-steps] [--from RUN --from-turn N] [--seal] [--governed | --governor-acts FILE] [--build-tool NAME...] [--stall-limit N]
//!                [--memory DIR [--memory-recall-k N]]
//!                [--reset-trigger-permille N [--reset-budget-permille N]
//!                 [--readback-limit N]]
//!                [--turns FILE] [--text-yields] [--no-builtin-tools]
//!                [--code [--code-max-seams N]]
//!                [--summary-grace-seconds N]
//!                [--library URL --library-collection NAME [--key-env NAME]
//!                 [--ca FILE] [--library-hits N] [--library-bytes N]
//!                 [--library-timeout-ms N]]
//!                [--coord-agent NAME --coord-spool DIR --coord-wait-ms N
//!                 [--coord-on-silence own|close] [--coord-max-redesigns N]
//!                 [--coord-same-approach N] [--coord-nudges]]
//!                TASKFILE
//! ```
//!
//! `TASKFILE` is the task text (UTF-8), message 1 of the run. With no plan
//! option the plan this recorder builds is fixed and small: the tool
//! `finish` and one tool, `shell`, which runs `/bin/bash -o pipefail -c
//! <script>` (`om_harness_model::shell` says why) with only `PATH`, `TMPDIR` and what `--shell-env` names set, in a scratch directory (`DIR/work`). It is confined in two layers
//! (finding H-05; `executor_lines` says each, and `run.txt` states both), so
//! run the recorder only where a model with such a shell is acceptable. The token
//! ceiling must be stated, a number or explicitly unlimited (C50 b). The
//! endpoint's context window comes from `--context-window` or from the
//! endpoint's `/v1/models`, where `om-server` reports it; the run does not
//! open without one (C103 a).
//!
//! What it asks when not told otherwise: temperature 0, and replies of at most
//! a quarter of the context window or 2048 tokens, whichever is less, so that
//! the window also holds the task and the turns.
//!
//! Every call is sent in a lane (packet SC-3, `om_harness_model::run_lane`):
//! interactive, with the run's workflow id taken from the plan digest. This
//! loop is the root agent; fan-out to sub-agents, whose calls would be
//! background, is not built. `--no-lane` sends no `lane` member, for an
//! endpoint that refuses members it does not know (`om-server` reads it,
//! `om-server relay` drops it, OpenAI's own API refuses it).
//!
//! `--library URL --library-collection NAME` (packet LIB-PORT) gives the
//! model the tool `library_query`, which asks the hosted research library
//! (`om-hosted`, by the rules of `om-loop library query`): `URL` is `https://`
//! (a build with the feature `hosted-tls`), or plain `http://` to a loopback
//! host only; `--key-env NAME` names the variable holding the key, whose value
//! is never printed, logged or recorded; `--ca FILE` adds trust roots. The
//! plan is version 16 and carries the library's identity, its host and the
//! bounds `--library-hits` (of one query; 8, 1 to 64) and `--library-bytes`
//! (one answer's text; 8192, 256 to 262144). A query is asked once. A library
//! that cannot be reached is shown to the model as a fixed text and recorded,
//! and the run goes on. Replay answers from the store, never the network.
//!
//! `--no-executor` gives the engine nothing to run a call with: every `shell`
//! call is refused at the gate (G-HAR-1). The plan is the same.
//!
//! `--executor-label LABEL` (packet DISPATCH-ID) makes the shell executor's
//! identity bind LABEL, a stable name the caller holds for the scratch
//! directory, in place of the directory's absolute path (the scheme
//! `om-harness-process-executor-v2`, `ProcessExecutor::labelled`). The script
//! still runs in `DIR/work`, and the run's chain no longer depends on where
//! DIR is, which `om-loop dispatch` needs of a child: it gives each the
//! slice's path under its own output directory. A label that is empty,
//! absolute, holds a `..` component or a NUL is refused before anything is
//! written, and so is the option beside `--no-executor`. `run.txt` names the
//! scheme and the label.
//!
//! # Plan options (packet HW-1)
//!
//! With none of them the plan has none of their policies. A run of the
//! build before them (`evidence/harness/hw1/defaults-2b606f5/`) replays, and
//! `tests/suite/hw1_options.rs` holds what today's plan and requests added
//! since.
//!
//! - `--archive-trigger-permille N --archive-keep-turns K` (both, or
//!   neither): the context archive of packet PH-1. The plan carries an
//!   archive policy that triggers at N thousandths of the window (1 ..= 900,
//!   the window stop) and always keeps the last K assistant turns whole, and
//!   it offers the tool `recall` (integers `archive` and `message`), which
//!   reads an archived message back exactly from the store.
//! - `--verifier engineering_verify`: the checker after `finish` of packet
//!   PH-2. `finish` is then a request: its summary is the engineering
//!   manifest (JSON), the checker (`om_harness_mcp::EngineeringVerifier`)
//!   must pass it before the run ends, and its findings are shown to the
//!   model otherwise. The loop is `run_loop_verified`. `handback`, with the
//!   three `--contract` flags, is a governed child's (GOVERN-2, `handback`).
//! - `--mcp-server PATH --mcp-server-sha256 HEX --mcp-tool NAME...`: tools of
//!   an MCP stdio server (`om_harness_mcp::McpClient`). The program is pinned by
//!   the SHA-256 of its file and runs in `DIR/work` with only `PATH` in its
//!   environment (but see `--mcp-env` below). Each named tool must be in its
//!   `tools/list`; it is offered under that name with parameters read from its
//!   `inputSchema` (`om_harness_mcp::tool_offer`; what that cannot state
//!   exactly is refused; a string that states no `maxLength` is bounded at
//!   16384 bytes and an array that states no `maxItems` at 1024 items; a tool
//!   with a number, enum, array, object, default or format makes the plan
//!   version 13, packet HAR-OFFER), and granted `--max-tool-calls` calls, 30
//!   seconds (or the wall budget, if less) and 1 MiB of output a call. With
//!   `--no-executor` the server is still asked for its listing, so the plan is
//!   the same, and nothing is attached. `--mcp-url URL`: [`om_harness_model::mcp_http`].
//! - `--judge NAME` (repeatable) and `--campaign NAME`: after the run, the
//!   campaign judges of packet PH-2 are asked of the run's campaign receipt,
//!   built from its record ([`om_harness_model::campaign`] says which field
//!   comes from where, and which are missing). Each verdict is a line of
//!   `run.txt`; a refusal is a recorded result, not a failure of the
//!   command. Judges that compare two runs are refused.
//!
//! # Run policy options (packet LOOP-2)
//!
//! Each is opt-in, as the HW-1 options are, except the hooks and the times
//! log, which every run has since packet TAP-ON: with none of the others the
//! plan is the one the options above make with `hooks` set.
//!
//! - `--hooks`: the loop reads the run control after each model attempt and
//!   after each tool returns (the readings give the latencies `om-loop index`
//!   projects) and records `om-server`'s `x-om-request-id` when an answer
//!   carries one.
//! - Every run is timed (packet TAP-ON, 2026-12-25; no off switch): the
//!   hooks above are always on and each model call is timed in
//!   `DIR/times.log`. A reply is asked for whole, as before, and its time to
//!   first token is written absent with the reason; `--tap` asks for a
//!   stream, which gives it where the endpoint streams. `--hooks` and
//!   `--whole-replies` are taken and change nothing.
//! - `--keep-steps` (packet STEP): the files as they stood before each model
//!   call are kept beside the chain, which does not say so
//!   (`om_harness_model::steps`); `om-loop step` opens the finished run.
//! - `--from RUN --from-turn N`: goes on from the start of that turn.
//! - `--seal` (packet SEAL, plan version 21): every model attempt records what
//!   served it: `x-om-request-id`, and om-server's `x-om-record` and
//!   `x-om-ticket` when the driver admitted the request (recorded as absent
//!   otherwise). `om-seal` joins these to the server's run record. With
//!   `--hooks` it replaces the request id `--hooks` alone records.
//! - `--governed` (packet GOV) or `--governor-acts FILE` (packet GOV-ACT,
//!   needs a reset trigger): [`om_harness_model::regulate`]. The first only
//!   records its verdicts; the second picks the run's reset trigger and acts.
//! - `--enrol-mind MIND` (packet CIRC-1): once the run is written and replays,
//!   [`om_harness_model::enrol::enrol_at_close`]: when it ended in an accepted
//!   finish its own verifier passed, its text atoms go to `DIR/enrol/` and are
//!   minted in MIND. Any other run enrols nothing; `run.txt` says which
//!   (`enrol:`). A run that ends in an error enrols nothing.
//! - `--papers DIR`, `--cite-judge FILE`, `--cite-items FILE` (packet CITE-1,
//!   [`om_cite`]): a pinned paper library the run reads and cites, a second
//!   model that judges what it cited, and that judge's own run. The fields of
//!   `Args` with those names say what each does.
//! - `--build-tool NAME` (repeatable): research, hypothesize, build. The plan
//!   offers `note_research` (finding, question, source) and
//!   `state_hypothesis` (claim, refuted_if, test); a call of a named build
//!   tool is refused until the run holds a research record and a hypothesis
//!   record, and the refusal names what is missing. NAME must be a tool the
//!   plan declares (`shell`, `recall`, an `--mcp-tool`).
//! - `--stall-limit N` (needs `--verifier`): fail forward. Every `finish` is
//!   an attempt at the verifier's gate; `finish` then takes `answers` (the
//!   attempt it answers, 0 for the first), `cause` and `changes` beside
//!   `summary`. The same approach at the same gate is refused naming the
//!   earlier attempt's receipt, and after N stalled attempts the run closes
//!   as `Stalled`.
//! - `--memory DIR` and `--memory-recall-k N` (default 5, 1 ..= 32): the
//!   embedded short-term memory (`om-memory`'s shard at DIR, named
//!   `short_term` in the plan), offered as `memory_commit` (summary) and
//!   `memory_recall` (query). Every answer is kept in the run's store by
//!   digest, so the run replays with DIR deleted. Needs the build feature
//!   `edge`; without it the run is refused before anything is written.
//!
//! # Reset options (packet CTX-1b)
//!
//! Opt-in as well: with none of them the plan is byte for byte the one the
//! options above make.
//!
//! - `--reset-trigger-permille N` (1 ..= 900, the window stop): when a turn
//!   starts with the last request at N thousandths of the window or more,
//!   the loop writes the situation report of the run so far, stores it,
//!   and replaces the whole history with it: the next request holds the
//!   system message, the tool schemas and the report, nothing else. With
//!   `--memory` the report is also committed to the short-term memory. The
//!   plan offers `restate` (`goal`, `gates`, `attempts`, `next_step`): the
//!   first call after a reset must be it, and it is checked against the
//!   report's facts; and `report_recall` (`cut`), which reads a section the
//!   report cut back from the stored facts, uncut. Refused beside
//!   `--archive-trigger-permille`: one run replaces its history one way.
//! - `--turn-start-reset-permille N` (below the trigger; needs `--turns`):
//!   the trigger before the first request of a new user turn, where the
//!   worker has just answered and a reset interrupts no work (plan version
//!   25). It counts the output allowance, which alone may not reach it. When
//!   its report does not fit, the run goes on without the reset. Not beside
//!   `--governor-acts` or `--governed`.
//! - `--reset-budget-permille N` (default 100, 1 ..< the trigger): the share
//!   of the window the report may take, in tokens; the report's bytes are at
//!   most 4 per token of it (`om_harness::ir::harness_loop::REPORT_BYTES_PER_TOKEN`).
//!   A report that cannot be rendered within it closes the run as
//!   `ReportUnrenderable`.
//! - `--readback-limit N` (default 3, 1 ..= 8): wrong readbacks of one reset
//!   before the run closes as `ReadbackFailed`.
//!
//! # Workspace and graph options (packet CTX-2)
//!
//! Opt-in as well: with none of them the plan is byte for byte the one the
//! options above make.
//!
//! - `--workspace DIR --workspace-commit HEX` (40 or 64 lowercase hex
//!   digits; each needs the other): the plan names a workspace called
//!   `workspace` at that commit (version 6 of the plan; version 7 when it
//!   carries exclusions, which it does by default, see below) and offers
//!   `file_read` (`path`, and optional `first` and `last` lines): it reads
//!   one file under DIR by its relative path. The loop refuses an absolute
//!   path, a `..` component, a path that is not canonical and an excluded
//!   path before DIR is asked; DIR refuses every path with a symbolic link
//!   in any component (a link to a file inside DIR included, packet CTX-3),
//!   one that is not a regular file, a missing one and one over 4 MiB, and
//!   checks after opening a file that it is the file it checked (device and
//!   inode). Every refusal is receipted. Each file's bytes are stored by digest, and its
//!   key is SHA-256 of `"om-file-v1" 0 path 0 commit 0 bytes`. DIR's own
//!   path enters neither the plan nor the record, and the commit is
//!   declared, not checked against DIR.
//! - Exclusions (packet CTX-3). Whenever `--workspace` is given the plan
//!   carries the default set, so a `--workspace` plan is version 7: the
//!   component names `.git`, `.env`, `.ssh`, `.aws`, `.npmrc` and
//!   `.netrc`, components beginning `.env.`, `id_rsa` or `id_ed25519`, and
//!   components ending `.pem` or `.key`. `--workspace-exclude PATH`
//!   (repeatable) adds a canonical path, which refuses that path and every
//!   path under it; `--workspace-exclude-name NAME` (repeatable) adds a
//!   whole component name; `--workspace-no-default-excludes` drops the
//!   default set (with no other exclusion the plan is version 6 again). The
//!   match is exact, per `/`-separated component, with no globbing
//!   (`om_harness::ir::harness_loop::Exclusion`). The loop refuses an excluded path
//!   before DIR is asked, so its bytes never enter the record, a pinned
//!   file or a manifest.
//! - `--slice DECOMP --slice-name NAME` (packet CTX-3; each needs the other,
//!   and both `--workspace`): scopes the run to one slice of a decomposition
//!   (`om_harness::agent::slice`). Before the run opens, the workspace's
//!   manifest under the run's exclusions must be the decomposition's base, and
//!   the dispatch check must pass; a refusal exits 1 before anything is
//!   written. The plan (version 7) carries the slice's name, the
//!   decomposition's and the resolved slice's digests and its rules.
//!   `file_read` of a path in neither its interior nor its boundary is refused
//!   before DIR is asked; the work graph marks each file `[interior]` or
//!   `[boundary]`; the report names the slice. Writes inside the run are not
//!   policed: what a slice changed is judged by `om-loop slice submit`.
//! - `--graph-depth N` (1 ..= 4; needs `--workspace` and
//!   `--reset-trigger-permille`): at each reset the loop builds the run's
//!   work graph (proven links over the record and file identity; not a
//!   parsed code graph), walks N proven links from the open work, puts the
//!   links it walked first in the report, and hands in each file version it
//!   reached whole, after the system message and before the report, in path
//!   order. The plan offers `graph_walk` (`node`, `link`): the proven links
//!   of one type out of and into one node.
//! - `--code` (packet CODE-4; needs `--workspace`): before the run the command builds the code graph of
//!   the workspace as it stands (`om-code`'s index and link over every path
//!   listed under the run's exclusions, read through the workspace port; no
//!   compiler). The plan is version 10: it names the graph's digest and offers
//!   `symbol_read` (`path`, `name`: one symbol's source with its span and
//!   digests) and `seam_walk` (`path`, `name`: the sites a change to that
//!   symbol's surface reaches, by class, at most `--code-max-seams N` of them,
//!   1 ..= 4096, default 256). Under `--slice` the graph is still the whole
//!   workspace's: the slice scopes which symbols may be asked about, and a
//!   version 2 decomposition (one that names symbols) is checked against it. A
//!   symbol whose file's bytes are no longer the graph's is refused as stale.
//!   C-family files are parsed only by a build with the feature `c-family`;
//!   without it they are at file level, and `run.txt` counts them.
//! - `--graph-file-budget-permille N` (default 200; needs `--graph-depth`):
//!   the pinned files' share of the window, at 4 bytes per token. With the
//!   report's share it must stay under the trigger. Files past it are cut
//!   and named.
//! - `--symbol-pins` (packet CODE-PIN; needs `--code` and `--graph-depth`,
//!   and so `--workspace` and `--reset-trigger-permille`): the plan is version 15, and a reset hands in each
//!   file its walk reached by the symbols the record proves the run read in
//!   that file version (each span checked against the file's bytes, a symbol
//!   inside another shown by the outer one), as one message: a header naming
//!   the path, commit, key and size of the whole file, then each symbol's
//!   name, byte and line span and digests, then its bytes. The file is pinned
//!   whole, the case named, when no symbol of it was read (`no_symbol_read`),
//!   when a symbol call of it was refused as file level only and none was read
//!   (`file_level_only`), when a symbol of the path was read in another
//!   version or a stale refusal names this one (`stale`: the bytes are not the
//!   graph's), and when the symbol message would not be smaller (`no_saving`).
//!   The file budget is spent on the message pinned, in the same order and
//!   with the same cut. The report puts one line per pinned file first in its
//!   work graph section, and `run.txt` adds, per handed file, `symbol_pin:
//!   reset=R key=K
//!   rule=symbols(N)|whole_no_symbol_read|whole_file_level_only|whole_stale|whole_no_saving
//!   pinned_bytes=P whole_bytes=W saved_bytes=S` and per reset `symbol_pins:
//!   reset=R files=F pinned_bytes=P whole_bytes=W saved_bytes=S cut=C`.
//!
//! # User turns (packet HAR-TURN)
//!
//! Opt-in as well: without it the plan is byte for byte the one the options
//! above make.
//!
//! - `--turns FILE` (once): the user turns after the task, in the text
//!   format of [`om_harness_model::turns_file`] (no JSON): the line
//!   `om-loop turns v1`, then for each turn a line `turn N LEN` and exactly
//!   LEN bytes of UTF-8 and a line feed, N counting from 2 (the task is turn
//!   1). The file is read and checked before anything is written; a fault
//!   exits 1 naming the byte offset and the turn. The plan (version 8)
//!   lists the turns and offers `yield_turn` (an optional `reply`): called
//!   alone, it hands the turn back, and the next turn from the file follows
//!   its result; with none left the run closes as `TurnsDone`. `finish`
//!   still ends the whole run. Refused beside `--archive-trigger-permille`,
//!   which would archive the session's earlier turns out of the history;
//!   `--reset-trigger-permille` keeps them in its report. The other turn
//!   source this command offers is an MCP tool, `--turns-tool` below.
//!
//! # Text yields and a turn tool (packet HAR-YIELD)
//!
//! Opt-in as well: without these options the plan is byte for byte the one
//! the options above make, and `run.txt` holds no line about them.
//!
//! - `--text-yields` (needs `--turns` or `--turns-tool`): a reply with no
//!   tool call that the output limit did not cut is the end of the model's
//!   answer to the user's current message. Its text is handed to the turn
//!   source (an empty text as the empty string), the chain records it in a
//!   `TextYield` entry, no idle notice is given and the idle count is not
//!   raised, and the next user turn follows the assistant message as a user
//!   message (nothing earlier in the history changes). With no turn left the
//!   run closes as `TurnsDone`. A cut reply is not a yield (it gets the
//!   truncated notice as before), nor is a reply with calls, a reply that
//!   reaches the token ceiling (the run closes `TokenCeiling`), a reply when
//!   a readback after a reset is due (`--reset-trigger-permille`: it is idle
//!   and gets the idle notice, as before), or the summary reply after the
//!   wall (the run closes `TimeBudget`). The plan is version 12: version
//!   11's policy with an explicit turn end. It offers no `yield_turn`, and its system
//!   message has one sentence more, which says that a reply with no tool
//!   call hands the turn back. `finish` still ends the whole run.
//! - `--turns-tool NAME` (needs `--mcp-server`; refused beside `--turns`,
//!   beside an `--mcp-tool` of the same name and beside
//!   `--archive-trigger-permille`): the user turns after the task come from
//!   the server's tool NAME, which must be in its `tools/list` and is never
//!   offered to the model. NAME is the plan's turn port name, so it must be
//!   1 to 64 bytes of `[A-Za-z0-9_-]`. When the model yields turn N - 1 (by
//!   `yield_turn`, or by a text reply under `--text-yields`) the tool is
//!   called with the arguments `{"index":N,"reply":"<text>"}` (N from 2;
//!   canonical compact JSON). Its result text must be exactly
//!   `om-loop turn v1` and a line feed followed by the turn (at least one
//!   byte, UTF-8, at most 1 MiB), or exactly `om-loop turns end v1` and a
//!   line feed, which ends the session (`TurnsDone`). A failed call
//!   (`isError` or a JSON-RPC error), a timeout (30 seconds, or the wall if
//!   less), an answer over 1 MiB and every other text close the run as
//!   `TurnSourceFailed`, with the words in `run.txt`'s faults
//!   (`om_harness_mcp::turns` states the contract exactly). Each `UserTurn`
//!   entry records the port's identity, which binds the server's identity
//!   (program SHA-256, arguments, environment, working directory, tool
//!   list), the tool's name and id and the call limits; `run.txt` states it
//!   on its `turns_tool` line. Replay answers from the record and starts no
//!   server. The server is shared with the `--mcp-tool`s: a fault of either
//!   ends the session for both. With `--no-executor` the turn tool is still
//!   called.
//! - `--mcp-arg VALUE` (repeatable; needs `--mcp-server`): one argument of
//!   the server's command line, in the order given.
//! - `--mcp-env KEY=VALUE` (repeatable; needs `--mcp-server`): one variable
//!   of the server's environment, which is otherwise cleared but for
//!   `PATH=/usr/bin:/bin:/usr/local/bin`; `--mcp-env PATH=...` replaces that.
//!   KEY ends at the first `=`; an empty KEY, a missing `=`, a NUL byte and a
//!   KEY given twice are refused. Not for a secret: VALUE is on om-loop's
//!   command line, where any local account reads it, and in `run.txt`.
//! - `--mcp-env-from KEY=VAR` (repeatable; needs `--mcp-server`): KEY gets
//!   the value of om-loop's own variable VAR, the way to hand the server a
//!   secret (packet HARDEN-1): it is on no command line and in no file of the
//!   run. A VAR that is not set, empty or not UTF-8 is refused by name. What
//!   the server prints or answers is recorded.
//!
//!   All three are part of the server's identity (every grant's executor and
//!   the turn port's), each a line of `run.txt` (`mcp_arg:`, `mcp_env:`,
//!   `mcp_env_from:`, quoted); of `--mcp-env-from` that is KEY and VAR only.
//!
//! # A tool offered from a later user turn (packet HAR-LATE)
//!
//! - `--mcp-tool-from-turn NAME=N` (repeatable; needs `--mcp-server` and a
//!   turn source, `--turns FILE` or `--turns-tool`): the server's tool NAME
//!   is declared and granted as an `--mcp-tool` is, and is offered only from
//!   user turn N on. NAME is the text before the last `=`, which must not be
//!   empty, and must be in the server's `tools/list` (checked once the
//!   server is started, before a plan is written); N is a whole number from
//!   2 (a tool offered from turn 1 is an `--mcp-tool`) and, under
//!   `--turns FILE`, at most one more than the turns the file lists (the
//!   plan check refuses a turn the session can never reach). Refused naming
//!   the option: no `=`, an empty NAME, an N that is not a number or is
//!   under 2, NAME given twice, NAME also given as `--mcp-tool` or as the
//!   `--turns-tool`, and no turn source. Each is refused before anything is
//!   written.
//!
//! # A session with only the task's tools (packet HAR-SUITE-TOOLS)
//!
//! Opt-in as well: without it the plan is byte for byte the one the options
//! above make, and `run.txt` holds no line about it.
//!
//! - `--no-builtin-tools` (needs `--text-yields`, and so a turn source, and
//!   at least one `--mcp-tool`): the plan declares neither of the two tools
//!   this command otherwise always offers, `finish` and `shell`. With no
//!   other tool option given, every request's tool list is exactly the
//!   `--mcp-tool`s (and each `--mcp-tool-from-turn` from its turn on). A
//!   tool another option adds (`--memory`, `--reset-trigger-permille`,
//!   `--workspace`, `--graph-depth`, `--code`, `--library`) is still
//!   offered: the flag removes the built-in pair, nothing else. The plan is
//!   version 18 (`TurnPolicy::no_finish` and `LivePolicy::read_before_end`).
//!   - **How the run ends.** When the turn source ends (`TurnsDone`), at
//!     the wall, at a budget (turns, tool calls, tokens), at the context
//!     stop, at the idle limit or on a cancel. The model cannot end it: a
//!     call it names `finish` or `shell` is a call of a name the plan does
//!     not declare, refused as unknown like any other, and the session goes
//!     on to its next user turn.
//!   - **The texts.** The system message and the notices of this plan name
//!     no tool: the system message drops "working in a scratch directory"
//!     and "call finish on its own", the time warning says "Answer soon.",
//!     the idle notice (given only while a readback after a reset is due)
//!     says a call is due, and the repeat warning stops at "Try something
//!     different." The time-up and truncated texts are the ones every plan
//!     has. Every other plan keeps its texts byte for byte.
//!   - **The executor.** No shell executor is made, so the run binds no
//!     process executor's identity: the plan's grants name the MCP
//!     server's tool executor (the server program's digest, its arguments
//!     and its environment), and that is the one executor a call can reach.
//!     `DIR/work` is still made and is the MCP server's working directory.
//!     `--no-executor` still attaches nothing, and every call is refused.
//!   - **Refused, naming both options, before anything is written:**
//!     without `--text-yields` (which itself needs `--turns` or
//!     `--turns-tool`); with no `--mcp-tool` (the first request would offer
//!     no tool); beside `--verifier` and `--stall-limit` (each judges a
//!     `finish`); beside `--executor-label` (it names the shell executor);
//!     beside `--build-tool shell`. `--hooks`, `--judge` and the other options need neither tool and are taken; a
//!     judged receipt of such a run never says `complete`, because the run
//!     never closes `Finished`.
//!   - `run.txt` says so on a `builtin_tools:` line.
//!   - **A model failure at the wall (packet HAR-WALL-END).** Not opt-in
//!     under this flag (a policy since version 18): the loop reads the run
//!     control once more after a failed model attempt that no retry follows
//!     (the attempts are spent, or the failure is not retryable). A cancel
//!     read there closes the run `Cancelled`; a spent wall read there
//!     closes it `TimeBudget` after the summary turn, as when the wall
//!     falls on an earlier attempt; otherwise the run closes `ModelFailed`
//!     as before. It is the default because a live run showed one event,
//!     the wall reached during a model call, closing `TimeBudget` when it
//!     fell on an earlier attempt and `ModelFailed(TimedOut)` with no
//!     summary when it fell on the last. `run.txt` says so on a
//!     `model_end:` line.
//!
//!   No request before user turn N carries the tool in its `tools`; a call
//!   of it there is refused (`not_yet_offered`, naming N) with the result
//!   text `refused: this tool is offered from user turn N, and this is user
//!   turn M; it is not in this request's tool list and nothing ran
//!   (tool="NAME")`, and the server is not asked. From the first request
//!   after user turn N arrives the tool is offered, in the plan's order of
//!   tools, and runs as any other. The plan is version 14 (version 13's
//!   layout and the list of later tools, sorted by name, each with its N).
//!   That request rewrites the rendered prompt from the tool list on, which
//!   is the one exception to the prefix-stable history below: inside a turn
//!   and at a turn that adds no tool, each request extends the one before
//!   it as stated there. `run.txt` has one line per later tool:
//!   `later_tool: NAME from_user_turn=N tool_list_changed_at_model_turn=T
//!   (...)`, T the model turn of the first request that offered it, or
//!   `later_tool: NAME from_user_turn=N never_offered (...)` when the run
//!   ended before turn N. Telemetry has a `tools_offered` decision
//!   (`added`, the number of tools) at that model turn, and each refusal as
//!   a `call_refused` decision `not_yet_offered` with N as its argument. A
//!   reset's report says under the current user turn, for each later tool,
//!   whether it is offered now or not yet. Replay rebuilds the same
//!   requests from the plan and the record and starts no server.
//!
//! # A prefix-stable history (packets HAR-ARGS and HAR-NOTICE)
//!
//! Not opt-in, unlike the options above: every plan this command builds has
//! the policy of version 9 (`RunPolicy::prefix_stable`), so with no option
//! the plan is the one of before with that policy added and its digest
//! differs. Inside a
//! tool chain every request is the request before it with messages added at
//! its end; nothing earlier is rewritten, and no user message is added:
//!
//! - A call that does not pass its type is on no later request (`# Typed
//!   calls` below), so every request is one that any chat backend reads,
//!   this repository's own `om-server` included, which refuses a history
//!   whose earlier call has arguments that are not a JSON object. (Under a
//!   plan before version 20 such a call stayed, its arguments replaced by
//!   `{}` and its result quoting them.)
//! - A notice (time warning, time up, scheduled, repeat, truncated) that
//!   follows a reply whose tool results no request has carried yet rides at
//!   the end of that reply's last tool result as one framed line, instead of
//!   a user message. Under a chat template that re-renders every assistant
//!   turn before the last user message (RELAY-1 result 3 measured it on the
//!   Qwen3.5 template), a user message inside a tool chain costs every
//!   cached token since the task. A notice after a reply with no call (idle,
//!   a cut reply with no call), the archive pointer and the reset's report
//!   are still user messages.
//!
//! A run with no malformed call and no notice sends the same requests as
//! before, byte for byte.
//!
//! # The live policy (packet HAR-LIVE)
//!
//! Not opt-in either: every plan this command builds has the policy of
//! version 11 (`RunPolicy::live`). It is the default because runs against live
//! providers showed that the plan of before cannot be relied on there: a
//! provider that returns `reasoning_content` refuses, with HTTP 400, every
//! later request whose assistant message leaves it out, so the run dies on
//! its second request; the summary request dropped the tool list and so
//! shared no prompt prefix with the request before it; and a run given a
//! wall of 60 seconds took 364. Under version 11:
//!
//! - A reply's `message.reasoning_content`, when it is a string, is kept
//!   with the reply (by digest, like every part of it) and sent back, the
//!   same string, on that assistant message in every later request. A
//!   reply without one adds nothing to its message. A member that is not a
//!   string or null, or a text over 1 MiB, is a `Malformed` reply. A reset
//!   drops the text with the span it is part of: the situation report
//!   holds none of it, and the first request after a reset holds no
//!   assistant message.
//! - The summary request after the wall offers the same tools as every
//!   other request. The time-up notice says to answer without them; it
//!   rides in the last tool result when one is unsent and is a user message
//!   otherwise. A call the summary reply makes anyway is not run: it is
//!   recorded as refused (skipped, time up), and the summary is the content
//!   that came beside it. An empty content is no summary: `run.txt` then
//!   shows the last non-empty reply text under the label `PartialLastText`,
//!   or no summary line.
//! - The wall bounds the run. A model call's limit is
//!   `min(model-call limit, time left to the wall)`, never under 1 second;
//!   the wait before a retry is no longer than the time left; the summary
//!   call's limit is `min(model-call limit, --summary-grace-seconds)`. The
//!   longest a run can take is therefore
//!   `wall + 1 s + min(model-call limit, summary grace)`, plus the loop's
//!   own work between calls and the time of the ports that take no limit
//!   from the wall (the finish verifier, the memory, the workspace and code
//!   reads). `run.txt` states the three numbers and the sum.
//! - The repeat notice states a fact and gives no instruction: which call,
//!   how many times it was made in the run, how many times in a row it
//!   returned the same result, and that result's SHA-256. Each distinct
//!   call (name and arguments) gets one such notice in a run. It refuses
//!   nothing and counts toward no stall; the attempt rule's refusal of an
//!   identical retry is a separate rule and is unchanged.
//!
//! - `--summary-grace-seconds N`: the limit of the summary call, default 30
//!   (the summary is at most 512 tokens: 30 seconds is 512 tokens at 20
//!   tokens a second with 4 seconds for the prompt). 1 to 86400.
//!
//! # Typed calls and work plans (packet KIT-3)
//!
//! Every plan this command builds is version 20, with `--seal` 21 and with
//! `--governed` 22, and in all three a call that does not pass its type is
//! not run and not kept ([`om_harness_model::call_command`] states the
//! rule). A version named beside an option above is the first that had the
//! option's policy, not the number a plan of today carries. A run recorded
//! under an older version still replays;
//! no option of this command makes a new one (2026-12-25: the options that
//! did, for experiments that are done, are gone). `--work-plans` offers the tool `work` in the place of `shell`
//! ([`om_harness_model::work_tool`]).
//!
//! # Manifests and slices (packet CTX-3)
//!
//! `om-loop manifest` and `om-loop slice check | submit | merge` build a
//! workspace's manifest and check a decomposition, a submission and a
//! merge (`om_harness_model::slice_command`); `om-loop slice plan` cuts a
//! workspace or an area of it into allocations of at most N lines each for
//! the orchestrator (`om_harness_model::slice_plan`, packet PLAN-L).
//! `om-loop code digest | seams`
//! builds a workspace's code graph and lists a symbol's seams
//! (`om_harness_model::code_command`).
//!
//! `om-loop library query | submit | send | show` is the hosted research
//! library and `om-loop export` the OTLP export of an `om-loop index` file
//! (`om_hosted::command`). Both are off the network unless a flag names an
//! endpoint; `library query --memory DIR` commits what it reads into the
//! shard that `om-loop --memory DIR` recalls from.
//!
//! # A coordinated run (packet COORD-3)
//!
//! Opt-in as well: without `--coord-agent` the plan is byte for byte the
//! one the options above make, and `run.txt` holds no line about it.
//!
//! `--coord-agent NAME --coord-spool DIR --coord-wait-ms N` and the options
//! beside them give the plan a coordination policy and the run the tool
//! `propose`; `run.txt` names the settings on a `coord:` line.
//! [`om_harness_model::coord_run`] states the options, the rules and what is
//! refused.
//!
//! `om-loop dispatch --coord FILE` is the coordinator of such runs, one per
//! slice; `om-loop arms` runs a task set under the arms of PR-COORD-1
//! ([`om_harness_model::arms`]).
//!
//! # The dispatcher (packet DISPATCH)
//!
//! `om-loop dispatch` starts one `om-loop` run per slice of a decomposition,
//! each in its own copy of the workspace, merges the slices' submissions and
//! writes a record that `om-loop dispatch verify OUT` proves again.
//! [`om_harness_model::dispatch`] states the template, the record, the
//! retry and the exit codes.
//!
//! `--api-key-env VAR` names an environment variable holding a bearer token
//! (this program never puts the token on a command line or in its output). A
//! token is sent only to an `--endpoint` written as a loopback address
//! (`127.0.0.0/8` or `[::1]`): this client has no TLS, so anywhere else the
//! token would cross the network in the clear, and the run is refused before
//! anything is sent (packet HARDEN-1). `om-server relay` on this machine is
//! the way to an endpoint elsewhere: it holds the key and forwards over
//! https.
//!
//! # What it writes under DIR
//!
//! DIR is this account's own directory, closed to every other account of
//! the machine (mode 0700, packet HARDEN-1) before anything is written: what
//! follows holds the prompts, the replies and every tool's output. The files
//! keep the process's umask, so DIR is what keeps them. `run_folder` says
//! which DIR is refused, and `folder_at_the_end` what a run does at its end.
//!
//! - `plan.bin`: the plan's canonical bytes (its digest is in the log's first
//!   entry);
//! - `transcript/NNN-request.json` and `NNN-response.body`: the exact bytes
//!   sent and received, one pair per HTTP exchange in order, `NNN-response.meta`
//!   with the status and content type (or why no response came), and
//!   `transcript.sha256` with the SHA-256 of every one of those files;
//! - `store/`: the content-addressed store of the run (requests, replies, tool
//!   outputs, the summary), which replay reads;
//! - `loop.log` and `loop.head`: the chained loop log and its head digest in
//!   hex, which a later reader must hold to verify the log. While the run
//!   lives the log is `loop.journal`, written and synced entry by entry
//!   (packet LOOP-WAL, `om_harness_model::journal`); at the end it is
//!   checked against the log and renamed. A folder left with a
//!   `loop.journal` and no `run.txt` is a run whose process died:
//!   `om-loop recover DIR` writes its partial log and `run.txt`;
//! - `run.txt`: the outcome and counts, the result of the replay check,
//!   whether the run may open a goal of the frontier loop
//!   (`om_frontier::entry_reason`; this command does not open one), the
//!   verdict of each `--judge`, and the words of each failed model call or
//!   tool dispatch (the log records those by kind only).
//!
//! After the run it reads the log back against its head and replays it; both
//! must succeed or the recorder exits non-zero. The loop's outcome (even a
//! budget stop or a model failure) is a recorded result, not a failure of the
//! recorder.
//!
//! # A run that could not finish
//!
//! When the loop ends in an error and not in an outcome (the store refused a
//! write, the endpoint named no context window), the recorder exits non-zero
//! and leaves what the run had made: `plan.bin`, the transcript and
//! `transcript.sha256`, `store/`, and a `run.txt` that says `outcome: none`,
//! the error, and the words of each failure before it. The entries minted
//! before the error are in `loop.partial.log` with their head in
//! `loop.partial.head`; that chain has no closing entry and replay refuses
//! it. `loop.log` and `loop.head` are written only for a finished run.
//!
//! # What these files can hold
//!
//! `run.txt` and `transcript/` hold the endpoint's own words, exactly as
//! sent: an error body is copied whole. A server that repeats part of a
//! credential in an error puts it into these files. The recorder itself
//! never writes the bearer token it sends, but it records whole what the
//! tools and the gate print, and a command that can read the token from this
//! process can print it: `credential_lines` says which can, and `run.txt`
//! names them (`credential-reach:`). Read the files before sharing them.

use om_cite::{judge, papers};
use om_frontier::{entry_reason, EntryReason};
use om_harness::agent::code::CodePort;
use om_harness::agent::ports::BusPort;
use om_harness::agent::{LibraryPort, RegulatorPort, TurnPort};
use om_harness::ir::harness::{Capability, CapabilitySet, Digest32};
use om_harness::ir::harness_loop::{
    ArchivePolicy, AttemptPolicy, CodePolicy, Confinement, EntryKind, Exclusion, FinishVerifier,
    GraphPolicy, LaterTool, LibraryPolicy, LivePolicy, LoopBudget, LoopPlan, LoopPlanParts,
    LoopTexts, MemoryRef, ParamDecl, ParamType, PhasePolicy, PinRule, ProcessTool, ResetPolicy,
    RetryPolicy, RunPolicy, Sampling, SliceRef, TokenCeiling, ToolDecl, ToolOffer, ToolTarget,
    TurnPolicy, TurnSource, WholeWhy, WorkspaceRef, MAX_LIBRARY_HITS, MAX_LIBRARY_QUERY_BYTES,
    MAX_LIBRARY_SHOWN_BYTES, MIN_LIBRARY_SHOWN_BYTES, MIN_MODEL_CALL_MILLIS,
};
use om_harness::{
    replay_loop, run_loop_from, run_loop_ports, sha256, CallLimits, DirStore, Engine, EnginePort,
    Executor, Jail, LoopFault, LoopLog, LoopPorts, ModelPort, ProcessConfig, ProcessExecutor,
    RunControl, ToolExecutor, ToolPort, VerifierPort, FILE_FROM,
};
use om_harness_mcp::{
    file_sha256, split as mcp_split, tool_offer, EngineeringVerifier, EnvFrom, McpClient,
    McpConfig, McpHttpConfig, McpShared, McpTurnPort,
};
use om_harness_model::acp;
use om_harness_model::campaign::{campaign_receipt, Judge, RunFacts};
use om_harness_model::code_command::{code_command, graph_lines, linked_workspace};
use om_harness_model::coord_run::{self, CoordFlags, CoordRun};
use om_harness_model::dispatch::plan;
use om_harness_model::gate::{
    gate_line, parse_gate, ready, Gate, ReadyGate, TestCommandVerifier, TEST_COMMAND,
};
use om_harness_model::handback::{HandbackVerifier, HANDBACK, MAX_HANDBACK_BYTES};
use om_harness_model::http::Url;
use om_harness_model::journal::{FileJournal, FILE_JOURNAL};
use om_harness_model::mcp_http::HostedPost;
use om_harness_model::meter;
use om_harness_model::slice_command::{
    canonical_exclusions, commit_hex, exclusion_flag, manifest_command, run_slice, slice_command,
    WORKSPACE_NAME,
};
use om_harness_model::step_command::{step_command, From};
use om_harness_model::steps::{Keeper, Kept};
use om_harness_model::turns_file::parse_turns;
use om_harness_model::wire::Asked;
use om_harness_model::work_run::{WorkConfig, MAX_COPY};
use om_harness_model::work_tool::{self, Offered, WorkTool};
use om_harness_model::{
    record_lines, run_lane, shell, DirWorkspace, ExchangeOutcome, HttpConfig, HttpModelPort,
    ShardMemory, WallClock,
};
use om_hosted::port::HostedLibrary;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Packet ACP-1: under `om-loop acp`, stdout carries the protocol and
/// nothing else, so what a run says goes to stderr.
static STDOUT_IS_PROTOCOL: AtomicBool = AtomicBool::new(false);

macro_rules! say {
    ($($t:tt)*) => {
        if STDOUT_IS_PROTOCOL.load(Ordering::Relaxed) {
            eprintln!($($t)*)
        } else {
            println!($($t)*)
        }
    };
}

macro_rules! say_part {
    ($($t:tt)*) => {
        if STDOUT_IS_PROTOCOL.load(Ordering::Relaxed) {
            eprint!($($t)*)
        } else {
            print!($($t)*)
        }
    };
}
use om_ir::lane::Lane;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, SystemTime};

/// The files of `--verifier handback`, given by the dispatcher.
struct ContractArgs {
    contract: PathBuf,
    base: PathBuf,
    brief: PathBuf,
}

struct Args {
    /// `--kit KIT` (packet KIT-1): the agent's own skills and tools, checked
    /// against the kit's ledger; the run offers them and a draft of them.
    kit: Option<om_harness_model::kit::RunKit>,
    /// `--work-plans` (packet KIT-3): the tool `work`, whose calls are typed
    /// plans, in the place of `shell`.
    work_plans: bool,
    /// `--work-seconds`: the wall of one call of `work` or of a kit tool.
    work_seconds: u64,
    /// `--rerun-checks`: a check runs each time, whatever ran before.
    rerun_checks: bool,
    endpoint: String,
    model: String,
    out: PathBuf,
    task: PathBuf,
    context_window: Option<u32>,
    api_key_env: Option<String>,
    tokens: TokenCeiling,
    max_turns: u32,
    max_tool_calls: u32,
    wall_seconds: u64,
    model_call_seconds: u64,
    shell_seconds: u64,
    max_output_tokens: Option<u32>,
    temperature_milli: u16,
    seed: Option<u64>,
    cancel_file: Option<PathBuf>,
    no_executor: bool,
    /// `--executor-label` (packet DISPATCH-ID): what the shell executor's
    /// identity binds in place of the scratch directory's absolute path.
    executor_label: Option<String>,
    no_lane: bool,
    archive: Option<(u16, u32)>,
    verifier: Option<Vec<u8>>,
    /// `--gate FILE` (packet COORD-4): the test command of the verifier
    /// `test_command`, read and checked.
    gate: Option<Gate>,
    /// `--contract FILE --contract-base DIR --contract-brief FILE` (packet
    /// GOVERN-2): what the verifier `handback` holds a finish against, and
    /// the text put behind the task.
    contract: Option<ContractArgs>,
    mcp: Option<McpArgs>,
    judges: Vec<Judge>,
    campaign: Option<String>,
    hooks: bool,
    /// Packet TAP: how replies are asked for in a timed run.
    tap: Option<Asked>,
    /// `--keep-steps` (packet STEP): the files are kept before each call.
    keep_steps: bool,
    /// `--from RUN --from-turn N` (packet STEP).
    from: Option<(PathBuf, u32)>,
    seal: bool,
    governed: bool,
    /// Packet GOV-ACT: the past runs the governor acts on.
    governor_acts: Option<om_harness_model::past_runs::PastRuns>,
    /// `--enrol-mind DIR` (packet CIRC-1): enrol the run's atoms in a mind
    /// at close, when its own verifier passed.
    enrol_mind: Option<PathBuf>,
    /// `--papers DIR` (packet CITE-1): the pinned paper library in DIR
    /// ([`om_cite::papers`]). Every text is read and checked against the
    /// manifest before the run starts. The plan offers `paper` (lines of a
    /// text) and `cite` (a quote and a statement; refused unless the quote
    /// stands in the text byte for byte and the statement's numbers stand in
    /// the quote), granted to an executor whose identity holds the manifest's
    /// digest, and `DIR/papers.txt` of the run names the library. The two are
    /// declared last, so a plan without the option keeps its bytes. With
    /// `--no-executor` they are offered and, like every call, refused.
    papers: Option<PathBuf>,
    /// `--cite-judge FILE` (packet CITE-1, needs `--papers`): a second model
    /// reads what the run cited. FILE is a run template's settings
    /// ([`om_harness_model::dispatch::parse_template_settings`]), read and held
    /// to a run's rules before this run starts; the field holds the options of
    /// the judge's run. At close, when the library let a citation through,
    /// `OUT/judge/` gets the statements and quotes (`items.txt`), the judge's
    /// task (`task.txt`) and the judge's own run (`run/`), started here from
    /// the template with `--cite-items`. The judge is shown each statement and
    /// its quote and nothing else of this run. A judge's run that fails ends
    /// this run in an error. Enrolment reads the verdicts from that folder
    /// ([`om_harness_model::enrol`]).
    cite_judge: Option<Vec<String>>,
    /// `--cite-items FILE` (packet CITE-1): the run is a judge's. FILE is the
    /// items file of [`om_cite::judge`]; the plan offers `verdict` (an item's
    /// number, supported or not, and why), granted to an executor whose
    /// identity holds the file's digest. It is declared last. Not with
    /// `--papers`, `--cite-judge` or `--enrol-mind`: a judge cites nothing, has
    /// no judge and enrols nothing.
    cite_items: Option<PathBuf>,
    build_tools: Vec<String>,
    stall_limit: Option<u32>,
    memory: Option<(PathBuf, u32)>,
    reset: Option<ResetPolicy>,
    turn_start_reset: Option<u16>,
    /// The folder, the commit and the exclusions (packet CTX-3).
    workspace: Option<(PathBuf, Vec<u8>, Vec<Exclusion>)>,
    graph: Option<GraphPolicy>,
    /// `--slice DECOMP --slice-name NAME` (packet CTX-3).
    slice: Option<(PathBuf, Vec<u8>)>,
    /// `--turns FILE` (packet HAR-TURN).
    turns: Option<PathBuf>,
    /// `--text-yields`: a reply with no tool call ends the user's turn.
    text_yields: bool,
    /// `--no-builtin-tools` (packet HAR-SUITE-TOOLS): the plan declares
    /// neither `finish` nor `shell`.
    no_builtin_tools: bool,
    /// `--unjailed-shell` (finding F-C1): the shell runs unconfined, with a
    /// system message and tool description that name no jail.
    unjailed_shell: bool,
    /// The jail of the run's commands (HARDEN-1 finding H-7): the internet
    /// open unless `--offline-shell`, no GPU unless `--shell-gpu`. Not read
    /// under `--unjailed-shell`.
    shell_jail: shell::JailChoice,
    /// `--shell-read PATH`: read, list and execute under PATH in the jail.
    shell_read: Vec<PathBuf>,
    /// `--shell-write PATH`: every right under PATH in the jail.
    shell_write: Vec<PathBuf>,
    /// The [`shell::LEAD`] line these paths must have, where a run before this
    /// one had them: set by the editor's session and by whoever starts one
    /// run after another ([`shell::LEAD_VAR`]).
    lead: Option<String>,
    /// `--shell-env VAR`: the variables of this process the run's commands
    /// also have, with their values ([`shell::passed`]).
    shell_env: Vec<(Vec<u8>, Vec<u8>)>,
    /// `--code` with its seam bound (packet CODE-4).
    code: Option<u32>,
    /// Packet HAR-LIVE: the summary call's limit in milliseconds.
    live_grace_millis: u64,
    /// `--library URL` and its options (packet LIB-PORT).
    library: Option<LibraryArgs>,
    /// `--coord-agent NAME --coord-spool DIR` and the other `--coord-*`
    /// options (packet COORD-3).
    coord: Option<CoordRun>,
    /// `--work-dir DIR` (packet ACP-1): the shell's working directory in
    /// place of `OUT/work`; the jail's writable working directory is then
    /// DIR. Absolute, an existing directory, not inside OUT and not holding
    /// it. `om-loop acp` sets it to the editor session's folder.
    work_dir: Option<PathBuf>,
}

/// `--library URL --library-collection NAME` and the options of the hosted
/// library's endpoint (packet LIB-PORT).
struct LibraryArgs {
    url: String,
    collection: String,
    /// `--key-env`: the name of the variable holding the key.
    key_env: Option<String>,
    /// `--ca`: a PEM file of trust roots besides the platform's.
    ca: Option<PathBuf>,
    /// `--library-hits`: the most hits one query asks for.
    max_hits: u32,
    /// `--library-bytes`: the longest text one answer is shown as.
    max_shown_bytes: u32,
    /// `--library-timeout-ms`.
    timeout_millis: u64,
}

/// Hits one library query asks for when `--library-hits` is not given.
const DEFAULT_LIBRARY_HITS: u32 = 8;

/// The longest text of one library answer when `--library-bytes` is not
/// given.
const DEFAULT_LIBRARY_BYTES: u32 = 8192;

/// The time limit of one library call when `--library-timeout-ms` is not
/// given.
const DEFAULT_LIBRARY_TIMEOUT_MILLIS: u64 = 30_000;

/// The summary call's limit when `--summary-grace-seconds` is not given.
const DEFAULT_SUMMARY_GRACE_SECONDS: u64 = 30;

/// Most seams one seam walk lists when `--code-max-seams` is not given.
const DEFAULT_CODE_MAX_SEAMS: u32 = 256;

/// The name the plan gives the memory `--memory` opens.
const MEMORY_NAME: &[u8] = b"short_term";

/// How many entries one recall asks for when `--memory-recall-k` is not given.
const DEFAULT_RECALL_K: u32 = 5;

/// The report's share of the window when `--reset-budget-permille` is not
/// given.
const DEFAULT_RESET_BUDGET_PERMILLE: u16 = 100;

/// Wrong readbacks of one reset allowed when `--readback-limit` is not given.
const DEFAULT_READBACK_LIMIT: u32 = 3;

/// The pinned files' share of the window when
/// `--graph-file-budget-permille` is not given.
const DEFAULT_GRAPH_FILE_BUDGET_PERMILLE: u16 = 200;

/// `--mcp-server`, its digest, its arguments and environment, the tools
/// asked of it and the tool that serves the user turns.
struct McpArgs {
    /// `--mcp-server` and its digest, or `--mcp-url` (packet MCP-HTTP).
    server: McpServerArg,
    tools: Vec<String>,
    /// `--mcp-arg`, in order.
    args: Vec<String>,
    /// `--mcp-env`, in the order given; each key once.
    env: Vec<(String, String)>,
    /// `--mcp-env-from`, KEY and VAR in the order given; each key once here
    /// and in `env`.
    env_from: Vec<(String, String)>,
    /// `--turns-tool`.
    turns_tool: Option<String>,
    /// `--mcp-tool-from-turn NAME=N` (packet HAR-LATE), sorted by name:
    /// tools of the server offered from user turn N on.
    later: Vec<(String, u32)>,
}

/// Where the MCP server is.
enum McpServerArg {
    /// A program on this machine, pinned by the SHA-256 of its file.
    Program { program: PathBuf, sha256: Digest32 },
    /// A Streamable HTTP endpoint (C32), the one URL its tools may reach
    /// (C33), with the variable its bearer key is read from.
    Url {
        url: String,
        key_env: Option<String>,
    },
}

/// `--mcp-tool-from-turn NAME=N`: NAME is the text before the last `=`,
/// N a whole number from 2.
fn later_tool_pair(text: &str) -> Result<(String, u32), String> {
    let Some((name, turn)) = text.rsplit_once('=') else {
        return Err(format!(
            "--mcp-tool-from-turn needs NAME=N, got {text:?} (no =)"
        ));
    };
    if name.is_empty() {
        return Err(format!("--mcp-tool-from-turn {text:?} has an empty NAME"));
    }
    let n: u32 = turn.parse().map_err(|_| {
        format!("--mcp-tool-from-turn {name}: N needs a whole number, got {turn:?}")
    })?;
    if n < 2 {
        return Err(format!(
            "--mcp-tool-from-turn {name}={n}: N is from 2; a tool offered from user turn 1 is an --mcp-tool"
        ));
    }
    Ok((name.to_string(), n))
}

/// The `PATH` of the shell's scripts and of a work plan's.
const SCRIPT_PATH: &[u8] = b"/usr/bin:/bin:/usr/local/bin";

/// The files a finished or failed run leaves in its folder. A folder that
/// holds one holds an earlier run.
const RUN_FILES: [&str; 10] = [
    "loop.log",
    om_harness_model::journal::FILE_JOURNAL,
    "loop.head",
    "loop.partial.log",
    "loop.partial.head",
    "run.txt",
    "plan.bin",
    "transcript.sha256",
    om_harness_model::steps::FILE_STEPS,
    FILE_FROM,
];

/// Checks the journal against the run's `log` and renames it to `name` in
/// `out` (packet LOOP-WAL): the bytes are the ones [`LoopLog::write_new`]
/// wrote before, so a finished `loop.log` is unchanged. A journal that does
/// not hold the log fails the recorder by name; nothing is rewritten.
fn finish_journal(
    journal: FileJournal,
    log: &LoopLog,
    out: &Path,
    name: &str,
) -> Result<Digest32, String> {
    // `out` is the folder by the way the recorder holds it, which may not be
    // the name the journal was made under.
    let from = out.join(FILE_JOURNAL);
    let head = journal.finish(log, &from).map_err(|e| e.to_string())?;
    let to = out.join(name);
    if fs::symlink_metadata(&to).is_ok() {
        return Err(format!(
            "{} already exists; the journal is left at {}",
            to.display(),
            from.display()
        ));
    }
    fs::rename(&from, &to)
        .and_then(|()| fs::File::open(out).and_then(|d| d.sync_all()))
        .map_err(|e| format!("cannot name the journal {}: {e}", to.display()))?;
    Ok(head)
}

/// `om-loop recover RUN`: see [`om_harness_model::journal`].
fn recover_command(rest: &[String]) -> ExitCode {
    let [dir] = rest else {
        eprintln!(
            "om-loop recover: usage: om-loop recover RUN (the folder of a run whose process died)"
        );
        return ExitCode::from(2);
    };
    // Packet AGG-1: a recovered run's report is compiled like any run's,
    // beside the record; a report that cannot be made exits 4 by name.
    let dir = Path::new(dir);
    let recovered = om_harness_model::journal::recover(dir);
    let recovered = match recovered {
        Ok(text) => {
            print!("{text}");
            om_harness_model::aggregate::at_close(dir, false, Ok(()))
        }
        Err(why) => Err(why),
    };
    match recovered {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("om-loop recover: {why}");
            ExitCode::from(om_harness_model::aggregate::exit_code(&why))
        }
    }
}

/// Refuses a folder that holds an earlier run. Nothing is made or changed
/// here: a refused run leaves the folder as it found it (review finding
/// HC-4; before, the folder's mode was changed first). A name is looked at
/// and not followed, so a link that points nowhere counts as holding it.
fn refuse_used(out: &Path) -> Result<(), String> {
    for existing in RUN_FILES {
        if fs::symlink_metadata(out.join(existing)).is_ok() {
            return Err(format!(
                "{} already holds {existing}; use an empty directory",
                out.display()
            ));
        }
    }
    // A transcript left by an earlier attempt would be mixed with this one's
    // files, and its higher-numbered files would be in no checksum list.
    if let Ok(mut entries) = fs::read_dir(out.join("transcript")) {
        if entries.next().is_some() {
            return Err(format!(
                "{} already holds transcript files; use an empty directory",
                out.display()
            ));
        }
    }
    Ok(())
}

/// Holds every name standing in the run's folder to the folder's own rule
/// ([`om_private::own`]): it is not a link and it belongs to this
/// process's user. A run may be given a folder that holds its workspace, so
/// the folder is not required to be empty; but `work`, `transcript`,
/// `store`, `plan` and the rest are written through by name, and a link or
/// another account's directory planted at one of them while the folder was
/// open sent the prompts and the replies where that account could read them
/// (review finding HC-1).
///
/// The direct entries only are looked at (second review, finding HV2-10):
/// what stands inside one of them, a link deep in a workspace for one, is
/// not held to this rule, and the refusal says so.
fn entries_are_own(out: &Path) -> Result<(), String> {
    let entries = match fs::read_dir(out) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("cannot list {}: {e}", out.display())),
    };
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot list {}: {e}", out.display()))?;
        om_private::own(&entry.path()).map_err(|why| {
            format!("{why} (a run writes through every name in its folder, so each is this account's own and none is a link; the direct entries only are looked at, not what stands inside them)")
        })?;
    }
    Ok(())
}

/// Packet HARDEN-1, as the independent review of 2026-12-24 left it
/// (findings HC-1 and HC-4). The run's folder: this account's own directory
/// that no other account can enter ([`om_private::keep`]), with
/// nothing in it that is a link or another account's.
///
/// The order is the rule. Every refusal that needs no change comes first.
/// Then the folder is made closed, or checked and closed: a link at the
/// name, another account's directory and a shared (sticky) directory are
/// refused, where the first form looked at the mode alone and so took
/// another account's 0700 directory and closed `/tmp` itself. Then what
/// stands in it is looked at again, because only from then on can no other
/// account add to it.
///
/// What it does not do: the files inside keep the process's umask, so the
/// folder is what keeps them, and a command of the model can change the
/// folder's mode while the run is going
/// ([`record_lines::folder_at_the_end`]).
///
/// Second review, finding HV2-5. The answer of the close is returned: a
/// folder that stood open to other accounts ([`om_private::Kept::Closed`])
/// is said so in the run's record, because an account that had it open then
/// still holds it. After the close the folder is held again to the rule of
/// an earlier run's files, and the directories that already stand directly
/// in it are closed too ([`close_directories_in`]).
///
/// Review of the second round's fixes, finding H4-4: that last step is
/// taken only for a folder that stood open. A folder that stood closed, and
/// this account's own, was reachable by no other account, so what stands in
/// it is left as it is and is not looked at.
fn run_folder(given: &Path) -> Result<(om_private::Held, om_private::Kept), String> {
    refuse_used(given)?;
    entries_are_own(given)?;
    let kept = om_private::keep(given)?;
    let out = fs::canonicalize(given).map_err(|e| e.to_string())?;
    // Held from here to the run's last way out (final review, J-12).
    let (held, again) = om_private::hold(&out)?;
    let kept = match again {
        om_private::Kept::Closed => again,
        _ => kept,
    };
    refuse_used(&out)?;
    entries_are_own(&out)?;
    if kept == om_private::Kept::Closed {
        close_directories_in(&out)?;
    }
    Ok((held, kept))
}

/// Closes each directory that stands directly in `out`, a run's folder
/// that stood open to other accounts and has just been closed (`work`,
/// `transcript`, `store`): each was made while the folder was open, and an
/// account standing in it is at least shut out of new opens (second review,
/// finding HV2-5).
///
/// Review of the second round's fixes, finding H4-3. The first form closed
/// them as the folder listed them and refused at the first that could not
/// be closed, so a refused run had changed some of the others, and which
/// ones followed the order of the listing. Now they are looked at first, in
/// the order of their names ([`om_private::would_keep`], which
/// changes nothing), and a refusal comes before any of them is changed.
/// Only then is each closed. The folder itself was closed before, because
/// only from then on can no other account add to it; the refusal says so
/// at its end.
fn close_directories_in(out: &Path) -> Result<(), String> {
    let cannot_list = |e: std::io::Error| format!("cannot list {}: {e}", out.display());
    let mut dirs = Vec::new();
    for entry in fs::read_dir(out).map_err(cannot_list)? {
        let path = entry.map_err(cannot_list)?.path();
        if fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
            dirs.push(path);
        }
    }
    dirs.sort();
    let refused = |why: String| {
        format!(
            "{why} (a directory in the run's folder {} is closed with it; give the run a folder that holds only this account's own directories); the folder itself stood open to other accounts and is closed now (mode 0700)",
            out.display()
        )
    };
    for dir in &dirs {
        om_private::would_keep(dir).map_err(refused)?;
    }
    for dir in &dirs {
        om_private::keep(dir).map_err(refused)?;
    }
    Ok(())
}

/// Review findings HC-3 and JW-2: who can read a credential this process
/// holds. `--api-key-env` and `--key-env` name variables of this process's
/// environment, and the token is in its memory for the whole run.
///
/// The process is not dumpable ([`om_private::hide_from_other_processes`],
/// first thing in `main`), so no other process of the same user reads its
/// environment or memory through `/proc`: not the gate's command, not the
/// MCP server, not a shell run with `--unjailed-shell`. That is not a
/// boundary against root. When the run is root's, whatever it starts that
/// keeps root's capabilities reads the token whatever this process sets: the
/// shell under `--unjailed-shell`, the gate's command and the MCP server,
/// which have no jail. The jail drops every capability, and its commands
/// are refused (measured 2026-12-24, kernel 6.18). Empty when the run names
/// no credential.
///
/// Second review, findings HV2-2 and HV2-7. The words are
/// [`record_lines::Reach::line`], which the dispatcher, the arms runner and
/// the kit trial use for their children (finding HV2-8). An ordinary user's
/// run that starts a command with no jail names it, because that command
/// reads the variable from the process that started this one; and a process
/// the system did not hide says so. The second value is whether the
/// operator is warned at the start as well.
fn credential_lines(args: &Args) -> (String, bool) {
    // Review of the second round's fixes, finding H4-7: the names and
    // their order are built where a template's are, so the two lines agree.
    let named = record_lines::credentials_named(
        args.api_key_env.as_deref(),
        args.library.as_ref().and_then(|l| l.key_env.as_deref()),
    );
    record_lines::Reach {
        named,
        root: om_private::user() == Some(0),
        hidden: record_lines::is_hidden(),
        shell: !args.no_executor && !args.no_builtin_tools && !args.work_plans,
        unjailed: args.unjailed_shell,
        gate: args.gate.is_some(),
        mcp: args.mcp.is_some(),
    }
    .line()
}

/// The child's environment when no `--mcp-env` names `PATH`.
const MCP_DEFAULT_PATH: &str = "/usr/bin:/bin:/usr/local/bin";

/// A turn call's output bound: the server's line bound, 1 MiB.
const TURN_CALL_MAX_OUTPUT_BYTES: u64 = 1 << 20;

/// `--mcp-env KEY=VALUE`: KEY is the text before the first `=`, so it holds
/// no `=`; it must not be empty, and neither may hold a NUL byte.
fn mcp_env_pair(text: &str) -> Result<(String, String), String> {
    let Some((key, value)) = text.split_once('=') else {
        return Err(format!("--mcp-env needs KEY=VALUE, got {text:?} (no =)"));
    };
    if key.is_empty() {
        return Err(format!("--mcp-env {text:?} has an empty KEY"));
    }
    if key.contains('\0') || value.contains('\0') {
        return Err(format!(
            "--mcp-env KEY={key:?}: a NUL byte cannot be passed in an environment"
        ));
    }
    Ok((key.to_string(), value.to_string()))
}

/// `--mcp-env-from KEY=VAR`: KEY is the text before the first `=`. Neither
/// may be empty or hold a NUL byte, and VAR holds no `=`, since no variable
/// of this process can have such a name. Nothing is read here.
fn mcp_env_from_pair(text: &str) -> Result<(String, String), String> {
    match text.split_once('=') {
        Some((key, var))
            if !key.is_empty() && !var.is_empty() && !var.contains('=') && !text.contains('\0') =>
        {
            Ok((key.to_string(), var.to_string()))
        }
        // The text is not said back: whoever wrote a value where a name
        // belongs has written a secret.
        _ => Err(
            "--mcp-env-from needs KEY=VAR, the server's name for the variable and the name of om-loop's own"
                .to_string(),
        ),
    }
}

/// Whether `name` can be a plan's turn port name: 1 to 64 bytes of
/// `[A-Za-z0-9_-]`.
fn turn_port_name_ok(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// The checkers built: packet PH-2's, and the test command of packet
/// COORD-4.
const VERIFIERS: [&str; 3] = ["engineering_verify", TEST_COMMAND, HANDBACK];

fn digest_hex(name: &str, text: &str) -> Result<Digest32, String> {
    om_ir::digest::unhex(text)
        .map(Digest32)
        .ok_or_else(|| format!("{name} needs 64 lowercase hex digits, got {text:?}"))
}

fn usage(why: &str) -> ExitCode {
    eprintln!("om-loop: {why}");
    eprintln!(
        "usage (a plan version named beside an option is the first that had it): \
         om-loop --endpoint URL --model NAME --out DIR (--token-ceiling N | --tokens-unlimited) \
         [--context-window N] [--api-key-env VAR] [--max-turns N] [--max-tool-calls N] [--wall-seconds N] [--shell-seconds N] \
         [--model-call-seconds N] [--max-output-tokens N] [--temperature-milli N] [--seed N] \
         [--cancel-file PATH] [--no-executor] [--executor-label LABEL] [--no-lane] [--archive-trigger-permille N --archive-keep-turns N] \
         [--verifier engineering_verify | --verifier test_command --gate FILE] [--mcp-server PATH --mcp-server-sha256 HEX --mcp-tool NAME... \
         [--mcp-arg VALUE...] [--mcp-env KEY=VALUE...] [--mcp-env-from KEY=VAR...] [--turns-tool NAME] [--mcp-tool-from-turn NAME=N...]] \
         [--judge NAME...] [--campaign NAME] [--hooks] [--tap [--whole-replies]] [--keep-steps] [--from RUN --from-turn N] [--seal] [--governed | --governor-acts FILE] [--enrol-mind DIR] [--papers DIR [--cite-judge FILE]] [--cite-items FILE] [--build-tool NAME...] [--stall-limit N] \
         [--memory DIR [--memory-recall-k N]] \
         [--reset-trigger-permille N [--reset-budget-permille N] [--readback-limit N] [--turn-start-reset-permille N]] \
         [--workspace DIR --workspace-commit HEX [--workspace-exclude PATH...] [--workspace-exclude-name NAME...] \
         [--workspace-no-default-excludes] [--slice DECOMP --slice-name NAME] \
         [--graph-depth N [--graph-file-budget-permille N]] [--code [--code-max-seams N]] [--symbol-pins]] \
         [--turns FILE] [--text-yields] [--no-builtin-tools] [--summary-grace-seconds N] [--unjailed-shell | [--shell-read PATH...] [--shell-write PATH...] [--offline-shell] [--shell-gpu]] [--shell-env VAR...] [--work-plans] [--kit KIT] [--work-seconds N] [--rerun-checks] \
         [--library URL --library-collection NAME [--key-env NAME] [--ca FILE] [--library-hits N] \
         [--library-bytes N] [--library-timeout-ms N]] \
         [--coord-agent NAME --coord-spool DIR --coord-wait-ms N [--coord-on-silence own|close] \
         [--coord-max-redesigns N] [--coord-same-approach N] [--coord-nudges]] TASKFILE\n\
         \n\
         The plan has the live policy (of version 11) because a provider that returns reasoning_content refuses every later request that leaves it out, \
         the summary request of before dropped the tool list (and with it the prompt's prefix), and the wall of \
         before did not bound the run. Under it a reply's reasoning_content is sent back on its assistant message, \
         the summary request offers the same tools, the repeat notice states a fact once for each distinct call, and \
         the longest run is wall + 1 s + min(model-call limit, summary grace), plus the loop's own work and the \
         ports that take no limit from the wall (verifier, memory, workspace, code).\n  \
         --summary-grace-seconds N  the limit of the summary call after the wall (default 30, 1 to 86400)\n  \
         --unjailed-shell           the shell runs with no jail: not confined to the run's workspace, with a system message and description that name none (for a machine where the jail cannot be made)\n  \
         --offline-shell            the shell, a work plan's steps and a kit's tools have no network at all (the command of --gate and the MCP server keep theirs); without it they have the internet, and not this machine's own services that listen on a named socket\n  \
         --shell-gpu                the shell, a work plan's steps and a kit's tools may use this machine's NVIDIA GPUs; without it they cannot start CUDA\n  \
         --shell-env VAR            the run's commands also get om-loop's own variable VAR (repeatable; they have PATH and TMPDIR); run.txt holds the name and not the value, but what a command prints is recorded. On a machine behind a proxy: --shell-env https_proxy\n  \
         --shell-read PATH          the jailed shell may also read, list and execute under PATH (absolute; repeatable)\n  \
         --shell-write PATH         the jailed shell may also change files under PATH (absolute; repeatable); on a Mac not a project's .git and editor settings there, unless PATH names them\n  \
         --kit KIT                  offer the agent's own skills and tools (om-loop kit), run in the jail, and a draft of them it may change for review (refused beside --unjailed-shell)\n  \
         --work-plans               offer the tool work, whose calls are typed plans with a gate for each step, in the place of the shell (needs typed calls and the run's own workspace, OUT/work)\n  \
         --work-seconds N           one call of work or of a kit tool ends within N seconds (default 300, at most the run's wall)\n  \
         --rerun-checks             run a plan's check each time; without it a check that ran before on the same files is answered with that result, labelled (needs --work-plans or --kit)\n  \
         --text-yields              a reply with no tool call hands the turn back (plan version 12; needs --turns or --turns-tool)\n  \
         --no-builtin-tools         the plan offers neither finish nor shell, only the tools other options name; the run ends when the turn source does, and the run control is read before a model failure closes it, so the wall reached on the last model attempt closes the run at the wall with its summary (plan version 18; needs --text-yields and an --mcp-tool)\n  \
         --turns-tool NAME          the user turns come from the MCP server's tool NAME, never offered to the model\n  \
         --mcp-arg VALUE            an argument of the MCP server's command line, in order\n  \
         --mcp-env KEY=VALUE        a variable of the MCP server's environment (otherwise only PATH); VALUE is recorded in run.txt, so not for a secret\n  \
         --mcp-env-from KEY=VAR     the MCP server's variable KEY gets the value of om-loop's own variable VAR; the names are recorded, the value never\n  \
         --mcp-tool-from-turn NAME=N  the MCP server's tool NAME, offered from user turn N (from 2) on (plan version 14; needs --turns or --turns-tool)\n  \
         --symbol-pins              a reset pins the symbols the run read of each file it hands in, not the whole file (plan version 15; needs --code and --graph-depth)\n  \
         --library URL              the tool library_query asks the hosted research library at URL, read-only (plan version 16; https, or http to loopback; needs --library-collection)\n  \
         --key-env NAME             the variable holding the library's key; its value is never printed or recorded (needs --library)\n  \
         --verifier test_command    the finish check runs the command of --gate FILE (om-loop gate v1: program, arg, wall-seconds, env, inherit, expect-output lines) in the workspace, by its argument list, never a shell; a pass is status 0 within its wall (needs --workspace)\n  \
         --verifier handback        a governed child: the finish is its handback, held against --contract FILE and --contract-base DIR; --contract-brief FILE is put behind the task (om-loop dispatch --prereg gives all four)\n  \
         --coord-agent NAME         a coordinated run (plan version 19, the tool propose) on the spool bus of NAME under --coord-spool DIR; needs --coord-wait-ms and --stall-limit or --coord-nudges\n  \
         --keep-steps               keep the files of OUT/work and the shell's TMPDIR as they stood before each model call, so the finished run can be opened at any turn and a run started from there\n  \
         --from RUN --from-turn N   go on from the start of turn N of the finished run RUN, which kept its steps: the same options and task, a new OUT (packet STEP)\n  \
         --coord-spool DIR          the bus's directory, made or closed as this account's own (mode 0700) before it is used; a link, another account's directory and a shared one are refused\n  \
         --memory DIR               the short-term memory the run recalls from and commits to; the folder is made at the umask, so it belongs under a directory of the operator's own\n\
         \n\
         om-loop template check FILE | run FILE --out DIR --cancel-file PATH TASKFILE | coordinated ...  one run on \
         a version 2 run template with no task, or one dispatch of a coordinated plan (EDGE-5)\n\
         om-loop step RUN [TURN [--out DIR]]  a finished run opened at a turn: the request, the files, time and tokens used\n\
         om-loop context RUN [--depth N]   what a finished run hands the contract of the work that goes on from it\n\
         om-loop mind open|mint|withdraw|write-behind|show|find --dir DIR ...  the persistent embedded mind \
         (MIND-1; the engine needs the feature `mind`; `om-loop mind` alone prints its usage)"
    );
    ExitCode::from(2)
}

fn parse_args(mut it: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut endpoint = None;
    let mut model = None;
    let mut out = None;
    let mut task = None;
    let mut context_window = None;
    let mut api_key_env = None;
    let mut tokens = None;
    let mut max_turns = 30u32;
    let mut max_tool_calls = 200u32;
    let mut wall_seconds = 600u64;
    let mut model_call_seconds = 300u64;
    let mut shell_seconds = 30u64;
    let mut max_output_tokens = None;
    let mut temperature_milli = 0u16;
    let mut seed = None;
    let mut cancel_file = None;
    let mut no_executor = false;
    let mut executor_label: Option<String> = None;
    let mut no_lane = false;
    let mut archive_trigger: Option<u16> = None;
    let mut archive_keep: Option<u32> = None;
    let mut verifier = None;
    let mut gate_file: Option<PathBuf> = None;
    let mut contract_files: [Option<PathBuf>; 3] = [None, None, None];
    let mut mcp_server: Option<PathBuf> = None;
    let mut mcp_sha256 = None;
    let mut mcp_url: Option<String> = None;
    let mut mcp_key_env: Option<String> = None;
    let mut mcp_tools: Vec<String> = Vec::new();
    let mut mcp_args: Vec<String> = Vec::new();
    let mut mcp_env: Vec<(String, String)> = Vec::new();
    let mut mcp_env_from: Vec<(String, String)> = Vec::new();
    let mut turns_tool: Option<String> = None;
    let mut later: Vec<(String, u32)> = Vec::new();
    let mut text_yields = false;
    let mut no_builtin_tools = false;
    let mut judges: Vec<Judge> = Vec::new();
    let mut campaign = None;
    let mut _hooks = false;
    let mut tap = false;
    let mut whole_replies = false;
    let mut keep_steps = false;
    let mut from: Option<PathBuf> = None;
    let mut from_turn: Option<u32> = None;
    let mut seal = false;
    let mut governed = false;
    let mut governor_acts = None;
    let mut enrol_mind: Option<PathBuf> = None;
    let mut papers: Option<PathBuf> = None;
    let mut cite_judge: Option<PathBuf> = None;
    let mut cite_items: Option<PathBuf> = None;
    let mut unjailed_shell = false;
    let (mut offline_shell, mut shell_gpu) = (false, false);
    let mut shell_env: Vec<String> = Vec::new();
    let mut shell_read: Vec<PathBuf> = Vec::new();
    let mut shell_write: Vec<PathBuf> = Vec::new();
    let mut summary_grace_seconds: Option<u64> = None;
    let mut build_tools: Vec<String> = Vec::new();
    let mut kit: Option<PathBuf> = None;
    let mut packs: Vec<String> = Vec::new();
    let mut work_plans = false;
    let mut work_seconds: Option<u64> = None;
    let mut rerun_checks = false;
    let mut stall_limit = None;
    let mut memory_dir: Option<PathBuf> = None;
    let mut recall_k: Option<u32> = None;
    let mut reset_trigger: Option<u16> = None;
    let mut reset_budget: Option<u16> = None;
    let mut turn_start_reset: Option<u16> = None;
    let mut readback_limit: Option<u32> = None;
    let mut workspace_dir: Option<PathBuf> = None;
    let mut workspace_commit: Option<Vec<u8>> = None;
    let mut excludes: Vec<Exclusion> = Vec::new();
    let mut no_default_excludes = false;
    let mut slice_file: Option<PathBuf> = None;
    let mut slice_name: Option<Vec<u8>> = None;
    let mut graph_depth: Option<u32> = None;
    let mut graph_file_budget: Option<u16> = None;
    let mut turns: Option<PathBuf> = None;
    let mut code = false;
    let mut code_max_seams: Option<u32> = None;
    let mut symbol_pins = false;
    let mut library_url: Option<String> = None;
    let mut library_collection: Option<String> = None;
    let mut library_key_env: Option<String> = None;
    let mut library_ca: Option<PathBuf> = None;
    let mut library_hits: Option<u32> = None;
    let mut library_bytes: Option<u32> = None;
    let mut library_timeout: Option<u64> = None;
    let mut coord_flags = CoordFlags::default();
    let mut work_dir: Option<PathBuf> = None;
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        fn num<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
            v.parse()
                .map_err(|_| format!("{name} needs a number, got {v:?}"))
        }
        match a.as_str() {
            "--endpoint" => endpoint = Some(value("--endpoint")?),
            "--model" => model = Some(value("--model")?),
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--work-dir" => {
                if work_dir
                    .replace(PathBuf::from(value("--work-dir")?))
                    .is_some()
                {
                    return Err("--work-dir is given twice".to_string());
                }
            }
            "--context-window" => {
                context_window = Some(num("--context-window", value("--context-window")?)?)
            }
            "--api-key-env" => api_key_env = Some(value("--api-key-env")?),
            "--token-ceiling" => {
                let n: u64 = num("--token-ceiling", value("--token-ceiling")?)?;
                tokens = Some(TokenCeiling::Limit(n));
            }
            "--tokens-unlimited" => tokens = Some(TokenCeiling::Unlimited),
            "--max-turns" => max_turns = num("--max-turns", value("--max-turns")?)?,
            "--max-tool-calls" => {
                max_tool_calls = num("--max-tool-calls", value("--max-tool-calls")?)?
            }
            "--wall-seconds" => wall_seconds = num("--wall-seconds", value("--wall-seconds")?)?,
            "--shell-seconds" => {
                shell_seconds = num("--shell-seconds", value("--shell-seconds")?)?;
                if shell_seconds == 0 || shell_seconds > 3600 {
                    return Err(format!(
                        "--shell-seconds {shell_seconds} is outside 1..=3600"
                    ));
                }
            }
            "--model-call-seconds" => {
                model_call_seconds = num("--model-call-seconds", value("--model-call-seconds")?)?
            }
            "--max-output-tokens" => {
                max_output_tokens = Some(num("--max-output-tokens", value("--max-output-tokens")?)?)
            }
            "--temperature-milli" => {
                temperature_milli = num("--temperature-milli", value("--temperature-milli")?)?
            }
            "--seed" => seed = Some(num("--seed", value("--seed")?)?),
            "--no-executor" => no_executor = true,
            "--executor-label" => executor_label = Some(value("--executor-label")?),
            "--no-lane" => no_lane = true,
            "--cancel-file" => cancel_file = Some(PathBuf::from(value("--cancel-file")?)),
            "--archive-trigger-permille" => {
                archive_trigger = Some(num(
                    "--archive-trigger-permille",
                    value("--archive-trigger-permille")?,
                )?)
            }
            "--archive-keep-turns" => {
                archive_keep = Some(num("--archive-keep-turns", value("--archive-keep-turns")?)?)
            }
            "--verifier" => {
                let name = value("--verifier")?;
                if !VERIFIERS.contains(&name.as_str()) {
                    return Err(format!(
                        "no finish checker is called {name:?}; the ones built are engineering_verify and test_command, and {HANDBACK} for a governed dispatch"
                    ));
                }
                verifier = Some(name.into_bytes());
            }
            "--gate" => gate_file = Some(PathBuf::from(value("--gate")?)),
            "--contract" => contract_files[0] = Some(PathBuf::from(value("--contract")?)),
            "--contract-base" => contract_files[1] = Some(PathBuf::from(value("--contract-base")?)),
            "--contract-brief" => {
                contract_files[2] = Some(PathBuf::from(value("--contract-brief")?))
            }
            "--mcp-server" => mcp_server = Some(PathBuf::from(value("--mcp-server")?)),
            "--mcp-url" => mcp_url = Some(value("--mcp-url")?),
            "--mcp-key-env" => mcp_key_env = Some(value("--mcp-key-env")?),
            "--mcp-server-sha256" => {
                mcp_sha256 = Some(digest_hex(
                    "--mcp-server-sha256",
                    &value("--mcp-server-sha256")?,
                )?)
            }
            "--mcp-tool" => {
                let name = value("--mcp-tool")?;
                if mcp_tools.contains(&name) {
                    return Err(format!("--mcp-tool {name} is named twice"));
                }
                mcp_tools.push(name);
            }
            "--mcp-tool-from-turn" => {
                let (name, n) = later_tool_pair(&value("--mcp-tool-from-turn")?)?;
                if later.iter().any(|(k, _)| *k == name) {
                    return Err(format!("--mcp-tool-from-turn names the tool {name} twice"));
                }
                later.push((name, n));
            }
            "--mcp-arg" => mcp_args.push(value("--mcp-arg")?),
            "--mcp-env" => {
                let (key, val) = mcp_env_pair(&value("--mcp-env")?)?;
                if mcp_env.iter().any(|(k, _)| *k == key) {
                    return Err(format!("--mcp-env names the KEY {key:?} twice"));
                }
                mcp_env.push((key, val));
            }
            "--mcp-env-from" => {
                let (key, var) = mcp_env_from_pair(&value("--mcp-env-from")?)?;
                if mcp_env_from.iter().any(|(k, _)| *k == key) {
                    return Err(format!("--mcp-env-from names the KEY {key:?} twice"));
                }
                mcp_env_from.push((key, var));
            }
            "--turns-tool" => {
                let name = value("--turns-tool")?;
                if !turn_port_name_ok(&name) {
                    return Err(format!(
                        "--turns-tool {name:?} is not 1 to 64 bytes of [A-Za-z0-9_-], the plan's turn port names"
                    ));
                }
                if turns_tool.replace(name).is_some() {
                    return Err("--turns-tool is given twice".to_string());
                }
            }
            "--text-yields" => text_yields = true,
            "--no-builtin-tools" => no_builtin_tools = true,
            "--judge" => {
                let judge = Judge::parse(&value("--judge")?)?;
                if judges.contains(&judge) {
                    return Err(format!("--judge {} is named twice", judge.name()));
                }
                judges.push(judge);
            }
            "--campaign" => campaign = Some(value("--campaign")?),
            "--hooks" => _hooks = true,
            "--tap" => tap = true,
            "--whole-replies" => whole_replies = true,
            "--keep-steps" => keep_steps = true,
            "--from" => from = Some(PathBuf::from(value("--from")?)),
            "--from-turn" => {
                let turn = value("--from-turn")?;
                let bad = |_| format!("--from-turn: not a turn's number: {turn:?}");
                from_turn = Some(turn.parse().map_err(bad)?);
            }
            "--seal" => seal = true,
            "--governed" => governed = true,
            "--governor-acts" => {
                let file = PathBuf::from(value("--governor-acts")?);
                governor_acts = Some(om_harness_model::past_runs::PastRuns::read(&file)?);
            }
            "--enrol-mind" => {
                // Refused before anything is written: without the engine
                // the mind cannot be opened, and a run whose atoms cannot be
                // minted is not asked for.
                if cfg!(not(feature = "mind")) {
                    return Err("--enrol-mind needs the mind's store, which this build \
                         does not hold: build om-loop with `--features mind`"
                        .to_string());
                }
                if enrol_mind
                    .replace(PathBuf::from(value("--enrol-mind")?))
                    .is_some()
                {
                    return Err("--enrol-mind is given twice".to_string());
                }
            }
            "--papers" => {
                if papers.replace(PathBuf::from(value("--papers")?)).is_some() {
                    return Err("--papers is given twice".to_string());
                }
            }
            "--cite-judge" => {
                let file = PathBuf::from(value("--cite-judge")?);
                if cite_judge.replace(file).is_some() {
                    return Err("--cite-judge is given twice".to_string());
                }
            }
            "--cite-items" => {
                let file = PathBuf::from(value("--cite-items")?);
                if cite_items.replace(file).is_some() {
                    return Err("--cite-items is given twice".to_string());
                }
            }
            "--unjailed-shell" => unjailed_shell = true,
            "--offline-shell" => offline_shell = true,
            "--shell-env" => shell_env.push(value("--shell-env")?),
            "--shell-gpu" => shell_gpu = true,
            "--shell-read" => shell_read.push(PathBuf::from(value("--shell-read")?)),
            "--shell-write" => shell_write.push(PathBuf::from(value("--shell-write")?)),
            "--summary-grace-seconds" => {
                summary_grace_seconds = Some(num(
                    "--summary-grace-seconds",
                    value("--summary-grace-seconds")?,
                )?)
            }
            "--kit" => kit = Some(PathBuf::from(value("--kit")?)),
            "--pack" => packs.push(value("--pack")?),
            "--work-plans" => work_plans = true,
            "--work-seconds" => {
                let n = num("--work-seconds", value("--work-seconds")?)?;
                if n == 0 {
                    return Err("--work-seconds must be at least 1".to_string());
                }
                work_seconds = Some(n);
            }
            "--rerun-checks" => rerun_checks = true,
            "--build-tool" => {
                let name = value("--build-tool")?;
                if build_tools.contains(&name) {
                    return Err(format!("--build-tool {name} is named twice"));
                }
                build_tools.push(name);
            }
            "--stall-limit" => stall_limit = Some(num("--stall-limit", value("--stall-limit")?)?),
            "--memory" => memory_dir = Some(PathBuf::from(value("--memory")?)),
            "--memory-recall-k" => {
                recall_k = Some(num("--memory-recall-k", value("--memory-recall-k")?)?)
            }
            "--reset-trigger-permille" => {
                reset_trigger = Some(num(
                    "--reset-trigger-permille",
                    value("--reset-trigger-permille")?,
                )?)
            }
            "--turn-start-reset-permille" => {
                turn_start_reset = Some(num(
                    "--turn-start-reset-permille",
                    value("--turn-start-reset-permille")?,
                )?)
            }
            "--reset-budget-permille" => {
                reset_budget = Some(num(
                    "--reset-budget-permille",
                    value("--reset-budget-permille")?,
                )?)
            }
            "--readback-limit" => {
                readback_limit = Some(num("--readback-limit", value("--readback-limit")?)?)
            }
            "--workspace" => workspace_dir = Some(PathBuf::from(value("--workspace")?)),
            "--workspace-commit" => {
                workspace_commit = Some(commit_hex(&value("--workspace-commit")?)?)
            }
            "--workspace-exclude" | "--workspace-exclude-name" => {
                let flag = a.clone();
                excludes.push(exclusion_flag(&flag, value(&flag)?)?)
            }
            "--workspace-no-default-excludes" => no_default_excludes = true,
            "--slice" => slice_file = Some(PathBuf::from(value("--slice")?)),
            "--slice-name" => slice_name = Some(value("--slice-name")?.into_bytes()),
            "--graph-depth" => graph_depth = Some(num("--graph-depth", value("--graph-depth")?)?),
            "--graph-file-budget-permille" => {
                graph_file_budget = Some(num(
                    "--graph-file-budget-permille",
                    value("--graph-file-budget-permille")?,
                )?)
            }
            "--code" => code = true,
            "--symbol-pins" => symbol_pins = true,
            "--code-max-seams" => {
                code_max_seams = Some(num("--code-max-seams", value("--code-max-seams")?)?)
            }
            "--turns" => {
                if turns.replace(PathBuf::from(value("--turns")?)).is_some() {
                    return Err("--turns is given twice".to_string());
                }
            }
            "--library" => {
                if library_url.replace(value("--library")?).is_some() {
                    return Err("--library is given twice; a run reads one library".to_string());
                }
            }
            "--library-collection" => library_collection = Some(value("--library-collection")?),
            "--key-env" => library_key_env = Some(value("--key-env")?),
            "--ca" => library_ca = Some(PathBuf::from(value("--ca")?)),
            "--library-hits" => {
                library_hits = Some(num("--library-hits", value("--library-hits")?)?)
            }
            "--library-bytes" => {
                library_bytes = Some(num("--library-bytes", value("--library-bytes")?)?)
            }
            "--library-timeout-ms" => {
                library_timeout = Some(num("--library-timeout-ms", value("--library-timeout-ms")?)?)
            }
            o if coord_run::VALUE_OPTIONS.contains(&o) => {
                let v = value(o)?;
                coord_flags.take(o, Some(v))?;
            }
            o if coord_run::FLAG_OPTIONS.contains(&o) => {
                coord_flags.take(o, None)?;
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => {
                if task.replace(PathBuf::from(other)).is_some() {
                    return Err("more than one task file".to_string());
                }
            }
        }
    }
    let archive = match (archive_trigger, archive_keep) {
        (None, None) => None,
        (Some(trigger), Some(keep)) => Some((trigger, keep)),
        (Some(_), None) => {
            return Err("--archive-trigger-permille needs --archive-keep-turns".to_string())
        }
        (None, Some(_)) => {
            return Err("--archive-keep-turns needs --archive-trigger-permille".to_string())
        }
    };
    if mcp_url.is_some() {
        if mcp_server.is_some() || mcp_sha256.is_some() {
            return Err(
                "--mcp-url and --mcp-server: the MCP tools come from one server; give one"
                    .to_string(),
            );
        }
        let program_only = [
            (!mcp_args.is_empty(), "--mcp-arg"),
            (!mcp_env.is_empty(), "--mcp-env"),
            (!mcp_env_from.is_empty(), "--mcp-env-from"),
        ];
        if let Some((_, flag)) = program_only.iter().find(|(given, _)| *given) {
            return Err(format!(
                "{flag} is of an MCP server's process; --mcp-url names an endpoint"
            ));
        }
    } else if mcp_key_env.is_some() {
        return Err(
            "--mcp-key-env needs --mcp-url: it is the bearer key of that endpoint".to_string(),
        );
    }
    if mcp_server.is_none() && mcp_url.is_none() {
        let without = [
            (!mcp_args.is_empty(), "--mcp-arg"),
            (!mcp_env.is_empty(), "--mcp-env"),
            (!mcp_env_from.is_empty(), "--mcp-env-from"),
            (turns_tool.is_some(), "--turns-tool"),
            (!later.is_empty(), "--mcp-tool-from-turn"),
        ];
        if let Some((_, flag)) = without.iter().find(|(given, _)| *given) {
            return Err(format!(
                "{flag} needs --mcp-server: it is of the MCP server's process"
            ));
        }
    }
    if let Some((key, _)) = mcp_env_from
        .iter()
        .find(|(key, _)| mcp_env.iter().any(|(k, _)| k == key))
    {
        return Err(format!(
            "--mcp-env and --mcp-env-from both name the KEY {key:?}; give one"
        ));
    }
    if let Some(name) = &turns_tool {
        if mcp_tools.contains(name) {
            return Err(format!(
                "--turns-tool {name} is also an --mcp-tool; the turn tool is never offered to the model"
            ));
        }
        if turns.is_some() {
            return Err(
                "--turns-tool and --turns: the user turns come from one source; give one"
                    .to_string(),
            );
        }
    }
    for (name, n) in &later {
        if mcp_tools.contains(name) {
            return Err(format!(
                "--mcp-tool-from-turn {name}={n} and --mcp-tool {name}: a tool is offered from user turn 1 or from a later one; give one"
            ));
        }
        if turns_tool.as_ref() == Some(name) {
            return Err(format!(
                "--mcp-tool-from-turn {name}={n} names the --turns-tool; the turn tool is never offered to the model"
            ));
        }
    }
    // Sorted by name: the plan names its later tools in ascending order.
    later.sort();
    // Packet PACK-1: the kit is read before the MCP tools are settled, so
    // the MCP tools of the chosen packs join the `--mcp-tool`s.
    let kit = match kit {
        None if !packs.is_empty() => return Err("--pack needs --kit".to_string()),
        None => None,
        Some(path) => Some(om_harness_model::kit::RunKit::open(&path, &packs)?),
    };
    if let Some(k) = &kit {
        let from_packs = k.pack_mcp();
        if !from_packs.is_empty() && mcp_server.is_none() && mcp_url.is_none() {
            return Err(format!(
                "--pack names MCP tools {from_packs:?}; give the server with --mcp-server or --mcp-url"
            ));
        }
        for n in from_packs {
            if !mcp_tools.contains(&n) {
                mcp_tools.push(n);
            }
        }
    }
    let asked = !mcp_tools.is_empty() || turns_tool.is_some() || !later.is_empty();
    let mcp_server_given = mcp_server.is_some();
    let mcp = match (mcp_server, mcp_sha256) {
        (None, None) if mcp_url.is_some() => {
            if !asked {
                return Err("--mcp-url needs at least one --mcp-tool or a --turns-tool".to_string());
            }
            // The egress rule (C33) and the endpoint's TLS rule, before
            // anything is written.
            let url = mcp_url.as_deref().unwrap_or_default();
            om_harness_mcp::check_url(url).map_err(|e| format!("--mcp-url {url}: {e}"))?;
            om_hosted::endpoint::Endpoint::parse(url, "--mcp-url")
                .map_err(|e| format!("--mcp-url {url}: {e}"))?;
            Some(McpArgs {
                server: McpServerArg::Url {
                    url: mcp_url.take().unwrap_or_default(),
                    key_env: mcp_key_env.take(),
                },
                tools: mcp_tools,
                args: mcp_args,
                env: mcp_env,
                env_from: mcp_env_from,
                turns_tool,
                later,
            })
        }
        (None, None) if mcp_tools.is_empty() => None,
        (Some(program), Some(sha256)) if asked => Some(McpArgs {
            server: McpServerArg::Program { program, sha256 },
            tools: mcp_tools,
            args: mcp_args,
            env: mcp_env,
            env_from: mcp_env_from,
            turns_tool,
            later,
        }),
        (Some(_), Some(_)) => {
            return Err("--mcp-server needs at least one --mcp-tool or a --turns-tool".to_string())
        }
        (Some(_), None) => {
            return Err(
                "--mcp-server needs --mcp-server-sha256, the digest of the program file"
                    .to_string(),
            )
        }
        (None, _) => {
            return Err(
                "--mcp-server-sha256 and --mcp-tool need --mcp-server (or --mcp-url)".to_string(),
            )
        }
    };
    // Packet COORD-4: the test command needs its gate file and the
    // workspace it runs in; a gate file needs that verifier.
    let test_command = verifier.as_deref() == Some(TEST_COMMAND.as_bytes());
    let gate = match (gate_file, test_command) {
        (None, false) => None,
        (Some(_), false) => {
            return Err(
                "--gate needs --verifier test_command: the gate is that verifier's command"
                    .to_string(),
            )
        }
        (None, true) => {
            return Err(
                "--verifier test_command needs --gate FILE, the command it runs".to_string(),
            )
        }
        (Some(file), true) => {
            if workspace_dir.is_none() {
                return Err(
                    "--verifier test_command needs --workspace: the gate runs in the run's workspace"
                        .to_string(),
                );
            }
            let bytes = fs::read(&file)
                .map_err(|e| format!("cannot read the gate file {}: {e}", file.display()))?;
            Some(parse_gate(&bytes)?)
        }
    };
    // Packet GOVERN-2: the handback checker and what it reads go together.
    let handback = verifier.as_deref() == Some(HANDBACK.as_bytes());
    let contract = match (contract_files, handback) {
        ([None, None, None], false) => None,
        ([Some(contract), Some(base), Some(brief)], true) => {
            if workspace_dir.is_none() {
                return Err(format!(
                    "--verifier {HANDBACK} needs --workspace: the tree the handback is of"
                ));
            }
            Some(ContractArgs {
                contract,
                base,
                brief,
            })
        }
        _ => {
            return Err(format!(
                "--verifier {HANDBACK}, --contract, --contract-base and --contract-brief go together (om-loop dispatch --prereg gives them)"
            ))
        }
    };
    if stall_limit.is_some() && verifier.is_none() {
        return Err(
            "--stall-limit needs --verifier: the verifier is the gate an attempt is measured at"
                .to_string(),
        );
    }
    let memory = match (memory_dir, recall_k) {
        (None, None) => None,
        (None, Some(_)) => return Err("--memory-recall-k needs --memory".to_string()),
        (Some(dir), k) => Some((dir, k.unwrap_or(DEFAULT_RECALL_K))),
    };
    let reset = match reset_trigger {
        None if reset_budget.is_some() => {
            return Err("--reset-budget-permille needs --reset-trigger-permille".to_string())
        }
        None if readback_limit.is_some() => {
            return Err("--readback-limit needs --reset-trigger-permille".to_string())
        }
        None => None,
        Some(_) if archive.is_some() => {
            return Err(
                "--reset-trigger-permille and --archive-trigger-permille each replace the history their own way; give one"
                    .to_string(),
            )
        }
        Some(trigger_permille) => Some(ResetPolicy {
            trigger_permille,
            budget_permille: reset_budget.unwrap_or(DEFAULT_RESET_BUDGET_PERMILLE),
            readback_limit: readback_limit.unwrap_or(DEFAULT_READBACK_LIMIT),
        }),
    };
    if governor_acts.is_some() && (governed || reset.is_none()) {
        return Err(
            "--governor-acts chooses the reset trigger: it needs --reset-trigger-permille (the highest it may choose), and stands in place of --governed"
                .to_string(),
        );
    }
    if turn_start_reset.is_some() && (reset.is_none() || governor_acts.is_some() || governed) {
        return Err(
            "--turn-start-reset-permille needs --reset-trigger-permille and stands without --governor-acts and --governed"
                .to_string(),
        );
    }
    if workspace_dir.is_none() && (!excludes.is_empty() || no_default_excludes) {
        return Err(
            "--workspace-exclude, --workspace-exclude-name and --workspace-no-default-excludes need --workspace"
                .to_string(),
        );
    }
    // Canonical: the default set unless dropped, sorted, each once.
    let excludes = canonical_exclusions(excludes, no_default_excludes)?;
    let slice = match (slice_file, slice_name) {
        (None, None) => None,
        (Some(_), None) | (None, Some(_)) => {
            return Err("--slice and --slice-name each need the other".to_string())
        }
        (Some(_), Some(_)) if workspace_dir.is_none() => {
            return Err(
                "--slice needs --workspace: a slice names the workspace's paths".to_string(),
            )
        }
        (Some(file), Some(name)) => Some((file, name)),
    };
    let workspace = match (workspace_dir, workspace_commit) {
        (None, None) => None,
        (Some(dir), Some(commit)) => Some((dir, commit, excludes)),
        (Some(_), None) => {
            return Err(
                "--workspace needs --workspace-commit, the commit every file key names".to_string(),
            )
        }
        (None, Some(_)) => return Err("--workspace-commit needs --workspace".to_string()),
    };
    let graph =
        match (graph_depth, graph_file_budget) {
            (None, None) => None,
            (None, Some(_)) => {
                return Err("--graph-file-budget-permille needs --graph-depth".to_string())
            }
            (Some(_), _) if workspace.is_none() => {
                return Err(
                    "--graph-depth needs --workspace: the files it pins are the workspace's"
                        .to_string(),
                )
            }
            (Some(_), _) if reset.is_none() => return Err(
                "--graph-depth needs --reset-trigger-permille: the graph is handed in at a reset"
                    .to_string(),
            ),
            (Some(depth), budget) => Some(GraphPolicy {
                depth,
                file_budget_permille: budget.unwrap_or(DEFAULT_GRAPH_FILE_BUDGET_PERMILLE),
                symbol_pins,
            }),
        };
    // Packet CODE-4: a symbol flag with no workspace, or under the history
    // of plans 1 to 8, is refused here, before anything is opened.
    let code = match (code, code_max_seams) {
        (false, None) => None,
        (false, Some(_)) => return Err("--code-max-seams needs --code".to_string()),
        (true, _) if workspace.is_none() => {
            return Err(
                "--code needs --workspace: the code graph is of the workspace's files".to_string(),
            )
        }
        (true, max) => Some(max.unwrap_or(DEFAULT_CODE_MAX_SEAMS)),
    };
    // Packet CODE-PIN: symbol pins are a rule of the reset's handing under
    // the code graph, of plan version 15.
    if symbol_pins {
        if graph.is_none() {
            return Err(
                "--symbol-pins needs --graph-depth: symbols are pinned where a reset hands in the files its walk reached"
                    .to_string(),
            );
        }
        if code.is_none() {
            return Err(
                "--symbol-pins needs --code: without the code graph no symbol was read".to_string(),
            );
        }
    }
    let live_grace_millis = live_grace(summary_grace_seconds)?;
    // Sorted: the plan names its build tools in ascending order.
    build_tools.sort();
    let turn_flag = match (&turns, mcp.as_ref().and_then(|m| m.turns_tool.as_ref())) {
        (Some(_), _) => Some("--turns"),
        (None, Some(_)) => Some("--turns-tool"),
        (None, None) => None,
    };
    if let (Some(flag), Some(_)) = (turn_flag, archive) {
        return Err(format!(
            "{flag} and --archive-trigger-permille: a session's earlier turns would be archived out of the history; give one (--reset-trigger-permille keeps them)"
        ));
    }
    // Packet HAR-SUITE-TOOLS: held to every option that needs `finish` or
    // the shell, here, before anything is written.
    if no_builtin_tools {
        no_builtin_tools_refusal(&NoBuiltinFlags {
            text_yields,
            mcp_tools: mcp.as_ref().map_or(0, |m| m.tools.len()),
            verifier: verifier.is_some(),
            stall_limit: stall_limit.is_some(),
            executor_label: executor_label.is_some(),
            build_shell: build_tools.iter().any(|n| n == "shell"),
            shell_jail_flags: unjailed_shell
                || offline_shell
                || shell_gpu
                || !shell_env.is_empty()
                || !shell_read.is_empty()
                || !shell_write.is_empty(),
        })?;
    }
    let shell_jail = shell_jail_of(unjailed_shell, offline_shell, shell_gpu)?;
    // The variables that hold a key: the model's, the library's and the
    // MCP server's. A command is given none of them, nor another variable
    // with the same value. A proxy's address handed to the server is not
    // one of them: the commands may need the same.
    let keys: Vec<&str> = [&api_key_env, &library_key_env]
        .into_iter()
        .filter_map(|k| k.as_deref())
        .chain(
            mcp.iter()
                .flat_map(|m| m.env_from.iter().map(|(_, var)| var.as_str()))
                .filter(|var| !shell::PROXIES.contains(var)),
        )
        .collect();
    if no_executor && !shell_env.is_empty() {
        return Err(
            "--shell-env gives the run's commands a variable, and --no-executor gives the run no command"
                .to_string(),
        );
    }
    let shell_env = shell::passed(&shell_env, &keys, |name| std::env::var_os(name))?;
    if unjailed_shell && !(shell_read.is_empty() && shell_write.is_empty()) {
        return Err(
            "--unjailed-shell and --shell-read/--shell-write: the paths widen a jail, and the option runs without one"
                .to_string(),
        );
    }
    for (flag, paths) in [
        ("--shell-read", &shell_read),
        ("--shell-write", &shell_write),
    ] {
        if let Some(p) = paths.iter().find(|p| !p.is_absolute()) {
            return Err(format!("{flag} {}: the path is not absolute", p.display()));
        }
    }
    if text_yields && turn_flag.is_none() {
        return Err(
            "--text-yields needs a turn source (--turns FILE or --turns-tool NAME): a reply with no tool call hands the turn back to it"
                .to_string(),
        );
    }
    let later_given = mcp.as_ref().is_some_and(|m| !m.later.is_empty());
    if later_given && turn_flag.is_none() {
        return Err(
            "--mcp-tool-from-turn needs a turn source (--turns FILE or --turns-tool NAME): a tool is offered from a later user turn"
                .to_string(),
        );
    }
    if campaign.is_some() && judges.is_empty() {
        return Err(
            "--campaign names the campaign of the judged receipt; give a --judge".to_string(),
        );
    }
    let library = library_args(LibraryFlags {
        url: library_url,
        collection: library_collection,
        key_env: library_key_env,
        ca: library_ca,
        hits: library_hits,
        bytes: library_bytes,
        timeout: library_timeout,
    })?;
    // Packet COORD-3: the coordination options are held to their rules
    // here, before anything is written.
    let coord = coord_run::resolve(
        coord_flags,
        coord_run::RunFacts {
            stall_limit: stall_limit.is_some(),
            build_tools: &build_tools,
        },
    )?;
    // Packet CITE-1: the judge's options are held to their rules here,
    // before anything is written.
    if cite_judge.is_some() && papers.is_none() {
        return Err(
            "--cite-judge needs --papers: a judge reads what the run cited from a library"
                .to_string(),
        );
    }
    if cite_items.is_some() {
        let with = [
            ("--papers", papers.is_some()),
            ("--cite-judge", cite_judge.is_some()),
            ("--enrol-mind", enrol_mind.is_some()),
        ];
        if let Some((option, _)) = with.iter().find(|(_, given)| *given) {
            return Err(format!(
                "--cite-items and {option}: a judge's run cites nothing, has no judge and enrols nothing"
            ));
        }
    }
    let cite_judge = cite_judge
        .as_deref()
        .map(|file| judge_options(file, model.as_deref()))
        .transpose()?;
    // Packet DISPATCH-ID: the label is held to the executor's rule here,
    // before anything is written.
    if let Some(label) = &executor_label {
        if no_executor {
            return Err(
                "--executor-label names the shell executor's directory, and --no-executor gives the run no executor"
                    .to_string(),
            );
        }
        om_harness::check_label(label.as_bytes()).map_err(|e| format!("--executor-label: {e}"))?;
    }
    work_refusal(&WorkFlags {
        kit: kit.is_some(),
        work_plans,
        work_seconds: work_seconds.is_some(),
        rerun_checks,
        no_executor,
        no_builtin_tools,
        unjailed_shell,
    })?;
    // Packet ACP-1: these still look at OUT/work (the work tool's check, the
    // kit's trial, the MCP server's working directory); beside a work
    // folder of the person's own they would look at an empty folder and
    // say nothing, so they are refused until each takes the folder from
    // one place.
    if work_dir.is_some() {
        for (given, flag) in [
            (work_plans, "--work-plans"),
            (kit.is_some(), "--kit"),
            (mcp_server_given, "--mcp-server"),
        ] {
            if given {
                return Err(format!(
                    "{flag} is refused beside --work-dir (it still works in the run's own work folder)"
                ));
            }
        }
    }
    let from = match (from, from_turn) {
        (None, None) => None,
        (Some(run), Some(turn)) => Some((run, turn)),
        _ => return Err("--from RUN and --from-turn N: give both".to_string()),
    };
    if from.is_some() && (kit.is_some() || work_plans || mcp.is_some()) {
        return Err(
            "--from: what a kit, a work plan's record or an MCP server held at the turn is not kept, so a run that has one cannot be started from a turn"
                .to_string(),
        );
    }
    Ok(Args {
        keep_steps,
        from,
        kit,
        work_plans,
        work_seconds: work_seconds.unwrap_or(work_tool::DEFAULT_WORK_SECONDS),
        rerun_checks,
        endpoint: endpoint.ok_or("--endpoint is required")?,
        model: model.ok_or("--model is required")?,
        out: out.ok_or("--out is required")?,
        task: task.ok_or("a task file is required")?,
        context_window,
        api_key_env,
        tokens: tokens.ok_or(
            "state the token ceiling: --token-ceiling N, or --tokens-unlimited to say there is none",
        )?,
        max_turns,
        max_tool_calls,
        wall_seconds,
        model_call_seconds,
        shell_seconds,
        max_output_tokens,
        temperature_milli,
        seed,
        cancel_file,
        no_executor,
        executor_label,
        no_lane,
        archive,
        verifier,
        gate,
        contract,
        mcp,
        judges,
        campaign,
        hooks: true,
        tap: match (tap, whole_replies) {
            (true, false) => Some(Asked::Streamed),
            _ => Some(Asked::Whole),
        },
        seal,
        governed,
        governor_acts,
        turn_start_reset,
        enrol_mind,
        papers,
        cite_judge,
        cite_items,
        build_tools,
        stall_limit,
        memory,
        reset,
        workspace,
        graph,
        slice,
        turns,
        text_yields,
        no_builtin_tools,
        unjailed_shell,
        shell_jail,
        shell_read,
        shell_write,
        lead: std::env::var(shell::LEAD_VAR).ok(),
        shell_env,
        code,
        live_grace_millis,
        library,
        coord,
        work_dir,
    })
}

/// What `--work-plans` and `--kit` are held against (packets KIT-1 and
/// KIT-3).
struct WorkFlags {
    kit: bool,
    work_plans: bool,
    work_seconds: bool,
    rerun_checks: bool,
    no_executor: bool,
    no_builtin_tools: bool,
    unjailed_shell: bool,
}

/// HARDEN-1 finding H-7: the jail the options shape. Each option is refused
/// beside `--unjailed-shell`, which runs without one.
fn shell_jail_of(unjailed: bool, offline: bool, gpu: bool) -> Result<shell::JailChoice, String> {
    for (given, flag) in [(offline, "--offline-shell"), (gpu, "--shell-gpu")] {
        if given && unjailed {
            return Err(format!(
                "--unjailed-shell and {flag}: the option shapes the shell's jail, and --unjailed-shell runs without one"
            ));
        }
    }
    let network = match offline {
        true => om_harness::jail::Network::Closed,
        false => om_harness::jail::Network::Internet,
    };
    Ok(shell::JailChoice { network, gpu })
}

/// A work plan runs typed, in the jail, with its processes ended; whatever
/// asks for less is refused by both names.
fn work_refusal(f: &WorkFlags) -> Result<(), String> {
    let about = [
        ("--work-seconds", f.work_seconds),
        ("--rerun-checks", f.rerun_checks),
    ];
    if let Some((flag, _)) = about
        .iter()
        .find(|(_, given)| *given && !f.work_plans && !f.kit)
    {
        return Err(format!(
            "{flag} needs --work-plans or --kit: no other tool runs work plans"
        ));
    }
    let both = [
        (
            f.no_executor,
            "--no-executor",
            "the plans would have nothing to run them",
        ),
        (
            f.no_builtin_tools,
            "--no-builtin-tools",
            "the tools an agent wrote and the plans it writes need a run that ends with finish",
        ),
        (
            f.unjailed_shell,
            "--unjailed-shell",
            "what an agent wrote runs only in the jail",
        ),
    ];
    let with = |flag: &str, given: bool, all: &[(bool, &str, &str)]| {
        let hit = all.iter().find(|(is, _, _)| given && *is);
        hit.map_or(Ok(()), |(_, other, why)| {
            Err(format!("{flag} and {other}: {why}"))
        })
    };
    with("--kit", f.kit, &both)?;
    with("--work-plans", f.work_plans, &both)
}

/// What `--no-builtin-tools` is held against (packet HAR-SUITE-TOOLS).
struct NoBuiltinFlags {
    text_yields: bool,
    /// How many `--mcp-tool`s were given.
    mcp_tools: usize,
    verifier: bool,
    stall_limit: bool,
    executor_label: bool,
    /// `--build-tool shell`.
    build_shell: bool,
    /// `--unjailed-shell`, `--offline-shell`, `--shell-gpu`, `--shell-env`,
    /// `--shell-read` or `--shell-write`.
    shell_jail_flags: bool,
}

/// Packet HAR-SUITE-TOOLS: `--no-builtin-tools` beside what it cannot stand
/// with, each refused by both names.
fn no_builtin_tools_refusal(f: &NoBuiltinFlags) -> Result<(), String> {
    if !f.text_yields {
        return Err(
            "--no-builtin-tools needs --text-yields (and so --turns FILE or --turns-tool NAME): with no finish tool the session ends when the turn source does, and a reply with no tool call is what hands a turn back to it"
                .to_string(),
        );
    }
    if f.stall_limit {
        return Err(
            "--no-builtin-tools and --stall-limit: every attempt at the gate is a finish, and the plan would offer none"
                .to_string(),
        );
    }
    if f.verifier {
        return Err(
            "--no-builtin-tools and --verifier: the verifier checks a finish, and the plan would offer none"
                .to_string(),
        );
    }
    if f.shell_jail_flags {
        return Err(
            "--no-builtin-tools and --unjailed-shell/--offline-shell/--shell-gpu/--shell-env/--shell-read/--shell-write: the options are about the shell, and the plan would offer none"
                .to_string(),
        );
    }
    if f.executor_label {
        return Err(
            "--no-builtin-tools and --executor-label: the label names the shell executor, and the plan would offer no shell"
                .to_string(),
        );
    }
    if f.build_shell {
        return Err(
            "--no-builtin-tools and --build-tool shell: the plan would offer no shell to gate"
                .to_string(),
        );
    }
    if f.mcp_tools == 0 {
        return Err(
            "--no-builtin-tools needs at least one --mcp-tool: with neither finish nor shell the first request would offer the model no tool"
                .to_string(),
        );
    }
    Ok(())
}

/// The library options as given, before they are held to each other.
struct LibraryFlags {
    url: Option<String>,
    collection: Option<String>,
    key_env: Option<String>,
    ca: Option<PathBuf>,
    hits: Option<u32>,
    bytes: Option<u32>,
    timeout: Option<u64>,
}

/// Packet LIB-PORT: the library options held to each other. Without
/// `--library` every other one is refused by name, as an MCP option is
/// without `--mcp-server`; with it the collection is required and the
/// bounds are the plan's ranges. The URL's own rule (TLS for every host
/// that is not loopback) is the endpoint's, checked when the run opens the
/// library, before anything is written.
fn library_args(f: LibraryFlags) -> Result<Option<LibraryArgs>, String> {
    let Some(url) = f.url else {
        let without = [
            (f.collection.is_some(), "--library-collection"),
            (f.key_env.is_some(), "--key-env"),
            (f.ca.is_some(), "--ca"),
            (f.hits.is_some(), "--library-hits"),
            (f.bytes.is_some(), "--library-bytes"),
            (f.timeout.is_some(), "--library-timeout-ms"),
        ];
        return match without.iter().find(|(given, _)| *given) {
            Some((_, flag)) => Err(format!(
                "{flag} needs --library: it is of the hosted library's endpoint"
            )),
            None => Ok(None),
        };
    };
    let Some(collection) = f.collection else {
        return Err(
            "--library needs --library-collection, the collection the queries are asked of"
                .to_string(),
        );
    };
    let max_hits = f.hits.unwrap_or(DEFAULT_LIBRARY_HITS);
    if !(1..=MAX_LIBRARY_HITS).contains(&max_hits) {
        return Err(format!(
            "--library-hits is outside 1 to {MAX_LIBRARY_HITS} (given {max_hits})"
        ));
    }
    let max_shown_bytes = f.bytes.unwrap_or(DEFAULT_LIBRARY_BYTES);
    if !(MIN_LIBRARY_SHOWN_BYTES..=MAX_LIBRARY_SHOWN_BYTES).contains(&max_shown_bytes) {
        return Err(format!(
            "--library-bytes is outside {MIN_LIBRARY_SHOWN_BYTES} to {MAX_LIBRARY_SHOWN_BYTES} (given {max_shown_bytes})"
        ));
    }
    let timeout_millis = f.timeout.unwrap_or(DEFAULT_LIBRARY_TIMEOUT_MILLIS);
    if !(1..=600_000).contains(&timeout_millis) {
        return Err(format!(
            "--library-timeout-ms is outside 1 to 600000 (given {timeout_millis})"
        ));
    }
    Ok(Some(LibraryArgs {
        url,
        collection,
        key_env: f.key_env,
        ca: f.ca,
        max_hits,
        max_shown_bytes,
        timeout_millis,
    }))
}

/// Packet HAR-LIVE: the summary grace of the plan's live policy in
/// milliseconds.
fn live_grace(seconds: Option<u64>) -> Result<u64, String> {
    let seconds = seconds.unwrap_or(DEFAULT_SUMMARY_GRACE_SECONDS);
    if !(1..=86_400).contains(&seconds) {
        return Err(format!(
            "--summary-grace-seconds is outside 1 to 86400 (given {seconds})"
        ));
    }
    Ok(seconds * 1000)
}

/// Packet HAR-LIVE: the lines `run.txt` states about the wall, for a plan
/// with the live policy; empty otherwise.
fn wall_lines(plan: &LoopPlan) -> String {
    let parts = plan.parts();
    let Some(live) = parts.policy.live else {
        return String::new();
    };
    let wall = parts.budget.wall_millis;
    let call = parts.budget.model_call_wall_millis;
    let grace = live.summary_grace_millis;
    let summary = call.min(grace);
    format!(
        "wall_millis: {wall}\n\
         model_call_limit_millis: min({call}, time left to the wall), never under {MIN_MODEL_CALL_MILLIS}\n\
         summary_grace_millis: {grace}\n\
         summary_call_limit_millis: min({call}, {grace}) = {summary}\n\
         longest_run_millis: {wall} + {MIN_MODEL_CALL_MILLIS} + {summary} = {} (plus the loop's own work and the ports that take no limit from the wall: verifier, memory, workspace, code)\n",
        wall + MIN_MODEL_CALL_MILLIS + summary
    )
}

/// The longest reply asked for when none is stated: a quarter of the window,
/// at most 2048 tokens. With no window the run does not open.
fn default_max_output(window: Option<u32>) -> u32 {
    window.map_or(2048, |w| (w / 4).clamp(1, 2048))
}

/// What a plan option adds beyond `finish` and `shell`: MCP tools and their
/// grants. Empty with no `--mcp-server`.
struct McpTools {
    decls: Vec<ToolDecl>,
    capabilities: CapabilitySet,
}

/// A required string parameter.
fn str_param(name: &[u8], max_bytes: u32, description: &[u8]) -> ParamDecl {
    ParamDecl {
        name: name.to_vec(),
        ty: ParamType::Str { max_bytes },
        description: description.to_vec(),
        required: true,
        default: None,
        format: None,
    }
}

/// What a run resolved against its workspace and its library before the
/// plan is built: each is in the plan only when the run has it.
struct PlanScope {
    /// The declarations of `work` and of the kit's tools; the grants of
    /// both are among [`McpTools::capabilities`].
    work: Vec<ToolDecl>,
    slice: Option<SliceRef>,
    code: Option<CodePolicy>,
    library: Option<LibraryPolicy>,
}

fn plan_for(
    args: &Args,
    task: Vec<u8>,
    turns: Option<TurnSource>,
    max_output_tokens: u32,
    mcp: McpTools,
    scope: PlanScope,
) -> Result<LoopPlan, String> {
    let PlanScope {
        work,
        slice,
        code,
        library,
    } = scope;
    let wall = args.wall_seconds * 1000;
    // With a checker the finish wording says what the summary is and that it
    // is checked; without one the bytes are the ones the plan always had.
    let (finish_description, summary_description): (&[u8], &[u8]) = match &args.verifier {
        None => (
            b"End the task. Call it alone, after you have seen the results you need. Its summary is your claim about what you did; it is not checked here.",
            b"What you did and what you found.",
        ),
        // Packet COORD-4: the test command checks the workspace, not the
        // summary.
        Some(name) if name.as_slice() == TEST_COMMAND.as_bytes() => (
            b"End the task. Call it alone, after you have changed the workspace as the task asks. Before the run ends the task's test command is run in the workspace; if it fails you are shown its exit status and the end of its output, and the task goes on.",
            b"What you changed and why the test command should now pass. It is not what is checked: the test command is.",
        ),
        // Packet GOVERN-2: the summary answers the task's contract.
        Some(name) if name.as_slice() == HANDBACK.as_bytes() => (
            b"End the task. Call it alone, when the work is done. Its summary is your handback, written as the task says: it is held against the tree you were given and the one you leave. If a point is wrong you are shown it and the task goes on.",
            b"The handback: the lines from `om-handback v3` to `end`, as the task says.",
        ),
        Some(_) => (
            b"End the task. Call it alone, after you have seen the results you need. Its summary is checked before the run ends; if the check finds faults you are shown them and the task goes on.",
            b"The engineering manifest you built, as one JSON object.",
        ),
    };
    let summary_param = ParamDecl {
        name: b"summary".to_vec(),
        ty: ParamType::Str {
            max_bytes: match args.contract {
                None => 8192,
                Some(_) => MAX_HANDBACK_BYTES,
            },
        },
        description: summary_description.to_vec(),
        required: false,
        default: None,
        format: None,
    };
    // Under `--stall-limit` every finish is an attempt and says which attempt
    // it answers, what caused that one to fail and what this one changes.
    let (finish_description, finish_params) = match args.stall_limit {
        None => (finish_description.to_vec(), vec![summary_param]),
        Some(_) => (
            b"End the task. Call it alone, after you have seen the results you need. Each call is an attempt at the check; if the check finds faults you are shown them and the task goes on. A later attempt names the attempt it answers, what caused that one to fail and what it changes; the same approach twice is refused.".to_vec(),
            vec![
                ParamDecl {
                    name: b"answers".to_vec(),
                    ty: ParamType::Int { lo: 0, hi: 1_000_000 },
                    description: b"The number of the attempt this one answers, from 1; 0 for the first attempt.".to_vec(),
                    required: true,
                    default: None,
                    format: None,
                },
                str_param(b"cause", 4096, b"What made the answered attempt fail, and where. Anything for the first attempt."),
                str_param(b"changes", 4096, b"What this attempt does differently from the one it answers. Anything for the first attempt."),
                summary_param,
            ],
        ),
    };
    let finish = ToolDecl {
        offer: ToolOffer {
            name: b"finish".to_vec(),
            description: finish_description,
            params: finish_params,
        },
        target: ToolTarget::Finish,
    };
    // Finding F-C1: a jailed shell's description says where it can write.
    let shell_description = if args.unjailed_shell {
        shell::DESCRIPTION.to_string()
    } else {
        // Finding H-7: and what network it has.
        format!(
            "{}{}{}",
            shell::DESCRIPTION,
            shell::JAIL_NOTE,
            args.shell_jail.note()
        )
    };
    let shell_tool = ToolDecl {
        offer: ToolOffer {
            name: b"shell".to_vec(),
            description: shell_description.as_bytes().to_vec(),
            params: vec![ParamDecl {
                name: b"script".to_vec(),
                ty: ParamType::Str { max_bytes: 16384 },
                description: b"The shell script to run.".to_vec(),
                required: true,
                default: None,
                format: None,
            }],
        },
        target: ToolTarget::Process(ProcessTool {
            program: shell::PROGRAM.as_bytes().to_vec(),
            fixed_args: shell::FIXED_ARGS
                .iter()
                .map(|a| a.as_bytes().to_vec())
                .collect(),
            confinement: Confinement::Unconfined,
            max_calls: args.max_tool_calls,
            wall_millis: (args.shell_seconds * 1000).min(wall),
            max_output_bytes: 1 << 20,
        }),
    };
    // Packet HAR-SUITE-TOOLS: under `--no-builtin-tools` the plan declares
    // neither; every other plan declares both, first, as it always did.
    let mut tools = if args.no_builtin_tools {
        Vec::new()
    } else if args.work_plans {
        vec![finish]
    } else {
        vec![finish, shell_tool]
    };
    let archive = args.archive.map(|(trigger_permille, keep_recent_turns)| {
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"recall".to_vec(),
                description: b"Read back one archived message exactly as it was. The archive notices say which archives exist and how many messages each holds.".to_vec(),
                params: vec![
                    ParamDecl {
                        name: b"archive".to_vec(),
                        ty: ParamType::Int { lo: 1, hi: 1_000_000 },
                        description: b"The archive number, from 1.".to_vec(),
                        required: true,
                        default: None,
                        format: None,
                    },
                    ParamDecl {
                        name: b"message".to_vec(),
                        ty: ParamType::Int { lo: 0, hi: 1_000_000 },
                        description: b"The message in that archive, from 0.".to_vec(),
                        required: true,
                        default: None,
                        format: None,
                    },
                ],
            },
            target: ToolTarget::Recall,
        });
        ArchivePolicy {
            trigger_permille,
            keep_recent_turns,
            pointer_text: b"Earlier messages of this task were archived unchanged to keep the context small. Use recall to read one back.".to_vec(),
        }
    });
    tools.extend(mcp.decls);
    let phases = if args.build_tools.is_empty() {
        None
    } else {
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"note_research".to_vec(),
                description: b"Record one research finding before you build: what you found, the question it answers and where you found it.".to_vec(),
                params: vec![
                    str_param(b"finding", 16384, b"What you found."),
                    str_param(b"question", 16384, b"The question it answers."),
                    str_param(b"source", 16384, b"Where you found it (a file, a command's output, a document)."),
                ],
            },
            target: ToolTarget::Research,
        });
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"state_hypothesis".to_vec(),
                description: b"State one hypothesis before you build: the claim, what result would refute it and the test that would show it. Needs a research record first.".to_vec(),
                params: vec![
                    str_param(b"claim", 16384, b"What you believe is true."),
                    str_param(b"refuted_if", 16384, b"The result that would show the claim is false."),
                    str_param(b"test", 16384, b"How you will test it."),
                ],
            },
            target: ToolTarget::Hypothesis,
        });
        Some(PhasePolicy {
            build_tools: args
                .build_tools
                .iter()
                .map(|n| n.as_bytes().to_vec())
                .collect(),
        })
    };
    let memory = args.memory.as_ref().map(|(_, recall_limit)| {
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"memory_commit".to_vec(),
                description: b"Keep a summary in the short-term memory, admitted by this run's record so far and covering the research records it holds. With pin=true it also stays in view as core memory: what you must not lose when older turns are archived.".to_vec(),
                // Packet PIN-1 (C65): the model decides what stays in view.
                params: vec![
                    ParamDecl {
                        name: b"pin".to_vec(),
                        ty: ParamType::Bool,
                        description: b"Keep this entry in view, in the core memory, for the rest of the run.".to_vec(),
                        required: false,
                        default: None,
                        format: None,
                    },
                    str_param(b"summary", 65536, b"The summary to keep."),
                ],
            },
            target: ToolTarget::MemoryCommit,
        });
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"memory_recall".to_vec(),
                description: b"Search the short-term memory by keywords. The result lists the best entries, each with the receipt that admitted it.".to_vec(),
                params: vec![str_param(b"query", 4096, b"Keywords to search for.")],
            },
            target: ToolTarget::MemoryRecall,
        });
        MemoryRef {
            name: MEMORY_NAME.to_vec(),
            recall_limit: *recall_limit,
        }
    });
    if args.reset.is_some() {
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"restate".to_vec(),
                description: b"Read back the situation report after a reset. It must be your first call after one; anything else is refused until it matches the report.".to_vec(),
                params: vec![
                    str_param(b"attempts", 65536, b"Each attempt of the report as <number>=pass|fail, with /stalled after a stalled one, comma separated; none if there is none."),
                    str_param(b"gates", 65536, b"Each gate verdict of the report as <attempt>=pass|fail|not_judged, comma separated; none if there is none."),
                    str_param(b"goal", 65536, b"The goal: its text as the report gives it, or sha256=<hex> of it."),
                    str_param(b"next_step", 65536, b"What you will do next. Kept, not checked."),
                ],
            },
            target: ToolTarget::Restate,
        });
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"report_recall".to_vec(),
                description: b"Read back a section the situation report cut, exactly, from the stored facts. Give the cut as the report prints it.".to_vec(),
                params: vec![str_param(b"cut", 256, b"The cut, as sitrep=<hex> <section>[<first>..=<last>].")],
            },
            target: ToolTarget::ReportRecall,
        });
    }
    let workspace = args.workspace.as_ref().map(|(_, commit, exclusions)| {
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"file_read".to_vec(),
                description: b"Read a file of the workspace, by its path relative to the workspace root. Give first and last to read only those lines, from 1. The result names the file's key; the same path at the same commit with the same bytes has the same key.".to_vec(),
                params: vec![
                    ParamDecl {
                        name: b"first".to_vec(),
                        ty: ParamType::Int { lo: 1, hi: 1 << 20 },
                        description: b"The first line to show, from 1. Leave it out to start at the first line.".to_vec(),
                        required: false,
                        default: None,
                        format: None,
                    },
                    ParamDecl {
                        name: b"last".to_vec(),
                        ty: ParamType::Int { lo: 1, hi: 1 << 20 },
                        description: b"The last line to show. Leave it out to end at the last line.".to_vec(),
                        required: false,
                        default: None,
                        format: None,
                    },
                    str_param(b"path", 4096, b"The path relative to the workspace root, components separated by /."),
                ],
            },
            target: ToolTarget::FileRead,
        });
        WorkspaceRef {
            name: WORKSPACE_NAME.to_vec(),
            commit: commit.clone(),
            exclusions: exclusions.clone(),
        }
    });
    if args.graph.is_some() {
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"graph_walk".to_vec(),
                description: b"List the work graph's proven links of one kind out of and into one node, as the record so far proves them. The situation report's work_graph section names the nodes and the link kinds.".to_vec(),
                params: vec![
                    str_param(b"link", 64, b"The link kind, as the work_graph section prints it (answers, judged_by, made_of, read, after, from, recalled_by, dropped, same_path)."),
                    str_param(b"node", 256, b"The node, as the work_graph section prints it (goal, attempt:N, call:T.I, file:<hex>, ...)."),
                ],
            },
            target: ToolTarget::GraphWalk,
        });
    }
    if code.is_some() {
        let symbol_params = || {
            vec![
                str_param(b"name", 4096, b"The symbol's name inside its file, as the code graph gives it: EntryKind, <impl LoopPlan>::encode."),
                str_param(b"path", 4096, b"The file's path relative to the workspace root, components separated by /."),
            ]
        };
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"symbol_read".to_vec(),
                description: b"Read one symbol's source (a function, a type, an impl block) by its file and its name inside the file. The result names the file's key, the symbol's byte span and its surface and body digests.".to_vec(),
                params: symbol_params(),
            },
            target: ToolTarget::SymbolRead,
        });
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"seam_walk".to_vec(),
                description: b"List the places a change to one symbol's surface reaches, as the parsed code graph proves them: matches with no catch-all arm (hard), matches with one (soft), other uses, ABI joins, and whole files where it proves nothing (file).".to_vec(),
                params: symbol_params(),
            },
            target: ToolTarget::SeamWalk,
        });
    }
    // Packet HAR-LATE: the tools of `--mcp-tool-from-turn`, declared above
    // with the `--mcp-tool`s, and the user turn each is offered from.
    let later_tools: Vec<LaterTool> = args.mcp.as_ref().map_or(Vec::new(), |m| {
        m.later
            .iter()
            .map(|(name, from_turn)| LaterTool {
                name: name.as_bytes().to_vec(),
                from_turn: *from_turn,
            })
            .collect()
    });
    let turns = turns.map(|source| {
        // Under text yields a reply with no tool call hands the turn back,
        // and no yield tool is offered.
        if args.text_yields {
            return TurnPolicy {
                source,
                text_yields: true,
                later_tools,
                no_finish: args.no_builtin_tools,
            };
        }
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"yield_turn".to_vec(),
                description: b"End your answer to the user's current message and hand the turn back. Call it alone. If the user has another message it follows the result; if not, the session ends. finish still ends the whole task.".to_vec(),
                params: vec![ParamDecl {
                    name: b"reply".to_vec(),
                    ty: ParamType::Str { max_bytes: 65536 },
                    description: b"Your answer to the user's current message.".to_vec(),
                    required: false,
                    default: None,
                    format: None,
                }],
            },
            target: ToolTarget::Yield,
        });
        TurnPolicy {
            source,
            text_yields: false,
            later_tools,
            no_finish: false,
        }
    });
    // Packet LIB-PORT: the library tool is declared exactly when the plan
    // names a library; without `--library` no request offers it.
    if library.is_some() {
        tools.push(ToolDecl {
            offer: ToolOffer {
                name: b"library_query".to_vec(),
                description: b"Search the research library by keywords. The result lists the best entries, each with its source, the date it was read and the receipt that admitted it. Read-only: nothing is written to the library.".to_vec(),
                params: vec![str_param(b"query", MAX_LIBRARY_QUERY_BYTES as u32, b"Keywords to search for.")],
            },
            target: ToolTarget::LibraryQuery,
        });
    }
    // Packet COORD-3: a coordinated plan declares exactly one propose tool.
    if args.coord.is_some() {
        tools.push(coord_run::propose_tool());
    }
    // Packets KIT-1 and KIT-3: `work`, the kit's `skill` tool and its tools,
    // last, so a plan without them keeps its bytes. None may take a name the
    // plan already declares.
    for decl in work {
        if tools.iter().any(|t| t.offer.name == decl.offer.name) {
            return Err(format!(
                "the {} {} has the name of a tool this run already offers",
                if args.kit.is_some() {
                    "kit's tool"
                } else {
                    "tool"
                },
                String::from_utf8_lossy(&decl.offer.name)
            ));
        }
        tools.push(decl);
    }
    let policy = RunPolicy {
        typed_calls: true,
        sealed: args.seal,
        governed: args.governed || args.governor_acts.is_some(),
        acting: args.governor_acts.as_ref().map(|past| past.digest()),
        // Owner's rule, 2026-12-24: the worker is not shown its budget.
        lean_reset: args.reset.is_some(),
        turn_start_reset: args.turn_start_reset,
        library,
        hooks: args.hooks,
        phases,
        attempts: args
            .stall_limit
            .map(|stall_limit| AttemptPolicy { stall_limit }),
        memory,
        reset: args.reset,
        workspace,
        graph: args.graph,
        slice,
        turns,
        prefix_stable: true,
        code,
        live: Some(LivePolicy {
            summary_grace_millis: args.live_grace_millis,
            // Packet HAR-WALL-END: only a plan with no `finish` reads the run
            // control before a model failure closes the run (version 18).
            read_before_end: args.no_builtin_tools,
        }),
        // Packet COORD-3: `--coord-agent` gives the run a spool bus and a
        // coordinated plan; without it the plan is the one of before.
        coord: args.coord.as_ref().map(|c| c.policy.clone()),
    };
    // Packet HAR-SUITE-TOOLS: with neither `finish` nor `shell` the system
    // message names neither a scratch directory nor a call that ends the
    // task. Every other plan keeps its bytes.
    let mut system = if args.no_builtin_tools {
        b"You are a careful assistant. Use the tools by making tool calls.".to_vec()
    } else {
        b"You are a careful assistant working in a scratch directory. Use the tools by making tool calls. When you are done, call finish on its own.".to_vec()
    };
    if !args.no_builtin_tools && !args.unjailed_shell {
        let opening = match (args.work_plans, args.work_dir.is_some()) {
            (true, _) => work_tool::SYSTEM_OPENING,
            (false, true) => shell::PROJECT_SYSTEM_OPENING,
            (false, false) => shell::JAILED_SYSTEM_OPENING,
        };
        system = format!(
            "{opening} Use the tools by making tool calls. When you are done, call finish on its own."
        )
        .into_bytes();
    }
    if args.text_yields {
        system.extend_from_slice(b" A reply with no tool call is your answer to the user's current message and hands the turn back; the user's next message, if there is one, follows it.");
    }
    // Packet KIT-3: the type of a work plan, its gates and the kit are told
    // here and not in the tools' descriptions, which are bounded.
    // Finding H-7: under work plans no shell description says what network
    // there is, so it is the last of the rules, on a line of its own.
    let told = args.work_plans.then(|| {
        let note = args.shell_jail.note();
        format!("{}\n{}", work_tool::system().trim_end(), note.trim_start())
    });
    let kit = args.kit.as_ref().map(|k| k.system(args.work_plans));
    // Packet CITE-1: the library's two tools, said last. A plan without
    // `--papers` keeps its bytes.
    let cited = args.papers.as_ref().map(|_| papers::SYSTEM.to_string());
    for part in told.into_iter().chain(kit).chain(cited) {
        system.extend_from_slice(b"\n\n");
        system.extend_from_slice(part.as_bytes());
    }
    LoopPlan::new(LoopPlanParts {
        system,
        task,
        tools,
        sampling: Sampling {
            temperature_milli: args.temperature_milli,
            top_p_milli: 950,
            max_output_tokens,
            seed: args.seed,
        },
        budget: LoopBudget {
            max_turns: args.max_turns,
            max_tool_calls: args.max_tool_calls,
            tokens: args.tokens,
            wall_millis: wall,
            warn_remaining_millis: (wall / 5).min(30_000),
            summary_max_tokens: 512.min(max_output_tokens),
            idle_turn_limit: 3,
            repeat_limit: 3,
            model_call_wall_millis: args.model_call_seconds * 1000,
            window_stop_permille: 900,
        },
        retry: RetryPolicy {
            max_attempts: 6,
            first_wait_millis: 2000,
            max_wait_millis: 60_000,
        },
        texts: loop_texts(args.no_builtin_tools),
        notices: Vec::new(),
        result_clip_bytes: 16384,
        capabilities: mcp.capabilities,
        archive,
        verifier: args
            .verifier
            .as_ref()
            .map(|name| FinishVerifier { name: name.clone() }),
        policy,
    })
    .map_err(|e| e.to_string())
}

/// The notices of a plan. Under `--no-builtin-tools` (packet
/// HAR-SUITE-TOOLS) the three that named `finish` name no tool: the plan
/// offers none of that name, and a notice must not send the model to a
/// call that is refused. The idle notice of such a plan is given only
/// while a readback after a reset is due (a reply with no call otherwise
/// hands the turn back), so it says a call is due. Every other plan keeps
/// its five texts byte for byte.
fn loop_texts(no_builtin_tools: bool) -> LoopTexts {
    let (time_warning, idle_continue, repeat_warning): (&[u8], &[u8], &[u8]) = if no_builtin_tools {
        (
            b"Notice: little time is left. Answer soon.",
            b"You made no tool call, and a call is due before you can answer. Make it.",
            b"Notice: you have repeated the same call several times with the same result. Try something different.",
        )
    } else {
        (
            b"Notice: little time is left. Finish soon.",
            b"You made no tool call. Make one, or call finish if you are done.",
            b"Notice: you have repeated the same call several times with the same result. Try something different or finish.",
        )
    };
    LoopTexts {
        time_warning: time_warning.to_vec(),
        time_up: b"The time budget is spent. Reply with a short summary of where you got to. No more tool calls.".to_vec(),
        idle_continue: idle_continue.to_vec(),
        repeat_warning: repeat_warning.to_vec(),
        truncated: b"Your last reply was cut off by the output limit and no call in it was run. Reply more briefly.".to_vec(),
    }
}

/// Starts the MCP server `--mcp-server` names, checks that it lists every
/// `--mcp-tool`, and gives their declarations, their grants and the executor.
fn mcp_tools(
    mcp: &McpArgs,
    env_from: Vec<EnvFrom>,
    work: &Path,
    args: &Args,
) -> Result<(McpTools, ToolExecutor<McpShared>, Option<McpTurnPort>), String> {
    let server = match &mcp.server {
        McpServerArg::Program { program, sha256 } => {
            let program = fs::canonicalize(program)
                .map_err(|e| format!("cannot find the MCP server {}: {e}", program.display()))?;
            let found = file_sha256(&program).map_err(|e| e.to_string())?;
            if found != *sha256 {
                return Err(format!(
                    "the MCP server {} has SHA-256 {found}, not the {sha256} --mcp-server-sha256 names",
                    program.display()
                ));
            }
            let mut config = McpConfig::new(program, *sha256, work.to_path_buf());
            config.args = mcp.args.clone();
            config.env = mcp_child_env(mcp);
            config.env_from = env_from;
            McpClient::start(config).map_err(|e| e.to_string())?
        }
        McpServerArg::Url { url, key_env } => {
            let poster = HostedPost::new(url, key_env.as_deref(), None)
                .map_err(|e| format!("--mcp-url {url}: {e}"))?;
            McpClient::connect_http(McpHttpConfig::new(url.clone()), Box::new(poster))
                .map_err(|e| format!("--mcp-url {url}: {e}"))?
        }
    };
    let mut decls = Vec::new();
    let mut picked = Vec::new();
    let later = mcp.later.iter().map(|(name, _)| name);
    for name in mcp.tools.iter().chain(later) {
        let Some(listed) = server.listed_tools().iter().find(|t| &t.name == name) else {
            let listed: Vec<&str> = server
                .listed_tools()
                .iter()
                .map(|t| t.name.as_str())
                .collect();
            return Err(format!(
                "the MCP server does not list the tool {name:?} (it lists {listed:?})"
            ));
        };
        decls.push(ToolDecl {
            offer: tool_offer(listed, 16384, 1024).map_err(|e| e.to_string())?,
            target: ToolTarget::Tool(listed.id),
        });
        picked.push(listed.id);
    }
    say!(
        "mcp: server {:?} version {:?}, protocol {}, tools {:?}",
        server.server_name(),
        server.server_version(),
        server.protocol_version(),
        mcp.tools
    );
    for (name, n) in &mcp.later {
        say!("mcp: tool {name:?} is offered from user turn {n}");
    }
    let wall = args.wall_seconds * 1000;
    let turn_limits = CallLimits {
        wall_millis: 30_000.min(wall),
        max_output_bytes: TURN_CALL_MAX_OUTPUT_BYTES,
    };
    let (shared, turn_port) =
        mcp_split(server, mcp.turns_tool.as_deref(), turn_limits).map_err(|e| e.to_string())?;
    let executor = ToolExecutor::new(shared).map_err(|e| e.to_string())?;
    let grants = picked
        .into_iter()
        .map(|tool| Capability {
            executor: executor.identity(),
            tool,
            max_calls: args.max_tool_calls,
            max_wall_millis: 30_000.min(wall),
            max_output_bytes: 1 << 20,
        })
        .collect();
    let capabilities = CapabilitySet::new(grants).map_err(|e| e.to_string())?;
    Ok((
        McpTools {
            decls,
            capabilities,
        },
        executor,
        turn_port,
    ))
}

/// The MCP child's environment without what is given by name: `PATH` as
/// before unless `--mcp-env` or `--mcp-env-from` names it, then each
/// `--mcp-env` pair, sorted by key.
fn mcp_child_env(mcp: &McpArgs) -> Vec<(String, String)> {
    let mut env = mcp.env.clone();
    if !env.iter().chain(&mcp.env_from).any(|(k, _)| k == "PATH") {
        env.push(("PATH".to_string(), MCP_DEFAULT_PATH.to_string()));
    }
    env.sort();
    env
}

/// The `run.txt` lines of the MCP server: its confinement, then its
/// arguments, its environment and the turn tool, each only when given (a
/// run with no server writes none).
fn mcp_lines(args: &Args, turn_port: Option<&McpTurnPort>) -> String {
    let mut text = String::new();
    let Some(mcp) = &args.mcp else {
        return text;
    };
    // Review finding JW-6: the server is a process of its own, with no jail,
    // and the record of a run that started one says so beside the shell's.
    match &mcp.server {
        McpServerArg::Program { .. } => text.push_str(&record_lines::mcp_confinement(
            !args.no_executor && !args.no_builtin_tools && !args.work_plans,
            args.unjailed_shell,
        )),
        // An endpoint runs nothing on this machine.
        McpServerArg::Url { .. } => text.push_str(record_lines::MCP_REMOTE),
    }
    if let McpServerArg::Url { url, key_env } = &mcp.server {
        // Packet MCP-HTTP: the one URL the MCP tools could reach (C33), and
        // the name of the variable the key came from, never its value.
        text.push_str(&format!("mcp_url: {url:?}\n"));
        if let Some(var) = key_env {
            text.push_str(&format!("mcp_key_env: {var:?} (value not recorded)\n"));
        }
    }
    for arg in &mcp.args {
        text.push_str(&format!("mcp_arg: {arg:?}\n"));
    }
    for (key, value) in &mcp.env {
        text.push_str(&format!("mcp_env: {key:?}={value:?}\n"));
    }
    for (key, var) in &mcp.env_from {
        text.push_str(&format!(
            "mcp_env_from: {key:?}={var:?} (value not recorded)\n"
        ));
    }
    if let Some(port) = turn_port {
        let limits = port.limits();
        text.push_str(&format!(
            "turns_tool: {} identity={} wall_millis={} max_output_bytes={}\n",
            port.tool_name(),
            port.identity(),
            limits.wall_millis,
            limits.max_output_bytes
        ));
    }
    text
}

/// Packet LIB-PORT: the `run.txt` line of the library a run could query:
/// where it is, what it is by digest, the plan's bounds, the name of the
/// variable its key came from (never the value) and how many queries
/// reached it. Empty for a plan with no library, so such a run's `run.txt`
/// is the build before's.
fn library_lines(plan: &LoopPlan, port: Option<&HostedLibrary>) -> String {
    let (Some(policy), Some(port)) = (&plan.parts().policy.library, port) else {
        return String::new();
    };
    let client = port.library().client();
    format!(
        "library: host={} tls={} collection={} identity={} max_hits={} max_shown_bytes={} key_env={} queries_asked={}\n",
        String::from_utf8_lossy(&policy.host),
        client.endpoint().tls,
        port.library().collection(),
        policy.library,
        policy.max_hits,
        policy.max_shown_bytes,
        client.secret().map_or("none", |s| s.env()),
        port.asked()
    )
}

/// Packet DISPATCH-ID: the `run.txt` line of a shell executor whose identity
/// binds a label (empty without `--executor-label`); and finding H-05: the
/// `shell-confinement:` line, both layers of the shell's confinement, for
/// every run whose engine holds the shell executor.
///
/// The two layers (audit finding H-05, 2026-12-23):
/// - **The plan's argument layer** (`ProcessTool::confinement`, contract
///   C102 a) is `Unconfined`: the plan filters no argument of the script.
///   This is a statement about the plan only; it says nothing about the
///   operating system.
/// - **The executor's operating-system layer** is the machine's own jail
///   (`om_harness_model::shell`, `om-jail`): the script can change files only
///   in `DIR/work` and `DIR/shell-tmp`, read the system directories, use the
///   named devices and, of the network, the internet only (none under
///   `--offline-shell`; the GPUs too under `--shell-gpu`). `--unjailed-shell`
///   runs it with no jail. Each command's process tree (the session it leads
///   and every process it started) is ended and checked gone when its call ends
///   (`om_jail::tree`, finding H-04). The executor's identity binds both
///   (schemes `om-harness-process-executor-jail-v2` and `-tree-v2`).
fn executor_lines(args: &Args) -> String {
    // Under `--work-plans` there is no shell executor to label: the runner's
    // identity never holds the scratch directory's path.
    let label = args.executor_label.as_ref().filter(|_| !args.work_plans);
    let mut out = match label {
        None => String::new(),
        Some(label) => format!(
            "executor: scheme={} label={label} (the identity binds the label, not the scratch directory's path)\n",
            om_harness::PROCESS_EXECUTOR_LABEL_SCHEME
        ),
    };
    if !args.no_executor && !args.no_builtin_tools && !args.work_plans {
        out.push_str(&format!(
            "shell-confinement: plan-arguments=unconfined os={} process-tree=ended-with-each-call\n",
            if args.unjailed_shell {
                "none (--unjailed-shell)".to_string()
            } else {
                args.shell_jail.recorded()
            },
        ));
    }
    out
}

/// Review finding JW-1: the paths the operator added to the jail, written
/// into the record. Before, `run.txt` said how the commands were confined
/// and not what else they had been given; the start line showed only how
/// many paths. The names of the variables it passed (`--shell-env`) are
/// written too, never their values, and a proxy it did not pass
/// ([`shell::proxy_line`]). Empty when there is nothing to say.
fn grant_lines(args: &Args) -> String {
    let mut out = String::new();
    if let Some(dir) = &args.work_dir {
        let jailed = !args.unjailed_shell && !args.no_executor && !args.no_builtin_tools;
        let writes = match jailed {
            true => "the folder the run's commands work in and the jail lets them write",
            false => "the folder the run's commands work in; there is no jail (--unjailed-shell)",
        };
        out.push_str(&format!(
            "work-dir: {:?} (--work-dir: {writes})\n",
            dir.display().to_string()
        ));
        out.push_str(&shell::work_control_line(jailed));
    }
    if !args.shell_env.is_empty() {
        let names: Vec<_> = args
            .shell_env
            .iter()
            .map(|(name, _)| format!("{:?}", String::from_utf8_lossy(name)))
            .collect();
        out.push_str(&format!(
            "shell-env: [{}] (--shell-env: variables of om-loop's own environment the run's commands have; their values are not in this file)\n",
            names.join(", ")
        ));
    }
    if !args.unjailed_shell && !args.no_executor && !args.no_builtin_tools {
        out.push_str(&shell::proxy_line(
            args.shell_jail,
            &args.shell_env,
            |name| std::env::var_os(name).is_some_and(|v| !v.is_empty()),
        ));
    }
    if args.shell_read.is_empty() && args.shell_write.is_empty() {
        return out;
    }
    let shown = |paths: &[PathBuf]| {
        let each: Vec<String> = paths
            .iter()
            .map(|p| format!("{:?}", p.display().to_string()))
            .collect();
        format!("[{}]", each.join(", "))
    };
    out.push_str(&format!(
        "shell-grants: read={} write={} (--shell-read and --shell-write: paths the jail's commands have besides the workspace)\n",
        shown(&args.shell_read),
        shown(&args.shell_write)
    ));
    out.push_str(&shell::control_line(&args.shell_write));
    out
}

/// The environment of the run's commands: `PATH`, then what `--shell-env`
/// passes. The jail adds `TMPDIR`.
fn commands_env(args: &Args) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env = vec![(b"PATH".to_vec(), SCRIPT_PATH.to_vec())];
    env.extend(args.shell_env.iter().cloned());
    env
}

/// Packet KIT-3: the `run.txt` lines of a run whose tools run work plans,
/// with how many of its checks ran.
fn work_lines(args: &Args) -> String {
    if !args.work_plans && args.kit.is_none() {
        return String::new();
    }
    let (ran, not_run) = om_harness_model::work_recall::checks_of(&args.out);
    format!(
        "work_plans: work={} call_seconds={} confinement={} process-tree=ended-with-each-step records=plan/\n\
         work_checks: ran={ran} not_run={not_run} ({})\n",
        if args.work_plans { "offered (no shell)" } else { "not offered (the kit's tools only)" },
        args.work_seconds.min(args.wall_seconds),
        args.shell_jail.recorded(),
        if args.rerun_checks {
            "--rerun-checks: each check runs"
        } else {
            "the result of a check that ran before on the same files is used again, labelled"
        },
    )
}

/// Packets KIT-1 and KIT-3: the runner of `work` and of the kit's tools,
/// with what the plan declares and grants for them.
fn work_tools(args: &Args, out: &Path, grants: &Jail) -> Result<Option<Offered>, String> {
    let wall_millis = args.work_seconds.min(args.wall_seconds) * 1000;
    let mut tools = Vec::new();
    if args.work_plans {
        // A change plan copies the workspace; one too large would refuse
        // every such plan of the run, so the operator is told now.
        let bytes = om_harness_model::tree::size(&out.join("work")).map_err(|e| e.to_string())?;
        if bytes > MAX_COPY {
            return Err(format!(
                "--work-plans: the workspace holds {bytes} bytes, and a plan that changes files copies it; the most is {MAX_COPY}"
            ));
        }
        tools.push(WorkTool::work(wall_millis));
    }
    if let Some(kit) = &args.kit {
        tools.extend(kit.tools()?);
    }
    if tools.is_empty() {
        return Ok(None);
    }
    let on = WorkConfig {
        out: out.to_path_buf(),
        env: commands_env(args),
        grants: grants.clone(),
        kit: args.kit.is_some(),
        recall: !args.rerun_checks,
        tools: Vec::new(),
    };
    work_tool::offer(&tools, on, args.max_tool_calls, wall_millis).map(Some)
}

/// Packet HAR-SUITE-TOOLS: the `run.txt` line of a run under
/// `--no-builtin-tools`: the rule of its tool list, whether the engine the
/// run used holds a process executor (read from the engine), and every tool
/// the plan declares, in the plan's order. Empty without the flag, so such a run's
/// `run.txt` is the build before's.
/// Packet COORD-3: a coordinated run's settings; nothing otherwise.
fn coord_lines(args: &Args) -> String {
    args.coord.as_ref().map(CoordRun::line).unwrap_or_default()
}

fn builtin_lines(args: &Args, plan: &LoopPlan, engine: &Engine) -> String {
    if !args.no_builtin_tools {
        return String::new();
    }
    let declared: Vec<String> = plan
        .parts()
        .tools
        .iter()
        .map(|t| String::from_utf8_lossy(&t.offer.name).into_owned())
        .collect();
    format!(
        "builtin_tools: none (--no-builtin-tools: the plan declares neither finish nor shell; a call of either name is refused as an unknown tool; the run ends when the turn source ends, at the wall, at a budget or at the context stop); process_executor={}; declared={}\n",
        if engine.has_process_executor() {
            "attached"
        } else {
            "none"
        },
        declared.join(",")
    )
}

/// Packet HAR-WALL-END: the `run.txt` line of a run whose plan reads the
/// run control before a model failure closes the run (since plan version 18),
/// read from the plan. Empty for every other plan, so such a run's
/// `run.txt` is the build before's.
fn model_end_lines(plan: &LoopPlan) -> String {
    if !plan.parts().policy.live.is_some_and(|l| l.read_before_end) {
        return String::new();
    }
    "model_end: the run control is read before a model failure closes the run (since plan version 18): a cancel read there closes the run cancelled and a spent wall read there closes it at the wall after the summary turn, as when the wall falls on an earlier attempt; otherwise the run closes model_failed\n"
        .to_string()
}

/// Packet KIT-3: the `run.txt` line of the calls that did not pass their
/// types, which `tool_calls` does not count. Empty for a plan whose calls are
/// not typed.
fn untyped_line(plan: &LoopPlan, log: &LoopLog) -> String {
    if !plan.parts().policy.typed_calls {
        return String::new();
    }
    let untyped = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(&t.calls),
            _ => None,
        })
        .flatten()
        .filter(|c| c.disposition.is_untyped())
        .count();
    format!(
        "untyped_calls: {untyped} (calls that did not pass their type: not run, not counted in tool_calls, in no later request)\n"
    )
}

/// Packet HAR-LATE: one `run.txt` line for each tool the plan offers from a
/// later user turn, saying at which model turn the request's tool list
/// changed, as the log proves it: the first request after the `UserTurn`
/// entry of that turn. Empty for a plan with no such tool.
fn later_lines(plan: &LoopPlan, log: &LoopLog) -> String {
    let mut text = String::new();
    let Some(turns) = &plan.parts().policy.turns else {
        return text;
    };
    for later in &turns.later_tools {
        let name = String::from_utf8_lossy(&later.name);
        let n = later.from_turn;
        let received = log.entries().iter().find_map(|e| match &e.body().kind {
            EntryKind::UserTurn(u) if u.index == n => Some(u.after_turn),
            _ => None,
        });
        match received {
            Some(after) => text.push_str(&format!(
                "later_tool: {name} from_user_turn={n} tool_list_changed_at_model_turn={} (the first request of user turn {n}; no request before it offered the tool)\n",
                after + 1
            )),
            None => text.push_str(&format!(
                "later_tool: {name} from_user_turn={n} never_offered (the run ended before user turn {n})\n"
            )),
        }
    }
    text
}

/// Packet GOV-ACT: how many resets the run had, then one line for each, as
/// the chain records them. Only for a plan with a reset policy.
fn reset_lines(plan: &LoopPlan, log: &LoopLog) -> String {
    if plan.parts().policy.reset.is_none() {
        return String::new();
    }
    let mut lines = String::new();
    let mut resets = 0u32;
    for e in log.entries() {
        if let EntryKind::Reset(r) = &e.body().kind {
            resets += 1;
            lines.push_str(&format!(
                "reset: number={} turn={} report_bytes={} budget_bytes={} cuts={}\n",
                r.number, r.turn, r.text_len, r.budget_bytes, r.cuts
            ));
        }
    }
    format!("resets: {resets}\n{lines}")
}

/// Packet CODE-PIN: one `run.txt` line for each file a reset handed in
/// under a symbol pin rule, saying which rule pinned it and the bytes it
/// saved against the whole file, then one total line for each such reset,
/// as the chain's handed entries record them. Empty for a run whose resets
/// pin whole files.
fn pin_lines(log: &LoopLog) -> String {
    let mut text = String::new();
    for e in log.entries() {
        let EntryKind::Handed(h) = &e.body().kind else {
            continue;
        };
        let Some(pins) = &h.pins else {
            continue;
        };
        let (mut pinned, mut whole) = (0u64, 0u64);
        for (key, pin) in h.handed.iter().zip(pins) {
            let rule = match &pin.rule {
                PinRule::Symbols(s) => format!("symbols({})", s.len()),
                PinRule::Whole(WholeWhy::NoSymbolRead) => "whole_no_symbol_read".to_string(),
                PinRule::Whole(WholeWhy::FileLevelOnly) => "whole_file_level_only".to_string(),
                PinRule::Whole(WholeWhy::Stale) => "whole_stale".to_string(),
                PinRule::Whole(WholeWhy::NoSaving) => "whole_no_saving".to_string(),
            };
            text.push_str(&format!(
                "symbol_pin: reset={} key={key} rule={rule} pinned_bytes={} whole_bytes={} saved_bytes={}\n",
                h.reset,
                pin.pinned_bytes,
                pin.whole_bytes,
                pin.whole_bytes - pin.pinned_bytes
            ));
            pinned += pin.pinned_bytes;
            whole += pin.whole_bytes;
        }
        text.push_str(&format!(
            "symbol_pins: reset={} files={} pinned_bytes={pinned} whole_bytes={whole} saved_bytes={} cut={}\n",
            h.reset,
            pins.len(),
            whole - pinned,
            h.cut.len()
        ));
    }
    text
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// The words of each failure the chain records by kind only.
/// A lane as `run.txt` and the console show it.
fn lane_text(lane: &Lane) -> String {
    format!(
        "class={} agent={} workflow={}",
        lane.class.rank(),
        lane.agent.map_or("none".to_string(), |a| a.to_string()),
        lane.workflow.map_or("none".to_string(), |w| w.to_string())
    )
}

fn fault_lines(faults: &[LoopFault]) -> String {
    let mut text = format!("faults: {}\n", faults.len());
    for fault in faults {
        text.push_str(&format!(
            "fault: turn={} site={:?} text={}\n",
            fault.turn, fault.site, fault.text
        ));
    }
    text
}

/// Whether the closed run may open a goal of the frontier loop, and why.
fn frontier_line(log: &LoopLog) -> &'static str {
    match entry_reason(log) {
        None => "this run opens no goal",
        Some(EntryReason::CheckerPastBudget) => {
            "may open a goal (a finish was refused and the run ended without one)"
        }
        Some(EntryReason::RepeatLimit) => {
            "may open a goal (calls were repeated and the run ended without a finish)"
        }
        Some(_) => "may open a goal",
    }
}

/// The jail of the run's commands as the shell gets it: it grants what
/// `jail` does beyond the workspace, has `tmp` as its temporary directory
/// when one is given. Second review,
/// finding HV2-6: the check before the run's folder is made and the shell's
/// own jail are both built here, so the two cannot disagree about a path
/// the operator gave.
fn commands_jail(mut jail: Jail, tmp: Option<PathBuf>, in_work: bool) -> Result<Jail, String> {
    // Packet ACP-1: a `--work-dir` is the person's own project; where this
    // system's jail can, its control files are kept from the commands too
    // (`shell::work_control_line`).
    if in_work && om_harness::jail::KEEPS_CONTROL_FILES {
        jail = jail.keep_control_files(true)?;
    }
    match tmp {
        Some(tmp) => jail.with_tmp(tmp),
        None => Ok(jail),
    }
}

/// Where `path` leads: the part of it that stands, with its links followed,
/// and the rest as it was written. Second review, finding HV2-6: the check
/// before the run's folder is made asks whether a path that does not stand
/// yet is under that folder. The folder and the path may be written by two
/// names of one directory (a link above them, as a home directory often
/// is), so the names as written do not answer it. Nothing is granted by
/// this: the shell's own jail still decides on the path once it stands.
fn led(path: &Path) -> PathBuf {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let stands = path.ancestors().find_map(|above| {
        Some((
            fs::canonicalize(above).ok()?,
            path.strip_prefix(above).ok()?,
        ))
    });
    match stands {
        Some((real, rest)) => real.join(rest),
        None => path,
    }
}

/// One run. Second review, finding HV2-1: a run that left in an error
/// after its folder was taken (a command made a write fail, `chmod 555 ..`)
/// left the folder as the command had made it, open to other accounts, and
/// wrote no record. The run itself is [`run_in`]; whatever error it leaves
/// with, the folder is finished here
/// ([`record_lines::FolderEnd::after_error`]).
///
/// Not covered: a panic, and a signal that ends the process. A dispatcher
/// closes the folder of a child it stopped (finding HV2-4).
fn run(args: Args) -> Result<(), String> {
    run_edge(args, None)
}

/// [`run`], through the editor edge when one is given (packet ACP-1).
///
/// Packet AGG-1: once the run has returned, its report is compiled
/// ([`om_harness_model::aggregate::at_close`]); a dispatch's slice is
/// compiled with its dispatch instead.
fn run_edge(args: Args, edge: Option<&mut acp::Edge>) -> Result<(), String> {
    let (out, slice) = (args.out.clone(), args.slice.is_some());
    let mut end = None;
    let result = match (run_in(args, &mut end, edge), end) {
        (Err(why), Some(end)) => Err(end.after_error(why)),
        (result, _) => result,
    };
    om_harness_model::aggregate::at_close(&out, slice, result)
}

/// The library of `--library`, held to its rules. Nothing is sent.
fn open_library(args: &Args) -> Result<Option<HostedLibrary>, String> {
    let Some(l) = &args.library else {
        return Ok(None);
    };
    HostedLibrary::open(
        &l.url,
        "--library",
        &l.collection,
        l.key_env.as_deref(),
        l.ca.as_deref(),
        Duration::from_millis(l.timeout_millis),
    )
    .map(Some)
    .map_err(|e| e.to_string())
}

/// The endpoint as `args` give it, held to its own rules, the token that is
/// not sent in the clear to another machine among them, with no connection
/// made.
fn endpoint_config(
    args: &Args,
    bearer: Option<om_hosted::endpoint::Secret>,
) -> Result<HttpConfig, String> {
    let mut config = HttpConfig::new(&args.endpoint, &args.model);
    config.bearer = bearer;
    config.context_window = args.context_window;
    // Packet HAR-LIVE: the reply's reasoning text is read, since the plan
    // sends it back.
    config.reasoning = true;
    config.typed_calls = true;
    config.reply = args.tap.unwrap_or_default();
    // The endpoint's own rules, the token that is not sent in the clear to
    // another machine among them, with no connection made.
    config.checked_base().map_err(|e| e.to_string())?;
    Ok(config)
}

/// Findings F-C1 and H-7: refuses a machine where the chosen jail cannot be
/// made before anything is written, naming the flag that runs without one.
/// The jail is built as the shell's is, from the operator's own
/// paths, so one of them that the jail refuses (a path that would open the
/// devices) is refused here.
fn check_jail(args: &Args) -> Result<(), String> {
    if args.no_builtin_tools || args.no_executor || args.unjailed_shell {
        return Ok(());
    }
    // A path under the run's folder that does not stand yet is left to the
    // shell's own jail: the run is about to make the folder. Both are
    // compared as where they lead (`led`), not as they were written.
    let folder = led(&args.out);
    let stands_or_must =
        |path: &&PathBuf| fs::symlink_metadata(path).is_ok() || !led(path).starts_with(&folder);
    let now = |paths: &[PathBuf]| paths.iter().filter(stands_or_must).cloned().collect();
    let jail = args
        .shell_jail
        .jail(now(&args.shell_read), now(&args.shell_write))?;
    commands_jail(jail, None, args.work_dir.is_some()).map(drop)
}

/// Every refusal of a template's run that follows from the template and this
/// machine alone, before anything is written (packet EDGE-5, second
/// independent read, finding 1): `om-loop template check` makes them too, so
/// it passes no template whose every run would be refused.
fn template_refusals(args: &Args, workspace: bool) -> Result<(), String> {
    open_library(args)?;
    endpoint_config(args, None)?;
    if args.code.is_some() && !workspace {
        return Err("--code needs --workspace".to_string());
    }
    if !args.no_builtin_tools {
        shell::check()?;
    }
    check_jail(args)
}

/// Refuses a path the plan hands to its run when it leads into one of `keep`
/// or holds one (the same read, finding 2): those are the files of whoever
/// starts the run, its records of who asked for what among them.
fn keep_out(what: &str, given: &Path, keep: &[PathBuf]) -> Result<(), String> {
    let path = led(given);
    match keep.iter().find(|k| {
        let k = led(k);
        k.starts_with(&path) || path.starts_with(&k)
    }) {
        None => Ok(()),
        Some(k) => Err(format!(
            "{what} {} reaches {}, which --keep-out closes to a run",
            given.display(),
            k.display()
        )),
    }
}

fn run_in(
    args: Args,
    end: &mut Option<record_lines::FolderEnd>,
    mut edge: Option<&mut acp::Edge>,
) -> Result<(), String> {
    // Packet STEP: what is kept is OUT/work, so a workspace anywhere else
    // would be one no step holds.
    if let (true, Some((dir, _, _))) = (args.keep_steps || args.from.is_some(), &args.workspace) {
        if led(dir) != led(&args.out.join("work")) {
            return Err(format!(
                "--keep-steps and --from hold the files of {}, so --workspace {} must be that directory",
                args.out.join("work").display(),
                dir.display()
            ));
        }
    }
    // The files stand before the workspace is opened; the graph and the
    // slice are read from the ones the first run began with, as its plan has
    // them.
    let from = match &args.from {
        None => None,
        Some((run, turn)) => {
            refuse_used(&args.out)?;
            let from = From::open(run, *turn)?;
            let bus = from.bus(args.coord.as_ref())?;
            let first = from.lay_out(&args.out)?;
            Some((from, (first, bus)))
        }
    };
    let (from, first) = from.unzip();
    let (first, stood) = first.unzip();
    let mut workspace = match &args.workspace {
        None => None,
        Some((dir, _, _)) => {
            let dir = first.as_ref().map_or(dir, |f| &f.0);
            Some(DirWorkspace::open(dir).map_err(|e| e.to_string())?)
        }
    };
    // Packet COORD-4: the gate's program found and its environment read
    // before anything is written; it runs in the workspace.
    let gate: Option<ReadyGate> = match (&args.gate, &args.workspace) {
        (None, _) => None,
        (Some(g), Some((dir, _, _))) => Some(ready(g.clone(), dir, &|k| std::env::var_os(k))?),
        (Some(_), None) => return Err("--verifier test_command needs --workspace".to_string()),
    };
    // Packet GOVERN-2: the contract must be the one the base tree gives, and
    // both are read before anything is written.
    let mut handback: Option<HandbackVerifier> = match (&args.contract, &args.workspace) {
        (Some(c), Some((dir, commit, exclusions))) => Some(HandbackVerifier::open(
            &c.contract,
            &c.base,
            dir,
            commit,
            exclusions,
        )?),
        _ => None,
    };
    // Packet LIB-PORT: the library's endpoint is held to its rules (TLS for
    // every host that is not loopback, the key's variable set, the trust
    // root file readable) before anything is written. Nothing is sent here.
    let mut library = open_library(&args)?;
    let library_policy = match (&library, &args.library) {
        (Some(port), Some(l)) => Some(LibraryPolicy {
            library: LibraryPort::identity(port),
            host: port.library().client().endpoint().authority().into_bytes(),
            max_hits: l.max_hits,
            max_shown_bytes: l.max_shown_bytes,
        }),
        (None, _) | (Some(_), None) => None,
    };
    // Packet CTX-3: the slice is resolved against the workspace as it is
    // now, whose manifest must be the decomposition's base.
    // Packet CODE-4: the code graph of the workspace as it stands, built
    // before anything is written.
    let linked = match (args.code, &args.workspace, workspace.as_mut()) {
        (None, _, _) => None,
        (Some(_), Some((_, commit, exclusions)), Some(ws)) => {
            Some(linked_workspace(ws, commit, exclusions)?)
        }
        (Some(_), None, _) | (Some(_), Some(_), None) => {
            return Err("--code needs --workspace".to_string())
        }
    };
    let code_policy = match (&linked, args.code) {
        (Some(code), Some(max_seams)) => Some(CodePolicy {
            graph: code.graph_digest(),
            c_family: code.c_family(),
            max_seams,
        }),
        (None, _) | (Some(_), None) => None,
    };
    let slice = match (&args.slice, &args.workspace, workspace.as_mut()) {
        (None, _, _) => None,
        (Some((file, name)), Some((_, commit, exclusions)), Some(ws)) => Some(run_slice(
            ws,
            commit,
            exclusions,
            file,
            name,
            linked.as_ref().map(|c| c as &dyn CodePort),
        )?),
        (Some(_), None, _) | (Some(_), Some(_), None) => {
            return Err("--slice needs --workspace".to_string())
        }
    };
    if let (Some(_), Some((dir, _, _))) = (&first, &args.workspace) {
        workspace = Some(DirWorkspace::open(dir).map_err(|e| e.to_string())?);
    }
    drop(first);
    // Packet KIT-3: the plans change OUT/work, so a workspace anywhere else
    // would be one nothing changes.
    if let (true, Some((dir, _, _))) = (args.work_plans, &args.workspace) {
        let real = |d: &Path| fs::canonicalize(d).ok();
        if real(dir).is_none() || real(dir) != real(&args.out.join("work")) {
            return Err(format!(
                "--work-plans and --workspace {}: the plans change {}, so the workspace must be that directory",
                dir.display(),
                args.out.join("work").display()
            ));
        }
    }
    let mut task = fs::read(&args.task)
        .map_err(|e| format!("cannot read the task file {}: {e}", args.task.display()))?;
    if std::str::from_utf8(&task).is_err() {
        return Err("the task file is not UTF-8".to_string());
    }
    if let Some(c) = &args.contract {
        let brief = fs::read_to_string(&c.brief)
            .map_err(|e| format!("cannot read the brief {}: {e}", c.brief.display()))?;
        task.extend_from_slice(brief.as_bytes());
    }
    // Packet HAR-TURN: the later turns are read and checked before anything
    // is written.
    let turns = match &args.turns {
        // Packet ACP-1: the editor is the turn source.
        None if edge.is_some() => Some(TurnSource::Port {
            name: acp::TURN_PORT_NAME.to_vec(),
        }),
        None => None,
        Some(file) => {
            let bytes = fs::read(file)
                .map_err(|e| format!("cannot read the turns file {}: {e}", file.display()))?;
            Some(TurnSource::Listed(parse_turns(&bytes)?))
        }
    };
    // Second review, finding HV2-6: what follows down to the folder depends
    // only on the arguments and the environment, and a run it refuses used
    // to leave the folder it had just made. It now comes before the folder.
    //
    // Packet HARDEN-1: the token is held in the harness's one key type,
    // which no `{:?}` prints. A variable that is missing, empty or not UTF-8
    // is refused by name.
    let bearer = match &args.api_key_env {
        Some(var) => Some(
            om_hosted::endpoint::Secret::from_env(var)
                .map_err(|e| format!("--api-key-env {var}: {e}"))?,
        ),
        None => None,
    };
    // And so are the variables the MCP server is given by name.
    let mut mcp_env_from = Vec::new();
    for (key, var) in args.mcp.iter().flat_map(|mcp| &mcp.env_from) {
        mcp_env_from
            .push(EnvFrom::read(key, var).map_err(|e| format!("--mcp-env-from {key}={var}: {e}"))?);
    }
    let config = endpoint_config(&args, bearer)?;
    if !args.no_builtin_tools {
        shell::check()?;
    }
    check_jail(&args)?;
    // Review of the second round's fixes, finding H4-5. The memory and the
    // spool are opened here, after every refusal above. Each makes or
    // changes a directory (the shard; the spool, which is made or closed,
    // with the agent's queues in it), and stood above those refusals: a run
    // refused for a key variable that is not set left a new spool behind
    // and turned one that stood at mode 0755 to 0700. Nothing above writes:
    // the workspace's `open` only resolves its path, the gate is only read,
    // and the library's `open` sends and writes nothing. The order among
    // what writes is as before: the memory, the spool, the run's folder.
    //
    // The memory: a build without it refuses before anything is written.
    let mut memory = match &args.memory {
        None => None,
        Some((dir, _)) => Some(ShardMemory::open(dir, MEMORY_NAME).map_err(|e| e.to_string())?),
    };
    // Packet COORD-3: the spool endpoint, whose queues must be empty, before
    // the run's own files are written.
    let mut bus = match (stood, &args.coord) {
        (Some(bus), _) => bus,
        (None, None) => None,
        (None, Some(c)) => Some(c.endpoint()?),
    };
    // Review findings HC-3 and JW-2: said at the start as well as in
    // `run.txt`, while the operator can still stop the run.
    let (reach, warn) = credential_lines(&args);
    if warn {
        eprint!("om-loop: warning: {reach}");
    }
    let (held, kept) = run_folder(&args.out)?;
    let out = held.dir().to_path_buf();
    for said in grant_lines(&args).lines() {
        if om_harness_model::dispatch::SAID_AT_START
            .iter()
            .any(|line| said.starts_with(line))
        {
            eprintln!("om-loop: {said}");
        }
    }
    let end = end.insert(record_lines::FolderEnd {
        out: held,
        lines: format!("{}{reach}", grant_lines(&args)),
        before: match kept {
            om_private::Kept::Closed => record_lines::STOOD_OPEN,
            om_private::Kept::Made | om_private::Kept::Stood => "",
        },
        checked: None,
        again: None,
        recorded: false,
    });
    let transcript = out.join("transcript");
    let work = match &args.work_dir {
        None => {
            let work = out.join("work");
            fs::create_dir_all(&work)
                .map_err(|e| format!("cannot create {}: {e}", work.display()))?;
            work
        }
        // Packet ACP-1: the shell works in DIR. Neither folder may hold the
        // other: the record is not where the commands write, and the
        // commands do not write over the record.
        Some(dir) => {
            let dir =
                fs::canonicalize(dir).map_err(|e| format!("--work-dir {}: {e}", dir.display()))?;
            if !dir.is_dir() {
                return Err(format!("--work-dir {}: not a directory", dir.display()));
            }
            if let Some(why) = acp::work_dir_refusal(&dir) {
                return Err(format!("--work-dir {}: {why}", dir.display()));
            }
            let real_out = fs::canonicalize(&out).map_err(|e| format!("{}: {e}", out.display()))?;
            if real_out.starts_with(&dir) || dir.starts_with(&real_out) {
                return Err(format!(
                    "--work-dir {}: the run's folder {} is inside it or holds it",
                    dir.display(),
                    real_out.display()
                ));
            }
            dir
        }
    };
    fs::create_dir_all(&transcript)
        .map_err(|e| format!("cannot create {}: {e}", transcript.display()))?;
    // Packet KIT-1: the kit beside `work`, read-only to the jail, and the
    // draft the jail may write.
    let kit_dirs = match &args.kit {
        Some(kit) => Some(kit.lay_out(&out, &args.model)?),
        None => None,
    };
    // Audit JAI-1: the operator's paths are followed here, once, before any
    // command of the run, and each of its commands is given what they led to.
    let commands = !(args.no_builtin_tools || args.no_executor || args.unjailed_shell);
    let grants = match commands || args.work_plans || args.kit.is_some() {
        true => Some(
            args.shell_jail
                .jail(args.shell_read.clone(), args.shell_write.clone())?,
        ),
        false => None,
    };
    let lead = grants.as_ref().map(shell::lead_line).unwrap_or_default();
    if let Some(was) = &args.lead {
        shell::same_lead(was, &lead)?;
    }
    let grant_lines = format!("{}{lead}", grant_lines(&args));
    let (mut port, note) = HttpModelPort::connect(config).map_err(|e| e.to_string())?;
    say!("endpoint: {note}");
    let max_output_tokens = args
        .max_output_tokens
        .unwrap_or_else(|| default_max_output(port.context_window()));
    let (mut mcp_tools, mcp_executor, mut turn_port) = match &args.mcp {
        None => (
            McpTools {
                decls: Vec::new(),
                capabilities: CapabilitySet::empty(),
            },
            None,
            None,
        ),
        Some(mcp) => {
            let (tools, executor, port) = mcp_tools(mcp, mcp_env_from, &work, &args)?;
            (tools, Some(executor), port)
        }
    };
    // `--turns-tool`: the plan names the port by the tool's name.
    let turns = match (turns, &turn_port) {
        (Some(listed), None) => Some(listed),
        (None, Some(port)) => Some(TurnSource::Port {
            name: port.tool_name().as_bytes().to_vec(),
        }),
        (None, None) => None,
        (Some(_), Some(_)) => {
            return Err("--turns-tool and --turns: give one turn source".to_string())
        }
    };
    let offered = match &grants {
        Some(grants) => work_tools(&args, &out, grants)?,
        None => None,
    };
    let (mut work_decls, work_executor) = match offered {
        None => (Vec::new(), None),
        Some(offered) => {
            let mut grants = mcp_tools.capabilities.grants().to_vec();
            grants.extend(offered.grants);
            mcp_tools.capabilities = CapabilitySet::new(grants).map_err(|e| e.to_string())?;
            (offered.decls, Some(offered.executor))
        }
    };
    // Packet CITE-1: the paper library. Every text is read and held to the
    // manifest before the plan is made; the plan's grants name an executor
    // whose identity holds the manifest's digest.
    let (papers_executor, papers_line) = match &args.papers {
        None => (None, String::new()),
        Some(dir) => {
            let lib = papers::Library::open(dir)?;
            let (texts, bytes) = lib.check_all()?;
            let offered = papers::offer(lib, args.max_tool_calls)?;
            papers::write_run_file(&out, dir, offered.manifest)?;
            let line = format!(
                "papers: manifest {} texts {texts} bytes {bytes} (--papers: `paper` reads them, `cite` records a statement only with a quote that stands in one of them)\n",
                offered.manifest
            );
            say_part!("{line}");
            let mut grants = mcp_tools.capabilities.grants().to_vec();
            grants.extend(offered.grants);
            mcp_tools.capabilities = CapabilitySet::new(grants).map_err(|e| e.to_string())?;
            work_decls.extend(offered.decls);
            (Some(offered.executor), line)
        }
    };
    // Packet CITE-1: a judge's run. The items are read and held to their
    // form before the plan is made; the plan's grant names an executor whose
    // identity holds the items file's digest.
    let (judge_executor, judge_line) = match &args.cite_items {
        None => (None, String::new()),
        Some(file) => {
            let bytes = fs::read(file).map_err(|e| format!("{}: {e}", file.display()))?;
            let offered = judge::offer(&bytes)?;
            let line = format!(
                "cite-items: sha256 {} items {} (--cite-items: `verdict` records whether an item's quote supports its statement)\n",
                offered.items, offered.count
            );
            say_part!("{line}");
            let mut grants = mcp_tools.capabilities.grants().to_vec();
            grants.extend(offered.grants);
            mcp_tools.capabilities = CapabilitySet::new(grants).map_err(|e| e.to_string())?;
            work_decls.extend(offered.decls);
            (Some(offered.executor), line)
        }
    };
    let plan = plan_for(
        &args,
        task.clone(),
        turns,
        max_output_tokens,
        mcp_tools,
        PlanScope {
            work: work_decls,
            slice,
            code: code_policy,
            library: library_policy,
        },
    )?;
    if let Some(from) = &from {
        from.same_plan(&plan)?;
        from.same_reach(&format!("{}{}", executor_lines(&args), grant_lines))?;
        write(&out.join(FILE_FROM), from.origin.text().as_bytes())?;
    }
    write(&out.join("plan.bin"), &plan.encode())?;
    // Packet LOOP-WAL: the chain is written entry by entry as the loop
    // mints it, so a process that dies mid-run leaves it (`om-loop
    // recover`). At the end the journal is checked against the log and
    // renamed to `loop.log` (or `loop.partial.log`).
    let mut journal = FileJournal::create(&out.join(FILE_JOURNAL)).map_err(|e| e.to_string())?;
    // Before the loop opens: it records the port's identity, which names the
    // lane (packet SC-3).
    if args.no_lane {
        say!("lane: none sent (--no-lane)");
    } else {
        let lane = run_lane(&sha256(&plan.encode())).map_err(|e| e.to_string())?;
        port.set_lane(lane);
        say!("lane: {}", lane_text(&lane));
    }
    if args.tap.is_some() {
        let log = om_times::Writer::create(&out, om_times::Side::Harness, sha256(&plan.encode()))
            .map_err(|e| e.to_string())?;
        port.set_times(log);
    }
    // Packet ENERGY-1: the model's name for the price list, and the
    // machine's energy counters, beside the chain from here to the close.
    meter::write_model_name(&out, port.identity(), &args.model)?;
    let mut energy = Some(meter::start_energy(&out, sha256(&plan.encode()))?);

    let engine = if args.no_executor || args.work_plans {
        match mcp_executor {
            Some(tools) if args.work_plans => Engine::without_executor()
                .attach(tools)
                .map_err(|e| e.to_string())?,
            _ => Engine::without_executor(),
        }
    } else if args.no_builtin_tools {
        // Packet HAR-SUITE-TOOLS: the plan declares no process tool, so no
        // shell executor is made and none is attached; the MCP server's
        // tool executor, which the plan's grants name, is the only one.
        match mcp_executor {
            Some(tools) => Engine::without_executor()
                .attach(tools)
                .map_err(|e| e.to_string())?,
            None => return Err(
                "--no-builtin-tools with no MCP server: the argument check requires an --mcp-tool"
                    .to_string(),
            ),
        }
    } else {
        let config = ProcessConfig {
            working_dir: work.clone(),
            env: commands_env(&args),
            max_output_bytes: 1 << 20,
        };
        // Packet DISPATCH-ID: with a label the identity binds it, not the
        // path of `work`; the scripts run in `work` either way.
        let executor = match &args.executor_label {
            None => ProcessExecutor::new(config),
            Some(label) => ProcessExecutor::labelled(config, label.as_bytes()),
        }
        .map_err(|e| e.to_string())?;
        let executor = if let Some(grants) = grants.filter(|_| !args.unjailed_shell) {
            // Finding F-C1: the jailed shell's own temporary directory
            // (`TMPDIR`), beside `work`, so temporary files neither leave the
            // jail nor enter the workspace the run is judged by.
            let shell_tmp = out.join("shell-tmp");
            fs::create_dir_all(&shell_tmp)
                .map_err(|e| format!("cannot create {}: {e}", shell_tmp.display()))?;
            let (mut read, mut write) = (Vec::new(), Vec::new());
            if let Some((kit, draft)) = &kit_dirs {
                // The report of a kit tool's call names files of its record.
                read.extend([
                    kit.clone(),
                    out.join("plan"),
                    fs::canonicalize(out.join(om_harness_model::kit_pack::RUN_PACKS))
                        .map_err(|e| format!("cannot resolve the kit's packs: {e}"))?,
                ]);
                write.push(draft.clone());
            }
            let jail = shell::also(grants, read, write)?;
            let jail = commands_jail(jail, Some(shell_tmp), args.work_dir.is_some())?;
            say!(
                "shell jail: abi={} handled={:#x} read={} write={} tmp=shell-tmp os={}",
                jail.abi(),
                jail.handled(),
                args.shell_read.len(),
                args.shell_write.len(),
                args.shell_jail.shown(),
            );
            executor.jailed(jail).map_err(|e| e.to_string())?
        } else {
            executor
        };
        // Finding H-04: each call's process tree ends with the call.
        let executor = executor.supervised().map_err(|e| e.to_string())?;
        let engine = Engine::with_executor(executor);
        match mcp_executor {
            Some(tools) => engine.attach(tools).map_err(|e| e.to_string())?,
            None => engine,
        }
    };
    let engine = match work_executor {
        Some(runner) => engine.attach(runner).map_err(|e| e.to_string())?,
        None => engine,
    };
    // `--no-executor` attaches nothing: the library's calls are refused at
    // the gate like every other.
    let engine = match papers_executor.filter(|_| !args.no_executor) {
        Some(cited) => engine.attach(cited).map_err(|e| e.to_string())?,
        None => engine,
    };
    let engine = match judge_executor.filter(|_| !args.no_executor) {
        Some(judged) => engine.attach(judged).map_err(|e| e.to_string())?,
        None => engine,
    };
    let mut store = DirStore::open(out.join("store")).map_err(|e| e.to_string())?;
    let mut clock = WallClock::new(args.cancel_file.clone());
    let mut tools = EnginePort::new(&engine);

    let started = SystemTime::now();
    // The checker the plan names: the test command when a gate is given,
    // otherwise the one of packet PH-2.
    let contract_line = handback.as_ref().map(HandbackVerifier::line);
    let contract_line = contract_line.unwrap_or_default();
    let mut checker: Box<dyn VerifierPort> = match (&gate, handback.take()) {
        (_, Some(h)) => Box::new(h),
        (Some(g), None) => Box::new(TestCommandVerifier { gate: g.clone() }),
        (None, None) => Box::new(EngineeringVerifier),
    };
    let mut regulator: Option<Box<dyn RegulatorPort>> = match &args.governor_acts {
        Some(past) => {
            let window = port
                .context_window()
                .ok_or("--governor-acts needs a context window")?;
            let acting = om_harness_model::regulate::ActingRegulator::create(
                &out,
                &plan,
                window,
                past.clone(),
            )
            .map_err(|e| e.to_string())?;
            Some(Box::new(acting))
        }
        None if args.governed => Some(Box::new(
            om_harness_model::regulate::ShadowRegulator::create(&out).map_err(|e| e.to_string())?,
        )),
        None => None,
    };
    let mut keeper = match args.keep_steps {
        false => None,
        true => {
            let first = from.as_ref().map_or(0, |f| f.origin.start.calls) + 1;
            let mut keeper = Keeper::create(&out, sha256(&plan.encode()), first)?;
            if let Some(steps) = from.as_ref().and_then(|f| f.past.steps.as_ref()) {
                if first > 1 {
                    keeper.adopt(steps, 1)?;
                }
            }
            Some(keeper)
        }
    };
    let mut asked = Kept {
        port: &mut port,
        steps: keeper.as_mut(),
    };
    // Packet ACP-1: through the editor edge, the model's replies, the
    // dispatched calls and the run control are seen by the editor, and the
    // editor is the turn source. The ports themselves are the run's own.
    let mut acp_turns = edge.as_mut().and_then(|e| e.take_turns());
    let mut acp_names = std::collections::HashMap::new();
    for decl in &plan.parts().tools {
        if let om_harness::ir::harness_loop::ToolTarget::Tool(id) = &decl.target {
            acp_names.insert(*id, String::from_utf8_lossy(&decl.offer.name).into_owned());
        }
    }
    let (mut acp_model, mut acp_tools, mut acp_clock) = (None, None, None);
    let model: &mut dyn ModelPort = match edge.as_ref() {
        Some(e) => acp_model.insert(e.model(&mut asked)),
        None => &mut asked,
    };
    let tools_dyn: &mut dyn ToolPort = match edge.as_ref() {
        Some(e) => acp_tools.insert(e.tools(&mut tools, acp_names)),
        None => &mut tools,
    };
    let clock_dyn: &mut dyn RunControl = match edge.as_ref() {
        Some(e) => acp_clock.insert(e.control(WallClock::new(None))),
        None => &mut clock,
    };
    // Every run goes through `run_loop_ports` so the journal is given to
    // each (packet LOOP-WAL); a port the plan does not name is `None` and
    // never asked, so this is the chain `run_loop` and `run_loop_verified`
    // made before.
    let ran = {
        let ports = LoopPorts {
            verifier: if plan.parts().verifier.is_some() {
                Some(checker.as_mut())
            } else {
                None
            },
            memory: memory.as_mut().map(|m| m as _),
            workspace: workspace.as_mut().map(|w| w as _),
            code: linked.as_ref().map(|c| c as &dyn CodePort),
            turns: match acp_turns.as_mut() {
                Some(t) => Some(t as &mut dyn TurnPort),
                None => turn_port.as_mut().map(|p| p as &mut dyn TurnPort),
            },
            library: library.as_mut().map(|l| l as &mut dyn LibraryPort),
            bus: bus.as_mut().map(|b| b as &mut dyn BusPort),
            regulator: regulator.as_mut().map(|r| r.as_mut() as _),
            journal: Some(&mut journal),
        };
        match &from {
            None => run_loop_ports(&plan, model, tools_dyn, clock_dyn, &mut store, ports),
            Some(from) => run_loop_from(
                &from.past.log,
                &from.past.store,
                from.origin.turn,
                &plan,
                model,
                tools_dyn,
                clock_dyn,
                &mut store,
                ports,
            ),
        }
    };
    drop((acp_model, acp_tools, acp_clock, acp_turns));
    if let (Some(e), Ok(run)) = (edge.as_mut(), &ran) {
        e.ended = Some((
            run.outcome,
            run.summary.as_ref().map(|(_, text)| text.clone()),
        ));
    }
    let ended = SystemTime::now();
    // Second review, finding HV2-1: the folder is looked at again here,
    // once, before the first write that follows the loop. A command may
    // have taken the owner's own rights away (`chmod 555 ..`), and the
    // close gives them back, so the transcript and the record can be
    // written. Both records below carry this answer.
    //
    // Review of the second round's fixes, finding H4-6: and the answer of
    // a second look, taken right before each record is written
    // ([`record_lines::FolderEnd::before_the_record`]). What the run
    // started can outlive the loop and open the folder after this check.
    //
    // From here on the run writes, and reads back, by the way it holds when
    // the folder's name is not safe to use, and by the name otherwise.
    end.check();
    // After the look, which gives back the rights a command took from the
    // run's own folder: the last reading needs them.
    let mut step_lines = from.as_ref().map(From::lines).unwrap_or_default();
    match keeper.as_mut().map(Keeper::close) {
        None => {}
        Some(Ok(head)) => step_lines.push_str(&format!("steps_head: {head}\n")),
        Some(Err(why)) => step_lines.push_str(&format!("steps: not whole: {why}\n")),
    }
    let out = end.way()?;
    let transcript = out.join("transcript");

    // The transcript: one pair per HTTP exchange, in order. It is written
    // before the loop's own result is looked at, so a loop that could not
    // run still leaves what was sent and received.
    let exchanges = port.take_exchanges();
    let mut times = match port.close_times() {
        None => String::new(),
        Some(Ok(head)) => format!("times_head: {head}\n"),
        Some(Err(e)) => format!("times: not whole: {e}\n"),
    };
    times.push_str(&meter::energy_line(
        energy.take().map(om_energy::Recorder::stop),
    ));
    let mut sums = String::new();
    for (i, ex) in exchanges.iter().enumerate() {
        let n = i + 1;
        let req_name = format!("{n:03}-request.json");
        write(&transcript.join(&req_name), &ex.request)?;
        sums.push_str(&format!("{}  {req_name}\n", sha256(&ex.request)));
        let (body, meta): (&[u8], String) = match &ex.outcome {
            ExchangeOutcome::Response {
                status,
                content_type,
                body,
            } => (
                body,
                format!("status={status}\ncontent-type={content_type:?}\n"),
            ),
            ExchangeOutcome::Failed(why) => (b"", format!("no response: {why}\n")),
        };
        let body_name = format!("{n:03}-response.body");
        let meta_name = format!("{n:03}-response.meta");
        write(&transcript.join(&body_name), body)?;
        write(&transcript.join(&meta_name), meta.as_bytes())?;
        sums.push_str(&format!("{}  {body_name}\n", sha256(body)));
        sums.push_str(&format!("{}  {meta_name}\n", sha256(meta.as_bytes())));
    }
    write(&out.join("transcript.sha256"), sums.as_bytes())?;
    let run = match ran {
        Ok(run) => run,
        Err(abort) => {
            // What the run had made goes to disk before the recorder fails.
            let mut text = String::new();
            text.push_str("outcome: none (the loop ended in an error, not in an outcome)\n");
            text.push_str(&format!("error: {}\n", abort.error));
            text.push_str(&format!("turns_with_a_receipt: {}\n", abort.turns));
            text.push_str(&format!("entries_minted: {}\n", abort.log.len()));
            text.push_str(&format!("http_exchanges: {}\n", exchanges.len()));
            text.push_str(&times);
            text.push_str(&step_lines);
            text.push_str(&format!("plan_digest: {}\n", sha256(&plan.encode())));
            text.push_str(&mcp_lines(&args, turn_port.as_ref()));
            text.push_str(&library_lines(&plan, library.as_ref()));
            text.push_str(&executor_lines(&args));
            text.push_str(&grant_lines);
            text.push_str(&reach);
            text.push_str(&args.kit.as_ref().map(|k| k.line()).unwrap_or_default());
            text.push_str(&work_lines(&args));
            text.push_str(&papers_line);
            text.push_str(&judge_line);
            text.push_str(&gate.as_ref().map(gate_line).unwrap_or_default());
            text.push_str(&contract_line);
            text.push_str(&coord_lines(&args));
            text.push_str(&builtin_lines(&args, &plan, &engine));
            text.push_str(&model_end_lines(&plan));
            text.push_str(&later_lines(&plan, &abort.log));
            if let Some(code) = &linked {
                text.push_str(&graph_lines(code));
            }
            if !abort.log.is_empty() {
                // Packet LOOP-WAL: the journal holds these entries already;
                // it is checked against them and takes the partial name.
                let head = finish_journal(journal, &abort.log, &out, "loop.partial.log")?;
                write(
                    &out.join("loop.partial.head"),
                    format!("{head}\n").as_bytes(),
                )?;
                text.push_str(&format!(
                    "partial_log_head: {head} (no closing entry; replay refuses it)\n"
                ));
            }
            if !args.judges.is_empty() {
                text.push_str("judges: not asked (the run has no outcome to judge)\n");
            }
            text.push_str(&fault_lines(&abort.faults));
            text.push_str(end.before);
            text.push_str(&end.before_the_record().0);
            write(&end.way()?.join("run.txt"), text.as_bytes())?;
            end.recorded = true;
            say_part!("{text}");
            say!("written under {}", end.out.dir().display());
            return Err(format!("the loop could not finish: {}", abort.error));
        }
    };

    let head = finish_journal(journal, &run.log, &out, "loop.log")?;
    write(&out.join("loop.head"), format!("{head}\n").as_bytes())?;

    // The log read back against its head, and replayed.
    let read = LoopLog::read_verified(&out.join("loop.log"), head)
        .map_err(|e| format!("the log just written does not verify: {e}"))?;
    if out != end.out.dir() {
        store = DirStore::open(out.join("store")).map_err(|e| e.to_string())?;
    }
    let replay = replay_loop(&plan, &read, &store);
    let replay_text = match &replay {
        Ok(again) if again.log.head() == head => "replay: the same chain".to_string(),
        Ok(_) => "replay: a different head".to_string(),
        Err(e) => format!("replay: refused: {e}"),
    };

    let mut text = String::new();
    text.push_str(&format!("outcome: {:?}\n", run.outcome));
    text.push_str(&format!("turns: {}\n", run.turns));
    text.push_str(&format!("tool_calls: {}\n", run.tool_calls));
    text.push_str(&untyped_line(&plan, &run.log));
    text.push_str(&reset_lines(&plan, &run.log));
    text.push_str(&format!("tokens_reported: {}\n", run.tokens));
    text.push_str(&format!("http_exchanges: {}\n", exchanges.len()));
    text.push_str(&format!("log_head: {head}\n"));
    text.push_str(&times);
    text.push_str(&step_lines);
    text.push_str(&format!("plan_digest: {}\n", sha256(&plan.encode())));
    // Only a run that sent a lane says so: a `--no-lane` run's run.txt is
    // the build before's.
    if let Some(lane) = port.lane() {
        text.push_str(&format!("lane: {}\n", lane_text(&lane)));
    }
    text.push_str(&format!("{replay_text}\n"));
    let mut verdicts_refused = false;
    if args.governed {
        // Packet GOV-6: the regulator log against the loop log.
        let kinds: Vec<_> = run.log.entries().iter().map(|e| &e.body().kind).collect();
        text.push_str(
            &match om_harness_model::regulate::verify_governed(&out, &kinds) {
                Ok(c) => format!(
                    "governed: {} verdicts, {} would have moved, regulator log replays\n",
                    c.verdicts, c.moved
                ),
                Err(e) => {
                    verdicts_refused = true;
                    format!("governed: refused: {e}\n")
                }
            },
        );
    }
    if args.governor_acts.is_some() {
        // Packet GOV-ACT: the choice priced again from the run folder.
        let kinds: Vec<_> = run.log.entries().iter().map(|e| &e.body().kind).collect();
        let chosen = kinds.iter().find_map(|k| match k {
            EntryKind::Governed {
                default,
                proposed,
                receipt,
                ..
            } => Some((*default, *proposed, *receipt)),
            _ => None,
        });
        text.push_str(
            &match (
                om_harness_model::regulate::verify_acting(&out, &plan, &kinds),
                chosen,
            ) {
                (Ok(_), Some((plans, ran, receipt))) => format!(
                    "governor: acted, reset_trigger_permille={ran} (the plan's: {plans}), priced again from past-runs.txt, receipt={receipt}\n"
                ),
                (Ok(_), None) => {
                    verdicts_refused = true;
                    "governor: refused: it was never asked\n".to_string()
                }
                (Err(e), _) => {
                    verdicts_refused = true;
                    format!("governor: refused: {e}\n")
                }
            },
        );
    }
    text.push_str(&mcp_lines(&args, turn_port.as_ref()));
    text.push_str(&library_lines(&plan, library.as_ref()));
    text.push_str(&executor_lines(&args));
    text.push_str(&grant_lines);
    text.push_str(&reach);
    text.push_str(&args.kit.as_ref().map(|k| k.line()).unwrap_or_default());
    text.push_str(&work_lines(&args));
    text.push_str(&papers_line);
    text.push_str(&judge_line);
    text.push_str(&gate.as_ref().map(gate_line).unwrap_or_default());
    text.push_str(&contract_line);
    text.push_str(&coord_lines(&args));
    text.push_str(&builtin_lines(&args, &plan, &engine));
    text.push_str(&model_end_lines(&plan));
    text.push_str(&later_lines(&plan, &run.log));
    text.push_str(&pin_lines(&run.log));
    text.push_str(&wall_lines(&plan));
    if let Some(code) = &linked {
        text.push_str(&graph_lines(code));
    }
    text.push_str(&format!("frontier: {}\n", frontier_line(&run.log)));
    if !args.judges.is_empty() {
        let host = Url::parse(&args.endpoint)
            .map(|u| u.host)
            .map_err(|e| e.to_string())?;
        let harness_digest = std::env::current_exe()
            .ok()
            .and_then(|p| fs::read(p).ok())
            .map(|bytes| sha256(&bytes));
        let ok_bodies = exchanges
            .iter()
            .filter_map(|ex| match &ex.outcome {
                ExchangeOutcome::Response {
                    status: 200, body, ..
                } => Some(body.as_slice()),
                _ => None,
            })
            .collect();
        let receipt = campaign_receipt(&RunFacts {
            plan: &plan,
            log: &run.log,
            outcome: run.outcome,
            tool_calls: run.tool_calls,
            campaign: args.campaign.as_deref(),
            model: &args.model,
            endpoint_host: &host,
            window: port.context_window(),
            task: &task,
            seed: args.seed,
            harness_digest,
            ok_bodies,
            started,
            ended,
        });
        for judge in &args.judges {
            match judge.ask(&receipt) {
                Ok(()) => text.push_str(&format!("judge {}: admitted\n", judge.name())),
                Err(why) => text.push_str(&format!("judge {}: refused: {why}\n", judge.name())),
            }
        }
    }
    if let Some((label, bytes)) = &run.summary {
        text.push_str(&format!(
            "summary ({label:?}): {}\n",
            String::from_utf8_lossy(bytes)
        ));
    }
    let failures: usize = run
        .log
        .entries()
        .iter()
        .map(|e| match &e.body().kind {
            EntryKind::Turn(t) => t.failures.len(),
            _ => 0,
        })
        .sum();
    text.push_str(&format!("failed_attempts: {failures}\n"));
    text.push_str(&fault_lines(&run.faults));
    text.push_str(end.before);
    let (folder_lines, unkept) = end.before_the_record();
    text.push_str(&folder_lines);
    write(&end.way()?.join("run.txt"), text.as_bytes())?;
    end.recorded = true;
    say_part!("{text}");
    say!("written under {}", end.out.dir().display());
    if replay.is_err() || replay.is_ok_and(|r| r.log.head() != head) {
        return Err("the replay check failed (see run.txt)".to_string());
    }
    if verdicts_refused {
        return Err("the check of the regulator's verdicts failed (see run.txt)".to_string());
    }
    // A folder whose name is not safe to use ends the run in an error, and a
    // run that ends in an error enrols nothing.
    if let Some(unkept) = unkept {
        return Err(unkept.error("the run's folder", "run.txt"));
    }
    // Packet CITE-1: the judge's run, before the enrolment that reads it.
    if let Some(options) = &args.cite_judge {
        let line = judge_at_close(&out, options)?;
        text.push_str(&line);
        write(&out.join("run.txt"), text.as_bytes())?;
        say_part!("{line}");
    }
    // Packet CIRC-1: enrolment at close, from the files just written and
    // replayed, never from the run in memory.
    if let Some(mind) = &args.enrol_mind {
        let lines = om_harness_model::enrol::enrol_at_close(&out, mind)?;
        let mut more = String::new();
        for l in &lines {
            more.push_str(l);
            more.push('\n');
        }
        text.push_str(&more);
        write(&out.join("run.txt"), text.as_bytes())?;
        say_part!("{more}");
    }
    Ok(())
}

/// The options of a judge's run (packet CITE-1), from the template `file`
/// of `--cite-judge`: the template's own, with its wall time when it names
/// none. They are held to a run's rules here, with stand-ins for what the
/// close adds, so a template no run could start stops this run before it
/// begins. A template may give neither `--papers` nor `--cite-judge`
/// ([`om_harness_model::dispatch::check_template_args`]), so a judge cites
/// nothing and has no judge. A judge whose model has this run's name
/// (`model`) is refused: a statement is judged by another model. The
/// enrolment holds the two recorded names to the same rule.
fn judge_options(file: &Path, model: Option<&str>) -> Result<Vec<String>, String> {
    let fault = |why: String| format!("--cite-judge {}: {why}", file.display());
    let bytes = fs::read(file).map_err(|e| fault(e.to_string()))?;
    let template = om_harness_model::dispatch::parse_template_settings(&bytes).map_err(fault)?;
    let mut options = template.args;
    if !options.iter().any(|a| a == "--wall-seconds") {
        options.extend([
            "--wall-seconds".to_string(),
            template.wall_seconds.to_string(),
        ]);
    }
    let stand_in = ["--cite-items", "ITEMS", "--out", "OUT", "TASK"].map(String::from);
    let judge = parse_args(options.iter().cloned().chain(stand_in)).map_err(fault)?;
    if model == Some(judge.model.as_str()) {
        return Err(fault(format!(
            "the judge's model has this run's name ({}); a statement is judged by another model",
            judge.model
        )));
    }
    Ok(options)
}

/// The judge's run at close (packet CITE-1). The run just closed is read
/// back from `out` and replayed; when its library let a citation through,
/// `out/judge/` gets the items, the judge's task and the judge's run, which
/// is started here. The line says what was done.
fn judge_at_close(out: &Path, options: &[String]) -> Result<String, String> {
    let items = om_harness_model::enrol::judge_items(out)
        .map_err(|why| format!("the judge at close: {why}"))?;
    if items.is_empty() {
        return Ok("cite-judge: no run: the library let no citation through\n".to_string());
    }
    let dir = out.join(judge::DIR_JUDGE);
    fs::create_dir(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let bytes = judge::encode(&items)?;
    let (items_file, task_file) = (dir.join(judge::FILE_ITEMS), dir.join(judge::FILE_TASK));
    write(&items_file, &bytes)?;
    write(&task_file, &judge::task(&items))?;
    let run_dir = dir.join(judge::DIR_RUN);
    let mut argv = options.to_vec();
    argv.extend([
        "--cite-items".to_string(),
        items_file.display().to_string(),
        "--out".to_string(),
        run_dir.display().to_string(),
        task_file.display().to_string(),
    ]);
    run(parse_args(argv.into_iter())?).map_err(|why| format!("the judge's run: {why}"))?;
    Ok(format!(
        "cite-judge: items {} asked {} of {} run {}\n",
        sha256(&bytes),
        judge::asked(items.len()),
        items.len(),
        run_dir.display()
    ))
}

/// Run options `om-loop acp` sets itself, or that a session cannot have.
const ACP_REFUSED: &[&str] = &[
    "--out",
    "--work-dir",
    "--turns",
    "--turns-tool",
    "--text-yields",
    "--cancel-file",
    "--work-plans",
    "--workspace",
    "--kit",
    "--slice",
    "--code",
    "--from",
    "--from-turn",
];

/// What `om-loop acp` refuses because it runs with no jail: in a person's
/// project it would run code the model has just written with all of that
/// person's rights (largest open hole, /security-hardening.md). `--mcp-url`
/// too: its tools run on another machine, not in the jail, so "Auto
/// (jailed)" would not be true of them.
const ACP_UNJAILED: &[&str] = &["--gate", "--mcp-server", "--mcp-url"];

/// `om-loop acp --sessions DIR [--mode auto|ask] RUN-OPTIONS...` (packet
/// ACP-1): serves the Agent Client Protocol on stdio
/// ([`om_harness_model::acp`] says how a session maps onto runs). The run
/// options are the ones of a run, without a task file and without the
/// options in [`ACP_REFUSED`]; they are checked once before the first
/// message is read.
fn acp_command(rest: &[String]) -> ExitCode {
    let mut sessions: Option<PathBuf> = None;
    let mut mode: Option<acp::Mode> = None;
    let mut run_opts: Vec<String> = Vec::new();
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--sessions" => match it.next() {
                Some(v) => sessions = Some(PathBuf::from(v)),
                None => return usage("--sessions needs a value"),
            },
            "--mode" => match it.next().and_then(|v| acp::Mode::from_id(v)) {
                Some(m) => mode = Some(m),
                None => return usage("--mode needs auto or ask"),
            },
            o if ACP_REFUSED.contains(&o) || o.starts_with("--coord-") => {
                return usage(&format!(
                    "om-loop acp: {o} is not a session option (the edge sets the run's folder, working directory and turns itself)"
                ))
            }
            o if ACP_UNJAILED.contains(&o) => {
                return usage(&format!(
                    "om-loop acp: {o} is refused: it runs without the shell jail, in the person's project"
                ))
            }
            o if !o.starts_with("--") && !run_opts.last().is_some_and(|l| l.starts_with("--")) => {
                return usage(&format!("om-loop acp: {o}: a session takes its task from the editor, not a file"))
            }
            _ => run_opts.push(a.clone()),
        }
    }
    let Some(sessions) = sessions else {
        return usage(
            "om-loop acp needs --sessions DIR (where each editor session's runs are recorded)",
        );
    };
    // The mode `auto` rests on the jail alone: with no jail the only mode
    // is `ask`, and the editor cannot switch to `auto` either.
    let unjailed = run_opts.iter().any(|o| o == "--unjailed-shell");
    let mode = match (mode, unjailed) {
        (Some(acp::Mode::Auto), true) => {
            return usage("om-loop acp: --mode auto is refused beside --unjailed-shell (auto rests on the jail; use --mode ask)")
        }
        (Some(m), _) => m,
        (None, true) => acp::Mode::Ask,
        (None, false) => acp::Mode::Auto,
    };
    // The sessions folder holds the person's prompts: closed to other
    // accounts (made so, or closed now if it stood open).
    match om_private::keep(&sessions) {
        Ok(om_private::Kept::Closed) => eprintln!(
            "om-loop acp: {} stood open to other accounts; it is closed now, but what it held may have been read",
            sessions.display()
        ),
        Ok(_) => {}
        Err(e) => {
            eprintln!("om-loop acp: cannot keep {}: {e}", sessions.display());
            return ExitCode::from(1);
        }
    }
    let sessions = match fs::canonicalize(&sessions) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("om-loop acp: {}: {e}", sessions.display());
            return ExitCode::from(1);
        }
    };
    // The options are checked once, as a run would check them, before the
    // editor is answered: a bad flag fails loud at launch, not at the first
    // prompt.
    let mut check = run_opts.clone();
    check.extend([
        "--out".to_string(),
        sessions.join("check").display().to_string(),
        "--work-dir".to_string(),
        "/".to_string(),
        sessions.join("check.task").display().to_string(),
    ]);
    if let Err(why) = parse_args(check.into_iter()) {
        return usage(&format!("om-loop acp: {why}"));
    }
    let lead = match shell::lead_of(&run_opts) {
        Ok(lead) => lead,
        Err(why) => return usage(&format!("om-loop acp: {why}")),
    };
    STDOUT_IS_PROTOCOL.store(true, Ordering::SeqCst);
    let wire = Arc::new(acp::Wire::new(Box::new(std::io::stdout())));
    let launcher = Arc::new(LoopLauncher {
        opts: run_opts,
        lead,
    });
    eprintln!(
        "om-loop acp: serving ACP {} on stdio, sessions in {}",
        acp::PROTOCOL_VERSION,
        sessions.display()
    );
    match acp::Server::new(wire, sessions, launcher, mode, !unjailed).serve(std::io::stdin().lock())
    {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("om-loop acp: {why}");
            ExitCode::from(1)
        }
    }
}

/// The runs of `om-loop acp`: each is an ordinary run of these options.
struct LoopLauncher {
    opts: Vec<String>,
    /// Where the paths of the options led when the edge started: a run's
    /// commands do not change what the next run is given.
    lead: String,
}

impl acp::Launcher for LoopLauncher {
    fn run(&self, start: acp::RunStart, edge: &mut acp::Edge) -> Result<(), String> {
        // The task file sits beside the run's folder, as a command-line
        // run's task file sits outside its folder.
        let task = start.out.with_extension("task.txt");
        // The person's prompt, closed to other accounts from the start.
        om_private::new_own(&task)
            .and_then(|mut f| std::io::Write::write_all(&mut f, &start.task))
            .map_err(|e| format!("{}: {e}", task.display()))?;
        let mut argv = self.opts.clone();
        argv.extend([
            "--out".to_string(),
            start.out.display().to_string(),
            "--work-dir".to_string(),
            edge.cwd.display().to_string(),
            task.display().to_string(),
        ]);
        let mut args = parse_args(argv.into_iter())?;
        // A reply with no tool call hands the turn back to the editor.
        args.text_yields = true;
        args.lead = Some(self.lead.clone());
        // The session's folder was followed when the session was made.
        match fs::canonicalize(&edge.cwd) {
            Ok(now) if now == edge.cwd => {}
            now => {
                return Err(format!(
                    "the session's folder {} does not lead where it led when the session began (now: {now:?})",
                    edge.cwd.display()
                ))
            }
        }
        run_edge(args, Some(edge))
    }
}

/// `om-loop template check FILE`, `om-loop template run FILE --out DIR
/// --cancel-file PATH TASKFILE` and `om-loop template coordinated ...` (packet
/// EDGE-5, ONE_MIND.md §3.4.2.1). FILE is a dispatch's run template with no
/// task, and is run as one run on its settings, or a coordinated plan
/// ([`om_harness_model::dispatch::plan`]), and is run as one dispatch.
///
/// `check` makes every refusal `run` makes that follows from FILE and this
/// machine alone, and says FILE's digest and its wall, which whoever starts
/// the run enforces. `--keep-out PATH`, any number, closes PATH to what FILE
/// hands to its commands. `coordinated` prints the plan its options give.
fn template_command(args: &[String]) -> ExitCode {
    match template_result(args) {
        Ok(code) => code,
        Err(why) => {
            eprintln!("om-loop template: {why}");
            ExitCode::from(1)
        }
    }
}

fn template_result(words: &[String]) -> Result<ExitCode, String> {
    if let Some(("coordinated", rest)) = words.split_first().map(|(w, r)| (w.as_str(), r)) {
        let bytes = plan::compose(rest)?;
        io::stdout()
            .write_all(&bytes)
            .map_err(|e| format!("cannot write the plan: {e}"))?;
        return Ok(ExitCode::SUCCESS);
    }
    let mut keep = Vec::new();
    let mut left = Vec::new();
    let mut it = words.iter().map(String::as_str);
    while let Some(w) = it.next() {
        match (w, w == "--keep-out") {
            (_, false) => left.push(w),
            (_, true) => keep.push(PathBuf::from(it.next().ok_or("--keep-out needs a value")?)),
        }
    }
    let (file, given) = match left[..] {
        ["check", file] => (file, None),
        ["run", file, "--out", out, "--cancel-file", cancel, task] => {
            (file, Some([out, cancel, task]))
        }
        _ => {
            eprintln!(
                "usage: om-loop template check FILE [--keep-out PATH]...\n       \
                 om-loop template run FILE --out DIR --cancel-file PATH [--keep-out PATH]... TASKFILE\n       \
                 om-loop template coordinated --workspace DIR --workspace-commit HEX \
                 --decomposition FILE --template FILE --coord FILE --wall-seconds N \
                 [--workspace-exclude PATH]... [--workspace-exclude-name NAME]... \
                 [--workspace-no-default-excludes] [--parallel N] [--stop-on-failure]"
            );
            return Ok(ExitCode::from(2));
        }
    };
    let bytes = fs::read(file).map_err(|e| format!("cannot read {file}: {e}"))?;
    let coordinated = plan::is_coordinated(&bytes)
        .then(|| plan::CoordinatedPlan::parse(&bytes))
        .transpose()?;
    let (settings, wall) = match &coordinated {
        Some(p) => (p.template.args.clone(), p.wall_seconds),
        None => {
            let t = om_harness_model::dispatch::parse_template_alone(&bytes)?;
            (t.args, t.wall_seconds)
        }
    };
    let [out, cancel, task] = given.unwrap_or(["run", "cancel", "task"]);
    let mut one = settings;
    // The plan's digest does not follow from where the run's folder is.
    if !one.iter().any(|a| a == "--no-executor") {
        one.extend(["--executor-label".into(), "run/work".into()]);
    }
    one.extend(["--out", out, "--cancel-file", cancel, task].map(String::from));
    // A dispatch's child is given more than this and none of these: what it
    // has of the template is read here as it will read it.
    let one = parse_args(one.into_iter())?;
    template_refusals(&one, coordinated.is_some())?;
    // Read by every command, whatever the plan says.
    for dir in om_jail::SYSTEM_READ {
        keep_out("what every jail reads,", Path::new(dir), &keep)?;
    }
    for (what, paths) in [
        ("--shell-read", &one.shell_read),
        ("--shell-write", &one.shell_write),
    ] {
        for path in paths {
            keep_out(what, path, &keep)?;
        }
    }
    if let Some(p) = &coordinated {
        keep_out("the workspace", &p.workspace, &keep)?;
    }
    match (coordinated, given) {
        (None, None) => println!("template {} wall-seconds {wall}", sha256(&bytes)),
        (Some(p), None) => println!(
            "coordinated {} wall-seconds {wall} seat {}",
            sha256(&bytes),
            if p.seat { "on" } else { "off" }
        ),
        (None, Some(_)) => run(one)?,
        (Some(p), Some(_)) => {
            let words = fs::read_to_string(task)
                .map_err(|e| format!("cannot read the task file {task}: {e}"))?;
            let (merged, summary) = p.run(Path::new(out), Path::new(cancel), &words)?;
            print!("{summary}");
            if !merged {
                eprintln!("om-loop template: the record is written and the slices did not merge");
                return Ok(ExitCode::from(3));
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    // Review finding HC-3: before anything else, this process's memory and
    // environment are closed to the other processes of its user. A run
    // holds a bearer token there, and a dispatcher's environment holds the
    // variable its children read; what a run starts with no jail (the gate's
    // command, the MCP server) is a process of the same user. Every om-loop
    // sets it for itself: it ends at `exec`. Not a boundary against root
    // (`credential_lines`).
    // Second review, finding HV2-7: what the system answered is kept, so a
    // record says "hidden" only where the process is.
    match om_private::hide_from_other_processes() {
        Ok(hidden) => record_lines::note_hidden(hidden),
        Err(why) => {
            eprintln!("om-loop: {why}");
            return ExitCode::from(1);
        }
    }
    // `om-loop index ...` is the telemetry subcommand (om-telemetry owns its arguments).
    if std::env::args().nth(1).as_deref() == Some("index") {
        let rest: Vec<String> = std::env::args().skip(2).collect();
        return om_telemetry::command::index(&rest);
    }
    // Packet CTX-3: the manifest and slice subcommands.
    match std::env::args().nth(1).as_deref() {
        Some("manifest") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return manifest_command(&rest);
        }
        Some("slice") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return slice_command(&rest);
        }
        // Packet CODE-4: the code graph subcommand.
        Some("code") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return code_command(&rest);
        }
        // The hosted research library and the telemetry export (om-hosted).
        Some("library") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_hosted::command::library(&rest);
        }
        Some("export") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_hosted::command::export_command(&rest);
        }
        // Packet MIND-1: the persistent embedded mind (om-mind).
        Some("mind") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            // Packet DIST-4: a finished run's atoms. It reads the harness's
            // chain, so it lives here and not in om-mind.
            if rest.first().is_some_and(|s| s == "enrol") {
                return om_harness_model::enrol::enrol_command(&rest[1..]);
            }
            // Packet CITE-1: the sourced statements of an exported mind,
            // put to the paper library again. It reads the library, so it
            // lives here too.
            if rest.first().is_some_and(|s| s == "cite-check") {
                return om_harness_model::enrol::cite_check_command(&rest[1..]);
            }
            return om_mind::command::mind(&rest);
        }
        // Packet CITE-1: a paper library checked with no run.
        Some("papers") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return papers::papers_command(&rest);
        }
        // Packet WHY-1: what a finished run hands the contract of the next.
        Some("context") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_harness_model::context_command::context_command(&rest);
        }
        // Packet COORD-3: the arms runner of PR-COORD-1.
        Some("arms") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_harness_model::arms::arms_command(&rest);
        }
        // Packet COORD-4: one run of a gate file, as the verifier runs it.
        Some("gate") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_harness_model::gate::gate_command(&rest);
        }
        // Packet GOV-ACT: the accepted past runs a governor acts on.
        Some("past-runs") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_harness_model::past_runs::past_runs_command(&rest);
        }
        // Packet GOVERN-1: governed work (frozen predictions, independent
        // review, integration only on an independent accept).
        Some("govern") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_harness_model::govern::govern_command(&rest);
        }
        // Packet KIT-1: the agent's own skills and tools.
        Some("kit") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_harness_model::kit::kit_command(&rest);
        }
        // Packet KIT-3: a work call's type, checked with no run.
        Some("call") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_harness_model::call_command::call_command(&rest);
        }
        // Packet ACP-1: the harness as an Agent Client Protocol agent.
        Some("acp") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return acp_command(&rest);
        }
        // Packet DISPATCH: the dispatcher of a decomposition's slices.
        Some("dispatch") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return om_harness_model::dispatch::dispatch_command(&rest);
        }
        // Packet LOOP-WAL: the record of a run whose process died.
        Some("recover") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return recover_command(&rest);
        }
        // Packet STEP: a finished run opened at a turn.
        Some("step") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return step_command(&rest);
        }
        // Packet EDGE-5: a run template run alone, as the app edge starts one.
        Some("template") => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return template_command(&rest);
        }
        Some(_) | None => {}
    }
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(why) => return usage(&why),
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("om-loop: {why}");
            ExitCode::from(om_harness_model::aggregate::exit_code(&why))
        }
    }
}
