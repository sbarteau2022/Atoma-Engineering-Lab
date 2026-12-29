# om-server: SITREP

Written 2026-12-29 on `1d744ab3`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file (its header names the graph it was cut from). Predictions: `evidence/crate-audit/om-server/PREREG.txt`.

**Goal.** The inference server: HTTP front, sign-in, chat templates and tool calls, streaming, the bridge to the scheduler driver, the MLX and reference engines, the relay, and the run record with its edge log (ONE_MIND §3.4.2, §3.9).
**Dependents.** om-harness-model, om-reuse, om-seal.
**Compatibility.** Every run record and relay record on disk, the edge.log frame, the HTTP answers, the command line, the public names the dependents use.
**Trust boundary.** Every byte of a request is a caller's. Several principals may share one server. A run folder or relay record read back may have been cut by a crash or a full disk.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| SRV-1 | held back: SRV-1 | held back: SRV-1 | | owner |
| SRV-2 | high | one failed append to `edge.log` (file size limit reached, then lifted) leaves a part frame; the next appends succeed and `read_edge_log` then refuses the whole log at frame 5. The server went on as if all was well | `EdgeWriter::append` neither cuts the file back nor stops after a failed write | P1 |
| SRV-3 | medium | relay: when `relay.head` cannot be written once, the line is already in `relay.log` but the chain is not advanced; the next exchange writes over `exchanges/000001.*` and reports success, and `verify` refuses the record. A part line in `relay.log` would do the same (read, not run) | `Record::append` and `exchange` keep their state from before a half-done write | P1 |
| SRV-4 | low | a FIFO named `edge.log` blocks `read_edge_log` for ever (stopped after 3 s); `RecordId::read` is the same code (read, not run) | `std::fs::read` with no look at the kind or the size | P2 |
| SRV-5 | low | `--auth-log ./p/a.log --run-dir p` passes the rule that the log stays outside the record's folder; the log is made inside and the start then fails on a folder that is not empty | names compared as written (`starts_with`); `folders_apart` was mended, this was not | P3 |
| SRV-6 | low | the usage lines for `--engine mlx` do not list `[--piece-tokens N|page]` | left out | P4 |
| SRV-7 | low | exact reading of decimals (`float_roundtrip`) reaches om-server only through om-discover's choice of serde_json features (`cargo tree`) | om-server does not ask for it | P4 |
| SRV-8 | tidy | `RecordId::write` writes a private file by hand, without the folder sync and part-file removal of `om_private::write_new_own` (read; no fault shown) | written before the helper | P5 |

Proofs are ordinary tests run on this commit and not committed: SRV-2 and SRV-4 call `EdgeWriter` and `read_edge_log`, SRV-3 calls `relay::Record`, SRV-5 starts the built program.

**Leads taken from other crates' turns.** Client stop tokens: 65 are refused with a 400 and the run's record still verifies by replay on the reference engine (refuted for replay; om-seal not run on it). State slots of a resumed sequence: the cached state is a slot the scheduler's byte budget counts; no server fault found, not checked on a device. FIFO: SRV-4; `times_beside` is om-task's. Forced restart: held back: SRV-R.

**Looked at, no finding.** Replies under decimals (feature is on). Flags that do not belong to the chosen engine are refused by name. Draft lanes leave nothing from a salted request for another. `EdgeLog::by_ticket` and `by_edge_id` have callers in tests alone: kept, tests use them.
**Suspected, not measured.** `max_prompt_tokens` is checked after the whole body is tokenised. The streamed tool-call reader looks over the current line again at every piece.

**Planned changes.** P1: after a failed write cut the file back to its last good length, and if that or the head write fails refuse every later append (both writers; no format change). P2: regular file only, bounded. P3: compare the folders as `folders_apart` does. P4: the usage line; `features = ["float_roundtrip"]` (the lock file already unifies it). P5: `om_private::write_new_own`. P6: `tests/memory.rs` also at 8 sequences.
**Deletions.** None.
**PR 328.** It changes `USAGE`, `parse_args`, `parse_verify_run` and `verify` in main.rs and `MlxConfig`, `settings()`, `check_math` and `start()` in mlx.rs. P4 meets `USAGE`. The move list meets `parse_args`, `parse_verify_run` and `verify`. No other planned change meets its lines.

**main.rs: what belongs in the library (list only; nothing changed).**
- `scope_table_matches`, `recall_store_build`, `write_store`: they write a file whose digest lanes and replays bind.
- `DraftFlags` and its resolution: decides what a run record states.
- `attach`, `verify`, and the engine assembly in `start`: a replay must build the same engine as the serving run.
- `relay_draft`; the report texts `auth_verify`, `served_words`, `verified_words`, `relay_verify`, `decisions_text`, `readout`.
- `check_listen`, `check_key_holder`, `TlsArgs`, `AuthArgs`: listener rules of §3.9; they move only with the security thread's word.

**Not checked here (needs a real model or an Apple GPU).** The test programs `mlx_server`, `memory`, `overlap`, `rows`, `dag_gate`, `acting`, `engines`, `conventions`, `proven` with `OM_MLX_ROOT`, `OM_MLX_MODEL_4BIT` and `_8BIT`.
The server has not been run at its default of 8 sequences, and the 1 GiB working reserve is not measured at 8 (`memory` runs 4). As read, GitHub's virtual M1 cannot settle either: the server refuses a chip no parity row was read on (AI-S2), and refuses `MLX_METAL_GPU_ARCH` naming another chip (`check_told_arch`). On a certified M1:

    OM_S2_WIDTH=8 OM_S2_REPORT=/tmp/s2 cargo test --release -p om-server --features mlx --test mlx_server the_4bit_checkpoint -- --nocapture --test-threads=1

(8bit the same way) settles replies at 8, with `--max-running` given. For the default and the reserve: start `om-server --engine mlx --model DIR --tokenizer-dir DIR --run-dir DIR`, see `max_running=8` in its start lines, send 8 long requests at once, read `engine.working_memory` of `GET /v1/engine` (`needed_bytes`, `reserve_passed`), stop, and run `verify-run --engine mlx`. Pieces of 256 also still owe PR-MLX-3's H5 and a real-M1 run.

**Open questions for the owner.** SRV-1 (see the lead file). `--replay DIR` trusts the `relay.head` beside the log: should a replay take the head from the operator?
