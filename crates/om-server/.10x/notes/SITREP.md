# om-server: SITREP

Written 2026-12-29 on `1d744ab3`; findings and state brought up to the fixes the same day. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file (its header names the graph it was cut from). Predictions: `evidence/crate-audit/om-server/PREREG.txt`.

**Goal.** The inference server: HTTP front, sign-in, chat templates and tool calls, streaming, the bridge to the scheduler driver, the MLX and reference engines, the relay, and the run record with its edge log (ONE_MIND §3.4.2, §3.9).
**Dependents.** om-harness-model, om-reuse, om-seal.
**Compatibility.** Every run record and relay record on disk, the edge.log frame, the HTTP answers, the command line, the public names the dependents use.
**Trust boundary.** Every byte of a request is a caller's. Several principals may share one server. A run folder or relay record read back may have been cut by a crash or a full disk.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| SRV-1 | medium | with reuse on and several principals on the gate, a principal who sent another's prompt got `prefix_hit_tokens` above 0 and so learned that it had been sent | every submit carried the one salt of the run | fixed |
| SRV-2 | high, fixed | one failed append to `edge.log` (file size limit reached, then lifted) leaves a part frame; the next appends succeed and `read_edge_log` then refuses the whole log at frame 5. The server went on as if all was well | `EdgeWriter::append` neither cuts the file back nor stops after a failed write | P1 |
| SRV-3 | medium, fixed | relay: when `relay.head` cannot be written once, the line is already in `relay.log` but the chain is not advanced; the next exchange writes over `exchanges/000001.*` and reports success, and `verify` refuses the record. A part line in `relay.log` would do the same (read, not run) | `Record::append` and `exchange` keep their state from before a half-done write | P1 |
| SRV-4 | low, fixed | a FIFO named `edge.log` blocks `read_edge_log` for ever (stopped after 3 s); `RecordId::read` is the same code (read, not run) | `std::fs::read` with no look at the kind or the size | P2 |
| SRV-5 | low, fixed | `--auth-log ./p/a.log --run-dir p` passes the rule that the log stays outside the record's folder; the log is made inside and the start then fails on a folder that is not empty | names compared as written (`starts_with`); `folders_apart` was mended, this was not | P3 |
| SRV-6 | low, fixed | the usage lines for `--engine mlx` do not list `[--piece-tokens N|page]` | left out | P4 |
| SRV-7 | low, fixed | exact reading of decimals (`float_roundtrip`) reaches om-server only through om-discover's choice of serde_json features (`cargo tree`) | om-server does not ask for it | P4 |
| SRV-8 | tidy, fixed | `RecordId::write` writes a private file by hand, without the folder sync and part-file removal of `om_private::write_new_own` (read; no fault shown) | written before the helper | P5 |

**Fixes and their tests.** Each test but that of SRV-7 and SRV-8 failed on the code before.
- SRV-1: the salt of a submit is made from the run's salt and the caller's credential digest where the gate names more than one principal (`backend::cache_salt`); with one principal or no gate it is the run's salt, byte for byte. `tests/reuse_principals.rs`, and in `http.rs` `every_generating_route_says_whose_cache_the_request_is_for`.
- SRV-2, SRV-3: `record_file::append_whole` cuts the file back after a failed write or a failed seal (for the relay the seal is `relay.head`); where the cut fails too, that writer takes no more. `tests/record_writers.rs`, and the unit tests of `record_file` and `edge_log`.
- SRV-4: `record_file::read_regular`, a regular file of at most 1 GiB, for `edge.log`, `record-id.bin`, `relay.log`, `relay.head` and `timings.log`. `a_pipe_where_a_record_file_should_be_is_refused`.
- SRV-5: `an_auth_log_inside_the_run_folder_is_refused_however_it_is_spelled` (links and `..` are not resolved).
- SRV-6: `the_usage_lines_of_the_mlx_engine_name_the_piece_flag`.
- SRV-7: om-server asks for `float_roundtrip` itself. No test can fail while another crate also asks.
- SRV-8: `RecordId::write` is `om_private::write_new_own`.

**Leads taken from other crates' turns.** Client stop tokens: 65 are refused with a 400 and the run's record still verifies by replay on the reference engine (refuted for replay; om-seal not run on it). State slots of a resumed sequence: the cached state is a slot the scheduler's byte budget counts; no server fault found, not checked on a device. FIFO: SRV-4; `times_beside` is om-task's. Forced restart: held back: SRV-R.

**Looked at, no finding.** Replies under decimals (feature is on). Flags that do not belong to the chosen engine are refused by name. Draft lanes leave nothing from a salted request for another. `EdgeLog::by_ticket` and `by_edge_id` have callers in tests alone: kept, tests use them.
**Suspected, not measured.** `max_prompt_tokens` is checked after the whole body is tokenised. The streamed tool-call reader looks over the current line again at every piece.

**The independent review (same day) and its fixes.** Twelve points, each read in the code and found to hold. Tests in `tests/relay.rs`, `tests/record_writers.rs` and beside the code; the new ones for R1 to R9 and R12 failed on the code before, but the crash-state test of R6, which states behaviour that was already so.
- R1: a writer that can take no more now stops the work before it: no submit, no upstream call, `/healthz` 503 with `record closed`.
- R2: the help of `--draft counted` said earlier requests are used; every server request is salted, so none is.
- R3: `verify-run` took the other draft flags without `--draft` and ignored them.
- R4: both writers refuse the line or frame that would pass the 1 GiB a reader takes; no work is begun without room for it (the relay keeps 1 MiB for exchanges already begun).
- R5: a duration that cannot be written is a warning; `verify` passes over `timings.log` only when it is not there.
- R6: the new `relay.head` and the exchange files are synced before they are named, then their folders. Seen with strace: the code before synced `relay.log` alone. A crash still leaves a line ahead of the head or part of a line, and `verify` names each.
- R7: `auth-verify --head` with `--without-head` is refused.
- R8: every read by name in the crate's own code is of a regular file, bounded where no honest file is large. `mlx.rs` is not touched (another pull request changes it): its one such read stays.
- R9: a member given twice is found with a set past 32 members, as om-json does.
- R10: a client is told what failed and not where; the paths go to the server's error output.
- R11: "four logs" is five; `EdgeLog::by_ticket` and `by_edge_id`, used by tests alone, are gone.
- R12: a log without its last newline was read, and a relay still running put its next line on the end of the last one, which `verify` then refused. Now `verify` refuses the unended line and the relay writes after its own bytes only.

**Done beside the findings.** `tests/memory.rs` also holds the states of 8 sequences (`at_8_sequences_*`; type-checked here, not run). The test vocabulary and template are in `src/http/test_vocab.rs`, used by the tests of `http.rs` and of `tests/`.
**Measured against the predictions.** `evidence/crate-audit/om-server/RESULTS.txt`.
**No float certificate.** About 108 lines of the crate compute or parse floating point, most in `d2.rs`; `clippy::float_arithmetic` names 20 places (`d2.rs` 14, `relay_report.rs` 3, `tap.rs` 3). `tap.rs` takes `exp` from the C library, which need not give the same bits on two machines. So om-server has no entry in `crate_math.toml` and no deny line.
**Deletions.** None.
**PR 328.** It changes `USAGE`, `parse_args`, `parse_verify_run` and `verify` in main.rs and `MlxConfig`, `settings()`, `check_math` and `start()` in mlx.rs. The usage line of SRV-6 is added inside `USAGE`. The move list meets `parse_args`, `parse_verify_run` and `verify`. No fix touches `mlx.rs` or those functions.

**main.rs: what belongs in the library (list only; nothing changed).**
- `scope_table_matches`, `recall_store_build`, `write_store`: they write a file whose digest lanes and replays bind.
- `DraftFlags` and its resolution: decides what a run record states.
- `attach`, `verify`, and the engine assembly in `start`: a replay must build the same engine as the serving run.
- `relay_draft`; the report texts `auth_verify`, `served_words`, `verified_words`, `relay_verify`, `decisions_text`, `readout`.
- `check_listen`, `check_key_holder`, `TlsArgs`, `AuthArgs`: listener rules of §3.9; they move only with the security thread's word.

**Not checked here (needs a real model or an Apple GPU).** The test programs `mlx_server`, `memory`, `overlap`, `rows`, `dag_gate`, `acting`, `engines`, `conventions`, `proven` with `OM_MLX_ROOT`, `OM_MLX_MODEL_4BIT` and `_8BIT`.
The server has not been run at its default of 8 sequences, and the 1 GiB working reserve is not measured at 8. `memory` now also holds 8 sequences' states, but its steps take one sequence each, so no pass is 8 wide and the reserve under a batched pass stays unmeasured:

    cargo test --release -p om-server --features mlx --test memory at_8_sequences -- --nocapture --test-threads=1

 As read, GitHub's virtual M1 cannot settle either: the server refuses a chip no parity row was read on (AI-S2), and refuses `MLX_METAL_GPU_ARCH` naming another chip (`check_told_arch`). On a certified M1:

    OM_S2_WIDTH=8 OM_S2_REPORT=/tmp/s2 cargo test --release -p om-server --features mlx --test mlx_server the_4bit_checkpoint -- --nocapture --test-threads=1

(8bit the same way) settles replies at 8, with `--max-running` given. For the default and the reserve: start `om-server --engine mlx --model DIR --tokenizer-dir DIR --run-dir DIR`, see `max_running=8` in its start lines, send 8 long requests at once, read `engine.working_memory` of `GET /v1/engine` (`needed_bytes`, `reserve_passed`), stop, and run `verify-run --engine mlx`. Pieces of 256 also still owe PR-MLX-3's H5 and a real-M1 run.

**Open for the owner.** held back: SRV-R. `--replay DIR` trusts the `relay.head` beside the log (said in `--help` and in `relay.rs`): should a replay take the head from the operator?
