# PR-HAR-1 adapter (`scripts/har1/`)

The one shared adapter of PR-HAR-1 Amendment 1 (revision 2) and the note of
2026-12-20 after it (ONE_MIND.md). It is evaluation tooling outside every arm
and outside the model boundary. Suite: `bfcl-eval==2026.3.23`; its own runner
(`bfcl generate`) is never used. Sets M (`multi_turn_base`,
`multi_turn_miss_param`, `multi_turn_long_context`) and S (`simple_python`,
`multiple`, `parallel`, `parallel_multiple`). `multi_turn_miss_func` is out
of set M (note of 2026-12-20) and its entries are listed in the manifest
with that reason. Set G (TextWorldExpress, ScienceWorld) is **not built in
this adapter**.

Our own code is Python 3.10+, standard library only. The suite's modules are
imported from the unpacked wheel by children that run under the suite's own
interpreter; nothing of the suite is copied here.

## Where the JSON edge is

JSON exists only on this side of the arm: the suite's data files, the
driver's messages to its children (`suite_bridge.py`), the adapter's log
payloads, and the MCP transport between `om-loop` and `tool_server.py`. The
suite's function documents are converted once, in `convert.py`, into MCP
tool declarations; `om-loop` reads the listing at its own edge
(`om-harness-mcp::tool_offer`) and gives the model typed declarations. The
relay (`proxy.py`) sits between `om-loop` and the endpoint and forwards bytes
unchanged; it reads the endpoint's answers only to count tokens and calls.

## Files

| File | What |
|---|---|
| `split.py` | bucket = first 8 bytes of SHA-256(`PR-HAR-1|` + id), big-endian, mod 10; 0 PILOT, 1-2 DEV, 3-9 HELD-OUT; the `PR-HAR-1|v2|` salt is accepted for a re-cut |
| `offer_table.py` | the one table of the JSON Schema subset the `om-loop` MCP offer reads (`crates/om-harness-mcp/src/offer.rs`, typed parameters: string, integer, number, boolean, array, object, enum, bounds, `default`, `format`, `optional`), restated keyword by keyword; every offer refusal is derived from it alone |
| `convert.py` | function documents to MCP declarations, once, by one type table (below); the turns tool's declaration; the user turns; the held-out functions of `multi_turn_miss_func` and their turn |
| `tool_server.py` | stdio MCP server for one entry: backends from the entry's initial state, calls executed as the suite's runner executes them, the turns tool, the adapter's own log |
| `suite_env.py`, `suite_bridge.py` | suite imports and the child commands (inventory, ground-truth calls, the checkers) |
| `mcp_json.py`, `mcp_client.py` | canonical JSON as `om-harness-mcp` writes it; a scripted client speaking the same MCP subset (tests, P7) |
| `adapter_log.py` | the line log: one `os.write` plus `fsync` per event, payloads with length and SHA-256 |
| `proxy.py` | the counting relay on loopback; enforces the suite's per-turn step limit |
| `adapter.py` | `pin`, `p7`, `run`, `report` |

## The conversion

The suite's documents use Python-style type names. `convert.py` maps each,
recursively through `properties` and `items`, by `TYPE_MAP`; every other
keyword (`enum`, `default`, `required`, `optional`, `format`, bounds,
`description`) is carried unchanged, and `offer_table.py` then refuses by
name whatever the offer cannot state.

| Suite type | JSON Schema | Loss |
|---|---|---|
| `string`, `integer`, `boolean`, `array`, `object` | the same | none |
| `bool`, `list`, `dict` | `boolean`, `array`, `object` | none |
| `float` | `number` | the suite's handler also sends `format: float`, which is not carried (the offer reads `format` on strings only); its description note " This is a float type value." is appended, as the suite does |
| `tuple` | `array` | the fixed length and the meaning of each position are not stated as schema (the description still says them) |
| `any` | refused by name | no type admits every JSON value; the suite's own map sends it as a string, which would refuse the numbers and lists its answers hold |
| no type, or a name not in the table | refused by name | the suite's map would send a string |

Also: a function's `response` schema (what it returns) is not sent, since a
listed tool carries name, description and `inputSchema` only; a `.` in a
function name becomes `_` and the description keeps the suite's Python-3
note, as the suite's own conversion does. Each entry's losses and notes are
printed on the manifest's `conversion_note` lines.

At the pinned suite and the offer of `om-loop` as merged, the entries that
convert and are offered (the manifest's `offer` lines):

| Category | Convert and offered | Bucket 0 of those | Refused (kinds, entries) |
|---|---|---|---|
| `multi_turn_base` | 200 of 200 | 21 | none |
| `multi_turn_miss_param` | 200 of 200 | 15 | none |
| `multi_turn_long_context` | 200 of 200 | 25 | none |
| `multi_turn_miss_func` (removed, counted for information) | 200 of 200 | 26 | none |
| `simple_python` | 393 of 400 | 42 | boolean default given as a string 4, `any` 1, document-level `optional` list 1, array default that is not a list 1 |
| `multiple` | 186 of 200 | 16 | boolean default as a string 7, array default not a list 3, `optional` not a boolean 2, document-level `optional` 1, `any` 1 |
| `parallel` | 193 of 200 | 12 | boolean default as a string 4, `required` on a dict with no properties 1, array default not a list 1, document-level `optional` 1 |
| `parallel_multiple` | 192 of 200 | 27 | `optional` not a boolean 2, boolean default as a string 2, document-level `optional` 2, `any` 2 |

Every function document of the four multi-turn categories converts and is
offered whole; their only losses are the dropped `response` schemas (every
entry) and the float `format` (162 entries of each).

## Setting up the suite (outside the repository)

Untrusted download: its own empty directory, unpacked with `-I`, never
committed. Paths below are examples; every command takes them as arguments.

```
mkdir -p $SUITE/dl && cd $SUITE/dl && pip download bfcl-eval==2026.3.23 --no-deps -d .
sha256sum bfcl_eval-2026.3.23-py3-none-any.whl
#   3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a
mkdir -p $SUITE/unpacked && cd $SUITE/unpacked && python3 -I -m zipfile -e ../dl/bfcl_eval-2026.3.23-py3-none-any.whl .
# Set M (gate P4's import set: backends and the multi-turn checker alone).
# --copies: om-loop pins the tool server's program by its bytes and refuses a symlink.
python3 -m venv --copies $SUITE/venv-m
$SUITE/venv-m/bin/pip install 'mpmath==1.3.0' 'filelock==3.20.0' 'tenacity>=8.5.0' \
    'tree_sitter==0.21.3' 'tree-sitter-java==0.21.0' 'tree-sitter-javascript==0.21.4'
# Set S: the AST checker imports constants.model_config, which imports every
# model client the package lists. The package's requirements without
# faiss-cpu, sentence-transformers and the vllm extras, plus soundfile
# (imported by qwen-agent, not listed by it).
python3 -m venv $SUITE/venv-full
$SUITE/venv-full/bin/pip install requests tqdm 'numpy==1.26.4' pandas huggingface_hub 'pydantic>=2.8.2' \
    'python-dotenv>=1.0.1' 'tree_sitter==0.21.3' 'tree-sitter-java==0.21.0' 'tree-sitter-javascript==0.21.4' \
    'openai>=1.86.0' 'mistralai==1.7.0' 'anthropic>=0.75.0' 'cohere==5.18.0' 'typer>=0.12.5' 'tabulate>=0.9.0' \
    'datamodel-code-generator==0.25.7' 'google-genai>=1.52.0' qwen-agent 'mpmath==1.3.0' 'tenacity>=8.5.0' \
    'writer-sdk>=2.1.0' overrides boto3 beautifulsoup4 html2text 'rank_bm25==0.2.2' google-search-results \
    'networkx==3.3' 'filelock==3.20.0' soundfile
```

Gate P4, measured on the cloud VM (Linux x86-64, Python 3.13.18, 2026-12-20):
the set-M import set peaks at about 25 MB resident when imported alone, and
the tool server serving a whole entry peaks at 63.4 to 63.7 MB
(`ru_maxrss` of the child, three entries); the set-S checker process peaks
at about 296 MB. The endpoint's memory and whether the M1 swaps are measured
on the M1 at the pilot, not here.

## Commands

```
A=scripts/har1/adapter.py
SUITE_ARGS="--suite $SUITE/unpacked --suite-python $SUITE/venv-m/bin/python --suite-python-s $SUITE/venv-full/bin/python"

# P7, every pool, sets M and S (no model; about an hour at 4 jobs on the VM).
python3 -I -B $A p7 $SUITE_ARGS --pool all --with-s --jobs 4 --out p7.txt
# Pin: suite file digests, package versions, adapter commit and file digests,
# P5 facts, entry counts, every task's bucket, removals, conversion refusals.
python3 -I -B $A pin $SUITE_ARGS --wheel $SUITE/dl/bfcl_eval-2026.3.23-py3-none-any.whl \
    --p7 p7.txt [--bootstrap-seed N] --out MANIFEST
# One entry, one arm (om-loop built with --mcp-arg, --mcp-env, --turns-tool, --text-yields,
# --mcp-tool-from-turn, --no-builtin-tools).
python3 -I -B $A run $SUITE_ARGS --manifest MANIFEST --entry multi_turn_base_15 --arm OM-A \
    --om-loop PATH/om-loop --endpoint http://127.0.0.1:PORT --model NAME --results results \
    [--track PR-HAR-1-API [--context-window N] [--max-output-tokens N]] [--api-key-env VAR] [--no-lane]
python3 -I -B $A report --results results
```

`--endpoint` is the base URL as `om-loop` takes it (`http://host[:port]`;
`om-loop` appends `/v1/chat/completions`); `run` puts the relay in front of
it and gives `om-loop` the relay's loopback URL.

What an arm offers. Every run, set M and set S, every arm, passes `om-loop`
`--no-builtin-tools` beside `--text-yields`: each request offers the entry's
functions and nothing of `om-loop`'s own, so no `finish` and no `shell` (no
shell executor is attached). A call of either name is refused as an unknown
tool and the session goes on; a session ends when the turn source ends
(`TurnsDone`), at the wall, at the step limit or at the context stop. The
record's `om_loop_builtin_tools` row is `om-loop`'s own `builtin_tools:` line
of `run.txt` (`none`), `absent` when the binary wrote none.

The two track options. `--context-window N` and `--max-output-tokens N` are
taken only with `--track PR-HAR-1-API` (dated note to the track after its
first live pass) and are passed to `om-loop` as its own flags of the same
names; without them the track keeps the fixed 16384 and 512, which every run
outside the track always has. Both values are rows of the record
(`context_window`, `max_output_tokens`).

`run` refuses: either track option without `--track PR-HAR-1-API`, a value
below 1 and an output cap that does not fit in the window; an `--arm-flag`
that needs `om-loop`'s finish tool or shell (`--stall-limit`, `--verifier`,
`--executor-label`, `--legacy-history`, `--pre-live-plan`, `--build-tool
shell`); an entry not in the manifest or removed by it; an entry whose
function documents the offer cannot take (the manifest's `conversion` line);
under `--track PR-HAR-1-API`, any entry outside bucket 0 and any
`--read-pool`; without a track, a DEV or HELD-OUT entry unless
`--read-pool` names its pool (the report prints every such read); a suite
file whose digest is not the manifest's; a run directory that exists. The key
named by `--api-key-env` is passed through to `om-loop`'s environment by name
and never written; the relay forwards headers and never logs them.

What `run` records (`results/<track>/<arm>/<entry>/record.txt`): pass, end
reason (arm stop, step limit, wall limit, token limit, context cap), the
checker's verdict, endpoint tokens (from the endpoint's own `usage`, absent
when it gives none), the replies over 512 completion tokens, the replies cut
at the output cap (`replies_cut_at_output_cap`: forwarded answers whose
`finish_reason` the relay logged as `length`), wall time, tool calls (counted by the tool server),
replay (`om-loop`'s own `replay:` line in its `run.txt`), and audit
completeness: the share of what the relay and the tool server counted that
the arm's record holds with the same bytes. A model call is held when its
request and response bodies are files of `om-loop`'s transcript (lines of
`transcript.sha256`), or, when the relay logged the answer as not handed to
the arm (`delivered` 0: the arm had stopped waiting and closed its
connection before the endpoint answered), when its request body is; the count
of such answers is `replies_not_delivered`. A tool result's exact bytes are held when they are a blob of
`store/`; a tool call's canonical arguments when they are a blob or their
SHA-256 is bound in the verified chain `loop.log` (`om-loop` keeps the
model's argument text in the reply's blob and binds the digest of the
canonical form it sent); a turn hand-over when the reply text the arm handed
over, and the next turn's text when one followed, are blobs of `store/`. The turns tool's JSON framing is the transport
between the adapter and the arm and is in the adapter's log only.

`report`: per track, set, pool and arm, pass counts, the Clopper-Pearson
upper 95% bound, the FLOORED reading (PILOT records only, floor 5%), the
rate of ending on the arm's own stop while the checker fails, replay and
audit columns, and cost (tokens, wall, tool calls) only over tasks both arms
ended the same way; cost per passed task only at 10 passes or more. A
missing measure prints `absent`. Per track and arm it prints the limits
(`limits TRACK ARM: context window N, output cap N`), the replies cut at the
output cap and the replies over 512 tokens. Records of one track and arm made
under different limits are not pooled: `report` refuses, naming both values
and an entry of each; report each results folder on its own. A record written
before the two options has neither row and is read as the fixed 16384 and
512, which is what the adapter then passed; its cut count prints `absent`.

## Tests

No suite needed (also run by `.github/workflows/gate.yml`):

```
python3 -I -B scripts/har1/tests/test_split.py
python3 -I -B scripts/har1/tests/test_offer_table.py
python3 -I -B scripts/har1/tests/test_relay_report.py
```

Need the unpacked suite and its interpreters (no network):

```
export HAR1_SUITE=$SUITE/unpacked HAR1_SUITE_PYTHON=$SUITE/venv-m/bin/python HAR1_SUITE_PYTHON_S=$SUITE/venv-full/bin/python
python3 -I -B scripts/har1/tests/test_suite_conversion.py
python3 -I -B scripts/har1/tests/test_suite_oracle.py
HAR1_OM_LOOP=$CARGO_TARGET_DIR/debug/om-loop python3 -I -B scripts/har1/tests/test_e2e_run.py
```

`om-loop` for the end-to-end test: `cargo +1.100.1 fetch --locked;
cargo +1.100.1 build -p om-harness-model -p om-server` (at the merge of the
typed offer). The test pins a manifest, then runs `adapter.py run` on every
bucket-0 entry of sets M and S the manifest keeps, against a scripted
OpenAI-compatible endpoint on loopback (a fixture, not a model: for each user
turn one reply holding that turn's ground-truth calls, then a text reply,
which hands the turn back under `--text-yields`; the turns come from the
tool server's turns tool). Each run must pass the checker, end on the turn
source's end (`TurnsDone`), replay the same chain and be 100% audit-complete,
and every request `om-loop` sent must offer the entry's functions and nothing
else (no `finish`, no `shell`, not the turns tool);
the same script with one argument of the first call changed must fail the
checker (the six set-M changes the suite's backends cannot see,
`EXPECTED_SILENT` in the oracle test, must pass instead). The fixture's
`usage` is the request's and reply's bytes divided by 4, rounded up: a
property of the fixture, held by `om-loop` against `--context-window`.
`HAR1_E2E_ONLY=id,id` narrows the entries and `HAR1_E2E_JOBS` sets the
parallel runs. On the cloud VM (2026-12-21, 9 min at 4 jobs) it ran the 158
bucket-0 entries the manifest keeps (61 set M, 97 set S): 157 passed;
`multi_turn_long_context_109` ended at `om-loop`'s context stop on the
fixture's counts; all 316 runs replayed the same chain and were
audit-complete (2319 and 2334 pieces). Through its fixture manifest it also
drove the 26 bucket-0 `multi_turn_miss_func` entries with the held-out
functions offered by `--mcp-tool-from-turn`: 26 passed, no request before
the reveal offered a held-out function, a changed argument failed 22 (the 4
others are silent by the suite's backends, `EXPECTED_SILENT`).

One multi-turn entry is also run under `--track PR-HAR-1-API` with both
track options against a script whose first replies call `finish`, call
`shell` and are cut at the output cap: both calls come back as unknown-tool
refusals, the cut reply is counted, the session still reaches its last turn
and passes, every request carries the output cap given and `om-loop` states
the window given.

The oracle test drives every bucket-0 entry of the three set-M categories
through `tool_server.py` with its ground-truth calls, turn by turn, and the
suite's checker must pass each; one call dropped and one argument changed
must each fail it; the log must hold exactly the bytes the client sent and
received.

## Not built, and holes

- **Set G** is not in this adapter.
- **`multi_turn_miss_func` stays out of set M** (note of 2026-12-20; it
  re-enters only by a dated note in ONE_MIND.md). The adapter is ready for
  it: the held-out functions and the user turn that reveals them are read
  from the entry (`convert.held_out`: `missed_function`'s 0-based turn keys
  plus one), declared after the entry's other functions, printed on the
  manifest's `held_out` lines, and the empty turn that adds them is given
  the suite's own text (`DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC`).
  `run` passes each held-out function as `--mcp-tool-from-turn NAME=N`
  (`adapter.mcp_tool_args`) and records `om-loop`'s `later_tool:` lines;
  the tool server serves the category. The manifest still removes every
  entry (`miss_func_out_of_set_M`), so `run` refuses them; the end-to-end
  test drives the 26 bucket-0 entries only through a copy of the manifest
  it edits itself (a fixture, `MANIFEST.later-fixture`). All 200 entries'
  documents convert and are offered (counted on the manifest's `offer`
  line for the category).
- **The offer subset.** `offer_table.py` restates the typed offer of
  `om-harness-mcp` (`offer.rs` module doc) and must change with it. Its
  `default` check reproduces `om_harness::ir::tool_args::check_value` against the
  bounds `om-loop` passes for unstated ones (strings 16,384 bytes, arrays
  1,024 items). What it refuses on the pinned suite is in the table above
  (set S only); `run` refuses those entries by the manifest's `conversion`
  line.
- **The context-cap removal** (function documents plus first turn over 16,384
  tokens in the model's own count) needs the run's tokenizer and is not
  applied at pin. The manifest records the byte sizes. The amendment expects
  it to remove much of `multi_turn_long_context`; on the pinned data that
  category's prefix is the same as `multi_turn_base`'s (the long context
  lives in backend state and tool results), so it will not.
- **`om-loop` stops before the cap.** With the fixed `--context-window
  16384` it stops when the last reported context plus the next reply's
  output limit (512) passes 900/1000 of the window (`window_stop_permille:
  900` in `om-harness-model`), that is near 14,745 tokens, and the record
  says `context_cap`. Under the track's two options the same rule holds on
  the values given. The suite's own runner has no such stop; a long-context
  entry can end there in OM-A where the suite would go on.
- **OM-B** cannot be built from `om-loop` as written: `--stall-limit` counts
  attempts at the finish gate, which no run here has (`om-loop` refuses it
  and `--verifier` beside `--no-builtin-tools`, and `run` refuses them as
  arm flags), `--memory` needs the build feature `edge`, and the reset
  trigger has no default. `run --arm OM-B` refuses
  until the flags are named with `--arm-flag`, and records them.
- **A model that calls `finish` or `shell` anyway** gets the unknown-tool
  refusal as that call's result and the session goes on; the call counts as
  one of the turn's replies with calls toward the suite's step limit.
- **The relay logs `finish_reason` only from a JSON answer** whose first
  choice carries one of the protocol's words; a streamed answer or another
  word leaves the exchange without it, and such a cut reply is not counted.
- **Set S** is scored, as the suite scores it, on the calls of the first
  model reply (taken from the relay's log); the tool server answers each set-S
  call with an empty result because the suite never executes them.
- **Malformed arguments** are refused by `om-loop` before they reach the tool
  server; the suite would end the turn on the decode error. Both are
  failures; the end reason differs.
- **Gates P0, P1, P8, P-ROSTER and the paired bootstrap** are not built here.
  The manifest writes `bootstrap_seed not-set` unless `--bootstrap-seed` is
  given.
- **The chat template's default mode** (P5) belongs to the run's model and is
  recorded in that run's manifest, not read here.
