//! `om-server`: the listener binary.
//!
//! Provenance: written in this repository (2026-12-12, ONE_MIND.md §3.4.2).
//! The source engine had no HTTP front (its binary only idles), so this is
//! new code, not an intake. No source file is carried.
//!
//! At start it identifies the machine (the native hardware probe) and lets
//! AtomaIntelligence size the edge runtime from that record (ONE_MIND.md
//! §3.4.4). `om-server intel` prints the record and everything resolved from
//! it. Without `--engine` no engine is linked (hole `H-ENGINE-01`), so
//! generation requests answer 501 and name the hole. `--engine mlx` serves a
//! checkpoint whose weights digest has a passing PR-MLX-3 row and refuses any
//! other. `--engine reference` links the CPU reference executor, which loads
//! no weights, and says so everywhere. Both run through the scheduler driver. The transport, limits and
//! shutdown path are real.

use om_drive::{CountedLane, DraftLane, DraftLength};
use om_engine_sys::engine::{Math, Recurrence, StepProgram};
use om_gate::origin::HostPolicy;
use om_gate::verify::{verify_frames, verify_log, Verified};
use om_gate::{head_path, plain_name, CredentialDigest, Policy, Principals, Role, TokenAt};
use om_intel::{thread_plan, Evidence, Purpose, RuleId};
use om_ir::digest::Digest32;
use om_regulator::ir::chance::Price;
use om_regulator::ir::regulator::MAX_DRAFTS;
use om_server::auth::{self, Gate};
use om_server::backend::{Backend, PrefixChoice, RegulatorChoice};
use om_server::mlx::{self, MlxConfig};
use om_server::reference::{self, ReferenceConfig};
use om_server::relay::{Mode as RelayMode, Relay, RelayConfig, UpstreamKey, UpstreamUrl};
use om_server::tap::{self, TapArgs};
use om_server::tls::TlsEdge;
use om_server::{intel, serve, EngineHandle, ServerConfig, TextEdge, REFERENCE_LABEL};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use tokio::net::TcpListener;

const USAGE: &str =
    "usage: om-server [--listen ADDR:PORT] [--edge-threads auto|N] [--tokenizer-dir DIR]
                 [--principals FILE] [--auth-log FILE] [--unauthenticated-listen]
                 [--tls-cert FILE --tls-key FILE | --clear-text-listen]
                 [--allow-host NAME]...
                 [--engine reference --model DIR --run-dir DIR [--regulator shadow|off]
                  [--ref-pages N] [--ref-max-running N] [--ref-max-waiting N]
                  [--ref-ingress N] [--prefix off|pages|dag] [--checkpoint-stride PAGES]
                  [--restore-points DIR|off] [--checkpoint-every STEPS]
                  [--draft LANE ...]
                  [--pipeline-depth 1|2] [--sched-policy P] [--step-cost reported]
                  [--width-costs FILE]]
                 [--engine mlx --model DIR --run-dir DIR [--regulator shadow|off]
                  [--context TOKENS] [--max-running N | --gpu-throughput] [--max-waiting N]
                  [--piece-tokens N|page]
                  [--device-budget BYTES] [--working-reserve BYTES] [--overlap on|off]
                  [--step-program off|compiled|fused] [--math library|pinned|exact|fixed]
                  [--recurrence library|one-token]
                  [--step-profile] [--state-residency on|off]
                  [--prefix off|dag [--checkpoint-stride PAGES]]
                  [--restore-points DIR|off] [--checkpoint-every STEPS]
                  [--draft LANE ...]
                  [--pipeline-depth 1|2] [--sched-policy P]
                  [--step-cost reported] [--width-costs FILE]]
       om-server verify-run --run-dir DIR (--manifest-digest HEX | --unclosed) --model DIR
                 [--engine reference|mlx] [--draft LANE ...]
                 [--step-program off|compiled|fused] [--math library|pinned|exact|fixed]
                 [--recurrence library|one-token]
       om-server relay --upstream-url URL | --replay DIR
                 --upstream-model ID --context-window TOKENS --run-dir DIR
                 [--api-key-env VAR] [--timeout-seconds S]
                 [--listen ADDR:PORT] [--edge-threads auto|N]
                 [--principals FILE] [--auth-log FILE] [--unauthenticated-listen]
                 [--tls-cert FILE --tls-key FILE | --clear-text-listen]
                 [--allow-host NAME]...
       om-server auth-issue FILE --role viewer|operator|owner --name NAME
                 (--new-token OUT | --token IN)
       om-server auth-verify FILE [--principals FILE] [--head HEX | --without-head]
                 [--served DIR]
       om-server relay-verify DIR
       om-server relay-load RECORD --engine reference|mlx --model DIR --run-dir DIR
                 --tokenizer-dir DIR [engine flags]
       om-server relay-report DIR [--tokenizer-dir DIR]
                 [--recall-store FILE [--recall-rule R]] [--harness-run DIR]
       om-server relay-draft RECORD --tokenizer-dir DIR --store NAME=FILE...
       om-server recall-store --out FILE [--tokenizer-dir DIR] (IDS_FILE... | --atoms DIR)
       om-server d2 verify --vectors FILE [--receipt PATH] [--replay PATH]
       om-server readout --run-dir DIR [--ledger RHO,DRIVE,THRESHOLD,OCTAVE,AMPLITUDE]
       om-server decisions --run-dir DIR
       om-server ids --tokenizer-dir DIR --text FILE --max-bytes N --count N --out FILE
       om-server tap --model DIR --steps N --out DIR [--unjudged-backend] PROMPT_FILE...
       om-server intel [--model DIR [--purpose verify|serve] [--context TOKENS]
                       [--device-budget BYTES] [--working-reserve BYTES]
                       [--max-running N | --gpu-throughput] [--checkpoint-stride PAGES] [--hash-weights]]
  --listen        address to serve on (default 127.0.0.1:4800). One that is
                  not loopback is refused unless a token is asked for
                  (--principals) or --unauthenticated-listen is said, and
                  unless it speaks TLS (--tls-cert) or --clear-text-listen is
                  said.
  --principals FILE
                  on serve and relay: every path but /healthz answers 401,
                  its body unread, unless the request carries
                  Authorization: Bearer with the token of a principal FILE
                  names, and 403 if that principal's role does not open the
                  path. A viewer may ask what the server is (/v1/engine,
                  /v1/models), an operator and an owner may ask everything.
                  /healthz is answered without a token (GET and HEAD;
                  other methods get 405). FILE holds digests and no token
                  (auth-issue writes it), is this account's, closed to every
                  other (mode 0600) and read once: a line that is added or
                  removed counts from the next start. Needs --auth-log. In
                  clear text a token can be read on the path: see --tls-cert.
  --auth-log FILE on serve and relay: one chained record for every decision,
                  written before the answer; what cannot be recorded is not
                  served (503). Refusals that come faster than a stated rate
                  are answered 429 and counted, not recorded. FILE must be new or empty, so a supervisor
                  that starts the server again gives it a new one. An empty
                  FILE that another account can read or write (its mode has
                  a group or other bit) is refused, not closed and taken: a
                  mode closes a file only to those who open it afterwards.
                  Remove it, or name a file that is not there. A FILE that
                  is removed, cut or added to stops the serving. Its head is printed
                  and written to FILE.head at shutdown. Without
                  --principals it records that everyone was served. It holds
                  the names, roles and digests of --principals.
  --unauthenticated-listen
                  serve whoever reaches the listener with no token, where
                  that must be said: a --listen address that is not loopback
                  (from 2026-12-23), and a relay that holds an upstream key,
                  on loopback too (from 2026-12-24)
  --tls-cert FILE --tls-key FILE
                  on serve and relay, both or neither: speak TLS 1.3 on the
                  listener, with HTTP/2 or HTTP/1.1 inside it as the client
                  asks by ALPN, and nothing in clear text. FILE is PEM: the
                  chain, this server's own certificate first, and its one
                  private key, not encrypted. Another account may have no
                  right on the key file: it is refused unless it is this
                  account's with mode 600 or less, or, for a server that does
                  not run as root, root's with 640 or less. On SIGHUP both
                  are read again, for a certificate that was renewed; a pair
                  that is refused then changes nothing. A client older than
                  TLS 1.3 is refused. The names clients use are given with
                  --allow-host too
  --clear-text-listen
                  speak clear text where that must be said: a --listen
                  address that is not loopback (from 2026-12-25). For a
                  proxy in front that ends TLS, on a network you trust
  --allow-host NAME
                  on serve and relay, any number of times: also answer
                  requests sent to this host name. Without it a request is
                  taken only when its Host (or :authority) is an address
                  written as an address, or localhost; any other name is
                  answered 421, so a web page that points its own name at
                  this machine reaches nothing. A request that carries
                  Origin, or a Sec-Fetch-Site other than none or same-origin,
                  is answered 403 on every server: no web page is a client.
                  A request body is sent as Content-Type: application/json,
                  or with no Content-Type, and not compressed; any other
                  is answered 415.
                  curl -d names a type of its own: add
                  -H 'content-type: application/json'
  --edge-threads  worker threads of the HTTP edge; auto (default) takes the
                  value AtomaIntelligence resolves for this machine (rule AI-T1)
  --tokenizer-dir read tokenizer.json, tokenizer_config.json and
                  chat_template.jinja in DIR, once, at start; without it the
                  text routes answer the hole H-TOKENIZER-01. A file the build
                  does not implement stops the start and is named. The final
                  component of DIR is the model name requests may ask for and
                  GET /v1/models lists. On --engine mlx the text routes
                  answer text; on the reference executor they answer ids.
  --engine reference
                  OPT IN. Link the CPU reference executor of om-engine-sys
                  through the scheduler driver om-drive. THE REFERENCE
                  EXECUTOR LOADS NO WEIGHTS: its tokens are not a model's
                  output, and every response and the start line say so.
                  Without this flag every generation request answers the hole
                  H-ENGINE-01. The reference executor refuses a vocabulary
                  above 4096 ids, so a real checkpoint cannot be served by it.
  --engine mlx    run the checkpoint in --model on the MLX executor, greedy,
                  several requests at once. Only a checkpoint whose weights
                  digest has a passing PR-MLX-3 row is served; any other, and a
                  build without the cargo feature mlx, is refused at start with
                  H-ENGINE-01.
  --context, --max-running, --max-waiting, --working-reserve
                  with --engine mlx: most positions one request may take
                  (default 8192; a longer request is refused), sequences run at
                  once (default: what the device's working set holds, at most
                  8, one GPU decode pass, or 4 under --math fixed; at least 2),
                  requests that may wait (default 128) and bytes kept free for
                  activations (default 1GiB, not measured)
  --gpu-throughput
                  with --engine mlx or intel --purpose serve: the default
                  width asked for by name, up to 8 requests at once as memory
                  and buffer limits allow. Refused beside --max-running or
                  --math fixed.
  --device-budget with --engine mlx: plan in BYTES instead of the device's
                  whole working set (rule AI-M0); a number above the working
                  set is refused. `intel --model` takes it for a serving plan.
  --overlap       with --engine mlx: on (default) or off. On, when every
                  running sequence is decoding and there are at most 8, the
                  next step of each is enqueued before the tokens of this one
                  are read. It is discarded when a reply ends. The replies are the same either
                  way.
  --state-residency
                  with --engine mlx: on (default) or off. On, a recurrent
                  state stays the arrays its step made, and is copied to the
                  snapshot pool only when something needs it there. The
                  replies and the run record are the same either way.
  --step-program  with --engine mlx: off (default), compiled or fused.
                  Compiled, a sequence's single-token step runs as a program
                  traced once per shape and replayed, not built again each
                  step (packet T-S1a). Fused is compiled with each layer's
                  projections that read one input (q|k|v, gate|up, the
                  gated-delta input projections) stacked into one launch. The
                  tokens are the same in every mode; the last bits of the
                  state may not be, so verify-run of such a run needs the same
                  --step-program. Refused with --overlap on. Not yet measured
                  on the M1.
  --step-profile  with --engine mlx: one RT_PROFILE line per sequence step
                  on stderr (build, encode, GPU wait, write-back, node count).
                  Changes no token or byte.
  --pipeline-depth
                  with --engine: steps in flight, 1 or 2 (packet ASYNC-1). At
                  2 the scheduler plans step N+1 while the engine runs step N,
                  wherever N's result cannot change that plan, and a finish
                  learnt at N is seen one step late; the tokens and receipts
                  are those of depth 1. The reference engine's default is 2.
                  --engine mlx defaults to 1 and refuses two steps served
                  with --overlap on (not yet checked on the M1: packet
                  ASYNC-M1). A recurrent model, --prefix dag or --draft
                  lookup can never plan a step ahead and is served 1
                  whatever is asked.
  --prefix        with --engine: prefix reuse. off; pages (the page index,
                  found by token-chain hash; the reference engine's default);
                  dag (the typed DAG: found by span path, only state the
                  request's own planned prefill wrote; text routes submit the
                  chat template's spans). --engine mlx takes off (default) or
                  dag, and refuses pages. Where --principals names more than
                  one, each reuses its own prefixes and no other's.
  --checkpoint-stride
                  on a model with recurrent layers: keep a reuse checkpoint
                  every PAGES pages (reuse ends only at one; 1 lets it end at
                  any page edge, each costs one recurrent state per
                  sequence). For long prompts start at 64: on recorded
                  agent sessions with 2 to 8 GB for pages and states, 1
                  left too few pages for the longest prompt and 64 was
                  best or at most 13% worse in 8 of 11 cases; in the
                  other three 128 was best. --engine
                  mlx needs it with --prefix dag and refuses it
                  otherwise; the reference engine uses it for any reuse.
  --piece-tokens  N or page, --engine mlx, a model with recurrent layers:
                  read a prompt in pieces of up to N tokens (a whole number
                  of pages, at most 512), each also ending at the last page
                  edge inside each span; page reads one page a piece, the
                  plan before packet PIECE-SERVE. Default 256 under the
                  library math with no prefix reuse; a page otherwise.
                  Under --prefix dag taken when asked, and only with
                  --checkpoint-stride 1; refused elsewhere. Pieces of 512
                  read a fresh prompt in about 0.7 of the time of pages of
                  64 (PR-PIECE-PLAN), give other bits within PR-MLX-3's
                  bounds (PIECE-PARITY, GitHub's hosted M1), and make the
                  other streams wait for one piece a step: at most about
                  0.67 s at 512 and 0.41 s at 256 there, by the median of
                  four rounds (PR-PIECE-WAIT). PR-MLX-3 passed at 256 too
                  (PIECE-256, hosted M1), and page boundaries hold on the
                  served plan; no run on a real M1 yet.
  --restore-points DIR|off
                  with --engine, on a model with recurrent layers and prefix
                  reuse on: a recurrent checkpoint evicted from the snapshot
                  pool is written to DIR (one file each, indexed in
                  DIR/index.sqlite) instead of dropped, and read back when a
                  later prompt reuses it. The files are this run's: a start
                  removes the ones an earlier run left. A folder another run
                  holds is refused, and so is one without file locks. A file whose bytes differ from what
                  was written stops the run by name. Never inside --run-dir,
                  nor --run-dir inside DIR (the two names are compared made
                  absolute from the current directory; `..` and links are
                  not resolved). DIR is this account's own folder,
                  mode 0700 (made so, or closed at start), under directories
                  no other account can write. What DIR already holds must be
                  this account's own files: a link, a file with a second
                  name or another account's file there refuses the start.
                  off: none (a folder of that name is ./off). Default:
                  with --engine mlx --prefix dag on, in RUN_DIR.restore
                  beside --run-dir, removed when the run ends; else off.
                  It takes at most half of the disk's free space.
  --checkpoint-every STEPS
                  with --engine: the run record is written into --run-dir as
                  the run goes (each log appended and synced to disk) with a
                  checkpoint every STEPS steps (default 1). A run that dies
                  (a fault, a kill) keeps its record up to the last
                  checkpoint; verify-run --unclosed checks it.
  --model DIR     with --engine: the checkpoint folder whose shape, weights
                  digest (every weight file is read once to hash it),
                  vocabulary and chat template the run stands for
  --run-dir DIR   with --engine: where the run record (five logs and
                  a manifest) is written at shutdown, in Drain mode; the
                  directory must be new or empty. The manifest digest is
                  printed.
  --regulator     with --engine: shadow (default) or off. The server
                  does not offer acting.
  --sched-policy  with --engine: the scheduler policy (packet SC-7).
                  fcfs-lazy-lru (default; every run before the flag),
                  fcfs-reuse (reuse-ranked eviction, loss-ranked
                  preemption), fcfs-lane (fcfs-reuse with bounded
                  skip-ahead by lane class, class take order and admission
                  preemption) or fcfs-lane+width (fcfs-lane with the width
                  chosen by SV-8's controller from the logged step costs).
                  The run record names it by digest; verify-run finds it
                  there. Any other value is refused.
  --width-costs FILE  with --sched-policy fcfs-lane+width: widths measured by
                  earlier runs seed this run's controller, and the run's own
                  measurements are merged into FILE once its record is
                  written. An absent FILE starts empty; a file of another
                  machine, engine build, model or registry is refused.
  OM_HYPERCORE_DIR  With --engine, set this environment variable to an
                  existing private directory (0700) outside the run directory
                  to keep route timing summaries for seven days. HyperCore
                  saves changes every five seconds and at shutdown. The
                  prior_run field in /v1/engine is advisory. Leave unset
                  for in-memory observation only.
  --step-cost     with --engine: reported, the only value served: each
                  step's cost is the executor's own encode_ns, the input
                  fcfs-lane+width reads. A stated table is refused.
  --draft LANE ...  with --engine: one of
                  off
                  lookup [--draft-len N] [--efe-beta B]
                  recall --recall-store FILE [--draft-len N] [--efe-beta B]
                         [--recall-rule recent|freq|torus|flat|scope]
                         [--draft-pools N=C,...]
                  counted [--draft-prices N=C,...,after=C]
                  Default: with --engine mlx counted, but off where the server
                  measures that a step with 3 drafts costs more than 2.25
                  plain ones, as with a 4-bit model on an M1 (and off with
                  --step-program, --math fixed or --pipeline-depth 2); off
                  with --engine reference. The tokens are the ones of a run without drafts.
                  With --engine mlx drafts are cut to 1, 3, 7 or 15 tokens,
                  and --step-program and --math fixed are refused
  --draft counted  with --engine: draft lane N (packets SPEC-D8 and DRAFT-ON,
                  ONE_MIND 3.7.21 and 3.7.23): nothing is trained and no weight
                  is added. Every repeat of the last tokens in this request,
                  and the tokens the model itself ranked next,
                  are counted by how often their kind was right; the likeliest
                  line is drafted at the length the prices say pays. Every
                  request of this server carries a salt, and such a request is
                  given nothing from earlier ones and leaves them nothing
  --draft-prices N=C,...,after=C  with --draft counted: what a step with N
                  drafts costs here, in hundredths of a plain step, longest
                  first, and what the plain step after one costs more, as
                  3=180,1=127,after=36. Not given, the server measures them
                  when its engine opens (a few seconds), drafts nothing where
                  no length pays, and says which in GET /v1/engine and in the
                  run's activation, where verify-run reads them
  --draft lookup  with --engine: OFF BY DEFAULT. Turn on draft lane
                  S (packet B1-LANE): a suffix automaton over the tokens of
                  the one greedy decode sequence of a step drafts what
                  followed the most recent earlier match of 3 tokens or
                  more; the regulator admits or refuses each proposal by
                  name, and the executor verifies the drafts exactly, so the
                  tokens are the ones of a run without it. The regulator
                  then holds two entries per running sequence. verify-run of
                  such a run needs the same --draft flags.
  --draft recall  with --engine: OFF BY DEFAULT. Turn on draft lane
                  R (packet TORUS-RECALL): the toroidal recall store given by
                  --recall-store, written from earlier sessions, is read at
                  every step of the one greedy decode sequence; what it
                  recalls is a draft, admitted or refused by the regulator
                  and verified exactly, so the tokens are the ones of a run
                  without it. The store's digest and rule are part of the
                  scheduler policy: verify-run needs the same flags and file.
  --efe-beta B    with --draft lookup or recall: no default. The draft length
                  becomes a regulator decision by expected free energy,
                  g = (B*cost - I)/(1 + E[N]), over the proposal, its cut to
                  the throttle's cap and no draft, with I and E[N] from the
                  stream's Beta acceptance belief (ONE_MIND 3.6.2, J-10e).
                  B is uncalibrated until PR-REG-ACT-1: --regulator shadow
                  records the decision, acting refuses it by name
  --recall-store FILE  with --draft recall: the store (om-server recall-store)
  --recall-rule R with --draft recall: recent, freq, torus, flat or scope
                  (default freq, the HOME winner of toroidal-recall-r22.txt
                  part 6). scope = freq plus the typed-scope second key where
                  the exact key misses (part 7); it needs a store written with
                  --tokenizer-dir and the same --tokenizer-dir here, whose
                  byte table must equal the store's
  --draft-pools N=C,...  with --draft recall, rule freq and the regulator on:
                  no default. The regulator says how many of the recalled
                  tokens to draft, N or none, from what drafts of the same
                  kind would have saved so far (packet POOLS, ONE_MIND 3.7.17).
                  C is what a step with N drafts costs here, in hundredths of a
                  plain step: state what you measured, longest N first, as
                  3=216,1=163. --regulator shadow records the answer and
                  drafts as without it
  --draft-len N   with --draft lookup or recall: draft at most N tokens
                  (1 to 16) instead of as many as the lane offers (at most 16)
  --ref-pages, --ref-max-running, --ref-max-waiting, --ref-ingress
                  sizes of the reference pool, the scheduler and the driver's
                  ingress (defaults 256, 4, 64, 64)
  ids             write the first N token ids of the first --max-bytes bytes
                  of FILE (cut back to a whole character) as little-endian u32,
                  through the tokenizer in DIR with no chat template. Refuses
                  a file that yields fewer ids. Prints the digests of the
                  text, the ids and the compiled tokenizer.
  d2 verify       run the D-2 kernel, clock, ledger and hold on the committed
                  hex vectors FILE (scripts/verify/d2_vectors.txt). Prints one
                  PASS or FAIL per gate and one for the fixed-point replay.
                  Exits non-zero if FILE is missing, if its digest is not the
                  committed one, if any gate is over its bound, or if the
                  replay digest is not the committed one. Writes a receipt
                  (default evidence/d2-attention/<os>-<arch>/d2-verify.txt).
                  --replay PATH also writes the replay lines, to find where
                  two machines part.
  decisions       read a run directory's decision log (verified against its
                  manifest) and print one line per opening, queued and
                  admitted request (with its prefix hit), snapshot eviction,
                  spill, restore and finished request, in log order (stage
                  OFF's runner, scripts/bench/off_restore.sh, reads it).
  readout         read a run directory's regulator log (verified against its
                  manifest) and print each stream's holding governor after
                  every observation, one TSV row each. --ledger
                  RHO,DRIVE,THRESHOLD,OCTAVE,AMPLITUDE also feeds each
                  stream's amplitude ledger with the surprise its
                  observations retired and prints the ledgers and their
                  digest. The ledger has no defaults.
  relay           serve an API model through this server's HTTP edge (packet
                  RELAY-1). NO ENGINE RUNS IN THIS PROCESS: POST
                  /v1/chat/completions is forwarded to URL/chat/completions
                  with the model set to ID, and the upstream's status and
                  body are answered byte for byte, with its Content-Type,
                  Retry-After and Allow as the record holds them (a tab is a
                  space there), and no other header. A redirect, a 407, a 101 or a compressed body is
                  not passed on: the client is answered 502 with the code
                  upstream_not_passed, and the record holds the fault
                  not_passed with the upstream's status and the reason. A 401
                  of the upstream comes with the challenge
                  Bearer realm=\"upstream\".
                  Every exchange is written under --run-dir and chained before
                  the client is answered. Whole replies only: a body whose
                  stream is given and is not false or null is refused.
                  GET /v1/models lists
                  ID with --context-window (the positions the upstream takes,
                  stated by the operator; a harness opens no run without
                  one). --api-key-env names the environment variable that holds
                  the upstream's key; it is read once and written nowhere, and
                  with it the relay needs --principals and --auth-log, or
                  --unauthenticated-listen, on loopback too.
                  --timeout-seconds bounds one whole exchange (default 600).
                  An https URL needs a build
                  with the cargo feature upstream-tls; HTTPS_PROXY and
                  NO_PROXY are honoured. An exchange whose client leaves, or
                  that is still waiting when the server is stopped, ends
                  then: the upstream call is dropped and the exchange is
                  recorded as the fault client_gone or shutdown (a stopped
                  server answers 503). --replay DIR answers from an earlier
                  record instead, by the digest of the forwarded bytes, and
                  calls nothing. Every recorded outcome is answered again,
                  faults included (with the status the live server gave),
                  in the order recorded for the same bytes; past the end the
                  last one stands. A recorded client_gone has no answer to
                  give (the live client left with nothing), so that exchange
                  is held until this client leaves too or the server is
                  stopped. A request the record does not hold is a 404
                  replay_miss. The record's chain has no key and its head
                  stands beside it: a replay shows damage, not a record that
                  was written again whole. Only a sealed run proves the head.
  auth-issue      add one principal to FILE, which is made if nothing stands
                  there. --new-token draws a token and writes it to the new
                  file OUT, mode 0600, to be carried to who will use it and
                  then removed; it is never printed. --token takes the one in
                  the file IN instead (32 to 512 printable ASCII characters,
                  one line). FILE keeps its digest alone.
  auth-verify     check a decision log: every frame against its digest, the
                  chain, every verdict decided again under the policy the log
                  itself carries, and the last digest against --head or,
                  without it, FILE.head. Prints that policy, which is yours to
                  know again, or with --principals FILE holds it to the
                  principals of that file; then the count and the head.
                  After a crash there is no head:
                  --without-head checks the frames alone, says so, and cannot
                  see that the end is missing. FILE.head lies beside the log, so
                  whoever can rewrite one can rewrite both: to rule that out,
                  give the head the server printed. --served DIR holds the
                  log to the run record in DIR too: every request it served
                  names the decision that let it in, by number and digest, so
                  a log cut or rewritten before the last of them is refused;
                  prints how many requests of whom were served.
  relay-verify    check a relay record: every file against its digest in
                  relay.log, the chain, and relay.head. Prints the head.
  relay-report    what a relay record says about this server and the harness
                  that drove it, made from the verified record alone:
                  statuses, faults, finish reasons, tool calls and stated
                  usage; with --tokenizer-dir, how many of the recorded
                  requests this server's own text edge prepares or refuses
                  (and why), their prompt tokens and the prefix an earlier
                  request already held; with --recall-store, lane R read
                  against each reply (a counterfactual on text, not a served
                  run); with --harness-run, the om-loop run folder's requests
                  matched to the record by digest.
  relay-draft     what each recall store and the request's own text would
                  have drafted of the replies a relay record holds, exchange
                  by exchange, and the atom each accepted token came from (a
                  counterfactual on text: no model runs).
  recall-store    write a toroidal recall store (lane R) from id files, one
                  stream each, later files more recent; prints its digest.
                  --tokenizer-dir DIR adds that tokenizer's byte table, which
                  --recall-rule scope needs. Refuses an existing --out FILE.
                  --atoms DIR (in place of id files) reads the text atoms
                  om-loop mind export wrote, each checked against its digest
                  and read through the --tokenizer-dir tokenizer, one stream
                  per atom in the export's order (packet CIRC-2).
  verify-run      check a run directory with om_drive::verify_run: the manifest
                  against HEX, each log against its head, and a replay of the
                  inputs on a fresh engine built from the --model folder: the
                  reference one unless --engine mlx is given. The run must
                  have been made on this machine with this engine build: what
                  it was attached as is computed again and must be equal.
                  Lane R reports recall_pass and recall_source rows for
                  verified drafts, including leave-one-stream-out evidence.
                  --unclosed, in place of --manifest-digest: a run that did
                  not close (no manifest.bin: it stopped on a fault or was
                  killed) is checked up to its last whole checkpoint; prints
                  the checkpoint's digest, the bytes past it and the fault
  intel           identify this machine, print what AtomaIntelligence resolves
                  for it and the hole behind everything it cannot resolve yet
  intel --model   read the checkpoint in DIR (config.json and the safetensors
                  headers; no weights are loaded) and print the model as read
                  and the activation resolved for it on this machine. Nothing
                  is assumed: without --purpose and --context the activation
                  is not resolved, and verifying needs the two byte figures. A
                  serving plan takes the server's own values for the flags
                  not given. Capacity probes rerun the planner at nearby
                  context lengths and widths. Each line gives flags to try.
                  They never change the activation or measure throughput.
                  BYTES is a whole number, or one followed by MiB or GiB";

/// Who may ask, and how it travels: the same flags on serve and on relay
/// (packets SEC-1, HARDEN-1 and XPORT-3).
#[derive(Debug, Default, PartialEq, Eq)]
struct AuthArgs {
    /// The file that names who may sign in (packet GATE).
    principals: Option<PathBuf>,
    log: Option<PathBuf>,
    unauthenticated_listen: bool,
    /// The host names, beside addresses and localhost, requests may be sent
    /// to (packet HARDEN-1).
    hosts: HostPolicy,
    tls: TlsArgs,
}

/// How what is asked and answered travels (packet XPORT-3).
#[derive(Debug, Default, PartialEq, Eq)]
struct TlsArgs {
    cert: Option<PathBuf>,
    key: Option<PathBuf>,
    /// `--clear-text-listen`: clear text where other machines reach it.
    clear_text: bool,
}

impl TlsArgs {
    fn checked(&self) -> Result<(), String> {
        let given = (self.cert.is_some(), self.key.is_some());
        if given.0 != given.1 {
            return Err("--tls-cert and --tls-key go together: one was given".into());
        }
        if given.0 && self.clear_text {
            return Err(
                "--clear-text-listen and --tls-cert were both given: a listener \
                        speaks one of them; one only"
                    .into(),
            );
        }
        Ok(())
    }

    /// Reads the two files, where they are named, and says on stderr whose
    /// certificate it is.
    fn open(&self) -> Result<Option<Arc<TlsEdge>>, String> {
        let (Some(cert), Some(key)) = (&self.cert, &self.key) else {
            return Ok(None);
        };
        let tls = TlsEdge::load(cert, key).map_err(|e| e.to_string())?;
        eprintln!(
            "om-server: tls: 1.3 only; certificate sha256 {} from {}",
            tls.certificate(),
            cert.display()
        );
        Ok(Some(Arc::new(tls)))
    }
}

impl AuthArgs {
    /// Takes `flag`, and its value from `args`, if it is one of them.
    fn take(
        &mut self,
        flag: &str,
        args: &mut impl Iterator<Item = String>,
    ) -> Result<bool, String> {
        match flag {
            "--principals" => {
                let v = args.next().ok_or("--principals needs a file")?;
                self.principals = Some(PathBuf::from(v));
            }
            "--auth-log" => {
                let v = args.next().ok_or("--auth-log needs a file")?;
                self.log = Some(PathBuf::from(v));
            }
            "--unauthenticated-listen" => self.unauthenticated_listen = true,
            "--tls-cert" => {
                let v = args.next().ok_or("--tls-cert needs a file")?;
                self.tls.cert = Some(PathBuf::from(v));
            }
            "--tls-key" => {
                let v = args.next().ok_or("--tls-key needs a file")?;
                self.tls.key = Some(PathBuf::from(v));
            }
            "--clear-text-listen" => self.tls.clear_text = true,
            "--allow-host" => {
                let v = args.next().ok_or("--allow-host needs a host name")?;
                self.hosts
                    .allow(&v)
                    .map_err(|why| format!("--allow-host {v}: {why}"))?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The flags read together, and with the run directory beside them.
    fn checked(self, run_dir: Option<&Path>) -> Result<AuthArgs, String> {
        self.tls.checked()?;
        if self.principals.is_some() && self.log.is_none() {
            return Err(
                "--principals needs --auth-log FILE: no decision is made without a record".into(),
            );
        }
        if self.principals.is_some() && self.unauthenticated_listen {
            return Err(
                "--unauthenticated-listen and --principals were both given: one serves \
                 everyone, the other does not; one only"
                    .into(),
            );
        }
        if let (Some(log), Some(run_dir)) = (&self.log, run_dir) {
            // Absolute, so that no spelling tells two names apart (`..` and
            // links are not resolved). Where that fails, as written.
            let placed = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
            if placed(log).starts_with(placed(run_dir)) {
                return Err(format!(
                    "--auth-log {}: inside --run-dir {}; the run record's directory holds only the record",
                    log.display(),
                    run_dir.display()
                ));
            }
        }
        Ok(self)
    }

    /// Opens the gate the flags ask for and says on stderr what it is. The
    /// log is named as the gate keeps it, not as the flag gave it (fourth
    /// review, finding S4-5): for `--auth-log FILE/` the gate writes `FILE`
    /// and `FILE.head`, and the line said `FILE/`.
    fn open(&self) -> Result<Option<Arc<Gate>>, String> {
        let Some(log) = &self.log else {
            eprintln!("om-server: auth: open");
            return Ok(None);
        };
        let gate = match &self.principals {
            None => auth::open_to_all(log),
            Some(file) => Principals::read(file).and_then(|p| Gate::open(&p, log)),
        }
        .map_err(|e| e.to_string())?;
        eprintln!(
            "om-server: auth: {} policy {:.16} log -> {}",
            policy_words(gate.policy()),
            gate.policy_digest().to_string(),
            gate.path().display()
        );
        Ok(Some(Arc::new(gate)))
    }
}

/// Who a policy knows, in a word or two.
fn policy_words(policy: &Policy) -> String {
    match policy.principals().len() {
        0 => "open".into(),
        1 => "1 principal".into(),
        n => format!("{n} principals"),
    }
}

/// The value of a flag that names an environment variable. What was given is
/// not printed: it may be the secret itself.
fn env_name(flag: &str, value: Option<String>) -> Result<String, String> {
    let v = value.ok_or(format!("{flag} needs the NAME of an environment variable"))?;
    let name_ok = v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && v.bytes().next().is_some_and(|b| !b.is_ascii_digit());
    if !name_ok {
        return Err(format!(
            "{flag}: need the NAME of an environment variable (letters, digits, _), never the \
             key itself; the value given is not printed"
        ));
    }
    Ok(v)
}

/// What is said of an argument the parser does not know. `--flag=value` is no
/// form it takes, and the value may be a secret given to a flag that names one;
/// so may an argument that is no flag, when the flag before it was forgotten.
fn flag_of(arg: &str) -> &str {
    if !arg.starts_with('-') {
        return "(not shown: it is no flag, and no flag before it takes a value)";
    }
    arg.split('=').next().unwrap_or(arg)
}

/// An address other machines can reach is served only with a token and over
/// TLS, or without either by a named choice.
fn check_listen(listen: SocketAddr, auth: &AuthArgs) -> Result<(), String> {
    if listen.ip().is_loopback() {
        return Ok(());
    }
    if auth.principals.is_none() && !auth.unauthenticated_listen {
        return Err(format!(
            "--listen {listen}: not a loopback address, and no token is asked for. Whoever reaches \
             it could run the engine, or on a relay spend the upstream key, and read GET \
             /v1/engine. Give --principals FILE with --auth-log FILE, or say \
             --unauthenticated-listen"
        ));
    }
    if auth.tls.cert.is_none() && !auth.tls.clear_text {
        return Err(format!(
            "--listen {listen}: not a loopback address, and it would speak clear text. Whoever is \
             on the way could read every prompt, answer and token, and change them. Give \
             --tls-cert FILE and --tls-key FILE, or say --clear-text-listen (for a proxy in front \
             that ends TLS, on a network you trust)"
        ));
    }
    Ok(())
}

/// A relay that holds the upstream's key asks for a token on loopback too,
/// or says by name that it does not (packet HARDEN-1, gap G6). Every program
/// of this machine reaches a loopback listener, and the commands of an
/// agent's run do since its jail has the internet open (2026-12-24): what
/// they post spends the operator's key and adds exchanges that no transcript
/// of a run holds. A relay with no key of its own and a replay stay as they
/// were. That is not the same as spending nothing: where the way to the
/// upstream is a proxy that signs what it passes on, a relay with no key
/// spends the proxy's, and this check does not see it.
fn check_key_holder(holds_key: bool, auth: &AuthArgs) -> Result<(), String> {
    if !holds_key || auth.principals.is_some() || auth.unauthenticated_listen {
        return Ok(());
    }
    Err(
        "relay: --api-key-env gives it the upstream's key and no token is asked for, so any \
         program on this machine, an agent's command included, could spend the key. Give \
         --principals FILE with --auth-log FILE (om-loop shows its token with its own \
         --api-key-env NAME), or say --unauthenticated-listen"
            .into(),
    )
}

/// What `om-server relay` was asked for, before anything is opened.
#[derive(Debug, PartialEq, Eq)]
struct RelayArgs {
    listen: SocketAddr,
    auth: AuthArgs,
    edge_threads: EdgeThreads,
    source: RelaySource,
    model: String,
    context_window: u32,
    run_dir: PathBuf,
}

#[derive(Debug, PartialEq, Eq)]
enum RelaySource {
    Live {
        url: UpstreamUrl,
        /// The NAME of the environment variable that holds the bearer token.
        api_key_env: Option<String>,
        timeout_seconds: u32,
    },
    Replay(PathBuf),
}

/// The relay's limit on one whole exchange when `--timeout-seconds` is not
/// given. A choice, not a measurement: long enough for a hosted model's
/// longest whole reply, short enough that a dead upstream ends the turn.
const RELAY_DEFAULT_TIMEOUT_SECONDS: u32 = 600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeThreads {
    Auto,
    Fixed(u32),
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    /// `intel`, and with `--model` the checkpoint to plan for.
    Intel(Option<intel::ModelRequest>),
    Serve {
        listen: SocketAddr,
        auth: AuthArgs,
        edge_threads: EdgeThreads,
        tokenizer_dir: Option<PathBuf>,
        engine: Option<EngineArgs>,
    },
    /// `verify-run`: check a run record written by a server with an engine.
    VerifyRun {
        engine: EngineName,
        run_dir: PathBuf,
        /// `None` with `--unclosed`: the run is checked up to its last
        /// checkpoint (packet WAL-1).
        manifest_digest: Option<[u8; 32]>,
        model: PathBuf,
        /// The draft lane the run was served with (`--draft`).
        draft: Option<DraftLane>,
        /// The step program the run was served with (`--step-program`).
        step_program: StepProgram,
        /// The math the run was served with (`--math`).
        math: Math,
        /// The recurrent kernel the run was served with (`--recurrence`);
        /// `None` is the one its record states.
        recurrence: Option<Recurrence>,
    },
    /// `ids`: token ids of the head of a text file, for a measurement input.
    Ids {
        tokenizer_dir: PathBuf,
        text: PathBuf,
        max_bytes: usize,
        count: usize,
        out: PathBuf,
    },
    /// `tap`: hidden-state atoms from a local checkpoint (packet DIST-5).
    Tap(TapArgs),
    /// `recall-store`: a toroidal recall store from token-id files (lane R).
    RecallStore {
        out: PathBuf,
        inputs: Vec<PathBuf>,
        /// With `--tokenizer-dir`: the store carries this tokenizer's byte
        /// table, which turns on `--recall-rule scope`.
        tokenizer_dir: Option<PathBuf>,
        /// `--atoms DIR` (packet CIRC-2): the text atoms `om-loop mind
        /// export` wrote, read through the served tokenizer, one stream each.
        atoms: Option<PathBuf>,
    },
    /// `relay-draft`: recorded replies read against recall stores.
    RelayDraft {
        record: PathBuf,
        tokenizer_dir: PathBuf,
        stores: Vec<(String, PathBuf)>,
    },
    /// `relay`: an API model behind the edge, every exchange recorded.
    Relay(RelayArgs),
    /// `auth-issue`: one more principal in a file of them.
    AuthIssue {
        file: PathBuf,
        role: Role,
        name: String,
        token: TokenAt,
    },
    /// `auth-verify`: check a decision log of a gate.
    AuthVerify {
        log: PathBuf,
        principals: Option<PathBuf>,
        head: Head,
        /// The run record whose requests the log let in.
        served: Option<PathBuf>,
    },
    /// `relay-verify`: check a relay record.
    RelayVerify {
        run_dir: PathBuf,
    },
    /// `relay-load RECORD` and the flags of a server with an engine and a
    /// tokenizer (packet SYS-1): serve the record's exchanges with their
    /// replies forced, print what was served, close the run record.
    RelayLoad {
        record: PathBuf,
        serve: Box<Command>,
    },
    /// `relay-report`: what a relay record says about server and harness.
    RelayReport {
        run_dir: PathBuf,
        tokenizer_dir: Option<PathBuf>,
        /// The store file and the rule lane R is read with.
        recall: Option<(PathBuf, om_torus::recall_store::Rule)>,
        harness_run: Option<PathBuf>,
    },
    /// `readout`: what a run's regulator log determines without recording
    /// it: each stream's holding governor after every observation and, with
    /// `--ledger`, each stream's amplitude ledger fed by the surprise retired.
    Readout {
        run_dir: PathBuf,
        ledger: Option<om_drive::ledger::LedgerParams>,
    },
    /// `decisions`: the snapshot and request lines of a run's decision log.
    Decisions {
        run_dir: PathBuf,
    },
    /// `d2 verify`: the four D-2 modules against the check script's vectors.
    D2Verify {
        vectors: PathBuf,
        receipt: Option<PathBuf>,
        replay: Option<PathBuf>,
    },
}

/// The engines `--engine` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngineName {
    Reference,
    Mlx,
}

impl EngineName {
    const fn name(self) -> &'static str {
        match self {
            EngineName::Reference => "reference",
            EngineName::Mlx => "mlx",
        }
    }

    fn parse(v: &str) -> Result<EngineName, String> {
        match v {
            "reference" => Ok(EngineName::Reference),
            "mlx" => Ok(EngineName::Mlx),
            _ => Err(format!(
                "--engine {v}: need mlx (real weights, only a checkpoint with a passing PR-MLX-3 row) or reference (the CPU reference executor, which loads no weights); no other engine exists"
            )),
        }
    }
}

/// `--engine` and what goes with it.
#[derive(Debug, PartialEq, Eq)]
struct EngineArgs {
    model: PathBuf,
    run_dir: PathBuf,
    config: EngineConfig,
}

#[derive(Debug, PartialEq, Eq)]
enum EngineConfig {
    Reference(ReferenceConfig),
    Mlx(MlxConfig),
}

/// `--draft off|lookup|recall|counted`, `--draft-len N`, `--recall-store FILE`,
/// `--recall-rule R`, `--draft-pools N=C,...` and `--draft-prices
/// N=C,...,after=C`, read in any order and joined once every argument is read.
#[derive(Default)]
struct DraftFlags {
    lane: Option<&'static str>,
    len: Option<u8>,
    store: Option<PathBuf>,
    rule: Option<String>,
    efe_beta: Option<om_ir::q32::Q32_31>,
    pools: Option<Vec<Price>>,
    prices: Option<CountedLane>,
}

/// The bytes of a regular file that may honestly be large (a store, an id
/// file, a decision log): a pipe or a device is refused.
fn read_any(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    om_server::read_regular(path, u64::MAX)
}

/// The text of a regular file no honest one of which is large.
fn read_small(path: &std::path::Path) -> std::io::Result<String> {
    let bytes = om_server::read_regular(path, om_server::MAX_RECORD_BYTES)?;
    String::from_utf8(bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Lane R's read rule when `--recall-rule` is not given: the rule with the
/// best HOME tokens per step in `evidence/review/toroidal-recall-r22.txt`
/// part 6, chosen on HOME only as part 4 fixed before the measurement.
const RECALL_DEFAULT_RULE: om_torus::recall_store::Rule = om_torus::recall_store::Rule::Freq;

impl DraftFlags {
    fn draft(&mut self, v: &str) -> Result<(), String> {
        let lanes = ["off", "lookup", "recall", "counted"];
        let Some(lane) = lanes.into_iter().find(|l| *l == v) else {
            return Err(format!(
                "--draft {v}: need off, lookup, recall or counted; no other draft lane exists"
            ));
        };
        if let Some(old) = self.lane.filter(|o| *o != lane) {
            return Err(format!(
                "--draft {v}: --draft {old} was given; one lane only"
            ));
        }
        self.lane = Some(lane);
        Ok(())
    }

    fn store(&mut self, v: &str) {
        self.store = Some(PathBuf::from(v));
    }

    fn rule(&mut self, v: &str) {
        self.rule = Some(v.to_string());
    }

    /// `--efe-beta B`: a decimal, not negative, finite, below `1e9`, converted
    /// once to Q32.31 by rounding `B·2^31` half away from zero.
    fn efe_beta(&mut self, v: &str) -> Result<(), String> {
        let b = v
            .parse::<f64>()
            .ok()
            .filter(|b| b.is_finite() && *b >= 0.0 && *b < 1.0e9)
            .ok_or_else(|| format!("--efe-beta {v}: need a decimal from 0 to below 1e9"))?;
        self.efe_beta = Some(om_ir::q32::Q32_31((b * 2_147_483_648.0).round() as i64));
        Ok(())
    }

    /// `--draft-pools N=C,...`; om-drive checks the lengths and prices.
    fn pools(&mut self, v: &str) -> Result<(), String> {
        self.pools = Some(om_drive::parse_prices(v).ok_or_else(|| {
            format!("--draft-pools {v}: need lengths and their prices in hundredths of a plain step, as 3=216,1=163")
        })?);
        Ok(())
    }

    /// `--draft-prices N=C,...,after=C`; om-drive checks the lengths and
    /// prices.
    fn prices(&mut self, v: &str) -> Result<(), String> {
        let lane = v.parse().map_err(|e| format!("--draft-prices {v}: {e}"))?;
        self.prices = Some(lane);
        Ok(())
    }

    fn len(&mut self, v: &str) -> Result<(), String> {
        let n = v
            .parse::<u8>()
            .map_err(|_| format!("--draft-len {v}: need a count from 1 to {MAX_DRAFTS}"))?;
        self.len = Some(n);
        Ok(())
    }

    /// The lane, checked by om-drive's own rule; `None` when `--draft` was
    /// not given.
    fn lane(self) -> Result<Option<DraftLane>, String> {
        for (flag, given) in [
            ("--recall-store", self.store.is_some()),
            ("--recall-rule", self.rule.is_some()),
            ("--draft-pools", self.pools.is_some()),
        ] {
            if given && self.lane != Some("recall") {
                return Err(format!("{flag} belongs to --draft recall"));
            }
        }
        if self.prices.is_some() && self.lane != Some("counted") {
            return Err("--draft-prices belongs to --draft counted".into());
        }
        let none = matches!(self.lane, None | Some("off"));
        if none && self.efe_beta.is_some() {
            return Err("--efe-beta belongs to --draft lookup or --draft recall".into());
        }
        let length = self
            .len
            .map_or(DraftLength::MatchLength, DraftLength::Fixed);
        let lane = match (self.lane, self.len) {
            (None | Some("off"), None) => return Ok(None),
            (None | Some("off"), Some(n)) => {
                return Err(format!(
                    "--draft-len {n} belongs to --draft lookup or --draft recall"
                ))
            }
            (Some("recall"), _) => {
                let path = self
                    .store
                    .ok_or("--draft recall needs --recall-store FILE (a store written by om-server recall-store)")?;
                let rule = match self.rule.as_deref() {
                    None => RECALL_DEFAULT_RULE,
                    Some(r) => om_torus::recall_store::Rule::parse(r).ok_or_else(|| {
                        format!("--recall-rule {r}: need recent, freq, torus, flat or scope")
                    })?,
                };
                let bytes = read_any(&path)
                    .map_err(|e| format!("--recall-store {}: {e}", path.display()))?;
                let store = om_torus::recall_store::Store::decode(&bytes)
                    .map_err(|e| format!("--recall-store {}: {e}", path.display()))?;
                if rule == om_torus::recall_store::Rule::Scope && store.pieces().is_none() {
                    return Err(format!(
                        "--recall-rule scope: --recall-store {} has no byte table; write it with om-server recall-store --tokenizer-dir DIR",
                        path.display()
                    ));
                }
                DraftLane {
                    length,
                    source: om_drive::DraftSource::Recall(om_drive::RecallLane {
                        store: Arc::new(store),
                        rule,
                        pools: self.pools,
                    }),
                    efe_beta: self.efe_beta,
                }
            }
            (Some("counted"), _) => DraftLane {
                length,
                source: self.prices.map_or(
                    om_drive::DraftSource::CountedAtOpen(None),
                    om_drive::DraftSource::Counted,
                ),
                efe_beta: self.efe_beta,
            },
            (Some(_), _) => DraftLane {
                length,
                source: om_drive::DraftSource::Session,
                efe_beta: self.efe_beta,
            },
        };
        lane.check().map_err(|e| e.to_string())?;
        Ok(Some(lane))
    }
}

/// Refuses a scope store whose byte table is not the tokenizer's in `dir`
/// ([`TextEdge::check_table`]).
fn scope_table_matches(
    store: &om_torus::recall_store::Store,
    dir: &std::path::Path,
) -> Result<(), String> {
    TextEdge::load(dir)
        .map_err(|e| format!("--tokenizer-dir {}: {e}", dir.display()))?
        .check_table(store.pieces(), dir)
}

/// A count of at least 1.
fn parse_count(flag: &str, v: &str) -> Result<u32, String> {
    match v.parse::<u32>() {
        Ok(n) if n >= 1 => Ok(n),
        _ => Err(format!("{flag} {v}: need a count >= 1")),
    }
}

/// The directory a flag of the serving command names. An empty value is
/// refused here, by the flag's name (fourth review, finding S4-4). It names
/// no directory, and every name begins with the empty name
/// ([`Path::starts_with`]), so it was refused further on as a folder that
/// sits inside another, which is not what is wrong with it. `holds` says
/// what the directory is for.
fn named_dir(flag: &str, value: String, holds: &str) -> Result<PathBuf, String> {
    if value.is_empty() {
        return Err(format!(
            "{flag}: its value is empty; name the directory {holds}"
        ));
    }
    Ok(PathBuf::from(value))
}

/// Packet SSD-ON: where a run with prefix reuse keeps its restore points
/// when nobody said: beside the run directory, under its name with `.restore`
/// after it.
fn restore_beside(run_dir: &Path) -> Result<PathBuf, String> {
    // By parts, so that `r/` gives `r.restore` and not `r/.restore`.
    let whole: PathBuf = run_dir.components().collect();
    if whole.file_name().is_none() {
        return Err(format!(
            "--run-dir {}: it has no name to put the restore points beside; name it another way, \
             or say --restore-points DIR or off",
            run_dir.display()
        ));
    }
    let mut dir = whole.into_os_string();
    dir.push(".restore");
    Ok(dir.into())
}

/// Holds the run directory and the folder of restore points apart: neither
/// is the other, and neither sits inside the other. The run record is
/// written once into its own directory, and restore points live beside it.
/// With the run directory inside the folder of restore points (third
/// review, finding R3-6) the start made that folder as a directory above
/// the run directory, open at the umask, closed it a moment later and said
/// that it had stood open, and the run directory then stood among the
/// restore points.
///
/// Fourth review, finding S4-4. The two names were compared as written, so
/// another spelling passed: `p/run` under `./p`, or a relative name under
/// the same directory given absolute. Each name is made absolute (a
/// relative one is joined to the current directory, `current`) before the
/// two are compared, part by part: a `.` after the first part and a doubled
/// or trailing separator are no parts and never told two names apart. A `..`
/// part and a link are not resolved: only the file system can, and the
/// start holds both folders to the rule for private folders whatever they
/// are called. A relative name is refused when the current directory
/// cannot be read, because nothing says where it is. The refusals print the
/// names as they were given.
fn folders_apart(
    run_dir: &Path,
    points: &Path,
    current: std::io::Result<PathBuf>,
) -> Result<(), String> {
    let placed = |flag: &str, name: &Path| -> Result<PathBuf, String> {
        if name.is_absolute() {
            return Ok(name.components().collect());
        }
        match &current {
            Ok(at) => Ok(at.join(name).components().collect()),
            Err(e) => Err(format!(
                "{flag} {}: a relative name, and the current directory cannot be read ({e}), so \
                 it cannot be told whether one folder is inside the other; give an absolute name",
                name.display()
            )),
        }
    };
    let (run, kept) = (
        placed("--run-dir", run_dir)?,
        placed("--restore-points", points)?,
    );
    if kept.starts_with(&run) {
        return Err(format!(
            "--restore-points {}: inside --run-dir {}; the run record's directory holds only the record",
            points.display(),
            run_dir.display()
        ));
    }
    if run.starts_with(&kept) {
        return Err(format!(
            "--run-dir {}: inside --restore-points {}; the folder of restore points holds only restore points",
            run_dir.display(),
            points.display()
        ));
    }
    Ok(())
}

/// What `--sched-policy` accepts (packet SC-7).
const SCHED_POLICY_NEEDS: &str =
    "need fcfs-lazy-lru (the default), fcfs-reuse, fcfs-lane or fcfs-lane+width";

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut listen: SocketAddr = "127.0.0.1:4800".parse().expect("default address parses");
    let mut auth = AuthArgs::default();
    let mut edge_threads = EdgeThreads::Auto;
    let mut tokenizer_dir = None;
    let mut engine = None;
    let mut model: Option<PathBuf> = None;
    let mut run_dir: Option<PathBuf> = None;
    let mut restore_named = false;
    let mut config = ReferenceConfig::default();
    let mut mlx_config = MlxConfig::default();
    let mut draft = DraftFlags::default();
    // The engine flags given and the one engine each belongs to (`None`:
    // either), so that a flag that would do nothing is refused by name.
    let mut engine_flags: Vec<(&'static str, Option<EngineName>)> = Vec::new();
    let mut args = args.into_iter().peekable();
    if args.peek().map(String::as_str) == Some("intel") {
        args.next();
        return parse_intel(args).map(Command::Intel);
    }
    if args.peek().map(String::as_str) == Some("verify-run") {
        args.next();
        return parse_verify_run(args);
    }
    if args.peek().map(String::as_str) == Some("ids") {
        args.next();
        return parse_ids(args);
    }
    if args.peek().map(String::as_str) == Some("tap") {
        args.next();
        return parse_tap(args);
    }
    if args.peek().map(String::as_str) == Some("d2") {
        args.next();
        return parse_d2(args);
    }
    if args.peek().map(String::as_str) == Some("recall-store") {
        args.next();
        return parse_recall_store(args);
    }
    if args.peek().map(String::as_str) == Some("relay-draft") {
        args.next();
        return parse_relay_draft(args);
    }
    if args.peek().map(String::as_str) == Some("readout") {
        args.next();
        return parse_readout(args);
    }
    if args.peek().map(String::as_str) == Some("decisions") {
        args.next();
        let (mut run_dir, mut args) = (None, args);
        while let Some(a) = args.next() {
            match a.as_str() {
                "--run-dir" => {
                    run_dir = Some(PathBuf::from(
                        args.next().ok_or("--run-dir needs a directory")?,
                    ))
                }
                other => return Err(format!("decisions: unknown argument {other}")),
            }
        }
        return Ok(Command::Decisions {
            run_dir: run_dir.ok_or("decisions needs --run-dir DIR")?,
        });
    }
    if args.peek().map(String::as_str) == Some("relay") {
        args.next();
        return parse_relay(args);
    }
    if args.peek().map(String::as_str) == Some("auth-issue") {
        args.next();
        return parse_auth_issue(args);
    }
    if args.peek().map(String::as_str) == Some("auth-verify") {
        args.next();
        return parse_auth_verify(args);
    }
    if args.peek().map(String::as_str) == Some("relay-verify") {
        args.next();
        return parse_relay_verify(args);
    }
    if args.peek().map(String::as_str) == Some("relay-report") {
        args.next();
        return parse_relay_report(args);
    }
    if args.peek().map(String::as_str) == Some("relay-load") {
        args.next();
        let mut rest: Vec<String> = args.collect();
        match rest.first() {
            None => return Err("relay-load needs the relay record's directory".into()),
            // Refused before it is taken for the record: that name is printed
            // later, and a flag may have a secret glued to it.
            Some(first) if first.starts_with('-') => {
                return Err(format!(
                    "relay-load needs the relay record's directory first, not {}",
                    flag_of(first)
                ))
            }
            Some(_) => {}
        }
        let record = rest.remove(0);
        let serve = parse_args(rest)?;
        match &serve {
            // Nothing listens, so a flag on who may ask would change nothing:
            // refused, not taken and dropped.
            Command::Serve { auth, .. } if *auth != AuthArgs::default() => {
                return Err(
                    "relay-load listens on nothing, so --principals, --auth-log, \
                            --unauthenticated-listen, --tls-cert, --tls-key, \
                            --clear-text-listen and --allow-host have no place on it"
                        .into(),
                )
            }
            Command::Serve {
                tokenizer_dir: Some(_),
                engine: Some(_),
                ..
            } => {}
            _ => {
                return Err(
                    "relay-load needs an engine (--engine, --model, --run-dir) and --tokenizer-dir"
                        .into(),
                )
            }
        }
        return Ok(Command::RelayLoad {
            record: PathBuf::from(record),
            serve: Box::new(serve),
        });
    }
    while let Some(a) = args.next() {
        match a.as_str() {
            "--listen" => {
                let v = args.next().ok_or("--listen needs ADDR:PORT")?;
                listen = v.parse().map_err(|e| format!("--listen {v}: {e}"))?;
            }
            "--edge-threads" => {
                let v = args.next().ok_or("--edge-threads needs auto or a count")?;
                edge_threads = parse_edge_threads(&v)?;
            }
            "--tokenizer-dir" => {
                let v = args.next().ok_or("--tokenizer-dir needs a directory")?;
                tokenizer_dir = Some(PathBuf::from(v));
            }
            "--engine" => {
                let v = args.next().ok_or("--engine needs mlx or reference")?;
                engine = Some(EngineName::parse(&v)?);
            }
            "--model" => {
                let v = args.next().ok_or("--model needs a checkpoint directory")?;
                model = Some(PathBuf::from(v));
                engine_flags.push(("--model", None));
            }
            "--run-dir" => {
                let v = args.next().ok_or("--run-dir needs a directory")?;
                run_dir = Some(named_dir(
                    "--run-dir",
                    v,
                    "the run record is written into, new or empty",
                )?);
                engine_flags.push(("--run-dir", None));
            }
            "--regulator" => {
                let v = args.next().ok_or("--regulator needs shadow or off")?;
                let choice = match v.as_str() {
                    "shadow" => RegulatorChoice::Shadow,
                    "off" => RegulatorChoice::Off,
                    "acting" => return Err(
                        "--regulator acting: the server does not offer acting; need shadow or off"
                            .into(),
                    ),
                    _ => return Err(format!("--regulator {v}: need shadow or off")),
                };
                config.regulator = choice;
                mlx_config.regulator = choice;
                engine_flags.push(("--regulator", None));
            }
            "--ref-pages" => {
                let v = args.next().ok_or("--ref-pages needs a count")?;
                config.pages = parse_count("--ref-pages", &v)?;
                engine_flags.push(("--ref-pages", Some(EngineName::Reference)));
            }
            "--ref-max-running" => {
                let v = args.next().ok_or("--ref-max-running needs a count")?;
                config.max_running = parse_count("--ref-max-running", &v)?;
                engine_flags.push(("--ref-max-running", Some(EngineName::Reference)));
            }
            "--ref-max-waiting" => {
                let v = args.next().ok_or("--ref-max-waiting needs a count")?;
                config.max_waiting = parse_count("--ref-max-waiting", &v)?;
                engine_flags.push(("--ref-max-waiting", Some(EngineName::Reference)));
            }
            "--ref-ingress" => {
                let v = args.next().ok_or("--ref-ingress needs a count")?;
                config.ingress = parse_count("--ref-ingress", &v)? as usize;
                engine_flags.push(("--ref-ingress", Some(EngineName::Reference)));
            }
            "--context" => {
                let v = args.next().ok_or("--context needs a token count")?;
                mlx_config.context_tokens = parse_count("--context", &v)?;
                engine_flags.push(("--context", Some(EngineName::Mlx)));
            }
            "--gpu-throughput" => {
                mlx_config.gpu_throughput = true;
                engine_flags.push(("--gpu-throughput", Some(EngineName::Mlx)));
            }
            "--max-running" => {
                let v = args.next().ok_or("--max-running needs a count")?;
                mlx_config.max_running = Some(parse_count("--max-running", &v)?);
                engine_flags.push(("--max-running", Some(EngineName::Mlx)));
            }
            "--max-waiting" => {
                let v = args.next().ok_or("--max-waiting needs a count")?;
                mlx_config.max_waiting = parse_count("--max-waiting", &v)?;
                engine_flags.push(("--max-waiting", Some(EngineName::Mlx)));
            }
            "--device-budget" => {
                let v = args.next().ok_or("--device-budget needs a byte count")?;
                mlx_config.device_budget_bytes = Some(parse_bytes("--device-budget", &v)?);
                engine_flags.push(("--device-budget", Some(EngineName::Mlx)));
            }
            "--working-reserve" => {
                let v = args.next().ok_or("--working-reserve needs a byte count")?;
                mlx_config.working_reserve_bytes = parse_bytes("--working-reserve", &v)?;
                engine_flags.push(("--working-reserve", Some(EngineName::Mlx)));
            }
            "--overlap" => {
                mlx_config.overlap = match args.next().ok_or("--overlap needs on or off")?.as_str()
                {
                    "on" => true,
                    "off" => false,
                    v => return Err(format!("--overlap {v}: need on or off")),
                };
                engine_flags.push(("--overlap", Some(EngineName::Mlx)));
            }
            "--step-program" => {
                mlx_config.step_program = mlx::parse_step_program(
                    &args
                        .next()
                        .ok_or("--step-program needs off, compiled or fused")?,
                )?;
                engine_flags.push(("--step-program", Some(EngineName::Mlx)));
            }
            "--math" => {
                mlx_config.math = mlx::parse_math(
                    &args
                        .next()
                        .ok_or("--math needs library, pinned, exact or fixed")?,
                )?;
                engine_flags.push(("--math", Some(EngineName::Mlx)));
            }
            "--recurrence" => {
                mlx_config.recurrence = Some(mlx::parse_recurrence(
                    &args
                        .next()
                        .ok_or("--recurrence needs library or one-token")?,
                )?);
                engine_flags.push(("--recurrence", Some(EngineName::Mlx)));
            }
            "--step-profile" => {
                mlx_config.step_profile = true;
                engine_flags.push(("--step-profile", Some(EngineName::Mlx)));
            }
            "--state-residency" => {
                mlx_config.state_residency = match args
                    .next()
                    .ok_or("--state-residency needs on or off")?
                    .as_str()
                {
                    "on" => true,
                    "off" => false,
                    v => return Err(format!("--state-residency {v}: need on or off")),
                };
                engine_flags.push(("--state-residency", Some(EngineName::Mlx)));
            }
            "--pipeline-depth" => {
                let v = args.next().ok_or("--pipeline-depth needs 1 or 2")?;
                let n = match v.as_str() {
                    "1" => 1,
                    "2" => 2,
                    _ => return Err(format!("--pipeline-depth {v}: need 1 or 2")),
                };
                config.pipeline_depth = n;
                mlx_config.pipeline_depth = n;
                engine_flags.push(("--pipeline-depth", None));
            }
            "--sched-policy" => {
                let v = args.next().ok_or(SCHED_POLICY_NEEDS)?;
                let p = om_drive::SchedPolicy::from_name(&v)
                    .ok_or_else(|| format!("--sched-policy {v}: {SCHED_POLICY_NEEDS}"))?;
                config.sched_policy = p;
                mlx_config.sched_policy = p;
                engine_flags.push(("--sched-policy", None));
            }
            "--width-costs" => {
                let v = PathBuf::from(args.next().ok_or("--width-costs needs a file")?);
                config.width_costs = Some(v.clone());
                mlx_config.width_costs = Some(v);
                engine_flags.push(("--width-costs", None));
            }
            "--step-cost" => {
                let v = args.next().ok_or("--step-cost needs reported")?;
                match v.as_str() {
                    "reported" => {}
                    "table" => return Err(
                        "--step-cost table: a stated cost table is a simulation input (om-drive StepCost::Table), not served; need reported"
                            .into(),
                    ),
                    _ => return Err(format!("--step-cost {v}: need reported")),
                }
                engine_flags.push(("--step-cost", None));
            }
            "--prefix" => {
                let v = args.next().ok_or("--prefix needs off, pages or dag")?;
                let choice = PrefixChoice::parse(&v)?;
                config.prefix = choice;
                mlx_config.prefix = choice;
                engine_flags.push(("--prefix", None));
            }
            "--piece-tokens" => {
                let v = args
                    .next()
                    .ok_or("--piece-tokens needs page or a token count")?;
                mlx_config.piece = Some(if v == "page" {
                    mlx::PieceChoice::Page
                } else {
                    mlx::PieceChoice::Tokens(parse_count("--piece-tokens", &v)?)
                });
                engine_flags.push(("--piece-tokens", Some(EngineName::Mlx)));
            }
            "--checkpoint-stride" => {
                let v = args
                    .next()
                    .ok_or("--checkpoint-stride needs a page count")?;
                let n = parse_count("--checkpoint-stride", &v)?;
                config.checkpoint_stride = Some(n);
                mlx_config.checkpoint_stride = Some(n);
                engine_flags.push(("--checkpoint-stride", None));
            }
            "--restore-points" => {
                let v = args.next().ok_or("--restore-points needs a directory")?;
                restore_named = true;
                let dir = named_dir("--restore-points", v, "the restore points are kept in")?;
                let dir = Some(dir).filter(|d| d.as_os_str() != "off");
                config.restore_points = dir.clone();
                mlx_config.restore_points = dir;
                engine_flags.push(("--restore-points", None));
            }
            "--checkpoint-every" => {
                let v = args.next().ok_or("--checkpoint-every needs a step count")?;
                let n = parse_count("--checkpoint-every", &v)?;
                config.checkpoint_every = n;
                mlx_config.checkpoint_every = n;
                engine_flags.push(("--checkpoint-every", None));
            }
            "--draft" => {
                let v = args
                    .next()
                    .ok_or("--draft needs off, lookup, recall or counted")?;
                draft.draft(&v)?;
                engine_flags.push(("--draft", None));
            }
            "--draft-len" => {
                let v = args.next().ok_or("--draft-len needs a count")?;
                draft.len(&v)?;
                engine_flags.push(("--draft-len", None));
            }
            "--efe-beta" => {
                let v = args.next().ok_or("--efe-beta needs a decimal")?;
                draft.efe_beta(&v)?;
                engine_flags.push(("--efe-beta", None));
            }
            "--draft-pools" => {
                let v = args
                    .next()
                    .ok_or("--draft-pools needs lengths and prices")?;
                draft.pools(&v)?;
                engine_flags.push(("--draft-pools", None));
            }
            "--draft-prices" => {
                let v = args
                    .next()
                    .ok_or("--draft-prices needs lengths and prices")?;
                draft.prices(&v)?;
                engine_flags.push(("--draft-prices", None));
            }
            "--recall-store" => {
                let v = args.next().ok_or("--recall-store needs a file")?;
                draft.store(&v);
                engine_flags.push(("--recall-store", None));
            }
            "--recall-rule" => {
                let v = args
                    .next()
                    .ok_or("--recall-rule needs recent, freq, torus, flat or scope")?;
                draft.rule(&v);
                engine_flags.push(("--recall-rule", None));
            }
            "--help" | "-h" => return Ok(Command::Help),
            other => {
                if !auth.take(other, &mut args)? {
                    return Err(format!("unknown argument {}", flag_of(other)));
                }
            }
        }
    }
    if mlx_config.gpu_throughput && mlx_config.max_running.is_some() {
        return Err("--gpu-throughput and --max-running are mutually exclusive".into());
    }
    let asked = draft.lane.is_some();
    config.draft = draft.lane()?;
    mlx_config.draft = match asked {
        true => config.draft.clone(),
        false => mlx::default_draft(&mlx_config),
    };
    if let Some(DraftLane {
        source: om_drive::DraftSource::Recall(r),
        ..
    }) = &config.draft
    {
        if r.rule == om_torus::recall_store::Rule::Scope {
            let dir = tokenizer_dir.as_ref().ok_or(
                "--recall-rule scope needs --tokenizer-dir DIR: the store's byte table is checked against the served tokenizer",
            )?;
            scope_table_matches(&r.store, dir)?;
        }
    }
    let auth = auth.checked(run_dir.as_deref())?;
    let engine = match engine {
        Some(chosen) => {
            let named = chosen.name();
            if let Some((flag, Some(owner))) = engine_flags
                .iter()
                .find(|(_, owner)| owner.is_some_and(|o| o != chosen))
            {
                return Err(format!(
                    "{flag} belongs to --engine {}, not to --engine {named}",
                    owner.name()
                ));
            }
            let widths = om_drive::SchedPolicy::FcfsLaneWidth;
            if config.width_costs.is_some() && config.sched_policy != widths {
                return Err(format!(
                    "--width-costs belongs to --sched-policy {}",
                    widths.name()
                ));
            }
            let model = model.ok_or(format!("--engine {named} needs --model DIR"))?;
            let run_dir = run_dir.ok_or(format!("--engine {named} needs --run-dir DIR"))?;
            if let Some(dir) = &config.restore_points {
                folders_apart(&run_dir, dir, std::env::current_dir())?;
            }
            if !restore_named && chosen == EngineName::Mlx && mlx_config.prefix == PrefixChoice::Dag
            {
                mlx_config.restore_points = Some(restore_beside(&run_dir)?);
                mlx_config.restore_points_by_default = true;
            }
            Some(EngineArgs {
                model,
                run_dir,
                config: match chosen {
                    EngineName::Reference => EngineConfig::Reference(config),
                    EngineName::Mlx => EngineConfig::Mlx(mlx_config),
                },
            })
        }
        None => {
            if let Some((flag, owner)) = engine_flags.first() {
                return Err(format!(
                    "{flag} belongs to --engine{}; without it no engine is linked (hole H-ENGINE-01)",
                    owner.map_or(String::new(), |o| format!(" {}", o.name()))
                ));
            }
            None
        }
    };
    Ok(Command::Serve {
        listen,
        auth,
        edge_threads,
        tokenizer_dir,
        engine,
    })
}

/// The arguments after `verify-run`.
fn parse_verify_run(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let mut run_dir = None;
    let mut digest = None;
    let mut unclosed = false;
    let mut model = None;
    let mut engine = EngineName::Reference;
    let mut draft = DraftFlags::default();
    let mut step_program = StepProgram::Off;
    let mut math = Math::Library;
    let mut recurrence = None;
    while let Some(a) = args.next() {
        let mut value = |what: &str| args.next().ok_or(format!("{a} needs {what}"));
        match a.as_str() {
            "--run-dir" => run_dir = Some(PathBuf::from(value("a directory")?)),
            "--manifest-digest" => {
                let v = value("64 hexadecimal characters")?;
                digest = Some(
                    om_discover::identity_bytes(&v)
                        .map_err(|e| format!("--manifest-digest {v}: {e}"))?,
                );
            }
            "--unclosed" => unclosed = true,
            "--model" => model = Some(PathBuf::from(value("a checkpoint directory")?)),
            "--engine" => engine = EngineName::parse(&value("mlx or reference")?)?,
            "--draft" => draft.draft(&value("off, lookup, recall or counted")?)?,
            "--draft-len" => draft.len(&value("a count")?)?,
            "--efe-beta" => draft.efe_beta(&value("a decimal")?)?,
            "--draft-pools" => draft.pools(&value("lengths and prices")?)?,
            "--draft-prices" => draft.prices(&value("lengths and prices")?)?,
            "--recall-store" => draft.store(&value("a file")?),
            "--recall-rule" => draft.rule(&value("recent, freq, torus, flat or scope")?),
            "--step-program" => {
                step_program = mlx::parse_step_program(&value("off, compiled or fused")?)?
            }
            "--math" => math = mlx::parse_math(&value("library, pinned, exact or fixed")?)?,
            "--recurrence" => {
                recurrence = Some(mlx::parse_recurrence(&value("library or one-token")?)?)
            }
            other => return Err(format!("verify-run: unknown argument {other}")),
        }
    }
    // Packet DRAFT-ON: without --draft, the lane the run's record states.
    let draft = match draft.lane {
        // The other draft flags are refused without it, as serve refuses them.
        None => {
            draft.lane()?;
            Some(DraftLane::counted_at_open())
        }
        Some(_) => draft.lane()?,
    };
    if step_program != StepProgram::Off && engine != EngineName::Mlx {
        return Err(format!(
            "verify-run: --step-program belongs to --engine mlx, not to --engine {}",
            engine.name()
        ));
    }
    if math != Math::Library && engine != EngineName::Mlx {
        return Err(format!(
            "verify-run: --math belongs to --engine mlx, not to --engine {}",
            engine.name()
        ));
    }
    if recurrence.is_some() && engine != EngineName::Mlx {
        return Err(format!(
            "verify-run: --recurrence belongs to --engine mlx, not to --engine {}",
            engine.name()
        ));
    }
    Ok(Command::VerifyRun {
        draft,
        step_program,
        math,
        recurrence,
        engine,
        run_dir: run_dir.ok_or("verify-run needs --run-dir DIR")?,
        manifest_digest: match (digest, unclosed) {
            (Some(d), false) => Some(d),
            (None, true) => None,
            (None, false) => {
                return Err("verify-run needs --manifest-digest HEX, or --unclosed".into())
            }
            (Some(_), true) => return Err(
                "verify-run: --unclosed checks a run that has no manifest; drop --manifest-digest"
                    .into(),
            ),
        },
        model: model.ok_or("verify-run needs --model DIR")?,
    })
}

/// The arguments after `ids`. Every one is required.
fn parse_ids(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let (mut tokenizer_dir, mut text, mut out) = (None, None, None);
    let (mut max_bytes, mut count) = (None, None);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--tokenizer-dir" => tokenizer_dir = Some(PathBuf::from(value()?)),
            "--text" => text = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--max-bytes" => max_bytes = Some(parse_count("--max-bytes", &value()?)? as usize),
            "--count" => count = Some(parse_count("--count", &value()?)? as usize),
            other => return Err(format!("ids: unknown argument {other}")),
        }
    }
    Ok(Command::Ids {
        tokenizer_dir: tokenizer_dir.ok_or("ids needs --tokenizer-dir DIR")?,
        text: text.ok_or("ids needs --text FILE")?,
        max_bytes: max_bytes.ok_or("ids needs --max-bytes N")?,
        count: count.ok_or("ids needs --count N")?,
        out: out.ok_or("ids needs --out FILE")?,
    })
}

/// The arguments after `tap`: `--model DIR --steps N --out DIR` and one or
/// more prompt files.
fn parse_tap(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let (mut model, mut out, mut steps, mut prompts) = (None, None, None, Vec::new());
    let mut unjudged = false;
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--unjudged-backend" => unjudged = true,
            "--steps" => steps = Some(parse_count("--steps", &value()?)?),
            other if other.starts_with("--") => {
                return Err(format!("tap: unknown argument {other}"))
            }
            other => prompts.push(PathBuf::from(other)),
        }
    }
    if prompts.is_empty() {
        return Err("tap needs one or more prompt files".into());
    }
    Ok(Command::Tap(TapArgs {
        model: model.ok_or("tap needs --model DIR")?,
        out: out.ok_or("tap needs --out DIR")?,
        steps: steps.ok_or("tap needs --steps N")?,
        unjudged,
        prompts,
    }))
}

/// The arguments after `relay-draft`.
fn parse_relay_draft(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let (mut record, mut tokenizer_dir, mut stores) = (None, None, Vec::new());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--tokenizer-dir" => {
                let v = args.next().ok_or("--tokenizer-dir needs a directory")?;
                tokenizer_dir = Some(PathBuf::from(v));
            }
            "--store" => {
                let v = args.next().ok_or("--store needs NAME=FILE")?;
                let (name, file) = v
                    .split_once('=')
                    .filter(|(n, _)| !n.is_empty() && !n.contains(char::is_whitespace))
                    .ok_or("--store needs NAME=FILE, the name without spaces")?;
                if stores.iter().any(|(n, _)| n == name) {
                    return Err(format!("relay-draft: two stores are named {name}"));
                }
                stores.push((name.to_string(), PathBuf::from(file)));
            }
            other if !other.starts_with('-') && record.is_none() => {
                record = Some(PathBuf::from(other));
            }
            other => return Err(format!("relay-draft: unknown argument {other}")),
        }
    }
    Ok(Command::RelayDraft {
        record: record.ok_or("relay-draft needs the relay record's directory")?,
        tokenizer_dir: tokenizer_dir.ok_or("relay-draft needs --tokenizer-dir DIR")?,
        stores,
    })
}

/// `relay-draft`: loads the tokenizer and the stores and reads the record.
fn relay_draft(
    record: &std::path::Path,
    tokenizer_dir: &std::path::Path,
    stores: &[(String, PathBuf)],
) -> Result<String, String> {
    let edge = TextEdge::load(tokenizer_dir)
        .map_err(|e| format!("--tokenizer-dir {}: {e}", tokenizer_dir.display()))?;
    let mut read = Vec::with_capacity(stores.len());
    for (name, p) in stores {
        let bytes = read_any(p).map_err(|e| format!("--store {}: {e}", p.display()))?;
        let store = om_torus::recall_store::Store::decode(&bytes)
            .map_err(|e| format!("--store {}: {e}", p.display()))?;
        read.push((name.clone(), store));
    }
    om_server::draft_walk::report(record, &edge, &read)
}

/// The arguments after `recall-store`: `--out FILE` and one or more id files.
fn parse_recall_store(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let (mut out, mut inputs, mut tokenizer_dir, mut atoms) = (None, Vec::new(), None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a file")?)),
            "--atoms" => {
                atoms = Some(PathBuf::from(
                    args.next().ok_or("--atoms needs a directory")?,
                ))
            }
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(
                    args.next().ok_or("--tokenizer-dir needs a directory")?,
                ))
            }
            other if other.starts_with("--") => {
                return Err(format!("recall-store: unknown argument {other}"))
            }
            other => inputs.push(PathBuf::from(other)),
        }
    }
    match (&atoms, inputs.is_empty(), &tokenizer_dir) {
        (None, true, _) => {
            return Err(
                "recall-store needs one or more id files (as om-server ids writes them), or --atoms DIR"
                    .into(),
            )
        }
        (Some(_), false, _) => {
            return Err("recall-store: --atoms and id files are not given together".into())
        }
        (Some(_), true, None) => {
            return Err(
                "recall-store: --atoms needs --tokenizer-dir, the served tokenizer that reads the text"
                    .into(),
            )
        }
        _ => {}
    }
    Ok(Command::RecallStore {
        out: out.ok_or("recall-store needs --out FILE")?,
        inputs,
        tokenizer_dir,
        atoms,
    })
}

/// Writes a recall store from id files, one stream each, in the order given
/// (later files are more recent), with the card's parameters. Prints the
/// store's digest, the digest a lane and a replay bind.
fn recall_store_build(
    out: &std::path::Path,
    inputs: &[PathBuf],
    tokenizer_dir: Option<&std::path::Path>,
    atoms: Option<&std::path::Path>,
) -> Result<String, String> {
    use om_torus::recall_store::{Pieces, Store, CARD_PARAMS};
    let mut streams = Vec::with_capacity(inputs.len());
    // Packets CIRC-2 and CIRC-3: the mind's text atoms, read through the
    // served tokenizer into a store that names each stream by its atom.
    if let Some(dir) = atoms {
        let tdir = tokenizer_dir.ok_or("--atoms needs --tokenizer-dir")?;
        let edge =
            TextEdge::load(tdir).map_err(|e| format!("--tokenizer-dir {}: {e}", tdir.display()))?;
        let (list, manifest) = om_server::atom_store::read_export(dir)?;
        let store = om_server::atom_store::build(CARD_PARAMS, &list, &edge)?;
        return write_store(
            out,
            &store,
            format!("atoms: {}\natoms_manifest: {manifest}\n", list.len()),
        );
    }
    for p in inputs {
        let b = read_any(p).map_err(|e| format!("{}: {e}", p.display()))?;
        if b.len() % 4 != 0 {
            return Err(format!(
                "{}: {} bytes is not a whole number of little-endian u32 ids",
                p.display(),
                b.len()
            ));
        }
        streams.push(
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect::<Vec<u32>>(),
        );
    }
    let store = match tokenizer_dir {
        None => Store::build(CARD_PARAMS, &streams),
        Some(dir) => {
            let edge = TextEdge::load(dir)
                .map_err(|e| format!("--tokenizer-dir {}: {e}", dir.display()))?;
            let program = edge.program();
            let pieces = Pieces::from_fn(program.id_count(), |id| program.bytes_of(id))
                .map_err(|e| e.to_string())?;
            Store::build_with_pieces(CARD_PARAMS, &streams, pieces)
        }
    }
    .map_err(|e| e.to_string())?;
    write_store(out, &store, String::new())
}

/// Writes a built store once and prints what it holds.
fn write_store(
    out: &std::path::Path,
    store: &om_torus::recall_store::Store,
    atom_lines: String,
) -> Result<String, String> {
    if out.exists() {
        return Err(format!(
            "{}: exists; a store is written once",
            out.display()
        ));
    }
    std::fs::write(out, store.encode()).map_err(|e| format!("{}: {e}", out.display()))?;
    let d: String = store.digest().iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!(
        "{atom_lines}recall_store: {}\nstreams: {}\ntokens: {}\nbyte_table: {}\nsha256: {d}\n",
        out.display(),
        store.streams(),
        store.len(),
        store
            .pieces()
            .map_or("none".to_string(), |p| format!("{} ids", p.len()))
    ))
}

/// `--edge-threads`' value.
fn parse_edge_threads(v: &str) -> Result<EdgeThreads, String> {
    match v {
        "auto" => Ok(EdgeThreads::Auto),
        n => match n.parse::<u32>() {
            Ok(n) if n >= 1 => Ok(EdgeThreads::Fixed(n)),
            _ => Err(format!("--edge-threads {v}: need auto or a count >= 1")),
        },
    }
}

/// The arguments after `relay`.
fn parse_relay(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let mut listen: SocketAddr = "127.0.0.1:4800".parse().expect("default address parses");
    let mut auth = AuthArgs::default();
    let mut edge_threads = EdgeThreads::Auto;
    let (mut url, mut replay, mut model, mut window, mut run_dir) = (None, None, None, None, None);
    let (mut api_key_env, mut timeout) = (None, None);
    while let Some(a) = args.next() {
        let mut value = |what: &str| args.next().ok_or(format!("{a} needs {what}"));
        match a.as_str() {
            "--listen" => {
                let v = value("ADDR:PORT")?;
                listen = v.parse().map_err(|e| format!("--listen {v}: {e}"))?;
            }
            "--edge-threads" => edge_threads = parse_edge_threads(&value("auto or a count")?)?,
            "--upstream-url" => {
                let v = value("a base URL (for example https://HOST/v1)")?;
                url = Some(UpstreamUrl::parse(&v).map_err(|e| format!("--upstream-url {e}"))?);
            }
            "--replay" => replay = Some(PathBuf::from(value("a relay record directory")?)),
            "--upstream-model" => {
                let v = value("the upstream's model id")?;
                if v.is_empty() || v.chars().any(char::is_control) {
                    return Err(format!(
                        "--upstream-model {v:?}: need a model id with no control characters"
                    ));
                }
                model = Some(v);
            }
            "--context-window" => {
                window = Some(parse_count("--context-window", &value("a token count")?)?)
            }
            "--run-dir" => run_dir = Some(PathBuf::from(value("a directory")?)),
            "--api-key-env" => api_key_env = Some(env_name(&a, args.next())?),
            "--timeout-seconds" => {
                timeout = Some(parse_count("--timeout-seconds", &value("seconds")?)?)
            }
            other => {
                if !auth.take(other, &mut args)? {
                    return Err(format!("relay: unknown argument {}", flag_of(other)));
                }
            }
        }
    }
    let auth = auth.checked(run_dir.as_deref())?;
    check_key_holder(api_key_env.is_some() && url.is_some(), &auth)?;
    let source = match (url, replay) {
        (Some(_), Some(_)) => {
            return Err("relay: --upstream-url and --replay were both given; one only".into())
        }
        (None, None) => {
            return Err(
                "relay needs --upstream-url URL (call an API model) or --replay DIR (answer from a record)"
                    .into(),
            )
        }
        (Some(url), None) => RelaySource::Live {
            url,
            api_key_env,
            timeout_seconds: timeout.unwrap_or(RELAY_DEFAULT_TIMEOUT_SECONDS),
        },
        (None, Some(from)) => {
            if api_key_env.is_some() {
                return Err("--api-key-env belongs to --upstream-url: a replay calls nothing".into());
            }
            if timeout.is_some() {
                return Err(
                    "--timeout-seconds belongs to --upstream-url: a replay calls nothing".into(),
                );
            }
            RelaySource::Replay(from)
        }
    };
    Ok(Command::Relay(RelayArgs {
        listen,
        auth,
        edge_threads,
        source,
        model: model.ok_or("relay needs --upstream-model ID (the model id the upstream expects)")?,
        context_window: window.ok_or(
            "relay needs --context-window TOKENS (the positions the upstream takes; it is not guessed)",
        )?,
        run_dir: run_dir.ok_or("relay needs --run-dir DIR (where every exchange is recorded)")?,
    }))
}

/// What the last digest of a decision log is held against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Head {
    /// The head written beside the log.
    Beside,
    Given(Digest32),
    /// Nothing: the server crashed and left none.
    Unchecked,
}

/// The arguments after `auth-issue`. Nothing that was given is repeated: any
/// of it may be a token somebody typed in a file's place.
fn parse_auth_issue(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let (mut file, mut role, mut name, mut token) = (None, None, None, None);
    while let Some(a) = args.next() {
        let mut value = |what: &str| args.next().ok_or(format!("auth-issue: {a} needs {what}"));
        let given = match a.as_str() {
            "--role" => {
                let words = "viewer, operator or owner";
                role = Some(Role::from_word(&value(words)?).ok_or(format!(
                    "auth-issue: --role is {words}; what was given is not printed"
                ))?);
                continue;
            }
            "--name" => {
                name = Some(value("a name")?);
                continue;
            }
            "--new-token" => TokenAt::New(value("a file to make for the token")?.into()),
            "--token" => TokenAt::Stands(value("the file that holds the token")?.into()),
            other if other.starts_with('-') => {
                return Err(format!("auth-issue: unknown argument {}", flag_of(other)))
            }
            other => {
                if file.is_some() {
                    return Err("auth-issue: a second FILE (not printed)".into());
                }
                file = Some(PathBuf::from(other));
                continue;
            }
        };
        if token.is_some() {
            return Err("auth-issue: one of --new-token OUT and --token IN, once".into());
        }
        token = Some(given);
    }
    Ok(Command::AuthIssue {
        file: file.ok_or("auth-issue needs FILE (the principals file)")?,
        role: role.ok_or("auth-issue needs --role viewer, operator or owner")?,
        name: name.ok_or("auth-issue needs --name NAME")?,
        token: token.ok_or(
            "auth-issue needs --new-token OUT (a token is drawn and written to that new file) or \
             --token IN (the file of a token that is in use)",
        )?,
    })
}

/// The arguments after `auth-verify`. What it does not know is not repeated:
/// it may be a token.
fn parse_auth_verify(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let (mut log, mut principals, mut head) = (None, None, Head::Beside);
    let mut unchecked = false;
    let mut served = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--principals" => {
                let v = args
                    .next()
                    .ok_or("auth-verify: --principals needs a file")?;
                principals = Some(PathBuf::from(v));
            }
            "--head" => {
                let v = args
                    .next()
                    .ok_or("--head needs 64 hexadecimal characters")?;
                head = Head::Given(parse_head(&v).map_err(|e| format!("--head: {e}"))?);
            }
            "--without-head" => unchecked = true,
            "--served" => {
                let v = args.next().ok_or("--served needs a run record's DIR")?;
                served = Some(PathBuf::from(v));
            }
            other if other.starts_with("--") => {
                return Err(format!("auth-verify: unknown argument {}", flag_of(other)))
            }
            other => {
                if log.is_some() {
                    return Err("auth-verify: a second FILE (not printed)".into());
                }
                log = Some(PathBuf::from(other));
            }
        }
    }
    if unchecked {
        if matches!(head, Head::Given(_)) {
            return Err("auth-verify: --head and --without-head are not given together".into());
        }
        head = Head::Unchecked;
    }
    Ok(Command::AuthVerify {
        log: log.ok_or("auth-verify needs FILE (a decision log)")?,
        principals,
        head,
        served,
    })
}

fn parse_head(v: &str) -> Result<Digest32, String> {
    om_discover::identity_bytes(v)
        .map(Digest32)
        .map_err(|e| e.to_string())
}

/// The arguments after `relay-verify`: the record's directory.
fn parse_relay_verify(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let dir = args
        .next()
        .ok_or("relay-verify needs DIR (a relay record)")?;
    if dir.starts_with("--") {
        return Err(format!("relay-verify: unknown argument {}", flag_of(&dir)));
    }
    if let Some(extra) = args.next() {
        // A second path is named; of a flag, its name alone.
        let extra = match extra.starts_with('-') {
            true => flag_of(&extra),
            false => &extra,
        };
        return Err(format!("relay-verify: unknown argument {extra}"));
    }
    Ok(Command::RelayVerify {
        run_dir: PathBuf::from(dir),
    })
}

/// The arguments after `relay-report`.
fn parse_relay_report(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let (mut run_dir, mut tokenizer_dir, mut store, mut rule, mut harness_run) =
        (None, None, None, None, None);
    while let Some(a) = args.next() {
        let mut value = |what: &str| args.next().ok_or(format!("{a} needs {what}"));
        match a.as_str() {
            "--tokenizer-dir" => tokenizer_dir = Some(PathBuf::from(value("a directory")?)),
            "--recall-store" => store = Some(PathBuf::from(value("a store file")?)),
            "--recall-rule" => {
                let r = value("recent, freq, torus, flat or scope")?;
                rule = Some(om_torus::recall_store::Rule::parse(&r).ok_or_else(|| {
                    format!("--recall-rule {r}: need recent, freq, torus, flat or scope")
                })?);
            }
            "--harness-run" => harness_run = Some(PathBuf::from(value("an om-loop run folder")?)),
            other if other.starts_with("--") => {
                return Err(format!("relay-report: unknown argument {}", flag_of(other)))
            }
            other => {
                if run_dir.is_some() {
                    return Err(format!("relay-report: a second record directory {other}"));
                }
                run_dir = Some(PathBuf::from(other));
            }
        }
    }
    let recall = match (store, rule) {
        (None, Some(_)) => return Err("--recall-rule belongs to --recall-store".into()),
        (None, None) => None,
        (Some(s), r) => {
            if tokenizer_dir.is_none() {
                return Err(
                    "--recall-store needs --tokenizer-dir DIR: lane R reads token ids, and a record holds text"
                        .into(),
                );
            }
            Some((s, r.unwrap_or(RECALL_DEFAULT_RULE)))
        }
    };
    Ok(Command::RelayReport {
        run_dir: run_dir.ok_or("relay-report needs DIR (a relay record)")?,
        tokenizer_dir,
        recall,
        harness_run,
    })
}

/// Opens the relay `om-server relay` asked for: reads the bearer token from
/// the named variable, opens (and for a replay verifies) the records.
///
/// With a gate, the token a client shows may not be the upstream's own key.
fn open_relay(args: RelayArgs, gate: Option<&Gate>) -> Result<Relay, String> {
    let mode = match args.source {
        RelaySource::Live {
            url,
            api_key_env,
            timeout_seconds,
        } => {
            let bearer = match api_key_env {
                None => None,
                Some(name) => match std::env::var(&name) {
                    Ok(v) if !v.trim().is_empty() => Some(UpstreamKey::new(v.trim().to_string())),
                    Ok(_) => return Err(format!("--api-key-env {name}: the variable is empty")),
                    Err(std::env::VarError::NotPresent) => {
                        // Not the name: a key given in its place can be one.
                        return Err("--api-key-env: no variable of the name given is set; the \
                                    name is not printed"
                            .into());
                    }
                    Err(std::env::VarError::NotUnicode(_)) => {
                        return Err(format!("--api-key-env {name}: the value is not UTF-8"))
                    }
                },
            };
            let key = (bearer.as_ref()).map(|b| CredentialDigest::of(b.expose().as_bytes()));
            if let Some(p) = gate.zip(key).and_then(|(g, k)| g.policy().principal(&k)) {
                return Err(format!(
                    "the token of the principal {} is the value of --api-key-env: every client \
                     that signs in with it would hold the upstream's key",
                    p.name()
                ));
            }
            RelayMode::Live {
                url,
                bearer,
                timeout: std::time::Duration::from_secs(u64::from(timeout_seconds)),
            }
        }
        RelaySource::Replay(from) => RelayMode::Replay { from },
    };
    Relay::open(RelayConfig {
        mode,
        model: args.model,
        context_window: args.context_window,
        run_dir: args.run_dir,
    })
}

/// `auth-verify`: the log's policy, count and head, or why it fails.
///
/// The name is taken the way the gate takes it ([`plain_name`]) before the
/// log and its head are read (fourth review, finding S4-5). A server
/// started with `--auth-log FILE/` writes `FILE` and `FILE.head`, and
/// `auth-verify FILE/` looked for the head at `FILE/.head` and failed with
/// "Not a directory".
fn auth_verify(
    log: &Path,
    principals: Option<&Path>,
    head: Head,
    served: Option<&Path>,
) -> Result<String, String> {
    let log = &plain_name(log);
    let given = principals.map(Principals::read).transpose();
    let given = given.map_err(|e| e.to_string())?;
    // Once, so that every check is of the same bytes.
    let bytes = read_any(log).map_err(|e| format!("cannot read the log: {e}"))?;
    let says = |found: &Verified| -> Result<String, String> {
        let served = served.map(|dir| served_words(dir, &bytes, given.as_ref()));
        Ok(verified_words(log, found, principals) + &served.transpose()?.unwrap_or_default())
    };
    let (head, from) = match head {
        Head::Given(h) => (h, "--head".to_string()),
        Head::Unchecked => {
            let found = verify_frames(&bytes, given.as_ref()).map_err(|e| e.to_string())?;
            return Ok(format!(
                "{}last digest: {}\nhead: not checked, so frames may be missing at the end\n\
                 PASS, FRAMES ONLY\n",
                says(&found)?,
                found.last
            ));
        }
        Head::Beside => {
            let path = head_path(log);
            let from = path.display().to_string();
            let text = read_small(&path).map_err(|e| {
                format!(
                    "{from}: {e}; give --head HEX, which the server printed when it stopped. One \
                     that was killed printed none: --without-head checks the frames alone"
                )
            })?;
            let head = parse_head(text.trim_end()).map_err(|e| format!("{from}: {e}"))?;
            (head, from)
        }
    };
    let found = verify_log(&bytes, given.as_ref(), &head).map_err(|e| e.to_string())?;
    Ok(format!(
        "{}head: {head} (from {from})\nPASS\n",
        says(&found)?
    ))
}

/// Whose requests the run in `dir` served, each held to the decision that let
/// it in.
fn served_words(dir: &Path, log: &[u8], given: Option<&Principals>) -> Result<String, String> {
    let served = || {
        let edge = om_server::edge_log::read_edge_log(dir)?;
        om_server::edge_log::served_by(&edge, log, given)
    };
    let served = served().map_err(|e| format!("--served {}: {e}", dir.display()))?;
    let all: u64 = served.by.iter().map(|(_, n)| n).sum();
    let mut out = format!("requests served: {all}, of run record {}\n", served.record);
    for (who, n) in &served.by {
        match who {
            None => out += &format!("  everyone: {n}\n"),
            Some((role, name)) => out += &format!("  {} {name}: {n}\n", role.word()),
        }
    }
    Ok(out)
}

/// What a log that verified says of itself: whose it is, who was let in where,
/// and whether that was held to a file. The checks show that a log is whole
/// and was decided by its own policy; that it was the policy meant is for the
/// reader of these lines to know.
fn verified_words(log: &Path, found: &Verified, held: Option<&Path>) -> String {
    let (digest, policy) = &found.policy;
    let mut out = format!(
        "auth log {}\nedge: {}\npolicy: {} {digest}\n",
        log.display(),
        policy.edge(),
        policy_words(policy)
    );
    for (who, classes) in policy.table() {
        let who = who.map_or("everyone".into(), |p| {
            format!("{} {}", p.role().word(), p.name())
        });
        out += &format!("  {who}: {}\n", classes.join(", "));
    }
    out += &match held {
        Some(file) => format!("principals: those of {}\n", file.display()),
        None => "principals: held to no file\n".into(),
    };
    out += &format!("decisions: {}\n", found.frames);
    out
}

/// `auth-issue`: what was added, and what to do with the token. The name of
/// the token's file is not repeated: whoever typed the token there reads it in
/// no log of this program.
fn auth_issue(file: &Path, role: Role, name: &str, token: &TokenAt) -> Result<String, String> {
    let of = om_gate::issue(file, role, name, token).map_err(|e| e.to_string())?;
    let mut out = format!(
        "{} {name} added to {} ({of} in all); a server reads it at its start\n",
        role.word(),
        file.display(),
    );
    if matches!(token, TokenAt::New(_)) {
        out += "the token is in the file given for it, for this account alone: carry it to who \
                will use it and remove the file\n";
    }
    Ok(out)
}

/// `relay-verify`: the record's header, counts and head, or why it fails.
fn relay_verify(dir: &std::path::Path) -> Result<String, String> {
    let v = om_server::relay::verify(dir)?;
    let header: Vec<String> = v.header.iter().map(|(k, x)| format!("{k}={x}")).collect();
    let answered = v.exchanges.iter().filter(|e| e.outcome.is_ok()).count();
    let head: String = v.head.iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!(
        "relay record {}\n{}\nexchanges: {} (answered {answered}, faults {})\nhead: {head}\nPASS\n",
        dir.display(),
        header.join(" "),
        v.exchanges.len(),
        v.exchanges.len() - answered
    ))
}

/// `relay-report`: loads what was named and makes the report.
fn relay_report(
    dir: &std::path::Path,
    tokenizer_dir: Option<&std::path::Path>,
    recall: Option<&(PathBuf, om_torus::recall_store::Rule)>,
    harness_run: Option<&std::path::Path>,
) -> Result<String, String> {
    let edge = match tokenizer_dir {
        None => None,
        Some(d) => {
            Some(TextEdge::load(d).map_err(|e| format!("--tokenizer-dir {}: {e}", d.display()))?)
        }
    };
    let store = match recall {
        None => None,
        Some((path, rule)) => {
            let bytes =
                read_any(path).map_err(|e| format!("--recall-store {}: {e}", path.display()))?;
            let store = om_torus::recall_store::Store::decode(&bytes)
                .map_err(|e| format!("--recall-store {}: {e}", path.display()))?;
            if *rule == om_torus::recall_store::Rule::Scope {
                if store.pieces().is_none() {
                    return Err(format!(
                        "--recall-rule scope: --recall-store {} has no byte table; write it with om-server recall-store --tokenizer-dir DIR",
                        path.display()
                    ));
                }
                let d = tokenizer_dir.ok_or("--recall-store needs --tokenizer-dir DIR")?;
                scope_table_matches(&store, d)?;
            }
            Some((store, *rule))
        }
    };
    let defaults = ServerConfig::default();
    om_server::relay_report::report(
        dir,
        &om_server::relay_report::Inputs {
            text: edge.as_ref(),
            recall: store.as_ref().map(|(s, r)| (s, *r)),
            harness_run,
            max_prompt_tokens: defaults.max_prompt_tokens,
            max_new_tokens: defaults.max_new_tokens,
        },
    )
}

/// The arguments after `readout`.
fn parse_readout(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let mut run_dir = None;
    let mut ledger = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--run-dir" => {
                let v = args.next().ok_or("--run-dir needs a directory")?;
                run_dir = Some(PathBuf::from(v));
            }
            "--ledger" => {
                let v = args
                    .next()
                    .ok_or("--ledger needs RHO,DRIVE,THRESHOLD,OCTAVE,AMPLITUDE")?;
                let xs = v
                    .split(',')
                    .map(|x| x.parse::<f64>())
                    .collect::<Result<Vec<f64>, _>>()
                    .map_err(|e| format!("--ledger {v}: {e}"))?;
                let [rho, drive, threshold, octave, amplitude] = xs[..] else {
                    return Err(format!(
                        "--ledger {v}: need five numbers RHO,DRIVE,THRESHOLD,OCTAVE,AMPLITUDE; the ledger has no defaults"
                    ));
                };
                ledger = Some(om_drive::ledger::LedgerParams {
                    rho,
                    drive,
                    threshold,
                    octave,
                    amplitude,
                });
            }
            other => return Err(format!("readout: unknown argument {other}")),
        }
    }
    Ok(Command::Readout {
        run_dir: run_dir.ok_or("readout needs --run-dir DIR")?,
        ledger,
    })
}

/// The text `om-server decisions` prints: `manifest=<hex>`, then one line per
/// decision of the kinds stage OFF's reader needs, in log order, each led by
/// its kind. Hashes are lowercase hex.
fn decisions_text(run_dir: &std::path::Path) -> Result<String, String> {
    use om_sched::record::Decision;
    use std::fmt::Write as _;
    let (log, manifest) =
        om_drive::ledger::read_decision_log(run_dir).map_err(|e| e.to_string())?;
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let mut out = String::new();
    let _ = writeln!(out, "manifest={manifest}");
    for r in log.receipts() {
        let line = match &r.body().decision {
            Decision::Opened { pages, snapshots } => {
                format!("opened pages={pages} snapshots={snapshots}")
            }
            Decision::Queued {
                request,
                prompt_len,
                ..
            } => format!("queued request={request} prompt_len={prompt_len}"),
            Decision::Admitted {
                request,
                hit_tokens,
                ..
            } => {
                format!("admitted request={request} hit_tokens={hit_tokens}")
            }
            Decision::SnapshotsEvicted { evicted, .. } => format!(
                "evicted_snapshots {}",
                evicted.iter().map(|h| hex(h)).collect::<Vec<_>>().join(",")
            ),
            Decision::SnapshotSpilled { hash } => format!("spilled hash={}", hex(hash)),
            Decision::SnapshotRestored { request, hash, .. } => {
                format!("restored request={request} hash={}", hex(hash))
            }
            // Revision 3 of stage OFF: page runs, and the page evictions
            // that spill them (the 6cd7de00 dry run had none to show).
            Decision::Evicted {
                need,
                candidates,
                victims,
                ..
            } => format!(
                "evicted_pages need={need} candidates={candidates} victims={}",
                victims
                    .iter()
                    .filter(|v| v.outcome == om_sched::record::VictimOutcome::Evicted)
                    .map(|v| hex(&v.hash))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            Decision::PageSpilled { hash } => format!("page_spilled hash={}", hex(hash)),
            Decision::SpilledDropped { hash, file } => {
                format!("dropped file={file:?} hash={}", hex(hash))
            }
            Decision::PageRestored { request, hash, .. } => {
                format!("page_restored request={request} hash={}", hex(hash))
            }
            Decision::Finished {
                request, generated, ..
            } => {
                format!("finished request={request} generated={generated}")
            }
            _ => continue,
        };
        let _ = writeln!(out, "{line}");
    }
    Ok(out)
}

/// The text `om-server readout` prints: the manifest digest, one TSV row
/// per stream and observation of the holding governor (Q32.31 raw
/// integers, `-` for a null), and with a ledger one line per stream and the
/// digest of every feed receipt.
fn readout(
    run_dir: &std::path::Path,
    ledger: Option<om_drive::ledger::LedgerParams>,
) -> Result<String, String> {
    use om_drive::ledger::{feed_digest, feed_log, holding_series, read_regulator_log};
    use std::fmt::Write as _;
    let (log, manifest) = read_regulator_log(run_dir).map_err(|e| e.to_string())?;
    let rows = holding_series(&log).map_err(|e| e.to_string())?;
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let opt = |q: Option<om_ir::q32::Q32_31>| q.map_or("-".to_string(), |q| q.0.to_string());
    let mut out = String::new();
    let _ = writeln!(out, "manifest={manifest}");
    let _ = writeln!(
        out,
        "receipt\tseq\tkey\tdrafted\taccepted\tslow_loss\tfast_loss\tshare\tacceptance"
    );
    for r in &rows {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.receipt,
            r.seq.0,
            hex(&r.key.0),
            r.drafted,
            r.accepted,
            r.slow_loss.0,
            r.fast_loss.0,
            opt(r.share),
            opt(r.acceptance)
        );
    }
    if let Some(params) = ledger {
        let streams = feed_log(&log, params).map_err(|e| e.to_string())?;
        for s in &streams {
            let _ = writeln!(
                out,
                "ledger seq={} key={} steps={} ratio_steps={} raw={} crossings={}",
                s.seq.0,
                hex(&s.key.0),
                s.feed.steps(),
                s.ratio_steps(),
                s.feed.ledger().raw().0,
                s.feed.ledger().crossings()
            );
        }
        let _ = writeln!(out, "feed_digest={}", feed_digest(&streams));
    }
    Ok(out)
}

/// The arguments after `d2`.
fn parse_d2(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let sub = args.next().ok_or("d2 needs verify")?;
    if sub != "verify" {
        return Err(format!("d2 {sub}: the only subcommand is verify"));
    }
    let mut vectors = None;
    let mut receipt = None;
    let mut replay = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--replay" => {
                let v = args.next().ok_or("--replay needs a path")?;
                replay = Some(PathBuf::from(v));
            }
            "--vectors" => {
                let v = args.next().ok_or("--vectors needs a file")?;
                vectors = Some(PathBuf::from(v));
            }
            "--receipt" => {
                let v = args.next().ok_or("--receipt needs a path")?;
                receipt = Some(PathBuf::from(v));
            }
            other => return Err(format!("d2 verify: unknown argument {other}")),
        }
    }
    Ok(Command::D2Verify {
        vectors: vectors.ok_or("d2 verify needs --vectors FILE")?,
        receipt,
        replay,
    })
}

/// A byte count: a whole number, or one followed by `MiB` or `GiB`.
fn parse_bytes(flag: &str, v: &str) -> Result<u64, String> {
    let (digits, unit) = match v {
        v if v.ends_with("GiB") => (&v[..v.len() - 3], 1u64 << 30),
        v if v.ends_with("MiB") => (&v[..v.len() - 3], 1u64 << 20),
        v => (v, 1),
    };
    digits
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(unit))
        .ok_or_else(|| format!("{flag} {v}: need a whole number of bytes, or one with MiB or GiB"))
}

/// The arguments after `intel`. None at all is the machine report. Anything
/// else needs `--model`, and no flag has a default.
fn parse_intel(
    mut args: impl Iterator<Item = String>,
) -> Result<Option<intel::ModelRequest>, String> {
    let mut dir: Option<PathBuf> = None;
    let mut purpose = None;
    let mut context_tokens = None;
    let mut device_budget_bytes = None;
    let mut working_reserve_bytes = None;
    let mut max_running = None;
    let mut gpu_throughput = false;
    let mut checkpoint_stride = None;
    let mut hash_weights = false;
    let mut any = false;
    while let Some(a) = args.next() {
        any = true;
        let mut value = |what: &str| args.next().ok_or(format!("{a} needs {what}"));
        match a.as_str() {
            "--model" => dir = Some(PathBuf::from(value("a checkpoint directory")?)),
            "--purpose" => {
                purpose = Some(match value("verify or serve")?.as_str() {
                    "verify" => Purpose::Verify,
                    "serve" => Purpose::Serve,
                    v => return Err(format!("--purpose {v}: need verify or serve")),
                })
            }
            "--context" => {
                let v = value("a token count")?;
                context_tokens = Some(match v.parse::<u32>() {
                    Ok(n) if n >= 1 => n,
                    _ => return Err(format!("--context {v}: need a token count >= 1")),
                });
            }
            "--device-budget" => {
                device_budget_bytes = Some(parse_bytes(&a, &value("a byte count")?)?)
            }
            "--working-reserve" => {
                working_reserve_bytes = Some(parse_bytes(&a, &value("a byte count")?)?)
            }
            "--gpu-throughput" => gpu_throughput = true,
            "--max-running" => {
                let v = value("a count")?;
                max_running = Some(match v.parse::<u32>() {
                    Ok(n) if n >= 1 => n,
                    _ => return Err(format!("--max-running {v}: need a count >= 1")),
                });
            }
            // Packet SV-2, ONE_MIND.md §8.4.9. Required by a recurrent model,
            // never defaulted (certifier, R15: without the flag a recurrent
            // model could not resolve at all).
            "--checkpoint-stride" => {
                let v = value("a page count")?;
                checkpoint_stride = Some(match v.parse::<u32>() {
                    Ok(n) if n >= 1 => n,
                    _ => return Err(format!("--checkpoint-stride {v}: need a page count >= 1")),
                });
            }
            "--hash-weights" => {
                hash_weights = true;
            }
            other => return Err(format!("intel: unknown argument {other}")),
        }
    }
    if gpu_throughput && (purpose != Some(Purpose::Serve) || max_running.is_some()) {
        return Err("--gpu-throughput needs --purpose serve without --max-running".into());
    }
    match (dir, any) {
        (None, false) => Ok(None),
        (None, true) => {
            Err("intel: these flags describe a run of a model; name it with --model DIR".into())
        }
        (Some(dir), _) => Ok(Some(intel::ModelRequest {
            dir,
            purpose,
            context_tokens,
            device_budget_bytes,
            working_reserve_bytes,
            max_running,
            gpu_throughput,
            checkpoint_stride,
            hash_weights,
        })),
    }
}

fn d2_verify(
    vectors: &std::path::Path,
    receipt: Option<&std::path::Path>,
    replay: Option<&std::path::Path>,
) -> ExitCode {
    let machine = match om_engine_sys::describe() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("om-server: cannot identify this machine: {e}");
            return ExitCode::FAILURE;
        }
    };
    let report = match om_server::d2::verify(vectors, om_server::d2::Ops::default()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("om-server: {e}");
            return ExitCode::FAILURE;
        }
    };
    let text = report.render();
    print!("{text}");
    let commit = om_server::d2::git_commit(std::path::Path::new("."));
    // `verify` refused any file but the committed one, so this is its digest.
    let body = om_server::d2::receipt(&report, &machine, &commit, om_server::d2::VECTORS_SHA256);
    if let Some(path) = replay {
        let lines = read_small(vectors)
            .map_err(|e| e.to_string())
            .and_then(|text| om_server::d2::replay_lines(&text))
            .and_then(|lines| om_server::d2::write_receipt(path, &(lines.join("\n") + "\n")));
        if let Err(e) = lines {
            eprintln!("om-server: {e}");
            return ExitCode::FAILURE;
        }
    }
    let path = receipt
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| om_server::d2::default_receipt(&machine));
    if let Err(e) = om_server::d2::write_receipt(&path, &body) {
        eprintln!("om-server: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("receipt: {}", path.display());
    if report.passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Second review, finding SP-9: before anything else (the arguments, a
/// thread, a child) this process's memory and environment are closed to the
/// other processes of its user ([`om_private::hide_from_other_processes`]).
/// As a relay the server holds the upstream's key (`--api-key-env`) in its
/// environment, and every server holds the tokens it is shown in memory for a
/// moment; without this any process of the same user reads them from
/// `/proc/PID/environ` and `/proc/PID/mem`. It is not
/// a boundary against root. A system that refuses ends the start; one that
/// has no such switch is served as before, and nothing is said.
fn main() -> ExitCode {
    if let Err(why) = om_private::hide_from_other_processes() {
        eprintln!("om-server: {why}");
        return ExitCode::from(1);
    }
    let command = match parse_args(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("om-server: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if command == Command::Help {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if let Command::VerifyRun {
        engine,
        run_dir,
        manifest_digest,
        model,
        draft,
        step_program,
        math,
        recurrence,
    } = &command
    {
        return verify(
            *engine,
            run_dir,
            *manifest_digest,
            model,
            draft.clone(),
            (*step_program, *math, *recurrence),
        );
    }
    if let Command::D2Verify {
        vectors,
        receipt,
        replay,
    } = &command
    {
        return d2_verify(vectors, receipt.as_deref(), replay.as_deref());
    }
    if let Command::RelayDraft {
        record,
        tokenizer_dir,
        stores,
    } = &command
    {
        return match relay_draft(record, tokenizer_dir, stores) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: relay-draft: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if let Command::RecallStore {
        out,
        inputs,
        tokenizer_dir,
        atoms,
    } = &command
    {
        return match recall_store_build(out, inputs, tokenizer_dir.as_deref(), atoms.as_deref()) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: recall-store: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if let Command::Readout { run_dir, ledger } = &command {
        return match readout(run_dir, *ledger) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: readout {}: {e}", run_dir.display());
                ExitCode::FAILURE
            }
        };
    }
    if let Command::Decisions { run_dir } = &command {
        return match decisions_text(run_dir) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: decisions {}: {e}", run_dir.display());
                ExitCode::FAILURE
            }
        };
    }
    if let Command::AuthIssue {
        file,
        role,
        name,
        token,
    } = &command
    {
        return match auth_issue(file, *role, name, token) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: auth-issue: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if let Command::AuthVerify {
        log,
        principals,
        head,
        served,
    } = &command
    {
        return match auth_verify(log, principals.as_deref(), *head, served.as_deref()) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: auth-verify {}: {e}\nFAIL", log.display());
                ExitCode::FAILURE
            }
        };
    }
    if let Command::RelayVerify { run_dir } = &command {
        return match relay_verify(run_dir) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: relay-verify {}: {e}\nFAIL", run_dir.display());
                ExitCode::FAILURE
            }
        };
    }
    if let Command::RelayReport {
        run_dir,
        tokenizer_dir,
        recall,
        harness_run,
    } = &command
    {
        return match relay_report(
            run_dir,
            tokenizer_dir.as_deref(),
            recall.as_ref(),
            harness_run.as_deref(),
        ) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: relay-report: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if let Command::Ids {
        tokenizer_dir,
        text,
        max_bytes,
        count,
        out,
    } = &command
    {
        return match om_server::ids::write(tokenizer_dir, text, *max_bytes, *count, out) {
            Ok(written) => {
                print!("{written}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if let Command::Tap(args) = &command {
        return match tap::run(args) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-server: {e}");
                ExitCode::FAILURE
            }
        };
    }
    // Who may ask is settled before anything is read, loaded or bound.
    let hosts = match &command {
        Command::Serve { auth, .. } | Command::Relay(RelayArgs { auth, .. }) => auth.hosts.clone(),
        _ => HostPolicy::local(),
    };
    let mut tls = None;
    let gate = match &command {
        Command::Serve { listen, auth, .. } | Command::Relay(RelayArgs { listen, auth, .. }) => {
            if let Err(e) = check_listen(*listen, auth) {
                eprintln!("om-server: {e}");
                return ExitCode::from(2);
            }
            match auth.tls.open() {
                Ok(t) => tls = t,
                Err(e) => {
                    eprintln!("om-server: {e}");
                    return ExitCode::FAILURE;
                }
            }
            match auth.open() {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("om-server: cannot start the gate: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        _ => None,
    };
    // Everything past this point runs on an identified machine or not at all.
    let machine = match om_engine_sys::describe() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("om-server: cannot identify this machine: {e}");
            return ExitCode::FAILURE;
        }
    };
    // The accelerator is the other half of the record. A platform with no
    // probe answers with a hole, which is reported and does not stop the
    // start: the edge runs nothing on the device. `--engine mlx` plans with
    // this record.
    let accelerator = intel::AcceleratorAnswer::from(om_engine_sys::describe_accelerator());
    let mut relay = None;
    let mut relay_load: Option<PathBuf> = None;
    let (listen, edge_threads, tokenizer_dir, engine) = match command {
        Command::Help
        | Command::VerifyRun { .. }
        | Command::D2Verify { .. }
        | Command::RecallStore { .. }
        | Command::RelayDraft { .. }
        | Command::Readout { .. }
        | Command::Decisions { .. }
        | Command::AuthIssue { .. }
        | Command::AuthVerify { .. }
        | Command::RelayVerify { .. }
        | Command::RelayReport { .. }
        | Command::Ids { .. }
        | Command::Tap(_) => {
            unreachable!("handled above")
        }
        // The records are opened before anything listens: a relay that cannot
        // record does not start.
        Command::Relay(args) => {
            let (listen, edge_threads) = (args.listen, args.edge_threads);
            match open_relay(args, gate.as_deref()) {
                Ok(r) => relay = Some(Arc::new(r)),
                Err(e) => {
                    eprintln!("om-server: cannot start the relay: {e}");
                    return ExitCode::FAILURE;
                }
            }
            (listen, edge_threads, None, None)
        }
        Command::Intel(None) => {
            print!("{}", intel::report(&machine, &accelerator));
            let arch = om_engine_sys::describe_accelerator_arch();
            print!("\n{}", intel::arch_report(&machine, &arch));
            return ExitCode::SUCCESS;
        }
        Command::Intel(Some(request)) => {
            return match intel::model_report(&machine, &accelerator, &request) {
                Ok(text) => {
                    println!("machine {machine}");
                    println!("accelerator {accelerator}\n");
                    print!("{text}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("om-server: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Command::Serve {
            listen,
            auth: _,
            edge_threads,
            tokenizer_dir,
            engine,
        } => (listen, edge_threads, tokenizer_dir, engine),
        Command::RelayLoad { record, serve } => match *serve {
            Command::Serve {
                listen,
                auth: _,
                edge_threads,
                tokenizer_dir,
                engine,
            } => {
                relay_load = Some(record);
                (listen, edge_threads, tokenizer_dir, engine)
            }
            _ => unreachable!("parse_args gives relay-load a server"),
        },
    };
    let (threads, source) = match edge_threads {
        EdgeThreads::Auto => (
            thread_plan(&machine).edge_threads,
            format!("{} {}", RuleId::T1, Evidence::Designed.name()),
        ),
        EdgeThreads::Fixed(n) => (n, "--edge-threads".to_string()),
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(threads as usize)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("om-server: cannot start the edge runtime (edge_threads={threads}): {e}");
            return ExitCode::FAILURE;
        }
    };
    // Before the loading, which can take minutes: until a handler stands, the
    // signal that says a certificate was renewed ends the process.
    #[cfg(unix)]
    if let Some(tls) = tls.clone() {
        let _in = runtime.enter();
        read_again_on_sighup(tls);
    }
    // The tokenizer and the chat template are read before anything listens: a
    // checkpoint this build cannot tokenize stops the start, naming why.
    let text = match &tokenizer_dir {
        None => None,
        Some(dir) => match TextEdge::load(dir) {
            Ok(edge) => {
                eprintln!(
                    "om-server: tokenizer and chat template loaded from {}",
                    dir.display()
                );
                Some(Arc::new(edge))
            }
            Err(e) => {
                eprintln!(
                    "om-server: cannot load the tokenizer from {}: {e}",
                    dir.display()
                );
                return ExitCode::FAILURE;
            }
        },
    };
    // The engine's identity is attached before anything listens: a checkpoint
    // it cannot stand for, or may not serve, stops the start, naming why.
    let engine = match engine {
        None => None,
        Some(args) => match attach(&args, tokenizer_dir.as_deref()) {
            Ok(attached) => Some((args.run_dir, attached)),
            Err(e) => {
                eprintln!(
                    "om-server: cannot start the {} from {}: {e}",
                    match args.config {
                        EngineConfig::Reference(_) => "reference executor",
                        EngineConfig::Mlx(_) => "MLX engine",
                    },
                    args.model.display()
                );
                return ExitCode::FAILURE;
            }
        },
    };
    eprintln!("om-server: machine {machine}");
    eprintln!("om-server: accelerator {accelerator}");
    eprintln!("om-server: edge_threads={threads} [{source}]");
    if let Some(record) = relay_load {
        return runtime.block_on(run_relay_load(record, accelerator, text, engine));
    }
    runtime.block_on(run(
        listen,
        machine,
        accelerator,
        text,
        engine,
        relay,
        (gate, hosts, tls),
    ))
}

/// `om-server relay-load` (packet SYS-1): starts the engine as `serve`
/// would, drives the record through it with the replies forced, prints the
/// load, and closes the run record. Nothing listens.
async fn run_relay_load(
    record: PathBuf,
    accelerator: intel::AcceleratorAnswer,
    text: Option<Arc<TextEdge>>,
    engine: Option<(PathBuf, AttachedEngine)>,
) -> ExitCode {
    let (Some(text), Some((run_dir, attached))) = (text, engine) else {
        eprintln!("om-server: relay-load needs an engine and --tokenizer-dir");
        return ExitCode::FAILURE;
    };
    let device = match &accelerator {
        intel::AcceleratorAnswer::Device(a) => Some(a),
        _ => None,
    };
    let (label, (backend, engine)) = match start(attached, device, &run_dir) {
        (label, Ok(x)) => (label, x),
        (label, Err(e)) => {
            eprintln!("om-server: cannot start the engine ({label}): {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "om-server: relay-load of {} on {label}; run record -> {}",
        record.display(),
        run_dir.display()
    );
    let load = om_server::relay_load::drive(&record, &text, &engine).await;
    drop(engine);
    let end = backend.shutdown().await;
    let load = match load {
        Ok(l) => l,
        Err(e) => {
            eprintln!("om-server: relay-load FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    print!("{}", load.render(&record));
    match end {
        Ok(end) => match end.record {
            Some(r) => {
                println!(
                    "run record {} manifest_digest={}",
                    run_dir.display(),
                    om_ir::digest::hex(&r.digest.0)
                );
                ExitCode::SUCCESS
            }
            None => {
                eprintln!("om-server: relay-load: the backend closed with no run record");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("om-server: relay-load: the backend did not close cleanly: {e}");
            ExitCode::FAILURE
        }
    }
}

/// An engine whose checkpoint is read and whose identity is attached.
enum AttachedEngine {
    Reference(
        Box<(om_core::Identity, om_drive::EngineSpec)>,
        ReferenceConfig,
    ),
    Mlx(Box<mlx::Attached>, MlxConfig),
}

/// Reads the checkpoint folder and attaches its identity, and proves that a
/// tokenizer given beside it is the same one.
fn attach(
    args: &EngineArgs,
    tokenizer_dir: Option<&std::path::Path>,
) -> Result<AttachedEngine, om_ir::OmError> {
    let model = args.model.as_path();
    eprintln!(
        "om-server: reading {} and hashing its weight files (om-weights-digest-v1){}",
        model.display(),
        match args.config {
            EngineConfig::Reference(_) => "; the reference executor loads none of them",
            EngineConfig::Mlx(_) => "",
        }
    );
    let attached = match &args.config {
        EngineConfig::Reference(c) => {
            AttachedEngine::Reference(Box::new(reference::attach_checkpoint(model)?), c.clone())
        }
        EngineConfig::Mlx(c) => {
            AttachedEngine::Mlx(Box::new(mlx::attach_checkpoint(model)?), c.clone())
        }
    };
    if let Some(dir) = tokenizer_dir {
        // The text routes tokenize with --tokenizer-dir; the engine's identity
        // binds the tokenizer of --model. They must be the same one.
        let read = |d| {
            Ok::<_, om_ir::OmError>((
                *om_discover::vocabulary(d)?.digest(),
                *om_discover::template(d)?.source_digest(),
            ))
        };
        if read(dir)? != read(model)? {
            return Err(om_ir::OmError::Refused(format!(
                "server.engine: --tokenizer-dir is not the tokenizer of --model (tokenizer_dir={}, model={})",
                dir.display(),
                model.display()
            )));
        }
    }
    Ok(attached)
}

/// `verify-run`: `om_drive::verify_run` on a run directory.
fn verify(
    engine: EngineName,
    run_dir: &std::path::Path,
    digest: Option<[u8; 32]>,
    model: &std::path::Path,
    draft: Option<DraftLane>,
    (step_program, math, recurrence): (StepProgram, Math, Option<Recurrence>),
) -> ExitCode {
    // With the spec, what the engine is attached as now: the run's activation
    // must say the same.
    let attached = match engine {
        EngineName::Reference => reference::engine_spec(model).and_then(|spec| {
            Ok((
                om_drive::EngineSpec { draft, ..spec },
                reference::attached_entries()?,
            ))
        }),
        EngineName::Mlx => mlx::attach_checkpoint(model).and_then(|a| {
            let kernel = recurrence.map_or_else(|| mlx::recorded_recurrence(run_dir), Ok)?;
            let a = a.with_recurrence(kernel)?;
            let entries = mlx::attached_entries(&a)?;
            let mut spec = om_drive::EngineSpec { draft, ..a.spec };
            if let om_drive::Executor::Mlx(source) = &mut spec.executor {
                source.step_program = step_program;
                source.math = math;
            }
            Ok((spec, entries))
        }),
    };
    let (spec, attached) = match attached {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "om-server: cannot read the model of the run from {}: {e}",
                model.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let verified = match digest {
        Some(d) => om_drive::verify_run(run_dir, Digest32(d), &spec, Some(&attached)).inspect(|v| {
            println!(
                "om-server: run verified (dir={}, manifest={})",
                run_dir.display(),
                v.manifest.digest()
            );
        }),
        None => om_drive::verify_unclosed(run_dir, &spec, Some(&attached)).map(|u| {
            println!(
                "om-server: unclosed run verified up to its last checkpoint (dir={}, checkpoint={} seq={}, manifest_at_checkpoint={})",
                run_dir.display(),
                u.checkpoint_digest,
                u.checkpoint.seq,
                u.verified.manifest.digest()
            );
            println!(
                "  checkpoints={} torn_checkpoint_bytes={}",
                u.checkpoints, u.torn_checkpoint_bytes
            );
            match &u.fault {
                Some(f) => println!("  {}", f.trim_end().replace('\n', "\n  ")),
                None => println!("  fault: none recorded (the run was killed, or the machine stopped)"),
            }
            u.verified
        }),
    };
    match verified {
        Ok(v) => {
            println!(
                "  inputs={} plans_rerun={} plans_failed_as_logged={} decisions={} core_entries={} regulator_receipts={}",
                v.inputs,
                v.plans_rerun,
                v.plans_failed_as_logged,
                v.decisions,
                v.core_entries,
                v.regulator_receipts
            );
            println!(
                "  regulator_mode={:?} identity={}",
                v.manifest.regulator_mode, v.manifest.identity
            );
            match v.manifest.activation {
                Some(a) => println!("  activation={a}"),
                None => println!(
                    "  activation=none (manifest version {}: what the run ran under was not recorded, so it was not checked)",
                    v.manifest.version
                ),
            }
            println!(
                "  pipeline_depth={} no_step_ahead={}",
                v.served.depth,
                v.served.no_ahead.map_or("none", |n| n.name())
            );
            if let Some(audit) = &v.recall_audit {
                println!(
                    "  recall_audit store={} streams={}",
                    audit.store,
                    audit.streams.len()
                );
                for pass in &audit.passes {
                    let without = pass
                        .without
                        .map_or_else(|| "none".to_owned(), |(id, n)| format!("{id}/{n}"));
                    println!("  recall_pass seq={} prefix={} stream={} drafted={} accepted={} without_stream_matches={without}",
                        pass.seq,pass.prefix_len,pass.stream,pass.drafted,pass.accepted);
                }
                for (stream, r) in audit.ranked() {
                    println!("  recall_source stream={stream} atom={} passes={} drafted={} accepted={} mean_q31={} helped={} hurt={} tied={} alone={}",
                        r.atom.map_or_else(|| "unnamed".to_owned(), |id| id.to_string()),
                        r.belief.steps(), r.drafted, r.accepted, r.belief.mean().0, r.helped,r.hurt,r.tied,r.alone);
                }
            }
            match engine {
                EngineName::Reference => println!("  {REFERENCE_LABEL}; the replay ran on a fresh reference executor and says nothing about any model"),
                EngineName::Mlx => println!("  the replay ran every plan again on a fresh MLX engine over {}", model.display()),
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!(
                "om-server: run NOT verified (dir={}): {e}",
                run_dir.display()
            );
            ExitCode::FAILURE
        }
    }
}

/// What the engine's label says of the draft lane; nothing without one.
fn lane_words(lane: Option<&DraftLane>) -> String {
    let Some(lane) = lane else {
        return String::new();
    };
    let length = lane.length;
    match &lane.source {
        om_drive::DraftSource::Session => format!("; draft lane lookup on ({length:?})"),
        om_drive::DraftSource::Recall(r) => format!("; draft lane recall on ({length:?}, {r:?})"),
        om_drive::DraftSource::Counted(c) => format!("; draft lane counted on ({c})"),
        om_drive::DraftSource::CountedAtOpen(_) => {
            "; draft lane counted, its prices measured at the start".to_owned()
        }
    }
}

/// Starts the backend of an attached engine. The words say what it is.
fn start(
    attached: AttachedEngine,
    device: Option<&om_engine_ir::substrate::Accelerator>,
    run_dir: &std::path::Path,
) -> (String, Result<(Backend, EngineHandle), om_ir::OmError>) {
    match attached {
        AttachedEngine::Reference(pair, config) => {
            let (identity, spec) = *pair;
            let label = format!("{REFERENCE_LABEL}{}", lane_words(config.draft.as_ref()));
            (label, reference::start(identity, spec, config, run_dir))
        }
        AttachedEngine::Mlx(attached, config) => (
            format!(
                "MLX executor, {} (weights_digest={}, proven by {}){}",
                attached.proof.name,
                attached.proof.weights_digest,
                attached.device_proof.row,
                lane_words(config.draft.as_ref())
            ),
            mlx::start(*attached, device, &config, run_dir),
        ),
    }
}

/// The protocols of the start line.
fn spoken(tls: bool) -> &'static str {
    if tls {
        "TLS 1.3 only: HTTP/1.1 and h2"
    } else {
        "HTTP/1.1 and h2c"
    }
}

/// What `om-server` prints on stderr once its engine is up, in order: the
/// start line; the note that the depth asked is not the depth served, when
/// it is not (packet F3-CAPTURE; a run asked 1 under a reason gets no note,
/// and `GET /v1/engine` names the reason either way); the MLX attach facts.
fn start_lines(
    bound: SocketAddr,
    spoken: &str,
    label: &str,
    i: &om_server::BackendInfo,
) -> Vec<String> {
    let mut lines = vec![format!(
        "om-server: listening on {bound} ({spoken}); engine: {label}; \
         driven through om-drive (regulator={}, pages={}, page_tokens={}, max_running={}, \
         token_budget={}, max_waiting={}, ingress={}, pipeline_depth={}); run record -> {} at shutdown; activation={}",
        i.regulator,
        i.pages,
        i.page_tokens,
        i.max_running,
        i.token_budget,
        i.max_waiting,
        i.ingress,
        i.pipeline_depth,
        i.run_dir,
        i.activation
    )];
    if let Some(why) = i.no_step_ahead {
        if i.pipeline_depth_asked != i.pipeline_depth {
            lines.push(format!(
                "om-server: --pipeline-depth {} served as {}: this configuration can \
                 never plan a step ahead ({why}), so no step capture",
                i.pipeline_depth_asked, i.pipeline_depth
            ));
        }
    }
    if i.sched_policy != om_drive::SchedPolicy::FcfsLazyLru.name() {
        lines.push(format!(
            "om-server: scheduler policy {} (--sched-policy)",
            i.sched_policy
        ));
    }
    if let Some(d) = &i.draft {
        lines.push(format!(
            "om-server: draft lane {} (source: {})",
            d.value, d.source
        ));
    }
    if let om_server::EngineKind::Mlx { facts, .. } = &i.kind {
        for f in facts {
            lines.push(format!(
                "om-server: attached with {}={} (source: {})",
                f.name, f.value, f.source
            ));
        }
    }
    lines
}

/// A certificate is renewed every few weeks and a server that holds a model
/// is not started again for it: on SIGHUP the two files are read again. A
/// pair that is not taken leaves the old one in use and is said so.
#[cfg(unix)]
fn read_again_on_sighup(tls: Arc<TlsEdge>) {
    use std::io::Write;
    use tokio::signal::unix::{signal, SignalKind};
    let mut hangup = match signal(SignalKind::hangup()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("om-server: cannot install the SIGHUP handler: {e}; a renewed certificate needs a restart");
            return;
        }
    };
    tokio::spawn(async move {
        while hangup.recv().await.is_some() {
            let said = match tls.reload() {
                Ok(()) => format!(
                    "tls: files read again; certificate sha256 {}",
                    tls.certificate()
                ),
                Err(e) => format!(
                    "{e}; the certificate in use stays (sha256 {})",
                    tls.certificate()
                ),
            };
            // `eprintln!` panics where the error stream is gone, and this task
            // would end with it.
            let _ = writeln!(std::io::stderr(), "om-server: {said}");
        }
    });
}

async fn run(
    listen: SocketAddr,
    machine: om_engine_ir::substrate::Substrate,
    accelerator: intel::AcceleratorAnswer,
    text: Option<Arc<TextEdge>>,
    engine: Option<(PathBuf, AttachedEngine)>,
    relay: Option<Arc<Relay>>,
    (gate, hosts, tls): (Option<Arc<Gate>>, HostPolicy, Option<Arc<TlsEdge>>),
) -> ExitCode {
    let listener = match TcpListener::bind(listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("om-server: cannot listen on {listen}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let spoken = spoken(tls.is_some());
    let (engine, label, backend, start_lines) = match engine {
        None if relay.is_some() => {
            let r = relay.as_ref().expect("checked by the guard");
            let c = r.config();
            let bound = listener.local_addr().unwrap_or(listen);
            let source = match &c.mode {
                RelayMode::Live {
                    url,
                    bearer,
                    timeout,
                } => format!(
                    "live -> {} (timeout {} s, bearer token {})",
                    url.display(),
                    timeout.as_secs(),
                    if bearer.is_some() { "set" } else { "not set" }
                ),
                RelayMode::Replay { from } => {
                    format!("replay of {} (nothing is called)", from.display())
                }
            };
            let line = format!(
                "om-server: listening on {bound} ({spoken}); no engine in this process; \
                 relay: {source}; model {}; context_window {}; record -> {}",
                c.model,
                c.context_window,
                c.run_dir.display()
            );
            (EngineHandle::unlinked(), String::new(), None, vec![line])
        }
        None => {
            let bound = listener.local_addr().unwrap_or(listen);
            let line = format!(
                "om-server: listening on {bound} ({spoken}); engine not linked (hole H-ENGINE-01)"
            );
            (EngineHandle::unlinked(), String::new(), None, vec![line])
        }
        Some((run_dir, attached)) => {
            let device = match &accelerator {
                intel::AcceleratorAnswer::Device(a) => Some(a),
                _ => None,
            };
            let (label, started) = match start(attached, device, &run_dir) {
                (label, Ok(x)) => (label, x),
                (label, Err(e)) => {
                    eprintln!("om-server: cannot start the engine ({label}): {e}");
                    return ExitCode::FAILURE;
                }
            };
            let (backend, engine) = started;
            let bound = listener.local_addr().unwrap_or(listen);
            let lines = engine
                .backend_info()
                .map_or(Vec::new(), |i| start_lines(bound, spoken, &label, i));
            (engine, label, Some(backend), lines)
        }
    };
    // Taken before the start line is said: whoever waits for that line may
    // stop the server at once, and its records must still be closed.
    #[cfg(unix)]
    let term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate());
    for line in start_lines {
        eprintln!("{line}");
    }
    let shutdown = async {
        // Stop on ctrl-c or on SIGTERM (what a process manager sends).
        #[cfg(unix)]
        {
            match term {
                Ok(mut term) => {
                    tokio::select! {
                        r = tokio::signal::ctrl_c() => {
                            if let Err(e) = r {
                                eprintln!("om-server: cannot wait for ctrl-c: {e}; waiting for SIGTERM only");
                                term.recv().await;
                            }
                        }
                        _ = term.recv() => {}
                    }
                    return;
                }
                Err(e) => {
                    eprintln!("om-server: cannot install the SIGTERM handler: {e}; ctrl-c only")
                }
            }
        }
        if let Err(e) = tokio::signal::ctrl_c().await {
            eprintln!("om-server: cannot wait for ctrl-c: {e}; running until killed");
            std::future::pending::<()>().await;
        }
    };
    let cfg = ServerConfig {
        machine: Some(machine),
        accelerator: Some(accelerator),
        text,
        relay: relay.clone(),
        auth: gate.clone(),
        origin: hosts,
        tls,
        ..ServerConfig::default()
    };
    let served = serve(listener, engine, cfg, shutdown).await;
    if let Some(r) = &relay {
        let (head, count) = r.state();
        let head: String = head.iter().map(|b| format!("{b:02x}")).collect();
        let dir = r.config().run_dir.display().to_string();
        eprintln!("om-server: relay record: exchanges={count} head={head} dir={dir}");
        eprintln!("om-server: check it with: om-server relay-verify {dir}");
    }
    let mut code = match &served {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("om-server: {e}");
            ExitCode::FAILURE
        }
    };
    // The gate shuts with its log: a connection that outlived the drain is
    // refused from here on, so the head stays the last decision's.
    if let Some(gate) = &gate {
        let finished = gate.finish();
        let (decisions, head) = gate.head();
        eprintln!("om-server: auth: {decisions} decisions, head {head}");
        let unrecorded = gate.unrecorded();
        if unrecorded > 0 {
            eprintln!(
                "om-server: auth: {unrecorded} more requests with no right credential came \
                 faster than {} a second and were counted, not recorded",
                gate.rate().per_second
            );
        }
        if let Err(e) = finished {
            eprintln!("om-server: {e}");
            code = ExitCode::FAILURE;
        }
    }
    // The record is written whether or not the drain timed out: what ran is
    // what the record says.
    if let Some(backend) = backend {
        let width_file = backend.width_file();
        match backend.shutdown().await {
            Ok(end) => {
                if let Some(rec) = end.record {
                    eprintln!(
                        "om-server: run record written to {} ({label})",
                        rec.dir.display()
                    );
                    eprintln!("om-server: manifest digest {}", rec.digest);
                    eprintln!(
                        "om-server: run: steps={} steps_failed={} tokens_out={} submitted={} refused={} ended={}",
                        end.stats.steps,
                        end.stats.steps_failed,
                        end.stats.tokens_out,
                        end.stats.submitted,
                        end.stats.refused,
                        end.stats.ended
                    );
                    let o = end.overlap;
                    eprintln!(
                        "om-server: steps enqueued ahead: overlap={} enqueued={} used={} dropped={}",
                        if o.on { "on" } else { "off" },
                        o.enqueued,
                        o.used,
                        o.dropped
                    );
                    let s = end.states;
                    eprintln!(
                        "om-server: recurrent states: kept_as_arrays={} written_to_the_pool_later={} digested_in_place={}",
                        s.kept, s.settled, s.leased
                    );
                    eprintln!(
                        "om-server: several sequences in one pass: passes={} rows={}",
                        end.rows.0, end.rows.1
                    );
                    if let Some(f) = width_file {
                        match f.merge_run(&rec) {
                            Ok(n) => eprintln!(
                                "om-server: width costs: {n} widths measured, file {}",
                                f.path().display()
                            ),
                            Err(e) => {
                                eprintln!("om-server: {e}");
                                code = ExitCode::FAILURE;
                            }
                        }
                    }
                    let p = end.step_program;
                    eprintln!(
                        "om-server: step program: mode={} programs={} steps={} traces={} stacked={}",
                        mlx::step_program_name(p.mode),
                        p.programs,
                        p.steps,
                        p.traces,
                        p.stacked
                    );
                    if let Some((st, times)) = &end.restore {
                        eprintln!(
                            "om-server: restore points: spilled={} spilled_bytes={} restored={} restored_bytes={} cleared={} cleared_bytes={} spilled_pages={} spilled_page_bytes={} restored_pages={} restored_page_bytes={} dropped={} dropped_bytes={} peak_bytes={}",
                            st.spilled, st.spilled_bytes, st.restored, st.restored_bytes, st.cleared, st.cleared_bytes,
                            st.spilled_pages, st.spilled_page_bytes, st.restored_pages, st.restored_page_bytes,
                            st.dropped, st.dropped_bytes, st.peak_bytes
                        );
                        // PR-OFF-1 H-OFF-2: one line per checkpoint spill and
                        // restore, in order, for the last ones the store kept (`io=spill|restore`); revision 3
                        // adds the page files as `io=page-spill|page-restore`,
                        // which the H-OFF-2 lines never match.
                        for t in times {
                            let io = match (t.kind, t.spill) {
                                (om_drive::restore::Kind::Snapshot, true) => "spill",
                                (om_drive::restore::Kind::Snapshot, false) => "restore",
                                (om_drive::restore::Kind::Page, true) => "page-spill",
                                (om_drive::restore::Kind::Page, false) => "page-restore",
                            };
                            eprintln!("om-server: restore point io={io} ns={}", t.nanos);
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("om-server: the run did not close: {e}");
                code = ExitCode::FAILURE;
            }
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Command, String> {
        parse_args(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn the_usage_lines_of_the_mlx_engine_name_the_piece_flag() {
        let (_, mlx) = USAGE.split_once("[--engine mlx ").unwrap();
        let (mlx, _) = mlx.split_once("om-server verify-run").unwrap();
        assert!(mlx.contains("[--piece-tokens N|page]"), "{mlx}");
    }

    #[test]
    fn an_auth_log_inside_the_run_folder_is_refused_however_it_is_spelled() {
        let here = std::env::current_dir().unwrap();
        let absolute = here.join("p/auth.log");
        for log in [
            "p/auth.log",
            "./p/auth.log",
            "p//./auth.log",
            absolute.to_str().unwrap(),
        ] {
            for run_dir in ["p", "./p", "p/"] {
                let args = AuthArgs {
                    principals: Some("principals".into()),
                    log: Some(log.into()),
                    ..AuthArgs::default()
                };
                let said = args.checked(Some(Path::new(run_dir))).map(|_| ());
                assert!(
                    said.as_ref().is_err_and(|e| e.contains("inside --run-dir")),
                    "{log} under {run_dir}: {said:?}"
                );
            }
        }
    }

    #[test]
    fn decisions_parses_and_needs_a_run_dir() {
        assert_eq!(
            parse(&["decisions", "--run-dir", "/r"]),
            Ok(Command::Decisions {
                run_dir: "/r".into()
            })
        );
        assert!(parse(&["decisions"]).unwrap_err().contains("--run-dir"));
        assert!(parse(&["decisions", "--run-dir", "/r", "--x"])
            .unwrap_err()
            .contains("unknown argument"));
    }

    #[test]
    fn readout_parses_and_a_ledger_needs_all_five_numbers() {
        assert_eq!(
            parse(&["readout", "--run-dir", "/r"]),
            Ok(Command::Readout {
                run_dir: "/r".into(),
                ledger: None
            })
        );
        assert_eq!(
            parse(&["readout", "--run-dir", "/r", "--ledger", "0.1,0.02,5,0.7,1"]),
            Ok(Command::Readout {
                run_dir: "/r".into(),
                ledger: Some(om_drive::ledger::LedgerParams {
                    rho: 0.1,
                    drive: 0.02,
                    threshold: 5.0,
                    octave: 0.7,
                    amplitude: 1.0
                })
            })
        );
        let e = parse(&["readout", "--run-dir", "/r", "--ledger", "0.1,0.02,5"]).unwrap_err();
        assert!(
            e.contains("need five numbers") && e.contains("no defaults"),
            "{e}"
        );
        let e = parse(&["readout", "--run-dir", "/r", "--ledger", "0.1,x,5,0.7,1"]).unwrap_err();
        assert!(e.starts_with("--ledger 0.1,x,5,0.7,1:"), "{e}");
        assert!(parse(&["readout"]).unwrap_err().contains("--run-dir"));
    }

    #[test]
    fn arguments_parse_and_bad_ones_say_what_is_wrong() {
        let default: SocketAddr = "127.0.0.1:4800".parse().unwrap();
        assert_eq!(
            parse(&[]),
            Ok(Command::Serve {
                listen: default,
                auth: AuthArgs::default(),
                edge_threads: EdgeThreads::Auto,
                tokenizer_dir: None,
                engine: None
            })
        );
        assert_eq!(
            parse(&["--edge-threads", "3", "--listen", "0.0.0.0:9000"]),
            Ok(Command::Serve {
                listen: "0.0.0.0:9000".parse().unwrap(),
                auth: AuthArgs::default(),
                edge_threads: EdgeThreads::Fixed(3),
                tokenizer_dir: None,
                engine: None
            })
        );
        assert_eq!(
            parse(&["--tokenizer-dir", "/m/q"]),
            Ok(Command::Serve {
                listen: default,
                auth: AuthArgs::default(),
                edge_threads: EdgeThreads::Auto,
                tokenizer_dir: Some("/m/q".into()),
                engine: None
            })
        );
        assert_eq!(
            parse(&["--tokenizer-dir"]),
            Err("--tokenizer-dir needs a directory".into())
        );
        assert_eq!(
            parse(&[
                "ids",
                "--tokenizer-dir",
                "/m",
                "--text",
                "t.md",
                "--max-bytes",
                "160000",
                "--count",
                "32784",
                "--out",
                "o.u32"
            ]),
            Ok(Command::Ids {
                tokenizer_dir: PathBuf::from("/m"),
                text: PathBuf::from("t.md"),
                max_bytes: 160_000,
                count: 32_784,
                out: PathBuf::from("o.u32"),
            })
        );
        assert_eq!(
            parse(&["ids", "--text", "t.md"]),
            Err("ids needs --tokenizer-dir DIR".to_string())
        );
        assert_eq!(
            parse(&["ids", "--count", "0"]),
            Err("--count 0: need a count >= 1".to_string())
        );
        assert_eq!(
            parse(&["tap", "--model", "/m", "--steps", "8", "--out", "o", "p1", "p2"]),
            Ok(Command::Tap(TapArgs {
                model: PathBuf::from("/m"),
                out: PathBuf::from("o"),
                steps: 8,
                unjudged: false,
                prompts: vec![PathBuf::from("p1"), PathBuf::from("p2")],
            }))
        );
        assert_eq!(
            parse(&["tap", "--model", "/m", "--steps", "8", "--out", "o"]),
            Err("tap needs one or more prompt files".to_string())
        );
        assert_eq!(parse(&["intel"]), Ok(Command::Intel(None)));
        assert_eq!(parse(&["--help"]), Ok(Command::Help));
        assert_eq!(
            parse(&["--edge-threads", "0"]),
            Err("--edge-threads 0: need auto or a count >= 1".into())
        );
        assert_eq!(
            parse(&["intel", "now"]),
            Err("intel: unknown argument now".into())
        );
        assert_eq!(parse(&["--fast"]), Err("unknown argument --fast".into()));
    }

    #[test]
    fn a_draft_lane_is_named_or_the_default_of_the_mlx_engine() {
        let base = ["--engine", "reference", "--model", "/m", "--run-dir", "/r"];
        let draft_of = |extra: &[&str]| {
            let mut a = base.to_vec();
            a.extend(extra);
            match parse(&a) {
                Ok(Command::Serve {
                    engine:
                        Some(EngineArgs {
                            config: EngineConfig::Reference(c),
                            ..
                        }),
                    ..
                }) => Ok(c.draft),
                Ok(other) => panic!("not a reference serve: {other:?}"),
                Err(e) => Err(e),
            }
        };
        assert_eq!(draft_of(&[]), Ok(None));
        assert_eq!(
            draft_of(&["--draft", "lookup"]),
            Ok(Some(DraftLane {
                length: DraftLength::MatchLength,
                source: om_drive::DraftSource::Session,
                efe_beta: None,
            }))
        );
        // Either order.
        assert_eq!(
            draft_of(&["--draft-len", "4", "--draft", "lookup"]),
            Ok(Some(DraftLane {
                length: DraftLength::Fixed(4),
                source: om_drive::DraftSource::Session,
                efe_beta: None,
            }))
        );
        // Packet J-10e: β rides on the lane, converted once to Q32.31.
        assert_eq!(
            draft_of(&["--draft", "lookup", "--efe-beta", "0.5"]),
            Ok(Some(DraftLane {
                length: DraftLength::MatchLength,
                source: om_drive::DraftSource::Session,
                efe_beta: Some(om_ir::q32::Q32_31::HALF),
            }))
        );
        assert_eq!(
            draft_of(&["--efe-beta", "1"]),
            Err("--efe-beta belongs to --draft lookup or --draft recall".into())
        );
        for bad in ["-1", "nan", "inf", "x"] {
            let e = draft_of(&["--draft", "lookup", "--efe-beta", bad]).unwrap_err();
            assert!(
                e.contains("need a decimal from 0 to below 1e9"),
                "{bad}: {e}"
            );
        }
        assert_eq!(
            draft_of(&["--draft", "mtp"]),
            Err(
                "--draft mtp: need off, lookup, recall or counted; no other draft lane exists"
                    .into()
            )
        );
        assert_eq!(
            draft_of(&["--draft-len", "4"]),
            Err("--draft-len 4 belongs to --draft lookup or --draft recall".into())
        );
        assert_eq!(
            draft_of(&["--draft", "lookup", "--draft-len", "300"]),
            Err("--draft-len 300: need a count from 1 to 16".into())
        );
        for n in ["0", "17"] {
            let e = draft_of(&["--draft", "lookup", "--draft-len", n]).unwrap_err();
            assert!(
                e.contains("drive.lane") && e.contains(&format!("draft_len={n}")),
                "{e}"
            );
        }
        // Lane R (packet TORUS-RECALL): the store file is read and bound.
        let dir = std::env::temp_dir().join(format!("om-recall-flags-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ids = dir.join("s0.ids");
        let raw: Vec<u8> = [1u32, 2, 3, 4, 5, 1, 2, 3, 6]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        std::fs::write(&ids, &raw).unwrap();
        let file = dir.join("store.omr");
        let text = recall_store_build(&file, std::slice::from_ref(&ids), None, None).unwrap();
        assert!(
            text.contains("streams: 1") && text.contains("tokens: 9"),
            "{text}"
        );
        assert!(
            recall_store_build(&file, std::slice::from_ref(&ids), None, None)
                .unwrap_err()
                .contains("exists")
        );
        std::fs::write(dir.join("odd.ids"), [1u8, 2, 3]).unwrap();
        assert!(
            recall_store_build(&dir.join("x.omr"), &[dir.join("odd.ids")], None, None)
                .unwrap_err()
                .contains("not a whole number")
        );
        let f = file.to_str().unwrap();
        match draft_of(&["--draft", "recall", "--recall-store", f]) {
            Ok(Some(DraftLane {
                length: DraftLength::MatchLength,
                source: om_drive::DraftSource::Recall(r),
                efe_beta: None,
            })) => {
                assert_eq!(r.rule, RECALL_DEFAULT_RULE);
                let want = om_torus::recall_store::Store::decode(&std::fs::read(&file).unwrap())
                    .unwrap()
                    .digest();
                assert_eq!(r.store.digest(), want);
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            draft_of(&["--recall-rule", "torus", "--draft", "recall", "--recall-store", f, "--draft-len", "2"]),
            Ok(Some(DraftLane { length: DraftLength::Fixed(2), source: om_drive::DraftSource::Recall(r), efe_beta: None }))
                if r.rule == om_torus::recall_store::Rule::Torus
        ));
        // Packet POOLS: the prices ride on lane R, under rule freq only.
        let pooled = |v: &str, more: &[&str]| {
            let mut a = vec!["--draft", "recall", "--recall-store", f, "--draft-pools", v];
            a.extend(more);
            draft_of(&a)
        };
        match pooled("3=216,1=163", &[]) {
            Ok(Some(DraftLane {
                source: om_drive::DraftSource::Recall(r),
                ..
            })) => {
                let price = |length, hundredths| Price { length, hundredths };
                assert_eq!(r.pools, Some(vec![price(3, 216), price(1, 163)]));
            }
            other => panic!("{other:?}"),
        }
        for (v, more, says) in [
            ("3:216", &[][..], "need lengths and their prices"),
            ("1=163,3=216", &[], "not strictly descending"),
            ("3=99", &[], "below a plain step"),
            ("3=400", &[], "can never be paid back"),
            ("17=200", &[], "outside 1..=16"),
            ("3=216", &["--recall-rule", "torus"], "under read rule freq"),
            ("3=216", &["--efe-beta", "1"], "under read rule freq, alone"),
            ("3=216", &["--draft-len", "2"], "on lengths the lane drafts"),
        ] {
            let e = pooled(v, more).unwrap_err();
            assert!(e.contains(says), "{v} {more:?}: {e}");
        }
        assert_eq!(
            draft_of(&["--draft", "lookup", "--draft-pools", "3=216"]),
            Err("--draft-pools belongs to --draft recall".into())
        );
        // Rule scope needs the store's byte table; a store written without
        // --tokenizer-dir has none and is refused, naming the fix.
        let e = draft_of(&[
            "--draft",
            "recall",
            "--recall-store",
            f,
            "--recall-rule",
            "scope",
        ])
        .unwrap_err();
        assert!(
            e.contains("has no byte table") && e.contains("--tokenizer-dir"),
            "{e}"
        );
        assert_eq!(
            draft_of(&["--draft", "recall"]),
            Err("--draft recall needs --recall-store FILE (a store written by om-server recall-store)".into())
        );
        assert_eq!(
            draft_of(&["--draft", "lookup", "--recall-store", f]),
            Err("--recall-store belongs to --draft recall".into())
        );
        assert_eq!(
            draft_of(&["--recall-rule", "torus"]),
            Err("--recall-rule belongs to --draft recall".into())
        );
        assert_eq!(
            draft_of(&[
                "--draft",
                "recall",
                "--recall-store",
                f,
                "--recall-rule",
                "nearest"
            ]),
            Err("--recall-rule nearest: need recent, freq, torus, flat or scope".into())
        );
        assert_eq!(
            draft_of(&["--draft", "recall", "--draft", "lookup"]),
            Err("--draft lookup: --draft recall was given; one lane only".into())
        );
        let e =
            draft_of(&["--draft", "recall", "--recall-store", ids.to_str().unwrap()]).unwrap_err();
        assert!(
            e.contains("not a recall store") && e.contains("magic"),
            "{e}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        // Packet SPEC-D8: lane N and what its steps cost, which it needs and
        // no other lane takes; om-drive refuses prices that cannot pay.
        let prices = "3=180,1=127,after=36";
        let counted = || DraftLane {
            length: DraftLength::MatchLength,
            source: om_drive::DraftSource::Counted(om_drive::CountedLane {
                prices: vec![
                    Price {
                        length: 3,
                        hundredths: 180,
                    },
                    Price {
                        length: 1,
                        hundredths: 127,
                    },
                ],
                after: 36,
            }),
            efe_beta: None,
        };
        let flags = ["--draft", "counted", "--draft-prices", prices];
        assert_eq!(draft_of(&flags), Ok(Some(counted())));
        assert_eq!(
            lane_words(Some(&counted())),
            format!("; draft lane counted on ({prices})")
        );
        // Packet DRAFT-ON: without prices they are measured at the start.
        let at_open = DraftLane::counted_at_open();
        assert_eq!(draft_of(&["--draft", "counted"]), Ok(Some(at_open.clone())));
        assert!(lane_words(Some(&at_open)).contains("measured at the start"));
        assert_eq!(draft_of(&["--draft", "off"]), Ok(None));
        for (args, says) in [
            (&flags[2..], "belongs to --draft counted"),
            (
                &["--draft", "off", "--draft-len", "2"],
                "belongs to --draft lookup",
            ),
            (&["--draft", "off", "--draft", "counted"], "one lane only"),
            (
                &["--draft", "counted", "--draft-len", "2"],
                "chooses its lengths by its prices",
            ),
            (
                &["--draft", "lookup", "--draft-prices", prices],
                "belongs to --draft counted",
            ),
            (
                &["--draft", "counted", "--draft-prices", "3=180,1=127"],
                "then what the step after a draft costs more",
            ),
            (
                &["--draft", "counted", "--draft-prices", "3=400,after=36"],
                "can never be paid back",
            ),
            (
                &[&flags[..], &["--draft-len", "2"]].concat(),
                "chooses its lengths by its prices",
            ),
        ] {
            let e = draft_of(args).unwrap_err();
            assert!(e.contains(says), "{args:?}: {e}");
        }
        // Either engine takes a lane; without one there is nothing to draft.
        let mlx = ["--engine", "mlx", "--model", "/m", "--run-dir", "/r"];
        let served = |args: &[&str]| match parse(&[&mlx[..], args].concat()) {
            Ok(Command::Serve {
                engine:
                    Some(EngineArgs {
                        config: EngineConfig::Mlx(c),
                        ..
                    }),
                ..
            }) => c.draft,
            other => panic!("{other:?}"),
        };
        assert_eq!(served(&flags), Some(counted()));
        // Packet DRAFT-ON: on by default where it is built and checking is
        // cheap, everywhere or off when asked.
        assert_eq!(served(&[]), Some(DraftLane::counted_where_cheap()));
        assert_eq!(served(&["--draft", "counted"]), Some(at_open));
        assert_eq!(served(&["--draft", "off"]), None);
        assert_eq!(served(&["--step-program", "compiled"]), None);
        assert_eq!(served(&["--math", "fixed"]), None);
        assert_eq!(served(&["--pipeline-depth", "2"]), None);
        assert_eq!(
            parse(&["--draft", "lookup"]),
            Err(
                "--draft belongs to --engine; without it no engine is linked (hole H-ENGINE-01)"
                    .into()
            )
        );
        let digest = "ab".repeat(32);
        let verify = |extra: &[&str]| {
            let mut a = vec![
                "verify-run",
                "--run-dir",
                "/r",
                "--manifest-digest",
                &digest,
                "--model",
                "/m",
            ];
            a.extend(extra);
            parse(&a)
        };
        assert!(matches!(
            verify(&["--draft", "lookup", "--draft-len", "2"]),
            Ok(Command::VerifyRun {
                draft: Some(DraftLane {
                    length: DraftLength::Fixed(2),
                    source: om_drive::DraftSource::Session,
                    efe_beta: None,
                }),
                ..
            })
        ));
        // A run under an expected free energy could not be verified before
        // 2026-12-26: verify-run listed the flag and did not take it.
        assert!(matches!(
            verify(&["--draft", "lookup", "--efe-beta", "0.5"]),
            Ok(Command::VerifyRun {
                draft: Some(DraftLane {
                    efe_beta: Some(om_ir::q32::Q32_31::HALF),
                    ..
                }),
                ..
            })
        ));
        assert!(matches!(
            verify(&[&["--engine", "mlx"][..], &flags[..]].concat()),
            Ok(Command::VerifyRun { draft: Some(lane), .. }) if lane == counted()
        ));
    }

    #[test]
    fn the_start_line_says_when_the_depth_asked_is_not_served() {
        // Packet F3-CAPTURE (review N4): the note follows the start line only
        // when the depth asked is not the one served, and names the reason.
        let info = |asked, served, why| om_server::BackendInfo {
            kind: om_server::EngineKind::Reference,
            regulator: "shadow",
            identity: String::new(),
            activation: "a1".to_string(),
            draft: None,
            run_dir: "/r".to_string(),
            pages: 256,
            page_tokens: 16,
            max_running: 4,
            max_waiting: 64,
            token_budget: 64,
            max_positions: None,
            prefix: "pages",
            pipeline_depth: served,
            pipeline_depth_asked: asked,
            no_step_ahead: why,
            sched_policy: "fcfs-lazy-lru",
            ingress: 64,
            faults: Arc::default(),
            liveness: om_server::engine::Liveness::default(),
            record: None,
        };
        let bound: SocketAddr = "127.0.0.1:9".parse().unwrap();
        let lines = start_lines(bound, spoken(false), "L", &info(2, 1, Some("draft_lane")));
        assert_eq!(lines.len(), 2, "{lines:#?}");
        assert!(
            lines[0]
                .starts_with("om-server: listening on 127.0.0.1:9 (HTTP/1.1 and h2c); engine: L;")
                && lines[0].contains("pipeline_depth=1)")
                && lines[0].ends_with("; activation=a1"),
            "{}",
            lines[0]
        );
        assert_eq!(
            lines[1],
            "om-server: --pipeline-depth 2 served as 1: this configuration can never plan \
             a step ahead (draft_lane), so no step capture"
        );
        // Served as asked: no note, with a reason (asked 1) or without.
        for (asked, served, why) in [(1, 1, Some("recurrent_layers")), (2, 2, None), (1, 1, None)] {
            let lines = start_lines(bound, spoken(true), "L", &info(asked, served, why));
            assert_eq!(lines.len(), 1, "{lines:#?}");
            assert!(lines[0].contains(&format!("pipeline_depth={served})")));
            assert!(lines[0].contains(" (TLS 1.3 only: HTTP/1.1 and h2); "));
        }
    }

    #[test]
    fn the_sched_policy_is_named_and_reaches_either_engine() {
        // Packet SC-7: the default is the policy every run before the flag
        // took; each name reaches the engine's config; any other is refused.
        assert_eq!(
            ReferenceConfig::default().sched_policy,
            om_drive::SchedPolicy::FcfsLazyLru
        );
        assert_eq!(
            MlxConfig::default().sched_policy,
            om_drive::SchedPolicy::FcfsLazyLru
        );
        for engine in ["reference", "mlx"] {
            for p in om_drive::SchedPolicy::ALL {
                let Ok(Command::Serve {
                    engine: Some(args), ..
                }) = parse(&[
                    "--engine",
                    engine,
                    "--model",
                    "/m",
                    "--run-dir",
                    "/r",
                    "--sched-policy",
                    p.name(),
                    "--step-cost",
                    "reported",
                ])
                else {
                    panic!("--engine {engine} --sched-policy {} is selected", p.name());
                };
                let got = match args.config {
                    EngineConfig::Reference(c) => c.sched_policy,
                    EngineConfig::Mlx(c) => c.sched_policy,
                };
                assert_eq!(got, p);
            }
        }
        let with = |flag: &str, v: &str| {
            parse(&[
                "--engine",
                "reference",
                "--model",
                "/m",
                "--run-dir",
                "/r",
                flag,
                v,
            ])
        };
        assert_eq!(
            with("--sched-policy", "fcfs-lane+regulated"),
            Err(format!(
                "--sched-policy fcfs-lane+regulated: {SCHED_POLICY_NEEDS}"
            ))
        );
        assert!(with("--step-cost", "table")
            .unwrap_err()
            .starts_with("--step-cost table: a stated cost table is a simulation input"));
        assert_eq!(
            with("--step-cost", "wall"),
            Err("--step-cost wall: need reported".into())
        );
        assert_eq!(
            parse(&["--sched-policy", "fcfs-lane"]),
            Err("--sched-policy belongs to --engine; without it no engine is linked (hole H-ENGINE-01)".into())
        );
    }

    #[test]
    fn the_pipeline_depth_is_one_or_two_and_belongs_to_an_engine() {
        // Packet ASYNC-1: the reference engine runs two steps in flight unless
        // told one; the MLX engine one unless told two.
        assert_eq!(ReferenceConfig::default().pipeline_depth, 2);
        assert_eq!(MlxConfig::default().pipeline_depth, 1);
        for (engine, n) in [("reference", "1"), ("mlx", "2")] {
            let Ok(Command::Serve {
                engine: Some(args), ..
            }) = parse(&[
                "--engine",
                engine,
                "--model",
                "/m",
                "--run-dir",
                "/r",
                "--pipeline-depth",
                n,
            ])
            else {
                panic!("--engine {engine} is selected");
            };
            let depth = match args.config {
                EngineConfig::Reference(c) => c.pipeline_depth,
                EngineConfig::Mlx(c) => c.pipeline_depth,
            };
            assert_eq!(depth.to_string(), n);
        }
        for bad in ["0", "3", "two"] {
            assert_eq!(
                parse(&[
                    "--engine",
                    "reference",
                    "--model",
                    "/m",
                    "--run-dir",
                    "/r",
                    "--pipeline-depth",
                    bad
                ]),
                Err(format!("--pipeline-depth {bad}: need 1 or 2"))
            );
        }
        assert_eq!(
            parse(&["--pipeline-depth", "2"]),
            Err("--pipeline-depth belongs to --engine; without it no engine is linked (hole H-ENGINE-01)".into())
        );
    }

    #[test]
    fn the_reference_engine_is_opt_in_and_its_flags_come_with_it() {
        let default: SocketAddr = "127.0.0.1:4800".parse().unwrap();
        // No flag, no engine.
        assert!(matches!(
            parse(&[]),
            Ok(Command::Serve { engine: None, .. })
        ));
        let Ok(Command::Serve {
            listen,
            engine: Some(args),
            ..
        }) = parse(&["--engine", "reference", "--model", "/m", "--run-dir", "/r"])
        else {
            panic!("the reference engine is selected");
        };
        assert_eq!(listen, default);
        assert_eq!(args.model, PathBuf::from("/m"));
        assert_eq!(args.run_dir, PathBuf::from("/r"));
        assert_eq!(
            args.config,
            EngineConfig::Reference(ReferenceConfig::default())
        );
        assert_eq!(
            ReferenceConfig::default().regulator,
            RegulatorChoice::Shadow
        );
        let Ok(Command::Serve {
            engine: Some(args), ..
        }) = parse(&[
            "--ref-pages",
            "9",
            "--ref-max-running",
            "2",
            "--ref-max-waiting",
            "3",
            "--ref-ingress",
            "5",
            "--regulator",
            "off",
            "--engine",
            "reference",
            "--run-dir",
            "/r",
            "--model",
            "/m",
        ])
        else {
            panic!("the reference engine is selected");
        };
        assert_eq!(
            args.config,
            EngineConfig::Reference(ReferenceConfig {
                pages: 9,
                max_running: 2,
                max_waiting: 3,
                ingress: 5,
                queue: ReferenceConfig::default().queue,
                regulator: RegulatorChoice::Off,
                checkpoint_stride: None,
                prefix: PrefixChoice::Pages,
                draft: None,
                pipeline_depth: 2,
                sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
                width_costs: None,
                restore_points: None,
                checkpoint_every: 1,
            })
        );
        // Acting is not offered, and a reference-only flag alone is refused.
        assert_eq!(
            parse(&[
                "--engine",
                "reference",
                "--model",
                "/m",
                "--run-dir",
                "/r",
                "--regulator",
                "acting"
            ]),
            Err("--regulator acting: the server does not offer acting; need shadow or off".into())
        );
        assert_eq!(
            parse(&[
                "--engine",
                "reference",
                "--model",
                "/m",
                "--run-dir",
                "/r",
                "--device-budget",
                "4GiB"
            ]),
            Err("--device-budget belongs to --engine mlx, not to --engine reference".into())
        );
        assert_eq!(
            parse(&["--regulator", "off"]),
            Err("--regulator belongs to --engine; without it no engine is linked (hole H-ENGINE-01)".into())
        );
        assert_eq!(
            parse(&["--engine", "mlx"]),
            Err("--engine mlx needs --model DIR".into())
        );
        assert!(parse(&["--engine", "real"])
            .unwrap_err()
            .starts_with("--engine real: need mlx"));
        let Ok(Command::Serve {
            engine: Some(args), ..
        }) = parse(&[
            "--engine",
            "mlx",
            "--model",
            "/m",
            "--run-dir",
            "/r",
            "--context",
            "2048",
            "--max-running",
            "8",
            "--max-waiting",
            "9",
            "--working-reserve",
            "2GiB",
            "--device-budget",
            "4GiB",
            "--regulator",
            "off",
            "--overlap",
            "off",
            "--step-program",
            "compiled",
            "--step-profile",
            "--state-residency",
            "off",
        ])
        else {
            panic!("the MLX engine is selected");
        };
        assert_eq!(
            args.config,
            EngineConfig::Mlx(MlxConfig {
                context_tokens: 2048,
                working_reserve_bytes: 2 << 30,
                device_budget_bytes: Some(4 << 30),
                max_running: Some(8),
                max_waiting: 9,
                regulator: RegulatorChoice::Off,
                overlap: false,
                step_program: StepProgram::Compiled,
                step_profile: true,
                state_residency: false,
                ..MlxConfig::default()
            })
        );
        // The prefix choice and the checkpoint stride reach the engine named,
        // whichever order the flags come in.
        for (engine, flags_first) in [("reference", true), ("mlx", false)] {
            let mut args = vec!["--engine", engine, "--model", "/m", "--run-dir", "/r"];
            let flags = ["--prefix", "dag", "--checkpoint-stride", "3"];
            if flags_first {
                args.splice(0..0, flags);
            } else {
                args.extend(flags);
            }
            let Ok(Command::Serve {
                engine: Some(args), ..
            }) = parse(&args)
            else {
                panic!("{engine} is selected");
            };
            match args.config {
                EngineConfig::Reference(c) => {
                    assert_eq!(
                        (c.prefix, c.checkpoint_stride),
                        (PrefixChoice::Dag, Some(3))
                    );
                }
                EngineConfig::Mlx(c) => {
                    assert_eq!(
                        (c.prefix, c.checkpoint_stride),
                        (PrefixChoice::Dag, Some(3))
                    );
                }
            }
        }
        // Packet PIECE-SERVE: `--piece-tokens` reaches the MLX engine as asked,
        // a count or a page; nothing at all is the plan's default; it belongs
        // to the MLX engine.
        let piece = |v: &str| {
            parse(&[
                "--engine",
                "mlx",
                "--model",
                "/m",
                "--run-dir",
                "/r",
                "--piece-tokens",
                v,
            ])
        };
        for (v, want) in [
            ("256", mlx::PieceChoice::Tokens(256)),
            ("page", mlx::PieceChoice::Page),
        ] {
            let Ok(Command::Serve {
                engine: Some(args), ..
            }) = piece(v)
            else {
                panic!("--piece-tokens {v} is taken");
            };
            assert_eq!(
                args.config,
                EngineConfig::Mlx(MlxConfig {
                    piece: Some(want),
                    // On by default (packet DRAFT-ON).
                    draft: Some(DraftLane::counted_where_cheap()),
                    ..MlxConfig::default()
                })
            );
        }
        assert_eq!(MlxConfig::default().piece, None);
        for v in ["0", "pages", "-1"] {
            assert_eq!(
                piece(v),
                Err(format!("--piece-tokens {v}: need a count >= 1"))
            );
        }
        assert_eq!(
            parse(&[
                "--engine",
                "reference",
                "--model",
                "/m",
                "--run-dir",
                "/r",
                "--piece-tokens",
                "512"
            ]),
            Err("--piece-tokens belongs to --engine mlx, not to --engine reference".into())
        );
        assert_eq!(PrefixChoice::parse("pages"), Ok(PrefixChoice::Pages));
        assert_eq!(PrefixChoice::parse("off"), Ok(PrefixChoice::Off));
        assert_eq!(
            parse(&["--engine", "mlx", "--model", "/m", "--prefix", "all"]),
            Err("--prefix all: need off, pages or dag".into())
        );
        assert_eq!(
            parse(&[
                "verify-run",
                "--run-dir",
                "/r",
                "--manifest-digest",
                &"ab".repeat(32),
                "--model",
                "/m"
            ]),
            Ok(Command::VerifyRun {
                engine: EngineName::Reference,
                run_dir: "/r".into(),
                manifest_digest: Some([0xab; 32]),
                model: "/m".into(),
                // Packet DRAFT-ON: the lane the record states.
                draft: Some(DraftLane::counted_at_open()),
                step_program: StepProgram::Off,
                math: Math::Library,
                recurrence: None,
            })
        );
    }

    #[test]
    fn gpu_throughput_is_an_automatic_mlx_serving_width() {
        let flags = [
            "--engine",
            "mlx",
            "--model",
            "/m",
            "--run-dir",
            "/r",
            "--gpu-throughput",
        ];
        let Ok(Command::Serve {
            engine: Some(args), ..
        }) = parse(&flags)
        else {
            panic!("expected MLX");
        };
        assert!(matches!(
            args.config,
            EngineConfig::Mlx(MlxConfig {
                gpu_throughput: true,
                max_running: None,
                ..
            })
        ));
        assert!(parse(&[&flags[..], &["--max-running", "4"]].concat()).is_err());
        assert!(parse(&[
            "--engine",
            "reference",
            "--model",
            "/m",
            "--run-dir",
            "/r",
            "--gpu-throughput"
        ])
        .is_err());
        assert!(matches!(
            parse(&[
                "intel",
                "--model",
                "/m",
                "--purpose",
                "serve",
                "--gpu-throughput"
            ]),
            Ok(Command::Intel(Some(intel::ModelRequest {
                gpu_throughput: true,
                ..
            })))
        ));
        assert!(parse(&[
            "intel",
            "--model",
            "/m",
            "--purpose",
            "verify",
            "--gpu-throughput"
        ])
        .is_err());
    }

    #[test]
    fn intel_with_a_model_takes_what_is_stated_and_assumes_nothing() {
        assert_eq!(
            parse(&["intel", "--model", "/m/q"]),
            Ok(Command::Intel(Some(intel::ModelRequest {
                dir: "/m/q".into(),
                purpose: None,
                context_tokens: None,
                device_budget_bytes: None,
                working_reserve_bytes: None,
                max_running: None,
                gpu_throughput: false,
                checkpoint_stride: None,
                hash_weights: false,
            })))
        );
        assert_eq!(
            parse(&[
                "intel",
                "--purpose",
                "serve",
                "--context",
                "8192",
                "--device-budget",
                "5GiB",
                "--working-reserve",
                "512MiB",
                "--max-running",
                "2",
                "--model",
                "/m/q",
            ]),
            Ok(Command::Intel(Some(intel::ModelRequest {
                dir: "/m/q".into(),
                purpose: Some(Purpose::Serve),
                context_tokens: Some(8192),
                device_budget_bytes: Some(5 << 30),
                working_reserve_bytes: Some(512 << 20),
                max_running: Some(2),
                gpu_throughput: false,
                checkpoint_stride: None,
                hash_weights: false,
            })))
        );
        assert_eq!(
            parse(&["intel", "--model", "/m/q", "--hash-weights"]).map(|c| match c {
                Command::Intel(Some(r)) => r.hash_weights,
                _ => false,
            }),
            Ok(true)
        );
        assert_eq!(
            parse(&["intel", "--model", "/m/q", "--device-budget", "1000"]).map(|c| match c {
                Command::Intel(Some(r)) => r.device_budget_bytes,
                _ => None,
            }),
            Ok(Some(1000))
        );
        assert_eq!(
            parse(&["intel", "--model", "/m/q", "--checkpoint-stride", "256"]).map(|c| match c {
                Command::Intel(Some(r)) => r.checkpoint_stride,
                _ => None,
            }),
            Ok(Some(256))
        );
        for (args, message) in [
            (
                &["intel", "--model", "/m", "--checkpoint-stride", "0"][..],
                "--checkpoint-stride 0: need a page count >= 1",
            ),
            (
                &["intel", "--context", "4096"][..],
                "intel: these flags describe a run of a model; name it with --model DIR",
            ),
            (&["intel", "--model"][..], "--model needs a checkpoint directory"),
            (
                &["intel", "--model", "/m", "--purpose", "bench"][..],
                "--purpose bench: need verify or serve",
            ),
            (
                &["intel", "--model", "/m", "--context", "0"][..],
                "--context 0: need a token count >= 1",
            ),
            (
                &["intel", "--model", "/m", "--device-budget", "5GB"][..],
                "--device-budget 5GB: need a whole number of bytes, or one with MiB or GiB",
            ),
            (
                &["intel", "--model", "/m", "--working-reserve", "99999999999999GiB"][..],
                "--working-reserve 99999999999999GiB: need a whole number of bytes, or one with MiB or GiB",
            ),
            (
                &["intel", "--model", "/m", "--max-running", "0"][..],
                "--max-running 0: need a count >= 1",
            ),
        ] {
            assert_eq!(parse(args), Err(message.to_string()), "{args:?}");
        }
    }

    #[test]
    fn the_relay_commands_parse_and_say_what_is_missing() {
        use om_torus::recall_store::Rule;
        assert_eq!(
            parse(&[
                "relay",
                "--upstream-url",
                "https://API.example.com/openai/v1/",
                "--upstream-model",
                "m-1",
                "--context-window",
                "131072",
                "--run-dir",
                "/r",
                "--api-key-env",
                "MODEL_KEY",
                "--unauthenticated-listen",
            ]),
            Ok(Command::Relay(RelayArgs {
                listen: "127.0.0.1:4800".parse().unwrap(),
                auth: AuthArgs {
                    unauthenticated_listen: true,
                    ..AuthArgs::default()
                },
                edge_threads: EdgeThreads::Auto,
                source: RelaySource::Live {
                    url: UpstreamUrl {
                        tls: true,
                        host: "api.example.com".into(),
                        port: 443,
                        prefix: "/openai/v1".into(),
                    },
                    api_key_env: Some("MODEL_KEY".into()),
                    timeout_seconds: RELAY_DEFAULT_TIMEOUT_SECONDS,
                },
                model: "m-1".into(),
                context_window: 131_072,
                run_dir: "/r".into(),
            }))
        );
        assert_eq!(
            parse(&[
                "relay",
                "--replay",
                "/old",
                "--upstream-model",
                "m-1",
                "--context-window",
                "8",
                "--run-dir",
                "/r",
                "--listen",
                "127.0.0.1:0",
                "--edge-threads",
                "2",
            ]),
            Ok(Command::Relay(RelayArgs {
                listen: "127.0.0.1:0".parse().unwrap(),
                auth: AuthArgs::default(),
                edge_threads: EdgeThreads::Fixed(2),
                source: RelaySource::Replay("/old".into()),
                model: "m-1".into(),
                context_window: 8,
                run_dir: "/r".into(),
            }))
        );
        assert_eq!(
            parse(&["relay-verify", "/r"]),
            Ok(Command::RelayVerify {
                run_dir: "/r".into()
            })
        );
        assert_eq!(
            parse(&[
                "relay-report",
                "/r",
                "--tokenizer-dir",
                "/t",
                "--recall-store",
                "/s",
                "--harness-run",
                "/h"
            ]),
            Ok(Command::RelayReport {
                run_dir: "/r".into(),
                tokenizer_dir: Some("/t".into()),
                recall: Some(("/s".into(), Rule::Freq)),
                harness_run: Some("/h".into()),
            })
        );
        assert_eq!(
            parse(&[
                "relay-report",
                "/r",
                "--tokenizer-dir",
                "/t",
                "--recall-store",
                "/s",
                "--recall-rule",
                "scope"
            ]),
            Ok(Command::RelayReport {
                run_dir: "/r".into(),
                tokenizer_dir: Some("/t".into()),
                recall: Some(("/s".into(), Rule::Scope)),
                harness_run: None,
            })
        );
        let live = ["relay", "--upstream-url", "http://127.0.0.1:9"];
        let with = |more: &[&'static str]| -> Vec<&'static str> {
            let mut v = live.to_vec();
            v.extend_from_slice(more);
            v
        };
        for (args, message) in [
            (
                with(&["--context-window", "8", "--run-dir", "/r"]),
                "relay needs --upstream-model ID (the model id the upstream expects)",
            ),
            (
                with(&["--upstream-model", "m", "--context-window", "8"]),
                "relay needs --run-dir DIR (where every exchange is recorded)",
            ),
            (
                with(&["--upstream-model", "m", "--context-window", "0"]),
                "--context-window 0: need a count >= 1",
            ),
            (
                with(&["--timeout-seconds", "0"]),
                "--timeout-seconds 0: need a count >= 1",
            ),
            (with(&["--stream"]), "relay: unknown argument --stream"),
            (
                with(&["--upstream-model", ""]),
                "--upstream-model \"\": need a model id with no control characters",
            ),
            (
                vec!["relay", "--upstream-url", "http://h:99999"],
                "--upstream-url (not shown): what follows the host's colon is no port, a number from 0 to 65535",
            ),
            (
                vec!["relay", "--replay", "/old", "--timeout-seconds", "5"],
                "--timeout-seconds belongs to --upstream-url: a replay calls nothing",
            ),
            (
                vec!["relay-verify", "/r", "/s"],
                "relay-verify: unknown argument /s",
            ),
            (
                vec!["relay-report"],
                "relay-report needs DIR (a relay record)",
            ),
            (
                vec!["relay-report", "/r", "/s"],
                "relay-report: a second record directory /s",
            ),
            (
                vec!["relay-report", "/r", "--recall-rule", "freq"],
                "--recall-rule belongs to --recall-store",
            ),
            (
                vec![
                    "relay-report",
                    "/r",
                    "--tokenizer-dir",
                    "/t",
                    "--recall-store",
                    "/s",
                    "--recall-rule",
                    "best",
                ],
                "--recall-rule best: need recent, freq, torus, flat or scope",
            ),
        ] {
            assert_eq!(parse(&args), Err(message.to_string()), "{args:?}");
        }
    }

    /// The smallest relay the parser takes.
    const RELAY: [&str; 9] = [
        "relay",
        "--upstream-url",
        "http://127.0.0.1:9",
        "--upstream-model",
        "m",
        "--context-window",
        "8",
        "--run-dir",
        "/r",
    ];

    fn auth_of(args: &[&str]) -> Result<AuthArgs, String> {
        match parse(args)? {
            Command::Serve { auth, .. } | Command::Relay(RelayArgs { auth, .. }) => Ok(auth),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn auth_flags_parse_alike_on_serve_and_on_relay() {
        for base in [&[][..], &RELAY] {
            let with = |more: &[&str]| auth_of(&[base, more].concat());
            assert_eq!(with(&[]), Ok(AuthArgs::default()));
            assert_eq!(
                with(&["--principals", "/who", "--auth-log", "/a.log"]),
                Ok(AuthArgs {
                    principals: Some("/who".into()),
                    log: Some("/a.log".into()),
                    unauthenticated_listen: false,
                    ..AuthArgs::default()
                })
            );
            // A log alone records an open server; the waiver stands alone.
            assert_eq!(
                with(&["--unauthenticated-listen", "--auth-log", "/a.log"]),
                Ok(AuthArgs {
                    principals: None,
                    log: Some("/a.log".into()),
                    unauthenticated_listen: true,
                    ..AuthArgs::default()
                })
            );
            assert_eq!(
                with(&["--tls-cert", "/c.pem", "--tls-key", "/k.pem"]),
                Ok(AuthArgs {
                    tls: TlsArgs {
                        cert: Some("/c.pem".into()),
                        key: Some("/k.pem".into()),
                        clear_text: false,
                    },
                    ..AuthArgs::default()
                })
            );
            // A host name is taken on both commands, any number of times.
            let mut hosts = HostPolicy::local();
            hosts.allow("a.example").unwrap();
            hosts.allow("b.example").unwrap();
            assert_eq!(
                with(&["--allow-host", "a.example", "--allow-host", "B.example"]),
                Ok(AuthArgs {
                    hosts,
                    ..AuthArgs::default()
                })
            );
            for (more, words) in [
                (&["--principals", "/who"][..], "needs --auth-log FILE"),
                (
                    &[
                        "--unauthenticated-listen",
                        "--auth-log",
                        "/a",
                        "--principals",
                        "/who",
                    ],
                    "were both given",
                ),
                (&["--auth-log"], "--auth-log needs a file"),
                (&["--tls-cert"], "--tls-cert needs a file"),
                (&["--tls-key"], "--tls-key needs a file"),
                (&["--tls-cert", "/c"], "go together: one was given"),
                (&["--tls-key", "/k"], "go together: one was given"),
                (
                    &["--tls-key", "/k", "--clear-text-listen", "--tls-cert", "/c"],
                    "a listener speaks one of them",
                ),
                (&["--principals"], "--principals needs a file"),
                (&["--auth-token"], "unknown argument --auth-token"),
                (&["--principals=s3cret"], "unknown argument --principals"),
            ] {
                let e = with(more).unwrap_err();
                assert!(e.contains(words), "{more:?}: {e}");
                assert!(!e.contains("s3cret"), "{e}");
            }
            // A secret given to a flag that is none, or to no flag at all, is
            // not repeated.
            for stray in [
                &["--auth-token", "s3cret", "--auth-log", "/a"][..],
                &["--auth-token=s3cret"],
                &["--auth-log", "/a", "s3cret"],
                &["--principals", "/who", "--auth-log", "/a", "--token=s3cret"],
            ] {
                let e = with(stray).unwrap_err();
                assert!(e.contains("unknown argument"), "{stray:?}: {e}");
                assert!(!e.contains("s3cret"), "{e}");
            }
        }
        let inside = [&RELAY[..], &["--auth-log", "/r/auth.log"]].concat();
        let e = parse(&inside).unwrap_err();
        assert!(e.contains("inside --run-dir /r"), "{e}");
        let e = parse(&["--auth-log", "/r/a", "--run-dir", "/r"]).unwrap_err();
        assert!(e.contains("inside --run-dir /r"), "{e}");
    }

    /// `relay-load` starts an engine and listens on nothing: a flag on who
    /// may ask it would be read and do nothing.
    #[test]
    fn relay_load_takes_no_flag_on_who_may_ask() {
        const LOAD: [&str; 10] = [
            "relay-load",
            "/record",
            "--engine",
            "reference",
            "--model",
            "/m",
            "--run-dir",
            "/r",
            "--tokenizer-dir",
            "/m",
        ];
        assert!(matches!(parse(&LOAD), Ok(Command::RelayLoad { .. })));
        for more in [
            &["--principals", "/who", "--auth-log", "/a"][..],
            &["--unauthenticated-listen"],
            &["--allow-host", "a.example"],
        ] {
            let e = parse(&[&LOAD[..], more].concat()).unwrap_err();
            assert!(e.contains("listens on nothing"), "{more:?}: {e}");
        }
        // A flag where the record belongs is not taken for its name, with a
        // record after it or without, and what is glued to it is not printed.
        for more in [
            &["--token=s3cret"][..],
            &["--token", "s3cret"],
            &["-t=s3cret"],
        ] {
            for rest in [&LOAD[1..], &LOAD[2..], &[]] {
                let e = parse(&[&LOAD[..1], more, rest].concat()).unwrap_err();
                assert!(e.contains("record's directory first, not -"), "{e}");
                assert!(!e.contains("s3cret"), "{e}");
            }
        }
        let e = parse(&LOAD[..1]).unwrap_err();
        assert!(e.contains("needs the relay record's directory"), "{e}");
    }

    /// Packet HARDEN-1, gap G6: the listen address is the default one,
    /// loopback, in every case.
    #[test]
    fn a_relay_that_holds_a_key_asks_for_a_token_or_says_that_it_does_not() {
        let with = |more: &[&str]| parse(&[&RELAY[..], more].concat());
        let e = with(&["--api-key-env", "KEY"]).unwrap_err();
        for words in [
            "--api-key-env",
            "an agent's command included",
            "--principals FILE with --auth-log FILE",
            "om-loop shows its token with its own --api-key-env NAME",
            "--unauthenticated-listen",
        ] {
            assert!(e.contains(words), "{words}: {e}");
        }
        // What is no variable's name may be the key itself.
        for key in ["sk-live.abc/123", "", "9LIVES", "a b", "\u{e9}", "A=B"] {
            let e = with(&["--api-key-env", key, "--unauthenticated-listen"]).unwrap_err();
            assert!(
                e.contains("need the NAME of an environment variable"),
                "{e}"
            );
            assert!(key.is_empty() || !e.contains(key), "{e}");
        }
        // A log alone records that everyone was served: not a token.
        let e = with(&["--api-key-env", "KEY", "--auth-log", "/a"]).unwrap_err();
        assert!(e.contains("no token is asked for"), "{e}");
        for held in [
            &["--api-key-env", "KEY", "--unauthenticated-listen"][..],
            &[
                "--api-key-env",
                "KEY",
                "--principals",
                "/who",
                "--auth-log",
                "/a",
            ],
            // With no key there is nothing to spend.
            &[],
        ] {
            assert!(with(held).is_ok(), "{held:?}");
        }
        // A replay with a key is refused for what it is, not for this.
        let e = parse(&["relay", "--replay", "x", "--api-key-env", "K"]).unwrap_err();
        assert!(e.contains("a replay calls nothing"), "{e}");
    }

    #[test]
    fn auth_listens_to_other_machines_only_with_a_token_and_tls_or_by_name() {
        let with = |token: bool, waived: bool, tls: bool, clear_text: bool| AuthArgs {
            principals: token.then(|| "/who".into()),
            unauthenticated_listen: waived,
            tls: TlsArgs {
                cert: tls.then(|| "/c".into()),
                key: tls.then(|| "/k".into()),
                clear_text,
            },
            ..AuthArgs::default()
        };
        for (listen, loopback) in [
            ("127.0.0.1:4800", true),
            ("127.9.9.9:1", true),
            ("[::1]:4800", true),
            ("0.0.0.0:4800", false),
            ("[::]:4800", false),
            ("192.168.1.20:4800", false),
            ("[::ffff:192.168.1.20]:4800", false),
        ] {
            let at: SocketAddr = listen.parse().unwrap();
            for (token, waived) in [(true, false), (false, true)] {
                for (tls, clear) in [(true, false), (false, true)] {
                    let auth = with(token, waived, tls, clear);
                    assert_eq!(check_listen(at, &auth), Ok(()), "{listen} {auth:?}");
                }
                let open = check_listen(at, &with(token, waived, false, false));
                assert_eq!(open.is_ok(), loopback, "{listen}");
                if let Err(e) = open {
                    for words in [
                        listen,
                        "clear text",
                        "--tls-cert FILE and --tls-key FILE",
                        "--clear-text-listen",
                    ] {
                        assert!(e.contains(words), "{words}: {e}");
                    }
                }
            }
            // TLS says nothing about who may ask.
            let bare = check_listen(at, &with(false, false, true, false));
            assert_eq!(bare.is_ok(), loopback, "{listen}");
            if let Err(e) = bare {
                for words in [
                    listen,
                    "upstream key",
                    "--principals FILE with --auth-log FILE",
                    "--unauthenticated-listen",
                ] {
                    assert!(e.contains(words), "{words}: {e}");
                }
            }
        }
    }

    #[test]
    fn auth_verify_parses_and_says_what_is_missing() {
        assert_eq!(
            parse(&["auth-verify", "/a.log"]),
            Ok(Command::AuthVerify {
                log: "/a.log".into(),
                principals: None,
                head: Head::Beside,
                served: None
            })
        );
        let head = "ab".repeat(32);
        assert_eq!(
            parse(&[
                "auth-verify",
                "--principals",
                "/who",
                "/a.log",
                "--head",
                &head
            ]),
            Ok(Command::AuthVerify {
                log: "/a.log".into(),
                principals: Some("/who".into()),
                head: Head::Given(Digest32([0xab; 32])),
                served: None
            })
        );
        for (args, words) in [
            (&["auth-verify"][..], "auth-verify needs FILE"),
            (&["auth-verify", "/a", "/b"], "a second FILE"),
            (&["auth-verify", "/a", "--fast"], "unknown argument --fast"),
            (&["auth-verify", "/a", "--head"], "--head needs 64"),
            (&["auth-verify", "/a", "--head", "abc"], "--head: "),
            (&["auth-verify", "/a", "--principals"], "needs a file"),
            (&["auth-verify", "/a", "--served"], "--served needs"),
        ] {
            let e = parse(args).unwrap_err();
            assert!(e.contains(words), "{args:?}: {e}");
        }
        let alone = parse(&["auth-verify", "/a", "--without-head"]);
        assert!(matches!(
            alone,
            Ok(Command::AuthVerify {
                head: Head::Unchecked,
                ..
            })
        ));
        // R15, finding 2: a key given in the wrong place.
        let key = "a3f0a3f0a3f0a3f0a3f0a3f0a3f0a3f0";
        let glued = format!("--token={key}");
        for args in [
            &["auth-verify", "/a", key][..],
            &["auth-verify", "/a", &glued],
            &["auth-verify", "/a", "--token", key],
            &["auth-verify", "/a", "--head", key],
        ] {
            let e = parse(args).unwrap_err();
            assert!(!e.contains(key), "{e}");
        }
    }

    #[test]
    fn auth_issue_parses_and_repeats_nothing_it_was_given() {
        let line = ["--role", "operator", "--name", "ci"];
        let with = |more: &[&str]| parse(&[&["auth-issue"], more].concat());
        for (flag, token) in [
            ("--new-token", TokenAt::New("/t".into())),
            ("--token", TokenAt::Stands("/t".into())),
        ] {
            let got = with(&[&["/who"], &line[..], &[flag, "/t"]].concat());
            let want = Command::AuthIssue {
                file: "/who".into(),
                role: Role::Operator,
                name: "ci".into(),
                token,
            };
            assert_eq!(got, Ok(want));
        }
        let key = "a3f0a3f0a3f0a3f0a3f0a3f0a3f0a3f0";
        let glued = format!("--token={key}");
        for (args, words) in [
            (
                &["/who", "--role", "viewer", "--name", "a"][..],
                "--new-token OUT",
            ),
            (
                &["--role", "viewer", "--name", "a", "--token", "/t"],
                "needs FILE",
            ),
            (&["/who", "--name", "a", "--token", "/t"], "needs --role"),
            (
                &["/who", "--role", "viewer", "--token", "/t"],
                "needs --name",
            ),
            (&["/who", "--role", key], "viewer, operator or owner"),
            (&["/who", "--role"], "--role needs viewer"),
            (&["/who", "--name"], "--name needs a name"),
            (&["/who", "--new-token"], "--new-token needs a file"),
            (&["/who", "--token"], "--token needs the file"),
            (&["/who", key], "a second FILE"),
            (&["/who", &glued], "unknown argument --token"),
            (&["/who", "--new-token", "/t", "--token", "/u"], "once"),
            (&["/who", "--token", "/t", "--token", "/u"], "once"),
        ] {
            let e = with(args).unwrap_err();
            assert!(e.contains(words) && !e.contains(key), "{args:?}: {e}");
        }
    }

    #[test]
    fn restore_points_reach_both_engines_and_never_sit_inside_the_run_dir() {
        for engine in ["reference", "mlx"] {
            let Ok(Command::Serve {
                engine: Some(args), ..
            }) = parse(&[
                "--engine",
                engine,
                "--model",
                "/m",
                "--run-dir",
                "/r",
                "--restore-points",
                "/points",
            ])
            else {
                panic!("--engine {engine} is selected");
            };
            let points = match args.config {
                EngineConfig::Reference(c) => c.restore_points,
                EngineConfig::Mlx(c) => c.restore_points,
            };
            assert_eq!(points, Some(PathBuf::from("/points")), "{engine}");
        }
        assert_eq!(
            parse(&[
                "--engine",
                "reference",
                "--model",
                "/m",
                "--run-dir",
                "/r",
                "--restore-points",
                "/r/points",
            ]),
            Err("--restore-points /r/points: inside --run-dir /r; the run record's directory holds only the record".to_string())
        );
        assert_eq!(
            parse(&["--restore-points", "/points"]),
            Err("--restore-points belongs to --engine; without it no engine is linked (hole H-ENGINE-01)".to_string())
        );
    }

    /// Packet SSD-ON: reuse on the MLX engine keeps what memory gives up on
    /// the disk unless told not to, in a folder beside the run's; nothing
    /// else does.
    #[test]
    fn a_run_with_reuse_on_the_mlx_engine_has_restore_points_unless_told_off() {
        let kept = |engine: &str, run: &str, extra: &[&str]| {
            let mut a = vec!["--engine", engine, "--model", "/m", "--run-dir", run];
            a.extend(extra);
            parse(&a).map(|c| match c {
                Command::Serve {
                    engine: Some(args), ..
                } => match args.config {
                    EngineConfig::Reference(c) => (c.restore_points, false),
                    EngineConfig::Mlx(c) => (c.restore_points, c.restore_points_by_default),
                },
                other => panic!("{other:?}"),
            })
        };
        let dag = ["--prefix", "dag", "--checkpoint-stride", "1"];
        let own = |d: &str| Ok((Some(PathBuf::from(d)), true));
        assert_eq!(kept("mlx", "/r", &dag), own("/r.restore"));
        assert_eq!(kept("mlx", "runs/a/", &dag), own("runs/a.restore"));
        assert_eq!(kept("mlx", "/r", &[]), Ok((None, false)));
        assert_eq!(kept("reference", "/r", &dag), Ok((None, false)));
        for engine in ["mlx", "reference"] {
            let with = |v| kept(engine, "/r", &[&dag[..], &["--restore-points", v]].concat());
            assert_eq!(with("off"), Ok((None, false)));
            assert_eq!(with("./off"), Ok((Some("./off".into()), false)));
            assert_eq!(with("/p"), Ok((Some("/p".into()), false)));
        }
        let said = kept("mlx", "..", &dag).unwrap_err();
        assert!(said.contains("--restore-points DIR or off"), "{said}");
    }

    /// Third review, finding R3-6: the other direction. A run directory
    /// inside the folder of restore points is refused by the parser, on
    /// both engines. Control: the two folders side by side are taken, also
    /// when one name begins with the other's letters.
    #[test]
    fn the_run_dir_never_sits_inside_the_restore_points() {
        for engine in ["reference", "mlx"] {
            let with = |run_dir: &str, points: &str| {
                parse(&[
                    "--engine",
                    engine,
                    "--model",
                    "/m",
                    "--run-dir",
                    run_dir,
                    "--restore-points",
                    points,
                ])
            };
            for inside in ["/points/run", "/points/a/run", "/points/run/"] {
                assert_eq!(
                    with(inside, "/points").map(|_| ()),
                    Err(format!(
                        "--run-dir {inside}: inside --restore-points /points; the folder of restore points holds only restore points"
                    )),
                    "{engine}"
                );
            }
            for (run_dir, points) in [("/a/run", "/a/points"), ("/points-run", "/points")] {
                let Ok(Command::Serve {
                    engine: Some(args), ..
                }) = with(run_dir, points)
                else {
                    panic!("--engine {engine}: {run_dir} beside {points} was not taken");
                };
                assert_eq!(args.run_dir, PathBuf::from(run_dir), "{engine}");
            }
        }
    }

    /// Fourth review, finding S4-4, the empty value. An empty `--run-dir`
    /// or `--restore-points` is refused as empty, by its flag. Every name
    /// begins with the empty name, so `--restore-points ""` was refused as
    /// "--run-dir /r: inside --restore-points ;" and `--run-dir ""` the
    /// other way round, and with a sign-in log as "--auth-log /a.log: inside
    /// --run-dir ;". Control: the same flags with a name are taken.
    #[test]
    fn an_empty_run_dir_or_restore_points_is_refused_as_empty() {
        let no_run_dir =
            "--run-dir: its value is empty; name the directory the run record is written into, \
             new or empty";
        let no_points =
            "--restore-points: its value is empty; name the directory the restore points are \
             kept in";
        for engine in ["reference", "mlx"] {
            let with = |more: &[&str]| {
                parse(&[&["--engine", engine, "--model", "/m"], more].concat()).map(|_| ())
            };
            for (more, said) in [
                (&["--run-dir", "", "--restore-points", "/p"][..], no_run_dir),
                (&["--run-dir", "/r", "--restore-points", ""], no_points),
                (&["--restore-points", "", "--run-dir", "/r"], no_points),
                (&["--run-dir", ""], no_run_dir),
                (&["--auth-log", "/a.log", "--run-dir", ""], no_run_dir),
            ] {
                assert_eq!(with(more), Err(said.to_string()), "{engine}: {more:?}");
            }
            for more in [
                &["--run-dir", "/r", "--restore-points", "/p"][..],
                &["--run-dir", "/r"],
                &["--auth-log", "/a.log", "--run-dir", "/r"],
            ] {
                assert_eq!(with(more), Ok(()), "{engine}: {more:?}");
            }
        }
    }

    /// Fourth review, finding S4-4, the names. The run directory and the
    /// folder of restore points are held apart however they are spelled:
    /// with `./` before a name, with a doubled or trailing separator, and
    /// with one name relative and the other the same place given absolute
    /// (this test's current directory). Each pair is refused both ways
    /// round, in the names as they were given. Compared as written, every
    /// pair here passed but the one that differs only by a doubled and a
    /// trailing separator and a `.` after the first part, which a comparison
    /// by parts never told apart. Control: two folders side by side, spelled in the
    /// same ways, are taken. The usage text says what is not resolved.
    #[test]
    fn the_run_dir_and_the_restore_points_are_held_apart_however_they_are_spelled() {
        let here = std::env::current_dir().unwrap();
        let abs = |name: &str| here.join(name).to_str().unwrap().to_string();
        let (abs_p, abs_p_in) = (abs("p"), abs("p/in"));
        // (the folder inside, the folder it is in)
        let inside: [(&str, &str); 5] = [
            ("p/in", "./p"),
            ("./p/in", "p"),
            ("p/in", &abs_p),
            (&abs_p_in, "p"),
            ("p//in/", "p/."),
        ];
        let (abs_run, abs_points) = (abs("run"), abs("points"));
        // (the run directory, the folder of restore points)
        let beside: [(&str, &str); 5] = [
            ("p/run", "./p/points"),
            ("./p/run", "p/points"),
            ("run", &abs_points),
            (&abs_run, "points"),
            ("p-run", "./p"),
        ];
        for engine in ["reference", "mlx"] {
            let with = |run_dir: &str, points: &str| {
                parse(&[
                    "--engine",
                    engine,
                    "--model",
                    "/m",
                    "--run-dir",
                    run_dir,
                    "--restore-points",
                    points,
                ])
            };
            for (inner, outer) in inside {
                // The folder of restore points inside the run directory.
                assert_eq!(
                    with(outer, inner).map(|_| ()),
                    Err(format!(
                        "--restore-points {inner}: inside --run-dir {outer}; the run record's directory holds only the record"
                    )),
                    "{engine}"
                );
                // The run directory inside the folder of restore points.
                assert_eq!(
                    with(inner, outer).map(|_| ()),
                    Err(format!(
                        "--run-dir {inner}: inside --restore-points {outer}; the folder of restore points holds only restore points"
                    )),
                    "{engine}"
                );
            }
            // One folder under two spellings is the first of the two
            // refusals, as it is under one spelling.
            for (run_dir, points) in [("./p", "p"), ("p", &abs_p), ("p", "p")] {
                assert_eq!(
                    with(run_dir, points).map(|_| ()),
                    Err(format!(
                        "--restore-points {points}: inside --run-dir {run_dir}; the run record's directory holds only the record"
                    )),
                    "{engine}"
                );
            }
            for (run_dir, points) in beside {
                let Ok(Command::Serve {
                    engine: Some(args), ..
                }) = with(run_dir, points)
                else {
                    panic!("--engine {engine}: {run_dir} beside {points} was not taken");
                };
                assert_eq!(args.run_dir, PathBuf::from(run_dir), "{engine}");
            }
        }
        let text = USAGE.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            text.contains(
                "nor --run-dir inside DIR (the two names are compared made absolute from the \
                 current directory; `..` and links are not resolved)."
            ),
            "{text}"
        );
    }

    /// Fourth review, finding S4-4: a relative name is placed by the
    /// current directory, and when that cannot be read the name is refused
    /// by its flag, with the system's error and what to give. Control: two
    /// absolute names need no current directory and are compared as they
    /// are, refused or taken.
    #[test]
    fn a_relative_folder_name_needs_a_current_directory_that_can_be_read() {
        let gone = || Err(std::io::Error::from(std::io::ErrorKind::NotFound));
        let why = std::io::Error::from(std::io::ErrorKind::NotFound).to_string();
        let said = |flag: &str, name: &str| {
            Err(format!(
                "{flag} {name}: a relative name, and the current directory cannot be read \
                 ({why}), so it cannot be told whether one folder is inside the other; give an \
                 absolute name"
            ))
        };
        let apart = |run_dir: &str, points: &str| {
            folders_apart(Path::new(run_dir), Path::new(points), gone())
        };
        assert_eq!(apart("p/run", "/points"), said("--run-dir", "p/run"));
        assert_eq!(apart("/r", "points"), said("--restore-points", "points"));
        assert_eq!(apart("run", "points"), said("--run-dir", "run"));
        assert_eq!(apart("/r", "/points"), Ok(()));
        assert_eq!(
            apart("/points/run", "/points"),
            Err("--run-dir /points/run: inside --restore-points /points; the folder of restore points holds only restore points".to_string())
        );
        // With a current directory the same relative names are placed.
        let at = |run_dir: &str, points: &str| {
            folders_apart(
                Path::new(run_dir),
                Path::new(points),
                Ok(PathBuf::from("/w")),
            )
        };
        assert_eq!(at("p/run", "/points"), Ok(()));
        assert_eq!(
            at("p/run", "/w/p"),
            Err("--run-dir p/run: inside --restore-points /w/p; the folder of restore points holds only restore points".to_string())
        );
    }

    /// Third review, finding R3-4: the usage text of `--auth-log` gives the
    /// advice the refusal gives. It said "give it mode 0600", and a file
    /// that is given that mode is taken while an account that opened it
    /// before still reads every decision: the reason for the refusal.
    #[test]
    fn auth_log_usage_gives_the_advice_of_the_refusal() {
        let text = USAGE.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            text.contains(
                "is refused, not closed and taken: a mode closes a file only to those who open \
                 it afterwards. Remove it, or name a file that is not there."
            ),
            "{text}"
        );
        assert!(!text.contains("give it mode"), "{text}");
    }

    #[test]
    fn a_head_given_and_left_unchecked_at_once_is_refused() {
        let head = "0".repeat(64);
        for pair in [
            ["auth-verify", "/a", "--head", &head, "--without-head"],
            ["auth-verify", "/a", "--without-head", "--head", &head],
        ] {
            let said = parse(&pair).unwrap_err();
            assert!(said.contains("not given together"), "{said}");
        }
    }

    #[test]
    fn verify_run_refuses_a_draft_flag_without_draft_as_serve_does() {
        let digest = "0".repeat(64);
        let base = [
            "verify-run",
            "--run-dir",
            "r",
            "--model",
            "m",
            "--manifest-digest",
            &digest,
        ];
        assert!(parse(&base).is_ok());
        for (flag, value) in [
            ("--recall-store", "s"),
            ("--recall-rule", "freq"),
            ("--efe-beta", "1"),
            ("--draft-pools", "3=216,1=163"),
            ("--draft-prices", "3=180,1=127,after=36"),
        ] {
            let args: Vec<&str> = base.iter().copied().chain([flag, value]).collect();
            let said = parse(&args).unwrap_err();
            assert!(said.contains("belongs to --draft"), "{flag}: {said}");
        }
    }

    #[test]
    fn the_help_of_the_counted_lane_promises_nothing_from_earlier_requests() {
        assert!(!USAGE.contains("in earlier ones"));
        assert!(USAGE.contains("given nothing from earlier ones"));
    }
}
