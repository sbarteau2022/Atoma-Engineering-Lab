# ACP-1 live passes: `om-loop acp` driven as an editor drives it

Packet ACP-1 (ONE_MIND §8.4.70), 2026-12-25, in the cloud (Linux x86_64, root, Landlock jail, network open).
Model: `nvidia/nemotron-3.5-super-vl-120b-a12b` (NVIDIA API, hosted window 262,144), reached through
`om-server relay` on loopback; the key was put in by the cloud proxy, the relay held a placeholder.
The test that drives each pass is `acp_edge::live_session_against_a_served_model`
(`crates/om-harness-model/tests/suite/acp_edge.rs`), `#[ignore]`d.

Per pass: `relay/` (the relay's chained record, `om-server relay-verify` PASS), `relay.err`,
`acp/acp-transcript.jsonl` (every line the agent wrote on stdout, in order), `acp/om-loop.stderr.txt`,
`acp/summary.txt` (the `acp-live` lines), `acp/project/` (the project after the session),
`acp/sessions/<id>/run-1/` (the run's record: plan, chain, store; it replays) and `edge.log`.

- live-1: the edge as first built. Found: the permission request carried only the call's id (F-A1),
  the cancel's closing message repeated the previous reply.
- live-2: after the fixes; prompt 3 asks for two separate calls so the reject path is exercised.

Reproduce (run from the repository root):

```sh
cargo build -p om-server --features upstream-tls --bin om-server
E=$PWD/evidence/harness/acp-1/live-N; mkdir -p $E
RL_KEY_PLACEHOLDER=nvapi-placeholder-not-a-key ./target/debug/om-server relay --listen 127.0.0.1:18432 \
  --edge-threads 2 --upstream-url https://integrate.api.nvidia.com/v1 \
  --upstream-model nvidia/nemotron-3.5-super-vl-120b-a12b --context-window 262144 \
  --run-dir $E/relay --api-key-env RL_KEY_PLACEHOLDER --unauthenticated-listen --timeout-seconds 600 2> $E/relay.err &
OM_MODEL_ENDPOINT=http://127.0.0.1:18432 OM_MODEL_NAME=nvidia/nemotron-3.5-super-vl-120b-a12b \
OM_MODEL_CONTEXT_WINDOW=262144 OM_ACP_LIVE_KEEP=$E/acp \
  cargo test -p om-harness-model --test suite acp_edge::live -- --ignored --nocapture
./target/debug/om-server relay-verify $E/relay
```

A real key is needed where no proxy puts one in: `--api-key-env` then names the variable that holds it.
