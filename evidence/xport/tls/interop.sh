#!/usr/bin/env bash
# The real program with TLS on its listener, asked by clients this repository
# did not write: curl, Go, node, Python and OpenAI's Python client (packet
# XPORT-3, ONE_MIND.md section 8.4.56).
#
#   evidence/xport/tls/interop.sh TOKENIZER_DIR PYTHON | tee interop.txt
#
# TOKENIZER_DIR holds the files of branch fixtures/qwen35-tokenizer; PYTHON is
# one that has `openai` and `httpx[http2]`. Also needs `cargo build --release
# -p om-server --bin om-server --example stream_clock`, curl (8.5 is known to
# do; one that does not print the group of the handshake fails the two lines
# that ask for it, OpenSSL 3.0's first), go 1.25 or later, node and python3.
# The engine is the CPU reference executor: it loads no weights and its tokens
# mean nothing. The model folder is made here as
# tests/common/mod.rs::tiny_qwen_folder makes it. Each line that starts with
# `ok` was checked; the first that is not ends the script.
# Provenance: written in this repository (2026-12-25).
set -euo pipefail
real=${1:?usage: interop.sh TOKENIZER_DIR PYTHON}
openai=${2:?usage: interop.sh TOKENIZER_DIR PYTHON}
root=$(cd "$(dirname "$0")/../../.." && pwd)
bin=${CARGO_TARGET_DIR:-$root/target}/release/om-server
with=$root/evidence/xport/tls/clients
fix=$root/crates/om-server/tests/fixtures/tls
ca=$fix/root.pem
tmp=$(mktemp -d)
pid=
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null; wait 2>/dev/null; echo "left in $tmp"' EXIT
ok() { # name, what must be in the output, output
    if grep -qE -- "$2" <<<"$3"; then echo "ok   $1: $(grep -E -m1 -- "$2" <<<"$3")"
    else echo "FAIL $1: no '$2' in: $3"; exit 1; fi
}
up() { # model dir, more flags...
    local model=$1; shift
    install -m 600 "$fix/one.key" "$tmp/key.pem"
    cp "$fix/one.pem" "$tmp/cert.pem"
    "$bin" --listen 127.0.0.1:0 --engine reference --model "$model" --run-dir "$tmp/run-$RANDOM$RANDOM" \
        --tls-cert "$tmp/cert.pem" --tls-key "$tmp/key.pem" "$@" 2>"$tmp/server.log" &
    pid=$!
    for _ in $(seq 100); do
        port=$(sed -nE 's/.*listening on [^ ]*:([0-9]+) .*/\1/p' "$tmp/server.log")
        [ -n "$port" ] && return
        sleep 0.05
    done
    cat "$tmp/server.log"; exit 1
}
mkdir "$tmp/model"
python3 -I - "$tmp/model" "$real" <<'P'
import json, pathlib, shutil, sys
at, real = map(pathlib.Path, sys.argv[1:])
tok = json.loads((real / "tokenizer.json").read_text())
shown = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
rest = [b for b in range(256) if b not in shown]
tok["model"]["vocab"] = {chr(b if b in shown else 256 + rest.index(b)): b for b in range(256)}
tok["model"]["merges"] = []
for i, added in enumerate(tok["added_tokens"]):
    added["id"] = 256 + i
(at / "tokenizer.json").write_text(json.dumps(tok))
for name in ("tokenizer_config.json", "chat_template.jinja"):
    shutil.copy(real / name, at / name)
(at / "config.json").write_text(json.dumps({
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32,
    "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
    "vocab_size": 256 + len(tok["added_tokens"]), "intermediate_size": 64, "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True, "torch_dtype": "float32", "max_position_embeddings": 4096}))
head = json.dumps({"model.embed_tokens.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}},
                  separators=(",", ":")).encode()
(at / "model.safetensors").write_bytes(len(head).to_bytes(8, "little") + head + bytes(16))
P
up "$tmp/model"
url=https://localhost:$port/v1/generate
ask='{"prompt_tokens":[1,2,3],"max_new_tokens":40,"stream":true}'
echo "# $(grep 'listening on' "$tmp/server.log" | cut -c1-120)"
curl() { command curl -sS --noproxy '*' --max-time 10 "$@" 2>&1 || echo "[curl exit $?]"; }

echo "# $(command curl -V | head -1 | cut -d' ' -f1-4)"
for v in 2 1.1; do
    got=$(curl -v -N "--http$v" --cacert "$ca" -H 'content-type: application/json' -d "$ask" "$url")
    ok "curl HTTP/$v, handshake" 'SSL connection using TLSv1.3' "$got"
    ok "curl HTTP/$v, head" "< HTTP/$v 200" "$got"
    ok "curl HTTP/$v, type" '< content-type: text/event-stream' "$got"
    ok "curl HTTP/$v, end" '^event: done' "$got"
done
ok "curl, without the authority" 'exit 60' "$(curl "$url")"
ok "curl, TLS 1.2 at most" 'exit 35' "$(curl --cacert "$ca" --tls-max 1.2 "$url")"
ok "curl, a client of OpenSSL 3.0 (X25519 first, P-384 last)" 'TLSv1.3.*(x25519|X25519) ' \
    "$(curl -v --cacert "$ca" --curves X25519:P-256:X448:P-521:P-384 "https://localhost:$port/healthz")"
ok "curl, P-256 only" 'TLSv1.3.*prime256v1' "$(curl -v --cacert "$ca" --curves P-256 "https://localhost:$port/healthz")"
ok "curl, clear text to the TLS port" 'exit (1|52|56)\]' "$(curl "http://localhost:$port/healthz")"
ok "curl, what the server says of itself" '^"tls":.*"versions":."TLSv1.3".' \
    "$(curl --cacert "$ca" "https://localhost:$port/v1/engine" | tr -d ' \n' | grep -o '"tls":{[^}]*}')"

echo "# $(go version)"
for v in 2 1; do ok "Go HTTP/$v" "^200 HTTP/$v.* TLS 1.3 .*done" "$(cd "$with" && go run client.go "$ca" "$url" $v "$ask" 2>&1)"; done
echo "# node $(node -v), openssl $(node -p process.versions.openssl)"
for v in 2 1; do ok "node HTTP/$v" '^200 (h2|http/1.1) TLSv1.3 .*done' "$(node "$with/client.mjs" "$ca" "$url" $v "$ask" 2>&1)"; done
echo "# $(python3 -c 'import sys,ssl; print("Python", sys.version.split()[0], ssl.OPENSSL_VERSION)')"
ok "Python" '^200 HTTP/1.1 TLSv1.3 .*done' "$(python3 -I "$with/client.py" "$ca" "$url" "$ask" 2>&1)"

echo "# a renewed certificate, without a restart"
subject() { curl -v --cacert "$ca" "https://localhost:$port/healthz" | sed -n 's/.*subject: //p'; }
ok "before" 'CN *= *om-server test one' "$(subject)"
install -m 600 "$fix/two.key" "$tmp/key.pem"
kill -HUP "$pid"; sleep 0.5
ok "a key that is not the certificate's changes nothing" 'CN *= *om-server test one' "$(subject)"
cp "$fix/two.pem" "$tmp/cert.pem"
kill -HUP "$pid"; sleep 0.5
ok "both renewed" 'CN *= *om-server test two' "$(subject)"
kill -TERM "$pid"; wait "$pid"; pid=
ok "the server ended well" 'run record written' "$(cat "$tmp/server.log")"

echo "# OpenAI's client: replies of API models recorded on 2026-12-19, sent again through this edge"
records=$root/evidence/review/relay-live/records
install -m 600 "$fix/one.key" "$tmp/key.pem"
"${bin%/*}/examples/stream_clock" serve --listen 127.0.0.1:0 --every-us 200 --tls-cert "$fix/one.pem" \
    --tls-key "$tmp/key.pem" --tokenizer-dir "$real" --records "$records" >"$tmp/recorded.log" 2>&1 &
pid=$!
for _ in $(seq 200); do
    port=$(sed -n 's/^listening .*://p' "$tmp/recorded.log")
    [ -n "$port" ] && break
    sleep 0.1
done
said=$("$openai" -I "$with/openai_client.py" "$ca" "https://localhost:$port/v1" "$(basename "$real")" "$records" 2>&1) ||
    { echo "FAIL $said"; exit 1; }
sed -E '/^HTTP/s/^/ok   OpenAI client: /; t; s/^/# /' <<<"$said"
kill -INT "$pid"; wait "$pid"; pid=
echo "all held"
