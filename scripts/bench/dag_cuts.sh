#!/bin/bash
# The same chat requests with prefix reuse off and on, at 8 and 4 bit: are the greedy replies the same?
# Provenance: written in this repository (2026-12-17) for packet dag-equal-cuts. Consumer: evidence/m1/dag/cuts.
#
# Usage: dag_cuts.sh <om-server> <its commit> <om-server from before the change> <its commit> <models dir> <out file>
#
# Arms, each request sent with temperature 0 as saved in evidence/m1/dag/cuts/requests:
#   off     --prefix off, all requests twice through one server
#   reuse   --prefix dag, the same; from the second request on, state is reused
#   cold    --prefix dag, a fresh server for each request: the cuts of dag and nothing reused
#   before  as cold, with the server from before the change: other cuts and nothing reused
# The pieces a lone request was prefilled in are its server's steps less the steps that decode: steps - ids + 1.
# Nothing is timed. One server at a time.
set -u
[ $# = 6 ] || { echo "usage: dag_cuts.sh <om-server> <commit> <old om-server> <old commit> <models dir> <out file>"; exit 2; }
new=$1 new_c=$2 old=$3 old_c=$4 models=$5 out=$6
reqs=$(cd "$(dirname "$0")/../../evidence/m1/dag/cuts/requests" && pwd) || exit 2
[ ! -e "$out" ] || { echo "refused: $out exists"; exit 2; }
port=4817 url=http://127.0.0.1:4817
w=$(mktemp -d) || exit 2
pid=
stop() { [ -z "$pid" ] || { kill -INT "$pid" 2>/dev/null; wait "$pid"; pid=; }; }
trap 'stop; rm -rf "$w"' EXIT
start() { # <binary> <model dir> <run name> [flags]
    local bin=$1 m=$2 run=$3; shift 3
    mkdir "$w/$run"
    "$bin" --listen 127.0.0.1:$port --engine mlx --model "$m" --tokenizer-dir "$m" --run-dir "$w/$run" --context 1280 "$@" >"$w/$run.log" 2>&1 &
    pid=$!
    for _ in $(seq 240); do
        grep -q 'listening on' "$w/$run.log" && return 0
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
    done
    echo "refused: the server did not start"; tail -3 "$w/$run.log"; exit 2
}
ask() { # <request> <model name> <reply name>
    sed "s/\"model\":\"[^\"]*\"/\"model\":\"$2\"/" "$reqs/$1.json" |
        curl -sS --fail-with-body -H 'content-type: application/json' --data-binary @- "$url/v1/chat/completions" >"$w/$3" ||
        { echo "refused: request $1 failed"; cat "$w/$3"; exit 2; }
}
names=$(cd "$reqs" && ls ./*.json | sed 's#^\./##; s#\.json$##')
{
    echo "commit $new_c"
    echo "before $old_c"
    echo "server $(shasum -a 256 "$new" | cut -d' ' -f1)"
    echo "before_server $(shasum -a 256 "$old" | cut -d' ' -f1)"
    for r in $names; do echo "request $r $(shasum -a 256 "$reqs/$r.json" | cut -d' ' -f1)"; done
} >"$w/out"
dag="--prefix dag --checkpoint-stride 1 --restore-points off"
for bits in 8bit 4bit; do
    name=Qwen3.5-0.8B-$bits m=$models/Qwen3.5-0.8B-$bits
    for arm in off reuse; do
        flags="--prefix off"; [ $arm = off ] || flags=$dag
        # shellcheck disable=SC2086
        start "$new" "$m" "$bits-$arm" $flags
        for round in 1 2; do for r in $names; do ask "$r" "$name" "$bits.$arm$round.$r"; done; done
        stop
    done
    for arm in cold before; do
        bin=$new; [ $arm = cold ] || bin=$old
        for r in $names; do
            # shellcheck disable=SC2086
            start "$bin" "$m" "$bits-$arm-$r" $dag
            ask "$r" "$name" "$bits.$arm.$r"
            stop
        done
    done
done
python3 -I - "$w" $names >>"$w/out" <<'P' || { echo "refused: the replies could not be read"; exit 2; }
import json, re, sys
w, names = sys.argv[1], sys.argv[2:]
bad = 0
def reply(f):
    j = json.load(open("%s/%s" % (w, f)))
    c = j["choices"][0]
    m = c["message"]
    calls = [(t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []]
    return (m.get("content"), calls, c["finish_reason"], j["usage"]["completion_tokens"]), j["usage"]["prompt_tokens"], j["om"]["prefix_hit_tokens"]
def pieces(run, ids):
    steps, out = map(int, re.search(r"run: steps=(\d+) steps_failed=0 tokens_out=(\d+) ", open("%s/%s.log" % (w, run)).read()).groups())
    return steps - out + 1
print("bits  request prompt  reused(1st,2nd)  pieces(cold,before)  same reply as off: off again, reuse 1st, reuse 2nd, cold, before")
for bits in ("8bit", "4bit"):
    for r in names:
        off, prompt, _ = reply("%s.off1.%s" % (bits, r))
        arms = {a: reply("%s.%s.%s" % (bits, a, r)) for a in ("off2", "reuse1", "reuse2", "cold", "before")}
        same = [arms[a][0] == off for a in ("off2", "reuse1", "reuse2", "cold", "before")]
        bad += not all(same[:4]) or arms["cold"][2] != 0 or arms["before"][2] != 0 or arms["reuse2"][2] == 0
        n = [pieces("%s-%s-%s" % (bits, a, r), 0) for a in ("cold", "before")]
        bad += n[0] != -(-prompt // 64)
        print("%s  %-7s %-6d  %d,%d  %d,%d  %s" % (bits, r, prompt, arms["reuse1"][2], arms["reuse2"][2], n[0], n[1], " ".join("same" if s else "OTHER" for s in same)))
print("RESULT %s" % ("every reply with reuse is the reply without it" if not bad else "%d rows are not as expected" % bad))
P
cp "$w/out" "$out" && cat "$out"
grep -q '^RESULT every' "$out"
