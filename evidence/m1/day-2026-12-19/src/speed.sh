#!/bin/bash
# R-035's decode cell (4,000 bytes, one stream, 256 new tokens) with the committed client and gate.
# usage: speed.sh OUT TITLE ROUNDS arm=kind:binary ...   kind ours|mlxlm
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh; export HF_HUB_OFFLINE=1
cd "/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix" || exit 1
OUT=$1; TITLE=$2; ROUNDS=$3; shift 3; ARMS=("$@"); PORT=4811; mkdir -p "$OUT/servers" "$OUT/runs"; W=$(mktemp -d)
git show 651cb11:ONE_MIND.md > $W/prompts
{ echo "$TITLE"; echo "commit $(git rev-parse HEAD)"; date -u; sysctl vm.swapusage vm.loadavg; pmset -g therm; pmset -g batt | head -1; for a in "${ARMS[@]}"; do echo "arm $a"; b=${a#*:}; [ -f "$b" ] && shasum -a 256 "$b"; done; } > "$OUT/env.txt"
PID=; trap '[ -z "$PID" ] || kill $PID 2>/dev/null' EXIT
for ((r=0; r<ROUNDS; r++)); do
 [ $((r%2)) = 0 ] && QS="8 4" || QS="4 8"
 for q in $QS; do
  for ((k=0; k<${#ARMS[@]}; k++)); do
   a=${ARMS[$(((k+r)%${#ARMS[@]}))]}; name=${a%%=*}; kind=${a#*=}; kind=${kind%%:*}; bin=${a#*:}; m=$HOME/models/Qwen3.5-0.8B-${q}bit; tag=r$r-${q}bit-$name
   scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "gate never passed before $tag"; exit 1; }
   if [ $kind = ours ]; then model=Qwen3.5-0.8B-${q}bit; "$bin" --listen 127.0.0.1:$PORT --engine mlx --model "$m" --tokenizer-dir "$m" --run-dir "$OUT/runs/$tag" > "$OUT/servers/$tag.log" 2>&1 & PID=$!
   else model=default_model; "$bin" --model "$m" --host 127.0.0.1 --port $PORT --prompt-cache-size 0 > "$OUT/servers/$tag.log" 2>&1 & PID=$!; fi
   for i in $(seq 600); do nc -z 127.0.0.1 $PORT 2>/dev/null && break; kill -0 $PID 2>/dev/null || { echo "$tag did not start"; exit 1; }; sleep 0.5; done
   ask() { python3 -I scripts/bench/inf1_client.py $kind $PORT $model $W/prompts 4000 $1 "$tag 4000 $1"; }
   ask warmup >> "$OUT/warmups.jsonl"; ask 1 >> "$OUT/raw.jsonl"
   RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?; echo "$tag therm $RC $(sysctl -n vm.swapusage)" >> "$OUT/conditions.txt"
   kill $PID; wait $PID; PID=
  done
 done
done
{ echo "$TITLE"; python3 -I - "$OUT" <<'PY'
import json, statistics, sys, os
sys.path.insert(0, os.getcwd() + "/scripts/bench")
from inf1_read import breach, figures  # the committed reader's own figures
cells = {}
for line in open(sys.argv[1] + "/raw.jsonl"):
    d = json.loads(line); r, q, arm = d["label"].split()[0].split("-")
    why = breach(d); cells.setdefault((q, arm), {})[int(r[1:])] = None if why else figures([d])[0]
    if why: print("VOID", d["label"], why)
for (q, arm), c in sorted(cells.items()):
    v = [x for x in c.values() if x]
    for i, n in enumerate(("first token ms", "decode tok/s")):
        x = [f[i] for f in v]; print("%s %-7s %-15s median %8.2f  low %8.2f  high %8.2f  rounds %d" % (q, arm, n, statistics.median(x), min(x), max(x), len(x)))
for q in ("8bit", "4bit"):
    arms = sorted({a for (w, a) in cells if w == q})
    for i, a in enumerate(arms):
        for b in arms[i+1:]:
            ra = [cells[q, a][r][1] / cells[q, b][r][1] for r in cells[q, a] if cells[q, a][r] and cells[q, b].get(r)]
            print("%s decode %s / %s median paired ratio %.4f  by round %s" % (q, a, b, statistics.median(ra), " ".join("%.4f" % x for x in ra)))
PY
} | tee "$OUT/summary.txt"
sysctl vm.swapusage | tee -a "$OUT/env.txt"
