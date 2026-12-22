#!/bin/bash
# EXPLORATORY one-stream timing on R-035's decode cell (4,000 bytes, 256 new tokens), committed client, gate and reader figures.
# usage: time1.sh OUT ROUNDS RATIOS "arm|server flags" ...   RATIOS e.g. C/A,C/B
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1env.sh; cd "$R" || exit 1
OUT=$1; ROUNDS=$2; RATIOS=$3; shift 3; ARMS=("$@"); PORT=4811; mkdir -p "$OUT/servers" "$OUT/runs"; T=$(mktemp -d)
git show 651cb11:ONE_MIND.md > $T/prompts || exit 1; : > "$OUT/raw.jsonl"; : > "$OUT/conditions.txt"
{ echo "EXPLORATORY, not a ledger row"; echo "commit $H"; shasum -a 256 $B; date -u; sysctl vm.swapusage vm.loadavg; pmset -g therm; pmset -g batt | head -1; printf 'arm %s\n' "${ARMS[@]}"; } > "$OUT/env.txt"
PID=; trap '[ -z "$PID" ] || kill $PID 2>/dev/null' EXIT; swap() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
for ((r=0; r<ROUNDS; r++)); do
 [ $((r%2)) = 0 ] && QS="8 4" || QS="4 8"
 for q in $QS; do for ((k=0; k<${#ARMS[@]}; k++)); do
   a=${ARMS[$(((k+r)%${#ARMS[@]}))]}; name=${a%%|*}; m=$HOME/models/Qwen3.5-0.8B-${q}bit; tag=r$r-${q}bit-$name
   scripts/bench/m1_gate.sh "$OUT/gate.txt" 240 || { echo "gate never passed before $tag"; exit 1; }
   S0=$(swap); $B --listen 127.0.0.1:$PORT --engine mlx --model "$m" --tokenizer-dir "$m" --run-dir "$OUT/runs/$tag" ${a#*|} > "$OUT/servers/$tag.log" 2>&1 & PID=$!
   for i in $(seq 600); do nc -z 127.0.0.1 $PORT 2>/dev/null && break; kill -0 $PID 2>/dev/null || { echo "$tag did not start"; tail -3 "$OUT/servers/$tag.log"; exit 1; }; sleep 0.5; done
   S0=$(swap)
   ask() { python3 -I scripts/bench/inf1_client.py ours $PORT Qwen3.5-0.8B-${q}bit $T/prompts 4000 $1 "$tag 4000 $1"; }
   ask warmup >> "$OUT/warmups.jsonl"; ask 1 >> "$OUT/raw.jsonl"
   RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?; echo "$tag therm $RC swap_before_mb $S0 swap_after_mb $(swap) load_after $(sysctl -n vm.loadavg | cut -d" " -f2) others_building $(pgrep -f "cargo-mutants mutants|rustc" | wc -l | tr -d " ")" >> "$OUT/conditions.txt"
   kill $PID; wait $PID; PID=
 done; done
done
python3 -I - "$OUT" "$RATIOS" <<'PY' | tee "$OUT/summary.txt"
import json, statistics, sys, os
sys.path.insert(0, os.getcwd() + "/scripts/bench")
from inf1_read import breach, figures  # the committed reader's own figures
out, ratios = sys.argv[1:3]
swap = {l.split()[0]: (l.split()[4], l.split()[6], l.split()[2]) for l in open(out + "/conditions.txt")}
cells, texts = {}, {}
print("EXPLORATORY, not a ledger row: R-035's 4,000-byte one-stream cell, 256 new tokens")
print("run                  first token ms  decode tok/s  swap MB before/after")
for line in open(out + "/raw.jsonl"):
    d = json.loads(line); tag = d["label"].split()[0]; r, q, arm = tag.split("-"); why = breach(d)
    f = None if why else figures([d])[0]; cells.setdefault((q, arm), {})[int(r[1:])] = f; texts.setdefault(q, set()).add(d.get("text"))
    print("%-20s %s  %s/%s therm %s" % (tag, "VOID " + str(why) if why else "%10.2f %13.2f" % tuple(f[:2]), *swap.get(tag, ("?", "?", "?"))))
for (q, arm), c in sorted(cells.items()):
    v = [x for x in c.values() if x]
    for i, n in enumerate(("first token ms", "decode tok/s")):
        x = [f[i] for f in v]; print("%s %-8s %-15s median %8.2f  low %8.2f  high %8.2f  runs %d" % (q, arm, n, statistics.median(x), min(x), max(x), len(x)))
for q in ("8bit", "4bit"):
    print("%s distinct reply texts over all runs: %d" % (q, len(texts.get(q, ()))))
    for p in ratios.split(","):
        a, b = p.split("/")
        for i, n in ((1, "decode tok/s"), (0, "first token ms")):
            z = [cells[q, a][r][i] / cells[q, b][r][i] for r in sorted(cells[q, a]) if cells[q, a][r] and cells[q, b].get(r)]
            print("%s %s %s/%s median paired ratio %.4f  by round %s" % (q, n, a, b, statistics.median(z), " ".join("%.4f" % x for x in z)))
PY
grep -h "step program\|steps enqueued" "$OUT"/servers/*.log | sort | uniq -c > "$OUT/server-lines.txt"; sysctl vm.swapusage | tee -a "$OUT/env.txt"
