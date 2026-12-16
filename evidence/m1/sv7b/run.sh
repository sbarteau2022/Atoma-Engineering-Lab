#!/usr/bin/env bash
# Provenance: written in this repository for packet SV-7b, 2026-12-16, from evidence/m1/v1-audit/retime/run.sh.
# Consumer: the SV-7b row of ONE_MIND.md §8.4.9. Decode time a step of main, of SV-7b with the content check
# off and of SV-7b with it on, alternating. Each build has its own worktree and its own cargo target folder.
# Usage: run.sh <main binary> <sv7b binary>    (writes beside itself; refuses to overwrite)
set -euo pipefail
OUT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$OUT/../../.."
[ ! -e "$OUT/runs.log" ] || { echo "refused: $OUT already holds a sitting" >&2; exit 2; }
IDS=evidence/m1/paged-sdpa/token_ids_32784.u32
DIGEST=7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93
M="$HOME/models/Qwen3.5-0.8B-8bit"
scripts/bench/m1_gate.sh "$OUT/gate.txt" 45
{ date -u +%Y-%m-%dT%H:%M:%SZ; uname -a; shasum -a 256 "$1" "$2"; sysctl vm.loadavg vm.swapusage; } > "$OUT/env.txt"
{
    for r in 1 2 3; do
        echo "arm main round $r"; "$1" decode "$M" $DIGEST $IDS 1024 64 paged-decode - vision_tower.
        echo "arm off round $r"; "$2" decode "$M" $DIGEST $IDS 1024 64 paged-decode - vision_tower.
        echo "arm on round $r"; "$2" decode "$M" $DIGEST $IDS 1024 64 paged-decode,content-check - vision_tower.
    done
} > "$OUT/runs.log"
{ date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.loadavg vm.swapusage; pmset -g therm; } >> "$OUT/env.txt"
pmset -g therm | scripts/bench/therm_gate.sh || { echo "VOID: therm_gate refused after the sitting" | tee "$OUT/VOID.txt" >&2; exit 1; }
awk '
/^arm/ { a = $2; r = $4; next }
/^step/ && $2 >= 16 { n[a, r]++; v[a, r, n[a, r]] = ($4 - $3) / 1e6 }
/^step/ { tok[a, r] = tok[a, r] " " $5; steps[a, r]++ }
function med(a, r,   i, j, t, k) {
    k = n[a, r]
    for (i = 1; i <= k; i++) x[i] = v[a, r, i]
    for (i = 2; i <= k; i++) { t = x[i]; for (j = i - 1; j > 0 && x[j] > t; j--) x[j + 1] = x[j]; x[j + 1] = t }
    return k % 2 ? x[(k + 1) / 2] : (x[k / 2] + x[k / 2 + 1]) / 2
}
function mid(p, q, s) { return p > q ? (q > s ? q : (p > s ? s : p)) : (p > s ? p : (q > s ? s : q)) }
END {
    for (r = 1; r <= 3; r++) {
        same = (steps["main", r] == 64 && tok["main", r] == tok["off", r] && tok["main", r] == tok["on", r]) ? "yes" : "NO"
        m[r] = med("main", r); f[r] = med("off", r); o[r] = med("on", r)
        printf "round %d: main %.3f ms, check off %.3f ms, check on %.3f ms a step (median of steps 16 to 63, n=%d, %d and %d), same tokens %s\n", r, m[r], f[r], o[r], n["main", r], n["off", r], n["on", r], same
    }
    a = mid(m[1], m[2], m[3]); b = mid(f[1], f[2], f[3]); c = mid(o[1], o[2], o[3])
    printf "median of the rounds: main %.3f ms, check off %.3f ms (%.3f of main), check on %.3f ms (%.3f of main)\n", a, b, b / a, c, c / a
}' "$OUT/runs.log" > "$OUT/summary.txt"
cat "$OUT/summary.txt"
