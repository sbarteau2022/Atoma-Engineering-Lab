#!/usr/bin/env bash
# Provenance: written in this repository for the audit of PR 48 (packet SV-7), 2026-12-15.
# Consumer: that audit. Decode time a step of two builds of the parity program, main and
# submit/v1-batch, alternating. Each build has its own worktree and its own cargo target folder.
# Usage: run.sh <main binary> <v1 binary>    (writes beside itself; refuses to overwrite)
set -euo pipefail
OUT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$OUT/../../../.."
[ ! -e "$OUT/runs.log" ] || { echo "refused: $OUT already holds a sitting" >&2; exit 2; }
IDS=evidence/m1/paged-sdpa/token_ids_32784.u32
DIGEST=7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93
M="$HOME/models/Qwen3.5-0.8B-8bit"
scripts/bench/m1_gate.sh "$OUT/gate.txt" 45
{ date -u +%Y-%m-%dT%H:%M:%SZ; uname -a; shasum -a 256 "$1" "$2"; sysctl vm.loadavg vm.swapusage; } > "$OUT/env.txt"
{
    for r in 1 2 3; do
        echo "arm main round $r"; "$1" decode "$M" $DIGEST $IDS 1024 64 paged-decode - vision_tower.
        echo "arm v1 round $r"; "$2" decode "$M" $DIGEST $IDS 1024 64 paged-decode - vision_tower.
    done
} > "$OUT/runs.log"
{ date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.loadavg vm.swapusage; pmset -g therm; } >> "$OUT/env.txt"
pmset -g therm | scripts/bench/therm_gate.sh || { echo "VOID: therm_gate refused after the sitting" | tee "$OUT/VOID.txt" >&2; exit 1; }
awk '
/^arm/ { a = $2; r = $4; next }
/^step/ && $2 >= 16 { n[a, r]++; v[a, r, n[a, r]] = ($4 - $3) / 1e6 }
/^step/ { tok[a, r] = tok[a, r] " " $5 }
function med(a, r,   i, j, t, k) {
    k = n[a, r]
    for (i = 1; i <= k; i++) x[i] = v[a, r, i]
    for (i = 2; i <= k; i++) { t = x[i]; for (j = i - 1; j > 0 && x[j] > t; j--) x[j + 1] = x[j]; x[j + 1] = t }
    return k % 2 ? x[(k + 1) / 2] : (x[k / 2] + x[k / 2 + 1]) / 2
}
function mid(p, q, s) { return p > q ? (q > s ? q : (p > s ? s : p)) : (p > s ? p : (q > s ? s : q)) }
END {
    for (r = 1; r <= 3; r++) {
        m[r] = med("main", r); w[r] = med("v1", r)
        printf "round %d: main %.3f ms, v1 %.3f ms a step (median of steps 16 to 63, n=%d and %d), same tokens %s\n", r, m[r], w[r], n["main", r], n["v1", r], (tok["main", r] == tok["v1", r] ? "yes" : "NO")
    }
    a = mid(m[1], m[2], m[3]); b = mid(w[1], w[2], w[3])
    printf "median of the rounds: main %.3f ms, v1 %.3f ms, difference %.3f ms, v1/main %.3f\n", a, b, b - a, b / a
}' "$OUT/runs.log" > "$OUT/summary.txt"
cat "$OUT/summary.txt"
