#!/usr/bin/env bash
# Provenance: written in this repository for packets K-10 and K-11 (ONE_MIND.md 8.4.7), 2026-12-16.
# Consumer: evidence/m1/k11-arms/exact.txt. Exactness, not a timing: each test arm against main's paged step on
# the 13 prompts of PR-MLX-3, 64 greedy tokens: the tokens, the K/V pages and recurrent state left behind, and,
# for scale-table, the bits of the logits at every step. Any difference exits 1.
# Usage: scripts/bench/k11_exact.sh <8|4 ...> [-- <case> ...]   (the parity runner must be built)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
BIN=sandbox/mlx-executor/parity/target/release/sandbox-mlx-executor-parity
CASES=evidence/m1/mlx3/cases-mlx3.txt
WIDTHS=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do WIDTHS+=("$1"); shift; done; [ $# -eq 0 ] || shift
[ "${#WIDTHS[@]}" -gt 0 ] || { echo "refused: no checkpoint width" >&2; exit 2; }
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
python3 -I - "$CASES" "$W" "$@" <<'PY'
import struct, sys
name, want, done = None, set(sys.argv[3:]), []
for line in open(sys.argv[1]):
    w = line.split()
    if w[:1] == ["case"]:
        name = w[1]
    elif w[:1] == ["ids"]:
        v = [int(x) for x in w[2:]]
        if len(v) != int(w[1]):
            raise SystemExit("refused: case %s states %s ids and holds %d" % (name, w[1], len(v)))
        if not want or name in want:
            open("%s/%s.u32" % (sys.argv[2], name), "wb").write(struct.pack("<%dI" % len(v), *v))
            done.append(name)
if not done or want - set(done):
    raise SystemExit("refused: no such case: %s" % sorted(want - set(done)))
PY
one() { # arm -> TOKENS STATE LOGITS
    "$BIN" decode "$HOME/models/Qwen3.5-0.8B-${q}bit" "$D" "$f" "$n" 64 "$1" "$W/state" vision_tower. > "$W/run"
    [ "$(grep -c '^step ' "$W/run")" -eq 64 ] || { echo "refused: $1 did not run 64 steps" >&2; exit 2; }
    TOKENS=$(awk '/^step /{print $5}' "$W/run" | shasum -a 256 | cut -c1-16)
    LOGITS=$(awk '/^logits /{print $3}' "$W/run" | shasum -a 256 | cut -c1-16)
    STATE=$(shasum -a 256 "$W/state" | cut -c1-16); rm "$W/state"
}
BAD=0
for q in "${WIDTHS[@]}"; do
    case $q in
        8) D=7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 ;;
        4) D=b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469 ;;
        *) echo "refused: width $q" >&2; exit 2 ;;
    esac
    for f in "$W"/*.u32; do
        n=$(($(wc -c < "$f") / 4)); one paged-decode,logits-fnv; T=$TOKENS S=$STATE L=$LOGITS
        LINE="${q}bit $(basename "$f" .u32) prompt $n main tokens $T state $S logits $L :"
        for a in scale-table,logits-fnv token-only overlap scale-table cpu-head=10 cpu-head=20 cpu-head=30; do
            one "paged-decode,$a"; R=ok
            [ "$TOKENS" = "$T" ] || R=TOKENS-DIFFER
            [ "$STATE" = "$S" ] || R=$R,STATE-DIFFERS
            case $a in *logits-fnv) [ "$LOGITS" = "$L" ] || R=$R,LOGITS-DIFFER ;; esac
            [ "$R" = ok ] || BAD=$((BAD + 1)); LINE="$LINE $a $R;"
        done
        echo "$LINE"
    done
done
echo "differences: $BAD"; [ "$BAD" -eq 0 ]
