#!/usr/bin/env bash
# Provenance: written in this repository for trial LEFTOVERS-1 (ONE_MIND.md section 3.7.20), 2026-12-28.
# Trial LEFTOVERS-1: how much new text the automaton can draft with nothing trained, by replay.
#
# Usage: run.sh record OUT     fetch the pinned prompts and the model, record its replies into OUT/rec (about 40 minutes
#                              on 4 cores; other processors may give other bits, and so other replies at near-ties)
#        run.sh replay OUT     check OUT/rec against evidence/regulator/leftovers/rec.sha256 and run every arm (minutes)
#        run.sh parity OUT     check OUT/rec, then hold om-regulator's rule against the arm `ours-line` at every chance, at
#                              the M1's prices and at made-up ones for all four of our passes (packet SPEC-D8; needs cargo)
# Needs python3 with numpy; `record` also torch, transformers and pyarrow (PY=/path/to/python).
set -euo pipefail
WHAT=${1:?usage: run.sh record|replay|parity OUT}
OUT=${2:?usage: run.sh record|replay|parity OUT}
PY=${PY:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
EVIDENCE=$(cd "$HERE/../../../evidence/regulator/leftovers" && pwd)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
KINDS="code math chat agent"
M1=2=1.27,4=1.80,after=0.36          # evidence/m1/spec-s1/summary.txt, 8 bit, P=512
FLAT=2=1.14,4=1.14,8=1.14            # an H100: 25.0 ms for 16 rows, 21.9 for one (DLoop, FRONTIER A-SPEC); not our chip
T4=2=1.65,3=2.15,4=2.83,after=0.28   # evidence/kaggle/pass-t4/times.txt, 8 bit, 512 tokens
mkdir -p "$OUT/rec" "$OUT/arms"

if [ "$WHAT" = record ]; then
  mkdir -p "$OUT/data"
  "$PY" -I -B "$HERE/record.py" fetch "$OUT/data" "$OUT/model"
  "$PY" -I -B "$HERE/record.py" prompts "$OUT/data" "$OUT/model" "$OUT/prompts.json"
  for split in fit test; do
    for kind in $KINDS; do
      OMP_NUM_THREADS=$(nproc) "$PY" -I -B "$HERE/record.py" replies "$OUT/model" "$OUT/prompts.json" "$kind" "$split" \
        "$OUT/rec/$kind-$split.npz"
    done
  done
  exit
fi
[ "$WHAT" = replay ] || [ "$WHAT" = parity ] || { echo "leftovers: no command $WHAT" >&2; exit 2; }
(cd "$OUT/rec" && sha256sum -c --quiet "$EVIDENCE/rec.sha256")
files() { for kind in $KINDS; do printf '%s/rec/%s-%s.npz ' "$OUT" "$kind" "$1"; done | xargs | tr ' ' ,; }
FIT=$(files fit) TEST=$(files test)
if [ "$WHAT" = parity ]; then
  cd "$HERE/../../.."
  cargo test --release --locked -q -p om-regulator --test counted --no-run
  held() { # NAME any|priced PRICES-OF-ROWS PRICES-OF-DRAFTS
    "$PY" -I -B "$HERE/schedule.py" "$3" "$2" "$FIT,$TEST" "$OUT/$1.bin"
    OM_COUNTED="$OUT/$1.bin" OM_COUNTED_PRICES=$4 OM_COUNTED_LENGTHS=$2 \
      cargo test --release --locked -q -p om-regulator --test counted -- --ignored --nocapture the_rule_is_the_arm | grep '^chances'
  }
  held m1 any "$M1" 3=180,1=127,after=36 > "$OUT/parity-m1.txt" &
  held wide priced 2=1.27,4=1.80,8=2.60,16=4.40,after=0 15=440,7=260,3=180,1=127,after=0 > "$OUT/parity-wide.txt" &
  wait
  for name in m1 wide; do sed "s/^/$name: /" "$OUT/parity-$name.txt"; done | tee "$OUT/parity.txt"
  [ "$(grep -c 'other than tested 0,' "$OUT/parity.txt")" = 2 ]
  exit
fi
export ARMS="$OUT/arms"
{
  for b in 2 4 8; do for arm in copy sssd tr logit ours sssd-line ours-line; do echo "$b $arm"; done; done
  for arm in lr no-history no-votes no-rows; do echo "4 $arm"; done
  for price in $M1 $T4 $FLAT; do for arm in pools ours-line ours; do echo "$price $arm"; done; done
} | xargs -P "$(nproc)" -L 1 sh -c '"$0" -I -B "$1" "$2" "$3" "$4" "$5" > "$ARMS/$4-$5.txt"' "$PY" "$HERE/replay.py" "$FIT" "$TEST"
"$PY" -I -B "$HERE/replay.py" read "$OUT"/arms/*.txt > "$OUT/read.txt"
"$PY" -I -B "$HERE/replay.py" lines "$OUT"/arms/*.txt | tee "$OUT/lines.txt"
