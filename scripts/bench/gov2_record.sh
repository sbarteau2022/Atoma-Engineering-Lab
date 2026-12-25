#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-25, for PR-GOV-2 (packet GOV-ACT, ONE_MIND.md).
# Runs PR-GOV-2's sessions, or its pilot, with corpus c3's recorder and all of its guards. The block
# itself is refused until preregistrations.freeze names PR-GOV-2 and the runner's sources are the
# freeze commit's. After an outage run the same command again: what is recorded stays.
#
# Usage: gov2_record.sh pilot|long|turns|block OUT_DIR UPSTREAM_URL MODEL_ID WORKSPACE [JOBS]
set -euo pipefail
kind="$1"; out="$2"; url="$3"; model="$4"; ws="$5"; jobs="${6:-3}"
here="$(cd "$(dirname "$0")" && pwd)"; root="$(git -C "$here" rev-parse --show-toplevel)"
pin="$(sed -n 's/^PIN = "\([0-9a-f]*\)"$/\1/p' "$here/mem_corpus_c3_gen.py")"
case "$kind" in
  pilot|long|turns) want=("--$kind");;
  block) want=()
    frozen="$(awk '$1 == "PR-GOV-2" { c = $3 } END { print c }' "$root/preregistrations.freeze")"
    [ -n "$frozen" ] || { echo "PR-GOV-2 is not frozen: no session of it is run" >&2; exit 2; }
    git -C "$root" diff --quiet "$frozen" -- scripts/bench/gov2_prepare.py scripts/bench/gov2_record.sh scripts/bench/mem_corpus_c3_{gen.py,session.sh,record.sh,bridge.py,setup.sh} scripts/verify/gov2_read.py crates/om-harness crates/om-harness-model crates/om-regulator crates/om-server || { echo "the runner, the reader, the loop or the relay differ from the freeze commit $frozen" >&2; exit 2; };;
  *) echo "the first argument is pilot, long, turns or block" >&2; exit 2;;
esac
resume=""
if [ -e "$out/plan.txt" ]; then
  head -1 "$out/plan.txt" | grep -qx "om-gov2-plan 1 $kind" || { echo "$out holds another run" >&2; exit 2; }
  resume=1
else
  mkdir -p "$out"; python3 -I -B "$here/gov2_prepare.py" "$root" "$out" "${want[@]}"
fi
[ -e "$out/excluded.txt" ] || resume=""
C3_REHEARSAL=1 C3_PAIRS=1 C3_RESUME="$resume" "$here/mem_corpus_c3_record.sh" "$out" "$url" "$model" "$ws" "$pin" "$jobs"
