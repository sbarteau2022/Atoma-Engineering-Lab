#!/usr/bin/env bash
# Provenance: written in this repository for PR-MEM-2C's corpus c2, 2026-12-21.
# Records every session under OUT_DIR/sessions with scripts/bench/mem_corpus_record.sh,
# JOBS at a time, each job on its own relay port. A session whose om-loop did not exit 0
# is recorded once more (the first attempt is kept beside it as failed-NAME-attempt1);
# a session that fails twice is listed in OUT_DIR/excluded.txt, which `om-reuse mem2c
# --excluded` reads. The corpus is recorded ONCE: the script refuses to start where any
# session already has a RUN.txt or an excluded.txt exists, and where the freeze commit in
# sessions.txt is not the one preregistrations.freeze records for PR-MEM-2C.
#
# Usage: mem_corpus_c2_record.sh OUT_DIR UPSTREAM_URL MODEL_ID WORKSPACE COMMIT [JOBS]
set -euo pipefail
out="$1"; url="$2"; model="$3"; ws="$4"; commit="$5"; jobs="${6:-4}"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
frozen="$(awk '$1 == "PR-MEM-2C" { c = $3 } END { print c }' "$root/preregistrations.freeze")"
[ -n "$frozen" ] || { echo "PR-MEM-2C is not frozen" >&2; exit 2; }
head -1 "$out/sessions.txt" | grep -q "freeze $frozen\$" || { echo "sessions.txt was not drawn from the freeze commit $frozen" >&2; exit 2; }
if [ -e "$out/excluded.txt" ] || ls "$out"/sessions/*/RUN.txt >/dev/null 2>&1 || ls -d "$out"/failed-* >/dev/null 2>&1; then
  echo "corpus c2 is recorded once: $out already holds a recording" >&2; exit 2
fi
# Preflight: the one recording is not spent on a setup fault.
[ -x "$root/target/release/om-server" ] && [ -x "$root/target/release/om-loop" ] || { echo "build om-server and om-loop (release) first" >&2; exit 2; }
[ -d "$ws" ] || { echo "workspace $ws is missing" >&2; exit 2; }
iptables -S OUTPUT | grep -q -- "--uid-owner $(id -u rlrun) -j REJECT" || { echo "rlrun's traffic is not dropped" >&2; exit 2; }
: > "$out/excluded.txt"
one() {
  name="$1"; slot="$2"; d="$out/sessions/$name"; port=$((18080 + slot))
  for attempt in 1 2; do
    "$here/mem_corpus_record.sh" "$d" "$port" "$url" "$model" "$ws" "$commit" > "$out/sessions/$name.rec$attempt.log" 2>&1 || true
    if grep -q 'om-loop exit 0$' "$d/RUN.txt" 2>/dev/null; then echo "ok $name attempt $attempt"; return 0; fi
    if [ "$attempt" = 1 ]; then
      mkdir -p "$out/failed-$name-attempt1"
      for x in RUN.txt loop.out relay.err record run; do [ -e "$d/$x" ] && mv "$d/$x" "$out/failed-$name-attempt1/"; done
      sleep 20
    fi
  done
  echo "$name" >> "$out/excluded.txt"; echo "EXCLUDED $name"
}
export -f one; export out url model ws commit here
ls "$out/sessions" | grep -E '^s[0-9]+$' | sort | xargs -P "$jobs" -I{} --process-slot-var=SLOT bash -c 'one {} "$SLOT"'
sort -o "$out/excluded.txt" "$out/excluded.txt"
n=$(ls "$out/sessions" | grep -cE '^s[0-9]+$'); x=$(wc -l < "$out/excluded.txt")
echo "sessions $n recorded $((n - x)) excluded $x"
