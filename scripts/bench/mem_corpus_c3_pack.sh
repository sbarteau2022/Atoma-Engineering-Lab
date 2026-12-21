#!/usr/bin/env bash
# Provenance: written in this repository for PR-MEM-2D's corpus c3, 2026-12-21.
# Packs a recorded corpus c3 for the commit that precedes every om-reuse run on it:
#   EVIDENCE/sessions.tar.xz   per session: task.txt, turns.txt, focus.txt, RUN.txt, loop.out,
#                              relay.err, record/, run/, diff.patch, verify.txt, verify.log and
#                              the recorder's logs; and every failed-NAME-attempt1 folder
#                              (the overlay's upper directory, the built files, is not kept);
#   EVIDENCE/MANIFEST.sha256   the SHA-256 of every file in the archive, by path;
#   EVIDENCE/diffs/NAME.patch and NAME.verify.txt   each session's diff against the pin and its checks;
#   EVIDENCE/sessions.txt, split.txt, excluded.txt.
# Usage: mem_corpus_c3_pack.sh OUT_DIR EVIDENCE_DIR
set -euo pipefail
out="$(cd "$1" && pwd)"; ev="$2"
[ -f "$out/excluded.txt" ] && [ -f "$out/DONE" ] || { echo "$out holds no finished recording" >&2; exit 2; }
for d in "$out"/sessions/s[0-9]*/; do
  n="$(basename "$d")"
  grep -qx "$n" "$out/excluded.txt" || [ -f "$d/RUN.txt" ] || { echo "$n is neither recorded nor excluded" >&2; exit 2; }
done
mkdir -p "$ev/diffs"
list="$(mktemp)"
( cd "$out" && find sessions $(ls -d failed-* outage-* 2>/dev/null) -path '*/upper' -prune -o -type f ! -name bridge.sock -print | LC_ALL=C sort ) > "$list"
[ -s "$list" ] || { echo "nothing to pack under $out" >&2; exit 2; }
( cd "$out" && xargs -a "$list" -d '\n' sha256sum ) > "$ev/MANIFEST.sha256"
tar -C "$out" --owner=0 --group=0 --numeric-owner --mtime='2026-12-21 00:00:00Z' -cJf "$ev/sessions.tar.xz" -T "$list"
rm -f "$list"
cp "$out/sessions.txt" "$out/split.txt" "$out/excluded.txt" "$out/DONE" "$out/BINARIES" "$ev/"
[ ! -f "$out/INTERRUPTED.txt" ] || cp "$out/INTERRUPTED.txt" "$ev/"
for d in "$out"/sessions/s[0-9]*/; do
  n="$(basename "$d")"
  [ -f "$d/diff.patch" ] && cp "$d/diff.patch" "$ev/diffs/$n.patch"
  [ -f "$d/verify.txt" ] && cp "$d/verify.txt" "$ev/diffs/$n.verify.txt"
done
pass=0; changed=0
for v in "$ev"/diffs/*.verify.txt; do
  grep -q '^diff_files 0 ' "$v" && continue
  changed=$((changed + 1))
  [ "$(grep -c '^PASS cargo ' "$v")" = 4 ] && pass=$((pass + 1))
done
echo "packed $(wc -l < "$ev/MANIFEST.sha256") files; sessions with a diff: $changed; of them passing all four checks: $pass"
