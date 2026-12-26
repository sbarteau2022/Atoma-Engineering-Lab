#!/usr/bin/env bash
# Provenance: written in this repository for PR-CIRC-2 (ONE_MIND.md section 6), 2026-12-26.
# The whole of PR-CIRC-2 from the committed archive: enrol each of pilot 3's ten sessions in a mind of its own, export
# it, build its recall store, read every session's replies against the other arm's five stores, decide.
#
#   circ2.sh atoms OUT   the stores, held to evidence/harness/first-circuit/pins.txt; then only how many exchanges the template refuses. No reply is read
#                        against a store and nothing of the request's own drafts is shown: this may run before the freeze.
#   circ2.sh read OUT    `atoms`, then all of it twice from the archive, compared byte for byte, and the verdict.
#                        Refused until preregistrations.freeze holds PR-CIRC-2.
#
# Needs om-loop built with the mind (`--features om-harness-model/mind`) and om-server; BIN names their folder.
# TOK is the Qwen3.5-0.8B tokenizer's folder (branch fixtures/qwen35-tokenizer).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode="${1:?atoms or read}" out="${2:?a new folder}"
bin="${BIN:-target/release}" tok="${TOK:?the tokenizer folder}"
archive=evidence/harness/governor-live/pilot-3.tar.xz
pins=evidence/harness/first-circuit/pins.txt
K=(s001 s004 s005 s008 s009) A=(s002 s003 s006 s007 s010)

case "$mode" in
  atoms) ;;
  read) grep -q '^PR-CIRC-2 ' preregistrations.freeze || { echo "circ2: PR-CIRC-2 is not frozen; no reply is read" >&2; exit 2; } ;;
  *) echo "circ2: $mode: atoms or read" >&2; exit 2 ;;
esac
[ ! -e "$out" ] || { echo "circ2: $out exists" >&2; exit 2; }
(cd "$(dirname "$archive")" && grep ' pilot-3.tar.xz$' SHA256SUMS | sha256sum -c --quiet)
mkdir -p -m 700 "$out"

stores() { # folder
  local d="$1" s
  mkdir -m 700 "$d" "$d/enrol" "$d/mind" "$d/atoms" "$d/store"
  tar -xJf "$archive" -C "$d"
  for s in "${K[@]}" "${A[@]}"; do
    local run="$d/gov2pilot3/sessions/$s"
    "$bin/om-loop" mind enrol --run-dir "$run/run" --accept "$run/verify.txt" --out "$d/enrol/$s" --dir "$d/mind/$s" > "$d/enrol/$s.out"
    "$bin/om-loop" mind export --dir "$d/mind/$s" --out "$d/atoms/$s" > /dev/null
    "$bin/om-server" recall-store --out "$d/store/$s" --tokenizer-dir "$tok" --atoms "$d/atoms/$s" > "$d/store/$s.txt"
    sed "s/^atom \([0-9a-f]*\) .*/$s \1/" "$d/atoms/$s/atoms.txt" >> "$d/atoms.txt"
  done
  { sha256sum "$tok"/{tokenizer.json,tokenizer_config.json,chat_template.jinja} | sed "s# .*/# #"
    (cd "$d" && sha256sum atoms/*/atoms.txt store/s0??); } > "$d/pins.txt"
}

replies() { # folder: every session against the other arm's stores
  local d="$1" s r; mkdir "$d/read"
  one() { local s="$1"; shift
    local with=(); for r in "$@"; do with+=(--store "$r=$d/store/$r"); done
    "$bin/om-server" relay-draft "$d/gov2pilot3/sessions/$s/record" --tokenizer-dir "$tok" "${with[@]}" > "$d/read/$s.txt"; }
  local pids=()
  for s in "${K[@]}"; do one "$s" "${A[@]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done; pids=()
  for s in "${A[@]}"; do one "$s" "${K[@]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done
}

stores "$out/a"
cmp "$out/a/pins.txt" "$pins" || { echo "circ2: the tokenizer, atoms or stores are not the pinned ones ($pins)" >&2; exit 1; }
if [ "$mode" = atoms ]; then
  for s in "${K[@]}" "${A[@]}"; do
    "$bin/om-server" relay-draft "$out/a/gov2pilot3/sessions/$s/record" --tokenizer-dir "$tok" \
      | awk -v s="$s" '/^exchange /{w++} /^skip /{k++} /why=not_forceable/{r++} END{print s, "walked", w+0, "skipped", k+0, "refused", r+0}'
  done | tee "$out/refused.txt"
  exit 0
fi
stores "$out/b"
replies "$out/a"; replies "$out/b"
for f in pins.txt atoms.txt read; do
  diff -r "$out/a/$f" "$out/b/$f" > /dev/null || { echo "P2 bytes FALSIFIED: $f differs between the two runs" | tee "$out/verdict.txt"; exit 1; }
done
{ echo "P2 bytes HOLDS: two runs from the archive gave the same stores and the same reads"
  python3 -I -B scripts/verify/circ2_read.py "$out/a/read" "$out/a/atoms.txt"; } | tee "$out/verdict.txt"
