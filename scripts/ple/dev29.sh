#!/usr/bin/env bash
# Official dev sweep. Use a separate clean packed entry, a trusted Google kit,
# and an external env file. The proxy must enforce the approved spend ceiling.
# Provenance: written in this repository, 2026-12-30.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'usage: bash dev29.sh KIT ENTRY PRIVATE_ENV NEW_OUTPUT' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
kit=$(cd "$1" && pwd -P)
entry=$(cd "$2" && pwd -P)
envfile=$(realpath "$3")
out=$(realpath -m "$4")
[[ -f "$envfile" && -f "$kit/eval/run.py" && -f "$entry/submission.yaml" ]] || exit 2
if [[ "$envfile" == "$entry/"* || "$out" == "$entry/"* || "$out" == "$entry" || -e "$out" ]]; then
  echo 'Use an external env file and a new output directory outside the entry.' >&2
  exit 2
fi
if [[ "$(git -C "$entry" rev-parse --show-toplevel)" != "$entry" ||
      -n "$(git -C "$entry" status --porcelain)" || -e "$entry/artifacts" ]]; then
  echo 'Use a clean entry checkout without previous artifacts.' >&2
  exit 2
fi
cd "$kit"
git rev-parse HEAD
git -C "$entry" rev-parse HEAD
uv run python -m kit validate "$entry"
command -v harbor >/dev/null || { echo 'Install Harbor 0.20.0 with websockets.' >&2; exit 2; }
status=0
uv run python eval/run.py "$entry" --env-file "$envfile" --out "$out" || status=$?
if [[ -f "$out/results.json" ]]; then
  uv run python "$here/dev_report.py" --kit "$kit" "$out/results.json" > "$out/dev-report.md" || status=1
  uv run python -m kit artifacts "$entry" --json > "$out/artifact-review.json" || status=1
elif [[ $status == 0 ]]; then
  echo 'No results.json produced.' >&2
  exit 1
fi
exit "$status"
