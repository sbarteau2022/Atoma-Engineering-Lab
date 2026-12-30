#!/usr/bin/env bash
# Offline CAD, delivery, receipt replay and observability. No API keys used.
# Provenance: written here for om-ple, 2026-12-30.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(realpath -m "${1:?usage: rehearse.sh NEW_OUTPUT_DIRECTORY}")
mkdir "$out"
export CARGO_NET_OFFLINE=true
bin=$(cargo metadata --no-deps --format-version 1 --locked | python3 -c 'import json,sys;print(json.load(sys.stdin)["target_directory"])')/debug
python3 -I -B scripts/ple/libraries.py >"$out/libraries.json"
python3 -I -B -c 'import cadquery, OCP'
cargo build --locked -p om-ple -p om-telemetry --bins --example run_times
OM_PLE_REHEARSAL="$out/record" cargo test --locked -p om-ple --lib cad_delivery_rehearsal -- --ignored
test -s "$out/record/simulation.json"
python3 -I -B scripts/ple/observe.py "$out/record" "$out/record/handed" --bin "$bin" >"$out/observability.json"
python3 -I -B scripts/ple/tests/check_observation.py "$out/record" "$bin" >"$out/negative-controls.json"
python3 -I -B - "$out" <<'PY'
from pathlib import Path
import hashlib, sys, zipfile
root = Path(sys.argv[1])
with zipfile.ZipFile(root/"record/handed/design.zip") as z:
    for name in ("plate.step","plate.stl","plate.svg","result.json","pump_plate.py"):
        (root/name).write_bytes(z.read(name))
with (root/"SHA256SUMS").open("w") as f:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != root/"SHA256SUMS":
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root), sep="  ", file=f)
PY
(cd "$out" && sha256sum --quiet -c SHA256SUMS)
echo "Offline rehearsal verified in $out"
