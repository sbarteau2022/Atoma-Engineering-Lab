#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-24, for check S1 of the om-engine-sys crate audit.
# shadow_plants.sh WORKDIR CALLS [NAME..]: plants each fault in its own copy of native/rt and runs the shadow checker on it,
# from seed ${SEED:-1} on.
# Faults named mlx-* need OM_MLX_ROOT. Prints one line a fault: caught (and at which call) or MISSED.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
rt="$here/../../native/rt"
work="$1"; calls="$2"; shift 2
[ $# -gt 0 ] || mapfile -t names < <(python3 -I -B "$here/shadow_plants.py" list)
[ $# -gt 0 ] && names=("$@")
mlx_root="${OM_MLX_ROOT:-}"
for n in "${names[@]}"; do
    rm -rf "$work/$n"; mkdir -p "$work/$n"
    cp -r "$rt" "$work/$n/rt"
    python3 -I -B "$here/shadow_plants.py" "$n" "$work/$n/rt"
    if [[ "$n" == mlx-* ]]; then export OM_MLX_ROOT="$mlx_root"; args=(--mlx --no-drafts); else unset OM_MLX_ROOT; args=(); fi
    SAN="-O2" "$rt/tests/build_shadow.sh" "$work/$n/shadow" "$work/$n/rt" -Wno-error
    set +e
    timeout 900 "$work/$n/shadow" --calls "$calls" --seed "${SEED:-1}" --stop-at 1 "${args[@]}" >"$work/$n/out" 2>&1
    rc=$?
    set -e
    if line=$(grep -m1 DISAGREE "$work/$n/out"); then echo "CAUGHT $n: ${line:0:190}"
    elif [ $rc -ne 0 ]; then echo "CAUGHT $n by its exit $rc: $(grep -v '^    ' "$work/$n/out" | tail -1 | cut -c1-160)"
    else echo "MISSED $n in $calls calls"; fi
    rm -rf "$work/$n/rt" "$work/$n/shadow"
done
