#!/usr/bin/env bash
# Provenance: written in Atoma-Engineering-Lab for packet T-S1a (ONE_MIND.md 3.4.5.2). No source counterpart. PROPOSED.
# Fetches MLX's Linux CPU C++ library (the mlx-cpu wheel) at the version the server proves against
# (PROVEN_MLX_VERSION in crates/om-server/src/mlx.rs) and unpacks it. Prints the directory to hand to
# native/rt/tests/run_tests.sh as OM_MLX_ROOT. Linux only: on a Mac the root is the MLX the baselines use.
# Usage: scripts/verify/mlx_cpu_root.sh <out dir>
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ "$#" -eq 1 ] || { echo "usage: scripts/verify/mlx_cpu_root.sh <out dir>" >&2; exit 2; }
[ "$(uname -s)" = Linux ] || { echo "mlx_cpu_root: the mlx-cpu wheel is the Linux library (system=$(uname -s))" >&2; exit 1; }

version=$(sed -n 's/^pub const PROVEN_MLX_VERSION: &str = "\(.*\)";$/\1/p' crates/om-server/src/mlx.rs)
[ -n "$version" ] || { echo "mlx_cpu_root: PROVEN_MLX_VERSION not found in crates/om-server/src/mlx.rs" >&2; exit 1; }

out=$1
mkdir -p "$out/wheel" "$out/root"
python3 -m pip download --quiet --no-deps --only-binary=:all: --dest "$out/wheel" "mlx-cpu==$version" >&2
wheel=$(ls "$out/wheel"/mlx_cpu-"$version"-*.whl)
python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$wheel" "$out/root"
for part in include/mlx/mlx.h lib/libmlx.so; do
    [ -f "$out/root/mlx/$part" ] || { echo "mlx_cpu_root: the wheel does not hold $part (wheel=$wheel)" >&2; exit 1; }
done
echo "$(cd "$out/root/mlx" && pwd)"
