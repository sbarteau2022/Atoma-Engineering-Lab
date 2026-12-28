#!/usr/bin/env bash
# Runs a crate's pinned answers on ARM64 and on big-endian s390x, built by those machines' own compilers and run under qemu. The
# second half of the crate's math certificate (scripts/checks/crate_math.toml, ONE_MIND.md §3.3.2). No 32-bit machine: the engine
# refuses to compile for one (the layout assertions of native/rt/rt_abi.h).
# Needs, once: apt-get install qemu-user g++-{aarch64,s390x}-linux-gnu
#              rustup target add {aarch64,s390x}-unknown-linux-gnu
# Provenance: written in this repository (2026-12-27).
# Usage: crate_bits.sh CRATE [cargo test arguments, e.g. --test digests]
set -uo pipefail
crate=${1:?usage: crate_bits.sh CRATE [cargo test arguments]}
shift
cd "$(dirname "$0")/../.."
bad=0
for arch in aarch64 s390x; do
    env=${arch^^}_UNKNOWN_LINUX_GNU
    echo "== $crate on $arch"
    env "CARGO_TARGET_${env}_LINKER=$arch-linux-gnu-gcc" "CARGO_TARGET_${env}_RUNNER=qemu-$arch -L /usr/$arch-linux-gnu" \
        cargo test -q -p "$crate" --target "$arch-unknown-linux-gnu" "$@" || { echo "FAILED on $arch"; bad=1; }
done
exit $bad
