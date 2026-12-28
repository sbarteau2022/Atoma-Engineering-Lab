#!/usr/bin/env bash
# Runs a crate's pinned answers on ARM64 and on big-endian s390x, built by those machines' own compilers and run under qemu. The
# second half of the crate's math certificate (scripts/checks/crate_math.toml, ONE_MIND.md §3.3.2). No 32-bit machine: the engine
# refuses to compile for one (the layout assertions of native/rt/rt_abi.h).
# Needs, once: apt-get install qemu-user g++-{aarch64,s390x}-linux-gnu
#              rustup target add {aarch64,s390x}-unknown-linux-gnu
# The programs are linked whole, and the kernel is told to start them with qemu (binfmt_misc, which needs root), so a test that
# starts its own program again runs too.
# Provenance: written in this repository (2026-12-27).
# Usage: [ARCHES="aarch64 s390x"] crate_bits.sh CRATE [cargo test arguments, e.g. --test digests]
set -uo pipefail
crate=${1:?usage: crate_bits.sh CRATE [cargo test arguments]}
shift
cd "$(dirname "$0")/../.."
as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi; }
formats=/proc/sys/fs/binfmt_misc
[ -e $formats/register ] || as_root mount -t binfmt_misc none $formats
# NAME, the ELF header's class to type bytes, and its machine bytes.
start_with_qemu() {
    [ -e "$formats/qemu-$1" ] && return
    local ff='\xff\xff\xff\xff\xff\xff\xff\x00\xff\xff\xff\xff\xff\xff\xff\xff'
    printf '%s' ":qemu-$1:M::\\x7fELF$2:$ff$3:$(command -v "qemu-$1"):F" | as_root tee $formats/register >/dev/null
}
zero='\x00\x00\x00\x00\x00\x00\x00\x00\x00'
start_with_qemu aarch64 "\\x02\\x01\\x01$zero\\x02\\x00\\xb7\\x00" '\xfe\xff\xff\xff' &&
    start_with_qemu s390x "\\x02\\x02\\x01$zero\\x00\\x02\\x00\\x16" '\xff\xfe\xff\xff' || exit 1
bad=0
for arch in ${ARCHES:-aarch64 s390x}; do
    env=${arch^^}_UNKNOWN_LINUX_GNU
    echo "== $crate on $arch"
    env "CARGO_TARGET_${env}_LINKER=$arch-linux-gnu-gcc" "CARGO_TARGET_${env}_RUSTFLAGS=-C target-feature=+crt-static" \
        "CARGO_TARGET_${env}_RUSTDOCFLAGS=-C target-feature=+crt-static" \
        cargo test -q -p "$crate" --target "$arch-unknown-linux-gnu" "$@" || { echo "FAILED on $arch"; bad=1; }
done
exit $bad
