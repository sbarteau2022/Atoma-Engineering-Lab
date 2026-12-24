#!/bin/bash
# Builds the harness from the sources beside this file and keeps only the
# program. The evaluator runs it as root, once, with the internet and 30
# minutes; what is outside /opt/harness is thrown away.
#
# Provenance: written in this repository (packet PLE-1, 2026-12-22). No source
# file is carried.
set -euo pipefail

src="$(cd "$(dirname "$0")" && pwd)"
out="${OM_PLE_PREFIX:-/opt/harness}/bin"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# The compiler the sources were tested with: the one on PATH if it is that
# one, else rustup fetches it into the scratch folder.
version=1.97.0
if [ "$(rustc --version 2>/dev/null | cut -d' ' -f2)" != "$version" ]; then
  export RUSTUP_HOME="$work/rustup" CARGO_HOME="$work/cargo"
  curl --proto '=https' --tlsv1.2 --retry 5 -sSfL https://sh.rustup.rs -o "$work/rustup-init.sh"
  sh "$work/rustup-init.sh" -y --profile minimal --default-toolchain "$version" --no-modify-path
  export PATH="$CARGO_HOME/bin:$PATH"
fi

cd "$src"
CARGO_NET_RETRY=8 CARGO_TARGET_DIR="$work/target" \
  cargo build --release --locked -p om-ple
mkdir -p "$out"
install -m 0755 "$work/target/release/om-ple" "$out/om-ple"
