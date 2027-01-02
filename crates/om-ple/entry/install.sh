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
  cargo build --release --locked -p om-ple --features library
mkdir -p "$out"
install -m 0755 "$work/target/release/om-ple" "$out/om-ple"

# The engineering library: the passages of crates/om-ple/library as a search
# index (LIB-2). Any account may read it; a run opens a copy of its own.
rm -rf "$out/../library"
"$out/om-ple" library "$src/crates/om-ple/library/passages.jsonl.z" "$out/../library"
chmod -R a+rX "$out/../library"

# Document readers (crates/om-ple/readers/om_read): their own Python 3.12 and
# hash-pinned libraries, so a run does not depend on what a task image has.
# Run as /opt/harness/venv/bin/python -m om_read FILE (PYTHONPATH below).
uv_version=0.11.32
curl --proto '=https' --tlsv1.2 --retry 5 -sSfL "https://astral.sh/uv/$uv_version/install.sh" -o "$work/uv-install.sh"
UV_INSTALL_DIR="$work/uv" UV_NO_MODIFY_PATH=1 sh "$work/uv-install.sh"
prefix="${OM_PLE_PREFIX:-/opt/harness}"
export UV_PYTHON_INSTALL_DIR="$prefix/python" UV_CACHE_DIR="$work/uv-cache"
# The evaluator's builder sets this too, and uv refuses it beside the flag.
unset UV_PYTHON_PREFERENCE
"$work/uv/uv" venv --managed-python --python 3.12.13 "$prefix/venv"
"$work/uv/uv" pip install --python "$prefix/venv/bin/python" --require-hashes --no-deps \
  -r "$src/crates/om-ple/readers/requirements.txt"
rm -rf "$prefix/readers"
mkdir -p "$prefix/readers"
cp -r "$src/crates/om-ple/readers/om_read" "$prefix/readers/om_read"
cp -r "$src/scripts/ple/scenarios" "$prefix/readers/scenarios"
find "$prefix/readers" -name __pycache__ -prune -exec rm -rf {} +
# The readers must import before the entry counts as installed.
PYTHONPATH="$prefix/readers" "$prefix/venv/bin/python" -I -c \
  "import sys; sys.path.insert(0, '$prefix/readers'); import om_read, pypdfium2, docx, ezdxf, matplotlib"
