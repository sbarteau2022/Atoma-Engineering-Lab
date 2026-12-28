#!/usr/bin/env bash
# Provenance: written in this repository (2026-12-28, crate audit of om-seal).
# Runs the build-cost probe (A2) against om-seal at a given commit. The probe
# needs the server and the harness, so it is put into om-harness-model's test
# suite, in a worktree of its own.
# Usage: CARGO_TARGET_DIR=<dir> probe/run.sh [commit]
# Give it a target folder of its own: build scripts built in the temporary
# worktree keep its path and fail after it is removed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
work=$(mktemp -d)
trap 'git -C "$root" worktree remove --force "$work/t"; rmdir "$work"' EXIT
git -C "$root" worktree add -q --detach "$work/t" "${1:-HEAD}"
cp "$here/build_cost.rs" "$work/t/crates/om-harness-model/tests/suite/"
printf 'mod build_cost;\n' >> "$work/t/crates/om-harness-model/tests/suite/main.rs"
cd "$work/t"
cargo test --release -p om-harness-model --test suite build_cost -- --nocapture
