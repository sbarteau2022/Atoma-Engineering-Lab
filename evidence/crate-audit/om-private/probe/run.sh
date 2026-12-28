#!/usr/bin/env bash
# Provenance: written in this repository (2026-12-28, crate audit of om-private).
# Builds swap.rs against the crate as committed (in a worktree of its own) and runs every entry
# point for SECS seconds, JOBS at a time. The same-user runs are made as uid 12345, so that no
# capability reads past a mode; `above` runs as root with the swapper as uid 23456.
# Usage (as root): CARGO_TARGET_DIR=<dir> [SECS=60 JOBS=3] probe/run.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
work=$(mktemp -d)
chmod 755 "$work"
trap 'git -C "$root" worktree remove --force "$work/t"; rm -rf "$work"' EXIT
git -C "$root" worktree add -q --detach "$work/t" HEAD
mkdir -p "$work/t/crates/om-private/examples"
cp "$here/swap.rs" "$work/t/crates/om-private/examples/"
(cd "$work/t" && cargo build -q --release -p om-private --example swap)
cp "${CARGO_TARGET_DIR:-$work/t/target}/release/examples/swap" "$work/swap"
printf '%s\n' keep keep_again held keep_empty would_keep own append_own read_own new_own write_new_own |
    TMPDIR=/tmp xargs -P "${JOBS:-3}" -I{} setpriv --reuid=12345 --regid=12345 --clear-groups \
        "$work/swap" {} "${SECS:-60}" || echo "FAILED: a case above did not hold"
"$work/swap" above "${SECS:-60}" || echo "FAILED: above"
