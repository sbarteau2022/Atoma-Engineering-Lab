#!/usr/bin/env bash
# Provenance: written in this repository (2026-12-28, crate audit of om-sched).
# Runs the two probes against the scheduler as committed. They use the crate's
# test session, so they are put inside it, in a worktree of their own.
# Usage: CARGO_TARGET_DIR=<dir> [SEEDS=300 PER=400 SECS=3000] probe/run.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
work=$(mktemp -d)
trap 'git -C "$root" worktree remove --force "$work/t"; rmdir "$work"' EXIT
git -C "$root" worktree add -q --detach "$work/t" HEAD
cp "$here/hostile_log.rs" "$here/step_cost.rs" "$work/t/crates/om-sched/src/machine/"
printf '#[cfg(test)]\nmod hostile_log;\n#[cfg(test)]\nmod step_cost;\n' >> "$work/t/crates/om-sched/src/machine.rs"
cd "$work/t"
cargo test --release -p om-sched --lib -- --include-ignored --nocapture --test-threads 1 machine::hostile_log machine::step_cost
