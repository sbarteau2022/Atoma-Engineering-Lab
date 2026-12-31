#!/usr/bin/env bash
# Plants faults in a crate, one at a time, and lists those its tests do not notice. Two passes: every fault against the quick
# tests, then those that got through against the whole suite. .github/workflows/crate-heavy.yml runs it on many machines.
# Needs cargo-mutants and cargo-nextest.
# Provenance: written in this repository (2026-12-28).
# Usage: crate_faults.sh CRATE OUT_DIR [SHARD/SHARDS]
#        SLOW: a nextest regular expression of the tests the first pass leaves out.  JOBS: faults at a time (3).
#        FEATURES: the crate's features to build with.  OPT_LEVEL: of its dependencies (3).  MEMORY_KB: of one process (5000000).
#        TIMEOUT: seconds the quick tests may take (120).
#        AGAIN: a file of faults an earlier run left unnoticed; only those of the same kind in the same function are tried.
set -uo pipefail
crate=${1:?usage: crate_faults.sh CRATE OUT_DIR [SHARD/SHARDS]}
out=${2:?usage: crate_faults.sh CRATE OUT_DIR [SHARD/SHARDS]}
shard=${3:-0/1}
cd "$(dirname "$0")/../.."
mkdir -p "$out/quick" "$out/whole"
# A fault that asks for memory without end fails here; without the limit it starves the machine, and GitHub loses the job.
ulimit -v "${MEMORY_KB:-5000000}"
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=1 NEXTEST_TEST_THREADS=2 CARGO_BUILD_JOBS=2
# The copy it works in takes the history along: some tests read it. No job server: its descriptors would stand open in the
# tests, and one that allows a program four finds none left.
faults=(cargo mutants --package "$crate" --copy-vcs=true --jobserver=false --test-tool nextest --build-timeout 600
    --cargo-arg=--config "--cargo-arg=profile.dev.package.\"*\".opt-level=${OPT_LEVEL:-3}" --jobs "${JOBS:-3}" ${FEATURES:+--features "$FEATURES"})

# As a pattern, for cargo-mutants: a fault's name, every sign taken as written.
literal() { printf '%s' "$1" | sed 's/[][\\.*^$+?(){}|]/\\&/g'; }
only=()
if [ -s "${AGAIN:-}" ]; then
    while IFS= read -r fault; do
        only+=(--re "^$(literal "${fault%%:*}"):[0-9]+:[0-9]+: $(literal "$(printf '%s' "$fault" | sed -E 's/^[^:]+:[0-9]+:[0-9]+: //')")\$")
    done < <(sort -u -t: -k1,1 -k4 "$AGAIN")
fi

# cargo-mutants ends with 0 (all noticed), 2 (some not) or 3 (some ran out of time); anything else is a broken run.
ran() { case $1 in 0 | 2 | 3) ;; *) echo "crate_faults: cargo-mutants broke (exit $1)" >&2; exit 1 ;; esac; }

"${faults[@]}" --timeout "${TIMEOUT:-120}" --shard "$shard" --sharding round-robin "${only[@]}" --output "$out/quick" ${SLOW:+-- -E "not test(/$SLOW/)"}
ran $?
missed=$out/quick/mutants.out/missed.txt
if [ -n "${SLOW:-}" ] && [ -s "$missed" ]; then
    names=()
    while IFS= read -r fault; do
        names+=(--re "^$(literal "$fault")\$")
    done <"$missed"
    "${faults[@]}" --timeout 1800 "${names[@]}" --output "$out/whole"
    ran $?
    # A pattern does not hold back every kind of fault, so the second pass may try others too: count only the first's.
    grep -Fxf "$missed" "$out/whole/mutants.out/missed.txt" >"$out/still.txt"
    missed=$out/still.txt
fi
sort -u "$missed" >"$out/missed.txt"
cat "$out/quick/mutants.out/caught.txt" "$out/quick/mutants.out/missed.txt" "$out/quick/mutants.out/timeout.txt" | wc -l | tr -d ' ' >"$out/tried.txt"
cat "$out"/*/mutants.out/timeout.txt >"$out/timeout.txt"
echo "crate_faults: $crate $shard: $(cat "$out/tried.txt") tried, $(wc -l <"$out/missed.txt" | tr -d ' ') not noticed, $(wc -l <"$out/timeout.txt" | tr -d ' ') out of time"
