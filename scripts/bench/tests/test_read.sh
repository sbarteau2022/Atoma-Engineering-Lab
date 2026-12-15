#!/usr/bin/env bash
# Tests for scripts/bench/read.py (packet B-1).
#
# Provenance: written in this repository, 2026-12-15, with read.py. No source.

set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
fixtures="$here/fixtures"
read_py="$root/scripts/bench/read.py"

fail=0
pass=0

expect_exit_and_match() {
    local name="$1" want="$2" needle="$3"
    shift 3
    local out
    out=$("$@" 2>&1) ; local got=$?
    if [ "$got" -ne "$want" ]; then
        fail=$((fail + 1))
        echo "FAIL $name: exit $got, want $want"
        printf '%s\n' "$out" | sed 's/^/     /'
        return
    fi
    if ! printf '%s\n' "$out" | grep -q "$needle"; then
        fail=$((fail + 1))
        echo "FAIL $name: output does not contain '$needle'"
        printf '%s\n' "$out" | sed 's/^/     /'
        return
    fi
    pass=$((pass + 1))
    echo "ok   $name (exit $got, matched '$needle')"
}

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

mkdir -p "$scratch"
cd "$scratch"
git init --quiet -b main
git config user.email bench@test.invalid
git config user.name bench
printf 'root\n' > README.txt
git add README.txt
git commit --quiet -m "fixture"

# Build a valid raw directory by hand.
mkdir -p evidence/bench/PR-TEST/run-a
run_dir="$scratch/evidence/bench/PR-TEST/run-a"
printf 'pr_id: PR-TEST\ncommit: deadbeef\n' > "$run_dir/env.txt"
printf 'ran\n' > "$run_dir/raw.log"
printf '' > "$run_dir/raw.err"
(
    cd "$run_dir"
    {
        printf '# manifest\n'
        shasum -a 256 env.txt raw.log raw.err
    } > MANIFEST.sha256
)

# --- 1. no reader registered ---
expect_exit_and_match \
    "no reader registered is refused by name" 22 "no reader registered" \
    "$read_py" PR-TEST --run "$run_dir"

# --- 2. happy path with --reader override ---
expect_exit_and_match \
    "happy path prints the canned reader's line" 0 "canned reader read raw.log" \
    "$read_py" PR-TEST --run "$run_dir" --reader "$fixtures/canned_reader.py"

# --- 3. corrupt a raw file and the manifest refuses it ---
printf 'tampered\n' > "$run_dir/raw.log"
expect_exit_and_match \
    "tampered raw file is refused by name" 21 "SHA-256 is" \
    "$read_py" PR-TEST --run "$run_dir" --reader "$fixtures/canned_reader.py"

# Restore before removing manifest:
printf 'ran\n' > "$run_dir/raw.log"

# --- 4. missing manifest is refused by name ---
rm -f "$run_dir/MANIFEST.sha256"
expect_exit_and_match \
    "missing manifest is refused by name" 21 "MANIFEST.sha256 is missing" \
    "$read_py" PR-TEST --run "$run_dir" --reader "$fixtures/canned_reader.py"

echo
echo "test_read.sh: $pass passed, $fail failed"
exit "$fail"
