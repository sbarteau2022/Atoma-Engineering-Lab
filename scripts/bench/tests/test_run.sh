#!/usr/bin/env bash
# Tests for scripts/bench/run.sh (packet B-1).
#
# Provenance: written in this repository, 2026-12-15, with run.sh. No source.
#
# The tests exercise the four refusal paths named in the packet and the
# happy path, in a scratch git tree so the live tree is not touched.
#
# Caller responsibility: the tests are read from a cloned image of the
# repository; a dirty live tree is not a test concern.

set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
fixtures="$here/fixtures"
canned_sitting="$fixtures/canned_sitting.sh"
pmset_ok="$fixtures/pmset_ok.txt"
pmset_cpu_limited="$fixtures/pmset_cpu_limited.txt"
run_sh="$root/scripts/bench/run.sh"

if [ ! -x "$run_sh" ]; then
    echo "test_run.sh: $run_sh is not executable" >&2
    exit 2
fi

fail=0
pass=0

expect_exit() {
    local name="$1" want="$2"
    shift 2
    local out
    out=$("$@" 2>&1) ; local got=$?
    if [ "$got" -eq "$want" ]; then
        pass=$((pass + 1))
        echo "ok   $name (exit $got)"
    else
        fail=$((fail + 1))
        echo "FAIL $name: exit $got, want $want"
        echo "---"
        printf '%s\n' "$out" | sed 's/^/     /'
        echo "---"
    fi
}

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

# All tests run in a fresh scratch git repo so the live tree is not touched.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

mkdir -p "$scratch/scripts/bench"
cp "$root/scripts/bench/run.sh" "$scratch/scripts/bench/"
cp "$root/scripts/bench/therm_gate.sh" "$scratch/scripts/bench/"
chmod +x "$scratch/scripts/bench/"*.sh

# The freeze file lists one frozen id for the clean-path test.
printf 'PR-TEST  0000000000000000000000000000000000000000000000000000000000000000  0000000000000000000000000000000000000000000000000000000000000000  2026-12-15\n' \
    > "$scratch/preregistrations.freeze"

cd "$scratch"
git init --quiet -b main
git config user.email bench@test.invalid
git config user.name bench
git add -A
git commit --quiet -m "fixture tree"

# --- 1. unfrozen block ---
expect_exit_and_match \
    "unfrozen block is refused by name" 10 "not frozen" \
    "$scratch/scripts/bench/run.sh" PR-NOT-LISTED \
    --freeze-verify true --sitting-cmd "$canned_sitting" --therm-input "$pmset_ok"

# --- 2. dirty tree ---
touch untracked_test_file
expect_exit_and_match \
    "dirty tree is refused by name" 11 "tree is dirty" \
    "$scratch/scripts/bench/run.sh" PR-TEST \
    --freeze-verify true --sitting-cmd "$canned_sitting" --therm-input "$pmset_ok"
rm -f untracked_test_file

# --- 3. thermal gate ---
expect_exit_and_match \
    "limited CPU is refused by name" 13 "thermal gate refused" \
    "$scratch/scripts/bench/run.sh" PR-TEST \
    --freeze-verify true --sitting-cmd "$canned_sitting" --therm-input "$pmset_cpu_limited"

# --- 4. no sitting registered ---
expect_exit_and_match \
    "an unregistered sitting is refused by name" 12 "no sitting registered" \
    "$scratch/scripts/bench/run.sh" PR-TEST --freeze-verify true --therm-input "$pmset_ok"

# --- 5. refuses to overwrite ---
# The scratch repo stays clean: use a sibling temp dir for the pre-existing
# output path.
out_dir=$(mktemp -d)/existing-run
mkdir -p "$out_dir"
touch "$out_dir/prior"
expect_exit_and_match \
    "an existing output directory is refused by name" 14 "harness refuses to overwrite" \
    "$scratch/scripts/bench/run.sh" PR-TEST \
    --freeze-verify true --sitting-cmd "$canned_sitting" --therm-input "$pmset_ok" \
    --output-dir "$out_dir"
rm -rf "$(dirname "$out_dir")"

# --- 6. happy path: clean tree, frozen, thermal OK, sitting runs ---
out_dir=$(mktemp -d)/happy-run
expect_exit \
    "happy path exits 0" 0 \
    "$scratch/scripts/bench/run.sh" PR-TEST \
    --freeze-verify true --sitting-cmd "$canned_sitting" --therm-input "$pmset_ok" \
    --output-dir "$out_dir" --machine ci

for f in env.txt raw.log raw.err MANIFEST.sha256; do
    if [ ! -f "$out_dir/$f" ]; then
        fail=$((fail + 1))
        echo "FAIL happy path did not write $f"
    fi
done

# Manifest verifies.
if ( cd "$out_dir" && grep -v '^#' MANIFEST.sha256 | shasum -a 256 -c >/dev/null ); then
    pass=$((pass + 1))
    echo "ok   happy-path manifest verifies"
else
    fail=$((fail + 1))
    echo "FAIL happy-path manifest did not verify"
fi

# env.txt names the pr_id and the commit.
if grep -q "pr_id: PR-TEST" "$out_dir/env.txt" \
    && grep -q "commit: " "$out_dir/env.txt" \
    && grep -q "sitting_sha256: [0-9a-f]\{64\}" "$out_dir/env.txt"; then
    pass=$((pass + 1))
    echo "ok   env.txt carries pr_id and commit"
else
    fail=$((fail + 1))
    echo "FAIL env.txt is missing pr_id or commit"
fi

# --- 7. listed but changed: om-freeze verify fails (certifier fix) ---
expect_exit_and_match \
    "a listed block whose text changed is refused" 10 "om-freeze verify failed" \
    "$scratch/scripts/bench/run.sh" PR-TEST --freeze-verify false \
    --sitting-cmd "$canned_sitting" --therm-input "$pmset_ok"

# --- 8. limit reported after the sitting: packed, marked void, exit 13 ---
out_dir=$(mktemp -d)/void-run
expect_exit_and_match \
    "a limit after the sitting voids it" 13 "VOID" \
    "$scratch/scripts/bench/run.sh" PR-TEST --freeze-verify true \
    --sitting-cmd "$canned_sitting" --therm-input "$pmset_ok" \
    --therm-after "$pmset_cpu_limited" --output-dir "$out_dir"
if grep -q '^# void: ' "$out_dir/MANIFEST.sha256" && grep -q "after the sitting" "$out_dir/env.txt"; then
    pass=$((pass + 1)); echo "ok   the void sitting is marked in the manifest and env.txt"
else
    fail=$((fail + 1)); echo "FAIL the void sitting is not marked"
fi
if python3 "$root/scripts/bench/read.py" PR-TEST --run "$out_dir" --reader "$fixtures/canned_reader.py" >/dev/null 2>&1; then
    fail=$((fail + 1)); echo "FAIL read.py read a void sitting"
else
    rc=$?; if [ "$rc" -eq 23 ]; then pass=$((pass + 1)); echo "ok   read.py refuses the void sitting (exit 23)"; else fail=$((fail + 1)); echo "FAIL read.py exit $rc, want 23"; fi
fi
rm -rf "$(dirname "$out_dir")"

# --- 9. the refusal names the gate's real exit status (certifier fix) ---
expect_exit_and_match \
    "the thermal refusal names exit 1" 13 "therm_gate.sh exit 1" \
    "$scratch/scripts/bench/run.sh" PR-TEST --freeze-verify true \
    --sitting-cmd "$canned_sitting" --therm-input "$pmset_cpu_limited"

echo
echo "test_run.sh: $pass passed, $fail failed"
exit "$fail"
