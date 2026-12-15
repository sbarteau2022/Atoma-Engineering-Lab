#!/usr/bin/env bash
# Provenance: written in this repository for the kernel network of ONE_MIND.md 3.4.5;
# first commit 25f83f6. No source repository.
# Reproducible planted-fault (mutation) verification for the kernel network
# (crates/om-ir/src/kernel.rs, crates/om-intel/src/kernels.rs,
# crates/om-intel/src/speculation.rs, crates/om-server/src/intel.rs).
#
# Usage: scripts/verify/kernel_network_faults.sh
#
# Each fault mutates one exact unique source snippet, runs the crate tests,
# records KILLED or SURVIVED, and restores the file immediately.
# Exits 0 iff every planted fault is killed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

BACKUP_DIR="$(mktemp -d)"
ACTIVE_FILE=""
ACTIVE_BACKUP=""

restore_active() {
    if [ -n "$ACTIVE_FILE" ] && [ -f "$ACTIVE_BACKUP" ]; then
        cp "$ACTIVE_BACKUP" "$ACTIVE_FILE"
        ACTIVE_FILE=""
        ACTIVE_BACKUP=""
    fi
}

cleanup() {
    restore_active
    rm -rf "$BACKUP_DIR"
}
trap cleanup EXIT INT TERM

KILLED=0
SURVIVED=0
TOTAL=0

run_fault() {
    local id="$1"
    local file="$2"
    local pkg="$3"
    local old="$4"
    local new="$5"
    local desc="$6"

    TOTAL=$((TOTAL + 1))
    local bkp="$BACKUP_DIR/orig_$(basename "$file")"
    cp "$file" "$bkp"
    ACTIVE_FILE="$file"
    ACTIVE_BACKUP="$bkp"

    python3 - "$file" "$old" "$new" <<'PY'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
data = open(path, "r", encoding="utf-8").read()
count = data.count(old)
if count != 1:
    sys.stderr.write(f"ERROR: expected 1 match in {path}, found {count} for: {old!r}\n")
    sys.exit(2)
open(path, "w", encoding="utf-8").write(data.replace(old, new, 1))
PY

    local status="SURVIVED"
    if ! cargo test -q -p "$pkg" --lib >/dev/null 2>&1 || ! cargo test -q -p om-intel --test kernel_network >/dev/null 2>&1; then
        status="KILLED"
        KILLED=$((KILLED + 1))
    else
        SURVIVED=$((SURVIVED + 1))
    fi

    restore_active
    printf "%-4s %-8s %-38s %s\n" "$id" "$status" "$file" "$desc"
}

echo "Planted-fault run at $(git rev-parse --short HEAD) on $(uname -s)/$(uname -m)"
echo "ID   STATUS   FILE                                   MUTATION"
echo "---- -------- -------------------------------------- --------"

run_fault M01 crates/om-ir/src/kernel.rs om-ir \
    "Phase::Verify => true," \
    "Phase::Verify => self.rows.range().1 <= ROW_INVARIANT_MAX_ROWS," \
    "Cap Verify row invariance at <= 32 rows (Gate 2)"

run_fault M02 crates/om-ir/src/kernel.rs om-ir \
    "Phase::Decode => self.rows.range().1 <= ROW_INVARIANT_MAX_ROWS," \
    "Phase::Decode => false," \
    "Skip Decode row invariance check"

run_fault M03 crates/om-ir/src/kernel.rs om-ir \
    "0 => return Err(bad(\"the id carries no band version\"))," \
    "0 => {}," \
    "Accept band id with version 0"

run_fault M04 crates/om-ir/src/kernel.rs om-ir \
    "let (lo, hi) = band.range();
        self.min <= lo && hi <= self.max" \
    "let (lo, hi) = band.range();
        let _ = lo; hi <= self.max" \
    "Drop RowSpan lower bound check"

run_fault M05 crates/om-ir/src/kernel.rs om-ir \
    "let (lo, hi) = band.range();
        self.min <= lo && hi <= self.max" \
    "let (lo, hi) = band.range();
        let _ = hi; self.min <= lo" \
    "Drop RowSpan upper bound check"

run_fault M06 crates/om-ir/src/kernel.rs om-ir \
    "let (lo, hi) = octave.range();
        self.min <= lo && hi <= self.max" \
    "let (lo, hi) = octave.range();
        let _ = hi; self.min <= lo" \
    "Drop ContextSpan upper bound check"

run_fault M07 crates/om-intel/src/kernels.rs om-intel \
    "if self.class != wanted {" \
    "if false && self.class != wanted {" \
    "Allow oracle to satisfy serving purpose"

run_fault M08 crates/om-intel/src/kernels.rs om-intel \
    "if !self.certified.iter().any(|(c, _)| *c == class) {" \
    "if false && !self.certified.iter().any(|(c, _)| *c == class) {" \
    "Allow uncertified substrate class (Gate 1)"

run_fault M09 crates/om-intel/src/kernels.rs om-intel \
    "if ask.band.needs_row_invariance() && !self.row_invariance.is_proven() {" \
    "if false && ask.band.needs_row_invariance() && !self.row_invariance.is_proven() {" \
    "Drop row-invariance check in Entry::fit (Gate 2)"

run_fault M10 crates/om-intel/src/kernels.rs om-intel \
    "&& c.phase == band.phase()" \
    "&& true" \
    "Drop phase filter in Entry::cost (Gate 6)"

run_fault M11 crates/om-intel/src/kernels.rs om-intel \
    "&& c.rows.holds(band.rows())" \
    "&& true" \
    "Drop row span filter in Entry::cost"

run_fault M12 crates/om-intel/src/kernels.rs om-intel \
    "&& c.context.holds(band.context())" \
    "&& true" \
    "Drop context span filter in Entry::cost"

run_fault M13 crates/om-intel/src/kernels.rs om-intel \
    "if cost_key(fits[1]) == best {" \
    "if false && cost_key(fits[1]) == best {" \
    "Break exact cost tie instead of refusing with H-CALIB-01 (Gate 9)"

run_fault M14 crates/om-intel/src/kernels.rs om-intel \
    "(c.ns_per_row, c.bytes_per_row)" \
    "(c.bytes_per_row, c.ns_per_row)" \
    "Rank bytes before time in select()"

run_fault M15 crates/om-intel/src/kernels.rs om-intel \
    "if variant == e.variant {" \
    "if false && variant == e.variant {" \
    "Allow family EqualTo self"

run_fault M16 crates/om-intel/src/kernels.rs om-intel \
    "if evidence.is_empty() {" \
    "if false && evidence.is_empty() {" \
    "Allow family EqualTo with empty evidence"

run_fault M17 crates/om-intel/src/kernels.rs om-intel \
    "if !named {" \
    "if false && !named {" \
    "Allow family EqualTo unregistered variant"

run_fault M18 crates/om-intel/src/kernels.rs om-intel \
    "if !e.phases.contains(&c.phase) {" \
    "if false && !e.phases.contains(&c.phase) {" \
    "Allow cost measured in unsupported phase (Gate 6)"

run_fault M19 crates/om-intel/src/kernels.rs om-intel \
    "if c.rows.min < e.rows.min" \
    "if false" \
    "Drop cost rows.min lower bound check"

run_fault M20 crates/om-intel/src/kernels.rs om-intel \
    "|| c.rows.max > e.rows.max" \
    "|| false" \
    "Drop cost rows.max upper bound check"

run_fault M21 crates/om-intel/src/kernels.rs om-intel \
    "|| c.context.min < e.context.min" \
    "|| false" \
    "Drop cost context.min lower bound check"

run_fault M22 crates/om-intel/src/kernels.rs om-intel \
    "|| c.context.max > e.context.max" \
    "|| false" \
    "Drop cost context.max upper bound check"

run_fault M23 crates/om-intel/src/kernels.rs om-intel \
    "if twice {" \
    "if false && twice {" \
    "Allow overlapping cost rows on same class and phase (Gate 6)"

run_fault M24 crates/om-intel/src/kernels.rs om-intel \
    "if other.family != e.family {" \
    "if false && other.family != e.family {" \
    "Allow conflicting families for one variant"

run_fault M25 crates/om-intel/src/kernels.rs om-intel \
    "if overlap {" \
    "if false && overlap {" \
    "Allow overlapping entries of one variant"

run_fault M26 crates/om-intel/src/speculation.rs om-intel \
    "if !d.row_invariance.is_proven() {" \
    "if false && !d.row_invariance.is_proven() {" \
    "Skip decode row-invariance check in speculation exact()"

run_fault M27 crates/om-intel/src/speculation.rs om-intel \
    "else if d.family_name() != v.family_name() {" \
    "else if false && d.family_name() != v.family_name() {" \
    "Allow decode and verify from different named families (Gate 3)"

run_fault M28 crates/om-server/src/intel.rs om-server \
    "if !none.tied.is_empty() {" \
    "if false && !none.tied.is_empty() {" \
    "Drop tied variants from om-server covered_line"

run_fault M29 crates/om-intel/src/kernels.rs om-intel \
    ".any(|r| r.variant == variant && r.family == Family::Own);" \
    ".any(|r| r.variant == variant);" \
    "Allow chained family EqualTo non-Own variant"

echo "----"
echo "Summary: $KILLED/$TOTAL killed, $SURVIVED survived"
[ "$SURVIVED" -eq 0 ]
