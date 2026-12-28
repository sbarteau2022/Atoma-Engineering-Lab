#!/usr/bin/env bash
# Provenance: written in this repository for the kernel network of ONE_MIND.md 3.4.5;
# first commit 25f83f6. No source repository.
# Reproducible planted-fault (mutation) verification for the kernel network
# (crates/om-engine-ir/src/kernel.rs, crates/om-core/src/ir/step.rs (the step receipt's
# kernels), crates/om-core/src/log.rs (the kernel binding),
# crates/om-intel/src/kernels.rs, crates/om-intel/src/speculation.rs,
# crates/om-server/src/intel.rs, crates/om-server/src/mlx.rs, and the step
# receipts' handover in crates/om-drive/src/{writer,record,run}.rs).
#
# Usage: scripts/verify/kernel_network_faults.sh
#
# Each fault mutates one exact unique source snippet, runs the crate tests
# (the library's own, or the test target given as the seventh argument) and
# the kernel network tests, records KILLED or SURVIVED, and restores the file
# immediately.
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
    local target="${7:---lib}"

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
    # shellcheck disable=SC2086 # the target is two words for an integration test
    if ! cargo test -q -p "$pkg" $target >/dev/null 2>&1 || ! cargo test -q -p om-intel --test kernel_network >/dev/null 2>&1; then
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

run_fault M01 crates/om-engine-ir/src/kernel.rs om-engine-ir \
    "Phase::Verify => true," \
    "Phase::Verify => self.rows.range().1 <= ROW_INVARIANT_MAX_ROWS," \
    "Cap Verify row invariance at <= 32 rows (Gate 2)"

run_fault M02 crates/om-engine-ir/src/kernel.rs om-engine-ir \
    "Phase::Decode => self.rows.range().1 <= ROW_INVARIANT_MAX_ROWS," \
    "Phase::Decode => false," \
    "Skip Decode row invariance check"

run_fault M03 crates/om-engine-ir/src/kernel.rs om-engine-ir \
    "0 => return Err(bad(\"the id carries no band version\"))," \
    "0 => {}," \
    "Accept band id with version 0"

run_fault M04 crates/om-engine-ir/src/kernel.rs om-engine-ir \
    "let (lo, hi) = band.range();
        self.min <= lo && hi <= self.max" \
    "let (lo, hi) = band.range();
        let _ = lo; hi <= self.max" \
    "Drop RowSpan lower bound check"

run_fault M05 crates/om-engine-ir/src/kernel.rs om-engine-ir \
    "let (lo, hi) = band.range();
        self.min <= lo && hi <= self.max" \
    "let (lo, hi) = band.range();
        let _ = hi; self.min <= lo" \
    "Drop RowSpan upper bound check"

run_fault M06 crates/om-engine-ir/src/kernel.rs om-engine-ir \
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
    "if own.is_empty() {" \
    "if false && own.is_empty() {" \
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
    ".filter(|r| r.variant == variant && r.family == Family::Own)" \
    ".filter(|r| r.variant == variant)" \
    "Allow chained family EqualTo non-Own variant"

# ---- K-R1 fields: device capability, layer kinds, checked-at-load weights,
# ---- dequantization form (K-LIN-6), and the registry's checks of them.

run_fault M30 crates/om-intel/src/kernels.rs om-intel \
    "if !machine.accelerator.is_some_and(|a| a.unified_memory) {" \
    "if false && !machine.accelerator.is_some_and(|a| a.unified_memory) {" \
    "Fit an entry that needs unified memory without the capability"

run_fault M31 crates/om-intel/src/kernels.rs om-intel \
    "if !self.layer_kinds.holds(ask.layer_kinds) {" \
    "if false && !self.layer_kinds.holds(ask.layer_kinds) {" \
    "Fit an entry for layer kinds it does not serve"

run_fault M32 crates/om-intel/src/kernels.rs om-intel \
    "if self.weights.checked_at_load().is_none() {" \
    "if false && self.weights.checked_at_load().is_none() {" \
    "Read unstated weights with an entry that checks nothing at load"

run_fault M33 crates/om-intel/src/kernels.rs om-intel \
    "if e.layer_kinds.is_empty() && e.operations.iter().any(|o| layer_only(*o)) {" \
    "if false && e.layer_kinds.is_empty() && e.operations.iter().any(|o| layer_only(*o)) {" \
    "Register a layer operation in no layer kind"

run_fault M34 crates/om-intel/src/kernels.rs om-intel \
    "if e.capability != Capability::None && e.device == Device::Cpu {" \
    "if false && e.capability != Capability::None && e.device == Device::Cpu {" \
    "Register a device capability on the CPU"

run_fault M35 crates/om-intel/src/kernels.rs om-intel \
    "WeightAccept::AffineOneOf([]) => {" \
    "WeightAccept::AffineOneOf([]) if false => {" \
    "Register an empty list of affine formats"

run_fault M36 crates/om-intel/src/kernels.rs om-intel \
    "WeightAccept::DenseCheckedAtLoad { check: \"\", .. } => {" \
    "WeightAccept::DenseCheckedAtLoad { check: \"\", .. } if false => {" \
    "Register a check at load that names no check"

run_fault M37 crates/om-intel/src/kernels.rs om-intel \
    "(true, None) => {" \
    "(true, None) if false => {" \
    "Register a quantized reader with no dequantization form (K-LIN-6)"

run_fault M38 crates/om-intel/src/kernels.rs om-intel \
    "(false, Some(form)) => {" \
    "(false, Some(form)) if false => {" \
    "Register a dequantization form on an entry that reads no quantized weights"

run_fault M39 crates/om-intel/src/kernels.rs om-intel \
    "if theirs != Some(form) {" \
    "if false && theirs != Some(form) {" \
    "Treat two variants that differ only in form as one family"

run_fault M40 crates/om-intel/src/kernels.rs om-intel \
    "if other.form.is_some() && e.form.is_some() && other.form != e.form {" \
    "if false && other.form.is_some() && e.form.is_some() && other.form != e.form {" \
    "Allow one variant two dequantization forms"

run_fault M41 crates/om-intel/src/kernels.rs om-intel \
    "Unfit::Phase(_) | Unfit::Rows { .. } | Unfit::Context { .. }" \
    "Unfit::Rows { .. } | Unfit::Context { .. }" \
    "Count an entry of another phase in the band's hole"

run_fault M42 crates/om-intel/src/kernels.rs om-intel \
    "FfnKind::Dense => ops.extend([Operation::Linear, Operation::Activation])," \
    "FfnKind::Dense => ops.extend([Operation::Linear])," \
    "Drop the activation a dense feed-forward needs (F7)"

run_fault M43 crates/om-intel/src/kernels.rs om-intel \
    "Ok((*band, bind(registry, machine, needs, purpose, *band)?))" \
    "Ok((*band, bind(registry, machine, needs, purpose, *band).unwrap_or_default()))" \
    "Bind a served band with no kernel instead of refusing it (K-R6)"

# ---- K-R3: the step receipt names the variant of each operation.

run_fault M44 crates/om-core/src/ir/step.rs om-core \
    "return Err(StepFault::KernelsWithoutBand);" \
    "{}" \
    "Accept kernels reported without their band"

run_fault M45 crates/om-core/src/ir/step.rs om-core \
    "return Err(StepFault::KernelsEmpty);" \
    "{}" \
    "Accept an empty kernel list"

run_fault M46 crates/om-core/src/ir/step.rs om-core \
    "find(|&i| list[i - 1].operation >= list[i].operation)" \
    "find(|&i| list[i - 1].operation > list[i].operation)" \
    "Accept one operation named twice in a step"

run_fault M47 crates/om-core/src/ir/step.rs om-core \
    "if kernels == Reported::NotReported(NotReportedReason::NoKernelRegistry) {" \
    "if false && kernels == Reported::NotReported(NotReportedReason::NoKernelRegistry) {" \
    "Decode a non-canonical version 2 step that names no registry"

run_fault M48 crates/om-core/src/ir/step.rs om-core \
    "if self.is_version_1() {
            CORE_VERSION" \
    "if false {
            CORE_VERSION" \
    "Write every step as version 2 (changes the bytes of recorded runs)"

run_fault M49 crates/om-core/src/log.rs om-core \
    "if out.insert(band, list).is_some() {" \
    "if out.insert(band, list).is_some() && false {" \
    "Bind one band twice" "--test log"

run_fault M50 crates/om-core/src/log.rs om-core \
    "if i > 0 && list[i - 1].operation >= k.operation {" \
    "if false && i > 0 && list[i - 1].operation >= k.operation {" \
    "Bind operations out of order" "--test log"

run_fault M51 crates/om-core/src/log.rs om-core \
    "if self.entry_count() > 0 || !self.open.is_empty() {" \
    "if false {" \
    "Bind kernels after the log began" "--test log"

run_fault M52 crates/om-core/src/log.rs om-core \
    "Some(list) => Reported::Value(list.to_vec())," \
    "Some(list) => Reported::Value(list.to_vec()),
                None if true => Reported::NotReported(NotReportedReason::NoKernelRegistry)," \
    "Record a step in an unbound band without naming its kernels" "--test log"

run_fault M53 crates/om-core/src/log.rs om-core \
    "(Some(_), Reported::NotReported(reason)) => {" \
    "(Some(_), Reported::NotReported(_)) if true => Reported::NotReported(NotReportedReason::NoKernelRegistry),
            (Some(_), Reported::NotReported(reason)) => {" \
    "Record a step with no band in a run that bound kernels" "--test log"

run_fault M54 crates/om-core/src/log.rs om-core \
    "if *names_kernels.get_or_insert(names) != names {" \
    "if false && *names_kernels.get_or_insert(names) != names {" \
    "Verify a log that mixes steps with and without kernels" "--test log"

# ---- The served path: attach binds through the registry, and the
# ---- executor runs what was bound.

run_fault M55 crates/om-server/src/mlx.rs om-server \
    "if runs != Some(entry.variant) {" \
    "if false && runs != Some(entry.variant) {" \
    "Serve a selection the executor does not run"

run_fault M56 crates/om-server/src/mlx.rs om-server \
    "let paged = read == AttnRead::PagedDecode && one_row_per_sequence(band) && held_before;" \
    "let paged = read == AttnRead::PagedDecode && one_row_per_sequence(band);" \
    "State the paged read for a first chunk with nothing held"

run_fault M57 crates/om-server/src/mlx.rs om-server \
    "Some((_, e)) if e.variant == KernelVariant::RtPagedSdpa => AttnRead::PagedDecode," \
    "Some((_, e)) if e.variant == KernelVariant::RtPagedSdpa => AttnRead::GatherSdpa," \
    "Set the attention read against the decode attention chosen"

# ---- K-R7: the model report's coverage.

run_fault M58 crates/om-server/src/intel.rs om-server \
    "Err(hole) => format!(\"cost {}\", hole.code())," \
    "Err(_) => \"cost 0 ns/row\".to_string()," \
    "Print a cost where the registry holds none (H-CALIB-01)"

run_fault M59 crates/om-server/src/intel.rs om-server \
    "AcceleratorAnswer::Device(a) => Some(a)," \
    "AcceleratorAnswer::Device(_) => None," \
    "Hand the kernel network no device record"

# ---- K-R3 live: a run that binds kernels names them in every step.

run_fault M60 crates/om-drive/src/writer.rs om-drive \
    "if let Err(e) = log.bind_kernels(binding) {" \
    "if let Err(e) = Ok::<(), OmError>(drop(binding)) {" \
    "Drop the bind_kernels call: steps name no kernels" "--test kernels"

run_fault M61 crates/om-drive/src/record.rs om-drive \
    "Reported::Value(Band::of(pass_phase, pass_rows, after)?.id())" \
    "Reported::Value(Band::of(Phase::Decode, pass_rows, after)?.id())" \
    "Record a sequence's own pass in the wrong phase's band" "--test kernels"

run_fault M62 crates/om-drive/src/record.rs om-drive \
    ".filter(|g| g.len() >= 2)" \
    ".filter(|g| !g.is_empty())" \
    "Record a group of one row as a joint pass"

run_fault M63 crates/om-drive/src/record.rs om-drive \
    "rows.chunks(max as usize)" \
    "rows.chunks(usize::MAX)" \
    "Group rows past the executor's row cap"

run_fault M64 crates/om-drive/src/run.rs om-drive \
    "Some(k) => Some(k)," \
    "Some(_) => None," \
    "Replay a run that named its kernels binding none" "--test kernels"

run_fault M65 crates/om-intel/src/kernels.rs om-intel \
    "    set_aside.dedup();" \
    "" \
    "State a variant's set-aside reason once per entry"

# ---- R15 of PR 108: the survivors X3 to X12, and B2's misreading.

run_fault M66 crates/om-drive/src/record.rs om-drive \
    ".map(|&i| plan.seqs()[i].context_len.saturating_add(1))" \
    ".map(|&i| plan.seqs()[i].context_len)" \
    "Record a joint pass at the context before the step (X3)"

run_fault M67 crates/om-drive/src/record.rs om-drive \
    "                    && s.embed_count == 0
" \
    "" \
    "Group a row that embeds into a joint pass (X4)"

run_fault M68 crates/om-drive/src/record.rs om-drive \
    "let reached = u64::from(s.context_len) + u64::from(pass_rows);" \
    "let reached = u64::from(s.context_len);" \
    "Record a sequence's own pass at the context before the step (X5)" "--test kernels"

run_fault M69 crates/om-drive/src/run.rs om-drive \
    "    } else {
        None
    };
    let engine = build_engine(" \
    "    } else {
        StepKernels::of(spec).map_err(|e| named(\"engine\", e))?
    };
    let engine = build_engine(" \
    "Replay a run that named no kernels binding the spec's (X6)" "--test kernels"

run_fault M70 crates/om-intel/src/kernels.rs om-intel \
    "Unfit::Phase(_) | Unfit::Rows { .. } | Unfit::Context { .. }" \
    "Unfit::Phase(_) | Unfit::Rows { .. }" \
    "Count an entry of another context as serving the band (X8)"

run_fault M71 crates/om-drive/src/record.rs om-drive \
    "                    && src.settings.test_arm == TestArm::Off =>" \
    "                    =>" \
    "Accept MLX kernels under a test arm (X12)"

run_fault M72 crates/om-server/src/mlx.rs om-server \
    "        Operation::Head => MlxQmv," \
    "        Operation::Head => MlxQmm," \
    "Read the head of a prefill pass as qmm (B2a)"

run_fault M73 crates/om-server/src/mlx.rs om-server \
    "Operation::Linear if band.rows().range().1 <= DISPATCH_ROWS_MAX => MlxQmatmulDispatch," \
    "" \
    "Read a prefill piece of 2 to 16 rows as qmm (B2b)"

run_fault M74 crates/om-intel/src/kernels.rs om-intel \
    "const DISPATCH_ROWS: RowSpan = RowSpan { min: 2, max: 16 };" \
    "const DISPATCH_ROWS: RowSpan = RowSpan { min: 2, max: 1 };" \
    "Register no dispatch entry for pieces of 2 to 16 rows (B2b)"

run_fault M75 crates/om-intel/src/kernels.rs om-intel \
    "        certified: JOINT," \
    "        certified: SERVED_UNDER_LOAD," \
    "Certify rt-qmv-rows by rows that ran before its code (B1)"

# ---- Merge of main 3a37676 (B1-LANE): a verify step's band is its pass's.

run_fault M76 crates/om-drive/src/record.rs om-drive \
    "(Phase::Verify, s.query_len + s.draft_count)" \
    "(phase, rows)" \
    "Record a verify step in the band of the rows it kept (B1-LANE F5)" "--test kernels"

run_fault M77 crates/om-drive/src/record.rs om-drive \
    "(Phase::Verify, s.query_len + s.draft_count)" \
    "(Phase::Verify, rows)" \
    "Count a verify pass's rows without its rejected drafts" "--test kernels"

echo "----"
echo "Summary: $KILLED/$TOTAL killed, $SURVIVED survived"
[ "$SURVIVED" -eq 0 ]
