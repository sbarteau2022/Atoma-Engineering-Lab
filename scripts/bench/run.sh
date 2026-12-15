#!/usr/bin/env bash
# The bench harness (ONE_MIND.md §8.4.7 wave 6, packet B-1).
#
# Provenance: written in this repository, 2026-12-15. Consumer: every
# preregistration that measures a number on a machine. The harness itself
# does not decide anything; it enforces the preconditions and packs the
# sitting's raw output so the matching reader can take a verdict from it.
#
# Usage: run.sh <PR-ID>
#          [--sitting-cmd <path>]  run this script instead of the registry
#          [--sitting-arg <value>] passed through to the sitting (repeatable)
#          [--output-dir <path>]   where to write raw files; default:
#                                  evidence/bench/<PR-ID>/<ISO timestamp>/
#          [--therm-input <path>]  read pmset(1) output from <path> instead
#                                  of running pmset -g therm (tests and
#                                  non-macOS machines)
#          [--machine <name>]      tier label; default: `hostname -s`
#          [--therm-after <path>]  read the after-sitting pmset output from
#                                  <path>; default: --therm-input if given,
#                                  else pmset -g therm again (tests)
#          [--freeze-verify <cmd>] command that proves every frozen block
#                                  still has its recorded hash; default:
#                                  cargo run -q --offline -p om-freeze -- verify
#
# Order of checks (the first failure prints a cause and exits non-zero,
# nothing on disk is touched):
#   1  <PR-ID> is listed in preregistrations.freeze and
#      om-freeze verify passes (listed is not frozen if
#      the block's text changed)                           exit 10
#   2  the working tree is clean (git status --porcelain)    exit 11
#   3  a sitting script is resolved (registry or flag)       exit 12
#   4  the thermal gate (scripts/bench/therm_gate.sh) passes exit 13
#   5  the output directory does not exist yet               exit 14
#
# Then: env.txt is written, the sitting is run (stdout → raw.log,
# stderr → raw.err), the thermal gate is read again AFTER the sitting (the
# frozen PR-PAGED-1 rule: a limit reported after the sitting voids it), and
# MANIFEST.sha256 is built. A void sitting is packed, marked
# `# void: ...` in the manifest, and exits 13; otherwise run.sh exits with
# the sitting's own exit status. env.txt records the sitting script's SHA-256.
# Certifier fixes 2026-12-15 (engine thread audit of B-1): the after-sitting
# gate, om-freeze verify, the gate's real exit status, the sitting digest.
#
# Registry: a sitting for <PR-ID> is scripts/bench/sittings/<pr-id>.sh with
# the id lowercased. A caller that wants to override the registry gives
# --sitting-cmd. A PR-ID with no registry row and no flag is refused.

set -euo pipefail

usage() {
    sed -n '3,30p' "$0"
}

die() {
    local code="$1"
    shift
    printf 'run.sh: %s\n' "$*" >&2
    exit "$code"
}

# --- Argument parsing ---------------------------------------------------

pr_id=""
sitting_cmd=""
sitting_args=()
output_dir=""
therm_input=""
machine_label=""
therm_after_input=""
freeze_verify=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --sitting-cmd)
            sitting_cmd="${2:-}"
            shift 2
            ;;
        --sitting-arg)
            sitting_args+=("${2:-}")
            shift 2
            ;;
        --output-dir)
            output_dir="${2:-}"
            shift 2
            ;;
        --therm-input)
            therm_input="${2:-}"
            shift 2
            ;;
        --machine)
            machine_label="${2:-}"
            shift 2
            ;;
        --therm-after)
            therm_after_input="${2:-}"
            shift 2
            ;;
        --freeze-verify)
            freeze_verify="${2:-}"
            shift 2
            ;;
        --)
            shift
            break
            ;;
        -*)
            die 2 "unknown flag $1"
            ;;
        *)
            if [ -z "$pr_id" ]; then
                pr_id="$1"
                shift
            else
                die 2 "extra positional argument $1"
            fi
            ;;
    esac
done
if [ -z "$pr_id" ]; then
    usage >&2
    exit 2
fi

# --- Workspace root -----------------------------------------------------

if ! root=$(git rev-parse --show-toplevel 2>/dev/null); then
    die 2 "not inside a git working tree"
fi
cd "$root"

# --- 1. Frozen-block check ----------------------------------------------

freeze_file="preregistrations.freeze"
if [ ! -f "$freeze_file" ]; then
    die 10 "preregistrations.freeze is missing (expected at the repo root)"
fi
if ! awk -v id="$pr_id" 'BEGIN{ok=1} $1==id{ok=0; exit} END{exit ok}' "$freeze_file"; then
    die 10 "block is not frozen: $pr_id (not listed in preregistrations.freeze)"
fi
if [ -z "$freeze_verify" ]; then
    freeze_verify="cargo run -q --offline -p om-freeze -- verify"
fi
if ! verify_out=$(sh -c "$freeze_verify" 2>&1); then
    die 10 "block is not frozen: om-freeze verify failed ($freeze_verify): $verify_out"
fi

# --- 2. Clean-tree check ------------------------------------------------

dirty=$(git status --porcelain 2>/dev/null || true)
if [ -n "$dirty" ]; then
    count=$(printf '%s\n' "$dirty" | wc -l | awk '{print $1}')
    die 11 "tree is dirty: $count entry/entries in git status --porcelain"
fi

# --- 3. Sitting-command check (before thermal: thermal involves running the
#       OS and should not be invoked when we are going to reject anyway) ---

if [ -z "$sitting_cmd" ]; then
    id_lower=$(printf '%s' "$pr_id" | tr '[:upper:]' '[:lower:]')
    candidate="scripts/bench/sittings/${id_lower}.sh"
    if [ -x "$candidate" ]; then
        sitting_cmd="$candidate"
    else
        die 12 "no sitting registered for $pr_id (no $candidate and no --sitting-cmd)"
    fi
fi
if [ ! -x "$sitting_cmd" ]; then
    die 12 "sitting command is not executable: $sitting_cmd"
fi

# --- 4. Thermal gate ----------------------------------------------------

therm_out=""
if [ -n "$therm_input" ]; then
    if [ ! -r "$therm_input" ]; then
        die 13 "--therm-input not readable: $therm_input"
    fi
    therm_out=$(cat "$therm_input")
elif command -v pmset >/dev/null 2>&1; then
    therm_out=$(pmset -g therm 2>&1 || true)
else
    die 13 "no thermal probe: pmset not on PATH and no --therm-input"
fi
gate_status=0
printf '%s\n' "$therm_out" | ./scripts/bench/therm_gate.sh || gate_status=$?
if [ "$gate_status" -ne 0 ]; then
    die 13 "thermal gate refused the sitting (therm_gate.sh exit $gate_status)"
fi

# --- 5. Output directory ------------------------------------------------

if [ -z "$output_dir" ]; then
    stamp=$(date -u +"%Y-%m-%dT%H%M%SZ")
    output_dir="evidence/bench/$pr_id/$stamp"
fi
if [ -e "$output_dir" ]; then
    die 14 "output directory exists: $output_dir (harness refuses to overwrite)"
fi
mkdir -p "$output_dir"

# --- Environment capture -------------------------------------------------

if [ -z "$machine_label" ]; then
    machine_label=$(hostname -s)
fi
commit=$(git rev-parse HEAD)
branch=$(git rev-parse --abbrev-ref HEAD)
{
    printf 'pr_id: %s\n' "$pr_id"
    printf 'machine: %s\n' "$machine_label"
    printf 'utc: %s\n' "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    printf 'uname: %s\n' "$(uname -a)"
    printf 'commit: %s\n' "$commit"
    printf 'branch: %s\n' "$branch"
    printf 'sitting_cmd: %s\n' "$sitting_cmd"
    printf 'sitting_sha256: %s\n' "$(shasum -a 256 "$sitting_cmd" | awk '{print $1}')"
    printf '\n=== pmset -g therm ===\n'
    printf '%s\n' "$therm_out"
} > "$output_dir/env.txt"

# --- Run the sitting -----------------------------------------------------

sitting_status=0
"$sitting_cmd" ${sitting_args[@]+"${sitting_args[@]}"} \
    > "$output_dir/raw.log" \
    2> "$output_dir/raw.err" || sitting_status=$?

# --- Thermal gate after the sitting (frozen PR-PAGED-1 rule) -------------

if [ -n "$therm_after_input" ]; then
    therm_after=$(cat "$therm_after_input")
elif [ -n "$therm_input" ]; then
    therm_after=$(cat "$therm_input")
else
    therm_after=$(pmset -g therm 2>&1 || true)
fi
after_status=0
printf '%s\n' "$therm_after" | ./scripts/bench/therm_gate.sh || after_status=$?
{
    printf '\n=== pmset -g therm (after the sitting) ===\n'
    printf '%s\n' "$therm_after"
} >> "$output_dir/env.txt"
void=""
if [ "$after_status" -ne 0 ]; then
    void="thermal gate after the sitting refused it (therm_gate.sh exit $after_status)"
fi

# --- Manifest ------------------------------------------------------------

(
    cd "$output_dir"
    {
        printf '# Bench raw files (ONE_MIND §8.4.7 wave 6, packet B-1).\n'
        printf '# pr_id: %s\n' "$pr_id"
        printf '# machine: %s\n' "$machine_label"
        printf '# commit: %s\n' "$commit"
        printf '# sitting_exit: %d\n' "$sitting_status"
        if [ -n "$void" ]; then
            printf '# void: %s\n' "$void"
        fi
        for f in env.txt raw.log raw.err; do
            if [ -f "$f" ]; then
                shasum -a 256 "$f"
            fi
        done
    } > MANIFEST.sha256
)

if [ -n "$void" ]; then
    printf 'run.sh: %s packed but VOID: %s; raw files at %s\n' \
        "$pr_id" "$void" "$output_dir" >&2
    exit 13
fi
printf 'run.sh: %s packed (exit %d), raw files at %s\n' \
    "$pr_id" "$sitting_status" "$output_dir"
exit "$sitting_status"
