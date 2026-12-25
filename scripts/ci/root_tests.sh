#!/usr/bin/env bash
# The tests whose cases only root can make, run as root (packet HARDEN-1, ONE_MIND.md §8.4.48, review gap G3).
#
# Why. The gate's test step runs as an ordinary user. A case that needs a second account or root's capabilities
# cannot be made there: a folder that belongs to another account, a command that keeps root's capabilities, a
# capability set that is not already empty. Such a test prints `NOT CHECKED (not root): ...` and passes, so a green
# run said nothing about it. This script runs those test programs as root, and fails when one of them fails or
# still prints that line.
#
# What it runs, for each of these crates that is in scope:
#   om-jail           every test (unit, closes, escape, gpu; macos says that only a Mac runs it): as root the jail has
#                     capabilities to drop
#   om-private        every test: a folder or file of another account is a case only root can make
#   om-gate           every test: a sign-in log of another account is a case only root can make (the same case of a
#                     principals file is om-private's, whose rule it is)
#   om-harness        the executor's jail identity test, whose capability check needs root for its control
#   om-server         the unit tests of the private folders (record, run directory, restore points)
#   om-harness-model  the suite's run folder, token, shell jail, work plan and kit tests
#
# A skipped case is seen where it says so in the one form. A test that cannot make its case prints one line, `NOT
# CHECKED (kind): ...`. The script fails on kind `not root` (it is root), on a kind it does not know, and on a line
# that says NOT CHECKED without a kind. It lists the others at the end: `root` (the case needs an ordinary user and
# is the gate's own test step), `kernel` (this kernel lacks what the case needs, for example Landlock before version
# 6), `machine` (this machine does not allow what a control needs), `tool` (a program is missing). In the gate each
# listed line but those of kind `root` is also a warning on the run's summary. A listed line is a case this run did
# not show. What the script cannot see: a test that skips a case and prints nothing.
#
# Root here is uid 0 with root's capabilities. As uid 0 in a container started with every capability dropped the
# outcome differs by crate (final review, 2026-12-24). om-private's root-only cases say `NOT CHECKED (machine)` and the
# jail of om-jail says `(not root)`, so this script fails. om-harness alone says `(machine)` and the script ends 0; the
# listed line is what says the case was not shown. The root-only cases of om-gate, om-server and om-harness-model are chosen by
# the uid alone and fail where they hand a file to another account, so the script fails with that test's failure.
#
# How. The programs are built by the calling user. Each is then started as root from its crate's directory, as cargo
# starts it, with nothing on its standard input. The harness suite builds two fixtures with cargo while it runs (the
# protocol peer and the MCP test server), so root is given the caller's cargo, registry, target directory and the
# settings that decide whether a build is current (every CARGO_* variable, the compiler's flags, and the OM_MLX_*
# variables this workspace's build scripts read: without them root's cargo would build the workspace's crates again,
# as root), and both fixtures are built beforehand. Whatever root still wrote under the target directory is said and
# handed back to the caller when the script ends, also when a test fails, the script is interrupted, or its
# standard output is gone (a reader that left). Not covered: a script that is killed outright, and what a program
# root is still running writes after an interrupt. Already root (a cloud container): the programs are run as they
# are.
#
# One build. Cargo resolves features for the packages a command names, so a command for each crate built three of the
# five a second time beside what the gate's test step had built, and on GitHub's private runners the job then ran out
# of disk (2026-12-24, ONE_MIND.md §8.4.48). So the programs come from one command. Given the test step's own package
# list in PACKAGES it names the same packages, and cargo finds every program built.
#
# Usage: scripts/ci/root_tests.sh            every crate above
#        CRATES='["om-jail"]' scripts/ci/root_tests.sh   only those named (the scope job's JSON list)
#        PACKAGES='-p om-jail -p om-ir' scripts/ci/root_tests.sh   built with these packages named (the gate's list)
#                                            and each crate in scope they leave out; without it, the crates in scope
# Exit: 0 passed (or nothing in scope). 1 a test failed, a case was skipped for not being root or for a reason this
#       script does not know, a line says NOT CHECKED without a kind, a test was ignored, a filter
#       named no test, a program held or ran no test, cargo built no test program, fewer programs ran than were
#       built, or sudo was refused. 2 CRATES is not a JSON list of names, or python3 is missing. A build or a
#       `cargo metadata` that fails ends the script with cargo's own status.
# Needs: cargo, python3, and `sudo -n` when not root.
# Provenance: written in this repository (2026-12-24). No source file is carried.
set -euo pipefail

cd "$(dirname "$0")/../.."
root=$(pwd)
ours=(om-jail om-private om-gate om-harness om-server om-harness-model)

# CRATES is read once. Anything but a JSON list of strings is refused: read as "nothing in scope", a mistyped
# value would end the script green with no test run (second review, TS-6).
scope=$(python3 -I -B -c '
import json, os, sys
ours = sys.argv[1:]
text = os.environ.get("CRATES", "")
if text == "":
    print(" ".join(ours))
    sys.exit(0)
try:
    named = json.loads(text)
except ValueError as e:
    sys.exit("root_tests: CRATES is not JSON (%s): %r" % (e, text))
if not isinstance(named, list) or not all(isinstance(n, str) for n in named):
    sys.exit("root_tests: CRATES must be a JSON list of crate names, got: %r" % (text,))
print(" ".join(c for c in ours if c in named))
' "${ours[@]}") || exit 2

if [ -z "$scope" ]; then
  echo "root_tests: none of ${ours[*]} is in scope (CRATES=${CRATES:-}); nothing to run"
  exit 0
fi

in_scope() {
  case " $scope " in *" $1 "*) return 0 ;; *) return 1 ;; esac
}

# In two steps, so that a failing cargo (a lock that is out of date is met here first) ends the script with its
# own status and message, not with a traceback of the reader.
meta=$(cargo metadata --locked --format-version 1 --no-deps)
target=$(python3 -I -B -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])' <<<"$meta")
log=$(mktemp)
skips=$(mktemp)
# Set before anything can end the script, so that the two files never stay.
hand_back() { :; }
# Nothing may end the trap early: not a command in it that fails, and not a standard output that is gone (a
# local run piped into a reader that left), which would otherwise end it at its first line of text.
trap 'trap "" PIPE; set +e; hand_back; rm -f "$log" "$skips"' EXIT

if [ "$(id -u)" = 0 ]; then
  as_root=(env)
else
  sudo -n true 2>/dev/null || { echo "root_tests: not root, and sudo -n is refused: these tests cannot run here"; exit 1; }
  # sudo starts with an empty environment. Root's cargo gets the caller's settings by name: every CARGO_* variable
  # and the compiler's flags are part of what cargo compares when it decides whether a build is current (second
  # review, TS-3).
  as_root=(sudo -n env "PATH=$PATH")
  while IFS= read -r name; do
    case "$name" in
      CARGO_*|RUSTFLAGS|RUSTDOCFLAGS|RUSTC|RUSTC_WRAPPER|RUSTC_WORKSPACE_WRAPPER|RUSTUP_TOOLCHAIN|OM_MLX_*)
        as_root+=("$name=${!name}") ;;
    esac
  done < <(compgen -e)
  as_root+=("CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}" "RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}" "CARGO_TARGET_DIR=$target")
  # Root's cargo may still write a lock or a fingerprint. What it wrote is counted and handed back, so that the
  # caller's next build can replace it; in the exit trap, so that a failed or cancelled run does it too. A `find`
  # that ends with an error (an entry that went away while it walked, or a look that was refused) still hands back,
  # and says only that nothing could be counted: whether root wrote anything is not known then. What is said is
  # what happened: handed back only once `chown` ended well.
  hand_back() {
    local said
    [ -d "$target" ] || return 0
    said="root wrote $(sudo -n find "$target" -user 0 2>/dev/null | wc -l) files under $target" \
      || said="what root wrote under $target could not be counted (find failed)"
    if [ "$said" != "root wrote 0 files under $target" ]; then
      if sudo -n chown -R "$(id -u):$(id -g)" "$target"; then
        echo "root_tests: $said; handed back to $(id -un)"
      else
        echo "root_tests: $said; could NOT hand it back to $(id -un): remove root's files there by hand"
      fi
    fi
  }
fi

# Every test program of the packages, built by one command: `crate<TAB>kind<TAB>target<TAB>path` a line. The crate is
# the name of its directory. In a step of its own, so that a build that fails ends the script with cargo's status.
packages=()
if [ -n "${PACKAGES:-}" ]; then
  read -r -a packages <<<"$PACKAGES"
  # The gate's own steps changed and the crates did not: the list then leaves crates out that are run here.
  for crate in $scope; do
    case " $PACKAGES " in *" $crate "*) ;; *) packages+=(--package "$crate") ;; esac
  done
else
  for crate in $scope; do packages+=(--package "$crate"); done
fi
built=$(cargo test --locked --no-run --message-format=json "${packages[@]}" | python3 -I -B -c '
import json, os, sys
for line in sys.stdin:
    try:
        m = json.loads(line)
    except ValueError:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("profile", {}).get("test") and m.get("executable"):
        crate = os.path.basename(os.path.dirname(m["manifest_path"]))
        print(crate, ",".join(m["target"]["kind"]), m["target"]["name"], m["executable"], sep="\t")
')

failed=0
ran=0
tests=0

# How many tests PROGRAM of CRATE has for FILTER (every test when FILTER is empty). Asked as the caller: listing
# needs no root.
listed() {
  local crate=$1 program=$2 filter=${3:-}
  (cd "$root/crates/$crate" && "$program" --list ${filter:+"$filter"} </dev/null) | grep -c ': test$' || true
}

# run CRATE PROGRAM [FILTER...]: one test program as root, from its crate's directory.
run() {
  local crate=$1 program=$2 name filter count code=0 passed ignored kind line
  shift 2
  name="$crate $(basename "$program")"
  # Each filter must name a test: one that matches nothing after a rename proves nothing, and the others would hide
  # it (second review, TS-13).
  if [ "$#" = 0 ]; then
    count=$(listed "$crate" "$program")
    if [ "$count" = 0 ]; then
      echo "root_tests: FAILED: $name holds no test"
      failed=1
    fi
  else
    for filter in "$@"; do
      count=$(listed "$crate" "$program" "$filter")
      if [ "$count" = 0 ]; then
        echo "root_tests: FAILED: $name has no test for the filter $filter"
        failed=1
      fi
    done
  fi
  echo "::group::as root: $name $*"
  # Nothing on standard input: a program that read it would take the rest of this script's list of programs
  # (second review, TS-5).
  (cd "$root/crates/$crate" && "${as_root[@]}" "$program" --nocapture "$@") >"$log" 2>&1 </dev/null || code=$?
  cat "$log"
  echo "::endgroup::"
  ran=$((ran + 1))
  if [ "$code" != 0 ]; then
    echo "root_tests: FAILED as root (exit $code): $name $*"
    failed=1
    return 0
  fi
  passed=$(sed -n 's/^test result: ok\. \([0-9][0-9]*\) passed.*/\1/p' "$log" | tail -1)
  if [ -z "$passed" ] || [ "$passed" = 0 ]; then
    echo "root_tests: FAILED: $name $* ran no test"
    failed=1
  fi
  tests=$((tests + ${passed:-0}))
  # A test that is listed and marked `#[ignore]` satisfies its filter and is not run.
  ignored=$(sed -n 's/^test result: ok\. [0-9][0-9]* passed; [0-9][0-9]* failed; \([0-9][0-9]*\) ignored.*/\1/p' "$log" | tail -1)
  if [ "${ignored:-0}" != 0 ]; then
    echo "root_tests: FAILED: $name $* left $ignored tests out (ignored), so they were not run as root"
    failed=1
  fi
  # Every line of a skipped case, by its kind. Read as text whatever bytes a program printed (`-a`): grep takes a
  # log with a zero byte for a binary file and prints no line of it.
  while IFS= read -r line; do
    case "$line" in
      *"NOT CHECKED ("*) ;;
      *)
        echo "root_tests: FAILED: $name says NOT CHECKED without a kind, so this script cannot tell what it needs: $line"
        failed=1
        continue ;;
    esac
    kind=${line#*NOT CHECKED (}
    kind=${kind%%)*}
    case "$kind" in
      "not root")
        echo "root_tests: FAILED: $name did not check a case as root: $line"
        failed=1 ;;
      root|kernel|machine|tool)
        printf '%s\t%s\t%s\n' "$kind" "$name" "$line" >>"$skips" ;;
      *)
        echo "root_tests: FAILED: $name skipped a case for a reason this script does not know ($kind): $line"
        failed=1 ;;
    esac
  done < <(grep -a -F 'NOT CHECKED' "$log" || true)
}

# each CRATE WHICH FILTERS...: the test programs of CRATE that WHICH names, run as root with FILTERS. WHICH is `all`,
# `lib` (the crate's unit tests) or the name of a file of its tests/ directory.
each() {
  local crate=$1 which=$2 list program before=$ran count
  shift 2
  list=$(awk -F '\t' -v crate="$crate" -v which="$which" '
    $1 == crate && (which == "all" || (which == "lib" ? $2 == "lib" : $2 == "test" && $3 == which)) { print $4 }
  ' <<<"$built")
  [ -n "$list" ] || { echo "root_tests: cargo built no test program for: $crate $which"; exit 1; }
  count=$(printf '%s\n' "$list" | wc -l)
  while IFS= read -r program <&3; do
    run "$crate" "$program" "$@"
  done 3<<<"$list"
  if [ $((ran - before)) != "$count" ]; then
    echo "root_tests: FAILED: cargo built $count test programs for $crate and $((ran - before)) were run"
    failed=1
  fi
}

if in_scope om-jail; then
  each om-jail all
fi

if in_scope om-private; then
  each om-private all
fi

if in_scope om-gate; then
  each om-gate all
fi

if in_scope om-harness; then
  each om-harness suite executor::a_jailed_identity_names_what_is_closed
fi

if in_scope om-server; then
  each om-server lib private
fi

if in_scope om-harness-model; then
  cargo build --locked --package om-harness-model --example om-protocol-peer
  cargo build --locked --package om-harness-mcp --example om-mcp-test-server
  each om-harness-model suite run_folder:: shell_jail:: work_plans::a_step_of_a_plan kit::
fi

if [ -s "$skips" ]; then
  echo "root_tests: cases this run did NOT show ($(wc -l <"$skips") lines; each says what it needs):"
  while IFS=$'\t' read -r kind name line; do
    echo "  [$kind] $name: $line"
    # In the gate each one is a warning on the run's summary page. Kind root is the gate's own test step.
    if [ "${GITHUB_ACTIONS:-}" = true ] && [ "$kind" != root ]; then
      echo "::warning title=root tests not shown ($kind)::$name: $line"
    fi
  done <"$skips"
fi

[ "$failed" = 0 ] || exit 1
echo "root_tests: $ran test programs with $tests tests passed as root, and none said NOT CHECKED (not root)"
