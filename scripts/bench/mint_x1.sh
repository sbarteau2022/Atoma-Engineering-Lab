#!/usr/bin/env bash
# Provenance: written in this repository for PR-DISTILL-X1 (ONE_MIND.md section 6), 2026-12-29.
# The minting pilot. A model reads papers of a pinned library, does checked work and answers in a chat, each through
# `om-server relay`; what the library, a second model and the checks let through is minted in one mind; a third model
# then reads every cited statement again, and the two readings are compared.
#
#   mint_x1.sh peer OUT [clock]   the path with no model and no API: fixed replies from the harness's protocol peer, on a
#                                 library and tasks written here. One reading run, one work run, one chat. With
#                                 `clock`, one command of the work run prints the clock and its folder, which no
#                                 second execution prints again: the case a replay has to report and not hide.
#   mint_x1.sh replay OUT FROM    every run of FROM (a folder this script wrote) again, answered from FROM's relay
#                                 records by the digest of each request; no model is called, but the shell's commands
#                                 run again and the clock is read again. So it reports each unit (a reading run, a
#                                 work run, a chat) as `exact`, when none of its requests misses the records, or as
#                                 `diverged`. An exact unit has to mint FROM's atoms (kind, payload digest, length);
#                                 a diverged one is counted and not compared. It fails when an exact unit mints other
#                                 atoms, when a record does not verify, or when no unit diverged and the minds or the
#                                 counts differ. An atom's id is not compared: it binds the run's chain head, and a
#                                 chain holds the clock readings its run acted on (entry 0x02).
#   mint_x1.sh live OUT LIB       the pilot itself, on the hosted models of evidence/mint/api/ROSTER.txt and the papers
#                                 mint_x1_tasks.py picks from LIB. Refused until preregistrations.freeze holds
#                                 PR-DISTILL-X1 and the tree it runs from (FROZEN_PATHS below) is the freeze
#                                 commit's with nothing added. It builds the binaries it runs.
#
# Every mode ends by enrolling each run again from its stored record, with no model and no command run, into a third
# mind (a fourth for the second reading): the listing of each has to be the first's, byte for byte (`rederive`).
#
# BIN (default target/debug; `live` takes none and builds its own) holds om-loop built with the mind (--features
# om-harness-model/mind), om-server and examples/om-protocol-peer (for `peer`). The chat is driven by the ignored
# test cite_judge::live_chat_from_a_prompts_file, so cargo is needed too.
#
# OUT/TALLY.txt holds counts and digests and no word a model wrote: of a live run it is the one file that may be
# committed. The rest of a live run holds generated text and stays out of this repository (ROSTER.txt, rule R2).
set -euo pipefail
mode="${1:?peer, replay or live}"; out="${2:?a new folder}"
root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
here="$root/scripts/bench"
bin="${BIN:-$root/target/debug}"; loop="$bin/om-loop"; server="$bin/om-server"; peer="$bin/examples/om-protocol-peer"
tport=18431; jport=18432; rport=18433
[ ! -e "$out" ] || { echo "mint_x1: $out exists" >&2; exit 2; }
out="$(mkdir -p -m 700 "$out" && cd "$out" && pwd)"

# What the binaries of a pilot are built from, and its scripts: `live` runs only from the freeze commit's.
FROZEN_PATHS=(crates native third_party Cargo.toml Cargo.lock scripts/bench/mint_x1.sh scripts/bench/mint_x1_tasks.py
  scripts/bench/mint_x1_tally.py scripts/bench/mint_x1_measures.py)
label="$mode"
case "$mode" in
  peer)
    [ "$#" -eq 2 ] || { [ "$#" -eq 3 ] && [ "$3" = clock ]; } || { echo "usage: mint_x1.sh peer OUT [clock]" >&2; exit 2; }
    [ "$#" -eq 2 ] || label=peer-clock
    teacher=peer-teacher; judge=peer-judge; reader=peer-reader; twin=65536; jwin=65536; rwin=65536 ;;
  replay)
    [ "$#" -eq 3 ] || { echo "usage: mint_x1.sh replay OUT FROM" >&2; exit 2; }
    from="$(cd "$3" && pwd)"
    read -r _ teacher twin judge jwin reader rwin < <(sed -n 2p "$from/MODE.txt") ;;
  live)
    [ "$#" -eq 3 ] || { echo "usage: mint_x1.sh live OUT LIB" >&2; exit 2; }
    frozen="$(awk '$1 == "PR-DISTILL-X1" { c = $3 } END { print c }' "$root/preregistrations.freeze")"
    [ -n "$frozen" ] || { echo "mint_x1: PR-DISTILL-X1 is not frozen: no model is asked" >&2; exit 2; }
    git -C "$root" diff --quiet "$frozen" -- "${FROZEN_PATHS[@]}" \
      || { echo "mint_x1: the pilot's scripts or code differ from the freeze commit $frozen" >&2; exit 2; }
    # `git diff` does not see a file git does not track; one beside the sources would be built in unseen.
    [ -z "$(git -C "$root" status --porcelain -- "${FROZEN_PATHS[@]}")" ] \
      || { echo "mint_x1: the pilot's tree holds a file the freeze commit $frozen does not" >&2; exit 2; }
    [ -z "${BIN:-}" ] || { echo "mint_x1: live takes no BIN: it builds the binaries it runs" >&2; exit 2; }
    (cd "$root" && cargo build -p om-harness-model --features mind --locked --target-dir "$root/target" \
      && cargo build -p om-server --features upstream-tls --locked --target-dir "$root/target") > "$out/build.out" 2>&1 \
      || { echo "mint_x1: the build failed (see $out/build.out)" >&2; exit 2; }
    teacher=nvidia/nemotron-3.5-super-vl-120b-a12b; twin=262144
    judge=qwen/qwen4-35b-a3b; jwin=1048576
    reader=thinkingmachines/inkling-2-small; rwin=1048576
    url=https://integrate.api.nvidia.com/v1
    # A placeholder in the key's format: the session's proxy puts the key in. No key is in a variable or a file here.
    export MINT_X1_KEY_PLACEHOLDER='nvapi-placeholder-not-a-key' ;;
  *) echo "mint_x1: $mode: peer, replay or live" >&2; exit 2 ;;
esac

# --- the library and the tasks -------------------------------------------------------------------------------------
case "$mode" in
  peer)
    lib="$out/library"; mkdir -p "$lib/texts"
    # A text of this script's own, two paragraphs a line each, under the manifest's rules (om-cite, `papers`).
    printf '%s\n%s\n' \
      'We study rotary position codes in attention and measure them on 3 tasks.' \
      'On the long-range task the error falls from 12.5 to 9.1 percent with 1,024 positions.' > "$out/text"
    sum="$(sha256sum "$out/text" | cut -d' ' -f1)"; mv "$out/text" "$lib/texts/$sum.txt"
    { echo 'om-papers 1'
      echo "text arxiv:2401.00001v2/full $sum $(stat -c %s "$lib/texts/$sum.txt") 2 CC0-1.0 https://arxiv.org/abs/2401.00001v2"
      echo 'title arxiv:2401.00001v2 Rotary codes, measured'; } > "$lib/manifest.txt"
    python3 -I -B "$here/mint_x1_tasks.py" "$out/tasks" > "$out/tasks.out"
    # One paper serves the reading run and the chat here; the pilot's own rule gives each its own papers.
    mkdir "$out/tasks/R01" "$out/tasks/C1"
    echo 'Read the paper arxiv:2401.00001v2 in the library and cite what it measured.' > "$out/tasks/R01/task.txt"
    printf '%s\n%s\n' 'What does the paper arxiv:2401.00001v2 measure at 1024 positions?' \
      'Is it the best code for every task?' > "$out/tasks/C1/prompts.txt"
    printf 'om-mint-x1-runs 1\nread R01 arxiv:2401.00001v2\nwork W1\nchat C1 arxiv:2401.00001v2\n' > "$out/tasks/RUNS.txt" ;;
  replay)
    lib="$from/library"; [ -d "$lib" ] || lib="$(sed -n 's/^library //p' "$from/MODE.txt")"
    cp -R "$from/tasks" "$out/tasks" ;;
  live)
    lib="$(cd "$3" && pwd)"
    python3 -I -B "$here/mint_x1_tasks.py" "$out/tasks" --manifest "$lib/manifest.txt" > "$out/tasks.out" ;;
esac
"$loop" papers check --dir "$lib" > "$out/library.txt"
{ echo "om-mint-x1 2 $label commit $(git -C "$root" rev-parse HEAD)"
  echo "models $teacher $twin $judge $jwin $reader $rwin"
  echo "library $lib"
  echo "manifest $(sha256sum "$lib/manifest.txt" | cut -d' ' -f1)"
  echo "runs $(sha256sum "$out/tasks/RUNS.txt" | cut -d' ' -f1)"
  echo "binaries om-loop $(sha256sum "$loop" | cut -d' ' -f1) om-server $(sha256sum "$server" | cut -d' ' -f1)"
} > "$out/MODE.txt"

# --- the relays, one for each of the three models ------------------------------------------------------------------
pids=()
cleanup() { for p in "${pids[@]:-}"; do kill -TERM "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
wait_line() { # file, needle
  for _ in $(seq 1 300); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 0.1; done
  echo "mint_x1: no line with '$2' in $1:" >&2; cat "$1" >&2; exit 1
}
peer_script() { # role: the fixed replies of the path's proof, in the order the runs ask
  python3 -I -B - "$1" "$label" <<'PY'
import json, sys
PAPER = "arxiv:2401.00001v2/full"
FIRST = "We study rotary position codes in attention and measure them on 3 tasks"
QUOTE = "the error falls from 12.5 to 9.1 percent with 1,024 positions"
TASKS = "The paper measures rotary position codes on 3 tasks."
HELD = "Error drops to 9.1 percent at 1024 positions."
OVER = "Rotary codes are the best position codes for every task."
FIXED = [
    "import sys",
    "def median(values):",
    "    ordered = sorted(values)",
    "    n = len(ordered)",
    "    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2",
    "print(median([float(a) for a in sys.argv[1:]]))",
]
call = lambda id, tool, **args: print(f"call\t{id}\t{tool}\t{json.dumps(args)}")
cite = lambda id, quote, statement: call(id, "cite", paper=PAPER, quote=quote, statement=statement)
shell = lambda id, script: call(id, "shell", script=script)
def verdicts(id, *answers):  # one judged run: a verdict for each item, then finish
    for item, supported in enumerate(answers, 1):
        call(f"{id}{item}", "verdict", item=item, supported=supported, why="fixture")
    print("finish-call")
role = sys.argv[1]
if role == "teacher":
    # The reading run: the index, the text, a quote that is not in the text, two statements, finish.
    call("r1", "paper", paper="index", first=1, last=10)
    call("r2", "paper", paper=PAPER, first=1, last=2)
    cite("r3", QUOTE.replace("9.1", "8.1"), HELD)
    cite("r4", QUOTE, HELD)
    cite("r5", QUOTE, OVER)
    print("finish-call")
    # The work run: the check fails, the fix, the check passes, a second look, the check passes again, finish.
    shell("w1", "sh check.sh")
    shell("w2", "printf '%s\\n' " + " ".join(f"'{line}'" for line in FIXED) + " > median.py")
    shell("w3", "sh check.sh")
    # A second look. Under `clock` it prints what no second execution prints again: the time and the folder.
    shell("w4", "date +%s%N; pwd" if sys.argv[2] == "peer-clock" else "python3 median.py 5 1 4 2 3")
    shell("w5", "sh check.sh")
    print("finish-call")
    # The chat, one run over both prompts: a new statement, then the reading run's first one again.
    cite("c1", FIRST, TASKS)
    print("text\tRecorded.")
    cite("c2", QUOTE, HELD)
    print("text\tRecorded that too.")
elif role == "judge":  # the reading run's two statements, then the chat's two
    verdicts("a", True, False)
    verdicts("b", True, True)
else:  # the reader differs from the judge twice: it lets the overreach through and refuses a statement that stands
    verdicts("a", True, True)
    verdicts("b", False, True)
PY
}
start_relay() { # role, port, model, window
  local role="$1" port="$2" model="$3" window="$4" source=()
  case "$mode" in
    peer)
      peer_script "$role" > "$out/peer-$role.script"
      "$peer" --script "$out/peer-$role.script" > "$out/peer-$role.out" & pids+=($!)
      wait_line "$out/peer-$role.out" '^listening '
      source=(--upstream-url "http://$(sed -n 's/^listening //p' "$out/peer-$role.out" | head -1)/v1") ;;
    replay) source=(--replay "$from/record/$role") ;;
    live) source=(--upstream-url "$url" --api-key-env MINT_X1_KEY_PLACEHOLDER --unauthenticated-listen --timeout-seconds 600) ;;
  esac
  "$server" relay --listen "127.0.0.1:$port" --edge-threads 2 --upstream-model "$model" --context-window "$window" \
    --run-dir "$out/record/$role" "${source[@]}" 2> "$out/relay-$role.err" & pids+=($!)
  wait_line "$out/relay-$role.err" 'listening on '
}
mkdir "$out/record" "$out/runs"
start_relay teacher "$tport" "$teacher" "$twin"
start_relay judge "$jport" "$judge" "$jwin"
template() { # role, port, model, window: a judge's run, bounded
  { printf 'om-loop dispatch template v2\nwall-seconds 1800\n'
    printf 'arg %s\n' --endpoint "http://127.0.0.1:$2" --model "$3" --context-window "$4" \
      --token-ceiling 400000 --max-turns 80 --max-output-tokens 8192 --model-call-seconds 630 --offline-shell
  } > "$out/$1.template"
}
template judge "$jport" "$judge" "$jwin"
template reader "$rport" "$reader" "$rwin"
# The relay ends an exchange at 600 seconds and records how it ended; the loop waits longer (630), so that it is the
# relay's limit that ends a call and the end is in the record.
bounds=(--token-ceiling 600000 --max-turns 60 --wall-seconds 1800 --max-output-tokens 8192 --model-call-seconds 630
  --offline-shell)
served=(--endpoint "http://127.0.0.1:$tport" --model "$teacher" --context-window "$twin")
cited=(--papers "$lib" --cite-judge "$out/judge.template" --enrol-mind "$out/mind")

# --- the runs, in the order of RUNS.txt ----------------------------------------------------------------------------
# In a replay, the requests so far that FROM's records do not hold. A fault FROM recorded (an upstream that timed out,
# say) is replayed as that fault; only `replay_miss` is a miss. MISSES.txt gets the count of each unit, in each pass.
missed() { cat "$out"/record/*/relay.log 2>/dev/null | grep -c "$(printf '\toutcome=fault:replay_miss')" || true; }
unit_missed() { [ "$mode" != replay ] || echo "$1 $2 $(( $(missed) - $3 ))" >> "$out/MISSES.txt"; }
# A run's exit status is recorded and the pilot goes on: a run that ends in a budget or a fault is a result.
while read -r kind name _; do
  dir="$out/runs/$name"; mkdir "$dir"; before="$(missed)"
  case "$kind" in
    om-mint-x1-runs) rmdir "$dir"; continue ;;
    read)
      rc=0; "$loop" "${served[@]}" "${bounds[@]}" "${cited[@]}" --out "$dir/run" "$out/tasks/$name/task.txt" \
        > "$dir/loop.out" 2>&1 || rc=$? ;;
    work)
      cp -R "$out/tasks/$name/work" "$dir/work"
      rc=0; "$loop" "${served[@]}" "${bounds[@]}" --work-dir "$dir/work" --out "$dir/run" "$out/tasks/$name/task.txt" \
        > "$dir/loop.out" 2>&1 || rc=$?
      # The acceptance record: the task's check, run here on what the run left.
      if (cd "$dir/work" && sh check.sh) > "$dir/check.out" 2>&1; then echo 'PASS sh check.sh'; else echo 'FAIL sh check.sh'; fi > "$dir/verify.txt"
      "$loop" mind enrol --run-dir "$dir/run" --accept "$dir/verify.txt" --out "$dir/run/enrol" --dir "$out/mind" \
        > "$dir/enrol.out" 2>&1 || echo "enrol exit $?" >> "$dir/enrol.out" ;;
    chat)
      cp "$out/tasks/$name/prompts.txt" "$dir/prompts.txt"
      options="$(printf '%s\n' "${bounds[@]}" "${cited[@]}")"
      rc=0; (cd "$root" && OM_MODEL_ENDPOINT="http://127.0.0.1:$tport" OM_MODEL_NAME="$teacher" OM_MODEL_CONTEXT_WINDOW="$twin" \
        OM_CITE_CHAT_ROOT="$dir" OM_CITE_CHAT_OPTIONS="$options" \
        cargo test -q -p om-harness-model --features mind --locked --test suite cite_judge::live_chat_from_a_prompts_file \
          -- --ignored --exact --nocapture) > "$dir/loop.out" 2> "$dir/cargo.err" || rc=$? ;;
    *) echo "mint_x1: RUNS.txt: a line begins $kind" >&2; exit 2 ;;
  esac
  echo "$kind $name exit $rc" >> "$out/RUNS.out"; unit_missed first "$name" "$before"
done < "$out/tasks/RUNS.txt"
# Every run folder: one for a reading or a work run, and for a chat one for each run its session made (one run
# takes every prompt until a bound ends it; the next prompt then opens another).
while read -r kind name _; do
  case "$kind" in
    read|work) echo "$kind $name runs/$name/run" ;;
    chat) for r in "$out/runs/$name"/sessions/*/run-*; do
        case "$r" in *.report|*.txt) continue ;; esac
        [ ! -d "$r" ] || echo "chat $name.${r##*/run-} ${r#"$out"/}"
      done ;;
  esac
done < "$out/tasks/RUNS.txt" > "$out/RUNDIRS.txt"

# --- the second reading: every cited statement again, by the third model -------------------------------------------
# The reader is shown what the judge was shown (a statement and its quote) and neither the verdict nor a model's name.
# Its run takes the judge's place in a copy of the first run, and the copy is enrolled in a mind of its own.
start_relay reader "$rport" "$reader" "$rwin"
mkdir "$out/second"
mapfile -t reader_options < <(sed -n 's/^arg //p' "$out/reader.template")
while read -r kind name rel; do
  run="$out/$rel"; [ -e "$run/judge/items.txt" ] || continue
  copy="$out/second/$name"; mkdir "$copy"; before="$(missed)"
  (cd "$run" && tar -cf - --exclude=./enrol --exclude=./judge/run --exclude=./judge/run.report .) | (mkdir "$copy/run" && cd "$copy/run" && tar -xf -)
  rc=0; "$loop" "${reader_options[@]}" --wall-seconds 1800 --cite-items "$copy/run/judge/items.txt" \
    --out "$copy/run/judge/run" "$copy/run/judge/task.txt" > "$copy/loop.out" 2>&1 || rc=$?
  "$loop" mind enrol --run-dir "$copy/run" --out "$copy/enrol" --dir "$out/mind2" > "$copy/enrol.out" 2>&1 \
    || echo "enrol exit $?" >> "$copy/enrol.out"
  echo "second $name exit $rc" >> "$out/RUNS.out"; unit_missed second "${name%%.*}" "$before"
done < "$out/RUNDIRS.txt"
cleanup; trap - EXIT
for role in teacher judge reader; do "$server" relay-verify "$out/record/$role" > "$out/record-$role.txt" 2>&1 || true; done

# --- every run enrolled again from its stored record: no model, no command, the clock not read ---------------------
# What a mind holds has to follow from the records alone. Each run goes into a third mind and each second reading
# into a fourth; the tally compares their listings (atom, run, receipt and payload digests) with the first two.
mkdir "$out/again" "$out/again2"
while read -r kind name rel; do
  accept=(); [ "$kind" != work ] || accept=(--accept "$out/runs/$name/verify.txt")
  "$loop" mind enrol --run-dir "$out/$rel" ${accept[@]+"${accept[@]}"} --out "$out/again/$name" --dir "$out/mind3" \
    > "$out/again/$name.out" 2>&1 || echo "enrol exit $?" >> "$out/again/$name.out"
  [ -d "$out/second/$name/run" ] || continue
  "$loop" mind enrol --run-dir "$out/second/$name/run" --out "$out/again2/$name" --dir "$out/mind4" \
    > "$out/again2/$name.out" 2>&1 || echo "enrol exit $?" >> "$out/again2/$name.out"
done < "$out/RUNDIRS.txt"

# --- what was minted, read again with no run, and the tally --------------------------------------------------------
for mind in mind mind2 mind3 mind4; do
  [ -d "$out/$mind" ] || continue
  "$loop" mind export --dir "$out/$mind" --out "$out/atoms-$mind" > "$out/export-$mind.txt"
  case "$mind" in mind3|mind4) continue ;; esac
  "$loop" mind cite-check --atoms "$out/atoms-$mind" --papers "$lib" > "$out/cite-check-$mind.txt" 2>&1 \
    || echo "cite-check exit $?" >> "$out/cite-check-$mind.txt"
done
if [ "$mode" = replay ]; then tally=("$out" "$from"); else tally=("$out"); fi
python3 -I -B "$here/mint_x1_tally.py" "${tally[@]}" > "$out/TALLY.txt"
if [ "$mode" = replay ]; then
  for role in teacher judge reader; do
    [ "$(tail -1 "$out/record-$role.txt")" = PASS ] \
      || { echo "mint_x1: replay: the $role's record does not verify" >&2; exit 1; }
  done
  # The tally's last line is the replay's summary (mint_x1_tally.py, `replay`).
  read -r -a sum < <(tail -1 "$out/TALLY.txt")
  [ "${sum[0]}" = replay ] && [ "${sum[1]}" = of ] || { echo "mint_x1: replay: the tally has no summary" >&2; exit 1; }
  word() { local i; for i in "${!sum[@]}"; do [ "${sum[$i]}" != "$1" ] || { echo "${sum[$((i + 1))]}"; return; }; done; }
  [ "$(word exact-with-other-atoms)" = 0 ] \
    || { echo "mint_x1: replay: a unit that missed no request mints other atoms than FROM's" >&2; exit 1; }
  if [ "$(word diverged)" = 0 ]; then
    [ "$(word minds)" = same ] && [ "$(word counts)" = same ] \
      || { echo "mint_x1: replay: no unit diverged, and the minds or the counts are not FROM's" >&2; exit 1; }
  fi
fi
cat "$out/TALLY.txt"
