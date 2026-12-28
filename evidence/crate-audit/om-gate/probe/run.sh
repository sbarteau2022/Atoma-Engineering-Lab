#!/usr/bin/env bash
# Provenance: written in this repository (2026-12-28, crate audit of om-gate).
# A4: `issue` killed at each of its system calls in turn. A5: the cost of a
# decision with 256 principals. And what is left of a head whose write fails.
# The probe is built as an example of the crate in a worktree of its own.
# Needs strace. Usage: CARGO_TARGET_DIR=<dir> [REV=HEAD] probe/run.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
work=$(mktemp -d)
trap 'git -C "$root" worktree remove --force "$work/t"; rm -rf "$work"' EXIT
git -C "$root" worktree add -q --detach "$work/t" "${REV:-HEAD}"
mkdir "$work/t/crates/om-gate/examples"
cp "$here/probe.rs" "$work/t/crates/om-gate/examples/"
(cd "$work/t" && cargo build -q --release -p om-gate --example probe)
probe=${CARGO_TARGET_DIR:-$work/t/target}/release/examples/probe
d=$work/d
mkdir -m 700 "$d"

echo "== head write that fails (ENOSPC)"
strace -f -qq -o /dev/null -P "$d/h.log.head" -e inject=write:error=ENOSPC \
    "$probe" finish "$d/h.log"
if [ -e "$d/h.log.head" ]; then
    echo "left behind: h.log.head, $(stat -c '%s bytes, mode %a' "$d/h.log.head")"
else
    echo "left behind: nothing at the head's name"
fi

echo "== A4"
for start in absent three; do
    reset() {
        rm -rf "$d/a4"
        mkdir -m 700 "$d/a4"
        if [ $start = three ]; then
            (umask 077 && {
                echo 'om-principals v1'
                for i in 1 2 3; do printf 'owner p%s %064d\n' $i $i; done
            } > "$d/a4/who")
        fi
    }
    reset
    cp "$d/a4/who" "$work/old" 2>/dev/null || echo 'om-principals v1' > "$work/old"
    strace -f -qq -o "$work/calls" "$probe" issue "$d/a4/who" "$d/a4/token"
    runs=0 kept=0 added=0 other=0 beside=0 orphan=0
    while read -r count call; do
        for n in $(seq "$count"); do
            reset
            # The braces take the shell's own word that the child was killed.
            { strace -f -qq -o /dev/null -e trace="$call" \
                -e inject="$call":signal=SIGKILL:when="$n" \
                "$probe" issue "$d/a4/who" "$d/a4/token" || true; } 2>/dev/null
            runs=$((runs + 1))
            [ -e "$d/a4/who.new" ] && beside=$((beside + 1))
            if { [ $start = absent ] && [ ! -e "$d/a4/who" ]; } ||
                { [ $start = three ] && cmp -s "$d/a4/who" "$work/old"; }; then
                kept=$((kept + 1))
                [ -e "$d/a4/token" ] && orphan=$((orphan + 1))
            elif [ -e "$d/a4/token" ] && digest=$(printf 'om-edge-credential-v1%s' \
                "$(cat "$d/a4/token")" | sha256sum | cut -d' ' -f1) &&
                cmp -s "$d/a4/who" <(cat "$work/old"; echo "viewer added $digest"); then
                added=$((added + 1))
            else
                other=$((other + 1))
                echo "OTHER STATE: start=$start $call #$n"
            fi
        done
    done < <(sed -E 's/^[0-9]+ +//' "$work/calls" | grep -oE '^[a-z0-9_]+\(' |
        tr -d '(' | sort | uniq -c)
    echo "file $start: $runs kills; old $kept, new $added, other $other;" \
        "FILE.new left $beside, token with no line $orphan"
done

echo "== A5 (log on $(df --output=fstype "$d" | tail -1))"
nproc
"$probe" time "$d/a5.log"
