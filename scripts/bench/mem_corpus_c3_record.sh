#!/usr/bin/env bash
# Provenance: written in this repository for PR-MEM-2D's corpus c3, 2026-12-21, after
# scripts/bench/mem_corpus_c2_record.sh. Records every session under OUT_DIR/sessions with
# scripts/bench/mem_corpus_c3_session.sh, JOBS at a time, each on its own relay port. A
# session whose om-loop did not exit 0 is recorded once more (the first attempt is kept as
# failed-NAME-attempt1); one that fails twice is listed in OUT_DIR/excluded.txt, which
# `om-reuse mem2d --excluded` reads. The corpus is recorded ONCE: the script refuses to start
# where a recording exists, and where the freeze commit in sessions.txt is not the one
# preregistrations.freeze records for PR-MEM-2D.
#
# An interrupted recording (the recorder was killed; OUT_DIR survives): run again with
# C3_RESUME=1. Sessions with a RUN.txt are kept as they are, those in excluded.txt stay out,
# a session whose first attempt failed gets its second, and a session the interruption cut
# (no RUN.txt) is recorded from the start: the cut is not an attempt. If OUT_DIR itself is
# lost before the pack commit, nothing of the corpus exists: it is generated again from the
# same freeze commit (the same tasks) and recorded afresh, and the loss is written down.
#
# Amendment 1 (2026-12-21, ONE_MIND.md after the block): a loop whose outcome is ModelFailed
# of a kind that is the upstream's or the route's (RateLimited, ServerError, Connection,
# TimedOut, Auth) was stopped by the upstream, not by the session (om-loop exits 0 on it, so
# the first recording counted 85 sessions cut by the daily allowance as recorded). It is an
# outage whatever the exit code: what it left is set aside as outage-NAME-TIME, every slot stops, and C3_RESUME=1
# records the session from its start. A resume also takes a recording whose DONE was written
# over such sessions: DONE is withdrawn and the fact written to INTERRUPTED.txt.
#
# A rehearsal of the recorder itself: C3_REHEARSAL=1 records a listing that is NOT the corpus
# family (pilot tasks), with every other guard and the same code; it refuses a corpus listing.
#
# Pairs (packet GOV-ACT, scripts/bench/gov2_record.sh): with C3_REHEARSAL=1 and C3_PAIRS=1 the sessions go
# two by two in their order, the two of a pair one after the other in one slot. Whatever its exit code, a
# session that ended is counted and never recorded again; one the upstream stopped three times is left out.
#
# Usage: mem_corpus_c3_record.sh OUT_DIR UPSTREAM_URL MODEL_ID WORKSPACE COMMIT [JOBS]
set -euo pipefail
out="$1"; url="$2"; model="$3"; ws="$4"; commit="$5"; jobs="${6:-3}"
case "$out$ws" in *[[:space:]]*) echo "no spaces in OUT_DIR or WORKSPACE" >&2; exit 2;; esac
rehearsal="${C3_REHEARSAL:-}"; resume="${C3_RESUME:-}"; pairs="${C3_PAIRS:-}"
[ -z "$pairs" ] || [ -n "$rehearsal" ] || { echo "C3_PAIRS is not for the corpus" >&2; exit 2; }
here="$(cd "$(dirname "$0")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
if [ -n "$rehearsal" ]; then
  head -1 "$out/sessions.txt" | grep -q "^# corpus-c3: family corpus, " && { echo "a rehearsal does not record the corpus family" >&2; exit 2; }
else
  frozen="$(awk '$1 == "PR-MEM-2D" { c = $3 } END { print c }' "$root/preregistrations.freeze")"
  [ -n "$frozen" ] || { echo "PR-MEM-2D is not frozen" >&2; exit 2; }
  head -1 "$out/sessions.txt" | grep -q "^# corpus-c3: .*freeze $frozen\$" || { echo "sessions.txt was not drawn from the freeze commit $frozen" >&2; exit 2; }
  head -1 "$out/sessions.txt" | grep -q "^# corpus-c3: family corpus, " || { echo "sessions.txt is not the corpus family" >&2; exit 2; }
  [ "$(ls "$out/sessions" | grep -cE '^s[0-9]+$')" = 96 ] || { echo "the corpus is 96 sessions" >&2; exit 2; }
fi
pin="$(sed -n 's/^PIN = "\([0-9a-f]*\)"$/\1/p' "$here/mem_corpus_c3_gen.py")"
[ "$commit" = "$pin" ] || { echo "COMMIT is not the generator's pin $pin" >&2; exit 2; }
# The session limits are the block's: none is taken from the environment here.
[ -z "${C3_WALL:-}${C3_TOKENS:-}${MEM_WINDOW:-}" ] || { echo "unset C3_WALL, C3_TOKENS and MEM_WINDOW: the corpus is recorded at the block's limits" >&2; exit 2; }
# One recorder at a time on OUT_DIR: the lock is held by this script and every slot it starts,
# so a killed recorder whose slots still live (between sessions too) keeps a resume out.
exec 9> "$out/.lock"; flock -n 9 || { echo "another recorder, or a slot of a killed one, still holds $out" >&2; exit 2; }
if pgrep -f 'mem_corpus_c3_session\.sh|/opt/c3tool/bin/om-loop' >/dev/null; then echo "a session is still running: wait for it or stop it first" >&2; exit 2; fi
if [ -z "$rehearsal" ]; then
  # What records the corpus is what the freeze commit holds.
  for f in gen.py session.sh bridge.py pack.sh; do
    git -C "$root" cat-file -e "$frozen:scripts/bench/mem_corpus_c3_$f" 2>/dev/null || { echo "scripts/bench/mem_corpus_c3_$f is not in the freeze commit $frozen" >&2; exit 2; }
  done
  git -C "$root" diff --quiet "$frozen" -- scripts/bench/mem_corpus_c3_pack.sh scripts/bench/mem_corpus_c3_gen.py scripts/bench/mem_corpus_c3_session.sh scripts/bench/mem_corpus_c3_bridge.py crates/om-harness-model crates/om-server || { echo "the c3 scripts or the loop's and relay's sources differ from the freeze commit $frozen" >&2; exit 2; }
  # Amendment 1 changed this script and the setup script: they are a commit's, named on a resume.
  git -C "$root" diff --quiet HEAD -- scripts/bench/mem_corpus_c3_record.sh scripts/bench/mem_corpus_c3_setup.sh || { echo "the recorder or the setup script has uncommitted changes" >&2; exit 2; }
fi
limited() { grep -m1 '^outcome: ' "$1/loop.out" 2>/dev/null | grep -qE '^outcome: ModelFailed\((RateLimited|ServerError|Connection|TimedOut|Auth)\)$'; }
if [ -n "$resume" ]; then
  [ -e "$out/excluded.txt" ] || { echo "C3_RESUME is for a recording that started and did not finish" >&2; exit 2; }
  nl=0; for d in "$out"/sessions/s[0-9]*/; do if limited "$d"; then nl=$((nl + 1)); fi; done
  [ ! -e "$out/DONE" ] || [ "$nl" -gt 0 ] || { echo "C3_RESUME is for a recording that started and did not finish" >&2; exit 2; }
elif [ -e "$out/excluded.txt" ] || ls "$out"/sessions/*/RUN.txt >/dev/null 2>&1 || ls -d "$out"/failed-* >/dev/null 2>&1; then
  echo "corpus c3 is recorded once: $out already holds a recording" >&2; exit 2
fi
# Preflight: the one recording is not spent on a setup fault.
# om-loop compiles its own report at close and needs om-report beside it (packet AGG-1); without it every session exits 4.
for b in om-server om-loop om-report; do [ -x "$root/target/release/$b" ] || { echo "build $b (release) first" >&2; exit 2; }; done
help="$("$root/target/release/om-loop" --help 2>&1 || true)"; case "$help" in *--shell-seconds*) ;; *) false;; esac || { echo "om-loop is older than --shell-seconds" >&2; exit 2; }
[ -d "$ws" ] || { echo "workspace $ws is missing" >&2; exit 2; }
case "$ws" in /srv/*/*) echo "WORKSPACE must be /srv/NAME" >&2; exit 2;; /srv/?*) ;; *) echo "WORKSPACE must be /srv/NAME" >&2; exit 2;; esac
# The workspace is the commit's export: the same paths, each file's blob id the tree's.
git -C "$root" ls-tree -r "$commit" | awk -F'\t' '{ split($1, a, " "); print a[3] "\t" $2 }' | LC_ALL=C sort -k2 > "$out/.tree.want"
( cd "$ws" && find . \( -type f -o -type l \) | sed 's|^\./||' | LC_ALL=C sort > "$out/.tree.paths" && git --git-dir="$root/.git" hash-object --no-filters --stdin-paths < "$out/.tree.paths" | paste - "$out/.tree.paths" | LC_ALL=C sort -k2 > "$out/.tree.got" )
cmp -s "$out/.tree.want" "$out/.tree.got" || { echo "workspace $ws is not an export of $commit" >&2; exit 2; }
rm -f "$out/.tree.want" "$out/.tree.got" "$out/.tree.paths"
grep -q 'unshare -m -n -p -i -f --mount-proc' /opt/c3tool/bin/c3ns && grep -q C3_WS /opt/c3tool/bin/c3ns && [ -d /c3w ] && [ -x /opt/c3tool/bin/c3bridge ] && [ -d /c3s ] || { echo "c3ns is older than the session sandbox: run mem_corpus_c3_setup.sh" >&2; exit 2; }
# The binaries every session runs: copied once (not again on a resume), hashes in each RUN.txt.
if [ -n "$resume" ]; then
  sha256sum -c --quiet "$out/BINARIES" || { echo "an installed om-loop, om-server or om-report is not the one this recording started with" >&2; exit 2; }
else
  install -m 755 "$root"/target/release/om-{loop,server,report} /opt/c3tool/bin/
  sha256sum /opt/c3tool/bin/om-{loop,server,report} > "$out/BINARIES"
fi
for p in 18079 $(seq 18080 $((18079 + jobs))) $(seq 18090 $((18089 + jobs))); do
  ! python3 -c 'import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", int(sys.argv[1])))' "$p" 2>/dev/null && { echo "port $p is in use" >&2; exit 2; }
done
case "$out" in /srv/*|/var/*) ;; *) echo "OUT_DIR must be outside this checkout and /tmp (under /srv or /var)" >&2; exit 2;; esac
chmod 600 "$out/sessions.txt" "$out/split.txt"
base="${C3_BASE:-/srv/c3/base}"
[ "$(git -C "$base/repo" -c safe.directory='*' rev-parse HEAD)" = "$commit" ] || { echo "the base clone is not at $commit" >&2; exit 2; }
[ -x /opt/c3tool/bin/cargo ] && [ -d "$base/target" ] || { echo "run mem_corpus_c3_setup.sh first" >&2; exit 2; }
[ -z "$(git -C "$base/repo" -c safe.directory='*' status --porcelain)" ] || { echo "the base clone's tree is not the pin's" >&2; exit 2; }
# The session's clone holds the pin's history and nothing later (the lab's later commits hold
# the generator and the freeze, from which every task could be derived).
[ "$(git -C "$base/repo" -c safe.directory='*' for-each-ref | wc -l)" = 1 ] && [ "$(git -C "$base/repo" -c safe.directory='*' rev-list --all --count)" = "$(git -C "$root" rev-list --count "$commit")" ] && [ -z "$(git -C "$base/repo" -c safe.directory='*' remote)" ] || { echo "the base clone holds more than the pin's history: run mem_corpus_c3_setup.sh" >&2; exit 2; }
# The sandbox itself, tried once: no route out, the host's loopback unreachable, a local socket
# works, the base, the other sessions and this checkout are not there, no other process is seen.
mkdir -p "$out/sessions/preflight/upper" "$out/sessions/preflight/ovwork"; install -d -m 1777 "$out/sessions/preflight/tmp"; chown rlrun:rlrun "$out/sessions/preflight/upper" "$out/sessions/preflight/ovwork"
C3_WS="$ws" C3_MASK="$(dirname "$base") $out $root" /opt/c3tool/bin/c3ns "$base" "$out/sessions/preflight" python3 -c '
import os, socket, subprocess, sys
def can(addr):
    try: socket.create_connection(addr, 2).close(); return True
    except OSError: return False
ls = socket.socket(); ls.bind(("127.0.0.1", 0)); ls.listen(1)
net = can(ls.getsockname()) and not can(("127.0.0.1", int(sys.argv[1]))) and not can(("1.1.1.1", 443))
hidden = all(not os.path.exists(d) or os.listdir(d) == [] for d in sys.argv[2:5])
alone = len([p for p in os.listdir("/proc") if p.isdigit()]) <= 3
hidden = hidden and all(os.listdir(d) == [] for d in ("/dev/shm", "/var/tmp", "/mnt", "/home", "/root") if os.path.isdir(d))
hidden = hidden and os.listdir("/srv") == [sys.argv[5].split("/")[2]] and os.path.exists(sys.argv[5] + "/Cargo.toml")
# Nothing outside the places of the session itself can be written by it.
w = subprocess.run("find / \\( -path /proc -o -path /sys -o -path /c3 -o -path /c3s -o -path /tmp \\) -prune -o \\( -type d -o -type f -o -type s \\) -writable -print 2>/dev/null", shell=True, capture_output=True, text=True).stdout.split()
hidden = hidden and set(w) <= {"/dev/shm", "/var/tmp"}
here = os.path.exists("/c3/repo/Cargo.toml") and os.path.isdir("/c3s/upper") and os.getuid() != 0
sys.exit(0 if net and hidden and alone and here else 1)' "$(echo "${HTTPS_PROXY:-http://127.0.0.1:1}" | sed 's/.*://; s/[^0-9].*//')" "$(dirname "$base")" "$out" "$root" "$ws" || { echo "the session sandbox is not closed as the block says" >&2; exit 2; }
rm -rf "$out/sessions/preflight"
# The upstream answers through the relay: one small call. Before the start, so a dead key or
# host spends nothing; and after every failed attempt, so an outage is not counted as the
# session's failure (see `one`).
case "$url" in *nvidia*) export RL_KEY_PLACEHOLDER='nvapi-placeholder-not-a-key';; *) export RL_KEY_PLACEHOLDER='placeholder-not-a-key';; esac
probe() {
  pport="$1"; pd="$(mktemp -d "$out/.probe.XXXXXX")"; code=000
  /opt/c3tool/bin/om-server relay --listen "127.0.0.1:$pport" --edge-threads 2 --unauthenticated-listen --upstream-url "$url" --upstream-model "$model" \
    --context-window 131072 --run-dir "$pd/rec" --api-key-env RL_KEY_PLACEHOLDER --timeout-seconds 120 2> "$pd/relay.err" & ppid=$!
  for _ in $(seq 1 100); do grep -q 'listening on ' "$pd/relay.err" && break; sleep 0.1; done
  code="$(curl -s -m 150 -o "$pd/out.json" -w '%{http_code}' -H 'content-type: application/json' \
    -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the word ok.\"}],\"max_tokens\":64}" \
    "http://127.0.0.1:$pport/v1/chat/completions" || true)"
  kill -TERM $ppid 2>/dev/null || true; wait $ppid 2>/dev/null || true
  [ "$code" = 200 ] || { tail -n 3 "$pd/relay.err"; head -c 400 "$pd/out.json" 2>/dev/null; echo; } >&2
  rm -rf "$pd"
  [ "$code" = 200 ]
}
probe 18079 || { echo "the upstream did not answer through the relay: nothing was recorded" >&2; exit 2; }
if [ -n "$resume" ]; then
  if [ -e "$out/DONE" ]; then
    echo "DONE of $(cat "$out/DONE") withdrawn $(date -u +%FT%TZ): $nl sessions were stopped by the upstream, not by themselves (Amendment 1)" >> "$out/INTERRUPTED.txt"
    rm -f "$out/DONE"
  fi
  echo "resumed $(date -u +%FT%TZ) jobs $jobs recorder $(git -C "$root" rev-parse --short HEAD) blob $(git -C "$root" rev-parse --short HEAD:scripts/bench/mem_corpus_c3_record.sh)" >> "$out/INTERRUPTED.txt"
fi
rm -f "$out/STOP"
[ -n "$resume" ] || : > "$out/excluded.txt"
aside() {
  to="$2"; k=1; while [ -e "$to" ]; do k=$((k + 1)); to="$2-$k"; done
  mkdir -p "$to"
  for x in RUN.txt loop.out relay.err record run diff.patch verify.txt verify.log; do if [ -e "$1/$x" ]; then mv "$1/$x" "$to/"; fi; done
}
one() {
  name="$1"; slot="$2"; d="$out/sessions/$name"; port=$((18080 + slot))
  [ -e "$out/STOP" ] && return 0
  if [ -n "$last" ] && [[ "$name" > "$last" ]]; then return 0; fi
  if grep -q 'om-loop exit 0 ' "$d/RUN.txt" 2>/dev/null && ! limited "$d"; then echo "kept $name"; return 0; fi
  if [ -n "$pairs" ]; then
    if [ -e "$d/RUN.txt" ] && ! limited "$d"; then echo "kept $name"; return 0; fi
    if [ "$(find "$out" -maxdepth 1 -name "outage-$name-*" | wc -l)" -ge 3 ]; then echo "BROKEN $name: the upstream stopped it three times"; return 0; fi
  fi
  if grep -qx "$name" "$out/excluded.txt"; then echo "stays excluded $name"; return 0; fi
  # Left by an earlier run that the allowance cut: set aside, recorded from the start.
  if limited "$d"; then aside "$d" "$out/outage-$name-$(date -u +%Y%m%dT%H%M%S)"; fi
  first=1; [ -d "$out/failed-$name-attempt1" ] && first=2
  for attempt in $(seq $first 2); do
    [ -e "$out/STOP" ] && return 0
    "$here/mem_corpus_c3_session.sh" "$d" "$port" "$url" "$model" "$ws" "$commit" > "$out/sessions/$name.rec$attempt.log" 2>&1 || true
    # The upstream stopped the session (allowance, 5xx, connection, timeout, key; om-loop exits 0): an outage.
    if limited "$d"; then
      aside "$d" "$out/outage-$name-$(date -u +%Y%m%dT%H%M%S)"
      echo "outage (upstream) at $name attempt $attempt $(date -u +%FT%TZ)" >> "$out/INTERRUPTED.txt"; : > "$out/STOP"
      echo "OUTAGE $name"; return 0
    fi
    if grep -q 'om-loop exit 0 ' "$d/RUN.txt" 2>/dev/null; then echo "ok $name attempt $attempt"; return 0; fi
    # A session script that stopped before it wrote RUN.txt is a fault of this machine or of
    # the sandbox, not the session's: nothing is counted, every slot stops, resume later.
    if [ ! -e "$d/RUN.txt" ]; then
      echo "local fault at $name attempt $attempt $(date -u +%FT%TZ): see sessions/$name.rec$attempt.log" >> "$out/INTERRUPTED.txt"; : > "$out/STOP"
      echo "FAULT $name"; return 0
    fi
    if [ -n "$pairs" ]; then echo "ended $name"; return 0; fi
    # A failure while the upstream does not answer is an outage, not an attempt: what it left
    # is set aside, every slot stops, and the recording is resumed (C3_RESUME=1) later.
    if ! probe $((18090 + slot)); then
      aside "$d" "$out/outage-$name-$(date -u +%Y%m%dT%H%M%S)"
      echo "outage at $name attempt $attempt $(date -u +%FT%TZ)" >> "$out/INTERRUPTED.txt"; : > "$out/STOP"
      echo "OUTAGE $name"; return 0
    fi
    if [ "$attempt" = 1 ]; then
      aside "$d" "$out/failed-$name-attempt1"
      sleep 20
    fi
  done
  echo "$name" >> "$out/excluded.txt"; echo "EXCLUDED $name"
}
# C3_LAST=sNNN records no session after that one and pauses there, for an upstream with a daily
# allowance shared with other work; the same command with a later one, or none, goes on.
last="${C3_LAST:-}"
[[ "$last" =~ ^(s[0-9]{3})?$ ]] || { echo "C3_LAST is a session's name, like s010" >&2; exit 2; }
export -f one probe limited aside; export out url model ws commit here pairs last
ls "$out/sessions" | grep -E '^s[0-9]+$' | sort | xargs -P "$jobs" -n "$([ -n "$pairs" ] && echo 2 || echo 1)" --process-slot-var=SLOT bash -c 'for s in "$@"; do one "$s" "$SLOT"; done' _
sort -o "$out/excluded.txt" "$out/excluded.txt"
if [ ! -e "$out/STOP" ] && [ -n "$last" ] && [[ "$(ls "$out/sessions" | grep -E '^s[0-9]+$' | sort | tail -1)" > "$last" ]]; then
  echo "paused after $last $(date -u +%FT%TZ)" >> "$out/INTERRUPTED.txt"; : > "$out/STOP"; echo "paused after $last"; exit 0
fi
if [ -e "$out/STOP" ]; then echo "stopped by an outage or a local fault (INTERRUPTED.txt): run again with C3_RESUME=1 when it is mended" >&2; exit 3; fi
n=$(ls "$out/sessions" | grep -cE '^s[0-9]+$'); x=$(wc -l < "$out/excluded.txt")
date -u +%FT%TZ > "$out/DONE"
echo "sessions $n recorded $((n - x)) excluded $x"
