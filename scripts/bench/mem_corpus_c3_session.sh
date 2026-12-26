#!/usr/bin/env bash
# Provenance: written in this repository for PR-MEM-2D's corpus c3, 2026-12-21, after
# scripts/bench/mem_corpus_record.sh. Records ONE work session: om-loop -> om-server relay ->
# a hosted API. The agent reads the pinned workspace export with the code tools and works in
# a writable clone of the same commit with a real shell: /c3 is an overlay (lower = the base
# made by mem_corpus_c3_setup.sh: repo, prebuilt target, home; upper = SESSION_DIR/upper), in
# a mount namespace of its own, so every session sees the same paths and starts from the same
# tree, and its own /tmp. Afterwards the working tree's diff is written to SESSION_DIR/diff.patch and checked
# (cargo check, test, clippy, fmt on the session's crate) into SESSION_DIR/verify.txt; the
# checks do not decide whether the session is kept.
#
# Confinement: om-loop and its shell run as `rlrun` with PATH only, in mount, process and
# network namespaces of their own. The network holds a loopback and nothing else (tests that
# open local sockets run; no address outside is reachable, this machine's loopback included);
# the relay is reached through scripts/bench/mem_corpus_c3_bridge.py, which carries the
# session's 127.0.0.1:PORT to the relay over a unix socket. The session sees its own folder
# as /c3s, the read-only workspace at its own path, and empty directories where the base, the
# other sessions' folders, this checkout and everything else under /srv, /home, /mnt, /root,
# /run and /media are; focus.txt (which names a dedupe task's files) is readable by root only. The checks
# after the loop run in a sandbox of the same kind with no bridge. Run by the recorder
# (mem_corpus_c3_record.sh), which holds the guards of a corpus; on its own this script
# records a pilot.
#
# Usage: mem_corpus_c3_session.sh SESSION_DIR PORT UPSTREAM_URL MODEL_ID WORKSPACE COMMIT
#   SESSION_DIR holds task.txt, turns.txt and focus.txt (mem_corpus_c3_gen.py), and may hold
#   flags.txt, one line of further om-loop flags. A focus.txt of several lines is a session of as
#   many tasks one after the other (gov2_prepare.py --long): the limits are that many times c3's,
#   every crate named is checked, and every task measured.
set -euo pipefail
dir="$(cd "$1" && pwd)"; port="$2"; url="$3"; model="$4"; ws="$5"; commit="$6"
root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
# The two binaries are copies made once (by the recorder, or by hand for a pilot), so a rebuild
# of this checkout during a recording changes nothing; their hashes go into RUN.txt.
server=/opt/c3tool/bin/om-server; loop=/opt/c3tool/bin/om-loop
[ -x "$server" ] && [ -x "$loop" ] || { echo "install -m 755 target/release/om-server target/release/om-loop /opt/c3tool/bin/ first (the recorder does)" >&2; exit 2; }
base="${C3_BASE:-/srv/c3/base}"; ns=/opt/c3tool/bin/c3ns
window="${MEM_WINDOW:-131072}"; wall="${C3_WALL:-2400}"; tokens="${C3_TOKENS:-6000000}"
rec="$dir/record"; run="$dir/run"
for f in task.txt turns.txt focus.txt; do [ -f "$dir/$f" ] || { echo "missing $f in $dir" >&2; exit 2; }; done
# A recorded session is never recorded over (the recorder moves a failed first attempt away).
[ ! -e "$dir/RUN.txt" ] || { echo "$dir is already recorded" >&2; exit 2; }
tasks=$(grep -c . "$dir/focus.txt"); wall=$((wall * tasks)); tokens=$((tokens * tasks)); calls=$((160 * tasks))
crates="$(awk '!seen[$2]++ { print $2 }' "$dir/focus.txt" | tr '\n' ' ')"
rm -rf "$rec" "$run" "$run.report" "$dir/scratch" "$dir/out" "$dir/upper" "$dir/ovwork" "$dir/tmp" "$dir/diff.patch" "$dir/verify.txt" "$dir/verify.log"
install -d -o rlrun -g rlrun "$dir/scratch" "$dir/out" "$dir/upper" "$dir/ovwork"
install -d -m 1777 "$dir/tmp"
chown root:root "$dir/focus.txt"; chmod 600 "$dir/focus.txt"; chmod 644 "$dir/task.txt" "$dir/turns.txt"
# Flags this session's om-loop gets beside the corpus's (scripts/bench/gov2_prepare.py), readable by root only.
extra=()
if [ -f "$dir/flags.txt" ]; then chown root:root "$dir/flags.txt"; chmod 600 "$dir/flags.txt"; read -r -a extra < "$dir/flags.txt"; fi
# What the session must not see: the base it is overlaid on, every other session, this checkout.
masks="$(dirname "$base") $(dirname "$(dirname "$dir")") $root"
for m in $masks; do case "$ws/" in "$m"/*) echo "the workspace $ws is under the hidden $m" >&2; exit 2;; esac; done
export C3_MASK="$masks" C3_WS="$ws"
grep -q 'unshare -m -n -p -i' "$ns" && grep -q C3_WS "$ns" && [ -x /opt/c3tool/bin/c3bridge ] || { echo "c3ns is older than the private network: run mem_corpus_c3_setup.sh" >&2; exit 2; }
case "$url" in
  *nvidia*) export RL_KEY_PLACEHOLDER='nvapi-placeholder-not-a-key';;
  *) export RL_KEY_PLACEHOLDER='placeholder-not-a-key';;
esac
# No token on the relay, which must be said: the key here is a placeholder, and the session reaches
# nothing but this port.
"$server" relay --listen "127.0.0.1:$port" --edge-threads 2 --unauthenticated-listen --upstream-url "$url" \
  --upstream-model "$model" --context-window "$window" --run-dir "$rec" \
  --api-key-env RL_KEY_PLACEHOLDER --timeout-seconds 400 2> "$dir/relay.err" &
relay_pid=$!
trap 'kill -TERM $relay_pid 2>/dev/null || true' EXIT
for _ in $(seq 1 100); do grep -q 'listening on ' "$dir/relay.err" && break; sleep 0.1; done
grep -q 'listening on ' "$dir/relay.err" || { cat "$dir/relay.err" >&2; exit 1; }
# The session's only door: its loopback port to the relay, through a unix socket.
rm -f "$dir/bridge.sock"
/opt/c3tool/bin/c3bridge out "$dir/bridge.sock" "$port" & bridge_pid=$!
trap 'kill -TERM $relay_pid $bridge_pid 2>/dev/null || true' EXIT
for _ in $(seq 1 50); do [ -S "$dir/bridge.sock" ] && break; sleep 0.1; done
[ -S "$dir/bridge.sock" ] || { echo "the bridge did not start" >&2; exit 1; }
# The shell's own jail (om-loop's default since the corpus) is widened to the clone and the toolchain;
# the run's folder, where the loop keeps its record, stays closed to it.
start=$(date -u +%FT%TZ)
set +e
C3_PORT="$port" "$ns" "$base" "$dir" sh -c 'cd /c3s/scratch && exec "$@"' sh \
    "$loop" --endpoint "http://127.0.0.1:$port" --model "$model" --out /c3s/out/run \
    --token-ceiling "$tokens" --max-turns "$calls" --max-tool-calls "$calls" --wall-seconds "$wall" \
    --model-call-seconds 300 --shell-seconds 600 --max-output-tokens 32768 --hooks \
    --workspace "$ws" --workspace-commit "$commit" --code \
    --shell-write /c3 --shell-read /opt/c3tool "${extra[@]}" --turns /c3s/turns.txt /c3s/task.txt > "$dir/loop.out" 2>&1 9>&-
rc=$?
end=$(date -u +%FT%TZ)
kill -TERM $relay_pid $bridge_pid; wait $relay_pid
trap - EXIT; rm -f "$dir/bridge.sock"
# The diff and the checks, in the same overlay, as the same user.
"$ns" "$base" "$dir" sh -c '
  cd /c3/repo || exit 9; C=/opt/c3tool/bin/cargo; out="$1"; shift
  git add -N . 2>/dev/null; git diff > "$out/diff.patch"
  { echo "diff_files $(git diff --name-only | wc -l) insertions_deletions $(git diff --shortstat | tr -s " ")"
    for crate in "$@"; do for step in "check -p $crate --all-targets" "test -p $crate" "clippy -p $crate --all-targets -- -D warnings" "fmt -p $crate -- --check"; do
      if timeout 1500 $C $step > "$out/verify.log.tmp" 2>&1; then echo "PASS cargo $step"; else echo "FAIL cargo $step"; fi
      { echo "== cargo $step"; tail -40 "$out/verify.log.tmp"; } >> "$out/verify.log"
    done; done; rm -f "$out/verify.log.tmp"; } > "$out/verify.txt"' sh /c3s/scratch $crates 9>&-
vrc=$?
set -e
mv "$dir/scratch/diff.patch" "$dir/scratch/verify.txt" "$dir/scratch/verify.log" "$dir/" 2>/dev/null || true
# What the task asked for, read from the working tree (pin files overlaid by the session's).
while read -r family crate fn rest; do
tree="$dir/tree.tmp"; rm -rf "$tree"; mkdir -p "$tree"
if [ "$family" = split ]; then files="${rest%% *}"; else files="$rest"; fi
args=""
for f in $files; do
  mkdir -p "$tree/$(dirname "$f")"
  if [ -e "$dir/upper/repo/$f" ] && [ ! -c "$dir/upper/repo/$f" ]; then cp "$dir/upper/repo/$f" "$tree/$f";
  elif [ ! -e "$dir/upper/repo/$f" ]; then cp "$base/repo/$f" "$tree/$f"; fi
  args="$args $tree/$f"
done
python3 "$root/scripts/bench/mem_corpus_c3_gen.py" --measure "$family" "$fn" $args >> "$dir/verify.txt" || echo "measure failed" >> "$dir/verify.txt"
rm -rf "$tree"
done < "$dir/focus.txt"
rm -rf "$dir/upper/target" "$dir/ovwork" "$dir/tmp"
mv "$dir/out/run" "$run"; [ ! -d "$dir/out/run.report" ] || mv "$dir/out/run.report" "$run.report"; rmdir "$dir/out" 2>/dev/null || true
{
  echo "session $(basename "$dir") model=$model window=$window workspace_commit=$commit"
  echo "limits token_ceiling=$tokens max_turns=$calls max_tool_calls=$calls wall_seconds=$wall model_call_seconds=300 shell_seconds=600 max_output_tokens=32768"
  echo "focus $(paste -sd";" "$dir/focus.txt")"
  [ -z "${extra[*]}" ] || echo "flags ${extra[*]}"
  echo "commit $(git -C "$root" rev-parse --short HEAD) om-loop sha256 $(sha256sum "$loop" | cut -c1-16) om-server sha256 $(sha256sum "$server" | cut -c1-16)"
  echo "start $start end $end om-loop exit $rc verify exit $vrc"
} > "$dir/RUN.txt"
cat "$dir/RUN.txt" "$dir/verify.txt"
