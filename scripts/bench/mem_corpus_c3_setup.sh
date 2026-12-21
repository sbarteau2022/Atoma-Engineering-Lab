#!/usr/bin/env bash
# Provenance: written in this repository for PR-MEM-2D's corpus c3, 2026-12-21.
# Makes what scripts/bench/mem_corpus_c3_session.sh needs, as root, once per machine:
#   /opt/c3tool   a copy of the Rust toolchain and cargo registry the unprivileged user can
#                 read, bin/cargo (offline, target in the session overlay), bin/c3ns (runs
#                 a command as rlrun with /c3 = the base, or as a session: an overlay of it, a
#                 private /tmp, process table and network with only a loopback, the base and the other
#                 sessions hidden) and bin/c3bridge;
#   BASE          repo/ (a clone at PIN, branch c3-work), target/ (the workspace's tests and
#                 clippy prebuilt, so a session rebuilds only what it edits), home/;
#   WORKSPACE     the read-only export of PIN the code tools read.
# The user rlrun is relay_live.sh's. A session needs no firewall rule: it runs in a network
# namespace of its own (see c3ns below), which the recorder tries before it starts.
#
# Usage: mem_corpus_c3_setup.sh PIN [BASE=/srv/c3/base] [WORKSPACE=/srv/c3ws]
set -euo pipefail
pin="$1"; base="${2:-/srv/c3/base}"; ws="${3:-/srv/c3ws}"
root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
id rlrun >/dev/null
tc="$(rustup show active-toolchain | cut -d' ' -f1)"
mkdir -p /opt/c3tool/bin /c3 /c3s /c3w
[ -d /opt/c3tool/rustup ] || cp -a "${RUSTUP_HOME:-$HOME/.rustup}" /opt/c3tool/rustup
[ -d /opt/c3tool/cargo ] || cp -a "${CARGO_HOME:-$HOME/.cargo}" /opt/c3tool/cargo
cat > /opt/c3tool/bin/cargo <<WRAP
#!/bin/sh
# cargo for the agent's shell (which has PATH only): offline, pinned toolchain, target in the session overlay.
export RUSTUP_HOME=/opt/c3tool/rustup CARGO_HOME=/opt/c3tool/cargo RUSTUP_TOOLCHAIN=$tc
export CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=/c3/target HOME=/c3/home
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
export PATH=/opt/c3tool/cargo/bin:/usr/bin:/bin:/usr/local/bin
exec /opt/c3tool/cargo/bin/cargo "\$@"
WRAP
cat > /opt/c3tool/bin/c3ns <<'WRAP'
#!/bin/sh
# c3ns LOWER - CMD...          run CMD as rlrun with /c3 = LOWER (bind): the base build.
# c3ns LOWER SESSION CMD...    a session, in mount, network and process namespaces of its own:
#   /c3 = an overlay of LOWER under SESSION/upper; SESSION/tmp as /tmp; SESSION as /c3s; an
#   empty directory over each path in C3_MASK (the base, the other sessions, this checkout)
#   and over /dev/shm, /dev/mqueue, /var/tmp, /run, /var/lib/php/sessions, /mnt, /home, /root
#   /media and /srv (every place outside /c3, /c3s and /tmp that the session could write or
#   that holds the project's files; the read-only workspace C3_WS is put back at its own
#   path); its own IPC namespace;
#   a loopback and no other network. With C3_PORT set, 127.0.0.1:C3_PORT inside is carried
#   to the unix socket /c3s/bridge.sock (the relay's door).
lower="$1"; upper="$2"; shift 2
if [ "$upper" = "-" ]; then
  exec unshare -m sh -c 'mount --bind "$1" /c3; shift
    exec env -i PATH=/usr/local/bin:/usr/bin:/bin setpriv --reuid=rlrun --regid=rlrun --clear-groups "$@"' sh "$lower" "$@"
fi
exec unshare -m -n -p -i -f --mount-proc sh -c '
  lower="$1"; upper="$2"; shift 2
  mount -t overlay overlay -o "lowerdir=$lower,upperdir=$upper/upper,workdir=$upper/ovwork" /c3 || exit 97
  mount --bind "$upper/tmp" /tmp || exit 97
  mount --bind "$upper" /c3s || exit 97
  for m in $C3_MASK; do [ -d "$m" ] || continue; mount -t tmpfs -o mode=0555,size=1m none "$m" || exit 97; done
  if [ -n "$C3_WS" ]; then mount --bind "$C3_WS" /c3w || exit 97; fi
  for m in /dev/shm /var/tmp; do [ -d "$m" ] || continue; mount -t tmpfs -o mode=1777,size=64m none "$m" || exit 97; done
  for m in /dev/mqueue /run /var/lib/php/sessions /mnt /home /root /media /srv; do [ -d "$m" ] || continue; mount -t tmpfs -o mode=0555,size=1m none "$m" || exit 97; done
  if [ -n "$C3_WS" ]; then mkdir -p "$C3_WS" && mount --bind /c3w "$C3_WS" && umount /c3w || exit 97; fi
  /opt/c3tool/bin/c3bridge up || exit 97
  if [ -n "$C3_PORT" ]; then
    /opt/c3tool/bin/c3bridge in "$C3_PORT" /c3s/bridge.sock &
    n=0; until /opt/c3tool/bin/c3bridge probe "$C3_PORT"; do n=$((n+1)); [ $n -gt 100 ] && exit 97; sleep 0.1; done
  fi
  env -i PATH=/usr/local/bin:/usr/bin:/bin setpriv --reuid=rlrun --regid=rlrun --clear-groups "$@"' sh "$lower" "$upper" "$@"
WRAP
install -m 755 "$root/scripts/bench/mem_corpus_c3_bridge.py" /opt/c3tool/bin/c3bridge
chmod 755 /opt/c3tool/bin/cargo /opt/c3tool/bin/c3ns
rm -rf "$base" "$ws"; mkdir -p "$base/home" "$ws"
git clone -q --no-hardlinks "$root" "$base/repo"
git -C "$base/repo" checkout -q -b c3-work "$pin"
# The clone holds the pin's history and nothing later: no remote, no other ref, no object
# past the pin (the lab's later commits hold the corpus generator and the freeze).
G="git -C $base/repo -c gc.auto=0"
$G remote remove origin
$G for-each-ref --format='%(refname)' | grep -vx refs/heads/c3-work | while read -r ref; do $G update-ref -d "$ref"; done
rm -f "$base/repo/.git/FETCH_HEAD" "$base/repo/.git/ORIG_HEAD"
$G reflog expire --expire=now --all
$G gc -q --prune=now
# Amendment 1: no author's address reaches a session's transcript through git log, show or
# blame (one session of the first recording printed the pin's author line).
$G log --format='%ae%n%ce' | LC_ALL=C sort -u | awk '{ print "Lab Author <author@lab.invalid> <" $0 ">" }' > /opt/c3tool/c3-mailmap
$G config mailmap.file /opt/c3tool/c3-mailmap
[ "$($G for-each-ref | wc -l)" = 1 ] && [ "$($G rev-list --all --count)" = "$(git -C "$root" rev-list --count "$pin")" ] || { echo "the base clone holds more than the pin's history" >&2; exit 2; }
( cd "$base/repo" && CARGO_HOME=/opt/c3tool/cargo RUSTUP_HOME=/opt/c3tool/rustup /opt/c3tool/cargo/bin/cargo fetch --locked )
chmod -R a+rX /opt/c3tool
chown -R rlrun:rlrun "$base"
git -C "$root" archive "$pin" | tar -x -C "$ws"
/opt/c3tool/bin/c3ns "$base" - sh -c 'cd /c3/repo && C=/opt/c3tool/bin/cargo &&
  $C test --workspace --no-run && $C clippy --workspace --all-targets -- -D warnings && $C fmt --all -- --check &&
  test -z "$(git status --porcelain)"'
echo "c3 base ready: $base at $pin, toolchain $tc, workspace $ws"
