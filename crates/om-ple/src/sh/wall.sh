# Whether the user UID can be used as a wall: it can work in a folder of its
# own, and can write nothing of the real one.
#
# Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
#
# Run by `crate::workspace::wall` as: bash -c THIS wall WORKDIR UID
# Prints "walled", or "open: " and why not.
work=$1 uid=$2
no() { echo "open: $1"; exit 0; }
[ "$(id -u)" = 0 ] || no "the container does not run as root"
command -v setpriv >/dev/null || no "the container has no setpriv"
as() { setpriv --reuid "$uid" --regid "$uid" --clear-groups --no-new-privs "$@"; }
own=/tmp/packets/.wall-$uid
mkdir -p "$own" && chown "$uid:$uid" "$own" && chmod 700 "$own"
trap 'rm -rf "$own"' EXIT
as bash -c 'echo x > "$1/x" && cat "$1/x"' probe "$own" >/dev/null 2>&1 ||
  no "another user cannot work in a folder of its own"
# Where the container has no umask, what root wrote is open to every user. It
# is root's, so root alone needs to write it.
find "$work" -path /tmp/packets -prune -o ! -type l -uid 0 -perm /022 -exec chmod go-w {} + 2>/dev/null
found=$(as find "$work" -path /tmp/packets -prune -o ! -type l -writable -print -quit 2>/dev/null)
[ -z "$found" ] || no "any user may write $found"
# Programs only root can reach would fail a check for the wrong reason.
IFS=:
for dir in $PATH; do
  if [ -d "$dir" ]; then as test -x "$dir" || no "only root can reach the programs in $dir"; fi
done
if python3 -c '' 2>/dev/null; then
  as env HOME="$own" python3 -c '' 2>/dev/null || no "only root can run python3"
fi
echo walled
