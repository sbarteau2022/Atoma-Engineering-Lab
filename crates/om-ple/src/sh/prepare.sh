# Makes one agent's workspace: a folder that mirrors the root and holds a real
# copy of the working directory, so that nothing done in it reaches the real
# one.
#
# Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
#
# Run by `crate::workspace::prepare` as: bash -c THIS prepare
#   ROOT WORKDIR UID FROM LIMIT KEEP OWNED... -- READ...
# UID   who the workspace belongs to; empty leaves it to the container's user
# FROM  the workspace the OWNED files come from; empty for the real folder
# LIMIT the most bytes of a file, and of a linked folder, that is copied
# KEEP  yes keeps what is in the scratch folder of ROOT
# Prints one line for each thing left out.
set -eu
root=$1 work=$2 uid=$3 from=$4 limit=$5 keep=$6
shift 6
owned=() reads=()
while [ "$1" != -- ]; do owned+=("$1"); shift; done
shift
reads=("$@")
new=$root.new
rm -rf "$new"
mkdir -p "$new$work" "$new/scratch"

# Copies the real path $1 to its place, with links as links.
copy() {
  (
    cd /
    skip=(-path ./tmp/packets -prune -o)
    find ".$1" "${skip[@]}" -type d -print0 | (cd "$new" && xargs -0r mkdir -p --)
    find ".$1" "${skip[@]}" -type f -size +"$2"c -printf 'left out, too large: /%p\n' | sed 's|/\./|/|'
    find ".$1" "${skip[@]}" \( -type l -o -type f ! -size +"$2"c \) -print0 |
      xargs -0r cp -dp --parents --reflink=auto -t "$new" --
  )
}

# A working directory that is the root itself is not copied, only what is named.
[ "$work" = / ] || copy "$work" "$limit"
for path in ${reads[@]+"${reads[@]}"}; do
  [ -e "$path" ] || { echo "the input $path does not exist"; exit 3; }
  copy "$path" 1000000000000
done
for path in ${owned[@]+"${owned[@]}"}; do
  mkdir -p "$(dirname "$new$path")"
  if [ -n "$from" ]; then
    rm -rf "$new$path"
    if [ -e "$from$path" ]; then cp -a "$from$path" "$new$path"; fi
  elif [ "$work" = / ] && [ -e "$path" ]; then
    copy "$path" "$limit"
  fi
done

# No link may lead out of the workspace: one into the working directory is
# pointed at the copy, and any other is replaced by what it points at.
find "$new" -type l -print0 | while IFS= read -r -d '' link; do
  to=$(readlink -m -- "${link#"$new"}")
  rm -f -- "$link"
  case "$to/" in
    "${work%/}"/*) if [ "$work" != / ] && [ -e "$new$to" ]; then ln -s -- "$root$to" "$link"; continue; fi ;;
  esac
  if [ -f "$to" ] && [ "$(stat -Lc %s -- "$to")" -le "$limit" ]; then
    cp -pL -- "$to" "$link"
  elif [ -d "$to" ] && [ "$(du -sbL -- "$to" 2>/dev/null | cut -f1)" -le "$limit" ]; then
    cp -aL -- "$to" "$link" 2>/dev/null || true
  else
    echo "left out, a link to $to: ${link#"$new"}"
  fi
done

if [ "$keep" = yes ] && [ -d "$root/scratch" ]; then
  rm -rf "$new/scratch"
  cp -a "$root/scratch" "$new/scratch"
fi
rm -rf "$root"
if [ -n "$uid" ]; then
  chown -hR "$uid:$uid" "$new"
  chmod 700 "$new"
fi
mv "$new" "$root"
