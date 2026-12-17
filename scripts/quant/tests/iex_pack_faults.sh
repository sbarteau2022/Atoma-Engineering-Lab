#!/bin/bash
# Planted faults of the PR-IEX-1 packer: each must change the packed bytes and be named by the independent check.
# Provenance: written in this repository (2026-12-16) for PR-IEX-1's "Before the first run". Consumer: its review.
#
# Usage: iex_pack_faults.sh <checkpoint dir> <python with numpy>
#
# Two small matrices (16 and 512 rows; some faults change no byte of the first) are packed: twice as the packer is (the bytes must be equal and the check must pass), then
# once per fault. The packer's source is changed in place, one fault at a time, and put back from git.
set -u
[ $# = 2 ] || { echo "usage: iex_pack_faults.sh <checkpoint dir> <python with numpy>"; exit 2; }
ckpt=$1 py=$2
cd "$(dirname "$0")/.." || exit 2
src=iex_pack/src/main.rs
one=model.language_model.layers.0.linear_attn.in_proj_a.weight
two=model.language_model.layers.3.self_attn.k_proj.weight
git diff --quiet HEAD -- "$src" || { echo "refused: $src is changed; commit it first"; exit 2; }
work=$(mktemp -d) || exit 2
trap 'git checkout -q HEAD -- "$src"; rm -rf "$work"' EXIT
bad=0

build() { (cd iex_pack && env -u CARGO_TARGET_DIR cargo build --release --offline -q) || { echo "refused: the packer does not build"; exit 2; }; }
pack() { iex_pack/target/release/iex-pack "$ckpt" "$work/$1" --only "$one" --only "$two" > /dev/null || { echo "refused: the packer stopped"; exit 2; }; }
check() { "$py" -I -B iex_pack_check.py "$ckpt" "$work/$1" "$one" "$two" > "$work/$1.txt" 2>&1; }
same() { cmp -s "$work/a/X16.safetensors" "$work/$1/X16.safetensors" && cmp -s "$work/a/X8.safetensors" "$work/$1/X8.safetensors"; }

build; pack a; pack b
if same b && cmp -s "$work/a/pack.txt" "$work/b/pack.txt"; then echo "ok packed twice, the same bytes"; else echo "FAIL packed twice, other bytes"; exit 1; fi
if check a; then echo "ok the check passes on the packer as it is"; else echo "FAIL the check refuses the packer as it is"; cat "$work/a.txt"; exit 1; fi

# caught <fault>: the pack in $work/f against the sound one, and what the check says of it.
caught() {
    check f; rc=$?
    if ! same f && [ $rc = 1 ] && grep -q '^FAIL ' "$work/f.txt"; then
        echo "caught $1"; grep '^FAIL ' "$work/f.txt" | sed 's/^/       /'
    else
        echo "MISSED $1 (check exit $rc)"; sed 's/^/       /' "$work/f.txt"; bad=1
    fi
    rm -rf "$work/f"
}

# fault <name> <old> <new>: one change of the source, which must occur exactly once.
fault() {
    "$py" -I - "$src" "$2" "$3" <<'P' || { echo "refused: $1: the text to change is not there exactly once"; exit 2; }
import sys
p, a, b = sys.argv[1:]
s = open(p).read()
sys.exit(1) if s.count(a) != 1 else open(p, "w").write(s.replace(a, b))
P
    build; pack f; git checkout -q HEAD -- "$src"; caught "$1"
}

fault "one block's multiplier off by one (row 3, block 5)" \
    'let best = pack_row(&row, factors);' \
    'let mut best = pack_row(&row, factors); if n == 3 { best[0].mults[5] ^= 1; best[1].mults[5] ^= 1; }'
fault "one code changed (row 3, weight 77)" \
    'out[w].mults.extend(nibbles(&r.mults));' \
    'out[w].mults.extend(nibbles(&r.mults)); if n == 3 { let at = out[w].codes.len() - cols / 2 + 38; out[w].codes[at] ^= 16; }'
fault "beta searched before it is rounded to float32" \
    'block_errors(row, f64::from(beta), &mut errors);' 'block_errors(row, top / TOP * f, &mut errors);'
fault "the second scale is never tried" \
    'for (j, f) in factors.iter().enumerate() {' 'for (j, f) in factors.iter().enumerate().filter(|x| x.0 != 1) {'
fault "the multiplier 10 is never tried" 'for m in 1..MULTS {' 'for m in 1..MULTS - 1 {'
fault "signs dropped" 'if i > 0 && negative[k] {' 'if i > 0 && negative[k] && false {'

# A byte of the packed file itself.
cp -R "$work/a" "$work/f"
"$py" -I - "$work/f/X16.safetensors" <<'P'
import sys
with open(sys.argv[1], "r+b") as f:
    f.seek(-1, 2); b = f.read(1); f.seek(-1, 2); f.write(bytes([b[0] ^ 1]))
P
caught "one byte of the packed file changed"
build
if [ $bad = 0 ]; then echo "iex_pack_faults.sh: every fault caught"; else echo "iex_pack_faults.sh: FAILED"; fi
exit $bad
