#!/usr/bin/env bash
# Crates checked again after an edit inside a function's body of om-ir (V4 of evidence/crate-audit/om-ir/PREREG.txt).
# Provenance: written in this repository, 2026-12-24.
#   rebuild.sh CLONE TARGET_DIR TOOLCHAIN     CLONE is a scratch checkout: the script edits a file of it
set -euo pipefail
cd "$1"
export CARGO_TARGET_DIR=$2
file=crates/om-ir/src/digest.rs
run() { cargo "+$3" check --workspace --exclude om-mind --message-format short 2>&1 | grep -cE "^ *Checking om-" || true; }
echo "first check: $(run "$@") crates"
echo "nothing changed: $(run "$@") crates"
cp "$file" "$2.saved"
for end in "" $'\n'; do
    python3 -I - "$file" "$end" <<'P'
import re, sys
s = open(sys.argv[1]).read()
m = re.search(r"\n +fn \w+\([^)]*\)[^{;]*\{", s)
assert m, "no function"
open(sys.argv[1], "w").write(s[:m.end()] + " let _one = 1u8;" + sys.argv[2] + s[m.end():])
print("edited", m[0].strip(), "and moved the lines below" if sys.argv[2] else "on its own line")
P
    echo "  checked again: $(run "$@") crates"
    cp "$2.saved" "$file"
    echo "  and back: $(run "$@") crates"
done
