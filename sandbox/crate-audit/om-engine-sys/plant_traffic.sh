#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-24, for check S2 of the om-engine-sys crate audit.
# plant_traffic.sh WORKTREE REQUESTS [traffic.py's --hybrid-config and --tokenizer]: puts one serving fault at a time in
# a scratch worktree, builds om-server there and runs traffic.py. Prints how many answers differed under each fault.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
wt="$1"; requests="$2"; shift 2
args=("$@")
plant() {
    local name="$1" file="$2" from="$3" to="$4"
    git -C "$wt" checkout --quiet -- .
    python3 -I -B -c 'import pathlib, sys
p, a, b = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
t = p.read_text()
assert t.count(a) == 1, (a, t.count(a))
p.write_text(t.replace(a, b))' "$wt/$file" "$from" "$to"
    (cd "$wt" && cargo build --quiet --release -p om-server)
    python3 -I -B "$here/traffic.py" --server "${CARGO_TARGET_DIR:-$wt/target}/release/om-server" \
        --out "${OUT:-/tmp/plant-traffic}/$name" --requests "$requests" --seed 99 "${args[@]}" >"$wt/$name.out" 2>&1 || true
    echo "$name: $(tail -1 "$wt/$name.out")"
}
plant page-hash-skips-last-token crates/om-sched/src/pages.rs '        for t in tokens {
            h.update' '        for t in &tokens[..tokens.len() - 1] {
            h.update'
plant typed-reuse-one-id-too-far crates/om-sched/src/machine/typed.rs 'end <= u64::from(shared_end))' 'end <= u64::from(shared_end) + 1)'
plant draft-one-too-many native/rt/rt_reference_executor.cpp \
    'if (j < D && tok == plan.draft_tokens[plan.seqs[orig[i]].draft_offset + j]) ++accepted;' \
    'if (j < D && (tok == plan.draft_tokens[plan.seqs[orig[i]].draft_offset + j] || (j == 3 && accepted == 3))) ++accepted;'
git -C "$wt" checkout --quiet -- .
