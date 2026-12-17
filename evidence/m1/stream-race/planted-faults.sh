#!/bin/bash
# Provenance: written in this repository, 2026-12-17. Consumer: the review of the stream fix (finding F1 of
# evidence/review/om-dag-2b-R15.txt). Plants one fault at a time, runs crates/om-server/tests/engines.rs and stream_source.rs, puts the file back.
# Needs OM_MLX_ROOT and OM_MLX_MODEL_4BIT. usage, from the repository root: planted-faults.sh <output file>
out=$1; F=native/rt/rt_mlx_model_executor.cpp; G=crates/om-drive/src/pipeline.rs; cp $F /tmp/f.$$; cp $G /tmp/g.$$
t() { echo "== $1"; cargo test --offline --release --features mlx -p om-server --test engines --test stream_source -- --nocapture 2>&1 | grep -v 'Compiling\|Finished\|^$\|RUST_BACKTRACE' | sed "s#$HOME#~#g"; }
change() { python3 - "$1" "$2" "$3" <<'P' || exit 2
import sys
p,a,b=sys.argv[1:]; s=open(p).read()
if s.count(a)!=1: print("refused: not there exactly once"); sys.exit(1)
open(p,"w").write(s.replace(a,b))
P
}
{ t "as it is"
change $F '            p.free.push_back(*s_);' '            {}'; t "planted: a dropped engine keeps its stream"; cp /tmp/f.$$ $F
change $F 's_.emplace(**lease_);' 's_.emplace(mx::new_thread_unsafe_stream(mx::Device(mx::Device::gpu)));'
for i in 1 2 3 4; do t "planted: a stream made with every engine, run $i"; done
change $G 'self.keep_failure(plan.plan_id(), report.status, text);' 'let _ = text;'
for i in 1 2 3 4 5 6; do t "planted: the same, and the driver drops the engine's words (B3), run $i" > /tmp/o.$$; cat /tmp/o.$$; grep -q 'working engine failed' /tmp/o.$$ && break; done
cp /tmp/f.$$ $F; cp /tmp/g.$$ $G; rm /tmp/o.$$
t "as it is, again"; } > "$out" 2>&1
rm /tmp/f.$$ /tmp/g.$$
