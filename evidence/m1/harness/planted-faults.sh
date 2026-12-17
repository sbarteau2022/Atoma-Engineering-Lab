#!/bin/bash
# Provenance: written in this repository, 2026-12-17 (packet A-1). Consumer: the review of A-1. Plants one fault at a time in
# the tool path, runs the tests that should see it, puts the file back. No model is run; the tokenizer files are needed.
# usage, from the repository root: OM_TOKENIZER_DIR=<tokenizer dir> planted-faults.sh <output file>
out=$1; keep=$(mktemp -d); : "${OM_TOKENIZER_DIR:?set it}"
S=crates/om-server/src; C=crates/om-transduce/src/chat.rs; L=crates/om-harness/src/agent/run.rs
t() { r=$(cargo test --offline --no-fail-fast "$@" -- --include-ignored --skip real_endpoint --skip http_client 2>&1); echo "$r" | grep '^error\|\.\.\. FAILED$\|^test result' | sed 's/; finished in.*//' | sort; }
tools() { t -p om-server -p om-transduce --lib --test tool_parity --test template_parity --test text_routes; }
loop() { t -p om-harness -p om-harness-model --test suite; }
plant() { # name, file, old, new, tests
  echo "== planted: $1"; cp "$2" "$keep/f"
  if python3 - "$2" "$3" "$4" <<'P'
import sys
p,a,b=sys.argv[1:]; s=open(p).read()
if s.count(a)!=1: print("refused: not there exactly once"); sys.exit(1)
open(p,"w").write(s.replace(a,b))
P
  then $5; fi
  cp "$keep/f" "$2"; }
{ echo "== as it is"; tools; loop
plant "the tool list written without Python's spaces" $S/tools.rs 'self.write(&mut out, ", ", ": ");' 'self.write(&mut out, ",", ":");' tools
plant "a true argument written as JSON writes it" $S/tools.rs '"True".into()' '"true".into()' tools
plant "results not checked against the order of the calls" $S/text.rs 'self.check_call_ids()?;' '' tools
plant "calls read from a reply cut by length" $S/reply.rs '!tools.is_empty() && end.reason == FinishReason::Stop' '!tools.is_empty()' tools
plant "calls read when no tool was offered" $S/reply.rs '!tools.is_empty() && end.reason' 'end.reason' tools
plant "each result in a turn of its own" $C 'if !same(messages.get(i + 1)) {' 'if true {' tools
plant "a finish beside another call is let through" $L 'reply.calls.len() > 1 && self.holds_finish(&reply.calls)' 'false && self.holds_finish(&reply.calls)' loop
echo "== as it is, again"; tools; loop; } > "$out" 2>&1
rm "$keep/f"; rmdir "$keep"
