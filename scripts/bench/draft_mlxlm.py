"""mlx-lm's side of packet DRAFT-M1: the prompts one after another through the object its server decodes with.
Provenance: written in this repository, 2026-12-28. Caller: scripts/bench/draft_m1.sh. Our side is the test
`draft_stream` of crates/om-drive; both print one line a prompt for scripts/bench/draft_read.py.
Usage: OM_STEP_NEW=<tokens> OM_STEP_STOP=<ids> python3 draft_mlxlm.py <checkpoint folder> <prompts>"""
import json
import os
import sys
import time

from mlx_lm import load
from mlx_lm.generate import BatchGenerator

NEW, STOP = int(os.environ["OM_STEP_NEW"]), [int(t) for t in os.environ["OM_STEP_STOP"].split()]
model, _ = load(sys.argv[1])
batch = BatchGenerator(model, max_tokens=NEW, stop_tokens=[[t] for t in STOP])
for i, line in enumerate(open(sys.argv[2])):
    start, tokens, at, done = time.perf_counter_ns(), [], [], False
    batch.insert([[int(t) for t in line.split()]])
    while not done:
        for r in batch.next_generated():
            tokens.append(int(r.token))
            at.append(time.perf_counter_ns() - start)
            done = r.finish_reason is not None
    print(json.dumps({"prompt": i, "tokens": tokens, "at_ns": at, "steps": len(tokens)}), flush=True)
batch.close()
