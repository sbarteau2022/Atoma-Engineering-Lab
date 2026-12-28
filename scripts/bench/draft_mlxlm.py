"""mlx-lm's side of packets DRAFT-M1 and DRAFT-ON: the prompts through the object its server decodes with, OM_STEP_STREAMS at
once (1 unless given).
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
prompts = [[int(t) for t in line.split()] for line in open(sys.argv[2])]
streams = int(os.environ.get("OM_STEP_STREAMS", 1))
for first in range(0, len(prompts), streams):
    start = time.perf_counter_ns()
    ids = batch.insert(prompts[first:first + streams])
    out, running = {uid: ([], []) for uid in ids}, set(ids)
    while running:
        for r in batch.next_generated():
            out[r.uid][0].append(int(r.token))
            out[r.uid][1].append(time.perf_counter_ns() - start)
            if r.finish_reason is not None:
                running.discard(r.uid)
    for i, uid in enumerate(ids):
        tokens, at = out[uid]
        print(json.dumps({"prompt": first + i, "tokens": tokens, "at_ns": at, "steps": len(tokens)}), flush=True)
batch.close()
