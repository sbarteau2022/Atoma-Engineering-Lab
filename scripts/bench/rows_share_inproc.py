"""mlx-lm's side of probe SHARE without its server (ONE_MIND.md 8.4.28), for machines where ours does not attach.
Provenance: written in this repository, 2026-12-23. Consumer: scripts/kaggle/kaggle0.py, KAGGLE0_MODE=share.

mlx-lm's BatchGenerator, the object its server decodes with, on the prompts of a file (a line each, token ids): the
first alone, then all at once (or OM_STEP_STREAMS of them), OM_STEP_NEW tokens each, a prompt read in pieces of
OM_STEP_PIECE tokens (mlx-lm's own 2048 unless given). RT_SHARE names the part computed twice, by rows_share_mlxlm.py. Prints a line a stream in
the form of inf1_client.py, for rows_share.py. Our side is the test `step_stream` of crates/om-drive.
Usage: RT_SHARE=<part> python3 rows_share_inproc.py <checkpoint folder> <prompts>
       python3 rows_share_inproc.py --prompts <checkpoint folder> <text> <bytes a prompt> <prompts> > <prompts>"""
import json
import os
import sys
import time

from inf1_client import prompt
from mlx_lm import load

NEW = int(os.environ.get("OM_STEP_NEW", "128"))

if sys.argv[1] == "--prompts":
    tokenizer = load(sys.argv[2], lazy=True)[1]
    source = open(sys.argv[3], "rb").read()
    for k in range(int(sys.argv[5])):
        print(*tokenizer.encode(prompt(source, int(sys.argv[4]), k)))
    raise SystemExit(0)

import rows_share_mlxlm as share  # noqa: E402  wraps the parts, so only for a run
from mlx_lm.generate import BatchGenerator  # noqa: E402

model, _ = load(sys.argv[1])
prompts = [[int(t) for t in line.split()] for line in open(sys.argv[2])]
runs = [int(n) for n in os.environ.get("OM_STEP_STREAMS", f"1 {len(prompts)}").split()]
for streams in runs:
    batch = BatchGenerator(model, max_tokens=NEW, prefill_step_size=int(os.environ.get("OM_STEP_PIECE", "2048")))
    uids = batch.insert(prompts[:streams])
    start_ns = time.time_ns()  # PROBE gpu_clock
    start, tokens, at = time.perf_counter_ns(), {u: [] for u in uids}, {u: [] for u in uids}
    while any(len(t) < NEW for t in tokens.values()):
        for r in batch.next_generated():
            tokens[r.uid].append(int(r.token))
            at[r.uid].append(time.perf_counter_ns() - start)
    batch.close()
    for i, u in enumerate(uids):
        print(json.dumps({"label": str(streams), "stream": i, "status": 200, "done": True, "text": str(tokens[u]), "start_ns": start_ns,
                          "chunk_ns": at[u]}), flush=True)
print(f"RT_SHARE part={share.PART} computed_again={share.count[0]}", file=sys.stderr)
