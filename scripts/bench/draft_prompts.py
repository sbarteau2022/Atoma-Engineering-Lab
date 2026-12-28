#!/usr/bin/env python3
"""The prompts of packet DRAFT-M1: the first public ones that LEFTOVERS-1 never took.

Usage: draft_prompts.py DATA_DIR MODEL_DIR > evidence/metal4/draft-m1/prompts.txt
       draft_prompts.py DATA_DIR MODEL_DIR 4 > evidence/metal4/draft-on/prompts.txt
DATA_DIR and MODEL_DIR as `leftovers/record.py fetch` fills them. Takes four more prompts of each kind by record.py's
own rule, after the 48 it took and as many more as the third argument says, and prints them in turn (agent, code, math,
chat), a line each, token ids.
Needs transformers and pyarrow. The checkpoints of the timed runs read the same tokenizer (the MLX conversions of it).

Provenance: written in this repository for packet DRAFT-M1 (ONE_MIND.md section 3.7.21), 2026-12-28.
"""

import contextlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "leftovers"))
import record  # noqa: E402

EACH, KINDS = 4, ("agent", "code", "math", "chat")

if len(sys.argv) not in (3, 4):
    sys.exit(__doc__)
taken = record.TEST + int(sys.argv[3] if len(sys.argv) == 4 else 0)
record.TEST = taken + EACH
with tempfile.TemporaryDirectory() as folder:
    out = os.path.join(folder, "prompts.json")
    with contextlib.redirect_stdout(sys.stderr):
        record.prompts(sys.argv[1], sys.argv[2], out)
    with open(out) as f:
        asked = json.load(f)
for i in range(taken, record.TEST):
    for kind in KINDS:
        print(*asked[kind]["test"][i])
