# Provenance: written in this repository (memory audit, evidence/memory-audit/PREREG.txt, M6), 2026-12-25.
"""How much of the context a request reserves it uses, on the recorded harness sessions.

    python3 -I -B scripts/bench/context_used.py TOKENIZER.json REQUESTS [CONTEXT_TOKENS]

REQUESTS is evidence/mem/corpus-c1/sessions.tgz unpacked. The tokens a byte of a request makes come from 300 of its
request bodies (seed 1) and the tokenizer; the sizes are every turn of evidence/history-growth/turns.csv. Pages are 64
tokens, the server's.
"""
import csv
import pathlib
import random
import statistics
import sys

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = 64


def main():
    tokenizer = Tokenizer.from_file(sys.argv[1])
    bodies = sorted(pathlib.Path(sys.argv[2]).rglob("*request.json"))
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
    random.seed(1)
    rates = []
    for body in random.sample(bodies, 300):
        raw = body.read_bytes()
        rates.append(len(tokenizer.encode(raw.decode()).ids) / len(raw))
    rate = statistics.median(rates)
    print(f"{len(bodies)} bodies, {rate:.4f} tokens a byte ({min(rates):.4f} to {max(rates):.4f})")
    with open(ROOT / "evidence/history-growth/turns.csv", encoding="utf8") as f:
        tokens = [int(row["req_bytes"]) * rate for row in csv.DictReader(f)]
    fits = [t for t in tokens if t <= limit]
    used = [-(-t // PAGE) * PAGE / limit for t in fits]
    print(f"limit {limit}: {len(fits)} of {len(tokens)} turns fit; pages holding a token, of the pages reserved:"
          f" median {statistics.median(used):.3f}, mean {statistics.mean(used):.3f}")


main()
