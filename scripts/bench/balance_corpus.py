#!/usr/bin/env python3
"""A public file of recorded agent sessions, in the layout scripts/bench/draft_law_streams.py reads.

Usage: balance_corpus.py SESSIONS.parquet SHA256 COUNT OUT.tar
Takes the first row of each task, in file order, until COUNT sessions; writes each reply of the model
as sNNN/record/exchanges/NNNNNN.response.body with the message's own text and tool calls, unchanged.
Two layouts are known: a `trajectory` list whose model turns have role `ai`, and a `messages` JSON
string whose model turns have role `assistant`. Anything else is refused.
Needs pyarrow (22.0.0 in the trial).

Provenance: written in this repository for trial BALANCE-1 (ONE_MIND.md §3.7.17), 2026-12-26.
"""

import hashlib
import io
import json
import sys
import tarfile

import pyarrow.parquet as pq


def replies(row):
    if "trajectory" in row:
        return [{"content": m["text"]} for m in row["trajectory"] if m["role"] == "ai"]
    return [{"content": m["content"], "tool_calls": m.get("tool_calls")}
            for m in json.loads(row["messages"]) if m["role"] == "assistant"]


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    path, sha, count, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    with open(path, "rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != sha:
        sys.exit("balance_corpus: %s has sha256 %s, not %s" % (path, got, sha))
    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    body = [n for n in ("trajectory", "messages") if n in names]
    if len(body) != 1 or "instance_id" not in names:
        sys.exit("balance_corpus: unknown layout %s" % names)
    model = "model_name" if "model_name" in names else "model"
    seen, rows, models = set(), 0, {}
    with tarfile.open(out, "w") as tar:
        for batch in parquet.iter_batches(batch_size=64, columns=["instance_id", model, body[0]]):
            for row in batch.to_pylist():
                if len(seen) == count:
                    break
                rows += 1
                if row["instance_id"] in seen:
                    continue
                seen.add(row["instance_id"])
                models[row[model]] = models.get(row[model], 0) + 1
                for i, message in enumerate(replies(row), 1):
                    data = json.dumps({"choices": [{"message": message}]}).encode()
                    info = tarfile.TarInfo("s%03d/record/exchanges/%06d.response.body" % (len(seen), i))
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
    if len(seen) != count:
        sys.exit("balance_corpus: %d sessions, not %d" % (len(seen), count))
    print("%s: %d sessions from the first %d rows, models %s" % (sha, count, rows, sorted(models.items())))


if __name__ == "__main__":
    main()
