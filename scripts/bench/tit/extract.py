# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Read archived requests without executing tools or emitting arguments."""

import hashlib
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def extract(path):
    seen = {}
    with tarfile.open(path, "r|xz") as tar:
        for member in tar:
            m = re.fullmatch(
                r"(?:sessions/)?(s\d{3})/record/exchanges/(\d+)\.request\.json",
                member.name,
            )
            if not m or not member.isfile():
                continue
            sid, request = m.groups()
            messages = json.load(tar.extractfile(member))["messages"]
            calls = seen.setdefault(sid, {})
            for pos, call in enumerate(
                c
                for msg in messages
                if msg["role"] == "assistant"
                for c in msg.get("tool_calls") or []
            ):
                name = call["function"]["name"]
                if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or not call["id"]:
                    raise ValueError("bad tool name or id")
                old = calls.setdefault(call["id"], (int(request), pos, name))
                if old[2] != name or old[0] > int(request):
                    raise ValueError("inconsistent call identity or archive order")
    if sorted(seen) != [f"s{i:03}" for i in range(1, 97)]:
        raise ValueError("expected exactly 96 completed session directories")
    return [[v[2] for v in sorted(seen[sid].values())] for sid in sorted(seen)]


def main():
    data = {}
    for c in ("c2", "c3"):
        path = ROOT / "evidence/mem" / ("corpus-" + c) / "sessions.tar.xz"
        sessions = extract(path)
        print(c, Counter(x for s in sessions for x in s), min(map(len, sessions)))
        data[c] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sessions": sessions,
        }
    Path("tools.json").write_text(json.dumps(data, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
