# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Print one path per distinct (session, call ID, Rust path) in c2/c3 requests.

Run from the repo root. Read recorded arguments only, never execute tools.
A mention is not proof of a successful read. Ignore interrupted attempts.
"""

import json
import re
import sys
import tarfile


def calls(label):
    seen = set()
    sessions = set()
    with tarfile.open(
        f"evidence/mem/corpus-{label}/sessions.tar.xz", "r|xz"
    ) as archive:
        for member in archive:
            match = re.fullmatch(
                r"(?:sessions/)?(s[0-9]{3})/record/exchanges/[0-9]+\.request\.json",
                member.name,
            )
            if not match or not member.isfile():
                continue
            sid = match[1]
            sessions.add(sid)
            request = json.load(archive.extractfile(member))
            for message in request["messages"]:
                for call in message.get("tool_calls") or []:
                    args = call["function"]["arguments"]
                    if not isinstance(args, str):
                        args = json.dumps(args)
                    for path in re.findall(r"\bcrates/[\w./-]+\.rs\b", args):
                        seen.add((sid, call["id"], path))
    if len(sessions) != 96:
        raise ValueError(f"{label} found {len(sessions)} sessions, expected 96")
    print(label, len(sessions), "sessions", len(seen), "path mentions", file=sys.stderr)
    for _, _, path in sorted(seen):
        print(label, path)


if __name__ == "__main__":
    for corpus in ("c2", "c3"):
        calls(corpus)
