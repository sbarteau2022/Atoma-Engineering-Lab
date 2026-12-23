# Provenance: written in this repository, packet INT-6, 2026-12-22. Consumer: scripts/bench/ai1_run.py.
"""One cell of the PR-AI-1 runner: inf1_client.py's requests and clock, unchanged, against an om-server.

    python3 -I -B ai1_client.py <engine> <port> <model> <prompt source> <bytes> <streams|warmup> <label> <new tokens>

With --engine reference the server streams ids in its own event shape and no OpenAI chunks (it makes no text). The
response lines are then read through `Translated`, which states the same ids, count and reason in the shape the client
reads. The arrival times are the client's own, taken as each line is read.
"""
import http.client
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's folder off the path
import inf1_client  # noqa: E402


class Translated:
    """`readline` of a reference-executor stream, each data line in the shape inf1_client.ask reads."""

    def __init__(self, readline):
        self.read, self.held = readline, []

    def readline(self):
        if self.held:
            return self.held.pop(0)
        line = self.read()
        if not line.startswith(b"data: "):
            return line
        d = json.loads(line[6:])
        if "t" in d:
            d = {"choices": [{"text": " ".join(map(str, d["t"]))}]}
        elif "reason" in d and "tokens" in d:
            self.held.append(b"data: [DONE]\n")
            d = {"usage": {"completion_tokens": d["tokens"]}, "choices": [{"finish_reason": d["reason"]}]}
        return b"data: " + json.dumps(d).encode() + b"\n"


class Reference(http.client.HTTPConnection):
    def getresponse(self):
        response = super().getresponse()
        if response.status == 200:
            response.readline = Translated(response.readline).readline
        return response


if __name__ == "__main__":
    if sys.argv[1] == "reference":
        http.client.HTTPConnection = Reference
    inf1_client.NEW_TOKENS = int(sys.argv[8])
    inf1_client.main("now", *sys.argv[2:8])
