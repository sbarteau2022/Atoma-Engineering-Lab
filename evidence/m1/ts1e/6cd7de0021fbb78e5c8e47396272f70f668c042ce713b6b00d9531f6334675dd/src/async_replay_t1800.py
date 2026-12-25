#!/usr/bin/env python3
"""R-033-style replay against a running om-server, for packet ASYNC-M1 part 1.

Provenance: written on the M1 on 2026-12-18 for the ASYNC-M1 sitting; a test client outside the model boundary,
standard library only. It does not change the server or the tests in crates/.

What it sends: the 100 prompts of R-033's raw file (evidence/m1/s2/<bits>-raw.txt, "prompt" lines), each alone,
then all 100 with 40 ms between arrivals in forward order, then again in backward order (as mlx_server.rs's
`together`), 24 new tokens each, streamed; then R-030's 13 cases (evidence/m1/mlx3/cases-mlx3.txt) with as many new
tokens as R-030's fed32 line. What it checks: every reply's token ids equal R-033's line of the same kind and name.
Not replayed: R-033's chat, 1,024-token-prompt and disconnect phases (their replies are not in the raw file).

Usage: async_replay.py <repo root> <bits 8bit|4bit> <host:port> <out raw file>
Exit 0 only if every reply equals R-033's.
"""
import http.client
import json
import sys
import threading
import time

ROOT, BITS, ADDR, OUT = sys.argv[1:5]
HOST, PORT = ADDR.rsplit(":", 1)
NEW, ARRIVAL = 24, 0.040


def read_raw(path):
    rows = {}
    for line in open(path):
        kind, name, *v = line.split()
        rows[kind, name] = [int(x) for x in v]
    return rows


def ask(prompt, new):
    conn = http.client.HTTPConnection(HOST, int(PORT), timeout=1800)
    body = json.dumps({"prompt_tokens": prompt, "max_new_tokens": new, "stream": True})
    conn.request("POST", "/v1/generate", body, {"Content-Type": "application/json", "Connection": "close"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise SystemExit("HTTP %d: %s" % (resp.status, resp.read()[:500]))
    tokens, event, end = [], None, None
    for raw in resp:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            v = json.loads(line[6:])
            if event == "token":
                tokens.extend(v["t"])
            elif event == "done":
                end = v
                break
            else:
                raise SystemExit("event %s: %s" % (event, v))
    conn.close()
    if end is None or end.get("reason") != "length" or len(tokens) != new:
        raise SystemExit("bad end %r with %d tokens" % (end, len(tokens)))
    return tokens


def together(prompts, order):
    out = [None] * len(prompts)
    threads = []
    for i in order:
        time.sleep(ARRIVAL)
        def go(i=i):
            out[i] = ask(prompts[i], NEW)
        t = threading.Thread(target=go)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    return out


ref = read_raw("%s/evidence/m1/s2/%s-raw.txt" % (ROOT, BITS))
prompts = [ref["prompt", str(i)] for i in range(100)]
lines, differ = [], []


def record(kind, name, prompt_or_reply):
    lines.append("%s %s %s" % (kind, name, " ".join(map(str, prompt_or_reply))))


solo = []
for i, p in enumerate(prompts):
    r = ask(p, NEW)
    solo.append(r)
    record("prompt", i, p)
    record("solo", i, r)
    if r != ref["solo", str(i)]:
        differ.append(("solo", i))
fwd = list(range(100))
for what, order in (("first", fwd), ("second", fwd[::-1])):
    got = together(prompts, order)
    for i, r in enumerate(got):
        record(what, i, r)
        if r != ref[what, str(i)]:
            differ.append((what, i))
    print("%s pass: %d of 100 equal R-033" % (what, sum(1 for i in range(100) if got[i] == ref[what, str(i)])))

name, cases = None, []
for line in open("%s/evidence/m1/mlx3/cases-mlx3.txt" % ROOT):
    line = line.rstrip("\n")
    if line.startswith("case "):
        name = line[5:]
    elif line.startswith("ids "):
        cases.append((name, [int(x) for x in line.split(" ")[2:]]))
for name, ids in cases:
    want = ref["r030", name]
    got = ask(ids, len(want))
    record("r030", name, got)
    if got != want:
        differ.append(("r030", name))

open(OUT, "w").write("\n".join(lines) + "\n")
n = 300 + len(cases)
print("solo: %d of 100 equal R-033" % sum(1 for i in range(100) if solo[i] == ref["solo", str(i)]))
print("r030: %d of %d equal R-033" % (sum(1 for c, _ in cases if ("r030", c) not in differ), len(cases)))
print("replies compared: %d; differing: %d %s" % (n, len(differ), differ[:20]))
sys.exit(0 if not differ else 1)
