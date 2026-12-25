#!/usr/bin/env python3
"""OFF-SMOKE client (written on the M1, 2026-12-22; standard library only, outside the model boundary).
Sends prompt A, then rounds of concurrent different long prompts meant to evict A's recurrent checkpoints,
then A again; writes every reply (token text) to OUT as JSON. Usage: offsmoke.py host:port OUT [rounds] [width]"""
import http.client, json, sys, threading
ADDR, OUT = sys.argv[1:3]; ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3; WIDTH = int(sys.argv[4]) if len(sys.argv) > 4 else 4; ELINES = int(sys.argv[5]) if len(sys.argv) > 5 else 12
HOST, PORT = ADDR.rsplit(":", 1)
BASE = ("The engine keeps a recurrent checkpoint at every page edge so a later prompt that shares the prefix "
        "can skip recomputing it. ")
def text(tag, n): return " ".join(f"{tag} line {i}: {BASE}" for i in range(n))
def ask(content):
    c = http.client.HTTPConnection(HOST, int(PORT), timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": content}],
              "max_tokens": 16, "temperature": 0}), {"Content-Type": "application/json"})
    r = c.getresponse(); b = r.read()
    if r.status != 200: raise SystemExit("HTTP %d: %s" % (r.status, b[:400]))
    return json.loads(b)["choices"][0]["message"]["content"]
A = text("alpha", 12)
out = {"A1": ask(A)}
for r in range(ROUNDS):
    res = {}
    def go(i): res[i] = ask(text(f"evict{r}x{i}", ELINES))
    ts = [threading.Thread(target=go, args=(i,)) for i in range(WIDTH)]
    [t.start() for t in ts]; [t.join() for t in ts]
    for i in sorted(res): out[f"E{r}.{i}"] = res[i]
out["A2"] = ask(A)
json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
print("A1 == A2:", out["A1"] == out["A2"], "replies:", len(out))
