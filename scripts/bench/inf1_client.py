# Provenance: written in this repository for packet S-6 (PR-INF-1-M1), 2026-12-16. Consumer: scripts/bench/inf1_m1.sh.
"""One cell of PR-INF-1-M1 or PR-INF-1-M1b: N requests sent together to one server, timed by this process alone.

    python3 -I inf1_client.py <arm> <url port> <model> <prompt source> <bytes> <streams|warmup> <label> [dry]

Prints one JSON line for each request: the time of every chunk that carried text, in nanoseconds from the moment the
cell's first request had been sent, with the server's own usage count and the text. With `dry` every time is left
out, so the conditions can be checked without a timed number being read. Nothing is decided here; inf1_read.py decides.
The oMLX key is read from the file named by INF1_OMLX_KEY_FILE and is never printed.
"""
import http.client
import json
import os
import sys
import threading
import time

NEW_TOKENS = 256
# Arms served by om-server: R-035's name, then A0, A1 and A2 of PR-INF-1-M1b, then N of PR-INF-1-M1c.
OURS = ("ours", "before", "after", "nooverlap", "now")
LIMIT_S = 900


def prompt(source, size, k):
    """The k-th run of `size` bytes, each end moved back to a character boundary."""
    def edge(i):
        while i < len(source) and source[i] & 0xC0 == 0x80:
            i -= 1
        return i
    if (k + 1) * size > len(source):
        raise SystemExit("refused: the prompt source has no run %d of %d bytes" % (k, size))
    return source[edge(k * size):edge((k + 1) * size)].decode("utf-8")


def body(arm, model, text):
    b = {"model": model, "prompt": text, "max_tokens": NEW_TOKENS, "temperature": 0, "stream": True}
    if arm not in OURS:  # ours always reports usage on the last chunk and refuses the field
        b["stream_options"] = {"include_usage": True}
    return json.dumps(b).encode()


def headers(arm):
    h = {"Content-Type": "application/json"}
    if arm == "omlx":
        with open(os.environ["INF1_OMLX_KEY_FILE"]) as f:
            h["Authorization"] = "Bearer " + f.read().strip()
        h["X-oMLX-Cache-Store"] = "off"
    return h


def ask(port, data, head, gate, out):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=LIMIT_S)
        c.connect()
        gate.wait()
        c.request("POST", "/v1/completions", data, head)
        out["sent"] = time.perf_counter_ns()
        r = c.getresponse()
        out["status"] = r.status
        if r.status != 200:
            out["error"] = r.read(4000).decode("utf-8", "replace")
            return
        while line := r.readline():
            now = time.perf_counter_ns()
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                out["done"] = True
                break
            d = json.loads(line[6:])
            if "error" in d:
                out["error"] = json.dumps(d["error"])
            if d.get("usage"):
                out["usage"] = d["usage"]
            for choice in d.get("choices") or []:
                text = choice.get("text") or choice.get("reasoning_text") or ""
                if text:
                    out["times"].append(now)
                    out["text"] += text
                    out["chunk_chars"].append(len(text))
                if choice.get("finish_reason"):
                    out["finish"] = choice["finish_reason"]
        c.close()
    except Exception as e:  # a server that dies or stalls is the cell's result, written down
        out["error"] = repr(e)
        gate.abort()


def main(arm, port, model, source, size, streams, label, dry=None):
    if arm not in (*OURS, "mlxlm", "omlx") or dry not in (None, "dry"):
        raise SystemExit("refused: unknown arm or mode")
    with open(source, "rb") as f:
        source = f.read()
    which = [3] if streams == "warmup" else list(range(int(streams)))
    outs = [{"label": label, "arm": arm, "stream": k, "times": [], "chunk_chars": [], "text": ""} for k in which]
    gate = threading.Barrier(len(which))
    head = headers(arm)
    threads = [threading.Thread(target=ask, args=(int(port), body(arm, model, prompt(source, int(size), k)), head,
                                                  gate, out)) for k, out in zip(which, outs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    first = min((o["sent"] for o in outs if "sent" in o), default=0)
    for o in outs:
        chunks = [t - first for t in o.pop("times")]
        sent = o.pop("sent", None)
        o["chunks"] = len(chunks)
        if dry is None:
            o["sent_ns"] = None if sent is None else sent - first
            o["chunk_ns"] = chunks
        print(json.dumps(o, sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
