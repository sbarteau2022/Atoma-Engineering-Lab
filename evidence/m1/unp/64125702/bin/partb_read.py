# UNP-M1 part B reader (64125702), the GDB-M1b reader (b4e9ae9e) with three arms; it has the longest single chunk gap per arm (4-stream cells), and peak footprint per run. Steady part: chunk deltas from chunk 32 to the end, per request; median over all
# deltas of all requests in the cell. One chunk per token here (chunks == 256 == completion_tokens), so ms/chunk = ms/step.
import json, statistics, sys, glob, os
d = sys.argv[1]
rows, texts = [], {}
for q in ("8bit", "4bit"):
    for n, arm in enumerate(("BASE", "PACKED", "NEW", "NEW", "PACKED", "BASE"), 1):
        t = f"{q}-{n}-{arm}"
        cells = {}
        for line in open(os.path.join(d, t + ".jsonl")):
            r = json.loads(line)
            assert r["status"] == 200 and r["done"], (t, r["label"])
            cells.setdefault(r["label"], []).append(r)
            texts.setdefault((r["label"], r["stream"]), {})[t] = r["text"]
        for lab in (f"{q}-4000-1", f"{q}-4000-4"):
            ds = []
            for r in cells[lab]:
                assert r["chunks"] == r["usage"]["completion_tokens"] == 256, (t, lab)
                ns = r["chunk_ns"]; ds += [(b - a) / 1e6 for a, b in zip(ns[32:], ns[33:])]
            gmax = max(((b - a) / 1e6, r["stream"], i + 1) for r in cells[lab] for i, (a, b) in enumerate(zip(r["chunk_ns"], r["chunk_ns"][1:])))
            rows.append((q, lab.split("-")[-1], n, arm, statistics.median(ds), len(cells[lab]), gmax))
        err = open(os.path.join(d, t + ".stderr")).read()
        for k in ("steps enqueued ahead", "recurrent states", "several sequences", "run: steps", "peak memory footprint"):
            for l in err.splitlines():
                if k in l: print(t, "|", l.strip())
print()
print("checkpoint streams repeat arm median_ms_per_step requests longest_gap_ms(stream,chunk) [gap over all chunks 0..256 of every request in the cell]")
for r in rows: print(*r[:4], f"{r[4]:.2f}", r[5], f"{r[6][0]:.2f} (stream {r[6][1]}, chunk {r[6][2]})")
diff = [(k, {a: v[:40] for a, v in m.items()}) for k, m in texts.items() if len(set(m.values())) != 1]
print("\nrequests compared:", len(texts), "arms per request:", sorted({len(m) for m in texts.values()}), "differing:", len(diff))
for k, m in diff: print("DIFF", k, m)
# Per arm (mean of its two runs) and the differences against BASE.
print("\ncheckpoint streams  BASE  PACKED  NEW  | NEW-BASE  PACKED-BASE  (ms/step, mean of the two runs per arm)")
for q in ("8bit", "4bit"):
    for s in ("1", "4"):
        m = {a: statistics.mean(r[4] for r in rows if r[0] == q and r[1] == s and r[3] == a) for a in ("BASE", "PACKED", "NEW")}
        print(q, s, f"{m['BASE']:.2f} {m['PACKED']:.2f} {m['NEW']:.2f} | {m['NEW']-m['BASE']:+.2f} {m['PACKED']-m['BASE']:+.2f}")
