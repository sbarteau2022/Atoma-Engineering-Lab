#!/usr/bin/env python3
"""Medians over the runs of arrival.tsv, and the lines of PREDICTED.md held to
them (packet XPORT-3, ONE_MIND.md section 8.4.56).

    python3 -I evidence/xport/tls/summary.py evidence/xport/tls/arrival.tsv

Provenance: written in this repository (2026-12-25, packet XPORT-3).
"""
import csv
import statistics
import sys

rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
cells = {}
for r in rows:
    key = (r["every_us"], int(r["streams"]), r["scheme"], r["http"], r["server"])
    cells.setdefault(key, []).append(r)


def mid(key, column):
    return statistics.median(float(r[column]) for r in cells[key])


def worst(key, column):
    return max(float(r[column]) for r in cells[key])


print("One token every 10 ms a stream; microseconds; median of the runs (worst run)")
print(f"{'streams':>7} {'way':<14} {'server':<6} {'open':>6} {'head':>6} {'p50':>12} {'p99':>13} {'max':>7} {'per event':>9}")
paced = [k for k in cells if k[0] != "0"]
for k in sorted(paced, key=lambda k: (k[1], k[2], k[3], k[4] != "om")):
    way = f"{k[2]} HTTP/{'1.1' if k[3] == '1' else '2'}"
    p50 = f"{mid(k, 'delay_p50_us'):.0f} ({worst(k, 'delay_p50_us'):.0f})"
    p99 = f"{mid(k, 'delay_p99_us'):.0f} ({worst(k, 'delay_p99_us'):.0f})"
    print(f"{k[1]:>7} {way:<14} {k[4]:<6} {mid(k, 'open_us'):>6.0f} {mid(k, 'head_us'):>6.0f} "
          f"{p50:>12} {p99:>13} {worst(k, 'delay_max_us'):>7.0f} {worst(k, 'tokens_per_event'):>9.3f}")
print("\nOne stream as fast as it goes; thousands of tokens a second; median of the runs.")
print("Not like for like: om puts the tokens that are ready into one event, Go sends one event a token.")
for k in sorted((k for k in cells if k[0] == "0"), key=lambda k: k[2:]):
    way = f"{k[2]} HTTP/{'1.1' if k[3] == '1' else '2'}"
    print(f"{way:<14} {k[4]:<6} {mid(k, 'tokens_per_s') / 1000:>7.0f}   tokens an event {mid(k, 'tokens_per_event'):.1f}")

ours = [k for k in paced if k[4] == "om"]
go = lambda k: k[:4] + ("go",)
clear = lambda k: k[:2] + ("http",) + k[3:]
tls = [k for k in ours if k[2] == "https"]
print("\nHeld to PREDICTED.md (every run, not the median, for P1, P3 and P4)")
for name, ok, what in [
    ("P1", all(worst(k, "delay_p50_us") < 1000 and worst(k, "delay_p99_us") < 5000 for k in ours),
     f"p50 at most {max(worst(k, 'delay_p50_us') for k in ours):.0f}, p99 at most {max(worst(k, 'delay_p99_us') for k in ours):.0f}"),
    ("P2", all(mid(k, "delay_p50_us") - mid(clear(k), "delay_p50_us") < 200 for k in tls),
     f"TLS adds at most {max(mid(k, 'delay_p50_us') - mid(clear(k), 'delay_p50_us') for k in tls):.0f} at the median"),
    ("P3", all(worst(k, "tokens_per_event") == 1 for k in ours),
     f"at most {max(worst(k, 'tokens_per_event') for k in ours):.3f} tokens an event"),
    ("P4", all(worst(k, "head_us") < 5000 for k in ours),
     f"head after at most {max(worst(k, 'head_us') for k in ours):.0f}"),
    ("P5", all(mid(k, "delay_p50_us") <= 2 * mid(go(k), "delay_p50_us") for k in ours),
     f"at most {max(mid(k, 'delay_p50_us') / mid(go(k), 'delay_p50_us') for k in ours):.2f} times Go's median"),
]:
    print(f"{name} {'held' if ok else 'FAILED'}: {what}")
