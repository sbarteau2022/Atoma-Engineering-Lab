"""Order of calls in a queue: by call or by agent session (V2 of evidence/crate-audit/om-ir/PREREG.txt).

Provenance: written in this repository, 2026-12-24.

    cargo build --release -p om-telemetry --example run_times
    python3 -I -B sandbox/crate-audit/om-ir/workflow_order.py

The work is recorded (96 sessions of evidence/mem/corpus-c3), the arrivals are generated. Not a run of our server.
"""
import heapq
import importlib.util
import pathlib
import random
import statistics
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
PLACES, SEEDS = 4, 200
ORDERS = {
    "call": lambda s, asked: asked,
    "session": lambda s, asked: s["arrived"],
    "least": lambda s, asked: s["had"],
    "known": lambda s, asked: s["left"],
}


def sessions():
    spec = importlib.util.spec_from_file_location("tool_time", ROOT / "scripts/bench/tool_time.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    with tempfile.TemporaryDirectory() as into:
        runs, model, tool, _ = t.read(ROOT / "evidence/mem/corpus-c3/sessions.tar.xz", into)
    out = []
    for r in runs:
        waits = {}
        for (turn, _), (ms, _) in tool[r].items():
            waits[turn] = waits.get(turn, 0) + ms / 1e3
        out.append([(model[r][k] / 1e3, waits.get(k, 0.0)) for k in sorted(model[r])])
    return out


def replay(work, starts, order):
    """Mean time from a session's arrival to the end of its last turn."""
    state = [{"arrived": a, "had": 0.0, "left": sum(m for m, _ in w), "turn": 0} for a, w in zip(starts, work)]
    events, n = [], 0
    for i, a in enumerate(starts):
        heapq.heappush(events, (a, n, "ask", i))
        n += 1
    queue, free, total = [], PLACES, 0.0
    while events:
        now = events[0][0]
        while events and events[0][0] == now:
            _, _, what, i = heapq.heappop(events)
            s = state[i]
            if what == "ask":
                queue.append((now, i))
                continue
            free += 1
            m, wait = work[i][s["turn"]]
            s["had"] += m
            s["left"] -= m
            s["turn"] += 1
            if s["turn"] < len(work[i]):
                heapq.heappush(events, (now + wait, n, "ask", i))
                n += 1
            else:
                total += now + wait - s["arrived"]
        while free and queue:
            best = min(queue, key=lambda q: (ORDERS[order](state[q[1]], q[0]), q[0], q[1]))
            queue.remove(best)
            free -= 1
            i = best[1]
            heapq.heappush(events, (now + work[i][state[i]["turn"]][0], n, "done", i))
            n += 1
    return total / len(work)


def main():
    # One session alone takes the sum of its times, whatever the order.
    assert all(abs(replay([[(2.0, 1.0), (3.0, 0.0)]], [5.0], o) - 6.0) < 1e-9 for o in ORDERS)
    work = sessions()
    mean = statistics.mean(sum(m for m, _ in w) for w in work)
    print(f"sessions {len(work)}, mean model time {mean:.1f} s, places {PLACES}, seeds {SEEDS}")
    print("load\tcall s\tsession\tleast\tknown   (times the mean session time of `call`; 95% of seeds)")
    for load in (0.5, 0.8, 0.9, 0.95):
        ratio, base = {o: [] for o in ORDERS}, []
        for seed in range(SEEDS):
            r = random.Random(seed)
            w = work[:]
            r.shuffle(w)
            at, starts = 0.0, []
            for _ in w:
                at += r.expovariate(load * PLACES / mean)
                starts.append(at)
            took = {o: replay(w, starts, o) for o in ORDERS}
            base.append(took["call"])
            for o in ORDERS:
                ratio[o].append(took["call"] / took[o])
        cells = []
        for o in list(ORDERS)[1:]:
            v = sorted(ratio[o])
            cells.append(f"{statistics.mean(v):.3f} ({v[SEEDS // 40]:.3f}-{v[-SEEDS // 40 - 1]:.3f})")
        print(f"{load}\t{statistics.mean(base):.0f}", *cells, sep="\t")


if __name__ == "__main__":
    main()
