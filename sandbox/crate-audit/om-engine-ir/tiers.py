"""A storage tier of its own for recurrent checkpoints, on recorded agent sessions (E2 of
evidence/crate-audit/om-engine-ir/PREREG.txt).

Provenance: written in this repository, 2026-12-24.

    cargo build --release -p om-telemetry --example run_times
    python3 -I -B sandbox/crate-audit/om-engine-ir/tiers.py

Prompt lengths, model times and tool times are recorded (96 sessions of evidence/mem/corpus-c3); memory is replayed.
Not a run of our server.
"""
import collections
import heapq
import importlib.util
import json
import pathlib
import random
import statistics
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
LIVE, SEEDS = 8, 50
KV, POINT, DISK = 12288, 20_000_000, 2.5e9  # bytes a token, bytes a checkpoint, bytes a second
ARMS = ("none", "built", "own")


def sessions():
    spec = importlib.util.spec_from_file_location("tool_time", ROOT / "scripts/bench/tool_time.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    out = []
    with tempfile.TemporaryDirectory() as into:
        runs, model, tool, _ = t.read(ROOT / "evidence/mem/corpus-c3/sessions.tar.xz", into)
        for r in runs:
            waits = collections.Counter()
            for (turn, _), (ms, _) in tool[r].items():
                waits[turn] += ms / 1e3
            prompts = []
            for p in sorted(pathlib.Path(r, "transcript").glob("*-response.body")):
                try:
                    prompts.append(json.loads(p.read_bytes())["usage"]["prompt_tokens"])
                except (ValueError, KeyError):
                    pass  # a request that failed has no usage and no turn
            turns = sorted(model[r])
            assert len(turns) == len(prompts), (r, len(turns), len(prompts))
            out.append([(n, model[r][k] / 1e3, waits[k]) for k, n in zip(turns, prompts)])
    return out


class Memory:
    """What is held of each session: its cache up to its last prompt, and the checkpoint at that prompt's end."""

    def __init__(self, arm, room):
        self.arm, self.room = arm, room
        self.held = {}  # (session, kind) -> [last use, bytes, in memory]
        self.used = 0

    def put(self, key, size, now):
        old = self.held.pop(key, None)
        if old and old[2]:
            self.used -= old[1]
        self.held[key] = [now, size, True]
        self.used += size

    def drop(self, key):
        old = self.held.pop(key, None)
        if old and old[2]:
            self.used -= old[1]

    def evict(self, busy):
        while self.used > self.room:
            here = [(v[0], k) for k, v in self.held.items() if v[2] and k[0] not in busy]
            if not here:
                return  # what is being computed does not leave
            if self.arm == "own":
                points = [x for x in here if x[1][1] == "point"]
                here = points or here
            who = min(here)[1][0] if self.arm != "own" else min(here)[1]
            for key in ([who] if self.arm == "own" else [(who, "cache"), (who, "point")]):
                v = self.held.get(key)
                if v and v[2]:
                    self.used -= v[1]
                    if self.arm == "none":
                        del self.held[key]
                    else:
                        v[2] = False

    def first_token(self, session, had, prompt, now, prefill):
        """Seconds to the first token of a prompt whose first `had` tokens this session has computed before."""
        both = [self.held.get((session, k)) for k in ("cache", "point")]
        read = sum(v[1] for v in both if v and not v[2]) if had and all(both) else 0
        new = prompt - had if had and all(both) else prompt
        self.put((session, "cache"), KV * prompt, now)
        self.put((session, "point"), POINT, now)
        return read / DISK + new / prefill, read


def replay(work, arm, room, prefill):
    mem, waits, reads = Memory(arm, room), [], 0
    todo, busy = collections.deque(range(len(work))), collections.Counter()
    events = [(0.0, i, 0, "ask") for i in (todo.popleft() for _ in range(LIVE))]
    heapq.heapify(events)
    while events:
        now, i, turn, what = heapq.heappop(events)
        prompt, model, tool = work[i][turn]
        if what == "ask":
            busy[i] += 1
            wait, read = mem.first_token(i, work[i][turn - 1][0] if turn else 0, prompt, now, prefill)
            mem.evict(busy)
            waits.append(wait)
            reads += read
            heapq.heappush(events, (now + model, i, turn, "done"))
            continue
        del busy[i]
        mem.evict(busy)
        if turn + 1 < len(work[i]):
            heapq.heappush(events, (now + tool, i, turn + 1, "ask"))
        else:
            mem.drop((i, "cache"))
            mem.drop((i, "point"))
            if todo:
                heapq.heappush(events, (now, todo.popleft(), 0, "ask"))
    waits.sort()
    return waits[int(0.5 * len(waits))], waits[int(0.95 * len(waits))], waits[int(0.99 * len(waits))], reads


def main():
    # Room for everything: each turn pays for its new tokens only, in every arm.
    small = [[(1000, 1.0, 1.0), (1500, 1.0, 1.0)]] * LIVE
    for arm in ARMS:
        assert abs(replay(small, arm, 1e15, 1000)[2] - 1.0) < 1e-9 and replay(small, arm, 1e15, 1000)[3] == 0
    assert replay(small, "none", 0, 1000)[2] == 1.5  # nothing is kept: the whole prompt again
    work = sessions()
    print(f"sessions {len(work)}, turns {sum(map(len, work))}, live at once {LIVE}, seeds {SEEDS}")
    print("GB  prefill/s  arm     p50 s   p95 s   p99 s   read back GB   p99 of built over own (95% of seeds)")
    for prefill in (940, 5000):
        for room in (1, 2, 4):
            got = {a: [] for a in ARMS}
            for seed in range(SEEDS):
                order = work[:]
                random.Random(seed).shuffle(order)
                for a in ARMS:
                    got[a].append(replay(order, a, room * 1e9, prefill))
            ratio = sorted(b[2] / o[2] for b, o in zip(got["built"], got["own"]))
            for a in ARMS:
                p = [statistics.mean(g[k] for g in got[a]) for k in range(4)]
                tail = f"{statistics.mean(ratio):.3f} ({ratio[1]:.3f} to {ratio[-2]:.3f})" if a == "own" else ""
                print(f"{room:2}  {prefill:9}  {a:6} {p[0]:6.3f}  {p[1]:6.3f}  {p[2]:6.3f}  {p[3] / 1e9:8.1f}       {tail}")


main()
