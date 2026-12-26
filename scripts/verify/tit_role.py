#!/usr/bin/env python3
"""P-10 (ONE_MIND §3.7.13): does the result of the TIT paper have a job in this system?

Provenance: written in this repository (2026-12-26, thread "Research and redesign the toroidal kernel").
Standard library and numpy; `bank` alone also needs torch and transformers. The weight law of J3 is that of
crates/om-torus/src/kernel.rs. The paper is "Emergence Without Assumption"; tit.py is read-only in the owner's repos.

PREREGISTERED 2026-12-26, committed and pushed before the first run. Nothing below the line
"# ---- run ----" changes the criterion; a change to the criterion is a new block in §3.7.13.

THE QUESTION (owner, 2026-12-26 00:45Z): "The tit paper and tit.py have to play a genuine role somewhere
otherwise I need to kill them."

WHAT THE PAPER PROVES ONCE ITS PREMISE IS WRITTEN OUT. Items are put on a circle one after another, for ever.
  (1) If no moment is special (the picture after any item is the same picture turned), then x_{j+k} - x_j
      depends on k alone, so x_k = x_0 + k a: a constant step. (2) The least distance among any w items in a
      row is then min_{n<w} |n a|, and the best guarantee over every w is d(a) = inf_n n |n a|.
  (3) d(a) <= 1/phi^2 = 0.381966, reached only by a = 1/phi^2 and 1 - 1/phi^2. Proof: suppose d(a) = c >=
      1/phi^2 with a <= 1/2. n = 1 gives a >= c. For the convergents F_{k-2}/F_k that lie above 1/phi^2
      (1/2, 2/5, 5/13, ...) in turn, a >= 1/phi^2 and |F_k a - F_{k-2}| >= c/F_k put a below F_{k-2}/F_k (being
      above it would need a >= F_{k-2}/F_k + c/F_k^2, which the bound from the convergent before, or a <= 1/2,
      forbids); they fall to 1/phi^2, so a <= 1/phi^2. Hence a = c = 1/phi^2.
  So golden IS forced, by three premises: no special moment, distance is what counts, and the number of items
  that matter is not known. The third is the one the paper does not state (§3.7.3 E-b). A job for the paper is
  a place where all three hold. Where a position or a moment is special, or the count is known, it has none.

ALREADY SETTLED, NOT RUN AGAIN: which recurrent states to keep. evidence/memory-audit/mem4-states.txt: 304 of
  325 recorded prompts leave the one before within its last 64 tokens, and keeping the last two states of each
  prompt loses 0.00 %. The end is a special place; premise one is false; there is nothing left to win. CLOSED.

J0, THE STATEMENT ITSELF (a check, not a trial). Least gap in w items in a row, times w, over every start in
  0..65535 and w in {2, 3, 5, 8, 13, 16, 21, 32, 64}: golden, sqrt 2, van der Corput, scrambled van der Corput,
  de Bruijn-Erdos log2(2k+1). HOLDS if golden has the largest worst case.

J1, WHICH STEPS TO KEEP OR CHECK, when a full record is too much (the server's per-step record is the largest
  store, evidence/history-growth). Rule: keep step k iff (b + k S mod 2^64) < rate 2^64, S = 0x9E3779B97F4A7C15,
  the odd integer nearest 2^64/phi. It needs no stored state, takes any rate, and lowering the rate only drops
  steps already kept.
  DATA: recorded per-token times on the M1, evidence/m1/inf1/sitting/raw.jsonl (arms ours, mlxlm, omlx) and
  evidence/m1/inf1d/raw.jsonl (now, mlxlm): the first step is the wait for the first token, then each gap.
  Streams are joined in file order. Two versions of each of the 5 series: as recorded, and with stream i cut
  to the i-th recorded reply length of corpus c1 (cyclic, at least 8, at most the stream), because replies of
  exactly 256 tokens favour or punish strides unfairly.
  RATES 1/m, m in {4, 8, 16, 32, 64}. 32 seeded offsets or salts per arm.
  ARMS: golden; hash (keep iff splitmix64 of the salted step number < rate: OpenTelemetry's consistent
  probability sampling, the industry rule); scrambled van der Corput (exact nested Owen scramble); sqrt 2 step;
  every m-th; every (m+1)-th (shown, not judged: neither keeps "any rate, only drops").
  QUERIES, relative RMS error against the full record: the mean of a window of 512, 2048 or 8192 steps (starts
  every quarter window); the 95th percentile of a window of 8192; the mean at steps that open a page (context
  position = 0 mod 64) over the mean at the others, whole series. Nothing kept: error 1.
  SCORE: geometric mean of the errors over series, versions, rates and queries.
  PASS iff golden's score is (a) <= 0.90 of hash's, (b) <= 1.05 of the best of scrambled van der Corput and
  sqrt 2, and (c) <= 1.05 of every m-th's.

J3, WHERE TO WRITE THE NEXT ITEM IN A TOROIDAL STORE THAT FADES (kernel.rs: weight (1 + cos D)^n + 0.001, all
  weights times 1 - 1/H before each write). n in {2, 4, 8, 16, 32}, H in {4, 8, 16, 32, 64}: 25 cells.
  E = mean over the H newest items of the share of the read at an item's own phase that belongs to others.
  ARMS with nothing tuned: golden, sqrt 2, sqrt 3, 0.1 rad and 0.05 rad (TPPE's rates), 1/(2n+1) (evenly
  spaced for the kernel's rank), van der Corput, de Bruijn-Erdos, random (32 seeds), and GREEDY: write at the
  phase where the stored weight is least (a grid of 4096), which assumes no angle. TUNED: the best constant
  step of 4,001 in each cell.
  PASS iff golden has the smallest worst ratio E / E(tuned) over the cells of all untuned arms but greedy, and
  that ratio is <= 1.25. A pass is CONDITIONAL: the store has no measured use yet (§3.7.12), and a plain list
  of the last 2n + 1 values is exact and smaller.
  EMERGENCE (the paper's title claim, on our kernel): greedy's turn settles at 137.5 degrees in a cell if over
  its last 300 of 1500 writes the median is within 5 degrees and 80 % are within 10. YES if in >= 13 of 25.

J4, SEVERAL TRIES AT ONE QUESTION when it is not known how many will be made. Try i uses the one number
  u_i = frac(b + i/phi), b random; the model's own distribution turns u into a reply (arithmetic sampling,
  Vilnis et al. 2210.15458; with evenly spaced u and the count known, +3 to 5 points on GSM8K, 2411.06251).
  Each reply alone is an ordinary sample.
  DATA: Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775, bf16 on CPU, temperature 0.7,
  nothing cut; the first 40 questions of the GSM8K test file (sha256 3730d312...), one line of working asked for,
  at most 96 tokens. BANK: 128 replies a question, one for each 1/128 of u (a seeded point inside it). Every
  arm reads the same bank, for all 128 shifts b, so the arms differ in nothing else.
  ARMS: independent; golden; sqrt 2; van der Corput; scrambled van der Corput (16 scrambles); and, knowing the
  count, i/32 in order and i/n (the bound).
  R(n) = summed squared error of the share of right answers against the bank's, over that of independent tries.
  G = geometric mean of R(n), n = 2..32. Also shown: right by plurality vote, and different answers seen.
  PASS iff G(golden) <= 0.90 with a 95 % interval (2,000 resamples of questions) below 1, and G(golden) <= 1.05
  of the best of sqrt 2 and the two van der Corput arms. Today om-server refuses any temperature but 0, so a
  pass is a job for the sampler still to be built, not a live one.

VERDICT. KEEP, narrowed to the theorem above and the job that passed: J1 or J4 passes. CONDITIONAL: only J3
  passes. Otherwise the advice to the owner is to KILL. The decision is the owner's in every case. Toroidal
  attention, TPPE and the 2:1 clock do not rest on this paper and are not judged.

PREDICTIONS (the author's, before the run). J0 holds 97 %. J1 passes 40 %: (a) 75 %, (b) 60 %, (c) 60 %.
  J3 passes 45 %. Emergence YES 35 %. J4 passes 40 %. J1 or J4 passes 62 %.
NOT COVERED: speed; Metal; a model of useful size in J4; joined streams stand in for a batched step in J1.

USAGE: tit_role.py j0 | j1 | attack | j3 | bank OUT.json QUESTIONS.jsonl FROM TO | j4 BANK.json... | smoke
"""
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

# ---- run ----
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
M64 = (1 << 64) - 1
PHI = (1 + math.sqrt(5)) / 2
GOLD, ROOT2 = 0x9E3779B97F4A7C15, (math.isqrt(2 << 128) & M64) | 1
SEED = 20261226
U = np.uint64


def mix(x):
    x = np.asarray(x, dtype=U) + U(GOLD)
    x = (x ^ (x >> U(30))) * U(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U(27))) * U(0x94D049BB133111EB)
    return x ^ (x >> U(31))


def key(*parts):
    return int.from_bytes(hashlib.sha256(repr((SEED,) + parts).encode()).digest()[:8], "little")


def vdc(k, bits=32):
    """Bit-reversed k as the top `bits` of a 64-bit word."""
    k, out = np.asarray(k, dtype=U), np.zeros(np.shape(k), dtype=U)
    for i in range(bits):
        out |= ((k >> U(i)) & U(1)) << U(63 - i)
    return out


def owen(x, salt, levels=24):
    """Nested uniform scramble: each bit flips by a hash of the bits above it."""
    out = x.copy()
    for j in range(levels):
        above = (x >> U(64 - j)) if j else np.zeros_like(x)
        out ^= (mix((above << U(6)) ^ U(j) ^ U(salt)) & U(1)) << U(63 - j)
    return out


def rot(k, step, b=0):
    return np.asarray(k, dtype=U) * U(step) + U(b)


def unit(x):
    return np.asarray(x, dtype=np.float64) / 2.0**64


def dbe(k):
    return np.mod(np.log2(2 * np.asarray(k, dtype=np.float64) + 1), 1.0)


# ---------------------------------------------------------------- J0
def j0():
    n = 65536 + 64
    k = np.arange(n)
    arms = {"golden": unit(rot(k, GOLD)), "sqrt2": unit(rot(k, ROOT2)), "vdc": unit(vdc(k)),
            "vdc-scrambled": unit(owen(vdc(k), key("j0"))), "deBruijn-Erdos": dbe(k)}
    ws = [2, 3, 5, 8, 13, 16, 21, 32, 64]
    print("J0  least gap in w items in a row, times w, worst over 65,536 starts")
    print(f"{'arm':>16} " + " ".join(f"w={w:<5d}" for w in ws) + "  worst")
    worst = {}
    for name, x in arms.items():
        near = np.full((65,), np.inf)  # least distance at lag n over every start
        for lag in range(1, 64):
            d = np.abs(x[lag:] - x[:-lag])
            near[lag] = np.minimum(d, 1 - d)[:65536].min()
        row = [w * near[1:w].min() for w in ws]
        worst[name] = min(row)
        print(f"{name:>16} " + " ".join(f"{v:7.4f}" for v in row) + f"  {worst[name]:.4f}")
    a = np.arange(1, 200001) / 400000.0
    d = np.min([n_ * np.abs(n_ * a - np.rint(n_ * a)) for n_ in range(1, 2001)], axis=0)
    print(f"best constant step of 200,000 over n <= 2000, no angle assumed: {a[d.argmax()]:.6f} "
          f"(1/phi^2 = {1 / PHI**2:.6f}), guarantee {d.max():.5f}")
    print("J0", "HOLDS" if max(worst, key=worst.get) == "golden" else "FAILS")


# ---------------------------------------------------------------- J1
def reply_lengths():
    import gzip
    with gzip.open(os.path.join(ROOT, "evidence/mem/corpus-c1/corpus.txt.gz"), "rt") as f:
        return [int(line.split()[2]) for line in f if line.startswith("req ")]


def series():
    cuts, out = reply_lengths(), {}
    for tag, path in (("inf1", "evidence/m1/inf1/sitting/raw.jsonl"), ("inf1d", "evidence/m1/inf1d/raw.jsonl")):
        rows = [json.loads(line) for line in open(os.path.join(ROOT, path))]
        for arm in sorted({r["arm"] for r in rows}):
            mine = [r for r in rows if r["arm"] == arm]
            for version in ("recorded", "cut"):
                xs, page = [], []
                for i, r in enumerate(mine):
                    t = np.diff(np.array([r["sent_ns"]] + r["chunk_ns"], dtype=np.float64)) / 1e6
                    if version == "cut":
                        t = t[:max(8, cuts[i % len(cuts)])]
                    xs.append(t)
                    page.append((r["usage"]["prompt_tokens"] + np.arange(len(t))) % 64 == 0)
                out[f"{tag}/{arm}/{version}"] = (np.concatenate(xs), np.concatenate(page))
    return out


def keeps(arm, n, m, rep):
    k, lim = np.arange(n), U((1 << 64) // m)
    if arm == "golden":
        return rot(k, GOLD, key("b", rep)) < lim
    if arm == "sqrt2":
        return rot(k, ROOT2, key("b", rep)) < lim
    if arm == "hash":
        return mix(k.astype(U) ^ U(key("h", rep))) < lim
    if arm == "vdc-scrambled":
        return owen(vdc(k), key("o", rep), 8) < lim
    if arm.startswith("step:"):  # attack only
        return rot(k, int(arm[5:]), key("b", rep)) < lim
    m += arm == "every-m+1"
    return (k + key("e", rep) % m) % m == 0


ARMS1 = ["golden", "hash", "vdc-scrambled", "sqrt2", "every-m", "every-m+1"]


def p95(v):
    i = math.ceil(0.95 * len(v)) - 1
    return np.partition(v, i)[i]


def j1_one(args):
    name, x, page, reps, ms, arms = args
    n, res = len(x), {}
    c = np.concatenate([[0.0], np.cumsum(x)])
    wins = {w: np.arange(0, n - w + 1, w // 4) for w in (512, 2048, 8192)}
    truth95 = [p95(x[s:s + 8192]) for s in wins[8192]]
    ratio = x[page].mean() / x[~page].mean()
    for arm in arms:
        for m in ms:
            err, gap = {q: [] for q in ("w512", "w2048", "w8192", "p95", "page")}, 0
            for rep in range(reps):
                keep = keeps(arm, n, m, rep)
                cx, ck = (np.concatenate([[0.0], np.cumsum(v)]) for v in (x * keep, keep))
                for w, s in wins.items():
                    got, true = ck[s + w] - ck[s], (c[s + w] - c[s]) / w
                    est = np.where(got > 0, (cx[s + w] - cx[s]) / np.maximum(got, 1), 0)
                    err[f"w{w}"].append(np.where(got > 0, est / true - 1, 1) ** 2)
                e = []
                for s, t in zip(wins[8192], truth95):
                    v = x[s:s + 8192][keep[s:s + 8192]]
                    e.append((p95(v) / t - 1) ** 2 if len(v) else 1.0)
                err["p95"].append(e)
                a, b = x[keep & page], x[keep & ~page]
                err["page"].append([(a.mean() / b.mean() / ratio - 1) ** 2 if len(a) and len(b) else 1.0])
                gap = max(gap, np.diff(np.flatnonzero(keep)).max(initial=0) / m)
            for q, v in err.items():
                v = np.concatenate([np.ravel(z) for z in v])
                if len(v):  # a series shorter than the window has no such window (repair after the first run, §3.7.13)
                    res[name, arm, m, q] = math.sqrt(np.mean(v))
            res[name, arm, m, "gap"] = gap
    return res


def j1(reps=32, ms=(4, 8, 16, 32, 64), only=None):
    from multiprocessing import Pool
    data = series()
    jobs = [(k, *v, reps, ms, ARMS1) for k, v in data.items() if only is None or k in only]
    res = {}
    with Pool(4) as pool:
        for r in pool.imap_unordered(j1_one, jobs):
            res.update(r)
    names, qs = [j[0] for j in jobs], ["w512", "w2048", "w8192", "p95", "page"]
    gm = lambda v: math.exp(np.mean(np.log(np.maximum(v, 1e-12))))
    print("J1  series (steps):", ", ".join(f"{k} {len(data[k][0])}" for k in names))
    print("geometric mean of the relative RMS error, by query, then over all; largest gap in units of m")
    print(f"{'arm':>14} " + " ".join(f"{q:>8}" for q in qs) + f" {'ALL':>8} {'gap':>6}")
    score = {}
    for arm in ARMS1:
        by = [[res[s, arm, m, q] for s in names for m in ms if (s, arm, m, q) in res] for q in qs]
        score[arm], by = gm(np.concatenate(by)), [gm(v) for v in by]
        print(f"{arm:>14} " + " ".join(f"{v:8.4f}" for v in by)
              + f" {score[arm]:8.4f} {max(res[s, arm, m, 'gap'] for s in names for m in ms):6.2f}")
    print("golden's error over each arm's, by rate 1/m, and by version of the series")
    for arm in ARMS1[1:]:
        r = lambda ss, mm: gm([res[s, "golden", m, q] / res[s, arm, m, q] for s in ss for m in mm for q in qs
                               if (s, arm, m, q) in res])
        print(f"{arm:>14} " + " ".join(f"m={m}:{r(names, [m]):.3f}" for m in ms) + "  "
              + " ".join(f"{v}:{r([s for s in names if s.endswith(v)], ms):.3f}" for v in ("recorded", "cut")))
    g = score["golden"]
    a, b, c = g / score["hash"], g / min(score["vdc-scrambled"], score["sqrt2"]), g / score["every-m"]
    print(f"(a) over hash {a:.3f} (<= 0.90)  (b) over the best with the same properties {b:.3f} (<= 1.05)  "
          f"(c) over every m-th {c:.3f} (<= 1.05)")
    print("J1", "PASS" if a <= 0.90 and b <= 1.05 and c <= 1.05 else "FAIL")


def longest_wait(a, lo=1 / 64, hi=0.5, grid=2000):
    """Largest (longest wait between kept steps) x (rate) over the rates lo..hi, step `a`, by the three-gap theorem:
    the waits are p, q and p + q, the first n with frac(n a) < rate and with frac(-n a) < rate."""
    n = np.arange(1, 4001)
    up, down = np.mod(n * a, 1), np.mod(-n * a, 1)
    rates = np.geomspace(lo, hi, grid)
    p, q = (1 + (v[None] < rates[:, None]).argmax(1) for v in (up, down))
    seen = (up.min() < rates) & (down.min() < rates)
    return float(((p + q) * rates).max()) if seen.all() else math.inf


def attack(reps=8, ms=(4, 8, 16, 32, 64)):
    """AFTER J1's verdict, not preregistered: is golden special, and does the win outlive the first steps?"""
    from multiprocessing import Pool
    data, cuts = series(), reply_lengths()
    rng = np.random.default_rng(SEED + 2)
    steps = [f"step:{int(v) | 1}" for v in rng.integers(0, 2**63, 100, dtype=np.uint64) * U(2)]
    kinds = {"all steps": data, "first step of each stream set aside": {}}
    for k, (x, page) in data.items():
        tag, arm, version = k.split("/")
        path = "evidence/m1/inf1/sitting/raw.jsonl" if tag == "inf1" else "evidence/m1/inf1d/raw.jsonl"
        rows = [r for r in map(json.loads, open(os.path.join(ROOT, path))) if r["arm"] == arm]
        n = [len(r["chunk_ns"]) if version == "recorded" else min(len(r["chunk_ns"]), max(8, cuts[i % len(cuts)]))
             for i, r in enumerate(rows)]
        rest = np.ones(len(x), dtype=bool)
        rest[np.concatenate([[0], np.cumsum(n)[:-1]])] = False
        assert sum(n) == len(x)
        kinds["first step of each stream set aside"][k] = (x[rest], page[rest])
    waits = [longest_wait(i / 2000 + 1e-6 * math.pi, grid=300) for i in range(1, 1000)]
    print(f"longest wait between kept steps x rate, over every rate 1/64..1/2: golden {longest_wait(1 / PHI**2):.3f}, sqrt2 "
          f"{longest_wait(math.sqrt(2) - 1):.3f}; best of 999 steps {min(waits):.3f}, at {(1 + int(np.argmin(waits))) / 2000:.4f} turns; "
          "a coin has no bound")
    for kind, d in kinds.items():
        jobs = [(k, *v, reps, ms, ARMS1 + steps) for k, v in d.items()]
        res = {}
        with Pool(4) as pool:
            for r in pool.imap_unordered(j1_one, jobs):
                res.update(r)
        for part in ("recorded", "cut"):
            score = {}
            for arm in ARMS1 + steps:
                v = [e for (s, a, m, q), e in res.items() if a == arm and q != "gap" and s.endswith(part)]
                score[arm] = math.exp(np.mean(np.log(np.maximum(v, 1e-12))))
            rnd = sorted(score[a] for a in steps)
            print(f"{kind}, {part}: golden beats {sum(v > score['golden'] for v in rnd)} of 100 random constant steps "
                  f"(golden over their best {score['golden'] / rnd[0]:.3f}, over their median {score['golden'] / rnd[50]:.3f}); golden over "
                  + ", ".join(f"{a} {score['golden'] / score[a]:.3f}" for a in ARMS1[1:]))
        cells = sorted({(s, m, q) for (s, _, m, q) in res if q != "gap"})  # what the theorem speaks of: the worst case
        best = {c: min(res[c[0], a, c[1], c[2]] for a in steps) for c in cells}
        worst = {a: max(res[c[0], a, c[1], c[2]] / best[c] for c in cells) for a in ARMS1 + steps}
        print(f"{kind}, worst cell over the best random step there: golden {worst['golden']:.2f}, ahead of "
              f"{sum(worst[a] > worst['golden'] for a in steps)} of 100 random steps; "
              + ", ".join(f"{a} {worst[a]:.2f}" for a in ARMS1[1:]))


# ---------------------------------------------------------------- J3
def weight(d, n):
    return (1 + np.cos(d)) ** n


def share_const(alpha, n, h):
    """Mean share of others over the h newest items, constant steps `alpha` (turns); the exact infinite sum."""
    lam, ages = 1 - 1 / h, np.arange(h)
    x = 2 * np.pi * np.asarray(alpha)[:, None]
    z = np.zeros((len(alpha), h))
    for q in range(n + 1):
        a = math.comb(2 * n, n - q) / 2.0**n * (1 if q == 0 else 2)
        z += a * np.real(np.exp(-1j * q * x * ages) / (1 - lam * np.exp(1j * q * x)))
    return np.mean(1 - lam**ages * 2.0**n / (z + 1e-3 * h), axis=1)


def share_seq(theta, n, h, at):
    """The same for any sequence of phases (radians), averaged over the moments `at`."""
    lam, back, out = 1 - 1 / h, 16 * h, []
    for t in at:
        ages = np.arange(min(back, t + 1))
        th = theta[t - ages]
        z = (weight(th[:h, None] - th[None, :], n) + 1e-3) @ lam**ages
        out.append(np.mean(1 - lam ** np.arange(h) * 2.0**n / z))
    return float(np.mean(out))


def greedy(n, h, writes=1500, grid=4096):
    table = weight(2 * np.pi * np.arange(grid) / grid, n)
    z, lam, out = np.zeros(grid), 1 - 1 / h, np.zeros(writes, dtype=int)
    for t in range(writes):
        out[t] = i = int(z.argmin())
        z = lam * z + np.roll(table, i)
    return out / grid


def j3(ns=(2, 4, 8, 16, 32), hs=(4, 8, 16, 32, 64)):
    k = np.arange(8192)
    fixed = {"golden": 1 / PHI**2, "sqrt2": math.sqrt(2) - 1, "sqrt3": math.sqrt(3) - 1,
             "0.1rad": 0.1 / (2 * math.pi), "0.05rad": 0.05 / (2 * math.pi)}
    seqs = {"vdc": unit(vdc(k)), "deBruijn-Erdos": dbe(k)}
    rng = np.random.default_rng(SEED)
    at = rng.integers(4096, 8192, 24)
    rand = [rng.random(8192) for _ in range(32)]
    names = list(fixed) + ["1/(2n+1)"] + list(seqs) + ["random", "greedy"]
    worst, settled = {a: 0.0 for a in names}, 0
    print("J3  share of others over the best constant step's; greedy's turn in degrees (median, share within 10 of 137.5)")
    print(f"{'n':>3}{'H':>4} {'tuned':>7} {'step':>7} " + " ".join(f"{a[:9]:>9}" for a in names) + "   turn")
    scan = np.arange(4001) / 8000.0
    for n in ns:
        for h in hs:
            e = share_const(scan, n, h)
            best, row = e.min(), {}
            for a, s in fixed.items():
                row[a] = share_const([s], n, h)[0]
            row["1/(2n+1)"] = share_const([1 / (2 * n + 1)], n, h)[0]
            for a, s in seqs.items():
                row[a] = share_seq(2 * np.pi * s, n, h, at)
            row["random"] = float(np.mean([share_seq(2 * np.pi * s, n, h, at[:2]) for s in rand]))
            g = greedy(n, h)
            row["greedy"] = share_seq(2 * np.pi * g, n, h, at % 300 + 1200)
            turn = np.abs((np.diff(g)[-300:] + 0.5) % 1 - 0.5) * 360
            near = float(np.mean(np.abs(turn - 137.508) <= 10))
            settled += abs(np.median(turn) - 137.508) <= 5 and near >= 0.8
            for a in names:
                worst[a] = max(worst[a], row[a] / best)
            print(f"{n:>3}{h:>4} {best:7.4f} {scan[e.argmin()]:7.4f} "
                  + " ".join(f"{row[a] / best:9.3f}" for a in names) + f"   {np.median(turn):6.1f} {near:.2f}")
    print(f"{'worst':>7} {'':>15} " + " ".join(f"{worst[a]:9.3f}" for a in names))
    rivals = {a: v for a, v in worst.items() if a != "greedy"}
    ok = min(rivals, key=rivals.get) == "golden" and worst["golden"] <= 1.25
    print("J3", "PASS (conditional)" if ok else "FAIL")
    print(f"EMERGENCE {'YES' if settled >= 13 else 'NO'}: greedy settles at 137.5 degrees in {settled} of {len(ns) * len(hs)} cells")


# ---------------------------------------------------------------- J4
MODEL, REV = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
CODES, TEMP, CAP, BITS = 128, 0.7, 96, 320
ASK = "\nWrite one short line of arithmetic, then the answer as '#### <number>'."


def number(text):
    tail = text.split("####")[-1] if "####" in text else text
    found = re.findall(r"-?\d[\d,]*\.?\d*", tail)
    if not found:
        return "none"
    pick = found[0] if "####" in text else found[-1]
    v = float(pick.replace(",", ""))
    return str(int(v)) if v == int(v) else str(v)


def bank(out, path, lo, hi):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16).eval()
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    raw = open(path, "rb").read()
    rows, one = raw.decode().splitlines(), 1 << BITS
    done = {"model": MODEL, "revision": REV, "questions_sha256": hashlib.sha256(raw).hexdigest(), "codes": CODES,
            "temperature": TEMP, "cap": CAP, "bank": []}
    for q in range(lo, hi):
        item = json.loads(rows[q])
        ids = tok.apply_chat_template([{"role": "user", "content": item["question"] + ASK}],
                                      add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
        u = [(m * one + int.from_bytes(hashlib.sha256(f"{SEED}/{q}/{m}".encode()).digest(), "big") * (one >> 256))
             // CODES for m in range(CODES)]
        said, live = [[] for _ in u], list(range(CODES))
        with torch.inference_mode():
            o = model(ids, use_cache=True, logits_to_keep=1)
            cache = o.past_key_values
            cache.batch_repeat_interleave(CODES)
            logits = o.logits[:, -1].expand(CODES, -1)
            for _ in range(CAP):
                cum = torch.softmax(logits.double() / TEMP, -1).cumsum(-1)
                cum = cum / cum[:, -1:]
                at = torch.tensor([[u[m] / one] for m in live], dtype=torch.float64)
                t = torch.searchsorted(cum, at, right=True).clamp_(max=cum.shape[1] - 1)
                top = cum.gather(1, t)[:, 0].tolist()
                low = torch.where(t > 0, cum.gather(1, (t - 1).clamp_(min=0)), 0.0)[:, 0].tolist()
                stay = []
                for i, m in enumerate(live):
                    a, b = int(low[i] * 2.0**60) << (BITS - 60), int(top[i] * 2.0**60) << (BITS - 60)
                    u[m] = min(max((u[m] - a) * one // max(b - a, 1), 0), one - 1)
                    token = int(t[i, 0])
                    if token not in stop:
                        said[m].append(token)
                        stay.append(i)
                if not stay:
                    break
                if len(stay) < len(live):
                    live, t = [live[i] for i in stay], t[stay]
                    cache.batch_select_indices(torch.tensor(stay))
                o = model(t, past_key_values=cache, use_cache=True)
                cache, logits = o.past_key_values, o.logits[:, -1]
        gold = item["answer"].split("####")[-1].strip().replace(",", "")
        texts = [tok.decode(s) for s in said]
        done["bank"].append({"q": q, "gold": number("#### " + gold), "answers": [number(x) for x in texts],
                             "tokens": [len(s) for s in said],
                             "text_sha256": hashlib.sha256("\0".join(texts).encode()).hexdigest()})
        with open(out, "w") as f:
            json.dump(done, f)
        print(f"question {q}: {sum(map(len, said))} tokens", file=sys.stderr, flush=True)


def j4(paths):
    items = sorted((r for p in paths for r in json.load(open(p))["bank"]), key=lambda r: r["q"])
    top, k, shifts = 32, np.arange(32), (np.arange(CODES) + 0.5) / CODES
    codes = {"golden": [unit(rot(k, GOLD))], "sqrt2": [unit(rot(k, ROOT2))], "vdc": [unit(vdc(k))],
             "vdc-scrambled": [unit(owen(vdc(k), key("j4", i))) for i in range(16)], "i/32 in order": [k / 32.0]}
    cells = {a: np.concatenate([np.floor(CODES * ((x[None] + shifts[:, None]) % 1)).astype(int) for x in xs])
             for a, xs in codes.items()}
    cells["i/n (bound)"] = None
    cells["independent"] = np.random.default_rng(SEED).integers(0, CODES, (2000, top))
    ns = np.arange(2, top + 1)
    sq = {a: np.zeros((len(items), len(ns))) for a in cells}
    vote = {a: np.zeros((len(items), len(ns))) for a in cells}
    seen = {a: np.zeros((len(items), len(ns))) for a in cells}
    dist = {a: np.zeros((len(items), len(ns))) for a in cells}  # after the verdict: error over every answer, not only the right one
    for qi, r in enumerate(items):
        labels = sorted(set(r["answers"]))
        lab = np.array([labels.index(a) for a in r["answers"]])
        right = np.array([a == r["gold"] for a in labels], dtype=float)
        mean = right[lab].mean()
        for a, c in cells.items():
            for ni, n in enumerate(ns):
                cc = np.floor(CODES * ((np.arange(n)[None] / n + shifts[:, None]) % 1)).astype(int) if c is None else c[:, :n]
                got = lab[cc]
                sq[a][qi, ni] = mean * (1 - mean) / n if a == "independent" else np.mean((right[got].mean(1) - mean) ** 2)
                count = (got[:, :, None] == np.arange(len(labels))).sum(1)
                first = np.where(count > 0, (got[:, :, None] == np.arange(len(labels))).argmax(1), n)
                pick = (count * (n + 1) - first).argmax(1)
                vote[a][qi, ni] = right[pick].mean()
                seen[a][qi, ni] = (count > 0).sum(1).mean()
                share = np.bincount(lab) / CODES
                dist[a][qi, ni] = (1 - share @ share) / n if a == "independent" else np.mean(((count / n - share) ** 2).sum(1))
    ind = sq["independent"]
    g = lambda a, w: math.exp(np.mean(np.log((w @ sq[a]) / (w @ ind))))
    one, rng = np.ones(len(items)), np.random.default_rng(SEED + 1)
    boots = [np.bincount(rng.integers(0, len(items), len(items)), minlength=len(items)) for _ in range(2000)]
    print(f"J4  {len(items)} questions, {CODES} replies each; share right {np.mean([[a == r['gold'] for a in r['answers']] for r in items]):.3f}; "
          f"different answers a question {np.mean([len(set(r['answers'])) for r in items]):.1f}; tokens {sum(sum(r['tokens']) for r in items)}")
    print(f"{'arm':>14} {'G':>6} {'95% interval':>15} {'worst n':>8} {'vote 2..32':>10} {'n=8':>6} {'n=32':>6} {'seen n=8':>8}")
    score = {}
    for a in cells:
        score[a], b = g(a, one), sorted(g(a, w) for w in boots) if a != "independent" else [1.0] * 2000
        r = (one @ sq[a]) / (one @ ind)
        print(f"{a:>14} {score[a]:6.3f} [{b[50]:.3f}, {b[1949]:.3f}] {r.max():8.3f} {vote[a].mean():10.4f} "
              f"{vote[a][:, 6].mean():6.3f} {vote[a][:, 30].mean():6.3f} {seen[a][:, 6].mean():8.2f}")
        if a == "golden":
            high = b[1949]
    rival = min(("sqrt2", "vdc", "vdc-scrambled"), key=score.get)
    b = sorted(g("golden", w) / g(rival, w) for w in boots)
    ratio = score["golden"] / score[rival]
    print(f"golden over {rival} (the best that does not know the count): {ratio:.3f} [{b[50]:.3f}, {b[1949]:.3f}] (<= 1.05)")
    after = {a: math.exp(np.mean(np.log((one @ dist[a]) / (one @ dist["independent"])))) for a in cells}
    print("after the verdict, the same ratio over the whole spread of answers: " + ", ".join(f"{a} {v:.3f}" for a, v in after.items()))
    print(f"replies cut at {CAP} tokens: {np.mean([t >= CAP for r in items for t in r['tokens']]):.3f}; questions never answered right: "
          f"{sum(r['gold'] not in r['answers'] for r in items)} of {len(items)}")
    print("J4", "PASS" if score["golden"] <= 0.90 and high < 1 and ratio <= 1.05 else "FAIL")


def smoke():
    """The parts, on inputs no verdict reads."""
    k = np.arange(4096)
    assert abs(GOLD - 2**64 / PHI) < 2**12 and ROOT2 & 1
    assert len(set((owen(vdc(k), 7) >> U(52)).tolist())) == 4096  # still one point in each 1/4096
    for a in ARMS1[:4]:
        fine, coarse = keeps(a, 4096, 4, 0), keeps(a, 4096, 16, 0)
        assert not np.any(coarse & ~fine) and abs(fine.mean() - 0.25) < 0.04, a
    x = 0.3
    direct = share_seq(2 * np.pi * np.mod(x * k, 1), 3, 5, [4000])
    assert abs(direct - share_const([x], 3, 5)[0]) < 1e-5
    assert (number("a 3\n#### 1,200"), number("so 7.0"), number("x")) == ("1200", "7", "none")
    print("smoke ok")


if __name__ == "__main__":
    np.seterr(over="ignore")
    a = sys.argv[1:]
    if a[:1] == ["bank"] and len(a) == 5:
        bank(a[1], a[2], int(a[3]), int(a[4]))
    elif a[:1] == ["j4"] and len(a) > 1:
        j4(a[1:])
    elif len(a) == 1 and a[0] in ("j0", "j1", "attack", "j3", "smoke"):
        {"j0": j0, "j1": j1, "attack": attack, "j3": j3, "smoke": smoke}[a[0]]()
    else:
        sys.exit(__doc__.splitlines()[-1])
