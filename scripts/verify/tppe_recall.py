#!/usr/bin/env python3
"""P-9 (ONE_MIND §3.7.13): is the TPPE construction a good ADDRESS for recall? Model-free.

Provenance: written in this repository (2026-12-26, thread "Research and redesign the toroidal kernel").
Standard library and numpy only. R5 ports the arithmetic of PLE-Harness runtime/globalmind-runtime/src/tppe_page.rs
(read-only source); the HC-res score ports Dynanic-Hyperbolic-Neural-Graph src/core/resonance.ts (read-only source).

PREREGISTERED 2026-12-26, committed and pushed before the first run. Nothing below the line
"# ---- run ----" changes the criterion; a change to the criterion is a new block in §3.7.13.

Hypothesis under test (raised by the owner as a question, 2026-12-26 00:27Z, "I think the tppe may
be for address assignment in the Lorentz manifold and for recall? Thoughts"; not a ruling): TPPE's
job is to give stored items addresses on H3 x T2 (position on the torus clock, content on the sheet,
§3.7.13 P-4) from which they are recalled, not to stand in for RoPE inside a trained model's
attention. A model-free test is used because a test inside a RoPE-trained model cannot judge an
encoding the model was not trained with (owner, 00:35Z).

STORE. M = 2048 items at positions 0..M-1. Each item has a content vector c in R^16 and a depth.
  TREE content: a lineage tree, branching 5, depths 1..4 (5 + 25 + 125 + 625 = 780 nodes);
    c(node) = c(parent) + 0.6^(d-1) g / 4, g ~ N(0, I16), c(root) = 0; each item draws a node
    uniformly (so contents repeat at different positions) and adds N(0, 0.02^2) jitter.
  CLUSTER content: 64 centres g ~ N(0, I16), items = centre + N(0, 0.3^2) per coordinate; depth 1.
  Content address: direction e = normalise(P c), P a fixed 3 x 16 Gaussian matrix; radius u = 0.7 d.
POSITION ADDRESS, two phases, the same span for both (slowest rate w = 2 pi / (M + 1)):
  CLOCK  (the 2:1 clock of C-1 at rest): (2 w n, w n).
  LADDER (two channels of a RoPE-style ladder, top rate 1 rad): (1.0 n, w n).
ARMS (content geometry x position): HC = H3 sheet + CLOCK (the reading under test), HL = H3 + LADDER,
  EC = Euclidean point u e in R^3 + CLOCK, EL = Euclidean + LADDER.
  HC-res = HC scored by the superposition of the owner's DNHG repo (Dynanic-Hyperbolic-Neural-Graph
  src/core/resonance.ts, read 2026-12-26) instead of a convex mix: D = dc * f(r), r = phi-weighted mean
  of cos(phase difference) (weights phi^(-i/2), squared), f(r) = max(0.05, 1 - 0.95 max(0, r)^3), its
  defaults. With no content factor (POSITION cue) D = f(r); with no position factor D = dc.
  Controls: HC-rd = HC with content directions permuted among items; HC-rp = HC with positions permuted.
  Content distance: H3 d_H = arccosh(cosh u1 cosh u2 - sinh u1 sinh u2 e1.e2), or Euclidean |u1 e1 - u2 e2|.
  Position distance: flat-torus geodesic sqrt(wrap(d1)^2 + wrap(d2)^2) (the paper's metric).
  Joint: d^2 = (dc / sc)^2 + (dp / sp)^2, sc and sp the median of each factor over 20,000 seeded store
  pairs, computed per arm. No other weighting is tried.
CUES. Q = 1000 seeded target items per cell. Content cue: c + N(0, sc_noise^2) per coordinate, depth
  given exactly. Position cue: each phase + N(0, sp_noise^2) rad. Cue types: JOINT (both factors),
  CONTENT (content factor only), POSITION (position factor only).
CELLS (16): for each content kind, JOINT at sc_noise in {0.05, 0.2} x sp_noise in {0.05, 0.3},
  CONTENT at sc_noise in {0.05, 0.2}, POSITION at sp_noise in {0.05, 0.3}.
METRIC. hit@10: the target is among the 10 nearest stored items (a tie with the target counts against
  it: rank = items strictly nearer + items at equal score) (an address returns a shortlist; the
  payload check picks). hit@1 is reported, not judged. A difference between two arms in a cell is
  AHEAD/BEHIND when it is at least 0.01 and the 95% paired bootstrap interval (2,000 resamples over
  queries) excludes 0; otherwise LEVEL.

VERDICTS (each read only as written here):
  R3 (sanity, read first). HC is AHEAD of HC-rd in all 4 CONTENT cells. If not, the harness is wrong:
     STOP, no other verdict is read.
  R1 (does the hyperbolic sheet help the content address?). HC against EC over the 12 cells with a
     content factor (JOINT and CONTENT, both kinds). HOLDS if HC is AHEAD in >= 4 of the 6 TREE cells
     and BEHIND in none of the 12. FAILS if HC is BEHIND in >= 2 of the 12, or AHEAD in <= 1 of the
     6 TREE cells. Otherwise MIXED. Caveat fixed now: TREE content favours a hyperbolic space by
     construction; R1 asks whether a 3-number sheet address realises that, not whether real content is
     a tree.
  R2 (is the 2:1 clock a good position address?). HC against HL over the 4 POSITION cells. CLOCK HOLDS
     if HC is AHEAD in >= 3 of 4; LADDER HOLDS if HL is AHEAD in >= 3 of 4; otherwise MIXED. JOINT
     cells are reported, not judged.
  R4 (superposition or mix for the joint score?). HC-res against HC over the 8 JOINT cells.
     RESONANCE HOLDS if HC-res is AHEAD in >= 5 of 8; MIX HOLDS if BEHIND in >= 5; otherwise MIXED.
  R5 (moved pages, exact check). A port of the arithmetic of PLE-Harness
     runtime/globalmind-runtime/src/tppe_page.rs (`rotate_pairs`, `encode_at`, `relocate_key`; f32
     words, f64 arithmetic, 32 rotary pairs, radial scale 1 + 0.05 r, arms two_angle_v2 and
     multiscale_spiral_v3 with base 1e4). It is a port, not the Rust build. States: unwrapped phases
     (0.1 n, 0.05 n) and Poincare radius n / (n + 500), n in 0..4095 (a stand-in: relocation depends
     only on the state's values). 1,000 seeded keys, N(0,1) as f32. Measured per arm:
     (a) one move a -> b against a fresh encode at b: share of f32 words equal, largest difference
         in units in the last place (ulp of the fresh word);
     (b) a chain of 100 moves through seeded states ending at b, the same two numbers;
     (c) a round trip a -> b -> a against the word encoded at a.
     EXACT if (a) and (c) give 100% equal words; otherwise NOT EXACT, with the numbers.
PREDICTIONS (the author's, written before the run): R3 passes. R1 HOLDS on TREE and is LEVEL on
  CLUSTER at CONTENT cue (a constant radius makes d_H a monotone function of the chord, so the content
  ranking is identical), so overall HOLDS. R2: LADDER HOLDS (P-8 found the top rate sets resolution;
  the clock's fast hand only doubles the slow one). R4: MIXED (two phases give a broad resonance, so the
  fold helps where position noise is small and not where it is large). R5: NOT EXACT in f32 words for both arms, (a)
  within 4 ulp, (b) larger than (a), (c) not bitwise.
WHAT A RESULT DOES NOT SHOW: anything about real content, about TPPE inside attention (that needs a
  model trained with it), about the step-turned direction (a cue carries phases, not a position count,
  so the turn cannot be undone at query time and is not tested), or about speed.
"""
import math
import sys

import numpy as np

M, Q, PAIRS_STORE = 2048, 1000, 20000
W = 2 * math.pi / (M + 1)
SEED = 20261226


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def make_content(kind, rng):
    if kind == "TREE":
        nodes, depth = [np.zeros(16)], [0]
        frontier = [0]
        for d in range(1, 5):
            nxt = []
            for p in frontier:
                for _ in range(5):
                    nodes.append(nodes[p] + 0.6 ** (d - 1) * rng.standard_normal(16) / 4)
                    depth.append(d)
                    nxt.append(len(nodes) - 1)
            frontier = nxt
        nodes, depth = np.array(nodes[1:]), np.array(depth[1:])
        pick = rng.integers(0, len(nodes), M)
        return nodes[pick] + rng.normal(0, 0.02, (M, 16)), depth[pick].astype(float)
    centres = rng.standard_normal((64, 16))
    pick = rng.integers(0, 64, M)
    return centres[pick] + rng.normal(0, 0.3, (M, 16)), np.ones(M)


def directions(c, P):
    v = c @ P.T
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def d_content(geom, u1, e1, u2, e2):
    if geom == "H":
        dot = np.clip(np.sum(e1 * e2, axis=-1), -1, 1)
        arg = np.cosh(u1) * np.cosh(u2) - np.sinh(u1) * np.sinh(u2) * dot
        return np.arccosh(np.maximum(arg, 1.0))
    return np.linalg.norm(u1[..., None] * e1 - u2[..., None] * e2, axis=-1)


def phases(scheme, n):
    n = np.asarray(n, dtype=float)
    return np.stack([2 * W * n, W * n], -1) if scheme == "CLOCK" else np.stack([1.0 * n, W * n], -1)


def d_pos(p1, p2):
    d = (p1 - p2 + math.pi) % (2 * math.pi) - math.pi
    return np.sqrt(np.sum(d * d, axis=-1))


PHI = (1 + 5 ** 0.5) / 2


def resonance(p1, p2):
    w = np.array([PHI ** (-i / 2) for i in range(p1.shape[-1])]) ** 2
    return np.sum(w * np.cos(p1 - p2), axis=-1) / w.sum()


def regulator(r):
    return np.maximum(0.05, 1 - 0.95 * np.maximum(0.0, r) ** 3)


def boot(a, b, rng):
    diff = a.astype(float) - b.astype(float)
    idx = rng.integers(0, len(diff), (2000, len(diff)))
    m = diff[idx].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    mean = diff.mean()
    if abs(mean) >= 0.01 and (lo > 0 or hi < 0):
        return ("AHEAD" if mean > 0 else "BEHIND"), mean, lo, hi
    return "LEVEL", mean, lo, hi


def recall_cells():
    rng = np.random.default_rng(SEED)
    P = rng.standard_normal((3, 16))
    out = {}
    for kind in ("TREE", "CLUSTER"):
        c, depth = make_content(kind, rng)
        u = 0.7 * depth
        e = directions(c, P)
        perm_dir = rng.permutation(M)
        perm_pos = rng.permutation(M)
        pos = np.arange(M)
        arms = {
            "HC": ("H", "CLOCK", e, pos), "HL": ("H", "LADDER", e, pos),
            "EC": ("E", "CLOCK", e, pos), "EL": ("E", "LADDER", e, pos),
            "HC-res": ("H", "CLOCK", e, pos),
            "HC-rd": ("H", "CLOCK", e[perm_dir], pos), "HC-rp": ("H", "CLOCK", e, pos[perm_pos]),
        }
        pi_ = rng.integers(0, M, PAIRS_STORE)
        pj_ = rng.integers(0, M, PAIRS_STORE)
        scale = {}
        for name, (g, s, ee, pp) in arms.items():
            ph = phases(s, pp)
            sc = np.median(d_content(g, u[pi_], ee[pi_], u[pj_], ee[pj_]))
            sp = np.median(d_pos(ph[pi_], ph[pj_]))
            scale[name] = (sc, sp, ph)
        cells = [("JOINT", a, b) for a in (0.05, 0.2) for b in (0.05, 0.3)]
        cells += [("CONTENT", a, None) for a in (0.05, 0.2)] + [("POSITION", None, b) for b in (0.05, 0.3)]
        for ci, (cue, scn, spn) in enumerate(cells):
            crng = np.random.default_rng([SEED, ci, 0 if kind == "TREE" else 1])
            tgt = crng.integers(0, M, Q)
            cnoise = crng.standard_normal((Q, 16))
            pnoise = crng.standard_normal((Q, 2))
            res = {}
            for name, (g, s, ee, pp) in arms.items():
                sc, sp, ph = scale[name]
                # the cue is made from the TRUE item, then read in the arm's own address
                qe = directions(c[tgt] + (scn or 0) * cnoise, P) if scn is not None else None
                qph = phases(s, pp[tgt]) + (spn or 0) * pnoise if spn is not None else None
                if name == "HC-res":
                    score = np.ones((Q, M))
                    if qe is not None:
                        score = d_content(g, u[tgt][:, None], qe[:, None, :], u[None, :], ee[None, :, :])
                    if qph is not None:
                        score = score * regulator(resonance(qph[:, None, :], ph[None, :, :]))
                    t = score[np.arange(Q), tgt][:, None]
                    rank = np.sum(score < t, axis=1) + np.sum(score == t, axis=1) - 1
                    res[name] = (rank < 10, rank < 1)
                    continue
                d2 = np.zeros((Q, M))
                if qe is not None:
                    dc = d_content(g, u[tgt][:, None], qe[:, None, :], u[None, :], ee[None, :, :])
                    d2 += (dc / sc) ** 2
                if qph is not None:
                    dp = d_pos(qph[:, None, :], ph[None, :, :])
                    d2 += (dp / sp) ** 2
                t = d2[np.arange(Q), tgt][:, None]
                rank = np.sum(d2 < t, axis=1) + np.sum(d2 == t, axis=1) - 1
                res[name] = (rank < 10, rank < 1)
            out[(kind, cue, scn, spn)] = res
    return out


# ---- moved pages (port of tppe_page.rs) ----
PAIRS = 32


def state(n):
    return 0.1 * n, 0.05 * n, n / (n + 500.0)


def pair_angles(arm, st):
    f, s, _ = st
    k = np.arange(PAIRS)
    if arm == "two_angle_v2":
        ph = np.array([f % (2 * math.pi), s % (2 * math.pi)])
        return ph[k % 2]
    base = np.where(k % 2 == 0, f, s)
    return base * 1.0e4 ** (-(k // 2) / (PAIRS / 2))


def rotate(vec, ang, scale):
    out = vec.copy()
    s_, c_ = np.sin(ang), np.cos(ang)
    x0 = vec[:, :PAIRS].astype(np.float64)
    x1 = vec[:, PAIRS:2 * PAIRS].astype(np.float64)
    out[:, :PAIRS] = (scale * (x0 * c_ - x1 * s_)).astype(np.float32)
    out[:, PAIRS:2 * PAIRS] = (scale * (x1 * c_ + x0 * s_)).astype(np.float32)
    return out


def encode(vec, arm, st):
    return rotate(vec, pair_angles(arm, st), 1.0 + 0.05 * st[2])


def relocate(vec, arm, a, b):
    return rotate(vec, pair_angles(arm, b) - pair_angles(arm, a), (1.0 + 0.05 * b[2]) / (1.0 + 0.05 * a[2]))


def ulps(x, ref):
    return np.abs(x.astype(np.float64) - ref.astype(np.float64)) / np.spacing(np.abs(ref)).astype(np.float64)


def moved_pages():
    rng = np.random.default_rng(SEED + 5)
    keys = rng.standard_normal((1000, 2 * PAIRS)).astype(np.float32)
    na, nb = rng.integers(0, 4096, 1000), rng.integers(0, 4096, 1000)
    rows = {}
    for arm in ("two_angle_v2", "multiscale_spiral_v3"):
        one, chain, trip = [], [], []
        for i in range(1000):
            a, b = state(int(na[i])), state(int(nb[i]))
            k = keys[i:i + 1]
            at_a, at_b = encode(k, arm, a), encode(k, arm, b)
            one.append(ulps(relocate(at_a, arm, a, b), at_b))
            trip.append(ulps(relocate(relocate(at_a, arm, a, b), arm, b, a), at_a))
            if i < 100:
                v, cur = at_a, a
                for nxt in rng.integers(0, 4096, 99):
                    st = state(int(nxt))
                    v, cur = relocate(v, arm, cur, st), st
                chain.append(ulps(relocate(v, arm, cur, b), at_b))
        one, chain, trip = (np.concatenate(x) for x in (one, chain, trip))
        rows[arm] = {k: (float(np.mean(v == 0)), float(np.max(v))) for k, v in
                     (("one move", one), ("100-move chain", chain), ("round trip", trip))}
    return rows


# ---- run ----
if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:  # code check at M = 128, Q = 20 before the freeze; prints no number
        M, Q, PAIRS_STORE = 128, 20, 500
        W = 2 * math.pi / (M + 1)
        recall_cells()
        moved_pages()
        print("smoke ok")
        sys.exit(0)
    res = recall_cells()
    brng = np.random.default_rng(SEED + 9)
    print("P-9 TPPE as a recall address (model-free). hit@10 / hit@1 per arm and cell; M=2048, Q=1000.")
    names = ["HC", "HL", "EC", "EL", "HC-res", "HC-rd", "HC-rp"]
    verdict = {}
    for key, r in res.items():
        kind, cue, scn, spn = key
        lab = f"{kind:7s} {cue:8s} sc={scn if scn is not None else '-':<4} sp={spn if spn is not None else '-':<4}"
        print(lab + "  " + "  ".join(f"{n} {r[n][0].mean():.3f}/{r[n][1].mean():.3f}" for n in names))
        for a, b in (("HC", "EC"), ("HC", "HL"), ("HC", "HC-rd"), ("HC-res", "HC")):
            v = boot(r[a][0], r[b][0], brng)
            verdict[(key, a, b)] = v
            print(f"    {a} vs {b}: {v[0]:6s} diff {v[1]:+.3f} [{v[2]:+.3f}, {v[3]:+.3f}]")
    keys = list(res)
    r3 = [verdict[(k, "HC", "HC-rd")][0] for k in keys if k[1] == "CONTENT"]
    print(f"\nR3 sanity: HC vs HC-rd in CONTENT cells: {r3}")
    if r3.count("AHEAD") != 4:
        print("R3 FAILS: harness wrong, no other verdict is read.")
        sys.exit(1)
    c12 = [k for k in keys if k[1] in ("JOINT", "CONTENT")]
    tree = [k for k in c12 if k[0] == "TREE"]
    ahead_tree = sum(verdict[(k, "HC", "EC")][0] == "AHEAD" for k in tree)
    behind = sum(verdict[(k, "HC", "EC")][0] == "BEHIND" for k in c12)
    r1 = "HOLDS" if ahead_tree >= 4 and behind == 0 else ("FAILS" if behind >= 2 or ahead_tree <= 1 else "MIXED")
    print(f"R1 hyperbolic sheet vs flat: HC AHEAD in {ahead_tree} of 6 TREE cells, BEHIND in {behind} of 12 -> {r1}")
    pos = [k for k in keys if k[1] == "POSITION"]
    ca = sum(verdict[(k, "HC", "HL")][0] == "AHEAD" for k in pos)
    la = sum(verdict[(k, "HC", "HL")][0] == "BEHIND" for k in pos)
    r2 = "CLOCK HOLDS" if ca >= 3 else ("LADDER HOLDS" if la >= 3 else "MIXED")
    print(f"R2 2:1 clock vs ladder, POSITION cells: clock AHEAD {ca}, ladder AHEAD {la} of 4 -> {r2}")
    jn = [k for k in keys if k[1] == "JOINT"]
    ra = sum(verdict[(k, "HC-res", "HC")][0] == "AHEAD" for k in jn)
    rb = sum(verdict[(k, "HC-res", "HC")][0] == "BEHIND" for k in jn)
    r4 = "RESONANCE HOLDS" if ra >= 5 else ("MIX HOLDS" if rb >= 5 else "MIXED")
    print(f"R4 superposition vs mix, JOINT cells: resonance AHEAD {ra}, BEHIND {rb} of 8 -> {r4}")
    mp = moved_pages()
    print("\nR5 moved pages (port of tppe_page.rs; share of f32 words equal, largest difference in ulp):")
    exact = True
    for arm, rows in mp.items():
        for k, (eq, mx) in rows.items():
            print(f"  {arm:21s} {k:15s} equal {eq:.4f}  max {mx:.1f} ulp")
        exact &= rows["one move"][0] == 1.0 and rows["round trip"][0] == 1.0
    print(f"R5 -> {'EXACT' if exact else 'NOT EXACT'}")
