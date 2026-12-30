#!/usr/bin/env python3
"""ONE_MIND §3.7.25, Part 4: which face crossings send distinct context paths to distinct Whitehead tiles.

Provenance: written for this repository (2026-12-29 and 2026-12-30, thread "Research and redesign the toroidal
kernel"), in a cloud analysis session, and committed as it ran. Ours; nothing copied. The ping-pong argument is
the classical one for Schottky-type groups (Klein 1883; Maskit, Kleinian Groups, 1988, ch. VII). Standard library
and numpy.

No atom of the mind is placed here: this is the check of the numbers `crates/om-mind/src/tile.rs` and
`crates/om-harness-model/src/place.rs` rest on. A context path is a word of face crossings; its tile is the
product of the faces' exact 2x2 Gaussian-integer matrices, up to sign. Everything that decides is exact (integers
and fractions). Distances are floats, printed to 4 places, and decide nothing.

Sections: 1 the faces: gluing, kind, and which outer half-spaces are disjoint, exact; 2 the ping-pong sets and
the free groups they prove; 3 the same by counting, reduced words to length 9; 4 two faces as a one-way alphabet,
all 24, counted to 16 crossings; 5 three faces: the first two paths that collide; 6 how far apart two paths land,
by their distance in the tree; 7 tiles of two paths that touch although the paths are not parent and child;
8 the size of the matrix entries per crossing; 9 the middle of a tile: its corner balls, its faces, and the ball
about the hub that the places of `tile.rs` lie in, exact; 10 the chance that two papers or two runs are given one
tile when 64 crossings name each.

Reads whitehead_cell.json (the eight face matrices, written by whitehead_cell.py): the first argument, or
evidence/d2-attention/linux-x86_64/whitehead_cell.json. Writes whitehead_paths.json beside it, or into the
folder given as the second argument.

Run:  python3 scripts/verify/whitehead_paths.py > evidence/d2-attention/linux-x86_64/whitehead_paths.txt
"""
import hashlib, itertools, json, math, os, sys, time
from collections import Counter
from fractions import Fraction as Fr
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
CELL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, '..', '..', 'evidence', 'd2-attention', 'linux-x86_64', 'whitehead_cell.json')
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(CELL))
T0 = time.time()
_raw = open(CELL, 'rb').read()
print(f"python {sys.version.split()[0]}, numpy {np.__version__}")
print(f"input whitehead_cell.json: {len(_raw)} bytes, sha256 {hashlib.sha256(_raw).hexdigest()}")
DAT = json.loads(_raw)
OUT = {}

# ---------- exact arithmetic: pairs (re, im) of integers or fractions ----------
def cmul(x, y): return (x[0]*y[0]-x[1]*y[1], x[0]*y[1]+x[1]*y[0])
def cadd(x, y): return (x[0]+y[0], x[1]+y[1])
def cconj(x): return (x[0], -x[1])
def cabs2(x): return x[0]*x[0]+x[1]*x[1]
def cdiv(x, y):
    n = cabs2(y); z = cmul(x, cconj(y)); return (Fr(z[0])/n, Fr(z[1])/n)
def mmul(A, B):
    a,b,c,d = A; e,f,g,h = B
    return (cadd(cmul(a,e),cmul(b,g)), cadd(cmul(a,f),cmul(b,h)), cadd(cmul(c,e),cmul(d,g)), cadd(cmul(c,f),cmul(d,h)))
def neg(A): return tuple((-e[0], -e[1]) for e in A)
def canon(A): return max(A, neg(A))
def inv(A):
    a,b,c,d = A; return (d, (-b[0],-b[1]), (-c[0],-c[1]), a)
ID = ((1,0),(0,0),(0,0),(1,0))
W = [tuple(tuple(e) for e in f['w']) for f in DAT['faces']]
FV = [tuple(f['v']) for f in DAT['faces']]
PARTNER = [f['partner'] for f in DAT['faces']]
_V = {'inf': None, '(1+i)/2': (Fr(1,2),Fr(1,2)), '1+i': (Fr(1),Fr(1)), '0': (Fr(0),Fr(0)), 'i': (Fr(0),Fr(1)), '1': (Fr(1),Fr(0))}
VERT = [_V[s] for s in DAT['verts']]          # a KeyError here means a vertex this script does not know
HUB_Z, HUB_T2 = (Fr(1,2), Fr(1,2)), Fr(1,2)   # the tile's hub: z = (1+i)/2, t = 1/sqrt 2

def mob_ideal(A, z):
    a,b,c,d = A
    if z is None: return None if c == (0,0) else cdiv(a, c)
    den = cadd(cmul(c,z), d)
    return None if den == (0,0) else cdiv(cadd(cmul(a,z), b), den)
def mob_hub(A):
    a,b,c,d = A; w = cadd(cmul(c,HUB_Z), d); den = cabs2(w) + cabs2(c)*HUB_T2
    ac = cmul(a, cconj(c)); num = cadd(cmul(cadd(cmul(a,HUB_Z), b), cconj(w)), (ac[0]*HUB_T2, ac[1]*HUB_T2))
    return (num[0]/den, num[1]/den), HUB_T2/(den*den)

# ---------- the outer half-space of each face (the side away from the tile), exact ----------
def outer(f):
    pts = [VERT[v] for v in FV[f] if VERT[v] is not None]
    if len(pts) == 2:                                   # a vertical plane over the line through p and q
        p, q = pts; n0 = (-(q[1]-p[1]), q[0]-p[0]); k0 = n0[0]*p[0] + n0[1]*p[1]
        s = n0[0]*HUB_Z[0] + n0[1]*HUB_Z[1] - k0
        assert s != 0
        return ('line', n0, k0) if s < 0 else ('line', (-n0[0], -n0[1]), -k0)     # outer = { n.z > k }
    p1, p2, p3 = pts
    a11, a12, b1 = 2*(p2[0]-p1[0]), 2*(p2[1]-p1[1]), cabs2(p2)-cabs2(p1)
    a21, a22, b2 = 2*(p3[0]-p1[0]), 2*(p3[1]-p1[1]), cabs2(p3)-cabs2(p1)
    det = a11*a22 - a12*a21
    c = ((b1*a22 - a12*b2)/det, (a11*b2 - b1*a21)/det); r2 = cabs2((c[0]-p1[0], c[1]-p1[1]))
    assert cabs2((HUB_Z[0]-c[0], HUB_Z[1]-c[1])) + HUB_T2 > r2          # the tile lies above the dome
    return ('disc', c, r2)                                              # outer = { |z-c|^2 + t^2 < r^2 }
def in_outer(P, z, t2):
    if P[0] == 'line': return P[1][0]*z[0] + P[1][1]*z[1] > P[2]
    return cabs2((z[0]-P[1][0], z[1]-P[1][1])) + t2 < P[2]
def disjoint(P, Q):
    if P[0] == 'disc' and Q[0] == 'disc':
        D = cabs2((P[1][0]-Q[1][0], P[1][1]-Q[1][1])); g = D - P[2] - Q[2]
        return g >= 0 and g*g >= 4*P[2]*Q[2]
    if P[0] == 'line' and Q[0] == 'line':
        n1, n2 = P[1], Q[1]
        if n1[0]*n2[1] - n1[1]*n2[0] != 0 or n1[0]*n2[0] + n1[1]*n2[1] >= 0: return False
        mu = -(n1[0]*n2[0] + n1[1]*n2[1]) / Fr(cabs2(n1))
        return P[2] >= -Q[2]/mu
    if P[0] == 'line': P, Q = Q, P
    g = Q[2] - (Q[1][0]*P[1][0] + Q[1][1]*P[1][1])
    return g >= 0 and g*g >= P[2]*cabs2(Q[1])

print("\n1. THE FACES, EXACT")
print("   each face times its partner is the identity up to sign:", all(canon(mmul(W[f], W[PARTNER[f]])) == canon(ID) for f in range(8)))
maps_in = all({mob_ideal(W[f], VERT[v]) for v in FV[PARTNER[f]]} == {VERT[v] for v in FV[f]} for f in range(8))
maps_out = all({mob_ideal(W[f], VERT[v]) for v in FV[f]} == {VERT[v] for v in FV[PARTNER[f]]} for f in range(8))
print("   W[f] carries the three corners of the partner face onto the corners of face f:", maps_in, "; the other way round:", maps_out)
assert maps_in
OUTER = [outer(f) for f in range(8)]
hub_in = all(in_outer(OUTER[f], *mob_hub(W[f])) for f in range(8))
print("   W[f] carries the hub into the outer half-space of face f:", hub_in)
assert hub_in
def kind(A):
    t = cadd(A[0], A[3])
    if t[1] == 0 and abs(t[0]) == 2: return 'parabolic'
    return 'elliptic' if t[1] == 0 and abs(t[0]) < 2 else 'loxodromic'
KIND = [kind(w) for w in W]
print("   kind of each crossing:", {f: KIND[f] for f in range(8)})
share = lambda f, g: len(set(FV[f]) & set(FV[g]))
DJ = [[f != g and disjoint(OUTER[f], OUTER[g]) for g in range(8)] for f in range(8)]
print("   pairs of faces with disjoint outer half-spaces:", sum(DJ[f][g] for f in range(8) for g in range(f+1, 8)), "of 28",
      "; exactly the pairs that share no edge:", all(DJ[f][g] == (share(f, g) < 2) for f in range(8) for g in range(8) if f != g))
pairs = sorted({tuple(sorted((f, PARTNER[f]))) for f in range(8)})
print("   glued pairs:", pairs, "; corners shared by a glued pair:", sorted(set(share(*p) for p in pairs)))

print("\n2. PING-PONG: SETS OF FACES, CLOSED UNDER GLUING, WITH PAIRWISE DISJOINT OUTER HALF-SPACES")
CLASSES = []
for k in range(len(pairs), 0, -1):
    for sub in itertools.combinations(pairs, k):
        F = sorted(x for p in sub for x in p)
        if all(DJ[f][g] for f in F for g in F if f != g) and not any(set(F) < set(G) for G in CLASSES):
            CLASSES.append(F)
for F in CLASSES:
    print(f"   faces {F}: {len(F)//2} glued pairs, kinds {sorted(set(KIND[f] for f in F))}")
print("   For such a set, a word that never steps straight back sends the hub into the outer half-space of its")
print("   first face (section 1's three facts, by induction on the word), so it is not the identity: the crossings")
print("   generate a free group, and every such word ends on its own tile, at any length.")
OUT['classes'] = [dict(faces=F, kinds=sorted(set(KIND[f] for f in F))) for F in CLASSES]

# ---------- distances between hubs ----------
lam = 2**0.25; hh = 0.5+0.5j
S = np.array([[lam, -lam*hh],[0, 1/lam]]); Si = np.array([[1/lam, lam*hh],[0, lam]])
def hubdist(mats):
    arr = np.array([[complex(*e) for e in A] for A in mats]).reshape(-1, 2, 2)
    G = S @ arr @ Si
    return np.arccosh(np.maximum((np.abs(G)**2).sum(axis=(1, 2))/2, 1.0))
STEP = float(hubdist([W[0]])[0])
print(f"   hub to hub across one face: {sorted(set(round(float(x), 6) for x in hubdist(W)))}")

print("\n3. THE SAME BY COUNTING: WORDS THAT NEVER STEP STRAIGHT BACK, TO 9 CROSSINGS")
L3 = 9
for F in CLASSES:
    level = [(ID, None)]; seen = {canon(ID)}; total = 1; rows = []; par = []
    for n in range(1, L3+1):
        level = [(mmul(M, W[f]), f) for (M, last) in level for f in F if last is None or f != PARTNER[last]]
        total += len(level); seen.update(canon(M) for M, _ in level)
        d = hubdist([M for M, _ in level]); rows.append((n, len(level), float(d.min()), float(np.median(d)), float(d.max())))
        par.append(sum(1 for M, _ in level if kind(M) == 'parabolic'))
    print(f"   faces {F}: {total} words, {len(seen)} tiles, all on their own tile: {total == len(seen)}")
    print("      crossings n        :", [r[0] for r in rows])
    print("      nearest tile at n  :", [round(r[2], 4) for r in rows])
    print("      median             :", [round(r[3], 4) for r in rows])
    print("      farthest           :", [round(r[4], 4) for r in rows])
    print("      parabolic words    :", par)
    OUT[f"free_{'_'.join(map(str, F))}"] = dict(words=total, tiles=len(seen), nearest=[r[2] for r in rows], median=[r[3] for r in rows], parabolic=par)

# ---------- one-way alphabets ----------
def to_row(A): return np.array([x for e in A for x in e], dtype=np.int64)
def rmul(R, G):
    ar, ai, br, bi, cr, ci, dr, di = R.T
    (er, ei), (fr, fi), (gr, gi), (hr, hi) = G
    out = np.empty_like(R)
    out[:,0] = ar*er - ai*ei + br*gr - bi*gi; out[:,1] = ar*ei + ai*er + br*gi + bi*gr
    out[:,2] = ar*fr - ai*fi + br*hr - bi*hi; out[:,3] = ar*fi + ai*fr + br*hi + bi*hr
    out[:,4] = cr*er - ci*ei + dr*gr - di*gi; out[:,5] = cr*ei + ci*er + dr*gi + di*gr
    out[:,6] = cr*fr - ci*fi + dr*hr - di*hi; out[:,7] = cr*fi + ci*fr + dr*hi + di*hr
    return out
def canon_rows(R):
    first = (R != 0).argmax(axis=1); sgn = np.sign(R[np.arange(len(R)), first]); sgn[sgn == 0] = 1
    return R * sgn[:, None]
def count_words(alpha, depth):
    levels = [to_row(ID)[None, :]]; big = [1]
    for _ in range(depth):
        nxt = canon_rows(np.concatenate([rmul(levels[-1], W[f]) for f in alpha]))
        big.append(int(np.abs(nxt).max())); assert big[-1] < 2**59, "entries too large for 64-bit counting"
        levels.append(nxt)
    allr = np.ascontiguousarray(np.concatenate(levels))
    v = allr.view(np.dtype((np.void, allr.dtype.itemsize * 8))).ravel()
    return len(allr), len(np.unique(v)), big

print("\n4. TWO FACES AS A ONE-WAY ALPHABET (paths only go outward), ALL 24, TO 16 CROSSINGS")
D4 = 16
two = [a for a in itertools.combinations(range(8), 2) if PARTNER[a[0]] != a[1]]
label = lambda a: ('same set' if any(set(a) <= set(F) for F in CLASSES) else 'mixed') + ', ' + '+'.join(sorted(KIND[f][:3] for f in a)) + (', share an edge' if share(*a) == 2 else '')
labels = lambda als: ' | '.join(sorted(set(label(a) for a in als)))    # every label of a group of alphabets
R4 = {}
for a in two:
    nw, nt, big = count_words(a, D4); R4[a] = (nw, nt, big)
print(f"   alphabets: {len(two)}; words each: {sorted(set(v[0] for v in R4.values()))}; every word on its own tile: {sum(v[0] == v[1] for v in R4.values())} of {len(two)}")
for lab in sorted(set(label(a) for a in two)):
    print(f"      {lab}: {[a for a in two if label(a) == lab]}")
OUT['two_faces'] = {'_'.join(map(str, a)): dict(words=v[0], tiles=v[1], label=label(a)) for a, v in R4.items()}

print("\n5. THREE FACES, NO TWO GLUED TO EACH OTHER: THE FIRST TWO PATHS THAT COLLIDE")
three = [a for a in itertools.combinations(range(8), 3) if not any(PARTNER[x] in a for x in a)]
first = {}
for a in three:
    seen = {canon(ID): ()}; level = [(ID, ())]; hit = None
    for n in range(1, 8):
        nxt = []
        for M, w in level:
            for f in a:
                N = mmul(M, W[f]); key = canon(N); w2 = w + (f,)
                if key in seen and hit is None: hit = (seen[key], w2)
                seen.setdefault(key, w2); nxt.append((N, w2))
        level = nxt
        if hit: break
    first[a] = hit
print(f"   alphabets: {len(three)}; with a collision within 7 crossings: {sum(h is not None for h in first.values())}")
print("   lengths of the two colliding paths:", dict(Counter(tuple(sorted((len(h[0]), len(h[1])))) for h in first.values() if h)))
for a in three[:4]:
    print(f"      faces {a}: path {first[a][0]} and path {first[a][1]} end on one tile")
OUT['three_faces'] = dict(alphabets=len(three), colliding=sum(h is not None for h in first.values()))

print("\n6. HOW FAR APART TWO PATHS LAND, BY THEIR DISTANCE IN THE TREE (two-face one-way alphabets)")
N6 = 10
def pair_table(a):
    lev = {1: [(f, W[f]) for f in a]}
    for i in range(2, N6): lev[i] = [(fl, mmul(M, W[f])) for fl, M in lev[i-1] for f in a]
    rows = []
    for n in range(2, N6+1):
        mats = [mmul(inv(U), V) for i in range(1, n) for fu, U in lev[i] if fu == a[0] for fv, V in lev[n-i] if fv == a[1]]
        d = hubdist(mats); rows.append((float(d.min()), float(d.mean())))
    return rows
T6 = {a: pair_table(a) for a in two}
groups = {}
for a in two: groups.setdefault(tuple(round(r[0], 4) for r in T6[a]), []).append(a)
print("   tree distance n = 2 .. 10 (two paths that part at their first face, lengths adding to n); nearest pair of tiles:")
for key, als in sorted(groups.items(), key=lambda kv: -kv[0][-1]):
    slope = (key[-1] - key[4]) / 4
    print(f"      {[round(x, 3) for x in key]}  gain per step over the last four {slope:.4f}  ({labels(als)}; {len(als)} alphabets: {als})")
OUT['pair_nearest'] = {'_'.join(map(str, a)): [r[0] for r in T6[a]] for a in two}
OUT['face_step'] = STEP

print("\n7. TILES THAT TOUCH ALTHOUGH THEIR PATHS ARE NOT PARENT AND CHILD (two-face alphabets, paths to 9 crossings)")
D7 = 9
def around(M):
    faces = [canon(mmul(M, W[f])) for f in range(8)]
    two_step = Counter(canon(mmul(mmul(M, W[f]), W[g])) for f in range(8) for g in range(8) if g != PARTNER[f])
    edges = [X for X, c in two_step.items() if c >= 2]
    assert len(edges) == 12 and len(set(faces)) == 8
    return faces, edges
def tdist(u, v):
    k = 0
    while k < min(len(u), len(v)) and u[k] == v[k]: k += 1
    return len(u) + len(v) - 2*k
R7 = {}
for a in two:
    tiles = {canon(ID): ()}; level = [(ID, ())]
    for n in range(D7):
        level = [(mmul(M, W[f]), w + (f,)) for M, w in level for f in a]
        for M, w in level: tiles[canon(M)] = w
    cf, ce = Counter(), Counter()
    for key, w in tiles.items():
        faces, edges = around(key)
        for X in faces:
            if X in tiles: cf[tdist(w, tiles[X])] += 1
        for X in edges:
            if X in tiles: ce[tdist(w, tiles[X])] += 1
    R7[a] = ({k: v//2 for k, v in sorted(cf.items())}, {k: v//2 for k, v in sorted(ce.items())}, len(tiles))
g7 = {}
for a in two: g7.setdefault(json.dumps([R7[a][0], R7[a][1]]), []).append(a)
print(f"   tiles per alphabet: {sorted(set(v[2] for v in R7.values()))}. Pairs of tiles, by the tree distance between their paths:")
for key, als in g7.items():
    cf, ce = json.loads(key)
    print(f"      across a face {cf} ; around an edge only {ce}  ({labels(als)}; {len(als)} alphabets: {als})")
OUT['touching'] = {'_'.join(map(str, a)): dict(face=R7[a][0], edge=R7[a][1]) for a in two}

print("\n8. THE SIZE OF THE MATRIX ENTRIES")
frob = max(math.sqrt(sum(cabs2(e) for e in w)) for w in W)
print(f"   bound for any path: at most log2 of the largest face norm = {math.log2(frob):.4f} bits per crossing")
g8 = {}
for a in two: g8.setdefault(label(a), []).append(math.log2(R4[a][2][D4]) / D4)
for lab, v in sorted(g8.items()):
    print(f"      {lab}: largest entry after {D4} crossings is {min(v)*D4:.2f} to {max(v)*D4:.2f} bits ({min(v):.3f} to {max(v):.3f} bits per crossing)")
OUT['entry_bits_per_crossing'] = {lab: [min(v), max(v)] for lab, v in g8.items()}
OUT['entry_bound_bits_per_crossing'] = math.log2(frob)

print("\n9. THE MIDDLE OF A TILE: CORNER BALLS, FACES, AND THE BALL ABOUT THE HUB THAT HOLDS THE PLACES, EXACT")
# A corner ball is a horoball: at infinity { t >= h }, at a finite corner p the ball of Euclidean diameter D[p]
# that touches the plane t = 0 at p. Two of them touch when |p-q|^2 = D[p] D[q] (finite, finite) or D[p] = h.
EDGES = [(u, v) for u in range(6) for v in range(u+1, 6) if [u, v] not in DAT['opposite'] and [v, u] not in DAT['opposite']]
INF = VERT.index(None)
sq = [v for v in range(6) if v != INF and (min(INF, v), max(INF, v)) in EDGES]          # the corners beside infinity
u0, v0 = next((u, v) for (u, v) in EDGES if u in sq and v in sq)
h2 = cabs2((VERT[u0][0]-VERT[v0][0], VERT[u0][1]-VERT[v0][1]))                           # h*h, from D = h at both
assert h2 == 1, "the cell is not in the frame this section is written for"
DIAM = {INF: Fr(1)}                                                                       # at infinity: the height h
for v in sq: DIAM[v] = Fr(1)
for v in range(6):
    if v not in DIAM:
        u = next(u for u in sq if (min(u, v), max(u, v)) in EDGES)
        DIAM[v] = cabs2((VERT[u][0]-VERT[v][0], VERT[u][1]-VERT[v][1])) / DIAM[u]
def touch(u, v):
    if INF in (u, v): return DIAM[u + v - INF] == DIAM[INF]
    return cabs2((VERT[u][0]-VERT[v][0], VERT[u][1]-VERT[v][1])) == DIAM[u]*DIAM[v]
def apart(u, v):
    if INF in (u, v): return DIAM[u + v - INF] < DIAM[INF]
    return cabs2((VERT[u][0]-VERT[v][0], VERT[u][1]-VERT[v][1])) > DIAM[u]*DIAM[v]
opp = [tuple(o) for o in DAT['opposite']]
print(f"   edges of the tile: {len(EDGES)}; corner balls: height {DIAM[INF]} at infinity, diameters "
      f"{ {DAT['verts'][v]: str(DIAM[v]) for v in range(6) if v != INF} }")
print("   the balls of the two corners of every edge touch:", all(touch(u, v) for u, v in EDGES),
      "; the balls of opposite corners are apart:", all(apart(u, v) for u, v in opp))
assert all(touch(u, v) for u, v in EDGES) and all(apart(u, v) for u, v in opp)
# From the hub (z, t) with t*t = 1/2. To a corner ball: exp(2d) = (|z-p|^2 + t^2)^2 / (D^2 t^2), at infinity
# h^2 / t^2. To a face: sinh(d)^2 = (n.z - k)^2 / (|n|^2 t^2) for a wall, (|z-c|^2 + t^2 - r^2)^2 / (4 r^2 t^2)
# for a dome. To an edge point (z1, t1), t1 rational: cosh(d)^2 = (|z-z1|^2 + t1^2 + t^2)^2 / (4 t1^2 t^2).
def ball_e2d(v):
    if v == INF: return DIAM[INF]**2 / HUB_T2
    return (cabs2((HUB_Z[0]-VERT[v][0], HUB_Z[1]-VERT[v][1])) + HUB_T2)**2 / (DIAM[v]**2 * HUB_T2)
def face_sinh2(P):
    if P[0] == 'line': return Fr((P[1][0]*HUB_Z[0] + P[1][1]*HUB_Z[1] - P[2])**2) / (cabs2(P[1]) * HUB_T2)
    return (cabs2((HUB_Z[0]-P[1][0], HUB_Z[1]-P[1][1])) + HUB_T2 - P[2])**2 / (4 * P[2] * HUB_T2)
def edge_point(u, v):
    if INF in (u, v): return VERT[u + v - INF], DIAM[INF]
    p, q, a, b = VERT[u], VERT[v], DIAM[u], DIAM[v]
    return (p[0] + (q[0]-p[0])*a/(a+b), p[1] + (q[1]-p[1])*a/(a+b)), a*b/(a+b)
def edge_cosh2(u, v):
    z1, t1 = edge_point(u, v)
    return (cabs2((HUB_Z[0]-z1[0], HUB_Z[1]-z1[1])) + t1*t1 + HUB_T2)**2 / (4 * t1*t1 * HUB_T2)
E2D = sorted(set(ball_e2d(v) for v in range(6))); SH2 = sorted(set(face_sinh2(P) for P in OUTER))
CH2 = sorted(set(edge_cosh2(u, v) for u, v in EDGES))
print(f"   hub to each corner ball: exp(2d) in {[str(x) for x in E2D]} (d = {math.log(float(E2D[0]))/2:.6f})")
print(f"   hub to each face: sinh(d)^2 in {[str(x) for x in SH2]} (d = {math.asinh(math.sqrt(float(SH2[0]))):.6f})")
print(f"   hub to each of the {len(EDGES)} points where two corner balls touch: cosh(d)^2 in {[str(x) for x in CH2]}"
      f" (d = {math.acosh(math.sqrt(float(CH2[-1]))):.6f}); tile.rs reads x0*x0 <= {CH2[-1]} as 'in the middle'")
# The places of tile.rs: ball coordinate u about the hub, |u| < U. A ball about the hub of radius d has
# exp(d) = (1+U)/(1-U) and sinh(d) = 2U/(1-U^2). It is inside the tile when it reaches no face, and inside the
# middle when it also reaches no corner ball: true in every direction, so no frame has to be fixed for it.
U = Fr(1, 6)
e2d = ((1+U)/(1-U))**2; sh2 = (2*U/(1-U*U))**2; x0 = (1+U*U)/(1-U*U)
ok_ball, ok_face = e2d < E2D[0], sh2 < SH2[0]
print(f"   the ball |u| <= {U}: exp(2d) = {e2d} < {E2D[0]}: {ok_ball}; sinh(d)^2 = {sh2} < {SH2[0]}: {ok_face}; "
      f"its x0 is at most {x0} = {float(x0):.6f}")
assert ok_ball and ok_face
umax = (math.sqrt(float(E2D[0])) - 1) / (math.sqrt(float(E2D[0])) + 1)
print(f"   the largest such ball has |u| = {umax:.6f} (the corner balls end it, before the faces); 1/6 = {float(U):.6f}")
# The rounding of tile.rs, redone here in whole numbers for a few counts: x0 and x1 of place pos of n, in Q32.31.
def q31(num, den): return (2*(num << 31) + den) // (2*den)
def place(pos, n):
    a = 2*pos + 1 - n; m = 6*n; den = m*m - a*a
    return q31(m*m + a*a, den), q31(2*a*m, den)
worst = 0
for n in (1, 2, 3, 7, 100, 4099, 1 << 20, (1 << 32) - 1, 1 << 32):
    for pos in sorted(p for p in {0, 1, n//3, n//2, n-2, n-1} if 0 <= p < n):
        X0, X1 = place(pos, n)
        worst = max(worst, abs(X0*X0 - X1*X1 - (1 << 62)))
        assert X0*35 <= 37*(1 << 31) + 35 and X0*X0 <= 2 << 62
        assert X0 >= 1 << 31 and abs(X0*X0 - X1*X1 - (1 << 62)) <= 4*(X0 + abs(X1)) + (1 << 22)     # record.rs's tolerance
print(f"   places redone in whole numbers: every x0 at most one unit past {x0}, and |x0^2 - x1^2 - 1| at most "
      f"{worst} / 2^62 = {worst / 2**62:.3e}, inside the tolerance record.rs holds a point to")
OUT['middle'] = dict(ball_exp2d=[str(x) for x in E2D], face_sinh2=[str(x) for x in SH2], edge_cosh2=[str(x) for x in CH2],
                     u=str(U), u_exp2d=str(e2d), u_sinh2=str(sh2), u_x0=str(x0), u_max=umax, lorentz_defect=worst)

print("\n10. TWO PAPERS, OR TWO RUNS, ON ONE TILE: 64 CROSSINGS NAME EACH (place.rs)")
# The 64 crossings are the first 64 bits of a SHA-256. Taking those bits as uniform, the chance that some two of
# n names agree is 1 - prod(1 - k/2^64), k < n; printed with the bound n(n-1)/2^65 beside it.
NAMES = {}
for n in (498, 10**4, 10**6, 10**9):
    p = -math.expm1(sum(math.log1p(-k / 2.0**64) for k in range(n))) if n <= 10**6 else -math.expm1(-n*(n-1) / 2.0**65)
    NAMES[n] = p
    print(f"   n = {n:>10}: chance of any two on one tile {p:.3e} (bound {n*(n-1) / 2.0**65:.3e})")
OUT['one_tile_chance'] = {str(n): p for n, p in NAMES.items()}

RESULT = os.path.join(OUT_DIR, 'whitehead_paths.json')
json.dump(OUT, open(RESULT, 'w'), indent=1, sort_keys=True)
print(f"\nwrote {os.path.basename(RESULT)}; {time.time()-T0:.1f} s")
