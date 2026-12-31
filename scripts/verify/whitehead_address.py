#!/usr/bin/env python3
"""ONE_MIND §3.7.25, part 4: the fixed-point address on the Whitehead tiles, measured against 80 digits.

Provenance: written for this repository (2026-12-29, thread "Research and redesign the toroidal kernel"), in a
cloud analysis session, and committed as it ran. Ours; nothing copied. The method, a tile word plus a point
inside the tile, is Yu and De Sa (NeurIPS 2019); the well address is this thread's. Standard library, numpy and
mpmath (1.4.1 when first run), 80 digits, seeds 20261229 and 20261230.

Assessment only: made-up positions, nothing built, nothing timed, no atom of the mind placed. What is compared
is which of two neighbours of a point is the nearer (true distances 0.100 against 0.101 and against 0.110),
under four ways of storing the three points:
  global   one hyperboloid point about the origin, Q32.31 words (what om-mind stores today);
  tile-h   the tile's exact matrix + a hyperboloid point about the tile's hub on the 2^-31 grid;
  tile-b   the tile's exact matrix + a ball-model point about the hub, three Q1.31 words (body M);
  well     the well's corner p/q + level + cell + 31-bit fractions + depth in octaves on 2^-24 (body W).

Sections: 1 the tile, its hub, the six corner horoballs and the middle; 2 a point in the middle of a tile n
crossings out; 3 a point down a well of its own tile; 4 the well's own cells; 5 the tiles around a tile, exact;
6 one fixed frame for every well, from its corner alone; 7 the whole address end to end; 8 bits per unit of
radius and volume shares; 9 how far up the shared prefix of two cells in a well lies.

Reads whitehead_cell.json (the eight face matrices, written by whitehead_cell.py): the first argument, or
evidence/d2-attention/linux-x86_64/whitehead_cell.json. Writes whitehead_address.json beside it, or into the
folder given as the second argument.

Run:  python3 scripts/verify/whitehead_address.py > evidence/d2-attention/linux-x86_64/whitehead_address.txt
"""
import hashlib, os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
CELL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, '..', '..', 'evidence', 'd2-attention', 'linux-x86_64', 'whitehead_cell.json')
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(CELL))
RESULT = os.path.join(OUT_DIR, 'whitehead_address.json')
import json, os, random, math, time, itertools
from fractions import Fraction as Fr
import numpy as np
from mpmath import mp, mpf, mpc, matrix, sqrt, cosh, sinh, acosh, log, exp, nint, tanh, floor, quad, inf

T0 = time.time()
mp.dps = 80
rng = random.Random(20261229)
import mpmath
print(f"python {sys.version.split()[0]}, numpy {np.__version__}, mpmath {mpmath.__version__}")
_raw = open(CELL, 'rb').read()
print(f"input whitehead_cell.json: {len(_raw)} bytes, sha256 {hashlib.sha256(_raw).hexdigest()}")
DAT = json.loads(_raw)
OUT = {}

# ---------- exact Gaussian-integer matrices: the 8 face crossings of the tile ----------
def gm(x, y): return (x[0]*y[0]-x[1]*y[1], x[0]*y[1]+x[1]*y[0])
def ga(x, y): return (x[0]+y[0], x[1]+y[1])
def mmul(A, B):
    a,b,c,d = A; e,f,g,h = B
    return (ga(gm(a,e),gm(b,g)), ga(gm(a,f),gm(b,h)), ga(gm(c,e),gm(d,g)), ga(gm(c,f),gm(d,h)))
ID = ((1,0),(0,0),(0,0),(1,0))
W = [tuple(tuple(e) for e in f['w']) for f in DAT['faces']]
def det(A):
    a,b,c,d = A; x = gm(a,d); y = gm(b,c); return (x[0]-y[0], x[1]-y[1])
canon = lambda A: max(A, tuple((-e[0], -e[1]) for e in A))
print("face matrices: determinants", sorted(set(det(w) for w in W)), "; closed under inverse:",
      all(any(canon(mmul(w, v)) == canon(ID) for v in W) for w in W))

half = mpf(1)/2
h_hub = mpc(half, half)
HUB = (h_hub, 1/sqrt(mpf(2)))
def dist(P, Q):
    (z1,t1),(z2,t2) = P, Q
    return acosh(1 + (abs(z1-z2)**2 + (t1-t2)**2)/(2*t1*t2))
def mob(A, P):
    a,b,c,d = [mpc(*e) for e in A]; z,t = P
    den = abs(c*z+d)**2 + abs(c)**2*t*t
    return (((a*z+b)*(c*z+d).conjugate() + a*c.conjugate()*t*t)/den, t/den)
FIN = [(mpc(half,half), half), (mpc(1,1), mpf(1)), (mpc(0,0), mpf(1)), (mpc(0,1), mpf(1)), (mpc(1,0), mpf(1))]  # corner, horoball diameter
def depths(P):   # depth into each of the 6 corner horoballs (> 0 = inside), order = corner index
    z,t = P
    return [log(t)] + [log(dl*t/(abs(z-c)**2 + t*t)) for c,dl in FIN]

print("\n1. THE TILE: A BOUNDED MIDDLE AND SIX WELLS")
dp = depths(HUB)
print("   hub's depth toward each of the 6 corners:", sorted(set(mp.nstr(x, 8) for x in dp)), "(one value = corners treated alike)")
third = mpf(1)/3
edge_pts = [(mpc(0,0), mpf(1)), (mpc(1,0), mpf(1)), (mpc(0,1), mpf(1)), (mpc(1,1), mpf(1)),
            (mpc(half,0), half), (mpc(half,1), half), (mpc(0,half), half), (mpc(1,half), half),
            (mpc(third,third), third), (mpc(2*third,third), third), (mpc(third,2*third), third), (mpc(2*third,2*third), third)]
touch = [sum(1 for x in depths(P) if abs(x) < mpf(10)**-40) for P in edge_pts]
d_edge = [dist(HUB, P) for P in edge_pts]
print("   the 12 edge points: horoballs touching at each", sorted(set(touch)), "; distance from the hub", sorted(set(mp.nstr(x, 8) for x in d_edge)))
R_mid = max(d_edge)
nr = np.random.default_rng(20261229)
NS = 800000
zx = nr.random(NS); zy = nr.random(NS); tt = np.exp(nr.uniform(np.log(0.15), 0.0, NS))
ok = np.ones(NS, bool)
for m in [(0.5,0),(0.5,1),(0,0.5),(1,0.5)]:
    ok &= (zx-m[0])**2 + (zy-m[1])**2 + tt**2 >= 0.25
cdep = [np.log(tt)] + [np.log(dl*tt/((zx-cx)**2+(zy-cy)**2+tt**2)) for (cx,cy,dl) in [(0.5,0.5,0.5),(1,1,1),(0,0,1),(0,1,1),(1,0,1)]]
ok &= np.array(cdep).max(axis=0) < 0
MX, MY, MT = zx[ok], zy[ok], tt[ok]
hd = np.arccosh(1 + ((MX-0.5)**2 + (MY-0.5)**2 + (MT-2**-0.5)**2)/(2*MT*2**-0.5))
print(f"   middle = tile minus the six horoballs: {ok.sum()} sampled points, heights {MT.min():.4f} to {MT.max():.4f}, farthest from the hub {hd.max():.6f} (edge points {float(R_mid):.6f})")
r_ball = tanh(R_mid/2)
print(f"   so the middle fits a ball of radius {float(R_mid):.6f} about the hub; as a ball-model point its radius is at most {float(r_ball):.6f}, margin 1 - r^2 from {float(1-r_ball**2):.6f} to 1")
vol_one = quad(lambda t: 1/t**3, [1, inf])          # column over the unit square above height 1
vol_tot = mpf(str(DAT['facts']['volume']))
print(f"   volume of one well part {float(vol_one):.6f}; six of them {float(6*vol_one):.6f} of the tile's {float(vol_tot):.6f} = {float(600*vol_one/vol_tot):.1f} % ; middle {float(vol_tot-6*vol_one):.6f} = {float(100*(1-6*vol_one/vol_tot)):.1f} %")
OUT['middle'] = dict(hub_to_horosphere=float(-dp[0]), radius=float(R_mid), ball_radius=float(r_ball), margin_min=float(1-r_ball**2),
                     well_volume_share=float(6*vol_one/vol_tot), sample_far=float(hd.max()))

# ---------- hyperboloid model centred at the hub ----------
lam = mpf(2)**(mpf(1)/4)
S  = matrix([[lam, -lam*h_hub],[0, 1/lam]]); Si = matrix([[1/lam, lam*h_hub],[0, lam]])
Sf = np.array([[complex(S[i,j]) for j in range(2)] for i in range(2)]); Sif = np.array([[complex(Si[i,j]) for j in range(2)] for i in range(2)])
def to_hyp(P):
    z,t = P; z = (z-h_hub)*sqrt(mpf(2)); t = t*sqrt(mpf(2))
    p = (abs(z)**2+t*t)/t; r = 1/t; q_ = z/t
    return ((p+r)/2, q_.real, q_.imag, (p-r)/2)
def from_hyp(x):
    r = x[0]-x[3]; z = mpc(x[1],x[2])/r; t = 1/r
    return (z/sqrt(mpf(2)) + h_hub, t/sqrt(mpf(2)))
def herm(x): return matrix([[x[0]+x[3], mpc(x[1],x[2])],[mpc(x[1],-x[2]), x[0]-x[3]]])
def unherm(X): return ((X[0,0]+X[1,1]).real/2, X[0,1].real, X[0,1].imag, (X[0,0]-X[1,1]).real/2)
def gmat(A): return S*matrix([[mpc(*A[0]), mpc(*A[1])],[mpc(*A[2]), mpc(*A[3])]])*Si
def gmat_f(A): return Sf @ np.array([[complex(*A[0]), complex(*A[1])],[complex(*A[2]), complex(*A[3])]]) @ Sif
def move(M, x): return unherm(M*herm(x)*M.H)
lor = lambda a, b: -a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
def hubdist_cosh(M): return sum(abs(M[i,j])**2 for i in range(2) for j in range(2))/2
P_ = (mpc('0.3','0.6'), mpf('0.9'))
print("   checks: hub in hub-centred coordinates", [mp.nstr(v, 3) for v in to_hyp(HUB)],
      "; two distance formulas differ by", mp.nstr(abs(acosh(-lor(to_hyp(P_), to_hyp(HUB))) - dist(P_, HUB)), 2),
      "; matrix move against the half-space action", mp.nstr(abs(-lor(move(gmat(W[1]), to_hyp(P_)), to_hyp(mob(W[1], P_))) - 1), 2),
      "; round trip", mp.nstr(abs(from_hyp(to_hyp(P_))[0]-P_[0]), 2))
OUT['face_step'] = float(acosh(hubdist_cosh(gmat(W[0]))))
print("   hub to hub across a face:", sorted(set(mp.nstr(acosh(hubdist_cosh(gmat(w))), 8) for w in W)))

def q(x, bits):
    s = mpf(2)**bits
    return tuple(nint(v*s)/s for v in x)
def unit3():
    while True:
        v = [rng.gauss(0,1) for _ in range(3)]
        if sum(t*t for t in v) > 1e-12: break
    v = [mpf(t) for t in v]; n2 = sqrt(sum(t*t for t in v))
    return [t/n2 for t in v]
def step_from(a, d):
    v = (mpf(0),) + tuple(unit3()); k = lor(v, a)
    t = tuple(vi + k*ai for vi, ai in zip(v, a)); nt = sqrt(lor(t, t))
    t = tuple(x/nt for x in t)
    return tuple(cosh(d)*ai + sinh(d)*ti for ai, ti in zip(a, t))
def middle_point():
    i = rng.randrange(len(MX))
    return (mpc(mpf(float(MX[i])), mpf(float(MY[i]))), mpf(float(MT[i])))
def ball(x): return tuple(v/(1+x[0]) for v in x[1:])
def ball_m(p, q_):   # increasing in distance
    return sum((u-v)**2 for u,v in zip(p,q_))/((1-sum(u*u for u in p))*(1-sum(v*v for v in q_)))

# ---------- 2. point in the middle of a tile n crossings out ----------
d0, d1, d2 = mpf('0.1'), mpf('0.101'), mpf('0.11')
TR = 200
print(f"\n2. WHICH OF TWO NEIGHBOURS IS NEARER, point in the MIDDLE of a tile n crossings out ({TR} trials a row; true distances 0.100 against 0.101 and against 0.110)")
print("   share of wrong answers.  G = global Q32.31 (hyperboloid), L = tile-local hyperboloid on the 2^-31 grid, B = tile-local ball point in Q1.31")
print("    n  radius  word bits  matrix bits | G cannot-store  G@1%   G@10% | L@1%   L@10% | B@1%   B@10%")
rows2 = []
for n in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18):
    ov = g1 = g10 = l1 = l10 = b1 = b10 = 0; rad = mpf(0); mb = 0
    for _ in range(TR):
        A = ID; cur = 1.0
        for _k in range(n):
            cands = []
            for w in W:
                B = mmul(A, w); c = float((abs(gmat_f(B))**2).sum()/2)
                if c > cur*(1+1e-9): cands.append((B, c))
            A, cur = cands[rng.randrange(len(cands))]
        M = gmat(A); rad += acosh(hubdist_cosh(M)); mb = max(mb, max(abs(v).bit_length() for e in A for v in e))
        a = to_hyp(middle_point()); p = [step_from(a, d) for d in (d0, d1, d2)]
        qa = q(a, 31); m = [-lor(qa, q(x, 31)) for x in p]
        l1 += not (m[0] < m[1]); l10 += not (m[0] < m[2])
        ba = q(ball(a), 31); m = [ball_m(ba, q(ball(x), 31)) for x in p]
        b1 += not (m[0] < m[1]); b10 += not (m[0] < m[2])
        Ga = move(M, a); G = [move(M, x) for x in p]
        if any(abs(v) >= mpf(2)**32 for x in [Ga]+G for v in x):
            ov += 1; g1 += 1; g10 += 1; continue
        qa = q(Ga, 31); m = [-lor(qa, q(x, 31)) for x in G]
        g1 += not (m[0] < m[1]); g10 += not (m[0] < m[2])
    row = dict(n=n, radius=float(rad/TR), word_bits=3*n, matrix_bits=mb, cannot_store=ov/TR, global_wrong_1=g1/TR, global_wrong_10=g10/TR,
               local_hyp_wrong_1=l1/TR, local_hyp_wrong_10=l10/TR, local_ball_wrong_1=b1/TR, local_ball_wrong_10=b10/TR)
    rows2.append(row)
    print(f"   {n:2d}  {row['radius']:6.2f}  {3*n:9d}  {mb:11d} | {ov/TR:14.3f}  {g1/TR:5.3f}  {g10/TR:5.3f} | {l1/TR:5.3f}  {l10/TR:5.3f} | {b1/TR:5.3f}  {b10/TR:5.3f}")
OUT['middle_misorder'] = rows2
print(f"   mean radius gained per crossing {rows2[-1]['radius']/rows2[-1]['n']:.3f};  t = {time.time()-T0:.1f} s")
json.dump(OUT, open(RESULT, 'w'), indent=1)

# ---------- part 2 (one cell of the session that first ran this) ----------
T1 = time.time()
LN2 = log(mpf(2))
# ---------- 3. point down a well of its own tile ----------
print(f"3. WHICH OF TWO NEIGHBOURS IS NEARER, point DOWN A WELL of its own tile, depth below the horosphere ({TR} trials a row; 0.100 against 0.101 and 0.110)")
print("   H = tile-local hyperboloid Q32.31, B = tile-local ball point Q1.31 (the 'tile word + local point' address);")
print("   W = well address: sheet position (U, V) on a level-scaled grid 2^(k-31), k = whole octaves of depth, and depth in octaves on a 2^-24 grid (three 32-bit words + cell numbers)")
print("   depth octaves | H cannot  H@1%   H@10% | B cannot  B@1%   B@10% | W@1%   W@10% | tiles' columns across a 0.11 ball | largest cell number")
rows3 = []
def well_addr(x):
    z, t = from_hyp(x)
    o = log(t)/LN2; k = floor(o); g = mpf(2)**(k-31)
    oq = nint(o*mpf(2)**24)/mpf(2)**24
    return (nint(z.real/g)*g, nint(z.imag/g)*g, oq*LN2, int(k), z)
def well_m(a, b): return cosh(a[2]-b[2]) + ((a[0]-b[0])**2 + (a[1]-b[1])**2)/(2*exp(a[2]+b[2]))
for sdep in (0.5, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 40):
    ho = h1 = h10 = bo = b1 = b10 = w1 = w10 = 0; cellmax = 0
    for _ in range(TR):
        P = (mpc(mpf(rng.random()), mpf(rng.random())), exp(mpf(sdep)))
        a = to_hyp(P); p = [step_from(a, d) for d in (d0, d1, d2)]
        if any(abs(v) >= mpf(2)**32 for x in [a]+p for v in x): ho += 1; h1 += 1; h10 += 1
        else:
            qa = q(a, 31); m = [-lor(qa, q(x, 31)) for x in p]
            h1 += not (m[0] < m[1]); h10 += not (m[0] < m[2])
        ba = q(ball(a), 31); bp = [q(ball(x), 31) for x in p]
        if any(sum(u*u for u in y) >= 1 for y in [ba]+bp): bo += 1; b1 += 1; b10 += 1
        else:
            m = [ball_m(ba, y) for y in bp]
            b1 += not (m[0] < m[1]); b10 += not (m[0] < m[2])
        wa = well_addr(a); wp = [well_addr(x) for x in p]
        m = [well_m(wa, y) for y in wp]
        w1 += not (m[0] < m[1]); w10 += not (m[0] < m[2])
        cellmax = max([cellmax] + [abs(int(floor(y[4].real/mpf(2)**y[3]))) for y in wp] + [abs(int(floor(y[4].imag/mpf(2)**y[3]))) for y in wp])
    span = 2*exp(mpf(sdep))*sinh(d2)
    row = dict(depth=sdep, octaves=float(mpf(sdep)/LN2), H_cannot=ho/TR, H_wrong_1=h1/TR, H_wrong_10=h10/TR, B_cannot=bo/TR, B_wrong_1=b1/TR, B_wrong_10=b10/TR,
               W_wrong_1=w1/TR, W_wrong_10=w10/TR, columns_across=float(span), cell_max=cellmax)
    rows3.append(row)
    print(f"   {sdep:5.1f} {row['octaves']:7.1f} | {ho/TR:8.3f}  {h1/TR:5.3f}  {h10/TR:5.3f} | {bo/TR:8.3f}  {b1/TR:5.3f}  {b10/TR:5.3f} | {w1/TR:5.3f}  {w10/TR:5.3f} | {float(span):33.4g} | {cellmax}")
OUT['well_misorder'] = rows3

# ---------- 4. the well's own bounded cells (binary tiling of a horoball) ----------
print("\n4. A WELL'S OWN BOUNDED CELLS: level k is one octave of depth, sheet squares of side 2^k")
box = lambda L, i, j: ((Fr(2)**L*i, Fr(2)**L*(i+1)), (Fr(2)**L*j, Fr(2)**L*(j+1)), (Fr(2)**L, Fr(2)**(L+1)))
hit = lambda A, B: all(a[0] <= b[1] and b[0] <= a[1] for a, b in zip(A, B))
base = box(0, 0, 0); cnt = {}
for L in (-2, -1, 0, 1, 2):
    cnt[L] = sum(1 for i in range(-8, 9) for j in range(-8, 9) if (L, i, j) != (0, 0, 0) and hit(base, box(L, i, j)))
print("   cells touching one cell, by level relative to it:", cnt, "; total", sum(cnt.values()))
corners = [(mpc(u, v), mpf(t)) for u in (0, 1) for v in (0, 1) for t in (1, 2)]
cd = max(dist(a_, b_) for a_ in corners for b_ in corners)
smp = [(mpc(rng.random(), rng.random()), mpf(1 + rng.random())) for _ in range(300)]
cs = max(dist(smp[i], smp[j]) for i in range(0, 300, 7) for j in range(300))
print(f"   size of a cell: farthest two corners {float(cd):.6f} apart (largest pair among 300 random inside points {float(cs):.4f}); the same at every level")
print(f"   tiles' columns merged in one cell at level k: 4^k, e.g. k = 10: {4**10}, k = 20: {4**20}")
OUT['cells'] = dict(touching=sum(cnt.values()), by_level={str(k): v for k, v in cnt.items()}, diameter=float(cd))

# ---------- 5. tiles around a tile, exact ----------
print("\n5. TILES AROUND ONE TILE (exact Gaussian-integer matrices, words up to 5 crossings)")
CORN = [((1,0),(0,0)), ((1,1),(2,0)), ((1,1),(1,0)), ((0,0),(1,0)), ((0,1),(1,0)), ((1,0),(1,0))]
def vkey(A, v):
    a,b,c,d = A; n = ga(gm(a,v[0]),gm(b,v[1])); dd = ga(gm(c,v[0]),gm(d,v[1]))
    if dd == (0,0): return 'inf'
    nn = dd[0]**2 + dd[1]**2; x = gm(n, (dd[0], -dd[1]))
    return (Fr(x[0], nn), Fr(x[1], nn))
base_v = [vkey(ID, v) for v in CORN]
print("   base tile's corners:", [k if k == 'inf' else f"{k[0]}+{k[1]}i" for k in base_v])
seen = {canon(ID): 0}; frontier = [ID]; gens = [1]
for depth in range(1, 6):
    nxt = []
    for A in frontier:
        for w in W:
            B = canon(mmul(A, w))
            if B not in seen: seen[B] = depth; nxt.append(B)
    frontier = nxt; gens.append(len(nxt))
print("   tiles by number of crossings:", gens, "(whitehead_cell.py counted", DAT['gen_counts'], ")")
share = {}
for A, dep in seen.items():
    if dep == 0: continue
    s = len(set(vkey(A, v) for v in CORN) & set(base_v))
    share.setdefault(s, {}).setdefault(dep, 0); share[s][dep] += 1
for s in sorted(share, reverse=True): print(f"   tiles sharing {s} corner(s) with the base tile, by crossings: {dict(sorted(share[s].items()))}  total {sum(share[s].values())}")
OUT['around'] = {str(s): sum(v.values()) for s, v in share.items()}; OUT['around_by_depth'] = {str(s): v for s, v in share.items()}
json.dump(OUT, open(RESULT, 'w'), indent=1)
print(f"t = {time.time()-T1:.1f} s; saved whitehead_address.json")

# ---------- part 3 (one cell of the session that first ran this) ----------
T2 = time.time()
# ---------- 6. every well gets one fixed frame, computed from its corner alone ----------
def gdivround(x, y):                       # nearest Gaussian integer to x / y (floor(. + 1/2) on each part)
    nn = y[0]**2 + y[1]**2; num = gm(x, (y[0], -y[1]))
    return ((2*num[0] + nn)//(2*nn), (2*num[1] + nn)//(2*nn))
UNITS = [(1,0),(0,1),(-1,0),(0,-1)]
CJ = [ID, ((1,0),(0,0),(1,-1),(1,0)), ((1,1),(-1,0),(1,0),(0,0)), ((0,0),(-1,0),(1,0),(0,0)), ((0,1),(-1,0),(1,0),(0,0)), ((1,0),(0,0),(1,0),(1,0))]
OPP = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
def canon_frame(F):                        # F = [[p, r],[q, s]] sends infinity to the corner p/q
    p, r, q_, s = F
    for u in UNITS:
        P, Q = gm(p, u), gm(q_, u)
        if (Q == (0,0) and P == (1,0)) or (Q[0] > 0 and Q[1] >= 0):
            ui = (u[0], -u[1]); R, S_ = gm(r, ui), gm(s, ui); break
    m = (-R[0], -R[1]) if Q == (0,0) else tuple(-v for v in gdivround(S_, Q))
    return (P, ga(R, gm(P, m)), Q, ga(S_, gm(Q, m)))
inv = lambda F: (F[3], (-F[1][0], -F[1][1]), (-F[2][0], -F[2][1]), F[0])
print("6. ONE FIXED FRAME PER WELL (from its corner p/q alone, by integer arithmetic)")
print("   base corners: determinants of the six corner maps", sorted(set(det(c) for c in CJ)),
      "; a point of each map's height-1 sheet lies on that corner's horosphere to", mp.nstr(max(abs(depths(mob(CJ[j], (mpc('0.3','0.2'), mpf(1))))[j]) for j in range(6)), 2))
frames = {}; dev = mpf(0); ntile = 0
for A, dep in seen.items():
    if dep > 4: continue
    ntile += 1
    for j in range(6):
        F = mmul(A, CJ[j]); Fc = canon_frame(F); key = vkey(A, CORN[j])
        frames.setdefault(key, set()).add(Fc)
        if dep <= 3:                        # image of the base horosphere against 1/|q|^2 (the Ford-sphere rule)
            z, t = mob(A, mob(CJ[j], (mpc('0.3','0.2'), mpf(1)))); Q = Fc[2]
            if Q == (0,0): dev = max(dev, abs(t - 1))
            else:
                c = mpc(Fc[0][0], Fc[0][1])/mpc(Q[0], Q[1])
                dev = max(dev, abs((abs(z-c)**2 + t*t)/t * (Q[0]**2 + Q[1]**2) - 1))
print(f"   {ntile} tiles (up to 4 crossings) x 6 corners = {6*ntile} corner sightings of {len(frames)} different wells; frames found per well: {sorted(set(len(v) for v in frames.values()))} ; all determinants 1: {all(det(f) == (1,0) for v in frames.values() for f in v)}")
print(f"   the well at the corner p/q is the ball of width 1/|q|^2 (largest relative deviation over tiles up to 3 crossings: {mp.nstr(dev, 2)})")
OUT['frames'] = dict(tiles=ntile, wells=len(frames), frames_per_well=max(len(v) for v in frames.values()))

# ---------- 7. the whole address, end to end ----------
TR2 = 100
print(f"\n7. THE WHOLE ADDRESS END TO END: tile n crossings out, any of its 6 wells, depth s ({TR2} trials a row; 0.100 against 0.101 and 0.110)")
print("   G = global Q32.31; B = tile word + ball point Q1.31; W = well (corner p/q, fixed frame) + level-scaled sheet position + depth, three 32-bit words + whole numbers")
print("    n  depth  radius | G cannot  G@1%   G@10% | B cannot  B@1%   B@10% | W@1%   W@10% | depth read back, worst error | bits in largest cell number")
rows7 = []
def wq(P):
    z, t = P; o = log(t)/LN2; k = floor(o); g = mpf(2)**(k-31)
    return (nint(z.real/g)*g, nint(z.imag/g)*g, nint(o*mpf(2)**24)/mpf(2)**24*LN2, int(k), z)
for n in (0, 8, 16):
    for sdep in (1, 4, 8, 16, 32):
        go = g1 = g10 = bo = b1 = b10 = w1 = w10 = 0; rad = mpf(0); derr = mpf(0); cb = 0
        for _ in range(TR2):
            A = ID; cur = 1.0
            for _k in range(n):
                cands = []
                for w in W:
                    B = mmul(A, w); c = float((abs(gmat_f(B))**2).sum()/2)
                    if c > cur*(1+1e-9): cands.append((B, c))
                A, cur = cands[rng.randrange(len(cands))]
            M = gmat(A); j = rng.randrange(6); ci = inv(CJ[j])
            ws = [mob(ci, (mpc(*[mpf(v.numerator)/v.denominator for v in base_v[k]]), mpf(10)**-60))[0] for k in range(6) if k not in (j, OPP[j]) and base_v[k] != 'inf'] if j != 0 else [mpc(0,0), mpc(1,0), mpc(0,1), mpc(1,1)]
            if j != 0 and OPP[j] != 0 and len(ws) < 4: pass
            w0 = ws[0]; adj = [x for x in ws[1:] if abs(abs(x - w0) - 1) < mpf(10)**-20]
            if len(adj) < 2:               # one of the 4 neighbours is the corner at infinity: rebuild the square from 3 points
                far = [x for x in ws[1:] if x not in adj]
                adj = adj + [w0 + (far[0] - adj[0])] if far else adj
            z0 = w0 + mpf(rng.random())*(adj[0]-w0) + mpf(rng.random())*(adj[1]-w0)
            a = to_hyp(mob(CJ[j], (z0, exp(mpf(sdep))))); p = [step_from(a, d) for d in (d0, d1, d2)]
            Ga = move(M, a); G = [move(M, x) for x in p]; rad += acosh(Ga[0])
            if any(abs(v) >= mpf(2)**32 for x in [Ga]+G for v in x): go += 1; g1 += 1; g10 += 1
            else:
                qa = q(Ga, 31); m = [-lor(qa, q(x, 31)) for x in G]
                g1 += not (m[0] < m[1]); g10 += not (m[0] < m[2])
            ba = q(ball(a), 31); bp = [q(ball(x), 31) for x in p]
            if any(sum(u*u for u in y) >= 1 for y in [ba]+bp): bo += 1; b1 += 1; b10 += 1
            else:
                m = [ball_m(ba, y) for y in bp]; b1 += not (m[0] < m[1]); b10 += not (m[0] < m[2])
            Fi = inv(canon_frame(mmul(A, CJ[j])))
            wa = wq(mob(Fi, from_hyp(Ga))); wp = [wq(mob(Fi, from_hyp(x))) for x in G]
            derr = max(derr, abs(log(mob(Fi, from_hyp(Ga))[1]) - sdep))
            m = [well_m(wa, y) for y in wp]; w1 += not (m[0] < m[1]); w10 += not (m[0] < m[2])
            cb = max([cb] + [abs(int(floor(v/mpf(2)**y[3]))).bit_length() for y in [wa]+wp for v in (y[4].real, y[4].imag)])
        row = dict(n=n, depth=sdep, radius=float(rad/TR2), G_cannot=go/TR2, G_wrong_1=g1/TR2, G_wrong_10=g10/TR2, B_cannot=bo/TR2, B_wrong_1=b1/TR2, B_wrong_10=b10/TR2,
                   W_wrong_1=w1/TR2, W_wrong_10=w10/TR2, depth_readback_err=float(derr), cell_bits=cb)
        rows7.append(row)
        print(f"   {n:2d}  {sdep:5d}  {row['radius']:6.2f} | {go/TR2:8.2f}  {g1/TR2:5.2f}  {g10/TR2:5.2f} | {bo/TR2:8.2f}  {b1/TR2:5.2f}  {b10/TR2:5.2f} | {w1/TR2:5.2f}  {w10/TR2:5.2f} | {mp.nstr(derr, 2):>28} | {cb}")
OUT['end_to_end'] = rows7

# ---------- 8. small figures ----------
print("\n8. SMALL FIGURES")
rpc = mpf(rows2[-1]['radius'])/rows2[-1]['n']
print(f"   tile word: 3 bits a crossing, {float(rpc):.3f} of radius a crossing = {float(3/rpc):.2f} bits for each unit of radius")
for s_ in (1, 2, 4):
    print(f"   share of a tile's volume deeper than {s_} in a well: {float(100*6*vol_one*exp(-2*mpf(s_))/vol_tot):.3f} %")
OUT['bits_per_radius'] = float(3/rpc)
OUT['volume_deeper'] = {str(s_): float(6*vol_one*exp(-2*mpf(s_))/vol_tot) for s_ in (1, 2, 4)}
json.dump(OUT, open(RESULT, 'w'), indent=1)
print(f"t = {time.time()-T2:.1f} s; saved whitehead_address.json")

# ---------- part 4 (one cell of the session that first ran this) ----------
nr2 = np.random.default_rng(20261230)
NP = 200000
print("9. SHARED PREFIX IN A WELL: two atoms a true distance d apart; how many levels up is the smallest cell that holds both (found by XOR + leading zeros of the cell numbers)")
print("   d      same cell  1 up   2 up   3 up   4+ up | both in one cell or in touching cells")
rows9 = []
for d in (0.1, 0.5, 1.0):
    s = nr2.uniform(5, 15, NP); t = np.exp(s)
    U = nr2.uniform(0, 2.0**40, NP); V = nr2.uniform(0, 2.0**40, NP)
    # second point at exact distance d in a random direction (half-space geodesic step)
    v = nr2.normal(size=(NP, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    # hyperboloid step in the frame of the first point (placed at (0, 1)), then scale by t and shift
    x0 = np.cosh(d); xs = np.sinh(d)*v
    r = x0 - xs[:, 2]; z1 = xs[:, 0]/r; z2 = xs[:, 1]/r; tn = 1/r
    chk = np.arccosh(1 + (z1**2 + z2**2 + (tn-1)**2)/(2*tn))
    U2 = U + t*z1; V2 = V + t*z2; t2 = t*tn
    ka = np.floor(np.log2(t)).astype(np.int64); kb = np.floor(np.log2(t2)).astype(np.int64)
    ia, ja = np.floor(U/2.0**ka).astype(np.int64), np.floor(V/2.0**ka).astype(np.int64)
    ib, jb = np.floor(U2/2.0**kb).astype(np.int64), np.floor(V2/2.0**kb).astype(np.int64)
    K = np.maximum(ka, kb)
    A1, A2 = ia >> (K-ka), ja >> (K-ka); B1, B2 = ib >> (K-kb), jb >> (K-kb)
    x = (A1 ^ B1) | (A2 ^ B2)
    up = np.where(x == 0, 0, np.floor(np.log2(np.maximum(x, 1))).astype(np.int64) + 1)   # bit length of the XOR = levels to climb
    lev = (K - np.minimum(ka, kb)) + up          # levels above the lower of the two cells
    # touching test on the closed boxes of the two cells
    lo = lambda i, k: i*2.0**k; hi = lambda i, k: (i+1)*2.0**k
    touch = (lo(ia,ka) <= hi(ib,kb)) & (lo(ib,kb) <= hi(ia,ka)) & (lo(ja,ka) <= hi(jb,kb)) & (lo(jb,kb) <= hi(ja,ka)) & (np.abs(ka-kb) <= 1)
    sh = [float((lev == i).mean()) for i in range(4)] + [float((lev >= 4).mean())]
    rows9.append(dict(d=d, same=sh[0], up1=sh[1], up2=sh[2], up3=sh[3], up4plus=sh[4], touching=float(touch.mean()), dist_check=float(np.abs(chk-d).max())))
    print(f"   {d:3.1f}    {sh[0]:8.3f}  {sh[1]:5.3f}  {sh[2]:5.3f}  {sh[3]:5.3f}  {sh[4]:5.3f} | {touch.mean():.4f}     (step length check: worst error {np.abs(chk-d).max():.1e})")
OUT['prefix'] = rows9
json.dump(OUT, open(RESULT, 'w'), indent=1)
