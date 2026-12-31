#!/usr/bin/env python3
"""ONE_MIND §3.7.25, part 2: one cell of the Whitehead space, exactly (the group W and its ideal octahedron).

Provenance: written for this repository (2026-12-29, thread "Research and redesign the toroidal kernel"), in a
cloud analysis session, and committed as it ran, without the lines that filled a page for the owner. Ours;
nothing copied. Standard library, numpy and SnapPy (3.3.2 when first run).

W = < z + 2, z + i, z / ((-1 - i) z + 1) > inside PSL(2, Z[i]). The generators were recalled from the
literature (Wielenberg 1978, recalled and not looked up); nothing below trusts them. whitehead_forced.py finds
the group by search, and this script checks what it uses: every matrix has determinant 1, the eight faces of
the regular ideal octahedron on inf, (1+i)/2, 1+i, 0, i, 1 are glued in pairs by elements of W, the six corners
fall into two wells, and SnapPy reads the drawn curve pair as the Whitehead link (m129).

What it prints: the face pairs, the well of each corner, the number of copies of the cell by number of face
crossings, the lattice of each well's cross-section, the link checks, and volume, wells and homology from SnapPy.
What it writes: whitehead_cell.json in the folder given as the first argument (default: the current folder).
whitehead_address.py reads the eight face matrices from it.

Run:  python3 scripts/verify/whitehead_cell.py evidence/d2-attention/linux-x86_64 > evidence/d2-attention/linux-x86_64/whitehead_cell.txt
"""
import os, sys
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else '.'
import json, math, numpy as np, snappy
print('python %s, numpy %s, snappy %s' % (sys.version.split()[0], np.__version__, snappy.__version__))

# ---------- exact Gaussian-integer arithmetic ----------
def gmul(a,b): return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])
def gadd(a,b): return (a[0]+b[0], a[1]+b[1])
def gneg(a): return (-a[0], -a[1])
def gnorm(a): return a[0]*a[0]+a[1]*a[1]
def gdivround(a,b):
    n=gnorm(b); x=a[0]*b[0]+a[1]*b[1]; y=a[1]*b[0]-a[0]*b[1]
    return ((2*x+n)//(2*n), (2*y+n)//(2*n))
def ggcd(a,b):
    while b!=(0,0):
        q=gdivround(a,b); a,b=b,gadd(a,gneg(gmul(q,b)))
    return a
def gdivexact(a,b):
    n=gnorm(b); x=a[0]*b[0]+a[1]*b[1]; y=a[1]*b[0]-a[0]*b[1]
    assert x%n==0 and y%n==0
    return (x//n,y//n)
UNITS=[(1,0),(0,1),(-1,0),(0,-1)]
def pt(p,q):
    g=ggcd(p,q); p=gdivexact(p,g); q=gdivexact(q,g)
    return min((gmul(p,u),gmul(q,u)) for u in UNITS)
def mmul(m,n):
    a,b,c,d=m; e,f,g,h=n
    return (gadd(gmul(a,e),gmul(b,g)), gadd(gmul(a,f),gmul(b,h)),
            gadd(gmul(c,e),gmul(d,g)), gadd(gmul(c,f),gmul(d,h)))
def minv(m): a,b,c,d=m; return (d,gneg(b),gneg(c),a)
def mkey(m): return min(m, tuple(gneg(x) for x in m))
def act(m,P):
    a,b,c,d=m; p,q=P
    return pt(gadd(gmul(a,p),gmul(b,q)), gadd(gmul(c,p),gmul(d,q)))
def det(m): a,b,c,d=m; return gadd(gmul(a,d),gneg(gmul(b,c)))

E=(1,0); Z0=(0,0); Ii=(0,1); ID=(E,Z0,Z0,E)
# W = < z+2, z+i, z/((-1-i)z+1) >  (space B of whitehead_forced.py)
A=(E,(2,0),Z0,E); B=(E,Ii,Z0,E); C=(E,Z0,(-1,-1),E)
gens=[A,B,C]; gens+=[minv(g) for g in gens]
assert all(det(g)==E for g in gens)

# regular ideal octahedron: inf, (1+i)/2 | 1+i, 0 | i, 1   (opposite pairs)
V=[pt(E,Z0), pt((1,1),(2,0)), pt((1,1),E), pt(Z0,E), pt(Ii,E), pt(E,E)]
names=['inf','(1+i)/2','1+i','0','i','1']
opp=[(0,1),(2,3),(4,5)]
faceidx=[(a,b,c) for a in opp[0] for b in opp[1] for c in opp[2]]
faces=[frozenset((V[a],V[b],V[c])) for a,b,c in faceidx]
Oset=frozenset(V)
def img(m): return frozenset(act(m,v) for v in V)

# ---------- neighbours of the cell across each face ----------
seen={Oset:ID}; frontier=[ID]; nb={}; depth=0
while len(nb)<8 and depth<10:
    depth+=1; new=[]
    for m in frontier:
        for g in gens:
            m2=mmul(m,g); S=img(m2)
            if S in seen:
                assert mkey(seen[S])==mkey(m2), 'W does not act freely on octahedra'
                continue
            seen[S]=m2; new.append(m2)
            inter=S&Oset
            if len(inter)==3 and inter in faces:
                assert inter not in nb
                nb[inter]=m2
    frontier=new
assert len(nb)==8, len(nb)
pair={}
for k,F in enumerate(faces):
    wi=minv(nb[F]); P=frozenset(act(wi,v) for v in F)
    assert P in faces
    pair[k]=faces.index(P); assert mkey(nb[P])==mkey(wi)
assert all(pair[pair[k]]==k and pair[k]!=k for k in range(8))

# ---------- which corners feed which well ----------
par=list(range(6))
def find(x):
    while par[x]!=x: x=par[x]
    return x
for k,F in enumerate(faces):
    wi=minv(nb[F])
    for v in F:
        a,b=find(V.index(v)),find(V.index(act(wi,v)))
        if a!=b: par[b]=a
cls={}
for i in range(6): cls.setdefault(find(i),[]).append(i)
classes=sorted(cls.values(), key=len)
assert [len(c) for c in classes]==[2,4], classes
well=[0 if i in classes[0] else 1 for i in range(6)]

# ---------- unrolled copies by generation (steps through faces) ----------
W8=[nb[F] for F in faces]
seenm={mkey(ID):0}; layers=[[ID]]
for dd in range(1,6):
    new=[]
    for m in layers[-1]:
        for w in W8:
            m2=mmul(m,w); k=mkey(m2)
            if k in seenm: continue
            seenm[k]=dd; new.append(m2)
    layers.append(new)
counts=[len(L) for L in layers]

# ---------- the two wells' flat cross-sections, straight from W ----------
allm=[m for L in layers for m in L]
tin=[]; t0=[]
for m in allm:
    a,b,c,d=m
    if c==Z0 and mkey(m)!=mkey(ID):
        assert a in (E,(-1,0)); tin.append(gmul(b,a))
    if b==Z0 and mkey(m)!=mkey(ID):
        assert a in (E,(-1,0)); t0.append(gmul(c,a))
def lat(vs):
    g=0
    for x in vs:
        for y in vs: g=math.gcd(g, abs(x[0]*y[1]-x[1]*y[0]))
    s=min(vs,key=gnorm)
    l=min((v for v in vs if v[0]*s[1]-v[1]*s[0]!=0), key=gnorm)
    return dict(area=g, short=list(s), long=list(l), n_short=gnorm(s), n_long=gnorm(l), dot=s[0]*l[0]+s[1]*l[1], found=len(vs))
Linf=lat(tin); L0=lat(t0)
assert well[0]==0 and well[3]==1, (well)
assert (Linf['area'],Linf['n_short'],Linf['n_long'],Linf['dot'])==(2,1,4,0), Linf
assert (L0['area'],L0['n_short'],L0['n_long'],L0['dot'])==(4,2,8,0), L0

# ---------- the knot drawing: is this curve pair really the Whitehead link? ----------
LP=dict(ly=0.55, lz=0.14, r=0.50, h=0.34)
def link_curves(N,p):
    t=np.linspace(0,2*np.pi,N,endpoint=False)
    A_=np.stack([np.cos(t), p['ly']*np.sin(2*t), p['lz']*np.sin(t)],1)
    B_=np.stack([p['r']*np.cos(t), p['r']*np.sin(t), p['h']*np.sin(2*t)],1)
    return [A_,B_]
def pd_from_curves(curves,tilt):
    ax,ay=tilt
    Rx=np.array([[1,0,0],[0,np.cos(ax),-np.sin(ax)],[0,np.sin(ax),np.cos(ax)]])
    Ry=np.array([[np.cos(ay),0,np.sin(ay)],[0,1,0],[-np.sin(ay),0,np.cos(ay)]])
    P=[c@(Rx@Ry).T for c in curves]
    p1=np.concatenate(P); p2=np.concatenate([np.roll(c,-1,axis=0) for c in P]); d=p2-p1
    comp=np.concatenate([np.full(len(c),i) for i,c in enumerate(P)])
    idx=np.concatenate([np.arange(len(c)) for c in P]); nper=[len(c) for c in P]
    dx=p1[None,:,0]-p1[:,None,0]; dy=p1[None,:,1]-p1[:,None,1]
    den=d[:,None,0]*d[None,:,1]-d[:,None,1]*d[None,:,0]
    with np.errstate(divide='ignore',invalid='ignore'):
        s=(dx*d[None,:,1]-dy*d[None,:,0])/den
        u=(dx*d[:,None,1]-dy*d[:,None,0])/den
    ok=(s>0)&(s<1)&(u>0)&(u<1)
    cr=[]
    for a,b in zip(*np.where(np.triu(ok,1))):
        if comp[a]==comp[b] and (idx[a]-idx[b])%nper[comp[a]] in (0,1,nper[comp[a]]-1): continue
        cr.append((a,s[a,b],p1[a,2]+s[a,b]*d[a,2], b,u[a,b],p1[b,2]+u[a,b]*d[b,2]))
    visits={i:[] for i in range(len(P))}
    for k,(a,sa,za,b,ub,zb) in enumerate(cr):
        visits[comp[a]].append((idx[a]+sa,k,'a')); visits[comp[b]].append((idx[b]+ub,k,'b'))
    lab={}; base=0
    for ci in sorted(visits):
        vs=sorted(visits[ci]); m=len(vs)
        for j,(pos,k,which) in enumerate(vs): lab[(k,which)]=(base+j+1, base+((j+1)%m)+1)
        base+=m
    pd=[]
    for k,(a,sa,za,b,ub,zb) in enumerate(cr):
        (un,ui),(ov,oi)=((('a',a),('b',b)) if za<zb else (('b',b),('a',a)))
        uin,uout=lab[(k,un)]; oin,oout=lab[(k,ov)]
        ud=d[ui,:2]; od=d[oi,:2]
        pd.append([uin,oout,uout,oin] if od[0]*ud[1]-od[1]*ud[0]>0 else [uin,oin,uout,oout])
    return pd
m129=snappy.Manifold('m129'); m125=snappy.Manifold('m125')
link_checks=[]
for tilt in [(0.0,0.0),(0.11,0.07),(0.9,0.4)]:
    pd=pd_from_curves(link_curves(300,LP),tilt)
    Lk=snappy.Link(pd); M=Lk.exterior()
    link_checks.append(dict(tilt=list(tilt), crossings=len(pd), components=len(Lk.link_components), cusps=M.num_cusps(),
        volume=round(float(M.volume()),6), is_whitehead=bool(M.is_isometric_to(m129)), is_m125=bool(M.is_isometric_to(m125))))
assert all(c['is_whitehead'] and not c['is_m125'] and c['components']==2 for c in link_checks), link_checks

# ---------- the facts kept ----------
vol=float(m129.volume())
def ballvol(r): return math.pi*(math.sinh(2*r)-2*r)
cap=[[s, int(vol//ballvol(s/2))] for s in (1.0,0.5,0.25)]
assert [c[1] for c in cap]==[6,55,446], cap
G=lambda z: [int(z[0]),int(z[1])]
data=dict(
  verts=names, well=well, opposite=opp,
  faces=[dict(v=list(faceidx[k]), partner=pair[k], w=[G(x) for x in nb[faces[k]]]) for k in range(8)],
  gen_counts=counts, lattice_well0=Linf, lattice_well1=L0,
  corners=[len(classes[0]),len(classes[1])], cells=[2*len(classes[0]),2*len(classes[1])],
  link=LP, link_checks=link_checks,
  facts=dict(volume=round(vol,6), cusps=int(m129.num_cusps()), homology=str(m129.homology()),
             cusp_shapes=[str(x) for x in m129.cusp_info('shape')], capacity=cap))
json.dump(data, open(os.path.join(OUT_DIR, 'whitehead_cell.json'), 'w'), separators=(',',':'))
print('neighbours found at word depth', depth)
print('well of each corner', dict(zip(names,well)), 'classes', [[names[i] for i in c] for c in classes])
print('face pairs', sorted({tuple(sorted((k,pair[k]))) for k in range(8)}), 'faces', [[names[i] for i in f] for f in faceidx])
print('copies by generation', counts, 'total', sum(counts))
print('well at inf', Linf); print('well at 0', L0)
print('link checks', link_checks)
print('facts', data['facts'])
