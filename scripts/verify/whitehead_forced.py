#!/usr/bin/env python3
"""ONE_MIND §3.7.25, part 3: what four premises force. Every torsion-free subgroup of index 12 of the Picard group.

Provenance: written for this repository (2026-12-29, thread "Research and redesign the toroidal kernel"), in a
cloud analysis session, and committed as it ran, without the lines that wrote the session's note. Ours; nothing
copied. Standard library and SnapPy (3.3.2 when first run).

The premises are postulates, not results (ONE_MIND §3.7.25): P1 the lattice is the Gaussian integers, so the
group sits in the Picard group PSL(2, Z[i]); P2 no point is fixed by a group element (no torsion); P3 the
smallest such space; P4 a well's cross-section is two right-angled circles in the ratio 2 : 1.

What it does, with exact integer arithmetic on matrices (no presentation is trusted):
  part 1  lists the elements of finite order, enumerates every subgroup of index up to 12 by coset tables,
          keeps the torsion-free ones, sorts them into conjugacy classes, and for each class counts its wells,
          their widths, the lattice of each cross-section, the first homology and the level;
  part 2  hands each class to SnapPy for the manifold it is, its volume and its wells' shapes, lists the census
          manifolds made of one octahedron, and reads the cross-section of the 12-well group Gamma(2+2i);
  part 3  the order of the hub's symmetry group, the symmetries of the two classes, the wells each takes, and
          the path on a well that turns the short circle twice for each turn of the long one.

The three files of intermediate results go to the folder given as the first argument, or to a temporary folder.
The record in the repository is what is printed.

Run:  python3 scripts/verify/whitehead_forced.py > evidence/d2-attention/linux-x86_64/whitehead_forced.txt
"""
import os, sys, tempfile
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
print('python %s' % sys.version.split()[0])
import time, json, os
t0=time.time()
# ---------- exact Gaussian integers and PSL(2,Z[i]) matrices ----------
def gadd(x,y): return (x[0]+y[0], x[1]+y[1])
def gneg(x): return (-x[0], -x[1])
def gsub(x,y): return (x[0]-y[0], x[1]-y[1])
def gmul(x,y): return (x[0]*y[0]-x[1]*y[1], x[0]*y[1]+x[1]*y[0])
ZERO=(0,0); ONE=(1,0); GI=(0,1)
def mmul(A,B):
    a,b,c,d=A; e,f,g,h=B
    return (gadd(gmul(a,e),gmul(b,g)), gadd(gmul(a,f),gmul(b,h)), gadd(gmul(c,e),gmul(d,g)), gadd(gmul(c,f),gmul(d,h)))
def minv(A): a,b,c,d=A; return (d, gneg(b), gneg(c), a)
def mneg(A): return tuple(gneg(x) for x in A)
def pcanon(A): B=mneg(A); return A if A<=B else B
def mdet(A): a,b,c,d=A; return gsub(gmul(a,d),gmul(b,c))
IDM=(ONE,ZERO,ZERO,ONE); PID=pcanon(IDM)
def T(b): return (ONE,b,ZERO,ONE)
a_=(ZERO,(-1,0),ONE,ZERO); t_=T(ONE); u_=T(GI); l_=(GI,ZERO,ZERO,(0,-1))
LETM={'a':a_,'l':l_,'t':t_,'T':minv(t_),'u':u_,'U':minv(u_)}
INV={'a':'a','l':'l','t':'T','T':'t','u':'U','U':'u'}
LET=['a','l','t','T','u','U']; GENS=['a','l','t','u']
RELS=['aa','ll','alal','tltl','ulul','atatat','ualualual','tuTU']   # standard presentation of the Picard group (Fine; Swan)
def wmat(w):
    R=IDM
    for x in w: R=mmul(R,LETM[x])
    return R
for r in RELS: assert pcanon(wmat(r))==PID, r
def ground(x,y):
    n=y[0]*y[0]+y[1]*y[1]; p=(x[0]*y[0]+x[1]*y[1], x[1]*y[0]-x[0]*y[1])
    return ((2*p[0]+n)//(2*n), (2*p[1]+n)//(2*n))
def tword(q): return ('t'*q[0] if q[0]>=0 else 'T'*(-q[0])) + ('u'*q[1] if q[1]>=0 else 'U'*(-q[1]))
def decompose(M):          # Euclidean algorithm: any matrix as a word in a, l, t, u
    w=''; a,b,c,d=M
    while c!=ZERO:
        q=ground(a,c); a=gsub(a,gmul(q,c)); b=gsub(b,gmul(q,d)); w+=tword(q)
        a,b,c,d=c,d,gneg(a),gneg(b); w+='a'
    if a==ONE: w+=tword(b)
    elif a==(-1,0): w+=tword(gneg(b))
    elif a==GI: w+='l'+tword(gmul((0,-1),b))
    else: w+='l'+tword(gmul(GI,b))
    return w
# ---------- finite-order elements ----------
def gdiv(x,y):
    n=y[0]*y[0]+y[1]*y[1]; p=(x[0]*y[0]+x[1]*y[1], x[1]*y[0]-x[0]*y[1])
    return None if (p[0]%n or p[1]%n) else (p[0]//n,p[1]//n)
r3=[(x,y) for x in range(-3,4) for y in range(-3,4)]; r2=[(x,y) for x in range(-2,3) for y in range(-2,3)]
ell=set()
for a in r3:
    for d in r3:
        if gadd(a,d) not in ((0,0),(1,0),(-1,0)): continue
        for c in r2:
            if c==ZERO:
                if gmul(a,d)!=ONE: continue
                for b in r3: ell.add(pcanon((a,b,c,d)))
            else:
                b=gdiv(gsub(gmul(a,d),ONE),c)
                if b is not None: ell.add(pcanon((a,b,c,d)))
ell=sorted(ell); ellw=[decompose(e) for e in ell]
assert all(pcanon(wmat(w))==e for w,e in zip(ellw,ell))
print('finite-order elements:', len(ell), ' longest word', max(map(len,ellw)))
# ---------- low-index subgroup search (coset tables, standard numbering: one table per subgroup) ----------
def search(n, torsion_free, tlimit=600):
    tab={x:[None]*n for x in LET}; out=[]; stat={'nodes':0}; ts=time.time()
    def define(c,x,d,trail):
        if tab[x][c] is not None: return tab[x][c]==d
        if tab[INV[x]][d] is not None: return tab[INV[x]][d]==c
        if torsion_free and x in 'al' and c==d: return False
        tab[x][c]=d; trail.append((x,c))
        if not (INV[x]==x and c==d): tab[INV[x]][d]=c; trail.append((INV[x],d))
        return True
    def scan(k,trail):
        ch=True
        while ch:
            ch=False
            for r in RELS:
                m=len(r)
                for c in range(k):
                    i=0; f=c
                    while i<m and tab[r[i]][f] is not None: f=tab[r[i]][f]; i+=1
                    j=m-1; b=c
                    while j>=i and tab[INV[r[j]]][b] is not None: b=tab[INV[r[j]]][b]; j-=1
                    if j<i:
                        if f!=b: return False
                    elif j==i:
                        if not define(f,r[i],b,trail): return False
                        ch=True
        return True
    def free_ok(k):
        ta,tl,tt,tT,tu=tab['a'],tab['l'],tab['t'],tab['T'],tab['u']
        for c in range(k):
            L=tl[c]
            if L is not None:
                if ta[c]==L or tt[c]==L or tu[c]==L: return False            # al, tl, ul fix c
                if tt[c] is not None and tu[tt[c]]==L: return False            # tul fixes c
                if tu[c] is not None and ta[tu[c]] is not None and ta[tu[c]]==L: return False   # ual fixes c
            if ta[c] is not None and ta[c]==tT[c]: return False                 # at fixes c
        return True
    def dfs(k):
        stat['nodes']+=1
        if time.time()-ts>tlimit: raise TimeoutError
        for c in range(k):
            for x in LET:
                if tab[x][c] is None:
                    cands=[d for d in range(k) if tab[INV[x]][d] is None]
                    if k<n: cands.append(k)
                    for d in cands:
                        trail=[]; k2=k+1 if d==k else k
                        if define(c,x,d,trail) and scan(k2,trail) and (not torsion_free or free_ok(k2)): dfs(k2)
                        for (y,e) in trail: tab[y][e]=None
                    return
        if k==n: out.append({x:tab[x][:] for x in LET})
    dfs(1); return out, stat['nodes']
chk,_=search(2,False); print('check: index-2 subgroups of the Picard group:', len(chk), '(3 expected for abelianisation Z2 x Z2)')
tabs,nodes=search(12,True)
print('index-12 tables passing the cheap freeness tests:', len(tabs), ' nodes', nodes, ' %.1fs'%(time.time()-t0))
def act(tb,c,w):
    for x in w: c=tb[x][c]
    return c
def torsion_free(tb,n): return all(act(tb,c,w)!=c for w in ellw for c in range(n))
tf=[tb for tb in tabs if torsion_free(tb,12)]
print('torsion-free subgroups of index 12 (all %d finite-order elements act freely):'%len(ell), len(tf))
def standard(tb,base):
    new={base:0}; order=[base]; i=0; rows=[]
    while i<len(order):
        c=order[i]; row=[]
        for x in LET:
            d=tb[x][c]
            if d not in new: new[d]=len(order); order.append(d)
            row.append(new[d])
        rows.append(tuple(row)); i+=1
    return tuple(rows)
def from_rows(rows): return {x:[rows[c][k] for c in range(len(rows))] for k,x in enumerate(LET)}
def canon(tb,n): return min(standard(tb,b) for b in range(n))
classes={}
for tb in tf: classes.setdefault(canon(tb,12),[]).append(tb)
keys=sorted(classes)
print('conjugacy classes in the Picard group:', len(keys), ' sizes', [len(classes[k]) for k in keys])
# outer symmetries: conjugation by diag(i,1) (a->al, t->u, u->t^-1) and complex conjugation (u->u^-1)
def conjD(M): a,b,c,d=M; return (a,gmul(GI,b),gmul((0,-1),c),d)
assert pcanon(conjD(t_))==pcanon(u_) and pcanon(conjD(u_))==pcanon(minv(t_)) and pcanon(conjD(a_))==pcanon(mmul(a_,l_)) and pcanon(conjD(l_))==pcanon(l_)
def sigD(tb,n): return {'a':[tb['l'][tb['a'][c]] for c in range(n)],'l':tb['l'][:],'t':tb['u'][:],'T':tb['U'][:],'u':tb['T'][:],'U':tb['t'][:]}
def sigC(tb): return {'a':tb['a'][:],'l':tb['l'][:],'t':tb['t'][:],'T':tb['T'][:],'u':tb['U'][:],'U':tb['u'][:]}
par={k:k for k in keys}
def find(k):
    while par[k]!=k: k=par[k]
    return k
for k in keys:
    tb=from_rows(k)
    for im in (canon(sigD(tb,12),12), canon(sigC(tb),12)):
        assert im in par; par[find(im)]=find(k)
iso={}
for k in keys: iso.setdefault(find(k),[]).append(k)
print('classes up to the outer symmetries (isometry candidates):', len(iso))
# ---------- invariants ----------
def snf_diag(M):
    M=[r[:] for r in M]; R=len(M); C=len(M[0]); top=0; diag=[]
    while top<R and top<C:
        piv=None
        for i in range(top,R):
            for j in range(top,C):
                if M[i][j] and (piv is None or abs(M[i][j])<abs(M[piv[0]][piv[1]])): piv=(i,j)
        if piv is None: break
        i,j=piv; M[top],M[i]=M[i],M[top]
        for r in M: r[top],r[j]=r[j],r[top]
        while True:
            p=M[top][top]; again=False
            for i in range(top+1,R):
                if M[i][top]:
                    q=M[i][top]//p; M[i]=[x-q*y for x,y in zip(M[i],M[top])]
                    if M[i][top]: M[top],M[i]=M[i],M[top]; again=True; break
            if again: continue
            for j in range(top+1,C):
                if M[top][j]:
                    q=M[top][j]//p
                    for r in M[top:]: r[j]-=q*r[top]
                    if M[top][j]:
                        for r in M: r[top],r[j]=r[j],r[top]
                        again=True; break
            if not again: break
        diag.append(abs(M[top][top])); top+=1
    return diag
def h1(tb,n):
    idx={(c,g):c*4+k for c in range(n) for k,g in enumerate(GENS)}
    tree=set(); seen={0}; q=[0]
    while q:
        c=q.pop(0)
        for g in GENS:
            d=tb[g][c]
            if d not in seen: seen.add(d); tree.add((c,g)); q.append(d)
            e=tb[INV[g]][c]
            if e not in seen: seen.add(e); tree.add((e,g)); q.append(e)
    rows=[]
    for r in RELS:
        for c in range(n):
            row=[0]*(4*n); cur=c
            for x in r:
                if x in GENS: row[idx[(cur,x)]]+=1; cur=tb[x][cur]
                else: p=tb[x][cur]; row[idx[(p,INV[x])]]-=1; cur=p
            assert cur==c; rows.append(row)
    keep=[j for k,j in idx.items() if k not in tree]
    d=snf_diag([[row[j] for j in keep] for row in rows])
    return len(keep)-len(d), sorted(x for x in d if x>1)
print('check: H1 of the Picard group itself:', h1({x:[0] for x in LET},1))
def cusps(tb,n):
    seen=set(); res=[]
    for c0 in range(n):
        if c0 in seen: continue
        orb={c0}; q=[c0]
        while q:
            c=q.pop()
            for x in ('l','t','T','u','U'):
                d=tb[x][c]
                if d not in orb: orb.add(d); q.append(d)
        seen|=orb
        vecs=[]
        for m in range(-12,13):
            for k in range(-12,13):
                if (m,k)!=(0,0) and act(tb,c0,tword((m,k)))==c0: vecs.append((m*m+k*k,m,k))
        vecs.sort(); v1=vecs[0]
        v2=next(v for v in vecs if v1[1]*v[2]-v1[2]*v[1]!=0)
        res.append(dict(width=len(orb), n1=v1[0], n2=v2[0], dot=abs(v1[1]*v2[1]+v1[2]*v2[2]), area=abs(v1[1]*v2[2]-v1[2]*v2[1]),
                        v1=[v1[1],v1[2]], v2=[v2[1],v2[2]]))
    return sorted(res,key=lambda r:(r['width'],r['n1'],r['n2']))
def gmod(x,m):
    n=m[0]*m[0]+m[1]*m[1]; p=(x[0]*m[0]+x[1]*m[1], x[1]*m[0]-x[0]*m[1]); q=((2*p[0]+n)//(2*n),(2*p[1]+n)//(2*n))
    return gsub(x,gmul(q,m))
def pred(A,m):
    B=tuple(gmod(x,m) for x in A); C=tuple(gmod(gneg(x),m) for x in A); return B if B<=C else C
def closure(gens,m):
    i0=pred(IDM,m); seen={i0}; fr=[i0]; gr=[pred(g,m) for g in gens]
    while fr:
        nx=[]
        for x in fr:
            for g in gr:
                y=pred(mmul(x,g),m)
                if y not in seen: seen.add(y); nx.append(y)
        fr=nx
    return len(seen)
full={m:closure([a_,l_,t_,u_],m) for m in ((2,2),(4,0))}
def schreier(tb,n):
    rep={0:IDM}; q=[0]
    while q:
        c=q.pop(0)
        for x in LET:
            d=tb[x][c]
            if d not in rep: rep[d]=mmul(rep[c],LETM[x]); q.append(d)
    return [mmul(mmul(rep[c],LETM[x]),minv(rep[tb[x][c]])) for c in range(n) for x in GENS]
Wg=[decompose(g) for g in (T((2,0)),T((0,1)),(ONE,ZERO,(-1,-1),ONE))]
out=[]
for ci,(rootk,members) in enumerate(sorted(iso.items())):
    for k in members:
        tb=from_rows(k); cs=cusps(tb,12); fr,tors=h1(tb,12); sg=schreier(tb,12)
        lev={m:full[m]//closure(sg,m) for m in full}
        isW=any(all(act(tb,c,w)==c for w in Wg) for c in range(12))
        two=all(r['dot']==0 and r['n2']==4*r['n1'] for r in cs)
        rec=dict(iso_class=ci, n_subgroups=len(classes[k]), cusps=len(cs), widths=[r['width'] for r in cs], tori=cs, h1_free=fr, h1_torsion=tors,
                 image_index_mod_2p2i=lev[(2,2)], image_index_mod_4=lev[(4,0)], is_W=isW, all_wells_2to1=two, table=[list(r) for r in k])
        out.append(rec)
        print('class', ci, '| subgroups', rec['n_subgroups'], '| cusps', rec['cusps'], 'widths', rec['widths'],
              '| tori (n1,n2,dot)', [(r['n1'],r['n2'],r['dot']) for r in cs], '| H1 Z^%d'%fr, tors,
              '| image index mod 2+2i, 4:', lev[(2,2)], lev[(4,0)], '| W' if isW else '', '| 2:1' if two else '')
json.dump(dict(n_elliptic=len(ell), n_tables=len(tabs), n_torsion_free=len(tf), n_classes=len(keys), n_iso=len(iso), classes=out, psl_order={'2+2i':full[(2,2)],'4':full[(4,0)]}),
          open(os.path.join(OUT_DIR, 'whitehead_forced_search.json'), 'w'))
print('done %.1fs'%(time.time()-t0))

# ---------- part 2 (one cell of the session that first ran this) ----------
import snappy, json
assert 'pred' in globals() and 'T' in globals()
print('snappy', snappy.__version__)
def reduce_tau(z):
    z=complex(z)
    if z.imag<0: z=z.conjugate()
    for _ in range(500):
        z=complex(z.real-round(z.real), z.imag)
        if abs(z)<1-1e-12: z=-1/z
        else: break
    return z
WL=snappy.Manifold('L5a1')      # the Whitehead link, from the link table
def info(M):
    sh=[reduce_tau(complex(s)) for s in M.cusp_info('shape')]
    return dict(name=M.name(), ident=[str(x) for x in M.identify()][:3], vol=round(float(M.volume()),6), cusps=M.num_cusps(), H1=str(M.homology()),
                tau=sorted((round(abs(z.real),5), round(z.imag,5)) for z in sh), isometric_to_whitehead_link=bool(M.is_isometric_to(WL)))
res={}
for nm in ('L5a1','m129','m125'):
    res[nm]=info(snappy.Manifold(nm)); print(nm, res[nm])
cen=[]
try:
    cen=[M for M in snappy.OctahedralOrientableCuspedCensus(solids=1)]
except Exception as e:
    print('census call failed:', repr(e)[:120])
    for i in range(20):
        try: cen.append(snappy.Manifold('ooct01_%05d'%i))
        except Exception: break
print('orientable cusped manifolds made of ONE regular ideal octahedron in the census:', len(cen))
res['census_one_octahedron']=[info(M) for M in cen]
for r in res['census_one_octahedron']: print('  ', r)
# cusp shape of the 12-well group Gamma(2+2i): translations z -> z+b inside it
m=(2,2); vec=sorted((x*x+y*y,x,y) for x in range(-6,7) for y in range(-6,7) if (x,y)!=(0,0) and pred(T((x,y)),m)==pred(IDM,m))
v1=vec[0]; v2=next(v for v in vec if v1[1]*v[2]-v1[2]*v[1]!=0)
g=dict(n1=v1[0], n2=v2[0], dot=abs(v1[1]*v2[1]+v1[2]*v2[2]), area=abs(v1[1]*v2[2]-v1[2]*v2[1]))
print('Gamma(2+2i) cusp lattice (n1, n2, dot, area):', g, ' 2:1' if (g['dot']==0 and g['n2']==4*g['n1']) else ' not 2:1 (square)' if g['n1']==g['n2'] and g['dot']==0 else '')
res['gamma_2p2i_cusp']=g
json.dump(res, open(os.path.join(OUT_DIR, 'whitehead_forced_snappy.json'), 'w'))

# ---------- part 3 (one cell of the session that first ran this) ----------
import json, snappy
need=['gadd','gmul','gsub','gneg','mmul','minv','pcanon','IDM','T','a_','l_','t_','u_','LET','LETM','GENS','INV','decompose','act','from_rows','ell','schreier','pred','gmod','tword']
miss=[n for n in need if n not in globals()]; assert not miss, miss
R=json.load(open(os.path.join(OUT_DIR, 'whitehead_forced_search.json'))); cls=R['classes']
def closure_set(gens,m):
    i0=pred(IDM,m); seen={i0}; fr=[i0]; gr=[pred(g,m) for g in gens]
    while fr:
        nx=[]
        for x in fr:
            for g in gr:
                y=pred(mmul(x,g),m)
                if y not in seen: seen.add(y); nx.append(y)
        fr=nx
    return seen
LEVELS={'2+i':(2,1),'2-i':(2,-1),'2+2i':(2,2),'4':(4,0)}
FULL={k:len(closure_set([a_,l_,t_,u_],m)) for k,m in LEVELS.items()}
print('order of PSL(2, Z[i]/m):', FULL)
# hub: elements of the Picard group that permute the six corners of the octahedron inf,0,1,i,1+i,(1+i)/2
V=[((1,0),(0,0)),((0,0),(1,0)),((1,0),(1,0)),((0,1),(1,0)),((1,1),(1,0)),((1,1),(2,0))]
def mob(M,P):
    a,b,c,d=M; p,q=P; return (gadd(gmul(a,p),gmul(b,q)), gadd(gmul(c,p),gmul(d,q)))
def same(P,Q): return gsub(gmul(P[0],Q[1]),gmul(P[1],Q[0]))==(0,0)
def perm(M):
    out=[]
    for P in V:
        I=mob(M,P); k=[j for j,Q in enumerate(V) if same(I,Q)]
        if len(k)!=1: return None
        out.append(k[0])
    return tuple(out) if sorted(out)==list(range(6)) else None
hub=[e for e in ell if perm(e) is not None]; hubw=[decompose(e) for e in hub]
assert len(set(perm(e) for e in hub))==len(hub)
print('hub symmetry group order (with identity):', len(hub)+1)
extra=[]
for rec in cls:
    tb=from_rows([tuple(r) for r in rec['table']]); sg=schreier(tb,12)
    idx={}; tfree={}
    for k,m in LEVELS.items():
        S=closure_set(sg,m); assert FULL[k]%len(S)==0; idx[k]=FULL[k]//len(S)
        if idx[k]==12:
            tr=set()
            for A in S:
                t=gadd(A[0],A[3]); tr.add(gmod(t,m)); tr.add(gmod(gneg(t),m))
            tfree[k]=not any(gmod(x,m) in tr for x in ((0,0),(1,0),(-1,0)))
    # hubs = orbits of the hub group on the 12 cells; free = no hub element fixes a cell
    par=list(range(12))
    def f(x):
        while par[x]!=x: x=par[x]
        return x
    free=True
    for c in range(12):
        for w in hubw:
            d=act(tb,c,w); free&=(d!=c); par[f(d)]=f(c)
    hubs=len({f(c) for c in range(12)})
    e=dict(iso_class=rec['iso_class'], widths=rec['widths'], image_index=idx, index_exactly_12_by_matrices=(max(idx.values())==12),
           torsion_free_by_traces=tfree, hub_acts_freely=free, hubs=hubs, corners_per_well=[w//2 for w in rec['widths']], is_W=rec['is_W'])
    extra.append(e)
    print('class',e['iso_class'],'widths',e['widths'],'| image index',idx,'| exactly 12:',e['index_exactly_12_by_matrices'],'| no torsion by traces:',tfree,'| hubs',hubs,'free',free,'| corners per well',e['corners_per_well'],'W' if e['is_W'] else '')
# symmetries of the two spaces: can an isometry swap the two wells?
sym={}
for nm in ('m129','m125'):
    M=snappy.Manifold(nm); isos=M.is_isometric_to(M,return_isometries=True)
    sym[nm]=dict(isometries=len(isos), swapping_the_two_cusps=sum(1 for i in isos if list(i.cusp_images())==[1,0]))
print('self-isometries (SnapPy):', sym)
# what 12 literal wells would cost: sublattices of Z[i] by index, shape of the reduced basis
def red(v,w):
    n=lambda x:x[0]*x[0]+x[1]*x[1]
    while True:
        if n(w)<n(v): v,w=w,v
        d=v[0]*w[0]+v[1]*w[1]; k=(2*d+n(v))//(2*n(v))
        if k==0: return v,w
        w=(w[0]-k*v[0],w[1]-k*v[1])
two1=set(); square=set()
for N in range(1,13):
    for a in range(1,N+1):
        if N%a: continue
        for b in range(a):
            v,w=red((a,0),(b,N//a)); n1=v[0]*v[0]+v[1]*v[1]; n2=w[0]*w[0]+w[1]*w[1]; dot=v[0]*w[0]+v[1]*w[1]
            if dot==0 and n2==4*n1: two1.add(N)
            if dot==0 and n2==n1: square.add(N)
m21=min(two1)
widths21=sorted(2*N for N in two1 if 2*N<=12)
def parts(n,ws,lo=0):
    if n==0: return [[]]
    return [[w]+p for w in ws if w>=lo and w<=n for p in parts(n-w,ws,w)]
wells=dict(lattice_indices_with_2to1=sorted(two1), lattice_indices_square=sorted(square), smallest_2to1_lattice_index=m21, smallest_2to1_width=2*m21,
           max_wells_at_index_12=12//2, max_2to1_wells_at_index_12=12//(2*m21), ways_to_split_12_into_2to1_widths=parts(12,widths21),
           index_for_12_wells_any_shape=2*12, octahedra_for_12_wells_any_shape=2*12//12, shape_then='square (width 2 = all of Z[i])',
           index_for_12_wells_all_2to1=12*2*m21, octahedra_for_12_wells_all_2to1=12*2*m21//12)
print('wells:', wells)
# the lock path on each well of the Whitehead space: equal speed along both circles = 2 turns of the short circle per turn of the long one
Wrec=next(r for r in cls if r['is_W']); lock=[]
for t in Wrec['tori']:
    v1,v2=t['v1'],t['v2']; d=(2*v1[0]+v2[0], 2*v1[1]+v2[1]); e=(2*v1[0]-v2[0], 2*v1[1]-v2[1])
    lock.append(dict(width=t['width'], short=v1, long=v2, lock_vectors=[d,e], lock_len2=d[0]*d[0]+d[1]*d[1], short_len2=t['n1'], long_len2=t['n2'], turns_short=2, turns_long=1))
print('lock paths:', lock)
json.dump(dict(psl_orders=FULL, hub_order=len(hub)+1, classes=extra, symmetries=sym, wells=wells, lock=lock), open(os.path.join(OUT_DIR, 'whitehead_forced_extra.json'), 'w'))
