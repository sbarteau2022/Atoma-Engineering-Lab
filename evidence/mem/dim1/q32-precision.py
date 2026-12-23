"""Error of a hyperbolic distance read from Q32.31 coordinates: sheet as stored, sheet with x0 recomputed, ball.

Provenance: written in this repository (2026-12-22, packet DIST). No source counterpart.
Run: python3 -I evidence/mem/dim1/q32-precision.py
"""
# pairs at depth d, true separation s; round stored coords to 2^-31, recompute distance in high precision
from decimal import Decimal as D, getcontext
import random, math
getcontext().prec=70
Q=D(2)**31
r=lambda x:(x*Q).to_integral_value()/Q
def acosh1p(u): # acosh(1+u)
    u=max(u,D(0)); return (1+u+(u*(u+2)).sqrt()).ln()
def unit(rng):
    v=[D(rng.gauss(0,1)) for _ in range(3)]; n=sum(c*c for c in v).sqrt(); return [c/n for c in v]
def ch(d): e=d.exp(); return (e+1/e)/2,(e-1/e)/2
def lor(a,b): return a[0]*b[0]-sum(x*y for x,y in zip(a[1:],b[1:]))-1
def ball(p,q):
    s=lambda v:sum(c*c for c in v); return 2*s([x-y for x,y in zip(p,q)])/((1-s(p))*(1-s(q)))
rng=random.Random(1)
print("max depth Lorentz Q32.31:",math.acosh(2**32), " ball rim:",32*math.log(2))
for d in (5,8,11,15,18,20,21):
    E=[[],[],[]]; bad=0
    for _ in range(200):
        u=unit(rng); w=unit(rng); dot=sum(x*y for x,y in zip(u,w)); w=[x-dot*y for x,y in zip(w,u)]; n=sum(c*c for c in w).sqrt(); w=[c/n for c in w]
        pts=[]
        for dep,th in ((D(d),D(0)),(D(d)+D('0.3'),D(1)/ch(D(d))[1])):
            c,s=ch(dep); m=(1+th*th).sqrt(); v=[(x+th*y)/m for x,y in zip(u,w)]
            pts.append([c]+[s*x for x in v])
        a,b=pts; true=acosh1p(lor(a,b))
        ra,rb=[[r(c) for c in p] for p in pts]
        E[0].append(abs(acosh1p(lor(ra,rb))-true))
        f=lambda p:[(1+sum(c*c for c in p[1:])).sqrt()]+p[1:]
        E[1].append(abs(acosh1p(lor(f(ra),f(rb)))-true))
        pa,pb=[[r(c/(1+p[0])) for c in p[1:]] for p in pts]
        if any(sum(c*c for c in p)>=1 for p in (pa,pb)): bad+=1
        else: E[2].append(abs(acosh1p(ball(pa,pb))-true))
    med=lambda x: f"{float(sorted(x)[len(x)//2]):.1e}" if x else "-"
    print(d,"lorentz as stored",med(E[0]),"| lorentz x0 rederived",med(E[1]),"| ball",med(E[2]),"ball off-rim",bad)
