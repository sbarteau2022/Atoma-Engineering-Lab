"""P-8 robustness. Same task, arms, grid and verdict rule as scripts/verify/tppe_channel_spacing.py, vectorised
with numpy (decode = argmax of summed cosines). (1) the prereg seeds, checked against the published per-cell means;
(2) 20 other seed blocks of 400 queries: verdict counts; (3) paired bootstrap 95% CI of (golden - ladder) mean error
per cell at the prereg seeds; (4) exact-share winner per cell; (5) span of each arm (slowest-rate wraps over 2048)."""
import math, random, numpy as np
PHI=(1+5**0.5)/2; L,NQ=2048,400
def rates(arm,k,w0): return [w0*(10000.0**(-i/k) if arm=="LADDER" else PHI**(-i)) for i in range(k)]
def tab(ws):
    n=np.arange(L)[:,None]; w=np.array(ws)[None,:]
    return np.concatenate([np.cos(n*w),np.sin(n*w),np.cos(2*n*w),np.sin(2*n*w)],1)
def cell(k,w0,sig,seed,nq=NQ):
    out={}
    for arm in ("LADDER","GOLDEN"):
        ws=rates(arm,k,w0); T=tab(ws); r=random.Random(seed); ts=[];Q=[]
        for _ in range(nq):
            t=r.randrange(L); s=[];f=[]
            for w in ws:
                s.append(t*w+r.gauss(0,sig)); f.append(2*t*w+r.gauss(0,sig))
            s=np.array(s); f=np.array(f)
            Q.append(np.concatenate([np.cos(s),np.sin(s),np.cos(f),np.sin(f)])); ts.append(t)
        d=np.argmax(np.array(Q)@T.T,1); ts=np.array(ts)
        out[arm]=(d==ts, np.abs(d-ts))
    return out
def winner(a,b):
    if a==b==0 or abs(a-b)<0.05*max(a,b,1e-12): return "neither"
    return "GOLDEN" if b<a else "LADDER"
grid=[(w0,k,s) for w0 in (0.05,1.0) for k in (2,4,8) for s in (0.1,0.3)]
print("(1)+(3)+(4) prereg seeds")
rng=np.random.default_rng(1); W={"LADDER":0,"GOLDEN":0,"neither":0}; Wx={"LADDER":0,"GOLDEN":0,"tie":0}
for i,(w0,k,s) in enumerate(grid,1):
    o=cell(k,w0,s,20261224+i); a=o["LADDER"][1].mean(); b=o["GOLDEN"][1].mean()
    W[winner(a,b)]+=1
    diff=o["GOLDEN"][1]-o["LADDER"][1]; bs=[diff[rng.integers(0,NQ,NQ)].mean() for _ in range(4000)]
    lo,hi=np.percentile(bs,[2.5,97.5]); ex=(o["LADDER"][0].mean(),o["GOLDEN"][0].mean())
    wx="GOLDEN" if ex[1]>ex[0] else "LADDER" if ex[0]>ex[1] else "tie"; Wx[wx]+=1
    span={a_:rates(a_,k,w0)[-1]*L/(2*math.pi) for a_ in ("LADDER","GOLDEN")}
    print(f" w0={w0} K={k} s={s}: ladder {a:8.3f} golden {b:8.3f} -> {winner(a,b):7}  CI(g-l) [{lo:8.2f},{hi:8.2f}] {'decided' if lo>0 or hi<0 else 'NOT decided'} | exact L {ex[0]:.3f} G {ex[1]:.3f} -> {wx} | slowest-rate turns over 2048: L {span['LADDER']:.2f} G {span['GOLDEN']:.2f}")
print(" mean-error wins:",W," exact-share wins:",Wx)
print("(2) other seed blocks")
from collections import Counter
verd=Counter(); gw=[]
for rep in range(20):
    W={"LADDER":0,"GOLDEN":0,"neither":0}
    for i,(w0,k,s) in enumerate(grid,1):
        o=cell(k,w0,s,9_000_000+rep*100+i); W[winner(o["LADDER"][1].mean(),o["GOLDEN"][1].mean())]+=1
    v="GOLDEN HOLDS" if W["GOLDEN"]>=9 else "LADDER HOLDS" if W["LADDER"]>=9 else "MIXED"; verd[v]+=1; gw.append((W["GOLDEN"],W["LADDER"]))
print(" verdicts over 20 seed blocks:",dict(verd)); print(" (golden,ladder) wins:",gw)
