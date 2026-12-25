"""Exact integer model of om-torus kernel::RunningQ on main for equal keys at phase 0,
leak 0, read at phase pi and 0. Reproduces evidence/d2-attention/linux-x86_64/accumulator_main_probe.txt.
Key phase 0 => sin features are exactly 0, cos features exactly 1 (sin_cos_pi special case a==0).
Query at pi: ang = m*q(pi) exactly (mul by q(m) integer), div(ang,pi_q) = m<<31 exactly, so cos = (-1)^m exactly."""
import math
from math import comb
ONE=1<<31
def from_f64(v): return int(round(v*2147483648.0)) if abs(v*2147483648.0)%1!=0.5 else int(math.floor(v*2147483648.0+0.5)) if v>=0 else -int(math.floor(-v*2147483648.0+0.5))
# Rust f64::round: half away from zero
def rround(x):
    return math.floor(x+0.5) if x>=0 else -math.floor(-x+0.5)
def q(v): return int(rround(v*2147483648.0))
def mul(a,b): return (a*b)>>31            # arithmetic shift = floor, as Rust i128 >> 31
def chk(x): return -(1<<63)<=x<(1<<63)
def div(a,b):                              # Rust i128 division truncates toward 0
    n=a<<31
    qq=abs(n)//abs(b)
    return qq if (n>=0)==(b>0) else -qq
def coeffs(n):
    c=[comb(2*n,n)/2**n]+[2*comb(2*n,n-m)/2**n for m in range(1,n+1)]
    return c
def feats(n,sign_m):
    c=coeffs(n); f=[q(math.sqrt(c[0]))]
    for m in range(1,n+1):
        s=q(math.sqrt(c[m])); f.append(mul(s, ONE*sign_m(m))); f.append(0)
    return f
def run(n,N,eps=1e-3,v=0.7,W=1.5):
    wq=q(W/N); vq=q(v); kf=feats(n,lambda m:1)
    # per-push increments; check overflow of the running sum at the end (monotone growth per slot)
    dz=[mul(wq,fi) for fi in kf]; ds=[mul(mul(wq,fi),vq) for fi in kf]
    z=[N*d for d in dz]; s=[N*d for d in ds]; w=N*wq; wv=N*mul(wq,vq)
    over=any(not chk(x) for x in z+s+[w,wv])
    out={}
    for name,sg in (("pi",lambda m:(-1)**m),("0",lambda m:1)):
        qf=feats(n,sg); e=q(eps)
        Z=mul(e,w); NUM=mul(e,wv); bad=None
        for qi,zi,si in zip(qf,z,s):
            a=mul(qi,zi); b=mul(qi,si)
            if not(chk(a) and chk(b)): bad="Overflow"; break
            Z+=a; NUM+=b
            if not(chk(Z) and chk(NUM)): bad="Overflow"; break
        if over: out[name]="push-overflow"
        elif bad: out[name]=bad
        elif w<=0 or Z<=0: out[name]="Empty"
        else: out[name]=div(NUM,Z)/ONE
    return out,wq
for n in (1,2,4,8,16,24,32):
    for N in (100,1000,10000,100000,1000000):
        o,wq=run(n,N)
        f=lambda x: f"{x:.6f}" if isinstance(x,float) else x
        print(f"n={n:2} N={N:8} wq={wq:6} Q@pi={f(o['pi'])} Q@0={f(o['0'])}")
