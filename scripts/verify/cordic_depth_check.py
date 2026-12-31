#!/usr/bin/env python3
"""ONE_MIND §3.7.25, part 1: the fixed-point CORDIC design of 2026-12-28, checked constant by constant.

Provenance: written for this repository (2026-12-28, thread "Research and redesign the toroidal kernel"), in a
cloud analysis session, and committed as it ran. Ours; nothing copied. Standard library and numpy, f64, one seed.

Assessment only: nothing here is built, and nothing here is a speed result. Section 7 is a hand count of
cycles from published per-instruction figures, not a measurement.

What it prints, in order:
  1 the circular and hyperbolic CORDIC gains, with the start index and the repeated steps as they must be;
  2 the range of the hyperbolic rotation with and without repeats and extension steps;
  3 an integer simulation of the circular rotation: worst error over 400,000 angles by fraction bits and steps,
    and the share of outputs that are not correctly rounded at each (output bits, steps, guard bits);
  4 the geodesic error a tier's angle error leaves, at the loosest and tightest margin the tier allows;
  5 that the leading zeros of an OR of margins follow the LARGEST margin of a tile, never the smallest;
  6 what share of points must be interior for 80 % of tiles of 16 or 32 to be interior, and the volume share;
  7 the hand count of cycles;
  8 TEST 1 on made-up positions: how many full-depth distances are left when a ranking by H3 x T2 address
    takes a first guess from the leading zeros, one cosh for the limit and one integer compare a point.
    Made-up positions: this is a prediction for the test, not the test.

Run:  python3 scripts/verify/cordic_depth_check.py > evidence/d2-attention/linux-x86_64/cordic_depth_check.txt
"""
import sys
import numpy
print("python %s, numpy %s" % (sys.version.split()[0], numpy.__version__))
import numpy as np, math
rng=np.random.default_rng(20261228)
# 1. gains
def reps(N,repeat=True):
    out=[]
    for i in range(1,N+1):
        out.append(i)
        if repeat and i in (4,13,40): out.append(i)
    return out
circ=lambda N,s: math.prod(math.sqrt(1+4.0**-i) for i in range(s,N+1))
hyp=lambda N,r: math.prod(math.sqrt(1-4.0**-i) for i in reps(N,r))
print("circular gain from i=0:",circ(60,0)," from i=1 (as pasted):",circ(60,1))
print("hyperbolic gain with repeats:",hyp(60,True)," without:",hyp(60,False))
for N in (4,6,8,10,16):
    print("N",N,"circular 1-K_N/K_inf",1-circ(N,0)/circ(60,0),"ratio to next",(1-circ(N+1,0)/circ(60,0))/(1-circ(N,0)/circ(60,0)),"hyp K_N/K_inf-1",hyp(N,True)/hyp(60,True)-1)
# 2. range
print("hyperbolic range with repeats",sum(math.atanh(2.0**-i) for i in reps(60))," without",sum(math.atanh(2.0**-i) for i in reps(60,False)))
for M in range(0,6):
    th=sum(math.atanh(1-2.0**(i-2)) for i in range(-M,1)); g=math.prod(math.sqrt(1-(1-2.0**(i-2))**2) for i in range(-M,1))
    print("extension steps i=-%d..0: range %.4f gain factor of those steps %.6f"%(M,th+sum(math.atanh(2.0**-i) for i in reps(60)),g))
# 3. integer simulation of the circular rotation, F fractional bits, N steps, input angle in +-1.7
def rot(theta,N,F,start=0):
    S=float(2**F); K=1/circ(N-1+start,start)
    x=np.full(theta.shape,int(round(K*S)),dtype=np.int64); y=np.zeros_like(x); z=np.round(theta*S).astype(np.int64)
    for i in range(start,start+N):
        a=int(round(math.atan(2.0**-i)*S)); d=np.where(z>=0,1,-1)
        x,y,z=x-d*(y>>i),y+d*(x>>i),z-d*a
    return x,y
th=rng.uniform(-1.5,1.5,400000)
print("\ncircular rotation, worst error over 400000 angles, in log2")
for F in (16,22,24,30,31,37):
    row=[]
    for N in (4,8,10,16,20,24,28,32,36):
        x,y=rot(th,N,F); e=max(np.abs(x/2.0**F-np.cos(th)).max(),np.abs(y/2.0**F-np.sin(th)).max()); row.append("%d:%.1f"%(N,math.log2(e)))
    print("F=%d"%F," ".join(row))
def rne(v,s):
    h=1<<(s-1); q=v>>s; r=v-(q<<s); return q+((r>h)|((r==h)&((q&1)==1)))
for out,N,G in ((16,16,6),(16,18,6),(24,24,6),(24,26,6),(31,24,6),(31,33,7)):
    F=out+G; x,y=rot(th,N,F); got=rne(y,G); want=np.round(np.sin(th)*2.0**out).astype(np.int64)
    print("output bits",out,"steps",N,"guard",G,"share not correctly rounded %.4f worst ulp %d"%((got!=want).mean(),np.abs(got-want).max()))
# 4. geodesic error per tier: rotate a boundary-margin point by the angle error left after N steps
def ball(u,v): 
    return math.acosh(1+2*np.dot(u-v,u-v)/((1-u@u)*(1-v@v)))
print("\ngeodesic error left by the tier's worst angle error, at the loosest and tightest margin the tier allows")
for name,N,ms in (("fast",4,(1.0-1e-9,0.25)),("standard",8,(0.25,2**-5)),("standard",10,(0.25,2**-5)),("precision",16,(2**-5,2**-15)),("precision",24,(2**-5,2**-15)),("precision",24,(2**-31,))):
    eps=math.atan(2.0**-(N-1)); r=[]
    for m in ms:
        rad=math.sqrt(max(0,1-m)); u=np.array([rad,0.]); v=rad*np.array([math.cos(eps),math.sin(eps)])
        c=2*(u-v)@(u-v)/(m*m); r.append("margin %.3g: %.4g"%(m,math.acosh(1+c)))
    print(name,N,"angle error %.3g"%eps,"; ".join(r))
print("largest rapidity a coordinate can hold: Q1.15 %.2f, Q1.31 %.2f"%(2*math.atanh(1-2.0**-15),2*math.atanh(1-2.0**-31)))
# 5. OR against min
m=np.floor(2.0**rng.uniform(0,31,(100000,32))).astype(np.int64)
clz=lambda v:31-np.frexp(v.astype(float))[1]
o=np.bitwise_or.reduce(m,1); a=np.bitwise_and.reduce(m,1); mn=m.min(1)
print("\nCLZ of the OR equals that of the largest margin:",(clz(o)==clz(m.max(1))).all(),"; equals that of the smallest margin: %.4f"%(clz(o)==clz(mn)).mean())
# 6. tiles
for t in (16,32): print("tile",t,"needs interior share per element for 80 %% interior tiles: %.4f"%(0.8**(1/t)))
def share(n,R,r):
    g=np.linspace(0,R,200001); f=np.sinh(g)**(n-1); c=np.cumsum(f); return c[int(r/R*200000)]/c[-1]
rin=2*math.atanh(math.sqrt(.75)); print("radius of the fast tier (margin 1/4): %.3f"%rin)
for n in (2,3): 
    for R in (4,6,8): print("n",n,"R",R,"share of volume in the fast tier %.4f"%share(n,R,min(rin,R)))
# 7. costs on the M1 in cycles (Turner's microbenchmarks): add 1, bitwise 1, shift 4, 16x16 mul 4, 32 mul-add 4, high half 8, 32x32->64 8, FMA32 1
step=2*4+3; lin=4+2
print("\nM1 cycles: CORDIC step %d; N=4 %d, N=8 %d, N=24 %d; rotation by known sin and cos: 16 bit %d, 32 bit high halves %d, float32 4"%(step,4*step,8*step,24*step,4*4+2,4*8+2))
print("linear CORDIC product N=4: %d cycles against 4 for an integer multiply-add and 1 for a float32 one"%(4*lin))
print("T4 operations: CORDIC step 5, N=4 %d, N=24 %d; rotation by multiplies 4 (wide multiply-add)"%(4*5,24*5))

# ---------- part 2 (one cell of the session that first ran this) ----------

def pts(n,R):
    g=np.linspace(0,R,20001); c=np.cumsum(np.sinh(g)**2); c/=c[-1]
    r=np.interp(rng.random(n),c,g); v=rng.normal(size=(n,3)); v/=np.linalg.norm(v,axis=1)[:,None]
    return np.cosh(r),np.sinh(r)[:,None]*v,rng.uniform(-math.pi,math.pi,(n,2))
FULL=50; TIERS=(4,8,16,FULL)
def trial(n,R,k,w,Q=60):
    x0,x,p=pts(n,R); q0,q,qp=pts(Q,R); A=[];B=[];C=[]
    for j in range(Q):
        z=np.maximum(1,q0[j]*x0-x@q[j]); h=np.arccosh(z)
        d=np.abs(p-qp[j]); d=np.minimum(d,2*math.pi-d); e2=w*w*(d**2).sum(1)
        exact=np.sqrt(h*h+e2); top=np.sort(exact)[k-1]
        def refine(idx):
            steps=0; done=0; live=idx
            for t in TIERS:
                steps+=len(live)*(t-done); done=t
                eps=2.0**-(t-1) if t<FULL else 0.0
                lo=np.sqrt(np.maximum(0,h[live]-eps)**2+e2[live]); hi=np.sqrt((h[live]+eps)**2+e2[live])
                cut=np.partition(hi,k-1)[k-1] if len(live)>k else np.inf
                live=live[lo<=cut]
                if len(live)<=k: break
            return steps,live
        s,l=refine(np.arange(n)); A.append(s/(n*FULL)); assert set(np.argsort(exact)[:k])<=set(l)
        # multiplies only: seed the threshold from the k points with the smallest z + e2 bound, then one integer compare each
        seed=np.argpartition(np.log(2*z)**2+e2,k)[:k]; tau=exact[seed].max()
        keep=np.nonzero((e2<=tau*tau)&(z<=np.cosh(np.sqrt(np.maximum(0,tau*tau-e2)))))[0]
        box=np.nonzero((e2<=tau*tau)&(z<=math.cosh(tau)))[0]
        B.append((len(box)+k+1)/n); s2,_=refine(box); C.append((s2+(k+1)*FULL)/(n*FULL))
    return np.mean(A),np.mean(B),np.mean(C)
print("share of the full-depth CORDIC steps that is left: certified stop alone | integer compare first, full depth after | both")
for n in (1000,10000,100000):
    for R in (3,6):
        for w in (0.3,1.0):
            a,b,c=trial(n,R,8,w); print("n %6d R %d w %.1f: %.4f (%.1f times fewer) | %.5f (%.0f) | %.5f (%.0f)"%(n,R,w,a,1/a,b,1/b,c,1/c))

# ---------- part 3 (one cell of the session that first ran this) ----------

def trial2(n,R,k,w,Q=100):
    x0,x,p=pts(n,R); q0,q,qp=pts(Q,R); left=[]; same=True
    for j in range(Q):
        z=np.maximum(1,q0[j]*x0-x@q[j]); d=np.abs(p-qp[j]); d=np.minimum(d,2*math.pi-d); e2=w*w*(d**2).sum(1)
        exact=np.sqrt(np.arccosh(z)**2+e2); want=set(np.argsort(exact,kind="stable")[:k])
        zq=np.floor(z*2.0**31).astype(np.int64)               # Q32.31 word
        lead=np.frexp(zq.astype(float))[1]-31                 # position of the top bit = what CLZ gives
        rough=(lead*math.log(2))**2+e2
        seed=np.argpartition(rough,k)[:k]; tau=exact[seed].max()
        box=np.nonzero((e2<=tau*tau)&(z<=math.cosh(tau)))[0]  # one compare on each word, one cosh for the lookup
        got=set(box[np.argsort(exact[box],kind="stable")[:k]]); same&=(got==want)
        left.append((len(box)+k+1)/n)
    return np.mean(left),np.max(left),same
for n in (1000,10000,100000):
    for R in (3,6):
        for w in (0.3,1.0):
            a,b,s=trial2(n,R,8,w); print("n %6d R %d w %.1f: full-depth distances left %.5f mean, %.5f worst -> %.0f times fewer, same 8 answers: %s"%(n,R,w,a,b,1/a,s))
