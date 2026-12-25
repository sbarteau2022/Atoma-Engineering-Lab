"""Integer port of BlockRunningQ push/sums/quotient (block.rs @469dd96d) at b=1, P=1.
Features: exact cos/sin of the Q32.31 phase word, from 45-bit fixed values cut to words (not the CORDIC; the hull
argument only needs numerator and normaliser to share the words and eps >= 2*delta).
Checks: (1) main's fault cases; (2) shadow rational sums vs words under leak (claim: within 1 unit of 2^-93);
(3) random attack incl. leak 0.5 with long zero-weight runs (lag >= 127); hull tolerance 2^-28 max(1,|v|)."""
import math, random
from fractions import Fraction as Fr
from math import comb
def rround(x): return math.floor(x+0.5) if x>=0 else -math.floor(-x+0.5)
def q(v):
    r=int(rround(v*2147483648.0))
    if abs(v)>=2**32: raise OverflowError
    return r
def nearest(x,bits):
    if bits>=127: return 0
    return (x+(1<<(bits-1)))>>bits
GB=62; SB=93; I128=(-(1<<127),(1<<127)-1)
def fits(x): return I128[0]<=x<=I128[1]
def feats(n,theta):
    t=q(theta)/2**31; c=[comb(2*n,n)/2**n]+[2*comb(2*n,n-m)/2**n for m in range(1,n+1)]
    f=[q(math.sqrt(c[0]))]
    for m in range(1,n+1):
        r=math.sqrt(c[m]); f+= [q(r*math.cos(m*t)), q(r*math.sin(m*t))]
    return f
class St:
    def __init__(s,n,eps,leak):
        s.n,s.eps,s.leak=n,eps,leak; L=2*n+1
        s.z=[0]*L; s.s=[0]*L; s.w=0; s.wv=0; s.gain=1<<GB; s.lag=0
        s.sh=None
    def push(s,weight,phase,value):
        wq=q(weight); vq=q(value)
        if weight>0 and wq==0: return "Resolution"
        f=feats(s.n,phase)
        keep=int((1.0-s.leak)*float(1<<GB))
        raised=(s.gain<<GB)//keep; over=raised.bit_length()-1-GB
        gain=raised>>over; lag=s.lag+over
        if wq==0: s.gain,s.lag=gain,lag; return None
        weighted=nearest(wq*gain,GB); limit=gain<<(SB+32-GB)
        def step(old,feat,val):
            old=nearest(old,lag) if lag>0 else old
            x=weighted*feat
            if not fits(x): raise OverflowError
            x*=val
            if not fits(x): raise OverflowError
            x+=old
            if not fits(x) or abs(x)>=limit: raise OverflowError
            return x
        try:
            z=[step(a,fi,1<<31) for a,fi in zip(s.z,f)]; ss=[step(a,fi,vq) for a,fi in zip(s.s,f)]
            w=step(s.w,1<<31,1<<31); wv=step(s.wv,1<<31,vq)
        except OverflowError: return "Overflow"
        # rational shadow: exact halvings, same weighted terms
        if s.sh is None: s.sh=[Fr(0)]*(2*len(f)+2)
        sh=[x/2**lag for x in s.sh]
        terms=[weighted*fi*(1<<31) for fi in f]+[weighted*fi*vq for fi in f]+[weighted*(1<<62), weighted*(1<<31)*vq]
        s.sh=[a+b for a,b in zip(sh,terms)]
        s.z,s.s,s.w,s.wv,s.gain,s.lag=z,ss,w,wv,gain,0
        return None
    def maxdev(s):
        words=s.z+s.s+[s.w,s.wv]
        return max(abs(Fr(a)-b) for a,b in zip(words,s.sh)) if s.sh else 0
    def readout(s,phase):
        if s.w<=0: return "Empty"
        qf=feats(s.n,phase); e=q(s.eps)
        D=(1<<31)-1
        def dot(words,flo):
            hi=mid=lo=0
            for qi,x in list(zip(qf,words))+[(e,flo)]:
                hi+=qi*(x>>62); mid+=qi*((x>>31)&D); lo+=qi*(x&D)
            mid+=lo>>31; hi+=mid>>31
            return hi, mid&D
        Z,NUM=dot(s.z,s.w),dot(s.s,s.wv)
        bits=max(abs(Z[0]),abs(NUM[0])).bit_length()
        cut=max(0,bits-95)
        def join(p):
            h,l=p
            return (h<<(31-cut))+(l>>cut) if cut<=31 else h>>(cut-31)
        Zj,Nj=join(Z),join(NUM)
        if Zj<=0: return "Sign"
        top,by=abs(Nj),Zj; whole,rest=divmod(top,by)
        if whole>>32: return "Overflow"
        for _ in range(31):
            rest<<=1; whole<<=1
            if rest>=by: rest-=by; whole|=1
        return (-whole if Nj<0 else whole)/2**31
print("T1 main's fault cases, exact-sum state, b=1 P=1 eps=1e-3, keys at phase 1.0, read at 1+pi")
for n in (2,8,24,30):
    for N in (1000,100000):
        st=St(n,1e-3,0.0); w=1.5/N
        # pushes identical: do them all (cost is fine for N<=1e5 at small n); for n>=24 cap at 1e4 pushes of the same key
        r=None
        for _ in range(N):
            r=st.push(w,1.0,0.7)
            if r: break
        print(f" n={n:2} N={N:6} push={r} rev={st.readout(1.0+math.pi)} own={st.readout(1.0)} q(0.7)={q(0.7)/2**31} maxdev_vs_exact={float(st.maxdev())}")
print("T2 leak: words vs exact-halving shadow; random keys")
rng=random.Random(7); worst=Fr(0); fails=0; reads=0; worst_out=0.0; ref={}
for trial in range(1500):
    n=rng.randint(1,12); leak=rng.choice([0.0,2**-12,0.5,0.999,1e-9]); st=St(n,1e-3,leak)
    c=rng.uniform(-math.pi,math.pi); lo=rng.uniform(-3,3); hi=lo+rng.uniform(0,3); vals=[]
    for j in range(rng.randint(1,60)):
        if rng.random()<0.3:
            for _ in range(rng.choice([1,10,200])): st.push(0.0,c,0.0)
            continue
        wt=2**rng.uniform(-31,0); v=rng.uniform(lo,hi); r=st.push(wt,c+rng.uniform(-1e-3,1e-3),v)
        if r is None: vals.append(q(v)/2**31)
        else: ref[r]=ref.get(r,0)+1
    worst=max(worst,st.maxdev())
    if not vals: continue
    for qp in (c+math.pi, c+math.pi+1e-4, rng.uniform(-9,9)):
        r=st.readout(qp); reads+=1
        if isinstance(r,str): ref['read '+r]=ref.get('read '+r,0)+1; continue
        tol=2**-28*max(1,max(abs(x) for x in vals))
        out=max(0,min(vals)-r,r-max(vals)); worst_out=max(worst_out,out)
        if out>tol: fails+=1
print(f" trials 1500 reads {reads} hull fails {fails} worst outside {worst_out:.3e}; worst |word - exact-halving shadow| = {float(worst)} units of 2^-93; refusals {ref}")
