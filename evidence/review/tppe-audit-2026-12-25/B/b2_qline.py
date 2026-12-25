"""Port of BlockKernel::q_line (block.rs @469dd96d) and new()'s f64 floor; which (n,b,P) start_q admits at eps=1e-3."""
import math
def rround(x): return math.floor(x+0.5) if x>=0 else -math.floor(-x+0.5)
epsq=int(rround(1e-3*2**31))
def qline(n,b,P):
    width=(2*n+1)**b
    if width>4096: return None
    peak=n*b; square=width<<peak; cut=math.isqrt(square)
    if cut*cut<square: cut+=1
    fine=-(-((3*b)<<peak)//(1<<13))
    return (P//b)*(cut+fine)<<1
def f64ok(n,b,P,eps=1e-3,G=7):  # F64_GUARD_BITS: eps >= P*2^(nb+G-53); G read below
    return eps>=P*2.0**(n*b+G-53)
print("q(1e-3) word =",epsq)
for P in (1,2,32):
  for b in (1,2):
    if P%b: continue
    ok=[n for n in range(1,33) if qline(n,b,P) is not None and epsq>=qline(n,b,P)]
    print(f"P={P:2} b={b}: start_q admits n in {min(ok) if ok else None}..{max(ok) if ok else None} ; count {len(ok)}")
