"""Spot checks of numbers in ONE_MIND 3.7.12 / 8.4.54 (exact where possible)."""
from math import comb, pi, sqrt
from fractions import Fraction as Fr
# F3 peak over mean of (1+cos)^n = 4^n / C(2n,n)
for n in (1,32): print(f"F3 n={n}: peak/mean={4**n/comb(2*n,n):.4f}  sqrt(pi n)={sqrt(pi*n):.4f}")
# TAK-4 Fejer peak over mean = n+1
print("TAK-4 Fejer n=32 peak/mean =",sum(1-abs(m)/33 for m in range(-32,33)),"/ mean 1")
# F13 sums at n=4,P=32,b=1 and bytes; main state bytes
F=lambda n,b,P:(P//b)*(2*n+1)**b
s=2*F(4,1,32)+2; print("F13 sums",s,"bytes@16",16*s,"+gain/lag 12 =",16*s+12,"; main RunningQ per 32 pairs bytes@8",8*32*(2*(2*4+1)+2))
# H-F7 vector head
P,n,dv=128,4,256; sums=F(n,1,P)*(1+dv)+1+dv; by=16*sums
print(f"H-F7 sums {sums} bytes {by/1e6:.3f} MB; KV tokens at d_k=2P={2*P},d_v={dv}: fp16 {by/((2*P+dv)*2):.0f}, fp32 {by/((2*P+dv)*4):.0f}, int8 {by/((2*P+dv)):.0f}")
# 3.7.12 item 2: N <= F+1 at b=1,P=32,n=32; and the tighter count once the P constant columns and eps collapse
print("rank bound F+1 =",F(32,1,32)+1,"; with the P equal constant features merged with eps: 2nP+2 =",2*32*32+2)
# A-P5: floor(-k*(1-2^-12)) fixed points; any start k>=1 ends where?
def step(k): # k>0 magnitude of a negative word; Q32.31 mul by keep word then >>31 = floor
    keep=(1<<31)-(1<<19)   # q(1-2^-12) exactly
    return -((-k*keep)>>31)
ends=set()
for k0 in (1,100,4095,4096,4097,5000,10**6,2**31):
    k=k0
    for _ in range(200000):
        nk=step(k)
        if nk==k: break
        k=nk
    ends.add((k0,k))
print("A-P5 negative word magnitude start->stuck:",sorted(ends))
