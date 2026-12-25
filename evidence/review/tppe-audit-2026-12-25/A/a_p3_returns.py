# Reader A: the P3 check computes nearest returns rl, ru and never uses them. Print them (same code as checker).
import math
TP=2*math.pi; Kf,Ks=0.3,0.15; K=Kf+2*Ks
def wrap(x): return (x+math.pi)%TP-math.pi
def orbit(delta,n):
    f=s=0.0; out=[]
    for _ in range(n):
        psi=f-2*s; f,s=f+0.1+delta-Kf*math.sin(psi), s+0.05+Ks*math.sin(psi); out.append((f%TP,s%TP))
    return out
def nearest_return(o,skip=200):
    a=o[-1]; return min(math.hypot(wrap(a[0]-b[0]),wrap(a[1]-b[1])) for b in o[skip:-50])
print(f"locked nearest return {nearest_return(orbit(0.0,60000)):.2e}; unlocked (1.5K) nearest return {nearest_return(orbit(1.5*K,60000)):.2e}")
