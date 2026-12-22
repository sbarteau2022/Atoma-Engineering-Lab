# where arm D's replies leave arm B's: usage diverge.py B-raw D-raw
import sys, statistics
rd=lambda p:{tuple(l.split()[:2]):l.split()[2:] for l in open(p)}
b,d=rd(sys.argv[1]),rd(sys.argv[2]); out={}
for k in b:
    if k[0]!="prompt" and b[k]!=d[k]: out[k]=next(i for i,(x,y) in enumerate(zip(b[k],d[k])) if x!=y)
kinds={}
for k in out: kinds[k[0]]=kinds.get(k[0],0)+1
tot={}
for k in b:
    if k[0]!="prompt": tot[k[0]]=tot.get(k[0],0)+1
print("differing replies by kind:",", ".join("%s %d of %d"%(k,kinds.get(k,0),tot[k]) for k in tot))
print("first differing token (0-based): median %s, lowest %s, highest %s"%(statistics.median(out.values()),min(out.values()),max(out.values())))
self=sum(d["solo",str(i)]!=d[w,str(i)] for i in range(100) for w in("first","second"))
print("second arm's own solo against its batched replies: %d of 200 differ"%self)
