import subprocess,sys,re,itertools
from concurrent.futures import ThreadPoolExecutor as T
split=sys.argv[1]; gaps=sys.argv[2].split(',')
def one(a):
    think,piece,n,g=a
    c=['./om-reuse-sel','mem4-sched','--corpus','c1.txt','--budget-gb','4','--replies','--from-stride',str(n),'--disk']
    if not think: c.append('--no-think')
    if piece: c+=['--piece','512']
    o=subprocess.run(c,capture_output=True,text=True,env={'OM_SPLIT':split,'OM_SPILL_GAP':str(4294967295 if g=='ends' else g)})
    m=re.search(r'(\d+) pages and (\d+) states written.*resumed (-?\d+)\s+preempted (\d+)',o.stdout)
    return a,(tuple(map(int,m.groups())) if m else (o.stdout+o.stderr)[-200:])
jobs=[(t,p,n,g) for t in(0,1) for p in(0,1) for n in(16,32,64) for g in gaps]
with T(4) as t: res=dict(t.map(one,jobs))
print(split,'thoughts piece N gap | pages states resumed preempted | states/G1 resumed/G1 net_s'); tot={}
for a in jobs:
    r=res[a]; b=res[a[:3]+(gaps[0],)]
    if isinstance(r,str): print(a,r); continue
    net=(r[2]/64*62-30*r[1])/1000; bn=(b[2]/64*62-30*b[1])/1000
    if not a[0]: tot[a[3]]=tot.get(a[3],0)+net
    print(('kept' if a[0] else 'none'),a[1]*512 or 64,a[2],a[3],'|',*r,'| %.3f %.4f %.1f (%+.1f)'%(r[1]/max(b[1],1),r[2]/b[2],net,net-bn))
print('sum of net over cases without thoughts',{k:round(v,1) for k,v in tot.items()})
