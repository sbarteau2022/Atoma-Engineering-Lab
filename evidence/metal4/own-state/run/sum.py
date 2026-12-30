import re,statistics as st,sys
from collections import defaultdict
def vm(l): return {k.strip():int(v) for k,v in re.findall(r'"?([A-Z][A-Za-z\- ()]+?)"?:\s+(\d+)\.',l)}
for w in ('4','8'):
    d=defaultdict(lambda:defaultdict(list)); cur=None; v0=None
    for l in open(w+'.txt'):
        if l.startswith('VM before'): v0=vm(l)
        elif l.startswith('VM after') and cur:
            v1=vm(l)
            for k in v1:
                if k in v0: d[cur]['vm '+k].append(v1[k]-v0[k])
        elif m:=re.match(r'ASK length=(\d+) round=(\d+) arm=(\S+) what=(\S+)',l):
            cur=(int(m[1]),m[3],m[4]) if m[2]!='0' else None; got=False; rnd=m[2]
        elif cur and l.startswith('RT_PROFILE seq') and not got:
            got=True
            for k in('build_ms','read_state_ms','eval_ms','encode_ms','wait_ms','host_cpu_ms','graph_nodes','L'):
                d[cur][k].append(float(re.search(rf'\b{k}=([\d.]+)',l)[1]))
        elif m:=re.match(r'WAIT length=(\d+) round=(\d+) arm=(\S+) what=(\S+) first_ms=(\S+) wait=(\S+)',l):
            if m[2]!='0': d[(int(m[1]),m[3],m[4])]['wait'].append(float(m[6]))
        elif m:=re.match(r'PARTS length=(\d+) round=(\d+) arm=(\S+) .*\bwait=([\d.]+)/',l):
            if m[2]!='0': d[(int(m[1]),m[3],'first')]['wait'].append(float(m[4]))
    print('==',w,'bit   medians; n rounds')
    for k in sorted(d):
        x=d[k]; print(k,len(x['wait']),*(f"{q}={st.median(x[q]):.1f}" for q in('wait','eval_ms','encode_ms','wait_ms','build_ms','host_cpu_ms','graph_nodes','L')),'range',min(x['wait']),max(x['wait']))
    F=defaultdict(list)
    for l in open(w+'.txt'):
        if (m:=re.match(r'REUSE length=(\d+) round=(\d+) arm=(\S+) first_ms=(\S+)',l)) and m[2]!='0': F[(int(m[1]),m[3],'first')].append(float(m[4]))
        if (m:=re.match(r'WAIT length=(\d+) round=(\d+) arm=(\S+) what=(\S+) first_ms=(\S+)',l)) and m[2]!='0': F[(int(m[1]),m[3],m[4])].append(float(m[5]))
    for k in sorted(F): print('first_ms',k,round(st.median(F[k]),1),'range',min(F[k]),max(F[k]))
    for k in sorted(d):
        if k[2]=='first': print('wired pages',k,st.median(d[k]['vm Pages wired down']))
    for L in (512,2048):
        W=lambda a,b:st.median(d[(L,a,b)]['wait'])
        print(L,'O1 %.3f  O2 %.3f  O3 %.3f  O4 %+.1f ms'%(W('kept','again')/W('kept-store','again'),W('ssd','again-pause')/W('ssd-store','again-pause'),W('ssd','first')/W('ssd-store','first'),W('ssd','again')-W('ssd-store','again')))
