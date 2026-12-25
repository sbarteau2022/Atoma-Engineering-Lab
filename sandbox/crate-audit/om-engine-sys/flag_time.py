# Provenance: written in this repository, 2026-12-24, for fix ESY-9 of the om-engine-sys crate audit.
#
# Compares three builds of step_time.cpp in the current folder: `off`, `on` (one more flag) and `off2` (a copy of
# `off`, which shows what the machine alone does). Rounds in shuffled order; the median of the paired differences with
# a bootstrap interval. Run: python3 -I flag_time.py
import subprocess,re,random,statistics as st
random.seed(1); r={'off':[],'on':[],'off2':[]}
for i in range(60):
    ks=list(r); random.shuffle(ks)
    for k in ks:
        o=subprocess.run(['./'+k,'15'],capture_output=True,text=True).stdout
        r[k].append(float(re.search(r'cpu_us=([\d.]+)',o)[1]))
for k in ('on','off2'):
    d=[100*(a/b-1) for a,b in zip(r[k],r['off'])]
    b=sorted(st.median(random.choices(d,k=len(d))) for _ in range(2000))
    print(k,'vs off: median pair %+.2f%% [95%% %+.2f, %+.2f], min/min %+.2f%%'%(st.median(d),b[50],b[1949],100*(min(r[k])/min(r['off'])-1)))
print({k:(round(min(v),1),round(st.median(v),1)) for k,v in r.items()})
