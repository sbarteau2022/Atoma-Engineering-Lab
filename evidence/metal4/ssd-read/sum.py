import re,statistics as st
for w in ('4bit','8bit'):
    t=open(w+'.log').read(); d={}
    for l,r,a,f in re.findall(r' REUSE length=(\d+) round=(\d+) arm=(\S+) first_ms=([\d.]+)',t):
        if r!='0': d.setdefault((int(l),a),[]).append(float(f))
    for l in (512,1024,2048):
        a,b=d[l,'read256'],d[l,'ssd']; ma,mb=st.median(a),st.median(b)
        print(w,l,'read %.0f (%.0f-%.0f) ssd %.0f (%.0f-%.0f) ratio %.3f n=%d,%d ssd faster in %d of 8 rounds'%(ma,min(a),max(a),mb,min(b),max(b),mb/ma,len(a),len(b),sum(y<x for x,y in zip(a,b))))
    print(w,'same tokens:',re.findall(r' TOKENS length=(\d+) arm=ssd as_read256=(\S+)',t),'replay:',re.findall(r'REPLAY length=(\d+) (\w+)',t))
