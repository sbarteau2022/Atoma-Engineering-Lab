"""Reads PR-SPILL-STEP once: the medians and the four rules, both widths."""
import statistics as st, sys, os
here=os.path.dirname(os.path.abspath(__file__)); held={k:True for k in("T1","T2","T3","T4")}
for w in ("8bit","4bit"):
    R,T,ends={}, {}, 0
    for l in open(f"{here}/{w}.txt"):
        d=dict(x.split("=",1) for x in l.split("[")[0].split() if "=" in x)
        if l.startswith("REPLAY"):
            if "Ok(" not in l: held["T1"]=False; print(w,l.strip())
            ends+=1
        elif l.startswith("TOKENS") and d["arm"]=="ssd": T.setdefault(int(d["length"]),set()).add(l[l.index("["):].strip())
        elif l.startswith("OTHER"): held["T1"]=False; print(w,l.strip()[:200])
        elif l.startswith("REUSE store=") and d["round"]!="0":
            R.setdefault((int(d["length"]),d["store"],d["arm"]),[]).append(d)
    for L,t in T.items():
        if len(t)!=1: held["T1"]=False; print(w,L,"tokens differ",t)
    print(w,"replays",ends,"token sets",{L:len(t) for L,t in T.items()})
    for L in (512,1024,2048):
        m={}
        for s in ("main","thread"):
            for a in ("read512","lost","ssd"):
                v=R[L,s,a]; f=lambda k:st.median(float(x[k]) for x in v)
                q=sorted(float(x["first_ms"]) for x in v); m[s,a]=(f("first_ms"),f("load_ms"))
                print(w,L,s,a,"n",len(v),"first %.0f (%.0f-%.0f) load %.0f spill %.0f restore %.0f"%(*m[s,a][:1],q[0],q[-1],m[s,a][1],f("spill_ms"),f("restore_ms")),"hits",{x["hit"] for x in v})
        a=m["thread","ssd"][0]/m["main","ssd"][0]; b=m["thread","ssd"][1]/m["thread","lost"][1]; c=m["thread","ssd"][0]/m["thread","read512"][0]
        if L>=1024 and a>.5: held["T2"]=False
        if b>1.25: held["T3"]=False
        if L==2048 and c>.5: held["T4"]=False
        print(w,L,"T2 thread/main %.3f | T3 load ssd/lost %.3f (main %.3f) | T4 ssd/read512 %.3f (main %.3f)"%(a,b,m["main","ssd"][1]/m["main","lost"][1],c,m["main","ssd"][0]/m["main","read512"][0]))
print(held)
