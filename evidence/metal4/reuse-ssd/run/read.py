import re,statistics as st,sys
for w in ("8bit","4bit"):
    R={}
    for l in open(w+".txt"):
        if l.startswith(("REPLAY","OTHER")): print(w,l.strip()[:200])
        if l.startswith("TOKENS"): print(w,l.split("[")[0])
        if not l.startswith("REUSE length"): continue
        d=dict(x.split("=") for x in l.split()[1:])
        if d["round"]=="0": continue
        R.setdefault((int(d["length"]),d["arm"]),[]).append(d)
    for L in (128,512,1024,2048):
        m={}
        for a in ("read64","read512","kept","lost","ssd"):
            v=R[L,a]; f=lambda k:[float(x[k]) for x in v]
            m[a]=(st.median(f("first_ms")),st.median(f("load_ms")))
            s=v[0]; q=sorted(f("first_ms"))
            print(w,L,a,len(v),"first %.0f (%.0f-%.0f) load %.0f"%(m[a][0],q[0],q[-1],m[a][1]),"hits",{x["hit"] for x in v},"spill/state-pair %.1f"%(st.median(float(x["spill_ms"])/max(1,int(x["spilled_states"])) for x in v)),"restore %.0f"%st.median(f("restore_ms")),"rp",{x["restored_pages"] for x in v},{x["restored_states"] for x in v},"disk",s["disk"])
        print(w,L,"ssd/read512 %.3f kept/read512 %.3f load ssd/lost %.3f ssd/kept %.2f"%(m["ssd"][0]/m["read512"][0],m["kept"][0]/m["read512"][0],m["ssd"][1]/m["lost"][1],m["ssd"][0]/m["kept"][0]))
