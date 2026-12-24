"""How many merges a cut of om-ir into base and text would have made cheaper (V5 of evidence/crate-audit/om-ir).

Provenance: written in this repository, 2026-12-24. Run from the repository root; reads the last 400 first-parent
commits of origin/main and today's manifests.
"""
import subprocess,re,tomllib,pathlib,collections
def g(*a): return subprocess.run(["git",*a],capture_output=True,text=True).stdout
deps={}
for m in pathlib.Path("crates").glob("*/Cargo.toml"):
    t=tomllib.loads(m.read_text()); d=set()
    for k in("dependencies","dev-dependencies","build-dependencies"): d|={x for x in t.get(k,{}) if x.startswith("om-")}
    for v in t.get("target",{}).values():
        for k in("dependencies","dev-dependencies"): d|={x for x in v.get(k,{}) if x.startswith("om-")}
    deps[m.parent.name]=d
rd=collections.defaultdict(set)
for c,d in deps.items():
    for x in d: rd[x].add(c)
text={"om-core","om-dag","om-discover","om-drive","om-harness-model","om-harness","om-intel","om-reuse","om-sched","om-server","om-transduce"}
def scope(ch): 
    s=set(ch)
    for c in ch: s|=rd[c]
    return s
revs=g("log","--first-parent","--format=%h","-400","origin/main").split()
n=ir=only=0
for r in revs:
    f=g("diff","--name-only",f"{r}^1",r).split()
    src=[x for x in f if x.startswith("crates/om-ir/")]
    if not src: continue
    ir+=1
    part=all(re.match(r"crates/om-ir/(src/(text|lane)|tests/(text|lane|chat|span))",x) for x in src)
    ch={x.split("/")[1] for x in f if x.startswith("crates/")}
    whole=any(x in("Cargo.lock","Cargo.toml") or x.startswith(("scripts/ci",".github")) for x in f)
    if part:
        now=scope(ch); new=scope(ch-{"om-ir"})|text
        only+=1; print(r,len(now),"->",len(new),"runs all anyway" if whole else "",g("log","-1","--format=%s",r).strip()[:80])
print("om-ir touched",ir,"text or lane only",only)
