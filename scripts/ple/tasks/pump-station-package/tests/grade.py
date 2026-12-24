"""Weights and the 1 % tolerance were fixed before any run. Choices weigh 3, results that depend on a choice 2, the rest 1.

Provenance: written in this repository (packet PLE-2, 2026-12-23).
"""

import json, math, pathlib, sys
ref=json.load(open("/tests/reference.json")); log=pathlib.Path("/logs/verifier")
try: got=json.load(open("/app/results.json"))
except Exception as e: got={}; print("cannot read results.json:",e)
# A results.json that is not an object scores 0 instead of stopping the grader with no reward written.
if not isinstance(got,dict): print("results.json is not an object:",type(got).__name__); got={}
CHOICE={"external_columns","internal_columns","beams","B_m","chosen_orifice_m","heel_m"}
DEP={"steel_mass_kg","bearing_utilisation","settlement_mm","M_E_kNm","N_C1_kN","chosen_peak_outflow_L_s","chosen_peak_stage_m","FS_sliding","FS_overturning","toe_pressure_kPa","eccentricity_m"}
have=total=0
# Corrected after the first run: with sublayers of exactly 0.10 m the settlement at B = 3.00 m is 24.99 mm, with finer ones 25.04 mm,
# so the design basis allows both 3.00 and 3.05 m. The answer is compared with the one it chose.
f=got.get("footing"); alt=json.load(open("/tests/footing_alt.json"))
if isinstance(f,dict) and isinstance(f.get("B_m"),(int,float)) and abs(f["B_m"]-alt["B_m"])<1e-6: ref["footing"]=alt
for part,vals in ref.items():
    p=q=0
    for k,r in vals.items():
        w=3 if k in CHOICE else 2 if (k in DEP or part=="frame_chosen") else 1
        g=got.get(part,{}).get(k) if isinstance(got.get(part),dict) else None
        if isinstance(r,str): ok=g==r
        elif isinstance(g,bool) or not isinstance(g,(int,float)) or not math.isfinite(g): ok=False
        else: ok=abs(g-r)<=(1e-6 if k in CHOICE else .01*abs(r))
        p+=w*ok; q+=w; print("ok  " if ok else "MISS",part,k,"got",g,"want",r)
    print(f"== {part}: {p}/{q}"); have+=p; total+=q
print("score",have,"/",total); (log/"reward.txt").write_text(f"{have/total:.4f}\n")
