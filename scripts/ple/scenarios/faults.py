"""Break the bench one line at a time and see whether its self-test notices.

  python3 -B scripts/ple/scenarios/faults.py --out NEW_DIR

A fault no case notices is printed as MISSED and the exit code is 1.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FAULTS = [
    ("quantity.py", 'if self.d != other.d and self.v != 0 and other.v != 0:', 'if False:'),
    ("quantity.py", 'if q.v != 0 and q.d != d:', 'if False:'),
    ("quantity.py", 'if n.value not in PLAIN:', 'if False:'),
    ("quantity.py", '"psi": (LBF / 0.0254**2', '"psi": (LBF / 0.0254'),
    ("frame.py", 'if abs(a[p][c]) < 1e-11 * size[p]:', 'if a[p][c] == 0:'),
    ("frame.py", '12 * e * i / l**3', '12.1 * e * i / l**3'),
    ("frame.py", '-q * l * l / 12, -ax', '-q * l * l / 11, -ax'),
    ("frame.py", 'push = m["E"] * m["A"] * m.get("alpha", 0.0) * heat', 'push = 0.0'),
    ("frame.py", 'ends = [e for e, w in ((2, "start"), (5, "end")) if w in m["hinge"]]', 'ends = []'),
    ("frame.py", 'ax, q = wx * c + wy * si, -wx * si + wy * c', 'ax, q = 0.0, -wx * si + wy * c'),
    ("frame.py", '(abs(b) / m["S"] if "S" in m else 0.0)', '0.0'),
    ("frame.py", '(m["K"] * l)**2', '(m["K"] * l)'),
    ("frame.py", '(max(-up[0], 0.0), "N")', '(max(up[0], 0.0), "N")'),
    ("frame.py", 'if values["movement"][0] > span / 10 else None', 'if False else None'),
    ("frame.py", 'out["lost_load"] = any(', 'out["lost_load"] = False and any('),
    ("ground.py", 'if e >= l / 2:', 'if False:'),
    ("ground.py", 'if n <= 0:', 'if False:'),
    ("ground.py", 'if e <= l / 6:', 'if True:'),
    ("ground.py", 'top, low = 2 * n / b / touch, 0.0', 'top, low = n / b / touch, 0.0'),
    ("ground.py", 'y["Cc"] * math.log10', 'y["Cr"] * math.log10'),
    ("ground.py", 'if y["clay"] and more > 0:', 'if more > 0:'),
    ("ground.py", 'other["settlement"] = settle(', 'other["nothing"] = settle('),
    ("lateral.py", 'force[order[i]] += w * o', 'force[order[i]] += 0'),
    ("lateral.py", 'if len(set(at)) < 2 or', 'if'),
    ("lateral.py", 'arm * (x["at"] - mid) / turn)', '0)'),
    ("lateral.py", 'for side in (-1, 1) if f["twist"] else (0,):', 'for side in (0,):'),
    ("lateral.py", 'left = w * hang[0]**2 / 2 if i == 0 else 0.0', 'left = 0.0'),
    ("water.py", 'if re < 2300:', 'if False:'),
    ("water.py", 'if 2300 <= re < 4000 else None', 'if False else None'),
    ("water.py", '2.51 * x / re)', '2.51 / re)'),
    ("water.py", 'h**1.5 if', 'h if'),
    ("water.py", 'math.sqrt(2 * f["g"] * h)', 'math.sqrt(f["g"] * h)'),
    ("water.py", 'if high > f["top"] else None', 'if False else None'),
    ("vessel.py", 'n = 3 if ball else 2', 'n = 2'),
    ("vessel.py", 'f["inside_radius"] + f["loss"]', 'f["inside_radius"]'),
    ("vessel.py", 'axial = None if ball else (c if', 'axial = None if ball else (0.0 if'),
    ("vessel.py", '(t / mean)**3', '(t / mean)**2'),
    ("vessel.py", 'fault = ("not_covered", "a sphere', 'fault = None and ("not_covered", "a sphere'),
    ("tank.py", 't = wall - f["loss"]', 't = wall'),
    ("tank.py", 'if any(z > f["height"] for g, z in parts if g):', 'if False:'),
    ("tank.py", '(push(z) * f["radius"] / t, "Pa")', '(push(0) * f["radius"] / t, "Pa")'),
    ("power.py", '(math.sqrt(3) if f["phases"] == 3 else 2.0)', '2.0'),
    ("power.py", '(r * c + x * s) / f["voltage"]', '(r * c) / f["voltage"]'),
    ("power.py", '* math.prod(f["derate"])', ''),
    ("power.py", '"sets": s["sets"] - 1', '"sets": s["sets"]'),
    ("power.py", 'other=dict(voltage_drop=whole)', 'other={}'),
    ("heat.py", '1 / f["outside"]]', '0.0]'),
    ("heat.py", 'if len(on) != 1 or factor(on[0]["case"]) != 1:', 'if False:'),
    ("heat.py", '"units": {k: v for k, v in s["units"].items() if k != name}', '"units": s["units"]'),
    ("heat.py", '(f["ceiling"] - f["supply"]) / q', 'f["ceiling"] / q'),
    ("bench.py", 'if missing or extra:', 'if missing:'),
    ("bench.py", 'shape(n, s)\n', 'pass\n'),
    ("bench.py", 'itertools.product((-1, 1)', 'itertools.product((-1,)'),
    ("bench.py", 'if len(loose) > MOST_SPREAD:', 'if False:'),
    ("bench.py", 'miss = (value - bound if up else bound - value)', 'miss = (value - bound)'),
    ("bench.py", 'ok = n["miss"] <= NEAR', 'ok = n["miss"] <= 0.002'),
    ("bench.py", 'ok = n["miss"] <= NEAR', 'ok = n["miss"] < -NEAR'),
    ("bench.py", 'if w["all"] is None or miss > w["all"]["miss"]:', 'if w["all"] is None:'),
    ("bench.py", '"review" if unsourced else "pass"', '"pass"'),
    ("bench.py", '"review" if bare else "pass"', '"pass"'),
    ("bench.py", '"pass" if full else "review"', '"pass"'),
    ("bench.py", '"pass" if k in met else "review"', '"pass"'),
    ("bench.py", 'if set(s["factors"]) - cases:', 'if False:'),
    ("bench.py", '        if left:', '        if False:'),
    ("bench.py", 'return isinstance(x, str) and re.search(pattern, x) is not None', 'return bool(str(x).strip())'),
    ("bench.py", '"pass" if off <= most else "review"', '"pass"'),
    ("bench.py", 'if w["turns"] and ok:', 'if False:'),
    ("bench.py", '0 < near <= 0.3 and off <= near', 'off <= near'),
    ("bench.py", '0 < near <= 0.3 and off <= near', 'True'),
    ("bench.py", 'if "estimate" not in x:', 'if "estimate" not in x and False:'),
    ("bench.py", 'if a["lost_load"]:', 'if False:'),
    ("bench.py", 'if s["name"] in names:', 'if False:'),
    ("bench.py", 'if v.get("plus", 0) < 0 or', 'if'),
    ("bench.py", '"fail" if "fail" in states else', ''),
    ("bench.py", '''        zero = qn.READING.get(v["unit"], (0, 0))[1]''', '''        zero = 0'''),
]


def main():
    p = argparse.ArgumentParser(description="Planted faults for the scenario bench.")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, str(HERE))
    from run import new_folder, write
    out, rows = new_folder(a.out), []
    for i, (name, old, new) in enumerate([("bench.py", "", "")] + FAULTS):
        box = out / "source"
        shutil.rmtree(box, ignore_errors=True)
        box.mkdir()
        for f in HERE.glob("*.py"):
            shutil.copy(f, box)
        text = (box / name).read_text()
        if old:
            if text.count(old) != 1:
                raise SystemExit(f"faults.py: fault {i} fits {name} {text.count(old)} times: {old}")
            (box / name).write_text(text.replace(old, new))
        done = subprocess.run([sys.executable, "-I", "-B", "-c", "import sys, json; sys.path.insert(0, sys.argv[1])\nimport run, selftest, contextlib, io\n"
                               "b = io.StringIO()\nwith contextlib.redirect_stdout(b): selftest.run(None, run.assess, run.write)\nprint(json.dumps(b.getvalue().count('BAD ')))", str(box)],
                              capture_output=True, text=True, timeout=600)
        seen = json.loads(done.stdout) if done.returncode == 0 else -1
        if i == 0:
            if seen:
                raise SystemExit(f"faults.py: the unbroken bench is noticed: {seen} {done.stderr[-400:]}")
            continue
        rows.append(dict(fault=i, file=name, old=old, new=new, noticed_by=seen))
        print(f"{'noticed' if seen else 'MISSED '} {i:2} {name:12} by {'a stop' if seen < 0 else seen}  {(new or old).strip()[:80]!r}", flush=True)
    missed = [r["fault"] for r in rows if not r["noticed_by"]]
    write(out / "result.json", dict(faults=len(rows), missed=missed, rows=rows))
    print(f"{len(rows)} faults, {len(missed)} missed")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
