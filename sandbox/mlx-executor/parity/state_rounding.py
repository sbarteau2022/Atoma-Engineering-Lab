# Diagnostic, reference side only: does rounding the gated-delta state to bfloat16 between steps
# (what our snapshot row does) explain the residual failures of run 05?
import sys, numpy as np, mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

model_dir, ref_txt, f32_dir, label = sys.argv[1:5]
model, _ = load(model_dir)
cases = {}
cur = None
for line in open(ref_txt):
    h, _, rest = line.rstrip("\n").partition(" ")
    if h == "case": cur = {"pos": []}; cases[rest] = cur
    elif cur is not None and h == "ids": cur["ids"] = [int(x) for x in rest.split()[1:]]
    elif cur is not None and h == "fed32": cur["fed"] = [int(x) for x in rest.split()]
    elif cur is not None and h == "pos":
        w = rest.split(); kv = dict(zip(w[1::2], w[2::2])); cur["pos"].append(kv)

def run(c, round_state):
    cache = make_prompt_cache(model)
    rows = []
    def after():
        if round_state:
            for e in cache:
                st = getattr(e, "cache", None)
                if isinstance(st, list) and len(st) == 2 and st[1] is not None and st[1].dtype == mx.float32:
                    st[1] = st[1].astype(mx.bfloat16).astype(mx.float32)
    out = model(mx.array([c["ids"]]), cache=cache); rows.append(np.array(out[0, -1].astype(mx.float32))); after()
    for t in c["fed"]:
        out = model(mx.array([[t]]), cache=cache); rows.append(np.array(out[0, -1].astype(mx.float32))); after()
    return np.stack(rows)

for name in sys.argv[5:]:
    c = cases[name]
    V = 248320
    r32 = np.fromfile(f"{f32_dir}/{label}-{name}.R32.f32", dtype="<f4").reshape(33, V)
    for rs in (False, True):
        rows = run(c, rs)
        worst = []
        for j in range(33):
            e = float(np.abs(rows[j].astype(np.float64) - r32[j]).mean())
            eref = float(c["pos"][j]["E_ref"])
            top = set(np.argsort(-rows[j], kind="stable")[:10].tolist())
            common = len(top & {int(x) for x in c["pos"][j]["top10"].split(",")})
            worst.append((e / eref, j, e, eref, common))
        bad = [w for w in worst if w[0] > 2.0 or w[4] < 9]
        print(name, "state_rounded_to_bf16" if rs else "state_kept_float32", "max_ratio %.3f at pos %d" % max(worst)[:2],
              "flagged", [(j, round(r, 3), cm) for r, j, _, _, cm in bad])
