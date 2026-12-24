"""Reader of PR-FX-ACC-1 part A (ONE_MIND.md section 6): the fx_gdn_real reports of every gated-delta layer of one
checkpoint, judged against the block's lines. Python is the check only.

  python -I -B fx_acc_read.py <label> <report.txt> ...

Per head line ("<layer> state head <h> worst ... at32k ... monotone ... stalled_share ..."):
  prediction  worst < 1e-4 and monotone == no
  kill        worst > 1e-2, or at32k >= 1e-2 (the fitted line reaches 1e-2 before 32,768)
  census      stalled_share < 1e-9 (reported, decides nothing)
Prints a summary and `verdict PASS` (no kill, prediction held everywhere), `verdict PREDICTION-MISSED` (no kill,
prediction missed somewhere) or `verdict KILL`. Exit 0, 0, 1; 2 when a report is malformed or a layer is missing.

Provenance: written in this repository (2026-12-23, PR-FX-ACC-1, ONE_MIND.md 3.4.5.5). No source counterpart.
"""
import sys


def fields(line):
    """<layer> <kind> then key value pairs (worst's position is the pair `at <p>`)."""
    p = line.split()
    if len(p) % 2:
        raise SystemExit("REFUSED: malformed report line: %s" % line.strip())
    out = dict(zip(p[2::2], p[3::2]))
    out.update(layer=p[0], kind=p[1], worst_at=out.get("at"))
    return out


def main(argv):
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    label, paths = argv[1], argv[2:]
    heads, layers, outputs = [], [], []
    for path in paths:
        for line in open(path, encoding="utf-8"):
            f = fields(line)
            {"state": heads, "state-layer": layers, "output": outputs}.get(f["kind"], []).append(f)
    if len(layers) != len(paths) or not heads:
        print("REFUSED: a report has no layer line", file=sys.stderr)
        return 2
    worst = max(heads, key=lambda f: float(f["worst"]))
    slope = max(heads, key=lambda f: float(f["at32k"]))
    mono = [f for f in heads if f["monotone"] == "yes"]
    share = max(heads, key=lambda f: float(f["stalled_share"]))
    frac = max(heads, key=lambda f: float(f["stalled_frac"]))
    out_worst = max(outputs, key=lambda f: float(f["worst"]))
    kill = [f for f in heads if float(f["worst"]) > 1e-2 or float(f["at32k"]) >= 1e-2]
    missed = [f for f in heads if float(f["worst"]) >= 1e-4 or f["monotone"] == "yes"]
    print("PR-FX-ACC-1 part A, %s: %d layers, %d heads" % (label, len(layers), len(heads)))
    print("worst state error %.4g (layer %s head %s, position %s)" % (
        float(worst["worst"]), worst["layer"], worst["head"], worst["worst_at"]))
    print("largest extrapolated error at 32,768: %.4g (layer %s head %s, slope %s)" % (
        float(slope["at32k"]), slope["layer"], slope["head"], slope["slope"]))
    print("e4096 over heads: median %.4g, max %.4g" % (
        sorted(float(f["e4096"]) for f in heads)[len(heads) // 2], max(float(f["e4096"]) for f in heads)))
    print("monotone heads: %d of %d" % (len(mono), len(heads)))
    print("worst gated-output error %.4g (layer %s)" % (float(out_worst["worst"]), out_worst["layer"]))
    print("census: largest stalled fraction %.4g (layer %s head %s), largest stalled share %.4g (layer %s head %s);"
          " prediction share < 1e-9: %s" % (float(frac["stalled_frac"]), frac["layer"], frac["head"],
                                            float(share["stalled_share"]), share["layer"], share["head"],
                                            "holds" if float(share["stalled_share"]) < 1e-9 else "missed"))
    for f in kill:
        print("KILL layer %s head %s worst %s at32k %s" % (f["layer"], f["head"], f["worst"], f["at32k"]))
    for f in missed[:20]:
        print("prediction missed: layer %s head %s worst %s monotone %s" % (f["layer"], f["head"], f["worst"],
                                                                             f["monotone"]))
    verdict = "KILL" if kill else ("PREDICTION-MISSED" if missed else "PASS")
    print("verdict %s" % verdict)
    return 1 if kill else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
