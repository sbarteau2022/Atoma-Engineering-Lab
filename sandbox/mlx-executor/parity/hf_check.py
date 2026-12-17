"""Development check N1 of PR-IEX-1 (evidence/review/iex-1-step3-R15.txt): the float32 ground G32
against a forward pass that shares no code with it, HF transformers on PyTorch, CPU, float32.

Provenance: written in this repository, 2026-12-17. Consumer: evidence/m1/iex/dev/n1. Reported,
judged by nothing. It reads the same checkpoint and the development texts and refuses any other.

  python -I -B hf_check.py <checkpoint dir> <PR-MLX-3 case file> <development file> <G32 dir> <out file> [bf16-norm]

Per text: the text in one pass, then 32 cached steps, greedy, ties to the lowest id, give this
program's own ids; then one pass over the text and G32's ids gives 33 rows, compared with G32's. A row
whose highest logit is at another id, or an own id that differs, is printed with both gaps.
`bf16-norm` plants a fault: the norm weights rounded to bf16 after the 1 is added (what
mlx_lm.load does and G32 must not), to show that the check sees it.
"""
import hashlib
import importlib.util
import os
import sys

import numpy as np
import torch
import transformers
from transformers import Qwen3_5ForConditionalGeneration

FED = 32
HERE = os.path.dirname(os.path.abspath(__file__))


def stop(why):
    raise SystemExit("hf_check: " + why)


def module(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_cases(path):
    cases, name = [], None
    for line in open(path, encoding="utf-8").read().splitlines():
        if line.startswith("case "):
            name = line[5:]
        elif line.startswith("ids ") and name is not None:
            parts = line.split()
            ids = [int(x) for x in parts[2:]]
            if len(ids) != int(parts[1]):
                stop("case %s holds %d ids, not %s" % (name, len(ids), parts[1]))
            cases.append((name, ids))
            name = None
    return cases


def read_g32(path):
    head, rows, name = {}, {}, None
    for line in open(path, encoding="utf-8").read().splitlines():
        key, _, rest = line.partition(" ")
        if key == "case":
            name = rest
            rows[name] = {}
        elif key == "end":
            name = None
        elif name is None:
            head[key] = rest
        else:
            rows[name][key] = rest
    return head, rows


def gap(v):
    """The highest logit's lead over the second."""
    a, b = np.partition(v, -2)[-2:]
    return float(abs(b - a))


def main():
    ckpt, judged_path, dev_path, g32_dir, out_path = sys.argv[1:6]
    fault = sys.argv[6] if len(sys.argv) == 7 else "none"
    if fault not in ("none", "bf16-norm") or os.path.exists(out_path):
        stop("an unknown fault, or the out file exists (%s, %s)" % (fault, out_path))
    head, ground = read_g32(g32_dir + "/G32.txt")
    cases = read_cases(dev_path)
    judged = {tuple(ids) for _, ids in read_cases(judged_path)}
    if head["kind"] != "development" or not judged or any(tuple(i) in judged for _, i in cases):
        stop("only development texts are checked")
    if [n for n, _ in cases] != list(ground):
        stop("the G32 run holds other cases")
    if hashlib.sha256(open(dev_path, "rb").read()).hexdigest() != head["cases_sha256"]:
        stop("G32 was made from another case file")
    digest = module(HERE + "/weights_digest.py").weights_digest(ckpt)
    if digest != head["weights_digest"]:
        stop("not the checkpoint G32 was made from (weights_digest=%s)" % digest)

    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        ckpt, dtype=torch.float32, attn_implementation="eager", local_files_only=True, output_loading_info=True)
    model.eval()
    kinds = {p.dtype for p in model.parameters()}
    if info["missing_keys"] or info["mismatched_keys"] or kinds != {torch.float32}:
        stop("the checkpoint did not load whole in float32 (%s, %s)" % (info, kinds))
    norms = [m for n, m in model.named_modules() if type(m).__name__ == "Qwen3_5RMSNorm"]
    if fault == "bf16-norm":
        with torch.no_grad():
            for m in norms:
                m.weight.copy_((1.0 + m.weight).to(torch.bfloat16).to(torch.float32) - 1.0)
    out = ["PR-IEX-1 N1 development check", "fault " + fault, "weights_digest " + digest,
           "cases_sha256 " + head["cases_sha256"], "torch " + torch.__version__,
           "transformers " + transformers.__version__, "threads %d" % torch.get_num_threads(),
           "dtype float32", "norms_with_1_added %d" % len(norms),
           "passed_over " + " ".join(sorted({k.split(".")[0] for k in info["unexpected_keys"]}) or ["none"]),
           "program_sha256 " + hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()]
    worst, ids_same, argmax_same = 0.0, 0, 0
    with torch.inference_mode():
        for name, ids in cases:
            want = [int(x) for x in ground[name]["fed32"].split()]
            raw = open("%s/G32-%s.f32" % (g32_dir, name), "rb").read()
            if hashlib.sha256(raw).hexdigest() != ground[name]["rows_sha256"] or len(want) != FED:
                stop("the rows of %s are not the ones G32.txt names" % name)
            g = np.frombuffer(raw, dtype="<f4").reshape(FED + 1, -1)

            step = model(input_ids=torch.tensor([ids]), use_cache=True, logits_to_keep=1)
            own, own_gaps = [], []
            while True:
                v = step.logits[0, -1].numpy()
                own.append(int(v.argmax()))
                own_gaps.append(gap(v))
                if len(own) == FED:
                    break
                step = model(input_ids=torch.tensor([[own[-1]]]), use_cache=True,
                             past_key_values=step.past_key_values)
            del step
            logits = model(input_ids=torch.tensor([ids + want]), use_cache=False, logits_to_keep=FED + 1).logits
            if logits.dtype != torch.float32:
                stop("the pass returned %s" % logits.dtype)
            h = logits[0].numpy()
            if h.shape != g.shape or not np.isfinite(h).all():
                stop("%s: rows %s against %s, or a value is not finite" % (name, h.shape, g.shape))
            d = np.abs(h - g)
            row = int(d.max(axis=1).argmax())
            same = next((i for i in range(FED) if own[i] != want[i]), FED)
            agree = int((h.argmax(axis=1) == g.argmax(axis=1)).sum())
            out.append("case %s ids %d own_ids_same %d of 32 argmax_same %d of 33 max_abs %.6g at row %d mean_abs %.6g smallest_gap_G32 %.6g"
                       % (name, len(ids), same, agree, d.max(), row, d.mean(), min(gap(r) for r in g)))
            if same < FED:
                out.append("  first other id at %d: own %d gap %.6g, G32 %d gap %.6g, max_abs in that row %.6g"
                           % (same, own[same], own_gaps[same], want[same], gap(g[same]), d[same].max()))
            for j in np.nonzero(h.argmax(axis=1) != g.argmax(axis=1))[0]:
                out.append("  row %d: own %d gap %.6g, G32 %d gap %.6g, max_abs %.6g"
                           % (j, h[j].argmax(), gap(h[j]), g[j].argmax(), gap(g[j]), d[j].max()))
            worst, ids_same, argmax_same = max(worst, float(d.max())), ids_same + (same == FED), argmax_same + agree
            print(out[-1], flush=True)
    out.append("SUMMARY texts_with_all_32_ids_the_same %d of %d, rows_with_the_same_argmax %d of %d, largest_abs_difference %.6g"
               % (ids_same, len(cases), argmax_same, len(cases) * (FED + 1), worst))
    open(out_path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(out[-1])


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        raise SystemExit(__doc__)
    main()
