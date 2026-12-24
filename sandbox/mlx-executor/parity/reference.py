"""Reference side of the forward-pass parity (PR-MLX-1 in ONE_MIND.md, section 6;
evidence/intake/mlx-executor/parity/CRITERION.txt).

Usage: python -I reference.py <checkpoint dir> <template reference.txt> <prompt p1 file>
                              <tokenizer dir> <out dir> <label>
Writes <out dir>/<label>-reference.txt, and per case <label>-<case>.S.f32 (the stepwise
bf16 computation, 33 positions x vocab float32) and <label>-<case>.R32.f32 (the float32
computation, same layout).

Per case there are 33 compared positions: position 0 is the last position of the case, and
position j (1..32) is the position after feeding the j-th of the reference's stepwise greedy
ids. Three computations give logits at each:
  S    token by token through the reference's cache (the case, then the 32 ids)
  O    one pass over the case followed by the same 32 ids
  R32  one pass, every floating-point parameter cast to float32

Second mode, PR-MLX-2 (the successor; the mode above is PR-MLX-1 and is unchanged):
  python -I -B reference.py mlx2 <checkpoint dir> <cases file> <ours dir of run A> <out dir> <label>
It reads the 32 ids OURS chose per case from <ours dir>/<label>-ours.txt and never looks at our
logits. Per case it writes <out dir>/<label>-<case>.R32.f32 (33 x vocab float32: one float32
pass over the case followed by our 32 ids), the two half-precision computations beside it
(<label>-<case>.S.f32 and .O.f32, same layout, so the judge can recompute every bound) and, in
<out dir>/<label>-reference2.txt, per
position e_mean, d, m = 4 d, whether the position is decided, its candidates, and the two
half-precision computations of mlx-lm (S token by token, O one pass) under gates 1 to 4.
The formulas are the judge's own: they are loaded from scripts/verify/pr_mlx2.py.

Dry run of that mode without any logits of ours:
  python -I -B reference.py mlx2-standin <checkpoint dir> <cases file> <out dir> <label>
writes, in the layout of a run of ours, mlx-lm's own token-by-token half-precision computation
choosing its 32 ids greedily. Its setting line reads standin-b16-stepwise, which every judgement
made from it carries, so it cannot be read as a run of ours. Its weights_digest line is computed
from the checkpoint directory by weights_digest.py (om-weights-digest-v1), so the verdict, which
binds each label to its checkpoint's digest, can be reached by a stand-in of the real checkpoints.

PR-MLX-3 has the same two modes over its thirteen cases, with the functions of
scripts/verify/pr_mlx3_judge.py, and writes <label>-reference3.txt:
  python -I -B reference.py mlx3 <checkpoint dir> <cases file> <ours dir of run A> <out dir> <label>
  python -I -B reference.py mlx3-standin <checkpoint dir> <cases file> <out dir> <label>

PR-IEX-1's ground G32, from the ORIGINAL checkpoint (bf16, revision 2fc06364):
  python -I -B reference.py iex-g32 <checkpoint dir> <PR-MLX-3 case file> <judged|development file> <out dir>
Every tensor is widened to float32 as it is read, before mlx-lm's own clean-up of the names, so the 1
that this checkpoint leaves off its norm weights is added in float32 and not rounded to bf16 (what
mlx_lm.load does). A tensor that is neither the language model's nor on the ignored list is refused by
name. Per case: the case in one pass, then 32 cached steps, greedy, ties to the lowest id, choose the
fed ids; then one pass over case + ids gives the 33 rows (<out dir>/G32-<case>.f32). The text file,
<out dir>/G32.txt, is written last. `judged` runs the thirteen cases; a development file may hold none.
"""
import hashlib
import sys

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

FED = 32


def template_ids(path, case):
    lines = open(path, encoding="utf-8").read().splitlines()
    i = lines.index("case " + case)
    for line in lines[i:]:
        if line.startswith("ids "):
            parts = line.split()
            n = int(parts[1])
            ids = [int(x) for x in parts[2:]]
            assert len(ids) == n, case
            return ids
    raise SystemExit("no ids for " + case)


def stepwise(model, ids):
    """Logits after every fed token of the case's tail and of the 32 greedy ids. Returns
    (rows [33, vocab] float32, greedy ids)."""
    cache = make_prompt_cache(model)
    v = None
    for t in ids:
        out = model(mx.array([[t]]), cache=cache)
        v = out[0, -1, :].astype(mx.float32)
        mx.eval(v)
    rows = [v]
    fed = []
    for _ in range(FED):
        t = int(mx.argmax(rows[-1]).item())
        fed.append(t)
        out = model(mx.array([[t]]), cache=cache)
        v = out[0, -1, :].astype(mx.float32)
        mx.eval(v)
        rows.append(v)
    s = mx.stack(rows)
    mx.eval(s)
    return s, fed


def one_pass(model, ids, fed):
    out = model(mx.array([ids + fed]))
    v = out[0, len(ids) - 1 :, :].astype(mx.float32)
    mx.eval(v)
    assert v.shape[0] == FED + 1
    return v


def greedy_prefill_then_steps(model, ids, n):
    cache = make_prompt_cache(model)
    out = model(mx.array([ids]), cache=cache)
    toks = []
    for _ in range(n):
        t = int(mx.argmax(out[0, -1, :]).item())
        toks.append(t)
        out = model(mx.array([[t]]), cache=cache)
    return toks


def top(v, k):
    idx = mx.argsort(-v)[:k]
    mx.eval(idx)
    return [int(x) for x in idx.tolist()]


def main():
    ckpt, tpl, p1, tokdir, outdir, label = sys.argv[1:7]
    model, _ = load(ckpt)
    model32, _ = load(ckpt)
    model32.update(
        tree_map(
            lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p,
            model32.parameters(),
        )
    )
    mx.eval(model32.parameters())
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokdir)
    p1_ids = tok(open(p1, encoding="utf-8").read(), add_special_tokens=False)["input_ids"]
    names = [l[5:] for l in open(tpl, encoding="utf-8").read().splitlines() if l.startswith("case b04")]
    assert len(names) == 1, names
    cases = [
        ("chat-b02", template_ids(tpl, "b02-user-only-generation-prompt")),
        ("chat-b04", template_ids(tpl, names[0])),
        ("p1-64", p1_ids[:64]),
        ("p1-256", p1_ids[:256]),
        ("p1-1024", p1_ids[:1024]),
        ("one", [248045]),
    ]
    lines = [
        "reference for the forward-pass parity; see PR-MLX-1 and CRITERION.txt",
        "checkpoint_label " + label,
        "p1_ids_total %d" % len(p1_ids),
        "positions_per_case %d" % (FED + 1),
    ]
    big_n = 0.0
    big_m = 0.0
    r32_dtype = None
    for name, ids in cases:
        s, fed = stepwise(model, ids)
        o = one_pass(model, ids, fed)
        out32 = model32(mx.array([ids + fed]))
        r32_dtype = str(out32.dtype)
        r = out32[0, len(ids) - 1 :, :].astype(mx.float32)
        mx.eval(r)
        d_max = mx.max(mx.abs(s - o), axis=1)
        d_mean = mx.mean(mx.abs(s - o), axis=1)
        e_s = mx.mean(mx.abs(s - r), axis=1)
        e_o = mx.mean(mx.abs(o - r), axis=1)
        mx.eval(d_max, d_mean, e_s, e_o)
        d_max, d_mean = d_max.tolist(), d_mean.tolist()
        e_s, e_o = e_s.tolist(), e_o.tolist()
        raw_s = bytes(memoryview(s))
        raw_r = bytes(memoryview(r))
        vocab = s.shape[1]
        assert len(raw_s) == 4 * (FED + 1) * vocab
        open("%s/%s-%s.S.f32" % (outdir, label, name), "wb").write(raw_s)
        open("%s/%s-%s.R32.f32" % (outdir, label, name), "wb").write(raw_r)
        g1 = greedy_prefill_then_steps(model, ids, FED)
        lines.append("case " + name)
        lines.append("ids %d %s" % (len(ids), " ".join(map(str, ids))))
        lines.append("vocab %d" % vocab)
        lines.append("fed32 " + " ".join(map(str, fed)))
        lines.append("greedy32 " + " ".join(map(str, g1)))
        lines.append("greedy32_stepwise " + " ".join(map(str, fed)))
        lines.append("greedy_self_agree %s" % ("yes" if g1 == fed else "no"))
        lines.append("S_sha256 " + hashlib.sha256(raw_s).hexdigest())
        lines.append("R32_sha256 " + hashlib.sha256(raw_r).hexdigest())
        for j in range(FED + 1):
            ts = top(s[j], 10)
            to = top(o[j], 10)
            gap = float((s[j][ts[0]] - s[j][ts[1]]).item())
            near = gap <= 2.0 * d_max[j]
            both = len(set(ts) & set(to))
            big_n = max(big_n, d_max[j])
            big_m = max(big_m, d_mean[j])
            lines.append(
                "pos %d argmax %d second %d gap %.9g self_max %.9g self_mean %.9g near_tie %s "
                "argmax_one_pass %d top10 %s top10_self_common %d top10_self_ok %s "
                "E_S %.9g E_O %.9g E_ref %.9g"
                % (
                    j, ts[0], ts[1], gap, d_max[j], d_mean[j], "yes" if near else "no",
                    to[0], ",".join(map(str, ts)), both, "yes" if both >= 9 else "no",
                    e_s[j], e_o[j], max(e_s[j], e_o[j]),
                )
            )
        lines.append("end")
        del s, o, r, out32
        mx.clear_cache()
    lines.append("R32_output_dtype " + r32_dtype)
    lines.append("N %.9g" % big_n)
    lines.append("T %.9g" % (4.0 * big_n))
    lines.append("M %.9g" % big_m)
    lines.append("M4 %.9g" % (4.0 * big_m))
    open("%s/%s-reference.txt" % (outdir, label), "w").write("\n".join(lines) + "\n")
    print("cases=%d positions=%d N=%.9g T=%.9g M=%.9g R32=%s" % (len(cases), len(cases) * (FED + 1), big_n, 4.0 * big_n, big_m, r32_dtype))



def fed_stepwise(model, ids, fed):
    """Logits after the case's last token and after each of the given 32 ids, token by token
    through the reference's cache. Chooses nothing."""
    cache = make_prompt_cache(model)
    rows = []
    v = None
    for t in ids:
        out = model(mx.array([[t]]), cache=cache)
        v = out[0, -1, :].astype(mx.float32)
        mx.eval(v)
    rows.append(v)
    for t in fed:
        out = model(mx.array([[t]]), cache=cache)
        v = out[0, -1, :].astype(mx.float32)
        mx.eval(v)
        rows.append(v)
    s = mx.stack(rows)
    mx.eval(s)
    return s


def as_rows(a, vocab):
    import numpy as np

    raw = bytes(memoryview(a))
    assert len(raw) == 4 * (FED + 1) * vocab
    return raw, np.frombuffer(raw, dtype="<f4").reshape(FED + 1, vocab)


def load_judge(name="pr_mlx2"):
    import importlib.util
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    judge_path = os.path.normpath(os.path.join(here, "..", "..", "..", "scripts", "verify", name + ".py"))
    spec = importlib.util.spec_from_file_location(name, judge_path)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    assert g.FED == FED
    return g, judge_path


def load_weights_digest():
    """weights_digest.py beside this file (python -I puts no script directory on the path)."""
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights_digest.py")
    spec = importlib.util.spec_from_file_location("weights_digest", path)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    return w


def standin(judge="pr_mlx2", criterion="PR-MLX-2"):
    ckpt, cases_path, outdir, label = sys.argv[2:6]
    g, _ = load_judge(judge)
    cases = g.read_cases(cases_path)
    # The digest of the directory loaded below, computed, never stated: the verdict refuses a
    # judgement whose digest is not its checkpoint's (pr_mlx2.py WEIGHTS_DIGEST), and the
    # stand-in judgements of 2026-12-14 that wrote "none" are refused by it (review part 6).
    digest = load_weights_digest().weights_digest(ckpt)
    model, _ = load(ckpt)
    lines = [
        criterion + " ours",
        "checkpoint_label " + label,
        "weights_digest " + digest,
        "setting standin-b16-stepwise",
        "commit none",
        "cases_sha256 " + hashlib.sha256(open(cases_path, "rb").read()).hexdigest(),
    ]
    body = []
    joint = []
    vocab = None
    for name in g.CASES:
        s, fed = stepwise(model, cases[name])
        vocab = s.shape[1]
        raw, _ = as_rows(s, vocab)
        open("%s/%s-%s.OURS.f32" % (outdir, label, name), "wb").write(raw)
        digest = hashlib.sha256(raw).hexdigest()
        body += ["case " + name, "fed32 " + " ".join(map(str, fed)), "OURS_sha256 " + digest, "end"]
        if name in g.JOINT:
            open("%s/%s-%s.JOINT.f32" % (outdir, label, name), "wb").write(raw)
            joint.append("joint %s JOINT_sha256 %s" % (name, digest))
        del s, raw
        mx.clear_cache()
    lines.append("vocab %d" % vocab)
    open("%s/%s-ours.txt" % (outdir, label), "w").write("\n".join(lines + body + joint) + "\n")
    print("standin cases=%d" % len(g.CASES))


def main2():
    import mlx_lm

    ckpt, cases_path, ours_dir, outdir, label = sys.argv[2:7]
    g, judge_path = load_judge()

    cases = g.read_cases(cases_path)
    cases_sha = g.sha256_file(cases_path)
    ours_path = "%s/%s-ours.txt" % (ours_dir, label)
    head, ours, _ = g.parse_blocks(ours_path, "PR-MLX-2 ours")
    if head.get("checkpoint_label") != label or head.get("cases_sha256") != cases_sha:
        raise SystemExit("reference: %s is for another checkpoint or another case file" % ours_path)
    if tuple(ours) != g.CASES:
        raise SystemExit("reference: %s does not hold the nine cases in order" % ours_path)

    model, _ = load(ckpt)
    model32, _ = load(ckpt)
    model32.update(
        tree_map(
            lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p,
            model32.parameters(),
        )
    )
    mx.eval(model32.parameters())
    lines = [
        "PR-MLX-2 reference",
        "checkpoint_label " + label,
        "cases_sha256 " + cases_sha,
        # The token id file the three new cases were cut from (read_cases has checked that
        # the case file names this one).
        "source_ids_sha256 " + g.IDS_SHA256,
        "ours_sha256 " + g.sha256_file(ours_path),
        "mlx %s" % mx.__version__,
        "mlx_lm %s" % mlx_lm.__version__,
        "judge_sha256 " + g.sha256_file(judge_path),
    ]
    body = []
    vocab = None
    r32_dtype = None
    total = decided = 0
    for name in g.CASES:
        ids = cases[name]
        fed = g.ints(ours[name]["fed32"])
        if len(fed) != FED:
            raise SystemExit("reference: case %s does not hold 32 ids of ours" % name)
        s = fed_stepwise(model, ids, fed)
        o = one_pass(model, ids, fed)
        out32 = model32(mx.array([ids + fed]))
        r32_dtype = str(out32.dtype)
        r = out32[0, len(ids) - 1 :, :].astype(mx.float32)
        mx.eval(r)
        vocab = s.shape[1]
        raw_s, ns = as_rows(s, vocab)
        raw_o, no = as_rows(o, vocab)
        raw_r, nr = as_rows(r, vocab)
        open("%s/%s-%s.R32.f32" % (outdir, label, name), "wb").write(raw_r)
        open("%s/%s-%s.S.f32" % (outdir, label, name), "wb").write(raw_s)
        open("%s/%s-%s.O.f32" % (outdir, label, name), "wb").write(raw_o)
        body.append("case " + name)
        body.append("fed32 " + " ".join(map(str, fed)))
        body.append("R32_sha256 " + hashlib.sha256(raw_r).hexdigest())
        body.append("S_sha256 " + hashlib.sha256(raw_s).hexdigest())
        body.append("O_sha256 " + hashlib.sha256(raw_o).hexdigest())
        for j in range(FED + 1):
            q = g.ref_position(nr[j], ns[j], no[j])
            arms = []
            for arm, rows in (("S", ns), ("O", no)):
                token = g.lowest_argmax(rows[j])
                arms.append((arm, token, g.gates_position(rows[j], nr[j], q, token)))
            body.append(g.format_ref_pos(j, q, arms))
            total += 1
            decided += 1 if q["decided"] else 0
        body.append("end")
        del s, o, r, out32, ns, no, nr, raw_s, raw_o, raw_r
        mx.clear_cache()
    lines.append("vocab %d" % vocab)
    lines.append("R32_output_dtype " + r32_dtype)
    lines.append("positions %d" % total)
    lines.append("decided %d" % decided)
    open("%s/%s-reference2.txt" % (outdir, label), "w").write("\n".join(lines + body) + "\n")
    print("cases=%d positions=%d decided=%d R32=%s" % (len(g.CASES), total, decided, r32_dtype))


def main3():
    """The reference of PR-MLX-3 on the ids ours chose. Never looks at our logits."""
    import mlx_lm

    ckpt, cases_path, ours_dir, outdir, label = sys.argv[2:7]
    g, _ = load_judge("pr_mlx3_judge")
    cases = g.read_cases(cases_path)
    b_max, _ = g.bounds_1b(label)
    ours_path = "%s/%s-ours.txt" % (ours_dir, label)
    head, ours, _ = g.g2.parse_blocks(ours_path, "PR-MLX-3 ours")
    if head.get("checkpoint_label") != label or head.get("cases_sha256") != g.CASES_SHA256:
        raise SystemExit("reference: %s is for another checkpoint or another case file" % ours_path)
    if tuple(ours) != g.CASES:
        raise SystemExit("reference: %s does not hold the thirteen cases in order" % ours_path)
    found = load_weights_digest().weights_digest(ckpt)
    if found != g.g2.WEIGHTS_DIGEST[label]:
        raise SystemExit("reference: %s is not the %s checkpoint (weights_digest=%s)" % (ckpt, label, found))

    model, _ = load(ckpt)
    model32, _ = load(ckpt)
    model32.update(
        tree_map(
            lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p,
            model32.parameters(),
        )
    )
    mx.eval(model32.parameters())
    import os

    body = []
    decided = 0
    r32_dtype = None
    for name in g.CASES:
        ids = cases[name]
        fed = g.g2.ints(ours[name]["fed32"])
        if len(fed) != FED:
            raise SystemExit("reference: case %s does not hold 32 ids of ours" % name)
        body += ["case " + name, "fed32 " + " ".join(map(str, fed))]
        rows = {}
        paths = {kind: "%s/%s-%s.%s.f32" % (outdir, label, name, kind) for kind in ("R32", "S", "O")}
        # OM_REFERENCE_RESUME=1: a case whose three arms a killed run already wrote whole is read back, not run
        # again (each case is its own passes from an empty cache, so its rows do not depend on earlier cases).
        # Partial or missing files are run. Without the variable a run is written once, as before.
        if os.environ.get("OM_REFERENCE_RESUME") == "1" and all(
                os.path.exists(q) and os.path.getsize(q) % (4 * (FED + 1)) == 0 and os.path.getsize(q) > 0
                for q in paths.values()):
            import numpy as np
            for kind in ("R32", "S", "O"):
                raw = open(paths[kind], "rb").read()
                vocab = len(raw) // (4 * (FED + 1))
                rows[kind] = np.frombuffer(raw, dtype="<f4").reshape(FED + 1, vocab)
                body.append("%s_sha256 %s" % (kind, hashlib.sha256(raw).hexdigest()))
            r32_dtype = r32_dtype or "float32"
            print("reference mlx3: case %s read back (resume)" % name, flush=True)
        else:
            out32 = model32(mx.array([ids + fed]))
            r32_dtype = str(out32.dtype)
            r = out32[0, len(ids) - 1 :, :].astype(mx.float32)
            mx.eval(r)
            vocab = r.shape[1]
            for kind, a in (("R32", r), ("S", fed_stepwise(model, ids, fed)), ("O", one_pass(model, ids, fed))):
                raw, rows[kind] = as_rows(a, vocab)
                open(paths[kind], "wb").write(raw)
                body.append("%s_sha256 %s" % (kind, hashlib.sha256(raw).hexdigest()))
            del r, out32, a
            print("reference mlx3: case %s written" % name, flush=True)
        for j in range(FED + 1):
            q, text = g.reference_pos(j, rows["R32"][j], rows["S"][j], rows["O"][j], b_max)
            body.append(text)
            decided += q["decided"]
        body.append("end")
        del rows, raw
        mx.clear_cache()
    lines = [
        "PR-MLX-3 reference",
        "checkpoint_label " + label,
        "cases_sha256 " + g.CASES_SHA256,
        "ours_sha256 " + g.g2.sha256_file(ours_path),
        "mlx %s" % mx.__version__,
        "mlx_lm %s" % mlx_lm.__version__,
        "judge_sha256 " + g.judge_sha256(),
        "vocab %d" % vocab,
        "R32_output_dtype " + r32_dtype,
    ]
    open("%s/%s-reference3.txt" % (outdir, label), "w").write("\n".join(lines + body) + "\n")
    print("cases=%d positions=%d decided=%d R32=%s" % (len(g.CASES), len(g.CASES) * (FED + 1), decided, r32_dtype))


IEX_LANGUAGE = "model.language_model."
IEX_IGNORED = ("model.visual.", "mtp.")
# om-weights-digest-v1 of ~/models/Qwen3.5-0.8B-bf16 (evidence/m1/mtp-checkpoint/).
IEX_DIGEST = "a5a63d80bd06af813beadc9dbce77ac13add7931433157fa799749cfcf849702"


def iex_weights(ckpt):
    """(the language model's tensors as stored but float32, how many were passed over)."""
    import glob

    stored = {}
    for path in sorted(glob.glob(ckpt + "/*.safetensors")):
        stored.update(mx.load(path))
    kept = {}
    for name, v in stored.items():
        if name.startswith(IEX_LANGUAGE):
            if not mx.issubdtype(v.dtype, mx.floating):
                raise SystemExit("reference: tensor %s is not floating point (%s)" % (name, v.dtype))
            # Read from the disk first: a GPU command that waits for the whole file runs into
            # the GPU's time limit on the M1.
            mx.eval(v)
            kept[name] = v.astype(mx.float32)
            mx.eval(kept[name])
        elif not name.startswith(IEX_IGNORED):
            raise SystemExit("reference: tensor %s is neither used nor on the ignored list" % name)
    return kept, len(stored) - len(kept)


def iex_model(ckpt):
    """mlx-lm's model of the original checkpoint, every parameter float32."""
    from pathlib import Path

    from mlx.utils import tree_flatten
    from mlx_lm.utils import _get_classes, load_config

    config = load_config(Path(ckpt))
    if "quantization" in config or "quantization_config" in config:
        raise SystemExit("reference: %s is a quantized checkpoint" % ckpt)
    weights, passed = iex_weights(ckpt)
    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))
    clean = model.sanitize(weights)
    if len(clean) != len(weights):
        raise SystemExit("reference: mlx-lm dropped %d tensors of the language model" % (len(weights) - len(clean)))
    # strict: a parameter without a tensor, a tensor without a parameter or another shape is refused.
    model.load_weights(list(clean.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    other = [n for n, p in tree_flatten(model.parameters()) if p.dtype != mx.float32]
    if other:
        raise SystemExit("reference: parameters that are not float32: %s" % other[:3])
    return model, len(clean), passed


def iex_cases(judged_path, which):
    """(kind, [(name, ids)], sha256 of the file they came from)."""
    g, _ = load_judge("pr_mlx3_judge")
    judged = g.read_cases(judged_path)
    if which == "judged":
        return "judged", [(n, judged[n]) for n in g.CASES], g.CASES_SHA256
    head = open(which, encoding="utf-8").readline().rstrip("\n")
    if head != "PR-VERIFY-M-1 development cases":
        raise SystemExit("reference: %s is not a file of development texts" % which)
    _, blocks, _ = g.g2.parse_blocks(which, head)
    cases = []
    for name, block in blocks.items():
        ids = g.g2.ints(block["ids"])
        if ids[0] != len(ids) - 1 or not ids[0]:
            raise SystemExit("reference: text %s does not hold the ids it states" % name)
        if name in judged or ids[1:] in judged.values():
            raise SystemExit("reference: development text %s is a judged case" % name)
        cases.append((name, ids[1:]))
    if not cases:
        raise SystemExit("reference: %s holds no text" % which)
    return "development", cases, g.g2.sha256_file(which)


def iex_lowest_argmax(v):
    import numpy as np

    row = np.array(v)
    if row.dtype != np.float32 or not np.isfinite(row).all():
        raise SystemExit("reference: a row is not finite float32 (dtype=%s)" % row.dtype)
    return int(np.argmax(row))


def iex_g32():
    import os

    import mlx_lm

    ckpt, judged_path, which, outdir = sys.argv[2:6]
    kind, cases, cases_sha = iex_cases(judged_path, which)
    text_path = outdir + "/G32.txt"
    if not os.path.isdir(outdir) or os.path.exists(text_path):
        raise SystemExit("reference: the out dir is missing or holds a run (%s)" % outdir)
    digest = load_weights_digest().weights_digest(ckpt)
    if digest != IEX_DIGEST:
        raise SystemExit("reference: %s is not the original checkpoint (weights_digest=%s)" % (ckpt, digest))
    model, used, passed = iex_model(ckpt)
    body = []
    vocab = None
    for name, ids in cases:
        cache = make_prompt_cache(model)
        row = model(mx.array([ids]), cache=cache)[0, -1, :]
        fed = []
        for _ in range(FED):
            fed.append(iex_lowest_argmax(row))
            row = model(mx.array([[fed[-1]]]), cache=cache)[0, -1, :]
        del cache, row
        out = model(mx.array([ids + fed]))
        if out.dtype != mx.float32:
            raise SystemExit("reference: the pass returned %s" % out.dtype)
        rows = mx.contiguous(out[0, len(ids) - 1 :, :])
        mx.eval(rows)
        vocab = rows.shape[1]
        raw, as_np = as_rows(rows, vocab)
        path = "%s/G32-%s.f32" % (outdir, name)
        if os.path.exists(path):
            raise SystemExit("reference: %s exists; a run is written once" % path)
        open(path, "wb").write(raw)
        # How many of the 32 ids the one pass would also have chosen: reported, judged by nothing.
        same = sum(iex_lowest_argmax(as_np[j]) == fed[j] for j in range(FED))
        body += ["case " + name, "fed32 " + " ".join(map(str, fed)), "one_pass_agrees %d" % same,
                 "rows_sha256 " + hashlib.sha256(raw).hexdigest(), "end"]
        del out, rows, raw, as_np
        mx.clear_cache()
        print("reference iex-g32: case %s written" % name, flush=True)
    lib = os.path.join(os.path.dirname(mx.__file__), "lib")
    g2 = load_judge()[0]
    lines = ["PR-IEX-1 G32", "kind " + kind, "arm G32 activations float32", "weights_digest " + digest,
             "tensors_used %d" % used, "tensors_ignored %d" % passed, "cases_sha256 " + cases_sha,
             "mlx " + mx.__version__, "mlx_lm " + mlx_lm.__version__,
             "libmlx_sha256 " + g2.sha256_file(lib + "/libmlx.dylib"),
             "metallib_sha256 " + g2.sha256_file(lib + "/mlx.metallib"),
             "program_sha256 " + g2.sha256_file(os.path.abspath(__file__)), "vocab %d" % vocab]
    open(text_path, "w", encoding="utf-8").write("\n".join(lines + body) + "\n")
    print("reference iex-g32: %s, %d cases" % (kind, len(cases)))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "iex-g32":
        if len(sys.argv) != 6:
            raise SystemExit(__doc__)
        iex_g32()
    elif len(sys.argv) > 1 and sys.argv[1] == "mlx2-standin":
        if len(sys.argv) != 6:
            raise SystemExit(__doc__)
        standin()
    elif len(sys.argv) > 1 and sys.argv[1] == "mlx2":
        if len(sys.argv) != 7:
            raise SystemExit(__doc__)
        main2()
    elif len(sys.argv) > 1 and sys.argv[1] == "mlx3-standin":
        if len(sys.argv) != 6:
            raise SystemExit(__doc__)
        standin("pr_mlx3_judge", "PR-MLX-3")
    elif len(sys.argv) > 1 and sys.argv[1] == "mlx3":
        if len(sys.argv) != 7:
            raise SystemExit(__doc__)
        main3()
    else:
        main()
