"""A model's description from what its own code does with tensors (E4 of evidence/crate-audit/om-engine-ir/PREREG.txt).

Provenance: written in this repository, 2026-12-24.

    (cd describe && cargo run -q -- <checkpoint folder>) > facts.txt
    python3 -B derive.py <checkpoint folder> facts.txt

The reference code reads its configuration; this script does not, nor any module's name. It watches the tensors of a run
and prints each field of om_engine_ir's `ModelFacts` beside om-discover's. Needs transformers 5.27.1 and torch 2.16.0.
"""
import math
import re
import struct
import sys

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from transformers import AutoModelForCausalLM, DynamicCache

IDS = torch.arange(1000, 1300)[None]
OFFSETS = (0, 1, 7, 1000, 100000)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


class Watch(TorchFunctionMode):
    """Records the calls whose arguments say something about the model."""

    def __init__(self):
        super().__init__()
        self.events, self.added = [], {}

    def __torch_function__(self, f, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = f(*args, **kwargs)
        name = getattr(f, "__name__", "")
        if f is F.scaled_dot_product_attention:
            q, k = args[0], args[1]
            scale = kwargs.get("scale")
            self.events.append(("attention", q.detach().clone(), k.shape, scale if scale else k.shape[-1] ** -0.5))
        elif f in (F.linear, F.embedding):
            weight = args[1]
            self.events.append((name, tuple(weight.shape), weight.data_ptr()))
        elif name in ("tanh", "topk"):
            self.events.append((name,))
        elif name in ("add", "__add__", "add_") and len(args) == 2 and isinstance(args[1], float):
            self.added[id(out)] = (out, args[1])
        elif name == "rsqrt" and id(args[0]) in self.added:
            self.events.append(("epsilon", self.added[id(args[0])][1]))
        return out


class Cache(DynamicCache):
    """The library's cache, telling the watch when a layer writes."""

    watch = None

    def _note(self, i):
        if self.watch:
            self.watch.events.append(("write", i))

    def update(self, k, v, i, *a, **kw):
        self._note(i)
        return super().update(k, v, i, *a, **kw)

    def update_recurrent_state(self, s, i, *a, **kw):
        self._note(i)
        return super().update_recurrent_state(s, i, *a, **kw)


def tensors(layer):
    found = {}
    for name, held in vars(layer).items():
        if isinstance(held, torch.Tensor):
            found[name] = held
        elif isinstance(held, dict):
            found.update({(name, k): x for k, x in held.items() if isinstance(x, torch.Tensor)})
    return {k: x for k, x in found.items() if x.is_floating_point() and x.ndim > 1}


def run(model, ids, cache=None, position=None):
    cache = Cache(config=model.config) if cache is None else cache
    kw = {} if position is None else {"position_ids": torch.tensor([[position]])}
    with Watch() as w:
        cache.watch = w
        logits = model(ids, past_key_values=cache, use_cache=True, **kw).logits
    return cache, w.events, logits


def recurrence(model, i, name):
    """What one token does to the state of layer `i`, as a matrix per head: `new(S) - new(0) = M S`."""
    news, start = [], None
    for zero in (False, True):
        cache, _, _ = run(model, IDS[:, :8])
        state = tensors(cache.layers[i])[name]
        if state.ndim != 4 or state.shape[-1] != state.shape[-2]:
            return None
        torch.manual_seed(i)
        start = torch.randn_like(state)
        state.copy_(torch.zeros_like(state) if zero else start)
        run(model, IDS[:, 8:9], cache)
        news.append(tensors(cache.layers[i])[name].double().clone())
    m = (news[0] - news[1]) @ torch.linalg.inv(start.double())
    even = (m - m.mT).abs().amax() / m.abs().amax()
    values = torch.linalg.eigvalsh((m + m.mT) / 2)[0]  # heads x size, rising
    flat = (values[:, -1] - values[:, 1]).amax()
    dips = (values[:, 1] - values[:, 0]).amax()
    # Every direction fades alike but one, the key's, which fades more: the gated delta rule.
    return "GatedDelta" if even < 1e-2 and flat < 1e-2 and dips > 0.05 else f"a recurrence ({even:.1e} {flat:.1e} {dips:.1e})"


def unread(model, i):
    """The places of layer `i`'s fixed tensors, along their last axis, that the next token never reads (added after run 1)."""
    found = {}
    for name, x in tensors(run(model, IDS[:, :8])[0].layers[i]).items():
        for at in range(x.shape[-1] if x.shape[-1] < 16 else 0):
            ends = []
            for change in (0.0, 1.0):
                cache, _, _ = run(model, IDS[:, :8])
                tensors(cache.layers[i])[name][..., at] += change
                ends.append(run(model, IDS[:, 8:9], cache)[2])
            if torch.equal(*ends):
                found[name] = found.get(name, []) + [at]
    return found


def rotation(turned, size):
    """Rotary geometry from one query at several positions."""
    still = turned[0][0, :, 0].double()
    # Run 1 looked at offset 1,000 only, where the slowest pairs have not turned enough to be seen.
    far = (turned[OFFSETS[-1]][0, :, 0].double() - still).abs().amax(0)
    moves = [d for d in range(size) if far[d] > 1e-3 * still[:, d].abs().amax()]
    partner, rates = {}, []
    for a in moves:
        # The partner is the dimension with which the squared length stays, at every offset and head.
        def drift(b):
            return max((q[0, :, 0, a].double() ** 2 + q[0, :, 0, b].double() ** 2 - still[:, a] ** 2 - still[:, b] ** 2)
                       .abs().amax().item() for q in turned.values())
        partner[a] = min((b for b in moves if b != a), key=drift)
    firsts = [a for a in moves if partner[a] > a]
    if any(partner[partner[a]] != a for a in moves):
        return None, moves
    for a in firsts:
        b, angle = partner[a], 0.0
        for p in OFFSETS[1:]:  # each longer offset sharpens the last estimate
            q = turned[p][0, :, 0].double()
            cross = (still[:, a] * q[:, b] - still[:, b] * q[:, a]).sum()
            dot = (still[:, a] * q[:, a] + still[:, b] * q[:, b]).sum()
            seen = math.atan2(cross, dot)
            if angle and angle * p > 300:
                break  # too many turns to count from the estimate so far
            guess = angle * p
            angle = (seen + 2 * math.pi * round((guess - seen) / (2 * math.pi))) / p
        rates.append(abs(angle))
    gaps = {partner[a] - a for a in firsts}
    n = len(firsts)
    # log(rate i) = -(2 i / span) log(theta): the slope gives log(theta) / span, and span is the rotated size or the head's.
    xs = range(1, n)
    slope = sum(i * -math.log(rates[i]) for i in xs) / sum(i * i for i in xs)
    fits = {}
    for span in {2 * n, size}:
        theta = math.exp(slope * span / 2)
        short = float(f"{theta:.3g}")
        fits[span] = (short, max(abs(rates[i] / short ** (-2 * i / span) - 1) for i in range(n)))
    span = min(fits, key=lambda s: (fits[s][1], s != 2 * n))
    theta, off = fits[span]
    return {"dims": 2 * n, "freq_dims": span, "partner_offset": gaps.pop() if len(gaps) == 1 else None, "theta": theta,
            "off": off, "fraction": 2 * n / size, "kind": "Default" if span == 2 * n else "Proportional"}, moves


def derive(folder):
    raw = AutoModelForCausalLM.from_pretrained(folder, dtype="auto")
    stored = {p.dtype for p in raw.parameters()}
    model = raw.float().eval()
    short, _, _ = run(model, IDS[:, :7])
    long, events, logits = run(model, IDS)
    turned = [run(model, IDS[:, :1], position=p)[1] for p in OFFSETS]
    calls = [e for e in events if e[0] == "attention"]
    turned = [[e[1] for e in t if e[0] == "attention"] for t in turned]
    hidden = next(e[1][1] for e in events if e[0] == "embedding")
    writes = [k for k, e in enumerate(events) if e[0] == "write"] + [len(events)]
    out, n = [], 0
    for i, (a, b) in enumerate(zip(short.layers, long.layers)):
        a, b = tensors(a), tensors(b)
        grows = [k for k in b if a[k].shape != b[k].shape]
        whole = [k for k in grows if IDS.shape[1] in b[k].shape]
        fixed = sum(b[k].numel() for k in b if k not in grows)
        # After the layer's write: its way back to the stream, then a widening and a narrowing if it has a dense part.
        after = [e for e in events[writes[i] : writes[i + 1]]]
        wide = [e[1] for e in after if e[0] == "linear"]
        dense = any(x[1] == hidden and y == (hidden, x[0]) for k, x in enumerate(wide) for y in wide[k + 1 :])
        ffn = "Moe" if ("topk",) in after else "Dense" if dense else "None"
        one = {"ffn": ffn, "kv_source": "None", "experts": "NotApplicable" if ffn != "Moe" else "?", "state_elems": fixed}
        if grows:
            _, q, k, scale = calls[n]
            r, _ = rotation({p: t[n] for p, t in zip(OFFSETS, turned)}, q.shape[-1])
            n += 1
            shape = b[grows[0]].shape
            one |= {"kind": "FullAttention" if whole else "SlidingAttention", "kv_heads": shape[1], "head_dim": shape[-1],
                    "window": 0 if whole else shape[2], "q_heads": q.shape[1], "attn_scale": bits(scale)}
            one |= {f"rope.{k}": bits(v) if k in ("theta", "fraction") else v for k, v in (r or {}).items()}
        else:
            names = {recurrence(model, i, k) for k in b} - {None}
            one |= {"kind": names.pop() if len(names) == 1 else str(names), "kv_heads": 0, "head_dim": 0, "window": 0,
                    "q_heads": "NotApplicable", "attn_scale": "NotApplicable", "position": "NotApplicable"}
        out.append(one)
    eps = {e[1] for e in events if e[0] == "epsilon"}
    ends = max(k for k, e in enumerate(events) if e[0] == "linear")
    table = next(e[2] for e in events if e[0] == "embedding")
    kind = {torch.bfloat16: "Bf16", torch.float16: "F16", torch.float32: "F32"}[stored.pop()] if len(stored) == 1 else "?"
    print(f"layer 0, places the next token never reads: {unread(model, 0)}")
    return out, {"vocab_size": logits.shape[-1], "dtype": kind, "hidden_size": hidden,
                 "norm_eps": bits(eps.pop()) if len(eps) == 1 else str(eps),
                 "logit_softcap": "Tanh" if ("tanh",) in events[ends:] else "Absent",
                 "tied_embeddings": str(events[ends][2] == table).lower(),
                 "rope_scaling": "None" if all(x.get("rope.off", 0) < 1e-3 for x in out) else "?",
                 "weights": f"Dense({kind})"}


def ours(path):
    """om-discover's answer, read back from Rust's own print of it."""
    text = re.sub(r"\s+", " ", open(path).read())
    head, tail = text.split("vocab_size:")
    layers = []
    for part in head.split("LayerFacts {")[1:]:
        rope = "Rope(" in part
        flat = re.sub(r"(Known|F32Bits|Rope)\( ([^()]*?),? \)", r"\2", part)
        flat = re.sub(r"(Known|F32Bits)\( ([^()]*?),? \)", r"\2", flat)
        names = re.findall(r"(\w+): (\w+)", flat)
        one, inside = {}, False
        for k, v in names:
            if k == "position":
                inside = rope
                if not rope:
                    one[k] = v
                continue
            if k == "experts":
                inside = False
            if k in ("pairs", "layout"):
                continue
            one[f"rope.{k}" if inside else k] = v
        layers.append(one)
    tail = "vocab_size:" + tail
    pick = {k: re.search(rf"{k}: (?:Some\(|Known\()? ?(?:F32Bits\()? ?(\w+)", tail).group(1)
            for k in ("vocab_size", "dtype", "hidden_size", "norm_eps", "logit_softcap", "tied_embeddings", "rope_scaling")}
    w = re.search(r"weights: Known\( (\w+)\( (\w+)", tail)
    return layers, pick | {"weights": f"{w[1]}({w[2]})"}


@torch.inference_mode()
def main():
    (mine, whole), (theirs, model) = derive(sys.argv[1]), ours(sys.argv[2])
    assert len(theirs) == len(mine), (len(theirs), len(mine))
    rows = [(f"layer {i}", a, b) for i, (a, b) in enumerate(zip(mine, theirs))] + [("model", whole, model)]
    fields = same = 0
    for where, a, b in rows:
        off = a.pop("rope.off", None)
        for k in sorted(a.keys() | b.keys()):
            fields += 1
            if str(a.get(k)) == str(b.get(k)):
                same += 1
            else:
                print(f"MISS {where} {k}: derived {a.get(k)}, om-discover {b.get(k)}")
        if off is not None:
            print(f"{where}: rotation rates within {off:.1e} of the power law")
    for i in (0, next(i for i, x in enumerate(mine) if x["kv_heads"])):
        print(f"layer {i} derived: {mine[i]}")
    print(f"model derived: {whole}")
    print(f"{same} of {fields} fields equal over {len(mine)} layers and the model")


main()
