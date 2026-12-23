#!/usr/bin/env python3
"""Toroidal attention on a frozen checkpoint: what each way of using it does to the model's own next tokens.

Provenance: written in this repository (2026-12-23, packet TORUS-FROZEN, ONE_MIND 8.4.32). No source counterpart.
The page bound of the `quest` selector is Algorithm 1 of Tang et al. 2024 (arXiv 2406.10774) and the far field is
equations 1 and 2 of Hooper et al. 2025 (arXiv 2506.13059), both written here from the papers' text. The kernel
(1 + cos D)^n and its harmonic coefficients are ONE_MIND 3.7.9 (crates/om-torus/src/kernel.rs `coeffs`).

The checkpoint is not changed and nothing is trained or fitted. The six full-attention layers of the served Qwen3.5
are run through this file's attention, in mlx-lm, on whole sequences, and the rows from --sparse-from on are computed
under one arm. Rows before it are always the model's own softmax, so the arm sees a prefix the dense model wrote.

Arms (--arms, or a preset):
  dense                      this file's attention with nothing changed (must equal mlx-lm: checked on every run)
  pick:SELECTOR:a/b          softmax over the keys of the pages a selector picked. Each row reads page 0, its own
                             page and the page before it (pinned), plus picked pages, up to ceil(a/b of the pages it
                             can see). Pages are --page tokens. One page set per layer, shared by all heads, as the
                             served block table is. Unread keys get weight zero, so THE OUTPUT CAN CHANGE.
      oracle      pages by the true attention mass they hold (the ceiling of any selector with a shared page set)
      oraclehead  the same, one page set per head (what a shared set costs; the engine has no such table)
      quest       upper bound of a page's largest score from its per-channel min and max key
      centroid    score of the page's mean key: the first harmonic of the page's toroidal state
      meanvar     centroid plus half the variance of the page's scores from each coordinate's variance alone
                  (the per-page mean and variance of keys that FRONTIER LIT-A-ATTN-21 and -25 describe)
      torus2      meanvar plus the cross moment of each coordinate pair: mean and second harmonic of the page's
                  toroidal state (per pair of coordinates, the three second moments of the pair)
      recency     the newest pages (no content)
      random      seeded random pages (control)
  pick:SELECTOR:a/b:far      the same, and every page not read stays in the softmax as one key: its estimated mass
                             (centroid, meanvar, torus2, or the true mass for oracle) times its mean value
  swap:FORM:LAYERS           the softmax weights of the named attention layers replaced by toroidal kernel weights
                             over the same keys and values. LAYERS is `all` or attention-layer ordinals, e.g. 0,5.
      angle       (1 + cos t)^n on the angle t between query and key, n = 2 * scale * mean|q| * mean|k| per head
                  (gate T5: the kernel brackets softmax at inverse temperature n/2). Reads every key.
      pairsN      the D-2 form with a state of fixed size: sum over coordinate pairs of |q||k| (1 + cos D)^N, D the
                  phase difference of the pair, computed through its exact 2N+1 harmonics. No softmax, no product.

Every arm reports, over the rows from --sparse-from: mean next-token loss, the share of rows whose top token equals
the dense run's, the mean KL from the dense run, and the share of visible keys read. The dense pass also reports,
per layer and selector, the attention mass the picked pages hold (no second pass needed).

    frozen_attn.py --model DIR --tokens 1024 --page 16 --preset small TEXT...
    frozen_attn.py --model DIR --tokens 1024 --page 16 --preset probe TEXT...   (the dense pass and its masses only)
    frozen_attn.py --self-test        (a small random model: checks this file, measures nothing)
"""
import argparse
import hashlib
import json
import math
import sys
import time

import mlx.core as mx
import mlx.nn as nn

NEG = -1e30
F32 = mx.float32
SELECTORS = ("oracle", "quest", "centroid", "meanvar", "torus2", "recency", "random")
SHARES = ("1/16", "1/8", "1/4", "1/2")


def coeffs(n):
    """c_m with (1 + cos D)^n = sum_m c_m cos(m D), m = 0..n."""
    return [math.comb(2 * n, n) / 2**n] + [2 * math.comb(2 * n, n - m) / 2**n for m in range(1, n + 1)]


def frac(s):
    a, b = s.split("/")
    a, b = int(a), int(b)
    if not 0 < a <= b:
        raise SystemExit(f"share {s}: want a/b with 0 < a <= b")
    return a, b


def parse_arm(s, n_attn):
    p = s.split(":")
    if p == ["dense"]:
        return ("dense",)
    if p[0] == "pick" and len(p) in (3, 4) and p[1] in SELECTORS + ("oraclehead",):
        far = len(p) == 4
        if far and (p[3] != "far" or p[1] not in ("oracle", "centroid", "meanvar", "torus2")):
            raise SystemExit(f"arm {s}: far field needs oracle, centroid, meanvar or torus2")
        return ("pick", p[1], frac(p[2]), far)
    if p[0] == "swap" and len(p) == 3 and (p[1] == "angle" or (p[1][:5] == "pairs" and p[1][5:].isdigit())):
        layers = tuple(range(n_attn)) if p[2] == "all" else tuple(int(x) for x in p[2].split(","))
        if not layers or any(not 0 <= x < n_attn for x in layers):
            raise SystemExit(f"arm {s}: this model has attention layers 0..{n_attn - 1}")
        return ("swap", p[1], layers)
    raise SystemExit(f"arm {s}: not an arm (see the file's header)")


def preset(name, n_attn):
    last = n_attn - 1
    if name == "small":
        arms = [f"pick:{s}:{f}" for s in ("oracle", "quest", "centroid", "meanvar", "torus2", "recency") for f in ("1/8", "1/4", "1/2")]
        arms += ["pick:centroid:1/8:far", "pick:torus2:1/8:far", "pick:centroid:1/1"]
        arms += [f"swap:{f}:{l}" for f in ("angle", "pairs4", "pairs32") for l in ("0", "all")]
    elif name == "full":
        arms = [f"pick:{s}:{f}" for s in SELECTORS + ("oraclehead",) for f in SHARES]
        arms += [f"pick:{s}:{f}:far" for s in ("oracle", "centroid", "meanvar", "torus2") for f in SHARES[:3]]
        arms += ["pick:centroid:1/1"]
        arms += [f"swap:{f}:{l}" for f in ("angle", "pairs4", "pairs32") for l in [str(i) for i in range(last + 1)] + ["all"]]
    elif name == "probe":
        arms = []  # the dense pass alone: the mass each selector's pages hold, per layer (two passes a text)
    else:
        raise SystemExit(f"preset {name}: probe, small or full")
    return arms


class Plan:
    """What the attention layers do in the forward pass that is running."""

    def __init__(self, page, sparse_from):
        self.page, self.sparse_from = page, sparse_from
        self.arm = ("dense",)
        self.probe = None  # a list: the dense pass fills it with one record per layer
        self.read = []  # per layer, the share of visible keys read in the rows of the arm


def pair_index(dims, rotary):
    """Coordinate pairs: the rotation's own (i, i + R/2) on the rotary block, the same split on the rest."""
    rest = dims - rotary
    if rotary % 2 or rest % 2:
        raise SystemExit(f"head of {dims} with {rotary} rotary coordinates: both blocks must be even")
    a = list(range(rotary // 2)) + [rotary + i for i in range(rest // 2)]
    b = [i + rotary // 2 for i in range(rotary // 2)] + [rotary + rest // 2 + i for i in range(rest // 2)]
    return mx.array(a), mx.array(b)


def page_tables(L, P):
    c = mx.arange(L) // P  # the page each row is writing
    pid = mx.arange(L // P)[None, :]
    pinned = (pid == 0) | (pid == c[:, None]) | (pid == c[:, None] - 1)
    cand = (pid >= 1) & (pid <= c[:, None] - 2)
    return c, pinned, cand, pid <= c[:, None] - 1


def page_scores(selector, q, k, logits_masked, scale, P, ia, ib, layer):
    """[Hq or 1, L, pages]: each page's score for each row, in the units of a log mass (constants dropped)."""
    Hq, L, D = q.shape
    rep, n = Hq // k.shape[0], L // P
    if selector in ("oracle", "oraclehead"):
        return mx.logsumexp(logits_masked.reshape(Hq, L, n, P), axis=-1)
    if selector == "recency":
        return mx.broadcast_to(mx.arange(n).astype(F32)[None, None, :], (1, L, n))
    if selector == "random":
        return mx.random.uniform(shape=(1, L, n), key=mx.random.key(1000 + layer))
    kp = mx.repeat(k, rep, axis=0).reshape(Hq, n, P, D)
    if selector == "quest":
        return scale * (mx.maximum(q, 0) @ kp.max(2).swapaxes(-1, -2) - mx.maximum(-q, 0) @ kp.min(2).swapaxes(-1, -2))
    cen = kp.mean(2)
    mean = (q * scale) @ cen.swapaxes(-1, -2)
    if selector == "centroid":
        return mean
    if selector in ("meanvar", "torus2"):
        dev = kp - cen[:, :, None, :]
        spread = (q * q) @ (dev * dev).mean(2).swapaxes(-1, -2)
        if selector == "torus2":
            spread = spread + (2 * q[..., ia] * q[..., ib]) @ (dev[..., ia] * dev[..., ib]).mean(2).swapaxes(-1, -2)
        return mean + 0.5 * scale * scale * spread
    raise SystemExit(f"selector {selector}")


def pick_pages(scores, share, selector, tables, logz):
    """Bool [1 or Hq, L, pages]: the pages each row reads at this share, pinned pages included.

    One set per layer: each head's scores become its shares of mass over the pages, and the shares are summed over
    the heads. The oracle's shares are the true ones (logz is each row's true log normaliser), so its set holds the
    most mass any shared set of that size can. An estimator normalises over the whole pages the row can see.
    """
    a, b = share
    c, pinned, cand, whole = tables
    budget = mx.maximum(((c + 1) * a + b - 1) // b, pinned.sum(-1))
    picks = (budget - pinned.sum(-1))[:, None]
    if selector == "oraclehead":
        agg = mx.where(cand[None], scores, NEG)
    elif selector == "oracle":
        agg = mx.where(cand[None], mx.exp(scores - logz), 0).sum(0, keepdims=True)
    else:
        agg = mx.where(cand[None], mx.softmax(mx.where(whole[None], scores, NEG), axis=-1), -1).sum(0, keepdims=True)
    rank = mx.argsort(mx.argsort(-agg, axis=-1), axis=-1)
    return ((rank < picks[None]) & cand[None]) | pinned[None]


def swap_weights(form, q, kq, scale, causal, ia, ib):
    if form == "angle":
        qn, kn = mx.linalg.norm(q, axis=-1, keepdims=True), mx.linalg.norm(kq, axis=-1, keepdims=True)
        cos = mx.clip((q / qn) @ (kq / kn).swapaxes(-1, -2), -1 + 1e-6, 1)
        n = 2 * scale * qn.mean(axis=(1, 2)) * kn.mean(axis=(1, 2))
        return mx.softmax(mx.where(causal[None], n[:, None, None] * mx.log1p(cos), NEG), axis=-1), n
    n = int(form[5:])
    qa, qb, ka, kb = q[..., ia], q[..., ib], kq[..., ia], kq[..., ib]
    qr, kr = mx.sqrt(qa * qa + qb * qb), mx.sqrt(ka * ka + kb * kb)
    qp, kp = mx.arctan2(qb, qa), mx.arctan2(kb, ka)
    w = 0
    for m, cm in enumerate(coeffs(n)):
        w = w + cm * (
            (qr * mx.cos(m * qp)) @ (kr * mx.cos(m * kp)).swapaxes(-1, -2)
            + (qr * mx.sin(m * qp)) @ (kr * mx.sin(m * kp)).swapaxes(-1, -2)
        )
    w = mx.where(causal[None], mx.maximum(w, 0), 0)
    return w / w.sum(-1, keepdims=True), None


def attend(q, k, v, scale, rotary, layer, plan):
    """q [Hq, L, D], k and v [Hkv, L, D], after norm and rotation, in float32. Returns [Hq, L, D]."""
    Hq, L, D = q.shape
    P, rep = plan.page, Hq // k.shape[0]
    kq, vq = mx.repeat(k, rep, axis=0), mx.repeat(v, rep, axis=0)
    rows, cols = mx.arange(L)[:, None], mx.arange(L)[None, :]
    causal = cols <= rows
    late = rows >= plan.sparse_from  # [L, 1]
    masked = mx.where(causal[None], (q * scale) @ kq.swapaxes(-1, -2), NEG)
    dense = mx.softmax(masked, axis=-1)
    logz = mx.logsumexp(masked, axis=-1, keepdims=True)
    kind = plan.arm[0]
    ia, ib = pair_index(D, rotary)

    if plan.probe is not None:
        tables = page_tables(L, P)
        pinned = tables[1]
        n_late = Hq * (L - plan.sparse_from)
        rec = {"layer": layer, "mass": {}, "mass_ge_0.9": {}}
        qn, kn = mx.linalg.norm(q, axis=-1), mx.linalg.norm(kq, axis=-1)
        rec["degree_per_head"] = [round(x, 2) for x in (2 * scale * qn.mean(-1) * kn.mean(-1)).tolist()]
        ent = -(dense * mx.log(mx.maximum(dense, 1e-30))).sum(-1)
        rec["effective_keys"] = round((mx.exp(ent) * late.T).sum().item() / n_late, 2)
        for sel in SELECTORS + ("oraclehead",):
            sc = page_scores(sel, q, k, masked, scale, P, ia, ib, layer)
            for sh in SHARES:
                pm = pick_pages(sc, frac(sh), sel, tables, logz)
                got = (dense * (mx.repeat(pm, P, axis=-1) & causal[None])).sum(-1)  # [Hq, L]
                rec["mass"][f"{sel}:{sh}"] = round((got * late.T).sum().item() / n_late, 5)
                rec["mass_ge_0.9"][f"{sel}:{sh}"] = round(((got >= 0.9) * late.T).sum().item() / n_late, 5)
        got = (dense * (mx.repeat(pinned, P, axis=-1) & causal)[None]).sum(-1)
        rec["mass"]["pinned only"] = round((got * late.T).sum().item() / n_late, 5)
        plan.probe.append(rec)

    if kind == "dense" or (kind == "swap" and layer not in plan.arm[2]):
        return dense @ vq
    if kind == "swap":
        w, _ = swap_weights(plan.arm[1], q, kq, scale, causal, ia, ib)
        return mx.where(late[None], w, dense) @ vq
    _, sel, share, far = plan.arm
    tables = page_tables(L, P)
    cand = tables[2]
    sc = page_scores(sel, q, k, masked, scale, P, ia, ib, layer)
    pm = pick_pages(sc, share, sel, tables, logz)  # [1 or Hq, L, pages]
    keep = (mx.repeat(pm, P, axis=-1) | ~late[None]) & causal[None]
    plan.read.append(((keep.sum(-1) / (rows.T + 1)) * late.T).sum().item() / (keep.shape[0] * (L - plan.sparse_from)))
    if not far:
        return mx.softmax(mx.where(keep, masked, NEG), axis=-1) @ vq
    unread = cand[None] & ~pm & late[None]
    est = sc if sel == "oracle" else sc + math.log(P)
    both = mx.concatenate([mx.where(keep, masked, NEG), mx.where(unread, est, NEG)], axis=-1)
    w = mx.softmax(both, axis=-1)
    return w[..., :L] @ vq + w[..., L:] @ vq.reshape(Hq, L // P, P, -1).mean(2)


class Attn(nn.Module):
    """The checkpoint's attention layer with the softmax step handed to `attend`. Weights untouched."""

    def __init__(self, inner, ordinal, plan):
        super().__init__()
        self.inner = inner
        self._ordinal, self._plan = ordinal, plan

    def __call__(self, x, mask=None, cache=None):
        if cache is not None:
            raise RuntimeError("frozen_attn runs whole sequences: it has no cache path")
        a = self.inner
        B, L, _ = x.shape
        if B != 1:
            raise RuntimeError("frozen_attn runs one sequence at a time")
        q, gate = mx.split(a.q_proj(x).reshape(B, L, a.num_attention_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, L, -1)
        k, v = a.k_proj(x), a.v_proj(x)
        q = a.q_norm(q).transpose(0, 2, 1, 3)
        k = a.k_norm(k.reshape(B, L, a.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, a.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        q, k = a.rope(q), a.rope(k)
        out = attend(q[0].astype(F32), k[0].astype(F32), v[0].astype(F32), a.scale, a.rope.dims, self._ordinal, self._plan)
        out = out.astype(x.dtype)[None].transpose(0, 2, 1, 3).reshape(B, L, -1)
        return a.o_proj(out * mx.sigmoid(gate))


def wrap(model, plan):
    n = 0
    for layer in model.layers:
        if not layer.is_linear:
            r = layer.self_attn.rope
            if not isinstance(r, nn.RoPE) or r.traditional or r.scale != 1.0:
                raise SystemExit("this file reads mlx-lm's plain rotation (nn.RoPE, not traditional, scale 1) only")
            layer.self_attn = Attn(layer.self_attn, n, plan)
            n += 1
    return n


def log_probs(model, ids, sparse_from):
    """Next-token log-probabilities at rows sparse_from..L-2. The output head runs on those rows only: at 4096 tokens
    the logits of every row would be 4 GB in float32, and the rows before --sparse-from are never read."""
    lm = model.language_model
    if lm.sharding_group is not None:
        raise SystemExit("frozen_attn does not run a sharded model")
    h = lm.model(mx.array([ids]))[:, sparse_from:-1]
    lg = lm.model.embed_tokens.as_linear(h) if lm.args.tie_word_embeddings else lm.lm_head(h)
    lg = lg[0].astype(F32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    mx.eval(lp)
    return lp


def score(lp, ref, gold):
    top, rtop = mx.argmax(lp, axis=-1), mx.argmax(ref, axis=-1)
    return {
        "loss": round(-mx.take_along_axis(lp, gold[:, None], axis=-1).mean().item(), 5),
        "same_top_token": round((top == rtop).astype(F32).mean().item(), 5),
        "kl_from_dense": round((mx.exp(ref) * (ref - lp)).sum(-1).mean().item(), 6),
        "top_token_right": round((top == gold).astype(F32).mean().item(), 5),
    }


def run_text(model, plan, ids, arms, n_attn, emit, name, untouched=None):
    gold = mx.array(ids[plan.sparse_from + 1 :])
    plan.arm, plan.probe = ("dense",), []
    t0 = time.time()
    ref = log_probs(model, ids, plan.sparse_from)
    seconds = round(time.time() - t0, 1)
    for rec in plan.probe:
        emit({"kind": "layer", "text": name, **rec})
    plan.probe = None
    dense = {"kind": "arm", "text": name, "arm": "dense", "read": 1.0, **score(ref, ref, gold), "seconds": seconds}
    if untouched is not None:
        dense["max_abs_diff_from_mlx_lm"] = float(mx.abs(ref - untouched).max().item())
    emit(dense)
    for s in arms:
        plan.arm, plan.read = parse_arm(s, n_attn), []
        t0 = time.time()
        lp = log_probs(model, ids, plan.sparse_from)
        read = round(sum(plan.read) / len(plan.read), 5) if plan.read else 1.0
        emit({"kind": "arm", "text": name, "arm": s, "read": read, **score(lp, ref, gold), "seconds": round(time.time() - t0, 1)})
    return ref


def self_test():
    """A small random model of the same family. Checks this file's arithmetic and masks. Measures nothing."""
    from mlx_lm.models import qwen3_5

    mx.random.seed(7)
    cfg = dict(model_type="qwen3_5", hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
               num_key_value_heads=2, head_dim=16, vocab_size=97, linear_num_value_heads=4, linear_num_key_heads=2,
               linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4, max_position_embeddings=512)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(cfg))
    # Random weights give flat attention; sharpen the keys so that pages differ and selection has something to find.
    for layer in model.layers:
        if not layer.is_linear:
            layer.self_attn.k_norm.weight = layer.self_attn.k_norm.weight * 6
            layer.self_attn.q_norm.weight = layer.self_attn.q_norm.weight * 6
    mx.eval(model.parameters())
    L, P, start = 96, 8, 64
    ids = mx.random.randint(0, 97, (L,), key=mx.random.key(3)).tolist()
    untouched = log_probs(model, ids, start)
    whole = model(mx.array([ids]))[0, start:-1].astype(F32)
    head_gap = mx.abs(untouched - (whole - mx.logsumexp(whole, axis=-1, keepdims=True))).max().item()
    plan = Plan(P, start)
    n_attn = wrap(model, plan)
    out = []
    arms = preset("full", n_attn)
    ref = run_text(model, plan, ids, arms, n_attn, out.append, "self-test", untouched)
    by = {r["arm"]: r for r in out if r["kind"] == "arm"}
    fails = []

    def check(ok, what):
        if not ok:
            fails.append(what)

    check(n_attn == 2, f"attention layers found: {n_attn}")
    check(head_gap < 1e-5, f"the head on the late rows alone differs from the model's own output by {head_gap}")
    check(preset("probe", n_attn) == [], "preset probe runs an arm")
    check(by["dense"]["max_abs_diff_from_mlx_lm"] < 1e-4, f"dense differs from mlx-lm by {by['dense']['max_abs_diff_from_mlx_lm']}")
    check(by["pick:centroid:1/1"]["kl_from_dense"] < 1e-9 and by["pick:centroid:1/1"]["read"] == 1.0, "reading every page is not the dense run")
    for n in (1, 4, 32):
        for d in (0.0, 0.7, 2.9, math.pi):
            check(abs(sum(c * math.cos(m * d) for m, c in enumerate(coeffs(n))) - (1 + math.cos(d)) ** n) < 1e-9 * 2**n, f"coeffs({n}) at {d}")
    # The harmonic form of pairsN against the kernel written out pair by pair.
    q, k = mx.random.normal((2, 5, 8), key=mx.random.key(1)), mx.random.normal((2, 5, 8), key=mx.random.key(2))
    ia, ib = pair_index(8, 4)
    causal = mx.arange(5)[None, :] <= mx.arange(5)[:, None]
    w, _ = swap_weights("pairs4", q, k, 1.0, causal, ia, ib)
    d = mx.arctan2(q[..., ib], q[..., ia])[:, :, None, :] - mx.arctan2(k[..., ib], k[..., ia])[:, None, :, :]
    amp = mx.sqrt(q[..., ia] ** 2 + q[..., ib] ** 2)[:, :, None, :] * mx.sqrt(k[..., ia] ** 2 + k[..., ib] ** 2)[:, None, :, :]
    direct = mx.where(causal[None], (amp * (1 + mx.cos(d)) ** 4).sum(-1), 0)
    direct = direct / direct.sum(-1, keepdims=True)
    check(mx.abs(w - direct).max().item() < 1e-5, "pairs4 harmonics differ from the kernel written out")
    check(pair_index(8, 4)[0].tolist() == [0, 1, 4, 5] and pair_index(8, 4)[1].tolist() == [2, 3, 6, 7], "pair index")
    # Direct checks of the page arithmetic. Keys constant within a page: the far field is then exact.
    pk, pv = mx.random.normal((2, 8, 1, 8), key=mx.random.key(4)), mx.random.normal((2, 8, 1, 8), key=mx.random.key(5))
    k2, v2 = mx.repeat(pk, 4, axis=2).reshape(2, 32, 8), mx.repeat(pv, 4, axis=2).reshape(2, 32, 8)
    q2 = mx.random.normal((4, 32, 8), key=mx.random.key(6))
    tp = Plan(4, 16)
    want = attend(q2, k2, v2, 0.5, 4, 0, tp)
    for s in ("pick:centroid:1/8:far", "pick:meanvar:1/8:far", "pick:torus2:1/8:far", "pick:oracle:1/8:far"):
        tp.arm = parse_arm(s, 1)
        check(mx.abs(attend(q2, k2, v2, 0.5, 4, 0, tp) - want).max().item() < 1e-5, f"{s}: not exact on page-constant keys")
    tp.arm = parse_arm("pick:centroid:1/8", 1)
    check(mx.abs(attend(q2, k2, v2, 0.5, 4, 0, tp) - want).max().item() > 1e-3, "dropping pages changed nothing in the direct check")
    # The quest score bounds every true score of its page; torus2 is exact when a head is one pair.
    k3 = mx.random.normal((2, 32, 8), key=mx.random.key(8))
    lg = (q2 * 0.5) @ mx.repeat(k3, 2, axis=0).swapaxes(-1, -2)
    ia8, ib8 = pair_index(8, 4)
    bound = page_scores("quest", q2, k3, lg, 0.5, 4, ia8, ib8, 0)
    check((bound >= lg.reshape(4, 32, 8, 4).max(-1) - 1e-5).all().item(), "quest is not an upper bound")
    q1, k1 = mx.random.normal((1, 12, 2), key=mx.random.key(9)), mx.random.normal((1, 12, 2), key=mx.random.key(10))
    lg1 = ((q1 * 0.7) @ k1.swapaxes(-1, -2)).reshape(1, 12, 3, 4)
    ia2, ib2 = pair_index(2, 2)
    t2 = page_scores("torus2", q1, k1, None, 0.7, 4, ia2, ib2, 0)
    check(mx.abs(t2 - (lg1.mean(-1) + 0.5 * lg1.var(-1))).max().item() < 1e-5, "torus2 is not mean plus half the variance on one pair")
    mv = page_scores("meanvar", q1, k1, None, 0.7, 4, ia2, ib2, 0)
    dv = k1.reshape(1, 3, 4, 2) - k1.reshape(1, 3, 4, 2).mean(2, keepdims=True)
    cross = 0.49 * (q1[..., 0] * q1[..., 1])[..., None] * (dv[..., 0] * dv[..., 1]).mean(-1)[:, None, :]
    check(mx.abs(t2 - mv - cross).max().item() < 1e-5, "torus2 minus meanvar is not the pair's cross moment")
    # The oracle's shared set against every set of its size, written out: last row, 2 picks among pages 1..5.
    import itertools

    q4, k4 = 3 * mx.random.normal((4, 32, 8), key=mx.random.key(11)), mx.random.normal((2, 32, 8), key=mx.random.key(12))
    m4 = mx.where(mx.arange(32)[None, :] <= mx.arange(32)[:, None], (q4 * 0.5) @ mx.repeat(k4, 2, axis=0).swapaxes(-1, -2), NEG)
    z4 = mx.logsumexp(m4, axis=-1, keepdims=True)
    mass = mx.exp(page_scores("oracle", q4, k4, m4, 0.5, 4, ia8, ib8, 0) - z4)[:, 31, :].sum(0).tolist()
    got = pick_pages(page_scores("oracle", q4, k4, m4, 0.5, 4, ia8, ib8, 0), (5, 8), "oracle", page_tables(32, 4), z4)[0, 31].tolist()
    check(sorted(i for i, x in enumerate(got) if x) [:1] == [0] and sum(got) == 5 and got[6] and got[7], f"oracle row: {got}")
    best = max(mass[i] + mass[j] for i, j in itertools.combinations(range(1, 6), 2))
    check(abs(sum(mass[i] for i in range(1, 6) if got[i]) - best) < 1e-6, "the oracle's shared set is not the set with the most mass")
    # No selector may be moved by a page its row cannot see whole (its own page or a later one).
    t4 = page_tables(32, 4)
    noise = mx.where(t4[3][None], 0, 5 * mx.random.normal((4, 32, 8), key=mx.random.key(13)))
    for sel in ("centroid", "quest", "meanvar", "torus2", "oracle", "oraclehead"):
        sc4 = page_scores(sel, q4, k4, m4, 0.5, 4, ia8, ib8, 0)
        same = pick_pages(sc4, (5, 8), sel, t4, z4) == pick_pages(sc4 + noise, (5, 8), sel, t4, z4)
        check(same.all().item(), f"{sel}: a page the row cannot see whole moved its picks")
    # The oracle holds at least the mass of every other shared page set, and the per-head oracle at least the oracle's.
    for rec in (r for r in out if r["kind"] == "layer"):
        for sh in SHARES:
            top = rec["mass"][f"oracle:{sh}"]
            for sel in SELECTORS[1:]:
                check(rec["mass"][f"{sel}:{sh}"] <= top + 1e-5, f"layer {rec['layer']} {sel}:{sh} holds more mass than the oracle")
            check(rec["mass"][f"oraclehead:{sh}"] >= top - 1e-5, f"layer {rec['layer']} per-head oracle below the shared oracle at {sh}")
        check(rec["mass"]["oracle:1/2"] >= rec["mass"]["oracle:1/16"] - 1e-6, "oracle mass falls as the share grows")
    for s in arms:
        a, b = (frac(s.split(":")[2]) if s.startswith("pick") else (1, 1))
        check(by[s]["read"] <= 1.0 and (not s.startswith("pick") or by[s]["read"] >= a / b - 1e-6), f"{s}: read share {by[s]['read']}")
        check(by[s]["loss"] == by[s]["loss"], f"{s}: loss is not a number")
    check(by["pick:random:1/8"]["kl_from_dense"] > 0, "a random eighth of the pages changed nothing: the mask is not applied")
    check(by["swap:pairs4:all"]["kl_from_dense"] > 0 and by["swap:angle:all"]["kl_from_dense"] > 0, "a swap changed nothing")
    # No arm may read the future: a changed last token must leave every earlier row as it was.
    other = ids[:-1] + [(ids[-1] + 1) % 97]
    for s in ("dense", "pick:torus2:1/8:far", "pick:oracle:1/4", "pick:quest:1/8", "swap:pairs4:all", "swap:angle:all"):
        plan.arm, plan.read = parse_arm(s, n_attn), []
        x, y = (model(mx.array([i]))[0, :-1].astype(F32) for i in (ids, other))
        check(mx.abs(x - y).max().item() < 1e-5, f"{s}: an earlier row moved when the last token changed")
    # Rows before --sparse-from are the dense model's under every arm.
    plan.arm = ("dense",)
    early = model(mx.array([ids]))[0, :start].astype(F32)
    for s in ("pick:random:1/8", "pick:centroid:1/8:far", "swap:pairs4:all"):
        plan.arm = parse_arm(s, n_attn)
        check(mx.abs(early - model(mx.array([ids]))[0, :start].astype(F32)).max().item() < 1e-5, f"{s}: rows before --sparse-from changed")
    del ref
    if fails:
        print("\n".join("FAIL " + f for f in fails))
        raise SystemExit(1)
    print(f"self-test passed: {len(arms)} arms, {n_attn} attention layers, {len(out)} records (a random model: no result)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--page", type=int, default=16)
    ap.add_argument("--sparse-from", type=int, help="first row computed under the arm (default: the last quarter)")
    ap.add_argument("--offset", type=int, default=0, help="first token of each text to use")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--arms", help="comma-free list: arms separated by spaces, in place of the preset")
    ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    ap.add_argument("--out")
    ap.add_argument("texts", nargs="*")
    a = ap.parse_args()
    mx.set_default_device(mx.cpu if a.device == "cpu" else mx.gpu)
    if a.self_test:
        return self_test()
    if not a.model or not a.texts:
        raise SystemExit("want --model DIR and at least one text file (or --self-test)")
    if a.tokens % a.page:
        raise SystemExit(f"--tokens {a.tokens} is not a whole number of pages of {a.page}")
    start = a.sparse_from if a.sparse_from is not None else a.tokens - a.tokens // 4
    if not 3 * a.page <= start < a.tokens - 1:
        raise SystemExit(f"--sparse-from {start}: want at least three pages before it and a row after it")
    from mlx_lm import load
    import mlx_lm

    model, tok = load(a.model)
    sink = open(a.out, "a", encoding="utf-8") if a.out else None

    def emit(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        if sink:
            sink.write(line + "\n")
            sink.flush()

    runs = []
    for path in a.texts:
        raw = open(path, "rb").read(4_000_000)
        ids = tok.encode(raw.decode("utf-8", errors="strict"))[a.offset : a.offset + a.tokens]
        if len(ids) < a.tokens:
            raise SystemExit(f"{path}: {len(ids)} tokens from offset {a.offset}, want {a.tokens}")
        runs.append((path, hashlib.sha256(raw).hexdigest(), ids, log_probs(model, ids, start)))
    plan = Plan(a.page, start)
    n_attn = wrap(model, plan)
    arms = a.arms.split() if a.arms else preset(a.preset, n_attn)
    for s in arms:
        parse_arm(s, n_attn)
    att = next(l.self_attn.inner for l in model.layers if not l.is_linear)
    emit({"kind": "run", "model": a.model, "mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "device": a.device,
          "tokens": a.tokens, "page": a.page, "sparse_from": start, "attention_layers": n_attn,
          "query_heads": att.num_attention_heads, "kv_heads": att.num_key_value_heads, "head_dim": att.head_dim,
          "rotary_dims": att.rope.dims, "rotary_base": att.rope.base, "scale": att.scale, "arms": arms})
    for path, digest, ids, untouched in runs:
        emit({"kind": "text", "text": path.split("/")[-1], "sha256_of_bytes_read": digest, "offset": a.offset})
        run_text(model, plan, ids, arms, n_attn, emit, path.split("/")[-1], untouched)


if __name__ == "__main__":
    main()
