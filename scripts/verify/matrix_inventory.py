#!/usr/bin/env python3
"""Provenance: written in this repository for the matrix audit of 2026-12-28 (evidence/metal4/matrix-audit/AUDIT.txt).

Counts, from a Qwen3.5 checkpoint's config.json alone, every matrix product of one decode pass as
rt_mlx_model_executor.cpp's build_rows launches them (one linear_rows call a matrix), the weights each reads, and
what the attention of one stream reads at a context length. No timing, no model run.

Usage: python3 -I scripts/verify/matrix_inventory.py CONFIG_JSON [CTX ...]
"""
import hashlib
import json
import sys


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    raw = open(sys.argv[1], "rb").read()
    cfg = json.loads(raw)
    t = cfg.get("text_config", cfg)
    q = cfg["quantization"]
    if q["group_size"] != 64 or q["mode"] != "affine":
        print(f"not the served form: quantization={q}", file=sys.stderr)
        return 1
    h, inter, vocab = t["hidden_size"], t["intermediate_size"], t["vocab_size"]
    hq, hkv, d = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    key = t["linear_num_key_heads"] * t["linear_key_head_dim"]
    val = t["linear_num_value_heads"] * t["linear_value_head_dim"]
    gate = 2 if t["attn_output_gate"] else 1
    mlp = [("ff_gate_proj", inter, h), ("ff_up_proj", inter, h), ("ff_down_proj", h, inter)]
    kinds = {
        "full_attention": [("q_proj", hq * d * gate, h), ("k_proj", hkv * d, h), ("v_proj", hkv * d, h),
                           ("o_proj", h, hq * d)] + mlp,
        "linear_attention": [("in_proj_qkv", 2 * key + val, h), ("in_proj_z", val, h),
                             ("in_proj_b", t["linear_num_value_heads"], h),
                             ("in_proj_a", t["linear_num_value_heads"], h), ("out_proj", h, val)] + mlp,
    }
    layers = t["layer_types"]
    bits = q["bits"]

    def nbytes(elements: int, cols: int) -> int:
        # packed weights, and a bf16 scale and bias for each group of 64 columns
        return elements * bits // 8 + (elements // cols) * (cols // 64) * 4

    print(f"config sha256 {hashlib.sha256(raw).hexdigest()}  bits {bits}  layers {len(layers)}")
    launches = elements = total = 0
    for kind, mats in kinds.items():
        n = layers.count(kind)
        e = sum(o * c for _, o, c in mats)
        b = sum(nbytes(o * c, c) for _, o, c in mats)
        print(f"{kind}: {n} layers, {len(mats)} products a layer, {e:,} weights, {b / 2**20:.1f} MiB a layer")
        for name, o, c in mats:
            print(f"    {name:12s} [{o:6d}, {c:5d}]  {nbytes(o * c, c) / 2**20:7.2f} MiB")
        launches += n * len(mats)
        elements += n * e
        total += n * b
    head_b = nbytes(vocab * h, h)
    print(f"head [{vocab}, {h}]: {vocab * h:,} weights, {head_b / 2**20:.1f} MiB")
    launches, elements, total = launches + 1, elements + vocab * h, total + head_b
    print(f"one pass: {launches} products, {elements:,} multiply-adds a row, {total / 2**20:.1f} MiB of weights read "
          f"once for all rows (head {100 * head_b / total:.0f} %)")
    grouped = layers.count("full_attention") * 2 + len(layers) + layers.count("linear_attention") * 3
    print(f"grouped (q,k,v) (gate,up) (qkv,z,b,a): {launches - grouped} products, {grouped} fewer")
    attn = layers.count("full_attention")
    rows = hq // hkv
    print(f"attention: {attn} layers, {hq} query heads over {hkv} K/V heads, {rows} query rows a K/V head, D {d}")
    for ctx in (int(a) for a in sys.argv[2:]):
        kv = attn * ctx * hkv * d * 2 * 2
        mac = attn * hq * ctx * d * 2
        print(f"    ctx {ctx:6d}: K/V read {kv / 2**20:7.2f} MiB a stream ({100 * kv / total:.1f} % of the weights), "
              f"{mac:,} multiply-adds ({100 * mac / elements:.2f} % of the products')")
    print(f"a 16-row tile at one new token holds {rows} real rows of 16 ({100 * (16 - rows) / 16:.0f} % padding)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
