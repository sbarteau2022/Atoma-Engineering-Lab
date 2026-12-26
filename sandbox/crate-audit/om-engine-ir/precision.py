"""Precision of the attention cache against that of the recurrent state (E1 of evidence/crate-audit/om-engine-ir/PREREG.txt).

Provenance: written in this repository, 2026-12-24.

    python3 -B precision.py <Qwen3.5-0.8B folder> <folder with the unpacked sessions of evidence/mem/corpus-c3>

Needs transformers 5.27.1 and torch 2.16.0; runs on a CPU.
"""
import json
import pathlib
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ((32, 32), (4, 32), (32, 4), (32, 8), (8, 8), (4, 8), (4, 4))
START, READ, FED, GROUP = 2000, 1024, 512, 64


def rounded(x, bits):
    """`x` after affine rounding in groups of 64 along its last axis, with a 16-bit scale and offset."""
    if bits == 32:
        return x
    g = x.reshape(*x.shape[:-1], -1, GROUP)
    low = g.amin(-1, keepdim=True)
    scale = ((g.amax(-1, keepdim=True) - low) / (2**bits - 1)).to(torch.bfloat16).float().clamp_min(1e-30)
    low = low.to(torch.bfloat16).float()
    return (torch.round((g - low) / scale).clamp(0, 2**bits - 1) * scale + low).reshape(x.shape)


def texts(folder, tokenizer):
    rows = []
    for n in range(1, 97, 12):
        last = sorted(pathlib.Path(folder, f"sessions/s{n:03d}/run/transcript").glob("*-request.json"))[-1]
        asked = json.loads(last.read_bytes())
        for m in asked["messages"]:
            for call in m.get("tool_calls") or []:
                try:
                    given = json.loads(call["function"]["arguments"])
                except ValueError:
                    given = None
                call["function"]["arguments"] = given if isinstance(given, dict) else {"text": call["function"]["arguments"]}
        text = tokenizer.apply_chat_template(asked["messages"], tools=asked["tools"], tokenize=False)
        ids = tokenizer(text)["input_ids"][START : START + READ + FED]
        assert len(ids) == READ + FED, (n, len(ids))
        rows.append(ids)
    return torch.tensor(rows)


def layers(cache):
    for layer in cache.layers:
        state = getattr(layer, "recurrent_states", None)
        yield layer, state[0] if state and state[0] is not None else None


def run(model, ids, kv_bits, state_bits, against):
    """The logits of every fed token, or their distance from `against`."""
    out, kept, state_kinds = [], [], 0
    seen = model(ids[:, :READ], use_cache=True, logits_to_keep=1)
    cache = seen.past_key_values
    for at in range(READ, READ + FED + 1):
        state_kinds = 0
        for layer, state in layers(cache):
            if state is not None:
                state_kinds += 1
                state.copy_(rounded(state, state_bits))
            else:
                new = 0 if at == READ else -1
                for held in (layer.keys, layer.values):
                    held[:, :, new:] = rounded(held[:, :, new:], kv_bits)
        if at == READ + FED:
            break
        p = torch.log_softmax(model(ids[:, at : at + 1], past_key_values=cache, use_cache=True).logits[:, -1].float(), -1)
        if against is None:
            kept.append(p)
        else:
            ref = against[at - READ]
            nats = (ref.exp() * (ref - p)).sum(-1)
            out.append((nats, (ref.argmax(-1) == p.argmax(-1)).float()))
    assert state_kinds == 18, state_kinds
    return kept if against is None else tuple(torch.stack(x, 1) for x in zip(*out))


def size(kv_bits, state_bits, tokens=4096):
    """Bytes of one sequence: 6 cache layers of 2 heads of 256, 18 states of 16 x 128 x 128; 32 is today's form."""
    kv, state = 6 * 2 * 2 * 256 * tokens, 18 * 16 * 128 * 128
    each = {4: 0.5 + 4 / GROUP, 8: 1 + 4 / GROUP}
    return kv * each.get(kv_bits, 2) + state * each.get(state_bits, 4)


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(sys.argv[1])
    model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32).eval()
    ids = texts(sys.argv[2], tokenizer)
    ref = run(model, ids, 32, 32, None)
    print("cache state  nats/token  worst text  last 64  same top token  share of today's bytes  seconds", flush=True)
    for kv, state in ARMS:
        t = time.time()
        nats, same = run(model, ids, kv, state, ref)
        print(f"{kv:5} {state:5}  {nats.mean():.6f}    {nats.mean(1).max():.6f}    {nats[:, -64:].mean():.6f}  "
              f"{same.mean():.4f}          {size(kv, state) / size(32, 32):.3f}                  {time.time() - t:.0f}", flush=True)


if __name__ == "__main__":
    main()
