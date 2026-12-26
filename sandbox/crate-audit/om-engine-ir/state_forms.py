"""Forms of the recurrent state smaller than float32: FP8, 16 bits, unbiased rounding, and rounding once instead of at
every token (E5 of evidence/metal4/state-forms/PREREG.txt).

Provenance: written in this repository, 2026-12-26. The model, texts, cache handling and distance are precision.py's (E1).

    python3 -B state_forms.py <Qwen3.5-0.8B folder> <folder with the unpacked sessions of evidence/mem/corpus-c3> [arm ...]

Needs transformers 5.27.1 and torch 2.16.0; runs on a CPU.
"""
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

import precision

BLOCK = 32
FP8 = {"e4m3": (3, -6, 8, 448.0), "e5m2": (2, -14, 15, 57344.0)}  # mantissa bits, least and greatest exponent, greatest value


def to_int(x, dither):
    return torch.floor(x + torch.rand_like(x)) if dither else torch.round(x)


def fp8(x, form, dither=False):
    """`x` in an OCP FP8 form, each 32 values along the last axis under one power-of-two scale (the MX block form)."""
    mantissa, least, greatest, top = FP8[form]
    g = x.reshape(*x.shape[:-1], -1, BLOCK)
    high = g.abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.floor(torch.log2(high.clamp_min(1e-30))) - greatest)
    v = g / scale
    step = torch.exp2(torch.floor(torch.log2(v.abs().clamp_min(1e-30))).clamp_min(least) - mantissa)
    return ((to_int(v / step, dither) * step).clamp(-top, top) * scale).reshape(x.shape)


def affine8(x, dither=False):
    """precision.rounded at 8 bits, with unbiased rounding when `dither`."""
    if not dither:
        return precision.rounded(x, 8)
    g = x.reshape(*x.shape[:-1], -1, precision.GROUP)
    low = g.amin(-1, keepdim=True)
    scale = ((g.amax(-1, keepdim=True) - low) / 255).to(torch.bfloat16).float().clamp_min(1e-30)
    low = low.to(torch.bfloat16).float()
    return (to_int((g - low) / scale, True).clamp(0, 255) * scale + low).reshape(x.shape)


def once(form):
    """Rounded when the prompt has been read, then carried as computed: a saved state that is taken up again."""
    return lambda x, first: form(x) if first else x


ARMS = {
    "affine8": lambda x, first: affine8(x),
    "e4m3": lambda x, first: fp8(x, "e4m3"),
    "e5m2": lambda x, first: fp8(x, "e5m2"),
    "affine8-unbiased": lambda x, first: affine8(x, True),
    "e4m3-unbiased": lambda x, first: fp8(x, "e4m3", True),
    "bf16": lambda x, first: x.to(torch.bfloat16).float(),
    "f16": lambda x, first: x.to(torch.float16).float(),
    "affine8-once": once(affine8),
    "e4m3-once": once(lambda x: fp8(x, "e4m3")),
}


WINDOW = 16
WINDOWED = {
    # name: (the form, whether the recurrence itself is carried in float32 beside the rounded copy)
    "affine8-w16": (affine8, False),
    "e4m3-w16": (lambda x: fp8(x, "e4m3"), False),
    "affine8-read": (affine8, True),
    "e4m3-read": (lambda x: fp8(x, "e4m3"), True),
    "affine4-read": (lambda x: precision.rounded(x, 4), True),
}


class Carried:
    """The float32 states beside the rounded copies: each step's update is applied to both, the output is the copy's."""

    def __init__(self):
        self.step, self.states, self.at = qwen.torch_recurrent_gated_delta_rule, [], 0

    def __call__(self, query, key, value, g, beta, initial_state=None, **more):
        if self.states:
            _, self.states[self.at] = self.step(query, key, value, g=g, beta=beta, initial_state=self.states[self.at], **more)
            self.at = (self.at + 1) % len(self.states)
        return self.step(query, key, value, g=g, beta=beta, initial_state=initial_state, **more)


def run_windowed(model, ids, name, against):
    form, carry = WINDOWED[name]
    carried = Carried()

    def rounded(state, layer, step):
        if step % WINDOW:
            return state
        if not carry:
            return form(state)
        if step == 0:
            carried.states.append(state.clone())
        return form(carried.states[layer])

    qwen.torch_recurrent_gated_delta_rule = carried
    try:
        return run(model, ids, None, against, rounded)
    finally:
        qwen.torch_recurrent_gated_delta_rule = carried.step


def run(model, ids, form, against, windowed=None):
    out, kept = [], []
    cache = model(ids[:, : precision.READ], use_cache=True, logits_to_keep=1).past_key_values
    for at in range(precision.READ, precision.READ + precision.FED):
        states = 0
        for _, state in precision.layers(cache):
            if state is not None:
                states += 1
                if windowed is not None:
                    state.copy_(windowed(state, states - 1, at - precision.READ))
                elif form is not None:
                    state.copy_(form(state, at == precision.READ))
        assert states == 18, states
        p = torch.log_softmax(model(ids[:, at : at + 1], past_key_values=cache, use_cache=True).logits[:, -1].float(), -1)
        if against is None:
            kept.append(p)
        else:
            ref = against[at - precision.READ]
            out.append(((ref.exp() * (ref - p)).sum(-1), (ref.argmax(-1) == p.argmax(-1)).float()))
    return kept if against is None else tuple(torch.stack(x, 1) for x in zip(*out))


def self_check():
    """Every finite E4M3 value is its own rounding under a block whose greatest value is 256 to 448."""
    values = [m / 8 * 2.0**-6 for m in range(8)] + [(1 + m / 8) * 2.0**e for e in range(-6, 9) for m in range(8)]
    values = torch.tensor([v for v in values if v <= 448])
    blocks = torch.stack([torch.cat([torch.tensor([256.0]), values[i : i + 1].expand(31)]) for i in range(len(values))])
    assert torch.equal(fp8(blocks, "e4m3"), blocks) and torch.equal(fp8(-blocks, "e4m3"), -blocks)
    drawn = affine8(torch.linspace(0, 1, 64).expand(4000, 64), True).mean(0)
    assert (drawn - torch.linspace(0, 1, 64)).abs().max() < 5e-4


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    self_check()
    tokenizer = AutoTokenizer.from_pretrained(sys.argv[1])
    model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32).eval()
    ids = precision.texts(sys.argv[2], tokenizer)
    ref = run(model, ids, None, None)
    print("state form          nats/token  worst text  first 64  last 64   same top token  seconds", flush=True)
    for name in sys.argv[3:] or [*ARMS, *WINDOWED]:
        t = time.time()
        nats, same = run_windowed(model, ids, name, ref) if name in WINDOWED else run(model, ids, ARMS[name], ref)
        print(f"{name:18}  {nats.mean():.6f}    {nats.mean(1).max():.6f}    {nats[:, :64].mean():.6f}  "
              f"{nats[:, -64:].mean():.6f}  {same.mean():.4f}          {time.time() - t:.0f}", flush=True)


if __name__ == "__main__":
    main()
