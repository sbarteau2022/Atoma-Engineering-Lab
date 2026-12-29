"""mlx-lm's decode step with a part left out (PR-OUT-M1). Provenance: written in this repository, 2026-12-26.
OM_OUT names it, as in scripts/bench/step_out.patch, which does the same to ours: `states` computes each new recurrent
state and drops it, `recurrence` and `attention` pass their input on, `matrices` leaves out every matrix product, `bare` all three.
`unwired` keeps the whole step and has MLX hold no memory resident, as ours does. A prompt's pieces stay whole.
Usage: OM_OUT=<arm> python3 step_out_mlxlm.py <checkpoint folder> <prompts>   (then as rows_share_inproc.py)"""
import os
import runpy
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import generate
from mlx_lm.models import qwen3_5

ARM = os.environ.get("OM_OUT", "served")
if ARM not in ("served", "unwired", "states", "recurrence", "attention", "matrices", "bare"):
    raise SystemExit(f"refused: OM_OUT={ARM}")
decode = [False]


def leave_out(owner, name, parts, instead):
    whole = getattr(owner, name)

    def call(*a, **k):
        return instead(whole, *a, **k) if decode[0] and ARM in parts else whole(*a, **k)

    setattr(owner, name, call)


def no_product(whole, self, x):
    return mx.zeros((*x.shape[:-1], self.weight.shape[0]), x.dtype)


def no_recurrence(whole, q, k, v, a, b, A_log, dt_bias, state, *rest, **k_rest):
    return v, state


def no_new_state(whole, q, k, v, a, b, A_log, dt_bias, state, *rest, **k_rest):
    return whole(q, k, v, a, b, A_log, dt_bias, state, *rest, **k_rest)[0], state


leave_out(nn.QuantizedLinear, "__call__", ("matrices", "bare"), no_product)
leave_out(nn.QuantizedEmbedding, "as_linear", ("matrices", "bare"), no_product)
# The new keys and values are still made and kept, as ours are.
leave_out(mx.fast, "scaled_dot_product_attention", ("attention", "bare"),
          lambda whole, q, k, v, *a, **kw: mx.depends(q, [k, v]))
leave_out(qwen3_5, "gated_delta_update", ("recurrence", "bare"), no_recurrence)
leave_out(qwen3_5, "gated_delta_update", ("states",), no_new_state)
model_call = qwen3_5.TextModel.__call__


def step(self, inputs, *a, **k):
    decode[0] = inputs.shape[1] == 1
    return model_call(self, inputs, *a, **k)


qwen3_5.TextModel.__call__ = step
if ARM == "unwired":
    generate.maybe_set_recommended_wired_limit = lambda: None
print(f"OM_OUT arm={ARM}", file=sys.stderr, flush=True)
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows_share_inproc.py"), run_name="__main__")
