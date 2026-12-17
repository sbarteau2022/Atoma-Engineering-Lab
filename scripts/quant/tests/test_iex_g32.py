"""Checks and planted faults of PR-IEX-1's ground (reference.py iex-g32), on the original checkpoint.

Provenance: written in this repository (2026-12-16) for PR-IEX-1 step 3. Consumer: its review.

Usage: <python with mlx> -I -B test_iex_g32.py <original checkpoint dir> <PR-MLX-3 case file> <development file>

The weights are compared with the file's own bytes, read here without MLX. No row of any text is computed.
"""
import contextlib
import importlib.util
import json
import os
import struct
import sys
import tempfile

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "..", "..", "sandbox", "mlx-executor", "parity", "reference.py")
spec = importlib.util.spec_from_file_location("reference", REF)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

CKPT, JUDGED, DEV = sys.argv[1:4]
NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight", "language_model.norm.weight",
         ".q_norm.weight", ".k_norm.weight")
bad = 0


def say(ok, what):
    global bad
    bad += not ok
    print(("ok    " if ok else "FAIL  ") + what, flush=True)


def refuses(what, says, call):
    try:
        call()
    except (SystemExit, ValueError) as e:
        return say(says in str(e), "refused, %s: %s" % (what, str(e).split("\n")[0][:150]))
    say(False, "NOT refused: " + what)


@contextlib.contextmanager
def weights_changed(change):
    real = ref.iex_weights

    def changed(ckpt):
        w, passed = real(ckpt)
        change(w)
        return w, passed

    ref.iex_weights = changed
    try:
        yield
    finally:
        ref.iex_weights = real


def stored(path):
    """name -> float32 array, from the file's bytes. bf16 is the upper half of a float32."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, t in head.items():
        if not name.startswith("model.language_model."):
            continue
        raw = data[t["data_offsets"][0] : t["data_offsets"][1]]
        if t["dtype"] == "BF16":
            v = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif t["dtype"] == "F32":
            v = raw.view("<f4")
        else:
            raise SystemExit("tensor %s has type %s" % (name, t["dtype"]))
        out[name] = np.array(v).reshape(t["shape"])
    return out


files = [f for f in os.listdir(CKPT) if f.endswith(".safetensors")]
assert len(files) == 1, files
want = stored(os.path.join(CKPT, files[0]))


def compare(model):
    """(tensors, tensors that are not the stored values, norm tensors, norm values)"""
    have = dict(tree_flatten(model.parameters()))
    wrong, norms, values = [], 0, 0
    for name, v in want.items():
        if name.endswith("conv1d.weight"):
            v = np.moveaxis(v, 2, 1)
        if name.endswith(NORMS):
            norms, values = norms + 1, values + v.size
            v = v + np.float32(1)
        got = np.array(have.pop("language_model.model." + name[len("model.language_model."):]))
        if got.dtype != np.float32 or not np.array_equal(got, v):
            wrong.append(name)
    assert not have, sorted(have)[:3]
    return len(want), wrong, norms, values


model, used, passed = ref.iex_model(CKPT)
n, wrong, norms, values = compare(model)
say(not wrong and used == n, "all %d tensors are the file's values in float32, 1 added to %d norms (%d values); %d passed over"
    % (n, norms, values, passed))

# The fault the frozen block warns of: the 1 added in bf16, as mlx_lm.load does.
def in_bf16(w):
    for k in w:
        if k.endswith(NORMS):
            w[k] = (w[k].astype(mx.bfloat16) + 1.0).astype(mx.float32) - 1.0

with weights_changed(in_bf16):
    _, wrong, _, _ = compare(ref.iex_model(CKPT)[0])
say(0 < len(wrong) <= norms and all(w.endswith(NORMS) for w in wrong), "caught: the 1 added in bf16 changes %d of %d norms" % (len(wrong), norms))

def one_value(w):
    k = "model.language_model.layers.3.mlp.up_proj.weight"
    a = np.array(w[k])
    a[5, 7] = np.nextafter(a[5, 7], np.float32(9))
    w[k] = mx.array(a)

with weights_changed(one_value):
    _, wrong, _, _ = compare(ref.iex_model(CKPT)[0])
say(wrong == ["model.language_model.layers.3.mlp.up_proj.weight"], "caught: one value one step away")

Q = "model.language_model.layers.3.self_attn.q_norm.weight"
with weights_changed(lambda w: w.pop(Q)):
    refuses("a tensor of the model is missing", "q_norm", lambda: ref.iex_model(CKPT))
with weights_changed(lambda w: w.update({Q + "2": w[Q]})):
    refuses("a tensor the model has no place for", "q_norm.weight2", lambda: ref.iex_model(CKPT))
with weights_changed(lambda w: w.update({Q: w[Q][:8]})):
    refuses("a tensor of another shape", "q_norm", lambda: ref.iex_model(CKPT))

with tempfile.TemporaryDirectory() as d:
    t = mx.zeros((2,), dtype=mx.bfloat16)
    mx.save_safetensors(d + "/a.safetensors", {Q: t, "model.visual.x": t, "mtp.norm.weight": t})
    w, passed = ref.iex_weights(d)
    say(list(w) == [Q] and w[Q].dtype == mx.float32 and passed == 2, "the vision tower and the MTP head are passed over")
    mx.save_safetensors(d + "/a.safetensors", {Q: t, "model.audio.x": t})
    refuses("a tensor neither used nor ignored", "model.audio.x", lambda: ref.iex_weights(d))

    text = open(DEV).read()
    judged = open(JUDGED).read().split("\n")
    i = judged.index("case held-a")
    for what, body, says in (
        ("a judged case's ids under another name", "PR-VERIFY-M-1 development cases\ncase x\n%s\nend\n" % judged[i + 1], "judged case"),
        ("a judged case's name", text.replace("case dev-13\n", "case held-a\n"), "judged case"),
        ("a file that is no development file", text.replace("PR-VERIFY-M-1 development cases", "texts", 1), "development texts"),
        ("a count that is not the ids'", text.replace("ids 13 ", "ids 12 ", 1), "does not hold the ids"),
    ):
        open(d + "/t.txt", "w").write(body)
        refuses(what, says, lambda: ref.iex_cases(JUDGED, d + "/t.txt"))
    kind, cases, _ = ref.iex_cases(JUDGED, DEV)
    say(kind == "development" and len(cases) > 0, "the development file is taken (%d texts)" % len(cases))

    def run(ckpt, out):
        sys.argv = ["reference.py", "iex-g32", ckpt, JUDGED, DEV, out]
        ref.iex_g32()

    real = ref.IEX_DIGEST
    ref.IEX_DIGEST = "0" * 64
    refuses("another checkpoint than the original", "not the original checkpoint", lambda: run(CKPT, d))
    ref.IEX_DIGEST = real
    open(d + "/G32.txt", "w").close()
    refuses("a directory that holds a run", "holds a run", lambda: run(CKPT, d))

row = np.zeros(9, np.float32)
row[[3, 6]] = 2
say(ref.iex_lowest_argmax(mx.array(row)) == 3, "a tie goes to the lowest id")
row[1] = np.nan
refuses("a row that is not finite", "not finite", lambda: ref.iex_lowest_argmax(mx.array(row)))
print("test_iex_g32: %s" % ("%d FAILED" % bad if bad else "all as expected"))
sys.exit(bool(bad))
