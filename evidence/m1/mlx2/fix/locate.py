"""Where does the uniform logit offset of PR-MLX-2 (8bit, new-a, position 16) enter? Decides nothing.

Provenance: written after the run's verdict, for the search for a cause the owner asked for. It
reads the raw rows of the run and the checkpoint; it runs mlx-lm (the reference, outside the model
boundary) and no engine of ours. Consumer: locate.txt beside it.

The head is one linear map, logits = W h, with W the tied embedding and h the final-norm output
(1,024 values). The executor and mlx-lm call the same primitive for it (mx::quantized_matmul), so
anything that differs between two computations' logits beyond the head's own rounding is a
difference in h. W has 248,320 rows and full column rank, so h is recovered from a row of logits
by least squares. The method is checked first on mlx-lm's own token-by-token arm, whose h this
script also computes directly.

Usage: python -I -B locate.py <checkpoint dir> <cases file> <run root> <read> <label>
"""
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

CASE, ROWS, VOCAB = "new-a", 33, 248320


def rows(path):
    a = np.fromfile(path, dtype="<f4")
    if a.size != ROWS * VOCAB:
        raise SystemExit(f"refused: {path} holds {a.size} values")
    return a.reshape(ROWS, VOCAB)


def case_ids(path):
    lines = open(path).read().split("\n")
    i = lines.index("case " + CASE)
    w = lines[i + 1].split()
    if w[0] != "ids" or int(w[1]) != len(w) - 2:
        raise SystemExit("refused: the case file's ids line is not as the judge's head states")
    return [int(x) for x in w[2:]]


def fed32(path):
    lines = open(path).read().split("\n")
    i = lines.index("case " + CASE)
    w = lines[i + 1].split()
    if w[0] != "fed32" or len(w) != 33:
        raise SystemExit("refused: no fed32 line of 32 ids")
    return [int(x) for x in w[1:]]


def main(ckpt, cases_path, root, read, label):
    base = f"{root}/{read}/{label}"
    ours = rows(f"{base}/A/{label}-{CASE}.OURS.f32")
    s_row = rows(f"{base}/ref/{label}-{CASE}.S.f32")
    o_row = rows(f"{base}/ref/{label}-{CASE}.O.f32")
    r_row = rows(f"{base}/ref/{label}-{CASE}.R32.f32")
    ids, fed = case_ids(cases_path), fed32(f"{base}/A/{label}-ours.txt")

    model, _ = load(ckpt)
    lm = model.language_model
    emb = lm.model.embed_tokens
    cache = make_prompt_cache(model)
    hs, ls = [], []
    for j, t in enumerate(ids + fed):
        h = lm.model(mx.array([[t]]), cache)
        if j >= len(ids) - 1:
            lg = emb.as_linear(h)
            hv, lv = h[0, -1, :].astype(mx.float32), lg[0, -1, :].astype(mx.float32)
            mx.eval(hv, lv)
            hs.append(np.array(hv)); ls.append(np.array(lv))
        else:
            mx.eval(h)
    h_s, l_s = np.stack(hs).astype(np.float64), np.stack(ls)
    print(f"read {read} label {label} case {CASE}")
    print(f"0. This script's token-by-token logits equal the run's S rows bit for bit: {bool(np.array_equal(l_s, s_row))}"
          f" (dtype of h in mlx-lm: {h.dtype})")

    w = mx.dequantize(emb.weight, emb.scales.astype(mx.float32), emb.biases.astype(mx.float32),
                      emb.group_size, emb.bits)
    mx.eval(w)
    W = np.array(w)                              # [vocab, 1024] float32
    wbar = W.astype(np.float64).mean(axis=0)     # the direction whose image is a constant on every logit
    G = np.zeros((W.shape[1], W.shape[1]))
    for a in range(0, VOCAB, 16384):
        c = W[a:a + 16384].astype(np.float64)
        G += c.T @ c
    sv = np.sqrt(np.linalg.eigvalsh(G))
    print(f"1. W: {W.shape}, singular values {sv[0]:.3f} to {sv[-1]:.3f}; |mean row| {np.linalg.norm(wbar):.5f}")

    def recover(row):
        b = np.zeros(W.shape[1])
        y = row.astype(np.float64)
        for a in range(0, VOCAB, 16384):
            b += W[a:a + 16384].astype(np.float64).T @ y[a:a + 16384]
        return np.linalg.solve(G, b)

    def ulp(x):                                   # spacing of bfloat16 (8 significant bits) at |x|
        return 2.0 ** (np.floor(np.log2(np.maximum(np.abs(x), 1e-30))) - 7)

    print("2. Method check on mlx-lm's own arm: h recovered from the S logits against the h it computed")
    for p in (13, 16, 19):
        e = recover(s_row[p]) - h_s[p]
        print(f"   pos {p}: largest |recovered - true| {np.abs(e).max():.5f}; |h| {np.linalg.norm(h_s[p]):.2f}; "
              f"(mean row).(error) {wbar @ e:+.6f}")

    print("3. Hidden-state difference from mlx-lm's token-by-token h, recovered from each computation's logits")
    print("   pos   who    offset-vs-R32   (mean row).dh   |dh|")
    for p in range(12, 21):
        for who, row in (("ours", ours[p]), ("O", o_row[p])):
            dh = recover(row) - h_s[p]
            off = float((row.astype(np.float64) - r_row[p]).mean())
            print(f"   {p:>3}   {who:<5}  {off:+.5f}        {wbar @ dh:+.5f}        {np.linalg.norm(dh):.4f}")
        off_s = float((s_row[p].astype(np.float64) - r_row[p]).mean())
        print(f"   {p:>3}   S      {off_s:+.5f}        (the base)")
    p = 16
    dh = recover(ours[p]) - h_s[p]
    contrib = wbar * dh
    order = np.argsort(-np.abs(contrib))
    print(f"4. At position 16: (mean row).dh for ours is {wbar @ dh:+.5f}, the offset of ours less that of S is "
          f"{float((ours[p].astype(np.float64) - s_row[p]).mean()):+.5f}")
    print(f"   cosine of dh with the mean row {float(wbar @ dh / (np.linalg.norm(wbar) * np.linalg.norm(dh))):+.3f}; "
          f"cosine of dh with h {float(h_s[p] @ dh / (np.linalg.norm(h_s[p]) * np.linalg.norm(dh))):+.3f}")
    print(f"   the 10 values of h that contribute most hold {contrib[order[:10]].sum():+.5f} of it; "
          f"the 100 most {contrib[order[:100]].sum():+.5f}; all 1,024 {contrib.sum():+.5f}")
    print(f"   share of the 1,024 values with a positive contribution: {float((contrib > 0).mean()):.3f}")

    print("5. The values of h that carry it at position 16 (h from mlx-lm token by token; spacing is bfloat16's at that size)")
    print("   index   mean-row weight   h (S)      spacing    ours - S   in spacings   O - S      contribution to ours' offset")
    dho = recover(o_row[p]) - h_s[p]
    for i in order[:8]:
        sp = float(ulp(h_s[p][i]))
        print(f"   {i:>5}   {wbar[i]:+.5f}          {h_s[p][i]:+8.3f}   {sp:.4f}     {dh[i]:+.4f}    {dh[i] / sp:+6.2f}        {dho[i]:+.4f}    {contrib[i]:+.5f}")
    big = np.argsort(-np.abs(wbar))[:8]
    print(f"   the 8 largest mean-row weights are at {sorted(int(i) for i in big)}; they hold "
          f"{float((wbar[big] ** 2).sum() / (wbar ** 2).sum()):.3f} of the mean row's squared length")

    print("6. All 297 positions: the offset of each computation less that of S is (mean row).(its h less S's h)")
    tot_o, tot_a = [], []
    for case in ("chat-b02", "chat-b04", "p1-64", "p1-256", "p1-1024", "one", "new-a", "new-b", "new-c"):
        a = rows(f"{base}/A/{label}-{case}.OURS.f32").astype(np.float64).mean(axis=1)
        s = rows(f"{base}/ref/{label}-{case}.S.f32").astype(np.float64).mean(axis=1)
        o = rows(f"{base}/ref/{label}-{case}.O.f32").astype(np.float64).mean(axis=1)
        tot_a += list(a - s); tot_o += list(o - s)
    ta, to = np.array(tot_a), np.array(tot_o)
    here = abs(float(ta[6 * 33 + 16]))
    print(f"   ours - S: mean {ta.mean():+.5f}  sd {ta.std():.5f}  largest |.| {np.abs(ta).max():.5f}")
    print(f"   O - S:    mean {to.mean():+.5f}  sd {to.std():.5f}  largest |.| {np.abs(to).max():.5f}")
    print(f"   at new-a 16 ours - S is {here:.5f}: positions where |ours - S| is at least that {int((np.abs(ta) >= here).sum())} of 297; "
          f"positions where |O - S| is at least that {int((np.abs(to) >= here).sum())} of 297")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
