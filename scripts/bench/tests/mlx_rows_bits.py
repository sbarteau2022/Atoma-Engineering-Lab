# Provenance: written in this repository for packet U-1 (PR-VERIFY-M-1), 2026-12-16. Consumer: the review that block asks
# for; output in evidence/m1/verify-m/dev/mlx-rows-bits.txt, read by scripts/bench/tests/verify_m_engine_faults.sh's comment.
"""Does MLX's own quantized product of M rows give each row the bits it gets alone? Every quantized 1,024-wide text
matrix of both checkpoints, fed the embeddings of sixteen ids of a development text. Measurement only.

  python -I scripts/bench/tests/mlx_rows_bits.py MODELS_DIR IDS.u32      (the interpreter that holds MLX)
"""
import sys,glob,struct,mlx.core as mx, json, os
base=sys.argv[1]; idsf=sys.argv[2]
raw=open(idsf,'rb').read(); ids=list(struct.unpack('<%dI'%(len(raw)//4),raw))[200:216]
for b in (8,4):
    d=f"{base}/Qwen3.5-0.8B-{b}bit"; w={}
    for f in sorted(glob.glob(d+'/*.safetensors')): w.update(mx.load(f))
    e=[k for k in w if k.endswith('embed_tokens.weight')][0][:-7]
    x=mx.dequantize(w[e+'.weight'][mx.array(ids)],w[e+'.scales'][mx.array(ids)],w[e+'.biases'][mx.array(ids)],group_size=64,bits=b)
    ms=[k[:-7] for k in w if k.endswith('.weight') and k[:-7]+'.scales' in w and w[k].shape[1]*32//b==1024 and 'visual' not in k and 'vision' not in k]
    for M in (2,3,4,8,16):
        bad=0;out=0
        for m in ms:
            q=lambda v: mx.quantized_matmul(v,w[m+'.weight'],w[m+'.scales'],w[m+'.biases'],transpose=True,group_size=64,bits=b)
            y=q(x[:M][None]); z=mx.concatenate([q(x[i:i+1][None]) for i in range(M)],1)
            n=int(mx.sum(y.view(mx.uint16)!=z.view(mx.uint16)).item()) if y.dtype==mx.bfloat16 else int(mx.sum(y!=z).item())
            bad+=n>0; out+=n
        print(f"{b}-bit M={M}: {bad} of {len(ms)} matrices differ from one row at a time, {out} outputs")
