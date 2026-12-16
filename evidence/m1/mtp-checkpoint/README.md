# The original Qwen3.5-0.8B, which holds the MTP weights

Provenance: EXTERNAL weights, downloaded on 2026-12-16 from `huggingface.co/Qwen/Qwen3.5-0.8B` at revision
`2fc06364715b967f1860aea9cf38778875588b17` (Apache-2.0); the owner approved the download. The files beside this one are
ours. Consumer: packet U-1 and the MTP work after it.

**Where.** `~/models/Qwen3.5-0.8B-bf16/` on the M1: 13 files, 1.77 GB. No weight is in git. The two mlx-community
copies (8-bit and 4-bit) were not touched.

**What was checked.** All 13 files have the size and the content hash the hub lists for that revision
(`hub-check.txt`: SHA-256 for the two large files, git blob id for the rest). `SHA256SUMS` has the SHA-256 of each.

**MTP tensors: 15 of 488** (`tensors.txt`, read from the file's header), 40.9 MB, all bf16: one decoder layer of the
full-attention kind, a 2,048-to-1,024 projection `mtp.fc`, two norms before it and one after the layer. It has no
embedding and no output head of its own: the config says `mtp_use_dedicated_embeddings: false`.

**Worth knowing before building on it**
- The 8-bit and 4-bit copies we serve have 0 MTP tensors, though their configs say `mtp_num_hidden_layers: 1`.
- The language model is 320 tensors, 284 bf16 and **36 F32**, so "bf16" is not the type of every tensor.
- 153 tensors (201 MB) are the vision tower, which our engine does not run.
- These are the unquantized weights. No parity row covers this checkpoint, and an MTP head from here beside the 8-bit
  or 4-bit body is a combination nobody has judged.

Take it again: `python3 -I evidence/m1/mtp-checkpoint/tensors.py <file>` and, in the model folder,
`shasum -a 256 -c` with `SHA256SUMS`.
