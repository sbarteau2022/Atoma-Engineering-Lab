# T-6 decoupling test evidence (packet PR-DECOUPLE-1)

Stage layout (filled by sittings under the frozen PR-DECOUPLE-1 block).

- prompts/<teacher-digest>/  sampled held-out positions, source digest
- hidden_states/<teacher-digest>/  bf16 captures at each layer's feed-forward input
- stage-a/<teacher-digest>/  per-layer e_L distribution and bytes per token
- stage-b/<teacher-digest>/  A-2 held-out run with k-layer mind-read in place of ff
- stage-c/<teacher-digest>/  (b) with D-2 attention from T-2 in place of softmax
- stage-d/<teacher-digest>/  swap test: change generator (d.i) or reader (d.ii)
- receipts/<teacher-digest>/  per-sitting receipts binding digests and commits

No raw file enters this tree outside a PR-DECOUPLE-1 sitting's procedure.
