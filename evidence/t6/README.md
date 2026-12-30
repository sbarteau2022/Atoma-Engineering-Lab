# T-6 decoupling test evidence (packets PR-DECOUPLE-1 and PR-DECOUPLE-2)

- `tc1-ff-tap-linux-x86_64.txt`: the feed-forward tap checked on the real model (packet TC-1)
- `stage-a/<teacher-digest>/`: PR-DECOUPLE-1, after its freeze: each part's `receipt.txt` and `index.txt`, and `score.txt`.
  The captured rows (983 MB) and the per-position errors (15 MB) are not in git; the block's commands make them again
  and the receipts hold their digests.
- `stage-b/`, `stage-c/`, `stage-d/<teacher-digest>/`: PR-DECOUPLE-2, a draft; empty until it is frozen

No raw file enters this tree outside a frozen block's procedure.
