# Adversarial audit of the toroidal kernel research and the TPPE derivation (2026-12-25)

Asked by the owner on 2026-12-24 11:42Z ("nothing is decided without an adversarial audit of the method, math, approach").
Three readers who wrote none of the material, each with the brief in RULES.md, worked independently:

- A: the mathematics of ONE_MIND §3.7.13 and its checker `scripts/verify/tppe_formal_check.py`.
- B: §3.7.12 (the accumulator's arithmetic), PR-TAK-1 and packets §8.4.54, the method of P-8, the night review of 2026-12-25.
- C: how far the stated premises settle the three open questions (the 2:1 / golden split, the second angle on H3, content or step setting the direction).

Each folder holds the reader's REPORT.md, unedited, and the scripts and outputs it cites. Paths inside the reports point
to the readers' working folder; the files are the ones here. `block_469dd96d.rs`, a copy of `crates/om-torus/src/block.rs`
at pull request 208's head 469dd96d that reader B read, is not copied: `git show 469dd96d:crates/om-torus/src/block.rs`.
What was corrected because of these reports, and what each says the math settles, is in ONE_MIND §3.7.13 item AUDIT.
