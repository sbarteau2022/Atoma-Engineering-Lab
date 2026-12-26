# Reader B: audit of ONE_MIND 3.7.12, 8.4.54 / PR-TAK-1, 3.7.13 P-8, night review PR 225

Repo at 2ec4ae23, read only. All numbers below come from scripts in this folder (outputs in the matching `.out` files).
Scripts: `b1_runningq_model.py` (exact integer model of main's `RunningQ`), `b2_qline.py` (floor rule of block.rs),
`b3_scan_prompt_numbers.py`, `b4_block_b1_port.py` (integer port of PR 208's `BlockRunningQ` at b = 1, with a rational
shadow), `b5_spec_numbers.py`, `c1_rerun.txt` (P-8 script rerun), `c2_spacing_robust.py`. Code of PR 208 read from
`git show 469dd96d:crates/om-torus/src/block.rs` (copied to `block_469dd96d.rs`; block.rs is not on main).

## Findings

### B-1 MED: P-8's write-up concludes more than its preregistered rule gives
- Place: ONE_MIND.md 3.7.13, P-8 RESULT (line 3041) and the T-R bullet (line 3039, "tested in P-8: not supported").
- What is wrong: the criterion (head comment of `scripts/verify/tppe_channel_spacing.py`, b9167b1) has three verdicts.
  The kill line for T-R is LADDER HOLDS (9 of 12). The run gave MIXED (golden 5, ladder 7). The write-up then states
  "T-R as a replacement of the ladder is NOT SUPPORTED" and "golden between channels as the spacing rule does not
  [stand]". Under the rule as written, MIXED means T-R is neither confirmed nor killed. "Not supported" is defensible
  only in the weak sense "GOLDEN HOLDS was not reached". It does not mean what the kill line means. Three more
  problems:
  1. The 7:5 split is noise-level. Over 20 fresh seed blocks the verdict is MIXED every time, but the split is
     (golden, ladder) 4 to 6 against 5 to 7, with 6:6 three times. A paired bootstrap leaves 3 of the 12 cells
     undecided (w0 = 0.05/K = 4/σ = 0.3; w0 = 1/K = 2/σ = 0.1; w0 = 1/K = 8/σ = 0.1).
  2. At the source's own top rate (w0 = 0.05) golden is lower in 4 of 6 cells on mean error and higher in 6 of 6 on
     exact share. Over all 12 cells, exact share goes to golden 7 to 5. The ladder's wins come from the w0 = 1.0
     cells, which the criterion itself calls a "control for the top rate".
  3. The test is not span-matched. Both arms have the same K, the same top rate and the same noise draws (verified:
     identical seeds and draw order). But the slowest golden channel turns 0.56 to 201 times over the 2,048
     positions, against 0.01 to 3.26 for the ladder (`c2`). Golden at w0 = 1.0 has no channel slow enough to cover
     the range, so those cells measure span, not spacing. The author's own reading says this. The headline does not.
  "By small margins (0.512 against 0.728)" also understates it: golden's wins at w0 = 0.05 are 1.2 to 3.3 times
  (16.9 against 56.3).
- Evidence: `c2_spacing_robust.out`: the per-cell means equal the committed file to 3 decimals; "verdicts over 20
  seed blocks: {'MIXED': 20}"; bootstrap CIs; "exact-share wins: GOLDEN 7, LADDER 5".
- Fix: state the verdict as MIXED. Write "not shown to replace the ladder; the decisive cells confound span with
  spacing". Remove "not supported" at line 3039. Run the author's named follow-up (the source's span, irrational
  steps) under its own criterion before any conclusion about the spacing rule.

### B-2 MED: PR-TAK-1's merge gate is mostly predictions that cannot fail
- Place: ONE_MIND.md 5365-5388 (PR-TAK-1), the gate of TAK-1 in 8.4.54 (line 7477).
- What is wrong: the merge requires P1, P2, P3 and P5.
  - P2 ("NEW at b = 1 returns word for word what the block state returns") is a tautology after TAK-1, which by
    its own text makes the pair accumulator *be* the block state at b = 1 ("call the one state").
  - P5 (zero-weight keys leave every sum's bytes and the readout unchanged) holds by construction. In
    `BlockRunningQ::push` a zero weight returns after updating only `gain`/`lag`, and the readout never reads the
    gain (block.rs 785-789, 867-880).
  - P3 (order invariance at leak 0) holds by construction: integer addition, no rounding.
  - P1 is the only discriminating test, and it has an escape: "or the call refuses with a named cause". A NEW that
    refused at every reversal query would pass all four.
  Cell (a) is also underspecified: "one phase" is not given, and main's fault depends on it, because phase 0 hits
  the CORDIC's exact special cases (`sin_cos_pi`, a == 0), which is what the probe used.
- Evidence: reading of the code cited. `b4_block_b1_port.out` shows the words equal the exact sums (deviation 0.0)
  with no leak, which is why P3 cannot fail.
- Fix: before the freeze, replace P2 with a comparison against an independent oracle, such as the exact rational
  quotient of the same feature words, which the block already names but no prediction uses. Add to P1 "and refuses
  in no cell of (a) at n ≤ 30 and N ≤ 10^6" (the floor rule admits all of these; `b2_qline.out`). Fix the phase of
  (a). Mark P3 and P5 as regression checks, not predictions.

### B-3 MED: the night review's finding F1 is wrong, and its reproduction dropped two rows
- Place: evidence/review/nightly-2026-12-25-pr225.txt, the "accumulator_main_probe" bullet and F1.
- What is wrong:
  - The review says "NO program was committed". The program has been inside the evidence file itself since
    5b6f887 (`---- program (src/main.rs) ----`, which is "the program beside it" in the card's sense).
  - The review wrote a different program "from the description" and committed it as
    `scripts/verify/accumulator_main_probe/`. That program does not match the embedded one (`d1_embedded_probe.rs`
    against the committed `main.rs`: DIFFERENT).
  - The review says its output "equals all 37 data lines". The file has 39 data lines: the reconstruction omits the
    two leak rows (`leak 2.44e-4 ...`, `leak 1.53e-5 ...`). Those are the only run of main's leak on the real crate,
    so that part of the headline measurement is still unreproduced.
  - The review then certified the PR at d79a052, its own commit, which adds the crate it wrote.
- Evidence: the awk count of data lines (39); the diff (DIFFERENT); `git show 5b6f887:...probe.txt` contains the
  program header (count 1).
- Fix: replace the reconstruction with the embedded program, or add the leak rows to it. Correct F1. Have someone
  other than its author re-read the crate the review added.

### B-4 MED: the evidence that "the arithmetic survives the audit" does not reproduce from main and was not re-run
- Place: 3.7.12 "Proposal" paragraph; `evidence/d2-attention/linux-x86_64/block_b1_attack.txt`; the night review's
  "not re-run tonight".
- What is wrong: the attack runs PR 208's `block.rs` at head 469dd96d, which is not on main. Its scratch crate is
  committed only as text inside the .txt file. Nobody re-ran it, and the night review lists it as not re-run. It
  covers P = 1 and n ≤ 30 only, while the proposal sizes the head at P = 32 (F13). It is also the only crate-level
  evidence for F8 (leak as a gain).
- Evidence: my independent port (`b4_block_b1_port.py`) supports the arithmetic.
  - Main's fault cases (n = 2, 8, 24, 30; N = 10^3 and 10^5) all read 0.6999999997206032 at reversal.
  - Words equal the exact sums with no leak (maximum deviation 0.0).
  - Under leaks {2^-12, 0.5, 0.999, 1e-9}, with zero-weight runs up to 200 keys (so lag ≥ 127 at ρ = 0.5), the
    words stay within 0.996 units of 2^-93 of an exact-halving shadow.
  - 4,443 reads gave 0 hull failures; the worst distance outside the hull was 4.66e-10.
  So the claim holds in my port. The gap is reproducibility, not correctness.
- Fix: commit the attack as a runnable program once 208 merges. Add P = 32 cells.

### B-5 LOW: "no value outside the stored ones" is literally false
- Place: 3.7.12 Proposal ("20,000 random attacks with no value outside the stored ones").
- What is wrong: the readout is cut toward 0, so it lands one unit of 2^-31 outside the hull. T1 reads
  0.6999999997206032 for a stored word of 0.7000000001862645 (`b4` out). The attack file itself reports a worst
  distance outside of 2.27e-10. The proved and tested statement is "within 2^-28 max(1, |v|)" (F9), not "inside".
- Fix: say "within 2^-28 max(1,|v|) of the range of the stored values".

### B-6 LOW: the description of main's fault contradicts itself and misses that main names the wrong cause
- Place: 3.7.12, "The fault on main".
- What is wrong:
  - "No readout from 10,000 (n = 24) ... No refusal in any of these." The "no readout" cells are refusals (Empty).
    The card says it correctly: "No refusal ... but Empty".
  - That Empty is the wrong cause. In my model of main those states hold weight (w = N·wq > 0) and the refusal comes
    from Z ≤ 0 (kernel.rs 281-284). This is a named-cause violation on main, and the text does not record it.
  - "Read at the keys' own phase ... right to 3·10^-4" leaves out n = 32, where every own-phase read refuses with
    Overflow. My model gives a worst own-phase error of 2.17e-4.
- Evidence: `b1_runningq_model.out` (Empty at n = 24, N ≥ 10^4 and at n = 32 with wq > 0; Q@0 = Overflow at n = 32).
- Fix: reword, and enter main's mislabelled Empty as a hole.

### B-7 LOW: wording slips in the specification table
- F7: "with no leak; under a leak each is within one unit of 2^-93". Under a leak the state is still bit-identical
  across devices, because the integer arithmetic and the one f64 `1 − ρ` are deterministic. "Within one unit" is
  distance from the exact value, not disagreement between devices. As written it implies devices may differ.
- H-F7: "level with a KV cache of about 4,600 tokens" holds only for fp16 K and V of 256 each. I get 4,630 at fp16,
  2,315 at fp32 and 9,260 at int8 (`b5`). State the precision.
- 3.7.12 item 2: N ≤ F + 1 = 2,081 is a valid upper bound but not tight. The P constant features (√c_0 in every
  pair) and the floor are one column, so the rank is at most 2nP + 2 = 2,050 (`b5`).

### B-8 INFO, for the caller: the brief's figures do not come from the repo
The brief quotes "100,000 equal keys of 0.7 read 0.6948 at n = 2, 0.7351 at n = 8". Neither number appears in the
repo, and no simple configuration reproduces them (`b3_scan.out`: no match over total weight 0.1 to 1000, ε 1e-4 to
1e-1, N 10^4 and 10^5). The section's own figures (0.6888 at n = 2 and 0.5893 at n = 8, at 100,000 keys) reproduce
exactly. Also, the sums are rounded downward, but the readout does not drift downward: it reads 0.750 (n = 4,
N = 10^5) and 1.232 (n = 24, N = 10^3).

## Checked and sound
- **Main's fault numbers.** All 35 Q@π and Q@0 cells of `accumulator_main_probe.txt` reproduce exactly from an
  integer model of `RunningQ`: floor `>>31` multiplies, truncating division, exact ±1 query features at π
  (`b1_runningq_model.out`). Examples: 0.688772 and 0.234431 (n = 2), 0.589263 and 0.102946 (n = 8), 1.232346 and
  Empty (n = 24), −0.068327 (n = 32). kernel.rs is unchanged since c400cf2. The mechanism (z and s each floored per
  push, s from the floored w·f, wv floored against an exact w) is as described.
- **The simulation's table** in 3.7.12 matches `toroidal_accum_sim.txt` cell for cell. A-P5's −4095 follows: under
  floor(−k(1 − 2^-12)) every start of 4096 or more ends at 4095, and smaller words never move (`b5`).
- **Preregistrations.** Card part 5 is byte-identical between 5b6f887 and HEAD, and the simulation script first
  appears in the later commit d6c6440f. P-8's criterion (b9167b1, 12:50:57) precedes its result (94b98160,
  12:51:34). The script is unchanged since, and its run takes 11 to 17 s, so the order is consistent. My rerun is
  identical to the committed output (`c1_rerun.txt`). MIXED is what the rule gives.
- **The exact-sum arithmetic** at b = 1:
  - i128 bounds hold. The limit is gain·2^63 < 2^126, and each triple product is checked.
  - The readout's unchecked mid and low digits stay under about 2^106.
  - `nearest` returns 0 for lag ≥ 127.
  - No-leak sums are exact, and leak sums are within one unit of 2^-93 (both measured in `b4`).
  - The leak folded into a gain is sound: weight-0 keys touch only the gain, and the gain cancels in the quotient.
- **The floor rule:** n ≤ 30 at b = 1 and n ≤ 14 at b = 2 for one block at ε = 10^-3 (`b2`). At P = 32 it is n ≤ 23
  and n ≤ 11.
- **Other spec figures:** F3 peak over mean (2.000 at n = 1, 10.07 at n = 32); TAK-4 Fejér 33; F13 578 sums and
  9,248 bytes (+12 for gain and lag).
- **The night review's claim** that the P-8 script is "identical except the shell's time lines" is correct.
