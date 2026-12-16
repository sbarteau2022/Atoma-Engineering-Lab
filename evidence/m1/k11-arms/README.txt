K-11, arms (a) overlap and (b) CPU+GPU split of the output head. One sitting, M1 8 GB, 2026-12-16 (UTC).
MEASURED. Decides nothing; it is not PR-PLACE-1 and every arm is off by default.
Provenance: written in this repository for packet K-11 (ONE_MIND.md 8.4.7), 2026-12-16. Consumer: K-11.

  scripts/bench/k11_arms.sh evidence/m1/k11-arms paged-decode paged-decode,token-only paged-decode,overlap \
      paged-decode,cpu-head=10 paged-decode,cpu-head=20 paged-decode,cpu-head=30

Meter, gate, inputs, window and reader are those of evidence/m1/bus-share: prompt 1,024, 256 greedy tokens,
steps 16 to 255, three rounds, the second in reverse order of arms. The gate refused three times, then passed at
unchanged limits with the display off; no app was quit. Files: bus.log, runs.log, summary.txt, env.txt, gate.txt.

Median of three rounds. "share" is all bus traffic against the nominal 68.25 GB/s.

                        8-bit                             4-bit
  arm                   ms/step    GB/s   share           ms/step    GB/s   share
  main, paged             20.01   46.13   67.6%             14.05   38.39   56.3%
  token-only              18.78   48.49   71.0%             12.86   41.57   60.9%
  (a) overlap             17.90   51.01   74.7%             11.81   45.16   66.2%
  (b) CPU 10% of rows     19.07   48.67   71.3%             13.10   41.69   61.1%
  (b) CPU 20%             19.13   49.07   71.9%             13.30   41.75   61.2%
  (b) CPU 30%             19.07   49.09   71.9%             14.75   38.07   55.8%
  mlx-lm 0.32.2           15.99   54.42   79.7%              9.94   50.03   73.3%

What the arms are. "main" returns the full logits at every step, as the parity program has always asked; mlx-lm's
loop does not. "token-only" is main without that request, and is the fair base for (a) and (b). (a) builds and
enqueues step n+1 from step n's token before that token is read. (b) gives the CPU (NEON dequantize, Accelerate
sgemv) the first p percent of the rows of the output head only: it is 254 MB of the 752 MB of 8-bit codes, and the
next largest matrix is 6 MB, where a CPU and GPU meeting point per product would cost more than it saves.

What it says. (1) Overlap takes 10.5% (8-bit) and 15.9% (4-bit) less time than main. Asking for the token only is
6.1 and 8.5 points of that; overlap itself takes 4.7% and 8.2% off token-only. (2) mlx-lm is still 1.12 and 1.19
times faster than overlap, so queueing ahead does not account for the whole gap of R-026. (3) The split is slower
than token-only at every share and both widths. Bus traffic at 8-bit rises by about 1%, the time does not fall.
In all 768 steps every arm of ours gave main's tokens.

Limits. One prompt and one context length are timed. The split was tried on the output head only, not on
prefill or the verify block, which K-11's row also names. With the content check of SV-7b on, an overlapped step
would read pages before the next plan's check, so the two are not combined.

exact-script.txt   the same check made by the committed script itself, all 13 prompts at both widths: differences 0
