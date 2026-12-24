# pump-station-package: a made-up baseline task

Written in this repository (2026-12-23); nothing in it comes from Google's dataset, so it may be sent to any model.
Five parts (frame, section choice, footing, detention basin, retaining wall), 40 answers, graded by `tests/grade.py`.
A score on it is not comparable with the PLE leaderboard.

- `gen_inputs.py` writes most of `environment/inputs`; the two .md files there are by hand.
- `reference.py INPUTS OUT.json` (numpy, scipy) computes `tests/reference.json`. The tendered frame's static results and first
  three periods were checked against PyNite, and the footing against a second calculation. The basin and wall have no second check
  of their own beyond the agreement of the first runs' answers.
- Corrected after the first runs: footings of 3.00 m and 3.05 m both satisfy the design basis, depending on sublayer
  thickness (24.99 or 25.04 mm at 3.00 m), so `tests/footing_alt.json` is accepted too.
