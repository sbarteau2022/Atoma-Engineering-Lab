Three simply supported steel floor beams need sections. The working directory holds `beams.csv` (one row per beam: span and uniform dead and live load) and `sections.csv` (the sections in stock). Read the units in each file with care: they are not all the same.

For each beam pick the **lightest** section in stock that meets both of these:

- strength: 0.9 Fy Zx >= Mu, with Fy = 345 MPa and Mu the midspan moment under 1.2 D + 1.6 L. The compression flange is braced along its whole length. The dead load given includes the beam's own weight.
- stiffness: the midspan deflection under live load alone is at most span / 360, with E = 200 GPa.

Deliver, in the working directory:

1. `results.csv` with the header `beam,mu_knm,section,live_deflection_mm` and one row per beam, in the order of `beams.csv`. Give the moment in kNm and the deflection of the chosen section in mm, each to 0.1.
2. `memo.md`, at most one page: the method, the governing check of each beam, and the assumptions.
