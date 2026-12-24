# Design basis: Lower Weir pumping station

Rev A of this file and the data files beside it, as changed by `memo_rev_B.md`. Where they differ the memo governs.
Use g = 9.81 m/s2 everywhere (and wherever a mass is turned into a weight or back).

## 1. Frame (`frame.json`, `sections.csv`, `spectrum.csv`)
- One plane frame: columns on lines A, B, C from level 0 to level 3, beams A-B and B-C on levels 1 to 3. All joints rigid.
- Linear elastic, small displacements, Euler-Bernoulli members with axial deformation, E = 210 GPa, centreline dimensions. No shear deformation, no P-delta, no member buckling.
- Column bases: held against translation, with the rotational spring of `frame.json`.
- D = dead load of `frame.json` plus steel self-weight (mass_kg_m x g). Beam self-weight is a uniform load on the beam. The self-weight of each column storey is a vertical point load at the top node of that storey. L = live load on every span at once.
- Wind W: the nodal forces on line A in the +x direction (A towards C). Wind also blows in the -x direction with the same forces on the same nodes.
- Seismic masses act in the x direction only. The mass of a level is (D + 0.3 L of that level) / g, where D includes the self-weight of its beams and of the columns whose top is at that level. It is split 1/4 to line A, 1/2 to line B, 1/4 to line C. No rigid diaphragm is assumed.
- Response spectrum analysis: all nine modes, `spectrum.csv` interpolated linearly in period, combined by CQC with 5 % damping in every mode. Every seismic quantity (displacement difference, member force at a station, reaction) is worked out mode by mode and then combined. The spectrum is already divided by the behaviour factor q = 3.
- Combinations (strength):
  - C1: 1.35 D + 1.5 L
  - C2+ / C2-: 1.35 D + 1.05 L +/- 1.5 W
  - C3+ / C3-: 1.0 D +/- 1.5 W
  - C4: 1.0 D + 0.3 L with E; at each station take N = |N_static| + N_E and M = |M_static| + M_E
- Utilisation at a station = |N| / (A fy) + |M| / (W fy), fy = 355 MPa, W from the catalogue. Stations: 11 equally spaced on every member, ends included. The utilisation of a group is the largest over its members, stations and combinations.
- Storey drift limits. The drift of a storey is the difference of the x displacements of its top and bottom nodes, on the column line where it is largest.
  - Wind W alone (factor 1.0): drift <= storey height / 400
  - Seismic: q x (CQC-combined drift) <= storey height / 100

## 2. Section choice
Choose one catalogue section for each of the three groups so that every utilisation is <= 1.00 and both drift limits hold, with the least total steel mass of the frame (members at centreline length). The response spectrum analysis is repeated for each choice, since mass and stiffness change.

## 3. Footing under column B (`borehole.csv`)
- Use the frame with the sections chosen in part 2.
- Square concrete footing B x B, 0.60 m thick, founding level 1.50 m below finished ground, concrete 25 kN/m3; soil of 18.0 kN/m3 above it over the whole plan area (ignore the column stub). No groundwater.
- The column's base reactions N, H, M act at the top of the footing. Take H and M in the direction that adds up: M_f = |M| + 0.60 |H|. For C4 use |static| + E for H and M, and check both N_static - N_E and N_static + N_E.
- The weight of footing and soil is factored 1.35 in C1 and C2 and 1.0 in C3 and C4.
- Bearing: with N_f the total vertical load, e = M_f / N_f, B' = B - 2e:
  q_ult = 5.14 cu (1 + 0.2 B'/B)(1 + 0.4 x 1.50/B) + 18.0 x 1.50; require N_f <= q_ult B' B / 1.4. cu is the thickness-weighted mean over a depth B below founding level.
- Settlement under 1.0 D + 0.3 L (static): net pressure = N/B^2 + 0.60 x (25 - 18.0) kPa at founding level, spread at 2 vertical to 1 horizontal. One-dimensional consolidation of the clay from founding level to the bottom of the borehole, in sublayers of at most 0.10 m, stresses at the middle of the sublayer. The initial vertical effective stress is that of the finished ground profile with the borehole's unit weights. sigma'_p = OCR x initial stress. Cr up to sigma'_p, Cc beyond. Limit 25 mm.
- Choose the smallest B in steps of 0.05 m that meets both.

## 4. Detention basin (`hydrograph.csv`, `basin.csv`, `outlet.json`)
- Level-pool routing from an empty basin at time 0. Area varies linearly with stage between the points of the table; storage is its integral. Inflow is linear between readings; interpolate over a missing reading. Results are to be converged (within 0.3 %).
- Orifice of diameter D: for stage h >= D, Q = Cd (pi D^2/4) sqrt(2 g (h - D/2)); for h < D, Q = Q(h = D) x (h/D)^1.5. Weir: Q = C L (h - crest)^1.5 above the crest. The two add.
- Choose the largest orifice diameter in steps of 0.01 m for which the peak outflow is within the allowable and the peak stage within the permitted.

## 5. Retaining wall (`wall.json`)
- Cantilever wall per metre run, level backfill to the top of the stem, rectangular stem and base. The height for earth pressure is the vertical plane through the back of the heel, from the top of the backfill to the underside of the base.
- Rankine active pressure (effective stress, no cohesion) plus water pressure behind the wall. Surcharge acts on the backfill everywhere; over the heel it counts as a load in all checks. Unit weight above the water table is unit_weight, below it unit_weight_saturated.
- Water level in front is at the underside of the base; uplift under the base falls linearly from the full water pressure at the heel to zero at the toe.
- Ignore soil and passive resistance in front of the wall.
- Sliding: FS = V tan(delta) / H_total, V net of uplift, >= 1.5. Overturning about the toe: FS = (moments of weights and surcharge over the heel) / (moments of earth pressure, water pressure and uplift) >= 2.0. The resultant V lies within the middle third. Toe pressure from V, linear distribution, <= the allowable.
- Choose the shortest heel (behind the stem) in steps of 0.05 m that meets all four.
