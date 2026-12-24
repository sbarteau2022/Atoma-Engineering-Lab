# Lower Weir pumping station: calculation package

You are finishing the structural and civil calculations for a small pumping station. All inputs are in `/app/inputs`. Start with `design_basis.md`, which fixes every method and convention, and `memo_rev_B.md`, which changes some of the inputs. The rest are data files that the design basis names.

There are five parts: the frame with its tendered sections, the choice of lighter or stronger sections, the footing under column B, the detention basin, and the retaining wall. The footing depends on the chosen sections. The basin and the wall stand alone.

Write one file, `/app/results.json`, holding a single JSON object with exactly these keys. Numbers are plain JSON numbers in the units shown, with at least four significant figures; sections are names from `sections.csv`.

```
{
  "frame_tendered": {
    "T1_s", "T2_s", "T3_s":            natural periods of the first three modes
    "mode1_mass_ratio":                effective modal mass of mode 1 / total seismic mass
    "seismic_mass_t":                  total seismic mass, tonnes
    "base_shear_cqc_kN":               CQC base shear
    "roof_disp_wind_mm":               x displacement of node A3 under +W (factor 1.0)
    "max_wind_drift_ratio":            largest storey drift / storey height under W
    "max_seismic_drift_ratio":         largest q x drift / storey height
    "util_external_columns", "util_internal_columns", "util_beams"
  },
  "frame_chosen": {
    "external_columns", "internal_columns", "beams":     section names
    "steel_mass_kg", "T1_s", "base_shear_cqc_kN"
    "util_external_columns", "util_internal_columns", "util_beams"
  },
  "footing": {
    "N_C1_kN":                         vertical reaction at the base of column B, C1
    "M_E_kNm":                         CQC moment at the base of column B
    "B_m"
    "bearing_utilisation":             largest N_f / (q_ult B' B / 1.4) at the chosen B
    "settlement_mm":                   at the chosen B
  },
  "basin": {
    "inflow_volume_m3"
    "tendered_peak_outflow_L_s", "tendered_peak_stage_m", "tendered_peak_time_min":  with the orifice of outlet.json
    "chosen_orifice_m", "chosen_peak_outflow_L_s", "chosen_peak_stage_m"
  },
  "wall": {
    "active_thrust_kN_m":              earth pressure only, no water
    "water_thrust_kN_m"
    "heel_m", "FS_sliding", "FS_overturning", "toe_pressure_kPa", "eccentricity_m"
  }
}
```

How it is checked: a program compares every value with a reference solution. A number counts when it is within 1 % (choices in steps, and section names, must match exactly). The score is the share of points earned; choices and results that depend on them carry more. The file must parse as JSON. Your final message should state the chosen sections, footing size, orifice and heel, and anything you are unsure of.
