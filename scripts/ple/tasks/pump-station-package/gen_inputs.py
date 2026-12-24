"""Writes the input files of the made-up pump-station task.

Provenance: written in this repository (packet PLE-2, 2026-12-23).
"""

import csv,json,math
I="environment/inputs/"
def w(n,rows):
    with open(I+n,"w",newline="") as f: csv.writer(f).writerows(rows)
# made-up H-section catalogue: generated from plate dimensions (mm), so A, I, W are consistent
dims=[(200,200,8,12),(220,220,8,13),(240,240,9,14),(260,260,9,15),(280,280,10,16),(300,300,10,17),(300,200,8,14),(330,160,7,12),(360,170,8,13),(400,180,8,13.5),(400,300,11,19),(450,190,9,14.5),(500,200,10,16),(500,300,12,21),(550,210,11,17),(600,220,12,19),(600,300,13,22),(650,240,12,20),(700,260,13,22),(760,270,14,24)]
rows=[["section","mass_kg_m","A_cm2","I_cm4","W_cm3"]]
for h,b,tw,tf in dims:
    A=2*b*tf+(h-2*tf)*tw; In=(b*h**3-(b-tw)*(h-2*tf)**3)/12
    rows.append([f"H{h}x{b}",round(A*7850e-6,1),round(A/100,1),round(In/1e4),round(In/(h/2)/1e3)])
w("sections.csv",rows)
json.dump({"units":"m, kN, kN/m, kNm/rad","column_lines_x":{"A":0.0,"B":8.0,"C":14.5},"level_heights_above_base":{"0":0.0,"1":4.5,"2":8.1,"3":11.7},
 "groups":{"external_columns":["A","C"],"internal_columns":["B"],"beams":"every beam on levels 1, 2 and 3"},
 "tendered_sections":{"external_columns":"H300x200","internal_columns":"H300x300","beams":"H450x190"},
 "beam_loads_kN_per_m":{"dead_excluding_steel":{"1":24.0,"2":24.0,"3":17.0},"live":{"1":18.0,"2":18.0,"3":6.0}},
 "wind_nodal_kN_on_line_A":{"1":21.0,"2":19.5,"3":11.0},
 "base_rotational_spring_kNm_per_rad":{"A":25000,"B":40000,"C":25000}},open(I+"frame.json","w"),indent=1)
w("spectrum.csv",[["period_s","design_Sa_g"]]+[[0,.07],[.10,.15],[.15,.17],[.50,.17],[.60,.142],[.75,.113],[1.0,.085],[1.25,.068],[1.5,.057],[2.0,.0425],[2.5,.0306],[3.0,.0211],[4.0,.012]])
w("borehole.csv",[["top_m","bottom_m","soil","unit_weight_kN_m3","cu_kPa","e0","Cc","Cr","OCR"],
 [0,1.2,"made ground",18.0,"","","","",""],[1.2,3.1,"firm clay",18.8,62,.86,.24,.045,3.0],[3.1,4.7,"soft to firm clay",17.9,41,1.05,.34,.060,1.6],[4.7,8.3,"stiff clay",19.4,95,.71,.18,.030,4.0],[8.3,12.4,"very stiff clay",20.1,150,.58,.13,.020,6.0]])
hyd=[["time_min","inflow_L_s"]]
for k in range(0,31):
    t=k*10; q=0 if t==0 else 980*((t/70)*math.exp(1-t/70))**3.2+310*math.exp(-((t-175)/22)**2)
    if t in(110,): hyd.append([t,""]); continue
    hyd.append([t,round(q,1) if t<300 else 0])
w("hydrograph.csv",hyd)
w("basin.csv",[["stage_m","area_m2"],[0,620],[.4,1040],[.9,1580],[1.3,1800],[1.8,2480],[2.2,2780],[2.8,3300],[3.2,3600]])
json.dump({"orifice_diameter_m":0.45,"orifice_invert_stage_m":0.0,"orifice_Cd":0.61,"weir_crest_stage_m":2.0,"weir_length_m":3.0,"weir_coefficient_SI":1.70,"max_permitted_stage_m":2.60,"allowable_peak_outflow_L_s":520},open(I+"outlet.json","w"),indent=1)
json.dump({"units":"m, kN/m3, kPa, degrees","retained_height_above_top_of_base":4.6,"base_thickness":0.55,"stem_thickness":0.45,"toe_length":0.9,"concrete_unit_weight":25.0,"surcharge_kPa":10.0,
 "backfill_layers_from_top":[{"thickness":2.0,"unit_weight":18.5,"phi":32},{"thickness":"rest","unit_weight":19.0,"unit_weight_saturated":20.5,"phi":29}],
 "water_table_depth_below_top_of_backfill":3.0,"water_unit_weight":9.81,"base_friction_angle":26,"allowable_toe_pressure":190},open(I+"wall.json","w"),indent=1)
