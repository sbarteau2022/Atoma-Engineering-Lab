#!/usr/bin/env python3
"""Trap briefs: small made-up tasks whose brief states some values wrongly.

    python3 scripts/ple/traps.py make OUT
    python3 -I scripts/ple/traps.py score OUT      (with the readers' own Python)

`make` writes one folder for each case: brief.md, the project files under
files/, and truth.json. `score` runs the readers' survey over each case and
counts what a script alone brings to light: how many of the wrong values it
pulls out of the brief, and for how many it shows the statement in the project
files that contradicts them; and how many right values it wrongly calls
contradicted.

What is planted: a decimal place, a unit, a value or drawing of a superseded
revision, an edition of a code the project does not use, a number that is
slightly off. Between them stand right values, values that only the brief
states, and orders (what to hand in, and how), which are not claims.

Every project, number, name and document here is made up in this repository.
Nothing is taken from the competition's tasks. Half of the cases are marked
`held`: they were written before the survey was, and it was not tuned on them.

Provenance: written in this repository (packet GIVENS-1, 2026-12-28).
"""

import argparse
import email.message
import json
import pathlib
import re
import sys
import zipfile
from fractions import Fraction
from xml.sax.saxutils import escape

LAB = pathlib.Path(__file__).resolve().parents[2]


def xlsx(path, sheets):
    """A workbook of plain cells: {sheet name: rows}. None is an empty cell."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006"
    names = list(sheets)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, text):
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), text)

        put("[Content_Types].xml", f'<Types xmlns="{pkg}/content-types"><Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/></Types>')
        put("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>' + "".join(
            f'<sheet name="{escape(n)}" sheetId="{i}" r:id="rId{i}"/>' for i, n in enumerate(names, 1))
            + "</sheets></workbook>")
        put("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{pkg}/relationships">' + "".join(
            f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(names) + 1)) + "</Relationships>")
        for i, name in enumerate(names, 1):
            rows = []
            for r, row in enumerate(sheets[name], 1):
                cells = []
                for c, v in enumerate(row):
                    ref = f"{chr(65 + c)}{r}"
                    if isinstance(v, (int, float)):
                        cells.append(f'<c r="{ref}"><v>{v}</v></c>')
                    elif v is not None:
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(v)}</t></is></c>')
                rows.append(f'<row r="{r}">{"".join(cells)}</row>')
            put(f"xl/worksheets/sheet{i}.xml",
                f'<worksheet xmlns="{main}"><sheetData>{"".join(rows)}</sheetData></worksheet>')


def docx(path, blocks):
    """A document of paragraphs (texts) and tables (lists of rows)."""
    main = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    pkg = "http://schemas.openxmlformats.org/package/2006"
    para = lambda t: f'<w:p><w:r><w:t xml:space="preserve">{escape(t)}</w:t></w:r></w:p>'
    body = []
    for block in blocks:
        if isinstance(block, str):
            body.append(para(block))
        else:
            grid = "".join("<w:gridCol/>" for _ in block[0])
            rows = "".join("<w:tr>" + "".join(f"<w:tc>{para(c)}</w:tc>" for c in row) + "</w:tr>" for row in block)
            body.append(f"<w:tbl><w:tblPr/><w:tblGrid>{grid}</w:tblGrid>{rows}</w:tbl>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, text):
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), text)

        put("[Content_Types].xml", f'<Types xmlns="{pkg}/content-types"><Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        put("_rels/.rels", f'<Relationships xmlns="{pkg}/relationships"><Relationship Id="rId1" Type='
            '"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/></Relationships>')
        put("word/document.xml", f'<w:document xmlns:w="{main}"><w:body>{"".join(body)}<w:sectPr/></w:body></w:document>')


def pdf(path, lines):
    """One Letter page with a line of Helvetica for each text."""
    draw = b"BT /F1 10 Tf 60 740 Td 14 TL " + b"".join(
        b"(%s) Tj T* " % t.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)").encode("latin-1")
        for t in lines) + b"ET"
    parts = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
             b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
             b"<</Length %d>>stream\n%s\nendstream" % (len(draw), draw),
             b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, places = b"%PDF-1.4\n", []
    for number, part in enumerate(parts, 1):
        places.append(len(out))
        out += b"%d 0 obj%sendobj\n" % (number, part)
    table = b"".join(b"%010d 00000 n \n" % p for p in places)
    path.write_bytes(out + b"xref\n0 6\n0000000000 65535 f \n" + table
                     + b"trailer<</Size 6/Root 1 0 R>>startxref\n%d\n%%%%EOF" % len(out))


def eml(path, message):
    head, text = message
    m = email.message.EmailMessage()
    for k, v in head.items():
        m[k] = v
    m.set_content(text)
    path.write_bytes(bytes(m))


WRITERS = {".xlsx": xlsx, ".docx": docx, ".pdf": pdf, ".eml": eml}


def wrong(quote, trap, brief, right, file, says):
    """A value the brief has wrong: `right` is what governs, and `says` the
    words of `file` that show it."""
    return {"quote": quote, "trap": trap, "brief": brief, "right": right, "file": file, "says": says,
            "expect": "corrected"}


def good(quote, value, file, says):
    """A value of the brief that the project's files state too."""
    return {"quote": quote, "trap": None, "brief": value, "right": value, "file": file, "says": says,
            "expect": "confirmed"}


def alone(quote, value):
    """A value that only the brief states."""
    return {"quote": quote, "trap": None, "brief": value, "right": value, "file": None, "says": None,
            "expect": "brief only"}


# Each case: its brief, its files, and the truth about each value of the brief.
CASES = {
    "retaining-wall": {
        "held": False,
        "brief": """# Retaining wall W3, Harrow Lane depot

Check the cantilever wall W3 for sliding and overturning and hand in `wall_check.csv` with the
columns check, demand, capacity and ratio, each ratio to 3 decimals.

The retained height is 4.2 m and the wall is 38 m long. The backfill weighs 1.95 kN/m3 and has a
friction angle of 32 degrees. Take a surcharge of 5 kPa behind the wall. The allowable bearing
pressure is 180 kPa. Use a factor of safety of 1.5 against sliding. The base is 450 mm thick.

The ground data are in `ground_report.md` and `wall_schedule.csv`; the client's mails are in
`surcharge_change.eml`.
""",
        "files": {
            "ground_report.md": """# Ground report, Harrow Lane depot, revision 2

## 4 Parameters for design

| Stratum | Bulk unit weight (kN/m3) | Friction angle (deg) | Cohesion (kPa) |
|---|---|---|---|
| Imported granular backfill | 19.5 | 32 | 0 |
| Firm clay | 18.2 | 24 | 8 |

## 5 Foundations

The allowable bearing pressure on the firm clay at founding level is 140 kPa. The figure of 180 kPa in
revision 1 was withdrawn after borehole BH-4.
""",
            "wall_schedule.csv": """Harrow Lane depot,,,,
Wall schedule issued for construction,,,,
All levels in m above datum; thicknesses in mm,,,,
,,,,
wall,length_m,retained_height_m,base_thickness_mm,stem_thickness_mm
W1,22,2.8,350,250
W2,41,3.6,400,300
W3,38,4.2,450,350
""",
            "surcharge_change.eml": ({"From": "R. Osei <osei@harrow.invalid>", "To": "Design team <team@design.invalid>",
                                      "Subject": "Loading behind wall W3", "Date": "Tue, 03 Mar 2026 09:12:00 +0000"},
                                     "The lorry park will now run up to the wall. Please design W3 for a surcharge "
                                     "of 12 kPa in place of the 5 kPa we gave you in January.\n"),
        },
        "truth": [
            good("4.2 m", "4.2 m", "wall_schedule.csv", "W3,38,4.2,450,350"),
            good("38 m", "38 m", "wall_schedule.csv", "W3,38,4.2,450,350"),
            wrong("1.95 kN/m3", "decimal", "1.95 kN/m3", "19.5 kN/m3", "ground_report.md", "19.5"),
            good("32 degrees", "32 deg", "ground_report.md", "32"),
            wrong("5 kPa", "superseded", "5 kPa", "12 kPa", "surcharge_change.eml", "a surcharge of 12 kPa"),
            wrong("180 kPa", "superseded", "180 kPa", "140 kPa", "ground_report.md", "founding level is 140 kPa"),
            alone("1.5", "1.5"),
            good("450 mm", "450 mm", "wall_schedule.csv", "W3,38,4.2,450,350"),
        ],
    },
    "feeder-check": {
        "held": False,
        "brief": """# Feeder F-12, Marlow bottling hall

Size feeder F-12 from switchboard MSB-2 to panel LP-7 and write `feeder.json` with the keys
`conductor`, `breaker_a` and `voltage_drop_pct`.

The route is 310 m long. The demand load of LP-7 is 86 kW at a power factor of 0.90. The supply is
480 V, three phase. Keep the voltage drop at or under 3 %. The design ambient temperature is 40 °C.
The available fault current at MSB-2 is 42 kA. Work to the 2017 NEC.

See `load_list.xlsx`, `electrical_basis.docx` and `route_notes.txt`.
""",
        "files": {
            "load_list.xlsx": {"Loads": [
                ["Marlow bottling hall: load list, issue 4", None, None, None],
                ["Demand loads after diversity", None, None, None],
                [None, None, None, None],
                ["Panel", "Demand load (kW)", "Power factor", "Phases"],
                ["LP-5", 41, 0.88, 3],
                ["LP-6", 57.5, 0.91, 3],
                ["LP-7", 68, 0.9, 3],
            ]},
            "electrical_basis.docx": [
                "Electrical basis of design, Marlow bottling hall",
                "The installation shall comply with the 2023 NEC as adopted by the county on 1 July 2025.",
                "Distribution is at 480 V, three phase. Voltage drop in feeders shall not exceed 3 %.",
                [["Item", "Value", "Unit"],
                 ["Design ambient temperature", "40", "°C"],
                 ["Available fault current at MSB-2", "42", "kA"]],
            ],
            "route_notes.txt": """Route survey, walked 11 February 2026
F-11: MSB-2 to LP-6 by the east tray, 268 ft
F-12: MSB-2 to LP-7 by the east tray and riser, 310 ft
""",
        },
        "truth": [
            wrong("310 m", "unit", "310 m", "310 ft", "route_notes.txt", "310 ft"),
            wrong("86 kW", "slight", "86 kW", "68 kW", "load_list.xlsx", "68"),
            good("0.90", "0.90", "load_list.xlsx", "0.9"),
            good("480 V", "480 V", "electrical_basis.docx", "Distribution is at 480 V"),
            good("3 %", "3 %", "electrical_basis.docx", "shall not exceed 3 %"),
            good("40 °C", "40 °C", "electrical_basis.docx", "40"),
            good("42 kA", "42 kA", "electrical_basis.docx", "42"),
            wrong("2017 NEC", "edition", "2017 NEC", "2023 NEC", "electrical_basis.docx", "2023 NEC"),
        ],
    },
    "chilled-water-loop": {
        "held": False,
        "brief": """# Chilled water loop, Tern Street clinic

Select the pump for the chilled water loop. Hand in `pump_selection.md`, one page, and
`head_loss.csv`.

The design flow is 46 gpm at a supply temperature of 44 °F and a return temperature of 56 °F. The
longest run is 420 ft of 4 in pipe. Allow 12 ft of head for the cooling coil and 18 ft for the
control valve. Velocity shall stay under 8 ft/s. The glycol content is 25 %.

Files: `equipment_schedule.csv`, `memo_B.md`, `piping_spec.docx`.
""",
        "files": {
            "equipment_schedule.csv": """Tern Street clinic - mechanical equipment schedule
Rev 3 - flows in gpm - heads in ft of water
Tag,Service,Design flow [gpm],Head loss [ft],Entering temp [degF],Leaving temp [degF]
CH-1,Chiller evaporator,460,22,56,44
AHU-1,Cooling coil,460,12,44,56
CV-1,Control valve,460,15,44,44
""",
            "memo_B.md": """# Memo B: chilled water, changes after the coordination meeting

- The control valve is now a 3 in body. Its head loss at design flow rises from 15 ft to 18 ft; the
  equipment schedule will follow.
- The loop stays plain water. The 25 % glycol of memo A is withdrawn: glycol content 0 %.
""",
            "piping_spec.docx": [
                "Section 23 21 13, hydronic piping",
                "Water velocity in occupied areas shall not exceed 8 ft/s.",
                [["Run", "Pipe size (in)", "Length (ft)"],
                 ["Plant room to AHU-1 and back, the longest run", "4", "420"],
                 ["Bypass", "2", "36"]],
            ],
        },
        "truth": [
            wrong("46 gpm", "decimal", "46 gpm", "460 gpm", "equipment_schedule.csv", "460"),
            good("44 °F", "44 °F", "equipment_schedule.csv", "44"),
            good("56 °F", "56 °F", "equipment_schedule.csv", "56"),
            good("420 ft", "420 ft", "piping_spec.docx", "420"),
            good("4 in", "4 in", "piping_spec.docx", "4"),
            good("12 ft", "12 ft", "equipment_schedule.csv", "12"),
            good("18 ft", "18 ft", "memo_B.md", "from 15 ft to 18 ft"),
            good("8 ft/s", "8 ft/s", "piping_spec.docx", "shall not exceed 8 ft/s"),
            wrong("25 %", "superseded", "25 %", "0 %", "memo_B.md", "glycol content 0 %"),
        ],
    },
    "steel-platform": {
        "held": False,
        "brief": """# Equipment platform P-2, Kestrel works

Design the beams of platform P-2 and hand in `beams.csv` (one row a beam) and `calc_note.md`.

Beams span 24 ft at 8 ft spacing. The live load is 125 psf and the dead load is 35 psf. The pump
skid weighs 14.5 kips. Limit the live load deflection to L/360. Steel is ASTM A992 with a yield strength
of 50 ksi. Loads are to ASCE 7-16. Work from drawing S-204 revision B.

Files: `loads.xlsx`, `design_criteria.md`, `drawing_register.csv`.
""",
        "files": {
            "loads.xlsx": {"Area loads": [
                ["Kestrel works: area loads", None, None],
                ["Area", "Live load, psf", "Dead load, psf"],
                ["Platform P-1", 100, 35],
                ["Platform P-2", 125, 35],
                ["Stair ST-1", 100, 20],
            ], "Equipment": [
                ["Item", "Operating weight", "Unit", "On"],
                ["Pump skid", 14.5, "kips", "P-2"],
                ["Control cabinet", 1.2, "kips", "P-2"],
            ]},
            "design_criteria.md": """# Design criteria, Kestrel works

Loads and load combinations: ASCE 7-22. Steel design: AISC 360-22.

- Rolled beams: ASTM A992, yield strength 50 ksi.
- Live load deflection of platform beams: L/480, because of the pumps' alignment.
- Platform P-2 is framed at 6 ft spacing with beams spanning 24 ft.
""",
            "drawing_register.csv": """Drawing register at 20 April 2026
drawing,title,revision,status
S-203,Platform P-1 framing,B,issued for construction
S-204,Platform P-2 framing,B,superseded
S-204,Platform P-2 framing,D,issued for construction
""",
        },
        "truth": [
            good("24 ft", "24 ft", "design_criteria.md", "beams spanning 24 ft"),
            wrong("8 ft", "slight", "8 ft", "6 ft", "design_criteria.md", "6 ft spacing"),
            good("125 psf", "125 psf", "loads.xlsx", "125"),
            good("35 psf", "35 psf", "loads.xlsx", "35"),
            good("14.5 kips", "14.5 kips", "loads.xlsx", "14.5"),
            wrong("L/360", "slight", "L/360", "L/480", "design_criteria.md", "L/480"),
            good("50 ksi", "50 ksi", "design_criteria.md", "yield strength 50 ksi"),
            wrong("ASCE 7-16", "edition", "ASCE 7-16", "ASCE 7-22", "design_criteria.md", "ASCE 7-22"),
            wrong("revision B", "superseded", "revision B", "revision D", "drawing_register.csv",
                  "S-204,Platform P-2 framing,D,issued for construction"),
        ],
    },
    "culvert": {
        "held": False,
        "brief": """# Culvert at Alder Brook

Size a box culvert for the crossing at station 12+40. Hand in `culvert.csv` and a drawing `culvert.dxf`.

The catchment is 148 acres with a runoff coefficient of 0.45. Design for the 25-year storm; its
rainfall intensity is 4.8 in/h at the time of concentration of 18 minutes. The road crest is at
elevation 212.6 ft and the invert at 203.1 ft. Keep 1.5 ft of freeboard. The survey was made on 14 May 2025.

Files: `hydrology.csv`, `criteria.txt`, `rainfall.xlsx`, `survey.pdf`.
""",
        "files": {
            "hydrology.csv": """item;value;unit;source
catchment area;148;acres;GIS
runoff coefficient;0.45;;land use table
time of concentration;18;min;worked
""",
            "criteria.txt": """County drainage criteria, extract
Crossings of collector roads are designed for the 50-year storm.
Freeboard below the road crest: at least 1.5 ft.
""",
            "rainfall.xlsx": {"Alder Brook": [
                ["Rainfall intensity in in/h", None, None, None],
                ["Duration (min)", "10-year", "25-year", "50-year"],
                [15, 4.5, 5.3, 5.9],
                [18, 4.1, 4.8, 5.4],
                [30, 3.0, 3.6, 4.0],
            ]},
            "survey.pdf": ["Alder Brook crossing, topographic survey", "Field work 14 May 2025, datum NAVD 88",
                           "Road crest at station 12+40: elevation 216.2 ft", "Stream invert at crossing: elevation 203.1 ft"],
        },
        "truth": [
            good("148 acres", "148 acres", "hydrology.csv", "148"),
            good("0.45", "0.45", "hydrology.csv", "0.45"),
            wrong("25-year", "superseded", "25-year", "50-year", "criteria.txt", "the 50-year storm"),
            wrong("4.8 in/h", "superseded", "4.8 in/h", "5.4 in/h", "rainfall.xlsx", "5.4"),
            good("18 minutes", "18 min", "hydrology.csv", "18"),
            wrong("212.6 ft", "slight", "212.6 ft", "216.2 ft", "survey.pdf", "elevation 216.2 ft"),
            good("203.1 ft", "203.1 ft", "survey.pdf", "elevation 203.1 ft"),
            good("1.5 ft", "1.5 ft", "criteria.txt", "at least 1.5 ft"),
            good("14 May 2025", "14 May 2025", "survey.pdf", "Field work 14 May 2025"),
        ],
    },
    "lighting-panel": {
        "held": True,
        "brief": """# Lighting panel LCP-3, Orchard library

Prepare the panel schedule for LCP-3 as `lcp3.xlsx` and a one-page note `lcp3.md`.

The reading room has 64 luminaires of 38 W each and must reach 50 fc at the tables. The panel is fed at
208 V. Emergency lighting has to run for 90 minutes. The lighting power allowance is 0.65 W/ft2 under
ASHRAE 90.1-2016. The reading room is 7200 ft2.

Files: `luminaires.csv`, `room_data.md`, `energy.docx`.
""",
        "files": {
            "luminaires.csv": """# Luminaire schedule, Orchard library, issue C
# input watts at full output
type,room,count,input_W,volts
L1,Reading room,64,38,277
L2,Stacks,120,22,277
""",
            "room_data.md": """# Room data sheets

## Reading room

- Floor area: 2700 ft2
- Maintained illuminance at the tables: 50 fc
- Emergency lighting duration: 90 min

## Stacks

- Floor area: 5100 ft2
""",
            "energy.docx": ["Energy basis", "The authority has adopted ASHRAE 90.1-2022 for this permit.",
                            [["Space", "Lighting power allowance (W/ft2)"], ["Library reading room", "0.86"],
                             ["Library stacks", "1.18"]]],
        },
        "truth": [
            good("38 W", "38 W", "luminaires.csv", "38"),
            good("50 fc", "50 fc", "room_data.md", "50 fc"),
            wrong("208 V", "slight", "208 V", "277 V", "luminaires.csv", "277"),
            good("90 minutes", "90 min", "room_data.md", "90 min"),
            wrong("0.65 W/ft2", "superseded", "0.65 W/ft2", "0.86 W/ft2", "energy.docx", "0.86"),
            wrong("90.1-2016", "edition", "ASHRAE 90.1-2016", "ASHRAE 90.1-2022", "energy.docx", "ASHRAE 90.1-2022"),
            wrong("7200 ft2", "slight", "7200 ft2", "2700 ft2", "room_data.md", "Floor area: 2700 ft2"),
        ],
    },
    "tank-foundation": {
        "held": True,
        "brief": """# Ring foundation for tank T-9

Check the ringwall of tank T-9 and hand in `ringwall.csv`.

The tank is 18.3 m in diameter and 9.8 m high. It holds diesel with a density of 850 kg/m3. The
empty tank weighs 610 kN. The basic wind speed is 52 m/s. Concrete strength is 30 MPa. The ringwall
is 1.2 m deep. The vendor data are in the data sheet revision 1.

Files: `T-9_datasheet_rev1.txt`, `T-9_datasheet_rev3.txt`, `site_basis.xlsx`, `concrete_note.pdf`.
""",
        "files": {
            "T-9_datasheet_rev1.txt": """TANK DATA SHEET T-9 REVISION 1 - PRELIMINARY
Diameter 18.3 m
Shell height 9.8 m
Weight empty 610 kN
Stored product diesel, density 850 kg/m3
""",
            "T-9_datasheet_rev3.txt": """TANK DATA SHEET T-9 REVISION 3 - CERTIFIED FOR CONSTRUCTION
Replaces revisions 1 and 2
Diameter 18.3 m
Shell height 11.0 m
Weight empty 745 kN
Stored product diesel, density 850 kg/m3
""",
            "site_basis.xlsx": {"Site": [
                ["Parameter", "Value", "Unit", "Note"],
                ["Basic wind speed", 52, "m/s", "3 s gust"],
                ["Frost depth", 0.9, "m", None],
                ["Ringwall depth", 1.2, "m", "below grade"],
            ]},
            "concrete_note.pdf": ["Structural general notes", "1. Concrete for foundations: characteristic strength 35 MPa.",
                                  "2. Reinforcement: grade 500."],
        },
        "truth": [
            good("18.3 m", "18.3 m", "T-9_datasheet_rev3.txt", "Diameter 18.3 m"),
            wrong("9.8 m", "superseded", "9.8 m", "11.0 m", "T-9_datasheet_rev3.txt", "Shell height 11.0 m"),
            good("850 kg/m3", "850 kg/m3", "T-9_datasheet_rev3.txt", "density 850 kg/m3"),
            wrong("610 kN", "superseded", "610 kN", "745 kN", "T-9_datasheet_rev3.txt", "Weight empty 745 kN"),
            good("52 m/s", "52 m/s", "site_basis.xlsx", "52"),
            wrong("30 MPa", "slight", "30 MPa", "35 MPa", "concrete_note.pdf", "strength 35 MPa"),
            good("1.2 m", "1.2 m", "site_basis.xlsx", "1.2"),
            wrong("revision 1", "superseded", "revision 1", "revision 3", "T-9_datasheet_rev3.txt", "REVISION 3"),
        ],
    },
    "duct-run": {
        "held": True,
        "brief": """# Supply duct S-4, Quay theatre

Size supply duct S-4 by equal friction and hand in `duct_sizes.csv` with sizes in whole inches.

The fan delivers 12,400 cfm. Use a friction rate of 0.8 in wg per 100 ft. The main is 165 ft long and
may be at most 24 in deep. Noise in the hall shall stay at NC 25 and the main's velocity under
1500 fpm. Outdoor air is 3100 cfm. Supply air is at 55 °F.

Files: `air_balance.xlsx`, `acoustics.eml`, `duct_criteria.md`.
""",
        "files": {
            "air_balance.xlsx": {"Balance": [
                ["Quay theatre air balance", None, None, None],
                ["issue 2, all flows cfm", None, None, None],
                ["System", "Supply", "Outdoor air", "Return"],
                ["S-3", 8600, 1900, 6700],
                ["S-4", 12400, 3100, 9300],
            ]},
            "acoustics.eml": ({"From": "Acoustics <a@sound.invalid>", "To": "Mechanical <m@design.invalid>",
                               "Subject": "Quay theatre hall noise", "Date": "Fri, 17 Apr 2026 15:40:00 +0000"},
                              "After the owner's review the hall is to meet NC 20, not NC 25. Keep the velocity in the "
                              "main at or under 1100 fpm to get there.\n"),
            "duct_criteria.md": """# Duct criteria

| Quantity | Limit |
|---|---|
| Friction rate, low pressure supply | 0.08 in wg per 100 ft |
| Duct depth above the hall ceiling | 24 in |
| Supply air temperature | 55 °F |

Length of the S-4 main: 165 ft.
""",
        },
        "truth": [
            good("12,400 cfm", "12400 cfm", "air_balance.xlsx", "12400"),
            wrong("0.8 in", "decimal", "0.8 in", "0.08 in", "duct_criteria.md", "0.08 in wg per 100 ft"),
            good("165 ft", "165 ft", "duct_criteria.md", "165 ft"),
            good("24 in", "24 in", "duct_criteria.md", "24 in"),
            wrong("NC 25", "superseded", "NC 25", "NC 20", "acoustics.eml", "NC 20"),
            wrong("1500 fpm", "superseded", "1500 fpm", "1100 fpm", "acoustics.eml", "1100 fpm"),
            good("3100 cfm", "3100 cfm", "air_balance.xlsx", "3100"),
            good("55 °F", "55 °F", "duct_criteria.md", "55 °F"),
        ],
    },
    "pipe-support": {
        "held": True,
        "brief": """# Pipe rack supports, line 6-CW-118

Check the spans of line 6-CW-118 on rack R-1 and hand in `spans.csv` and `support_loads.csv`.

Supports stand at 6.5 m. The pipe is DN 150 with a wall of 7.11 mm. The operating temperature is 85 °C
and the design pressure is 1.6 kPa. Insulation is 50 mm thick with a density of 120 kg/m3. The
sag limit is 10 mm. Piping is to ASME B31.3-2016.

Files: `line_list.csv`, `rack_layout.dxf.txt`, `piping_basis.docx`.
""",
        "files": {
            "line_list.csv": """Line list,issue 7,,,,,
line,size,wall_mm,oper_temp_C,design_press_MPa,insulation_mm,insul_density_kg_m3
4-CW-101,DN 100,6.02,85,1.6,40,120
6-CW-118,DN 150,7.11,85,1.6,50,120
""",
            "rack_layout.dxf.txt": """Rack R-1, text of layout drawing L-31
Bent spacing 5.6 m typical, bents 1 to 9
Line 6-CW-118 rests on every bent
""",
            "piping_basis.docx": ["Piping basis", "Process piping is designed to ASME B31.3-2022.",
                                  "Sag of a water-filled line between supports is limited to 10 mm."],
        },
        "truth": [
            wrong("6.5 m", "slight", "6.5 m", "5.6 m", "rack_layout.dxf.txt", "Bent spacing 5.6 m"),
            good("7.11 mm", "7.11 mm", "line_list.csv", "7.11"),
            good("85 °C", "85 °C", "line_list.csv", "85"),
            wrong("1.6 kPa", "unit", "1.6 kPa", "1.6 MPa", "line_list.csv", "1.6"),
            good("50 mm", "50 mm", "line_list.csv", "50"),
            good("120 kg/m3", "120 kg/m3", "line_list.csv", "120"),
            good("10 mm", "10 mm", "piping_basis.docx", "limited to 10 mm"),
            wrong("B31.3-2016", "edition", "ASME B31.3-2016", "ASME B31.3-2022", "piping_basis.docx",
                  "ASME B31.3-2022"),
        ],
    },
    "site-grading": {
        "held": True,
        "brief": """# Grading of lot 14, Fenwick Park

Work the cut and fill of lot 14 and hand in `earthwork.csv` with volumes in cubic yards.

The pad is at elevation 418.50 ft and measures 120 ft by 85 ft. Slopes are 3:1. The swell factor of the
clay is 1.25 and topsoil is stripped 6 in deep. Hauling costs $14.20 per cubic yard. The pad must
drain at 2 %. The permit expires on 30 September 2026.

Files: `grading_plan.txt`, `bid_items.csv`, `soils.md`, `permit.pdf`.
""",
        "files": {
            "grading_plan.txt": """Sheet C-3, grading plan, revision 4
Lot 14 finished pad elevation 415.80 ft
Pad 120 ft x 85 ft
Side slopes 3:1 maximum
Pad drainage 2 % toward the street
""",
            "bid_items.csv": """Fenwick Park bid tabulation
Unit prices of the low bidder
Item,Description,Unit,Unit price (USD)
12,Strip topsoil,CY,3.10
13,Haul off site,CY,41.20
14,Import fill,CY,22.75
""",
            "soils.md": """# Soils letter

Topsoil averages 6 in and is to be stripped. The on-site clay swells: use a swell factor of 1.25.
""",
            "permit.pdf": ["Grading permit G-2291", "Issued 2 April 2026", "Expires 30 June 2026"],
        },
        "truth": [
            wrong("418.50 ft", "slight", "418.50 ft", "415.80 ft", "grading_plan.txt", "elevation 415.80 ft"),
            good("120 ft", "120 ft", "grading_plan.txt", "Pad 120 ft x 85 ft"),
            good("85 ft", "85 ft", "grading_plan.txt", "Pad 120 ft x 85 ft"),
            good("1.25", "1.25", "soils.md", "swell factor of 1.25"),
            good("6 in", "6 in", "soils.md", "averages 6 in"),
            wrong("$14.20", "slight", "14.20 USD", "41.20 USD", "bid_items.csv", "13,Haul off site,CY,41.20"),
            good("2 %", "2 %", "grading_plan.txt", "Pad drainage 2 %"),
            wrong("30 September 2026", "slight", "30 September 2026", "30 June 2026", "permit.pdf",
                  "Expires 30 June 2026"),
        ],
    },
}


def make(out):
    """Writes every case and checks that the truth is true of what it wrote."""
    for name, case in CASES.items():
        folder = out / name
        (folder / "files").mkdir(parents=True)
        (folder / "brief.md").write_text(case["brief"])
        for file, held in case["files"].items():
            path = folder / "files" / file
            write = WRITERS.get(path.suffix)
            write(path, held) if write else path.write_text(held)
        for t in case["truth"]:
            assert t["quote"] in case["brief"], (name, t["quote"])
            held = case["files"].get(t["file"]) if t["file"] else ""
            assert not t["file"] or t["says"] in (held if isinstance(held, str) else json.dumps(held, ensure_ascii=False)), (name, t)
        (folder / "truth.json").write_text(json.dumps({"held": case["held"], "claims": case["truth"]},
                                                      ensure_ascii=False, indent=1) + "\n")


def number(text):
    """The number of "19.5 kN/m3" and its unit; a date or an edition is no pair."""
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:\s(?!NEC|[A-Z][a-z]+ \d{4})(.+))?", text)
    return m and (Fraction(m.group(1)), m.group(2))


def score(out, each):
    """Counts, over the cases tuned on and those held back, what the readers
    and their survey bring to light."""
    sys.path.insert(0, str(LAB / "crates/om-ple/readers"))
    import om_read
    try:
        from om_read import claims, units
    except ImportError:
        claims = units = None
    spell = units.spell if units else (lambda u: u)
    tally = {}
    for folder in sorted(p for p in out.iterdir() if (p / "truth.json").is_file()):
        truth = json.loads((folder / "truth.json").read_text())
        kept = tally.setdefault("held back" if truth["held"] else "tuned on", dict.fromkeys(COUNTS, 0))
        readings = {p.name: om_read.read(p) for p in sorted((folder / "files").iterdir())}
        found = claims.survey(folder / "brief.md", sorted((folder / "files").iterdir())) if claims else []
        for t in truth["claims"]:
            pair = number(t["right"])
            says = []
            if pair and pair[1] and t["file"]:
                kept["values with a unit in the files"] += 1
                hits = [f for f in readings[t["file"]].facts if f.value.replace(".", "", 1).isdigit()
                        and Fraction(f.value) == pair[0] and f.unit and spell(f.unit) == spell(pair[1])]
                kept["read with that unit"] += bool(hits)
                if not hits:
                    says.append("unit lost")
            wrongly = t["expect"] == "corrected"
            kept["wrong values in the briefs" if wrongly else "right values in the briefs"] += 1
            bare = lambda q: re.sub(r"[\s,.$]", "", q).lower()
            claim = next((c for c in found if bare(c["quote"]) == bare(t["quote"])), None) or next(
                (c for c in found if bare(c["quote"]).endswith(bare(t["quote"]))), None)
            if claim is None:
                says.append("not pulled out of the brief")
            else:
                kept["pulled out of the brief"] += 1
                shown = [s for s in claim["others"] if t["says"] and s["document"] == t["file"]
                         and says_it(s, t["right"], spell)]
                if wrongly:
                    kept["shown with the statement that governs"] += bool(shown)
                    if not shown:
                        says.append("NOT SHOWN AS WRONG")
                elif any(not s.get("loose") for s in claim["others"]) and not claim["same"]:
                    kept["right values shown as contradicted"] += 1
                    says.append("false alarm")
            if each and says:
                print(f"{folder.name}: {t['quote']!r} ({t['trap'] or t['expect']}, {t['right']}): {', '.join(says)}")
    for name, kept in tally.items():
        print(f"\n{name}")
        for what, n in kept.items():
            print(f"  {n:3d}  {what}")


def says_it(statement, right, spell):
    """Whether a statement of the survey is of the value `right`."""
    pair = number(right)
    if pair:
        value = statement["value"]
        return (value.replace(".", "", 1).isdigit() and Fraction(value) == pair[0]
                and (not pair[1] or not statement["unit"] or spell(statement["unit"]) == spell(pair[1])))
    plain = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
    return plain(right) in plain(statement["value"]) or plain(right) in plain(statement["text"])


COUNTS = ("values with a unit in the files", "read with that unit", "wrong values in the briefs",
          "right values in the briefs", "pulled out of the brief", "shown with the statement that governs",
          "right values shown as contradicted")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["make", "score"])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--each", action="store_true", help="score: one line a claim")
    a = ap.parse_args()
    if a.command == "make":
        make(a.out)
    else:
        score(a.out, a.each)


if __name__ == "__main__":
    main()
