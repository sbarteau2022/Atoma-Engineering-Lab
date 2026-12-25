---
name: structural
description: Structural engineering - gravity, wind, seismic, foundations, connections, document review. Practices, checks, known failures and tools. Use with engineering-givens.
---
# Structural

## Best practice

1. Write the design basis first: code and edition the record adopts, ASD or LRFD, risk category, loads, combinations, materials, serviceability limits. One line each with its clause.
2. Follow the load path in both directions, down and sideways: deck, beam, girder, column, footing, soil; then diaphragm, chord, collector, brace or wall, anchorage, soil.
3. For every element check strength, stability, stiffness and the connection. The connection is most often the one left out.
4. Envelope all combinations, including uplift with the least dead load. Say which governs each element.
5. Work one governing element fully by a second method before using a table or a program for the rest.
6. Schedules, plans and calculations carry the same marks and values. Compare them by program, not by eye.

## Givens to look for

- Nominal or design strength: which one does the vendor's table give, and was the safety or resistance factor already applied?
- Deck and diaphragm tables: span condition, support spacing, fastener pattern, gauge, filled or bare, and the notes under the table.
- Wind: basic speed and its basis, exposure by direction, height, enclosure, internal pressure of both signs, zones at corners and edges.
- Seismic: site class, the design accelerations, system factors, weight that counts, accidental torsion, higher forces for collectors.
- Soil: net or gross allowable pressure, the increase allowed for short loads, frost depth, groundwater, settlement limit.
- Concrete: strength at the age the load comes, not at 28 days, when something is stripped or stressed early.

## Edge cases

Unbalanced and drifted snow; ponding; uplift at a light corner; openings and re-entrant corners in a diaphragm; one bay longer than the table; a column between two footings; eccentric footing at a property line; different levels of adjacent footings; a member that changes sign in one combination; temporary state with the brace not yet in; fire with protection lost.

## Known failures

- **Hyatt Regency** (NBS BSS 143): the connection, not the beam. Recalculate after any change of detail.
- **FIU** (NTSB HAR-19/02) and **I-35W** (NTSB HAR-08/03): the node, and load during work on the structure.
- **Skyline Plaza** (NBS BSS 94): forms taken out too early, shear failure round the columns, progressive collapse.
- **L'Ambiance Plaza** (NBSIR 87-3640): a lifting collapse. Read the report for a lift-slab or jacking task.

## Mistakes seen in packages of this kind

ASD load against LRFD strength; the seismic factor used twice; area load times the wrong tributary width; a table read at the next span down instead of up; plf and psf mixed; total and per-side fasteners mixed; a superseded criteria volume used because its number was easy to find; a check of the platform's strength and not of its gaps.

## Tools

Must have: PDF text and page pictures, PDF annotations for review tasks, workbook reader and writer, DXF reader and writer, linear algebra for the second solution, an exact search for least-cost designs. The list with its smoke tests is `structural` in `bench/allocations.json`. Never: any network tool.
