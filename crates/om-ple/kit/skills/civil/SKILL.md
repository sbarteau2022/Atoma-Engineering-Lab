---
name: civil
description: Civil and geotechnical engineering - site, earthwork, foundations on soil, shoring, drainage, estimates of public work. Practices, known failures and tools. Use with engineering-givens.
---
# Civil and geotechnical

## Best practice

1. Fix the datum, coordinate system and foot before the first elevation is used. State them.
2. Draw the ground as the borings show it: layers, groundwater, date read, and what lies between borings and is guessed.
3. Total or effective stress, drained or undrained: choose by soil and by how long the load stands. Say which.
4. Drainage: area, runoff method the authority accepts, time of concentration, design storm, tailwater, then capacity, freeboard and where the water goes when it is exceeded.
5. Acceptance of fill or concrete: every test tied to a place, a lift, a date, a method and the reference curve of that same material. Check the number of tests against the specified frequency before judging the results.
6. Quantities: say how each is measured and what the pay item includes. Take it off twice by different routes.

## Givens from public rules (read the project's own edition first)

Excavation, 29 CFR 1926.651 and .652:
- a protective system is needed unless the cut is in stable rock, or less than 5 ft deep and a competent person finds no sign of a cave-in
- a way out in trenches 4 ft deep or more, within 25 ft of lateral travel
- spoil and equipment at least 2 ft from the edge
- the air is tested before entry over 4 ft deep where a hazard could be expected

## Givens to look for

Moist, dry or saturated unit weight; optimum moisture and which compaction test, standard or modified; percent compaction or relative density, they are not the same; blow counts raw or corrected; undrained strength or cohesion; net or gross bearing; Manning's n and its units constant; pipe size inside; slope as ratio, percent or degrees; bank, loose or compacted volume.

## Edge cases

Groundwater higher than on the boring date; surcharge from traffic, spoil or a crane at the edge; a dewatering pump that stops; soft layer below the footing's depth of influence; mixed fill; frost; a storm larger than the design storm; blocked inlet or outlet; erosion below a spillway; utilities crossing the cut; the stage before the lowest brace is in.

## Known failures

- **Oroville spillway** (Independent Forensic Team, 2018): no single root cause. Water went through joints and cracks, uplift lifted the slab, and the rock below was weaker and more erodible than the record assumed. *Check what is under the slab and re-read old assumptions as claims, not facts.*
- **FIU** (NTSB HAR-19/02) for any crossing: stop traffic and load when a structure under construction cracks.

## Mistakes seen in packages of this kind

A test compared with the wrong reference curve; failing test left out of the average; retest without the rework between; design sheet and sealed revision disagree and only one is quoted; earth pressure of the active case for a wall that may not move; peak flow from one storm and capacity from another; a unit price from another year or region with no adjustment said; bond and mobilization taken on a subtotal that already holds them.

## Tools

Must have: PDF text and page pictures (boring logs and plans are pictures), workbook reader and writer, Word reader and writer for the house form, DXF reader, root finding. The list with its smoke tests is `civil` in `bench/allocations.json`. Never: any network tool.
