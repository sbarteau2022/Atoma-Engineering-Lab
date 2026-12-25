---
name: electrical
description: Electrical engineering - low and medium voltage distribution, interconnection of generation, takeoff, specifications. Practices, known failures and tools. Use with engineering-givens.
---
# Electrical

## Best practice

1. Start at the single-line diagram. Give every node its voltage, phases, grounding, available fault current and source.
2. Size in this order and keep each step's result: load, continuous and other factors the governing code asks for, overcurrent device, conductor ampacity with every correction, terminal temperature limit, voltage drop, fault duty, equipment grounding, raceway fill. The largest result governs; say which step it was.
3. The adopted code text is often not in the record. Use the tables that are there, name the clause you could not read, and put it in open.md. Do not recite code tables from memory.
4. Interconnection: work through the screens in their own order with the utility's own data. Record pass, fail or not enough data for each one with its number. A failed screen leads to the next study, not to a refusal.
5. Takeoff: count each sheet twice by different routes (by room, by symbol). Reconcile with the schedule. Record every device's place, so that a wrong count can be found.
6. A letter to a customer states what is approved, what is not, what must come next and by whom.

## Givens from public documents (read the project's own first)

- **UFC 3-501-01, 27 Nov 2024, 3-2.7** (only for work under the UFC): total voltage drop at most 5 percent, feeders and service together at most 3 percent, branch circuits at most 3 percent, cumulative; a phase conductor made larger for voltage drop makes the equipment grounding conductor larger. Earlier editions used 2 and 3 percent: check the edition.
- **FERC small generator procedures (SGIP) 2.2.1.2**: total generation on a line section at most 15 percent of its annual peak load as most recently measured. The section is bounded by automatic sectionalizing devices or the end of the line. A supplemental review looks at 100 percent of minimum load (2.4.4.1). The utility's own tariff wins.

## Givens to look for

Line to line or line to neutral; kW or kVA, and the power factor; ac or dc rating of an inverter, nameplate or limited export; ampacity at which conductor and ambient temperature and how many conductors; resistance ac or dc and at what temperature; one-way or loop length; aluminium or copper; size from 1/0 upward is another scale than AWG 1 and down; daytime minimum load or absolute minimum; generation already connected and already queued.

Voltage drop: the single-phase circuit uses the loop length, the balanced three-phase circuit the one-way length and the square root of three. Use the record's formula if it gives one.

## Edge cases

Harmonics loading the neutral; parallel sets with unequal length; motor starting and generator step load; high ambient on a roof; cable pulled past its tension or sidewall limit at the last bend, and in the other pulling direction; reverse power through a regulator; islanding with a closely matched load; reclosing onto generation; loss of one source of two; flood level at the switchgear; fire and the circuits that must live through it.

## Known failures

- **14 August 2003 blackout** (US-Canada Task Force, 2004): operators had lost sight of the state of their system, and lines touched trees that had not been kept clear. *Data that has stopped changing is a fault, not a quiet day.*

## Mistakes seen in packages of this kind

A table's 90 degree column used at 75 degree terminals; correction factors applied to the wrong base; existing generation left out of the aggregate; peak load of the feeder used for the line section; a device in the legend and not on the plan counted; an addendum's change missed; a live formula asked for and a value given, or the other way round; an equipment certificate for another model or firmware.

## Tools

Must have: PDF text and page pictures, workbook reader and writer (interval data, stored values and formulas), Word reader and writer, DXF reader for lengths, XML reader. Where the task has applications (case tracking, mail, database), `mcp_find` and `mcp_call`: read a record back after every write. The list with its smoke tests is `electrical` in `bench/allocations.json`. Never: any network tool.
