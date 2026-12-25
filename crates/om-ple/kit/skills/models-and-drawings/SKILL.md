---
name: models-and-drawings
description: Making and checking the deliverable files - DXF, IFC, workbook, Word, PDF, CSV, JSON, archive. Use when a package holds any of them.
---
# Models, drawings and files

## All of them

1. The brief's file names, columns, units and tokens to the letter. Put them in `contract.json` first.
2. Write each file with a program from the workbook's lines, so that a changed value changes everywhere.
3. Close it, open it again with another reader and check that. A file that was never opened again is not checked.
4. The same mark, value and revision in every file. Compare by program.
5. Render every page and drawing to a picture and look: clipped text, overlaps, empty pages, wrong scale.
6. Same inputs, same bytes: no clock time or random id in a file unless it is asked for.

## By kind

- **DXF.** Set units in the header. Layers as the standard names them. Text height fits the plot scale. Dimensions measure the drawn geometry. Closed outlines are closed. Run the audit of the library.
- **IFC.** Schema and view as asked. One project, one unit assignment, one spatial tree (site, building, storey). Every element placed, contained and typed; ids unique. Relations point both ways. Recompute boxes from the written file, then test clashes, clearances and access on those, not on your own variables.
- **Routing.** Fix gravity lines and large ducts first, then the rest by size. Check insulation, hangers and access, not only bare pipes. Clearance is measured between surfaces.
- **Workbook.** Live formulas or stored values as asked. A library that writes formulas does not compute them: if stored values are read, compute and store them. No external links, no error cells, units in the heads.
- **Word.** Fill the supplied template and keep its styles, headers and fields. Every field answered or marked as left for the signer. Outcome first, then basis, then what is open.
- **PDF.** Fonts embedded, text searchable, sheets in order, revision block on each reissued sheet.
- **CSV and JSON.** UTF-8, one header, a point as the decimal mark, no thousands marks, keys unique, no NaN.
- **Archive.** Files at the root unless told otherwise, only the asked ones, checked by unpacking.

## Edge cases

A mark with a slash or a leading zero that a spreadsheet turns into a date or a number; mirrored blocks; metres written where the schema says millimetres; text that fits on your screen and not in the reader's font; a formula that needs a newer program; an element exactly on a storey line; two elements touching (contact is not a clash unless the brief says so).

## Never

A drawn seal, a signature, a stamp that says "approved", an invented drawing number or checker's initials. Leave the box and say who fills it.
