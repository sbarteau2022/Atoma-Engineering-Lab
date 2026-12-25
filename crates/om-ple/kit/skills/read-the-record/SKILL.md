---
name: read-the-record
description: How to read the documents of a task - PDF, scan, workbook, Word, drawing, model, mail, table - and rule on which one governs. Use in phase 1.
---
# Read the record

    python3 bench/facts.py read INPUTS WORK/facts.jsonl     # tables, prose, JSON
    python -m om_read FILE --render-dir DIR > r.json         # PDF, XLSX, DOCX, DXF, EML
    python3 bench/facts.py take INPUTS WORK/facts.jsonl r.json...
    python3 bench/facts.py find WORK/facts.jsonl WORD...

Every fact has an id, the place it stands and the source's own characters. Anything the readers could not read is `unread`; settle each in `rulings.json`, by looking at it or by saying why it does not matter.

## Which document governs

Rule on every document: `governs`, `supports`, `not-in-force`, `other-scope`, with a reason taken from the documents.
1. The brief's own order of precedence, when it gives one.
2. Else the contract's or criteria's order of precedence.
3. Later revision over earlier, by the revision block and issue date, not the file's name or date.
4. An addendum, RFI answer or signed change over the sheet it changes, only for what it names.
5. Specific over general; the stricter where the text says so.
If two documents in force still differ, take neither in silence: say both values, which you used and why. Many tasks are graded on naming the conflict.

## By kind of document

- **PDF with text.** Table columns shift when a cell is empty: check a row against the page picture. Headers, notes under a table and footnote marks change values. Look for text that is there and hidden, and for annotations.
- **Scan or picture.** No text layer means no facts: view the page. Read each number twice, at higher zoom the second time. 1/7, 3/8, 5/6, a lost point and a lost minus are the usual slips. Check with a sum or a second sheet.
- **Fractions.** A copied "9 1/2" becomes "91/2". Compare with the metric value beside it and put the reading in `readings`.
- **Workbook.** A cell has a stored value and a formula, and they can differ: the brief says which counts. Look at hidden rows, columns and sheets, merged heads, units in the head, numbers stored as text, and a total that leaves out a row.
- **Word.** Tracked changes, comments, headers, footers and text boxes are part of it. A template's empty field is a requirement.
- **DXF.** Read the units and the layer list first. Take geometry from the entity, the label from the dimension text; when they differ the text may have been typed over: report it. Blocks have a scale and a rotation.
- **IFC.** Read the unit assignment, then placements, which are relative to a parent. A quantity set can be older than the geometry.
- **CSV.** Count rows read against lines in the file. A quoted line break, an empty cell that means "same as above" and an id with a leading zero get lost.
- **Mail.** Who says it and with what authority, and whether a later mail takes it back.
- **Marked "superseded", "void", "for reference", "draft", "other scope".** Never a source of a given. Say in the package that it was seen and not used, if the brief asks which governs.

## Words that change a number

nominal and actual, gross and net, allowable and ultimate, service and factored, average and peak, coincident and not, each and total, clear and centre to centre, inside and outside diameter, gauge and absolute, line to line and line to neutral, rated and derated, calendar and working days, "up to" and "up to and including".

A pair such as 480Y/277 V is one rating. "2/0" is a wire size, not a fraction. "NFPA 90A" is a title, not ninety amperes.
