---
name: run-a-task
description: The workflow for one engineering task, from the brief to the archive handed in. Read first, before any document of the task is opened.
---
# Run a task

Eight phases. `flow.py` opens and closes them; a phase closes when its gate finds nothing, not when you think it is done. All programs are in the `bench` folder beside this kit.

    python3 bench/flow.py WORK open INPUTS OUTPUTS BRIEF CATEGORY[,CATEGORY]
    python3 bench/flow.py WORK next      # what the open phase wants
    python3 bench/flow.py WORK close     # try the gate; it prints each fault

WORK is outside INPUTS and OUTPUTS. CATEGORY is structural, civil, electrical or mechanical.

## The phases

0. **Smoke.** Use every tool of the category once. Nothing outside the task may answer: you have no internet and need none. What the record does not hold is an open question, never a memory.
1. **Audit.** `facts.py read INPUTS WORK/facts.jsonl`, then read the whole brief and each document in force yourself. Write `rulings.json`, `edges.json` and the requirements of `contract.json` in the words of the brief. See the skill read-the-record.
2. **Givens.** Enter every value a result rests on with `calc.py`, its source the id of a fact.
3. **Plan.** Finish `contract.json`: files, columns, programs that check the engineering, and for each program a fault it must catch. Put a complete first package in OUTPUTS now, however rough.
4. **Work.** Improve the package in place. It stays complete at every moment, so running out of time never means handing in nothing.
5. **Review.** Second route for every line of the workbook. Then attack (below).
6. **Integrate.** Everything again on the assembled whole.
7. **Hand over.** `open.md` says what is not known. The archive is unpacked and checked from disk.

## The loops inside a phase

- **Work loop**: change one thing, run the one check it touches, keep it or take it back. Whole contract at the end of the loop, not at each step.
- **Two strikes**: the same fault twice stops you. Write `flow.py WORK redesign "what is done differently"`. A third try of the same idea is not a redesign.
- **Back edge**: when a later phase shows an earlier one was wrong, `flow.py WORK reopen N "why"`. Do not patch round it.
- **Optimise last**: if a cost or time is scored, first make every hard rule hold, then lower the cost with the checks running.

## The attack (phase 5)

Try each, and write it in `findings.json` even when it finds nothing:
1. Read the package cold against the brief, as the grader would, clause by clause.
2. For every sentence that binds, ask what the grader would measure, and measure it.
3. Take the member, day or line closest to each limit and work it by hand of the workbook.
4. Try both sides of every boundary: at the limit, one step past it.
5. Look for a duty that is in the text and in no check. This is the miss that cost most when the workflow was first tried: every number was right and one clause was never applied.

## What a sentence that binds needs

Each `shall`, `must`, `no more than` of a document in force gets a ruling in `rulings.json`:

    "clauses": [
      {"id": "rules/x.md#L69.d0", "status": "applies", "by": "verify"},
      {"from": "rules/x.md#L231.d1", "to": "rules/x.md#L416.d0", "status": "not-applicable",
       "reason": "no hoist on this job", "heading": "words standing above the first of them"}]

What applies is ruled one at a time and its number becomes a given. If the number was entered from another place, say where in `numbers_elsewhere`. Write `by` only when that program really compares that number.

## Never

- a number in prose that no document, table or workbook line holds
- arithmetic in your head, rounding included; "at least" is rounded down, "at most" up
- a name, licence, seal, signature, approval or test result that the record does not give: leave the field for the person who signs
- a file changed in INPUTS; a scratch file in OUTPUTS
- an answer fitted to a grader's quirk instead of the rule it stands for

When a part goes to a helper, give it the documents' ids, its own folder, the clauses it owns, the check it must pass and what it hands back. Check what comes back as if a stranger wrote it.
