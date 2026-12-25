---
name: construction-and-cost
description: Building sequence, temporary works, schedule, takeoff and price. Use for method statements, 4D sequences, shoring, scaffolds, estimates and phasing.
---
# Construction and cost

## Temporary works

1. The structure is weakest while it is being built. For each stage ask: what holds this up, what holds it sideways, what stands on it, how old is the concrete under it, who is below.
2. Loads: own weight, wet concrete, forms, people and machines, stacked material, wind on the open frame, impact from the crane or bucket.
3. Check every part of the path: deck, joist, shore, brace, sill, slab below, reshore, ground.
4. Limits of size count as much as strength: widths, gaps, overlaps, heights, distances to an edge or a power line. They sit in short clauses and are easy to pass over.
5. Stripping follows measured or specified strength, not a date someone hopes for. Reshore as the shores come out if the slab must carry more than itself.

Public rules most often adopted: 29 CFR 1926 Subpart L (scaffolds, .451), Subpart Q (concrete, .703), Subpart P (excavation, .651 and .652), Subpart CC (cranes and power lines, .1408). Read the text in the record, exceptions included: an exception that applies usually brings its own limit.

## Sequence

- Take logic and durations as issued. Add links of your own, say why, and drop none.
- Fix the day convention (start inclusive, finish exclusive or not) and test it where two activities meet.
- Check every shared resource on every day: crane hours, gangs, stock, storage area, exits.
- Work out the lower bound first (longest chain, total work over capacity). It says how far a better plan can be from yours.
- Finishing earlier has a price; compare the whole cost and not the days alone.

## Quantity and price

- Unit, waste, laps and rounding as the measurement rule says. Whole pieces rounded up per item, once.
- Price: base date, region, what the rate includes, quantity break. A rate from another date needs the stated index.
- Subtotal, then mark-ups in the order the form gives. Check the order: a percentage of what?
- A live formula where the brief wants one; a stored value where it wants that.

## Edge cases

A pour that starts before the shores below are released; the last reshored level; two crews in one zone on the day of change; a lift just off the end of the crane chart; a longer reach with a lighter load; a storm with half the ties in; an exit blocked for one day; stock returned late; an item priced twice, once inside a rate.

## Known failures

- **Willow Island cooling tower** (NBSIR 78-1578): the scaffold hung from the newest lift of concrete, which had not gained the strength for it. *Ask the age and strength of what carries you.*
- **Skyline Plaza** (NBS BSS 94): forms removed too early.
- **L'Ambiance Plaza** (NBSIR 87-3640): collapse during lifting.

## Tools

The list of the category (structural or civil) and, for a scored cost, an exact search. If no compiler is there, use a bounded search in Python and say in the package that the result is the best found, not proved least.
