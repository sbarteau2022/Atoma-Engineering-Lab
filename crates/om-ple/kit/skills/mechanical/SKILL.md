---
name: mechanical
description: Mechanical engineering - piping, cooling plant, ventilation, commissioning, fire modelling, life-cycle cost. Practices, known failures and tools. Use with engineering-givens.
---
# Mechanical

## Best practice

1. Draw the control volume. Write mass and energy balances before choosing equipment, and close them after.
2. Take fluid properties at the stated temperature, pressure and glycol content, from the record or from the property library. Never from memory.
3. Hydraulics: flow, inside diameter, velocity, Reynolds number, friction, fittings, static head, control valve, then the pump at the real operating point with its net positive suction head.
4. Equipment ratings hold at their rating conditions. Correct for the site's altitude, entering temperatures and fluid before comparing.
5. Commissioning and flushing: order the steps so that dirt never passes finished equipment. For each step give the path, flow source, velocity, duration, the test that ends it and who signs.
6. Modelling (CFD, fire): state the question, domain, mesh, time step, boundary conditions, convergence measure and validation. Claim no more than the validation covers.
7. Life-cycle cost: same base date, same study period and same service for all alternatives; energy, water, maintenance, replacement and residual each on its own line.

## Givens from public documents (read the project's own first)

- **FDS User Guide 6.9.1, section 6**: characteristic fire diameter D* = (Q / (rho cp T sqrt(g)))^(2/5), ambient values. It gives no single acceptable D*/dx: do a mesh sensitivity study. A firm's own band is a firm's rule, cite it as such.
- **NIST Handbook 135, 2022**: one base date for all alternatives; under the federal programme the service period is at most 40 years; work in constant dollars with real rates or in current dollars with nominal rates, never mixed.

## Givens to look for

Gauge or absolute pressure; standard or actual air flow; dry-bulb or wet-bulb; approach or range; higher or lower heating value; nominal or inside diameter and which schedule or tube type; ton of refrigeration or ton of heat rejection; brake, motor or input power; turndown; N, N+1 or 2N and at what load; residual scaled how, and falling by how many orders.

## Edge cases

Hottest wet-bulb hour with one unit out; coldest start with fluid at rest; low load below turndown; trapped air at the high point, dirt at the low point and in dead legs; water hammer at a fast valve; thermal expansion between anchors; a pump running alone off the end of its curve; mesh fine at the fire and coarse at the wall; time step too large at the fastest cell; run stopped while a monitored value still drifts; loss of power during a flush; wind, snow and earthquake on roof units.

## Known failures

- **Kleen Energy** (US Chemical Safety Board, 2010): a natural gas blow to clean pipes exploded. The Board urged inherently safer cleaning, with air or with pigs. *Never clean or purge with a fuel; say where the discharge goes.*
- **Millard Refrigerated Services** (CSB): hydraulic shock broke ammonia piping when the plant was restarted. *Restart after an interruption is a procedure of its own.*

## Mistakes seen in packages of this kind

Nominal diameter used as inside diameter; water properties used for glycol; velocity checked in the main and not in the largest branch or smallest coil; pump head with static head added in a closed loop; towers compared at different wet-bulbs; replacement in the last year with no residual; convergence claimed from residuals while the heat balance is open; a sprinkler clear of the pipe but not of the obstruction rule; roof load of the unit without its water.

## Tools

Must have: PDF text and page pictures (scans and certificates), workbook reader and writer, Word reader and writer, DXF reader, fluid properties, arrays and fits. The list with its smoke tests is `mechanical` in `bench/allocations.json`. Never: any network tool.
