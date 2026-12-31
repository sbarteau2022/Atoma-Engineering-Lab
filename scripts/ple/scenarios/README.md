# Scenario bench

Works a design through its good and bad days and holds the answers to its limits. Standard library Python only,
so it runs in a task's container as it is.
Provenance: written here for the om-ple scenario bench, 2026-12-31.

```sh
python3 -B scripts/ple/scenarios/run.py --case scripts/ple/scenarios/example.json --out NEW_DIR
python3 -B scripts/ple/scenarios/run.py --self-test --out NEW_DIR     # 1 second
python3 -B scripts/ple/scenarios/faults.py --out NEW_DIR              # breaks the bench, 2 minutes
```

`NEW_DIR` must not exist and must be outside git. Exit codes: 0 pass, 1 fail, 3 review, 2 wrong use. **Accept on 0 only.**
[COVERAGE.md](COVERAGE.md) lists what the hidden tasks may ask and what here can test it.

## A case

`example.json` is a whole one. The parts:

- **givens**: value, unit, source, and `plus` / `minus` where there is a tolerance. Everything else is a formula over their names.
- **systems**: one or more of the kinds below.
- **scenarios**: a factor for every load (0 where it does not act), what is taken away (`remove`), and for an extreme event its level and source.
- **required_events**: what the brief asks for, `[]` if nothing.
- **limits**: a quantity, its bound and source, and an estimate worked another way.

| Kind | Quantities | Can lose |
|---|---|---|
| `frame` | moment, shear, tension, compression, stress, buckling, sag, drift, reactions, uplift | `member.X`, `support.X` |
| `footing` | pressure, contact, sliding, overturning margin, settlement | |
| `lateral` | wall force and unit shear, diaphragm shear, chord | `wall.X` |
| `pipe` | velocity, head loss, pressure drop, lift, power | |
| `basin` | highest level, freeboard, peak outflow | `outlet.X` |
| `vessel` | hoop, von Mises, collapse | |
| `tank` | hoop in each ring, overturning when empty | |
| `feeder` | current, voltage drop, loading, breaker, losses, far-end fault | `set.one` |
| `cooling` | loading, rise, leaving temperature, ride-through | `unit.X` |
| `wall` | heat flux, face temperatures | `layer.N` |

## What keeps a wrong simulation from passing

- A number with no source is review. So is a bare number in a formula, other than 0, 1, 2, 3, 4 and 0.5.
- The solution is proved apart from the solver: joints balance, members meet, water in is water out, half a vessel holds the other.
- An estimate worked another way must agree within its stated share, 30 % at most. This is the guard against the wrong model.
- Every combination of tolerance ends is worked, for up to 6 givens.
- Where two accepted methods fall either side of a limit, the answer is review (settlement, voltage drop).
- A key, load, part, unit or event it does not know is refused, never skipped.

## Results

Linux x86-64, Python 3.13.18, 2026-12-31. No speed or competition score was measured.

- **Self-test:** 109 cases, 0 unexpected. 34 answers worked by hand, 200 random frames solved whole and with every member
  cut in two, 74 verdicts each run twice. 0 false accepts and 0 false rejects.
- **Broken bench:** 75 faults planted one at a time, all noticed. The first version missed 7 of 74.
- **Damaged cases:** 12,000 cases with random damage, none stopped the program. The first run accepted some whose source was `null` or 0
  and one that had dropped a load; both are review now. That script is not kept here.

## Limits

- **It works the case it is given.** Wrong loads with a source, and an estimate that makes the same mistake, still pass.
- Small movement and elastic material only. No cracking, yielding, fatigue, vibration, or buckling of a whole frame
  (single members only, by Euler, which is optimistic for short ones).
- `lateral` works one direction and leaves out what walls across it add against twist. With `accidental`, the shear along the diaphragm is approximate.
- `tank` leaves out the stiffening at its base. Tanks in an earthquake need the sloshing load as a given.
- `vessel` collapse is for a long tube without stiffeners. A sphere under outside pressure is review.
- `feeder` holds no code tables: ampacity and derating are givens. It refuses current flowing back.
- Tolerance ends find the worst case only where it lies at an end.
- The offline PLE pre-submission review can run this bench. It requires a case supplied by the reviewer.
