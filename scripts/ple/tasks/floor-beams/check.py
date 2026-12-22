"""Works the task out from its inputs and compares results.csv with it."""

import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).parent / "inputs"


def rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def expected():
    stock = sorted(rows(HERE / "sections.csv"), key=lambda s: float(s["mass_kg_per_m"]))
    for b in rows(HERE / "beams.csv"):
        span = float(b["span"]) / (1000 if b["span_unit"] == "mm" else 1)
        dead, live = float(b["dead_kn_per_m"]), float(b["live_kn_per_m"])
        mu = (1.2 * dead + 1.6 * live) * span**2 / 8
        for s in stock:
            strength = 0.9 * 345 * float(s["zx_1e3_mm3"]) / 1000
            # kN/m = N/mm; E I in N mm2
            sag = 5 * live * (span * 1000) ** 4 / (384 * 200e3 * float(s["ix_1e6_mm4"]) * 1e6)
            if strength >= mu and sag <= span * 1000 / 360:
                yield b["beam"], mu, s["section"], sag
                break


def main():
    wrong = []
    try:
        got = {r["beam"]: r for r in rows("results.csv")}
        for beam, mu, section, sag in expected():
            r = got.get(beam)
            print(f"{beam}: expected {mu:.1f} kNm, {section}, {sag:.1f} mm; got {r}")
            if (
                r is None
                or r["section"] != section
                or abs(float(r["mu_knm"]) - mu) > 0.11
                or abs(float(r["live_deflection_mm"]) - sag) > 0.11
            ):
                wrong.append(beam)
    except (OSError, KeyError, TypeError, ValueError) as e:
        wrong.append(f"results.csv: {e!r}")
    if not pathlib.Path("memo.md").is_file():
        wrong.append("memo.md is missing")
    print(f"check: {'wrong: ' + ', '.join(wrong) if wrong else 'passed'}")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
