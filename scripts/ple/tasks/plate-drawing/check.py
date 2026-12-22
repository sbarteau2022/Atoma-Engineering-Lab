"""Compares plate.json with the dimensions drawing.png was drawn from."""

import json
import math
import sys

DRAWN = {"width_mm": 340, "height_mm": 220, "thickness_mm": 16, "hole_count": 6, "hole_diameter_mm": 26}


def main():
    d = DRAWN
    area = d["width_mm"] * d["height_mm"] - d["hole_count"] * math.pi * d["hole_diameter_mm"] ** 2 / 4
    want = {**d, "mass_kg": area * d["thickness_mm"] * 7850e-9}
    try:
        with open("plate.json", encoding="utf-8") as f:
            got = json.load(f)
        wrong = [k for k, v in want.items() if abs(float(got[k]) - v) > 0.011]
    except (OSError, KeyError, TypeError, ValueError) as e:
        got, wrong = None, [repr(e)]
    print(f"expected {want}; got {got}")
    print(f"check: {'wrong: ' + ', '.join(wrong) if wrong else 'passed'}")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
