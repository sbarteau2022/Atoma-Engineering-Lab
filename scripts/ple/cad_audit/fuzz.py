"""Damage a good STEP and STL at random and see what is still accepted.

  python3 -B scripts/ple/cad_audit/fuzz.py --out NEW_DIR [--count 150] [--seed 1]

Damage is of three kinds: flipped bits in the STL, flipped bits in the STEP, and
one changed number in the STEP's points, directions, circles and cylinders. A
damaged file may pass only if it still measures the same as the undamaged one.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
import argparse
import collections
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NUMBER = re.compile(r"(?<![#\w.])-?\d+\.\d*")
LINE = re.compile(r"#\d+ = (?:CARTESIAN_POINT|DIRECTION|VECTOR|CIRCLE|CYLINDRICAL_SURFACE)\([^;]*;")
SAME = 1e-5  # mm and mm3 per mm2 of skin, far under the 0.01 mm step the drawing is kept to


def bits(data, rnd):
    data = bytearray(data)
    for _ in range(rnd.choice((1, 1, 1, 4, 32))):
        data[rnd.randrange(len(data))] ^= 1 << rnd.randrange(8)
    return bytes(data)


def number(data, rnd):
    text = data.decode()
    line = rnd.choice(list(LINE.finditer(text)))
    found = list(NUMBER.finditer(line[0]))
    if not found:
        return number(data, rnd)
    m = rnd.choice(found)
    at = line.start() + m.start()
    return (text[:at] + repr(float(m[0]) + rnd.choice((0.02, 0.5, -0.5, 3, -1))) + text[at + len(m[0]):]).encode()


def shape(m):
    holes = sorted((*h["centre"], h["diameter"], *h["z"]) for h in m["holes"])
    return [*m["box"][0], *m["box"][1], m["volume"] / 1e5, *(v for h in holes for v in h), *sorted(k["radius"] for k in m["corners"])]


def main():
    p = argparse.ArgumentParser(description="Random damage against the CAD acceptance checker.")
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=150, help="damaged files of each kind")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    import fixtures
    import run
    out = run.new_folder(a.out)
    good, rnd = fixtures.plate(), random.Random(a.seed)
    files = {k: out / k for k in ("part.step", "part.stl")}
    fixtures.step(good, files["part.step"])
    fixtures.stl(fixtures.mesh(good), files["part.stl"])
    whole = {k: f.read_bytes() for k, f in files.items()}
    first = run.assess(HERE / "plate.json", *files.values())
    if first["status"] != "pass":
        raise SystemExit("fuzz.py: the undamaged part does not pass")
    tally, wrong = collections.Counter(), []
    for kind, name, damage in (("stl bits", "part.stl", bits), ("step bits", "part.step", bits), ("step number", "part.step", number)):
        for i in range(a.count):
            for k, f in files.items():
                f.write_bytes(damage(whole[k], rnd) if k == name else whole[k])
            r = run.assess(HERE / "plate.json", *files.values())
            tally[kind, r["status"]] += 1
            if r["status"] == "pass":
                src = name[5:]
                off = max(abs(x - y) for x, y in zip(shape(r["measured"][src]), shape(first["measured"][src]), strict=True))
                if off > SAME:
                    (out / f"accepted-{len(wrong)}-{name}").write_bytes(files[name].read_bytes())
                    wrong.append(dict(kind=kind, number=i, largest_difference=off))
    for k, f in files.items():
        f.write_bytes(whole[k])
    run.write(out / "result.json", dict(seed=a.seed, count=a.count, tally={" ".join(k): n for k, n in sorted(tally.items())}, accepted_but_changed=wrong,
                                        versions=run.versions()))
    print(json.dumps({" ".join(k): n for k, n in sorted(tally.items())}), f"{len(wrong)} accepted with changed geometry")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
