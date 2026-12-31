"""Measure an STL file. Standard library only: it shares no code with the STEP
reader. Run by run.py in a limited process and given no drawing.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
import json
import math
import struct
import sys

MAX_TRIANGLES = 400_000
NEAR = 1e-4      # mm, two heights taken as one; float32 is good to 1.5e-5 at 160 mm
WELD = 1e-4      # mm, tried only to tell an unwelded mesh from an open one
ROUND = 0.02     # largest misfit, as a share of the radius, still called round


class Corrupt(ValueError):
    pass


class Limit(ValueError):
    pass


def binary(data, n):
    out = []
    for r in struct.iter_unpack("<12fH", memoryview(data)[84:84 + 50 * n]):
        out.append((r[0:3], r[3:6], r[6:9], r[9:12]))
    return out


def ascii_(data):
    try:
        words = data.decode("ascii").split("\n")
    except UnicodeDecodeError:
        raise Corrupt("neither a binary nor an ASCII STL") from None
    out, normal, points, state = [], None, [], "out"
    for number, line in enumerate(words, 1):
        w = line.split()
        if not w:
            continue
        key = w[0].lower()
        try:
            if key == "solid" and state == "out":
                state = "solid"
            elif key == "facet" and state == "solid" and len(w) == 5 and w[1].lower() == "normal":
                normal, points, state = tuple(map(float, w[2:])), [], "facet"
            elif key == "outer" and state == "facet":
                state = "loop"
            elif key == "vertex" and state == "loop" and len(w) == 4 and len(points) < 3:
                points.append(tuple(map(float, w[1:])))
            elif key == "endloop" and state == "loop" and len(points) == 3:
                state = "looped"
            elif key == "endfacet" and state == "looped":
                out.append((normal, *points))
                state = "solid"
                if len(out) > MAX_TRIANGLES:
                    raise Limit(f"more than {MAX_TRIANGLES} triangles")
            elif key == "endsolid" and state == "solid":
                state = "out"
            else:
                raise Corrupt(f"line {number} is out of place")
        except (ValueError, OverflowError) as fault:
            if isinstance(fault, (Corrupt, Limit)):
                raise
            raise Corrupt(f"line {number} holds no numbers") from None
    if state != "out":
        raise Corrupt("the file ends inside a solid")
    return out


def triangles(path):
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else -1
    if n >= 0 and len(data) == 84 + 50 * n:
        if n > MAX_TRIANGLES:
            raise Limit(f"more than {MAX_TRIANGLES} triangles")
        found, form = binary(data, n), "binary"
    elif data[:5].lower() == b"solid":
        found, form = ascii_(data), "ascii"
    else:
        raise Corrupt(f"{len(data)} bytes do not hold the {max(n, 0)} triangles announced")
    if not found:
        raise Corrupt("no triangles")
    for t in found:
        for p in t:
            if not all(map(math.isfinite, p)) or max(map(abs, p)) > 1e6:
                raise Corrupt("a coordinate is not a usable number")
    return found, form


def index(found):
    """Vertices by exact place. Adding zero makes -0.0 the same place as 0.0."""
    ids, points, faces = {}, [], []
    for t in found:
        f = []
        for p in t[1:]:
            p = (p[0] + 0.0, p[1] + 0.0, p[2] + 0.0)
            if p not in ids:
                ids[p] = len(points)
                points.append(p)
            f.append(ids[p])
        faces.append(tuple(f))
    return points, faces


def weld(points, faces):
    cells, name = {}, []
    for p in points:
        c = tuple(math.floor(v / WELD) for v in p)
        hit = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j, q in cells.get((c[0] + dx, c[1] + dy, c[2] + dz), ()):
                        if hit is None and math.dist(p, q) <= WELD:
                            hit = j
        if hit is None:
            hit = len(name)
            cells.setdefault(c, []).append((hit, p))
        name.append(hit)
    return [tuple(name[i] for i in f) for f in faces]


def edges(faces):
    """Each side of a closed skin is walked once each way."""
    count = {}
    for f in faces:
        if len(set(f)) == 3:
            for i in range(3):
                e = (f[i], f[(i + 1) % 3])
                count[e] = count.get(e, 0) + 1
    opened = sum(1 for (a, b) in count if (b, a) not in count)
    crowded = sum(1 for n in count.values() if n > 1)
    return count, opened, crowded


def groups(faces, chosen):
    """Faces joined by a shared side, among the chosen ones."""
    owner, parent = {}, {i: i for i in chosen}

    def top(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in chosen:
        f = faces[i]
        for k in range(3):
            e = frozenset((f[k], f[(k + 1) % 3]))
            if e in owner:
                parent[top(i)] = top(owner[e])
            else:
                owner[e] = i
    out = {}
    for i in chosen:
        out.setdefault(top(i), []).append(i)
    return [out[k] for k in sorted(out)]


def cross(points, f):
    a, b, c = (points[i] for i in f)
    u, v = [b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)]
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def circle(ps):
    """Least-squares circle through (x, y) places, and its largest misfit."""
    n = len(ps)
    mx, my = math.fsum(p[0] for p in ps) / n, math.fsum(p[1] for p in ps) / n
    q = [(x - mx, y - my) for x, y in ps]
    sxx, syy = math.fsum(x * x for x, _ in q), math.fsum(y * y for _, y in q)
    sxy = math.fsum(x * y for x, y in q)
    bx = math.fsum(x * (x * x + y * y) for x, y in q) / 2
    by = math.fsum(y * (x * x + y * y) for x, y in q) / 2
    det = sxx * syy - sxy * sxy
    if n < 3 or det <= 1e-12 * (sxx + syy) ** 2:
        return None
    cx, cy = (bx * syy - by * sxy) / det, (by * sxx - bx * sxy) / det
    r = math.sqrt(cx * cx + cy * cy + (sxx + syy) / n)
    return cx + mx, cy + my, r, max(abs(math.hypot(x - cx, y - cy) - r) for x, y in q)


def turns(ps, x, y):
    """Angles between neighbouring places round a centre."""
    a = sorted({round(math.atan2(q - y, p - x), 6) for p, q in ps})
    return [b - c for b, c in zip(a[1:], a)] + [a[0] + 2 * math.pi - a[-1]]


def crossings(points, faces, x, y):
    """Heights at which an upright line meets the mesh."""
    out = []
    for f in faces:
        a, b, c = (points[i] for i in f)
        if min(a[0], b[0], c[0]) > x or max(a[0], b[0], c[0]) < x or min(a[1], b[1], c[1]) > y or max(a[1], b[1], c[1]) < y:
            continue
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if d == 0:
            continue
        u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d
        v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d
        if u >= 0 and v >= 0 and u + v <= 1:
            z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
            if all(abs(z - o) > NEAR for o in out):
                out.append(z)
    return sorted(out)


def outline(ps, lo, hi):
    """Corner arcs of the outer wall. A dent in a side spoils the arc's fit."""
    corners = []
    rest = [p for p in ps if min(abs(p[0] - lo[0]), abs(p[0] - hi[0]), abs(p[1] - lo[1]), abs(p[1] - hi[1])) > NEAR]
    for sx in (-1, 1):
        for sy in (-1, 1):
            arc = [p for p in rest if (p[0] - (lo[0] + hi[0]) / 2) * sx > 0 and (p[1] - (lo[1] + hi[1]) / 2) * sy > 0]
            if not arc:
                corners.append(dict(at=[sx, sy], radius=0.0, misfit=0.0, chord_error=0.0))
                continue
            # The sides are tangent to the arc, so their ends belong to it.
            fit = circle(arc) if len(arc) >= 3 else None
            if fit is None:
                corners.append(dict(at=[sx, sy], radius=None, misfit=None, chord_error=None))
                continue
            x, y, r, off = fit
            tangent = max(abs((hi if sx > 0 else lo)[0] - x - sx * r), abs((hi if sy > 0 else lo)[1] - y - sy * r))
            a = sorted(math.atan2((q - y) * sy, (p - x) * sx) for p, q in arc)
            a = [0.0] + a + [math.pi / 2]
            gap = max(c - b for b, c in zip(a, a[1:]))
            corners.append(dict(at=[sx, sy], radius=r, misfit=max(off, tangent), chord_error=r * (1 - math.cos(gap / 2))))
    return corners


def measure(path):
    found, form = triangles(path)
    points, faces = index(found)
    whole = [f for f in faces if len(set(f)) == 3]
    _, opened, crowded = edges(whole)
    welded = None
    if opened or crowded:
        _, o, c = edges(weld(points, whole))
        welded = not (o or c)
    normals = 0
    area2 = []
    for t, f in zip(found, faces):
        n = cross(points, f)
        size, told = math.hypot(*n), math.hypot(*t[0])
        if len(set(f)) == 3:
            area2.append((n, size))
            if told > 0.5 and size > 1e-3 and sum(a * b for a, b in zip(n, t[0])) < 0:
                normals += 1
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    volume = math.fsum(sum(points[f[0]][i] * n[i] for i in range(3)) for f, (n, _) in zip(whole, area2)) / 6
    out = dict(format=form, triangles=len(faces), collapsed=len(faces) - len(whole), vertices=len(points),
               open_edges=opened, crowded_edges=crowded, closes_when_welded=welded, normals_against=normals,
               bodies=len(groups(whole, range(len(whole)))), box=[lo, hi], volume=volume)
    if opened or crowded:
        return out
    walls, flats, strange = [], [], []
    for i, (f, (n, size)) in enumerate(zip(whole, area2)):
        zs = [points[k][2] for k in f]
        if max(zs) - min(zs) <= NEAR:
            flats.append((sum(zs) / 3, 1 if n[2] > 0 else -1))
        elif abs(n[2]) <= 1e-3 * size or abs(n[2]) / 2 < 1e-4:
            walls.append(i)
        else:
            strange.append(f"slanted triangle near {tuple(round(v, 3) for v in points[f[0]])}")
    holes, corners, floors, outer = [], [], [], 0
    for g in groups(whole, walls):
        ids = sorted({k for i in g for k in whole[i]})
        ps = sorted({points[k][:2] for k in ids})
        zs = [points[k][2] for k in ids]
        z = [min(zs), max(zs)]
        fit = circle(ps)
        inward = fit and sum((points[whole[i][0]][0] - fit[0]) * area2[i][0][0]
                             + (points[whole[i][0]][1] - fit[1]) * area2[i][0][1] for i in g) < 0
        if not inward:
            outer += 1
            if outer > 1 or abs(z[0] - lo[2]) > NEAR or abs(z[1] - hi[2]) > NEAR:
                strange.append(f"outward wall from z {z[0]:.4f} to {z[1]:.4f}")
            else:
                corners = outline(ps, lo, hi)
            continue
        x, y, r, off = fit
        if off > ROUND * r:
            strange.append(f"opening near ({x:.3f}, {y:.3f}) is not round, misfit {off:.4f}")
            continue
        t = turns(ps, x, y)
        side = math.fsum(2 * r * math.sin(min(a, math.pi) / 2) for a in t) * (z[1] - z[0])
        polygon = r * r / 2 * math.fsum(map(math.sin, t))
        lines = []
        for i in range(-1, 8):
            a, d = (0.0, 0.0) if i < 0 else (2 * math.pi * (i + 0.37) / 8, 0.9 * r * math.cos(min(max(t), 3.0) / 2))
            lines.append(crossings(points, whole, x + d * math.cos(a), y + d * math.sin(a)))
        holes.append(dict(centre=[x, y], diameter=2 * r, z=z, misfit=off, polygon=polygon,
                          round_share=math.fsum(area2[i][1] for i in g) / 2 / side if side else 0.0,
                          chord_error=r * (1 - math.cos(max(t) / 2)), sides=len(t),
                          uneven=max(t) / sorted(t)[len(t) // 2], probe=lines))
        floors += [(e, up) for e, up, end in ((z[0], 1, lo[2]), (z[1], -1, hi[2])) if abs(e - end) > NEAR]
    levels = {}
    for z, up in flats:
        if not (abs(z - (hi if up > 0 else lo)[2]) <= NEAR or any(abs(z - e) <= NEAR and up == s for e, s in floors)):
            levels[round(z, 3)] = levels.get(round(z, 3), 0) + 1
    strange += [f"{n} level triangles at z {z}" for z, n in sorted(levels.items())]
    out.update(holes=holes, corners=corners, unexplained=strange[:50], unexplained_count=len(strange))
    return out


def main(path, out):
    try:
        answer = dict(ok=True, measured=measure(path))
    except Corrupt as fault:
        answer = dict(ok=False, code="corrupt", message=str(fault))
    except (Limit, MemoryError) as fault:
        answer = dict(ok=False, code="limit", message=str(fault) or "out of memory")
    with open(out, "w") as f:
        json.dump(answer, f, allow_nan=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
