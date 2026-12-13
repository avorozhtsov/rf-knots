from fractions import Fraction
from collections import defaultdict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inertia(matrix, scalar_only=False):
    """Signature by symmetric elimination over Q. Use a hyperbolic plane when the diagonal vanishes."""
    a = [list(map(Fraction, row)) for row in matrix]
    result = 0
    while a:
        k = next((i for i, row in enumerate(a) if row[i]), None)
        if k is None:
            require(not scalar_only, "unsupported symmetric pivot")
            # Congruence with inverse of [[0,p],[p,0]] costs one positive
            # and one negative eigenvalue and hence zero signature.
            j = next((t for t, v in enumerate(a[0]) if v), None)
            require(j is not None, "degenerate")
            ix = [i for i in range(1, len(a)) if i != j]
            a = [
                [a[i][t] - (a[i][0] * a[j][t] + a[i][j] * a[0][t]) / a[0][j] for t in ix]
                for i in ix
            ]
            continue
        a[0], a[k] = a[k], a[0]
        for row in a:
            row[0], row[k] = row[k], row[0]
        p = a[0][0]
        result += 1 if p > 0 else -1
        a = [[r[j] - r[0] * a[0][j] / p for j in range(1, len(a))] for r in a[1:]]
    return result


def signature(pd, scalar_only=False):
    """Gordon–Litherland form for both checkerboard color choices."""
    slots = defaultdict(list)
    for i, row in enumerate(pd):
        for j, edge in enumerate(row):
            slots[edge].append((i, j))
    turn = {}
    for a, b in slots.values():
        for (i, j), (k, h) in [(a, b), (b, a)]:
            turn[i, j] = k, (h - 1) % 4
    face = {}
    for start in turn:
        point = start
        while point not in face:
            face[point] = start
            point = turn[point]
        require(point == start, "face cycle")
    regions = set(face.values())
    require(len(regions) == len(pd) + 2, "Euler characteristic")
    colors = {face[0, 0]: 0}
    for _ in regions:
        for (i, j), a in face.items():
            if a in colors:
                colors[face[i, (j + 1) % 4]] = 1 - colors[a]
    require(
        colors.keys() == regions
        and all(colors[v] != colors[face[i, (j + 1) % 4]] for (i, j), v in face.items()),
        "checkerboard",
    )
    values = []
    for white in (0, 1):
        nodes = sorted(v for v in colors if colors[v] == white)
        matrix = [[0] * len(nodes) for _ in nodes]
        correction = 0
        for i, (_, b, _, d) in enumerate(pd):
            j = int(colors[face[i, 0]] != white)
            sign = 1 - 2 * j
            if (d % (2 * len(pd)) + 1 == b) == (j == 0):
                correction += sign
            u, v = [nodes.index(face[i, k]) for k in (j, j + 2)]
            matrix[u][u] += sign
            matrix[v][v] += sign
            matrix[u][v] -= sign
            matrix[v][u] -= sign
        values.append(inertia([row[1:] for row in matrix[1:]], scalar_only) - correction)
    require(values[0] == values[1] and values[0] % 2 == 0, "signature mismatch")
    return values[0] // 2


def projection(word):
    # Follow the closed braid from top position 0. Each visit supplies two PD slots.
    n = 2 * len(word)
    pd = [[0, 0, 0, 0] for x in word]
    pos = 0
    seen = set()
    edge = 1
    while pos not in seen:
        seen.add(pos)
        for i, g in enumerate(word):
            left = abs(g) - 1
            if pos not in (left, left + 1):
                continue
            incoming = (0 if g > 0 else 1) if pos == left else (3 if g > 0 else 0)
            pd[i][incoming] = edge
            edge = edge % n + 1
            pd[i][incoming ^ 2] = edge
            pos = 2 * left + 1 - pos
    assert (
        pos == 0
        and seen == set(range(max(map(abs, word)) + 1))
        and edge == 1
        and all(min(row) > 0 for row in pd)
    )
    return pd
