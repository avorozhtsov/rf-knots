from __future__ import annotations

import functools
from dataclasses import dataclass, field

Word = tuple[int, ...]
Laurent = dict[int, int]
"""A Laurent polynomial as {exponent: coefficient}, with no zero coefficients."""


# --------------------------------------------------------------------------- #
# Laurent polynomial arithmetic
# --------------------------------------------------------------------------- #

def _mul(a: Laurent, b: Laurent) -> Laurent:
    out: Laurent = {}
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            out[e1 + e2] = out.get(e1 + e2, 0) + c1 * c2
    return {e: c for e, c in out.items() if c}


def _add(a: Laurent, b: Laurent) -> Laurent:
    out = dict(a)
    for e, c in b.items():
        out[e] = out.get(e, 0) + c
    return {e: c for e, c in out.items() if c}


def _scale(a: Laurent, factor: int) -> Laurent:
    return {e: c * factor for e, c in a.items()} if factor else {}


def _divide(num: Laurent, den: Laurent) -> Laurent:
    """Exact division. Raises if the division leaves a remainder."""
    num = dict(num)
    quotient: Laurent = {}
    top = max(den)
    while num:
        e = max(num) - top
        c, rem = divmod(num[max(num)], den[top])
        if rem:
            raise ValueError("not divisible")
        quotient[e] = c
        for de, dc in den.items():
            key = e + de
            num[key] = num.get(key, 0) - c * dc
            if not num[key]:
                del num[key]
    return {e: c for e, c in quotient.items() if c}


def _canonical(p: Laurent) -> Laurent:
    """Shift to lowest degree zero and force a positive leading coefficient.

    The Alexander polynomial is only defined up to `+- t^k`, so a canonical form
    is what makes two of them comparable -- which is the whole point of computing
    it here. The Jones polynomial is *not* canonicalised: its exponents carry the
    chirality, and shifting them would throw away the one invariant that tells a
    knot from its mirror image.
    """
    if not p:
        return {}
    low = min(p)
    shifted = {e - low: c for e, c in p.items()}
    return shifted if shifted[max(shifted)] > 0 else {e: -c for e, c in shifted.items()}


def format_polynomial(p: Laurent, var: str = "t") -> str:
    """`2 - 4t + 5t^2 - 4t^3 + 2t^4`, for tables meant to be read."""
    if not p:
        return "0"
    parts = []
    for e in sorted(p):
        c = p[e]
        sign = "-" if c < 0 else "+"
        mag = abs(c)
        if e == 0:
            body = str(mag)
        else:
            power = var if e == 1 else f"{var}^{e}"
            body = power if mag == 1 else f"{mag}{power}"
        parts.append((sign, body))
    head = ("-" + parts[0][1]) if parts[0][0] == "-" else parts[0][1]
    return " ".join([head] + [f"{s} {b}" for s, b in parts[1:]])


def to_pairs(p: Laurent) -> tuple[tuple[int, int], ...]:
    """JSON-friendly `((exponent, coefficient), ...)`, sorted by exponent."""
    return tuple((e, p[e]) for e in sorted(p))


def from_pairs(pairs) -> Laurent:
    return {int(e): int(c) for e, c in pairs}


# --------------------------------------------------------------------------- #
# Alexander polynomial, via the reduced Burau representation
# --------------------------------------------------------------------------- #

def _burau(word: Word, strands: int) -> list[list[Laurent]]:
    """The reduced Burau matrix of the braid word, over Z[t, t^-1].

    A generator differs from the identity in a single row, so right-multiplying
    by it leaves every column alone except `r-1`, `r` and `r+1`:

        col[r]   <- col[r] * g[r][r]
        col[r+-1] <- col[r+-1] + col[r] * g[r][r+-1]

    Doing the full matrix product instead costs `size^3` polynomial
    multiplications per letter rather than `3 * size`, which at nine strands and
    forty letters is the difference between seconds and milliseconds.
    """
    size = strands - 1
    if size == 0:
        return []

    columns = [[{0: 1} if r == c else {} for r in range(size)] for c in range(size)]
    for letter in word:
        r = abs(letter) - 1
        if letter > 0:
            diagonal, left, right = {1: -1}, {1: 1}, {0: 1}
        else:
            diagonal, left, right = {-1: -1}, {0: 1}, {-1: 1}
        middle = columns[r]
        if r - 1 >= 0:
            columns[r - 1] = [_add(v, _mul(m, left))
                              for v, m in zip(columns[r - 1], middle, strict=True)]
        if r + 1 < size:
            columns[r + 1] = [_add(v, _mul(m, right))
                              for v, m in zip(columns[r + 1], middle, strict=True)]
        columns[r] = [_mul(m, diagonal) for m in middle]
    return [[columns[c][r] for c in range(size)] for r in range(size)]


def _integer_determinant(matrix: list[list[int]]) -> int:
    """Exact determinant of an integer matrix, fraction-free (Bareiss)."""
    size = len(matrix)
    if size == 0:
        return 1
    rows = [row[:] for row in matrix]
    sign, previous = 1, 1
    for k in range(size - 1):
        if rows[k][k] == 0:
            swap = next((i for i in range(k + 1, size) if rows[i][k] != 0), None)
            if swap is None:
                return 0
            rows[k], rows[swap] = rows[swap], rows[k]
            sign = -sign
        for i in range(k + 1, size):
            for j in range(k + 1, size):
                rows[i][j] = (rows[i][j] * rows[k][k] - rows[i][k] * rows[k][j]) // previous
        previous = rows[k][k]
    return sign * rows[size - 1][size - 1]


def _interpolate(xs: list[int], ys: list[int]) -> Laurent:
    """The unique polynomial through the points, with integer coefficients.

    Exact throughout: the determinant of an integer matrix is an integer, so the
    interpolant has integer coefficients and a `Fraction` that fails to reduce is
    a bug rather than a rounding artefact.
    """
    from fractions import Fraction

    degree = len(xs) - 1
    coefficients = [Fraction(0)] * (degree + 1)
    for i, xi in enumerate(xs):
        denominator = 1
        for j, xj in enumerate(xs):
            if j != i:
                denominator *= xi - xj
        basis = [Fraction(1)] + [Fraction(0)] * degree
        span = 0
        for j, xj in enumerate(xs):
            if j == i:
                continue
            nxt = [Fraction(0)] * (degree + 1)
            for k in range(span + 1):
                nxt[k + 1] += basis[k]
                nxt[k] -= basis[k] * xj
            basis, span = nxt, span + 1
        weight = Fraction(ys[i], denominator)
        for k in range(degree + 1):
            coefficients[k] += weight * basis[k]
    out: Laurent = {}
    for exponent, value in enumerate(coefficients):
        if value.denominator != 1:
            raise ValueError("interpolant is not integral")
        if value:
            out[exponent] = int(value)
    return out


def _determinant(matrix: list[list[Laurent]], span_bound: int) -> Laurent:
    """Determinant of a matrix of Laurent polynomials, by evaluation.

    The obvious Leibniz expansion is `(n-1)!` terms, which is 24 at five strands
    and 40320 at nine -- and the knot table has a hundred nine-strand braids in
    it. Evaluating at enough integer points and interpolating is exact, needs
    only integer determinants, and does not care how wide the braid is.

    `span_bound` is how many points are needed, and it has to be a theorem rather
    than a guess: interpolating through too few points is silently wrong. Bound
    the entries' degrees and you get `size * c`, which is honest but costs
    hundreds of evaluations at integers raised to the fortieth power. For the
    matrix this is actually called on, `det = +- t^k Delta(t) (1 + ... + t^(n-1))`,
    and `deg Delta <= 2g <= c - n + 1` because the braid's own Seifert surface
    realises some genus -- so the span is at most `c`, the length of the word.
    """
    size = len(matrix)
    if size == 0:
        return {0: 1}
    lowest = min((min(p) for row in matrix for p in row if p), default=0)
    shift = -lowest if lowest < 0 else 0
    # Clearing the negative exponents multiplies the determinant by t^(shift*size);
    # it is divided out again at the end.
    cleared = [[{e + shift: c for e, c in p.items()} for p in row] for row in matrix]
    points = list(range(shift * size + span_bound + 1))
    values = [
        _integer_determinant(
            [[sum(c * x**e for e, c in p.items()) for p in row] for row in cleared]
        )
        for x in points
    ]
    return {e - shift * size: c for e, c in _interpolate(points, values).items()}


def alexander_polynomial(word: Word, strands: int) -> Laurent:
    """`Delta(t)`, canonicalised to lowest degree 0 with a positive leading term.

    From `det(Burau(beta) - I) * (1 - t) / (1 - t^n)`. The division is exact for
    any braid whose closure is a knot, and raising on a remainder is a real check
    rather than a formality -- it fires if the word is not what it claims to be.
    """
    if strands <= 1 or not word:
        return {0: 1}
    matrix = _burau(tuple(word), strands)
    for r in range(strands - 1):
        matrix[r][r] = _add(matrix[r][r], {0: -1})
    numerator = _determinant(matrix, span_bound=len(word))
    if not numerator:
        return {}
    return _canonical(_divide(numerator, {e: 1 for e in range(strands)}))


def determinant(word: Word, strands: int) -> int:
    """`|Delta(-1)|`, the order of the first homology of the double branched cover."""
    poly = alexander_polynomial(word, strands)
    # `e % 2` rather than `e`: negative exponents would make `(-1) ** e` a float.
    return abs(sum(c * (-1) ** (e % 2) for e, c in poly.items()))
