"""Independent bounded decision using switches delayed until sign tests."""

from functools import lru_cache


def canonical(w):
    return min((w[i:] + w[:i] for i in range(len(w))), default=())


def cheaper(word, cc, extra):
    @lru_cache(maxsize=400000)
    def visit(w, n, c, b):
        if not w:
            return n == 1
        if abs(sum(1 if x > 0 else -1 for x in w)) > 2 * c + n - 1 + 2 * (b // 2):
            return False
        if n > 1 and sum(abs(x) == n - 1 for x in w) == 1:
            if visit(canonical(tuple(x for x in w if abs(x) != n - 1)), n - 1, c, b):
                return True
        for i in range(len(w)):
            r = w[i:] + w[:i]
            if len(r) >= 2 and abs(r[0]) == abs(r[1]):
                price = int(r[0] == r[1])
                if price <= c and visit(canonical(r[2:]), n, c - price, b):
                    return True
        if not b:
            return False
        for i in range(len(w)):
            r = w[i:] + w[:i]
            if len(r) >= 2 and abs(abs(r[0]) - abs(r[1])) > 1:
                if visit(canonical((r[1], r[0]) + r[2:]), n, c, b - 1):
                    return True
            if len(r) >= 3 and abs(r[0]) == abs(r[2]) and abs(abs(r[0]) - abs(r[1])) == 1:
                for sign in [-1, 1]:
                    price = sum(x * sign < 0 for x in r[:3])
                    if price <= c:
                        j, k = sign * abs(r[0]), sign * abs(r[1])
                        if visit(canonical((k, j, k) + r[3:]), n, c - price, b - 1):
                            return True
            if b >= 2:
                for j in range(1, n + 1):
                    for sign in (-1, 1):
                        u = (sign * j, -sign * j) if j < n else (sign * j,)
                        if visit(canonical(u + r), n + int(j == n), c, b - 2):
                            return True
        return False

    answer = visit(canonical(tuple(word)), 4, cc, extra - 1)
    count = visit.cache_info().misses
    visit.cache_clear()
    return answer, count
