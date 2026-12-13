"""Offline verification of named braid paths with Python 3.9+ and no ML dependencies."""


def replay(source, actions):
    n = max(map(abs, source)) + 1
    w = list(source)
    cc = 0
    trace = []
    for code in actions:
        k = code % 16
        i = (code >> 4) & 0xFFFFFFFF
        assert 0 <= code < 2**53 and (k == 3 or code < 2**36)
        assert all(0 < abs(x) < n for x in w)
        assert 0 <= i < len(w)
        j = (i + 1) % len(w)
        h = (i + 2) % len(w)
        if k == 0:
            assert len(w) >= 2 and w[i] == -w[j]
            op = ["cancel", i]
            w = [x for r, x in enumerate(w) if r not in (i, j)]
        elif k == 1:
            assert abs(abs(w[i]) - abs(w[j])) >= 2
            op = ["commute", i]
            w[i], w[j] = w[j], w[i]
        elif k == 2:
            assert len(w) >= 3 and w[i] == w[h] and w[i] * w[j] > 0 and abs(w[i] - w[j]) == 1
            op = ["braid", i]
            w[i], w[j], w[h] = w[j], w[i], w[j]
        elif k == 3:
            g = ((code >> 36) & 65535) * (-1 if code >> 52 else 1)
            assert 0 < abs(g) < n
            op = ["insert", i, g]
            w[i:i] = [g, -g]
        elif k == 4:
            assert i == 0 and n > 1
            top = [j for j, a in enumerate(w) if abs(a) == n - 1]
            assert len(top) == 1
            op = ["destabilize", top[0]]
            w.pop(top[0])
            n -= 1
        else:
            assert k == 8
            op = ["switch", i]
            w[i] = -w[i]
            cc += 1
        trace.append(dict(op=op, word=w.copy(), strands=n))
    assert not w and n == 1
    return cc, trace
