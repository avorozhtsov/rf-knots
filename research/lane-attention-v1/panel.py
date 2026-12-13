from pathlib import Path
import hashlib, random, sys, json

D = Path("artifacts/lane-attention-v1")


def canon(w):
    return min(w[j:] + w[:j] for j in range(len(w)))


def act(w, i):
    p, k = divmod(i, 3)
    assert 0 <= p < len(w)
    t = w[p:] + w[:p]
    a, b, c = t[:3]
    if k == 0:
        t = (-a,) + t[1:]
    if k == 1:
        assert abs(abs(a) - abs(b)) >= 2
        t = (b, a) + t[2:]
    if k == 2:
        assert a == c and a * b > 0 and abs(a - b) == 1
        t = (b, a, b) + t[3:]
    return canon(t)


def links(w, zero=False):
    for j, a in enumerate(w):
        b = w[(j + 1) % len(w)]
        if not zero:
            yield j * 3, act(w, j * 3)
        if abs(abs(a) - abs(b)) >= 2:
            yield 3 * j + 1, act(w, 3 * j + 1)
        if a * b > 0 and abs(a - b) == 1 and w[(j + 2) % len(w)] == a:
            yield 3 * j + 2, act(w, 3 * j + 2)


def scramble(w, rng):
    seq = [canon(tuple(w))]
    for _ in range(5):
        opts = [v for _, v in links(seq[-1], True) if v not in seq]
        if not opts:
            break
        seq.append(rng.choice(opts))
    return seq


def steps(path):
    return [next(i for i, v in links(u) if v == b) for u, b in zip(path, path[1:])]


def make():
    p = D / "transfer.jsonl"
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "251712dca3ea5e449dd62d6eec61ddec6f17178dc2dd7ca31e6137a1b462aa79"
    )
    rng = random.Random(20261213190)
    avoid = set()
    rows = []
    for i, row in enumerate(map(json.loads, p.read_text().splitlines())):
        a, b = row["a"], row["b"]
        avoid.update([canon(tuple(a)), canon(tuple(b))])
        for _ in range(70):
            left, right = scramble(a, rng), scramble(b, rng)
            if canon(tuple(map(abs, left[-1]))) != canon(tuple(map(abs, right[-1]))):
                break
        else:
            left = left[:1]
            assert canon(tuple(map(abs, left[-1]))) != canon(tuple(map(abs, right[-1])))

        route = left[::-1]
        w = list(a)
        for j in row["sites"]:
            w[j] *= -1
            route.append(canon(tuple(w)))
        assert w == b
        route += right[1:]
        avoid.update([route[0], route[-1]])
        rows.append(
            dict(
                index=i,
                n=row["n"],
                a=route[0],
                b=route[-1],
                cc=row["cc"],
                sigma=row["sigma"],
                ab=steps(route),
                ba=steps(route[::-1]),
            )
        )
    for f, data in [
        ("exclude.txt", "".join(" ".join(map(str, u)) + "\n" for u in sorted(avoid))),
        ("tasks.json", json.dumps(rows, separators=(",", ":"))),
    ]:
        t = D / f
        if t.exists():
            assert t.read_text() == data
        else:
            t.write_text(data)
    print(len(rows), len(avoid))


if __name__ == "__main__":
    make()
