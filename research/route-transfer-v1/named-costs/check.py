"""Portable independent certificate checker for fixed braid words."""

import json, sys, hashlib
from pathlib import Path
from collections import Counter

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from bounds import cheaper
from replay import replay
from signature import signature, projection


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = here / "paths.json"
    data = json.loads(p.read_bytes())
    count = Counter()
    improved = []
    for name, row in data.items():
        w = row["word"]
        k = row["cc"]
        assert max(map(abs, w)) == 3 and all(w)
        assert abs(signature(projection(w))) == k
        assert replay(w, row["moves"])[0] == k
        extra = len(row["moves"]) - k - (len(w) + 3) // 2
        assert 0 <= extra <= 5
        if extra:
            ok, states = cheaper(w, k, extra)
            assert not ok, name
        if "prior" in row:
            assert replay(w, row["prior"])[0] == k
            assert len(row["prior"]) > len(row["moves"])
            assert cheaper(w, k, extra + 1)[0]
            improved.append(name)
        if sys.argv[1:] == [name]:
            print(
                name,
                w,
                "CC",
                k,
                "L10",
                len(row["moves"]) + 10 * k,
                "L1000",
                len(row["moves"]) + 1000 * k,
            )
            for t in replay(w, row["moves"])[1]:
                print(t)
        count[k] += 1
    assert set(improved) == {"13a_2538", "13n_350"}
    assert count == {2: 148, 3: 105, 4: 65, 5: 3}
    print("Verified", len(data), "optima", dict(count), hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
