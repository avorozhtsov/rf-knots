"""Read-only audit. Independent move implementation, shared invariant routines."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path("research/lane-attention-v1").resolve()))
from burau import alexander_polynomial
from signature import projection, signature
from train import D, load, np, sha, torch


def fingerprint(w, n):
    p = 1000000007
    coeff = alexander_polynomial(tuple(w), n)

    def val(t):
        return sum(c * pow(t, e, p) for e, c in coeff.items()) % p

    return val(91937) * val(pow(91937, -1, p)) % p


def rotate(w):
    return min(w[i:] + w[:i] for i in range(len(w)))


def replay(src, dst, ops, lower):
    w = src.copy()
    cc = 0
    for code in ops:
        i, kind = divmod(code, 3)
        L = len(w)
        assert 0 <= i < L
        j, k = (i + 1) % L, (i + 2) % L
        x, y = w[i], w[j]
        if kind == 0:
            w[i] = -x
            cc += 1
        elif kind == 1:
            assert abs(abs(x) - abs(y)) > 1
            w[i], w[j] = y, x
        else:
            assert w[k] == x and x * y > 0 and abs(x - y) == 1
            w[i], w[j], w[k] = y, x, y
        w = rotate(w)
    assert w == dst and cc >= lower
    return cc, len(ops)


def verify():
    assert __debug__
    torch.set_num_threads(1)
    states = sorted((D / "states").glob("step-*.json"))
    assert len(states) == 24
    for i, f in enumerate(states, 1):
        state = load(f)
        assert state["step"] == 50 * i and state["min_grad"] > 0
        stats = state["stats"]
        assert stats.shape == (50, 3) and torch.isfinite(stats).all()
        assert stats[:, 1].min().item() == state["min_grad"] and state["restart"] == 0
    assert sha(D / "train.bin") == state["config"]["data"]
    raw = np.memmap(D / "train.bin", "i1", "r").reshape(-1, 86)
    hashes = np.fromfile(D / "fingerprints.u32", "<u4").reshape(-1, 2)
    assert len(hashes) == len(raw) == state["signal"] == 1228800
    freq = Counter(map(int, hashes.flatten()))
    nonunit = [v for k, v in freq.items() if k != 1]
    assert freq[1] == 737280
    train_bins = set(map(tuple, raw[::1024, :2].tolist()))
    assert len(train_bins) == 15
    rows = json.loads((D / "tasks.json").read_bytes())
    arms = ["lane", "hamming", "frozen"]
    traces = {a: json.loads((D / (a + ".json")).read_bytes()) for a in arms}
    assert len(rows) == 232 and all(len(v) == 464 for v in traces.values())
    groups = {}
    paired = {a: {} for a in arms[1:]}
    endpoint_pairs = set()
    for i, t in enumerate(rows):
        n, r = t["n"], t["cc"]
        a, b = t["a"], t["b"]
        assert a == rotate(a) and b == rotate(b) and len(a) == len(b)
        sig = [2 * signature(projection(w)) for w in (a, b)]
        assert sig == t["sigma"] and abs(sig[0] - sig[1]) == 2 * r
        h = tuple(fingerprint(w, n) for w in (a, b))
        endpoint_pairs.add(tuple(sorted(h)))
        absent = sum(x not in freq for x in h)
        both = Counter()
        for rev, direction in enumerate(("ab", "ba")):
            u, v = (b, a) if rev else (a, b)
            assert replay(u, v, t[direction], r)[0] == r
            keys = [
                "all",
                direction,
                f"cc{r}",
                f"unseen{absent}",
                "seen_bin" if (n, len(a)) in train_bins else "new_bin",
            ]
            found = {}
            for arm in arms:
                trial = traces[arm][2 * i + rev]
                assert 0 < trial["visited"] <= 64
                if trial["best"] is not None:
                    cost, ops = trial["best"]
                    c, m = replay(u, v, ops, r)
                    assert cost == m + 1000 * c and m <= 17
                    found[arm] = (c, m)
                    both[arm] += int(c == r)
            for k in keys:
                z = groups.setdefault(k, Counter())
                z["directions"] += 1
                for arm, (c, _m) in found.items():
                    z[arm + "_solved"] += 1
                    z[arm + "_min_cc"] += int(c == r)
            for arm, counts in paired.items():
                x = found.get("lane")
                y = found.get(arm)
                if x and y:
                    for p in [10, 1000]:
                        delta = (x[0] - y[0]) * p + x[1] - y[1]
                        s = counts.setdefault(str(p), Counter())
                        s["joint"] += 1
                        s["lane_minus_control"] += delta
                        s["better" if delta < 0 else "worse" if delta > 0 else "tie"] += 1
        for arm in arms:
            groups["all"][arm + "_min_both"] += int(both[arm] == 2)
    print(
        json.dumps(
            dict(
                final_lane_sha256=sha(states[-1].with_suffix(".pt")),
                signal=state["signal"],
                distinct_endpoint_keys=len(freq),
                nonunit_effective_keys=sum(nonunit) ** 2 / sum(v * v for v in nonunit),
                largest_nonunit_share=max(nonunit) / sum(nonunit),
                ten_neutral_moves=sum(len(t["ab"]) - t["cc"] == 10 for t in rows),
                top10_nonunit_share=sum(
                    sorted((v for k, v in freq.items() if k != 1), reverse=True)[:10]
                )
                / (hashes.size - freq[1]),
                unordered_test_keys=len(endpoint_pairs),
                results=groups,
                common_solutions=paired,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    verify()
