import json, sys, time, math
from pathlib import Path
from collections import defaultdict

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
from model import Lane, inputs, torch, np
from panel import D, links, canon
from train import load, inspect, sha
import graph


def save(p, x):
    b = json.dumps(x, separators=(",", ":")).encode()
    if p.exists():
        assert json.loads(p.read_bytes()) == json.loads(b)
    else:
        p.write_bytes(b)


def model(arm):
    if arm == "hamming":
        return None
    if arm == "frozen":
        assert (
            sha(D / "frozen.pt")
            == "087d18c5629b4497a486abd7306fa7077c683857dcb8bd142658f4d899dec8e8"
        )
        m = graph.Wide()
        m.load_state_dict(torch.load(D / "frozen.pt", weights_only=True, map_location="cpu"))
        return m.eval()
    m = inspect(load(D / "states/step-1200.json"))
    return m.eval()


def oldsites(m, w, n):
    # Interior four-lane window, centered at the crossed pair when possible.
    g = np.abs(w)
    offset = (g - 2).clip(0, n - 4)
    tri = 0
    for shift, factor in [(1, 49), (0, 7), (-1, 1)]:
        s = np.roll(w, shift, axis=1)
        h = (abs(s) - offset).clip(1, 3)
        tri = tri + factor * (3 + np.sign(s) * h)
    t = m.project(m.conv(m.tiles)[:, :, :, 1].flatten(1))
    z = t[torch.tensor(tri, dtype=torch.long)]
    N, L = w.shape
    neighbors = inputs(w, w, n)[1].long() + torch.arange(N)[:, None, None] * L
    for _ in range(2):
        e = m.ln(z)
        y = e.reshape(-1, 16)[neighbors].reshape(N, L, 64)
        z = z + m.message(torch.cat([e, y], 2))
    return z


def scores(arm, m, n, states, goals, steps):
    batch = len(states)
    L = len(states[0])
    if arm == "lane":
        args = inputs(np.asarray(states), np.asarray(goals), n)
        y = m(*args)
        return [(-z[[i for i, v in ls]].log_softmax(0)).tolist() for z, ls in zip(y, steps)]
    if arm == "hamming":
        res = []
        for ls, b in zip(steps, goals):
            opts = np.array([v for i, v in ls], np.int8)
            u = np.arange(L)
            variants = np.asarray(b)[(u + u[:, None]) % L]
            dist = (opts[:, None] != variants).sum(2).min(1)
            res.append((-torch.tensor(-dist, dtype=torch.float32).log_softmax(0)).tolist())
        return res
    vocab = {}

    def ix(w):
        return vocab.setdefault(w, len(vocab))

    M = max(map(len, steps))
    lookup = [
        [ix(u)] + [ix(b)] * 4 + [ix(v) for _, v in ls] + [0] * (M - len(ls))
        for u, b, ls in zip(states, goals, steps)
    ]
    v = oldsites(m, np.asarray(list(vocab)), n)
    m.orbit = torch.eye(L)[(torch.arange(L)[:, None] + torch.arange(L)) % L].reshape(L * L, L)
    mask = torch.arange(M)[None, :] < torch.tensor(list(map(len, steps)))[:, None]
    y = m.contextual(v[torch.tensor(lookup)], torch.ones(batch, dtype=torch.long), mask)
    assert torch.isfinite(y).all()
    return (-y.log_softmax(1)).tolist()


def run(n, rows, arm, m):
    starts = [tuple(r[0]) for r in rows]
    goals = [tuple(r[1]) for r in rows]
    beam = [[(0.0, 0, u, ())] for u in starts]
    seen = [{u: 0} for u in starts]
    best = [None] * len(rows)
    visits = [0] * len(rows)
    for layer in range(17):
        jobs = [(j, *r) for j, b in enumerate(beam) for r in b[: 64 - visits[j]]]
        if not jobs:
            break
        nxt = [{} for _ in rows]
        for k in range(0, len(jobs), 64):
            part = jobs[k : k + 64]
            states = [r[3] for r in part]
            todo = [list(links(u)) for u in states]
            costs = scores(arm, m, n, states, [goals[j] for j, *_ in part], todo)
            for (j, g, c, u, path), ls, y in zip(part, todo, costs, strict=True):
                visits[j] += 1
                for z, (op, v) in enumerate(ls):
                    h = c + 1 + 1000 * (op % 3 == 0)
                    if h >= seen[j].get(v, 10**9) or (best[j] and h >= best[j][0]):
                        continue
                    if v == goals[j]:
                        best[j] = h, path + (op,)
                    else:
                        cond = h, g + y[z], path + (op,)
                        if v not in nxt[j] or cond < nxt[j][v]:
                            nxt[j][v] = cond
        for j, d in enumerate(nxt):
            beam[j] = sorted(
                (g, c, v, p) for v, (c, g, p) in d.items() if not best[j] or c < best[j][0]
            )[:4]
            for _, c, v, _ in beam[j]:
                seen[j][v] = c
    return [dict(visited=s, best=b) for s, b in zip(visits, best)]


@torch.inference_mode()
def search(arm):
    assert arm in ["frozen", "lane", "hamming"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = model(arm)
    start = time.monotonic()
    tasks = json.loads((D / "tasks.json").read_bytes())
    rows = defaultdict(list)
    for j, t in enumerate(tasks):
        for reverse in [0, 1]:
            rows[t["n"], len(t["a"])].append((t["ab"[reverse]], t["ba"[reverse]], 2 * j + reverse))
    results = [None] * (2 * len(tasks))
    for n, L in sorted(rows):
        batch = rows[n, L]
        found = run(n, batch, arm, net)
        for (_, _, idx), r in zip(batch, found, strict=True):
            results[idx] = r
        print(
            arm,
            n,
            L,
            len(batch),
            sum(r["best"] != None for r in found),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    assert all(results)
    save(D / (arm + ".json"), results)


if __name__ == "__main__":
    search(sys.argv[1])
