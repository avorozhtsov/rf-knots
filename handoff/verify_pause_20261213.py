"""Read-only audit from rf-knots root. No optimizer steps or search calls."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path.cwd()
sys.path[:0] = [str(root / "scripts"), str(root / "src"), str(root.parent / "pgx-mcts-bench/src")]
import resume_no_kl_week_four_panels_v1 as r  # noqa: E402
import torch  # noqa: E402


def read(p):
    return json.loads(p.read_bytes())


def audit():
    assert __debug__
    d = r.OUT
    meta = read(d / "RECOVERY_STARTED.json")
    cursor = meta["next_data_cursor"]
    ref = meta["retained"]
    accepted = []
    panels = defaultdict(list)
    cells = paired = 0
    for i in range(1, 30):
        p = d / f"round-{i:03d}"
        rows, seeds, plan = r.original.panels.validation_for_round(
            r.original.panels.OUT, r.original.MANIFEST_SHA, i
        )
        assert read(p / "STARTED.json") == dict(parent=ref, data_cursor=cursor, assignment=plan)
        t = read(p / "TRAIN.json")
        assert t["kl_weight"] == 0 and t["step"] == ref["step"] + 128
        assert [z["data_step"] for z in t["draws"]] == list(range(cursor, cursor + 128))
        assert [z["step"] for z in t["draws"]] == list(range(ref["step"], ref["step"] + 128))
        counts = {a: {"10": 0, "1000": 0} for a in ["candidate", "parent"]}
        parts = defaultdict(set)
        for path in p.glob("validation-*.json"):
            item = read(path)
            a, j, w, seed = [item[k] for k in ["arm", "root", "weight", "seed"]]
            assert 0 <= j < len(rows) == 32 and w in (10, 1000) and seed in seeds
            assert path.name == f"validation-{j:02d}-{int(w == 1000)}-{seeds.index(seed)}-{a}.json"
            counts[a][str(w)] += int(item["result"]["solved"])
            parts[j, w, seed].add(a)
        if i == 29:
            assert not (p / "DECISION.json").exists() and not (p / "accepted.pt").exists()
            partial = sum(map(len, parts.values()))
            paired = sum(len(v) == 2 for v in parts.values())
            assert partial == 182
            break
        assert len(parts) == 128 and all(len(v) == 2 for v in parts.values())
        cells += 256
        cursor += 128
        dec = read(p / "DECISION.json")
        assert (
            dec["assignment"] == plan and dec["parent"] == ref and dec["next_data_cursor"] == cursor
        )
        assert counts == dec["counts"] and r.week.decide(counts) == (dec["delta"], dec["accepted"])
        a, b = (dec["delta"][price] for price in ["10", "1000"])
        assert dec["accepted"] == (min(a, b) >= 0 and max(a, b) > 0)
        panels[plan["panel"]].append([i, dec["delta"]["10"], dec["delta"]["1000"]])
        if dec["accepted"]:
            ref = dec["retained"]
            assert ref["step"] == t["step"] and ref["checkpoint"] == str(p / "accepted.pt")
            assert r.m.sha(ref["checkpoint"]) == ref["sha256"]
            accepted.append(i)
        else:
            assert dec["retained"] == ref
    assert ref["sha256"] == "31b731259aa0f6bdf9b2cc4dcd4a5970ada4250097f5463a0fb8be07dfe87f50"
    assert cursor == 4523048 and ref["step"] == 4510120 and cells == 7168
    assert not (d / "final-test").exists()
    torch.set_num_threads(1)
    with r.relocated_inputs():
        state = r.original.load_state(r.week, ref)
        net, objective, head, opt = r.week.restore(state)
        assert len(opt.state) == 71 and state["metrics"]["KL_weight"] == 0
        assert isinstance(opt, torch.optim.AdamW)
        for par, v in opt.state.items():
            assert torch.isfinite(par).all()
            assert all(
                z.shape == par.shape and torch.isfinite(z).all()
                for z in (v["exp_avg"], v["exp_avg_sq"])
            )
            assert (v["exp_avg_sq"] >= 0).all()
        steps = Counter(int(v["step"]) for v in opt.state.values())
        assert steps == {4510120: 66, 4406600: 4, 1347236: 1}
    print(
        json.dumps(
            dict(
                retained=ref,
                cursor=cursor,
                accepted=accepted,
                complete_cells=cells,
                partial_cells=partial,
                paired_cells=paired,
                adamw_counters=steps,
                panels=panels,
                incomplete_assignment=plan,
                deadline=meta["deadline"],
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    audit()
