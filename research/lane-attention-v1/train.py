from pathlib import Path
import os, sys, fcntl, time, json, hashlib

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
from model import Lane, batch, np, torch

D = Path("artifacts/lane-attention-v1")
seed = 20261213192
B = 1024
N = 1228800


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def config():
    return dict(
        seed=seed,
        B=B,
        N=N,
        device="mps",
        torch=str(torch.__version__),
        data="9433c10984cd2c138d46a707188fe0429c0dab047a3554806d5e264b8d3c76c8",
        code={
            k: sha(S / k)
            for k in ["train.py", "model.py", "protocol.md", "generate.cpp", "panel.py"]
        },
    )


def inspect(state):
    assert state["config"] == config()
    model = Lane()
    model.load_state_dict(state["net"])
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(state["adamw"])
    assert len(opt.state) == len(list(model.parameters()))
    assert 0 < state["step"] <= 1200 and state["step"] * B == state["signal"]
    for p, v in opt.state.items():
        assert torch.isfinite(p).all() and int(v["step"]) == state["step"]
        for key in ["exp_avg", "exp_avg_sq"]:
            z = v[key]
            assert z.shape == p.shape and torch.isfinite(z).all()
        assert (v["exp_avg_sq"] >= 0).all()
    return model


def load(f):
    r = json.loads(f.read_text())
    path = f.with_suffix(".pt")
    assert sha(path) == r.pop("sha")
    z = torch.load(path, weights_only=True, map_location="cpu")
    assert all(z[k] == v for k, v in r.items())
    inspect(z)
    return z


def train():
    assert __debug__ and torch.backends.mps.is_available()
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = D / "states"
    folder.mkdir(exist_ok=True)
    lock = (folder / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = config()
    assert sha(D / "train.bin") == cfg["data"]
    raw = np.fromfile(D / "train.bin", "i1").reshape(N, 86)
    net = Lane().to("mps")
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, foreach=False)
    stamps = sorted(folder.glob("step-*.json"))
    start = 0
    if stamps:
        z = load(stamps[-1])
        start = z["step"]
        assert start == len(stamps) * 50
        net.load_state_dict(z["net"])
        opt.load_state_dict(z["adamw"])
    begin = time.monotonic()
    records = []
    print("start", start, sum(p.numel() for p in net.parameters()), flush=True)
    for i in range(start, N // B):
        *args, good = [x.to("mps") for x in batch(raw[i * B : (i + 1) * B])]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.0015 * (1 - 0.93 * (i / 1200) ** 2)
        y = net(*args)
        y.retain_grad()
        valid = args[-1].flatten(1)
        logp = y.log_softmax(-1)
        # All actions disjoint from preceding operations can be moved to the front.
        # Take their mean log loss to avoid dropping a legitimate label.
        loss = -(
            0.995 * (logp * good).sum(1) / good.sum(1)
            + 0.005 * (logp * valid).sum(1) / valid.sum(1)
        ).mean()
        loss.backward()
        signal = y.grad.masked_fill(~valid, 0).abs().amax(1)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, foreach=False)
        opt.step()
        records.append(torch.stack((loss.detach(), signal.min(), norm)))
        if i == start:
            print("first", records[-1].cpu().tolist(), flush=True)
        if (i + 1) % 50:
            continue
        stats = torch.stack(records).cpu()
        assert torch.isfinite(stats).all() and (stats[:, 1:] > 0).all()
        records = []
        t = i + 1
        msg = dict(
            step=t,
            signal=t * B,
            config=cfg,
            mean_loss=stats[:, 0].mean().item(),
            min_grad=stats[:, 1].min().item(),
            seconds=time.monotonic() - begin,
            restart=start,
        )
        tmp = folder / "partial.pt"
        torch.save(dict(**msg, stats=stats, net=net.state_dict(), adamw=opt.state_dict()), tmp)
        inspect(torch.load(tmp, map_location="cpu", weights_only=True))
        dest = folder / f"step-{t:04d}.pt"
        os.replace(tmp, dest)
        tmp = folder / "partial.json"
        tmp.write_text(json.dumps(dict(**msg, sha=sha(dest)), indent=1))
        os.replace(tmp, dest.with_suffix(".json"))
        print(t, t * B, msg["mean_loss"], msg["min_grad"], msg["seconds"], flush=True)


if __name__ == "__main__":
    train()
