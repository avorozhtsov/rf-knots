"""Vary state, direction and milestone dimensions together. Keep hidden layers fixed."""

import torch
from torch import nn
from net import SetRank, block


class Wide(SetRank):
    def __init__(self, d):
        nn.Module.__init__(self)
        self.arm = "attention"
        self.local = nn.Embedding(343, 96)
        self.code = nn.Sequential(nn.Linear(96, d), nn.GELU(), nn.LayerNorm(d))
        self.price = nn.Embedding(2, d)
        self.gate = block(4 * d, 1)
        self.direction = block(4 * d, d)
        self.q = nn.Linear(d, 64)
        self.k = nn.Linear(d, 64)
        self.milestone = block(4 * d, d)
        self.norm = nn.LayerNorm(d)

    def dense(self, counts, price, valid):
        e = self.code(counts.float() @ self.local.weight / 11)
        return self.score(e[:, 0], e[:, 1:5], e[:, 5:], price, valid)


def histogram(words):
    u = words.long() + 3
    ix = u.roll(-1, -1) + 7 * u + 49 * u.roll(1, -1)
    counts = torch.zeros((*u.shape[:-1], 343), dtype=torch.uint8)
    counts.scatter_add_(-1, ix, torch.ones_like(ix, dtype=torch.uint8))
    return counts


def batch(x, q, t):
    n = t[:, 0]
    j = q[:, 5].long()
    bits = 1 << torch.arange(22)
    valid = bits[None, :] < (1 << n[:, None])
    best = t[:, 1:3].gather(1, j[:, None]).long()
    hit = (bits[None, :] & best) != 0
    assert hit.any(1).all() and (valid & ~hit).any(1).all() and not (hit & ~valid).any()
    width = int(n.max())
    return (
        histogram(x[:, : 5 + width]),
        j,
        valid[:, :width].contiguous(),
        hit[:, :width].contiguous(),
        n.float(),
    )


def step(model, opt, inputs):
    counts, j, valid, hit, n = inputs
    opt.zero_grad(set_to_none=True)
    y = model.dense(counts, j, valid)
    y.retain_grad()
    lp = y.log_softmax(-1)
    costs = -0.995 * lp.masked_fill(~hit, -1e6).logsumexp(-1) - 0.005 * (lp * valid).sum(-1) / n
    loss = costs.mean()
    loss.backward()
    grad = y.grad.masked_fill(~valid, 0).abs().amax(1)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, foreach=False)
    opt.step()
    return torch.stack((loss.detach(), grad.min(), grad.max(), norm.detach()))
