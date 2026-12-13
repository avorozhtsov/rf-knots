"""Cardinality-independent A -> {B_i} policy on cyclic braid words."""

import torch
from torch import nn
from torch.nn import functional as F


def block(i, o):
    return nn.Sequential(nn.Linear(i, 128), nn.GELU(), nn.Linear(128, o))


class SetRank(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in ["attention", "mean"]
        self.arm = arm
        self.local = nn.Embedding(343, 96)
        self.code = nn.Sequential(nn.Linear(96, 128), nn.GELU(), nn.LayerNorm(128))
        self.price = nn.Embedding(2, 128)
        self.gate = block(4 * 128, 1)
        self.direction = block(4 * 128, 128)
        self.q = nn.Linear(128, 64)
        self.k = nn.Linear(128, 64)
        self.milestone = block(4 * 128, 128)
        self.norm = nn.LayerNorm(128)

    def encode(self, words):
        u = words.long() + 3
        token = u.roll(-1, -1) + 7 * u + 49 * u.roll(1, -1)
        z = self.local(token).mean(-2)
        return self.code(z)

    def score(self, a, b, x, price, valid):
        h = self.price(price)
        if self.arm == "mean":
            # Keep every layer active, but all keys represent the same mean.
            b = b.mean(1, keepdim=True).expand_as(b)
        delta = b - a[:, None]
        g = self.gate(
            torch.cat((a[:, None].expand_as(b), b, delta.abs(), h[:, None].expand_as(b)), 2)
        ).squeeze(-1)
        mix = (g.softmax(1)[:, :, None] * b).sum(1)
        # The scalar gate also sets the residual scale for the mean control.
        v = mix - a
        direct = self.direction(torch.cat((a, mix, v, h), 1))
        local = self.q(x - a[:, None]) @ self.k(delta).transpose(1, 2) / 8
        ctx = (local + g[:, None, :]).softmax(-1) @ b
        scale = g.mean(1).sigmoid()[:, None, None]
        rep = x + scale * self.milestone(torch.cat((x, x - a[:, None], ctx, x * ctx), 2))
        value = (F.normalize(direct, dim=-1)[:, None] * F.normalize(self.norm(rep), dim=-1)).sum(
            -1
        ) * 20
        return value.masked_fill(~valid, -1e6)

    def forward(self, words, price, valid):
        e = self.encode(words)
        return self.score(e[:, 0], e[:, 1 : -valid.shape[1]], e[:, -valid.shape[1] :], price, valid)
