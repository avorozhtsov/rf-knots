"""Crossing-level policy. Each batch shares lengths, but parameters are independent of both dimensions."""

import torch
import numpy as np
from torch import nn


def inputs(a, b, n):
    size, L = a.shape
    assert (
        b.shape == a.shape
        and np.all((abs(a) > 0) & (abs(a) < n))
        and np.all((abs(b) > 0) & (abs(b) < n))
    )
    w = np.concatenate((a, b), axis=0).astype(np.int32)
    lane = abs(w)
    h = [np.sign(w), lane / n, (lane == 1), (lane == n - 1)]
    for step in (-2, -1, 1, 2):
        delta = np.roll(lane, -step, 1) - lane
        h.extend(
            [delta.clip(-2, 2) / 2, delta == 0, abs(delta) == 1, np.roll(np.sign(w), -step, 1)]
        )
    feat = np.stack(h, -1).astype("f")
    row = np.arange(size)
    g = abs(a)
    nbr = np.empty((size, L, 4), np.int32)
    for k, seq in enumerate([range(L), range(L - 1, -1, -1)]):
        last = np.zeros((size, n + 1), np.int32)
        for j in list(seq) * 2:
            for side in [0, 1]:
                ix = g[:, j] + side
                nbr[:, j, k * 2 + side] = last[row, ix]
                last[row, ix] = j
    u = np.roll(a, -1, 1)
    valid = np.stack(
        [
            np.ones_like(a, dtype=bool),
            abs(abs(a) - abs(u)) > 1,
            (a == np.roll(a, -2, 1)) & (a * u > 0) & (abs(a - u) == 1),
        ],
        2,
    )
    return [
        torch.from_numpy(np.ascontiguousarray(m))
        for m in (feat, nbr, a.astype("f"), b.astype("f"), valid)
    ]


def mlp(a, h, b):
    return nn.Sequential(nn.Linear(a, h), nn.GELU(), nn.Linear(h, b))


class Lane(nn.Module):
    def __init__(self, c=48):
        super().__init__()
        self.stem = mlp(20, 48, 24)
        self.key = nn.Linear(24, 8)
        self.project = mlp(48 + 5 * 5, 96, c)
        self.message = mlp(c * 5, 96, c)
        self.norm = nn.LayerNorm(c)
        self.seq = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(3 * c), mlp(3 * c, 96, c)) for _ in range(3)]
        )
        self.direction = mlp(2 * c, 96, c)
        self.milestone = mlp(3 * c, 96, 3 * c)
        self.bias = nn.Linear(c, 3)
        self.c = c

    def forward(self, feat, nbr, a, b, valid):
        B, L = a.shape
        u, v = self.stem(feat).chunk(2, 0)
        pos = torch.arange(L, device=a.device, dtype=torch.int32)
        roll = (pos[:, None] + pos) % L
        # Every cyclic alignment uses each site of the target exactly once.
        bank = (roll[:, :, None] == pos).float().reshape(L * L, L)
        rotated = (bank @ b.T).T.reshape(B, L, L)
        key = (bank @ self.key(v)).reshape(B, L, 8 * L)
        signed = (rotated == a[:, None]).float()
        same = (rotated.abs() == a[:, None].abs()).float()
        scores = (signed + same).sum(2) + torch.bmm(key, self.key(u).reshape(B, -1, 1)).squeeze(
            2
        ) / (8 * L) ** 0.5
        att = scores.softmax(1)
        # The probability of b at relative positions given the aligned rotation.
        ix = (pos - pos[:, None]) % L
        weights = (att @ (ix.flatten()[None, :] == pos[:, None]).float()).reshape(B, L, L)
        aligned = torch.bmm(weights, v)
        features = []
        for offset in (-2, -1, 0, 1, 2):
            w = weights.roll(-offset, 1)
            diff = b[:, None].abs() - a[:, :, None].abs()
            features.extend(
                [
                    (w * f).sum(-1)
                    for f in (
                        (diff == 0).float(),
                        (diff.abs() == 1).float(),
                        (diff.clamp(-2, 2) * 0.5),
                        (a[:, :, None] == b[:, None]).float(),
                        b[:, None].sign(),
                    )
                ]
            )
        z = self.project(torch.cat([u, aligned, torch.stack(features, 2)], 2))
        adjacency = (nbr[:, :, :, None] == pos).float().reshape(B, 4 * L, L)
        for i, layer in enumerate(self.seq):
            z = z + layer(torch.cat((z.roll(1, 1), z, z.roll(-1, 1)), 2))
            if i < 2:
                t = self.norm(z)
                messages = torch.bmm(adjacency, t).reshape(B, L, 4 * self.c)
                z = z + self.message(torch.cat((t, messages), 2))
        direction = self.direction(torch.cat((z.mean(1), z.amax(1)), 1))
        local = torch.cat((z, z.roll(-1, 1), z.roll(-2, 1)), 2)
        moves = self.milestone(local).reshape(B, L, 3, self.c)
        y = 20 * (
            nn.functional.normalize(direction, dim=-1)[:, None, None]
            * nn.functional.normalize(moves, dim=-1)
        ).sum(-1) + self.bias(z)
        return y.masked_fill(~valid, -1e6).flatten(1)


def batch(raw):
    n, L = map(int, raw[0, :2])
    assert np.all(raw[:, :2] == raw[0, :2])
    args = inputs(raw[:, 5 : 5 + L], raw[:, 38 : 38 + L], n)
    good = np.zeros((len(raw), L * 3), bool)
    for t in range(15):
        code = raw[:, 71 + t].astype("i")
        j, k = code // 3, code % 3
        coverage = np.zeros(len(raw), np.int64)
        for i in range(3):
            coverage |= (1 << ((j + i) % L).astype(np.int64)) * (i <= k)
        if not t:
            seen = np.zeros_like(coverage)
        mask = (raw[:, 4] > t) & ((coverage & seen) == 0)
        good[mask, code[mask]] = True
        seen |= coverage
    valid = args[-1].flatten(1).numpy()
    assert (good <= valid).all() and good.any(1).all() and (valid & ~good).any(1).all()
    return args + [torch.from_numpy(good)]
