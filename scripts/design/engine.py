"""A rule that picks a cheap set-up on evidence, and judges it on tasks it hasn't seen, for many invented worlds at once.

Marks are worlds x tasks x set-ups, 0 or 1, tasks sorted by group and part. Part 0 are the looked-at tasks, 1 to 5 the
folds. A fold's pick is made on all other parts. Whole groups are drawn wherever something is said about uncertainty.
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

Z95 = 1.6448536
FOLDS = 5


class Frame:
    """How the tasks hang together: groups, parts, and cells (one group in one part)."""

    def __init__(self, group, part):
        self.order = np.lexsort((part, group))
        self.group = np.unique(group[self.order], return_inverse=True)[1]
        self.part = part[self.order]
        self.tasks = len(group)
        key = self.group * 10 + self.part
        self.cell = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        self.cell_part = self.part[self.cell]
        cell_group = self.group[self.cell]
        self.cell_size = np.diff(np.r_[self.cell, self.tasks])
        self.first = np.flatnonzero(np.r_[True, cell_group[1:] != cell_group[:-1]])
        self.groups = len(self.first)
        self.fold_size = np.array([(self.part == f).sum() for f in range(1, FOLDS + 1)])


def choose(Y, F, there, cost, whole, margin, z=Z95, share=0.5):
    """Leader and cheap pick (-1 if there is none) of every world, day and fold."""
    B, _, _ = Y.shape
    D = len(there)
    lead, pick = np.zeros((B, D, FOLDS), int), np.full((B, D, FOLDS), -1)
    w = np.arange(B)
    parts = np.stack([Y[:, F.part == f].sum(1, dtype=np.int32) for f in range(FOLDS + 1)], 1)
    total = parts.sum(1)
    for f in range(FOLDS):
        keep = F.cell_part != f + 1
        size = np.add.reduceat(F.cell_size * keep, F.first).astype(np.float64)
        n, g = size.sum(), (size > 0).sum()
        solved = (total - parts[:, f + 1]) / n
        for d in range(D):
            tie = np.where(there[d], solved - 1e-9 * cost[d] / cost[d].max(), -1)
            r = tie.argmax(1)
            lead[:, d, f] = r
            cheap = there[d] & whole[d] & (cost[d] <= cost[d][r][:, None] * share)
            cheap &= solved > (solved[w, r] - margin)[:, None]
            cheap[w, r] = False
            cols = np.flatnonzero(cheap.any(0))
            if not len(cols):
                continue
            gap = Y[:, :, cols].astype(np.int8) - np.take_along_axis(Y, r[:, None, None], 2).astype(np.int8)
            sums = np.add.reduceat(gap, F.cell, 1, dtype=np.int16) * keep[None, :, None]
            sums = np.add.reduceat(sums, F.first, 1, dtype=np.int32).astype(np.float64)
            mean = sums.sum(1) / n
            spread = (sums**2).sum(1) - 2 * mean * np.einsum("bgk,g->bk", sums, size) + mean**2 * (size**2).sum()
            low = mean - z * np.sqrt(np.maximum(spread, 0) * g / (g - 1)) / n
            price = np.where(cheap[:, cols] & (low > -margin), cost[d][cols], np.inf)
            j = price.argmin(1)
            has = np.isfinite(price[w, j])
            pick[has, d, f] = cols[j[has]]
    return lead, pick


def ratio(top, bottom, F):
    """Sum of top over sum of bottom, and its standard error if whole groups are drawn."""
    first = F.cell[F.first]
    top, bottom = np.add.reduceat(top, first, 1), np.add.reduceat(bottom, first, 1)
    n, g = bottom.sum(1), np.maximum((bottom > 0).sum(1), 2)
    mean = top.sum(1) / np.maximum(n, 1e-9)
    error = np.sqrt(((top - bottom * mean[:, None]) ** 2).sum(1) * g / (g - 1)) / np.maximum(n, 1e-9)
    return mean, error


def judge(Y, F, lead, pick):
    """Solved by the pick minus solved by the leader over all pairs of a day and a fold with a cheap pick, per task."""
    B, T, _ = Y.shape
    top, bottom = np.zeros((B, T), np.float32), np.zeros((B, T), np.float32)
    for f in range(FOLDS):
        t = np.flatnonzero(F.part == f + 1)
        y = Y[:, t]
        for d in range(lead.shape[1]):
            has = pick[:, d, f] >= 0
            if not has.any():
                continue
            a = np.take_along_axis(y, np.maximum(pick[:, d, f], 0)[:, None, None], 2)[..., 0].astype(np.float32)
            b = np.take_along_axis(y, lead[:, d, f][:, None, None], 2)[..., 0]
            top[:, t] += np.where(has[:, None], a - b, 0)
            bottom[:, t] += has[:, None]
    return *ratio(top, bottom, F), (pick >= 0).mean((1, 2))


def truly(share, F, lead, pick):
    """The same number if every set-up solved exactly its true share."""
    has = pick >= 0
    gap = np.where(has, share[np.maximum(pick, 0)] - share[lead], 0) * F.fold_size
    return gap.sum((1, 2)) / np.maximum((has * F.fold_size).sum((1, 2)), 1)


def percent(x):
    return f"{100 * np.mean(x):.1f}%"
