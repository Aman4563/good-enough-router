"""Do bounds from redrawn sets of tools decide like the bounds by formula in own_day.py? The same invented worlds.

redraw.py <arrays.npz> <worlds> <seen|drawn|edge|rough> <margin>

2,000 draws of whole sets of tools. The distance of every draw from the estimate is multiplied by 1.25. Run if at least 12 of
the 45 pairs have a cheap pick.
"""

import sys

import numpy as np
from engine import FOLDS, choose, truly
from own_day import WIDER, Worlds, columns, invented, load
from scipy.stats import norm

DRAWS = 2000


def by_group(Y, F, lead, pick):
    """Solved by the pick minus solved by the leader, and the number of task-pairs, for each set of tools."""
    top, bottom = np.zeros(Y.shape[:2]), np.zeros(Y.shape[:2])
    for f in range(FOLDS):
        t = np.flatnonzero(F.part == f + 1)
        y = Y[:, t]
        for d in range(lead.shape[1]):
            has = (pick[:, d, f] >= 0)[:, None]
            a, b = (np.take_along_axis(y, np.maximum(k[:, d, f], 0)[:, None, None], 2)[..., 0].astype(float) for k in (pick, lead))
            top[:, t] += np.where(has, a - b, 0)
            bottom[:, t] += has
    first = F.cell[F.first]
    return np.add.reduceat(top, first, 1), np.add.reduceat(bottom, first, 1)


def main(path, worlds, how, margin):
    d = load(path, "call")
    X, there, cost, whole, _ = columns(d)
    W = Worlds(d, X, there, how == "drawn")
    F, share, even = W.F, W.share, how in ("edge", "rough")
    if even:
        K = X.shape[1] + 1
        share, there = np.r_[0.84, np.full(K - 1, 0.84 - margin)], np.c_[np.ones(len(there), bool), there]
        cost = np.tile(np.r_[10, 1 + W.rng.permutation(K - 1) * 1e-3], (len(there), 1))
        whole = np.ones(there.shape, bool)
    unread = np.add.reduceat((F.part > 0).astype(int), F.cell[F.first]) > 0
    G, B, rows = int(unread.sum()), 25, []
    draws = W.rng.multinomial(G, np.full(G, 1 / G), DRAWS).astype(float)
    for _ in range(0, worlds, B):
        Y = invented(W.rng, share, B, F, *((0.765, 0.101) if how == "edge" else (0.6, 0.25))) if even else W.draw(B)
        lead, pick = choose(Y, F, there, cost, whole, margin)
        top, bottom = (x[:, unread] for x in by_group(Y, F, lead, pick))
        run, n = (pick >= 0).sum((1, 2)) >= 12, np.maximum(bottom.sum(1), 1)
        mean, g = top.sum(1) / n, np.maximum((bottom > 0).sum(1), 2)
        error = np.sqrt(((top - bottom * mean[:, None]) ** 2).sum(1) * g / (g - 1)) / n
        again = (draws @ top.T) / np.maximum(draws @ bottom.T, 1)
        low5, low, high = (mean + WIDER * (np.quantile(again, q, 0) - mean) for q in (0.05, 0.025, 0.975))
        true = truly(share, F, lead, pick)
        rows.append(np.c_[run, low5 > -margin, low > -margin, mean - norm.isf(0.05) * WIDER * error > -margin, mean - norm.isf(0.025) * WIDER * error > -margin, (low <= true) & (true <= high), np.abs(mean - true) <= 1.96 * WIDER * error])
    run, a5, a2, b5, b2, ina, inb = np.concatenate(rows).astype(bool).T
    say = lambda x: f"{100 * np.mean(x):.1f}%"  # noqa: E731
    print(f"requests that need a call, margin {100 * margin:g}, truth: {how}, {len(run)} worlds, {G} sets of tools; run in {say(run)}")
    print(f"  passes at 5%: redrawn {say(run & a5)}, formula {say(run & b5)}, decide differently {say(run & (a5 != b5))}")
    print(f"  passes at 2.5%: redrawn {say(run & a2)}, formula {say(run & b2)}, decide differently {say(run & (a2 != b2))}")
    print(f"  95% interval holds the truth where run: redrawn {say(ina[run])}, formula {say(inb[run])}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]) / 100)
