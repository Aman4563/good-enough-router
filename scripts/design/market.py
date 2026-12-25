"""Can "after how many months had half of the cheap picks fallen behind" be read off one window? A market whose half-life is known.

market.py. Better leaders come at random and each lifts the top by a random step. A pick starts up to 4 points behind and never
changes, as recorded marks don't. It ends when it is truly more than 5 points behind the leader of the day, or withdrawn.
"""

import numpy as np

rng = np.random.default_rng(20261226)


def histories(H, months, rate, step, sold):
    jumps = rng.poisson(rate, (H, months))
    size = np.where(jumps > 0, rng.gamma(np.maximum(jumps, 1e-9), step), 0)
    top = np.c_[np.zeros(H), np.cumsum(size, 1)]
    return top, rng.uniform(0, 4, (H, months + 1)), rng.exponential(sold, (H, months + 1))


def ended(top, own, sold, noise=None, need=0.0):
    H, M = top.shape
    e = np.zeros((H, 2, M)) if noise is None else noise
    gap = top[:, None, :] - (top - own)[:, :, None] + e[:, 0][:, None, :] - e[:, 1][:, :, None]
    age = np.arange(M)[None, :] - np.arange(M)[:, None]
    return (gap - need > 5) | (sold[:, :, None] < age[None]), age


def half(gone, age, last):
    """The smallest age at which at least half of the picks that can be followed so far have ended. 99: none in the window."""
    out = np.full(len(gone), 99)
    for k in range(last, 0, -1):
        i, j = np.where(age == k)
        out = np.where(gone[:, i, j].mean(1) >= 0.5, k, out)
    return out


for rate, step, sold in ((0.5, 4.0, 18), (0.25, 6.0, 18), (1.0, 2.5, 12)):
    gone, age = ended(*histories(4000, 60, rate, step, sold))
    truth = 1 + int(np.argmax([gone[:, *np.where(age == k)].mean() >= 0.5 for k in range(1, 40)]))
    print(f"market with {rate} better leaders a month, {step} points each, sold for {sold} months: true half-life {truth} months")
    for days in (7, 9, 13):
        top, own, left = histories(4000, days - 1, rate, step, sold)
        gone, age = ended(top, own, left)
        read = half(gone, age, days - 1)
        low, mid, high = ("never" if q > 90 else f"{q:.0f}" for q in np.quantile(read, [0.05, 0.5, 0.95]))
        print(f"  {days} months, no error of measurement: read off {low} to {high} in nine of ten histories (middle {mid}), never reached in {100 * (read == 99).mean():.0f}%, within a month of the truth in {100 * (abs(read - truth) <= 1).mean():.0f}%", end="")
        n, se = 500, 1.6
        first = se / np.sqrt(2) * rng.standard_normal((n, 2, days))
        again = [half(ended(top[:n], own[:n], left[:n], first + se / np.sqrt(2) * rng.standard_normal(first.shape))[0], age, days - 1) for _ in range(200)]
        a, b = np.quantile(np.stack(again), [0.025, 0.975], 0)
        print(f"; a 95% interval from redrawn tasks holds the truth in {100 * ((a <= truth) & (truth <= b)).mean():.0f}%")
print("one event ends every pick of every day (as on the looked-at issues); half-life by how many months of picks the window has before it:")
for before in range(1, 13):
    M = before + 2
    gone = np.zeros((1, M, M), bool)
    gone[:, :before, before:] = True
    age = np.arange(M)[None, :] - np.arange(M)[:, None]
    age = np.where(np.arange(M)[:, None] < before, age, -1)
    print(f"  {before}: {half(gone, age, M - 1)[0]}", end="")
print()
