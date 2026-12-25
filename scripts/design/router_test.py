"""What gain could a router show over the best mix of fixed choices, and how far is its stated error off?

router_test.py <arrays.npz> <worlds> <seen|drawn> <clear> [clear ...]

Marks of the last day are invented for the unread requests as in own_day.py. For each fold a router learns from all other
requests, except those with a set of tools that stands in the fold, what each set-up solves: a straight line through 16
features of a request. One of them tells whether a call is needed, more or less clearly (0 not at all, 2 right in 84%, 4 in
98%), fifteen say nothing. The opponent is the best mix of fixed choices at the router's average cost, chosen on the judged
requests, without the kind of a request. The truth is what the five routers would solve on many new requests.
"""

import sys

import numpy as np
from own_day import WIDER, Worlds, columns, load
from scipy.stats import norm

FEATURES = 16
FRESH = 6000


def front(cost, share, whole, most=6):
    """Set-ups that no other beats in both cost and success, the dearest six of them."""
    kept, top = [], -1
    for j in np.argsort(cost):
        if whole[j] and share[j] > top:
            kept.append(j)
            top = share[j]
    return np.array(kept[-most:])


def mix(cost, solved, at):
    """What the best mix of fixed choices solves at this average cost: the two it is made of and the second one's part."""
    corners = []
    for j in np.argsort(cost, kind="stable"):
        if corners and solved[j] <= solved[corners[-1]]:
            continue
        while len(corners) > 1:
            a, b = corners[-2:]
            if (solved[b] - solved[a]) * (cost[j] - cost[a]) <= (solved[j] - solved[a]) * (cost[b] - cost[a]):
                corners.pop()
            else:
                break
        corners.append(j)
    k = int(np.searchsorted(cost[corners], at))
    if k == 0 or k == len(corners):
        j = corners[min(k, len(corners) - 1)]
        return solved[j], j, j, 0.0
    a, b = corners[k - 1], corners[k]
    w = (at - cost[a]) / (cost[b] - cost[a])
    return solved[a] * (1 - w) + solved[b] * w, a, b, w


def features(rng, kind, clear, group=None):
    x = rng.standard_normal((len(kind), FEATURES + 1))
    if group is not None:  # requests on the same tools read alike
        x = np.sqrt(0.5) * x + np.sqrt(0.5) * rng.standard_normal((group.max() + 1, FEATURES + 1))[group]
    x[:, 0] = 1
    x[:, 1] = clear * (kind - 0.4) + rng.standard_normal(len(kind))
    return x


def main(path, worlds, how, clears):
    d = load(path, "all")
    X, there, cost, whole, _ = columns(d)
    W = Worlds(d, X, there, how == "drawn")
    F, rng, day = W.F, W.rng, len(d["days"]) - 1
    on = np.flatnonzero(there[day])
    ours = on[front(cost[day, on], W.share[on], whole[day, on])]
    each, K = cost[day, ours], len(ours)
    kind = np.isin(np.r_[d["cat"], d["left_cat"]][F.order], d["no_call"]).astype(int)
    known = np.isin(d["cat"], d["no_call"]).astype(int)
    judged = np.flatnonzero(F.part > 0)
    group = np.unique(F.group[judged], return_inverse=True)[1]
    G, n = group.max() + 1, len(judged)
    P = []
    for c in (0, 1):
        q = (W.mix * (known == c) / (W.mix * (known == c)).sum()) @ X[:, ours]
        P.append(q * (1 - W.down[ours]) + (1 - q) * W.up[ours])
    P, part = np.array(P), np.array([(kind[judged] == 0).mean(), (kind[judged] == 1).mean()])
    fixed = part @ P
    print(f"{d['days'][day]}, truth: {how}, {worlds} worlds; {K} set-ups solve {np.round(100 * fixed, 1).tolist()} at {np.round(1000 * each, 3).tolist()} dollars per 1,000")
    print(f"  where a call is needed {np.round(100 * P[0], 1).tolist()}, where none is needed {np.round(100 * P[1], 1).tolist()}")
    print(f"  the best one for each kind solves {100 * (part @ P.max(1) - fixed.max()):.1f} points more than the best single one")
    learn = [np.flatnonzero((F.part != f) & ~np.isin(F.group, F.group[F.part == f])) for f in range(1, 6)]
    judge = [np.flatnonzero(F.part == f) for f in range(1, 6)]
    place = np.full(F.tasks, -1)
    place[judged] = np.arange(n)
    step = (fixed[-1] - fixed[0]) / max(each[-1] - each[0], 1e-12)
    prices = {"success alone": 0.0, "success and cost": step}
    keep = {(clear, what): [] for clear in clears for what in prices}
    new = (rng.random(FRESH) < part[1]).astype(int)
    ridge = 50 * np.eye(FEATURES + 1)
    ridge[0, 0] = 1e-6
    for start in range(0, worlds, 20):
        for y in W.draw(min(20, worlds - start))[:, :, ours].astype(float):
            solved = y[judged].mean(0)
            for clear in clears:
                x, fresh = features(rng, kind, clear, F.group), features(rng, new, clear)
                fits = []
                for f in range(5):
                    a = x[learn[f]]
                    fits.append(np.linalg.solve(a.T @ a + ridge, a.T @ y[learn[f]]))
                for what, price in prices.items():
                    choice, true, paid = np.empty(n, int), 0.0, 0.0
                    for f in range(5):
                        t, w = judge[f], len(judge[f]) / n
                        choice[place[t]] = (x[t] @ fits[f] - price * each).argmax(1)
                        far = (fresh @ fits[f] - price * each).argmax(1)
                        true += w * P[new, far].mean()
                        paid += w * each[far].mean()
                    true -= mix(each, fixed, paid)[0]
                    mine, cents = y[judged, choice], each[choice]
                    best, a, b, w = mix(each, solved, cents.mean())
                    slope = (solved[b] - solved[a]) / (each[b] - each[a]) if a != b else 0.0
                    q = mine - (1 - w) * y[judged, a] - w * y[judged, b] - slope * (cents - cents.mean())
                    sums = np.bincount(group, q - q.mean(), G)
                    keep[clear, what].append((mine.mean() - best, np.sqrt((sums**2).sum() * G / (G - 1)) / n, true, (choice == choice[0]).mean()))
    for (clear, what), rows in keep.items():
        gain, error, true, one = np.array(rows).T
        off, error = gain - true, np.maximum(error, 1e-9)
        line = f"  kinds told apart in {norm.cdf(clear / 2):.0%}, {what}: true gain {100 * true.mean():+.2f}, measured {100 * gain.mean():+.2f}, stated error {100 * error.mean():.2f}, real {100 * off.std():.2f}"
        line += f"; 95% interval holds the truth in {np.mean(np.abs(off) <= 1.96 * error):.1%} (x1), {np.mean(np.abs(off) <= 1.96 * WIDER * error):.1%} (x{WIDER})"
        line += f"; factor asked for: {np.quantile(np.abs(off) / error, 0.95) / 1.96:.2f} for 95% intervals, {np.quantile(off / error, 0.95) / 1.645:.2f} for the 5% test, {np.quantile(off / error, 0.975) / 1.96:.2f} for the 2.5% test"
        print(line)
        line = "   "
        for level in (0.05, 0.025):
            for wider in (WIDER, 1):
                need = norm.isf(level) * wider * error.mean() + norm.ppf(0.8) * gain.std() - off.mean()
                ok = gain > norm.isf(level) * wider * error
                line += f" {level:.1%} x{wider}: wins {ok.mean():.0%}, falsely {np.mean(ok & (true <= 0)):.1%}, 80% chance at a true gain of {100 * need:.1f} |"
        print(line)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], [float(x) for x in sys.argv[4:]])
