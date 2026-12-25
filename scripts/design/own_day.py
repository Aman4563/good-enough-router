"""How often could a cheap pick be shown to hold on its own day? Invented marks for the unread requests.

own_day.py <arrays.npz> <worlds> <seen|drawn|edge|rough> <call|all> <margin> [sure] [gone]

Each unread request gets the marks of a looked-at request of its kind, partly shared within its set of tools (0.09 of the
disagreement, as measured). No unread mark is known here.
seen   the true shares are those of the looked-at requests
drawn  those within 10 points of a day's leader are pulled together by the part of their spread that is luck
edge   one dear leader on all days, every other set-up cheap and exactly the margin behind
rough  the same with more disagreement between two set-ups and more agreement within a set of tools
sure   how sure the rule has to be on the evidence, one-sided: 0.95 unless given
gone   the part of all models, drawn anew for every 25 worlds, that isn't sold any more on any day: none unless given
"""

import sys

import numpy as np
from engine import Frame, choose, judge, percent, ratio, truly
from scipy.special import ndtri
from scipy.stats import norm

SHARED = 0.09
WIDER = 1.25


def load(path, only):
    d = dict(np.load(path))
    a, b = np.isin(d["cat"], d["no_call"]), np.isin(d["left_cat"], d["no_call"])
    a, b = {"call": (~a, ~b), "all": (a | True, b | True)}[only]
    for name in ("group", "cat"):
        d[name] = d[name][a]
    for name in ("left_group", "left_cat", "left_fold"):
        d[name] = d[name][b]
    for i in range(len(d["days"])):
        d[f"marks{i}"] = d[f"marks{i}"][a]
        d[f"usd{i}"] = d[f"each{i}"][a].mean(0)
    return d


def columns(d):
    """One column for each run of a set-up: marks were carried from list to list until June 2025."""
    days, at, X, name = d["days"], {}, [], []
    run = lambda i: 0 if days[i] <= "2025-06-14" else i  # noqa: E731
    for i in range(len(days)):
        m = d[f"marks{i}"]
        share = np.nanmean(m, 0)
        for j, n in enumerate(d[f"names{i}"]):
            if (n, run(i)) in at or share[j] < share.max() - 0.20:
                continue
            at[(n, run(i))] = len(X)
            name.append(n)
            X.append(np.where(np.isnan(m[:, j]), share[j] > 0.5, m[:, j]).astype(np.uint8))
    X = np.array(X).T
    there = np.zeros((len(days), X.shape[1]), bool)
    cost, whole = np.ones(there.shape), np.zeros(there.shape, bool)
    for i in range(len(days)):
        for j, n in enumerate(d[f"names{i}"]):
            if (k := at.get((n, run(i)))) is not None:
                there[i, k], cost[i, k], whole[i, k] = True, d[f"usd{i}"][j], d[f"whole{i}"][j]
    return X, there, cost, whole, np.array([n.removesuffix("-FC") for n in name])


class Worlds:
    """Draws marks for the unread requests; the looked-at ones stay as they are."""

    def __init__(self, d, X, there, drawn, seed=20261226):
        self.rng, self.X = np.random.default_rng(seed), X
        n = len(d["cat"])
        part = np.r_[np.zeros(n, int), d["left_fold"] + 1]
        self.F = F = Frame(np.r_[d["group"], d["left_group"]], part)
        self.source = np.r_[np.arange(n), np.full(len(d["left_cat"]), -1)][F.order]
        cat = np.r_[d["cat"], d["left_cat"]][F.order]
        self.kinds, mix = [], np.zeros(n)
        for c in np.unique(cat):
            pool = np.flatnonzero(d["cat"] == c)
            pool = pool if len(pool) else np.arange(n)
            t = np.flatnonzero((cat == c) & (self.source < 0))
            mix[pool] += len(t) / len(pool)
            self.kinds.append((t, pool))
        self.mix = mix / mix.sum()
        seen = self.mix @ X
        share = seen.copy()
        if drawn:
            done = np.zeros(len(share), bool)
            for day in there:
                near = np.flatnonzero(day & (seen > seen[day].max() - 0.10))
                if len(near) < 3:
                    continue
                x = X[:, near].astype(float)
                y = x - x.mean(1, keepdims=True)
                sums = np.zeros((d["group"].max() + 1, len(near)))
                np.add.at(sums, d["group"], y - y.mean(0))
                luck = (sums**2).sum() / n**2 / (len(near) - 1) / x.mean(0).var(ddof=1)
                new = seen[near].mean() + max(0, 1 - luck) * (seen[near] - seen[near].mean())
                share[near[~done[near]]] = new[~done[near]]
                done[near] = True
        self.share = share
        self.up = np.clip((share - seen) / np.maximum(1 - seen, 1e-9), 0, 1)
        self.down = np.clip((seen - share) / np.maximum(seen, 1e-9), 0, 1)

    def draw(self, B):
        rng, F = self.rng, self.F
        rows = np.tile(self.source, (B, 1))
        for t, pool in self.kinds:
            common = rng.choice(pool, (B, F.groups))[:, F.group[t]]
            own = rng.choice(pool, (B, len(t)))
            rows[:, t] = np.where(rng.random(own.shape) < np.sqrt(SHARED), common, own)
        Y = self.X[rows]
        if self.up.any() or self.down.any():
            u = rng.random(Y.shape, np.float32)
            flip = np.where(Y == 1, u < self.down, u < self.up) & (self.source < 0)[None, :, None]
            Y = (Y ^ flip).astype(np.uint8)
        return Y


def invented(rng, share, B, F, common, grouped):
    """Marks with given true shares: a common difficulty, a part shared by a group and a set-up, the rest its own."""
    e = rng.standard_normal((B, F.tasks, len(share)), np.float32) * np.float32(np.sqrt(1 - common - grouped))
    e += rng.standard_normal((B, F.tasks, 1), np.float32) * np.float32(np.sqrt(common))
    e += rng.standard_normal((B, F.groups, len(share)), np.float32)[:, F.group] * np.float32(np.sqrt(grouped))
    return (e < ndtri(share).astype(np.float32)).astype(np.uint8)


def pooled(Y, F, a, b, use):
    """Solved by a minus solved by b on one day, the folds in use pooled by their tasks."""
    top, bottom = np.zeros(Y.shape[:2], np.float32), np.zeros(Y.shape[:2], np.float32)
    for f in range(a.shape[1]):
        t = np.flatnonzero(F.part == f + 1)
        x, y = (np.take_along_axis(Y[:, t], np.maximum(k[:, f], 0)[:, None, None], 2)[..., 0] for k in (a, b))
        top[:, t] = np.where(use[:, f, None], x.astype(np.float32) - y, 0)
        bottom[:, t] = use[:, f, None]
    return ratio(top, bottom, F)


def cells(Y, F, share, lead, pick, sums, margin):
    """The table: how far the choice of one day is behind the leader of a later one. Cells with one and the same run are left out."""
    size, D = F.fold_size, lead.shape[1]
    for i in range(D):
        has = pick[:, i] >= 0
        for j in range(i + 1, D):
            for what, a, use in (("cheap choice", pick[:, i], has), ("dear choice, same folds", lead[:, i], has), ("dear choice, five folds", lead[:, i], has | True)):
                some = (use & (a != lead[:, j])).any(1)
                if not some.any():
                    continue
                mean, error = pooled(Y, F, a, lead[:, j], use)
                gap = np.where(use, share[np.maximum(a, 0)] - share[lead[:, j]], 0) * size
                true = gap.sum(1) / np.maximum((use * size).sum(1), 1)
                for w in (1, WIDER):
                    low, high = mean - 1.96 * w * error, mean + 1.96 * w * error
                    within, behind = low > -margin, high < -margin
                    wrong = (within & (true <= -margin)) | (behind & (true > -margin))
                    fine = np.abs(mean - true) <= 1.96 * w * error + 1e-12
                    sums.setdefault((what, w), []).append([(x & some).sum() for x in (some, fine, within, behind, wrong)])


def report(mean, error, pairs, days, few, folds, true, margin):
    n = np.round(pairs * 45)
    bars = [
        ("at least 23 of 45 pairs", n >= 23),
        ("at least 12 of 45 pairs", n >= 12),
        ("at least 9 pairs on at least 3 days", (n >= 9) & (days >= 3)),
        ("at least 9 pairs on at least 3 days and in at least 3 folds", (n >= 9) & (days >= 3) & (folds >= 3)),
        ("at least one pair", n >= 1),
    ]
    e = mean - true
    for label, run in bars:
        line = f"  {label}: run in {percent(run)}"
        for level in (0.05, 0.025):
            for wider in (WIDER, 1):
                ok = run & (mean - norm.isf(level) * wider * error > -margin)
                wrong = ok & (true <= -margin + 1e-9)
                line += f" | {level:.1%} x{wider}: passes {percent(ok)}, falsely {percent(wrong)}"
        print(line)
        if run.sum() > 20:
            x, s = e[run], np.maximum(error[run], 1e-9)
            print(
                f"    where run: {days[run].mean():.1f} days, {few[run].mean():.1f} different picks, true gap {100 * true[run].mean():.2f}, estimate off by {100 * x.mean():+.2f}, "
                f"spread {100 * x.std():.2f}, stated {100 * s.mean():.2f}; 95% interval holds the truth in {percent(np.abs(x) <= 1.96 * s)} (x1), {percent(np.abs(x) <= 1.96 * WIDER * s)} (x{WIDER}); "
                f"factor asked for: {np.quantile(np.abs(x) / s, 0.95) / 1.96:.2f} for 95% intervals, {np.quantile(x / s, 0.95) / 1.645:.2f} for the 5% test, {np.quantile(x / s, 0.975) / 1.96:.2f} for the 2.5% test"
            )


def main(path, worlds, how, only, margin, sure=0.95, gone=0.0):
    d = load(path, only)
    X, there, cost, whole, name = columns(d)
    W = Worlds(d, X, there, how == "drawn")
    F, share, z = W.F, W.share, norm.ppf(sure)
    even = how in ("edge", "rough")
    if even:  # the real comings and goings, one leader added
        K = X.shape[1] + 1
        share, there = np.r_[0.84, np.full(K - 1, 0.84 - margin)], np.c_[np.ones(len(there), bool), there]
        cost = np.tile(np.r_[10, 1 + W.rng.permutation(K - 1) * 1e-3], (len(there), 1))
        whole, name = np.ones(there.shape, bool), np.arange(K).astype(str)
    print(f"requests: {only}, margin {100 * margin:g}, truth: {how}, evidence {sure:.0%} sure, {gone:.0%} of the models not sold, {worlds} worlds")
    print(f"  {len(d['days'])} days, {int(there.sum(1).min())} to {int(there.sum(1).max())} set-ups near the top a day, folds {F.fold_size.tolist()}")
    two = not even and only == "all"  # what the same picks do on each kind
    if two:
        call = ~np.isin(d["cat"], d["no_call"])
        on = [(W.mix * s / (W.mix * s).sum()) @ X for s in (call, ~call)]
        on = [q * (1 - W.down) + (1 - q) * W.up for q in on]
    out, B, table, listed, model = [], 25, {}, there, np.unique(name, return_inverse=True)[1]
    for _ in range(0, worlds, B):
        Y = invented(W.rng, share, B, F, *((0.765, 0.101) if how == "edge" else (0.6, 0.25))) if even else W.draw(B)
        if gone:
            there = listed & (W.rng.random(model.max() + 1) >= gone)[model]
        lead, pick = choose(Y, F, there, cost, whole, margin, z)
        mean, error, pairs = judge(Y, F, lead, pick)
        has = pick >= 0
        if not even and only == "call":
            cells(Y, F, share, lead, pick, table, margin)
        rows = list(zip(pick, lead, has, strict=True))
        same = np.array([(name[p[h]] == name[q[h]]).mean() if h.any() else 0 for p, q, h in rows])
        few = np.array([len(set(p[h].tolist())) for p, _, h in rows])
        below = (np.where(there, share, -1).max(1)[None, :, None] - share[lead]).mean((1, 2))
        kinds = [truly(q, F, lead, pick) for q in on] if two else [mean * 0] * 2
        out.append(np.c_[mean, error, pairs, truly(share, F, lead, pick), same, few, below, *kinds, has.any(2).sum(1), has.any(1).sum(1), has.mean(2)])
    if even:
        gap = Y[:, :, 1].astype(np.float32) - Y[:, :, 0]
        wide = ratio(gap, np.ones_like(gap), F)[1] / np.sqrt(gap.var(1) / F.tasks)
        print(f"  leader and a cheap one disagree on {percent(gap != 0)}; drawing whole sets of tools makes the error {wide.mean():.2f} times as large")
    o = np.concatenate(out)
    mean, error, pairs, true, same, few, below, call, none, days, folds = o[:, :11].T
    some = pairs > 0
    print(f"  pairs with a cheap pick {percent(pairs)} (nine of ten worlds {np.quantile(pairs, 0.05):.0%} to {np.quantile(pairs, 0.95):.0%}), no pick at all in {percent(~some)}; by day in % {np.round(100 * o[:, 11:].mean(0)).astype(int).tolist()}")
    if some.any():
        print(f"  pick and leader one model in two forms {percent(same[some])}; leader below the truly best of its day by {100 * below.mean():.2f}")
    report(mean, error, pairs, days, few, folds, true, margin)
    for (what, w), rows in table.items():
        n, fine, within, behind, wrong = np.sum(rows, 0)
        print(f"  later cells, {what}, x{w}: {n / worlds:.1f} a world; 95% interval holds the truth in {fine / n:.1%}; within {within / n:.0%}, behind {behind / n:.0%}, can't tell {1 - (within + behind) / n:.0%}, wrongly named {wrong / n:.1%}")
    if two:
        ok = (pairs >= 0.5) & (mean - 1.645 * error > -margin)
        print(f"  the same picks where a call is needed {100 * call[some].mean():.1f} points, where none is needed {100 * none[some].mean():+.1f}; of the worlds that pass at 5% (x1, half of the pairs), truly {100 * margin:g} or more behind where a call is needed: {percent(call[ok] <= -margin)}")


if __name__ == "__main__":
    path, worlds, how, only, margin, *sure = sys.argv[1:]
    main(path, int(worlds), how, only, float(margin) / 100, *map(float, sure))
