"""City-level AUC statistics shared by the tables: the mean over cities of the within-city AUC, with intervals that
resample cities and, inside each, panorama groups. Every comparison is on the same rows."""
import numpy as np, pandas as pd
from scipy.stats import rankdata

MIN = 10  # a city enters with at least this many labels of each class


def auc(y, z):
    n1 = y.sum(); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(z)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def city_table(d, cols, y="y"):
    """One row per eligible city: n, n1 and the AUC of each score column."""
    out = {}
    for c, g in d.groupby("city"):
        t = g[y].to_numpy(int)
        if min(t.sum(), len(t) - t.sum()) >= MIN:
            out[c] = dict(n=len(t), n1=int(t.sum()), **{k: auc(t, g[k].to_numpy()) for k in cols})
    return pd.DataFrame(out).T


def boot(d, cols, y="y", n=1000, seed=0):
    """``n`` draws of the city-mean AUC of each column (rows: draws)."""
    r = np.random.default_rng(seed); C = city_table(d, cols, y).index; pre = []
    for c in C:
        g = d[d.city == c].sort_values("grp"); f = pd.factorize(g.grp)[0]
        st = np.r_[0, np.flatnonzero(np.diff(f)) + 1, len(f)]
        pre.append((g[y].to_numpy(int), g[cols].to_numpy(), st))
    inner = np.full((len(C), 200, len(cols)), np.nan)  # 200 panorama draws per city, reused across city draws
    for i, (t, z, st) in enumerate(pre):
        k = len(st) - 1; L = np.diff(st)
        for b in range(200):
            q = r.integers(0, k, k); ix = np.repeat(st[q], L[q]) + np.concatenate([np.arange(m) for m in L[q]])
            for j in range(len(cols)): inner[i, b, j] = auc(t[ix], z[ix, j])
    B = np.empty((n, len(cols)))
    for b in range(n):
        q = r.integers(0, len(C), len(C)); B[b] = np.nanmean(inner[q, r.integers(0, 200, len(C))], 0)
    return B


def compare(d, a, b, y="y"):
    """City-mean AUC of columns ``a`` and ``b`` and of ``b - a``, each with a 95% interval, and the city count."""
    t = city_table(d, [a, b], y)
    if len(t) < 3:
        return None
    B = boot(d, [a, b], y); q = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5]).round(3))
    return dict(cities=len(t), n=int(t.n.sum()), a=round(t[a].mean(), 3), a_ci=q(B[:, 0]), b=round(t[b].mean(), 3), b_ci=q(B[:, 1]),
                diff=round((t[b] - t[a]).mean(), 3), diff_ci=q(B[:, 1] - B[:, 0]), worse=int((t[b] < t[a]).sum()))
