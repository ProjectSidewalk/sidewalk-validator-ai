"""python gate_table.py <folds.csv> <runs> <PRIVATE_votes.pkl> [arm]: AI Agree votes in unseen development cities.

Each city is scored by the fold model that never saw it, through a map fitted on that model's own familiar validation rows.
Rules: the site's 0.92 bar under the type's prior (``today``), under the city's own incorrect share (``local``), and stricter bars."""
import sys
import numpy as np, pandas as pd
from final import build, gate, traffic_of, TYPES
from gate import priors, BAR
from scipy.stats import t as student, binom


def pooled(x, draws=2000, seed=0):
    """Weighted precision over cities, with a city bootstrap, a t lower bound over cities with >= 50 votes, and coverage."""
    r = np.random.default_rng(seed); a = (x.prec.fillna(0) * x.cover * x.weight).to_numpy(); b = (x.cover * x.weight).to_numpy()
    i = r.integers(0, len(x), (draws, len(x))); q = x[x.voted >= 50].prec
    ci = np.nanpercentile(a[i].sum(1) / np.maximum(b[i].sum(1), 1e-9), [2.5, 97.5]) if b.sum() else (np.nan, np.nan)
    tl = q.mean() - student.ppf(.975, len(q) - 1) * q.std() / np.sqrt(len(q)) if len(q) > 1 else np.nan
    return dict(cities=len(x), with50=len(q), votes=int(x.voted.sum()), prec=a.sum() / max(b.sum(), 1e-9), lo=ci[0], hi=ci[1], city_mean=q.mean(), t_lo=tl, worst=q.min(),
                under_bar=int((q < BAR).sum()), cover=b.sum() / x.weight.sum())


def main():
    F, R, V = sys.argv[1:4]; arm = sys.argv[4] if len(sys.argv) > 4 else "base"
    d = pd.read_csv(F); d = d[~d.sealed]; d["r"] = d.e.where(d.e.notna(), d.y).astype(int); votes = pd.read_pickle(V); gp, cp = priors(votes); tr = traffic_of(votes); out = []
    for f in range(5):
        h, v = build(d, R, {"base": arm}, f"city{f}", [42]); h, v = h.assign(z=h.base), v["base"]
        for name, rule, g in (("today", "today", BAR), ("local share", "local", BAR), ("bar 0.95", "today", .95), ("bar 0.97", "today", .97), ("bar 0.98", "today", .98), ("bar 0.99", "today", .99)):
            out.append(gate(h, v, gp, cp, tr, rule, g, draws=2)[1].assign(rule=name))
    x = pd.concat(out); x.to_csv(f"PRIVATE_gate_{arm}.csv", index=False)
    t = pd.DataFrame({k: pooled(g) for k, g in x.groupby(["type", "rule"], sort=False)}).T; print(t.astype(float).round(3).to_string())
    print("\nchance that a city passes a local check (Wilson lower bound >= 0.92) by its true precision")
    from live_votes import wilson
    for n in (50, 100, 200, 400):
        k = next((k for k in range(n + 1) if wilson(k / n, n)[0] >= BAR), None)
        print(n, "needs", k, {p: round(float(binom.sf(k - 1, n, p)), 2) for p in (.90, .92, .95, .97, .99)} if k else "cannot pass")


if __name__ == "__main__":
    main()
