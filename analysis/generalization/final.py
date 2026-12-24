"""The one read of the sealed cities, and its dry run on a development fold.

    python final.py --folds F --runs R --votes V --out O          # sealed: arms and gate rule come from the locked pre-registration
    python final.py ... --standin 2 --best joint                  # dry run on development fold 2

Reference ``r``: the expert's vote where one exists, otherwise the training verdict. ``y`` (training verdict only) is secondary, and is what the
confidence map is fitted on, as in serving.
"""
import argparse, glob, itertools, json
import numpy as np, pandas as pd
from scipy.stats import t as student
from stats import auc, MIN
from gate import priors, votes_for, weights, BAR

TYPES = ["CurbRamp", "NoCurbRamp", "Obstacle", "SurfaceProblem", "Crosswalk"]

GATE_MIN = 20  # a city enters the gate read with at least this many labels of each class


def scores(runs, arm, t, split, seeds):
    """Mean logit over seeds, indexed by label, with the part column."""
    out = []
    for s in seeds:
        q = f"{runs}/{arm}.{'ALL' if 'joint' in arm else t}.{split}.s{s}.csv"; x = pd.read_csv(q); out.append(x[x.label_type == t].set_index("label_uid"))
    z = pd.concat([x.z.rename(i) for i, x in enumerate(out)], axis=1); assert z.notna().all().all()
    return pd.DataFrame(dict(z=z.mean(1), part=out[0].part))


def cells(h, y):
    """Eligible (type, city) cells: at least MIN labels of each class under reference ``y``; types with < 3 cities dropped."""
    n = h[h[y].notna()].groupby(["label_type", "city"])[y].agg(["sum", "size"]); n = n[(n["sum"] >= MIN) & (n["size"] - n["sum"] >= MIN)]
    k = n.groupby(level=0).size(); return n[n.index.get_level_values(0).isin(k[k >= 3].index)]


def compare(h, y, a="base", b="best", draws=2000, seed=0):
    """Primary statistic, its interval (one shared draw of cities, then panorama groups shared by all types) and the sign-flip p."""
    h = h[h[y].notna()]; E = cells(h, y).index; T = sorted({t for t, _ in E}); C = sorted(h.city.unique()); G = {}
    for t, c in E:
        g = h[(h.label_type == t) & (h.city == c)]; G[t, c] = (g[y].to_numpy(int), g[a].to_numpy(), g[b].to_numpy(), g.grp.to_numpy())
    A = pd.Series({k: auc(v[0], v[1]) for k, v in G.items()}); B = pd.Series({k: auc(v[0], v[2]) for k, v in G.items()}); D = B - A
    stat = lambda d: np.mean([d[t].mean() for t in d.index.get_level_values(0).unique()])
    r = np.random.default_rng(seed); grp = {c: h[h.city == c].grp.unique() for c in C}; P = {}
    for c in C:  # 200 panorama draws per city, shared by its types
        for i in range(200):
            m = pd.Series(np.bincount(r.integers(0, len(grp[c]), len(grp[c])), minlength=len(grp[c])), grp[c])
            for t in T:
                if (t, c) in G:
                    yy, za, zb, g = G[t, c]; ix = np.repeat(np.arange(len(yy)), m.reindex(g).to_numpy()); P[t, c, i] = (auc(yy[ix], za[ix]), auc(yy[ix], zb[ix])) if len(ix) else (np.nan, np.nan)
    S = []; per = {t: [] for t in T}
    for _ in range(draws):
        dr = [(c, r.integers(0, 200)) for c in r.choice(C, len(C))]; v = []
        for t in T:
            q = [P[t, c, i] for c, i in dr if (t, c) in G]
            if q: q = np.nanmean(q, 0); per[t].append((*q, q[1] - q[0])); v.append(q[1] - q[0])
        S.append(np.mean(v) if v else np.nan)
    ci = lambda x: np.nanpercentile(x, [2.5, 97.5], axis=0).round(3).tolist(); obs = stat(D); fl = []
    for s in itertools.product([1, -1], repeat=len(C)):
        w = dict(zip(C, s)); fl.append(stat(D * [w[c] for _, c in D.index]))
    lo = float(np.nanpercentile(S, 2.5)); p = float(np.mean(np.array(fl) >= obs - 1e-12)); worst = min(D[t].mean() for t in T)
    verdict = "FAILS" if obs <= 0 else "WORKS" if lo > 0 and p <= .05 and obs >= .005 and worst >= -.010 else "UNDECIDED"
    return dict(verdict=verdict, diff=round(obs, 4), ci=ci(S), signflip_p=round(p, 4), cities=len(C),
                per_type={t: dict(cities=len(D[t]), n=int(sum(len(G[t, c][0]) for c in D[t].index)), base=round(A[t].mean(), 3), best=round(B[t].mean(), 3), diff=round(D[t].mean(), 4),
                                  **{k + "_ci": [ci(per[t])[0][i], ci(per[t])[1][i]] for i, k in enumerate(("base", "best", "diff"))}) for t in T})


def gate(h, val, gp, cp, traffic, rule, g, y="r", draws=2000, seed=0):
    """Agree votes per eligible city: precision and coverage under the city's own class share; pooled with city weight = its label count."""
    R = []; keep = {}
    for (t, c), _ in cells_gate(h, y).iterrows():
        k = h[(h.label_type == t) & (h.city == c)]; v = val[val.label_type == t]; p = cp[t, c]; yy = k[y].to_numpy(int)
        m = votes_for(v.z.to_numpy(), v["y"].to_numpy(int), k.z.to_numpy(), p if rule == "local" else gp[t], g)[0]
        w = weights(yy, p); keep[t, c] = (yy, m, k.grp.to_numpy(), p)
        R.append(dict(type=t, city=c, n=len(k), voted=int(m.sum()), wrong=int((m & (yy == 1)).sum()), cover=w[m].sum(), prec=w[m & (yy == 0)].sum() / w[m].sum() if m.any() else np.nan, weight=traffic[t, c]))
    R = pd.DataFrame(R); out = {}; r = np.random.default_rng(seed)
    for t, x in R.groupby("type"):
        num = lambda z: (z.prec.fillna(0) * z.cover * z.weight).sum() / max((z.cover * z.weight).sum(), 1e-12); bs = []
        for _ in range(draws):
            a = b = 0.
            for i in r.integers(0, len(x), len(x)):
                yy, m, grp, p = keep[t, x.city.iloc[i]]; u, inv = np.unique(grp, return_inverse=True); mult = np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[inv]
                n1 = (mult * yy).sum(); n0 = mult.sum() - n1
                if not n1 or not n0: continue
                w = mult * np.where(yy == 1, p / n1, (1 - p) / n0) * x.weight.iloc[i]; a += w[m & (yy == 0)].sum(); b += w[m].sum()
            bs.append(a / b if b else np.nan)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if x.voted.sum() else (np.nan, np.nan); full = x[x.voted >= 50]; q = full.prec
        tlo = q.mean() - student.ppf(.975, len(q) - 1) * q.std() / np.sqrt(len(q)) if len(q) > 1 else np.nan  # cities as the unit, equal weight
        verdict = ("not assessable: too few cities" if len(full) < 5 else "passes the crowd gate (provisional)" if min(lo, tlo) >= BAR and (q >= .90).all() else "not shown to clear 0.92 (no hold follows)")
        out[t] = dict(cities=len(x), with_50_votes=len(full), voted=int(x.voted.sum()), below_bar=int((x.prec < BAR).sum()), prec=round(num(x), 3), ci=[round(lo, 3), round(hi, 3)],
                      city_mean=round(q.mean(), 3), city_t_lower=round(tlo, 3), worst=round(q.min(), 3), cover=round((x.cover * x.weight).sum() / x.weight.sum(), 3), verdict=verdict)
    return out, R


def cells_gate(h, y):
    n = h.groupby(["label_type", "city"])[y].agg(["sum", "size"]); return n[(n["sum"] >= GATE_MIN) & (n["size"] - n["sum"] >= GATE_MIN)]


def traffic_of(votes): return votes.groupby(["label_type", "city"]).size().to_dict()


def build(d, runs, arms, split, seeds):
    """The scored rows with one score column per arm, and each arm's own familiar validation rows (score ``z``)."""
    H, V = [], {k: [] for k in arms}
    for t in TYPES:
        x = d[d.label_type == t].set_index("label_uid"); f = {k: scores(runs, a, t, split, seeds) for k, a in arms.items()}; i = f["base"].index[f["base"].part == "held"]
        for k, q in f.items():
            assert set(q.index[q.part == "held"]) == set(i); w = q[q.part == "val"]; V[k].append(x.loc[w.index].assign(z=w.z).reset_index())
        H.append(x.loc[i].assign(**{k: q.z.loc[i] for k, q in f.items()}).reset_index())
    return pd.concat(H, ignore_index=True), {k: pd.concat(v, ignore_index=True) for k, v in V.items()}


def locked():
    """The arms and the gate rule named in the committed pre-registration, and its sha256."""
    import hashlib, os, re
    b = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../docs/unseen-cities-2026-12/prereg.md"), "rb").read(); s = b.decode()
    arms = re.search(r"^FROZEN ARMS: (.+)$", s, re.M); rule = re.search(r"^FROZEN GATE RULE: (today|local)$", s, re.M); assert arms and rule, "choices are not locked yet"
    return arms[1].split(", "), rule[1], hashlib.sha256(b).hexdigest()


def main():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--folds", required=True); a("--runs", required=True); a("--votes", required=True); a("--out")
    a("--standin", type=int, help="dry run: this development fold plays the sealed set, seed 42 only"); a("--best", default="", help="dry run only"); o = p.parse_args()
    d = pd.read_csv(o.folds); d["r"] = d.e.where(d.e.notna(), d.y).astype(int); d["nv"] = d.ca + d.cd + d.ea + d.ed; V = pd.read_pickle(o.votes); gp, cp = priors(V); res = {}
    if o.standin is None:
        assert not o.best; names, rule, res["prereg_sha256"] = locked(); split, seeds = "final0", [42, 43, 44]; best = [n for n in names if n != "base"]; assert len(best) <= 1
        seeds = seeds if best else [42]  # the gate alone needs only the served seed
    else:
        rule, split, seeds, best = "today", f"city{o.standin}", [42], [o.best] if o.best else []
    arms = dict(base="base", **{"best": b for b in best}); h, _ = build(d, o.runs, arms, split, seeds); one, val = build(d, o.runs, arms, split, [42])
    assert h.sealed.all() if o.standin is None else not h.sealed.any()
    if best:
        for k, g, y in (("primary", h, "r"), ("training verdicts", h, "y"), ("3+ votes", h[h.nv >= 3], "r"), ("experts only", h, "e")):
            res[k] = compare(g, y) if len(cells(g, y)) else "too few labels"
    use = "best" if best and res["primary"]["verdict"] == "WORKS" else "base"; res["gate arm"], res["gate rule"] = arms[use], rule
    res["gate"], R = gate(one.assign(z=one[use]), val[use], gp, cp, traffic_of(V), rule, BAR)
    if o.out: R.to_csv(o.out + ".cities.csv", index=False); json.dump(res, open(o.out + ".json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
