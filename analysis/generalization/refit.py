"""Refit the confidence map to a city's own share of wrong labels, estimated from its first K human votes only.

    python refit.py <folds.csv> <runs> <votes.pkl> <order_h.pkl.gz> <order_a.pkl.gz>

Plan: docs/city-refit-2026-12/plan.md. ``order_h`` holds one row per human vote (uid, city, label_type, bad, ts), ``order_a`` one per AI vote (uid, city, label_type, res, ts).
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import beta
from sklearn.isotonic import IsotonicRegression
from final import build, traffic_of, TYPES
from gate import weights, BAR

KS, M, MINV, MINT = (25, 50, 100, 200, 400), 20, 20, 50
GRID = np.array(sorted({i / 10000 for i in range(5000, 10001, 25)} | {.999, .9993, .9995, .9997, .9998, .9999, .99992, .99994, .99996, .99997} | {i / 1e6 for i in range(999980, 1000001)}))


def tally(v):
    """(wrong, decided) labels among a set of votes: one per label, by the lean of its votes, ties dropped."""
    s = v.groupby("uid").bad.agg(["sum", "size"]); s = s[2 * s["sum"] != s["size"]]
    return int((2 * s["sum"] > s["size"]).sum()), len(s)


def shares(k, n, q):
    """The share of wrong labels each rule uses, from ``k`` wrong of ``n`` and the all-city share ``q``."""
    q = float(np.clip(q, 1e-3, 1 - 1e-3))
    return dict(today=q, raw=np.clip(k / n, .5 / n, 1 - .5 / n) if n else q, shrunk=(k + M * q) / (n + M), cautious=beta.ppf(.80, k + M * q, n - k + M * (1 - q)))


def accuracy(vz, vy, z, p, served=False):
    """P(label is right | score) from the isotonic map fitted at share ``p``; ``served`` reads it through float32 and the served grid."""
    m = IsotonicRegression(out_of_bounds="clip").fit(vz, vy, sample_weight=weights(vy, p) * len(vy))
    if not served: return 1 - m.predict(z)
    c = (1 / (1 + np.exp(z.astype(np.float32)))).astype(np.float32).astype(float); i = np.searchsorted(GRID, c, side="right") - 1  # the API keeps the last key <= confidence
    g = np.clip(GRID[np.clip(i, 0, None)], None, 1 - 1e-16); key = np.log1p(-g) - np.log(g)  # logit of p(incorrect) at the key
    acc = 1 - m.predict(np.where(GRID[np.clip(i, 0, None)] >= 1, np.log(2.0 ** -24), key))  # 1.0 stands for everything float32 rounds to 1
    return np.where(i < 0, 0, acc)


class Cell:
    """One type and city: evaluation labels, the votes that came first, and the scores of the model's validation labels."""
    def __init__(s, x, vz, vy, first, q, wrong, n, weight):
        s.y, s.z, s.g, s.vz, s.vy, s.first, s.q, s.weight = x.r.to_numpy(int), x.base.to_numpy(), pd.factorize(x.grp)[0], vz, vy, first, q, weight
        s.ab = (wrong + .5, n - wrong + .5); s.p = s.ab[0] / sum(s.ab)  # the truth share, unshrunk, with its uncertainty

    def mask(s, p, bar=BAR, served=False): return (s.z < 0) & (accuracy(s.vz, s.vy, s.z, p, served) >= bar)  # an Agree needs the verdict "correct", as in the API


def points(C, masks, truth=None):
    """Per-cell precision, coverage and count of Agree votes."""
    R = []
    for i, (c, m) in enumerate(zip(C, masks)):
        w = weights(c.y, c.p if truth is None else truth[i]); R.append((w[m & (c.y == 0)].sum(), w[m].sum(), int(m.sum()), c.weight))
    return np.array(R)


def pooled(R, fixed=None):
    """Pooled precision and coverage, and the number of cells under the bar among ``fixed`` ones (default: 20+ votes)."""
    a, b, n, w = R.T; pr = a / np.maximum(b, 1e-12)
    return (a * w).sum() / max((b * w).sum(), 1e-12), (b * w).sum() / w.sum(), int(((n >= MINV if fixed is None else fixed & (n > 0)) & (pr < BAR)).sum()), int((n >= MINV if fixed is None else fixed).sum())


def draws(C, sets, truth=None, n=2000, seed=0):
    """Bootstrap of (precision, coverage) for every rule on shared draws: cities, then panorama groups."""
    r = np.random.default_rng(seed); pre = []
    for i, c in enumerate(C):  # 200 panorama draws per cell, reused
        k = c.g.max() + 1; B = np.stack([s[i] for s in sets]).astype(float); T = np.full((200, len(sets), 2), np.nan)
        for j in range(200):
            m = np.bincount(r.integers(0, k, k), minlength=k)[c.g]; n1 = (m * c.y).sum(); n0 = m.sum() - n1
            p = r.beta(*c.ab) if truth is None else truth[i]
            if n1 and n0: w = m * np.where(c.y == 1, p / n1, (1 - p) / n0); T[j, :, 0] = B @ (w * (c.y == 0)); T[j, :, 1] = B @ w
        pre.append(T)
    W = np.array([c.weight for c in C]); O = np.empty((n, len(sets), 2))
    for b in range(n):
        q = r.integers(0, len(C), len(C)); t = np.stack([pre[i][r.integers(0, 200)] for i in q]); w = W[q][:, None]
        a, v = np.nansum(t[..., 0] * w, 0), np.nansum(t[..., 1] * w, 0); O[b, :, 0] = np.where(v > 0, a / np.maximum(v, 1e-12), np.nan); O[b, :, 1] = v / w.sum()
    return O


def table(C, rules, truth=None, fixed=None):
    """One row per rule: precision, coverage, intervals, cells under the bar, and the change from the first rule."""
    names = list(rules); S = [rules[k] for k in names]; O = draws(C, S, truth); ci = lambda v: np.nanpercentile(v, [2.5, 97.5]); T = {}; b0 = None
    for i, k in enumerate(names):
        pr, cv, un, nn = pooled(points(C, S[i], truth), fixed); b0 = b0 or (pr, cv); p, c, d, e = ci(O[:, i, 0]), ci(O[:, i, 1]), ci(O[:, i, 0] - O[:, 0, 0]), ci(O[:, i, 1] - O[:, 0, 1])
        T[k] = dict(prec=pr, lo=p[0], hi=p[1], cover=cv, c_lo=c[0], c_hi=c[1], under=un, of=nn, d_cover=cv - b0[1], dc_lo=e[0], dc_hi=e[1], d_prec=pr - b0[0], dp_lo=d[0], dp_hi=d[1])
    return pd.DataFrame(T).T


def matched_bar(C, target):
    """The bar on today's map whose pooled coverage is nearest ``target``."""
    A = [accuracy(c.vz, c.vy, c.z, c.q) for c in C]; best = min(np.arange(.50, .9951, .0025), key=lambda g: abs(pooled(points(C, [(c.z < 0) & (a >= g) for c, a in zip(C, A)]))[1] - target))
    return best, [(c.z < 0) & (a >= best) for c, a in zip(C, A)]


def ge2(v):
    """(wrong, decided) among labels with two or more votes and a majority."""
    s = v.groupby("uid").bad.agg(["sum", "size"]); s = s[(s["size"] >= 2) & (2 * s["sum"] != s["size"])]; return (2 * s["sum"] > s["size"]).astype(int)


def load():
    """Everything that does not depend on how many first votes are set aside."""
    F, R, V, OH, OA = sys.argv[1:6]; d = pd.read_csv(F); d = d[~d.sealed]; d["r"] = d.e.where(d.e.notna(), d.y).astype(int); dev = set(d.city); votes = pd.read_pickle(V); votes = votes[votes.city.isin(dev)]
    a, b = votes.ca + votes.ea, votes.cd + votes.ed; maj = votes[(a + b >= 2) & (a != b)].assign(bad=lambda x: (x.cd + x.ed > x.ca + x.ea).astype(int))
    H = pd.read_pickle(OH); H = H[H.city.isin(dev)].sort_values("ts", kind="stable"); A = pd.read_pickle(OA); A = A[A.city.isin(dev)]
    return traffic_of(votes), maj, H, A, [build(d, R, {"base": "base"}, f"city{f}", [42]) for f in range(5)]


def make(D, hold):
    """Cells whose evaluation labels exclude every label touched by the city's first ``hold`` votes; cities without vote times apart."""
    tr, maj, H, A, folds = D; timed = set(H.city.unique()); by = dict(list(H.groupby(["label_type", "city"]))); cells, late, untimed = {t: {} for t in TYPES}, {}, {t: {} for t in TYPES}; cut = 0
    for h, v in folds:
        for (t, c), x in h.groupby(["label_type", "city"]):
            vv = v["base"][v["base"].label_type == t]; o = maj[maj.label_type == t]; q = o[o.city != c].bad.mean(); first = None
            if c in timed:
                hv = by.get((t, c), H[:0])
                if len(hv) < hold: continue
                first = hv.iloc[:hold]; used = set(first.uid); s = ge2(hv[~hv.uid.isin(used)]); gone = x.label_uid.isin(used); cut += int(gone.sum()); x = x[~gone]
            else: s = o[o.city == c].set_index("label_uid").bad
            if min(x.r.sum(), len(x) - x.r.sum()) < 20 or len(s) < MINT: continue
            (untimed if first is None else cells)[t][c] = Cell(x, vv.z.to_numpy(), vv.y.to_numpy(int), first, q, s.sum(), len(s), tr[t, c]); late[t, c] = s
    assert cut > 0, "no scored label was set aside: the ids do not match"; return cells, late, untimed


def hidden(H, A):
    """Per type, how much less often a label with no earlier human vote gets one after an AI Agree than after an AI Unsure (negative: more often)."""
    f = H.groupby("uid").ts.agg(["min", "max"]); Z = A.join(f, on="uid"); Z = Z[~(Z["min"] < Z.ts)]; Z["seen"] = Z["max"] >= Z.ts; out = {}
    for t in TYPES:
        g = Z[(Z.label_type == t) & Z.res.isin(["Agree", "Unsure"])].groupby(["city", "res"]).seen.agg(["mean", "size"]).unstack(); g = g[(g["size"] >= 50).all(axis=1)] if len(g) else g
        w = g["size"]["Agree"] if len(g) else 0; out[t] = float(1 - (g["mean"]["Agree"] * w).sum() / (g["mean"]["Unsure"] * w).sum()) if len(g) else np.nan; print("human votes after an AI Agree against after an Unsure:", t, len(g), "cities, less often by", round(out[t], 3))
    return out


def main():
    pd.set_option("display.width", 250); D = load(); H, A = D[2], D[3]; res = A.set_index("uid").res; hide = hidden(H, A); summary = {}; total = []
    for hold in (100, 400):
        cells, late, untimed = make(D, hold); print(f"\n######## {'THE TEST: ' if hold == 100 else 'the vote curve: '}labels of the first {hold} votes set aside")
        for t in TYPES:
            C, names = list(cells[t].values()), list(cells[t]); ks = [K for K in KS if K <= hold]
            if len(C) < 2: print(t, "too few cells"); continue
            est = {K: [shares(*tally(c.first.iloc[:K]), c.q) for c in C] for K in ks}; p = np.array([c.p for c in C]); rules = {"today": [c.mask(c.q) for c in C]}
            for K in ks:
                rules.update({f"{r} {K}": [c.mask(s[r]) for c, s in zip(C, est[K])] for r in ("raw", "shrunk", "cautious")})
                for r in ("raw", "shrunk", "cautious"): e = np.array([s[r] for s in est[K]]); total.append(dict(hold=hold, type=t, K=K, rule=r, cells=len(C), median_error=np.median(e - p), median_size=np.median(abs(e - p)), understated=int((e < p * 2 / 3).sum())))
            n = lambda r: np.array([m.sum() for m in rules[r]]); fixed = (n("today") >= MINV) | (n("cautious 100") >= MINV)
            g, rm = matched_bar(C, pooled(points(C, rules["cautious 100"]))[1]); rules.update({f"bar {x}": [c.mask(c.q, x) for c in C] for x in (.90, .88, .85)}); rules["matched bar"] = rm
            rules["served format, today"] = [c.mask(c.q, served=True) for c in C]; rules["served format, cautious 100"] = [c.mask(s["cautious"], served=True) for c, s in zip(C, est[100])]
            T = table(C, rules, fixed=fixed); print(f"\n== {t}: {len(C)} cells, {sum(len(c.y) for c in C)} evaluation labels; matched bar {g:.4f}"); print(T.astype(float).round(3).to_string()); T.assign(type=t, hold=hold).to_csv(f"PRIVATE_refit_{t}_{hold}.csv")
            M2 = table(C, {"matched bar": rm, "cautious 100": rules["cautious 100"]}, fixed=fixed).loc["cautious 100"]; print("-- cautious 100 minus the matched bar, precision", np.round(M2[["d_prec", "dp_lo", "dp_hi"]].astype(float).to_numpy(), 4))
            Q = pd.DataFrame(dict(city=names, later=p, later_n=[len(late[t, c]) for c in names], today=[c.q for c in C], **{f"{r}{K}": [s[r] for s in est[K]] for K in ks for r in ("raw", "cautious")}))
            for r in ("today", "cautious 100", "matched bar"): z = points(C, rules[r]); Q[r + " prec"], Q[r + " cover"], Q[r + " n"] = z[:, 0] / np.maximum(z[:, 1], 1e-12), z[:, 1], z[:, 2]
            if hold == 100: summary[t] = (T.loc["today"], T.loc["cautious 100"], T.loc["matched bar"], M2)
            else: Q.to_csv(f"PRIVATE_refit_cells_{t}_400.csv", index=False); continue
            P, info = [], []  # the city's whole label mix, by the AI's stored verdict
            for c, nm in zip(C, names):
                s = late[t, nm]; k = s.index.map(res); mix = A[(A.label_type == t) & (A.city == nm)].res.value_counts(normalize=True); j = pd.Series(s.to_numpy()).groupby(np.asarray(k, object)).agg(["sum", "size"])
                m = [(mix.get(u, 0), (j["sum"].get(u, 0) + 5 * c.p) / (j["size"].get(u, 0) + 5)) for u in ("Agree", "Unsure", "Disagree")]; P.append(sum(a * b for a, b in m) / max(sum(a for a, _ in m), 1e-9) if len(mix) else c.p)
                info.append(min((j["size"].get(u, 0) for u in ("Agree", "Unsure", "Disagree") if mix.get(u, 0) >= .05), default=0))
            Q["whole_mix"], Q["whole_mix_min_n"] = P, info; Q.to_csv(f"PRIVATE_refit_cells_{t}_100.csv", index=False)
            print(f"-- truth = share over the city's whole label mix (median {np.median(P):.3f} against {np.median(p):.3f}; {sum(i >= 30 for i in info)} of {len(C)} cells have 30+ checked labels in every verdict)")
            print(table(C, {k: rules[k] for k in ("today", "shrunk 100", "cautious 100")}, P, fixed).astype(float).round(3)[["prec", "lo", "hi", "cover", "under", "of", "d_cover"]].to_string())
            for nm, hh in (("as measured", hide[t]), ("never reviewed", 1.0)):
                if hh != hh: print("-- hidden:", nm, "not measurable"); continue
                S = []
                for c, m in zip(C, rules["cautious 100"]):
                    k, n0 = tally(c.first.iloc[:100]); u1, u0 = k * (1 - hh * m[c.y == 1].mean()), (n0 - k) * (1 - hh * m[c.y == 0].mean()); S.append(c.mask(shares(n0 * u1 / max(u1 + u0, 1e-9), n0, c.q)["cautious"]))
                print(f"-- AI Agree labels reviewed less often ({nm}, {hh:.2f}): cautious 100", dict(zip(("prec", "cover", "under", "of"), np.round(pooled(points(C, S), fixed), 3).tolist())))
            U = list(untimed[t].items())
            if U:
                r = np.random.default_rng(1); Y = []
                for _ in range(20):
                    S = []
                    for nm, c in U:
                        o = late[t, nm].to_numpy(); i = r.permutation(len(o))[:50]; S.append(c.mask(shares(o[i].sum(), len(i), c.q)["cautious"]))  # 50 labels with 2 votes = 100 votes
                    Y.append(pooled(points([c for _, c in U], S)))
                print(f"-- {len(U)} cities without vote times, random labels, optimistic: today", np.round(pooled(points([c for _, c in U], [c.mask(c.q) for _, c in U])), 3).tolist(), "cautious 100", np.round(np.mean(Y, 0), 3).tolist())
    print("\n== error of the estimated share"); print(pd.DataFrame(total).round(3).to_string(index=False)); print("\n== VERDICT (cautious, first 100 votes)")
    c1 = {t: bool(s[1].d_cover >= .10 and s[1].dc_lo > 0) for t, s in summary.items() if t in ("Obstacle", "SurfaceProblem")}; c2 = {t: bool(s[1].lo >= BAR) for t, s in summary.items()}; u = [sum(s[i].under for s in summary.values()) for i in (0, 1, 2)]
    print("1 coverage", c1, "\n2 lower precision bound", c2, "(today:", {t: bool(s[0].lo >= BAR) for t, s in summary.items()}, ")\n3 cells under: today", u[0], "cautious", u[1], "->", bool(u[1] <= u[0]))
    print("PASS" if any(c1.values()) and all(c2.values()) and u[1] <= u[0] else "FAIL"); print("beats the matched bar:", {t: bool(s[3].dp_lo > 0) for t, s in summary.items()}, "cells under with the matched bar", u[2])


if __name__ == "__main__":
    main()
