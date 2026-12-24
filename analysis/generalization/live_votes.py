"""The AI's live Agree votes against human votes cast BEFORE them, per type and city, with training overlap removed.

    python live_votes.py --work $W --splits $RETRAIN_DIR --out PRIVATE_live.csv

Reference: the majority of the human votes on a label that were cast before the AI's (nobody had seen the AI's vote).
Training overlap: rows in the served models' train or val split are dropped. Dropping alone would flatter the AI, because
nearly every decided Disagree went into the training pool but only some of the Agrees did, so the rows that remain are
weighted by one over their chance of being left out (Hajek weights). Per-city bounds are Wilson 95% at Kish's effective n.
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

TYPES = ["CurbRamp", "NoCurbRamp", "Obstacle", "SurfaceProblem", "Crosswalk"]
# share of the usable Agree labels that the training pull sampled (all 54 deployments, 2026-10-18 snapshot)
SAMPLED = {"CurbRamp": .123, "NoCurbRamp": .541, "Obstacle": .635, "SurfaceProblem": .395, "Crosswalk": .079}
ERA, SNAP = "2026-10-28", pd.Timestamp("2026-10-18", tz="UTC")  # served models live since; votes the training pull saw


def wilson(p, n, z=1.96):
    if not n: return 0.0, 1.0
    d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * np.sqrt(max(p * (1 - p), 0) / n + z * z / 4 / n / n) / d
    return c - h, c + h


def summary(g):
    """Counts, weighted precision and Wilson bounds of a set of checked votes."""
    w = g.w; s = w.sum(); p = (w * g.right).sum() / s if s else np.nan; ne = s * s / (w * w).sum() if s else 0
    lo, hi = wilson(p, ne) if s else (0, 1)
    return pd.Series(dict(checked=len(g), right=int(g.right.sum()), prec=p, eff_n=ne, lo=lo, hi=hi))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--work", required=True); p.add_argument("--splits", required=True); p.add_argument("--out", required=True); o = p.parse_args()
    R = []
    for t in TYPES:
        s = pd.read_csv(f"{o.splits}/{t}/split.csv", usecols=["label_uid", "split", "label_class"]).set_index("label_uid")
        T = []
        for f in sorted(glob.glob(f"{o.work}/validations/*.{t}.csv")):
            c = os.path.basename(f)[:-len(t) - 5]; v = pd.read_csv(f, low_memory=False)
            if not len(v): continue
            v = v[(v.label_type == t) & v.validation_result.isin(["Agree", "Disagree", "Unsure"])].copy(); v["ts"] = pd.to_datetime(v.end_timestamp, utc=True, format="ISO8601"); v["ai"] = v.validator_type == "AI"
            h = v[~v.ai & (v.validation_result != "Unsure")].sort_values("ts"); snap = h[h.ts < SNAP]
            net = snap.assign(k=np.where(snap.validation_result == "Agree", 1, -1)).groupby("label_id").k.sum()
            a = v[v.ai].sort_values("ts").groupby("label_id").tail(1); a = a[(a.ts >= ERA)]
            m = h.merge(a[["label_id", "ts"]], on="label_id", suffixes=("", "_ai"))
            for when, g in (("before", m[m.ts < m.ts_ai]), ("after", m[m.ts >= m.ts_ai])):
                k = g.assign(k=np.where(g.validation_result == "Agree", 1, -1)).groupby("label_id").k.agg(["sum", "size"]); a[when] = a.label_id.map(k["sum"]); a[when + "_n"] = a.label_id.map(k["size"])
            a["net"] = a.label_id.map(net).fillna(0); a["uid"] = c + ":" + a.label_id.astype(str); a["city"] = c; T.append(a)
        a = pd.concat(T); a["type"] = t; a["split"] = a.uid.map(s.split)
        # chance that a label decided at the snapshot was NOT in train/val; undecided labels could not be selected
        a["w"] = np.where(a.split == "test_heldout", 1, np.where(a.net < -1, 1 / .15, np.where(a.net > 2, 1 / (1 - .85 * SAMPLED[t]), np.where(a.split == "test", 1 / .15, 1))))
        a["trained"] = a.split.isin(["train", "val"]); R.append(a)
    a = pd.concat(R)[["type", "city", "uid", "validation_result", "before", "before_n", "after", "after_n", "split", "net", "trained", "w"]]; a.to_csv(o.out, index=False)
    g = a[a.validation_result == "Agree"]
    print(g.groupby("type").agg(votes=("uid", "size"), human_before=("before", lambda x: x.notna().sum()), human_after=("after", lambda x: x.notna().sum()), trained=("trained", "sum")).to_string())
    for nm, z in (("naive (training rows kept)", g[g.before.fillna(0) != 0].assign(w=1.0)), ("training rows removed, reweighted", g[(g.before.fillna(0) != 0) & ~g.trained])):
        z = z.assign(right=z.before > 0); print("\n" + nm); print(z.groupby("type").apply(summary, include_groups=False).round(3).to_string())
        print(z.assign(sea=np.where(z.city == "seattle-wa", "Seattle", "elsewhere")).groupby(["type", "sea"]).apply(summary, include_groups=False).round(3).to_string())
    # what each possible hold policy would cost; which one to use, if any, is a policy choice and not this script's
    z = z.assign(k=z.type + "|" + z.city); c = z.groupby(["type", "city"]).apply(summary, include_groups=False)
    n = g.groupby(["type", "city"]).size().rename("votes"); c = c.join(n, how="right"); c["checked"] = c.checked.fillna(0)
    c["est"] = c.prec.where(c.checked >= 30); pooled = z.groupby("type").apply(summary, include_groups=False).prec
    c["est"] = c.est.fillna(pd.Series(c.index.get_level_values(0).map(pooled), c.index)); c.to_csv(o.out.replace(".csv", "_cells.csv")); P = {}
    for nm, h in (("no hold", c.votes < 0), ("20+ checks and measured below 0.80", (c.checked >= 20) & (c.prec < .80)), ("20+ checks and measured below 0.85", (c.checked >= 20) & (c.prec < .85)),
                  ("20+ checks and upper bound below 0.92", (c.checked >= 20) & (c.hi < .92)), ("lower bound not above 0.92, or no checks", ~(c.lo >= .92))):
        k = c[h]; P[nm] = dict(cells=len(k), votes=k.votes.sum(), lost_right=(k.votes * k.est).sum(), avoided_wrong=(k.votes * (1 - k.est)).sum())
    print("\nhold policies"); print(pd.DataFrame(P).T.round(0).to_string()); print(c[(c.checked >= 8) | (c.votes >= 500)].round(3).to_string())


if __name__ == "__main__":
    main()
