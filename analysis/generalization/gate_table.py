"""python gate_table.py <folds.csv> <runs> <PRIVATE_votes.pkl> [arm]: the gate per type on the development cities."""
import sys, glob, numpy as np, pandas as pd
from gate import *
F, R, V = sys.argv[1:4]; arm = sys.argv[4] if len(sys.argv) > 4 else "base"
d = pd.read_csv(F); d = d[~d.sealed].set_index("label_uid"); gp, cp = priors(pd.read_pickle(V)); rows = []
for t in ["CurbRamp", "NoCurbRamp", "Obstacle", "SurfaceProblem", "Crosswalk"]:
    for f in range(5):
        q = glob.glob(f"{R}/{arm}.{t if 'joint' not in arm else 'ALL'}.city{f}.s42.csv")
        if not q: continue
        x = pd.read_csv(q[0]); x = x[x.label_type == t].set_index("label_uid").join(d[["city", "y", "e"]]); v = x[x.part == "val"]; h = x[x.part == "held"]
        for c, k in h.groupby("city"):
            if len(k) < 50 or (k.y == 0).sum() < 20: continue
            p = cp[(t, c)]; y = k.y.to_numpy()
            for rule, pr, g in [("today", gp[t], BAR), ("local", p, BAR)] + [(f"strict{g}", gp[t], g) for g in (.94, .96, .97, .98, .99)]:
                A, D = votes_for(v.z.to_numpy(), v.y.to_numpy(), k.z.to_numpy(), pr, g)
                for s, m in (("agree", A), ("disagree", D)): rows.append(dict(type=t, city=c, rule=rule, side=s, share_bad=p, **city_result(y, m, p, s)))
r = pd.DataFrame(rows); r.to_csv(f"PRIVATE_gate_{arm}.csv", index=False)
r["miss"] = r.prec < BAR
o = r.groupby(["type", "side", "rule"]).agg(cities=("city", "size"), silent=("voted", lambda v: (v == 0).sum()), below=("miss", "sum"), prec_med=("prec", "median"), prec_min=("prec", "min"), cover=("cover", "mean")).round(3)
print(o.to_string())
