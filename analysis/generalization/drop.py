"""Familiar against unseen, on the same rows: python drop.py <private folds.csv> <runs dir>"""
import sys, glob, os, pandas as pd, numpy as np
from stats import compare, city_table
f, R = sys.argv[1:3]; d = pd.read_csv(f); d = d[~d.sealed]; d["r"] = d.e.where(d.e.notna(), d.y).astype(int)
def load(arm, t, split, seed=42):
    p = [pd.read_csv(q) for q in sorted(glob.glob(f"{R}/{arm}.{t}.{split}[0-4].s{seed}.csv"))]
    if len(p) < 5: return None
    x = pd.concat(p); x = x[(x.part == "held") & (x.label_type == t if t != "ALL" else True)]; assert x.label_uid.is_unique
    return x.set_index("label_uid").z
if __name__ == "__main__":
    for t in ["CurbRamp", "NoCurbRamp", "Obstacle", "SurfaceProblem", "Crosswalk"]:
        u, k = load("base", t, "city"), load("base", t, "pano")
        if u is None or k is None: print(t, "incomplete"); continue
        x = d[d.label_type == t].copy(); x["fam"] = x.label_uid.map(k); x["uns"] = x.label_uid.map(u); assert x[["fam", "uns"]].notna().all().all()
        x["nv"] = x.ca + x.cd + x.ea + x.ed
        for nm, g, y in (("all", x, "r"), ("3+ votes", x[x.nv >= 3], "r"), ("training verdict", x, "y"), ("expert ref", x[x.e.notna()], "e")):
            print(t, nm, compare(g, "fam", "uns", y))
        print(city_table(x, ["fam", "uns"], "r").round(3).to_string())
