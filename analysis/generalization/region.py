"""Exploratory (chosen after seeing the city table): is the unseen-city drop the same inside and outside the US?
    python region.py <private folds.csv> <runs dir>"""
import sys, re, pandas as pd, numpy as np
from drop import load
from stats import compare, city_table, boot
f, R = sys.argv[1:3]; d = pd.read_csv(f); d = d[~d.sealed]; d["r"] = d.e.where(d.e.notna(), d.y).astype(int)
us = lambda c: bool(re.search(r"-(al|ak|az|ca|co|dc|ga|il|in|ma|md|mi|mn|nc|nj|ny|oh|or|pa|sc|tx|va|wa|wi)$", c))
d["us"] = d.city.map(us); print("not US:", d[~d.us].city.nunique(), " US:", d[d.us].city.nunique())
P = []
for t in ["CurbRamp", "NoCurbRamp", "Obstacle", "SurfaceProblem", "Crosswalk"]:
    x = d[d.label_type == t].copy(); x["fam"] = x.label_uid.map(load("base", t, "pano")); x["uns"] = x.label_uid.map(load("base", t, "city"))
    B = {}
    for u in (True, False):
        for ref, g, y in (("all", x[x.us == u], "r"), ("experts", x[(x.us == u) & x.e.notna()], "e")):
            c = compare(g, "fam", "uns", y)
            print(t, "US" if u else "other", ref, c and {k: (tuple(map(float, v)) if isinstance(v, tuple) else float(v)) for k, v in c.items()})
        b = boot(x[x.us == u], ["fam", "uns"], "r", seed=int(u)); B[u] = b[:, 1] - b[:, 0]
    print("   other minus US, change in drop", np.nanpercentile(B[False] - B[True], [2.5, 50, 97.5]).round(3))
