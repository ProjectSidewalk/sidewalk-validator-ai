"""python arms.py <folds.csv> <runs>: every arm against ``base`` on unseen development rows, and the choice rule of the pre-registration."""
import sys, os
import numpy as np, pandas as pd
from final import TYPES
from stats import city_table, compare
from drop import load


def main():
    d = pd.read_csv(sys.argv[1]); R = sys.argv[2]; d = d[~d.sealed]; d["r"] = d.e.where(d.e.notna(), d.y).astype(int); d["nv"] = d.ca + d.cd + d.ea + d.ed
    arms = dict(base2=("base", 43), bal=("bal", 42), joint=("joint", 42), anchor=("anchor", 42), dinov3=("dinov3", 42)); M = []
    for a, (arm, seed) in arms.items():
        for t in TYPES:
            f = lambda q, s: pd.concat([pd.read_csv(f"{R}/{q}.{'ALL' if 'joint' in q else t}.city{k}.s{s}.csv") for k in range(5)]).query("part == 'held' and label_type == @t").set_index("label_uid").z
            try: z0, z1 = f("base", 42), f(arm, seed)
            except FileNotFoundError: print(a, t, "incomplete"); continue
            x = d[d.label_type == t].copy(); x["b"] = x.label_uid.map(z0); x["c"] = x.label_uid.map(z1); assert x[["b", "c"]].notna().all().all()
            for nm, g, y in (("all", x, "r"), ("3+", x[x.nv >= 3], "r"), ("verdict", x, "y"), ("experts", x[x.e.notna()], "e")):
                q = compare(g, "b", "c", y)
                if q: M.append(dict(arm=a, type=t, rows=nm, cities=q["cities"], n=q["n"], base=q["a"], arm_auc=q["b"], diff=q["diff"], lo=q["diff_ci"][0], hi=q["diff_ci"][1], worse=q["worse"]))
    m = pd.DataFrame(M); m.to_csv("arms_dev.csv", index=False); print(m.to_string(index=False))
    print(m.pivot_table(index="arm", columns="rows", values="diff", aggfunc="mean").round(4)); print("worst type"); print(m.pivot_table(index="arm", columns="rows", values="diff", aggfunc="min"))


if __name__ == "__main__":
    main()
