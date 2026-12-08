"""Tables and figures of the #47 Neon addendum (``docs/vlm-gemini-neon-2026-12.md``). Reads score files and ledgers
only; never calls a model.

The reading is the pre-registered one (the doc's "Reading the result"):

* **A.** ``gemini-4-neon`` (leg N, resumed from #139) on every listed held-out crop, minus round 3 on the same crops,
  with a deployment-bootstrap interval: "above", "level" or "below" (``a_verdict``). N minus each Flash zero-shot run
  beside it, and the same on wave 2 alone (the crops #139 did not score).
* **B.** NF (four exemplars) and NR (rewritten definitions) minus N on the arm's crops, read with the replicate N2 by
  ``outcome``: an arm moves only if the interval excludes 0, both point differences on the N2 crops (against N and
  against N2) have the interval's sign, and its difference exceeds ``|N2 - N|`` on the N2 crops.
* A leg that did not score every crop of its pre-registered set (a crop with only an unscored row counts as not
  scored) gets per-type rows for the types it finished, no macro row and no verdict ("not read").
* ``sensitivity`` (exploratory, added after review 1): NF minus N's interval at other bootstrap seeds and at 40,000
  draws, because the registered interval's lower bound (-0.0003) is within the bootstrap's Monte Carlo error. Its
  first row repeats the registered seed and draws, so it equals NF's interval in ``primary_b.csv``.

Every interval: #139's ``deployment_bootstrap``, 2,000 draws, seed 47, one draw for all types. No reading uses the
mean of two runs. CSVs are written byte-stable (LF, six decimals) by #139's ``write_csv``; ``figures`` redraws the
PNG/SVG figures from the committed CSVs alone.

Usage::

    D=D:/Data/sidewalk-validator-ai-vlm-gemini; B=$D/neon-2026-12
    python analysis/vlm_gemini_neon.py nf-size --ledger $B/ledger.jsonl --data-root $D/round3 \\
        --cities-file $D/public_cities_2026-11-12.txt
    python analysis/vlm_gemini_neon.py tables --scores-dir $B/scores --arms-dir $D/arms-2026-12/scores \\
        --staging-dir $D/staging/scores --data-root $D/round3 --cities-file $D/public_cities_2026-11-12.txt \\
        --ledger $B/ledger.jsonl --nf-n 400 --out docs/vlm-gemini-neon-2026-12
    python analysis/vlm_gemini_neon.py sensitivity --scores-dir $B/scores --data-root $D/round3 \\
        --cities-file $D/public_cities_2026-11-12.txt --nf-n 400 --out docs/vlm-gemini-neon-2026-12
    python analysis/vlm_gemini_neon.py figures --out docs/vlm-gemini-neon-2026-12

Example (the outcome rule)::

    >>> outcome(0.01, 0.05, 0.02, 0.03, 0.03, 0.01), outcome(0.01, 0.05, 0.02, 0.03, 0.005, 0.01)
    ('moves up', 'inside run-to-run noise')
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
from analysis import vlm_baseline as vb  # noqa: E402
from analysis import vlm_gemini as vg  # noqa: E402
from analysis import vlm_gemini_arms as va  # noqa: E402
from analysis import vlm_scoreboard as vs  # noqa: E402

EXPERIMENT = "gemini-neon-2026-12"
LEGS = {"N": "gemini-4-neon", "NR": "gemini-4-neon-rewrite", "NF": "gemini-4-neon-fewshot4", "N2": "gemini-4-neon-z2"}
LEG_LABELS = {"N": "gemini-4-neon zero-shot", "NR": "rewritten definitions", "NF": "4-shot, seed 20261021",
              "N2": "zero-shot replicate"}
FLASH_1112, FLASH_Z = "gemini-3.8-flash", "gemini-3.8-flash-z2"
NF_SIZES = (600, 500, 450, 400, 300)
NR_N, N2_N = 600, 300
NF_BUDGET_USD = 45.0                     # 90% of NF's $50 cap
N_BOOT, SEED = va.N_BOOT, va.SEED


# ---- the pre-registered rules -------------------------------------------------------------------------------------

def outcome(lo, hi, d_n, d_n2, diff, gap, complete=True):
    """B's reading of one arm.

    ``lo, hi``: the 95% interval of arm minus N on the arm's crops; ``diff``: its point value; ``d_n, d_n2``: arm minus
    N and arm minus N2 on the N2 crops (point values); ``gap``: N2 minus N on the N2 crops (its absolute value is
    used); ``complete``: the arm and N2 scored every crop of their samples.

    >>> outcome(-0.05, -0.01, -0.02, -0.03, -0.03, 0.01), outcome(-0.01, 0.05, 0.02, 0.03, 0.03, 0.01)
    ('moves down', 'no difference')
    >>> outcome(0.01, 0.05, 0.02, -0.01, 0.03, 0.01), outcome(0.01, 0.05, 0.02, 0.03, 0.03, 0.01, complete=False)
    ('inside run-to-run noise', 'not read')
    """
    if not complete:
        return "not read"
    if lo > 0:
        sign = 1
    elif hi < 0:
        sign = -1
    else:
        return "no difference"
    if sign * d_n > 0 and sign * d_n2 > 0 and abs(diff) > abs(gap):
        return "moves up" if sign > 0 else "moves down"
    return "inside run-to-run noise"


def a_verdict(lo, hi):
    """A's reading of N minus round 3: "above" (interval above 0), "below" (below 0) or "level" (contains 0).

    >>> a_verdict(0.01, 0.02), a_verdict(-0.02, -0.01), a_verdict(-0.01, 0.0)
    ('above', 'below', 'level')
    """
    return "above" if lo > 0 else "below" if hi < 0 else "level"


def complete_types(expected, written):
    """The types (sorted) of ``expected`` (``label_uid, label_type``) whose every crop is in ``written``.

    >>> complete_types(pd.DataFrame({"label_uid": list("abc"), "label_type": ["A", "A", "B"]}), {"a", "b"})
    ['A']
    """
    return sorted(t for t, g in expected.groupby("label_type") if set(g.label_uid) <= written)


def nf_size(rate_by_type, counts_by_n, budget=NF_BUDGET_USD, sizes=NF_SIZES):
    """``(n, projections)``: the largest n of ``sizes`` (tried in that order) whose projected cost, the sum over types
    of the pilot cost per crop times the type's sample count at n, is at most ``budget``; n is None when none is.

    >>> nf_size({"A": 0.02, "B": 0.03}, {600: {"A": 600, "B": 600}, 300: {"A": 300, "B": 300}}, 20, (600, 300))
    (300, {600: 30.0, 300: 15.0})
    """
    proj = {n: float(sum(rate_by_type[t] * k for t, k in counts_by_n[n].items())) for n in sizes}
    return next((n for n in sizes if proj[n] <= budget + 1e-12), None), proj


# ---- helpers ------------------------------------------------------------------------------------------------------

def sample(listed, n):
    """``wave_sample(n)`` of every type, as one frame (``label_uid, label_type``...)."""
    return pd.concat([vg.wave_sample(g, n) for _, g in listed.groupby("label_type", sort=True)], ignore_index=True)


def macro(f, col, types=None):
    types = sorted(f.label_type.unique()) if types is None else types
    return float(np.mean([va.auc(f.y[f.label_type == t], f[col][f.label_type == t]) for t in types]))


def paired(f, a, b, n_boot, seed):
    """Macro-AUC of ``a`` and ``b`` on ``f`` and ``a - b`` with its deployment-bootstrap interval."""
    ma, mb = macro(f, a), macro(f, b)
    boot = va.deployment_bootstrap(f, [a, b], n_boot, seed)
    lo, hi = va.interval(boot[:, 0] - boot[:, 1])
    return ma, mb, ma - mb, lo, hi


def _need(f, uids, what):
    if len(f) != len(uids):
        raise SystemExit(f"{what} lacks {len(uids) - len(f)} of the {len(uids)} crops it is compared on")


# ---- tables -------------------------------------------------------------------------------------------------------

def run_tables(a):
    cities, _ = vg.load_cities_file(a.cities_file)
    listed = va.load_listed(a.data_root, cities)
    expected = {"N": listed, "NR": sample(listed, a.nr_n), "NF": sample(listed, a.nf_n), "N2": sample(listed, a.n2_n)}
    wave1 = set(expected["NR"].label_uid)
    s, written, scored = {}, {}, {}
    for k, leg in LEGS.items():
        s[k], written[k] = va.leg_rows(os.path.join(a.scores_dir, leg))
        scored[k] = set(s[k].dropna().index)       # a crop with only an unscored row is not complete
    s1112, _ = va.leg_rows(os.path.join(a.staging_dir, FLASH_1112))
    sz, _ = va.leg_rows(os.path.join(a.arms_dir, FLASH_Z))
    d3, _ = vs.load_leg(os.path.join(a.staging_dir, "round3"))
    r3 = d3.set_index("label_uid").p_incorrect if d3 is not None else pd.Series(dtype=float)
    missing_r3 = set(listed.label_uid) - set(r3.dropna().index)
    if missing_r3:
        raise SystemExit(f"round 3 lacks {len(missing_r3)} of the {len(listed)} listed crops of A's set")
    for name, sf in ((FLASH_1112, s1112), (FLASH_Z, sz)):     # every per-type row reads both Flash runs
        missing = set(listed.label_uid) - set(sf.dropna().index)
        if missing:
            raise SystemExit(f"Flash zero-shot run {name} lacks {len(missing)} of the {len(listed)} listed crops")
    cov, done = [], {}
    for k, leg in LEGS.items():
        e = expected[k]
        ct = complete_types(e, scored[k])
        done[k] = len(ct) == e.label_type.nunique()
        cov.append({"leg": leg, "key": k, "n_expected": int(len(e)),
                    "n_written": int(len(set(e.label_uid) & written[k])), "complete": done[k],
                    "complete_types": ",".join(ct)})
    out = {"coverage": pd.DataFrame(cov)}

    # A: N against round 3 (and each Flash zero-shot run), on all listed crops and on wave 2 alone
    a_cols = ["crops", "label_types", "n_crops", "n_deployments", "macro_auc_n", "macro_auc_round3", "diff", "diff_lo", "diff_hi",
              "verdict", "macro_auc_1112", "diff_vs_1112", "diff_vs_1112_lo", "diff_vs_1112_hi", "macro_auc_z",
              "diff_vs_z", "diff_vs_z_lo", "diff_vs_z_hi"]
    rows_a, per_type, ops = [], [], []
    sets_a = {"all": set(listed.label_uid), "wave2": set(listed.label_uid) - wave1}
    for name, uids in sets_a.items():
        ct = complete_types(listed[listed.label_uid.isin(uids)], scored["N"])
        f = va.compare(listed[listed.label_type.isin(ct)], uids,
                       {"n": s["N"], "round3": r3, "f1112": s1112, "fz": sz})
        _need(f, set(listed.label_uid[listed.label_type.isin(ct)]) & uids, f"A ({name}): a Flash zero-shot run")
        key = "N" if name == "all" else "N-wave2"
        for t, g in f.groupby("label_type", sort=True):
            per_type.append({"leg": key, "label_type": t, "n": int(len(g)), "n_incorrect": int(g.y.sum()),
                             "auc_leg": va.auc(g.y, g.n), "auc_n": va.auc(g.y, g.n), "auc_round3": va.auc(g.y, g.round3),
                             "auc_1112": va.auc(g.y, g.f1112), "auc_z": va.auc(g.y, g.fz)})
        if name == "all" and len(f):
            ops += va.ops_rows("N", f, "n", "n") + va.ops_rows("N", f, "round3", "round3")
        if not done["N"] or not len(f):
            continue
        boot = va.deployment_bootstrap(f, ["n", "round3", "f1112", "fz"], a.n_boot, a.seed)
        m = {c: macro(f, c) for c in ("n", "round3", "f1112", "fz")}
        lo, hi = va.interval(boot[:, 0] - boot[:, 1])
        lo1, hi1 = va.interval(boot[:, 0] - boot[:, 2])
        loz, hiz = va.interval(boot[:, 0] - boot[:, 3])
        rows_a.append({"crops": name, "label_types": ",".join(sorted(f.label_type.unique())), "n_crops": int(len(f)), "n_deployments": int(f.city.nunique()),
                       "macro_auc_n": m["n"], "macro_auc_round3": m["round3"], "diff": m["n"] - m["round3"],
                       "diff_lo": lo, "diff_hi": hi, "verdict": a_verdict(lo, hi), "macro_auc_1112": m["f1112"],
                       "diff_vs_1112": m["n"] - m["f1112"], "diff_vs_1112_lo": lo1, "diff_vs_1112_hi": hi1,
                       "macro_auc_z": m["fz"], "diff_vs_z": m["n"] - m["fz"], "diff_vs_z_lo": loz,
                       "diff_vs_z_hi": hiz})
    out["primary_a"] = pd.DataFrame(rows_a, columns=a_cols)

    # The replicate: N2 minus N on the N2 crops
    n2u = set(expected["N2"].label_uid)
    # ``complete`` in replicate.csv and primary_b.csv: every leg the row's reading needs scored every crop it is read
    # on, so a "not read" row always has complete=False (coverage.csv says which leg fell short)
    rep_ok = done["N2"] and n2u <= scored["N"]    # the replicate also needs N on every N2 crop
    rep = {"n_crops": int(len(n2u)), "complete": rep_ok, "macro_auc_n2": None, "macro_auc_n": None,
           "diff": None, "diff_lo": None, "diff_hi": None}
    g2 = None
    if rep_ok:
        g2 = va.compare(listed, n2u, {"n2": s["N2"], "n": s["N"]})
        _need(g2, n2u, "N on the N2 crops")
        m2, mn, d, lo, hi = paired(g2, "n2", "n", a.n_boot, a.seed)
        rep.update(n_deployments=int(g2.city.nunique()), macro_auc_n2=m2, macro_auc_n=mn, diff=d, diff_lo=lo,
                   diff_hi=hi)
    else:
        rep["n_deployments"] = None
    out["replicate"] = pd.DataFrame([rep], columns=["n_crops", "n_deployments", "complete", "macro_auc_n2",
                                                    "macro_auc_n", "diff", "diff_lo", "diff_hi"])
    gap = rep["diff"]

    # B: each arm minus N on its crops, read with the replicate
    b_cols = ["arm", "what", "n_crops", "n_deployments", "complete", "macro_auc_arm", "macro_auc_n", "diff", "diff_lo",
              "diff_hi", "diff_vs_n_on_n2", "diff_vs_n2_on_n2", "gap_n2", "outcome"]
    rows_b = []
    for k in ("NF", "NR"):
        e = expected[k]
        uids = set(e.label_uid)
        row = {"arm": k, "what": LEG_LABELS[k], "n_crops": int(len(e)),
               "complete": done[k] and uids <= scored["N"] and rep_ok}
        for t in complete_types(e, scored[k] & scored["N"]):
            g = va.compare(listed[listed.label_type == t], uids, {"arm": s[k], "n": s["N"]})
            per_type.append({"leg": k, "label_type": t, "n": int(len(g)), "n_incorrect": int(g.y.sum()),
                             "auc_leg": va.auc(g.y, g.arm), "auc_n": va.auc(g.y, g.n),
                             "auc_round3": va.auc(g.y, g.label_uid.map(r3)),
                             "auc_1112": va.auc(g.y, g.label_uid.map(s1112)), "auc_z": va.auc(g.y, g.label_uid.map(sz))})
            ops += va.ops_rows(k, g, "arm", "arm") + va.ops_rows(k, g, "n", "n")
        if not done[k] or not uids <= scored["N"]:   # the arm, or N on its crops, is incomplete
            row["outcome"] = "not run" if not (uids & written[k]) else "not read"
            rows_b.append(row)
            continue
        f = va.compare(listed, uids, {"arm": s[k], "n": s["N"]})
        _need(f, uids, f"{k} or N on {k}'s crops")
        ma, mn, d, lo, hi = paired(f, "arm", "n", a.n_boot, a.seed)
        row.update(n_deployments=int(f.city.nunique()), macro_auc_arm=ma, macro_auc_n=mn, diff=d, diff_lo=lo,
                   diff_hi=hi)
        if g2 is not None:
            h = va.compare(listed, n2u, {"arm": s[k], "n": s["N"], "n2": s["N2"]})
            _need(h, n2u, f"{k} on the N2 crops")
            row.update(diff_vs_n_on_n2=macro(h, "arm") - macro(h, "n"), diff_vs_n2_on_n2=macro(h, "arm") - macro(h, "n2"),
                       gap_n2=abs(gap))
            row["outcome"] = outcome(lo, hi, row["diff_vs_n_on_n2"], row["diff_vs_n2_on_n2"], d, gap)
        else:
            row["outcome"] = "not read"
        rows_b.append(row)
    out["primary_b"] = pd.DataFrame(rows_b, columns=b_cols)
    if g2 is not None:
        for t, g in g2.groupby("label_type", sort=True):
            per_type.append({"leg": "N2", "label_type": t, "n": int(len(g)), "n_incorrect": int(g.y.sum()),
                             "auc_leg": va.auc(g.y, g.n2), "auc_n": va.auc(g.y, g.n),
                             "auc_round3": va.auc(g.y, g.label_uid.map(r3)),
                             "auc_1112": va.auc(g.y, g.label_uid.map(s1112)), "auc_z": va.auc(g.y, g.label_uid.map(sz))})

    # NF minus NR on NF's crops (exploratory)
    nn = {"n_crops": None, "macro_auc_nf": None, "macro_auc_nr": None, "diff_nf_minus_nr": None, "diff_lo": None,
          "diff_hi": None}
    if done["NF"] and done["NR"]:
        nfu = set(expected["NF"].label_uid)
        f = va.compare(listed, nfu, {"nf": s["NF"], "nr": s["NR"]})
        _need(f, nfu, "NR on NF's crops")
        mf, mr, d, lo, hi = paired(f, "nf", "nr", a.n_boot, a.seed)
        nn = {"n_crops": int(len(f)), "macro_auc_nf": mf, "macro_auc_nr": mr, "diff_nf_minus_nr": d, "diff_lo": lo,
              "diff_hi": hi}
    out["nf_vs_nr"] = pd.DataFrame([nn])
    out["per_type"] = pd.DataFrame(per_type)
    out["operating_points"] = pd.DataFrame(ops)
    out["cost"] = va.ledger_costs(a.ledger, EXPERIMENT)
    out["cost_pilot"] = va.ledger_costs(a.ledger, EXPERIMENT + "-pilot")
    os.makedirs(a.out, exist_ok=True)
    for name, df in out.items():
        va.write_csv(df, os.path.join(a.out, f"{name}.csv"))
        print(f"wrote {name}.csv ({len(df)} rows)")


SENSITIVITY_SEEDS = tuple(range(1, 41))
SENSITIVITY_LONG = (40000, 12345)            # (draws, seed) of the long run


def _draws_and_seed(x):
    """``--long``: exactly two integers, ``draws,seed``; checked when the arguments are parsed."""
    v = [int(y) for y in x.split(",")]
    if len(v) != 2:
        raise argparse.ArgumentTypeError(f"expected draws,seed (two integers), got {x!r}")
    return v


def run_sensitivity(a):
    """Exploratory: NF minus N on NF's crops, the deployment-bootstrap interval at the registered seed and draws (row
    ``run=registered``, equal to NF's interval in ``primary_b.csv``), at seeds 1 to 40 with the same draws
    (``seed sweep``) and once at 40,000 draws (``long``), with the share of draws at or below 0. Writes
    ``nf_seed_sensitivity.csv``."""
    cities, _ = vg.load_cities_file(a.cities_file)
    listed = va.load_listed(a.data_root, cities)
    uids = set(sample(listed, a.nf_n).label_uid)
    s_nf, _ = va.leg_rows(os.path.join(a.scores_dir, LEGS["NF"]))
    s_n, _ = va.leg_rows(os.path.join(a.scores_dir, LEGS["N"]))
    f = va.compare(listed, uids, {"arm": s_nf, "n": s_n})
    _need(f, uids, "NF or N on NF's crops")
    runs = ([("registered", a.n_boot, a.seed)] + [("seed sweep", a.n_boot, seed) for seed in a.seeds]
            + [("long", *a.long)])
    rows = []
    for run, n_boot, seed in runs:
        b = va.deployment_bootstrap(f, ["arm", "n"], n_boot, seed)
        d = b[:, 0] - b[:, 1]
        lo, hi = va.interval(d)
        rows.append({"run": run, "n_boot": n_boot, "seed": seed, "diff_lo": lo, "diff_hi": hi,
                     "share_at_or_below_0": float(np.mean(d <= 0))})
    os.makedirs(a.out, exist_ok=True)
    va.write_csv(pd.DataFrame(rows), os.path.join(a.out, "nf_seed_sensitivity.csv"))
    sweep = rows[1:-1]
    print(f"wrote nf_seed_sensitivity.csv: registered [{rows[0]['diff_lo']:+.6f}, {rows[0]['diff_hi']:+.6f}]; "
          f"lower bound above 0 at {sum(r['diff_lo'] > 0 for r in sweep)} of {len(sweep)} seeds; "
          f"{a.long[0]:,} draws: [{rows[-1]['diff_lo']:+.6f}, {rows[-1]['diff_hi']:+.6f}]")


def run_nf_size(a):
    """Print NF's pilot cost per crop by type, the projection at each n, and the n the rule picks."""
    rows = [json.loads(x) for x in open(a.ledger, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if r.get("experiment") == EXPERIMENT + "-pilot" and r.get("leg") == LEGS["NF"]]
    if not rows:
        raise SystemExit("no NF pilot rows in the ledger")
    p = pd.DataFrame(rows).groupby("label_type")[["est_cost_usd", "n_scored"]].sum()
    rate = (p.est_cost_usd / p.n_scored).to_dict()
    cities, _ = vg.load_cities_file(a.cities_file)
    listed = va.load_listed(a.data_root, cities)
    counts = {n: sample(listed, n).label_type.value_counts().to_dict() for n in NF_SIZES}
    n, proj = nf_size(rate, counts, a.budget)
    for t in sorted(rate):
        print(f"pilot {t}: ${rate[t]:.5f} per crop ({int(p.n_scored[t])} crops)")
    for k in NF_SIZES:
        print(f"n={k}: {sum(counts[k].values())} crops, projected ${proj[k]:.2f}")
    print(f"NF n = {n} (budget ${a.budget:.2f})")


# ---- figures ------------------------------------------------------------------------------------------------------

def run_figures(a):
    """``per_type``: N's per-type AUC on all crops beside round 3 and the two Flash zero-shot runs; ``arms``: NF and NR
    minus N with their intervals, the replicate N2 minus N, and the replicate gap as a band. Committed CSVs only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.hashsalt": "vlm-gemini-neon", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    meta = {"png": {"Software": None}, "svg": {"Creator": None, "Date": None}}
    # Palette: the dataviz skill's reference categorical slots 1-4 and its text inks (as #139's figures).
    blue, orange, aqua, violet, ink, muted = "#257de0", "#f47230", "#00b894", "#8e5ce6", "#191919", "#666666"
    t = pd.read_csv(os.path.join(a.out, "per_type.csv"))
    t = t[t.leg == "N"]
    types = [x for x in vb.LABEL_TYPES if x in set(t.label_type)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    series = [("auc_n", "gemini-4-neon zero-shot", blue, "o"), ("auc_round3", "round-3 classifier", aqua, "s"),
              ("auc_1112", "Gemini 3.8 Flash zero-shot, run 1 (11-12)", orange, "v"),
              ("auc_z", "Gemini 3.8 Flash zero-shot, run 2 (Z)", violet, "^")]
    g = t.set_index("label_type")
    for i, (col, lab, c, mk) in enumerate(series):
        xs = np.arange(len(types)) + (i - 1.5) * 0.12
        ax.plot(xs, [g.loc[x, col] for x in types], mk, color=c, ms=8, label=lab, markeredgecolor="white",
                markeredgewidth=1.5, zorder=3)
    for j, x in enumerate(types):
        ax.annotate(f"{g.loc[x, 'auc_n']:.3f}", (j - 0.18, g.loc[x, "auc_n"]), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=8, color=ink)
    ax.set_xticks(range(len(types)), [f"{x}\nn={int(g.loc[x, 'n']):,}" for x in types])
    ax.set_ylabel("AUC, all held-out crops", color=ink)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Per-type AUC of gemini-4-neon on all held-out crops, beside round 3 and Flash", x=0.01, ha="left",
                 fontsize=11, color=ink)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    va.save_figure(fig, os.path.join(a.out, "per_type"), meta)
    plt.close(fig)

    b = pd.read_csv(os.path.join(a.out, "primary_b.csv"))
    rep = pd.read_csv(os.path.join(a.out, "replicate.csv")).iloc[0]
    rows = [(f"{r.arm}: {r.what} minus N", r.diff, r.diff_lo, r.diff_hi, r.n_crops, r.outcome, blue)
            for r in b.itertuples() if pd.notna(r.diff)]
    if pd.notna(rep["diff"]):
        rows.append(("N2 minus N (replicate)", rep["diff"], rep.diff_lo, rep.diff_hi, int(rep.n_crops), "", muted))
    fig, ax = plt.subplots(figsize=(10, 0.6 * max(len(rows), 1) + 1.9))
    ypos = np.arange(len(rows))[::-1]
    if pd.notna(rep["diff"]):
        gap = abs(rep["diff"])
        ax.axvspan(-gap, gap, color="#eeeeee", zorder=0, label="|N2 minus N|: the replicate gap")
    for yv, (lab, d, lo, hi, n, oc, col) in zip(ypos, rows):
        ax.plot([lo, hi], [yv, yv], color=col, lw=2, solid_capstyle="round")
        ax.plot(d, yv, "o", ms=8, color=col, markerfacecolor=col if oc.startswith("moves") else "white",
                markeredgewidth=2)
        ax.annotate(f"{va.fmt_diff(d)}  [{va.fmt_diff(lo)}, {va.fmt_diff(hi)}]  n={int(n):,}  {oc}", (hi, yv),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=ink)
    ax.axvline(0, color=muted, lw=1, ls="--")
    ax.set_yticks(ypos, [r[0] for r in rows])
    ax.set_xlabel("macro-AUC difference (95% interval, deployments resampled); filled = moves under the rule",
                  color=ink)
    if rows:
        xmin = min(min(r[2] for r in rows), 0)
        xmax = max(max(r[3] for r in rows), 0)
        span = max(xmax - xmin, 0.01)
        ax.set_xlim(xmin - 0.05 * span - 0.005, xmax + 0.9 * span + 0.02)
    fig.suptitle("Do four exemplars or rewritten definitions move gemini-4-neon? Each arm minus N, beside the "
                 "replicate gap", x=0.01, ha="left", fontsize=11, color=ink)
    if pd.notna(rep["diff"]):
        ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    va.save_figure(fig, os.path.join(a.out, "arms"), meta)
    plt.close(fig)
    print("wrote per_type.png/.svg, arms.png/.svg")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables", help="write the CSV tables from the score files and the ledger")
    for k in ("scores-dir", "arms-dir", "staging-dir", "data-root", "cities-file", "ledger", "out"):
        t.add_argument(f"--{k}", required=True)
    t.add_argument("--nf-n", type=int, required=True, help="NF's sample size per type, from nf-size")
    t.add_argument("--nr-n", type=int, default=NR_N)
    t.add_argument("--n2-n", type=int, default=N2_N)
    t.add_argument("--n-boot", type=int, default=N_BOOT)
    t.add_argument("--seed", type=int, default=SEED)
    v = sub.add_parser("sensitivity", help="exploratory: NF minus N's interval at other bootstrap seeds and draws")
    for k in ("scores-dir", "data-root", "cities-file", "out"):
        v.add_argument(f"--{k}", required=True)
    v.add_argument("--nf-n", type=int, required=True)
    v.add_argument("--n-boot", type=int, default=N_BOOT, help="draws of the registered row and the seed sweep")
    v.add_argument("--seed", type=int, default=SEED, help="seed of the registered row")
    v.add_argument("--seeds", type=lambda x: [int(y) for y in x.split(",")], default=list(SENSITIVITY_SEEDS))
    v.add_argument("--long", type=_draws_and_seed, default=list(SENSITIVITY_LONG), help="draws,seed of the long run")
    s = sub.add_parser("nf-size", help="NF's sample size from its pilot (the pre-registered rule)")
    for k in ("ledger", "data-root", "cities-file"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--budget", type=float, default=NF_BUDGET_USD)
    f = sub.add_parser("figures", help="draw the figures from the committed CSVs")
    f.add_argument("--out", required=True)
    a = p.parse_args(argv)
    {"tables": run_tables, "nf-size": run_nf_size, "sensitivity": run_sensitivity, "figures": run_figures}[a.cmd](a)


if __name__ == "__main__":
    main()
