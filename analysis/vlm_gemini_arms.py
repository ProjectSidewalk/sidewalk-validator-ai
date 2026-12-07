"""Tables and figures of the #47 Gemini arms (``docs/vlm-gemini-arms-2026-12.md``). Reads score files and ledgers
only; never calls a model.

The reading is the pre-registered one (the doc's "Reading the result"):

* **Primary.** Per arm, macro-AUC over its label types, arm minus zero-shot, on the crops the arm and both zero-shot
  runs scored, over the largest wave the arm and leg Z completed (``crop_set``): all listed held-out crops when both
  wrote a row for every one of them, otherwise the wave-1 sample. Zero-shot is the per-crop mean ``p_incorrect`` of
  the 11-12 leg (``gemini-3.8-flash``) and leg Z (``gemini-3.8-flash-z2``). The interval is a bootstrap over whole
  deployments, one draw for all types (``deployment_bootstrap``). An arm "moves" macro-AUC when that 95% interval
  excludes 0 and the point differences against each zero-shot run alone have the same sign.
* **Exploratory.** Per-type AUC with the reference rows (round 3, previous production, Gemma 4 31B 8-shot) on the
  same crops; a crop-level bootstrap; recall of ``incorrect`` at 0.92 and 0.95 precision and balanced accuracy; the
  replicate difference Z minus 11-12; F2 minus F; leg C split by whether the wide crop was clipped to the whole view;
  cost per 1,000 labels from the ledgers.

Every CSV is written with ``newline=""`` and floats at six decimals (``write_csv``), so a regenerate is byte-identical
on any OS. ``figures`` redraws the PNG/SVG figures from the committed CSVs alone.

Usage::

    D=D:/Data/sidewalk-validator-ai-vlm-gemini; A=$D/arms-2026-12
    python analysis/vlm_gemini_arms.py tables --arms-dir $A/scores --staging-dir $D/staging/scores \\
        --data-root $D/round3 --cities-file $D/public_cities_2026-11-12.txt --sample-dir $A/wave1_sample \\
        --context-root $A/context --ledger $A/ledger.jsonl --ledger-1112 $D/vlm-gemini-usage.jsonl \\
        --out docs/vlm-gemini-arms-2026-12
    python analysis/vlm_gemini_arms.py figures --out docs/vlm-gemini-arms-2026-12

Example (the macro-AUC of two types)::

    >>> y = {"A": np.array([0, 1, 0, 1]), "B": np.array([0, 1])}
    >>> s = {"A": np.array([.1, .9, .2, .8]), "B": np.array([.9, .1])}
    >>> macro_auc(y, s)
    0.5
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
from analysis import vlm_scoreboard as vs  # noqa: E402
from analysis import vlm_vllm as vv  # noqa: E402

EXPERIMENT = "gemini-arms-2026-12"
ZS_1112, ZS_Z = "gemini-3.8-flash", "gemini-3.8-flash-z2"
ARMS = {"R": "gemini-3.8-flash-rewrite", "F": "gemini-3.8-flash-fewshot4", "F2": "gemini-3.8-flash-s2-fewshot4",
        "C": "gemini-3.8-flash-twoscale", "N": "gemini-4-neon"}
ARM_LABELS = {"Z": "zero-shot replicate (Z minus 11-12)", "R": "rewritten definitions", "F": "4-shot, seed 1",
              "F2": "4-shot, seed 2", "C": "two-scale (tight + 4x wide)", "N": "gemini-4-neon zero-shot"}
REFERENCES = {"round3": "round3", "production": "production", "gemma4-31b-fewshot8": "gemma4-31b-fewshot8"}
N_BOOT, SEED = 2000, 47
FLOAT_FORMAT = "%.6f"
FIGURE_TITLE = "Does a tuned prompt move Gemini 3.8 Flash's macro-AUC? Each arm minus the two-run zero-shot mean"


# ---- pure pieces --------------------------------------------------------------------------------------------------

def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def macro_auc(y_by_type, s_by_type):
    """Mean over types of the per-type AUC (types in sorted order)."""
    return float(np.mean([auc(y_by_type[t], s_by_type[t]) for t in sorted(y_by_type)]))


def deployment_bootstrap(frame, score_cols, n_boot=N_BOOT, seed=SEED, max_tries=50):
    """Macro-AUC of each ``score_cols`` over bootstrap draws of whole deployments, one draw for all types.

    ``frame`` has ``label_type, city, y`` and the score columns. Each draw takes the sorted deployment list with
    replacement and, per type, the rows of the drawn deployments (with multiplicity); a draw in which some type lacks
    a class is redrawn. Returns an ``n_boot x len(score_cols)`` array.

    >>> f = pd.DataFrame({"label_type": ["A"] * 8, "city": list("aabbccdd"), "y": [0, 1] * 4,
    ...                   "s": [.1, .9, .2, .8, .3, .7, .6, .4]})
    >>> deployment_bootstrap(f, ["s"], n_boot=5).shape
    (5, 1)
    """
    cities = np.array(sorted(frame.city.unique()))
    types = sorted(frame.label_type.unique())
    idx = {(t, c): np.flatnonzero((frame.label_type.values == t) & (frame.city.values == c))
           for t in types for c in cities}
    y = frame.y.values.astype(int)
    scores = frame[score_cols].values.astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(score_cols)))
    for b in range(n_boot):
        for _ in range(max_tries):
            draw = rng.choice(cities, len(cities))
            rows = {t: np.concatenate([idx[(t, c)] for c in draw]) for t in types}
            if all(0 < y[r].sum() < len(r) for r in rows.values()):
                break
        else:
            raise RuntimeError("no deployment draw with both classes in every type")
        out[b] = [np.mean([auc(y[rows[t]], scores[rows[t], j]) for t in types]) for j in range(len(score_cols))]
    return out


def crop_bootstrap(frame, score_cols, n_boot=N_BOOT, seed=SEED):
    """Macro-AUC of each score column over class-stratified resamples of crops within each type (one draw for all
    types); ``n_boot x len(score_cols)``."""
    types = sorted(frame.label_type.unique())
    y = frame.y.values.astype(int)
    scores = frame[score_cols].values.astype(float)
    parts = {t: (np.flatnonzero((frame.label_type.values == t) & (y == 1)),
                 np.flatnonzero((frame.label_type.values == t) & (y == 0))) for t in types}
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(score_cols)))
    for b in range(n_boot):
        rows = {t: np.concatenate([rng.choice(p, len(p)), rng.choice(n, len(n))]) for t, (p, n) in parts.items()}
        out[b] = [np.mean([auc(y[rows[t]], scores[rows[t], j]) for t in types]) for j in range(len(score_cols))]
    return out


def interval(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def moves(diff_lo, diff_hi, d_1112, d_z):
    """The pre-registered rule: the interval excludes 0 and the point differences against each zero-shot run alone
    have the interval's sign.

    >>> moves(0.01, 0.03, 0.02, 0.01), moves(0.01, 0.03, 0.02, -0.001), moves(-0.01, 0.03, 0.02, 0.02)
    (True, False, False)
    """
    if diff_lo > 0:
        return bool(d_1112 > 0 and d_z > 0)
    if diff_hi < 0:
        return bool(d_1112 < 0 and d_z < 0)
    return False


def fmt_diff(v):
    """A signed difference at three decimals; below 0.0005, at the fewest decimals (four or more) that show a nonzero
    digit, so a nonzero value never prints as 0. Zero, of either sign, prints as ``+0.000``.

    >>> fmt_diff(-0.0071), fmt_diff(-0.000171), fmt_diff(-0.00004), fmt_diff(0.0), fmt_diff(-0.0)
    ('-0.007', '-0.0002', '-0.00004', '+0.000', '+0.000')
    """
    if not v:
        return "+0.000"
    if abs(v) >= 0.0005:
        return f"{v:+.3f}"
    d = 4
    while round(abs(v), d) == 0:
        d += 1
    return f"{v:+.{d}f}"


def save_figure(fig, stem, meta):
    """``<stem>.png`` and ``<stem>.svg`` without version or date; the SVG with LF line ends on every OS (matplotlib
    writes a named SVG file in text mode, so CRLF on Windows)."""
    import io
    fig.savefig(stem + ".png", dpi=200, metadata=meta["png"])
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", dpi=200, metadata=meta["svg"])
    with open(stem + ".svg", "wb") as f:
        f.write(buf.getvalue().replace(b"\r\n", b"\n"))


def write_csv(df, path):
    """LF line ends and six-decimal floats on every OS (a byte-stable committed file)."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False, lineterminator="\n", float_format=FLOAT_FORMAT)


# ---- loading ------------------------------------------------------------------------------------------------------

def load_listed(data_root, cities):
    """The listed held-out crops of every type: ``label_uid, label_type, city, split, label_class, y``."""
    out = []
    for t in vb.LABEL_TYPES:
        if not os.path.exists(os.path.join(data_root, t, "split.csv")):
            continue
        h = vg.with_city(vv.load_heldout(data_root, t))
        h = h[h.city.isin(cities)]
        out.append(h[["label_uid", "label_type", "city", "split", "label_class"]])
    d = pd.concat(out, ignore_index=True)
    return d.assign(y=(d.label_class == "incorrect").astype(int))


def leg_rows(leg_dir):
    """``(scored frame label_uid -> p_incorrect, set of uids with any row)`` of one leg directory."""
    if not os.path.isdir(leg_dir):
        return pd.Series(dtype=float), set()
    written = set()
    for t in vb.LABEL_TYPES:
        p = os.path.join(leg_dir, f"{t}.csv")
        if os.path.exists(p):
            written |= set(pd.read_csv(p, usecols=["label_uid"]).label_uid)
    d, _ = vs.load_leg(leg_dir)
    if d is None:
        return pd.Series(dtype=float), written
    return d.set_index("label_uid").p_incorrect, written


def load_sample(sample_dir):
    """The wave-1 ``label_uid`` set (``vlm_gemini.py sample`` lists)."""
    uids = set()
    for t in vb.LABEL_TYPES:
        p = os.path.join(sample_dir, f"{t}.txt")
        if os.path.exists(p):
            uids |= set(open(p, encoding="utf-8").read().split())
    return uids


def crop_set(listed, arm_written, z_written, wave1, types):
    """``(wave, uids)``: wave 2 (every listed crop of ``types``) when the arm and Z wrote a row for each, else 1."""
    want = set(listed.label_uid[listed.label_type.isin(types)])
    if want <= arm_written and want <= z_written:
        return 2, want
    return 1, want & wave1


# ---- tables -------------------------------------------------------------------------------------------------------

def compare(listed, uids, cols):
    """One frame of the crops in ``uids`` with every score column of ``cols`` (a dict name -> Series), only crops
    scored in all of them."""
    f = listed[listed.label_uid.isin(uids)].copy()
    for name, s in cols.items():
        f[name] = f.label_uid.map(s)
    return f.dropna(subset=list(cols)).reset_index(drop=True)


def primary_row(arm, f, n_boot, seed):
    """The primary row of one arm from a frame with columns ``arm, zs_mean, zs_1112, zs_z``."""
    types = sorted(f.label_type.unique())
    y = {t: f.y[f.label_type == t].values for t in types}
    m = {c: macro_auc(y, {t: f[c][f.label_type == t].values for t in types})
         for c in ("arm", "zs_mean", "zs_1112", "zs_z")}
    boot = deployment_bootstrap(f, ["arm", "zs_mean", "zs_1112", "zs_z"], n_boot, seed)
    lo, hi = interval(boot[:, 0] - boot[:, 1])
    lo1, hi1 = interval(boot[:, 0] - boot[:, 2])
    loz, hiz = interval(boot[:, 0] - boot[:, 3])
    cb = crop_bootstrap(f, ["arm", "zs_mean"], n_boot, seed)
    clo, chi = interval(cb[:, 0] - cb[:, 1])
    d1, dz = m["arm"] - m["zs_1112"], m["arm"] - m["zs_z"]
    return {"arm": arm, "what": ARM_LABELS[arm], "label_types": ",".join(types), "n_crops": int(len(f)),
            "n_deployments": int(f.city.nunique()), "macro_auc_arm": m["arm"], "macro_auc_zero_shot": m["zs_mean"],
            "diff": m["arm"] - m["zs_mean"], "diff_lo": lo, "diff_hi": hi, "diff_vs_1112": d1,
            "diff_vs_1112_lo": lo1, "diff_vs_1112_hi": hi1, "diff_vs_z": dz, "diff_vs_z_lo": loz, "diff_vs_z_hi": hiz,
            "moves": moves(lo, hi, d1, dz), "crop_diff_lo": clo, "crop_diff_hi": chi}


def ops_rows(arm, f, col, label):
    rows = []
    for t, g in f.groupby("label_type", sort=True):
        m = vb.metrics_row(pd.DataFrame({"true": g.label_class, "p_incorrect": g[col], "p_correct": 1 - g[col]}))
        rows.append({"arm": arm, "score": label, "label_type": t, "n": m["n"], "auc": m["auc"],
                     "balanced_accuracy": m["balanced_accuracy"], "recall_incorrect_p92": m["r_incorrect_p92"],
                     "recall_incorrect_p95": m["r_incorrect_p95"]})
    return rows


def ledger_costs(path, experiment=None):
    """Per leg: calls, tokens, estimated USD and elapsed scoring time from a ledger (``experiment`` filter when
    given). A chunk row's ``wall_s`` is the time since its type's run began, so a run's time per type is the largest
    ``wall_s`` of its rows, and the leg's elapsed time is the sum over runs and types."""
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    if experiment is not None:
        rows = [r for r in rows if r.get("experiment") == experiment]
    cols = ["leg", "n_calls", "n_scored", "n_unscored", "n_failed", "n_timeouts", "input_tokens", "output_tokens",
            "thinking_tokens", "est_cost_usd", "usd_per_1000_labels", "scoring_hours"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    if "run_id" not in df:
        df["run_id"] = None
    out = []
    for leg, g in df.groupby("leg", sort=True):
        chunked = g[g.run_id.notna()]          # per-chunk rows: wall_s is cumulative within (run, type)
        wall = chunked.groupby(["run_id", "label_type"]).wall_s.max().sum() + g[g.run_id.isna()].wall_s.sum()
        n = int(g.n_calls.sum())
        usd = float(g.est_cost_usd.fillna(0).sum())
        out.append({"leg": leg, "n_calls": n, "n_scored": int(g.n_scored.sum()),
                    "n_unscored": int(g.n_unscored.sum()), "n_failed": int(g.n_failed.sum()),
                    "n_timeouts": int(g.get("n_timeouts", pd.Series(0)).fillna(0).sum()),
                    "input_tokens": int(g.input_tokens.sum()), "output_tokens": int(g.output_tokens.sum()),
                    "thinking_tokens": int(g.thinking_tokens.sum()), "est_cost_usd": usd,
                    "usd_per_1000_labels": 1000 * usd / n if n else None, "scoring_hours": float(wall) / 3600})
    return pd.DataFrame(out, columns=cols)


def run_tables(a):
    cities, _ = vg.load_cities_file(a.cities_file)
    listed = load_listed(a.data_root, cities)
    wave1 = load_sample(a.sample_dir)
    s1112, w1112 = leg_rows(os.path.join(a.staging_dir, ZS_1112))
    sz, wz = leg_rows(os.path.join(a.arms_dir, ZS_Z))
    refs = {}
    for name, leg in REFERENCES.items():
        d, _ = vs.load_leg(os.path.join(a.staging_dir, leg))
        refs[name] = d.set_index("label_uid").p_incorrect if d is not None else pd.Series(dtype=float)
    zs_mean = (s1112 + sz).dropna() / 2
    primary, per_type, ops, coverage = [], [], [], []
    frames = {}
    # Z as an arm against 11-12 alone: the replicate difference (exploratory, the noise floor)
    for arm, leg in [("Z", ZS_Z)] + list(ARMS.items()):
        s, written = (sz, wz) if arm == "Z" else leg_rows(os.path.join(a.arms_dir, leg))
        types = sorted(listed.label_type[listed.label_uid.isin(written)].unique())
        if not types:
            coverage.append({"arm": arm, "leg": leg, "wave": None, "n_set": 0, "n_compared": 0})
            continue
        wave, uids = crop_set(listed, written, wz, wave1, types)
        f = compare(listed, uids, {"arm": s, "zs_mean": zs_mean, "zs_1112": s1112, "zs_z": sz})
        frames[arm] = f
        coverage.append({"arm": arm, "leg": leg, "wave": wave, "n_set": len(uids), "n_compared": int(len(f))})
        if arm != "Z":
            primary.append(primary_row(arm, f, a.n_boot, a.seed))
        else:
            types_z = sorted(f.label_type.unique())
            y = {t: f.y[f.label_type == t].values for t in types_z}
            mz = macro_auc(y, {t: f.zs_z[f.label_type == t].values for t in types_z})
            m1 = macro_auc(y, {t: f.zs_1112[f.label_type == t].values for t in types_z})
            b = deployment_bootstrap(f, ["zs_z", "zs_1112"], a.n_boot, a.seed)
            lo, hi = interval(b[:, 0] - b[:, 1])
            primary.append({"arm": "Z", "what": ARM_LABELS["Z"], "label_types": ",".join(types_z),
                            "n_crops": int(len(f)), "n_deployments": int(f.city.nunique()), "macro_auc_arm": mz,
                            "macro_auc_zero_shot": m1, "diff": mz - m1, "diff_lo": lo, "diff_hi": hi})
        for t, g in f.groupby("label_type", sort=True):
            row = {"arm": arm, "label_type": t, "n": int(len(g)), "n_incorrect": int(g.y.sum()),
                   "auc_arm": auc(g.y, g.arm), "auc_zero_shot_mean": auc(g.y, g.zs_mean),
                   "auc_1112": auc(g.y, g.zs_1112), "auc_z": auc(g.y, g.zs_z)}
            for name, r in refs.items():
                gr = g.assign(r=g.label_uid.map(r)).dropna(subset=["r"])
                row[f"auc_{name}"] = auc(gr.y, gr.r) if gr.y.nunique() == 2 else None
                row[f"n_{name}"] = int(len(gr))
            per_type.append(row)
        if arm != "Z":
            ops += ops_rows(arm, f, "arm", "arm") + ops_rows(arm, f, "zs_mean", "zero_shot_mean")
    out = {}
    # F2 minus F on the crops both scored (wave 1)
    if "F" in frames and "F2" in frames:
        sf, _ = leg_rows(os.path.join(a.arms_dir, ARMS["F"]))
        sf2, _ = leg_rows(os.path.join(a.arms_dir, ARMS["F2"]))
        g = compare(listed, wave1, {"f": sf, "f2": sf2})
        types = sorted(g.label_type.unique())
        y = {t: g.y[g.label_type == t].values for t in types}
        mf = macro_auc(y, {t: g.f[g.label_type == t].values for t in types})
        mf2 = macro_auc(y, {t: g.f2[g.label_type == t].values for t in types})
        b = deployment_bootstrap(g, ["f2", "f"], a.n_boot, a.seed)
        lo, hi = interval(b[:, 0] - b[:, 1])
        out["f_vs_f2"] = pd.DataFrame([{"n_crops": int(len(g)), "macro_auc_f": mf, "macro_auc_f2": mf2,
                                        "diff_f2_minus_f": mf2 - mf, "diff_lo": lo, "diff_hi": hi}])
    # leg C by clipping
    if "C" in frames and a.context_root:
        clip = {}
        for t in ("NoCurbRamp", "Obstacle", "SurfaceProblem"):
            clip.update({u: c for u, (_, c) in vg.load_context_index(a.context_root, t).items()})
        f = frames["C"].assign(clipped=lambda d: d.label_uid.map(clip))
        rows = []
        for (t, c), g in f.groupby(["label_type", "clipped"], sort=True):
            r = vb.paired_bootstrap_auc(g.y, g.arm, g.zs_mean, n_boot=a.n_boot, seed=a.seed)
            rows.append({"label_type": t, "wide_clipped": bool(c), "n": int(len(g)), "auc_twoscale": r["auc_a"],
                         "auc_zero_shot_mean": r["auc_b"], "diff": r["diff"], "diff_lo": r["diff_lo"],
                         "diff_hi": r["diff_hi"]})
        out["twoscale_by_clipping"] = pd.DataFrame(rows)
    costs = ledger_costs(a.ledger, EXPERIMENT)
    c1112 = ledger_costs(a.ledger_1112)
    c1112 = c1112[c1112.leg == ZS_1112].assign(leg="gemini-3.8-flash (11-12, #105)")
    out.update(primary=pd.DataFrame(primary), per_type=pd.DataFrame(per_type), operating_points=pd.DataFrame(ops),
               coverage=pd.DataFrame(coverage), cost=pd.concat([c1112, costs], ignore_index=True))
    pilot = ledger_costs(a.ledger, EXPERIMENT + "-pilot")
    out["cost_pilot"] = pilot
    os.makedirs(a.out, exist_ok=True)
    for name, df in out.items():
        write_csv(df, os.path.join(a.out, f"{name}.csv"))
        print(f"wrote {name}.csv ({len(df)} rows)")


# ---- figures ------------------------------------------------------------------------------------------------------

def run_figures(a):
    """``primary.png/.svg``: each arm's macro-AUC difference from zero-shot with its deployment-bootstrap interval;
    ``per_type.png/.svg``: per-type AUC of every arm beside zero-shot and round 3. From the committed CSVs only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.hashsalt": "vlm-gemini-arms", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    meta = {"png": {"Software": None}, "svg": {"Creator": None, "Date": None}}   # no version or date: byte-stable
    p = pd.read_csv(os.path.join(a.out, "primary.csv"))
    order = [x for x in ["Z", "R", "F", "F2", "C", "N"] if x in set(p.arm)]
    p = p.set_index("arm").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(p) + 1.8))
    ypos = np.arange(len(p))[::-1]
    # Palette: the dataviz skill's reference categorical slots 1-3 (validated light: CVD dE >= 12.6; slots 2-3 under
    # 3:1 contrast, so every value is also printed and tabled) and its text inks for all text.
    blue, orange, aqua, ink, muted = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
    for yv, r in zip(ypos, p.itertuples()):
        col = muted if r.arm == "Z" else blue
        moved = str(getattr(r, "moves", "")).lower() == "true"
        ax.plot([r.diff_lo, r.diff_hi], [yv, yv], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.diff, yv, "o", ms=8, color=col, markerfacecolor=col if moved else "white", markeredgewidth=2)
        tag = "  moves" if moved else ""
        ax.annotate(f"{fmt_diff(r.diff)}  [{fmt_diff(r.diff_lo)}, {fmt_diff(r.diff_hi)}]  n={r.n_crops:,}{tag}",
                    (r.diff_hi, yv),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=ink)
    ax.axvline(0, color=muted, lw=1, ls="--")
    ax.set_yticks(ypos, [f"{r.arm}: {r.what}" for r in p.itertuples()])
    # The comparison is the pre-registered rule's: against the two-run zero-shot mean, which scores above either run
    # alone (the doc's takeaway 3), so the labels say so; the single-run differences are in the doc's table.
    ax.set_xlabel("macro-AUC difference from the two-run zero-shot mean (95% interval, deployments resampled);\n"
                  "filled = moves under the pre-registered rule; Z is the replicate (Z minus 11-12)", color=ink)
    fig.suptitle(FIGURE_TITLE, x=0.01, ha="left", fontsize=11, color=ink)
    xmin, xmax = min(p.diff_lo.min(), 0), max(p.diff_hi.max(), 0)
    span = xmax - xmin
    ax.set_xlim(xmin - 0.05 * span - 0.005, xmax + 0.9 * span + 0.02)
    fig.tight_layout()
    save_figure(fig, os.path.join(a.out, "primary"), meta)
    plt.close(fig)
    t = pd.read_csv(os.path.join(a.out, "per_type.csv"))
    types = [x for x in vb.LABEL_TYPES if x in set(t.label_type)]
    arms = [x for x in ["R", "F", "F2", "C", "N"] if x in set(t.arm)]
    fig, axes = plt.subplots(1, len(types), figsize=(max(7.5, 2.3 * len(types)), 4.0), sharey=True)
    for ax, ty in zip(np.atleast_1d(axes), types):
        g = t[t.label_type == ty].set_index("arm")
        xs = [x for x in arms if x in g.index]
        ax.plot(range(len(xs)), [g.loc[x, "auc_arm"] for x in xs], "o", color=blue, ms=8, label="arm",
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.plot(range(len(xs)), [g.loc[x, "auc_zero_shot_mean"] for x in xs], "_", color=orange, ms=16,
                markeredgewidth=2, label="zero-shot (mean of two runs)")
        if "auc_round3" in g:
            ax.plot(range(len(xs)), [g.loc[x, "auc_round3"] for x in xs], "s", color=aqua, ms=8,
                    markeredgecolor="white", markeredgewidth=2, label="round-3 classifier")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks(range(len(xs)), xs)
        ax.set_title(ty, fontsize=10, color=ink)
    np.atleast_1d(axes)[0].set_ylabel("AUC on the arm's crops")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("Per-type AUC of each arm beside zero-shot and round 3, on the arm's crops", x=0.01, ha="left",
                 fontsize=11, color=ink)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, os.path.join(a.out, "per_type"), meta)
    plt.close(fig)
    print("wrote primary.png/.svg, per_type.png/.svg")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables", help="write the CSV tables from the score files and ledgers")
    for k in ("arms-dir", "staging-dir", "data-root", "cities-file", "sample-dir", "ledger", "ledger-1112", "out"):
        t.add_argument(f"--{k}", required=True)
    t.add_argument("--context-root", default=None)
    t.add_argument("--n-boot", type=int, default=N_BOOT)
    t.add_argument("--seed", type=int, default=SEED)
    f = sub.add_parser("figures", help="draw the figures from the committed CSVs")
    f.add_argument("--out", required=True)
    a = p.parse_args(argv)
    (run_tables if a.cmd == "tables" else run_figures)(a)


if __name__ == "__main__":
    main()
