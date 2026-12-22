"""The frozen NoSidewalk test set and the one command that scores a model on it (issue #42).

``data/nosidewalk-benchmark-2026-12/`` holds 339 NoSidewalk labels in four cities, each rated by one expert in
production Gallery with every vote and model verdict masked. The items were drawn from the deployment population in
strata of an earlier model's verdicts, so each carries a ``weight``; every number here that is called weighted
estimates the four cities' labels, whichever model is scored.

``score`` takes one prediction CSV per model (``label_uid``, ``p_correct``; ``ai_labels_eval.py score`` writes them).
Several files are one ensemble: a label's score is their median. A model that never saw these labels is the whole
point, so give ``score`` the model's ``split.csv``: it stops if a test label, its block face or its panorama is in the
training or validation rows. The ratings are public votes now, so a later ``data_generation.py`` run would pick them
up; drop them with ``exclusions.csv`` before training.

Usage::

    B=data/nosidewalk-benchmark-2026-12
    python analysis/nosidewalk_benchmark.py score --predictions $B/reference/fold*.csv --agree-at 0.999
    python analysis/nosidewalk_benchmark.py score --predictions new.csv --split .../NoSidewalk/split.csv \\
        --compare $B/reference/fold*.csv --out-json new.json
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis import nosidewalk_round as nr  # noqa: E402
from analysis import slices  # noqa: E402

DEFAULT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                            "nosidewalk-benchmark-2026-12")
#: Agree coverage at which models without a calibrated threshold are compared: the reference ensemble's own.
COVERAGE = 0.40
TRUTH_COLUMNS = {"current": "verdict", "first-rated": "verdict_first_rated"}
DECIDED = ("correct", "incorrect")
FIT_SPLITS = ("train", "val")


def load_truth(data=DEFAULT_DATA, truth="current"):
    """The benchmark rows with ``verdict`` set to the chosen reading, after checking the file against SHA256SUMS."""
    path = os.path.join(data, "truth.csv")
    with open(os.path.join(data, "SHA256SUMS")) as f:
        pins = {name: sha for sha, name in (line.split() for line in f if line.strip())}
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != pins.get("truth.csv"):
            sys.exit(f"{path} is not the frozen file SHA256SUMS pins")
    df = pd.read_csv(path, dtype={"label_id": str, "severity": str}, keep_default_na=False)
    df["verdict"] = df[TRUTH_COLUMNS[truth]]
    assert df["label_uid"].is_unique and df["face_id"].is_unique
    return df


def read_scores(paths):
    """One ``p_correct`` per label: the median over the files, which must all score the same labels."""
    cols = []
    for i, path in enumerate(paths):
        d = pd.read_csv(path, dtype={"label_uid": str})
        if not d["label_uid"].is_unique:
            sys.exit(f"{path} scores a label twice")
        cols.append(d.set_index("label_uid")["p_correct"].astype(float).rename(i))
    wide = pd.concat(cols, axis=1)
    if wide.isna().any().any():
        sys.exit("the prediction files do not score the same labels, or have an empty score")
    return wide.median(axis=1).rename("p_correct").rename_axis("label_uid").reset_index()


def join_scores(truth, scores):
    """``truth`` with ``p_correct``; every benchmark label must be scored, so two models are read on the same rows."""
    m = truth.merge(scores, on="label_uid", how="left", validate="one_to_one")
    missing = m.loc[m["p_correct"].isna(), "label_uid"]
    if len(missing):
        sys.exit(f"{len(missing)} benchmark labels have no score, e.g. {', '.join(missing[:5])}")
    return m


def overlap(truth, split):
    """How many benchmark labels, faces and panoramas are in the rows a model was fitted or selected on."""
    fit = split[split["split"].isin(FIT_SPLITS)]
    uid = fit["label_uid"] if "label_uid" in fit else fit["city"] + ":" + fit["label_id"].astype(str)
    out = {"labels": int(truth["label_uid"].isin(set(uid)).sum())}
    if "face_id" in fit:
        out["faces"] = int(truth["face_id"].isin(set(fit["face_id"]) - {""}).sum())
    out["panoramas"] = int(truth["pano_id"].isin(set(fit["pano_id"])).sum())
    return out


def coverage_threshold(m, coverage):
    """The highest score threshold at which at least ``coverage`` of the weighted labels get an Agree.

    It reads scores and weights only, never the ratings, so comparing models at one coverage does not tune on truth.

    >>> d = pd.DataFrame({"p_correct": [0.9, 0.8, 0.7, 0.1], "weight": [1, 1, 1, 1]})
    >>> coverage_threshold(d, 0.5)
    0.8
    """
    s = m.sort_values("p_correct", ascending=False)
    share = s["weight"].cumsum() / s["weight"].sum()
    return float(s["p_correct"].iloc[min(int((share < coverage - 1e-9).sum()), len(s) - 1)])


def agree_block(m, threshold, n_boot=0, seed=0):
    """The Agree verdict at ``p_correct >= threshold``: precision, coverage, and the wrong labels it lets through."""
    decided = m[m["verdict"].isin(DECIDED)]
    a, wrong = decided[decided["p_correct"] >= threshold], decided[decided["verdict"] == "incorrect"]
    out = {"threshold": threshold, **nr.rate(int((a["verdict"] == "correct").sum()), len(a)),
           "precision_weighted": nr.weighted_share(a),
           "coverage_weighted": float(m.loc[m["p_correct"] >= threshold, "weight"].sum() / m["weight"].sum()),
           "wrong_labels_agreed_weighted": (float(wrong.loc[wrong["p_correct"] >= threshold, "weight"].sum()
                                                  / wrong["weight"].sum()) if len(wrong) else float("nan")),
           "unsure": int(((m["p_correct"] >= threshold) & (m["verdict"] == "cant_tell")).sum())}
    if n_boot:
        out["precision_weighted_ci95"] = nr.boot_ci(a, nr.weighted_share, n_boot, seed) if len(a) else [None, None]
    return out


def report(m, agree_at=None, n_boot=1000, seed=0):
    """Every number for one model from ``join_scores``'s rows."""
    decided = m[m["verdict"].isin(DECIDED)].reset_index(drop=True)
    within, n_cities = nr.within_city_weighted_auc(decided, "p_correct")
    rep = {"labels": len(m), "decided": len(decided), "incorrect": int((decided["verdict"] == "incorrect").sum()),
           "unsure": int((m["verdict"] == "cant_tell").sum()), "always_agree_precision": nr.weighted_share(decided),
           "auc": nr.weighted_auc(decided, "p_correct"),
           "auc_ci95": nr.boot_ci(decided, lambda d: nr.weighted_auc(d, "p_correct"), n_boot, seed),
           "within_city_auc": within, "within_city_auc_cities": n_cities,
           f"agree_at_coverage_{COVERAGE:.2f}": agree_block(m, coverage_threshold(m, COVERAGE), n_boot, seed)}
    if agree_at is not None:
        rep["agree_at_threshold"] = agree_block(m, agree_at, n_boot, seed)
    thr = agree_at if agree_at is not None else coverage_threshold(m, COVERAGE)

    def rows(groups):
        return {str(k): {"decided": int(g["verdict"].isin(DECIDED).sum()),
                         "incorrect": int((g["verdict"] == "incorrect").sum()),
                         "auc": nr.weighted_auc(g[g["verdict"].isin(DECIDED)], "p_correct")
                         if (g["verdict"] == "incorrect").sum() >= 3 else float("nan"),
                         "agree": agree_block(g, thr)} for k, g in groups}
    rep["cities"] = rows(m.groupby("city_id"))
    rep["slices"] = {by: rows(slices.with_slice(m, by).groupby("slice")) for by in slices.BY}
    return rep


def paired_auc_difference(a, b, n_boot=1000, seed=0):
    """AUC of ``a`` minus ``b`` on the same labels, with a 95 % interval from resampling labels within cells."""
    m = a.merge(b[["label_uid", "p_correct"]], on="label_uid", suffixes=("", "_other"), validate="one_to_one")
    m = m[m["verdict"].isin(DECIDED)].reset_index(drop=True)

    def diff(d):
        return nr.weighted_auc(d, "p_correct") - nr.weighted_auc(d, "p_correct_other")
    return {"difference": diff(m), "ci95": nr.boot_ci(m, diff, n_boot, seed)}


def markdown(rep):
    f = nr._f

    def ci(x):
        return f"[{f(x[0])}, {f(x[1])}]"

    def agreed(a):
        return "none" if not a["n"] else f"{a['k']} / {a['n']} = {f(a['rate'])} ({f(a['wilson95_lower'])})"
    lines = [f"{rep['labels']} labels, {rep['decided']} decided ({rep['incorrect']} incorrect), {rep['unsure']} Unsure. "
             f"Agreeing with every label would be right {f(rep['always_agree_precision'])} of the time (weighted).", "",
             f"**AUC {f(rep['auc'])} {ci(rep['auc_ci95'])}**, within-city {f(rep['within_city_auc'])} "
             f"({rep['within_city_auc_cities']} cities), both weighted.", "",
             "| Agree verdict | coverage, weighted | right / decided (Wilson 95 % lower) | precision, weighted | "
             "wrong labels it agrees with, weighted |", "|---|---|---|---|---|"]
    for key, name in (("agree_at_threshold", "at the model's threshold"),
                      (f"agree_at_coverage_{COVERAGE:.2f}", f"at {COVERAGE:.0%} coverage")):
        if key in rep:
            a = rep[key]
            lines.append(f"| {name} (p ≥ {a['threshold']:.4f}) | {f(a['coverage_weighted'], 2)} | {agreed(a)} | "
                         f"{f(a['precision_weighted'])} | {f(a['wrong_labels_agreed_weighted'])} |")
    for title, block in (("city", rep["cities"]), *rep["slices"].items()):
        lines += ["", f"| {title} | decided (incorrect) | AUC, weighted | Agree coverage, weighted | "
                      "right / decided (Wilson 95 % lower) |", "|---|---|---|---|---|"]
        lines += [f"| {k} | {r['decided']} ({r['incorrect']}) | {f(r['auc'])} | "
                  f"{f(r['agree']['coverage_weighted'], 2)} | {agreed(r['agree'])} |" for k, r in block.items()]
    if "comparison" in rep:
        c = rep["comparison"]
        lines += ["", f"AUC against the comparison model: {c['difference']:+.3f} {ci(c['ci95'])}, paired."]
    return "\n".join(lines) + "\n"


def cmd_score(args):
    truth = load_truth(args.data, args.truth)
    leak = None
    if args.split:
        leak = [overlap(truth, pd.read_csv(path, dtype=str, keep_default_na=False)) for path in args.split]
        if any(n for counts in leak for n in counts.values()) and not args.allow_overlap:
            sys.exit(f"the model was fitted on benchmark rows ({leak}): its score would not be a held-out one")
    else:
        print("warning: no --split, so nothing checked that the model never saw these labels", file=sys.stderr)
    m = join_scores(truth, read_scores(args.predictions))
    rep = report(m, args.agree_at, args.n_boot, args.seed)
    if args.compare:
        rep["comparison"] = paired_auc_difference(m, join_scores(truth, read_scores(args.compare)), args.n_boot,
                                                  args.seed)
    rep.update(truth=args.truth, overlap_with_fitted_rows=leak, n_boot=args.n_boot, seed=args.seed)
    if args.out_json:
        with open(args.out_json, "w") as f:
            f.write(json.dumps(nr.without_nan(rep), indent=1) + "\n")
    print(markdown(rep))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score a model's predictions against the frozen ratings")
    s.add_argument("--predictions", nargs="+", required=True, help="CSV(s) of label_uid, p_correct; several = median")
    s.add_argument("--split", nargs="+",
                   help="the split.csv of every model in --predictions: stop if one was fitted on a benchmark label")
    s.add_argument("--allow-overlap", action="store_true", help="report anyway; the overlap is recorded")
    s.add_argument("--agree-at", type=float, help="the p_correct at which the model would vote Agree in production")
    s.add_argument("--compare", nargs="+", help="another model's CSV(s), for a paired AUC difference")
    s.add_argument("--truth", choices=TRUTH_COLUMNS, default="current",
                   help="the ratings under the current rule, or as first given")
    s.add_argument("--data", default=DEFAULT_DATA)
    s.add_argument("--n-boot", type=int, default=1000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-json")
    s.set_defaults(func=cmd_score)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
