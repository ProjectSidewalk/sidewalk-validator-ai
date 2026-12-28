"""The frozen NoSidewalk test set and the one command that scores a model on it (issue #42).

``data/nosidewalk-benchmark-2026-12/`` holds 339 NoSidewalk labels in four cities, each rated by one expert in
production Gallery with every vote and model verdict masked. The items were drawn from the deployment population in
strata of an earlier model's verdicts, so each carries a ``weight`` (:func:`cell_weights`); numbers called weighted
estimate the four cities' eligible labels, whichever model is scored.

``score`` takes one prediction CSV per model (``label_uid``, ``p_correct``; ``ai_labels_eval.py score`` writes them).
Several files are one ensemble: a label's score is their median. A model that never saw these labels is the whole
point, so give ``score`` the ``split.csv`` of every model: it stops if a test label, its block face or its panorama is
in the training or validation rows, or if a file cannot be checked. ``data_generation.py`` fills ``face_id`` only with
``--verdict-unit face``; without it the label and panorama checks still run, and the report says faces were not checked.
The ratings are public votes now, so a later ``data_generation.py`` run would pick them up; drop them with
``exclusions.csv`` before training.

``freeze`` is for whoever maintains the set: after a rating in ``truth.csv`` is corrected, it redoes the pins, the
reference report and the numbers quoted in the documents. It refuses any other change to the frozen files.

Usage::

    B=data/nosidewalk-benchmark-2026-12
    python analysis/nosidewalk_benchmark.py score --predictions $B/reference/fold*.csv --agree-at 0.999
    python analysis/nosidewalk_benchmark.py score --predictions new.csv --split .../NoSidewalk/split.csv \\
        --compare $B/reference/fold*.csv --out-json new.json
    python analysis/nosidewalk_benchmark.py freeze
"""
import argparse
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis import nosidewalk_round as nr  # noqa: E402
from analysis import slices  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(ROOT, "data", "nosidewalk-benchmark-2026-12")
#: Documents that quote the reference results between the ``START`` and ``END`` markers: the data README, the study.
DOCS = (os.path.join(DEFAULT_DATA, "README.md"), os.path.join(ROOT, "docs", "nosidewalk-2026-11.md"))
START, END = "<!-- nosidewalk-benchmark:start -->", "<!-- nosidewalk-benchmark:end -->"
#: The reference ensemble's Agree threshold: at it, "median passes" is the same vote as "3 of 5 models pass".
REFERENCE_AGREE_AT = 0.999
#: Agree coverage at which models without a calibrated threshold are compared: the reference ensemble's own.
COVERAGE = 0.40
TRUTH_COLUMNS = {"current": "verdict", "first-rated": "verdict_first_rated"}
DECIDED = ("correct", "incorrect")
RATINGS = DECIDED + ("cant_tell",)
#: ``truth.csv`` columns that ``freeze`` lets someone edit, and the :func:`fixed_part` hash of everything else in it.
EDITABLE = ("verdict", "verdict_first_rated", "note")
FIXED_PART_SHA256 = "355005af355422a13aa81650ffeaff1240d1e52d762e23b0b549d08cddaab71b"
#: ``split`` values a model is fitted or selected on, and every value the repo's scripts write.
FIT_SPLITS = ("train", "val")
KNOWN_SPLITS = FIT_SPLITS + ("test", "test_heldout", "train_dropped")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_truth(source):
    """The rows of a ``truth.csv`` (path or open file), or a stop on a misspelt rating or a repeated label or face."""
    df = pd.read_csv(source, dtype={"label_id": str, "severity": str}, keep_default_na=False)
    for column in TRUTH_COLUMNS.values():
        bad = df.loc[~df[column].isin(RATINGS), ["label_uid", column]]
        if len(bad):
            uid, value = bad.iloc[0]
            sys.exit(f"truth.csv: {column} of {uid} is {value!r}; it must be one of {', '.join(RATINGS)}")
    if not (df["label_uid"].is_unique and df["face_id"].is_unique):
        sys.exit("truth.csv has a label or a block face twice")
    return df


def fixed_part(truth):
    """SHA-256 of ``truth`` without the cells of ``EDITABLE`` and ``weight`` (a spreadsheet may round a weight, so
    ``freeze`` checks that one against ``cells.csv``). Column names and row order count."""
    blank = {c: "" for c in (*EDITABLE, "weight") if c in truth}
    return hashlib.sha256(truth.assign(**blank).to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def check_pins(data, required, edited=()):
    """``{name: sha256}`` from SHA256SUMS, after checking those files and ``required`` (all but the ``edited`` ones)."""
    with open(os.path.join(data, "SHA256SUMS"), encoding="utf-8") as f:
        pins = {name: sha for sha, name in (line.split() for line in f if line.strip())}
    for name in sorted({*required, *pins} - set(edited)):
        path = os.path.join(data, name)
        if not os.path.exists(path) or sha256(path) != pins.get(name):
            sys.exit(f"{path} is not the frozen file SHA256SUMS pins")
    return pins


def load_truth(data=DEFAULT_DATA, truth="current"):
    """The benchmark rows with ``verdict`` set to the chosen reading, after checking every file SHA256SUMS pins."""
    check_pins(data, ["truth.csv"])
    df = read_truth(os.path.join(data, "truth.csv"))
    return df.assign(verdict=df[TRUTH_COLUMNS[truth]])


def read_scores(paths):
    """One ``p_correct`` per label: the median over the files, which must all score the same labels."""
    cols = []
    for i, path in enumerate(paths):
        d = pd.read_csv(path, dtype={"label_uid": str})
        if not {"label_uid", "p_correct"} <= set(d):
            sys.exit(f"{path} needs the columns label_uid and p_correct")
        if not d["label_uid"].is_unique:
            sys.exit(f"{path} scores a label twice")
        cols.append(pd.to_numeric(d.set_index("label_uid")["p_correct"], errors="coerce").rename(i))
    wide = pd.concat(cols, axis=1)
    if wide.isna().any().any():
        sys.exit("the prediction files do not score the same labels, or have an empty score")
    if not ((wide >= 0) & (wide <= 1)).all().all():
        sys.exit("p_correct must be between 0 and 1")
    return wide.median(axis=1).rename("p_correct").rename_axis("label_uid").reset_index()


def join_scores(truth, scores):
    """``truth`` with ``p_correct``; every benchmark label must be scored, so two models are read on the same rows."""
    m = truth.merge(scores, on="label_uid", how="left", validate="one_to_one")
    missing = m.loc[m["p_correct"].isna(), "label_uid"]
    if len(missing):
        sys.exit(f"{len(missing)} benchmark labels have no score, e.g. {', '.join(missing[:5])}")
    return m


def cell_weights(truth, cells):
    """Each row's weight: how many of its city's eligible labels it stands for.

    ``cells`` has one row per (city, stratum): ``eligible`` labels in the city, of which ``scored_city`` were drawn at
    random and scored by the earlier model, ``scored_cell`` of them in this stratum. ``answered`` is the cell's rows in
    ``truth`` (Unsure included), so each city's weights sum to its eligible labels.

    >>> t = pd.DataFrame({"city_id": "a", "stratum": ["pass", "pass", "low"]})
    >>> c = pd.DataFrame({"city_id": "a", "stratum": ["pass", "low"], "eligible": 100, "scored_city": 10,
    ...                   "scored_cell": [6, 4]})
    >>> cell_weights(t, c).tolist()
    [30.0, 30.0, 40.0]
    """
    m = truth[["city_id", "stratum"]].merge(cells, on=["city_id", "stratum"], how="left", validate="many_to_one")
    answered = m.groupby(["city_id", "stratum"])["eligible"].transform("size")
    return (m["eligible"] / m["scored_city"] * m["scored_cell"] / answered).to_numpy()


def read_split(path):
    """A model's ``split.csv``, or a stop when it cannot show which labels and panoramas the model was fitted on.

    Labels are matched on ``city`` and ``label_id``, never on ``label_uid``, whose form varies between scripts."""
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"city", "label_id", "pano_id", "split"} - set(s)
    if missing:
        sys.exit(f"cannot check {path} for test labels: no column {', '.join(sorted(missing))}")
    unknown = set(s["split"]) - set(KNOWN_SPLITS)
    if unknown:
        sys.exit(f"cannot check {path} for test labels: unknown split values {sorted(unknown)}")
    if not (s["split"] == "train").any():
        sys.exit(f"cannot check {path} for test labels: it has no train rows")
    s["label_id"] = s["label_id"].str.replace(r"\.0$", "", regex=True)
    fit = s[s["split"].isin(FIT_SPLITS)]
    bad = (~fit["label_id"].str.fullmatch(r"[0-9]+") | (fit["city"] == "") | fit["city"].str.startswith("sidewalk_")
           | (fit["pano_id"] == ""))
    if bad.any():
        sys.exit(f"cannot check {path} for test labels: {int(bad.sum())} fitted rows lack a city_id, a numeric "
                 "label_id or a pano_id")
    return s


def overlap(truth, split):
    """How many benchmark labels, block faces and panoramas are in the rows a model was fitted or selected on.

    ``faces`` is None when no fitted row names a face: the face check could not be done."""
    fit = split[split["split"].isin(FIT_SPLITS)]
    faces = set(fit["face_id"]) - {""} if "face_id" in fit else set()
    return {"labels": int(truth["label_uid"].isin(set(fit["city"] + ":" + fit["label_id"])).sum()),
            "faces": int(truth["face_id"].isin(faces).sum()) if faces else None,
            "panoramas": int(truth["pano_id"].isin(set(fit["pano_id"])).sum()),
            "fitted_rows": len(fit),
            "fitted_rows_without_face": int((fit["face_id"] == "").sum()) if faces else len(fit)}


def groupings(df):
    """``{"city": {name: rows}, "severity": ..., "tag": ...}`` of ``df``; None where a column is missing."""
    city = "city_id" if "city_id" in df else "city"
    return {"city": dict(list(df.groupby(city))),
            **{by: dict(list(slices.with_slice(df, by).groupby("slice"))) if col in df else None
               for by, col in (("severity", "severity"), ("tag", "tags"))}}


def training_block(truth, splits):
    """The leak check of each model and, for the benchmark's own cities, severities and tags, its training rows
    (``split`` = train; the mean over an ensemble's models)."""
    per_model = [groupings(s[s["split"] == "train"]) for s in splits]
    return {"leak_check": [overlap(truth, s) for s in splits],
            "train_rows": {by: {k: float(np.mean([len(g[by].get(k, ())) for g in per_model])) for k in names}
                           if all(g[by] is not None for g in per_model) else None
                           for by, names in groupings(truth).items()}}


def is_leak(check):
    return any(check[k] for k in ("labels", "faces", "panoramas"))


def leak_lines(training):
    """What the leak check found, for the report and stderr: ``(text, is_warning)`` pairs."""
    if training is None:
        return [("Leak check NOT DONE: no --split, so nothing shows that the model never saw these labels.", True)]
    checks = training["leak_check"]
    out = []
    for i, c in enumerate(checks, 1):
        if is_leak(c):
            out.append((f"NOT A HELD-OUT SCORE: model {i} was fitted on benchmark rows ({c['labels']} labels, "
                        f"{'unknown' if c['faces'] is None else c['faces']} block faces, {c['panoramas']} panoramas); "
                        "reported because of --allow-overlap.", True))
    if not out:
        out.append((f"Leak check: no benchmark label or panorama is in the training or validation rows of the "
                    f"{len(checks)} model(s).", False))
    unchecked = sum(c["faces"] is None for c in checks)
    if unchecked:
        out.append((f"Block faces NOT CHECKED for {unchecked} of {len(checks)} model(s): the split file names none "
                    "(data_generation.py fills face_id only with --verdict-unit face). A model may have seen another "
                    "label on the same block face.", True))
    if unchecked < len(checks):
        done = [c for c in checks if c["faces"] is not None]
        blank = max(c["fitted_rows_without_face"] for c in done)
        out.append((f"Block faces checked for {len(done)} model(s): {sum(c['faces'] for c in done)} shared"
                    + (f"; up to {blank} fitted rows per model have no face and were checked by label and panorama only"
                       if blank else "") + ".", False))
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


def agree_block(m, threshold, n_boot=None, seed=0, coverage=None):
    """The Agree verdict at ``p_correct >= threshold``: precision, coverage, and the wrong labels it lets through.

    The interval resamples every rated row and applies the threshold inside (with ``coverage``, finds it again), so the
    number of labels that get an Agree varies as it would in another sample. ``n_boot=None`` leaves it out."""
    decided = m[m["verdict"].isin(DECIDED)]
    a, wrong = decided[decided["p_correct"] >= threshold], decided[decided["verdict"] == "incorrect"]
    out = {"threshold": threshold, **nr.rate(int((a["verdict"] == "correct").sum()), len(a)),
           "precision_weighted": nr.weighted_share(a),
           "coverage_weighted": float(m.loc[m["p_correct"] >= threshold, "weight"].sum() / m["weight"].sum()),
           "wrong_labels_agreed_weighted": (float(wrong.loc[wrong["p_correct"] >= threshold, "weight"].sum()
                                                  / wrong["weight"].sum()) if len(wrong) else float("nan")),
           "unsure": int(((m["p_correct"] >= threshold) & (m["verdict"] == "cant_tell")).sum())}
    if n_boot is not None:
        out["precision_weighted_ci95"] = nr.boot_ci(m, lambda d: nr.weighted_share(
            d[d["p_correct"] >= (threshold if coverage is None else coverage_threshold(d, coverage))]), n_boot, seed)
    return out


def effective_count(weights):
    """Kish's effective sample size: how many equally weighted rows carry as much information.

    >>> effective_count(pd.Series([1, 1, 1, 1])), round(effective_count(pd.Series([10, 1, 1, 1])), 1)
    (4.0, 1.6)
    """
    return float(weights.sum() ** 2 / (weights ** 2).sum()) if len(weights) else 0.0


def report(m, agree_at=None, n_boot=1000, seed=0, training=None):
    """Every number for one model from ``join_scores``'s rows and its ``training_block``."""
    decided = m[m["verdict"].isin(DECIDED)].reset_index(drop=True)
    wrong = decided[decided["verdict"] == "incorrect"]
    within, n_cities = nr.within_city_weighted_auc(decided, "p_correct")
    at_coverage = coverage_threshold(m, COVERAGE)
    rep = {"labels": len(m), "decided": len(decided), "incorrect": len(wrong),
           "incorrect_effective": effective_count(wrong["weight"]),
           "unsure": int((m["verdict"] == "cant_tell").sum()), "always_agree_precision": nr.weighted_share(decided),
           "auc": nr.weighted_auc(decided, "p_correct"),
           "auc_ci95": nr.boot_ci(decided, lambda d: nr.weighted_auc(d, "p_correct"), n_boot, seed),
           "within_city_auc": within, "within_city_auc_cities": n_cities,
           f"agree_at_coverage_{COVERAGE:.2f}": agree_block(m, at_coverage, n_boot, seed, COVERAGE)}
    if agree_at is not None:
        rep["agree_at_threshold"] = agree_block(m, agree_at, n_boot, seed)
    thr = agree_at if agree_at is not None else at_coverage

    def row(g):
        d = g[g["verdict"].isin(DECIDED)]
        n_wrong = int((d["verdict"] == "incorrect").sum())
        return {"labels": len(g), "decided": len(d), "incorrect": n_wrong,
                "auc": nr.weighted_auc(d, "p_correct") if n_wrong >= 3 else float("nan"), "agree": agree_block(g, thr)}
    rep["slices"] = {by: {k: row(g) for k, g in groups.items()} for by, groups in groupings(m).items()}
    rep["training"] = training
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
    lines = [f"{rep['labels']} labels, {rep['decided']} decided ({rep['incorrect']} incorrect), "
             f"{rep['unsure']} Unsure. Agreeing with every label would be right {f(rep['always_agree_precision'])} of "
             f"the time (weighted). The incorrect labels carry as much information as "
             f"{rep['incorrect_effective']:.0f} equally weighted ones, so every AUC here rests on few rows.", "",
             *[f"**{text}**" if warn else text for text, warn in leak_lines(rep["training"])], "",
             f"**AUC {f(rep['auc'])} {ci(rep['auc_ci95'])}**, within-city {f(rep['within_city_auc'])} "
             f"({rep['within_city_auc_cities']} cities), both weighted.", "",
             "| Agree verdict | coverage, weighted | right / decided (Wilson 95 % lower) | "
             "precision, weighted [95 %] | wrong labels it agrees with, weighted |", "|---|---|---|---|---|"]
    for key, name in (("agree_at_threshold", "at the model's threshold"),
                      (f"agree_at_coverage_{COVERAGE:.2f}", f"at {COVERAGE:.0%} coverage")):
        if key in rep:
            a = rep[key]
            lines.append(f"| {name} (p ≥ {a['threshold']:.4f}) | {f(a['coverage_weighted'], 2)} | {agreed(a)} | "
                         f"{f(a['precision_weighted'])} {ci(a['precision_weighted_ci95'])} | "
                         f"{f(a['wrong_labels_agreed_weighted'])} |")
    train = (rep["training"] or {}).get("train_rows", {})
    for title, block in rep["slices"].items():
        lines += ["", f"| {title} | labels | decided (incorrect) | training rows | AUC, weighted | "
                      "Agree coverage, weighted | right / decided (Wilson 95 % lower) |", "|---|" + "---|" * 6]
        n = train.get(title) or {}
        lines += [f"| {k} | {r['labels']} | {r['decided']} ({r['incorrect']}) | {f(n.get(k), 0)} | {f(r['auc'])} | "
                  f"{f(r['agree']['coverage_weighted'], 2)} | {agreed(r['agree'])} |" for k, r in block.items()]
    lines += ["", "Training rows: mean per model, from --split; n/a without it."]
    if "comparison" in rep:
        c = rep["comparison"]
        lines += ["", f"AUC against the comparison model: {c['difference']:+.3f} {ci(c['ci95'])}, paired "
                      "(above zero: this model is better)."]
    return "\n".join(lines) + "\n"


def summary(rep, first, truth):
    """The paragraph of reference results that ``freeze`` puts in the documents (``first``: as first rated)."""
    a, cities = rep["agree_at_threshold"], rep["slices"]["city"]
    called_wrong = truth[(truth["city_id"] == "chicago-il") & (truth["stratum"] == "model_incorrect")]

    def confirmed(col):
        v = called_wrong[col]
        return f"{int((v == 'incorrect').sum())} of {int(v.isin(DECIDED).sum())}"
    return (f"{rep['labels']} labels, {rep['decided']} decided, {rep['incorrect']} of them incorrect ("
            + ", ".join(f"{c} {r['incorrect']}" for c, r in cities.items())
            + f"). With their weights those {rep['incorrect']} count for about {rep['incorrect_effective']:.0f}.\n\n"
            f"The five fold models as one ensemble (median score) reach a weighted AUC of **{rep['auc']:.3f} "
            f"[{rep['auc_ci95'][0]:.3f}, {rep['auc_ci95'][1]:.3f}]**, or {first['auc']:.3f} on the ratings as "
            "first given.\n"
            f"They vote Agree on {a['coverage_weighted']:.0%} of labels (weighted) and are right on {a['k']} of "
            f"{a['n']}; agreeing with every label would be right {rep['always_agree_precision']:.1%} of the time.\n"
            f"Of the Chicago labels the ensemble calls incorrect, the rater confirmed {confirmed('verdict')} decided "
            f"({confirmed('verdict_first_rated')} as first rated).\n")


def as_json(rep):
    return json.dumps(nr.without_nan(rep), indent=1) + "\n"


def cmd_score(args):
    truth = load_truth(args.data, args.truth)
    training = None
    if args.split:
        if len(args.split) != len(args.predictions):
            sys.exit(f"{len(args.predictions)} prediction files but {len(args.split)} split files: give one per "
                     "model, in the same order (repeat it for models that share one)")
        training = training_block(truth, [read_split(path) for path in args.split])
        if any(map(is_leak, training["leak_check"])) and not args.allow_overlap:
            sys.exit(f"the model was fitted on benchmark rows ({training['leak_check']}): its score would not be a "
                     "held-out one")
    for text, warn in leak_lines(training):
        if warn:
            print(f"warning: {text}", file=sys.stderr)
    m = join_scores(truth, read_scores(args.predictions))
    rep = report(m, args.agree_at, args.n_boot, args.seed, training)
    if args.compare:
        rep["comparison"] = paired_auc_difference(m, join_scores(truth, read_scores(args.compare)), args.n_boot,
                                                  args.seed)
    rep.update(truth=args.truth, n_boot=args.n_boot, seed=args.seed)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            f.write(as_json(rep))
    print(markdown(rep))
    return 0


def cmd_freeze(args):
    """Rewrite everything derived from the ratings in ``truth.csv``. Nothing is written until everything is computed.

    Only ratings and notes may have changed: the rest of ``truth.csv`` must still match ``FIXED_PART_SHA256``, its
    weights ``cells.csv``, and every other file its pin. The reference models' split files are not in the repo, so
    without ``--split`` their leak check and training counts are carried over from the committed report; they do not
    depend on the ratings."""
    def path(name):
        return os.path.join(args.data, name)
    pins = check_pins(args.data, ["cells.csv", "exclusions.csv"], edited=["truth.csv"])
    truth = read_truth(path("truth.csv"))
    weights = cell_weights(truth, pd.read_csv(path("cells.csv")))
    if fixed_part(truth) != FIXED_PART_SHA256 or not np.allclose(truth["weight"], weights):
        sys.exit("truth.csv: only ratings and notes may change, but its rows, its columns or another value did")
    folds = [path(name) for name in pins if name.startswith("reference/")]
    if args.split:
        training = training_block(truth, [read_split(p) for p in args.split])
        if len(args.split) != len(folds) or any(map(is_leak, training["leak_check"])):
            sys.exit("the reference needs one split per fold model, none fitted on a benchmark row")
    elif os.path.exists(path("reference/report.json")):
        with open(path("reference/report.json"), encoding="utf-8") as f:
            training = json.load(f)["training"]
    else:
        sys.exit("there is no reference/report.json to take the leak check from: give --split")

    truth_csv = truth.assign(weight=weights).to_csv(index=False, lineterminator="\n")
    truth = read_truth(io.StringIO(truth_csv))  # what score will read
    pins["truth.csv"] = hashlib.sha256(truth_csv.encode("utf-8")).hexdigest()
    m = join_scores(truth, read_scores(folds))
    rep = report(m, REFERENCE_AGREE_AT, training=training)
    rep.update(truth="current", n_boot=1000, seed=0)
    first = report(m.assign(verdict=m["verdict_first_rated"]), REFERENCE_AGREE_AT, n_boot=0)
    block = summary(rep, first, truth)
    out = {path("truth.csv"): truth_csv, path("SHA256SUMS"): "".join(f"{sha}  {name}\n" for name, sha in pins.items()),
           path("reference/report.json"): as_json(rep), path("reference/report.md"): markdown(rep)}
    own_data = os.path.realpath(args.data) == os.path.realpath(DEFAULT_DATA)
    for doc in args.docs or (DOCS if own_data else [path("README.md")]):
        with open(doc, encoding="utf-8") as f:
            text = f.read()
        if START not in text or END not in text:
            sys.exit(f"{doc} has no {START} ... {END} markers")
        out[doc] = nr.splice(text, block, START, END)
    for name, text in out.items():
        with open(name, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(block)
    return 0


def count(text):
    """An argparse type: a whole number, zero or more."""
    n = int(text)
    if n < 0:
        raise ValueError(text)
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score a model's predictions against the frozen ratings")
    s.add_argument("--predictions", nargs="+", required=True, help="CSV(s) of label_uid, p_correct; several = median")
    s.add_argument("--split", nargs="+",
                   help="the split.csv of every model in --predictions, one each and in order: stop if one was fitted "
                        "on a benchmark label, block face or panorama, or cannot be checked")
    s.add_argument("--allow-overlap", action="store_true", help="report anyway, with a warning in the report")
    s.add_argument("--agree-at", type=float, help="the p_correct at which the model would vote Agree in production")
    s.add_argument("--compare", nargs="+", help="another model's CSV(s), for a paired AUC difference; not leak-checked")
    s.add_argument("--truth", choices=TRUTH_COLUMNS, default="current",
                   help="the ratings under the current rule, or as first given")
    s.add_argument("--data", default=DEFAULT_DATA)
    s.add_argument("--n-boot", type=count, default=1000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-json")
    s.set_defaults(func=cmd_score)
    z = sub.add_parser("freeze", help="after correcting a rating in truth.csv: redo the pins, reference and docs")
    z.add_argument("--data", default=DEFAULT_DATA)
    z.add_argument("--docs", nargs="+", help="documents whose quoted results are rewritten (default: the data "
                   "README and, for the repository's own data, the study document)")
    z.add_argument("--split", nargs="+", help="the reference models' split.csv files, to redo their leak check")
    z.set_defaults(func=cmd_freeze)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
