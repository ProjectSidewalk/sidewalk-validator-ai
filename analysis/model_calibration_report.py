"""Calibration report for the five served (round-3) validators, one section per label type.

Reads only committed files: the maps' own ``calibration_report.json`` as published on Hugging Face
(``cards/sources/``, written by ``publish_cards.py fetch``) and two tables of the retrain report
(``calibration.csv`` and ``gate_per_city.csv`` in ``docs/retrain-2026-10/``). Nothing is refitted or scored here.

    python analysis/model_calibration_report.py          # writes docs/model-calibration-2026-12.md and its figures
"""
import argparse
import csv
import os
import sys
from statistics import NormalDist

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import hf_cards  # noqa: E402
import publish_cards as pc  # noqa: E402
import publish_to_hf as pub  # noqa: E402

NAME = "model-calibration-2026-12"
VERDICTS = (("correct", "Agree"), ("incorrect", "Disagree"))
MIN_BIN = 30
"""Bins with fewer labels are printed but not counted as evidence for or against the map."""


HELDOUT = ("agree_heldout_precision", "agree_heldout_precision_city_own")
"""Gated Agree precision on the held-out deployments: under the pooled prior, and under each deployment's own mix."""


def bins(report, verdict):
    """One verdict's reliability table: published bins plus ``gap`` (map minus observed) and ``counted``."""
    df = pd.DataFrame(report["eval"][verdict]["reliability"])
    df["gap"] = df.predicted - df.observed
    df["counted"] = df.n >= MIN_BIN
    df["within"] = df.gap.abs() <= 1.96 * df.se
    return df


def mean_gap(df):
    """Map minus observed, averaged over all bins by weight: negative means the map promises too little."""
    return float((df.gap * df.weight).sum() / df.weight.sum())


def misses(df, n_looks=1, inflate=1.0):
    """How many bins lie outside a two-sided 5% limit shared by ``n_looks`` looks (Bonferroni), with every variance
    multiplied by ``inflate``. A bin whose standard error is zero is left out: no limit can be put on it.

    >>> df = pd.DataFrame({"gap": [-0.05, -0.05, -0.2], "se": [0.01, 0.02, 0.0]})
    >>> misses(df), misses(df, n_looks=36), misses(df, inflate=2)
    (2, 1, 1)
    """
    some = df[df.se > 0]
    limit = NormalDist().inv_cdf(1 - 0.025 / n_looks)
    return int((some.gap.abs() > limit * some.se * inflate ** 0.5).sum())


def deployment_table(types, rows):
    """Per type: the lowest and highest gated Agree precision over the listed deployments, none of them named."""
    lines = ["| type | deployments | listed | lowest | highest | below the gate |", "|---|---|---:|---:|---:|---|"]

    def cell(r):
        return f"{float(r['precision_pooled']):.3f} / {float(r['precision_city_own']):.3f} (n = {r['gated']})"
    for t in types:
        for split, name in (("test", "trained on"), ("test_heldout", "held out")):
            part = sorted((r for r in rows if (r["label_type"], r["split"]) == (t, split)),
                          key=lambda r: float(r["precision_pooled"]))
            low = [cell(r) for r in part if float(r["precision_pooled"]) < hf_cards.GATE]
            lines.append(f"| {t} | {name} | {len(part)} | {cell(part[0])} | {cell(part[-1])} | {'; '.join(low) or 'none'} |")
    return lines


def _num(x, spec=".3f"):
    return "—" if x is None or x == "" or pd.isna(float(x)) else format(float(x), spec)


def summary_table(types, reports, maps, unseen):
    lines = ["| type | verdict | labels | right (prior-weighted) | ECE | votes from confidence | coverage at the gate | "
             "right at the gate | same, held-out deployments |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t in types:
        gates = hf_cards.gate_thresholds(maps[t])
        for v, vote in VERDICTS:
            e = reports[t]["eval"][v]
            u = unseen[t]
            held = (" / ".join(_num(u[k]) for k in HELDOUT) + f" (n = {u['agree_heldout_n']})" if v == "correct" else "—")
            gate = "never" if gates[v] is None else f"{gates[v]:g}"
            lines.append(f"| {t} | {vote} | {e['n']:,} | {_num(e['precision'])} | {_num(e['ece'])} | {gate} | "
                         f"{_num(e['gate_coverage'])} | {_num(e['gate_precision'])}"
                         f"{' (n = %s)' % format(e['gate_n'], ',') if e['gate_n'] else ''} | {held} |")
    return lines


def reading(df, vote):
    """The generated sentence under a verdict's table."""
    big = df[df.counted]
    g = mean_gap(df)
    side = "less" if g < 0 else "more"
    return (f"{vote}: {int(big.within.sum())} of the {len(big)} bins with at least {MIN_BIN} labels are within 1.96 "
            f"standard errors. On average the map promises {abs(g):.3f} {side} than was observed.")


def type_section(t, report):
    out = [f"## {t}", "", f"![Observed precision and map value by confidence bin, {t}]({NAME}/{t.lower()}.png)", "",
           f"Fitted on {report['n_fit']:,} `{report['fit_split']}` labels, checked on {report['n_eval']:,} "
           f"`{report['eval_split']}` labels, both weighted to {report['prior_deploy']['incorrect']:.1%} incorrect.", ""]
    for v, vote in VERDICTS:
        df = bins(report, v)
        out += [f"**{vote}** (`{v}` verdicts)", "",
                "| confidence | labels | map says | observed | map − observed | 1.96 SE | within |",
                "|---|---:|---:|---:|---:|---:|---|"]
        for r in df.itertuples():
            verdict = ("yes" if r.within else "**no**") if r.counted else "too few"
            out.append(f"| {r.bin_lo:g}–{r.bin_hi:g} | {r.n:,} | {r.predicted:.3f} | {r.observed:.3f} | {r.gap:+.3f} | "
                       f"{1.96 * r.se:.3f} | {verdict} |")
        out += ["", reading(df, vote), ""]
    return out


def load():
    src = os.path.join(pc.CARDS, "sources")
    reports = {t: pc._read(src, t.lower(), "calibration_report.json") for t in pub.LABEL_TYPES}
    maps = {t: pc._read(src, t.lower(), "confidence_precision_map.json") for t in pub.LABEL_TYPES}
    with open(os.path.join(REPO, "docs", "retrain-2026-10", "calibration.csv"), newline="") as f:
        unseen = {r["label_type"]: r for r in csv.DictReader(f)}
    with open(os.path.join(REPO, "docs", "retrain-2026-10", "gate_per_city.csv"), newline="") as f:
        places = [r for r in csv.DictReader(f) if r["prior"] == "file"]
    return reports, maps, unseen, places


def report_text():
    """The whole page, from committed files."""
    reports, maps, unseen, places = load()
    models = pc._read(pc.CARDS, "sources", "models.json")
    types = pub.LABEL_TYPES
    all_bins = [bins(reports[t], v) for t in types for v, _ in VERDICTS]
    big = pd.concat([b[b.counted] for b in all_bins])
    small = pd.concat([b[~b.counted & (b.n > 0)] for b in all_bins])
    missed, inside = big[~big.within], big[big.within]
    no_se = missed[missed.se == 0]
    n = len(big)
    limit = NormalDist().inv_cdf(1 - 0.025 / n)
    low_types = [t for t in types if min(float(unseen[t][k]) for k in HELDOUT) < hf_cards.GATE]
    below = [r for r in places if float(r["precision_pooled"]) < hf_cards.GATE]
    low_held = [r for r in below if r["split"] == "test_heldout"]
    low_trained = [r for r in below if r["split"] == "test"]
    surface = sorted(float(r["precision_pooled"]) for r in places
                     if r["split"] == "test_heldout" and r["label_type"] == "SurfaceProblem")
    lines = [
        "# Calibration of the served validators, per label type (December 2026)", "",
        "Generated by `python analysis/model_calibration_report.py` from committed files; do not edit by hand.", "",
        "**Question.** Each validator's softmax confidence is turned into an estimated chance of being right by its "
        "published map (`confidence_precision_map.json`). Project Sidewalk casts a vote only when that estimate is at least "
        f"{hf_cards.GATE}. Can the estimate be believed?", "",
        "**Short answer.**", "",
        f"- **Where the models were trained, the map is cautious rather than exact.** Of the {n} confidence bins with at least "
        f"{MIN_BIN} labels, the map promises less than was observed in {int((big.gap < 0).sum())}. The gap is larger than 1.96 "
        f"standard errors in {len(missed)}, and the map promises too much in {int((missed.gap > 0).sum()) or 'none'} of those "
        f"(at most {max(big.gap.max(), 0):.3f} too much in any bin of this size). Part of "
        "this is by design: stretches of the curve with few labels are served at the low end of their interval "
        "([`calibration-2026-10.md`](calibration-2026-10.md#method)).",
        f"- **The other {len(inside)} bins are not proof of a match.** Their median size is {inside.n.median():.0f} labels, and "
        f"{int((inside.gap < 0).sum())} of them also promise too little. Of the {len(small)} bins with fewer than {MIN_BIN} "
        f"labels, the map promises too much in {int((small.gap > 0).sum())}; they are too small to judge.",
        f"- **The caution survives stricter counting; the figure {len(missed)} does not.** Allowing for {n} looks and for labels "
        "that share a deployment leaves fewer clear gaps (next section).",
        f"- **Not a floor everywhere.** On the deployments trained on, {len(low_trained)} listed deployment falls below "
        f"{hf_cards.GATE}: " + "; ".join(f"{r['label_type']}, {float(r['precision_pooled']):.3f} on {r['gated']} votes"
                                         for r in low_trained)
        + f". On the held-out ones, the gated Agree votes of {', '.join(low_types) or 'no type'} fall below it with all three "
        f"pooled, and range from {surface[0]:.2f} to {surface[-1]:.2f} between deployments. {len(low_held)} of the "
        f"{sum(r['split'] == 'test_heldout' for r in places)} held-out type and deployment pairs fall below it, some on a "
        "handful of votes ([by deployment](#by-deployment)).",
        "- **Disagree never votes.** Every Disagree map is capped below the gate, so its calibration matters only for "
        "ranking.", "",
        "## What was measured, and what was not", "",
        "- **Models:** the round-3 validators, Hugging Face revisions "
        + ", ".join(f"{t} `{models[t]['revision'][:7]}`" for t in types) + ". The older models' maps against production "
        "votes are in [`calibration-2026-10.md`](calibration-2026-10.md).",
        "- **Labels:** each map is fitted on the model's `val` split and checked on its `test` split. Both come from the "
        "deployments the model was trained on, with no panorama shared between splits. Truth is human votes, not a field "
        "check. `val` also chose the checkpoint, so a map can be slightly optimistic.",
        "- **Weights:** rows are weighted from the training class mix to the class shares counted before downsampling. That "
        "count put the incorrect share too high for NoCurbRamp, Obstacle and SurfaceProblem "
        "([`deployment-prior-2026-11.md`](deployment-prior-2026-11.md)), and these maps have not been refitted since.",
        "- **Errors:** the standard errors are the published per-bin ones. They treat labels as independent, so they are "
        "too small when labels share a place ([below](#how-sure-are-the-gaps)).",
        "- **Not measured here:** one map per deployment, imagery other than Google Street View, or the served models' "
        "votes in production ([`deployment-gate-2026-11.md`](deployment-gate-2026-11.md) covers the last).", "",
        "## All types", "", *summary_table(types, reports, maps, unseen), "",
        "*Coverage* is the prior-weighted share of that verdict that would vote. *ECE* is the published expected calibration "
        "error on `test`. The held-out column gives two figures: weighted to the same prior, and to each deployment's own class "
        "mix ([`retrain-2026-10.md`](retrain-2026-10.md#calibration-at-the-092-gate)).", ""]
    lines += [
        "## How sure are the gaps", "",
        f"The count of {len(missed)} takes each bin alone and every label as independent. The published files do not say which "
        "deployment a label came from, so the errors cannot be clustered here. The table shows what is left if clustering "
        f"multiplied every variance by 2, 3 or 5, and if the 5% error rate is shared over all {n} bins (Bonferroni, "
        f"{limit:.2f} standard errors). It leaves out {len(no_se)} of the {len(missed)}, a bin in which every one of "
        f"{', '.join(str(x) for x in no_se.n)} labels was right, because its standard error is zero.", "",
        "| variance multiplied by | gaps over 1.96 SE | gaps over the shared limit |", "|---:|---:|---:|",
        *(f"| {k} | {misses(big, inflate=k)} | {misses(big, n_looks=n, inflate=k)} |" for k in (1, 2, 3, 5)), "",
        "## By deployment", "",
        "Precision of the gated Agree votes, lowest and highest deployment. Each cell gives the figure weighted to the "
        "pooled prior, then to the deployment's own class mix, and the number of votes. *Listed* counts the rows of the "
        "retrain report's [`gate_per_city.csv`](retrain-2026-10/gate_per_city.csv); the trained-on rows are the "
        "deployments with enough labels to list, plus one pooled row.", "",
        *deployment_table(types, places), ""]
    for t in types:
        lines += type_section(t, reports[t])
    return "\n".join(lines).rstrip() + "\n"


def figures(out_dir):
    from calibration._plots import plot_reliability
    reports = load()[0]
    os.makedirs(out_dir, exist_ok=True)
    for t in pub.LABEL_TYPES:
        plot_reliability([(f"{t}, {vote}", bins(reports[t], v)) for v, vote in VERDICTS],
                         os.path.join(out_dir, f"{t.lower()}.png"), observed_label="observed on test",
                         new_label="published map")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--docs", default=os.path.join(REPO, "docs"))
    args = p.parse_args(argv)
    with open(os.path.join(args.docs, f"{NAME}.md"), "w", encoding="utf-8") as f:
        f.write(report_text())
    figures(os.path.join(args.docs, NAME))


if __name__ == "__main__":
    main()
