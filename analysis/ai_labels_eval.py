"""How well does the round-3 CurbRamp validator score AI-placed (RampNet) curb ramps?

Production never sends AI-authored labels to the AI validator (SidewalkWebpage's ``LabelTable.getLabelsToValidateWithAi``
filters out the ``Ai`` role), so the validator has never been measured on them. Three deployments hold RampNet
curb-ramp labels (``sidewalk-auto-labeler``), and humans have validated a few thousand of them. This script scores the
retrained CurbRamp validator on every AI-placed CurbRamp label with at least one human Agree/Disagree vote, against the
human majority, with no new ground truth (Jon, 2026-10-27: use the existing votes only). Results in
``docs/ai-labels-2026-10.md``.

Stages (subcommands)::

    # 1. Mac: the label set from fresh rawLabels pulls (<rawlabels>/<city_id>.csv), the pano list to stage, provenance
    python analysis/ai_labels_eval.py select --rawlabels RUN/rawlabels --round3-split round3/CurbRamp/split.csv \\
        --out RUN
    # 2. klone: stage the panos (analysis/ai_labels_stage.slurm), then cut the crops exactly as data_generation.py
    #    does, from the staged store copy (analysis/ai_labels_gen.slurm runs crops + score)
    python analysis/ai_labels_eval.py crops --labels RUN/labels.csv --pano-store STAGE --out RUN
    # 3. klone: score the crops with the round-3 checkpoint (evaluate.run_inference)
    python analysis/ai_labels_eval.py score --manifest RUN/manifest.csv --checkpoint retrain-2026-10/CurbRamp/dinov2/checkpoint-4340 \\
        --out RUN/predictions.csv
    # (issue #79) the with/without ablation on the labels a data_generation.py run held out: select --holdout
    #    <out>/CurbRamp/ai_label_holdout.csv, crops once, score once per checkpoint (--out predictions_<arm>.csv), then
    python analysis/ai_labels_eval.py ablation --run RUN --pred-a RUN/predictions_with.csv \\
        --pred-b RUN/predictions_without.csv --out RUN/ablation
    # 4. Mac: the tables and figures
    python analysis/ai_labels_eval.py report --run RUN --map round3/CurbRamp/calibration/curbramp.json \\
        --map-uncapped round3/CurbRamp/calibration/uncapped/curbramp.json --round3 round3/CurbRamp \\
        --out docs/ai-labels-2026-10

**Reference.** Per label, the majority of human Agree vs Disagree votes (``validator_type == "Human"`` only, as
``data_generation.human_vote_counts`` counts; Unsure ignored; ties dropped). Almost every validated label has exactly one
vote, so the reference is one person's opinion, and the labels reached that person through the validation queue, not
at random (selection bias; ``docs/ai-labels-2026-10.md`` states both). ``EXPERTS`` (``"<role>=<user_id>,..."``, the
``analysis/analyze.py`` form, never written into the repo) adds an expert-only reference (``data_generation.expert_verdict``).

**Geometry.** AI labels were placed on the rig-frame image, so they are rendered WITHOUT the tilt correction, exactly
as ``data_generation.py`` renders ``author == ai`` rows and as sidewalk-ai-api renders ``coord_frame == "rig"``. That
holds for every provider, so the non-GSV rows that ``data_generation.valid_geometry`` drops (their *level-frame* pose
convention is unhandled) are rendered here on purpose: no pose is needed for a rig-frame point. Human-placed labels in
these deployments (few) get the tilt correction only on GSV; on other providers they are rendered untilted and flagged
``pose_unhandled``.

**Confidence tier.** The RampNet confidence of a label is not stored on the server and the run files are not on
this machine, so the tier is derived from the campaign that submitted it (``CAMPAIGNS``: each deployment's
``send_to_ps.py`` submission records give the date and threshold of every campaign). ``core`` = the 0.55 operating
point, ``band`` = the 0.30-0.55 band shipped after sidewalk-auto-labeler#20, ``mixed`` = a re-submission at 0.30.

**Leakage.** The round-3 retrain selected with ``--include-ai-labels`` (its ``generation_run.json``), so some Vancouver
AI labels were in its train and val splits. ``select`` joins the round-3 ``split.csv`` and the report's headline
excludes train and val rows (``clean``); the test rows and the never-selected rows are unseen.

Pure helpers (vote parsing, tiers, gate metrics) need only numpy/pandas and are unit-tested in
tests/test_ai_labels_eval.py; ``crops`` and ``score`` need the training environment (environment.yml) and a GPU.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import crop_pose  # noqa: E402
import data_generation as dg  # noqa: E402
from ai_label_holdout import CAMPAIGNS, TIERS, load_holdout, tier_of  # noqa: E402,F401

LABEL_TYPE = "CurbRamp"
GATE = 0.92
DEFAULT_CITIES = ("vancouver-wa", "richmond-va", "laurens-ia")
SEED = 20261027

# The campaign table and tier rule moved to ai_label_holdout.py (data_generation imports them there, and cannot
# import this script, which imports data_generation); re-exported here under the same names.

LABEL_COLUMNS = [
    "label_uid", "city", "label_id", "pano_id", "author", "pano_source", "time_created", "tier", "human_agree",
    "human_disagree", "human_unsure", "n_votes", "label_class", "expert_agree", "expert_disagree", "expert_class",
    "round3_split", "clean", "severity", "tags", "pano_x", "pano_y", "pano_width", "pano_height", "camera_pitch",
    "camera_roll",
]


# ---------------------------------------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vote_counts(validations_json, experts=frozenset()):
    """``(agree, disagree, unsure, expert_agree, expert_disagree)`` over human votes only.

    Votes without ``validator_type == "Human"`` (the AI validator's own) are ignored, as in
    :func:`data_generation.human_vote_counts`; Unsure is counted separately.

    >>> v = '[{"user_id":"e","validation":"Agree","validator_type":"Human"},' \\
    ...     ' {"user_id":"x","validation":"Unsure","validator_type":"Human"},' \\
    ...     ' {"user_id":"ai","validation":"Disagree","validator_type":"AI"}]'
    >>> vote_counts(v, {"e"})
    (1, 0, 1, 1, 0)
    >>> vote_counts(float("nan"))
    (0, 0, 0, 0, 0)
    """
    if not isinstance(validations_json, str) or not validations_json:
        return 0, 0, 0, 0, 0
    a = d = u = ea = ed = 0
    for v in json.loads(validations_json):
        if v.get("validator_type") != "Human":
            continue
        vote = v.get("validation")
        expert = str(v.get("user_id")) in experts
        if vote == "Agree":
            a += 1
            ea += expert
        elif vote == "Disagree":
            d += 1
            ed += expert
        elif vote == "Unsure":
            u += 1
    return a, d, u, ea, ed


def majority_class(agree, disagree):
    """``correct`` / ``incorrect`` by the human majority; ``""`` on a tie or no vote.

    >>> majority_class(2, 1), majority_class(0, 1), majority_class(1, 1), majority_class(0, 0)
    ('correct', 'incorrect', '', '')
    """
    if agree > disagree:
        return "correct"
    if disagree > agree:
        return "incorrect"
    return ""


def wilson(k, n, z=1.96):
    """Wilson 95% interval for ``k`` of ``n``: ``(lo, hi)``; ``(nan, nan)`` when ``n`` is 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def served_accuracy(api_map, verdict, confidence):
    """Serve each verdict's confidence through its class map as sidewalk-ai-api does (``api_lookup_many``)."""
    from calibration._isotonic_map import api_lookup_many
    verdict = np.asarray(verdict)
    confidence = np.asarray(confidence, dtype=float)
    out = np.zeros(len(verdict))
    for cls in ("correct", "incorrect"):
        m = verdict == cls
        if m.any():
            out[m] = api_lookup_many(api_map[cls], confidence[m])
    return out


def gate_metrics(true, verdict, served, gate=GATE):
    """What the gate lets through, per verdict class and overall.

    Returns a dict with, for ``agree`` (verdict correct), ``disagree`` (verdict incorrect) and ``all``: ``n`` (verdicts
    of that class), ``n_pass`` (served >= gate), ``coverage`` (n_pass / n), ``precision`` (share of passing verdicts
    that match the human reference, Wilson 95%), and for ``disagree`` also ``catch`` = passing Disagrees / labels the
    humans marked incorrect (the Disagree recall at the gate).

    >>> r = gate_metrics(["correct", "incorrect", "incorrect"], ["correct", "incorrect", "correct"], [0.95, 0.93, 0.5])
    >>> (r["agree"]["n_pass"], r["agree"]["precision"], r["disagree"]["catch"], r["all"]["coverage"])
    (1, 1.0, 0.5, 0.6667)
    >>> (r["disagree"]["raw_precision"], r["disagree"]["raw_recall"])
    (1.0, 0.5)
    """
    true, verdict, served = np.asarray(true), np.asarray(verdict), np.asarray(served, dtype=float)
    passed = served >= gate
    out = {}
    pass_hits = {}
    for name, cls in (("agree", "correct"), ("disagree", "incorrect"), ("all", None)):
        m = np.ones(len(true), bool) if cls is None else verdict == cls
        n, n_pass = int(m.sum()), int((m & passed).sum())
        hits = pass_hits[name] = int((m & passed & (verdict == true)).sum())
        lo, hi = wilson(hits, n_pass)
        out[name] = {"n": n, "n_pass": n_pass, "coverage": round(n_pass / n, 4) if n else float("nan"),
                     "precision": round(hits / n_pass, 4) if n_pass else float("nan"),
                     "precision_lo": round(lo, 4), "precision_hi": round(hi, 4)}
    n_incorrect = int((true == "incorrect").sum())
    raw = verdict == "incorrect"
    raw_hits = int((raw & (true == "incorrect")).sum())
    lo, hi = wilson(raw_hits, int(raw.sum()))
    out["disagree"]["raw_precision"] = round(raw_hits / int(raw.sum()), 4) if raw.any() else float("nan")
    out["disagree"]["raw_precision_lo"], out["disagree"]["raw_precision_hi"] = round(lo, 4), round(hi, 4)
    out["disagree"]["raw_recall"] = round(raw_hits / n_incorrect, 4) if n_incorrect else float("nan")
    out["disagree"]["catch"] = round(pass_hits["disagree"] / n_incorrect, 4) if n_incorrect else float("nan")
    return out


def rank_score(p_correct, p_incorrect):
    """The model's ranking score for "incorrect": the log-odds ``log(p_incorrect) - log(p_correct)``.

    The two softmax columns are float32, so ``p_incorrect`` saturates at exactly 1.0 for the most confident Disagrees
    (44 of 5,053 in the October 2026 run) and ranks them as ties, while ``p_correct`` still has resolution there
    (down to 1e-11); the log-odds keeps the order on both ends. Monotone in ``p_incorrect`` wherever it is not
    saturated, so the AUC changes only through the ties.

    >>> rank_score([0.5, 1e-6, 1e-3], [0.5, 1.0, 1.0]).round(1).tolist()
    [0.0, 13.8, 6.9]
    """
    pc = np.clip(np.asarray(p_correct, dtype=float), 1e-45, 1.0)
    pi = np.clip(np.asarray(p_incorrect, dtype=float), 1e-45, 1.0)
    return np.log(pi) - np.log(pc)


def recall_at_precision_weighted(y, score, weight, level=GATE):
    """``evaluate.recall_at_precision`` with per-row weights: the largest weighted recall at weighted precision >= level.

    Used to restate the human-placed baseline at another prevalence: weight the negatives so that the rejected share
    matches, keep the scores. ``(0.0, None)`` when no threshold reaches ``level``.

    >>> recall_at_precision_weighted([1, 1, 0, 0], [0.9, 0.8, 0.7, 0.6], [1, 1, 1, 1], 0.9)
    (1.0, 0.8)
    >>> recall_at_precision_weighted([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6], [1, 1, 1, 1], 0.9)
    (0.5, 0.9)
    """
    y, score, weight = (np.asarray(a, dtype=float) for a in (y, score, weight))
    order = np.argsort(-score, kind="stable")
    y, score, weight = y[order], score[order], weight[order]
    tp = np.cumsum(weight * y)
    fp = np.cumsum(weight * (1 - y))
    # one operating point per distinct score: the last row of each tied block
    last = np.flatnonzero(np.r_[score[1:] != score[:-1], True])
    prec = tp[last] / (tp[last] + fp[last])
    rec = tp[last] / tp[-1] if tp[-1] else np.zeros(len(last))
    ok = prec >= level
    if not ok.any():
        return 0.0, None
    best = rec[ok].max()
    i = last[ok][rec[ok] == best].min()  # the highest threshold reaching the best recall
    return float(round(best, 4)), float(score[i])


def baseline_at_prevalence(frame, prevalence, level=GATE):
    """The baseline's Disagree-verdict precision and recall at precision >= level, with its negatives reweighted so the
    rejected share is ``prevalence``. The AUC is prevalence-free and is not restated."""
    y = (frame.true == "incorrect").astype(int).values
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    w = np.where(y == 1, 1.0, (1 - prevalence) / prevalence * n_pos / n_neg)
    d = (frame.verdict == "incorrect").values
    tp, fp = float((w * d * y).sum()), float((w * d * (1 - y)).sum())
    rec, _ = recall_at_precision_weighted(y, rank_score(frame.p_correct, frame.p_incorrect), w, level)
    return {"prevalence": prevalence, "disagree_precision": round(tp / (tp + fp), 4) if tp + fp else float("nan"),
            "disagree_recall": round(tp / n_pos, 4) if n_pos else float("nan"), "recall_incorrect_at_p92": rec}


def auc_block(df, n_boot=1000, seed=SEED):
    """AUC(incorrect) of the model's ranking (``rank_score``) against ``true`` with a panorama-resampled 95% interval
    (``retrain_report.cluster_boot``: panoramas drawn with replacement, a one-class draw redrawn up to 20 times, the
    same seed for every slice), plus accuracy and balanced accuracy of the raw verdict. NaN AUC with one class."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from analysis.retrain_report import cluster_boot, ci
    y = (df.true == "incorrect").astype(int).values
    s = rank_score(df.p_correct.values, df.p_incorrect.values)
    verdict = np.where(df.p_incorrect > df.p_correct, "incorrect", "correct")
    out = {"n": int(len(df)), "n_incorrect": int(y.sum()), "n_panos": int(df.pano_id.nunique()),
           "acc": round(float((verdict == df.true.values).mean()), 4) if len(df) else float("nan")}
    if 0 < y.sum() < len(y):
        out["auc"] = round(float(roc_auc_score(y, s)), 4)
        lo, hi = ci(cluster_boot(y, s, df.pano_id.values, n_boot, seed)[:, 0])
        out["auc_lo"], out["auc_hi"] = round(lo, 4), round(hi, 4)
        out["bal_acc"] = round(float(balanced_accuracy_score(y, (verdict == "incorrect").astype(int))), 4)
        # recall of incorrect at precision 0.92, without any map (the model's own ranking)
        from evaluate import recall_at_precision
        r, t = recall_at_precision(y, s, GATE)
        out["recall_incorrect_at_p92"], out["threshold_at_p92"] = round(r, 4), (round(t, 4) if t is not None else None)
    else:
        out.update({"auc": float("nan"), "auc_lo": float("nan"), "auc_hi": float("nan"), "bal_acc": float("nan"),
                    "recall_incorrect_at_p92": float("nan"), "threshold_at_p92": None})
    return out


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def fmt_ci(x, lo, hi, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


# ---------------------------------------------------------------------------------------------------------------------
# select
# ---------------------------------------------------------------------------------------------------------------------

HOLDOUT_EXTRA_COLUMNS = ["holdout", "stratum", "holdout_tier", "class_source"]


def select_labels(rawlabels_dir, cities, experts=frozenset(), round3_split=None, all_ai=False, holdout=None):
    """One row per CurbRamp label with >= 1 human Agree/Disagree vote in ``cities``: AI-authored ones (the study set)
    and human-authored ones (the in-deployment comparison). Returns ``(labels_df, summary)``.

    ``all_ai`` (issue #80) keeps EVERY AI-authored label, voted or not; one with no human reference (no Agree/Disagree
    vote, or a tie) gets ``label_class = ""``. Human-authored rows are unchanged. The summary's ``ai_unvoted`` counts
    labels with no human vote at all (Unsure included, as ``ai_labels_relabel.prior_status``); ``ai_unsure_only``
    those whose only human votes are Unsure.

    ``holdout`` (issue #79), a frame from ``ai_label_holdout.load_holdout``, restricts the AI-authored rows to the
    labels ``data_generation.py`` held out of training, and takes their class from that file: the TRAINING rule's
    class (crowd margin or expert), so the held-out slice is scored against the targets training used, not the
    single-vote majority. Adds ``holdout`` (1 on those rows), ``stratum``, ``holdout_tier`` and ``class_source``.
    Exits if a held-out label is missing from the pulls. The two options are exclusive.
    """
    if all_ai and holdout is not None:
        raise ValueError("all_ai and holdout are exclusive")
    frames, inputs = [], {}
    for city in cities:
        path = os.path.join(rawlabels_dir, f"{city}.csv")
        inputs[city] = {"path": path, "sha256": sha256_file(path)}
        df = pd.read_csv(path, low_memory=False, dtype={"pano_id": str, "label_id": str})
        df["city"] = city
        frames.append(df[df.label_type == LABEL_TYPE])
    df = pd.concat(frames, ignore_index=True)
    counts = df.validations.map(lambda v: vote_counts(v, experts))
    for i, col in enumerate(("human_agree", "human_disagree", "human_unsure", "expert_agree", "expert_disagree")):
        df[col] = [c[i] for c in counts]
    df["n_votes"] = df.human_agree + df.human_disagree
    df["author"] = df.user_id.map(dg.label_author)
    df["label_uid"] = df.city + ":" + df.label_id.astype(str)
    assert df.label_uid.is_unique
    df["label_class"] = [majority_class(a, d) for a, d in zip(df.human_agree, df.human_disagree)]
    df["expert_class"] = df.validations.map(lambda v: dg.expert_verdict(v, experts)) if experts else ""
    df["tier"] = [tier_of(c, t) for c, t in zip(df.city, df.time_created)]
    df.loc[df.author == "human", "tier"] = ""
    df["round3_split"] = ""
    if round3_split:
        s = pd.read_csv(round3_split, dtype=str, usecols=["label_uid", "split"])
        df["round3_split"] = df.label_uid.map(dict(zip(s.label_uid, s.split))).fillna("")
    df["clean"] = (~df.round3_split.isin(["train", "val"])).astype(int)
    df["_voted"] = (df.n_votes > 0) & (df.label_class != "")
    ties = int(((df.n_votes > 0) & (df.label_class == "")).sum())
    is_ai = df.author == "ai"
    columns = list(LABEL_COLUMNS)
    if holdout is not None:
        missing = sorted(set(holdout.label_uid) - set(df.label_uid))
        if missing:
            sys.exit(f"{len(missing)} held-out labels are not CurbRamp rows of the rawLabels pulls of "
                     f"{', '.join(cities)} (first: {missing[:3]}); pull every deployment the holdout covers (--cities)")
        h = holdout.set_index("label_uid")
        in_hold = df.label_uid.isin(h.index)
        df["holdout"] = in_hold.astype(int)
        df.loc[in_hold, "label_class"] = df.loc[in_hold, "label_uid"].map(h.label_class)
        for col, src in (("stratum", "stratum"), ("holdout_tier", "tier"), ("class_source", "class_source")):
            df[col] = df.label_uid.map(h[src]).fillna("") if src in h else ""
        keep = (is_ai & in_hold) | (~is_ai & df._voted)
        columns += HOLDOUT_EXTRA_COLUMNS
    elif all_ai:
        keep = is_ai | df._voted
    else:
        keep = df._voted
    voted = df[keep].copy()
    voted = voted.sort_values(["city", "label_id"], kind="mergesort").reset_index(drop=True)
    for c in columns:
        if c not in voted:
            voted[c] = ""
    summary = {"inputs": inputs, "ties_dropped": ties if not all_ai else 0, "per_city": {}}
    if all_ai:
        summary["ai_ties_kept"] = int((is_ai & (df.n_votes > 0) & ~df._voted).sum())
    for city, g in voted.groupby("city"):
        ai = g[g.author == "ai"]
        summary["per_city"][city] = {
            "ai_labels_total": int((df[df.city == city].author == "ai").sum()),
            "ai_voted": int(ai._voted.sum()), "ai_panos": int(ai.pano_id.nunique()),
            "ai_incorrect": int((ai.label_class == "incorrect").sum()),
            "ai_two_plus_votes": int((ai.n_votes >= 2).sum()),
            "ai_expert_decided": int((ai.expert_class != "").sum()),
            "ai_by_tier": {t: int((ai.tier == t).sum()) for t in TIERS},
            "ai_in_round3": {k: int(v) for k, v in ai.round3_split.value_counts().items() if k},
            "human_labels_total": int((df[df.city == city].author == "human").sum()),
            "human_voted": int((g.author == "human").sum()),
            "pano_source": {k: int(v) for k, v in g.pano_source.value_counts().items()},
        }
        if all_ai:
            # "unvoted" = no human vote of any kind, Unsure included: the definition ai_labels_relabel.prior_status
            # uses, so the select summary and the ranked list's unvoted slice count the same labels
            no_vote = (ai.n_votes == 0) & (ai.human_unsure == 0)
            summary["per_city"][city].update(ai_selected=int(len(ai)), ai_unvoted=int(no_vote.sum()),
                                             ai_unsure_only=int(((ai.n_votes == 0) & ~no_vote).sum()),
                                             ai_ties=int(((ai.n_votes > 0) & ~ai._voted).sum()))
        if holdout is not None:
            summary["per_city"][city]["ai_holdout"] = {cls: int((ai.label_class == cls).sum())
                                                       for cls in ("correct", "incorrect")}
    return voted[columns], summary


def cmd_select(args):
    experts = dg.parse_experts(os.environ.get("EXPERTS"))
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    holdout = load_holdout(args.holdout) if args.holdout else None
    labels, summary = select_labels(args.rawlabels, cities, experts, args.round3_split, all_ai=args.all_ai,
                                    holdout=holdout)
    os.makedirs(args.out, exist_ok=True)
    labels.to_csv(os.path.join(args.out, "labels.csv"), index=False)
    panos = sorted({f"{c}/{p[:2]}/{p}.jpg" for c, p in zip(labels.city, labels.pano_id)})
    with open(os.path.join(args.out, "stage_files.txt"), "w") as f:
        f.write("\n".join(panos) + "\n")
    summary.update({
        "selected_on": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cities": cities,
        "experts_configured": len(experts), "campaigns": CAMPAIGNS, "label_type": LABEL_TYPE,
        "round3_split": {"path": args.round3_split, "sha256": sha256_file(args.round3_split)} if args.round3_split else None,
        "n_labels": int(len(labels)), "n_panos": len(panos), "all_ai": bool(args.all_ai),
        "holdout": ({"path": args.holdout, "sha256": sha256_file(args.holdout), "n": int(len(holdout))}
                    if args.holdout else None),
        "labels_csv_sha256": sha256_file(os.path.join(args.out, "labels.csv")),
    })
    with open(os.path.join(args.out, "selection.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "campaigns"}, indent=2))


# ---------------------------------------------------------------------------------------------------------------------
# crops (GPU) and score (GPU)
# ---------------------------------------------------------------------------------------------------------------------

MANIFEST_COLUMNS = ["label_uid", "city", "label_id", "pano_id", "author", "pano_source", "label_class", "pano_path",
                    "pano_native_w", "pano_native_h", "tilt_applied", "pose_unhandled", "tilt_beta", "depth_m",
                    "crop_half_px", "clipped", "crop_path", "status"]


def _num_or_none(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


# the way out for a folder with failed rows only: a run that tries every label again keeps none of them
RETRY_ALL = "Run without --limit and --cities, to try every label again, or use another --out"


def _recorded_crop_settings(out, settings_path, crops_run_path, has_crops=True):
    """The settings the rows in ``out`` were made with: ``crops_settings.json``, or for a folder finished before that file
    existed its ``crops_run.json``. Exits when neither can be read, or when the first (which may be hand-written) is not
    exact. ``has_crops=False``: the folder has failed rows only, which do not say how to write the first by hand."""
    if os.path.exists(settings_path):
        try:
            with open(settings_path) as f:
                s = json.load(f)
        except ValueError:
            s = None
        if not (isinstance(s, dict) and set(s) == {"fixed_crop_half_px", "level_with_pose", "tilt_beta"}
                and (s["fixed_crop_half_px"] is None or type(s["fixed_crop_half_px"]) is int)
                and type(s["level_with_pose"]) is bool and type(s["tilt_beta"]) in (int, float)):
            sys.exit(f"{settings_path} must hold exactly fixed_crop_half_px (a whole number or null), level_with_pose (true "
                     f"or false) and tilt_beta (a number)")
        return s
    if os.path.exists(crops_run_path):
        try:
            with open(crops_run_path) as f:
                run = json.load(f)
        except ValueError:
            run = None
        if isinstance(run, dict):
            levelled = bool(run.get("level_with_pose"))
            # an older levelled run recorded the --tilt-beta it did not use
            return {"fixed_crop_half_px": run.get("fixed_crop_half_px"), "level_with_pose": levelled,
                    "tilt_beta": 1.0 if levelled else run["tilt_beta"]}
    unread = " (its crops_run.json cannot be read)" if os.path.exists(crops_run_path) else ""
    if not has_crops:
        sys.exit(f"{out} holds failed rows but no record of their settings{unread}. {RETRY_ALL}")
    sys.exit(f"{out} holds crops but no record of how they were cut{unread}. Use another --out, or write crops_settings.json there "
             f"by hand, from the ok rows of its manifest.csv and not from this run's flags: "
             '{"fixed_crop_half_px": N, "level_with_pose": true or false, "tilt_beta": B}. '
             "N is null if the ok rows have a depth_m, else their crop_half_px; level_with_pose is true if human Mapillary "
             "rows have tilt_beta 1.0 and the run was not given --tilt-beta 1.0; B is the rows' tilt_beta; if unsure, use "
             "another --out")


def cmd_crops(args):
    """Cut one crop per label from the staged store copy, exactly as data_generation.py cuts a training crop
    (``read_store_panorama`` -> ``create_perspective_crop`` -> ``save_webp``), resumable on ``manifest.csv``."""
    labels = read_labels(args.labels)
    if args.cities:
        labels = labels[labels.city.isin(args.cities.split(","))]
    if args.limit:
        labels = labels.head(args.limit)
    if args.level_with_pose:
        # rig_to_level_norm reads the label's point as a rig pixel, which every Mapillary click is: a GSV click and
        # most Panoramax ones are stored in the level frame already, so they would be levelled twice
        other = labels[(labels.author == "human") & (labels.pano_source.astype(str).str.lower() != "mapillary")]
        if len(other):
            sys.exit(f"--level-with-pose is for Mapillary labels only; {len(other)} labels are on "
                     f"{sorted(other.pano_source.astype(str).unique())}")
    dg.check_pano_store_marker(args.pano_store)
    present = [c for c in labels.city.unique() if os.path.isdir(os.path.join(args.pano_store, c))]
    missing_cities = sorted(set(labels.city.unique()) - set(present))
    if missing_cities:
        print(f"no pano-store directory for {missing_cities}: their labels are written as no_pano (not counted toward "
              f"the consecutive-missing stop)")
    manifest_path = os.path.join(args.out, "manifest.csv")
    crops_dir = os.path.join(args.out, "crops")
    done, old = set(), None
    if os.path.exists(manifest_path):
        old = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        ok = old[(old.status == "ok") & old.crop_path.map(lambda p: os.path.exists(os.path.join(args.out, p)))]
        sizes = labels.drop_duplicates("label_uid").set_index("label_uid")[["pano_width", "pano_height"]].to_dict("index")
        cut_off = [dg.size_mismatch(r, sizes.get(r["label_uid"], {})) for r in ok.to_dict("records")]
        if any(cut_off):  # cut before #144's check: tried again, and refused while the store file stays as it is
            print(f"redoing {sum(cut_off)} ok crops cut from a store file of another frame ({dg.SIZE_MISMATCH_STATUS})")
        cut_rows, ok = ok[np.array(cut_off, bool)], ok[~np.array(cut_off, bool)]
        done = set(ok.label_uid)
        # panoramas already recorded missing: retried, but not counted toward the consecutive-missing stop (a resume
        # puts all the failed rows back to back), as data_generation.py does
        gone = pd.concat([old[old.status.isin(dg.MISSING_STATUSES)], cut_rows])
        known_missing = set(zip(gone.city, gone.pano_id))
    else:
        known_missing = set()
    todo = labels[~labels.label_uid.isin(done)].sort_values(["city", "pano_id"], kind="mergesort")
    device = dg.resolve_device(args.allow_cpu)
    fixed = args.fixed_crop_half_px
    if fixed is not None and not 0 < fixed <= dg.MAX_FIXED_CROP_HALF_PX:
        sys.exit(f"--fixed-crop-half-px must be 1 to {dg.MAX_FIXED_CROP_HALF_PX}, got {fixed}")
    crops_run_path = os.path.join(args.out, "crops_run.json")
    # what a resume must share with the rows it keeps; written before the first crop, so a stopped run has it too
    settings = {"fixed_crop_half_px": fixed, "level_with_pose": bool(args.level_with_pose),
                "tilt_beta": 1.0 if args.level_with_pose else args.tilt_beta}  # as in the rows
    settings_path = os.path.join(args.out, "crops_settings.json")
    # rows that are retried are dropped; a failed row of a label this run does not try (--limit, --cities) stays
    kept = (pd.DataFrame(columns=MANIFEST_COLUMNS) if old is None else
            old[old.label_uid.isin(done) | ((old.status != "ok") & ~old.label_uid.isin(todo.label_uid))])
    if len(kept):  # failed rows alone count too: this run's crops_run.json will speak for every row
        before = _recorded_crop_settings(args.out, settings_path, crops_run_path, has_crops=bool(done))
        holds, way_out = ("crops cut", "") if done else ("failed rows made", f". {RETRY_ALL}")
        if before["fixed_crop_half_px"] != fixed:
            sys.exit(f"{args.out} holds {holds} with --fixed-crop-half-px {before['fixed_crop_half_px']}; this "
                     f"run asks for {fixed}{way_out}")
        if before["level_with_pose"] != settings["level_with_pose"]:
            sys.exit(f"{args.out} holds {holds} {'without' if args.level_with_pose else 'with'} --level-with-pose; use "
                     f"another --out for this run{way_out}")
        if before["tilt_beta"] != settings["tilt_beta"]:
            sys.exit(f"{args.out} holds {holds} with --tilt-beta {before['tilt_beta']}; this run asks for "
                     f"{settings['tilt_beta']}{way_out}")
    depth_model = None if fixed is not None else dg.load_depth_model("vitb", device)  # fixed size: no depth
    # nothing below refuses the run, and nothing above has written to --out: a refused folder stays as it was
    os.makedirs(crops_dir, exist_ok=True)

    def start():
        """Make --out the folder of this run: its settings, no crops_run.json (which means a finished run) and a
        manifest of the rows it keeps."""
        with open(settings_path, "w") as f:
            json.dump(settings, f)
        if os.path.exists(crops_run_path):
            os.remove(crops_run_path)
        kept.to_csv(manifest_path, index=False)

    # a finished folder stays as it was until this run has a crop to add or has finished too
    finished = old is not None and os.path.exists(crops_run_path) and len(done) == (old.status == "ok").sum()
    waiting = []  # the rows of this run until then
    if not finished:
        start()
    if old is not None:
        print(f"resuming: {len(done)} crops already ok, {len(old) - len(kept)} rows retried")
    last = (None, None, None)
    # a stage that stopped early must not become a run of no_pano rows: stop after MAX_CONSECUTIVE_MISSING_PANOS
    # panoramas in a row with a status in MISSING_STATUSES, ignoring panoramas known to be missing before this run
    last_counted, consecutive_missing = None, 0
    # and after MAX_CONSECUTIVE_ERRORS labels in a row with an error:* status, as data_generation.py does: a bug that
    # fails every label (issue #114's untyped pano_id) must end the run, not write a crops_run.json and exit 0
    consecutive_errors = 0
    status_counts, refused, unverified, t0 = Counter(), Counter(), 0, time.time()
    with open(manifest_path, "a", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)

        def write(rec):
            nonlocal finished
            waiting.append(rec)
            if finished and rec["status"] == "ok":
                start()
                finished = False
            if not finished:
                w.writerows(waiting)
                f.flush()
                waiting.clear()
        for i, (_, row) in enumerate(todo.iterrows(), 1):
            crop_path = f"crops/{row.city}_{row.label_id}.webp"
            human_gsv = row.author == "human" and str(row.pano_source).lower() == "gsv"
            rec = {"label_uid": row.label_uid, "city": row.city, "label_id": row.label_id, "pano_id": row.pano_id,
                   "author": row.author, "pano_source": row.pano_source, "label_class": row.label_class,
                   "pano_path": "", "pano_native_w": "", "pano_native_h": "", "tilt_applied": 0,
                   "pose_unhandled": int(row.author == "human" and not human_gsv), "tilt_beta": args.tilt_beta,
                   "depth_m": "", "crop_half_px": "", "clipped": "", "crop_path": crop_path, "status": ""}
            pose = None
            if args.level_with_pose:
                # the levelled counterfactual (analysis/mapillary_shadow.py): the SfM pose, in the package's sign, levels
                # the view in full (beta 1) around the same rig pixel the label was placed on (crop_pose.rig_to_level_norm)
                pose = crop_pose.pose_for_row(row.to_dict(), args.tilt_beta)
                rec["tilt_beta"] = 1.0
                if pose.camera_pitch is None and pose.camera_roll is None:
                    rec["status"] = "no_pose"
                    write(rec)
                    status_counts[rec["status"]] += 1
                    continue
            try:
                if last[0] != (row.city, row.pano_id):
                    if row.city in missing_cities:
                        read, info = "no_pano", {"pano_path": None}
                    else:
                        read, info = dg.read_store_panorama(args.pano_store, row.city, row.pano_id)
                    last = ((row.city, row.pano_id), read, info)
                pano_bgr, info = last[1], last[2]
                rec.update({k: ("" if v is None else v) for k, v in info.items() if k in rec})
                if isinstance(pano_bgr, str):
                    rec["status"] = pano_bgr
                elif dg.size_mismatch(info, row):
                    rec["status"] = dg.SIZE_MISMATCH_STATUS
                else:
                    pano_rgb = np.ascontiguousarray(pano_bgr[..., ::-1])
                    x_norm, y_norm = float(row.pano_x) / float(row.pano_width), float(row.pano_y) / float(row.pano_height)
                    if pose is not None:
                        x_l, y_l = crop_pose.rig_to_level_norm(x_norm, y_norm, pose.camera_pitch, pose.camera_roll)
                        crop, cinfo = dg.create_perspective_crop(
                            depth_model, pano_rgb, x_l, y_l, camera_pitch=pose.camera_pitch,
                            camera_roll=pose.camera_roll, apply_tilt=True, beta=1.0, device=device,
                            fixed_crop_half_px=fixed)
                    else:
                        crop, cinfo = dg.create_perspective_crop(
                            depth_model, pano_rgb, x_norm, y_norm,
                            camera_pitch=_num_or_none(row.camera_pitch), camera_roll=_num_or_none(row.camera_roll),
                            apply_tilt=human_gsv, beta=args.tilt_beta, device=device, fixed_crop_half_px=fixed)
                    dg.save_webp(crop, os.path.join(args.out, crop_path))
                    rec.update(cinfo)
                    rec["status"] = "ok"
            except Exception as e:  # noqa: BLE001 - one bad label must not end the run; the row says what happened
                if dg.is_fatal(e):
                    raise
                import traceback
                traceback.print_exc()
                rec["status"] = f"error:{type(e).__name__}"
            write(rec)
            status_counts[rec["status"]] += 1
            refused[row.city] += rec["status"] == dg.SIZE_MISMATCH_STATUS
            unverified += rec["status"] == "ok" and dg.size_unverified(last[2], row)
            consecutive_errors = consecutive_errors + 1 if rec["status"].startswith("error:") else 0
            if consecutive_errors >= dg.MAX_CONSECUTIVE_ERRORS:
                sys.exit(f"STOP: {consecutive_errors} labels in a row failed with error:* (last: {rec['status']}); "
                         f"the traceback above says why. The manifest is resumable once the cause is fixed "
                         f"(data_generation.MAX_CONSECUTIVE_ERRORS)")
            if last[0] != last_counted and last[0] not in known_missing and row.city not in missing_cities:
                last_counted = last[0]
                consecutive_missing = consecutive_missing + 1 if rec["status"] in dg.MISSING_STATUSES else 0
                if consecutive_missing >= dg.MAX_CONSECUTIVE_MISSING_PANOS:
                    sys.exit(f"STOP: {consecutive_missing} panoramas in a row missing or unusable (last: "
                             f"{rec['status']}) in {args.pano_store}; is the stage complete, and are its files whole "
                             f"panoramas? (data_generation.MAX_CONSECUTIVE_MISSING_PANOS)")
            if rec["status"] == "ok":  # a panorama is judged by its first label; another of its labels may fit
                consecutive_missing = 0
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)} {rec['label_uid']} {rec['status']}; {el / i:.2f} s/label, "
                      f"~{el / i * (len(todo) - i) / 60:.0f} min left", flush=True)
        # a run shorter than MAX_CONSECUTIVE_ERRORS (--limit 20, a small resume) never trips the stop above
        if status_counts and all(s.startswith("error:") for s in status_counts):
            sys.exit(f"STOP: every label this run failed ({dict(status_counts)}); the traceback above says why. "
                     f"{'The folder is as it was' if finished else 'No crops_run.json written'}; the manifest is resumable once the cause is fixed")
        if finished:
            start()
            w.writerows(waiting)
    run = {"labels": args.labels, "labels_sha256": sha256_file(args.labels), "pano_store": os.path.abspath(args.pano_store),
           "pano_store_marker": open(os.path.join(args.pano_store, dg.PANO_STORE_MARKER)).readline().strip(),
           "tilt_beta": settings["tilt_beta"], "level_with_pose": settings["level_with_pose"], "depth_encoder": None if fixed is not None else "vitb",
           "fixed_crop_half_px": fixed, "renderer": "torch" if device else "numpy",
           "package_source": dg.package_source(), "status_counts_this_run": dict(status_counts),
           "size_unverified_this_run": unverified,
           "status_counts": pd.read_csv(manifest_path, dtype=str, keep_default_na=False).status.value_counts().to_dict(),
           "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(crops_run_path, "w") as f:
        json.dump(run, f, indent=2)
    print(dg.size_report(refused, unverified))
    print(json.dumps(run, indent=2))


def cmd_score(args):
    """``evaluate.run_inference`` on every ok crop of the manifest with one checkpoint -> predictions.csv."""
    import evaluate
    m = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    m = m[m.status == "ok"].copy()
    m["crop_path"] = [os.path.join(os.path.dirname(os.path.abspath(args.manifest)), p) for p in m.crop_path]
    m["split"] = "test"
    pred = evaluate.run_inference(m, args.checkpoint, args.revision)
    pred.to_csv(args.out, index=False)
    weights = os.path.join(args.checkpoint, "model.safetensors")
    prov = {"checkpoint": os.path.abspath(args.checkpoint), "revision": args.revision,
            "model_sha256": sha256_file(weights) if os.path.exists(weights) else None,
            "manifest_sha256": sha256_file(args.manifest), "n": int(len(pred)),
            "scored": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(os.path.splitext(args.out)[0] + "_provenance.json", "w") as f:
        json.dump(prov, f, indent=2)
    print(json.dumps(prov, indent=2))


# ---------------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------------

TEXT_COLS = ("tier", "expert_class", "round3_split", "severity", "tags", "pano_source", "time_created", "label_class",
             "stratum", "holdout_tier", "class_source")


def read_labels(path):
    """``labels.csv`` as ``select`` wrote it. The text columns that are empty for some rows (``expert_class`` for labels no
    expert voted on, ``tier`` for human-placed labels, ...) come back as the empty string, never NaN, so a ``!= ""`` test
    means what it says.

    >>> import io
    >>> read_labels(io.StringIO("label_uid,label_id,expert_class,tier\\nx:1,1,,core\\nx:2,2,correct,")).expert_class.tolist()
    ['', 'correct']

    ``pano_id`` is always a string: Mapillary ids are all digits, and pandas would otherwise read them as numbers
    (issue #114).

    >>> read_labels(io.StringIO("label_uid,label_id,pano_id\\nx:1,1,1792391791667719")).pano_id.tolist()
    ['1792391791667719']
    """
    df = pd.read_csv(path, dtype={"label_id": str, **dg.PANO_ID_DTYPE}, low_memory=False)
    for c in TEXT_COLS:
        if c in df:
            df[c] = df[c].astype(object).fillna("").astype(str)
    return df


def load_run(run_dir, predictions=None):
    """labels.csv + manifest.csv + one predictions file (default ``<run_dir>/predictions.csv``) as one frame with
    ``true``, ``verdict``, ``confidence`` and ``scored``."""
    labels = read_labels(os.path.join(run_dir, "labels.csv"))
    manifest = pd.read_csv(os.path.join(run_dir, "manifest.csv"), dtype=str, keep_default_na=False)
    pred = pd.read_csv(predictions or os.path.join(run_dir, "predictions.csv"))
    df = labels.merge(manifest[["label_uid", "status", "depth_m", "crop_half_px", "tilt_applied", "pose_unhandled"]],
                      on="label_uid", how="left", validate="one_to_one")
    df = df.merge(pred[["label_uid", "p_correct", "p_incorrect"]], on="label_uid", how="left", validate="one_to_one")
    df["true"] = df.label_class
    df["verdict"] = np.where(df.p_incorrect > df.p_correct, "incorrect", "correct")
    df["confidence"] = np.maximum(df.p_correct, df.p_incorrect)
    df["scored"] = df.p_correct.notna()
    return df


def load_round3(round3_dir):
    """Round-3 human-placed CurbRamp test rows scored by the same checkpoint: the baseline."""
    pred = pd.read_csv(os.path.join(round3_dir, "predictions.csv"))
    split = pd.read_csv(os.path.join(round3_dir, "split.csv"), dtype=str, usecols=["label_uid", "city", "pano_id", "author"])
    df = pred.merge(split, on="label_uid", validate="one_to_one")
    df = df[(df.split == "test") & (df.author == "human")].copy()
    df["verdict"] = np.where(df.p_incorrect > df.p_correct, "incorrect", "correct")
    df["confidence"] = np.maximum(df.p_correct, df.p_incorrect)
    return df


def table(rows, cols):
    head = "| " + " | ".join(c for c, _ in cols) + " |"
    sep = "|" + "|".join("---:" if c not in ("slice", "city", "tier", "reference") else "---" for c, _ in cols) + "|"
    body = ["| " + " | ".join(str(f(r)) for _, f in cols) + " |" for r in rows]
    return "\n".join([head, sep] + body)


def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    if not os.path.exists(os.path.join(args.run, "crops_run.json")):
        sys.exit(f"{args.run} has no crops_run.json: its crops run did not finish; run crops again with the same --out")
    df = load_run(args.run)
    if df.status.isna().any():
        sys.exit(f"{args.run}: {int(df.status.isna().sum())} label(s) of labels.csv have no row in manifest.csv (crops "
                 f"ran with --limit or --cities?); run crops on all of them, with the same --out")
    n_unreferenced = int((df.true == "").sum())
    df = df[df.true != ""]  # an --all-ai run's unvoted labels have no human reference to score against
    api_map = json.load(open(args.map))
    api_map_unc = json.load(open(args.map_uncapped)) if args.map_uncapped else None
    r3 = load_round3(args.round3) if args.round3 else None
    os.makedirs(args.out, exist_ok=True)
    sel = json.load(open(os.path.join(args.run, "selection.json")))
    ai = df[df.author == "ai"]
    scored = ai[ai.scored]
    clean = scored[scored.clean == 1]
    L = [f"<!-- generated by analysis/ai_labels_eval.py report on {datetime.now(timezone.utc).date()} -->", ""]

    # 1. population
    L += ["### Population", "",
          "| city | provider | AI CurbRamp labels | human-voted | panos | Disagree majority | ≥ 2 votes | expert-decided | core / band / mixed | in round-3 train / val / test | cropped | not scored |",
          "|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|"]
    for city, g in ai.groupby("city"):
        s = sel["per_city"][city]
        r3c = s["ai_in_round3"]
        L.append(f"| {city} | {'/'.join(s['pano_source'])} | {s['ai_labels_total']:,} | {s['ai_voted']:,} | {s['ai_panos']:,} | "
                 f"{s['ai_incorrect']} ({s['ai_incorrect'] / s['ai_voted']:.1%}) | {s['ai_two_plus_votes']} | {s['ai_expert_decided']:,} | "
                 f"{s['ai_by_tier']['core']} / {s['ai_by_tier']['band']} / {s['ai_by_tier']['mixed']} | "
                 f"{r3c.get('train', 0)} / {r3c.get('val', 0)} / {r3c.get('test', 0)} | {int(g.scored.sum()):,} | "
                 f"{int((~g.scored).sum())} |")
    L.append("")
    not_scored = ai[~ai.scored].status.value_counts().to_dict()
    L.append(f"Not scored (no crop): {not_scored or 'none'}. Ties (equal Agree and Disagree) dropped: {sel['ties_dropped']}."
             + (f" Labels with no human reference left out of every table: {n_unreferenced:,}." if n_unreferenced else ""))
    L.append("")

    # 1b. who decided the reference, and where the lead-rejected labels went (the round-3 selection took them)
    L += ["### Reference accounts (all voted AI labels)", "",
          "| city | lead votes / all votes | lead-decided | rejected by leads | other-decided | rejected by others | "
          "lead rejections in round-3 train / val / test |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for city, g in ai.groupby("city"):
        lead = g[g.expert_class != ""]
        other = g[g.expert_class == ""]
        lv = int((g.expert_agree + g.expert_disagree).sum())
        hv = int((g.human_agree + g.human_disagree).sum())
        lr = lead[lead.label_class == "incorrect"]
        in_r3 = " / ".join(str(int((lr.round3_split == sp).sum())) for sp in ("train", "val", "test"))
        L.append(f"| {city} | {lv:,} / {hv:,} ({lv / hv:.0%}) | {len(lead):,} | {len(lr)} ({len(lr) / max(len(lead), 1):.1%}) | "
                 f"{len(other):,} | {int((other.label_class == 'incorrect').sum())} "
                 f"({(other.label_class == 'incorrect').mean() if len(other) else float('nan'):.1%}) | {in_r3} |")
    L.append("")

    # 2. headline
    def rows_for(frame, name):
        out = []
        for city, g in [("all three", frame)] + list(frame.groupby("city")):
            b = auc_block(g, args.n_boot)
            b["slice"] = f"{name}, {city}"
            out.append(b)
        return out

    head_rows = rows_for(clean, "unseen") + rows_for(scored, "all scored")
    cols = [("slice", lambda r: r["slice"]), ("n", lambda r: f"{r['n']:,}"), ("incorrect", lambda r: r["n_incorrect"]),
            ("panos", lambda r: f"{r['n_panos']:,}"), ("AUC(incorrect) [95% pano CI]", lambda r: fmt_ci(r["auc"], r["auc_lo"], r["auc_hi"])),
            ("acc", lambda r: fmt(r["acc"])), ("bal. acc", lambda r: fmt(r["bal_acc"])),
            ("recall(incorrect) @ P ≥ 0.92", lambda r: fmt(r["recall_incorrect_at_p92"]))]
    L += ["### Headline: the round-3 CurbRamp validator on AI-placed curb ramps", "", table(head_rows, cols), ""]
    if "holdout" in df.columns:
        L += ["AI-placed rows are the labels `data_generation.py` held out of training (`ai_label_holdout.csv`, issue "
              "#79); their reference is the training rule's class from that file, not the single-vote majority.", ""]
    if r3 is not None:
        b = auc_block(r3, args.n_boot)
        b["slice"] = "baseline: human-placed, round-3 test split (all training deployments)"
        L += ["Baseline, same checkpoint, same metrics:", "", table([b], cols), ""]
        # the baseline has ~46% rejected labels; the AI labels 2-9%. Precision and recall-at-precision depend on that
        # share, so restate the baseline with its negatives reweighted to each AI slice's prevalence.
        prev = [("unseen, all three", (clean.true == "incorrect").mean())] + \
               [(f"unseen, {c}", (g.true == "incorrect").mean()) for c, g in clean.groupby("city")]
        prows = []
        for name, pv in [("baseline as is", (r3.true == "incorrect").mean())] + prev:
            r = baseline_at_prevalence(r3, float(pv))
            r["slice"] = f"baseline reweighted to {name}" if name != "baseline as is" else name
            prows.append(r)
        pcols = [("slice", lambda r: r["slice"]), ("rejected share", lambda r: f"{r['prevalence']:.1%}"),
                 ("Disagree precision, ungated", lambda r: fmt(r["disagree_precision"])),
                 ("Disagree recall, ungated", lambda r: fmt(r["disagree_recall"])),
                 ("recall(incorrect) @ P ≥ 0.92", lambda r: fmt(r["recall_incorrect_at_p92"]))]
        L += ["Baseline at matched prevalence (negatives reweighted so the rejected share matches the AI slice; the AUC "
              "does not depend on it):", "", table(prows, pcols), ""]

    # 3. gate
    def gate_rows(frame, name, m, mu):
        served = served_accuracy(m, frame.verdict, frame.confidence)
        g = gate_metrics(frame.true, frame.verdict, served)
        row = {"slice": name, "n": len(frame), "agree": g["agree"], "disagree": g["disagree"], "all": g["all"]}
        if mu is not None:
            served_u = served_accuracy(mu, frame.verdict, frame.confidence)
            row["disagree_unc"] = gate_metrics(frame.true, frame.verdict, served_u)["disagree"]
        return row

    gate_frames = [("unseen, all three", clean)] + [(f"unseen, {c}", g) for c, g in clean.groupby("city")]
    gate_frames += [(f"unseen, tier {t}", clean[clean.tier == t]) for t in TIERS if (clean.tier == t).any()]
    if r3 is not None:
        gate_frames.append(("baseline: human-placed round-3 test", r3))
    grows = [gate_rows(f, n, api_map, api_map_unc) for n, f in gate_frames if len(f)]
    gcols = [("slice", lambda r: r["slice"]), ("n", lambda r: f"{r['n']:,}"),
             ("Agree verdicts", lambda r: r["agree"]["n"]), ("Agree pass", lambda r: r["agree"]["n_pass"]),
             ("Agree coverage", lambda r: fmt(r["agree"]["coverage"])),
             ("Agree precision [Wilson]", lambda r: fmt_ci(r["agree"]["precision"], r["agree"]["precision_lo"], r["agree"]["precision_hi"])),
             ("Disagree verdicts", lambda r: r["disagree"]["n"]),
             ("Disagree precision, ungated [Wilson]", lambda r: fmt_ci(r["disagree"]["raw_precision"], r["disagree"]["raw_precision_lo"], r["disagree"]["raw_precision_hi"])),
             ("Disagree recall, ungated", lambda r: fmt(r["disagree"]["raw_recall"])),
             ("Disagree pass (served map)", lambda r: r["disagree"]["n_pass"])]
    if api_map_unc is not None and api_map_unc != api_map:
        gcols += [("Disagree pass (uncapped)", lambda r: r["disagree_unc"]["n_pass"]),
                  ("Disagree precision (uncapped)", lambda r: fmt_ci(r["disagree_unc"]["precision"], r["disagree_unc"]["precision_lo"], r["disagree_unc"]["precision_hi"])),
                  ("Disagree catch (uncapped)", lambda r: fmt(r["disagree_unc"]["catch"]))]
    map_max = {c: max(api_map[c].values()) for c in api_map}
    L += ["### At the deployed gate (served accuracy ≥ 0.92)", "", table(grows, gcols), "",
          f"The served CurbRamp map reaches at most {map_max['correct']:.4f} for Agree and {map_max['incorrect']:.4f} for "
          f"Disagree, so no Disagree verdict can pass the gate with this map"
          + (" (the uncapped map is identical: the incorrect class never reached 0.92 on the calibration split)"
             if api_map_unc is not None and api_map_unc == api_map else "")
          + "; the ungated columns say what the raw Disagree verdicts would be worth.", ""]

    # 4. slices
    def slice_rows(frame, key, name):
        out = []
        for val, g in frame.groupby(key):
            if len(g) < args.min_n:
                continue
            b = auc_block(g, args.n_boot)
            served = served_accuracy(api_map, g.verdict, g.confidence)
            gm = gate_metrics(g.true, g.verdict, served)
            b.update({"slice": f"{name} = {val}", "human_agree_share": round(float((g.true == "correct").mean()), 4),
                      "agree_cov": gm["agree"]["coverage"], "agree_prec": gm["agree"]["precision"]})
            out.append(b)
        return out

    scols = [("slice", lambda r: r["slice"]), ("n", lambda r: f"{r['n']:,}"), ("incorrect", lambda r: r["n_incorrect"]),
             ("human Agree share", lambda r: fmt(r["human_agree_share"])),
             ("AUC [95% pano CI]", lambda r: fmt_ci(r["auc"], r["auc_lo"], r["auc_hi"])),
             ("recall(incorrect) @ P ≥ 0.92", lambda r: fmt(r["recall_incorrect_at_p92"])),
             ("Agree coverage", lambda r: fmt(r["agree_cov"])), ("Agree precision", lambda r: fmt(r["agree_prec"]))]
    clean2 = clean.copy()
    clean2["city_tier"] = clean2.city + " / " + clean2.tier
    clean2["votes"] = np.where(clean2.n_votes >= 2, "≥ 2", "1")
    clean2["reference"] = np.where(clean2.expert_class != "", "expert-decided", "crowd only")
    clean2["pano_px"] = clean2.pano_width.astype(int).astype(str) + "×" + clean2.pano_height.astype(int).astype(str)
    clean2["vote_dir_expert"] = np.where(clean2.expert_class != "", clean2.expert_class, "")
    clean2["city_ref"] = clean2.city + " / " + clean2.reference
    srows = (slice_rows(clean2, "city_tier", "city / tier") + slice_rows(clean2, "votes", "votes")
             + slice_rows(clean2, "reference", "reference") + slice_rows(clean2, "city_ref", "city / reference")
             + slice_rows(clean2, "pano_px", "pano size"))
    L += ["### Slices (unseen labels)", "", table(srows, scols), ""]
    exp = clean2[clean2.expert_class != ""].copy()
    if len(exp):
        exp["true"] = exp.expert_class
        b = auc_block(exp, args.n_boot)
        L.append(f"Against the expert verdict alone (labels an expert voted on with no contradicting human vote): "
                 f"n {b['n']:,}, incorrect {b['n_incorrect']}, AUC {fmt_ci(b['auc'], b['auc_lo'], b['auc_hi'])}, "
                 f"recall(incorrect) at P ≥ 0.92 {fmt(b['recall_incorrect_at_p92'])}.")
        L.append("")
    sev = ai[(ai.severity.notna()) & (ai.severity.astype(str) != "")]
    tags = ai[ai.tags.astype(str).str.strip().isin(["", "[]"]) == False]  # noqa: E712
    L.append(f"Severity and tags: AI-placed labels carry neither (RampNet submits none); {len(sev)} of {len(ai):,} voted "
             f"labels have a severity and {len(tags)} have tags (edited by a validator afterwards), too few to slice. "
             f"The type × severity and type × tag slices of the standing rule apply to the human-placed baseline in "
             f"`docs/retrain-2026-10.md`, not here.")
    L.append("")

    # 5. human-placed labels in the same deployments
    hum = df[(df.author == "human") & df.scored]
    if len(hum):
        hrows = []
        for city, g in hum.groupby("city"):
            b = auc_block(g, args.n_boot)
            b["slice"] = f"human-placed, {city}" + (" (pose unhandled: untilted)" if (g.pose_unhandled.astype(str) == "1").any() else "")
            hrows.append(b)
        L += ["### Human-placed CurbRamp labels in the same deployments (tiny)", "", table(hrows, cols), ""]

    # 6. confidence distribution
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    qrows = [("unseen AI-placed, Agree verdicts", clean[clean.verdict == "correct"].confidence),
             ("unseen AI-placed, Disagree verdicts", clean[clean.verdict == "incorrect"].confidence)]
    if r3 is not None:
        qrows += [("baseline Agree verdicts", r3[r3.verdict == "correct"].confidence),
                  ("baseline Disagree verdicts", r3[r3.verdict == "incorrect"].confidence)]
    L += ["### Confidence of the verdicts", "", "| slice | n | " + " | ".join(f"p{int(x * 100)}" for x in q) + " |",
          "|---|---:|" + "---:|" * len(q)]
    for name, s in qrows:
        L.append(f"| {name} | {len(s):,} | " + " | ".join(f"{v:.4f}" for v in s.quantile(q)) + " |")
    L.append("")

    # 7. provenance
    crops_run = json.load(open(os.path.join(args.run, "crops_run.json")))
    prov = json.load(open(os.path.join(args.run, "predictions_provenance.json")))
    L += ["### Provenance (sha256)", "",
          f"- rawLabels pulls (selected {sel['selected_on']}):"]
    L += [f"  - {c} `{v['sha256']}`" for c, v in sel["inputs"].items()]
    L += [f"- labels.csv `{sel['labels_csv_sha256']}`; {sel['n_labels']:,} labels on {sel['n_panos']:,} panos",
          f"- round-3 split.csv `{(sel['round3_split'] or {}).get('sha256', '')}`",
          f"- crops: store marker \"{crops_run['pano_store_marker']}\", {crops_run['package_source']}, tilt beta "
          f"{crops_run['tilt_beta']}, depth {crops_run['depth_encoder']}, status {crops_run['status_counts']}; "
          f"manifest.csv `{sha256_file(os.path.join(args.run, 'manifest.csv'))}`",
          f"- checkpoint `{os.path.basename(prov['checkpoint'])}` model.safetensors `{prov['model_sha256'] or ''}`, "
          f"{prov['n']:,} crops scored {prov['scored']}; predictions.csv `{sha256_file(os.path.join(args.run, 'predictions.csv'))}`",
          f"- accuracy map `{os.path.basename(args.map)}` `{sha256_file(args.map)}`"
          + (f"; uncapped `{sha256_file(args.map_uncapped)}`" if args.map_uncapped else ""),
          f"- ranking score: log-odds of the two softmax columns (`rank_score`), so float32-saturated Disagrees are not tied",
          f"- bootstrap: {args.n_boot} panorama resamples, seed {SEED} for every slice, one-class draws redrawn (up to 20×, "
          f"then dropped); slices need ≥ {args.min_n} rows", ""]
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write("\n".join(L))

    # figures: ROC per city + confidence histograms
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    for name, g in [("baseline (human-placed, round-3 test)", r3)] + [(f"AI-placed, {c}", g) for c, g in clean.groupby("city")]:
        if g is None or g.true.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve((g.true == "incorrect").astype(int), rank_score(g.p_correct, g.p_incorrect))
        ax.plot(fpr, tpr, label=f"{name} (n={len(g):,})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("false positive rate (correct labels called incorrect)")
    ax.set_ylabel("true positive rate (incorrect labels caught)")
    ax.set_title("ROC, round-3 CurbRamp validator")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    bins = np.linspace(0.5, 1.0, 26)
    for name, g in [("baseline", r3)] + [(f"AI-placed, {c}", g) for c, g in clean.groupby("city")]:
        if g is None:
            continue
        ax.hist(g.confidence, bins=bins, histtype="step", density=True, label=name)
    ax.set_xlabel("verdict confidence (max softmax)")
    ax.set_ylabel("density")
    ax.set_title("Confidence distribution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "roc_confidence.png"), dpi=130)
    print("\n".join(L))


# ---------------------------------------------------------------------------------------------------------------------
# ablation (issue #79): the held-out AI labels scored by two checkpoints, with and without AI labels in training
# ---------------------------------------------------------------------------------------------------------------------

def paired_holdout(a, b):
    """The held-out AI rows (``holdout == 1``) scored in BOTH arms: ``a``'s rows with ``b``'s probabilities beside
    them as ``p_correct_b``/``p_incorrect_b``. ``a`` and ``b`` are :func:`load_run` frames of one run."""
    keep = lambda f: f[(f.author == "ai") & (f.holdout.astype(str) == "1") & f.scored]  # noqa: E731
    ha, hb = keep(a), keep(b)
    m = ha.merge(hb[["label_uid", "p_correct", "p_incorrect"]], on="label_uid", how="inner", suffixes=("", "_b"),
                 validate="one_to_one")
    return m.sort_values("label_uid", kind="mergesort").reset_index(drop=True)


def _disagree_stats(true, p_correct, p_incorrect):
    """Argmax Disagree precision and recall with Wilson 95% intervals."""
    verdict = np.where(np.asarray(p_incorrect) > np.asarray(p_correct), "incorrect", "correct")
    true = np.asarray(true)
    n_dis, n_inc = int((verdict == "incorrect").sum()), int((true == "incorrect").sum())
    hits = int(((verdict == "incorrect") & (true == "incorrect")).sum())
    plo, phi = wilson(hits, n_dis)
    rlo, rhi = wilson(hits, n_inc)
    return {"n_disagree": n_dis, "hits": hits,
            "precision": round(hits / n_dis, 4) if n_dis else float("nan"), "precision_lo": round(plo, 4),
            "precision_hi": round(phi, 4), "recall": round(hits / n_inc, 4) if n_inc else float("nan"),
            "recall_lo": round(rlo, 4), "recall_hi": round(rhi, 4)}


def ablation_rows(paired, n_boot=1000, min_n=30, api_map=None, seed=SEED):
    """Per slice (pooled, each city, each holdout tier): n, AUC of arm A and arm B on the same labels, the paired
    difference A - B with a panorama-resampled 95% interval (each resample scores both arms,
    ``retrain_report.cluster_boot``), argmax Disagree precision/recall per arm with Wilson intervals and, with
    ``api_map``, the deployed gate's metrics per arm. A slice under ``min_n`` labels or with one class only reports
    its counts (``scored`` False)."""
    from sklearn.metrics import roc_auc_score
    from analysis.retrain_report import ci, cluster_boot
    tier_col = "holdout_tier" if "holdout_tier" in paired else "tier"
    slices = [("pooled", paired)] + [(f"city = {c}", g) for c, g in paired.groupby("city")]
    slices += [(f"tier = {t}", g) for t, g in paired.groupby(tier_col) if t != ""]
    rows = []
    for name, g in slices:
        y = (g.true == "incorrect").astype(int).values
        row = {"slice": name, "n": int(len(g)), "n_incorrect": int(y.sum()), "n_panos": int(g.pano_id.nunique()),
               "scored": bool(len(g) >= min_n and 0 < y.sum() < len(y))}
        if row["scored"]:
            sa = rank_score(g.p_correct.values, g.p_incorrect.values)
            sb = rank_score(g.p_correct_b.values, g.p_incorrect_b.values)
            row["auc_a"], row["auc_b"] = float(roc_auc_score(y, sa)), float(roc_auc_score(y, sb))
            row["delta"] = row["auc_a"] - row["auc_b"]
            boot = cluster_boot(y, np.column_stack([sa, sb]), g.pano_id.values, n_boot, seed)
            row["delta_lo"], row["delta_hi"] = ci(boot[:, 0] - boot[:, 1])
            row["a"] = _disagree_stats(g.true, g.p_correct, g.p_incorrect)
            row["b"] = _disagree_stats(g.true, g.p_correct_b, g.p_incorrect_b)
            if api_map is not None:
                for arm, pc, pi in (("a", g.p_correct, g.p_incorrect), ("b", g.p_correct_b, g.p_incorrect_b)):
                    verdict = np.where(pi > pc, "incorrect", "correct")
                    served = served_accuracy(api_map, verdict, np.maximum(pc, pi))
                    row[f"gate_{arm}"] = gate_metrics(g.true, verdict, served)
        rows.append(row)
    return rows


def ablation_markdown(rows, name_a, name_b, n_boot, min_n):
    """The ablation table: one row per slice; slices under the minimum show counts only."""
    def ci_(r, arm, k):
        s = r[arm]
        return fmt_ci(s[k], s[f"{k}_lo"], s[f"{k}_hi"])
    L = [f"<!-- generated by analysis/ai_labels_eval.py ablation on {datetime.now(timezone.utc).date()} -->", "",
         f"Held-out AI-placed labels (`ai_label_holdout.csv`, issue #79), scored by A = `{name_a}` and B = `{name_b}`. "
         f"Reference: the training rule's class from the holdout file. Δ = A − B with a paired {n_boot}-resample "
         f"panorama bootstrap; precision and recall are the argmax Disagree verdict's, Wilson 95%. Slices under "
         f"{min_n} labels or with one class show counts only.", "",
         f"| slice | n | incorrect | panos | AUC {name_a} | AUC {name_b} | Δ AUC [95% CI] | Disagree precision "
         f"{name_a} | Disagree precision {name_b} | Disagree recall {name_a} | Disagree recall {name_b} |",
         "|---|---:|---:|---:|---:|---:|---|---|---|---|---|"]
    for r in rows:
        head = f"| {r['slice']} | {r['n']:,} | {r['n_incorrect']} | {r['n_panos']:,} |"
        if not r["scored"]:
            L.append(head + " — | — | — | — | — | — | — |")
            continue
        L.append(head + f" {fmt(r['auc_a'])} | {fmt(r['auc_b'])} | {fmt_ci(r['delta'], r['delta_lo'], r['delta_hi'])} | "
                 f"{ci_(r, 'a', 'precision')} | {ci_(r, 'b', 'precision')} | {ci_(r, 'a', 'recall')} | "
                 f"{ci_(r, 'b', 'recall')} |")
    gated = [r for r in rows if r["scored"] and "gate_a" in r]
    if gated:
        L += ["", "At the deployed gate (served accuracy ≥ 0.92):", "",
              f"| slice | Agree pass {name_a} | Agree pass {name_b} | Agree precision {name_a} | Agree precision "
              f"{name_b} | Disagree pass {name_a} | Disagree pass {name_b} | Disagree catch {name_a} | Disagree catch "
              f"{name_b} |", "|---|---:|---:|---|---|---:|---:|---:|---:|"]
        for r in gated:
            ga, gb = r["gate_a"], r["gate_b"]
            prec = lambda g: fmt_ci(g["agree"]["precision"], g["agree"]["precision_lo"], g["agree"]["precision_hi"])  # noqa: E731
            L.append(f"| {r['slice']} | {ga['agree']['n_pass']} | {gb['agree']['n_pass']} | {prec(ga)} | {prec(gb)} | "
                     f"{ga['disagree']['n_pass']} | {gb['disagree']['n_pass']} | {fmt(ga['disagree']['catch'])} | "
                     f"{fmt(gb['disagree']['catch'])} |")
    L += ["", "Severity and tags: AI-placed labels carry neither (RampNet submits none), so the type × severity and "
          "type × tag slices apply to the human-placed test and held-out splits (`evaluate.py` `metrics.json` of each "
          "arm), not here."]
    return "\n".join(L) + "\n"


def cmd_ablation(args):
    sel = json.load(open(os.path.join(args.run, "selection.json")))
    if not sel.get("holdout"):
        sys.exit(f"{args.run} was not selected with --holdout: the ablation scores the held-out set only")
    a, b = load_run(args.run, args.pred_a), load_run(args.run, args.pred_b)
    paired = paired_holdout(a, b)
    n_held = int((a.author == "ai").sum())
    if len(paired) < n_held:
        print(f"note: {n_held - len(paired)} of {n_held} held-out labels are not scored in both arms (no crop)")
    api_map = json.load(open(args.map)) if args.map else None
    rows = ablation_rows(paired, args.n_boot, args.min_n, api_map)
    os.makedirs(args.out, exist_ok=True)
    md = ablation_markdown(rows, args.name_a, args.name_b, args.n_boot, args.min_n)
    with open(os.path.join(args.out, "ablation.md"), "w") as f:
        f.write(md)
    out = {"name_a": args.name_a, "name_b": args.name_b, "n_boot": args.n_boot, "min_n": args.min_n, "seed": SEED,
           "n_paired": int(len(paired)), "n_held_out": n_held,
           "inputs": {"labels_csv": sha256_file(os.path.join(args.run, "labels.csv")),
                      "holdout": sel["holdout"], "pred_a": sha256_file(args.pred_a), "pred_b": sha256_file(args.pred_b),
                      "map": sha256_file(args.map) if args.map else None},
           "rows": rows}
    with open(os.path.join(args.out, "ablation.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(md)


# ---------------------------------------------------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="label set, pano list and provenance from rawLabels pulls")
    s.add_argument("--rawlabels", required=True, help="directory with <city_id>.csv rawLabels exports")
    s.add_argument("--cities", default=",".join(DEFAULT_CITIES))
    s.add_argument("--round3-split", default=None, help="round-3 CurbRamp split.csv, to flag labels it trained on")
    s.add_argument("--all-ai", action="store_true",
                   help="keep every AI-authored label, voted or not (issue #80: the full-pool ranked lists)")
    s.add_argument("--holdout", default=None, metavar="CSV",
                   help="<out>/CurbRamp/ai_label_holdout.csv of a data_generation.py run: keep only those AI labels, "
                        "with the training rule's class (issue #79)")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_select)
    c = sub.add_parser("crops", help="cut the crops from a staged pano store copy (GPU)")
    c.add_argument("--labels", required=True)
    c.add_argument("--pano-store", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--cities", default=None, help="comma-separated subset")
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--tilt-beta", type=float, default=dg.DEFAULT_TILT_BETA)
    c.add_argument("--allow-cpu", action="store_true")
    c.add_argument("--fixed-crop-half-px", type=int, default=None,
                   help="every crop gets this half-width in view pixels and no depth is inferred, as "
                        "data_generation.py --fixed-crop-half-px (1024 = the whole view, the NoSidewalk crop; "
                        "analysis/nosidewalk_round.py). Default: sized by depth")
    c.add_argument("--level-with-pose", action="store_true",
                   help="render every label LEVELLED with its stored pose (crop_pose.pose_for_row, beta 1) around the "
                        "same rig pixel: the counterfactual of analysis/mapillary_shadow.py; a label with no pose is "
                        "written as no_pose. Mapillary labels only: other providers' clicks are not rig pixels")
    c.set_defaults(func=cmd_crops)
    sc = sub.add_parser("score", help="predictions.csv from the manifest's ok crops with one checkpoint (GPU)")
    sc.add_argument("--manifest", required=True)
    sc.add_argument("--checkpoint", required=True)
    sc.add_argument("--revision", default=None)
    sc.add_argument("--out", required=True)
    sc.set_defaults(func=cmd_score)
    r = sub.add_parser("report", help="tables.md and figures from a run directory")
    r.add_argument("--run", required=True, help="directory with labels.csv, selection.json, manifest.csv, predictions.csv")
    r.add_argument("--map", required=True, help="the served CurbRamp accuracy map (capped, as deployed)")
    r.add_argument("--map-uncapped", default=None, help="the uncapped map, for what Disagree would do if not held back")
    r.add_argument("--round3", default=None, help="round-3 CurbRamp dir with predictions.csv + split.csv (baseline)")
    r.add_argument("--out", required=True)
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--min-n", type=int, default=30)
    r.set_defaults(func=cmd_report)
    a = sub.add_parser("ablation", help="held-out AI labels scored by two checkpoints, paired (issue #79)")
    a.add_argument("--run", required=True, help="a run selected with --holdout (labels.csv, selection.json, manifest.csv)")
    a.add_argument("--pred-a", required=True, help="predictions of arm A (e.g. trained with --include-ai-labels)")
    a.add_argument("--pred-b", required=True, help="predictions of arm B (e.g. trained without)")
    a.add_argument("--name-a", default="included_tagged")
    a.add_argument("--name-b", default="excluded")
    a.add_argument("--out", required=True)
    a.add_argument("--map", default=None, help="a served accuracy map, for the gate metrics per arm")
    a.add_argument("--n-boot", type=int, default=1000)
    a.add_argument("--min-n", type=int, default=30)
    a.set_defaults(func=cmd_ablation)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "select" and args.all_ai and args.holdout:
        parser.error("--all-ai and --holdout are exclusive: the holdout is a fixed label set")
    args.func(args)


if __name__ == "__main__":
    main()
