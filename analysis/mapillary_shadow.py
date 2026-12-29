"""What would the served validators vote on HUMAN-placed Mapillary labels? Shadow scoring before AI votes go live.

SidewalkWebpage PR 6213 sends Mapillary human labels to sidewalk-ai-api with ``coord_frame=rig`` and no pose (the
website stores a Mapillary click as an original-image pixel; issue #72, PR #81). The earlier Mapillary evidence
(``docs/ai-labels-2026-10.md``) scored detector-placed CurbRamps only. This script scores every human-placed label of
the five AI types in the four public Mapillary deployments with the SERVED round-3 checkpoints, the SERVED accuracy
maps and each city's ``ai-validation-min-accuracy``, so the vote the AI would cast is known per label before any is
cast. Results in ``docs/mapillary-shadow-2026-12.md``.

It is a mode of the ``analysis/ai_labels_eval.py`` pipeline, not a parallel one: ``select`` here writes a
``labels.csv`` that ``ai_labels_eval.py crops`` reads unchanged (a non-GSV human label is rendered untilted, in the rig
frame, exactly as serving renders ``coord_frame=rig``), ``analysis/ai_labels_stage.slurm`` stages its
``stage_files.txt``, and ``ai_labels_eval.py crops --level-with-pose`` cuts the levelled counterfactual. Stages::

    # 1. Mac: rawLabels pulls, the label set, the inventory, the pano list
    python analysis/fetch_all.py RUN/rawlabels --cities richmond-va,laurens-ia,juneau-ak,evansdale-ia
    STAFF="<name>=<user_id>,..." python analysis/mapillary_shadow.py select --rawlabels RUN/rawlabels --out RUN
    # 2. klone: stage (analysis/ai_labels_stage.slurm), crops + levelled crops + score (analysis/mapillary_shadow.slurm)
    python analysis/mapillary_shadow.py score --run RUN --checkpoints retrain-2026-10   # each type's best checkpoint
    # 3. Mac: tables
    python analysis/mapillary_shadow.py report --run RUN --maps sidewalk-ai-api/accuracy_mappings \\
        --min-accuracy richmond-va=0.92,laurens-ia=0.92,juneau-ak=0.92,evansdale-ia=0.92 --out docs/mapillary-shadow-2026-12

**Reference.** Human votes only (``validator_type == "Human"``). ``ref_status`` per label: ``unvoted`` (no human vote),
``unsure_dominant`` (Unsure >= Agree + Disagree; NOT read as Agree, so "1 Agree, 3 Unsure" is not a confident
reference), ``tie`` (Agree == Disagree), else ``agree`` / ``disagree`` by majority. Only ``agree`` / ``disagree`` rows
score precision and AUC. ``STAFF`` (the ``EXPERTS`` form, never written into the repo) names the project-lead accounts,
so the share of votes and labels they account for can be reported; no user_id or username reaches any output.

**Flags** (per label, computed from the recorded geometry): ``nadir`` (rig elevation below -49 degrees: the camera
vehicle or roof rack), ``far`` (shallower than 5.625 degrees below the horizon), ``placeholder_pose`` (SfM pitch and
roll both within 0.05 degrees of 0: a level pose that may not be measured), ``tilt_gt2`` (|SfM pitch| or |roll| above
2 degrees: the case the levelled counterfactual tests), ``size_mismatch`` (the store file's decoded size differs from
the recorded pano size, e.g. a truncated 13312x6656 file, issue #144; from the crops manifest).

Pure helpers need only numpy/pandas and are unit-tested in tests/test_mapillary_shadow.py.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import crop_pose  # noqa: E402
import data_generation as dg  # noqa: E402
from analysis import ai_labels_eval as ae  # noqa: E402

TYPES = ("CurbRamp", "NoCurbRamp", "Obstacle", "SurfaceProblem", "Crosswalk")
CITIES = ("richmond-va", "laurens-ia", "juneau-ak", "evansdale-ia")
PROVIDER = "mapillary"
SEED = 20261216

NADIR_DEG = -49.0          # rig elevation below this: the camera vehicle / roof rack
FAR_DEG = -5.625           # rig elevation above this (shallower than 5.625 degrees below the horizon): far
PLACEHOLDER_EPS_DEG = 0.05  # |pitch| and |roll| both under this: a "placeholder level" pose
TILT_FLAG_DEG = 2.0        # |pitch| or |roll| above this: tilted enough to test levelling
FLOOR = 0.90               # the Agree-precision floor of the failure / support classification
SWEEP = tuple(round(0.90 + 0.01 * i, 2) for i in range(10))
FLAGS = ("nadir", "far", "placeholder_pose", "tilt_gt2", "size_mismatch")

LABEL_COLUMNS = [
    "label_uid", "city", "label_id", "label_type", "pano_id", "author", "pano_source", "time_created", "severity",
    "tags", "human_agree", "human_disagree", "human_unsure", "n_votes", "ref_status", "label_class", "pano_x",
    "pano_y", "pano_width", "pano_height", "camera_pitch", "camera_roll", "elev_rig_deg", "elev_level_deg",
    "sfm_tilt_deg", "nadir", "far", "placeholder_pose", "tilt_gt2", "staff_placed", "staff_votes", "ai_assessed",
]
#: columns that identify accounts only indirectly; kept out of the committed per-label file
PRIVATE_COLUMNS = ("staff_placed", "staff_votes")


# ---------------------------------------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------------------------------------

def ref_status(agree, disagree, unsure):
    """The reference status of one label's human votes (module docstring).

    >>> [ref_status(*v) for v in [(0, 0, 0), (1, 0, 3), (1, 0, 1), (2, 2, 0), (2, 1, 2), (0, 1, 0), (0, 0, 1)]]
    ['unvoted', 'unsure_dominant', 'unsure_dominant', 'tie', 'agree', 'disagree', 'unsure_dominant']
    """
    if agree + disagree + unsure == 0:
        return "unvoted"
    if unsure >= agree + disagree:
        return "unsure_dominant"
    if agree == disagree:
        return "tie"
    return "agree" if agree > disagree else "disagree"


def elevation_deg(y_norm):
    """Rig-frame elevation of a normalised row: ``(0.5 - y) * 180``.

    >>> elevation_deg(0.5), elevation_deg(0.75), elevation_deg(0.0)
    (0.0, -45.0, 90.0)
    """
    return (0.5 - float(y_norm)) * 180.0


def geometry_flags(elev_deg, pitch, roll):
    """``{nadir, far, placeholder_pose, tilt_gt2, sfm_tilt_deg}`` for one label (module docstring). ``pitch``/``roll``
    are the stored (website-sign) SfM angles; None/NaN counts as no pose (not a placeholder, not tilted).

    >>> geometry_flags(-60.0, 0.0, 0.0)
    {'nadir': 1, 'far': 0, 'placeholder_pose': 1, 'tilt_gt2': 0, 'sfm_tilt_deg': 0.0}
    >>> geometry_flags(-3.0, 2.5, -0.4)["far"], geometry_flags(-3.0, 2.5, -0.4)["tilt_gt2"]
    (1, 1)
    """
    p, r = crop_pose._finite(pitch), crop_pose._finite(roll)
    has = p is not None and r is not None
    return {"nadir": int(elev_deg < NADIR_DEG), "far": int(elev_deg > FAR_DEG),
            "placeholder_pose": int(has and abs(p) < PLACEHOLDER_EPS_DEG and abs(r) < PLACEHOLDER_EPS_DEG),
            "tilt_gt2": int(has and (abs(p) > TILT_FLAG_DEG or abs(r) > TILT_FLAG_DEG)),
            "sfm_tilt_deg": round(crop_pose.pose_tilt_deg(p, r), 4) if has else float("nan")}


def level_elevation_deg(x_norm, y_norm, pitch, roll):
    """True (gravity-frame) elevation of a rig-frame point given the stored website-sign pose; NaN without a pose."""
    p, r = crop_pose._finite(pitch), crop_pose._finite(roll)
    if p is None or r is None:
        return float("nan")
    pp, rr = crop_pose.website_to_package(p, r)
    _, y_l = crop_pose.rig_to_level_norm(x_norm, y_norm, pp, rr)
    return elevation_deg(y_l)


def staff_vote_count(validations_json, staff):
    """Human votes (any value) cast by ``staff`` accounts on one label.

    >>> staff_vote_count('[{"user_id":"s","validation":"Agree","validator_type":"Human"},'
    ...                  ' {"user_id":"c","validation":"Unsure","validator_type":"Human"}]', {"s"})
    1
    """
    if not isinstance(validations_json, str) or not validations_json or not staff:
        return 0
    return sum(1 for v in json.loads(validations_json)
               if v.get("validator_type") == "Human" and str(v.get("user_id")) in staff)


def served_vote(estimated_accuracy, threshold):
    """SidewalkWebpage ``AiService``: the verdict is cast when the estimated accuracy is >= the city's
    ``ai-validation-min-accuracy``, else Unsure. With the shipped maps a Disagree never reaches 0.92, so the vote is
    Agree or Unsure; a Disagree that passed would show as ``Disagree``.

    >>> served_vote([0.95, 0.92, 0.9199], 0.92).tolist()
    [True, True, False]
    >>> served_vote([0.95, 0.95], [0.92, 0.96]).tolist()
    [True, False]
    """
    return np.asarray(estimated_accuracy, dtype=float) >= np.asarray(threshold, dtype=float)


def flag_fails(n_false, precision):
    """True when a flag's false Agrees count as concentrated: two or more, and Agree precision inside it below 0.80.

    >>> flag_fails(2, 0.5), flag_fails(2, 0.9), flag_fails(1, 0.0), flag_fails(0, float("nan"))
    (True, False, False, False)
    """
    return bool(n_false >= 2 and precision < 0.80)


def worst_flag(concentration):
    """The ``(flag, false Agrees, Agree precision)`` to classify a type on: one that fails (``flag_fails``) before any
    that does not, then the most false Agrees, then the first listed.

    >>> worst_flag([("far", 3, 0.9), ("nadir", 2, 0.5)]), worst_flag([("far", 0, 1.0), ("nadir", 1, 0.5)])
    (('nadir', 2, 0.5), ('nadir', 1, 0.5))
    """
    return max(concentration, key=lambda c: (flag_fails(c[1], c[2]), c[1]))


def classify(n_agree, n_hits, n_false_in_flag=0, flagged_agree_precision=float("nan"), floor=FLOOR):
    """One type's evidence class from its AI-Agree votes on referenced labels.

    ``failure`` when the Wilson 95% UPPER bound of Agree precision is below ``floor``, or when false Agrees
    concentrate in a flag (two or more in it, and Agree precision inside the flag below 0.80); ``supported`` when the
    Wilson LOWER bound is at least ``floor``; otherwise ``underpowered`` (no evidence of failure). No lower-bound
    non-inferiority gate on tiny n: at 100% precision the lower bound reaches 0.90 only at 35 Agrees.

    >>> classify(0, 0), classify(10, 10), classify(40, 40), classify(20, 12), classify(20, 18, 2, 0.5)
    ('underpowered', 'underpowered', 'supported', 'failure', 'failure')
    """
    if n_agree == 0:
        return "underpowered"
    lo, hi = ae.wilson(n_hits, n_agree)
    if hi < floor or flag_fails(n_false_in_flag, flagged_agree_precision):
        return "failure"
    if lo >= floor:
        return "supported"
    return "underpowered"


def parse_thresholds(value):
    """``"a=0.92,b=0.9"`` -> ``{"a": 0.92, "b": 0.9}``.

    >>> parse_thresholds("richmond-va=0.92, laurens-ia=0.9")
    {'richmond-va': 0.92, 'laurens-ia': 0.9}
    """
    out = {}
    for kv in (value or "").split(","):
        if kv.strip():
            k, v = kv.split("=", 1)
            out[k.strip()] = float(v)
    return out


def auc_ci(y, score, groups, n_boot=1000, seed=SEED):
    """AUC of ``score`` for ``y`` (1 = positive) with a group-resampled 95% interval (``retrain_report.cluster_boot``);
    ``(nan, nan, nan)`` with one class."""
    from sklearn.metrics import roc_auc_score
    from analysis.retrain_report import ci, cluster_boot
    y = np.asarray(y, dtype=int)
    if not 0 < y.sum() < len(y):
        return float("nan"), float("nan"), float("nan")
    auc = float(roc_auc_score(y, score))
    lo, hi = ci(cluster_boot(y, np.asarray(score, dtype=float), np.asarray(groups), n_boot, seed)[:, 0])
    return auc, lo, hi


# ---------------------------------------------------------------------------------------------------------------------
# select
# ---------------------------------------------------------------------------------------------------------------------

def select_labels(rawlabels_dir, cities=CITIES, staff=frozenset(), types=TYPES, provider=PROVIDER):
    """Every human-placed label of ``types`` on ``provider`` panoramas in ``cities``: ``(labels_df, inputs)``.

    Human-placed = not the SidewalkAI account (``data_generation.label_author``); the rawLabels ``label_source`` column
    must agree. ``label_uid`` = ``city:label_id`` (label_id is per city) and is asserted unique."""
    frames, inputs = [], {}
    for city in cities:
        path = os.path.join(rawlabels_dir, f"{city}.csv")
        inputs[city] = {"path": os.path.abspath(path), "sha256": ae.sha256_file(path)}
        df = pd.read_csv(path, low_memory=False, dtype={**dg.PANO_ID_DTYPE, "label_id": str})
        df["city"] = city
        inputs[city]["rows"] = int(len(df))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["author"] = df.user_id.map(dg.label_author)
    if "label_source" in df:
        src = df.label_source.astype(str).str.lower()
        bad = ((df.author == "ai") != (src == "ai"))
        if bad.any():
            raise ValueError(f"{int(bad.sum())} rows where label_source and the SidewalkAI account disagree")
    df = df[(df.author == "human") & df.label_type.isin(types)
            & (df.pano_source.astype(str).str.lower() == provider)].copy()
    counts = df.validations.map(ae.vote_counts)
    for i, col in enumerate(("human_agree", "human_disagree", "human_unsure")):
        df[col] = [c[i] for c in counts]
    df["n_votes"] = df.human_agree + df.human_disagree
    df["ref_status"] = [ref_status(a, d, u) for a, d, u in zip(df.human_agree, df.human_disagree, df.human_unsure)]
    df["label_class"] = df.ref_status.map({"agree": "correct", "disagree": "incorrect"}).fillna("")
    df["label_uid"] = df.city + ":" + df.label_id.astype(str)
    assert df.label_uid.is_unique, "label_uid (city:label_id) is not unique"
    y = df.pano_y.astype(float) / df.pano_height.astype(float)
    x = df.pano_x.astype(float) / df.pano_width.astype(float)
    df["elev_rig_deg"] = [round(elevation_deg(v), 4) for v in y]
    df["elev_level_deg"] = [round(level_elevation_deg(a, b, p, r), 4)
                            for a, b, p, r in zip(x, y, df.camera_pitch, df.camera_roll)]
    flags = [geometry_flags(e, p, r) for e, p, r in zip(df.elev_rig_deg, df.camera_pitch, df.camera_roll)]
    for k in ("nadir", "far", "placeholder_pose", "tilt_gt2", "sfm_tilt_deg"):
        df[k] = [f[k] for f in flags]
    df["staff_placed"] = df.user_id.astype(str).isin(staff).astype(int)
    df["staff_votes"] = [staff_vote_count(v, staff) for v in df.validations]
    df["ai_assessed"] = (df["ai_assessment.validation_result"].notna().astype(int)
                         if "ai_assessment.validation_result" in df else 0)
    df = df.sort_values(["city", "label_type", "label_id"], kind="mergesort").reset_index(drop=True)
    return df[LABEL_COLUMNS], inputs


def inventory_rows(labels):
    """Counts per city x type (plus an all-cities row per type): the inventory table of the doc."""
    rows = []
    groups = [(c, t, g) for (c, t), g in labels.groupby(["city", "label_type"])]
    groups += [("all", t, g) for t, g in labels.groupby("label_type")]
    for city, t, g in groups:
        votes = g.human_agree + g.human_disagree + g.human_unsure
        rows.append({
            "city": city, "label_type": t, "labels": int(len(g)), "panos": int(g.pano_id.nunique()),
            "voted": int((votes > 0).sum()), "one_vote": int((votes == 1).sum()), "two_plus": int((votes >= 2).sum()),
            "agree": int((g.ref_status == "agree").sum()), "disagree": int((g.ref_status == "disagree").sum()),
            "tie": int((g.ref_status == "tie").sum()), "unsure_dominant": int((g.ref_status == "unsure_dominant").sum()),
            "unvoted": int((g.ref_status == "unvoted").sum()),
            "staff_vote_share": (round(float(g.staff_votes.sum() / votes.sum()), 3) if votes.sum() else float("nan")),
            "staff_placed_share": round(float(g.staff_placed.mean()), 3),
        })
    return rows


def cmd_select(args):
    staff = dg.parse_experts(os.environ.get("STAFF"))
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    labels, inputs = select_labels(args.rawlabels, cities, staff)
    os.makedirs(args.out, exist_ok=True)
    labels.to_csv(os.path.join(args.out, "labels.csv"), index=False)
    panos = sorted({f"{c}/{p[:2]}/{p}.jpg" for c, p in zip(labels.city, labels.pano_id)})
    with open(os.path.join(args.out, "stage_files.txt"), "w") as f:
        f.write("\n".join(panos) + "\n")
    # the levelled counterfactual: labels whose pano has |pitch| or |roll| > 2 degrees
    lev = labels[labels.tilt_gt2 == 1]
    lev.to_csv(os.path.join(args.out, "labels_levelled.csv"), index=False)
    summary = {"selected_on": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cities": cities,
               "provider": PROVIDER, "types": list(TYPES), "inputs": inputs, "staff_configured": len(staff),
               "n_labels": int(len(labels)), "n_panos": len(panos), "n_levelled": int(len(lev)),
               "labels_csv_sha256": ae.sha256_file(os.path.join(args.out, "labels.csv")),
               "inventory": inventory_rows(labels)}
    with open(os.path.join(args.out, "selection.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps({k: v for k, v in summary.items() if k != "inventory"}, indent=2))
    print(pd.DataFrame(summary["inventory"]).to_string(index=False))


# ---------------------------------------------------------------------------------------------------------------------
# score (GPU)
# ---------------------------------------------------------------------------------------------------------------------

def best_checkpoint(type_dir):
    """``<type_dir>/dinov2/<best_model_checkpoint>`` from the round's ``training_run.json``."""
    with open(os.path.join(type_dir, "dinov2", "training_run.json")) as f:
        return os.path.join(type_dir, "dinov2", json.load(f)["best_model_checkpoint"])


def cmd_score(args):
    """Score every ok crop of ``<run>/<manifest>`` with its label type's round-3 checkpoint (evaluate.run_inference)."""
    import evaluate
    labels = ae.read_labels(os.path.join(args.run, "labels.csv"))
    mpath = os.path.join(args.run, args.manifest)
    m = pd.read_csv(mpath, dtype=str, keep_default_na=False)
    m = m[m.status == "ok"].merge(labels[["label_uid", "label_type"]], on="label_uid", how="left",
                                  validate="one_to_one")
    m["crop_path"] = [os.path.join(os.path.dirname(os.path.abspath(mpath)), p) for p in m.crop_path]
    m["split"] = "test"
    preds, prov = [], {"manifest": os.path.abspath(mpath), "manifest_sha256": ae.sha256_file(mpath), "types": {}}
    for t in TYPES:
        g = m[m.label_type == t]
        if not len(g):
            continue
        ckpt = best_checkpoint(os.path.join(args.checkpoints, t))
        p = evaluate.run_inference(g, ckpt)
        p["label_type"] = t
        preds.append(p)
        weights = os.path.join(ckpt, "model.safetensors")
        prov["types"][t] = {"checkpoint": ckpt, "model_sha256": ae.sha256_file(weights), "n": int(len(p))}
        print(t, prov["types"][t], flush=True)
    out = pd.concat(preds, ignore_index=True)
    out.to_csv(os.path.join(args.run, args.out), index=False)
    prov["scored"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(os.path.join(args.run, os.path.splitext(args.out)[0] + "_provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)


# ---------------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------------

#: GSV round-3 numbers for the same types, from docs/retrain-2026-10.md (README table and "Calibration at the 0.92
#: gate"): test AUC, unseen-deployment AUC, and Agree at the gate on the unseen deployments (coverage / precision under
#: each deployment's own mix).
GSV_ROUND3 = {
    "CurbRamp": {"test_auc": 0.968, "unseen_auc": 0.907, "unseen_agree_cov": 0.75, "unseen_agree_prec": 0.994},
    "NoCurbRamp": {"test_auc": 0.934, "unseen_auc": 0.881, "unseen_agree_cov": 0.37, "unseen_agree_prec": 0.935},
    "Obstacle": {"test_auc": 0.883, "unseen_auc": 0.868, "unseen_agree_cov": 0.49, "unseen_agree_prec": 0.931},
    "SurfaceProblem": {"test_auc": 0.896, "unseen_auc": 0.710, "unseen_agree_cov": 0.53, "unseen_agree_prec": 0.883},
    "Crosswalk": {"test_auc": 0.980, "unseen_auc": 0.941, "unseen_agree_cov": 0.86, "unseen_agree_prec": 0.994},
}


def load_maps(maps_dir):
    """The served accuracy maps, ``{label_type: map}``, read from sidewalk-ai-api's ``accuracy_mappings/<type>.json``."""
    out = {}
    for t in TYPES:
        path = os.path.join(maps_dir, f"{t.lower()}.json")
        with open(path) as f:
            out[t] = json.load(f)
    return out


def score_frame(labels, manifest, preds, maps, thresholds):
    """One row per label: labels + crop status + size flag + scores + served accuracy + the vote the AI would cast."""
    df = labels.merge(manifest[["label_uid", "status", "pano_native_w", "pano_native_h", "depth_m", "crop_half_px"]],
                      on="label_uid", how="left", validate="one_to_one")
    df = df.merge(preds[["label_uid", "p_correct", "p_incorrect"]], on="label_uid", how="left", validate="one_to_one")
    df["status"] = df.status.fillna("not_cropped")
    nw = pd.to_numeric(df.pano_native_w, errors="coerce")
    nh = pd.to_numeric(df.pano_native_h, errors="coerce")
    df["size_mismatch"] = ((nw.notna()) & ((nw != df.pano_width.astype(float)) | (nh != df.pano_height.astype(float)))
                           ).astype(int)
    df["scored"] = df.p_correct.notna()
    df["verdict"] = np.where(df.p_incorrect > df.p_correct, "incorrect", "correct")
    df["confidence"] = np.maximum(df.p_correct, df.p_incorrect)
    df["served_accuracy"] = np.nan
    for t, g in df[df.scored].groupby("label_type"):
        df.loc[g.index, "served_accuracy"] = ae.served_accuracy(maps[t], g.verdict, g.confidence)
    missing = sorted(set(df.city) - set(thresholds))
    if missing:
        raise ValueError(f"no ai-validation-min-accuracy given for {missing}")
    thr = df.city.map(thresholds).astype(float).values
    passed = df.scored.values & served_vote(df.served_accuracy.fillna(-1).values, thr)
    df["ai_vote"] = np.where(~df.scored, "failure",
                             np.where(passed, np.where(df.verdict == "correct", "Agree", "Disagree"), "Unsure"))
    df["score"] = ae.rank_score(df.p_correct.fillna(0.5), df.p_incorrect.fillna(0.5)) * -1  # higher = more correct
    return df


def precision_row(g, name, n_boot=1000, min_auc=5):
    """Metrics of one referenced slice (``ref_status`` agree/disagree, scored)."""
    r = g[g.scored & g.ref_status.isin(["agree", "disagree"])]
    y_ok = (r.ref_status == "agree").astype(int).values
    ag = r[r.ai_vote == "Agree"]
    hits = int((ag.ref_status == "agree").sum())
    lo, hi = ae.wilson(hits, len(ag))
    base = float(y_ok.mean()) if len(r) else float("nan")
    out = {"slice": name, "n_ref": int(len(r)), "n_correct": int(y_ok.sum()), "base_rate": base,
           "ai_agree": int(len(ag)), "agree_rate": (len(ag) / len(r)) if len(r) else float("nan"),
           "agree_hits": hits, "false_agree": int(len(ag) - hits),
           "agree_precision": (hits / len(ag)) if len(ag) else float("nan"), "prec_lo": lo, "prec_hi": hi,
           "lift": (hits / len(ag) - base) if len(ag) else float("nan")}
    if (y_ok.sum() >= min_auc) and ((1 - y_ok).sum() >= min_auc):
        out["auc"], out["auc_lo"], out["auc_hi"] = auc_ci(y_ok, r.score.values, r.pano_id.values, n_boot)
    else:
        out["auc"] = out["auc_lo"] = out["auc_hi"] = float("nan")
    return out


def vote_mix_row(g, name):
    """The predicted vote mix over every label of a slice (referenced or not)."""
    n = len(g)
    s = g[g.scored]
    return {"slice": name, "labels": n, "scored": int(len(s)), "failures": int(n - len(s)),
            "agree": int((s.ai_vote == "Agree").sum()), "unsure": int((s.ai_vote == "Unsure").sum()),
            "disagree": int((s.ai_vote == "Disagree").sum()),
            "agree_rate": float((s.ai_vote == "Agree").mean()) if len(s) else float("nan"),
            "verdict_correct_rate": float((s.verdict == "correct").mean()) if len(s) else float("nan")}


def _f(x, nd=3):
    return ae.fmt(x, nd)


def _pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"


def _ci(x, lo, hi, nd=3):
    return ae.fmt_ci(x, lo, hi, nd)


def md_table(header, rows):
    header, *rows = [[str(c).replace("|", "\\|") for c in r] for r in [header, *rows]]  # a bare | would start a new cell
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def flag_concentration(g, flag):
    """``(false Agrees inside the flag, Agree precision inside the flag)`` on referenced scored labels."""
    r = g[g.scored & g.ref_status.isin(["agree", "disagree"]) & (g.ai_vote == "Agree") & (g[flag] == 1)]
    if not len(r):
        return 0, float("nan")
    hits = int((r.ref_status == "agree").sum())
    return int(len(r) - hits), hits / len(r)


def json_ready(obj):
    """``obj`` for a strict JSON writer: NaN as None (``null``), numpy numbers as Python ones.

    >>> json_ready({"auc": float("nan"), "n": np.int64(3), "lo": np.float64(0.5)})
    {'auc': None, 'n': 3, 'lo': 0.5}
    """
    if isinstance(obj, dict):
        return {k: json_ready(v) for k, v in obj.items()}
    if isinstance(obj, np.generic):
        obj = obj.item()
    return None if isinstance(obj, float) and np.isnan(obj) else obj


def cmd_report(args):
    thresholds = parse_thresholds(args.min_accuracy)
    maps = load_maps(args.maps)
    labels = ae.read_labels(os.path.join(args.run, "labels.csv"))
    for c in ("ref_status", "label_type"):
        labels[c] = labels[c].astype(str)
    manifest = pd.read_csv(os.path.join(args.run, "manifest.csv"), dtype=str, keep_default_na=False)
    preds = pd.read_csv(os.path.join(args.run, "predictions.csv"))
    df = score_frame(labels, manifest, preds, maps, thresholds)
    lev = None
    lev_path = os.path.join(args.run, "levelled", "predictions.csv")
    if os.path.exists(lev_path):
        lm = pd.read_csv(os.path.join(args.run, "levelled", "manifest.csv"), dtype=str, keep_default_na=False)
        lp = pd.read_csv(lev_path)
        lev = score_frame(labels[labels.label_uid.isin(lm.label_uid)], lm, lp, maps, thresholds)
    sel = json.load(open(os.path.join(args.run, "selection.json")))
    os.makedirs(args.out, exist_ok=True)
    L = [f"<!-- generated by analysis/mapillary_shadow.py report on {datetime.now(timezone.utc).date()} -->", ""]

    # 1. inventory
    inv = pd.DataFrame(sel["inventory"])
    L += ["### Inventory: human-placed Mapillary labels of the five AI types", ""]
    rows = []
    for _, r in inv.iterrows():
        rows.append([r.city, r.label_type, f"{r.labels:,}", f"{r.panos:,}", r.voted, r.one_vote, r.two_plus, r.agree,
                     r.disagree, r.tie, r.unsure_dominant, f"{r.unvoted:,}", _pct(r.staff_vote_share),
                     _pct(r.staff_placed_share)])
    L += [md_table(["city", "type", "labels", "panos", "voted", "1 vote", "≥2 votes", "Agree maj.", "Disagree maj.",
                    "tie", "Unsure-dominant", "unvoted", "lead share of votes", "lead-placed share"], rows), ""]
    absent = [c for c in sel["cities"] if c not in set(labels.city)]
    if absent:
        L += [f"No human-placed label of the five types in: {', '.join(absent)}.", ""]

    # 2. store coverage and pano facts per city
    L += ["### Store coverage and panorama facts (per city)", ""]
    rows = []
    for city, g in df.groupby("city"):
        pano = g.drop_duplicates("pano_id")
        st = pano.status
        rows.append([city, f"{len(pano):,}", int((st == "no_pano").sum()), int((st == "bad_pano").sum()),
                     int(pano.size_mismatch.sum()), f"{int((g.status == 'no_pano').sum()):,}",
                     ", ".join(f"{int(w)}×{int(h)}: {n}" for (w, h), n in
                               pano.groupby(["pano_width", "pano_height"]).size().items()),
                     int(pano.placeholder_pose.sum()), int(pano.tilt_gt2.sum()),
                     f"{pano.camera_pitch.abs().median():.2f} / {pano.camera_pitch.abs().quantile(0.95):.2f}",
                     f"{pano.camera_roll.abs().median():.2f} / {pano.camera_roll.abs().quantile(0.95):.2f}"])
    L += [md_table(["city", "panos", "missing from store", "undecodable / not 2:1", "size ≠ recorded",
                    "labels with no pano (permanent AI failure)", "recorded pano sizes", "placeholder-level poses",
                    "|pitch| or |roll| > 2°", "|pitch| median / p95", "|roll| median / p95"], rows), ""]

    # 3. predicted vote mix
    L += ["### The votes the AI would cast (every label, served map, city threshold)", ""]
    rows = []
    for t in TYPES:
        g = df[df.label_type == t]
        if not len(g):
            continue
        for name, s in [(f"{t}, all cities", g)] + [(f"{t}, {c}", h) for c, h in g.groupby("city")]:
            v = vote_mix_row(s, name)
            rows.append([v["slice"], v["labels"], v["failures"], v["agree"], v["unsure"], v["disagree"],
                         _pct(v["agree_rate"]), _pct(v["verdict_correct_rate"])])
    L += [md_table(["slice", "labels", "no crop (failure)", "Agree", "Unsure", "Disagree", "Agree rate",
                    "raw verdict 'correct'"], rows), ""]

    # 4. against the human reference
    L += ["### Against the human majority (Agree/Disagree-majority labels only)", "",
          "Precision is of the AI's Agree votes; the interval is Wilson 95%. Lift = precision − base rate (the share of "
          "referenced labels the humans called correct; an always-Agree rule scores the base rate). AUC is of the "
          "model's correct-vs-incorrect ranking, with a panorama bootstrap, shown only with ≥ 5 labels in each class. "
          f"Class: `failure` = Wilson upper bound < {FLOOR} or false Agrees concentrated in a flag; `supported` = "
          f"Wilson lower bound ≥ {FLOOR}; else `underpowered` (no evidence of failure).", ""]
    rows, classes = [], {}
    for t in TYPES:
        g = df[df.label_type == t]
        if not len(g):
            continue
        worst = worst_flag([(fl, *flag_concentration(g, fl)) for fl in FLAGS])
        for name, s in [(f"{t}, all cities", g)] + [(f"{t}, {c}", h) for c, h in g.groupby("city")]:
            p = precision_row(s, name, args.n_boot)
            cls = ""
            if name.endswith("all cities"):
                cls = classify(p["ai_agree"], p["agree_hits"], worst[1], worst[2])
                classes[t] = {"class": cls, **p, "worst_flag": worst[0], "false_in_worst_flag": worst[1]}
            rows.append([p["slice"], p["n_ref"], p["n_correct"], _pct(p["base_rate"]), p["ai_agree"],
                         p["false_agree"], _ci(p["agree_precision"], p["prec_lo"], p["prec_hi"]),
                         ae.fmt(p["lift"], 3), _ci(p["auc"], p["auc_lo"], p["auc_hi"]), cls])
    L += [md_table(["slice", "referenced", "human-correct", "base rate", "AI Agree", "false Agree",
                    "Agree precision [Wilson]", "lift", "AUC [95% pano CI]", "class"], rows), ""]
    # by number of votes
    rows = []
    for t in TYPES:
        g = df[df.label_type == t]
        for k, s in (("1 vote", g[(g.human_agree + g.human_disagree + g.human_unsure) == 1]),
                     ("≥2 votes", g[(g.human_agree + g.human_disagree + g.human_unsure) >= 2])):
            p = precision_row(s, f"{t}, {k}", args.n_boot)
            if p["n_ref"]:
                rows.append([p["slice"], p["n_ref"], _pct(p["base_rate"]), p["ai_agree"], p["false_agree"],
                             _ci(p["agree_precision"], p["prec_lo"], p["prec_hi"])])
    L += ["By the number of human votes:", "", md_table(["slice", "referenced", "base rate", "AI Agree", "false Agree",
                                                          "Agree precision [Wilson]"], rows), ""]

    # 5. contested references: Unsure-dominant and tied labels
    rows = []
    for t in TYPES:
        g = df[(df.label_type == t) & df.scored]
        for st in ("unsure_dominant", "tie"):
            s = g[g.ref_status == st]
            if len(s):
                rows.append([t, st.replace("_", "-"), len(s), int((s.ai_vote == "Agree").sum()),
                             _pct((s.ai_vote == "Agree").mean())])
    L += ["### Labels the humans did not settle", "",
          md_table(["type", "reference", "labels", "AI Agree", "AI Agree rate"], rows) if rows else "None.", ""]

    # 6. selection bias: voted vs unvoted
    rows = []
    q = [0.1, 0.5, 0.9]
    for t in TYPES:
        g = df[(df.label_type == t) & df.scored]
        for name, s in (("voted (Agree/Disagree majority)", g[g.ref_status.isin(["agree", "disagree"])]),
                        ("unvoted", g[g.ref_status == "unvoted"])):
            if not len(s):
                continue
            rows.append([t, name, len(s), " / ".join(f"{v:.3f}" for v in s.p_correct.quantile(q)),
                         _pct((s.ai_vote == "Agree").mean())] + [_pct(s[fl].mean()) for fl in FLAGS])
    L += ["### Voted vs unvoted labels (selection bias check)", "",
          md_table(["type", "labels", "n", "p(correct) p10 / p50 / p90", "AI Agree rate"] + list(FLAGS), rows), ""]

    # 7. flags
    rows = []
    for t in TYPES:
        g = df[df.label_type == t]
        if not len(g):
            continue
        for fl in FLAGS:
            for val in (1, 0):
                s = g[g[fl] == val]
                if not len(s):
                    continue
                v = vote_mix_row(s, "")
                p = precision_row(s, "", args.n_boot)
                rows.append([t, f"{fl} = {val}", v["labels"], _pct(v["agree_rate"]), p["n_ref"], p["ai_agree"],
                             p["false_agree"], _ci(p["agree_precision"], p["prec_lo"], p["prec_hi"])])
    L += ["### By flag", "", md_table(["type", "flag", "labels", "AI Agree rate", "referenced", "AI Agree (ref.)",
                                       "false Agree", "Agree precision [Wilson]"], rows), ""]

    # 8. levelled counterfactual
    if lev is not None and len(lev):
        pair = df[["label_uid", "label_type", "city", "ref_status", "scored", "p_correct", "ai_vote", "score",
                   "pano_id"]].merge(lev[["label_uid", "scored", "p_correct", "ai_vote", "score"]], on="label_uid",
                                     suffixes=("", "_lev"), validate="one_to_one")
        pair = pair[pair.scored & pair.scored_lev]
        rows = []
        for t in TYPES:
            g = pair[pair.label_type == t]
            if not len(g):
                continue
            d = g.p_correct_lev - g.p_correct
            r = g[g.ref_status.isin(["agree", "disagree"])]
            ya = (r.ref_status == "agree").astype(int).values
            prec = lambda col: (int(((r[col] == "Agree") & (r.ref_status == "agree")).sum()),  # noqa: E731
                                int((r[col] == "Agree").sum()))
            h0, n0 = prec("ai_vote")
            h1, n1 = prec("ai_vote_lev")
            enough = ya.sum() >= 5 and (1 - ya).sum() >= 5  # the same rule as the reference table
            a0 = auc_ci(ya, r.score.values, r.pano_id.values, 10)[0] if enough else float("nan")
            a1 = auc_ci(ya, r.score_lev.values, r.pano_id.values, 10)[0] if enough else float("nan")
            rows.append([t, len(g), f"{d.mean():+.4f}", f"{d.abs().median():.4f}",
                         int(((g.ai_vote == "Agree") & (g.ai_vote_lev != "Agree")).sum()),
                         int(((g.ai_vote != "Agree") & (g.ai_vote_lev == "Agree")).sum()),
                         _pct((g.ai_vote == "Agree").mean()), _pct((g.ai_vote_lev == "Agree").mean()),
                         len(r), f"{h0}/{n0}", f"{h1}/{n1}", ae.fmt(a0), ae.fmt(a1)])
        L += ["### Levelled counterfactual (labels on panoramas with |SfM pitch| or |roll| > 2°)", "",
              "Each label scored twice: as served (rig frame, untilted) and levelled with the SfM pose around the same "
              "rig pixel. Δ = levelled − served p(correct).", "",
              md_table(["type", "labels", "mean Δ p(correct)", "median |Δ|", "Agree → not", "not → Agree",
                        "Agree rate served", "Agree rate levelled", "referenced", "Agree hits served",
                        "Agree hits levelled", "AUC served", "AUC levelled"], rows), ""]

    # 9. threshold sweep
    rows = []
    for t in TYPES:
        g = df[(df.label_type == t) & df.scored]
        if not len(g):
            continue
        agree_v = g.verdict == "correct"
        r = g.ref_status.isin(["agree", "disagree"])
        for thr in SWEEP:
            a = agree_v & (g.served_accuracy >= thr)
            ar = a & r
            hits = int((ar & (g.ref_status == "agree")).sum())
            lo, hi = ae.wilson(hits, int(ar.sum()))
            rows.append([t, f"{thr:.2f}", _pct(a.mean()), int(ar.sum()), int(ar.sum()) - hits,
                         _ci(hits / ar.sum() if ar.sum() else float("nan"), lo, hi)])
    L += ["### Threshold sweep (served map; every city at the same threshold)", "",
          md_table(["type", "threshold", "Agree rate (all labels)", "Agree (referenced)", "false Agree",
                    "Agree precision [Wilson]"], rows), ""]

    # 10. GSV comparison
    rows = []
    for t in TYPES:
        gsv = GSV_ROUND3[t]
        c = classes.get(t)
        rows.append([t, ae.fmt(gsv["test_auc"]), ae.fmt(gsv["unseen_auc"]),
                     f"{gsv['unseen_agree_cov']:.2f} / {gsv['unseen_agree_prec']:.3f}",
                     ae.fmt(c["auc"]) if c else "—",
                     (f"{_pct(c['agree_rate'])} / {ae.fmt(c['agree_precision'])} (n {c['ai_agree']})" if c else "—"),
                     c["class"] if c else "no labels"])
    L += ["### Compared with GSV round 3 (docs/retrain-2026-10.md)", "",
          md_table(["type", "GSV test AUC", "GSV unseen-deployment AUC", "GSV unseen Agree coverage / precision",
                    "Mapillary AUC", "Mapillary Agree rate / precision (referenced)", "Mapillary class"], rows), ""]

    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write("\n".join(L))
    public = df.drop(columns=[c for c in PRIVATE_COLUMNS if c in df])
    keep = ["label_uid", "city", "label_id", "label_type", "pano_id", "ref_status", "human_agree", "human_disagree",
            "human_unsure", "elev_rig_deg", "elev_level_deg", "sfm_tilt_deg"] + list(FLAGS) + [
        "status", "p_correct", "p_incorrect", "verdict", "served_accuracy", "ai_vote"]
    if lev is not None:
        public = public.merge(lev[["label_uid", "p_correct", "served_accuracy", "ai_vote"]].rename(
            columns={"p_correct": "p_correct_levelled", "served_accuracy": "served_accuracy_levelled",
                     "ai_vote": "ai_vote_levelled"}), on="label_uid", how="left", validate="one_to_one")
        keep += ["p_correct_levelled", "served_accuracy_levelled", "ai_vote_levelled"]
    public[keep].to_csv(os.path.join(args.out, "per_label.csv"), index=False)
    with open(os.path.join(args.out, "classes.json"), "w") as f:
        json.dump(json_ready(classes), f, indent=2, allow_nan=False)
    print("\n".join(L))


# ---------------------------------------------------------------------------------------------------------------------
# packet: a masked review page (street imagery: written OUTSIDE the repo)
# ---------------------------------------------------------------------------------------------------------------------

def packet_items(df, n_agree=25, n_unsure=10, seed=SEED):
    """The review set per type: every AI-Agree vs human-Disagree conflict, plus a random sample of ``n_agree``
    AI-Agree and ``n_unsure`` AI-Unsure UNVOTED labels. Returns a frame with a ``stratum`` column, shuffled (one
    seed), so the order says nothing about the stratum.

    >>> d = pd.DataFrame({"label_uid": [f"c:{i}" for i in range(6)], "label_type": "CurbRamp", "scored": True,
    ...     "ai_vote": ["Agree", "Agree", "Unsure", "Agree", "Unsure", "Agree"],
    ...     "ref_status": ["disagree", "unvoted", "unvoted", "agree", "disagree", "unvoted"]})
    >>> sorted(packet_items(d, 1, 1).stratum.tolist())
    ['agree_unvoted', 'conflict', 'unsure_unvoted']
    """
    rng = np.random.default_rng(seed)
    parts = []
    for t in TYPES:
        g = df[(df.label_type == t) & df.scored]
        parts.append(g[(g.ai_vote == "Agree") & (g.ref_status == "disagree")].assign(stratum="conflict"))
        for vote_, n, name in (("Agree", n_agree, "agree_unvoted"), ("Unsure", n_unsure, "unsure_unvoted")):
            pool = g[(g.ai_vote == vote_) & (g.ref_status == "unvoted")].sort_values("label_uid")
            take = rng.choice(len(pool), size=min(n, len(pool)), replace=False) if len(pool) else []
            parts.append(pool.iloc[sorted(take)].assign(stratum=name))
    out = pd.concat(parts, ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


PACKET_SHEET = "mapillary_shadow_2026_12"
PACKET_RUBRIC = "v2"       # v1 was the analysis/rating_page.py page of 2026-12-16, never rated
NICE = {"CurbRamp": "curb ramp", "NoCurbRamp": "missing curb ramp", "Obstacle": "obstacle",
        "SurfaceProblem": "surface problem", "Crosswalk": "crosswalk"}


def mapillary_url(pano_id, x_frac, y_frac, crop_half_px):
    """The Mapillary web viewer's address for a panorama, opened on the label: x and y are the view centre as fractions
    of the original image (the website stores a Mapillary click as an original-image pixel). zoom (0 to 3, each step
    doubles) is set so the view shows about what the crop shows: 1.5 at a half-width of 247 px in the
    perspective view the crop is cut from (checked by eye on one card, 2026-12-22).

    >>> mapillary_url("123", 0.25, 0.6, 247)
    'https://www.mapillary.com/app/?pKey=123&focus=photo&x=0.25000&y=0.60000&zoom=1.5'
    >>> mapillary_url("123", 0.25, 0.6, 494)[-8:], mapillary_url("123", 0.25, 0.6, 5)[-8:]
    ('zoom=0.5', 'zoom=3.0')
    """
    zoom = min(3.0, max(0.0, 1.5 + float(np.log2(247 / crop_half_px))))
    return (f"https://www.mapillary.com/app/?pKey={pano_id}&focus=photo&x={x_frac:.5f}&y={y_frac:.5f}"
            f"&zoom={zoom:.1f}")


def packet_bind(rater, key_sha256):
    """What the page and its export are bound to: the rater, this rubric and this key."""
    return f"rater={rater};rubric={PACKET_RUBRIC};key={key_sha256}"


def packet_page(cards, rater, key_sha256):
    """The masked rating page (HTML) for ``cards``, built on sidewalk-panorama-tools' shared review sheet (#147): saved
    in the browser, timed, and exported as JSON with the rubric's wording and hash. The export's ``verdicts`` map
    item_id to correct / incorrect / cant_tell; join them to key.csv on item_id. ``meta.key_sha256`` names that key."""
    try:
        from sidewalk_panorama_tools.review_sheet import build_card_sheet
    except ImportError as e:
        raise SystemExit("packet needs sidewalk-panorama-tools >= 1.5.0 (this repo pins an older one for training: "
                         "use a separate environment, see docs/mapillary-shadow-2026-12.md)") from e
    intro = (f"<p>{len(cards)} cards. Each is the crop the AI validator sees for a label a person placed on a "
             "Mapillary panorama (camera frame, no tilt correction). The label sits at the <strong>ring in the "
             "centre</strong>; its type is in the card's title.</p>"
             "<p>Judge the ringed spot as you would when labeling in Project Sidewalk: <strong>would you place a "
             "label of this type there?</strong> Something of that type elsewhere in the crop does not count. The zoom "
             "view can hide the ring (<kbd>m</kbd>).</p>"
             "<p>The AI's verdict is not shown, on purpose. Please finish and export before opening the key file.</p>")
    return build_card_sheet(
        sheet=PACKET_SHEET, title="Mapillary labels: is each one correct?", intro_html=intro,
        question="Is this label correct at the ringed spot?",
        verdicts=[("correct", "Correct"), ("incorrect", "Incorrect"), ("cant_tell", "Can't tell")],
        cards=cards, export_label=rater, bind=packet_bind(rater, key_sha256),
        export_meta={"rater": rater, "key_sha256": key_sha256, "seed": SEED}, rubric_version=PACKET_RUBRIC)


def cmd_packet(args):
    """index.html + items/ for a masked review of the crops as served, and the key (the AI verdict and stratum) as
    ``<out>_key.csv`` beside the folder, to open only after rating. Refuses a folder that already holds a page."""
    import hashlib
    import html
    from PIL import Image, ImageDraw
    out = os.path.abspath(os.path.expanduser(args.out))
    if os.path.exists(os.path.join(out, "index.html")):
        raise SystemExit(f"{out} already holds a page: build into a new folder")
    thresholds = parse_thresholds(args.min_accuracy)
    labels = ae.read_labels(os.path.join(args.run, "labels.csv"))
    manifest = pd.read_csv(os.path.join(args.run, "manifest.csv"), dtype=str, keep_default_na=False)
    preds = pd.read_csv(os.path.join(args.run, "predictions.csv"))
    df = score_frame(labels, manifest, preds, load_maps(args.maps), thresholds)
    items = packet_items(df, args.n_agree, args.n_unsure)
    half_px = manifest.set_index("label_uid", verify_integrity=True).crop_half_px.astype(float)
    os.makedirs(os.path.join(out, "items"), exist_ok=True)
    cards, key = [], []
    for i, r in enumerate(items.itertuples(), 1):
        iid = "m" + hashlib.sha256(f"{SEED}:{r.label_uid}".encode()).hexdigest()[:8]
        img = Image.open(os.path.join(args.crops, f"{r.city}_{r.label_id}.webp")).convert("RGB")
        rel, clean = f"items/{i:03d}_{iid}.jpg", f"items/{i:03d}_{iid}_noring.jpg"
        img.save(os.path.join(out, clean), quality=92)
        w, h = img.size
        rad = max(6, w // 40)
        ImageDraw.Draw(img).ellipse([w / 2 - rad, h / 2 - rad, w / 2 + rad, h / 2 + rad], outline=(255, 0, 255),
                                    width=2)
        img.save(os.path.join(out, rel), quality=92)
        nice = NICE[r.label_type]
        url = mapillary_url(r.pano_id, float(r.pano_x) / float(r.pano_width), float(r.pano_y) / float(r.pano_height),
                            half_px[r.label_uid])
        cards.append({"id": iid, "label": f"Card {i}: {nice}", "img": rel, "zoom_img": rel, "zoom_img_clean": clean,
                      "alt": f"Card {i}: street-level crop with a {nice} label ringed at its centre",
                      "aside_html": (f'<p><a href="{html.escape(url)}" target="_blank" rel="noopener">'
                                     f'Panorama on Mapillary (new tab)</a></p>')})
        key.append({"item_id": iid, "label_uid": r.label_uid, "label_type": r.label_type, "stratum": r.stratum,
                    "ai_vote": r.ai_vote, "served_accuracy": r.served_accuracy, "p_correct": r.p_correct,
                    "ref_status": r.ref_status, "human_agree": r.human_agree, "human_disagree": r.human_disagree})
    key_path = out + "_key.csv"
    pd.DataFrame(key).to_csv(key_path, index=False)
    with open(key_path, "rb") as f:
        key_sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(packet_page(cards, args.rater, key_sha))
    print(f"{len(cards)} items -> {out}\nkey {key_path} sha256 {key_sha}")


def packet_table(d, by):
    """Counts per group: the AI's Agrees and how many the rater called correct (Wilson 95%), the same for its Unsures,
    and the share of all items the rater called correct (what always voting Agree would score). Can't tell is left out
    of the shares.

    >>> d = pd.DataFrame({"t": "x", "ai_vote": ["Agree", "Agree", "Unsure"],
    ...                   "verdict": ["correct", "incorrect", "correct"]})
    >>> print(packet_table(d, ["t"])[2])
    | x | 1/2 (0.095-0.905) | 1/1 | 2/3 |
    """
    d = d[d.verdict != "cant_tell"]
    rows = ["| " + " | ".join(by) + " | AI Agree: right (95% CI) | AI Unsure: label correct | all: label correct |",
            "|" + "---|" * (len(by) + 3)]
    for name, g in d.groupby(by, sort=True):
        ok = g.verdict == "correct"
        ag, un = g.ai_vote == "Agree", g.ai_vote == "Unsure"
        lo, hi = ae.wilson(int(ok[ag].sum()), int(ag.sum()))
        agree = f"{ok[ag].sum()}/{ag.sum()} ({lo:.3f}-{hi:.3f})" if ag.any() else "none"
        rows.append("| " + " | ".join(str(x) for x in name) + f" | {agree} | {ok[un].sum()}/{un.sum()} | "
                    f"{ok.sum()}/{len(g)} |")
    return rows


def cmd_packet_score(args):
    """packet.md and packet_ratings.csv from a rated packet's export (JSON) and its key. Who placed the labels is
    counted in packet.md only; RATER_ID (environment, never written) tells the rater's own labels apart. Stops on an
    export rated under another rubric than ``PACKET_RUBRIC`` (SystemExit) or against another key (ValueError)."""
    import hashlib
    from sidewalk_panorama_tools.review_sheet import verify_export
    with open(args.export, encoding="utf-8") as f:
        e = json.load(f)
    key = pd.read_csv(args.key)
    with open(args.key, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    version = (e.get("rubric") or {}).get("version")
    if version != PACKET_RUBRIC:
        raise SystemExit(f"the export was rated under rubric {version!r}, not {PACKET_RUBRIC!r}")
    verify_export(e, ids=list(key.item_id), bind=packet_bind(e["meta"]["rater"], sha))
    key["verdict"] = key.item_id.map(e["verdicts"])
    if key.verdict.isna().any():
        raise SystemExit(f"{int(key.verdict.isna().sum())} items are not rated")
    key["note"] = [e["cards"][i].get("note") or "" for i in key.item_id]
    key["active_s"] = [round(e["timing"]["cards"][i]["active_ms"] / 1000, 1) for i in key.item_id]
    labels = ae.read_labels(os.path.join(args.run, "labels.csv"))[
        ["label_uid", "city", "severity", "tags", "staff_placed"]]
    d = key.merge(labels, on="label_uid", validate="one_to_one")
    own = os.environ.get("RATER_ID")
    d["placed_by"] = np.where(d.staff_placed.astype(int) == 1, "a lead", "anyone else")
    if own:
        users = pd.concat([pd.read_csv(os.path.join(args.run, "rawlabels", f"{c}.csv"), usecols=["label_id", "user_id"])
                           .assign(city=c) for c in d.city.unique()])
        mine = set((users.city + ":" + users.label_id.astype(str))[users.user_id == own])
        d.loc[d.label_uid.isin(mine), "placed_by"] = "the rater"
    d["severity"] = pd.to_numeric(d.severity, errors="coerce").map(lambda v: "none" if pd.isna(v) else str(int(v)))
    tags = d.assign(tag=[(json.loads(t) or ["(no tag)"]) if str(t).startswith("[") else ["(no tag)"] for t in d.tags])
    L = ["# Masked packet: the AI's votes against the rater", "",
         f"{len(d)} items; key sha256 `{sha}`; export {e['exported_at']}; {e['timing']['active_ms_total'] / 60000:.0f} "
         "active minutes. Written by `mapillary_shadow.py packet-score`."]
    for title, frame, by in (("Label type and stratum", d, ["label_type", "stratum"]), ("Label type", d, ["label_type"]),
                             ("Who placed the label", d, ["label_type", "placed_by"]),
                             ("City", d, ["label_type", "city"]), ("Severity", d, ["label_type", "severity"]),
                             ("Tag (an item counts once per tag)", tags.explode("tag"), ["label_type", "tag"])):
        L += ["", f"## {title}", ""] + packet_table(frame, by)
    with open(os.path.join(args.out, "packet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    d[["item_id", "label_uid", "label_type", "stratum", "ai_vote", "served_accuracy", "p_correct", "human_agree",
       "human_disagree", "verdict", "note", "active_s"]].to_csv(os.path.join(args.out, "packet_ratings.csv"), index=False)
    print("\n".join(L))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="labels.csv, stage_files.txt, labels_levelled.csv and the inventory")
    s.add_argument("--rawlabels", required=True)
    s.add_argument("--cities", default=",".join(CITIES))
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_select)
    sc = sub.add_parser("score", help="predictions per label type with each type's round-3 best checkpoint (GPU)")
    sc.add_argument("--run", required=True)
    sc.add_argument("--manifest", default="manifest.csv", help="relative to --run")
    sc.add_argument("--checkpoints", required=True, help="retrain-2026-10 directory (<Type>/dinov2/...)")
    sc.add_argument("--out", default="predictions.csv", help="relative to --run")
    sc.set_defaults(func=cmd_score)
    r = sub.add_parser("report", help="tables.md, per_label.csv and classes.json")
    r.add_argument("--run", required=True)
    r.add_argument("--maps", required=True, help="sidewalk-ai-api accuracy_mappings directory")
    r.add_argument("--min-accuracy", required=True, help="city=threshold,... (SidewalkWebpage cityparams.conf)")
    r.add_argument("--out", required=True)
    r.add_argument("--n-boot", type=int, default=1000)
    r.set_defaults(func=cmd_report)
    k = sub.add_parser("packet", help="masked review page (writes street imagery: put --out outside the repo)")
    k.add_argument("--run", required=True)
    k.add_argument("--crops", required=True, help="the run's crops/ directory (served crops)")
    k.add_argument("--maps", required=True)
    k.add_argument("--min-accuracy", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--rater", default="rater1", help="names the export and the saved answers")
    k.add_argument("--n-agree", type=int, default=25)
    k.add_argument("--n-unsure", type=int, default=10)
    k.set_defaults(func=cmd_packet)
    ks = sub.add_parser("packet-score", help="the AI's votes against a rated packet's export")
    ks.add_argument("--export", required=True, help="the rating page's JSON export")
    ks.add_argument("--key", required=True)
    ks.add_argument("--run", required=True)
    ks.add_argument("--out", required=True)
    ks.set_defaults(func=cmd_packet_score)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
