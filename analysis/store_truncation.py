"""Truncated pano-store files (issue #144): which training rows and which staged panoramas are affected.

Some store files are 13312x6656 while the pano's recorded size (``pano_width``/``pano_height`` in rawLabels) is
16384x8192: the file is the top-left 26x13 tiles of the 32x16 tile grid (sidewalk-auto-labeler#238). It passes
``data_generation.read_store_panorama``'s 2:1 check, so it is stretched to 8192x4096 and every crop cut from it is
mis-framed. This script counts the damage without decoding any image (JPEG headers only).

Subcommands::

    # Training rows: every round's split.csv records the decoded size (pano_native_w/h); rawLabels has the recorded one.
    python analysis/store_truncation.py rows --data /gscratch/makelab/jfroehli/sidewalk-validator-ai/retrain-2026-10 \\
        --rawlabels /gscratch/makelab/jfroehli/sidewalk-validator-ai/rawlabels --out RUN/rows
    # Store copies: header-only census of every .jpg under each <store>/<city>/<xx>/<pano_id>.jpg
    python analysis/store_truncation.py store --store STAGE1 --store STAGE2 --rawlabels RAWLABELS --out RUN/store.csv

Outputs are keyed on ``(city, pano_id)`` or ``label_uid`` (``city:label_id``): a label_id alone is per-city.

Classes (``size_status``):

- ``ok``: decoded size equals the recorded size.
- ``truncated_13of16``: 13312x6656 for a 16384x8192 pano, the #238 pattern.
- ``mismatch_other``: any other difference.
- ``no_record``: no recorded size for the pano (not in rawLabels, or blank).
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

TRUNC_NATIVE = (13312, 6656)
FULL_RECORDED = (16384, 8192)
TYPES = ["CurbRamp", "NoCurbRamp", "Obstacle", "SurfaceProblem", "Crosswalk"]


def size_status(native_w, native_h, rec_w, rec_h):
    """Classify one pano by its decoded and recorded sizes.

    >>> size_status(13312, 6656, 16384, 8192)
    'truncated_13of16'
    >>> size_status(13312, 6656, 13312, 6656)
    'ok'
    >>> size_status(16384, 8192, None, None)
    'no_record'
    """
    if rec_w is None or rec_h is None or pd.isna(rec_w) or pd.isna(rec_h):
        return "no_record"
    if pd.isna(native_w) or pd.isna(native_h):
        return "no_record"
    nw, nh, rw, rh = int(native_w), int(native_h), int(rec_w), int(rec_h)
    if (nw, nh) == (rw, rh):
        return "ok"
    if (nw, nh) == TRUNC_NATIVE and (rw, rh) == FULL_RECORDED:
        return "truncated_13of16"
    return "mismatch_other"


def recorded_sizes(rawlabels_dir):
    """``(city, pano_id) -> pano_width, pano_height, n_sizes`` from every ``<city>.csv`` in a rawLabels snapshot.

    ``n_sizes`` > 1 means the pano's labels disagree on its size; the most common size is kept.
    """
    frames = []
    for path in sorted(glob.glob(os.path.join(rawlabels_dir, "*.csv"))):
        city = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_csv(path, usecols=["label_id", "pano_id", "pano_width", "pano_height"],
                         dtype={"pano_id": str}, low_memory=False)
        df["city"] = city
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    sizes = (raw.dropna(subset=["pano_width", "pano_height"])
             .groupby(["city", "pano_id", "pano_width", "pano_height"]).size().rename("n").reset_index())
    n_sizes = sizes.groupby(["city", "pano_id"]).size().rename("n_sizes")
    best = (sizes.sort_values("n", ascending=False).drop_duplicates(["city", "pano_id"])
            .drop(columns="n").set_index(["city", "pano_id"]).join(n_sizes).reset_index())
    labels = raw[["city", "label_id", "pano_width", "pano_height"]].rename(
        columns={"pano_width": "label_pano_width", "pano_height": "label_pano_height"})
    labels["label_uid"] = labels["city"] + ":" + labels["label_id"].astype(str)
    assert labels["label_uid"].is_unique, "label_uid (city:label_id) must be unique across the snapshot"
    return best, labels


def cmd_rows(args):
    """Per training row of each type's split.csv: decoded vs recorded size, then counts per type x city x split x class."""
    _, labels = recorded_sizes(args.rawlabels)
    os.makedirs(args.out, exist_ok=True)
    allrows = []
    for t in TYPES:
        path = os.path.join(args.data, t, "split.csv")
        if not os.path.exists(path):
            print(f"{t}: no split.csv, skipped")
            continue
        s = pd.read_csv(path, dtype={"pano_id": str}, low_memory=False)
        s = s.merge(labels[["label_uid", "label_pano_width", "label_pano_height"]], on="label_uid", how="left",
                    validate="one_to_one")
        s["size_status"] = [size_status(a, b, c, d) for a, b, c, d in
                            zip(s.pano_native_w, s.pano_native_h, s.label_pano_width, s.label_pano_height)]
        s["label_type"] = t
        allrows.append(s[["label_uid", "city", "pano_id", "label_type", "label_class", "split", "pano_source",
                          "pano_native_w", "pano_native_h", "label_pano_width", "label_pano_height", "size_status",
                          "crop_path"]])
    rows = pd.concat(allrows, ignore_index=True)
    rows.to_csv(os.path.join(args.out, "rows.csv"), index=False)
    by_type = rows.pivot_table(index=["label_type", "split"], columns="size_status", values="label_uid",
                               aggfunc="count", fill_value=0)
    by_city = rows.pivot_table(index=["city"], columns="size_status", values="label_uid", aggfunc="count",
                               fill_value=0)
    by_class = rows.pivot_table(index=["label_type", "label_class"], columns="size_status", values="label_uid",
                                aggfunc="count", fill_value=0)
    pairs = (rows.groupby(["pano_native_w", "pano_native_h", "label_pano_width", "label_pano_height"], dropna=False)
             .agg(rows=("label_uid", "count"), panos=("pano_id", "nunique")).reset_index())
    pairs.to_csv(os.path.join(args.out, "size_pairs.csv"), index=False)
    print(pairs.to_string())
    by_type.to_csv(os.path.join(args.out, "by_type_split.csv"))
    by_city.to_csv(os.path.join(args.out, "by_city.csv"))
    by_class.to_csv(os.path.join(args.out, "by_type_class.csv"))
    summary = {"rows": len(rows), "status": rows["size_status"].value_counts().to_dict(),
               "panos_truncated": int(rows.loc[rows.size_status == "truncated_13of16", ["city", "pano_id"]]
                                      .drop_duplicates().shape[0]),
               "data": os.path.abspath(args.data), "rawlabels": os.path.abspath(args.rawlabels)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(by_type.to_string())
    print(by_city[by_city.drop(columns=[c for c in ["ok"] if c in by_city], errors="ignore").sum(axis=1) > 0]
          .to_string())


def auc(y, s):
    """ROC AUC by the rank-sum formula (ties get average ranks); NaN when a class is empty.

    >>> auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])
    1.0
    >>> auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
    0.5
    """
    import numpy as np
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cmd_impact(args):
    """Does dropping the size-mismatch rows move a type's reported test AUC? Paired pano-clustered bootstrap.

    Each replicate resamples panos with replacement within city (the fixed-city design: truncation is a per-city
    ingestion defect, not a city random effect), then computes the AUC on all resampled rows and on the resampled rows
    without a size mismatch; the interval is for that difference. Also reports, per class, the mean p_correct on
    flagged vs unflagged rows (does a mis-framed crop push the score one way?).
    """
    import numpy as np
    rows = pd.read_csv(os.path.join(args.rows, "rows.csv"), dtype={"pano_id": str}, low_memory=False)
    rng = np.random.default_rng(args.seed)
    out = []
    for t in TYPES:
        pred_path = os.path.join(args.data, t, args.predictions)
        if not os.path.exists(pred_path):
            continue
        p = pd.read_csv(pred_path)
        p = p[p["split"] == "test"]
        d = p.merge(rows[rows.label_type == t][["label_uid", "city", "pano_id", "size_status"]], on="label_uid",
                    how="left", validate="one_to_one")
        d["y"] = (d["true"] == "correct").astype(int)
        d["flag"] = d["size_status"].isin(["truncated_13of16", "mismatch_other"])
        base = {"label_type": t, "n_test": len(d), "n_flagged": int(d.flag.sum()),
                "n_flagged_correct": int((d.flag & (d.y == 1)).sum()),
                "auc_all": auc(d.y, d.p_correct), "auc_unflagged": auc(d.y[~d.flag], d.p_correct[~d.flag]),
                "auc_flagged": auc(d.y[d.flag], d.p_correct[d.flag])}
        for cls, yv in (("correct", 1), ("incorrect", 0)):
            base[f"mean_p_{cls}_flagged"] = float(d.p_correct[d.flag & (d.y == yv)].mean())
            base[f"mean_p_{cls}_unflagged"] = float(d.p_correct[~d.flag & (d.y == yv)].mean())
        if d.flag.sum() == 0:
            base.update(delta=0.0, delta_lo=0.0, delta_hi=0.0)
            out.append(base)
            continue
        groups = {c: g.groupby("pano_id").indices for c, g in d.groupby("city")}
        city_idx = {c: d.index[d.city == c].to_numpy() for c in groups}
        deltas = []
        for _ in range(args.boot):
            take = []
            for c, gi in groups.items():
                panos = list(gi.values())
                pick = rng.integers(0, len(panos), len(panos))
                base_idx = city_idx[c]
                take.extend(base_idx[i] for j in pick for i in panos[j])
            b = d.loc[take]
            deltas.append(auc(b.y, b.p_correct) - auc(b.y[~b.flag], b.p_correct[~b.flag]))
        deltas = np.array([x for x in deltas if not np.isnan(x)])
        base.update(delta=base["auc_all"] - base["auc_unflagged"], delta_lo=float(np.quantile(deltas, 0.025)),
                    delta_hi=float(np.quantile(deltas, 0.975)), boot=len(deltas))
        out.append(base)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(args.rows, f"impact_{os.path.splitext(args.predictions)[0]}.csv"), index=False)
    print(res.to_string())


def jpeg_size(path):
    """Width and height from the JPEG header, without decoding the image (PIL reads the header lazily)."""
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def cmd_store(args):
    """Header-only census of store copies: one row per (store, city, pano_id) with sizes, mtime and bytes."""
    best, _ = recorded_sizes(args.rawlabels)
    # A plain dict: .loc on an unsorted MultiIndex made the first census run out of time.
    assert not best.duplicated(["city", "pano_id"]).any(), "recorded sizes not unique per (city, pano_id)"
    rec = {(c, p): (w, h, n) for c, p, w, h, n in
           best[["city", "pano_id", "pano_width", "pano_height", "n_sizes"]].itertuples(index=False)}
    out = []
    for store in args.store:
        for path in glob.iglob(os.path.join(store, "*", "*", "*.jpg")):
            city = path.split(os.sep)[-3]
            pano_id = os.path.splitext(os.path.basename(path))[0]
            st = os.stat(path)
            try:
                w, h = jpeg_size(path)
            except (OSError, SyntaxError, ValueError) as e:  # unreadable header: record it, don't stop the census
                w = h = None
                print(f"unreadable {path}: {type(e).__name__}", file=sys.stderr)
            rw, rh, nsz = rec.get((city, pano_id), (None, None, None))
            out.append({"store": store, "city": city, "pano_id": pano_id, "native_w": w, "native_h": h,
                        "recorded_w": rw, "recorded_h": rh, "n_recorded_sizes": nsz,
                        "mtime": pd.Timestamp(st.st_mtime, unit="s", tz="UTC").isoformat(), "file_bytes": st.st_size,
                        "size_status": size_status(w, h, rw, rh)})
            if len(out) % 5000 == 0:
                print(f"{len(out)} files", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(args.out, index=False)
    print(df.groupby(["city", "size_status"]).size().unstack(fill_value=0).to_string())
    genuine = df[(df.native_w == TRUNC_NATIVE[0]) & (df.native_h == TRUNC_NATIVE[1]) & (df.size_status == "ok")]
    print(f"genuine 13312x6656 (recorded the same): {len(genuine)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--data", required=True)
    r.add_argument("--rawlabels", required=True)
    r.add_argument("--out", required=True)
    s = sub.add_parser("store")
    s.add_argument("--store", action="append", required=True)
    s.add_argument("--rawlabels", required=True)
    s.add_argument("--out", required=True)
    i = sub.add_parser("impact")
    i.add_argument("--data", required=True)
    i.add_argument("--rows", required=True, help="the rows subcommand's --out directory")
    i.add_argument("--predictions", default="predictions.csv")
    i.add_argument("--boot", type=int, default=2000)
    i.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    {"rows": cmd_rows, "store": cmd_store, "impact": cmd_impact}[a.cmd](a)


if __name__ == "__main__":
    main()
