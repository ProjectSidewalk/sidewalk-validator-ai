"""Tests for analysis/crop_constant_sweep.py and its two klone launchers (issue #21). CPU only, synthetic data, no
network: a fake panorama reader and renderer stand in for the store and the torch render, so nothing here needs a
GPU, torch or the panorama store."""
import copy
import datetime
import doctest
import json
import os
import shutil
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import crop_pose
import data_generation as dg
from analysis import crop_constant_sweep as cc

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ("CurbRamp", "SurfaceProblem")
SPLIT_COLS = ["label_uid", "city", "label_id", "pano_id", "label_type", "label_class", "class_source", "author",
              "human_agree", "human_disagree", "severity", "tags", "high_quality_user", "image_capture_date",
              "pano_source", "pano_path", "pano_native_w", "pano_native_h", "camera_pitch", "camera_roll",
              "tilt_applied", "tilt_beta", "depth_m", "crop_half_px", "clipped", "hard", "crop_path", "status", "split"]
NATIVE = (16384, 8192)


def test_doctests():
    res = doctest.testmod(cc)
    assert res.failed == 0 and res.attempted > 0


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic round 3: split files, rawLabels, generation records, stored crops; a fake reader and renderer
# ---------------------------------------------------------------------------------------------------------------------

def fake_view(x_norm, y_norm):
    """A deterministic 2048 x 2048 view that differs by label, smooth enough for WebP."""
    i = np.arange(dg.VIEW_SIZE, dtype=np.int64)
    base = (np.add.outer(i, i) // 16 + int(x_norm * 997) + int(y_norm * 331)) % 256
    return np.stack([base, base[::-1], base.T], -1).astype(np.uint8)


class FakeRender:
    def __init__(self):
        self.calls = []

    def __call__(self, pano_rgb, x_norm, y_norm, camera_pitch=None, camera_roll=None, apply_tilt=True, beta=0.95,
                 device=None):
        self.calls.append((x_norm, y_norm, camera_pitch, camera_roll, apply_tilt, beta, device))
        return fake_view(x_norm, y_norm), apply_tilt


class FakeReader:
    """``read_store_panorama``'s contract: ``no_pano`` for a pano id starting MISS, a native size of 8192 x 4096
    (not the recorded 16384 x 8192) for one starting SMALL."""

    def __init__(self):
        self.calls = []

    def __call__(self, store, city, pano_id):
        self.calls.append((store, city, pano_id))
        path = dg.pano_store_path(store, city, pano_id)
        if pano_id.startswith("MISS"):
            return "no_pano", {"pano_path": None, "pano_native_w": None, "pano_native_h": None}
        w, h = (8192, 4096) if pano_id.startswith("SMALL") else NATIVE
        return np.zeros((4, 8, 3), np.uint8), {"pano_path": path, "pano_native_w": w, "pano_native_h": h}


def make_round3(root, panos=None, labels_per_pano=3, write_stored=True):
    """``<root>/<Type>/split.csv``, ``generation_run.json``, the stored round-3 crops, and ``<root>/rawlabels``.

    ``panos`` maps a type to its ``(city, pano_id)`` list. The first label's recorded ``crop_half_px`` is one more
    than ``int(6100 / depth_m)`` (round 3 has 17 such rows), so a re-cut that recomputes 6100 instead of reading the
    record would show."""
    panos = panos or {"CurbRamp": [("pub-a", "AApano1"), ("pub-a", "ABpano2"), ("secret-town", "BBpano3"),
                                   ("secret-town", "MISSpano4")],
                      "SurfaceProblem": [("pub-a", "CCpano5"), ("secret-town", "SMALLpano6"),
                                         ("pub-a", "DDpano7")]}
    raw = {}
    n = 0
    splits = ["train", "val", "test", "test_heldout"]
    for t, plist in panos.items():
        rows = []
        for city, pano in plist:
            for j in range(labels_per_pano):
                n += 1
                lid = str(1000 + n)
                depth = round(6.0 + (n * 1.37) % 20, 4)
                half = int(6100 / depth) + (1 if n == 1 else 0)
                x, y = 1000 + 400 * j + n, 4300 + 37 * n
                rows.append({
                    "label_uid": f"{city}:{lid}", "city": city, "label_id": lid, "pano_id": pano, "label_type": t,
                    "label_class": "incorrect" if n % 2 else "correct", "class_source": "margin", "author": "human",
                    "human_agree": 3, "human_disagree": 0, "severity": 1 + n % 3, "tags": '["narrow"]',
                    "high_quality_user": True, "image_capture_date": "2019-05", "pano_source": "gsv",
                    "pano_path": f"/stores/r3/{t}/{city}/{pano[:2]}/{pano}.jpg", "pano_native_w": NATIVE[0],
                    "pano_native_h": NATIVE[1], "camera_pitch": 1.25, "camera_roll": "", "tilt_applied": 1,
                    "tilt_beta": 0.95, "depth_m": depth, "crop_half_px": half, "clipped": 0, "hard": 0,
                    "crop_path": f"{'incorrect' if n % 2 else 'correct'}/{city}_{lid}.webp", "status": "ok",
                    "split": splits[n % 4]})
                raw.setdefault(city, []).append({"label_id": lid, "pano_id": pano, "pano_x": x, "pano_y": y,
                                                 "pano_width": NATIVE[0], "pano_height": NATIVE[1]})
        df = pd.DataFrame(rows, columns=SPLIT_COLS)
        os.makedirs(os.path.join(root, t), exist_ok=True)
        df.to_csv(os.path.join(root, t, "split.csv"), index=False)
        with open(os.path.join(root, t, "generation_run.json"), "w") as f:
            json.dump({"label_type": t, "tilt_beta": 0.95, "depth_encoder": "vitb", "depth_dataset": "vkitti",
                       "renderer": "torch", "package_source": "pkg@abc",
                       "settings": {"tilt_beta": 0.95, "depth_encoder": "vitb", "depth_dataset": "vkitti",
                                    "renderer": "torch", "package_source": "pkg@abc"}, "seed": 42}, f)
    os.makedirs(os.path.join(root, "rawlabels"), exist_ok=True)
    for city, rr in raw.items():
        pd.DataFrame(rr).to_csv(os.path.join(root, "rawlabels", f"{city}.csv"), index=False)
    with open(os.path.join(root, "deployment_priors.json"), "w") as f:
        json.dump({"CurbRamp": {}}, f)
    frame = cc.load_frame(root, os.path.join(root, "rawlabels"), tuple(panos))
    if write_stored:
        for r in frame.to_dict("records"):
            view = fake_view(r["pano_x"] / r["pano_width"], r["pano_y"] / r["pano_height"])
            crop, _, _ = dg.centre_crop(view, int(r["crop_half_px"]))
            dg.save_webp(crop, os.path.join(root, r["label_type"], r["crop_path"]))
    return frame


@pytest.fixture
def r3(tmp_path):
    root = str(tmp_path / "round3")
    frame = make_round3(root)
    return root, frame


def run_recrop(root, frame, work, max_labels=1000, **kw):
    render, reader = kw.pop("render", FakeRender()), kw.pop("pano_reader", FakeReader())
    plan = cc.chunk_plan(frame, max_labels)
    for k in sorted(plan.unique()):
        cc.recrop(frame, work, k, max_labels, pano_store=kw.get("pano_store"), stored_root=root, device=None,
                  pano_reader=reader, render=render)
    return render, reader


# ---------------------------------------------------------------------------------------------------------------------
# Chunks and the stage list
# ---------------------------------------------------------------------------------------------------------------------

def test_chunk_plan_keeps_a_panorama_whole_and_respects_the_cap(r3):
    _, frame = r3
    plan = cc.chunk_plan(frame, 7)
    assert plan.index.equals(frame.index)
    per_pano = frame.assign(c=plan).groupby(["city", "pano_id"]).c.nunique()
    assert (per_pano == 1).all()                                     # one read per panorama
    assert frame.assign(c=plan).groupby("c").size().max() <= 7
    assert cc.chunk_plan(frame.sample(frac=1, random_state=3), 7).sort_index().equals(plan.sort_index())
    with pytest.raises(ValueError, match="more labels than"):
        cc.chunk_plan(frame, 2)                                      # a panorama holds 3 labels


def test_chunk_size_fits_the_time_limit_at_the_slow_rate():
    """chunk labels x 3.5 s x 1.5 must fit inside --time, so a slow node does not time out in a requeue loop."""
    assert cc.parse_time("8:00:00") == 28800 and cc.parse_time("1-02:00:00") == 93600
    assert cc.parse_time("30:00") == 1800
    cap = cc.max_labels_for("8:00:00")
    assert cap * cc.SLOW_SECONDS_PER_LABEL * cc.TIME_MARGIN <= 28800
    assert (cap + 1) * cc.SLOW_SECONDS_PER_LABEL * cc.TIME_MARGIN > 28800
    assert cc.SLOW_SECONDS_PER_LABEL == 3.5 and cc.TIME_MARGIN == 1.5


def test_stage_list_is_deduplicated_store_relative(r3, tmp_path):
    root, frame = r3
    files = cc.stage_files(frame)
    assert files == sorted(set(files))
    assert len(files) == frame[["city", "pano_id"]].drop_duplicates().shape[0]
    assert "pub-a/AA/AApano1.jpg" in files and all(not f.startswith("/") for f in files)
    store = tmp_path / "store" / "pub-a" / "AA"
    store.mkdir(parents=True)
    (store / "AApano1.jpg").write_bytes(b"x")
    present = cc.present_in_store(files, str(tmp_path / "store"))
    assert present == {"pub-a/AA/AApano1.jpg"}


# ---------------------------------------------------------------------------------------------------------------------
# recrop
# ---------------------------------------------------------------------------------------------------------------------

def test_recrop_cuts_three_crops_from_one_render_sized_from_the_recorded_depth(r3, tmp_path):
    root, frame = r3
    work = str(tmp_path / "w")
    render, reader = run_recrop(root, frame, work, max_labels=6)
    rec = cc.load_recrop(work)
    assert rec.label_uid.is_unique and set(rec.label_uid) == set(frame.label_uid)
    ok = rec[rec.status == "ok"].merge(frame[["label_uid", "depth_m", "crop_half_px", "crop_path"]],
                                       on="label_uid", validate="one_to_one")
    assert len(render.calls) == len(ok)                             # one render per label, three crops from it
    read_panos = [(c, p) for _, c, p in reader.calls]
    assert len(read_panos) == len(set(read_panos))                  # one read per panorama
    assert (ok.half_4000 == (4000 / ok.depth_m).astype(int)).all()
    assert (ok.half_8000 == (8000 / ok.depth_m).astype(int)).all()
    assert (ok.half_6100 == ok.crop_half_px).all()                  # the recorded size, not a recomputed one
    first = ok.sort_values("label_uid").iloc[0]
    assert (ok.half_6100_recut == (6100 / ok.depth_m).astype(int)).all()
    assert (ok.half_6100 != ok.half_6100_recut).sum() == 1          # the planted +1 row
    for c in cc.ARMS:
        for r in ok.itertuples():
            assert os.path.exists(os.path.join(cc.arm_dir(work, c), r.label_type, r.crop_path))
    assert (ok.parity_mad < 0.5).all()                              # same view, same encode: near-identical
    assert first.renderer == "numpy"


def test_recrop_resumes_without_rendering_again(r3, tmp_path):
    root, frame = r3
    work = str(tmp_path / "w")
    run_recrop(root, frame, work)
    before = cc.load_recrop(work)
    render, _ = run_recrop(root, frame, work)
    assert render.calls == []
    pd.testing.assert_frame_equal(cc.load_recrop(work), before)


def test_recrop_retries_errors_and_drops_a_cut_off_line(r3, tmp_path):
    root, frame = r3
    work = str(tmp_path / "w")
    boom = FakeRender()

    def flaky(*a, **k):
        if len(boom.calls) == 0:
            boom.calls.append("boom")
            raise RuntimeError("transient")
        return FakeRender()(*a, **k)
    run_recrop(root, frame, work, render=flaky)
    rec = cc.load_recrop(work)
    assert rec.status.str.startswith("error:").sum() == 1
    path = os.path.join(work, "recrop", "chunk_0000.csv")
    with open(path, "a") as f:
        f.write("pub-a:9999,CurbRamp,o")                            # a write cut off by a preemption
    run_recrop(root, frame, work)
    rec = cc.load_recrop(work)
    assert not rec.status.str.startswith("error:").any() and "pub-a:9999" not in set(rec.label_uid)


def test_recrop_uses_crop_pose_and_centre_crop_not_an_inline_formula(r3, tmp_path, monkeypatch):
    root, frame = r3
    calls = {"rig": 0, "centre": 0, "pose": 0}
    real_rig, real_centre, real_pose = crop_pose.rig_y_norm, dg.centre_crop, crop_pose.pose_for_row

    def rig(y, pose):
        calls["rig"] += 1
        return real_rig(y, pose)

    def centre(view, half):
        calls["centre"] += 1
        return real_centre(view, half)

    def pose(row, beta, rot=None):
        calls["pose"] += 1
        assert beta == 0.95
        return real_pose(row, beta, rot)
    monkeypatch.setattr(crop_pose, "rig_y_norm", rig)
    monkeypatch.setattr(dg, "centre_crop", centre)
    monkeypatch.setattr(crop_pose, "pose_for_row", pose)
    run_recrop(root, frame, str(tmp_path / "w"))
    n_ok = int((cc.load_recrop(str(tmp_path / "w")).status == "ok").sum())
    assert calls["rig"] >= n_ok and calls["pose"] >= n_ok
    assert calls["centre"] == 3 * n_ok                              # 6100 directly, 4000 and 8000 via depth_sized_crop


def test_recrop_passes_the_pose_to_the_renderer_as_data_generation_does(r3, tmp_path):
    root, frame = r3
    render, _ = run_recrop(root, frame, str(tmp_path / "w"))
    x, y, pitch, roll, tilt, beta, device = render.calls[0]
    assert pitch == 1.25 and roll is None and tilt is True and beta == 0.95 and device is None


def test_pano_store_override_and_recorded_store_root(r3, tmp_path):
    root, frame = r3
    _, reader = run_recrop(root, frame, str(tmp_path / "a"))
    assert {s for s, _, _ in reader.calls} == {"/stores/r3/CurbRamp", "/stores/r3/SurfaceProblem"}
    _, reader = run_recrop(root, frame, str(tmp_path / "b"), pano_store="/scrubbed/store")
    assert {s for s, _, _ in reader.calls} == {"/scrubbed/store"}
    rec = cc.load_recrop(str(tmp_path / "b"))
    assert set(rec.store_root) == {"/stores/r3/CurbRamp", "/stores/r3/SurfaceProblem"}   # parity reported per store


def test_a_native_size_mismatch_and_a_missing_panorama_are_lost(r3, tmp_path):
    root, frame = r3
    work = str(tmp_path / "w")
    run_recrop(root, frame, work)
    rec = cc.load_recrop(work).set_index("label_uid")
    small = frame[frame.pano_id.str.startswith("SMALL")].label_uid
    miss = frame[frame.pano_id.str.startswith("MISS")].label_uid
    assert (rec.loc[small, "status"] == "native_mismatch").all() and not rec.loc[small, "native_match"].any()
    assert (rec.loc[miss, "status"] == "no_pano").all()
    for c in cc.ARMS:                                                 # no crop for a lost row in any arm
        for r in frame[frame.label_uid.isin(set(small) | set(miss))].itertuples():
            assert not os.path.exists(os.path.join(cc.arm_dir(work, c), r.label_type, r.crop_path))


def test_a_missing_stored_crop_fails_parity_rather_than_passing_it(r3, tmp_path):
    root, frame = r3
    victim = frame[frame.status == "ok"].iloc[0]
    os.remove(os.path.join(root, victim.label_type, victim.crop_path))
    run_recrop(root, frame, str(tmp_path / "w"))
    rec = cc.load_recrop(str(tmp_path / "w")).set_index("label_uid")
    assert np.isinf(rec.loc[victim.label_uid, "parity_mad"])


# ---------------------------------------------------------------------------------------------------------------------
# Gates and the arm directories
# ---------------------------------------------------------------------------------------------------------------------

def _rec(n, lost=(), split=None, types=("CurbRamp",)):
    rows = []
    for t in types:
        for i in range(n):
            s = (split or (lambda i: "train"))(i)
            rows.append({"label_uid": f"c:{t}{i}", "label_type": t, "split": s,
                         "status": "no_pano" if i in lost else "ok"})
    return pd.DataFrame(rows)


def test_g2_row_loss_boundaries():
    def split(i):
        return "test" if i < 100 else "train"
    rec = _rec(1000, lost={500, 501, 502, 503, 504}, split=split)      # 0.5 % of the type: passes
    frame = rec[["label_uid", "label_type", "split"]]
    assert cc.gate_g2(frame, rec)["passed"]
    rec = _rec(1000, lost={500, 501, 502, 503, 504, 505}, split=split)  # 0.6 %
    assert not cc.gate_g2(frame, rec)["passed"]
    rec = _rec(1000, lost={0}, split=split)                             # 1 of 100 test rows: 1 %, passes
    assert cc.gate_g2(frame, rec)["passed"]
    rec = _rec(1000, lost={0, 1}, split=split)                          # 2 % of test
    g = cc.gate_g2(frame, rec)
    assert not g["passed"] and not g["by_type"]["CurbRamp"]["test"]["passed"]


def test_g2_counts_held_out_rows_and_refuses_an_incomplete_recrop():
    def split(i):
        return "test_heldout" if i < 50 else "train"
    rec = _rec(1000, lost={0}, split=split)                              # 1 of 50 held-out rows: 2 %
    frame = rec[["label_uid", "label_type", "split"]]
    assert not cc.gate_g2(frame, rec)["passed"]
    g = cc.gate_g2(frame, rec.iloc[1:])                                  # a row never attempted
    assert not g["passed"] and g["not_attempted"] == 1


def test_g2_refuses_a_row_never_attempted_even_within_the_allowance():
    rec = _rec(1000)
    frame = rec[["label_uid", "label_type", "split"]]
    g = cc.gate_g2(frame, rec.iloc[1:])                                  # 0.1 % of the type, all of it unattempted
    assert g["by_type"]["CurbRamp"]["passed"] and g["not_attempted"] == 1 and not g["passed"]


def test_load_recrop_prefers_an_ok_row_over_a_stale_error_in_a_later_file(tmp_path):
    work = str(tmp_path)
    os.makedirs(os.path.join(work, "recrop"))
    base = {f: "" for f in cc.RECROP_FIELDS}
    rows = {0: [{**base, "label_uid": "c:1", "status": "ok"}, {**base, "label_uid": "c:2", "status": "error:x"}],
            1: [{**base, "label_uid": "c:1", "status": "error:old"}, {**base, "label_uid": "c:2", "status": "ok"},
                {**base, "label_uid": "c:3", "status": "error:a"}, {**base, "label_uid": "c:3", "status": "no_pano"}]}
    for k, rr in rows.items():
        pd.DataFrame(rr, columns=cc.RECROP_FIELDS).to_csv(cc.chunk_path(work, k), index=False)
    rec = cc.load_recrop(work).set_index("label_uid").status
    assert rec.to_dict() == {"c:1": "ok", "c:2": "ok", "c:3": "no_pano"}


# ---------------------------------------------------------------------------------------------------------------------
# preflight (G0) and the gates command
# ---------------------------------------------------------------------------------------------------------------------

def _store(tmp_path, panos, missing=()):
    store = str(tmp_path / "store")
    os.makedirs(store, exist_ok=True)
    with open(os.path.join(store, dg.PANO_STORE_MARKER), "w") as f:
        f.write("test store\n")
    for c, p in panos:
        if p not in missing:
            path = dg.pano_store_path(store, c, p)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").close()
    return store


def _preflight(root, store, **kw):
    pins, _ = cc.da.input_pins(root, os.path.join(root, "rawlabels"), ("CurbRamp",))
    args = {"package": lambda: "pkg@abc", "versions": {k: "1" for k in cc.REQUIRED_VERSIONS}, "expected_pins": pins}
    args.update(kw)
    return cc.preflight(root, os.path.join(root, "rawlabels"), ("CurbRamp",), store, **args)


@pytest.fixture
def r3_400(tmp_path):
    root = str(tmp_path / "r3")
    panos = {"CurbRamp": [("pub-a", f"AA{i:04d}") for i in range(400)]}
    make_round3(root, panos=panos, labels_per_pano=1, write_stored=False)
    return root, panos["CurbRamp"]


def test_preflight_passes_a_matching_round3_and_store(r3_400, tmp_path):
    root, panos = r3_400
    rec = _preflight(root, _store(tmp_path, panos))
    assert rec["g0"]["passed"] and rec["store"]["passed"] and rec["store"]["missing_panoramas"] == 0
    assert rec["package_source"] == {"now": "pkg@abc", "round3": {"CurbRamp": "pkg@abc"}}


def test_preflight_refuses_a_pin_mismatch(r3_400, tmp_path):
    root, panos = r3_400
    pins, _ = cc.da.input_pins(root, os.path.join(root, "rawlabels"), ("CurbRamp",))
    bad = {k: ("0" * 64 if i == 0 else v) for i, (k, v) in enumerate(pins.items())}
    rec = _preflight(root, _store(tmp_path, panos), expected_pins=bad)
    assert not rec["g0"]["passed"] and "pins" in rec["g0"]["failures"][0]


def test_preflight_refuses_another_panorama_tools_commit(r3_400, tmp_path):
    root, panos = r3_400
    rec = _preflight(root, _store(tmp_path, panos), package=lambda: "pkg@def")
    assert not rec["g0"]["passed"] and "sidewalk-panorama-tools" in rec["g0"]["failures"][0]


def test_preflight_refuses_unrecorded_versions(r3_400, tmp_path):
    root, panos = r3_400
    rec = _preflight(root, _store(tmp_path, panos), versions={"torch": "2.5.1"})
    assert not rec["g0"]["passed"] and "versions not recorded" in rec["g0"]["failures"][0]


def test_preflight_tolerates_missing_panoramas_only_within_g2(r3_400, tmp_path):
    root, panos = r3_400
    one = _preflight(root, _store(tmp_path / "a", panos, missing={panos[0][1]}))   # 1 of 400 rows: 0.25 %
    assert one["store"]["passed"] and one["store"]["missing_panoramas"] == 1
    assert one["store"]["missing_rows"]["CurbRamp"]["lost"] == 1
    three = _preflight(root, _store(tmp_path / "b", panos, missing={p for _, p in panos[:3]}))   # 0.75 %
    assert not three["store"]["passed"] and "break G2" in three["store"]["failures"][0]
    assert three["g0"]["passed"]                                         # the store fails, not G0


def test_preflight_counts_the_rows_whose_file_is_not_the_whole_panorama(r3_400, tmp_path, monkeypatch):
    """From the frame's size columns, before any re-cut: 1 of 400 is within G2, 3 are not, 1 mismatch + 2 missing aren't."""
    root, panos = r3_400
    path = os.path.join(root, "CurbRamp", "split.csv")
    split = pd.read_csv(path, dtype=str, keep_default_na=False)
    store = _store(tmp_path, panos)

    def cut(n):
        s = split.copy()
        s.loc[s.index[:n], ["pano_native_w", "pano_native_h"]] = ["13312", "6656"]
        s.to_csv(path, index=False)
    assert _preflight(root, store)["store"]["size_mismatch_rows"] == {"CurbRamp": 0}
    cut(1)
    rec = _preflight(root, store)["store"]
    assert rec["passed"] and rec["size_mismatch_rows"] == {"CurbRamp": 1}
    two_gone = _preflight(root, _store(tmp_path / "b", panos, missing={p for _, p in panos[-2:]}))["store"]
    assert not two_gone["passed"] and two_gone["missing_rows"]["CurbRamp"]["lost"] == 2
    assert "together break G2" in two_gone["failures"][0] and len(two_gone["failures"]) == 1
    cut(3)
    three_gone = _store(tmp_path / "c", panos, missing={p for _, p in panos[-3:]})
    unmarked = _store(tmp_path / "d", panos)
    os.remove(os.path.join(unmarked, dg.PANO_STORE_MARKER))
    for s, others in ((store, []), (three_gone, ["panoramas missing"]), (unmarked, ["marker"])):   # whatever the store
        rec = _preflight(root, s)["store"]
        assert not rec["passed"] and rec["size_mismatch_rows"] == {"CurbRamp": 3}
        assert len(rec["failures"]) == 1 + len(others) and all(any(o in f for f in rec["failures"]) for o in others)
        assert sum("CurbRamp 3" in f and "no way to drop" in f for f in rec["failures"]) == 1

    def outage(*a):
        raise dg.PanoStoreUnavailable("I/O error")
    monkeypatch.setattr(cc, "locate_store", outage)
    rec = _preflight(root, store)["store"]
    assert rec["missing_panoramas"] is None and sum("CurbRamp 3" in f for f in rec["failures"]) == 1


def cut_two_and_one(root):
    """Give 2 CurbRamp rows and 1 SurfaceProblem row the native size of a cut-off file; either breaks G2 here."""
    for t, n in (("CurbRamp", 2), ("SurfaceProblem", 1)):
        path = os.path.join(root, t, "split.csv")
        s = pd.read_csv(path, dtype=str, keep_default_na=False)
        s.loc[s.index[:n], ["pano_native_w", "pano_native_h"]] = ["13312", "6656"]
        s.to_csv(path, index=False)


def test_preflight_counts_mismatched_rows_per_type(r3, tmp_path):
    root, frame = r3
    cut_two_and_one(root)
    rec = cc.preflight(root, os.path.join(root, "rawlabels"), TYPES, mkstore(tmp_path / "s", files_of(frame)))["store"]
    assert rec["size_mismatch_rows"] == {"CurbRamp": 2, "SurfaceProblem": 1}
    assert "(CurbRamp 2, SurfaceProblem 1)" in rec["failures"][0]


@pytest.mark.parametrize("break_it", ["a row dropped", "the file gone"])
def test_preflight_records_rawlabels_it_cannot_join(r3_400, tmp_path, break_it):
    """rawLabels other than round 3's is what G0 exists to record: a failure in preflight.json, not a traceback."""
    root, panos = r3_400
    pins, _ = cc.da.input_pins(root, os.path.join(root, "rawlabels"), ("CurbRamp",))
    path = os.path.join(root, "rawlabels", "pub-a.csv")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if break_it == "a row dropped":
        raw.iloc[1:].to_csv(path, index=False)
    else:
        os.rename(path, os.path.join(root, "rawlabels", "pub-b.csv"))
    rec = _preflight(root, _store(tmp_path, panos), expected_pins=pins)
    assert not rec["g0"]["passed"] and "input pins differ" in rec["g0"]["failures"][0]
    assert "can't be joined" in rec["g0"]["failures"][1] and rec["store"]["size_mismatch_rows"] is None
    assert rec["store"]["passed"] and rec["store"]["missing_panoramas"] == 0         # the rest is still checked


def test_preflight_refuses_a_store_without_its_marker(r3_400, tmp_path):
    root, panos = r3_400
    store = _store(tmp_path, panos)
    os.remove(os.path.join(store, dg.PANO_STORE_MARKER))
    assert not _preflight(root, store)["store"]["passed"]


def test_the_preflight_command_exits_non_zero_on_a_failure(r3_400, tmp_path, monkeypatch):
    root, panos = r3_400
    store = _store(tmp_path, panos, missing={p for _, p in panos[:3]})
    rec = _preflight(root, store)                       # the real check, with this round 3's pins and package
    monkeypatch.setattr(cc, "preflight", lambda *a, **k: rec)
    out = str(tmp_path / "preflight.json")
    with pytest.raises(SystemExit) as e:
        cc.main(["preflight", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
                 "CurbRamp", "--pano-store", store, "--out", out])
    assert e.value.code and "preflight failed" in str(e.value.code)
    with open(out) as f:
        assert not json.load(f)["store"]["passed"]


def _gates(root, work, g0=True):
    os.makedirs(work, exist_ok=True)
    cc.write_json(os.path.join(work, "preflight.json"), {"g0": {"passed": g0, "failures": []},
                                                        "store": {"pano_store": "/s"}})
    return ["gates", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
            ",".join(TYPES), "--work", work]


def test_a_failed_gate_writes_no_arm_directory_and_exits_non_zero(r3, tmp_path):
    root, frame = r3                                     # MISS and SMALL panoramas: far above G2's allowance
    work = str(tmp_path / "w")
    run_recrop(root, frame, work)
    with pytest.raises(SystemExit) as e:
        cc.main(_gates(root, work))
    assert "no arm directory" in str(e.value.code)
    assert not any(os.path.exists(os.path.join(cc.arm_dir(work, c), t, f)) for c in cc.ARMS for t in TYPES
                   for f in ("split.csv", "manifest.csv", "generation_run.json"))   # the crops alone exist
    with open(os.path.join(work, "gates.json")) as f:
        g = json.load(f)
    assert not g["passed"] and not g["G2"]["passed"] and "arms" not in g


def test_the_gates_command_writes_the_arms_only_when_every_gate_passes(tmp_path):
    root = str(tmp_path / "r3")
    panos = {t: [("pub-a", f"{t[:2].upper()}{i:03d}") for i in range(6)] for t in TYPES}
    frame = make_round3(root, panos=panos)
    work = str(tmp_path / "w")
    run_recrop(root, frame, work)
    with pytest.raises(SystemExit):                      # G0 failed in preflight: still nothing written
        cc.main(_gates(root, work, g0=False))
    assert not any(os.path.exists(os.path.join(cc.arm_dir(work, c), t, "split.csv")) for c in cc.ARMS for t in TYPES)
    cc.main(_gates(root, work))
    with open(os.path.join(work, "gates.json")) as f:
        g = json.load(f)
    assert g["passed"] and g["G2"]["passed"] and g["G3"]["passed"]
    for c in cc.ARMS:
        for t in TYPES:
            assert os.path.exists(os.path.join(cc.arm_dir(work, c), t, "split.csv"))


def _parity(mads, store="/s/a"):
    return pd.DataFrame({"label_uid": [f"c:{i}" for i in range(len(mads))], "label_type": "CurbRamp",
                         "status": "ok", "parity_mad": mads, "store_root": store})


def test_g3_parity_boundaries():
    assert cc.gate_g3(_parity([3.0] * 1000))["passed"]                  # exactly 3.0 is within
    assert cc.gate_g3(_parity([1.0] * 995 + [12.0] * 5))["passed"]      # 99.5 % within, none above 12
    assert not cc.gate_g3(_parity([1.0] * 994 + [12.0] * 6))["passed"]
    assert not cc.gate_g3(_parity([1.0] * 999 + [12.01]))["passed"]     # one row above 12
    assert not cc.gate_g3(_parity([1.0] * 999 + [np.inf]))["passed"]    # no stored crop: unjudged is a failure
    assert not cc.gate_g3(_parity([1.0] * 999 + [np.nan]))["passed"]
    two = pd.concat([_parity([1.0] * 10, "/s/a"), _parity([20.0], "/s/b")], ignore_index=True)
    g = cc.gate_g3(two)
    assert not g["passed"] and set(g["by_store"]) == {"/s/a", "/s/b"} and g["by_store"]["/s/b"]["above_hard"] == 1


def test_arms_keep_round3_rows_order_and_split_and_drop_a_lost_row_everywhere(r3, tmp_path):
    root, frame = r3
    work = str(tmp_path / "w")
    run_recrop(root, frame, work)
    rec = cc.load_recrop(work)
    lost = set(rec.label_uid[rec.status != "ok"])
    assert lost
    cc.write_arms(work, root, frame, rec, TYPES, {"tool": "test"})
    for t in TYPES:
        src = pd.read_csv(os.path.join(root, t, "split.csv"), dtype=str, keep_default_na=False)
        kept = src[~src.label_uid.isin(lost)].reset_index(drop=True)
        for c in cc.ARMS:
            arm = pd.read_csv(os.path.join(cc.arm_dir(work, c), t, "split.csv"), dtype=str, keep_default_na=False)
            assert arm.label_uid.tolist() == kept.label_uid.tolist()          # same rows, same order
            m = arm.merge(kept, on="label_uid", suffixes=("", "_r3"), validate="one_to_one")
            assert (m.split == m.split_r3).all() and (m.depth_m == m.depth_m_r3).all()
            for col in set(SPLIT_COLS) - {"label_uid", "crop_half_px", "clipped"}:
                assert (m[col] == m[col + "_r3"]).all(), col                  # only the size columns change
            expect = {6100: m.crop_half_px_r3.astype(int),
                      4000: (4000 / m.depth_m.astype(float)).astype(int),
                      8000: (8000 / m.depth_m.astype(float)).astype(int)}[c]
            assert (m.crop_half_px.astype(int) == expect).all()
            manifest = pd.read_csv(os.path.join(cc.arm_dir(work, c), t, "manifest.csv"), dtype=str)
            assert manifest.label_uid.tolist() == arm.label_uid.tolist() and (manifest.status == "ok").all()
            assert "split" not in manifest.columns
        assert os.path.exists(os.path.join(cc.arm_dir(work, 4000), "deployment_priors.json"))


def test_the_arm_record_keeps_round3s_and_adds_the_constant_and_source(r3, tmp_path):
    root, frame = r3
    work = str(tmp_path / "w")
    run_recrop(root, frame, work)
    cc.write_arms(work, root, frame, cc.load_recrop(work), TYPES, {"tool": "test"})
    src_sha = cc.sha256_file(os.path.join(root, "CurbRamp", "split.csv"))
    for c in cc.ARMS:
        with open(os.path.join(cc.arm_dir(work, c), "CurbRamp", "generation_run.json")) as f:
            run = json.load(f)
        assert run["tilt_beta"] == 0.95 and run["depth_encoder"] == "vitb"
        assert run["settings"]["depth_encoder"] == "vitb"
        assert run["crop_depth_constant"] == c and run["settings"]["crop_depth_constant"] == c
        assert run["derived_from"]["split_sha256"] == src_sha and run["recrop"] == {"tool": "test"}
    import fine_tune_classifier as ft
    s = ft.generation_settings("CurbRamp", cc.arm_dir(work, 4000))
    assert s == {"tilt_beta": 0.95, "depth_encoder": "vitb", "crop_depth_constant": 4000}


def test_the_6100_arm_passes_the_publish_guard_and_the_others_do_not(r3, tmp_path):
    import publish_to_hf as pub
    root, frame = r3
    work = str(tmp_path / "w")
    run_recrop(root, frame, work)
    cc.write_arms(work, root, frame, cc.load_recrop(work), TYPES, {"tool": "test"})
    for c in (4000, 8000):
        with open(os.path.join(cc.arm_dir(work, c), "CurbRamp", "generation_run.json")) as f:
            with pytest.raises(pub.PublishError, match=f"records crop_depth_constant {c}"):
                pub.check_crop_constant(json.load(f), "g.json")
        arm = pd.read_csv(os.path.join(cc.arm_dir(work, c), "CurbRamp", "split.csv"))
        with pytest.raises(pub.PublishError, match="rows were not cut"):
            pub.check_depth_rows(arm, "split.csv")
    arm = pd.read_csv(os.path.join(cc.arm_dir(work, 6100), "CurbRamp", "split.csv"))
    pub.check_depth_rows(arm, "split.csv")


# ---------------------------------------------------------------------------------------------------------------------
# Statistics: the paired, seed-paired bootstrap
# ---------------------------------------------------------------------------------------------------------------------

def _scores(n_pano=150, per=2, k=3, seed=0, gain=0.0, gain_by_seed=None):
    rng = np.random.default_rng(seed)
    n = n_pano * per
    y = np.zeros(n, bool)
    y[rng.permutation(n)[: n // 2]] = True
    clusters = np.repeat([f"c:p{i}" for i in range(n_pano)], per)
    base = np.stack([y + rng.normal(0, 1.0, n) for _ in range(k)])
    g = gain_by_seed if gain_by_seed is not None else [gain] * k
    arm = np.stack([y * (1 + g[s]) + rng.normal(0, 1.0, n) for s in range(k)])
    return y, arm, base, clusters


def test_weighted_auc_matches_sklearn_and_repeated_rows():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = rng.random(200) < 0.4
    s = np.round(rng.normal(size=200), 1)                             # ties included
    r = cc.RankedScores(s)
    assert abs(r.auc(y, np.ones(200)) - roc_auc_score(y, s)) < 1e-12
    w = rng.integers(0, 3, 200)
    idx = np.repeat(np.arange(200), w)
    assert abs(r.auc(y, w.astype(float)) - roc_auc_score(y[idx], s[idx])) < 1e-12


def test_identical_predictions_give_exactly_zero():
    y, _, base, clusters = _scores(k=3)
    st = cc.paired_stats(y, base.copy(), base, clusters, k=3, n_boot=200, seed=1)
    assert st["point"] == 0 and st["reg_lo"] == 0 and st["reg_hi"] == 0
    assert st["hier_lo"] == 0 and st["hier_hi"] == 0 and st["seed_deltas"] == [0, 0, 0]
    assert cc.arm_passes({**st, "unestimable": None, "heldout_within": 0.0})[0] is False   # a bound of 0 is not > 0


def test_arm_and_baseline_share_each_panorama_draw():
    """D[b, s] must come from one panorama draw for both models: with arm == baseline every replicate is exactly 0."""
    y, _, base, clusters = _scores(k=3)
    D, draws = cc.replicates(y, base.copy(), base, clusters, n_boot=100, seed=2)
    assert D.shape == (100, 3) and (D == 0).all()


def test_all_drawn_seeds_share_one_panorama_draw():
    """Swap the two models between seeds: with one panorama draw per replicate, seed 1's delta is exactly minus seed
    0's in every replicate. Independent draws per seed would break the identity."""
    y, arm, base, clusters = _scores(k=2, gain=0.3)
    arm2 = np.stack([arm[0], base[0]])
    base2 = np.stack([base[0], arm[0]])
    D, draws = cc.replicates(y, arm2, base2, clusters, n_boot=200, seed=3)
    assert np.allclose(D[:, 0], -D[:, 1], atol=1e-15) and np.abs(D[:, 0]).max() > 0
    st = cc.paired_stats(y, arm2, base2, clusters, k=2, n_boot=200, seed=3)
    assert abs(st["reg_lo"]) < 1e-15 and abs(st["reg_hi"]) < 1e-15   # registered: the mean over all seeds is 0
    hier = np.array([D[b, draws[b]].mean() for b in range(len(D))])    # hierarchical: the drawn seeds, same draw
    lo, hi = np.percentile(hier, [100 * cc.ALPHA / cc.M_ARMS / 2, 100 - 100 * cc.ALPHA / cc.M_ARMS / 2])
    assert (st["hier_lo"], st["hier_hi"]) == (lo, hi)


def test_a_planted_gain_passes():
    y, arm, base, clusters = _scores(k=3, gain=1.0, n_pano=300)
    st = cc.paired_stats(y, arm, base, clusters, k=3, n_boot=300, seed=4)
    assert st["point"] > 0.05 and st["reg_lo"] > 0 and st["hier_lo"] > 0 and all(d > 0 for d in st["seed_deltas"])
    assert cc.arm_passes({**st, "unestimable": None, "heldout_within": 0.01})[0]
    assert st["level"] == 1 - 0.05 / 2


def test_a_gain_carried_by_one_seed_fails():
    y, arm, base, clusters = _scores(k=3, gain_by_seed=[2.0, -0.05, -0.05], n_pano=300)
    st = cc.paired_stats(y, arm, base, clusters, k=3, n_boot=300, seed=5)
    assert st["point"] > 0
    ok, why = cc.arm_passes({**st, "unestimable": None, "heldout_within": 0.01})
    assert not ok and not cc.seed_guard(st["seed_deltas"], 3)       # the guard fails too, whatever the intervals say
    assert not cc.arm_passes({**st, "reg_lo": 0.01, "hier_lo": 0.01, "unestimable": None,
                              "heldout_within": 0.01})[0]


def test_mdd_is_the_delta_both_lower_bounds_needed():
    y, arm, base, clusters = _scores(k=3, gain=0.05)
    st = cc.paired_stats(y, arm, base, clusters, k=3, n_boot=200, seed=6)
    assert st["mdd"] == pytest.approx(st["point"] - min(st["reg_lo"], st["hier_lo"]))


@pytest.mark.parametrize("deltas, k, ok", [
    ([0.01, 0.02, 0.03], 3, True), ([0.01, 0.02, -0.01], 3, False), ([0.01, 0.02, 0.0], 3, False),
    ([0.01, 0.02, 0.03, 0.04, -0.01], 5, True), ([0.01, 0.02, 0.03, -0.04, -0.01], 5, False),
    ([0.01] * 5, 5, True), ([0.01, 0.02, 0.03, 0.01], 4, True), ([0.01, 0.02, 0.03, -0.01], 4, False)])
def test_seed_guard_by_registered_seed_count(deltas, k, ok):
    assert cc.seed_guard(deltas, k) is ok


def test_seed_guard_refuses_a_list_of_another_length():
    assert not cc.seed_guard([0.01, 0.02, 0.03, 0.04], 5) and not cc.seed_guard([0.01] * 4, 3)


# ---------------------------------------------------------------------------------------------------------------------
# The read-out (R3 with the three amendments)
# ---------------------------------------------------------------------------------------------------------------------

def cell(point=0.01, reg_lo=0.002, hier_lo=0.001, seeds=(0.01, 0.01, 0.01), within=0.0, unestimable=None):
    return {"point": point, "reg_lo": reg_lo, "reg_hi": point + 0.01, "hier_lo": hier_lo, "hier_hi": point + 0.01,
            "seed_deltas": list(seeds), "k": len(seeds), "heldout_within": within, "unestimable": unestimable,
            "mdd": point - min(reg_lo, hier_lo)}


def fail():
    return cell(point=0.0, reg_lo=-0.01, hier_lo=-0.01, seeds=(0.0, 0.01, -0.01))


def test_a_lower_bound_of_exactly_zero_does_not_pass():
    assert not cc.arm_passes(cell(reg_lo=0.0))[0]
    assert not cc.arm_passes(cell(hier_lo=0.0))[0]
    assert cc.arm_passes(cell())[0]


def test_one_interval_above_zero_and_the_other_not_does_not_pass():
    assert not cc.arm_passes(cell(reg_lo=0.002, hier_lo=-0.001))[0]
    assert not cc.arm_passes(cell(reg_lo=-0.001, hier_lo=0.002))[0]


def test_the_held_out_within_city_clause():
    assert cc.arm_passes(cell(within=0.0))[0]                            # at least 0, as registered
    assert not cc.arm_passes(cell(within=-1e-9))[0]
    ok, why = cc.arm_passes(cell(within=None))
    assert not ok and "held-out" in why


def test_an_unestimable_cell_never_reads_as_pass_in_its_verdict():
    assert cc.verdict(cell(unestimable="seed 43 has no prediction for 1 of 120 rows")) == "unestimable"
    assert cc.verdict(cell(point=-0.03, reg_lo=-0.05, hier_lo=-0.05, unestimable="x")) == "unestimable"


def test_unestimable_is_never_a_pass():
    ok, why = cc.arm_passes(cell(unestimable="fewer than the 5 registered seeds"))
    assert not ok and "unestimable" in why


def test_the_conjunction_over_types_and_stage_one_outcomes():
    r = cc.rule_readout({"CurbRamp": {4000: cell(), 8000: fail()}, "SurfaceProblem": {4000: cell(), 8000: fail()}})
    assert r["outcome"] == "candidate" and r["passing_arms"] == [4000] and r["stage2_triggered"]
    r = cc.rule_readout({"CurbRamp": {4000: cell(), 8000: fail()}, "SurfaceProblem": {4000: fail(), 8000: fail()}})
    assert r["outcome"] == "no_change" and r["passing_arms"] == [] and not r["stage2_triggered"]
    r = cc.rule_readout({"CurbRamp": {4000: cell()}})                    # CurbRamp only: a candidate at most
    assert r["outcome"] == "candidate" and not r["stage2_triggered"]


def test_both_arms_passing_changes_nothing():
    r = cc.rule_readout({"CurbRamp": {4000: cell(), 8000: cell()}, "SurfaceProblem": {4000: cell(), 8000: cell()}})
    assert r["outcome"] == "both_pass" and not r["stage2_triggered"] and r["passing_arms"] == [4000, 8000]
    assert "not read as a constant effect" in r["reading"]


def test_stage_two_reads_one_arm_with_m_two_and_can_change_the_default():
    five = {t: {8000: cell()} for t in cc.STAGE2_TYPES}
    five.update({t: {4000: fail(), 8000: cell()} for t in cc.STAGE1_TYPES})
    r = cc.rule_readout(five)
    assert r["outcome"] == "change" and r["passing_arms"] == [8000] and r["m"] == 2
    five["Obstacle"][8000] = fail()
    assert cc.rule_readout(five)["outcome"] == "no_change"


def test_stage_two_statistics_use_m_two_even_with_one_arm_trained():
    y, arm, base, clusters = _scores(k=3, gain=0.2)
    st = cc.paired_stats(y, arm, base, clusters, k=3, n_boot=200, seed=7)
    assert st["level"] == 0.975 and st["m"] == 2


def test_an_unestimable_cell_blocks_a_reading():
    r = cc.rule_readout({"CurbRamp": {4000: cell(unestimable="family differs: git_commit"), 8000: fail()},
                         "SurfaceProblem": {4000: cell(), 8000: fail()}})
    assert r["outcome"] == "unestimable" and r["passing_arms"] == []
    assert any("git_commit" in u for u in r["unestimable"])


def test_a_significantly_worse_arm_is_reported_as_worse():
    worse = cell(point=-0.03, reg_lo=-0.05, hier_lo=-0.06, seeds=(-0.03, -0.02, -0.04), within=-0.02)
    worse.update(reg_hi=-0.01, hier_hi=-0.005)
    r = cc.rule_readout({"CurbRamp": {4000: worse, 8000: fail()}, "SurfaceProblem": {4000: fail(), 8000: fail()}})
    assert r["verdicts"]["CurbRamp"][4000] == "worse"


def test_the_few_seeds_caveat_is_printed():
    r = cc.rule_readout({"CurbRamp": {4000: cell(), 8000: fail()}})
    assert "3.7 %" in r["caveat"]
    five = cell(seeds=(0.01,) * 5)
    assert "0.032 %" in cc.rule_readout({"CurbRamp": {4000: five, 8000: {**five, "reg_lo": -0.1}}})["caveat"]


# ---------------------------------------------------------------------------------------------------------------------
# compare: the family, the registered seeds, the classes
# ---------------------------------------------------------------------------------------------------------------------

def make_family(work, t="CurbRamp", arms=cc.ARMS, seeds=(42, 43, 44, 45, 46), gain=0.0, n_pano=120, seed=0,
                versions=None):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pano):
        city = ["pub-a", "pub-b", "secret-town"][i % 3]
        split = "test" if i < 60 else ("test_heldout" if i < 96 else "train")
        hcity = ["held-x", "held-y", "secret-held"][i % 3] if split == "test_heldout" else city
        for j in range(2):
            n = len(rows)
            rows.append({"label_uid": f"{hcity}:{n}", "city": hcity, "label_id": str(n), "pano_id": f"p{i}",
                         "label_class": "incorrect" if (i + j) % 2 else "correct", "split": split,
                         "severity": 1 + n % 3, "tags": '["narrow"]' if n % 4 else "[]",
                         "image_capture_date": "2019-05", "crop_half_px": 200 + 7 * (n % 50), "depth_m": 10.0,
                         "crop_path": f"x/{n}.webp", "status": "ok"})
    split = pd.DataFrame(rows)
    y = (split.label_class == "incorrect").to_numpy()
    for c in arms:
        d = os.path.join(cc.arm_dir(work, c), t)
        os.makedirs(d, exist_ok=True)
        split.to_csv(os.path.join(d, "split.csv"), index=False)
        for s in seeds:
            g = gain if c != cc.BASELINE else 0.0
            score = 1 / (1 + np.exp(-(y * (1 + g) + rng.normal(0, 1, len(y)))))
            pd.DataFrame({"label_uid": split.label_uid, "split": split.split, "true": split.label_class,
                          "p_correct": 1 - score, "p_incorrect": score}).to_csv(
                os.path.join(d, f"predictions_s{s}.csv"), index=False)
            rd = os.path.join(work, "runs", cc.arm_name(c), t, f"s{s}")
            os.makedirs(rd, exist_ok=True)
            with open(os.path.join(rd, "training_run.json"), "w") as f:
                json.dump({"label_type": t, "seed": s, "git_commit": "a" * 40, "git_dirty": False,
                           "crop_depth_constant": c, "versions": versions or {"torch": "2.5.1", "numpy": "2.1"}}, f)
    return split


def _edit_run(work, c, s, **kv):
    p = os.path.join(work, "runs", cc.arm_name(c), "CurbRamp", f"s{s}", "training_run.json")
    with open(p) as f:
        run = json.load(f)
    run.update(kv)
    with open(p, "w") as f:
        json.dump(run, f)


def test_compare_reads_a_complete_family(tmp_path):
    work = str(tmp_path)
    make_family(work, gain=0.8)
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=100)
    for c in (4000, 8000):
        assert res["cells"][c]["unestimable"] is None and res["cells"][c]["k"] == 5
        assert res["cells"][c]["point"] > 0
    assert res["family_problems"] == []
    assert len(res["inputs"]) == 3 * (1 + 2 * 5)                       # every split, prediction and run record
    assert res["inputs"]["c4000/CurbRamp/predictions_s42.csv"] == cc.sha256_file(
        os.path.join(cc.arm_dir(work, 4000), "CurbRamp", "predictions_s42.csv"))


def test_four_of_five_registered_seeds_is_unestimable(tmp_path):
    work = str(tmp_path)
    make_family(work)
    os.remove(os.path.join(cc.arm_dir(work, 4000), "CurbRamp", "predictions_s45.csv"))
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=50)
    assert "registered" in res["cells"][4000]["unestimable"] and res["cells"][8000]["unestimable"] is None
    shutil.rmtree(os.path.join(work, "runs", "c6100", "CurbRamp", "s46"))   # a baseline seed gone: both arms
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=50)
    assert res["cells"][4000]["unestimable"] and "registered" in res["cells"][8000]["unestimable"]


@pytest.mark.parametrize("edit, word", [({"git_commit": "b" * 40}, "git_commit"), ({"git_dirty": True}, "git_dirty"),
                                        ({"versions": {"torch": "2.6.0", "numpy": "2.1"}}, "versions"),
                                        ({"git_state_at_finish": {"git_commit": "c" * 40, "git_dirty": False}},
                                         "git_state_at_finish")])
def test_a_family_that_differs_in_code_or_packages_is_unestimable(tmp_path, edit, word):
    work = str(tmp_path)
    make_family(work, gain=0.8)
    _edit_run(work, 6100, 44, **edit)
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=50)
    assert any(word in p for p in res["family_problems"])
    for c in (4000, 8000):
        assert word in res["cells"][c]["unestimable"]


def test_a_run_trained_on_another_arm_is_caught(tmp_path):
    work = str(tmp_path)
    make_family(work)
    _edit_run(work, 8000, 42, crop_depth_constant=6100)
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=50)
    assert "crop_depth_constant" in res["cells"][8000]["unestimable"]


@pytest.mark.parametrize("value", [None, "8000x", "absent"])
def test_a_run_recording_no_usable_crop_constant_is_unestimable(tmp_path, value):
    work = str(tmp_path)
    make_family(work, gain=0.8)
    for s in (42, 43, 44, 45, 46):
        p = os.path.join(work, "runs", "c8000", "CurbRamp", f"s{s}", "training_run.json")
        with open(p) as f:
            run = json.load(f)
        if value == "absent":
            run.pop("crop_depth_constant")
        else:
            run["crop_depth_constant"] = value
        with open(p, "w") as f:
            json.dump(run, f)
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=30)
    assert "crop_depth_constant" in res["cells"][8000]["unestimable"] and res["cells"][4000]["unestimable"] is None


@pytest.mark.parametrize("seeds", [(42, 43, 44), (42, 43, 45), (42, 43, 44, 45)])
def test_a_reading_on_a_subset_of_the_trained_seeds_is_unestimable(tmp_path, seeds):
    work = str(tmp_path)
    make_family(work, gain=0.8)                                        # seeds 42 to 46 trained and on disk
    res = cc.compare_type(work, "CurbRamp", seeds=seeds, n_boot=30)
    for c in (4000, 8000):
        assert "outside the registered" in res["cells"][c]["unestimable"]
    shutil.rmtree(os.path.join(work, "runs", "c8000", "CurbRamp", "s46"))   # a run record alone still counts
    os.remove(os.path.join(cc.arm_dir(work, 8000), "CurbRamp", "predictions_s46.csv"))
    os.makedirs(os.path.join(work, "runs", "c8000", "CurbRamp", "s47"))
    cc.write_json(os.path.join(work, "runs", "c8000", "CurbRamp", "s47", "training_run.json"), {"seed": 47})
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45), n_boot=30)
    why = res["cells"][8000]["unestimable"]
    assert "c8000 holds predictions or runs for seeds outside the registered ones (s47)" in why
    assert "baseline: c6100 holds" in why and "(s46)" in why             # c6100 still holds s46


def test_an_unregistered_seed_is_found_from_a_predictions_file_alone(tmp_path):
    work = str(tmp_path)
    make_family(work, gain=0.8)
    shutil.copy(os.path.join(cc.arm_dir(work, 4000), "CurbRamp", "predictions_s46.csv"),
                os.path.join(cc.arm_dir(work, 4000), "CurbRamp", "predictions_s47.csv"))   # no run directory
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=30)
    assert "outside the registered ones (s47)" in res["cells"][4000]["unestimable"]
    assert res["cells"][8000]["unestimable"] is None


def test_an_error_that_is_not_unestimable_stops_compare(tmp_path, monkeypatch):
    work = str(tmp_path)
    make_family(work, seeds=(42, 43, 44), gain=0.8)

    def broken(*a, **k):
        raise RuntimeError("bug near secret-town:4")
    monkeypatch.setattr(cc, "paired_stats", broken)
    with pytest.raises(RuntimeError):                  # never stringified into a cell or a table
        cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44), n_boot=30)


def test_compare_refuses_an_output_inside_the_repository(tmp_path):
    for out in (os.path.join(REPO, "docs", "crop-constant-2026-11", "compare.json"), os.path.join(REPO, "c.json")):
        with pytest.raises(SystemExit, match="inside the repository"):
            cc.main(["compare", "--work", str(tmp_path), "--out", out])
        assert not os.path.exists(out)
    with open(os.path.join(REPO, ".gitignore")) as f:
        assert "docs/crop-constant-2026-11/compare.json" in f.read().split()


def test_compare_reads_the_registered_seeds_and_takes_no_seed_option(tmp_path, capsys):
    assert cc.REGISTERED_SEEDS == (42, 43, 44, 45, 46)
    with pytest.raises(SystemExit):
        cc.main(["compare", "--work", str(tmp_path), "--seeds", "42,43,44", "--out", str(tmp_path / "c.json")])
    work = str(tmp_path / "w")
    make_family(work, seeds=(42, 43, 44), gain=0.8)
    cc.main(["compare", "--work", work, "--types", "CurbRamp", "--n-boot", "20", "--out", str(tmp_path / "c.json")])
    with open(tmp_path / "c.json") as f:
        out = json.load(f)
    assert out["seeds"] == [42, 43, 44, 45, 46] and out["readout"]["outcome"] == "unestimable"
    cc.main(["registered-seeds"])
    assert capsys.readouterr().out.strip().splitlines()[-1] == "42,43,44,45,46"


def test_fewer_than_ten_of_a_class_is_unestimable(tmp_path):
    work = str(tmp_path)
    make_family(work, n_pano=100)
    for c in cc.ARMS:                                                  # keep 9 incorrect test rows
        p = os.path.join(cc.arm_dir(work, c), "CurbRamp", "split.csv")
        s = pd.read_csv(p)
        inc = s.index[(s.split == "test") & (s.label_class == "incorrect")][9:]
        s.loc[inc, "split"] = "train"
        s.to_csv(p, index=False)
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=50)
    assert "fewer than 10" in res["cells"][4000]["unestimable"]


def test_compare_reports_slices_with_training_counts_and_the_negative_control(tmp_path):
    work = str(tmp_path / "w")
    split = make_family(work, seeds=(42, 43, 44), gain=0.5)
    ctrl = tmp_path / "r3" / "CurbRamp"
    ctrl.mkdir(parents=True)
    src = os.path.join(cc.arm_dir(work, 6100), "CurbRamp")
    shutil.copy(os.path.join(src, "predictions_s42.csv"), ctrl / "predictions.csv")
    for s in (43, 44):
        shutil.copy(os.path.join(src, f"predictions_s{s}.csv"), ctrl / f"predictions_baseline-s{s}.csv")
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44), n_boot=50, control_root=str(tmp_path / "r3"))
    ctl = res["negative_control"]
    assert ctl["point"] == 0 and ctl["seeds"] == [42, 43, 44]
    assert ctl["inputs_sha256"]["s42"] == cc.sha256_file(str(ctrl / "predictions.csv"))
    tags = [r for r in res["slices"] if r["by"] == "tag" and r["split"] == "test" and r["arm"] == 4000]
    assert tags and all("train_n" in r and "needs_data" in r and "base_auc" in r for r in tags)
    assert {r["by"] for r in res["slices"]} >= {"severity", "tag", "crop_half_px_quartile", "capture_year"}
    assert set(res["recall_at_precision"][4000]) == {"correct", "incorrect"}
    assert {r["left_out"] for r in res["lodo"][4000]} == {"held-x", "held-y", "secret-held"}
    ctx = cc.context_auc(work, "CurbRamp", os.path.join(src, "predictions_s42.csv"))
    assert ctx["auc"] == pytest.approx(res["auc_test"][6100]["s42"])


# ---------------------------------------------------------------------------------------------------------------------
# report: no non-public deployment is named
# ---------------------------------------------------------------------------------------------------------------------

def test_report_names_no_non_public_deployment(tmp_path):
    work = str(tmp_path / "w")
    make_family(work, seeds=(42, 43, 44), gain=0.5)
    res = {"CurbRamp": cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44), n_boot=30)}
    out = cc.compare_output(res, seeds=(42, 43, 44))
    path = tmp_path / "compare.json"
    cc.write_json(str(path), out)
    pub = tmp_path / "public.json"
    pub.write_text(json.dumps(["pub-a", "pub-b", "held-x", "held-y"]))
    assets = tmp_path / "assets"
    cc.main(["report", "--compare", str(path), "--public-cities", str(pub), "--out-dir", str(assets)])
    text = "".join(p.read_text(errors="ignore") for p in assets.iterdir() if p.suffix in (".md", ".json"))
    assert "secret" not in text
    assert "held-x" in text and "non-public deployment" in text
    assert (assets / "tables.md").exists() and (assets / "crop_constant.png").exists()


def _report(tmp_path, res, seeds=(42, 43, 44)):
    path = tmp_path / "compare.json"
    cc.write_json(str(path), cc.compare_output(res, seeds=seeds))
    pub = tmp_path / "public.json"
    pub.write_text(json.dumps(["pub-a", "pub-b", "held-x", "held-y"]))
    assets = tmp_path / "assets"
    cc.main(["report", "--compare", str(path), "--public-cities", str(pub), "--out-dir", str(assets)])
    return (assets / "tables.md").read_text()


@pytest.mark.parametrize("split, city", [("test", "secret-town"), ("test_heldout", "secret-held"),
                                         ("test", "pub-a")])
def test_a_missing_prediction_names_no_row_in_the_report(tmp_path, split, city):
    work = str(tmp_path / "w")
    make_family(work, seeds=(42, 43, 44), gain=0.5)
    p = os.path.join(cc.arm_dir(work, 4000), "CurbRamp", "predictions_s43.csv")
    d = pd.read_csv(p)
    gone = d[d.label_uid.str.startswith(city) & (d.split == split)].label_uid.iloc[0]
    d[d.label_uid != gone].to_csv(p, index=False)
    res = {"CurbRamp": cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44), n_boot=30)}
    why = res["CurbRamp"]["cells"][4000]["unestimable"]
    assert why == f"c4000 {split} seed 43 has no prediction for 1 of {120 if split == 'test' else 72} rows"
    text = _report(tmp_path, res)
    assert "unestimable" in text and gone not in text and "secret" not in text
    assert not any(re.search(rf"{c}:\d", text) for c in ("pub-a", "pub-b", "held-x", "held-y"))


def test_a_negative_control_with_a_missing_row_names_no_row(tmp_path):
    work = str(tmp_path / "w")
    make_family(work, seeds=(42, 43, 44), gain=0.5)
    ctrl = tmp_path / "r3" / "CurbRamp"
    ctrl.mkdir(parents=True)
    src = os.path.join(cc.arm_dir(work, 6100), "CurbRamp")
    d = pd.read_csv(os.path.join(src, "predictions_s42.csv"))
    gone = d[d.label_uid.str.startswith("secret-town") & (d.split == "test")].label_uid.iloc[0]
    d[d.label_uid != gone].to_csv(ctrl / "predictions.csv", index=False)
    for s in (43, 44):
        shutil.copy(os.path.join(src, f"predictions_s{s}.csv"), ctrl / f"predictions_baseline-s{s}.csv")
    res = {"CurbRamp": cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44), n_boot=30,
                                       control_root=str(tmp_path / "r3"))}
    note = res["CurbRamp"]["negative_control"]["note"]
    assert note == "stored round-3 test seed 42 has no prediction for 1 of 120 rows"
    text = _report(tmp_path, res)
    assert gone not in text and "secret" not in text


def test_report_refuses_text_with_a_non_public_id_or_a_label_id(tmp_path):
    work = str(tmp_path / "w")
    make_family(work, seeds=(42, 43, 44), gain=0.5)
    res = {"CurbRamp": cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44), n_boot=30)}
    for leak in ("secret-town", "pub-a:17"):          # as if some future code path put it into a cell's text
        res["CurbRamp"]["cells"][4000] = {"unestimable": f"broken near {leak}", "k": 3}
        d = tmp_path / leak.replace(":", "_")
        d.mkdir()
        with pytest.raises(SystemExit, match="refusing to write the report"):
            _report(d, res)
        assert not (d / "assets" / "tables.md").exists()
    assert cc.report_leaks("| c4000 | 0.01 |", {"secret-town", "pub-a"}, {"pub-a"}) == []
    assert cc.report_leaks("Secret-Town", {"secret-town"}, set())
    assert cc.report_leaks("| held-x | x |", {"held", "x", "held-x"}, {"held-x"}) == [   # whole tokens only
        "a non-public deployment id (1 of 2)"]                                       # 'x' is a whole token here
    assert cc.report_leaks("| held-x | 0.01 |", {"held", "held-x"}, {"held-x"}) == []
    assert cc.report_leaks("near secret-town:4.", {"secret-town"}, set()) == [
        "a non-public deployment id (1 of 1)", "a label id"]
    assert cc.report_leaks("pub-a:17", {"pub-a"}, {"pub-a"}) == ["a label id"]


@pytest.mark.parametrize("cities", ["absent", [], None])
def test_report_refuses_a_compare_record_without_cities(tmp_path, cities):
    work = str(tmp_path / "w")
    make_family(work, seeds=(42, 43, 44), gain=0.5)
    res = {"CurbRamp": cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44), n_boot=30)}
    res["CurbRamp"]["cells"][4000] = {"unestimable": "broken near secret-town:4", "k": 3}
    if cities == "absent":
        res["CurbRamp"].pop("cities")
    else:
        res["CurbRamp"]["cities"] = cities
    with pytest.raises(SystemExit, match="records no cities"):
        _report(tmp_path, res)
    assert not (tmp_path / "assets" / "tables.md").exists()


# ---------------------------------------------------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------------------------------------------------

LAUNCHERS = ["crop_constant_recrop.slurm", "crop_constant_submit.sh"]


def read_launcher(name):
    with open(os.path.join(REPO, "analysis", name)) as f:
        return f.read()


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("name", LAUNCHERS)
def test_launchers_parse(name):
    r = subprocess.run(["bash", "-n", os.path.join(REPO, "analysis", name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_recrop_job_is_preemptible_and_requeues():
    text = read_launcher("crop_constant_recrop.slurm")
    assert "#SBATCH --partition=ckpt-all" in text and "#SBATCH --requeue" in text
    assert "#SBATCH --account=makelab" in text
    assert "dd if=/dev/zero" in text and "bs=1M count=8" in text      # a real write test first
    assert "SMOKE" in text and "--limit 20" in text
    assert os.access(os.path.join(REPO, "analysis", "crop_constant_submit.sh"), os.X_OK)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_recrop_job_refuses_any_other_working_directory(tmp_path):
    r = subprocess.run(["bash", os.path.join(REPO, "analysis", "crop_constant_recrop.slurm")], cwd=tmp_path,
                       capture_output=True, text=True, env={**os.environ, "USER": "tester", "STEP": "recrop"})
    assert r.returncode == 2 and "refusing" in r.stdout + r.stderr


def _dry_run(tmp_path, **env):
    root = str(tmp_path / "round3")
    if not os.path.exists(root):
        make_round3(root, write_stored=False)
    e = {**os.environ, "DRY_RUN": "1", "USER": "tester", "R3": root, "RAWLABELS": root + "/rawlabels",
         "PYTHON": sys.executable, **env}
    e = {k: v for k, v in e.items() if v is not None}                       # None: leave the variable unset
    return subprocess.run(["bash", "analysis/crop_constant_submit.sh"], cwd=REPO, env=e, capture_output=True,
                          text=True)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_dry_run_prints_the_whole_chain(tmp_path):
    r = _dry_run(tmp_path)
    assert r.returncode == 0, r.stderr
    W = "/gscratch/scrubbed/tester/crop-constant-2026-11"
    lines = r.stdout.splitlines()
    sb = [line for line in lines if line.startswith("sbatch")]
    stage = [line for line in sb if "ai_labels_stage.slurm" in line]
    assert len(stage) == 1 and f"DEST={W}/store" in stage[0] and f"RUN={W}" in stage[0]
    assert "--time=24:00:00" in stage[0] and f"--chdir={W}" in stage[0]
    assert any(f"stage-list --root {tmp_path / 'round3'}" in line and f"--out {W}/stage_files.txt" in line
               for line in lines)
    pre = [line for line in sb if "STEP=preflight" in line]
    rec = [line for line in sb if "STEP=recrop" in line]
    gates = [line for line in sb if "STEP=gates" in line]
    assert len(pre) == len(rec) == len(gates) == 1
    assert "--dependency=afterok:dry1" in pre[0] and "--dependency=afterok:dry2" in rec[0]
    assert "--dependency=afterok:dry3" in gates[0]
    n_chunks = cc.chunk_plan(make_round3_frame(tmp_path), cc.max_labels_for("8:00:00")).nunique()
    assert f"--array=0-{n_chunks - 1}" in rec[0] and "--time=8:00:00" in rec[0] and "TIME_LIMIT=8:00:00" in rec[0]
    train = [line for line in sb if "confident_learning.slurm" in line]
    assert len(train) == 3 * 2 * 5                                     # arms x types x registered seeds
    assert {f"SEED={s}," for s in cc.REGISTERED_SEEDS} == {re.search(r"SEED=\d+,", x).group(0) for x in train}
    for line in train:
        assert "--dependency=afterok:dry4" in line and "VARIANT=baseline" in line and "KEEP_CKPT=0" in line
    runs = {c: [line for line in train if f"DATA={W}/c{c}," in line] for c in cc.ARMS}
    for c, ls in runs.items():
        assert len(ls) == 10 and all(f"RUNS={W}/runs/c{c}," in line for line in ls)  # one RUNS directory per arm
    assert all("--kill-on-invalid-dep=yes" in line for line in sb)


def make_round3_frame(tmp_path):
    root = str(tmp_path / "round3")
    return pd.concat([pd.read_csv(os.path.join(root, t, "split.csv"), dtype={"pano_id": str}) for t in TYPES])


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("dest", ["/gscratch/makelab/tester/pano-stage", "/gscratch/scrubbed/tester/other/store",
                                  "/gscratch/scrubbed/tester/crop-constant-2026-11/../x"])
def test_submit_refuses_a_stage_destination_outside_the_working_directory(tmp_path, dest):
    r = _dry_run(tmp_path, DEST=dest)
    assert r.returncode == 2 and "refusing" in r.stderr and "sbatch" not in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_without_restage_reads_a_shared_store_and_needs_the_baseline_arm(tmp_path):
    r = _dry_run(tmp_path, RESTAGE="0", PANO_STORE="/gscratch/scrubbed/tester/shared/store")
    assert r.returncode == 0, r.stderr
    assert "ai_labels_stage.slurm" not in r.stdout
    pre = [line for line in r.stdout.splitlines() if "STEP=preflight" in line][0]
    assert "PANO_STORE=/gscratch/scrubbed/tester/shared/store" in pre and "--dependency" not in pre
    r = _dry_run(tmp_path, ARMS="4000 8000")
    assert r.returncode == 2 and "6100" in r.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("restage", ["0", "1"])
def test_submit_refuses_mismatched_rows_before_any_job(tmp_path, restage):
    """The rows recrop will refuse are known without a store: say so before the stage job pulls 215 GB (#144)."""
    root = str(tmp_path / "round3")
    make_round3(root, write_stored=False)
    cut_two_and_one(root)
    r = _dry_run(tmp_path, RESTAGE=restage)
    assert r.returncode == 2 and "sbatch" not in r.stdout and "stage-list" not in r.stdout
    assert "(CurbRamp 2, SurfaceProblem 1) break G2" in r.stderr and "cannot be re-run as registered" in r.stderr
    text = read_launcher("crop_constant_submit.sh")
    assert text.index("size-check --root") < text.index('mkdir -p "$W/logs"')        # a real launch writes nothing either


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_takes_no_seed_setting_and_tests_a_real_write_first(tmp_path):
    r = _dry_run(tmp_path, SEEDS="42,43,44")
    assert r.returncode == 2 and "REGISTERED_SEEDS" in r.stderr and "sbatch" not in r.stdout
    text = read_launcher("crop_constant_submit.sh")
    assert "dd if=/dev/zero" in text and "bs=1M count=8" in text
    assert text.index("dd if=/dev/zero") < text.index("sb --chdir")        # before the first submission
    assert 'JOB=$("${SBATCH[@]}" "$@")' in text and 'echo "${SBATCH[*]} $*"' in text   # one argument list


# ---------------------------------------------------------------------------------------------------------------------
# Decision 3: SurfaceProblem read in place from a store another study staged, only the rest restaged (doc section 7)
# ---------------------------------------------------------------------------------------------------------------------

def mkstore(path, files=(), marker=True):
    """A fixture pano store at ``path`` holding the store-relative ``files`` (empty files; the fake reader never
    decodes them), with its ``.pano-store`` marker unless ``marker`` is False."""
    os.makedirs(path, exist_ok=True)
    if marker:
        with open(os.path.join(path, dg.PANO_STORE_MARKER), "w") as f:
            f.write("Project Sidewalk pano store; see docs/ops.md#the-store-marker\n")
    for rel in files:
        p = os.path.join(path, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").close()
    return str(path)


def files_of(frame, t=None):
    return cc.stage_files(frame if t is None else frame[frame.label_type == t])


def snapshot(path):
    """Every file under ``path`` with its size and modification time: a store that must stay untouched."""
    out = {}
    for d, _, fs in os.walk(path):
        for f in fs:
            st = os.stat(os.path.join(d, f))
            out[os.path.relpath(os.path.join(d, f), path)] = (st.st_size, st.st_mtime_ns)
    return out


def days(n):
    return datetime.timedelta(days=n)


def test_read_from_stores_takes_the_first_store_holding_the_file(tmp_path):
    a = mkstore(tmp_path / "a", ["pub-a/AA/AA1.jpg", "pub-a/BB/BB2.jpg"])
    b = mkstore(tmp_path / "b", ["pub-a/BB/BB2.jpg", "pub-a/CC/CC3.jpg"])
    reader = FakeReader()
    assert cc.read_from_stores((a, b), "pub-a", "CC3", reader)[2] == b
    assert cc.read_from_stores((a, b), "pub-a", "BB2", reader)[2] == a         # in both: the first wins
    assert [s for s, _, _ in reader.calls] == [b, a]


def test_read_from_stores_on_a_panorama_in_no_store(tmp_path):
    a = mkstore(tmp_path / "a", ["pub-a/AA/AA1.jpg"])
    b = mkstore(tmp_path / "b", ["other/CC/CC3.jpg"])
    read, info, used = cc.read_from_stores((a, b), "other", "ZZ9", dg.read_store_panorama)
    assert read == "no_pano" and used == b and info["pano_path"] is None      # the store with the city answers
    reader = FakeReader()
    read, _, used = cc.read_from_stores((a, b), "nowhere", "ZZ9", reader)
    assert read == "no_pano" and used is None and not reader.calls            # no store has the city
    os.remove(os.path.join(b, dg.PANO_STORE_MARKER))
    with pytest.raises(dg.PanoStoreUnavailable):                              # a vanished marker is an outage
        cc.read_from_stores((a, b), "other", "ZZ9", dg.read_store_panorama)


def test_one_store_keeps_the_readers_own_rules(tmp_path):
    a = mkstore(tmp_path / "a", ["pub-a/AA/AA1.jpg"])
    with pytest.raises(dg.PanoStoreUnavailable):                              # no city directory: fatal, as before
        cc.read_from_stores((a,), "nowhere", "ZZ9", dg.read_store_panorama)


def test_recrop_reads_each_panorama_from_the_first_store_holding_it(r3, tmp_path):
    root, frame = r3
    shared = mkstore(tmp_path / "shared", files_of(frame, "SurfaceProblem") + ["pub-a/AA/AApano1.jpg"])
    own = mkstore(tmp_path / "own", [f for f in files_of(frame, "CurbRamp")
                                     if f != "pub-a/AA/AApano1.jpg" and "MISS" not in f])
    work = str(tmp_path / "w")
    _, reader = run_recrop(root, frame, work, pano_store=f"{own}:{shared}")
    assert {s for s, _, _ in reader.calls} == {own, shared}
    rec = cc.load_recrop(work).merge(frame[["label_uid", "pano_id"]], on="label_uid", validate="one_to_one")
    by = rec.set_index("label_uid")
    sp = frame[frame.label_type == "SurfaceProblem"].label_uid
    assert (by.loc[sp, "read_store"] == shared).all()
    assert (by.loc[frame[frame.pano_id == "AApano1"].label_uid, "read_store"] == shared).all()
    assert (by.loc[frame[frame.pano_id == "ABpano2"].label_uid, "read_store"] == own).all()
    miss = frame[frame.pano_id.str.startswith("MISS")].label_uid
    assert (by.loc[miss, "status"] == "no_pano").all()                        # in neither store: lost, not fatal
    assert (by.loc[frame[frame.pano_id == "CCpano5"].label_uid, "status"] == "ok").all()
    g3 = cc.gate_g3(cc.load_recrop(work))
    assert set(g3["by_read_store"]) == {own, shared}                          # G3 reported per store read


def test_preflight_searches_every_store_and_requires_the_complete_types(r3_400, tmp_path):
    root, panos = r3_400
    files = [f"{c}/{p[:2]}/{p}.jpg" for c, p in panos]
    own = mkstore(tmp_path / "own", files[:150])
    shared = mkstore(tmp_path / "shared", files[150:])
    rec = _preflight(root, f"{own}:{shared}", complete_types=("CurbRamp",))
    assert rec["store"]["passed"] and rec["store"]["missing_panoramas"] == 0
    assert rec["store"]["read_from"] == {own: 150, shared: 250}
    os.remove(os.path.join(shared, files[-1]))
    within = _preflight(root, f"{own}:{shared}")                              # 1 of 400: within G2
    assert within["store"]["passed"] and within["store"]["missing_files"] == [files[-1]]
    strict = _preflight(root, f"{own}:{shared}", complete_types=("CurbRamp",))
    assert not strict["store"]["passed"] and "1 panoramas in no store" in strict["store"]["failures"][0]
    os.remove(os.path.join(own, dg.PANO_STORE_MARKER))
    assert not _preflight(root, f"{own}:{shared}")["store"]["passed"]         # every store needs its marker


def test_the_preflight_command_writes_the_missing_list(r3_400, tmp_path, monkeypatch):
    root, panos = r3_400
    files = [f"{c}/{p[:2]}/{p}.jpg" for c, p in panos]
    store = mkstore(tmp_path / "s", files[1:])
    rec = _preflight(root, store, complete_types=("CurbRamp",))
    monkeypatch.setattr(cc, "preflight", lambda *a, **k: rec)
    out = str(tmp_path / "preflight.json")
    with pytest.raises(SystemExit):
        cc.main(["preflight", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
                 "CurbRamp", "--pano-store", store, "--complete-types", "CurbRamp", "--out", out])
    with open(str(tmp_path / "preflight_missing.txt")) as f:
        assert f.read().split() == [files[0]]


def test_shared_store_check_lists_what_the_shared_types_lack(r3, tmp_path):
    root, frame = r3
    sp = files_of(frame, "SurfaceProblem")
    shared = mkstore(tmp_path / "shared", sp[1:] + ["pub-a/AA/AApano1.jpg"])
    rec = cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",))
    assert rec["passed"] and rec["missing"] == [sp[0]] and rec["age_days"] == 0
    assert rec["per_type"]["CurbRamp"] == {"panoramas": 4, "in_shared_store": 1}
    assert rec["per_type"]["SurfaceProblem"]["missing_from_search_stores"] == 1
    assert rec["shared_store"] == "shared" and rec["search_stores"] == ["shared"]   # no absolute path recorded
    own = mkstore(tmp_path / "own", sp[:1])
    assert cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",),
                                 search_stores=f"{own}:{shared}")["missing"] == []
    assert not cc.shared_store_check(root, ("CurbRamp",), shared, ("SurfaceProblem",))["passed"]


def test_shared_store_check_refuses_a_store_without_its_marker(r3, tmp_path):
    root, frame = r3
    shared = mkstore(tmp_path / "shared", files_of(frame, "SurfaceProblem"), marker=False)
    rec = cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",))
    assert not rec["passed"] and "marker" in rec["failures"][0]


def test_shared_store_check_refuses_a_store_staged_more_than_20_days_ago(r3, tmp_path):
    root, frame = r3
    shared = mkstore(tmp_path / "shared", files_of(frame, "SurfaceProblem"))
    staged = cc.store_stage_date(shared, files_of(frame))
    assert cc.MAX_SHARED_STORE_AGE_DAYS == 20
    day20 = cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",), today=staged + days(20), chain_days=0)
    assert day20["passed"] and day20["age_days"] == 20
    assert day20["purge_around"] == (staged + days(21)).isoformat()
    day21 = cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",), today=staged + days(21), chain_days=0)
    assert not day21["passed"] and "more than 20" in day21["failures"][0]


def test_the_stage_date_is_the_copy_time_not_the_sources_modification_time(r3, tmp_path):
    """rsync -a keeps the lab store's mtimes, so an old mtime must not date a fresh copy: the date is the change
    time, which nothing can set back."""
    root, frame = r3
    shared = mkstore(tmp_path / "shared", files_of(frame, "SurfaceProblem"))
    old = 1_500_000_000                                                       # 2017
    for d, _, fs in os.walk(shared):
        for f in fs:
            os.utime(os.path.join(d, f), (old, old))
    assert cc.store_stage_date(shared, files_of(frame)) == datetime.date.today()


def test_the_shared_store_check_command_never_writes_into_the_shared_store(r3, tmp_path):
    root, frame = r3
    sp = files_of(frame, "SurfaceProblem")
    shared = mkstore(tmp_path / "shared", sp[1:])
    before = snapshot(shared)
    out, miss = str(tmp_path / "w" / "check.json"), str(tmp_path / "w" / "missing.txt")
    cc.main(["shared-store-check", "--root", root, "--types", "CurbRamp,SurfaceProblem", "--shared-store", shared,
             "--missing-out", miss, "--out", out])                           # missing allowed: restaged elsewhere
    with open(miss) as f:
        assert f.read().split() == [sp[0]]
    with pytest.raises(SystemExit) as e:
        cc.main(["shared-store-check", "--root", root, "--types", "CurbRamp,SurfaceProblem", "--shared-store",
                 shared, "--require-complete"])
    assert "1 panoramas missing" in str(e.value.code)
    assert snapshot(shared) == before
    with open(out) as f:
        rec = json.load(f)
    assert rec["missing"] == 1 and rec["missing_sha256"] == cc.sha256_file(miss)
    assert str(tmp_path) not in json.dumps(rec)                               # no absolute local path recorded


def test_stage_list_skips_what_the_shared_store_holds(r3, tmp_path):
    root, frame = r3
    shared = mkstore(tmp_path / "shared", files_of(frame, "SurfaceProblem") + ["pub-a/AA/AApano1.jpg"])
    out = str(tmp_path / "w" / "stage_files.txt")
    cc.main(["stage-list", "--root", root, "--types", "CurbRamp,SurfaceProblem", "--out", out,
             "--exclude-store", str(tmp_path / "w" / "store"), "--skip-store", shared])
    with open(out) as f:
        listed = f.read().split()
    assert listed == [f for f in files_of(frame, "CurbRamp") if f != "pub-a/AA/AApano1.jpg"]
    with open(str(tmp_path / "w" / "stage_files.json")) as f:
        rec = json.load(f)
    assert rec["panoramas"] == 7 and rec["listed"] == 3 and rec["in_shared_store"] == 4 and rec["to_transfer"] == 3
    assert rec["shared_store"] == "shared"
    cc.main(["stage-list", "--root", root, "--types", "CurbRamp,SurfaceProblem", "--out", out])
    with open(out) as f:                                                      # without it: every panorama, as before
        assert f.read().split() == files_of(frame)
    with open(str(tmp_path / "w" / "stage_files.json")) as f:
        assert "listed" not in json.load(f)
    os.remove(os.path.join(shared, dg.PANO_STORE_MARKER))
    with pytest.raises(SystemExit):
        cc.main(["stage-list", "--root", root, "--types", "CurbRamp", "--out", out, "--skip-store", shared])


def _shared_fixture(tmp_path, drop_first_sp=False):
    root = str(tmp_path / "round3")
    frame = make_round3(root, write_stored=False)
    sp = files_of(frame, "SurfaceProblem")
    return mkstore(tmp_path / "shared", (sp[1:] if drop_first_sp else sp) + ["pub-a/AA/AApano1.jpg"])


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_with_a_shared_store_restages_only_the_rest(tmp_path):
    shared = _shared_fixture(tmp_path)
    before = snapshot(shared)
    r = _dry_run(tmp_path, SHARED_STORE=shared + "/")                         # a trailing slash is normalised (S5)
    assert r.returncode == 0, r.stderr
    W = "/gscratch/scrubbed/tester/crop-constant-2026-11"
    lines = r.stdout.splitlines()
    check = [line for line in lines if "shared-store-check" in line]
    assert len(check) == 1 and f"--shared-store {shared} " in check[0] and "--shared-types SurfaceProblem" in check[0]
    assert "--require-complete" in check[0] and f"--search-store {W}/store:{shared} " in check[0]
    staged = cc.store_stage_date(shared, ()).isoformat()
    assert f"stage_date={staged}" in lines
    stage_list = [line for line in lines if " stage-list " in line]
    assert len(stage_list) == 1 and f"--skip-store {shared}" in stage_list[0]
    assert f"--exclude-store {W}/store" in stage_list[0]
    sb = [line for line in lines if line.startswith("sbatch")]
    stage = [line for line in sb if "ai_labels_stage.slurm" in line]
    assert len(stage) == 1 and f"DEST={W}/store" in stage[0] and shared not in stage[0]   # never into the shared one
    for step in ("preflight", "recrop", "gates"):
        line = [x for x in sb if f"STEP={step}" in x][0]
        assert f"PANO_STORE={W}/store:{shared}," in line and "COMPLETE_TYPES=SurfaceProblem" in line
        assert f"SHARED_STORE={shared}," in line and f"SHARED_STAGED={staged}" in line   # the jobs check again
    assert len([x for x in sb if "confident_learning.slurm" in x]) == 30
    assert snapshot(shared) == before


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_refuses_a_shared_type_panorama_in_no_store_before_any_pull(tmp_path):
    """S1: with RESTAGE=1 too, a SurfaceProblem panorama the shared store lacks refuses at submit, not after the
    CurbRamp pull (the context-arms pull already asked makelab2 for it)."""
    shared = _shared_fixture(tmp_path, drop_first_sp=True)
    r = _dry_run(tmp_path, SHARED_STORE=shared)
    assert r.returncode == 2 and "ERROR: 1 panoramas of SurfaceProblem" in r.stderr
    assert "sbatch" not in r.stdout and " stage-list " not in r.stdout
    assert "staged into DEST first" in r.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_refuses_an_unmarked_shared_store(tmp_path):
    shared = _shared_fixture(tmp_path)
    os.remove(os.path.join(shared, dg.PANO_STORE_MARKER))
    r = _dry_run(tmp_path, SHARED_STORE=shared)
    assert r.returncode == 2 and "shared store check failed" in r.stderr and "sbatch" not in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_without_restage_refuses_a_shared_type_panorama_in_no_store(tmp_path):
    shared = _shared_fixture(tmp_path, drop_first_sp=True)
    r = _dry_run(tmp_path, SHARED_STORE=shared, RESTAGE="0")
    assert r.returncode == 2 and "ERROR: 1 panoramas" in r.stderr and "sbatch" not in r.stdout
    full = tmp_path / "full"
    shared = _shared_fixture(full)
    r = _dry_run(full, SHARED_STORE=shared, RESTAGE="0")
    assert r.returncode == 0, r.stderr
    assert "ai_labels_stage.slurm" not in r.stdout and " stage-list " not in r.stdout
    check = [line for line in r.stdout.splitlines() if "shared-store-check" in line][0]
    assert "--require-complete" in check
    assert f"--search-store /gscratch/scrubbed/tester/crop-constant-2026-11/store:{shared}" in check


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("env, word", [
    ({"SHARED_STORE": "/gscratch/scrubbed/tester/crop-constant-2026-11"}, "inside it"),      # DEST in the shared one
    ({"SHARED_STORE": "/gscratch/scrubbed/tester/crop-constant-2026-11/store/x"}, "inside DEST"),
    ({"SHARED_STORE": "relative/store"}, "absolute"),
    ({"SHARED_STORE": "/a:/b"}, "':'"),
    ({"SHARED_STORE": "/a,b"}, "','"),
    ({"SHARED_STORE": "/gscratch/scrubbed/tester/pano-stage/context-arms", "PANO_STORE": "/x/store"}, "does not list"),
    # S4: aliases that string comparison let through
    ({"SHARED_STORE": "/mmfs1/gscratch/scrubbed/tester/crop-constant-2026-11/store"}, "inside it"),
    ({"SHARED_STORE": "/gscratch/scrubbed/tester//crop-constant-2026-11/store"}, "inside it"),
    ({"DEST": "/gscratch/scrubbed/tester/crop-constant-2026-11/store/",
      "SHARED_STORE": "/gscratch/scrubbed/tester/crop-constant-2026-11/store/x"}, "inside DEST"),
])
def test_submit_refuses_a_shared_store_it_could_write_into_or_would_not_read(tmp_path, env, word):
    r = _dry_run(tmp_path, **env)
    assert r.returncode == 2 and word in r.stderr and "sbatch" not in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_resolves_a_symlinked_shared_store_before_the_containment_guard(tmp_path):
    """S4: a shared store reached through a symlink that points at the working directory (so DEST lies inside it)
    passes every string comparison; resolved, it is refused."""
    link = tmp_path / "looks-elsewhere"
    os.symlink("/gscratch/scrubbed/tester/crop-constant-2026-11", link)
    r = _dry_run(tmp_path, SHARED_STORE=str(link))
    assert r.returncode == 2 and "is the shared store" in r.stderr and "sbatch" not in r.stdout
    link2 = tmp_path / "into-dest"
    os.symlink("/gscratch/scrubbed/tester/crop-constant-2026-11/store/sub", link2)
    r = _dry_run(tmp_path, SHARED_STORE=str(link2))
    assert r.returncode == 2 and "inside DEST" in r.stderr and "sbatch" not in r.stdout


def test_the_submit_script_runs_the_full_shared_store_check_before_any_submission():
    """S1/S2 wiring (st_ctime cannot be set back, so the age itself is tested on the Python check below)."""
    text = read_launcher("crop_constant_submit.sh")
    assert text.index("shared-store-check") < text.index("sb --chdir")
    assert "--require-complete" in text and 'SHARED_STAGED=$(printf' in text


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_without_a_shared_store_is_unchanged(tmp_path):
    r = _dry_run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "shared-store-check" not in r.stdout and "--skip-store" not in r.stdout
    assert "COMPLETE_TYPES" not in r.stdout
    W = "/gscratch/scrubbed/tester/crop-constant-2026-11"
    pre = [line for line in r.stdout.splitlines() if "STEP=preflight" in line][0]
    assert re.search(rf"PANO_STORE={re.escape(W)}/store\s", pre)                  # one store, the last variable


def test_the_preflight_and_recrop_steps_pass_the_shared_store_checks():
    text = read_launcher("crop_constant_recrop.slurm")
    assert 'SHARED=(--shared-store "$SHARED_STORE" --shared-staged' in text
    assert 'SHARED+=(--complete-types "$COMPLETE_TYPES")' in text
    assert text.count('${SHARED[@]+"${SHARED[@]}"}') == 3                    # preflight, smoke, recrop


# S2: the jobs check the shared store again; S3: an unreadable file is an outage

def test_require_fresh_shared_store_raises_on_a_gone_marker_or_an_old_store(tmp_path):
    shared = mkstore(tmp_path / "shared", ["pub-a/CC/CCpano5.jpg"])
    today = datetime.date.today()
    assert cc.require_fresh_shared_store(shared, today.isoformat()) == today
    assert cc.require_fresh_shared_store(shared, (today - days(20)).isoformat()) == today - days(20)
    with pytest.raises(dg.PanoStoreUnavailable, match="more than 20"):        # the launcher's date wins if earlier
        cc.require_fresh_shared_store(shared, (today - days(21)).isoformat())
    with pytest.raises(dg.PanoStoreUnavailable, match="more than 20"):
        cc.require_fresh_shared_store(shared, None, today=today + days(21))
    os.remove(os.path.join(shared, dg.PANO_STORE_MARKER))
    with pytest.raises(dg.PanoStoreUnavailable, match="gone"):
        cc.require_fresh_shared_store(shared, today.isoformat())


def test_shared_store_check_adds_the_chain_days(r3, tmp_path):
    root, frame = r3
    shared = mkstore(tmp_path / "shared", files_of(frame, "SurfaceProblem"))
    staged = cc.store_stage_date(shared, files_of(frame))
    assert cc.CHAIN_DAYS == 2
    ok = cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",), today=staged + days(18))
    assert ok["passed"] and ok["chain_days"] == 2
    late = cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",), today=staged + days(19))
    assert not late["passed"] and "read at 21 days" in late["failures"][0]


def test_preflight_rechecks_the_shared_store(r3_400, tmp_path):
    root, panos = r3_400
    files = [f"{c}/{p[:2]}/{p}.jpg" for c, p in panos]
    shared = mkstore(tmp_path / "shared", files)
    today = datetime.date.today()
    fresh = _preflight(root, shared, shared_store=shared, shared_staged=today.isoformat())
    assert fresh["store"]["passed"] and fresh["store"]["shared_stage_date"] == today.isoformat()
    stale = _preflight(root, shared, shared_store=shared, shared_staged=(today - days(21)).isoformat())
    assert not stale["store"]["passed"] and "more than 20" in stale["store"]["failures"][-1]


def test_the_recrop_command_stops_when_the_shared_store_is_gone(r3, tmp_path):
    root, frame = r3
    own = mkstore(tmp_path / "own", files_of(frame, "CurbRamp"))
    shared = mkstore(tmp_path / "shared", files_of(frame, "SurfaceProblem"))
    os.remove(os.path.join(shared, dg.PANO_STORE_MARKER))
    args = ["recrop", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
            "CurbRamp,SurfaceProblem", "--work", str(tmp_path / "w"), "--chunk", "0", "--time-limit", "8:00:00",
            "--pano-store", own, "--shared-store", shared, "--shared-staged", datetime.date.today().isoformat(),
            "--allow-cpu"]
    with pytest.raises(dg.PanoStoreUnavailable, match="gone"):
        cc.main(args)
    assert not os.path.exists(str(tmp_path / "w" / "recrop"))                # nothing recorded as no_pano


def test_recrop_stops_on_a_no_pano_of_a_complete_type(r3, tmp_path):
    root, frame = r3
    work = str(tmp_path / "w")
    reader = FakeReader()
    sp = frame[frame.label_type == "SurfaceProblem"].assign(pano_id=lambda d: "MISS" + d.pano_id)
    with pytest.raises(dg.PanoStoreUnavailable, match="changed under the run"):
        cc.recrop(sp, work, 0, 1000, pano_store="/s", stored_root=root, pano_reader=reader, render=FakeRender(),
                  complete_types=("SurfaceProblem",))
    run_recrop(root, frame, str(tmp_path / "w2"))                             # without it: an ordinary no_pano row
    assert (cc.load_recrop(str(tmp_path / "w2")).status == "no_pano").any()


def test_recrop_refuses_a_chunk_file_with_an_older_header(r3, tmp_path):
    root, frame = r3
    work = str(tmp_path / "w")
    path = cc.chunk_path(work, 0)
    os.makedirs(os.path.dirname(path))
    old = [f for f in cc.RECROP_FIELDS if f != "read_store"]                  # #127's columns
    with open(path, "w") as f:
        f.write(",".join(old) + "\n")
    with pytest.raises(ValueError, match="another header"):
        run_recrop(root, frame, work)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads unreadable directories")
def test_an_unreadable_file_is_an_outage_not_a_missing_panorama(tmp_path):
    """S3: os.path.exists is False for EACCES, which made an unreadable shared-store file a final no_pano read from
    the other store; now any stat error but a missing file raises PanoStoreUnavailable."""
    dest = mkstore(tmp_path / "dest", ["pub-a/AA/AApano1.jpg"])
    shared = mkstore(tmp_path / "shared", ["pub-a/CC/CCpano5.jpg"])
    locked = os.path.join(shared, "pub-a", "CC")
    os.chmod(locked, 0)
    try:
        with pytest.raises(dg.PanoStoreUnavailable):
            dg.read_store_panorama(shared, "pub-a", "CCpano5")               # the one-store reader's rule
        with pytest.raises(dg.PanoStoreUnavailable):
            cc.read_from_stores((dest, shared), "pub-a", "CCpano5", dg.read_store_panorama)
        with pytest.raises(dg.PanoStoreUnavailable):
            cc.present_in_store(["pub-a/CC/CCpano5.jpg"], shared)
        assert not cc.held(os.path.join(dest, "pub-a", "ZZ", "ZZ9.jpg"))      # a missing file is still just absent
        assert not cc.held(os.path.join(dest, "pub-a", "AA", "AApano1.jpg", "x"))   # NotADirectoryError: absent
    finally:
        os.chmod(locked, 0o755)


# ---------------------------------------------------------------------------------------------------------------------
# Review fixes (2026-11-29): the two launch fixes, the stale-chunk check, preflight on an outage, DEST guards, slices
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_defaults_rawlabels_to_the_snapshot_beside_r3(tmp_path):
    """999e15b: on klone round 3's rawLabels snapshot sits beside $R3, not inside it."""
    r = _dry_run(tmp_path, RAWLABELS=None)                   # the fixture's copy is inside R3, the old default
    assert r.returncode == 2 and "no rawLabels CSVs" in r.stderr and "sbatch" not in r.stdout
    beside = tmp_path / "rawlabels"
    shutil.copytree(tmp_path / "round3" / "rawlabels", beside)
    r = _dry_run(tmp_path, RAWLABELS=None)
    assert r.returncode == 0, r.stderr
    pre = [line for line in r.stdout.splitlines() if "STEP=preflight" in line][0]
    assert f"RAWLABELS={beside}," in pre


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_refuses_a_rawlabels_directory_without_csvs(tmp_path):
    """999e15b: an empty glob hashes to e3b0c442... and fails G0 in preflight, after the chain is queued."""
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.txt").write_text("not a csv\n")
    for path in (empty, tmp_path / "absent"):
        r = _dry_run(tmp_path, RAWLABELS=str(path))
        assert r.returncode == 2 and "no rawLabels CSVs" in r.stderr and "sbatch" not in r.stdout
    text = read_launcher("crop_constant_submit.sh")
    assert text.index('compgen -G "$RAWLABELS/*.csv"') < text.index("sb --chdir")


def test_the_recrop_job_clears_conda_prefix_before_loading_conda():
    """02a956c: sbatch --export=ALL carries the submitting shell's CONDA_PREFIX, Lmod then refuses `module load
    conda`, and set -e made that fatal (job 43577059)."""
    text = read_launcher("crop_constant_recrop.slurm")
    lines = [line.strip() for line in text.splitlines()]
    assert "set -euo pipefail" in lines and "unset CONDA_PREFIX" in lines
    assert lines.index("unset CONDA_PREFIX") < lines.index("module load conda") < lines.index(
        'eval "$(conda shell.bash hook)"')
    assert lines.index("set -euo pipefail") < lines.index("unset CONDA_PREFIX")


def test_recrop_refuses_a_complete_chunk_file_with_an_older_header(r3, tmp_path):
    """A chunk of #127's columns whose every row is final used to return early, before the header check."""
    root, frame = r3
    work = str(tmp_path / "w")
    run_recrop(root, frame, work)
    path = cc.chunk_path(work, 0)
    old = pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns=["read_store"])
    old.to_csv(path, index=False)
    with pytest.raises(ValueError, match="another header"):
        run_recrop(root, frame, work)
    w2 = str(tmp_path / "w2")
    run_recrop(root, frame, w2)
    again = cc.recrop(frame, w2, 0, 1000, stored_root=root, pano_reader=FakeReader(), render=FakeRender())
    assert again["processed"] == 0                                         # a current complete chunk still resumes


def _unavailable(*a, **k):
    raise dg.PanoStoreUnavailable("pano store stat failed for /s/pub-a/AA/AA0000.jpg: [Errno 13] Permission denied")


def test_preflight_records_an_unavailable_store_as_a_failure(r3_400, tmp_path, monkeypatch):
    root, panos = r3_400
    monkeypatch.setattr(cc, "locate_store", _unavailable)
    rec = _preflight(root, _store(tmp_path, panos))
    assert rec["g0"]["passed"] and not rec["store"]["passed"]
    assert "unavailable" in rec["store"]["failures"][0] and "Permission denied" in rec["store"]["failures"][0]
    assert rec["store"]["panoramas"] is None and rec["store"]["missing_files"] is None     # unknown, not empty


def test_the_preflight_command_writes_its_record_and_fails_on_an_unavailable_store(r3_400, tmp_path, monkeypatch):
    """preflight.json is written (no traceback first) and the command still exits non-zero: fail closed."""
    root, panos = r3_400
    store = _store(tmp_path, panos)
    monkeypatch.setattr(cc, "locate_store", _unavailable)
    out = str(tmp_path / "preflight.json")
    with pytest.raises(SystemExit) as e:
        cc.main(["preflight", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
                 "CurbRamp", "--pano-store", store, "--out", out])
    assert e.value.code and "preflight failed" in str(e.value.code)
    with open(out) as f:
        rec = json.load(f)
    assert not rec["store"]["passed"] and any("unavailable" in x for x in rec["store"]["failures"])


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("dest", ["/gscratch/scrubbed/tester/crop-constant-2026-11/a,b",
                                  "/gscratch/scrubbed/tester/crop-constant-2026-11/a b"])
def test_submit_refuses_a_destination_that_sbatch_export_would_split(tmp_path, dest):
    r = _dry_run(tmp_path, DEST=dest)
    assert r.returncode == 2 and "',' or a space" in r.stderr and "sbatch" not in r.stdout


def fake_realpath_python(tmp_path, mapping):
    """A ``PYTHON`` for the submit script whose ``os.path.realpath`` answers ``mapping`` first (the script's
    ``canon``), so a symlink under ``/gscratch`` can be simulated without one; every other call is the real Python."""
    path = tmp_path / "fakepy"
    path.write_text(f"""#!{sys.executable}
import os, sys
MAP = {mapping!r}
if sys.argv[1:2] == ["-c"]:
    _real = os.path.realpath
    os.path.realpath = lambda p: MAP.get(p, _real(p))
    code = sys.argv[2]
    sys.argv = ["-c"] + sys.argv[3:]
    exec(compile(code, "<string>", "exec"), {{"__name__": "__main__"}})
else:
    os.execv(sys.executable, [sys.executable] + sys.argv[1:])
""")
    path.chmod(0o755)
    return str(path)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("dest, resolved", [
    ("/gscratch/scrubbed/tester/crop-constant-2026-11/store", "/gscratch/makelab/tester/store"),  # $W is a link
    ("/gscratch/scrubbed/tester/crop-constant-2026-11/sub/store", "/elsewhere/store"),           # $W/sub is a link
])
def test_submit_refuses_a_destination_that_resolves_outside_the_working_directory(tmp_path, dest, resolved):
    """Without SHARED_STORE as well: the resolved DEST must still lie inside $W."""
    r = _dry_run(tmp_path, DEST=dest, PYTHON=fake_realpath_python(tmp_path, {dest: resolved}))
    assert r.returncode == 2 and f"resolves to {resolved}, outside" in r.stderr and "sbatch" not in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_accepts_a_destination_under_klones_mmfs1_prefix(tmp_path):
    """On klone /gscratch resolves under /mmfs1; canon drops the prefix, so the valid default still passes."""
    W = "/gscratch/scrubbed/tester/crop-constant-2026-11"
    plain = _dry_run(tmp_path)
    r = _dry_run(tmp_path, PYTHON=fake_realpath_python(tmp_path, {f"{W}/store": f"/mmfs1{W}/store"}))
    assert r.returncode == 0, r.stderr
    strip = lambda out: [x for x in out.splitlines() if sys.executable not in x and "fakepy" not in x]
    assert strip(r.stdout) == strip(plain.stdout)                          # every printed command unchanged


def test_slices_record_the_largest_one_deployment_share_and_the_report_shows_it():
    part = pd.DataFrame({"slice": ["a"] * 4 + ["b"] * 2, "city": ["x", "x", "x", "y", "y", "z"],
                         "label_class": ["incorrect", "correct"] * 3, "_row": range(6)})
    rows = cc._slice_rows(part, part, np.zeros((1, 6)), np.zeros((1, 6)), "tag", "test", 4000)
    assert {r["slice"]: r["max_city_share"] for r in rows} == {"a": 0.75, "b": 0.5}
    base = {"git_commit": "x", "git_dirty": False, "seeds": [42], "alpha": 0.05, "m": 2,
            "readout": {"outcome": "no_change", "reading": "", "caveat": None, "verdicts": {}, "why": {}},
            "types": {"CurbRamp": {"cells": {}, "slices": [dict(r, base_auc=None, arm_auc=None, delta=None)
                                                           for r in rows]}}}
    text = cc.report_tables(base, set())
    assert "| thin | max city share |" in text and "| 75% |" in text
    old = copy.deepcopy(base)                                              # a compare.json from before the fix
    for r in old["types"]["CurbRamp"]["slices"]:
        del r["max_city_share"]
    old_text = cc.report_tables(old, set())
    assert "max city share" not in old_text and "| train n | thin |\n" in old_text


# ---------------------------------------------------------------------------------------------------------------------
# Post-merge review of #134 (2026-12-02), should-fix 3: the seven mutants that survived the suite
# ---------------------------------------------------------------------------------------------------------------------

def _spy_preflight(monkeypatch, root):
    """Replace ``cc.preflight`` by the real check with this round 3's pins and package (so G0 passes off klone),
    recording the keyword arguments the command passed."""
    real, seen = cc.preflight, {}
    pins, _ = cc.da.input_pins(root, os.path.join(root, "rawlabels"), ("CurbRamp",))

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **{**k, "package": lambda: "pkg@abc", "versions": {v: "1" for v in cc.REQUIRED_VERSIONS},
                           "expected_pins": pins})
    monkeypatch.setattr(cc, "preflight", spy)
    return seen


def _preflight_cmd(root, store, out, *extra):
    with pytest.raises(SystemExit) as e:
        cc.main(["preflight", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
                 "CurbRamp", "--pano-store", store, "--out", out, *extra])
    with open(out) as f:
        return e.value.code, json.load(f)


def test_the_preflight_command_passes_complete_types_to_the_check(r3_400, tmp_path, monkeypatch):
    """The job's --complete-types reaches preflight(): one missing panorama is within G2 on its own, and fails only
    as a complete type (mutant: cmd_preflight drops complete_types)."""
    root, panos = r3_400
    files = [f"{c}/{p[:2]}/{p}.jpg" for c, p in panos]
    store = mkstore(tmp_path / "s", files[1:])
    seen = _spy_preflight(monkeypatch, root)
    cc.main(["preflight", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types", "CurbRamp",
             "--pano-store", store, "--out", str(tmp_path / "plain.json")])           # passes: exits normally
    code, rec = _preflight_cmd(root, store, str(tmp_path / "strict.json"), "--complete-types", "CurbRamp")
    assert tuple(seen["complete_types"]) == ("CurbRamp",)
    assert code and rec["store"]["complete_types"] == ["CurbRamp"]
    assert "1 panoramas in no store" in rec["store"]["failures"][0]


def test_the_preflight_command_passes_the_shared_store_to_the_check(r3_400, tmp_path, monkeypatch):
    """The job's --shared-store and --shared-staged reach preflight(): a store staged 21 days ago fails there
    (mutant: cmd_preflight drops shared_store)."""
    root, panos = r3_400
    files = [f"{c}/{p[:2]}/{p}.jpg" for c, p in panos]
    shared = mkstore(tmp_path / "shared", files)
    _spy_preflight(monkeypatch, root)
    old = (datetime.date.today() - days(21)).isoformat()
    code, rec = _preflight_cmd(root, shared, str(tmp_path / "p.json"), "--shared-store", shared,
                               "--shared-staged", old)
    assert code and not rec["store"]["passed"] and "more than 20" in rec["store"]["failures"][-1]
    assert rec["store"]["shared_stage_date"] is None


def test_the_recrop_command_passes_complete_types_to_the_re_cut(r3, tmp_path, monkeypatch):
    """The job's --complete-types reaches recrop(), where a no_pano of that type stops the task (mutant: cmd_recrop
    drops complete_types)."""
    root, frame = r3
    seen = {}

    def spy(*a, **k):
        seen.update(k)
        return {"processed": 0, "seconds": 0.0, "statuses": {}}
    monkeypatch.setattr(cc, "recrop", spy)
    monkeypatch.setattr(dg, "resolve_device", lambda allow_cpu: None)
    store = mkstore(tmp_path / "s", files_of(frame))
    cc.main(["recrop", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
             "CurbRamp,SurfaceProblem", "--work", str(tmp_path / "w"), "--chunk", "0", "--time-limit", "8:00:00",
             "--pano-store", store, "--complete-types", "SurfaceProblem", "--allow-cpu"])
    assert tuple(seen["complete_types"]) == ("SurfaceProblem",)


def _assignment(name, var):
    """The one line of launcher ``name`` that sets ``var``'s default."""
    lines = [x for x in read_launcher(name).splitlines() if x.startswith(f'{var}="${{{var}:-')]
    assert len(lines) == 1, lines
    return lines[0].split(";")[0]


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("name", LAUNCHERS)
def test_both_launchers_default_rawlabels_to_the_snapshot_beside_r3(name):
    """999e15b changed two defaults; the job file's own is what section 9's SMOKE=1 recipe runs on (mutant: the job
    file's default goes back to $R3/rawlabels)."""
    line = _assignment(name, "RAWLABELS")
    r = subprocess.run(["bash", "-c", f'R3=/g/makelab/u/sva/retrain-2026-10; unset RAWLABELS; {line}; echo "$RAWLABELS"'],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "/g/makelab/u/sva/rawlabels"


def test_the_stage_date_is_the_earliest_change_time(tmp_path, monkeypatch):
    """A pull that ran over several days is dated by its first day, the conservative end for the purge window
    (mutant: max instead of min). st_ctime cannot be set back, so os.stat is replaced for the store's paths."""
    store = mkstore(tmp_path / "s", ["pub-a/AA/AA1.jpg", "pub-a/BB/BB2.jpg"])
    day = datetime.datetime(2026, 11, 23, 12).timestamp()
    ctimes = {os.path.join(store, dg.PANO_STORE_MARKER): day + 2 * 86400,
              os.path.join(store, "pub-a/AA/AA1.jpg"): day,
              os.path.join(store, "pub-a/BB/BB2.jpg"): day + 86400}
    real = os.stat

    class St:
        def __init__(self, t):
            self.st_ctime = t

    monkeypatch.setattr(cc.os, "stat", lambda p, *a, **k: St(ctimes[p]) if p in ctimes else real(p, *a, **k))
    assert cc.store_stage_date(store, ["pub-a/AA/AA1.jpg", "pub-a/BB/BB2.jpg", "pub-a/ZZ/gone.jpg"]) == \
        datetime.date(2026, 11, 23)
    assert cc.store_stage_date(store) == datetime.date(2026, 11, 25)                # the marker alone


def test_read_from_stores_checks_the_marker_of_a_store_without_the_city(tmp_path):
    """A panorama in no store, from a city only the first store has: the second store's vanished marker is still an
    outage, not a no_pano read from the first (mutant: the marker loop removed)."""
    a = mkstore(tmp_path / "a", ["pub-a/AA/AA1.jpg"])
    b = mkstore(tmp_path / "b", ["other/CC/CC3.jpg"])
    assert cc.read_from_stores((a, b), "pub-a", "ZZ9", dg.read_store_panorama)[0] == "no_pano"
    os.remove(os.path.join(b, dg.PANO_STORE_MARKER))
    with pytest.raises(dg.PanoStoreUnavailable, match="marker"):
        cc.read_from_stores((a, b), "pub-a", "ZZ9", dg.read_store_panorama)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_the_submit_script_refuses_a_dest_that_is_a_symlink(tmp_path):
    """The leaf guard, the only one when DEST links to another directory inside $W (the resolved path is then still
    inside $W). $W cannot exist off klone, so the guard's own line is run against a real link (mutant: guard
    removed)."""
    lines = [x for x in read_launcher("crop_constant_submit.sh").splitlines() if x.startswith('[ ! -L "$DEST" ]')]
    assert len(lines) == 1
    (tmp_path / "real").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "link")
    for dest, code in ((tmp_path / "link", 2), (tmp_path / "real", 0)):
        r = subprocess.run(["bash", "-c", f'DEST="{dest}"; {lines[0]}'], capture_output=True, text=True)
        assert r.returncode == code and (("is a symlink" in r.stderr) == (code == 2))


# ---------------------------------------------------------------------------------------------------------------------
# Post-merge review of #134 (2026-12-02): should-fix 4, the second review's findings and the nits
# ---------------------------------------------------------------------------------------------------------------------

def test_the_shared_store_check_record_carries_the_require_complete_failure(r3, tmp_path):
    """agy 1: shared_store_check.json said passed with no failure while the command exited on the missing panorama."""
    root, frame = r3
    sp = files_of(frame, "SurfaceProblem")
    shared = mkstore(tmp_path / "shared", sp[1:])
    out = str(tmp_path / "check.json")
    with pytest.raises(SystemExit) as e:
        cc.main(["shared-store-check", "--root", root, "--types", "CurbRamp,SurfaceProblem", "--shared-store", shared,
                 "--require-complete", "--out", out])
    assert "1 panoramas missing" in str(e.value.code)
    with open(out) as f:
        rec = json.load(f)
    assert rec["passed"] is False and rec["failures"] == ["1 panoramas missing"] and rec["missing"] == 1
    cc.main(["shared-store-check", "--root", root, "--types", "CurbRamp,SurfaceProblem", "--shared-store", shared,
             "--out", out])                                                   # without it the record still passes
    with open(out) as f:
        assert json.load(f)["passed"] is True


def test_an_unmarked_shared_store_is_not_searched(r3, tmp_path):
    """agy 2: without its marker the store counts as holding nothing (in_shared_store 0), so its files are missing too,
    not found by a stat that ignores the marker."""
    root, frame = r3
    sp = files_of(frame, "SurfaceProblem")
    shared = mkstore(tmp_path / "shared", sp, marker=False)
    rec = cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",))
    assert not rec["passed"] and rec["per_type"]["SurfaceProblem"]["in_shared_store"] == 0
    assert rec["missing"] == sorted(sp) and rec["per_type"]["SurfaceProblem"]["missing_from_search_stores"] == len(sp)
    own = mkstore(tmp_path / "own", sp)                                       # another, marked store still counts
    assert cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",),
                                 search_stores=f"{own}:{shared}")["missing"] == []


def test_the_recrop_command_stops_on_a_gone_shared_marker_when_pano_store_lists_it(r3, tmp_path):
    """agy 3: the launcher always lists the shared store in --pano-store; its gone marker must still be
    PanoStoreUnavailable from the shared-store check, not the marker loop's SystemExit."""
    root, frame = r3
    own = mkstore(tmp_path / "own", files_of(frame, "CurbRamp"))
    shared = mkstore(tmp_path / "shared", files_of(frame, "SurfaceProblem"))
    os.remove(os.path.join(shared, dg.PANO_STORE_MARKER))
    with pytest.raises(dg.PanoStoreUnavailable, match="gone"):
        cc.main(["recrop", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
                 "CurbRamp,SurfaceProblem", "--work", str(tmp_path / "w"), "--chunk", "0", "--time-limit", "8:00:00",
                 "--pano-store", f"{own}:{shared}", "--shared-store", shared, "--shared-staged",
                 datetime.date.today().isoformat(), "--allow-cpu"])
    assert not os.path.exists(str(tmp_path / "w" / "recrop"))


@pytest.mark.parametrize("which", ["marker", "file"])
def test_a_stat_error_in_the_stage_date_is_an_outage(tmp_path, monkeypatch, which):
    """agy 4: an OSError other than a missing file is PanoStoreUnavailable, as in held(), not a bare traceback."""
    store = mkstore(tmp_path / "s", ["pub-a/AA/AA1.jpg"])
    bad = os.path.join(store, dg.PANO_STORE_MARKER if which == "marker" else "pub-a/AA/AA1.jpg")
    real = os.stat

    def stat(p, *a, **k):
        if p == bad:
            raise PermissionError(13, "Permission denied", p)
        return real(p, *a, **k)
    monkeypatch.setattr(cc.os, "stat", stat)
    with pytest.raises(dg.PanoStoreUnavailable, match="Permission denied"):
        cc.store_stage_date(store, ["pub-a/AA/AA1.jpg", "pub-a/ZZ/gone.jpg"])


def test_preflight_refuses_a_complete_type_outside_its_types(r3_400, tmp_path):
    """agy 5: a complete type that is not among the types selected no row and passed unread."""
    root, panos = r3_400
    rec = _preflight(root, _store(tmp_path, panos), complete_types=("Obstacle",))
    assert not rec["store"]["passed"] and "Obstacle" in rec["store"]["failures"][0]


def test_pano_stores_takes_path_objects():
    """agy 6."""
    import pathlib
    assert cc.pano_stores(pathlib.Path("/w/store")) == ("/w/store",)
    assert cc.pano_stores([pathlib.Path("/a"), "/b"]) == ("/a", "/b")


def test_max_city_share_counts_rows_without_a_city_and_survives_none():
    """agy 7: an all-null city raised IndexError, and a slice with one city in four rows read 100 %."""
    part = pd.DataFrame({"slice": ["a"] * 4 + ["b"] * 2, "city": ["x", None, None, None, None, None],
                         "label_class": ["incorrect", "correct"] * 3, "_row": range(6)})
    rows = cc._slice_rows(part, part, np.zeros((1, 6)), np.zeros((1, 6)), "tag", "test", 4000)
    assert {r["slice"]: r["max_city_share"] for r in rows} == {"a": 0.25, "b": None}


def test_preflight_on_an_outage_leaves_the_missing_counts_unknown(r3_400, tmp_path, monkeypatch):
    """Nit: an outage recorded "panoramas": null beside "missing_panoramas": 0 and wrote an empty missing list."""
    root, panos = r3_400
    store = _store(tmp_path, panos)
    monkeypatch.setattr(cc, "locate_store", _unavailable)
    rec = _preflight(root, store)
    assert rec["store"]["panoramas"] is None and rec["store"]["missing_panoramas"] is None
    assert rec["store"]["missing_files"] is None
    out = str(tmp_path / "preflight.json")
    stale = tmp_path / "preflight_missing.txt"
    stale.write_text("an/earlier/run.jpg\n")
    with pytest.raises(SystemExit):
        cc.main(["preflight", "--root", root, "--rawlabels-dir", os.path.join(root, "rawlabels"), "--types",
                 "CurbRamp", "--pano-store", store, "--out", out])
    assert not stale.exists()                                                 # no list, and no earlier one left


def test_the_module_docstring_gives_the_launchers_age_limit():
    """Nit: the docstring said 20 days before the launch; the launcher refuses above 18 (20 less CHAIN_DAYS)."""
    assert cc.MAX_SHARED_STORE_AGE_DAYS - cc.CHAIN_DAYS == 18
    assert "at most 18 days before the launch" in " ".join(cc.__doc__.split())


def _readout_record(test_within=True):
    cell = {"unestimable": None, "k": 5, "point": -0.0044, "reg_lo": -0.0103, "reg_hi": 0.0011, "hier_lo": -0.0112,
            "hier_hi": 0.0021, "seed_deltas": [-0.004] * 5, "heldout_within": -0.0095, "mdd": 0.0068}
    if test_within:
        cell["test_within"] = -0.0031
    return {"git_commit": "x", "git_dirty": False, "seeds": [42, 43, 44, 45, 46], "alpha": 0.05, "m": 2,
            "readout": {"outcome": "no_change", "reading": "", "caveat": None, "verdicts": {"CurbRamp": {4000: "fail"}},
                        "why": {"CurbRamp": {4000: "lower bound"}}},
            "types": {"CurbRamp": {"cells": {4000: cell}, "slices": []}}}


def test_the_report_calls_the_mdd_a_lower_half_width_and_adds_the_within_city_test_delta():
    """Should-fix 4: the generator kept the "MDD" label the doc disowns, and had no within-city test Δ."""
    text = cc.report_tables(_readout_record(), set())
    assert "MDD" not in text and "| lower half-width |" in text and "not a minimum detectable difference" in text
    assert "| within-city Δ test |" in text and "| -0.0031 |" in text
    head = [x for x in text.splitlines() if x.startswith("| type | arm | Δ test")][0]
    row = [x for x in text.splitlines() if x.startswith("| CurbRamp | c4000 |")][0]
    assert head.count("|") == row.count("|")                                 # the new column lines up
    old = cc.report_tables(_readout_record(test_within=False), set())         # a compare.json from before
    assert "within-city Δ test" not in old and "| lower half-width |" in old


def test_compare_records_the_within_city_test_delta_and_prints_the_upper_ends(tmp_path, capsys, monkeypatch):
    work = str(tmp_path / "w")
    make_family(work, gain=0.8)
    res = cc.compare_type(work, "CurbRamp", seeds=(42, 43, 44, 45, 46), n_boot=50)
    for c in (4000, 8000):                                                    # a planted gain shows within city
        assert res["cells"][c]["test_within"] is not None and res["cells"][c]["test_within"] > 0
        assert res["cells"][c]["heldout_within"] is not None and res["cells"][c]["heldout_within"] > 0   # R3 input
    cc.main(["compare", "--work", work, "--types", "CurbRamp", "--n-boot", "20", "--out", str(tmp_path / "c.json")])
    out = capsys.readouterr().out
    assert "MDD" not in out and "lower half-width" in out and "within-city Δ test +" in out
    assert re.search(r"registered \[[-+]\d\.\d{4}, [-+]\d\.\d{4}\], hierarchical \[", out)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("env, word", [
    ({"TYPES": "CurbRamp,SurfaceProblem"}, "TYPES="),                                         # agy 8
    ({"SHARED_STORE": "/gscratch/scrubbed/tester/pano-stage/context-arms",
      "SHARED_TYPES": "CurbRamp,SurfaceProblem"}, "SHARED_TYPES="),                           # agy 8
    ({"RAWLABELS": "rel_probe"}, "must be an absolute path"),                                 # nit: RAWLABELS guard
    ({"R3": "round3"}, "must be an absolute path"),
    ({"RAWLABELS": "/x/raw,labels"}, "',' or a space"),
    ({"RAWLABELS": "/x/raw labels"}, "',' or a space"),
    ({"RESTAGE": "0", "PANO_STORE": "/path/a,/path/b"}, "',' or a space"),                   # agy 10
    ({"RESTAGE": "0", "PANO_STORE": "/path/a /path/b"}, "',' or a space"),
    ({"SHARED_STORE": "/"}, "file system root"),                                              # agy 11
    ({"SHARED_STORE": "//"}, "file system root"),
])
def test_submit_refuses_what_sbatch_export_or_the_jobs_would_misread(tmp_path, env, word):
    r = _dry_run(tmp_path, **env)
    assert r.returncode == 2 and word in r.stderr and "sbatch" not in r.stdout, (r.returncode, r.stderr)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_drops_trailing_slashes_from_a_hand_set_pano_store(tmp_path):
    """agy 9: PANO_STORE=$DEST:$SHARED_STORE/ was refused as not listing the shared store."""
    shared = _shared_fixture(tmp_path)
    W = "/gscratch/scrubbed/tester/crop-constant-2026-11"
    r = _dry_run(tmp_path, SHARED_STORE=shared, PANO_STORE=f"{W}/store/:{shared}//")
    assert r.returncode == 0, r.stderr
    pre = [line for line in r.stdout.splitlines() if "STEP=preflight" in line][0]
    assert f"PANO_STORE={W}/store:{shared}," in pre


def test_every_set_e_job_file_clears_conda_prefix_before_loading_conda():
    """Nit 18: 02a956c fixed one file; the six siblings with set -e had the same fatal `module load conda`. Every
    .slurm and .sh file here and under analysis/ that loads conda under set -e either unsets CONDA_PREFIX first or
    makes the load non-fatal (`|| true`, as round4_submit.sh does)."""
    paths = sorted(os.path.join(d, f) for d in (REPO, os.path.join(REPO, "analysis")) for f in os.listdir(d)
                   if f.endswith((".slurm", ".sh")))
    checked = []
    for path in paths:
        with open(path) as f:
            lines = [x.strip() for x in f.read().splitlines()]
        loads = [i for i, x in enumerate(lines) if x.startswith("module load conda")]
        if not loads or not any(x.startswith("set -e") for x in lines):
            continue
        for i in loads:
            assert lines[i].endswith("|| true") or "unset CONDA_PREFIX" in lines[:i], (path, lines[i])
        checked.append(os.path.basename(path))
    assert len(checked) >= 8 and "round4_submit.sh" in checked, checked


# ---------------------------------------------------------------------------------------------------------------------
# Review 2 of #135 (2026-12-02): the held-out sign, the unestimable row, the guards, the unmarked stores
# ---------------------------------------------------------------------------------------------------------------------

def test_within_delta_is_arm_minus_baseline_and_none_without_a_reading():
    """Should-fix 1: the sign of the held-out within-city Δ (an R3 input) and the None guard."""
    y = np.array([0, 1] * 10, bool)
    city = np.array(["a"] * 10 + ["b"] * 10)
    good = np.tile(np.where(y, 0.9, 0.1), (2, 1))                            # 2 seeds, perfect ranking
    flat = np.tile(np.where(y, 0.4, 0.6) * np.linspace(1, 1.1, 20), (2, 1))  # wrong way round
    assert cc._within_delta(y, good, flat, city) > 0 and cc._within_delta(y, flat, good, city) < 0
    small = np.array(["a"] * 9 + ["b"] * 11)                                   # a has 9 rows; b still qualifies
    assert cc._within_delta(y, good, flat, small) is not None
    assert cc._within_delta(y, good, flat, np.array([f"c{i}" for i in range(20)])) is None   # none qualifies
    assert cc._within_delta(y, good[:0], flat[:0], city) is None               # no seed (nit 7)


def test_an_unestimable_row_has_every_cell_with_and_without_the_within_city_column():
    """Nit 1: with the within-city test column the unestimable row was one cell short."""
    for tw in (True, False):
        rec = _readout_record(test_within=tw)
        rec["types"]["CurbRamp"]["cells"][8000] = {"unestimable": "c8000 has 4 of the 5 registered seeds", "k": 5}
        if tw:
            rec["types"]["CurbRamp"]["cells"][8000]["test_within"] = None
        text = cc.report_tables(rec, set())
        head = [x for x in text.splitlines() if x.startswith("| type | arm | Δ test")][0]
        row = [x for x in text.splitlines() if x.startswith("| CurbRamp | c8000 |")][0]
        assert head.count("|") == row.count("|") and "| unestimable | c8000 has 4" in row
        if not tw:                                                            # an old record renders as before
            assert row == "| CurbRamp | c8000 | | | | | | unestimable | c8000 has 4 of the 5 registered seeds | |"


def test_shared_store_check_skips_every_unmarked_store_it_searches(r3, tmp_path):
    """Nit 5: an unmarked own store holding the panorama the shared store lacks passed, then preflight refused it."""
    root, frame = r3
    sp = files_of(frame, "SurfaceProblem")
    shared = mkstore(tmp_path / "shared", sp[1:])
    own = mkstore(tmp_path / "own", sp[:1], marker=False)
    rec = cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",), search_stores=f"{own}:{shared}")
    assert rec["missing"] == [sp[0]] and rec["unmarked_search_stores"] == ["own"] and rec["search_stores"] == ["shared"]
    mkstore(tmp_path / "own")                                                 # its marker back: found there
    assert cc.shared_store_check(root, TYPES, shared, ("SurfaceProblem",), search_stores=f"{own}:{shared}")[
        "missing"] == []


def test_pano_stores_splits_a_single_path_like_a_string_and_keeps_sequence_members_whole():
    """Nit 8: the docstring now says so."""
    import pathlib
    assert cc.pano_stores(pathlib.Path("/a/run-12:30/store")) == ("/a/run-12", "30/store")
    assert cc.pano_stores([pathlib.Path("/a/run-12:30/store")]) == ("/a/run-12:30/store",)
    assert "split on ``:``" in " ".join(cc.pano_stores.__doc__.split())


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("env, word", [
    ({"RESTAGE": "0", "PANO_STORE": ":"}, "lists no store"),
    ({"RESTAGE": "0", "PANO_STORE": "./store"}, "must be an absolute path"),
    ({"RESTAGE": "0", "PANO_STORE": "/a/store:rel"}, "must be an absolute path"),
    ({"RESTAGE": "0", "PANO_STORE": "/a/store\t/b"}, "',' or a space"),
    ({"RESTAGE": "0", "PANO_STORE": "/a/store\n/b/store"}, "',' or a space"),
    ({"DEST": "/gscratch/scrubbed/tester/crop-constant-2026-11/a\tb"}, "',' or a space"),
    ({"DEST": "/gscratch/scrubbed/tester/crop-constant-2026-11/a\nb"}, "',' or a space"),
    ({"RAWLABELS": "/x/raw\tlabels"}, "',' or a space"),
    ({"R3": "/x/round\n3"}, "',' or a space"),
    ({"SHARED_STORE": "/gscratch/scrubbed/tester/pano\tstage"}, "',' or a space"),
    ({"SHARED_STORE": "/."}, "file system root"),
])
def test_submit_refuses_an_empty_or_relative_pano_store_and_any_whitespace(tmp_path, env, word):
    """Nit 4: one whitespace pattern (tab and newline too) for every path that goes through sbatch --export, and
    PANO_STORE refused when it lists no store or a relative one."""
    r = _dry_run(tmp_path, **env)
    assert r.returncode == 2 and word in r.stderr and "sbatch" not in r.stdout, (r.returncode, r.stderr)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_submit_refuses_a_shared_store_that_resolves_to_the_root(tmp_path):
    """Nit 6: the root guard on the resolved path too."""
    link = tmp_path / "looks-like-a-store"
    os.symlink("/", link)
    r = _dry_run(tmp_path, SHARED_STORE=str(link))
    assert r.returncode == 2 and "resolves to /, the file system root" in r.stderr and "sbatch" not in r.stdout
