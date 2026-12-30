"""The pure parts of analysis/mapillary_shadow.py and the levelled-crop path it adds to ai_labels_eval.py crops: the
reference status, the geometry flags, the rig-to-level inverse, the selection on a synthetic rawLabels export, the
served vote, the evidence classes and the report on a tiny synthetic run. No GPU, no network."""
import doctest
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

import crop_pose
from analysis import ai_labels_eval as ae
from analysis import mapillary_shadow as ms
from conftest import require_review_sheet

AI = ms.dg.AI_USER_ID
MLY = "1792391791667719"


def vote(user, v, vt="Human"):
    return {"user_id": user, "validation": v, "validator_type": vt}


def test_doctests():
    for mod in (ms, crop_pose):
        failed, _ = doctest.testmod(mod)
        assert failed == 0


@pytest.mark.parametrize("pitch,roll", [(-4.0, 6.0), (3.0, 0.0), (0.0, -7.5), (12.0, 9.0)])
@pytest.mark.parametrize("x,y", [(0.3, 0.62), (0.01, 0.55), (0.99, 0.8), (0.5, 0.2)])
def test_rig_to_level_norm_centres_the_levelled_view_on_the_rig_pixel(x, y, pitch, roll):
    from sidewalk_panorama_tools.geometry import label_view, rays_to_lonlat
    xl, yl = crop_pose.rig_to_level_norm(x, y, pitch, roll)
    view, tilt = label_view(xl, yl, 90, 64, pitch, roll, 1.0)
    assert tilt is not None
    from sidewalk_panorama_tools.geometry import lonlat_to_ray
    centre = lonlat_to_ray(view.yaw_deg, view.pitch_deg)  # the view's forward ray, level frame
    lon, lat = rays_to_lonlat(centre, tilt)
    assert ((float(lon) / 360 + 0.5) % 1.0) == pytest.approx(x, abs=1e-9)
    assert 0.5 - float(lat) / 180 == pytest.approx(y, abs=1e-9)


def test_rig_to_level_norm_moves_the_point_by_about_the_tilt():
    # a camera pitched 5 degrees (package sign: nose down) at the forward bearing: a rig point on the rig horizon
    # is 5 degrees off the true horizon
    xl, yl = crop_pose.rig_to_level_norm(0.5, 0.5, 5.0, 0.0)
    assert abs(ms.elevation_deg(yl)) == pytest.approx(5.0, abs=1e-6)


def test_ref_status_and_flags():
    assert ms.ref_status(1, 0, 3) == "unsure_dominant"  # one Agree among three Unsure is not a reference
    assert ms.ref_status(3, 1, 3) == "agree"
    assert ms.ref_status(1, 1, 1) == "tie"
    f = ms.geometry_flags(-50.0, 0.01, -0.02)
    assert f["nadir"] == 1 and f["placeholder_pose"] == 1 and f["tilt_gt2"] == 0
    f = ms.geometry_flags(-20.0, None, None)
    assert f["placeholder_pose"] == 0 and f["tilt_gt2"] == 0 and np.isnan(f["sfm_tilt_deg"])
    assert ms.geometry_flags(-5.0, 0, 0)["far"] == 1 and ms.geometry_flags(-6.0, 0, 0)["far"] == 0


def test_classify_does_not_gate_tiny_n_on_the_lower_bound():
    assert ms.classify(10, 10) == "underpowered"   # a perfect 10/10 is not a failure
    assert ms.classify(34, 34) == "underpowered"   # lower bound 0.898
    assert ms.classify(35, 35) == "supported"
    assert ms.classify(10, 5) == "failure"         # upper bound 0.77
    assert ms.classify(30, 28, 2, 0.6) == "failure"  # false Agrees concentrated in a flag


def test_worst_flag_finds_a_failing_flag_behind_one_with_as_many_or_more_false_agrees():
    tie = [("nadir", 2, 0.90), ("far", 2, 0.50)]
    more = [("nadir", 3, 0.90), ("far", 2, 0.50)]
    assert ms.worst_flag(tie)[0] == "far" and ms.worst_flag(more)[0] == "far"
    assert ms.worst_flag([("nadir", 0, float("nan")), ("far", 0, 1.0)])[0] == "nadir"  # none fails: the first listed


def _raw(tmp_path):
    rows = [
        # human CurbRamp, Agree majority, staff-placed
        dict(label_id=1, user_id="staff1", label_source="human", label_type="CurbRamp",
             validations=json.dumps([vote("c1", "Agree"), vote("staff1", "Agree"), vote(AI, "Disagree", "AI")]),
             pano_y=1800, camera_pitch=2.5, camera_roll=-0.5),
        # human Obstacle, Disagree
        dict(label_id=2, user_id="c1", label_source="human", label_type="Obstacle",
             validations=json.dumps([vote("c2", "Disagree")]), pano_y=2000, camera_pitch=0.0, camera_roll=0.0),
        # human SurfaceProblem, Unsure-dominant
        dict(label_id=3, user_id="c1", label_source="human", label_type="SurfaceProblem",
             validations=json.dumps([vote("c2", "Agree"), vote("c3", "Unsure"), vote("c4", "Unsure")]),
             pano_y=2700, camera_pitch=0.3, camera_roll=0.2),
        # AI CurbRamp: dropped
        dict(label_id=4, user_id=AI, label_source="ai", label_type="CurbRamp", validations="[]", pano_y=1600,
             camera_pitch=0.3, camera_roll=0.2),
        # human NoSidewalk: not an AI type
        dict(label_id=5, user_id="c1", label_source="human", label_type="NoSidewalk", validations="[]", pano_y=1600,
             camera_pitch=0.3, camera_roll=0.2),
        # human Crosswalk, unvoted
        dict(label_id=6, user_id="c1", label_source="human", label_type="Crosswalk", validations="[]", pano_y=1600,
             camera_pitch=0.3, camera_roll=0.2),
    ]
    df = pd.DataFrame(rows)
    df["pano_id"] = [str(int(MLY) + i) for i in range(len(df))]
    df["pano_source"] = "mapillary"
    df["pano_x"], df["pano_width"], df["pano_height"] = 1000, 5760, 2880
    for c in ("time_created", "severity", "tags"):
        df[c] = ""
    d = tmp_path / "raw"
    d.mkdir()
    df.to_csv(d / "laurens-ia.csv", index=False)
    return d


def test_select_keeps_human_ai_type_mapillary_labels(tmp_path):
    labels, inputs = ms.select_labels(str(_raw(tmp_path)), ["laurens-ia"], staff=frozenset({"staff1"}))
    assert labels.label_uid.tolist() == ["laurens-ia:6", "laurens-ia:1", "laurens-ia:2", "laurens-ia:3"]
    by = labels.set_index("label_id")
    assert by.loc["1", "ref_status"] == "agree" and by.loc["1", "human_disagree"] == 0  # the AI vote is not counted
    assert by.loc["1", "staff_placed"] == 1 and by.loc["1", "staff_votes"] == 1 and by.loc["1", "tilt_gt2"] == 1
    assert by.loc["2", "label_class"] == "incorrect" and by.loc["2", "placeholder_pose"] == 1
    assert by.loc["3", "ref_status"] == "unsure_dominant" and by.loc["3", "label_class"] == ""
    assert by.loc["3", "nadir"] == 1 and by.loc["1", "nadir"] == 0  # -78.75 and -22.5 degrees
    assert by.loc["6", "ref_status"] == "unvoted"
    assert inputs["laurens-ia"]["rows"] == 6


def test_select_refuses_a_label_source_that_contradicts_the_account(tmp_path):
    d = _raw(tmp_path)
    df = pd.read_csv(d / "laurens-ia.csv", dtype=str)
    df.loc[0, "label_source"] = "ai"
    df.to_csv(d / "laurens-ia.csv", index=False)
    with pytest.raises(ValueError, match="label_source"):
        ms.select_labels(str(d), ["laurens-ia"])


def _crops_inputs(tmp_path, pose=(3.0, -2.5), second_pose=(None, None)):
    """A two-panorama store and its labels.csv; by default the second label has no pose. Returns ``crops(out, *flags)``."""
    import cv2
    store = tmp_path / "store"
    (store / ms.dg.PANO_STORE_MARKER).parent.mkdir(parents=True)
    (store / ms.dg.PANO_STORE_MARKER).write_text("test store\n")
    rng = np.random.default_rng(0)
    for pid in (MLY, str(int(MLY) + 1)):
        p = store / "m" / pid[:2]
        p.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p / f"{pid}.jpg"), rng.integers(0, 255, (512, 1024, 3), dtype=np.uint8))
    labels = pd.DataFrame({"label_uid": ["m:1", "m:2"], "city": "m", "label_id": ["1", "2"],
                           "pano_id": [MLY, str(int(MLY) + 1)], "author": "human", "pano_source": "mapillary",
                           "label_class": "", "pano_x": 300, "pano_y": 320, "pano_width": 1024, "pano_height": 512,
                           "camera_pitch": [pose[0], second_pose[0]], "camera_roll": [pose[1], second_pose[1]]})
    labels.to_csv(tmp_path / "labels.csv", index=False)

    def crops(out, *flags, size=("--fixed-crop-half-px", "512")):
        ae.main(["crops", "--labels", str(tmp_path / "labels.csv"), "--pano-store", str(store), "--out", str(out),
                 "--allow-cpu", *size, *flags])
        return pd.read_csv(out / "manifest.csv", dtype=str, keep_default_na=False).set_index("label_uid")
    return crops


def _files(folder):
    """Every file under ``folder`` with its bytes."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_levelled_crops_render_and_skip_rows_without_a_pose(tmp_path):
    crops = _crops_inputs(tmp_path)
    out = tmp_path / "out"
    m = crops(out, "--level-with-pose")
    assert m.loc["m:1", "status"] == "ok" and m.loc["m:1", "tilt_applied"] == "1" and m.loc["m:1", "tilt_beta"] == "1.0"
    assert m.loc["m:2", "status"] == "no_pose"
    assert json.load(open(out / "crops_run.json"))["level_with_pose"] is True
    # and the served (rig-frame) crop of a human Mapillary label is untilted
    out2 = tmp_path / "out2"
    m2 = crops(out2)
    assert (m2.status == "ok").all() and (m2.tilt_applied == "0").all()


def _stop_after_one_label(monkeypatch, crops, out, *flags, **size):
    """Run ``crops`` and kill it at its second label, as a job that runs out of time is."""
    real, calls = ae.dg.save_webp, []

    def save(crop, path):
        calls.append(path)
        if len(calls) > 1:
            raise KeyboardInterrupt
        real(crop, path)
    with monkeypatch.context() as m:
        m.setattr(ae.dg, "save_webp", save)
        with pytest.raises(KeyboardInterrupt):
            crops(out, *flags, **size)
    assert not (out / "crops_run.json").exists()


@pytest.mark.parametrize("pose", [(3.0, -2.5), (0.0, 0.0)])     # a pose of 0 tilts nothing, so its row shows no arm
@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("first,second,match", [
    ((), ("--level-with-pose",), "cut without --level-with-pose"),
    (("--level-with-pose",), (), "cut with --level-with-pose"),
    ((), ("--fixed-crop-half-px", "300"), "cut with --fixed-crop-half-px 512; this run asks for 300"),
    ((), ("--tilt-beta", "1.0"), "cut with --tilt-beta 0.95; this run asks for 1.0")])
def test_crops_refuses_to_resume_under_other_settings(tmp_path, monkeypatch, first, second, match, finished, pose):
    """A resume keeps the crops it finds, so a folder of one setting must not be finished, and recorded, as another. A
    run that was stopped has no crops_run.json. The refused folder stays as it was, failed rows included."""
    crops = _crops_inputs(tmp_path, pose, second_pose=(None, None) if finished else pose)
    out = tmp_path / "out"
    if finished:
        crops(out, *first)
    else:
        _stop_after_one_label(monkeypatch, crops, out, *first)
    kept = _files(out)
    with pytest.raises(SystemExit, match=match):
        crops(out, *second)
    assert _files(out) == kept
    resumed = crops(out, *first).status                         # the same settings still resume
    assert resumed["m:1"] == "ok" and resumed["m:2"] == ("no_pose" if finished and first else "ok")
    assert json.load(open(out / "crops_run.json"))["level_with_pose"] is bool(first)


def test_a_folder_from_before_the_settings_file_still_resumes_by_its_run_record(tmp_path):
    """The record of an older levelled run may hold the --tilt-beta default, which its crops did not use."""
    crops = _crops_inputs(tmp_path)
    for name, flags, other in (("a", (), ("--level-with-pose",)), ("b", ("--level-with-pose",), ())):
        out = tmp_path / name
        crops(out, *flags)
        (out / "crops_settings.json").unlink()
        record = json.load(open(out / "crops_run.json"))
        json.dump(dict(record, tilt_beta=0.95), open(out / "crops_run.json", "w"))
        with pytest.raises(SystemExit, match="--level-with-pose; use another"):
            crops(out, *other)
        assert crops(out, *flags).status["m:1"] == "ok"
        assert json.load(open(out / "crops_settings.json"))["tilt_beta"] == (1.0 if flags else 0.95)
    out = tmp_path / "c"
    crops(out)
    (out / "crops_settings.json").unlink()
    with pytest.raises(SystemExit, match="cut with --tilt-beta 0.95"):
        crops(out, "--tilt-beta", "0.5")


@pytest.mark.parametrize("pose", [(3.0, -2.5), (0.0, 0.0)])     # a pose of 0 tilts nothing, but its row has beta 1.0
@pytest.mark.parametrize("first,second,sized", [
    ((), ("--level-with-pose",), "fixed"), (("--level-with-pose",), (), "fixed"), ((), (), "depth")])
def test_a_folder_without_a_record_is_refused_with_advice_from_its_rows(tmp_path, monkeypatch, first, second, sized, pose):
    """The message must not offer this run's own settings: pasted, they would open the folder to any run. Its advice,
    followed, lets the original command resume and no other, also for one depth-sized crop."""
    class Depth:
        def infer_image(self, view):
            return np.full(view.shape[:2], 5.0)
    monkeypatch.setattr(ae.dg, "load_depth_model", lambda *a: Depth())
    crops = _crops_inputs(tmp_path, pose, second_pose=pose)
    out = tmp_path / "out"
    fixed = {"size": ("--fixed-crop-half-px", "409")}
    right, wrong = ({"size": ()}, fixed) if sized == "depth" else ({}, {})
    _stop_after_one_label(monkeypatch, crops, out, *first, **right)
    (out / "crops_settings.json").unlink()
    kept = _files(out)
    for flags, size in ((first, right), (second, wrong)):
        with pytest.raises(SystemExit) as e:
            crops(out, *flags, **size)
        text = str(e.value).replace(str(out), "OUT")            # the path has numbers of its own
        assert "no record of how they were cut" in text and "not from this run's flags" in text
        assert "N is null if the ok rows have a depth_m, else their crop_half_px" in text
        assert "level_with_pose is true if human Mapillary rows have tilt_beta 1.0 and the run was not given --tilt-beta 1.0" in text
        assert "if unsure, use another --out" in text
        assert "512" not in text and "409" not in text and _files(out) == kept
    row = pd.read_csv(out / "manifest.csv").iloc[0]             # the advice, followed
    (out / "crops_settings.json").write_text(json.dumps({
        "fixed_crop_half_px": int(row.crop_half_px) if pd.isna(row.depth_m) else None,
        "level_with_pose": bool(row.tilt_beta == 1), "tilt_beta": row.tilt_beta}))
    with pytest.raises(SystemExit, match="holds crops cut with"):
        crops(out, *second, **wrong)
    assert (crops(out, *first, **right).status == "ok").all()


def _finished_with_two_failed(tmp_path, monkeypatch):
    """A finished folder: m:1 is ok, m:2 and m:3 cannot be saved. Returns ``crops``, the folder and the ids that fail."""
    crops = _crops_inputs(tmp_path, second_pose=(3.0, -2.5))
    labels = pd.read_csv(tmp_path / "labels.csv", dtype=str)
    pd.concat([labels, labels.iloc[1:].assign(label_uid="m:3", label_id="3")]).to_csv(tmp_path / "labels.csv", index=False)
    real, bad = ae.dg.save_webp, {"2": ValueError("cannot be written"), "3": ValueError("cannot be written")}

    def save(crop, path):
        label_id = os.path.basename(path).split("_")[1].split(".")[0]
        if label_id in bad:
            raise bad[label_id]
        real(crop, path)
    monkeypatch.setattr(ae.dg, "save_webp", save)
    out = tmp_path / "out"
    assert list(crops(out).status) == ["ok", "error:ValueError", "error:ValueError"]
    return crops, out, bad


@pytest.mark.parametrize("how", ["all fail", "too many in a row", "killed", "--limit", "other labels"])
def test_a_retry_without_a_new_crop_leaves_a_finished_folder_as_it_was(tmp_path, monkeypatch, how):
    """crops_run.json stands for the manifest beside it, so a retry that stops keeps both or neither."""
    crops, out, bad = _finished_with_two_failed(tmp_path, monkeypatch)
    kept, flags, stop, match = _files(out), (), SystemExit, "every label this run failed.*The folder is as it was"
    if how == "too many in a row":
        monkeypatch.setattr(ae.dg, "MAX_CONSECUTIVE_ERRORS", 2)
        match = "2 labels in a row failed"
    elif how == "killed":
        bad["3"], stop, match = KeyboardInterrupt(), KeyboardInterrupt, None
    elif how == "--limit":
        flags = ("--limit", "2")
    elif how == "other labels":
        labels = pd.read_csv(tmp_path / "labels.csv", dtype=str)
        labels.iloc[1:].assign(label_uid=["m:4", "m:5"]).to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(stop, match=match):
        crops(out, *flags)
    assert _files(out) == kept


def test_a_retry_with_a_new_crop_writes_every_row_and_a_new_record(tmp_path, monkeypatch):
    crops, out, bad = _finished_with_two_failed(tmp_path, monkeypatch)
    del bad["3"]                                                # m:2, tried first, still fails
    assert crops(out).status.to_dict() == {"m:1": "ok", "m:2": "error:ValueError", "m:3": "ok"}
    assert json.load(open(out / "crops_run.json"))["status_counts"] == {"ok": 2, "error:ValueError": 1}


def test_a_retry_of_some_labels_keeps_the_rows_of_the_others(tmp_path, monkeypatch):
    crops, out, bad = _finished_with_two_failed(tmp_path, monkeypatch)
    before = crops(out, "--limit", "1").status.to_dict()        # m:1 is ok already: nothing to retry
    assert before == {"m:1": "ok", "m:2": "error:ValueError", "m:3": "error:ValueError"}
    bad.clear()
    assert crops(out, "--limit", "2").status.to_dict() == {"m:1": "ok", "m:2": "ok", "m:3": "error:ValueError"}
    assert json.load(open(out / "crops_run.json"))["status_counts"] == {"ok": 2, "error:ValueError": 1}
    (out / "crops" / "m_2.webp").unlink()                       # an ok row without its crop is not kept, tried or not
    assert crops(out, "--limit", "1").status.to_dict() == {"m:1": "ok", "m:3": "error:ValueError"}


def test_a_retry_that_only_finds_other_statuses_still_finishes(tmp_path, monkeypatch):
    crops, out, bad = _finished_with_two_failed(tmp_path, monkeypatch)
    monkeypatch.setattr(ae.dg, "read_store_panorama", lambda *a: ("no_pano", {"pano_path": None}))
    assert crops(out).status.to_dict() == {"m:1": "ok", "m:2": "no_pano", "m:3": "no_pano"}
    assert json.load(open(out / "crops_run.json"))["status_counts"] == {"no_pano": 2, "ok": 1}


def test_a_retry_that_must_redo_an_ok_crop_is_not_finished(tmp_path, monkeypatch):
    crops, out, bad = _finished_with_two_failed(tmp_path, monkeypatch)
    (out / "crops" / "m_1.webp").unlink()
    bad["1"] = bad["2"]
    with pytest.raises(SystemExit, match="every label this run failed.*No crops_run.json written"):
        crops(out)
    assert not (out / "crops_run.json").exists()


@pytest.mark.parametrize("text", [
    '{"level-with-pose": true, "fixed_crop_half_px": 512, "tilt_beta": 0.95}', '{"level_with_pose": false, "tilt_beta": 0.95}',
    '{"level_with_pose": false, "fixed_crop_half_px": 512, "tilt_beta": 0.95, "note": 1}',
    '{"level_with_pose": "false", "fixed_crop_half_px": 512, "tilt_beta": 0.95}',
    '{"level_with_pose": false, "fixed_crop_half_px": "512", "tilt_beta": 0.95}',
    '{"level_with_pose": false, "fixed_crop_half_px": 512, "tilt_beta": "0.95"}',
    '{"level_with_pose": false, "fixed_crop_half_px": 512, "tilt_beta": true}', '[]', '{"level_with'])
def test_a_settings_file_that_is_not_exactly_right_is_refused(tmp_path, text):
    crops = _crops_inputs(tmp_path)
    out = tmp_path / "out"
    crops(out)
    (out / "crops_settings.json").write_text(text)
    kept = _files(out)
    with pytest.raises(SystemExit, match="crops_settings.json must hold exactly"):
        crops(out)
    assert _files(out) == kept


@pytest.mark.parametrize("crash", [False, True])
def test_a_restarted_run_removes_the_old_run_record(tmp_path, monkeypatch, crash):
    """crops_run.json means a finished run, so it may not outlive a restart that stops. After a crash between writing the
    settings and removing it, the settings win."""
    crops = _crops_inputs(tmp_path, (None, None))               # no pose: a levelled run cuts nothing
    out = tmp_path / "out"
    assert (crops(out, "--level-with-pose").status == "no_pose").all()
    stale = (out / "crops_run.json").read_bytes()
    _stop_after_one_label(monkeypatch, crops, out)
    if crash:
        (out / "crops_run.json").write_bytes(stale)
    with pytest.raises(SystemExit, match="cut without --level-with-pose"):
        crops(out, "--level-with-pose")
    assert (crops(out).status == "ok").all()
    assert json.load(open(out / "crops_run.json"))["level_with_pose"] is False


def _folder_with_only_failed_rows(tmp_path):
    """A finished levelled run in which no label has a pose. Returns ``crops`` and the folder."""
    crops = _crops_inputs(tmp_path, (None, None))
    out = tmp_path / "out"
    assert (crops(out, "--level-with-pose").status == "no_pose").all()
    return crops, out


@pytest.mark.parametrize("flags,match", [
    ((), "failed rows made with --level-with-pose"),
    (("--level-with-pose", "--fixed-crop-half-px", "300"), "failed rows made with --fixed-crop-half-px 512; this run asks for 300")])
def test_failed_rows_of_other_labels_are_not_kept_under_other_settings(tmp_path, flags, match):
    """A run over some labels keeps the failed rows of the others, so without one ok crop too it must share their
    settings: its crops_run.json speaks for them. A run that tries every label keeps none and is not held to them."""
    crops, out = _folder_with_only_failed_rows(tmp_path)
    kept = _files(out)
    with pytest.raises(SystemExit, match=match + ".*without --limit and --cities"):
        crops(out, "--limit", "1", *flags)
    assert _files(out) == kept
    assert list(crops(out, "--limit", "1", "--level-with-pose").status) == ["no_pose", "no_pose"]
    assert (crops(out).status == "ok").all()
    assert json.load(open(out / "crops_run.json"))["level_with_pose"] is False


def test_failed_rows_without_a_record_are_only_retried_together(tmp_path):
    """No ok row says how they were made, so the advice is not to write the settings by hand."""
    crops, out = _folder_with_only_failed_rows(tmp_path)
    (out / "crops_settings.json").unlink()
    (out / "crops_run.json").unlink()
    kept = _files(out)
    with pytest.raises(SystemExit) as e:
        crops(out, "--limit", "1", "--level-with-pose")
    assert "holds failed rows but no record" in str(e.value) and "without --limit and --cities" in str(e.value)
    assert "by hand" not in str(e.value) and _files(out) == kept
    assert (crops(out).status == "ok").all()


@pytest.mark.parametrize("text", ['{"tilt_beta": 0.9', "[]"])
def test_a_run_record_that_cannot_be_read_is_no_record(tmp_path, text):
    crops = _crops_inputs(tmp_path)
    out = tmp_path / "out"
    crops(out)
    (out / "crops_settings.json").unlink()
    (out / "crops_run.json").write_text(text)
    kept = _files(out)
    with pytest.raises(SystemExit, match="no record of how they were cut.*crops_run.json cannot be read"):
        crops(out)
    assert _files(out) == kept


def test_a_crop_size_out_of_range_leaves_the_folder_as_it_was(tmp_path):
    crops = _crops_inputs(tmp_path)
    out = tmp_path / "out"
    crops(out, "--level-with-pose")
    kept = _files(out)
    with pytest.raises(SystemExit, match="must be 1 to"):
        crops(out, "--level-with-pose", "--fixed-crop-half-px", "0")
    assert _files(out) == kept


def test_the_record_of_a_levelled_run_has_the_beta_of_its_rows(tmp_path):
    crops = _crops_inputs(tmp_path)
    for out, flags, beta in ((tmp_path / "a", ("--level-with-pose",), 1.0), (tmp_path / "b", (), 0.95)):
        rows = crops(out, *flags)
        assert json.load(open(out / "crops_run.json"))["tilt_beta"] == beta == float(rows.loc["m:1", "tilt_beta"])


def test_a_bar_in_a_table_cell_is_escaped():
    """An unescaped | starts a new cell, and GitHub does not render a table whose header and rule differ in cells."""
    assert ms.md_table(["type", "median |Δ|"], [["a|b", 1]]) == "| type | median \\|Δ\\| |\n|---|---:|\n| a\\|b | 1 |"
    lines = open(os.path.join(ms.REPO_ROOT, "docs", "mapillary-shadow-2026-12", "tables.md"), encoding="utf-8").read().split("\n")
    rules = [i for i, line in enumerate(lines) if line.startswith("|---")]
    assert len(rules) > 5
    for i in rules:
        assert len(re.findall(r"(?<!\\)\|", lines[i - 1])) == lines[i].count("|"), lines[i - 1]


def test_review_sheet_guard_fails_in_ci_and_skips_elsewhere(monkeypatch):
    import sys

    from conftest import require_review_sheet
    monkeypatch.setitem(sys.modules, "sidewalk_panorama_tools", None)          # import now raises ImportError
    outcomes = []
    for value in ("1", None):
        monkeypatch.setenv("REQUIRE_REVIEW_SHEET", value) if value else monkeypatch.delenv("REQUIRE_REVIEW_SHEET")
        try:
            require_review_sheet()
        except BaseException as e:      # noqa: B036 (pytest's outcomes are BaseException subclasses)
            outcomes.append(type(e))
            assert not value or "import of sidewalk_panorama_tools" in str(e)      # the import's own error is shown
    assert outcomes == [pytest.fail.Exception, pytest.skip.Exception]


@pytest.mark.parametrize("source", ["gsv", "panoramax"])
def test_level_with_pose_refuses_labels_that_are_not_mapillary(tmp_path, source):
    pd.DataFrame({"label_uid": ["m:1"], "city": "m", "label_id": ["1"], "pano_id": ["p"], "author": "human",
                  "pano_source": source, "label_class": "", "pano_x": 300, "pano_y": 320, "pano_width": 1024,
                  "pano_height": 512, "camera_pitch": 3.0, "camera_roll": -2.5}).to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(SystemExit, match="Mapillary labels only"):
        ae.main(["crops", "--labels", str(tmp_path / "labels.csv"), "--pano-store", str(tmp_path), "--out",
                 str(tmp_path / "out"), "--allow-cpu", "--fixed-crop-half-px", "512", "--level-with-pose"])


def _run(tmp_path):
    run = tmp_path / "run"
    raw = _raw(tmp_path)
    ms.main(["select", "--rawlabels", str(raw), "--cities", "laurens-ia", "--out", str(run)])
    labels = pd.read_csv(run / "labels.csv", dtype=str)
    man = pd.DataFrame({"label_uid": labels.label_uid, "status": ["ok", "ok", "ok", "no_pano"],
                        "pano_native_w": ["5760", "13312", "5760", ""], "pano_native_h": ["2880", "6656", "2880", ""],
                        "depth_m": "5", "crop_half_px": "100"})
    man.to_csv(run / "manifest.csv", index=False)
    ok = labels.label_uid[:3]
    pd.DataFrame({"label_uid": ok, "split": "test", "true": "", "p_correct": [0.99999, 0.999999, 0.3],
                  "p_incorrect": [0.00001, 0.000001, 0.7], "label_type": labels.label_type[:3]}).to_csv(
        run / "predictions.csv", index=False)
    maps = tmp_path / "maps"
    maps.mkdir()
    for t in ms.TYPES:
        (maps / f"{t.lower()}.json").write_text(json.dumps(
            {"correct": {"0.5": 0.5, "0.9999": 0.95}, "incorrect": {"0.5": 0.5, "0.9": 0.9199}}))
    return run, maps


def test_report_votes_and_flags(tmp_path):
    run, maps = _run(tmp_path)
    out = tmp_path / "rep"
    ms.main(["report", "--run", str(run), "--maps", str(maps), "--min-accuracy", "laurens-ia=0.92", "--out", str(out),
             "--n-boot", "10"])
    per = pd.read_csv(out / "per_label.csv", dtype=str).set_index("label_uid")
    assert per.loc["laurens-ia:6", "ai_vote"] == "Agree"        # Crosswalk, unvoted
    assert per.loc["laurens-ia:1", "ai_vote"] == "Agree"        # CurbRamp, human Agree
    assert per.loc["laurens-ia:1", "size_mismatch"] == "1"      # decoded 13312x6656, recorded 5760x2880
    assert per.loc["laurens-ia:2", "ai_vote"] == "Unsure"       # Disagree verdict held back by the capped map
    assert per.loc["laurens-ia:3", "ai_vote"] == "failure"      # no pano
    assert "staff_placed" not in per.columns and "staff_votes" not in per.columns
    md = (out / "tables.md").read_text()
    assert "### Store coverage" in md and "### Threshold sweep" in md

    def refuse(constant):
        raise ValueError(f"classes.json holds {constant}, which is not JSON")
    classes = json.loads((out / "classes.json").read_text(), parse_constant=refuse)
    assert classes["CurbRamp"]["auc"] is None and classes["CurbRamp"]["ai_agree"] == 1


def test_report_needs_every_city_threshold(tmp_path):
    run, maps = _run(tmp_path)
    with pytest.raises(ValueError, match="ai-validation-min-accuracy"):
        ms.main(["report", "--run", str(run), "--maps", str(maps), "--min-accuracy", "richmond-va=0.92",
                 "--out", str(tmp_path / "rep")])


def _packet_run(tmp_path):
    """A run whose key values are all distinctive, so a leak of any of them can be searched for: 12 Crosswalks and 12
    CurbRamps over two cities; in each type 7 unvoted AI Agrees, 1 AI Agree a human disagreed with, 4 unvoted Unsures."""
    from PIL import Image
    run = tmp_path / "run"
    (run / "crops").mkdir(parents=True)
    rows = []
    for i in range(24):
        n = i % 12
        rows.append(dict({c: "" for c in ms.LABEL_COLUMNS}, city=("richmond-va", "laurens-ia")[i % 2],
                         label_id=str(880001 + i), label_type="CurbRamp" if i < 12 else "Crosswalk",
                         pano_id=str(int(MLY) + i), author="human", pano_source="mapillary", human_agree=0,
                         human_disagree=int(n == 7), human_unsure=0, n_votes=int(n == 7),
                         ref_status="disagree" if n == 7 else "unvoted", pano_x=1000, pano_y=1700, pano_width=5760,
                         pano_height=2880, staff_placed=0, staff_votes=0))
    labels = pd.DataFrame(rows).assign(label_uid=lambda d: d.city + ":" + d.label_id)
    labels.to_csv(run / "labels.csv", index=False)
    for r in labels.itertuples():
        Image.new("RGB", (80, 80), (90, 90, 90)).save(run / "crops" / f"{r.city}_{r.label_id}.webp")
    pd.DataFrame({"label_uid": labels.label_uid, "status": "ok", "pano_native_w": 5760, "pano_native_h": 2880,
                  "depth_m": 5, "crop_half_px": 247}).to_csv(run / "manifest.csv", index=False)
    p = np.array([(0.98412 if i % 12 < 8 else 0.76432) + i * 1e-7 for i in range(24)])
    pd.DataFrame({"label_uid": labels.label_uid, "p_correct": p, "p_incorrect": 1 - p}).to_csv(
        run / "predictions.csv", index=False)
    maps = tmp_path / "maps"
    maps.mkdir()
    for t in ms.TYPES:
        (maps / f"{t.lower()}.json").write_text(json.dumps(
            {"correct": {"0.5": 0.61234, "0.9": 0.95321}, "incorrect": {"0.5": 0.5}}))
    return run, maps


def _shown_scores(text, scores):
    """The printed forms of ``scores`` found in ``text``: 3 or more decimals and a percentage with a decimal anywhere, and
    2 decimals and whole percents only as a number of their own, since two digits also turn up in hex ids, longer numbers
    and issue references. Style sheets are skipped (``width: 95%``)."""
    text = re.sub(r"<style.*?</style>", "", text, flags=re.S)
    found = set()
    for v in map(float, scores):
        dec, whole = f"{v:.2f}".lstrip("0"), f"{100 * v:.0f}"
        found |= {form for form, pattern in {
            f"{v:.3f}": re.escape(f"{v:.3f}"), f"{100 * v:.1f}": re.escape(f"{100 * v:.1f}"),
            f"{v:.2f}": rf"(?<![\w.])0?{re.escape(dec)}(?![\w]|\.\d)",
            f"{whole}%": rf"(?<![\w.#&-]){whole}(?![\w-]|\.\d)"}.items() if re.search(pattern, text)}
    return sorted(found)


@pytest.mark.parametrize("text,found", [
    ("p 0.98412", ["0.984"]), ("p 0.984", ["0.984"]), ("98.4%", ["98.4"]), ("p 0.98", ["0.98"]), ("p=.98.", ["0.98"]),
    ("Card 1 (98%)", ["98%"]), ('data-p="98"', ["98%"]), ("[98,", ["98%"]), ("accuracy 0.95 or 95 %", ["0.95", "95%"]),
    # not a score: a hex id, an issue number, longer numbers, another value, a length, the style sheet
    ("card-m8b749981 m8c33cc95 #98 &#98;", []), ("x=0.17398&y=0.59598 1798 980 98.7 0.951 1.98 10.95", []),
    ("font-size: .95rem; top: 98px", []), ("<style>a { width: 95%; opacity: 0.98 }</style>", []),
])
def test_shown_scores_finds_every_rounding_and_no_innocent_number(text, found):
    assert _shown_scores(text, [0.98412, "0.95321"]) == found


def test_packet_page_and_files_show_nothing_from_the_key_and_are_shuffled(tmp_path):
    """cmd_packet end to end: no vote, stratum, city, label id or score of the key in the page or the names of its files,
    cards of one type differ only in their number, id and panorama, the card order says nothing about the stratum, and
    the page names its key by hash."""
    require_review_sheet()
    import hashlib
    run, maps = _packet_run(tmp_path)
    out = tmp_path / "pk"
    ms.main(["packet", "--run", str(run), "--crops", str(run / "crops"), "--maps", str(maps), "--min-accuracy",
             "richmond-va=0.92,laurens-ia=0.92", "--out", str(out), "--n-agree", "7", "--n-unsure", "4"])
    key = pd.read_csv(tmp_path / "pk_key.csv", dtype=str)
    assert key.groupby(["label_type", "stratum"]).size().to_dict() == {
        (t, s): n for t in ("CurbRamp", "Crosswalk")
        for s, n in (("agree_unvoted", 7), ("conflict", 1), ("unsure_unvoted", 4))}
    page = (out / "index.html").read_text(encoding="utf-8")
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))
    assert len(names) == 2 + 2 * len(key) and not any("key" in n for n in names)  # index.html, items/, 2 images a card
    hidden = (set(key.stratum) | set(key.ai_vote) | set(key.label_uid) | {u.split(":")[1] for u in key.label_uid}
              | {u.split(":")[0] for u in key.label_uid} | {"Disagree", "unvoted", "stratum", "ai_vote"})
    text = page + "\n".join(names)
    assert [h for h in sorted(hidden) if h in text] == []
    scores = set(key.p_correct) | set(key.served_accuracy)
    assert {f"{float(v):.2f}" for v in scores} == {"0.98", "0.76", "0.95", "0.61"}
    assert _shown_scores(text, scores) == []
    # a score in any other form (one decimal, a word, a color) would make two cards of one type differ
    cards = re.findall(r"<article.*?</article>", page, flags=re.S)
    assert len(cards) == len(key)
    shapes = {}
    for i, (card, r) in enumerate(zip(cards, key.itertuples()), 1):
        card = re.sub(r"pKey=\d{16}&", "pKey=PANO&", card.replace(f"{i:03d}_{r.item_id}", "FILE").replace(r.item_id, "ID"))
        shapes.setdefault(r.label_type, set()).add(re.sub(rf"\bCard {i}\b", "Card N", card))
    assert {t: len(v) for t, v in shapes.items()} == {"CurbRamp": 1, "Crosswalk": 1}
    assert {n for n in names if n.startswith("items/")} == {
        f"items/{i:03d}_{iid}{end}.jpg" for i, iid in enumerate(key.item_id, 1) for end in ("", "_noring")}
    assert hashlib.sha256((tmp_path / "pk_key.csv").read_bytes()).hexdigest() in page

    at = [page.index(f'data-id="{i}"') for i in key.item_id]
    assert at == sorted(at)  # the key's rows are in card order
    groups = (key.label_type + key.stratum).tolist()
    runs = 1 + sum(a != b for a, b in zip(groups, groups[1:]))
    assert runs > 2 * len(set(groups)), "cards of one type and stratum sit together: the order is not shuffled"


def test_packet_page_is_masked_and_names_its_key():
    """The page is the shared review sheet, carries the key's hash, and shows no AI verdict, stratum or label id."""
    require_review_sheet()
    card = {"id": "m0123abcd", "label": "Card 1: crosswalk", "img": "items/a.jpg", "alt": "Card 1"}
    page = ms.packet_page([card], "rater1", "f" * 64)
    assert "f" * 64 in page and "m0123abcd" in page and "Is this label correct at the ringed spot?" in page
    for value in ("correct", "incorrect", "cant_tell"):
        assert f'data-verdict="{value}"' in page
    for hidden in ("agree_unvoted", "unsure_unvoted", "ai_vote", "served_accuracy", "label_uid"):
        assert hidden not in page


def test_packet_score_joins_the_export_to_its_key(tmp_path):
    """The rated export is checked against its key and scored; the rater's own labels are counted, never named."""
    rs = require_review_sheet()
    import hashlib
    ids = ["m1", "m2"]
    pd.DataFrame({"item_id": ids, "label_uid": ["richmond-va:1", "richmond-va:2"], "label_type": "CurbRamp",
                  "stratum": "agree_unvoted", "ai_vote": "Agree", "served_accuracy": 0.95, "p_correct": 0.99,
                  "ref_status": "unvoted", "human_agree": 0, "human_disagree": 0}).to_csv(tmp_path / "key.csv", index=False)
    sha = hashlib.sha256((tmp_path / "key.csv").read_bytes()).hexdigest()
    bind = f"rater=rater1;rubric=v2;key={sha}"
    export = {"items_sha256_16": rs.items_sha(ids, bind), "n_items": 2, "bind_sha256_16": rs.bind_sha(bind),
              "exported_at": "2026-12-22T00:00:00Z", "export_version": 2, "meta": {"rater": "rater1"},
              "rubric": {"version": "v2", "text": "{}", "sha256": hashlib.sha256(b"{}").hexdigest()},
              "verdicts": {"m1": "correct", "m2": "incorrect"}, "cards": {"m1": {"note": "ok"}, "m2": {}},
              "timing": {"active_ms_total": 60000, "cards": {i: {"active_ms": 1500} for i in ids}}}
    (tmp_path / "e.json").write_text(json.dumps(export))
    (tmp_path / "rawlabels").mkdir()
    pd.DataFrame({"label_id": [1, 2], "user_id": ["u-secret", "x"]}).to_csv(tmp_path / "rawlabels/richmond-va.csv", index=False)
    labels = pd.DataFrame({c: ["", ""] for c in ms.LABEL_COLUMNS})
    labels = labels.assign(label_uid=["richmond-va:1", "richmond-va:2"], city="richmond-va", label_id=[1, 2], severity=1,
                           tags='["steep"]', staff_placed=0)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    args = ["packet-score", "--export", str(tmp_path / "e.json"), "--key", str(tmp_path / "key.csv"),
            "--run", str(tmp_path), "--out", str(tmp_path)]
    with pytest.MonkeyPatch.context() as m:
        m.setenv("RATER_ID", "u-secret")
        ms.main(args)
    out = (tmp_path / "packet.md").read_text() + (tmp_path / "packet_ratings.csv").read_text()
    assert "| CurbRamp | the rater | 1/1" in out and "| CurbRamp | anyone else | 0/1" in out
    assert "| CurbRamp | steep | 1/2" in out and "u-secret" not in out
    # another key with the same items (one AI vote changed) is refused, and so is a rating made under another rubric
    text = (tmp_path / "key.csv").read_text()
    (tmp_path / "other_key.csv").write_text(text.replace("Agree", "Unsure", 1))
    with pytest.raises(ValueError, match="does not match"):
        ms.main([str(tmp_path / "other_key.csv") if a == str(tmp_path / "key.csv") else a for a in args])
    old = f"rater=rater1;rubric=v1;key={sha}"
    (tmp_path / "e.json").write_text(json.dumps(dict(
        export, items_sha256_16=rs.items_sha(ids, old), bind_sha256_16=rs.bind_sha(old),
        rubric=dict(export["rubric"], version="v1"))))
    with pytest.raises(SystemExit, match="rubric 'v1'"):
        ms.main(args)
    export["verdicts"] = {"m1": "correct", "m2": None}
    (tmp_path / "e.json").write_text(json.dumps(export))
    with pytest.raises(SystemExit, match="not rated"):
        ms.main(args)
