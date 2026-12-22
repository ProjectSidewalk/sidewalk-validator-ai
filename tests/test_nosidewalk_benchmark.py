"""analysis/nosidewalk_benchmark.py: the frozen files, the leak guard and the scores (issue #42)."""
import doctest
import glob
import json
import os
import shutil

import pandas as pd
import pytest

from analysis import nosidewalk_benchmark as nb

REFERENCE = sorted(glob.glob(os.path.join(nb.DEFAULT_DATA, "reference", "fold*.csv")))


def run(*args):
    return nb.main(["score", "--n-boot", "20", *args])


def split_file(path, **row):
    base = {"city": "seattle-wa", "label_id": "1", "face_id": "seattle-wa:1:left", "pano_id": "elsewhere", "split": "train"}
    pd.DataFrame([{**base, **row}]).to_csv(path, index=False)
    return str(path)


def test_doctests():
    assert doctest.testmod(nb).failed == 0


def test_frozen_files_are_whole_and_consistent():
    t = nb.load_truth()
    assert len(t) == 339 and set(t["verdict"]) == {"correct", "incorrect", "cant_tell"}
    assert (t["label_uid"] == t["city_id"] + ":" + t["label_id"]).all()
    assert (t["weight"] > 0).all()
    changed = t[t["verdict"] != t["verdict_first_rated"]]
    assert len(changed) == 4 and changed["note"].str.contains("curbside-strip").all()
    e = pd.read_csv(os.path.join(nb.DEFAULT_DATA, "exclusions.csv"), dtype=str)
    assert set(e["label_uid"]) == set(t["label_uid"]) and len(REFERENCE) == 5


def test_reference_ensemble_reproduces_the_published_numbers(tmp_path):
    out = str(tmp_path / "r.json")
    run("--predictions", *REFERENCE, "--agree-at", "0.999", "--out-json", out)
    r = json.load(open(out))
    a = r["agree_at_threshold"]
    assert (a["k"], a["n"]) == (196, 199)  # the masked round's own pass stratum
    assert r["auc"] == pytest.approx(0.878, abs=5e-4)
    run("--predictions", *REFERENCE, "--truth", "first-rated", "--out-json", out)
    assert json.load(open(out))["auc"] == pytest.approx(0.889, abs=5e-4)


@pytest.mark.parametrize("col", ["label", "face_id", "pano_id"])
@pytest.mark.parametrize("part", ["train", "val"])
def test_a_model_fitted_on_a_test_row_is_refused(tmp_path, col, part):
    t = nb.load_truth().iloc[0]
    row = {"city": t["city_id"], "label_id": t["label_id"]} if col == "label" else {col: t[col]}
    split = split_file(tmp_path / "split.csv", split=part, **row)
    with pytest.raises(SystemExit, match="fitted on benchmark rows"):
        run("--predictions", *REFERENCE, "--split", split)
    assert run("--predictions", *REFERENCE, "--split", split, "--allow-overlap") == 0


def test_the_same_label_id_in_another_city_or_in_the_test_split_is_no_leak(tmp_path):
    t = nb.load_truth().iloc[0]
    assert run("--predictions", *REFERENCE, "--split", split_file(tmp_path / "a.csv", label_id=t["label_id"])) == 0
    held = split_file(tmp_path / "b.csv", city=t["city_id"], label_id=t["label_id"], split="test_heldout")
    assert run("--predictions", *REFERENCE, "--split", held) == 0


def test_every_split_of_an_ensemble_is_checked(tmp_path):
    t = nb.load_truth().iloc[0]
    clean = split_file(tmp_path / "a.csv")
    leaky = split_file(tmp_path / "b.csv", pano_id=t["pano_id"])
    with pytest.raises(SystemExit, match="fitted on benchmark rows"):
        run("--predictions", *REFERENCE, "--split", clean, leaky)


def test_an_unscored_label_and_an_edited_truth_file_stop_the_run(tmp_path):
    p = pd.read_csv(REFERENCE[0], dtype={"label_uid": str})
    p.iloc[1:].to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(SystemExit, match="1 benchmark labels have no score"):
        run("--predictions", str(tmp_path / "short.csv"))
    data = tmp_path / "data"
    shutil.copytree(nb.DEFAULT_DATA, data)
    with open(data / "truth.csv", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="not the frozen file"):
        nb.load_truth(str(data))


def test_a_model_compared_with_itself_differs_by_zero(tmp_path):
    out = str(tmp_path / "r.json")
    run("--predictions", *REFERENCE, "--compare", *REFERENCE, "--out-json", out)
    assert json.load(open(out))["comparison"] == {"difference": 0.0, "ci95": [0.0, 0.0]}
