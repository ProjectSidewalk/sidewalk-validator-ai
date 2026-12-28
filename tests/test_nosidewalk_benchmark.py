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
    base = {"city": "seattle-wa", "label_id": "1", "face_id": "seattle-wa:1:left", "pano_id": "elsewhere",
            "split": "train"}
    pd.DataFrame([{**base, **row}]).to_csv(path, index=False)
    return str(path)


def test_doctests():
    assert doctest.testmod(nb).failed == 0


def test_frozen_files_are_whole_and_consistent():
    t = nb.load_truth()
    assert len(t) == 339 and set(t["verdict"]) == {"correct", "incorrect", "cant_tell"}
    assert (t["label_uid"] == t["city_id"] + ":" + t["label_id"]).all()
    changed = t[t["verdict"] != t["verdict_first_rated"]]
    assert len(changed) and changed["note"].ne("").all()
    e = pd.read_csv(os.path.join(nb.DEFAULT_DATA, "exclusions.csv"), dtype=str)
    assert e.equals(t[["label_uid", "face_id", "pano_id"]].astype(e.dtypes.iloc[0])) and len(REFERENCE) == 5


def test_each_citys_weights_sum_to_its_eligible_labels():
    eligible = pd.read_csv(os.path.join(nb.DEFAULT_DATA, "cells.csv")).groupby("city_id")["eligible"].first()
    sums = nb.load_truth().groupby("city_id")["weight"].sum()
    assert sums.to_dict() == pytest.approx(eligible.to_dict())


def frozen_copy(tmp_path):
    """A copy of the data directory and of the study document, for ``freeze`` to rewrite."""
    data = tmp_path / "data"
    shutil.copytree(nb.DEFAULT_DATA, data)
    doc = shutil.copy(nb.DOCS[1], tmp_path / "doc.md")
    return data, ["freeze", "--data", str(data), "--docs", str(data / "README.md"), str(doc)]


def close(a, b):
    """Equal JSON, with floats compared to 1e-9: another numpy or scikit-learn may differ in the last digit."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(close, a, b))
    return a == pytest.approx(b, abs=1e-9) if isinstance(a, float) and b is not None else a == b


def test_freeze_reproduces_every_committed_file(tmp_path):
    data, command = frozen_copy(tmp_path)
    # Stale outputs, so a file that freeze forgets to write is noticed. The training block is an input.
    (data / "reference" / "report.md").write_text("stale")
    training = json.loads((data / "reference" / "report.json").read_text())["training"]
    (data / "reference" / "report.json").write_text(json.dumps({"training": training}))
    pins = (data / "SHA256SUMS").read_text()
    (data / "SHA256SUMS").write_text("0" * 64 + pins[64:])
    # A spreadsheet may save the ratings with other line ends and rounded weights.
    t = nb.read_truth(data / "truth.csv")
    t.assign(weight=t["weight"].round(9)).to_csv(data / "truth.csv", index=False, lineterminator="\r\n")
    assert nb.main(command) == 0
    for name in ("truth.csv", "exclusions.csv", "SHA256SUMS", "README.md", "reference/report.md"):
        with open(os.path.join(nb.DEFAULT_DATA, name), "rb") as f:
            assert (data / name).read_bytes() == f.read(), name
    with open(nb.DOCS[1]) as f:
        assert (tmp_path / "doc.md").read_text() == f.read()
    with open(os.path.join(nb.DEFAULT_DATA, "reference", "report.json")) as f:
        assert close(json.loads((data / "reference" / "report.json").read_text()), json.load(f))


def test_freeze_carries_a_corrected_rating_through(tmp_path):
    data, command = frozen_copy(tmp_path)
    t = nb.read_truth(data / "truth.csv")
    row = t.index[(t["city_id"] == "tucson-az") & (t["verdict"] == "correct")][0]
    t.loc[row, "verdict"] = "incorrect"
    t.to_csv(data / "truth.csv", index=False)
    assert nb.main(command) == 0
    assert nb.load_truth(str(data)).loc[row, "verdict"] == "incorrect"
    for path in (data / "README.md", tmp_path / "doc.md"):
        assert "38 of them incorrect" in path.read_text()
    assert "(38 incorrect)" in (data / "reference" / "report.md").read_text()


@pytest.mark.parametrize("col", ["label", "face_id", "pano_id"])
@pytest.mark.parametrize("part", ["train", "val"])
def test_a_model_fitted_on_a_test_row_is_refused(tmp_path, col, part):
    t = nb.load_truth().iloc[0]
    row = {"city": t["city_id"], "label_id": t["label_id"]} if col == "label" else {col: t[col]}
    clean, leaky = split_file(tmp_path / "a.csv"), split_file(tmp_path / "b.csv", split=part, **row)
    split = str(tmp_path / "split.csv")
    pd.concat([pd.read_csv(clean, dtype=str), pd.read_csv(leaky, dtype=str)]).to_csv(split, index=False)
    with pytest.raises(SystemExit, match="fitted on benchmark rows"):
        run("--predictions", REFERENCE[0], "--split", split)


def test_the_same_label_id_in_another_city_or_in_the_test_split_is_no_leak(tmp_path):
    t = nb.load_truth().iloc[0]
    assert run("--predictions", REFERENCE[0], "--split", split_file(tmp_path / "a.csv", label_id=t["label_id"])) == 0
    rows = pd.read_csv(tmp_path / "a.csv", dtype=str)
    held = rows.assign(city=t["city_id"], pano_id=t["pano_id"], split="test_heldout")
    pd.concat([rows, held]).to_csv(tmp_path / "b.csv", index=False)
    assert run("--predictions", REFERENCE[0], "--split", str(tmp_path / "b.csv")) == 0


def test_every_split_of_an_ensemble_is_checked(tmp_path):
    t = nb.load_truth().iloc[0]
    clean = split_file(tmp_path / "a.csv")
    leaky = split_file(tmp_path / "b.csv", pano_id=t["pano_id"])
    with pytest.raises(SystemExit, match="fitted on benchmark rows"):
        run("--predictions", *REFERENCE[:2], "--split", clean, leaky)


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


def predictions(path, score):
    """A prediction file scoring each benchmark row with ``score(row)``."""
    t = nb.load_truth()
    pd.DataFrame({"label_uid": t["label_uid"], "p_correct": [score(r) for r in t.itertuples()]}).to_csv(
        path, index=False)
    return str(path)


def test_the_better_model_has_the_positive_difference(tmp_path, capsys):
    # Perfect on the decided rows; its Unsure rows score 0, which must not count against it.
    good = predictions(tmp_path / "good.csv", lambda r: float(r.verdict == "correct"))
    bad = predictions(tmp_path / "bad.csv", lambda r: float(r.verdict == "incorrect"))
    out = str(tmp_path / "r.json")
    run("--predictions", good, "--compare", bad, "--out-json", out)
    assert json.load(open(out))["comparison"] == {"difference": 1.0, "ci95": [1.0, 1.0]}
    run("--predictions", *REFERENCE, "--compare", good, "--out-json", out)
    c = json.load(open(out))
    assert c["comparison"]["difference"] == pytest.approx(c["auc"] - 1) and c["comparison"]["ci95"][1] < 0
    assert f"{c['comparison']['difference']:+.3f}" in capsys.readouterr().out


def test_the_agree_interval_covers_labels_that_only_sometimes_get_an_agree(tmp_path):
    # 29 correct pass-stratum labels and one incorrect label below the gate, all in one city: resampling only these 30
    # would hold each cell's Agree count fixed and give an interval of zero width.
    t = nb.load_truth()
    t = t[t["city_id"] == "cdmx"]
    good = t.loc[(t["stratum"] == "pass") & (t["verdict"] == "correct"), "label_uid"].iloc[:29]
    wrong = t.loc[(t["stratum"] == "agree_below") & (t["verdict"] == "incorrect"), "label_uid"].iloc[:1]
    agree = {*good, *wrong}
    out = str(tmp_path / "r.json")
    path = predictions(tmp_path / "p.csv", lambda r: 0.99 if r.label_uid in agree else 0.01)
    nb.main(["score", "--predictions", path, "--agree-at", "0.5", "--n-boot", "200", "--out-json", out])
    a = json.load(open(out))["agree_at_threshold"]
    low, high = a["precision_weighted_ci95"]
    assert (a["k"], a["n"]) == (29, 30) and low < a["precision_weighted"] - 0.1 and high == 1.0


def test_coverage_interval_finds_its_threshold_again_in_each_resample():
    t = nb.load_truth()
    m = nb.join_scores(t, nb.read_scores(REFERENCE))
    thr = nb.coverage_threshold(m, nb.COVERAGE)
    fixed, moving = nb.agree_block(m, thr, 50), nb.agree_block(m, thr, 50, coverage=nb.COVERAGE)
    assert fixed["precision_weighted"] == moving["precision_weighted"]
    assert fixed["precision_weighted_ci95"] != moving["precision_weighted_ci95"]


BAD_SPLITS = {
    "unknown split values": {"split": "training"}, "unknown split values ": {"split": "Train"},
    "no train rows": {"split": "test"},
    "no train rows ": {"split": "val"}, "lack a city_id": {"city": ""}, "lack a city_id ": {"city": "sidewalk_seattle"},
    "or a pano_id": {"pano_id": ""}, "a numeric label_id": {"label_id": "seattle-wa:1"}}


@pytest.mark.parametrize("message", BAD_SPLITS)
def test_a_split_file_that_cannot_be_checked_is_refused(tmp_path, message):
    split = split_file(tmp_path / "s.csv", **BAD_SPLITS[message])
    with pytest.raises(SystemExit, match=message.strip()):
        run("--predictions", REFERENCE[0], "--split", split, "--allow-overlap")


@pytest.mark.parametrize("column", ["city", "label_id", "pano_id", "split"])
def test_a_split_file_without_a_needed_column_is_refused(tmp_path, column):
    split = split_file(tmp_path / "s.csv")
    pd.read_csv(split).drop(columns=column).to_csv(split, index=False)
    with pytest.raises(SystemExit, match=f"no column {column}"):
        run("--predictions", REFERENCE[0], "--split", split)


def test_the_label_check_ignores_label_uid_and_reads_a_float_label_id(tmp_path):
    t = nb.load_truth().iloc[0]
    split = split_file(tmp_path / "s.csv", city=t["city_id"], label_id=t["label_id"] + ".0", label_uid=t["label_id"])
    with pytest.raises(SystemExit, match="fitted on benchmark rows"):
        run("--predictions", REFERENCE[0], "--split", split)


def test_an_ensemble_needs_one_split_per_model(tmp_path):
    with pytest.raises(SystemExit, match="5 prediction files but 1 split files"):
        run("--predictions", *REFERENCE, "--split", split_file(tmp_path / "s.csv"))


@pytest.mark.parametrize("drop_column", [True, False])
def test_an_ordinary_split_without_faces_is_scored_but_says_faces_were_not_checked(tmp_path, capsys, drop_column):
    split = split_file(tmp_path / "s.csv", face_id="")
    if drop_column:
        pd.read_csv(split).drop(columns="face_id").to_csv(split, index=False)
    out = str(tmp_path / "r.json")
    assert run("--predictions", REFERENCE[0], "--split", split, "--out-json", out) == 0
    printed = capsys.readouterr()
    assert "Block faces NOT CHECKED for 1 of 1" in printed.out and "Block faces NOT CHECKED" in printed.err
    assert json.load(open(out))["training"]["leak_check"][0]["faces"] is None


def test_rows_without_a_face_are_counted_when_others_have_one(tmp_path, capsys):
    row = {"city": "seattle-wa", "pano_id": "elsewhere", "split": "train"}
    pd.DataFrame([{**row, "label_id": "1", "face_id": "seattle-wa:1:left"},
                  {**row, "label_id": "2", "face_id": ""}]).to_csv(tmp_path / "s.csv", index=False)
    assert run("--predictions", REFERENCE[0], "--split", str(tmp_path / "s.csv")) == 0
    printed = capsys.readouterr()
    assert "Block faces checked for 1 model(s): 0 shared; up to 1 fitted rows" in printed.out and not printed.err


def test_allow_overlap_and_a_missing_split_are_visible_in_the_report(tmp_path, capsys):
    t = nb.load_truth().iloc[0]
    split = split_file(tmp_path / "s.csv", pano_id=t["pano_id"])
    run("--predictions", REFERENCE[0], "--split", split, "--allow-overlap")
    printed = capsys.readouterr()
    for text in (printed.out, printed.err):
        assert "NOT A HELD-OUT SCORE: model 1" in text and "0 labels, 0 block faces, 1 panoramas" in text
    assert "Leak check: no benchmark label" not in printed.out
    run("--predictions", REFERENCE[0])
    printed = capsys.readouterr()
    assert "Leak check NOT DONE" in printed.out and "Leak check NOT DONE" in printed.err


def test_training_counts_cover_train_rows_of_the_benchmarks_own_groups_only(tmp_path):
    row = {"face_id": "", "pano_id": "elsewhere", "severity": ""}
    tag = '["ends abruptly"]'
    a = pd.DataFrame([{**row, "city": "cdmx", "label_id": "1", "tags": tag, "split": "train"},
                      {**row, "city": "cdmx", "label_id": "2", "tags": tag, "split": "train"},
                      {**row, "city": "cdmx", "label_id": "3", "tags": tag, "split": "val"},
                      {**row, "city": "elsewhere", "label_id": "4", "tags": '["other"]', "split": "train"}])
    a.to_csv(tmp_path / "a.csv", index=False)
    a.iloc[1:].to_csv(tmp_path / "b.csv", index=False)
    out = str(tmp_path / "r.json")
    run("--predictions", *REFERENCE[:2], "--split", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--out-json", out)
    n = json.load(open(out))["training"]["train_rows"]
    assert n["city"] == {"cdmx": 1.5, "chicago-il": 0, "oradell-nj": 0, "tucson-az": 0}
    assert n["tag"]["ends abruptly"] == 1.5 and "other" not in n["tag"] and n["severity"] == {"(none)": 2.5}


def test_slice_tables_show_counts_and_na_without_a_split(capsys):
    run("--predictions", *REFERENCE, "--agree-at", "0.999")
    assert "| tucson-az | 55 | 54 (12) | n/a |" in capsys.readouterr().out


@pytest.mark.parametrize("change, message", [
    (lambda d: d.rename(columns={"p_correct": "p_incorrect"}), "needs the columns"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "scores a label twice"),
    (lambda d: d.assign(p_correct=d["p_correct"] * 100), "between 0 and 1"),
    (lambda d: d.assign(p_correct=-d["p_correct"]), "between 0 and 1"),
    (lambda d: d.assign(p_correct=d["p_correct"].where(d.index != 3)), "empty score"),
    (lambda d: d.iloc[1:], "do not score the same labels")])
def test_a_bad_file_in_an_ensemble_stops_the_run(tmp_path, change, message):
    change(pd.read_csv(REFERENCE[0], dtype={"label_uid": str})).to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(SystemExit, match=message):
        run("--predictions", str(tmp_path / "p.csv"), *REFERENCE[1:])


def test_an_edited_reference_file_stops_the_run(tmp_path):
    data, _ = frozen_copy(tmp_path)
    with open(data / "reference" / "fold0.csv", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="fold0.csv is not the frozen file"):
        nb.load_truth(str(data))


def test_n_boot_zero_leaves_every_interval_empty_and_negative_is_refused(tmp_path):
    out = str(tmp_path / "r.json")
    nb.main(["score", "--predictions", *REFERENCE, "--agree-at", "0.999", "--n-boot", "0", "--out-json", out])
    r = json.load(open(out))
    assert r["auc_ci95"] == r["agree_at_threshold"]["precision_weighted_ci95"] == [None, None]
    with pytest.raises(SystemExit):
        nb.main(["score", "--predictions", *REFERENCE, "--n-boot", "-1"])


def test_first_rated_truth_and_the_seed_reach_the_report(tmp_path):
    def scored(*args):
        run("--predictions", *REFERENCE, "--out-json", str(tmp_path / "r.json"), *args)
        return json.load(open(tmp_path / "r.json"))
    base, first, seeded = scored(), scored("--truth", "first-rated"), scored("--seed", "1")
    assert first["auc"] != base["auc"] and first["unsure"] != base["unsure"]
    assert seeded["auc"] == base["auc"] and seeded["auc_ci95"] != base["auc_ci95"]


def test_rows_dropped_from_training_are_no_leak(tmp_path):
    t = nb.load_truth().iloc[0]
    rows = pd.read_csv(split_file(tmp_path / "s.csv"), dtype=str)
    dropped = rows.assign(city=t["city_id"], label_id=t["label_id"], split="train_dropped")
    pd.concat([rows, dropped]).to_csv(tmp_path / "s.csv", index=False)
    assert run("--predictions", REFERENCE[0], "--split", str(tmp_path / "s.csv")) == 0


def test_an_unpinned_or_repeated_truth_file_stops_the_run(tmp_path):
    data, _ = frozen_copy(tmp_path)
    (data / "SHA256SUMS").write_text("")
    with pytest.raises(SystemExit, match="not the frozen file"):
        nb.load_truth(str(data))
    t = nb.read_truth(data / "truth.csv")
    pd.concat([t, t.iloc[:1]]).to_csv(data / "truth.csv", index=False)
    (data / "SHA256SUMS").write_text(nb.sha256(data / "truth.csv") + "  truth.csv\n")
    with pytest.raises(SystemExit, match="twice"):
        nb.load_truth(str(data))


def edit(path, change):
    """Apply ``change`` to a CSV, all columns read as text."""
    change(pd.read_csv(path, dtype=str, keep_default_na=False)).to_csv(path, index=False)


def set_cell(column, value):
    def change(d):
        d.loc[0, column] = value
        return d
    return change


#: What someone may get wrong before ``freeze``: the file, the edit and the message.
BAD_INPUTS = {
    "misspelt rating": ("truth.csv", set_cell("verdict", "corect"), "corect"),
    "capitalised rating": ("truth.csv", set_cell("verdict", "Incorrect"), "Incorrect"),
    "blank rating": ("truth.csv", set_cell("verdict", ""), "must be"),
    "misspelt first rating": ("truth.csv", set_cell("verdict_first_rated", "unsure"), "unsure"),
    "row twice": ("truth.csv", lambda d: pd.concat([d, d.iloc[:1]]), "twice"),
    "row deleted": ("truth.csv", lambda d: d.iloc[1:], "only ratings"),
    "panorama changed": ("truth.csv", set_cell("pano_id", "other"), "only ratings"),
    "stratum changed": ("truth.csv", set_cell("stratum", "agree_below"), "only ratings"),
    "stratum unknown": ("truth.csv", set_cell("stratum", "other"), "only ratings"),
    "tags changed": ("truth.csv", set_cell("tags", '["street has a sidewalk"]'), "only ratings"),
    "severity changed": ("truth.csv", set_cell("severity", "5"), "only ratings"),
    "round changed": ("truth.csv", set_cell("round", "z"), "only ratings"),
    "label_id changed": ("truth.csv", set_cell("label_id", "1"), "only ratings"),
    "column added, with a new rating": (
        "truth.csv", lambda d: set_cell("verdict", "incorrect")(d).assign(extra="x"), "only ratings"),
    "label_uid changed": ("truth.csv", set_cell("label_uid", "cdmx:1"), "only ratings"),
    "face_id changed": ("truth.csv", set_cell("face_id", "cdmx:1:left"), "only ratings"),
    "column renamed": ("truth.csv", lambda d: d.rename(columns={"round": "batch"}), "only ratings"),
    "two rows swapped": ("truth.csv", lambda d: d.iloc[[1, 0, *range(2, len(d))]], "only ratings"),
    "column removed": ("truth.csv", lambda d: d.drop(columns="round"), "only ratings"),
    "weight changed": ("truth.csv", set_cell("weight", "9999"), "only ratings"),
    "sampling count changed": ("cells.csv", set_cell("eligible", "9999"), "cells.csv is not the frozen file"),
    "score changed": ("reference/fold0.csv", set_cell("p_correct", "0.5"), "fold0.csv is not the frozen file"),
    "exclusion changed": ("exclusions.csv", set_cell("pano_id", "other"), "exclusions.csv is not the frozen file")}


def refused_untouched(tmp_path, command, message):
    """``freeze`` stops with ``message`` and leaves every file as it was."""
    def files():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    before = files()
    with pytest.raises(SystemExit, match=message):
        nb.main(command)
    assert files() == before


@pytest.mark.parametrize("name", BAD_INPUTS)
def test_freeze_refuses_a_wrong_input_and_writes_nothing(tmp_path, name):
    data, command = frozen_copy(tmp_path)
    file, change, message = BAD_INPUTS[name]
    edit(data / file, change)
    refused_untouched(tmp_path, command, message)


@pytest.mark.parametrize("column, value", [
    ("verdict", "incorrect"), ("verdict_first_rated", "correct"), ("note", "looked at again, café")])
def test_freeze_accepts_each_column_that_may_change(tmp_path, column, value):
    data, command = frozen_copy(tmp_path)
    edit(data / "truth.csv", set_cell(column, value))
    assert nb.main(command) == 0
    assert nb.read_truth(data / "truth.csv").loc[0, column] == value


def test_freeze_refuses_missing_files_and_documents_without_markers(tmp_path):
    data, command = frozen_copy(tmp_path)
    edit(data / "truth.csv", set_cell("verdict", "incorrect"))  # a real edit, so there is something to write
    doc = tmp_path / "doc.md"
    text = doc.read_text()
    doc.write_text("no markers")
    refused_untouched(tmp_path, command, "markers")
    doc.write_text(text)
    report = (data / "reference" / "report.json").read_bytes()
    (data / "reference" / "report.json").unlink()
    refused_untouched(tmp_path, command, "give --split")
    (data / "reference" / "report.json").write_bytes(report)
    (data / "reference" / "fold3.csv").unlink()
    refused_untouched(tmp_path, command, "fold3.csv is not the frozen file")


def test_freeze_refuses_a_reference_model_fitted_on_a_test_row(tmp_path):
    data, command = frozen_copy(tmp_path)
    clean = split_file(tmp_path / "a.csv")
    refused_untouched(tmp_path, [*command, "--split", clean], "one split per fold model")
    leaky = split_file(tmp_path / "b.csv", pano_id=nb.load_truth().loc[0, "pano_id"])
    refused_untouched(tmp_path, [*command, "--split", *[clean] * 4, leaky], "one split per fold model")


def test_freezing_a_copy_leaves_the_repositorys_documents_alone(tmp_path, monkeypatch):
    data, command = frozen_copy(tmp_path)
    other = [shutil.copy(p, tmp_path / f"repo{i}.md") for i, p in enumerate(nb.DOCS)]
    monkeypatch.setattr(nb, "DOCS", tuple(map(str, other)))  # stand-ins, so a failure cannot edit the real ones
    before = [p.read_bytes() for p in other]
    edit(data / "truth.csv", set_cell("verdict", "incorrect"))
    assert nb.main(command[:3]) == 0
    assert [p.read_bytes() for p in other] == before
    assert "38 of them incorrect" in (data / "README.md").read_text()
    monkeypatch.setattr(nb, "DEFAULT_DATA", str(data))  # as the repository's own data, both documents are rewritten
    assert nb.main(command[:3]) == 0
    assert all("38 of them incorrect" in p.read_text() for p in other)


def test_score_refuses_a_pinned_file_with_a_bad_rating_or_a_repeated_face(tmp_path):
    data, _ = frozen_copy(tmp_path)
    good = (data / "truth.csv").read_bytes()
    second_face = nb.load_truth().loc[1, "face_id"]
    for change, message in ((set_cell("verdict", "corect"), "corect"), (set_cell("face_id", second_face), "twice")):
        (data / "truth.csv").write_bytes(good)
        edit(data / "truth.csv", change)
        (data / "SHA256SUMS").write_text(nb.sha256(data / "truth.csv") + "  truth.csv\n")
        with pytest.raises(SystemExit, match=message):
            nb.load_truth(str(data))


def test_only_fitted_rows_need_usable_ids(tmp_path):
    rows = pd.read_csv(split_file(tmp_path / "s.csv"), dtype=str)
    pd.concat([rows, rows.assign(pano_id="", split="test")]).to_csv(tmp_path / "s.csv", index=False)
    assert run("--predictions", REFERENCE[0], "--split", str(tmp_path / "s.csv")) == 0


def test_auc_ranks_scores_too_small_for_one_minus_score():
    d = pd.DataFrame({"verdict": ["incorrect", "incorrect", "correct", "correct"], "p": [1e-24, 1e-20, 1e-18, 1e-17],
                      "weight": 1.0})
    assert nb.nr.weighted_auc(d, "p") == 1.0
