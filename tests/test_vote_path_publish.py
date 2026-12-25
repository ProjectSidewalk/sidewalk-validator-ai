"""publish_to_hf.py: mistakes that would publish a map, weights or crops that do not belong together.

Each test names the mistake it catches. Most were found by breaking the code and seeing no other test fail."""
import hashlib
import json
import os

import pandas as pd
import pytest

import publish_to_hf as pub
from test_publish_to_hf import T, make_root, no_network  # noqa: F401  (no_network is an autouse fixture)


def _edit(path, fn):
    df = fn(pd.read_csv(path))
    df.to_csv(path, index=False)


def _edit_split(root, fn):
    """Change split.csv and make the training record agree, so only the check under test can refuse."""
    path = os.path.join(root, T, "split.csv")
    _edit(path, fn)
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(root, T, "dinov2", "run_key.json"), "w") as f:
        json.dump({"label_type": T, "split_sha256": sha}, f)


@pytest.mark.parametrize("column,value,match", [
    ("label_type", "Obstacle", "expected only 'CurbRamp'"),
    ("label_uid", "chicago:7", "label_uid is not unique"),
    ("label_uid", "8", "not <city>:<label_id>"),
    ("split", "training", "unknown split values"),
    ("label_class", "unsure", "unknown label_class values"),
])
def test_a_split_that_breaks_the_contract_is_not_staged(tmp_path, column, value, match):
    # Mistake: checking the manifest only. Labels keyed without their city, or of another type, would be published.
    root, *_ = make_root(tmp_path)

    def edit(df):
        df[column] = df[column].astype(object)
        df.loc[0, column] = value
        return df
    _edit_split(root, edit)
    with pytest.raises(pub.PublishError, match=match):
        pub.stage(root, T)


@pytest.mark.parametrize("name", ["split.csv", "manifest.csv"])
def test_a_missing_input_is_named(tmp_path, name):
    root, *_ = make_root(tmp_path)
    os.remove(os.path.join(root, T, name))
    with pytest.raises(pub.PublishError, match=f"missing .*{name}"):
        pub.read_dataset_context(root, T)


@pytest.mark.parametrize("gone", ["metrics.json", os.path.join("calibration", "curbramp.json")])
def test_predictions_are_checked_when_only_a_map_or_only_metrics_exist(tmp_path, gone):
    # Mistake: skipping the check that ties the map to this split because the other file is absent.
    root, *_ = make_root(tmp_path)
    os.remove(os.path.join(root, T, gone))
    pub.stage(root, T)
    _edit(os.path.join(root, T, "predictions.csv"), lambda df: df.iloc[1:])
    with pytest.raises(pub.PublishError, match="0 extra, 1 missing"):
        pub.stage(root, T)


def test_a_malformed_map_is_not_published(tmp_path):
    # Mistake: a map that falls as confidence rises reaching the Hub, where the API's copy comes from.
    root, _, api_map, _ = make_root(tmp_path)
    keys = list(api_map["correct"])
    api_map["correct"][keys[-1]] = 0.0
    with open(os.path.join(root, T, "calibration", "curbramp.json"), "w") as f:
        json.dump(api_map, f)
    with pytest.raises(pub.PublishError, match="not a valid served map"):
        pub.stage(root, T)


def test_an_incomplete_model_is_not_published(tmp_path):
    root, *_ = make_root(tmp_path)
    os.remove(os.path.join(root, T, "dinov2", "checkpoint-2", "model.safetensors"))
    with pytest.raises(pub.PublishError, match="missing .*model.safetensors"):
        pub.stage(root, T)


def test_file_times_in_order_warn_about_nothing(tmp_path, capsys):
    # Mistake: a warning that is always, or never, shown. Each out-of-date file is named once.
    root, *_ = make_root(tmp_path)
    base = os.path.join(root, T)
    weights, pred = os.path.join(base, "dinov2", "checkpoint-2", "model.safetensors"), os.path.join(base, "predictions.csv")
    later = [os.path.join(base, "metrics.json"), os.path.join(base, "calibration", "curbramp.json")]
    for t, path in ((1000, weights), (2000, pred), (3000, later[0]), (3000, later[1])):
        os.utime(path, (t, t))
    report = {"label_type": T}
    args = (root, T, os.path.dirname(weights), later[1], report)
    assert pub.check_bindings(*args) == []
    os.utime(later[1], (1500, 1500))
    (warning,) = pub.check_bindings(*args)
    assert later[1] in warning and "re-run" in warning
    os.utime(weights, (2500, 2500))
    found = pub.check_bindings(*args)
    assert len(found) == 2 and sum(weights in w for w in found) == 1 and sum(later[1] in w for w in found) == 1


@pytest.mark.parametrize("n_train,ok", [(3167, False), (3168, True), (3232, True), (3233, False)])
def test_train_size_check_allows_one_step_either_way(n_train, ok):
    # 100 steps per epoch x 8 images x 4 accumulation steps = 3,200 images, one step (32) either way
    state = {"max_steps": 1000, "num_train_epochs": 10, "train_batch_size": 8}
    assert pub.check_train_size(state, n_train, grad_accum=4)[0] is ok


@pytest.mark.parametrize("what", ["both", "model"])
@pytest.mark.parametrize("change", ["weights", "name"])
def test_a_retrain_after_staging_is_not_pushed(tmp_path, change, what):
    # Mistake: pushing the staged card and map with a newer model behind them, when only the weights or only the
    # checkpoint's name shows it. A model-only staging has its own copy of the check.
    root, *_ = make_root(tmp_path)
    pub.stage(root, T, what=what)
    pub.verify_staged(root, T, what=what)                  # fine until something changes
    dinov2 = os.path.join(root, T, "dinov2")
    if change == "weights":
        path = os.path.join(dinov2, "checkpoint-2", "model.safetensors")
        os.remove(path)                                    # staged as a hard link: replace it, do not write through it
        with open(path, "wb") as f:
            f.write(b"retrained")
    else:
        os.rename(os.path.join(dinov2, "checkpoint-2"), os.path.join(dinov2, "checkpoint-3"))
        state = os.path.join(dinov2, "checkpoint-4", "trainer_state.json")
        with open(state) as f:
            d = json.load(f)
        with open(state, "w") as f:
            json.dump({**d, "best_model_checkpoint": "checkpoint-3"}, f)
    with pytest.raises(pub.PublishError, match="best checkpoint changed since staging"):
        pub.verify_staged(root, T, what=what)


def test_a_non_webp_crop_is_refused(tmp_path):
    root, *_ = make_root(tmp_path)
    base = os.path.join(root, T)
    with open(os.path.join(base, "correct", "teaneck_7.png"), "wb") as f:
        f.write(b"x")
    _edit_split(root, lambda df: df.replace({"crop_path": {"correct/teaneck_7.webp": "correct/teaneck_7.png"}}))
    with pytest.raises(pub.PublishError, match="expected a .webp crop"):
        pub.stage(root, T)


def test_a_bad_repo_prefix_stops_staging_first(tmp_path):
    root, *_ = make_root(tmp_path)
    with pytest.raises(pub.PublishError, match="--repo-prefix .* must look like"):
        pub.stage(root, T, prefix="no-namespace")
    assert not os.path.exists(os.path.join(root, T, "publish"))


def test_the_card_counts_are_the_split_s_counts():
    # Mistake: the published class counts taken from the wrong split or class.
    df = pd.DataFrame({"split": ["train"] * 5 + ["test"] * 3,
                       "label_class": ["correct"] * 3 + ["incorrect"] * 3 + ["correct"] * 2,
                       "city": ["b"] * 6 + ["a"] * 2, "pano_id": ["1", "1", "2", "3", "4", "5", "5", "6"],
                       "image_capture_date": ["2019-08", None, "2021", "2020-01", "x", "2018-02", "2020", "2020"]})
    s = pub.dataset_summary(df, "h")
    assert s["counts"] == {"train": {"correct": 3, "incorrect": 2}, "test": {"correct": 2, "incorrect": 1}}
    assert s["splits"] == ["train", "test"] and s["split_counts"] == {"train": 5, "test": 3}
    assert s["class_totals"] == {"correct": 5, "incorrect": 3} and s["n_panoramas"] == 6
    assert s["cities"] == {"a": 2, "b": 6} and s["capture_years"] == {"min": 2018, "max": 2021}
