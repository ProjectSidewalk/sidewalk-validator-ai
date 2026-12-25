"""evaluate.py, export_onnx.py, fine_tune_classifier.py and the reports: mistakes that would make a model look better
than it is, or turn its answers around.

Each test names the mistake it catches. Most were found by breaking the code and seeing no other test fail."""
import hashlib
import json
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

import evaluate
import export_onnx
import fine_tune_classifier as ft
from analysis import deployment_gate as dg
from analysis import disagree_gate as dis
from analysis import retrain_report as rr
from analysis import slices as sl


# --- which column is which class ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("id2label", [{"0": "correct", "1": "incorrect"}, {"0": "incorrect", "1": "correct"}])
def test_the_exported_model_reads_its_class_order_from_the_config(tmp_path, id2label):
    # Mistake: assuming index 0 is "correct". On a model stored the other way round every vote would be reversed.
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"id2label": id2label}))
    logits = np.array([10.0, 20.0])
    want = [logits[int(next(k for k, v in id2label.items() if v == c))] for c in ("correct", "incorrect")]
    assert logits[export_onnx.id2label_order(path)].tolist() == want
    path.write_text(json.dumps({"id2label": {"0": "LABEL_0", "1": "LABEL_1"}}))
    with pytest.raises(ValueError, match="unexpected id2label"):
        export_onnx.id2label_order(path)


class _Tensor:
    """The few tensor methods evaluate.run_inference uses."""
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def softmax(self, dim):
        e = np.exp(self.a - self.a.max(axis=dim, keepdims=True))
        return _Tensor(e / e.sum(axis=dim, keepdims=True))

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def _fake_model(monkeypatch, id2label):
    """Stand-ins for torch, transformers and tqdm. The "model" answers "incorrect" for an all-black crop. Returns the
    list that collects the checkpoints loaded."""
    class Inputs(dict):
        def to(self, device):
            return self

    class Model:
        config = types.SimpleNamespace(id2label=id2label)

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, pixels):
            says = "incorrect" if pixels.max() == 0 else "correct"
            return types.SimpleNamespace(logits=_Tensor([[3.0 if id2label[i] == says else 0.0 for i in (0, 1)]]))

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    torch = types.ModuleType("torch")
    torch.cuda, torch.no_grad = types.SimpleNamespace(is_available=lambda: False), NoGrad
    tf = types.ModuleType("transformers")
    tf.AutoImageProcessor = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: lambda image, return_tensors: Inputs(pixels=np.asarray(image)))
    loaded = []

    def load(checkpoint, revision=None):
        loaded.append(checkpoint)
        return Model()
    tf.AutoModelForImageClassification = types.SimpleNamespace(from_pretrained=load)
    tqdm = types.ModuleType("tqdm")
    tqdm.tqdm = lambda x, **k: x
    for name, module in (("torch", torch), ("transformers", tf), ("tqdm", tqdm)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("backbones.register_auto", lambda: None)
    return loaded


def _split(tmp_path, n=40):
    """A split whose crop is black exactly when the label is "incorrect"; rows cycle train, val, test, test_heldout."""
    from PIL import Image
    base = tmp_path / "CurbRamp"
    base.mkdir()
    rows = []
    for i in range(n):
        cls = "incorrect" if i % 3 == 0 else "correct"
        Image.new("RGB", (4, 4), (0, 0, 0) if cls == "incorrect" else (200, 200, 200)).save(base / f"{i}.png")
        rows.append({"label_uid": f"a:{i}", "city": "a", "label_id": i, "pano_id": f"p{i}", "label_type": "CurbRamp",
                     "label_class": cls, "crop_path": f"{i}.png",
                     "split": ("train", "val", "test", "test_heldout")[i % 4], "hard": int(i % 8 < 4)})
    split = pd.DataFrame(rows)
    split.to_csv(base / "split.csv", index=False)
    return base, split


@pytest.mark.parametrize("id2label", [{0: "correct", 1: "incorrect"}, {0: "incorrect", 1: "correct"}])
def test_scoring_puts_each_probability_in_its_own_column(tmp_path, monkeypatch, id2label):
    # Mistake: p_correct and p_incorrect swapped, or rows out of step with their labels, in predictions.csv, which
    # every metric and every accuracy map is computed from.
    base, split = _split(tmp_path)
    loaded = _fake_model(monkeypatch, id2label)
    monkeypatch.setattr(evaluate, "find_best_checkpoint", lambda label_type, data_dir: "ckpt")
    evaluate.main(["--label_type", "CurbRamp", "--data-dir", str(tmp_path), "--slice-boot", "0"])
    pred = pd.read_csv(base / "predictions.csv")
    want = split[split.split != "train"].reset_index(drop=True)
    assert list(pred.columns) == ["label_uid", "split", "true", "p_correct", "p_incorrect"]
    assert pred[["label_uid", "split", "true"]].equals(
        want[["label_uid", "split", "label_class"]].rename(columns={"label_class": "true"}))
    p = np.exp(3) / (np.exp(3) + 1)
    assert pred.p_incorrect.tolist() == pytest.approx([p if c == "incorrect" else 1 - p for c in want.label_class])
    assert pred.p_correct.tolist() == pytest.approx([1 - x for x in pred.p_incorrect])
    assert json.loads((base / "metrics.json").read_text())["test"]["accuracy"] == 1.0
    evaluate.main(["--label_type", "CurbRamp", "--data-dir", str(tmp_path), "--slice-boot", "0", "--checkpoint", "other",
                   "--tag", "x"])
    assert loaded == ["ckpt", "other"]


def test_a_model_with_other_classes_is_not_scored(tmp_path, monkeypatch):
    _split(tmp_path, 4)
    _fake_model(monkeypatch, {0: "correct", 1: "other"})
    with pytest.raises(ValueError, match="unexpected id2label"):
        evaluate.run_inference(evaluate.load_split("CurbRamp", tmp_path), "ckpt")


# --- which model and which rows are scored --------------------------------------------------------------------------------

def _checkpoint(base, step, best):
    d = base / f"checkpoint-{step}"
    d.mkdir(parents=True)
    for name in ("model.safetensors", "config.json", "optimizer.pt", "scheduler.pt"):
        (d / name).write_bytes(b"x")
    (d / "trainer_state.json").write_text(json.dumps({"best_model_checkpoint": best} if best else {}))


def test_the_best_checkpoint_comes_from_the_last_one_saved(tmp_path, monkeypatch):
    # Mistake: reading "best so far" from an early checkpoint (or sorting names, where 900 comes after 1000), so an
    # undertrained model is evaluated and published.
    monkeypatch.setattr(ft, "is_complete_checkpoint", lambda d: "checkpoint-" in d and not d.endswith("-2000"))
    for step, best in ((100, "checkpoint-100"), (900, "checkpoint-100"), (1000, "checkpoint-900"), (2000, "bad")):
        _checkpoint(tmp_path, step, best)
    assert evaluate.best_checkpoint_in(tmp_path) == "checkpoint-900"


def test_no_usable_checkpoint_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "is_complete_checkpoint", lambda d: "checkpoint-" in d)
    with pytest.raises(FileNotFoundError, match="no complete checkpoint"):
        evaluate.best_checkpoint_in(tmp_path)
    _checkpoint(tmp_path, 100, None)
    with pytest.raises(ValueError, match="best_model_checkpoint not found"):
        evaluate.best_checkpoint_in(tmp_path)


def test_a_repeated_label_is_not_scored_twice(tmp_path):
    # Mistake: one label counted more than once in the metrics, from the split or from the predictions file.
    base, split = _split(tmp_path)
    ev = split[split.split != "train"]
    pred = pd.DataFrame({"label_uid": ev.label_uid, "split": ev.split, "true": ev.label_class, "p_correct": 0.6,
                         "p_incorrect": 0.4})
    argv = ["--label_type", "CurbRamp", "--data-dir", str(tmp_path), "--skip-inference", "--slice-boot", "0"]
    pred.to_csv(base / "predictions.csv", index=False)
    evaluate.main(argv)
    metrics = json.loads((base / "metrics.json").read_text())
    assert (metrics["test"]["n"], metrics["test_heldout"]["n"], metrics["hard"]["n"]) == (10, 10, 10)
    pd.concat([pred, pred.head(1)]).to_csv(base / "predictions.csv", index=False)
    with pytest.raises(pd.errors.MergeError):
        evaluate.main(argv)
    pd.concat([split, split.head(1)]).to_csv(base / "split.csv", index=False)
    with pytest.raises(ValueError, match="label_uid is not unique"):
        evaluate.load_split("CurbRamp", tmp_path)


def test_the_hard_and_gold_slices_are_test_labels_only():
    # Mistake: validation labels, which the map is fitted on, in a slice reported as unseen.
    # The splits have 2, 4 and 8 rows, so every choice of splits has its own total.
    df = pd.DataFrame({"label_uid": [f"a:{i}" for i in range(14)],
                       "split": ["val"] * 2 + ["test"] * 4 + ["test_heldout"] * 8, "true": ["correct", "incorrect"] * 7,
                       "p_incorrect": 0.4, "p_correct": 0.6})
    for name in ("hard", "gold"):
        assert evaluate.report(df.assign(**{name: True}))[name]["n"] == 4 + 8
        for split, n in (("val", 0), ("test", 4), ("test_heldout", 8)):
            got = evaluate.report(df.assign(**{name: df.split == split})).get(name, {"n": 0})      # no hard rows, no entry
            assert got["n"] == n, (name, split)


def test_unusable_metric_inputs_are_refused():
    # Mistake: labels or votes in an unknown form silently counted as something.
    df = pd.DataFrame({"true": ["correct", "unsure"], "p_correct": [0.6, 0.4], "p_incorrect": [0.4, 0.6]})
    with pytest.raises(ValueError, match="must be one of"):
        evaluate.slice_metrics(df)
    with pytest.raises(ValueError, match="min_reliability"):
        evaluate.gold_labels(pd.DataFrame({"label_uid": ["a:1"], "n_votes": [3]}))


def test_training_rows_and_validation_rows_do_not_mix(tmp_path):
    # Mistake: validation labels in the training set when training on soft targets, or a class code turned around.
    base, split = _split(tmp_path)
    split.assign(human_agree=[3 if c == "correct" else 0 for c in split.label_class],
                 human_disagree=[0 if c == "correct" else 2 for c in split.label_class]).to_csv(
        base / "split.csv", index=False)
    for target in ("hard", "soft"):
        train, val = ft.load_split_frames("CurbRamp", str(tmp_path), target)
        for frame, name in ((train, "train"), (val, "val")):
            want = split[split.split == name]
            assert [os.path.basename(p) for p in frame.image] == want.crop_path.tolist()
            assert frame.label.tolist() == [0 if c == "correct" else 1 for c in want.label_class]
            assert frame.index.tolist() == list(range(len(want)))
        if target == "soft":
            assert train.soft_target.tolist() == [0.8 if y == 0 else 0.25 for y in train.label]


# --- parity of an exported model -----------------------------------------------------------------------------------------

def test_parity_counts_changed_verdicts_and_votes():
    # Mistake: a lossy export reported as identical (or the other way round).
    ref = np.array([[4.0, 0.0], [0.0, 4.0], [0.1, 0.0], [0.0, 0.1]])
    new = np.array([[4.0, 0.0], [4.0, 0.0], [0.0, 0.1], [0.0, 0.1]])
    got = export_onnx.parity(ref, new)
    assert (got["n"], got["verdict_flips"], got["vote_changes"]) == (4, 2, 1)
    assert got["max_abs_dlogit"] == 4 and got["max_abs_dprob"] == pytest.approx(np.tanh(2))    # the second crop
    same = export_onnx.parity(ref, ref)
    assert (same["verdict_flips"], same["vote_changes"], same["max_abs_dlogit"], same["max_abs_dprob"]) == (0, 0, 0, 0)
    none = export_onnx.parity(ref[:0], ref[:0])
    assert (none["max_abs_dlogit"], none["max_abs_dprob"], none["verdict_flips"]) == (0, 0, 0)


def test_the_exported_model_row_and_file_hash(tmp_path):
    # Mistake: recall of one class under the other's name, or a hash that is the same for every file.
    y = ["correct", "correct", "incorrect", "correct"]
    row = export_onnx.accuracy_row(y, np.array([[3.0, 0.0], [0.5, 0.0], [1.0, 0.0], [2.0, 0.0]]))
    assert row["accuracy"] == 0.75 and row["balanced_accuracy"] == 0.5
    assert row["r_at_p95_correct"] == pytest.approx(2 / 3) and row["r_at_p95_incorrect"] == 0.0
    (tmp_path / "a").write_bytes(b"x" * 3_000_000)
    assert export_onnx.sha256_file(tmp_path / "a") == hashlib.sha256(b"x" * 3_000_000).hexdigest()


# --- intervals and thresholds in the reports ------------------------------------------------------------------------------

def test_label_bootstrap_has_the_right_spread_and_keeps_pairs():
    # Mistake: an interval on the AUC that is too narrow, or two models resampled on different labels.
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(60), np.zeros(140)]
    s = y + rng.normal(0, 1, 200)
    boots = rr.label_boot(y, np.c_[s, 2 * s + 1, -s], 600, 1)
    assert boots.shape == (600, 3)
    assert (boots[:, 0] == boots[:, 1]).all() and boots[:, 0] + boots[:, 2] == pytest.approx(np.ones(600))
    auc = (s[y == 1][:, None] > s[y == 0][None, :]).mean()
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)       # Hanley and McNeil (1982)
    se = ((auc * (1 - auc) + 59 * (q1 - auc ** 2) + 139 * (q2 - auc ** 2)) / (60 * 140)) ** 0.5
    assert boots[:, 0].mean() == pytest.approx(auc, abs=0.01)
    assert boots[:, 0].std() == pytest.approx(se, rel=0.2)
    assert rr.label_boot(y, s, 5, 1)[:, 0].tolist() == boots[:5, 0].tolist()


def test_no_interval_for_a_class_with_few_labels():
    # Mistake: checking only the "incorrect" count, so 3 correct labels still get an interval.
    few = sl.MIN_CLASS_FOR_CI - 1
    for n_pos, n_neg, shown in ((few, 40, False), (40, few, False), (few + 1, 40, True), (40, few + 1, True)):
        y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
        lo, hi = sl.bootstrap_auc(y, np.random.default_rng(0).normal(y), np.arange(len(y)), n_boot=50)
        assert (lo < hi) if shown else (np.isnan(lo) and np.isnan(hi))


def test_two_models_scored_against_different_truth_are_not_compared():
    a = pd.DataFrame({"label_uid": ["a:1", "a:2"], "true": ["correct", "incorrect"], "p_incorrect": [0.1, 0.9],
                      "severity": [1, 2], "tags": ""})
    with pytest.raises(ValueError, match="disagree on the true class"):
        sl.paired_delta_table(a, a.assign(true=["correct", "correct"]), "severity", n_boot=0)


def test_where_a_map_starts_to_vote():
    # Mistake: trusting the order the thresholds are written in, or 0.92 itself not counted as voting.
    assert rr.clears_at({"1.0": 0.99, "0.5": 0.1, "0.995": 0.92, "0.99": 0.91}) == "0.995"
    assert rr.clears_at({"0.5": 0.1, "1.0": 0.9199}) == "never"


def test_split_auc_reads_only_its_own_split():
    # Mistake: the AUC of one split computed on the others.
    pred = pd.DataFrame({"split": ["test"] * 4 + ["val"] * 4, "true": ["correct", "correct", "incorrect", "incorrect"] * 2,
                         "p_incorrect": [0.1, 0.6, 0.4, 0.9, 0.9, 0.8, 0.2, 0.1]})
    assert dis.split_auc(pred, "test") == 0.75
    assert dis.split_auc(pred, "val") == 0.0
    assert np.isnan(dis.split_auc(pred, "test_heldout"))


def test_the_expert_check_of_disagree_votes():
    # Mistake: counting false alarms on the wrong items, or a bar of 0.92 that 0.92 does not meet.
    def item(i, ai, expert, verdict, served):
        return {"label_uid": f"a:{i}", "round": "1", "label_type": "T", "stratum": "s", "ai_vote": ai, "expert": expert,
                "verdict": verdict, "served": served, "p_incorrect": served if verdict == "incorrect" else 1 - served,
                "severity": 1, "tags": ""}
    rows = pd.DataFrame([item(i, *r) for i, r in enumerate([
        ("Disagree", "correct", "incorrect", 0.92), ("Disagree", "correct", "incorrect", 0.5),
        ("Disagree", "correct", "correct", 0.95), ("Disagree", "correct", "correct", 0.5),
        ("Agree", "correct", "incorrect", 0.95), ("Disagree", "incorrect", "incorrect", 0.95),
        ("Disagree", "correct", "incorrect", 0.97)])])
    s = dis.gold_run_stats(rows)
    assert (s["n_hard_correct"], s["false_alarm_gated"], s["false_alarm_any"]) == (5, 0.4, 0.6)
    b = s["gated_disagree"]
    assert (b["n"], b["confirmed"], b["overturned"]) == (4, 1, 3)
    # p_incorrect 0.95 for the one truly incorrect item; 0.92, 0.5, 0.05, 0.5 and 0.97 for the correct ones: above 4 of 5
    assert s["by_round"]["1"]["auc"] == pytest.approx(0.8)
    block = {"n": 100, "confirmed": 92, "overturned": 8, "share": 0.92, "lo": 0.80}
    assert dis.a3_result(block)[0] == "pass"
    assert dis.a3_result({**block, "share": 0.919})[0] == "fail" and dis.a3_result({**block, "lo": 0.799})[0] == "fail"


def test_deployment_status_boundaries_and_pass_chances():
    # Mistake: a deployment's bar met or missed by one label, or the stated chance of a lucky pass being wrong.
    rule = dg.Rule()
    n = 100
    t = dg.pass_threshold(n, rule)
    assert dg.classify(t, n, rule) == "pass" and dg.classify(t - 1, n, rule) != "pass"
    rng = np.random.default_rng(0)
    draws = rng.binomial(1, 0.95, (40_000, n)).cumsum(axis=1)
    passed = [draws[:, k - 1] >= dg.pass_threshold(k, rule) for k in (50, 100)]
    assert dg.single_look_pass(0.95, n, rule) == pytest.approx(passed[1].mean(), abs=0.01)
    assert dg.ever_pass(0.95, [50, 100], rule) == pytest.approx((passed[0] | passed[1]).mean(), abs=0.01)
    assert dg.ever_pass(0.95, [10], rule) == 0.0
    assert dg.binom_pmf(3, 0).tolist() == [1, 0, 0, 0] and dg.binom_pmf(3, 1).tolist() == [0, 0, 0, 1]
    assert dg.binom_pmf(3, 0.25).tolist() == pytest.approx([27 / 64, 27 / 64, 9 / 64, 1 / 64])


def test_expert_round_status():
    rule = dg.Rule()
    status = {k: dg.expert_round_stratum(k, 60, rule, "x", "y", "NoSidewalk", "Agree")["status"] for k in (60, 55, 30)}
    assert status == {60: "pass", 55: "undecided", 30: "fail"}
    r = dg.expert_round_stratum(30, 60, rule, "x", "y", "NoSidewalk", "Agree")
    assert (r["precision"], r["precision_all"]) == (0.5, 0.5) and r["ci_lo"] < 0.5 < r["ci_hi"]


def test_the_public_acceptance_counts():
    # Mistake: previous-model, Disagree or below-gate rows counted as accepted Agree votes.
    d = pd.DataFrame({"era": ["current"] * 5 + ["previous"], "ai_result": ["Agree"] * 4 + ["Disagree", "Agree"],
                      "ai_accuracy": [0.92, 0.95, 0.91, 0.95, 0.95, 0.95], "label_type": "CurbRamp",
                      "out_majority2": [1, 0, 1, np.nan, 1, 1]})
    got = dg.acceptance_counts(d, dg.Rule())
    assert got["CurbRamp"] == {"decided": 2, "confirmed": 1, "share_confirmed": 0.5}
    assert got["Obstacle"] == {"decided": 0, "confirmed": 0, "share_confirmed": None}


def test_any_vote_reference_and_label_keys(tmp_path):
    # Mistake: a label key without its city. Ids repeat between cities, so another city's label would be dropped.
    d = pd.DataFrame({"h_agree": [1, 0, 1, 0, 3], "h_dis": [0, 1, 1, 0, 1]})
    assert dg.label_class(d, "any_vote").tolist() == ["correct", "incorrect", "", "", "correct"]
    pull = pd.DataFrame({"schema": ["sidewalk_x", "sidewalk_y"], "label_id": [7, 7],
                         "label_uid": ["sidewalk_x:7", "sidewalk_y:7"]})
    key = tmp_path / "key.csv"
    pd.DataFrame({"schema": ["sidewalk_x"], "label_id": [7]}).to_csv(key, index=False)
    uids, files = dg.item_exclusions([key], pull, {}, {"sidewalk_x"})
    assert uids == {"sidewalk_x:7"}
    assert (files[0]["items"], files[0]["in_pull"], files[0]["in_pull_public"]) == (1, 1, 1)
