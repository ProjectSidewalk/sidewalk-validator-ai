"""The accuracy maps the API serves (calibration/): mistakes that would make the AI vote when it should not.

Each test names the mistake it catches. Most were found by breaking the code and seeing no other test fail."""
import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from calibration import _isotonic_map as im
from calibration import calibrate as cal
from calibration import calibrate_from_production as cfp
from calibration import per_city as pc
from data_generation import prior_class


def _predictions(split, says_correct, says_incorrect, confidence=0.99):
    """Predictions at one confidence. Each ``says_*`` is ``(right, wrong)`` counts for that verdict."""
    rows = []
    for verdict, (right, wrong) in (("correct", says_correct), ("incorrect", says_incorrect)):
        other = "incorrect" if verdict == "correct" else "correct"
        for true in [verdict] * right + [other] * wrong:
            p = confidence if verdict == "incorrect" else 1 - confidence
            rows.append({"label_uid": f"{split}:{len(rows)}:{verdict}", "split": split, "true": true,
                         "p_correct": 1 - p, "p_incorrect": p})
    return pd.DataFrame(rows)


# --- building the map -------------------------------------------------------------------------------------------------

def test_a_lucky_small_sample_does_not_vote():
    # Mistake: writing the plain mean for a block with few labels. 30 Agrees out of 30 would be served as 1.0 and
    # vote; the 90% Wilson lower bound of 30/30 is below 0.92, so they must not.
    preds = _predictions("val", (30, 0), (30, 0))
    api_map, _, _ = cal.calibrate(preds, {"correct": 0.5, "incorrect": 0.5})
    z = 1.6448536269514722
    want = np.floor(1 / (1 + z ** 2 / 30) * 1e4) / 1e4
    for v in ("correct", "incorrect"):
        assert max(api_map[v].values()) == pytest.approx(want, abs=1.01e-4)
        assert max(api_map[v].values()) < im.GATE


def test_a_verdict_measured_at_exactly_092_votes_and_the_report_says_so():
    # Mistake: "above 0.92" where the API means "at least 0.92", so the report and the served map disagree.
    preds = pd.concat([_predictions(s, (920, 80), (920, 80)) for s in ("val", "test")])
    api_map, rep, _ = cal.calibrate(preds, {"correct": 0.5, "incorrect": 0.5}, hold_back_verdicts=["incorrect"],
                                    hold_back_reason="test")
    assert max(api_map["correct"].values()) == im.GATE and max(api_map["incorrect"].values()) == im.HOLD_BACK_CAP
    assert rep["hold_back"]["uncapped_reaches_gate"] == {"correct": True, "incorrect": True}
    assert rep["eval"]["correct"]["gate_n"] == 1000 and rep["eval"]["incorrect"]["gate_n"] == 0
    assert rep["hold_back"]["uncapped_eval"]["incorrect"]["gate_n"] == 1000


def test_the_served_grid():
    # Mistake: a missing or shifted threshold. The API reads the last threshold at or below a confidence, and most
    # confidences are above 0.999, so a gap there serves many labels the value of a lower confidence.
    steps = [Decimal(5000 + 25 * k) / 10000 for k in range(201)]
    steps += [Decimal(s) for s in ("0.999", "0.9993", "0.9995", "0.9997", "0.9998", "0.9999", "0.99992", "0.99994",
                                   "0.99996", "0.99997")]
    steps += [Decimal(999980 + k) / 1000000 for k in range(21)]
    keys = list(im.curve_to_class_map(None))
    assert [Decimal(k) for k in keys] == sorted(set(steps))
    assert len(keys) == 231


@pytest.mark.parametrize("bad,match", [
    ({}, "empty"),
    ({0.5: 0.1}, "not a string"),
    ({"1.01": 0.1}, "bad threshold"),
    ({"-0.005": 0.1}, "bad threshold"),
    ({"0.9999999": 0.1}, "bad threshold"),
    ({"0.5": 0.1, "0.50": 0.2}, "strictly ascending"),
    ({"0.6": 0.1, "0.5": 0.2}, "strictly ascending"),
    ({"0.5": -0.005}, "bad value"),
    ({"0.5": 1.01}, "bad value"),
    ({"0.5": "0.95"}, "bad value"),
    ({"0.5": 0.95, "0.6": 0.9}, "decrease"),
])
def test_a_malformed_map_is_refused(bad, match):
    # Mistake: a map the API would read differently from what was measured getting through to production.
    good = {"0.5": 0.1, "1.0": 0.93}
    im.validate_api_map({"correct": good, "incorrect": good})
    with pytest.raises(ValueError, match=match):
        im.validate_api_map({"correct": good, "incorrect": bad})


def test_the_fast_lookup_refuses_a_map_out_of_order():
    # Mistake: an unsorted map silently looked up with a binary search, which gives other values than the API.
    with pytest.raises(ValueError, match="ascending"):
        im.api_lookup_many({"0.6": 0.9, "0.5": 0.1}, [0.7])


# --- the prior and the report -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("counts", [{"correct": -1, "incorrect": 5}, {"correct": 5, "incorrect": -1},
                                    {"correct": 0, "incorrect": 0}])
def test_impossible_prior_counts_are_refused(tmp_path, counts):
    # Mistake: a negative or empty class count turning into a weight, and every served value being wrong.
    p = tmp_path / "priors.json"
    p.write_text(json.dumps({"CurbRamp": counts}))
    with pytest.raises(ValueError, match="bad prior counts"):
        cal.load_prior(p, "CurbRamp")
    p.write_text(json.dumps({"CurbRamp": {"correct": 1, "incorrect": 0}}))
    assert cal.load_prior(p, "CurbRamp")[0] == {"correct": 1.0, "incorrect": 0.0}


@pytest.mark.parametrize("rule,correct,incorrect", [
    ("margin", lambda net, n: net >= 3, lambda net, n: net <= -2),
    ("symmetric3", lambda net, n: net >= 3, lambda net, n: net <= -3),
    ("symmetric2", lambda net, n: net >= 2, lambda net, n: net <= -2),
    ("majority2", lambda net, n: n >= 2 and net >= 1, lambda net, n: n >= 2 and net <= -1),
])
def test_every_prior_rule_on_every_small_vote_count(rule, correct, incorrect):
    # The rules as a full table. Their counts are the class mix every served value is weighted to.
    # test_prior_rules.py checks chosen counts and already catches a rule off by one.
    for a in range(6):
        for d in range(6):
            want = "correct" if correct(a - d, a + d) else "incorrect" if incorrect(a - d, a + d) else ""
            assert prior_class(a, d, rule) == want, (rule, a, d)


def test_an_empty_fit_split_is_refused():
    with pytest.raises(ValueError, match="no rows with split == 'val'"):
        cal.calibrate(_predictions("test", (5, 5), (5, 5)), {"correct": 0.5, "incorrect": 0.5})


def test_no_evaluation_rows_is_reported_as_not_available():
    # Mistake: a report that looks evaluated when nothing was.
    with pytest.warns(UserWarning, match="evaluation skipped"):
        _, rep, _ = cal.calibrate(_predictions("val", (6, 1), (2, 1)), {"correct": 0.5, "incorrect": 0.5})
    assert rep["eval"] == "n/a"
    assert rep["prior_fit"] == {"correct": pytest.approx(0.7), "incorrect": pytest.approx(0.3)}


def test_reliability_table_against_a_direct_count():
    # Mistake: a wrong bin, weight or standard error in the table behind every reliability plot and ECE.
    rng = np.random.default_rng(1)
    edges = [0.5, 0.7, 0.9, 1.0]
    c = np.r_[rng.uniform(0.5, 1, 300), 0.5, 0.7, 0.9, 1.0]     # the edges themselves too
    y, w, p = rng.integers(0, 2, c.size).astype(float), rng.uniform(0.2, 3, c.size), rng.uniform(0, 1, c.size)
    tab = im.reliability_table(c, y, p, w, edges)
    members = [(c >= 0.5) & (c < 0.7), (c >= 0.7) & (c < 0.9), c >= 0.9]
    assert len(tab) == 3
    for row, m, lo, hi in zip(tab.to_dict("records"), members, edges, edges[1:]):
        obs = (w * y)[m].sum() / w[m].sum()
        n_eff = w[m].sum() ** 2 / (w[m] ** 2).sum()
        assert row == pytest.approx({"bin_lo": lo, "bin_hi": hi, "n": m.sum(), "weight": w[m].sum(),
                                     "mean_confidence": (w * c)[m].sum() / w[m].sum(),
                                     "predicted": (w * p)[m].sum() / w[m].sum(), "observed": obs,
                                     "se": (obs * (1 - obs) / n_eff) ** 0.5})


def test_empty_bins_do_not_count():
    tab = im.reliability_table([0.55, 0.95], [1, 0], weight=[1.0, 0.0])
    assert tab.n.tolist() == [1]
    assert list(im.reliability_table([], []).columns) == list(tab.columns)
    assert np.isnan(im.gate_summary([0.5], [1], [0.0])["coverage"])
    assert im.gate_summary([0.95], [1], [0.5])["coverage"] == 1


# --- maps fitted on production votes ------------------------------------------------------------------------------------

def _assessments(n=3000, seed=3):
    """Two deployments that share every label id, with votes that make some verdicts clear the gate and some not,
    by a margin that does not depend on the seed (checked for 0 to 29)."""
    rng = np.random.default_rng(seed)
    verdict = rng.choice(["Agree", "Disagree"], n, p=[0.7, 0.3])
    conf = np.round(rng.uniform(0.5, 1, n), 6)
    right = rng.uniform(size=n) < np.where(verdict == "Agree", 0.75 + 0.25 * (conf > 0.75), 0.4 + 0.5 * (conf - 0.5))
    votes = rng.integers(0, 6, n)
    win = np.where(votes > 0, votes // 2 + 1, 0)
    tie = (votes == 2) & (rng.uniform(size=n) < 0.1)
    win = np.where(tie, 1, win)
    agree = np.where((verdict == "Agree") == right, win, votes - win)
    return pd.DataFrame({"schema": np.where(np.arange(n) % 2, "sidewalk_a", "sidewalk_b"), "label_id": np.arange(n) // 2,
                         "label_type": np.where(np.arange(n) % 4 < 2, "CurbRamp", "Obstacle"), "ai_result": verdict,
                         "ai_confidence": conf, "ai_accuracy": rng.choice([0.9, 0.92, 0.95], n),
                         "ai_date": rng.choice(["2026-01-01", "2026-02-01", "2026-02-02"], n), "h_agree": agree,
                         "h_dis": votes - agree})


def test_production_summary_against_a_direct_count(tmp_path):
    # Mistake: the table that decides whether a verdict may vote counting the wrong rows (the wrong side of 0.92,
    # votes lost and gained swapped, or precision over labels that do not pass).
    path = tmp_path / "a.csv"
    _assessments().to_csv(path, index=False)
    res = cfp.calibrate(cfp.load_assessments(path), folds=5, seed=42)
    df, seen = res["df"].copy(), set()
    a, d = df["h_agree"], df["h_dis"]
    df["outcome"] = np.where(a == d, 0.5, ((a > d) == (df["ai_result"] == "Agree")).astype(float))
    for row in res["summary"].to_dict("records"):
        g = df[(df.label_type == row["label_type"]) & (df.ai_result == row["verdict"])]
        if not len(g):
            assert row["n_assessed"] == 0
            continue
        voted = g[g.h_agree + g.h_dis >= 2]
        old, new = g[g.ai_accuracy >= 0.92], g[g.new_accuracy >= 0.92]
        assert (row["n_assessed"], row["n_labelled"]) == (len(g), len(voted))
        assert row["tie_share"] == pytest.approx((voted.h_agree == voted.h_dis).mean())
        assert row["observed_precision"] == pytest.approx(voted.outcome.mean())
        assert (row["old_votes"], row["new_votes"]) == (len(old), len(new))
        assert row["votes_lost"] == len(set(old.index) - set(new.index))
        assert row["votes_gained"] == len(set(new.index) - set(old.index))
        assert row["old_coverage"] == pytest.approx(len(old) / len(g))
        assert row["new_coverage"] == pytest.approx(len(new) / len(g))
        for name, served in (("old_gate", voted.ai_accuracy), ("new_gate", voted.oof_accuracy),
                             ("shipped_gate", voted.new_accuracy)):
            passed = voted[served >= 0.92]
            assert row[f"{name}_n"] == len(passed)
            assert row[f"{name}_precision"] == pytest.approx(passed.outcome.mean(), nan_ok=True)
        seen.add((row["decision"], len(new) > 0))
    assert {("clears", True), ("below gate", False)} <= seen


def test_a_verdict_measured_at_exactly_092_is_held_back_and_capped():
    # Mistake: treating a map value of exactly 0.92 as "does not vote". The API lets it vote, so without the cap a
    # verdict whose lower bound is under 0.92 would.
    n = 1000
    df = pd.DataFrame({"label_uid": [f"s:{i}" for i in range(n)], "label_type": "CurbRamp", "ai_result": "Agree",
                       "ai_confidence": 0.99, "ai_accuracy": 0.95, "h_n": 2, "h_agree": [2] * 920 + [0] * 80,
                       "h_dis": [0] * 920 + [2] * 80})
    res = cfp.calibrate(df, folds=1)
    c = res["classes"][("CurbRamp", "Agree")]
    assert (c["decision"], c["oof_gate_n"], c["oof_gate_precision"]) == ("held back", n, 0.92)
    assert max(res["maps"]["CurbRamp"]["correct"].values()) == im.HOLD_BACK_CAP


def test_a_label_served_exactly_092_counts_as_a_vote():
    # Mistake: "above 0.92" in the summary's vote and precision columns, where the API means "at least 0.92".
    right = np.r_[np.ones(920), np.zeros(80), np.ones(5000)].astype(int)
    df = pd.DataFrame({"label_uid": [f"s:{i}" for i in range(6000)], "label_type": "CurbRamp", "ai_result": "Agree",
                       "ai_confidence": [0.8] * 1000 + [0.99] * 5000, "ai_accuracy": 0.92, "h_n": 2,
                       "h_agree": 2 * right, "h_dis": 2 * (1 - right)})
    res = cfp.calibrate(df, folds=1)
    assert im.api_lookup(res["maps"]["CurbRamp"]["correct"], 0.8) == 0.92
    row = res["summary"].set_index(["label_type", "verdict"]).loc[("CurbRamp", "Agree")]
    assert row["decision"] == "clears"
    for col in ("old_votes", "new_votes", "old_gate_n", "new_gate_n", "shipped_gate_n"):
        assert row[col] == 6000, col
    for col in ("old_gate_precision", "new_gate_precision", "shipped_gate_precision"):
        assert row[col] == pytest.approx(5920 / 6000), col


def test_each_out_of_fold_value_comes_from_a_map_that_never_saw_the_label(tmp_path):
    # Mistake: folds mixed up, so a label is scored by a map fitted on itself and the check is too kind.
    path = tmp_path / "a.csv"
    _assessments().to_csv(path, index=False)
    res = cfp.calibrate(cfp.load_assessments(path), folds=5, seed=42)
    df = res["df"]
    g = df[(df.label_type == "CurbRamp") & (df.ai_result == "Agree") & df.labelled]
    assert res["classes"][("CurbRamp", "Agree")]["decision"] == "clears"      # so no cap hides the values
    assert set(g.fold) == set(range(5))
    for k in range(5):
        rest, held = g[g.fold != k], g[g.fold == k]
        fitted = im.curve_to_class_map(im.fit_isotonic(rest.ai_confidence, rest.correct))
        assert held.oof_accuracy.tolist() == [im.api_lookup(fitted, c) for c in held.ai_confidence]


def test_reliability_bins_say_which_bins_are_off():
    # Mistake: the pass/fail columns of the bin check inverted, or a thin bin counted as checked.
    df = _assessments(20_000)
    df["label_uid"], df["h_n"] = df.schema + ":" + df.label_id.astype(str), df.h_agree + df.h_dis
    bins = cfp.calibrate(df)["holdout_bins"]
    assert {True, False} <= set(bins["checked"])
    for r in bins.to_dict("records"):
        assert r["diff"] == pytest.approx(r["new_map"] - r["observed"])
        assert r["checked"] == (r["n"] >= 200)
        assert r["within_tol"] == (abs(r["diff"]) <= 0.01 if r["checked"] else None)
        assert r["within_1.96se"] == (abs(r["diff"]) <= 1.96 * r["se"])


def test_production_rows_are_cut_by_date_and_repeats_are_refused(tmp_path):
    # Mistake: calibrating the current model on an older model's assessments, or counting a label twice.
    path, raw = tmp_path / "a.csv", _assessments()
    raw.to_csv(path, index=False)
    kept = cfp.load_assessments(path, since="2026-02-01")
    assert set(kept.ai_date) == {"2026-02-01", "2026-02-02"} and len(kept) == (raw.ai_date >= "2026-02-01").sum()
    pd.concat([raw, raw.head(1)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="not unique"):
        cfp.load_assessments(path)


def test_the_check_of_the_old_map_finds_a_wrong_map():
    # Mistake: a check that passes whatever map the API serves. Values one rounding step away are "consistent" only.
    served = {"0.5": 0.4, "0.9": 0.93, "0.95": 0.97}
    maps = {"correct": served, "incorrect": {"0.5": 0.3, "0.9": 0.6, "0.95": 0.8}}
    rows = pd.DataFrame({"ai_result": ["Agree", "Agree", "Disagree", "Agree"],
                         "ai_confidence": [0.96, 0.95, 0.9, 0.6], "ai_accuracy": [0.97, 0.93, 0.6, 0.4]})
    assert cfp.check_old_map(rows, maps) == {"exact": 0.75, "consistent": 1.0}     # 0.95 may have been 0.94996
    df = _assessments().assign(ai_accuracy=lambda d: [
        im.api_lookup(maps["correct" if v == "Agree" else "incorrect"], c) for v, c in zip(d.ai_result, d.ai_confidence)])
    df["label_uid"], df["h_n"] = df.schema + ":" + df.label_id.astype(str), df.h_agree + df.h_dis
    assert cfp.calibrate(df, old_maps={"Obstacle": maps})["old_map_match"] == {"Obstacle": {"exact": 1, "consistent": 1}}
    df.loc[df.label_type == "CurbRamp", "ai_accuracy"] = 0.1          # another type's rows say nothing about this map
    assert cfp.calibrate(df, old_maps={"Obstacle": maps})["old_map_match"]["Obstacle"]["exact"] == 1
    shifted = {"0.5": 0.5, "0.9": 0.96, "0.95": 0.99}
    assert cfp.check_old_map(rows, {"correct": shifted, "incorrect": shifted}) == {"exact": 0.0, "consistent": 0.0}


# --- one city's precision -----------------------------------------------------------------------------------------------

def test_city_gate_reads_only_its_own_city_type_and_verdict():
    # Mistake: another city's, type's or verdict's votes deciding this city's threshold.
    def votes(city, label_type, verdict, right, wrong, served=0.95):
        return pd.DataFrame({"city": city, "label_type": label_type, "ai_result": verdict, "labelled": True,
                             "ai_accuracy": served, "correct": [1] * right + [0] * wrong})
    good = votes("a", "T", "Agree", 200, 0, served=0.92)                      # exactly at the gate counts
    bad = [votes("b", "T", "Agree", 0, 200), votes("a", "U", "Agree", 0, 200), votes("a", "T", "Disagree", 0, 200)]
    assert pc.city_gate(pd.concat([good, *bad], ignore_index=True), "a", "T") == (0.92, 1.0)
    unlabelled = votes("a", "T", "Agree", 0, 200).assign(labelled=False)
    assert pc.city_gate(pd.concat([good, unlabelled], ignore_index=True), "a", "T") == (0.92, 1.0)
    assert pc.city_gate(good, "zzz", "T") == (None, 0.0)
