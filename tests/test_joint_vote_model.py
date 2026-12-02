"""Tests for analysis/joint_vote_model.py: the EM on synthetic data where the truth is known, the expert-vote
exclusion, the nested cross-validation, the paired statistics, the rule, and the binding of the committed doc to its
JSON. Synthetic data only; no network, no ``~/Data``."""
import doctest
import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest

from analysis import joint_vote_model as jv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "docs", "joint-vote-model-2026-11.md")
JSON = os.path.join(ROOT, "docs", "joint-vote-model-2026-11", "results.json")


def test_doctests():
    assert doctest.testmod(jv).failed == 0


def _fit(d, kappa, **kw):
    return jv.fit_ds(d["label"], d["validator"], d["agree"], d["n_labels"], d["n_validators"], d["group"],
                     int(d["group"].max()) + 1, kappa, **kw)


def _majority_acc(d):
    a = np.bincount(d["label"], d["agree"], d["n_labels"])
    n = np.bincount(d["label"], minlength=d["n_labels"])
    decided = 2 * a != n
    return ((2 * a > n) == d["truth"])[decided].mean(), decided


# ---------------------------------------------------------------------------------------------------------------------
# The EM against a known truth
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_em_beats_majority_on_the_labels_majority_decides(seed):
    d = jv.synthetic(n_labels=4000, n_validators=80, votes_per_label=(2, 5), seed=seed)
    f = _fit(d, kappa=5)
    acc_maj, decided = _majority_acc(d)
    acc_ds = ((f["q"] > 0.5) == d["truth"])[decided].mean()
    assert f["converged"]
    assert acc_ds > acc_maj + 0.003  # measured +0.4 to +1.8 points over these seeds


def test_two_lax_agrees_lose_to_one_careful_disagree():
    """The asymmetric case the model exists for: a 2-1 Agree majority made of validators who agree with everything,
    against one careful Disagree, is called incorrect (the likelihood ratio is about 1.29^2 x 0.12 = 0.2)."""
    d = jv.synthetic(n_labels=20000, n_validators=40, votes_per_label=(3, 6), seed=8)
    base_n = d["n_labels"]
    lax = np.flatnonzero(np.arange(40) % 3 == 0)
    careful = np.flatnonzero(np.arange(40) % 3 != 0)
    lab = np.r_[d["label"], base_n, base_n, base_n]
    val = np.r_[d["validator"], lax[0], lax[1], careful[0]]
    agree = np.r_[d["agree"], 1, 1, 0]
    f = jv.fit_ds(lab, val, agree, base_n + 1, 40, np.zeros(base_n + 1, int), 1, 5)
    assert f["q"][-1] < 0.5
    # three careful validators 2-1 the same way stay correct
    val2 = np.r_[d["validator"], careful[1], careful[2], careful[0]]
    g = jv.fit_ds(lab, val2, agree, base_n + 1, 40, np.zeros(base_n + 1, int), 1, 5)
    assert g["q"][-1] > 0.5


def test_em_recovers_the_validator_rates():
    d = jv.synthetic(n_labels=20000, n_validators=40, votes_per_label=(3, 6), seed=3)
    f = _fit(d, kappa=2)
    busy = f["n_votes"] >= 500
    assert busy.sum() >= 10
    assert np.abs(f["s"][busy] - d["s"][busy]).max() < 0.06
    assert np.abs(f["p"][busy] - d["p"][busy]).max() < 0.08
    # the lax validators are found as lax: high sensitivity, low specificity
    lax = (np.arange(40) % 3 == 0) & busy
    assert (f["p"][lax] < 0.45).all() and (f["p"][busy & ~lax] > 0.7).all()


def test_class_prior_is_recovered_per_group():
    rng = np.random.default_rng(4)
    d = jv.synthetic(n_labels=6000, n_validators=60, votes_per_label=(3, 5), seed=4)
    # make group 1 mostly incorrect by flipping its truth and regenerating the votes
    group = (np.arange(d["n_labels"]) >= 3000).astype(int)
    truth = np.where(group == 1, rng.random(d["n_labels"]) < 0.3, d["truth"])
    pa = np.where(truth[d["label"]], d["s"][d["validator"]], 1 - d["p"][d["validator"]])
    agree = (rng.random(len(pa)) < pa).astype(int)
    f = jv.fit_ds(d["label"], d["validator"], agree, d["n_labels"], d["n_validators"], group, 2, 5)
    assert abs(f["pi"][0] - truth[group == 0].mean()) < 0.05
    assert abs(f["pi"][1] - truth[group == 1].mean()) < 0.05


def test_large_kappa_shrinks_every_validator_to_the_population():
    d = jv.synthetic(n_labels=3000, n_validators=50, seed=5)
    f = _fit(d, kappa=1e7)
    assert np.ptp(f["s"]) < 1e-3 and np.ptp(f["p"]) < 1e-3
    assert abs(f["s"][0] - f["mu_s"]) < 1e-3


def test_unvoted_label_keeps_its_prior_and_labeler_arm_runs():
    d = jv.synthetic(n_labels=500, n_validators=20, seed=6)
    n = d["n_labels"] + 1  # one extra label with no vote
    group = np.zeros(n, int)
    f = jv.fit_ds(d["label"], d["validator"], d["agree"], n, d["n_validators"], group, 1, 5)
    assert f["q"][-1] == pytest.approx(f["prior"][-1])
    labeler = np.r_[np.arange(d["n_labels"]) % 7, -1]
    g = jv.fit_ds(d["label"], d["validator"], d["agree"], n, d["n_validators"], group, 1, 5, labeler=labeler,
                  n_labelers=7)
    assert g["converged"] and np.isfinite(g["q"]).all()


def test_unconverged_fit_warns():
    d = jv.synthetic(n_labels=800, n_validators=30, seed=7)
    with pytest.warns(RuntimeWarning, match="not converged"):
        f = _fit(d, 3, max_iter=2)
    assert not f["converged"] and f["iters"] == 2


def test_converged_fit_does_not_warn():
    d = jv.synthetic(n_labels=800, n_validators=30, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert _fit(d, 3)["converged"]


def test_labeler_arm_with_no_labeler_is_the_votes_arm():
    """Every label's labeler left out (an expert, say) with ``n_labelers`` 0: the labels keep their deployment
    priors instead of indexing an empty array."""
    d = jv.synthetic(n_labels=600, n_validators=20, seed=6)
    f = _fit(d, 5)
    g = _fit(d, 5, labeler=np.full(d["n_labels"], -1), n_labelers=0)
    assert np.array_equal(f["q"], g["q"])
    with pytest.raises(ValueError, match="n_labelers is 0"):
        _fit(d, 5, labeler=np.zeros(d["n_labels"], int), n_labelers=0)


def test_deterministic():
    d = jv.synthetic(n_labels=800, n_validators=30, seed=7)
    assert np.array_equal(_fit(d, 3)["q"], _fit(d, 3)["q"])


# ---------------------------------------------------------------------------------------------------------------------
# Votes and leakage
# ---------------------------------------------------------------------------------------------------------------------

def _validations(*votes):
    return json.dumps([{"user_id": u, "validation": v, "validator_type": t} for u, v, t in votes])


def test_read_snapshot_drops_ai_expert_unsure_votes(tmp_path):
    rows = [
        {"label_id": "1", "user_id": "lab1", "label_type": "CurbRamp",
         "validations": _validations(("x", "Disagree", "AI"), ("e1", "Agree", "Human"), ("u1", "Agree", "Human"),
                                     ("u2", "Unsure", "Human"), ("u3", "Disagree", "Human"))},
        {"label_id": "2", "user_id": "e2", "label_type": "CurbRamp",
         "validations": _validations(("e2", "Disagree", "Human"), ("u1", "Disagree", "Human"))},
        {"label_id": "3", "user_id": "lab1", "label_type": "Signal", "validations": "[]"},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "city-a.csv", index=False)
    labels, votes, counts = jv.read_snapshot(str(tmp_path), ["city-a"], ("CurbRamp",), {"e1", "e2"})
    assert labels.label_uid.tolist() == ["city-a:1", "city-a:2"]
    assert labels.a.tolist() == [1, 0] and labels.d.tolist() == [1, 1]
    assert labels.labeler.tolist() == ["lab1", ""]  # an expert labeler gets no labeler parameter
    assert not votes.user_id.isin(["e1", "e2", "x"]).any()
    assert counts == {"ai": 1, "expert": 2, "unsure": 1, "duplicate": 0, "human_ad": 3}


def test_read_snapshot_refuses_duplicate_label_uid(tmp_path):
    rows = [{"label_id": "1", "user_id": "a", "label_type": "CurbRamp", "validations": "[]"}] * 2
    pd.DataFrame(rows).to_csv(tmp_path / "c.csv", index=False)
    with pytest.raises(ValueError, match="not unique"):
        jv.read_snapshot(str(tmp_path), ["c"], ("CurbRamp",), set())


def test_score_refuses_without_experts(monkeypatch, tmp_path):
    monkeypatch.delenv("EXPERTS", raising=False)
    with pytest.raises(SystemExit, match="EXPERTS"):
        jv.main(["score", "--out-dir", str(tmp_path / "out"), "--gold", "missing.csv"])


def test_snapshot_written_after_rating_is_refused(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("x\n")
    with pytest.raises(ValueError, match="first rating day"):
        jv.snapshot_files_ok(str(tmp_path), ["c"], rated_after="2000-01-01")
    jv.snapshot_files_ok(str(tmp_path), ["c"], rated_after="2999-01-01")


# ---------------------------------------------------------------------------------------------------------------------
# Selection and statistics
# ---------------------------------------------------------------------------------------------------------------------

def test_nested_cv_never_scores_a_fold_with_its_own_choice():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 100)
    fold = np.arange(100) % 5
    # kappa 1 is perfect on fold 0 only and useless elsewhere; kappa 10 is mediocre everywhere
    q1 = np.where(fold == 0, y, 1 - y).astype(float)
    q10 = np.where(y == 1, 0.6, 0.4)
    q, chosen = jv.nested_cv({1.0: q1, 10.0: q10}, y, fold, np.ones(100, bool), (1.0, 10.0))
    assert chosen[0] == 10.0  # fold 0's own items, where kappa 1 shines, are not used to choose for fold 0
    assert np.allclose(q[fold == 0], q10[fold == 0])


def test_paired_boot_cluster_interval_is_wider_for_clustered_differences():
    d_a = np.repeat([1, 0, 1, 1, 0, 1, 1, 1, 0, 1], 10)
    d_b = np.zeros(100)
    groups = np.repeat(np.arange(10), 10)
    _, lo, hi = jv.paired_boot(d_a, d_b, None, 2000, 0)
    _, clo, chi = jv.paired_boot(d_a, d_b, groups, 2000, 0)
    assert (chi - clo) > (hi - lo)


@pytest.mark.parametrize("clustered", [False, True])
def test_nested_boot_with_one_kappa_is_the_plain_paired_bootstrap(clustered):
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60)
    q = np.clip(y + rng.normal(0, 0.45, 60), 0.01, 0.99)
    ref = rng.random(60) < 0.6
    groups = np.repeat(np.arange(20), 3) if clustered else None
    iv = jv.nested_boot({5.0: q}, y, np.arange(60) % 5, np.ones(60, bool), ref, {"all": np.ones(60, bool)},
                        groups, (5.0,), 500, 3)
    _, lo, hi = jv.paired_boot((q > 0.5) == (y == 1), ref, groups, 500, 3)
    assert iv["all"] == pytest.approx((lo, hi))


def test_nested_boot_widens_when_the_choice_is_unstable():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    fold = np.arange(200) % 5
    good = np.where(y == 1, 0.7, 0.3)
    noisy = np.clip(np.where(y == 1, 0.7, 0.3) + rng.normal(0, 0.5, 200), 0.01, 0.99)
    ref = np.zeros(200)
    one = jv.nested_boot({1.0: good}, y, fold, np.ones(200, bool), ref, {"a": np.ones(200, bool)}, None, (1.0,), 500)
    two = jv.nested_boot({1.0: good, 2.0: noisy}, y, fold, np.ones(200, bool), ref, {"a": np.ones(200, bool)}, None,
                         (1.0, 2.0), 500)
    assert two["a"][1] - two["a"][0] >= one["a"][1] - one["a"][0] - 1e-12


def test_score_end_to_end_on_synthetic_gold():
    d = jv.synthetic(n_labels=1500, n_validators=40, votes_per_label=(2, 5), seed=9)
    uids = [f"city-a:{i}" for i in range(d["n_labels"])]
    a = np.bincount(d["label"], d["agree"], d["n_labels"]).astype(int)
    n = np.bincount(d["label"], minlength=d["n_labels"])
    labels = pd.DataFrame({"label_uid": uids, "city": "city-a", "label_type": "CurbRamp",
                           "labeler": [f"l{i % 9}" for i in range(d["n_labels"])], "a": a, "d": n - a})
    votes = pd.DataFrame({"label_uid": np.array(uids)[d["label"]], "user_id": [f"u{v}" for v in d["validator"]],
                          "agree": d["agree"]})
    rng = np.random.default_rng(0)
    pick = rng.choice(d["n_labels"], 300, replace=False)
    gold = pd.DataFrame({"label_uid": np.array(uids)[pick], "decided": True, "expert_source": "r1",
                         "expert": np.where(d["truth"][pick], "correct", "incorrect"),
                         "ai_vote": np.where(np.arange(300) % 4 == 0, "Agree", "Disagree"),
                         "pano_id": [f"p{i // 2}" for i in range(300)], "round": np.where(np.arange(300) < 150, "1", "2"),
                         "label_type": "CurbRamp", "severity": "2", "tags": "[]", "stratum": "x"})
    pool = pd.DataFrame({"schema": "sidewalk_a", "label_id": [str(i) for i in range(d["n_labels"])],
                         "label_type": "CurbRamp", "ai_vote": "Disagree"})
    j, g = jv.score(gold, labels, votes, pool, {"sidewalk_a": "city-a"}, None, (1.0, 5.0, 50.0), n_boot=200)
    p = j["arms"]["votes"]["primary"]
    assert p["n"] == j["counts"]["primary"] > 0
    assert p["lo"] <= p["diff"] <= p["hi"] and p["cluster_lo"] <= p["diff"] <= p["cluster_hi"]
    assert set(j["arms"]["votes"]["chosen_kappa"]) == {str(k) for k in range(jv.N_FOLDS)}
    assert j["arms"]["votes"]["coverage"]["n_in_snapshot"] == d["n_labels"]
    text = jv.ts.dumps(j)
    assert "u1" not in text and "city-a:" not in text
    jv.render_blocks({**j, "snapshot": {"ai": 0, "expert": 0, "unsure": 0, "duplicate": 0, "human_ad": len(votes),
                                        "n_deployments": 1, "n_labels": len(labels), "n_labels_voted": len(labels)},
                      "provenance": {k: "x" for k in ("gold_sha256", "snapshot_sha256", "pool_sha256",
                                                       "verdicts_sha256", "posteriors_sha256", "git_commit", "python",
                                                       "pandas", "numpy", "cities_read_at")}
                      | {"gold_matches_pin": False, "n_snapshot_files": 1, "n_experts": 2, "n_public": 1}})


def test_slice_rows_order_tags_by_label_count():
    """A label with k tags counts once per tag, so tag ``a`` (one label with three tags) ranks below ``d`` (two
    labels); passing already-exploded rows to ``slice_names`` would weigh the first label k^2 = 9 times."""
    g = pd.DataFrame({"label_type": "CurbRamp", "severity": "1",
                      "tags": ['["a","b","c"]', '["d"]', '["d"]', "[]"]})
    rows = jv.slice_rows(g, np.ones(4, bool), np.ones(4, bool), min_n=1)["tag"]
    assert [(r["slice"], r["n"]) for r in rows] == [("d", 2), ("a", 1), ("b", 1), ("c", 1), ("(none)", 1)]


def _coverage_inputs():
    labels = pd.DataFrame({"label_uid": [f"city-a:{i}" for i in range(6)], "a": [3, 1, 1, 0, 0, 0],
                           "d": [0, 1, 0, 0, 0, 0]})
    pool = pd.DataFrame({"schema": "sidewalk_a", "label_id": [str(i) for i in range(6)], "label_type": "CurbRamp",
                         "ai_vote": "Disagree"})
    q = np.array([0.99, 0.5, 0.95, 0.9, 0.85, 0.6])
    return pool, labels, labels.label_uid.to_numpy(), q


def test_coverage_counts_zero_vote_labels_at_0_8():
    pool, labels, uids, q = _coverage_inputs()
    c = jv.coverage(pool, labels, uids, q, {"sidewalk_a": "city-a"})
    r = c["rows"][0]
    assert (r["majority2"], r["ties"], r["one_vote"], r["no_vote"]) == (1, 1, 1, 3)
    assert (r["model_at"]["0.8"], r["one_vote_at_0.8"], r["ties_at_0.8"], r["no_vote_at_0.8"]) == (4, 1, 0, 2)
    # the four strata partition the pool, and so do their counts at 0.8
    assert r["majority2"] + r["ties"] + r["one_vote"] + r["no_vote"] == r["n"]


def test_render_coverage_shows_the_no_vote_column_only_when_present():
    pool, labels, uids, q = _coverage_inputs()
    cv = {"kappa": 5.0, **jv.coverage(pool, labels, uids, q, {"sidewalk_a": "city-a"})}
    j = {"arms": {arm: {"coverage": cv} for arm in jv.ARMS}}
    assert "no vote / model >= 0.8" in jv.render_coverage(j)
    assert "| 3 / 2 |" in jv.render_coverage(j)
    old = {**cv, "rows": [{k: v for k, v in r.items() if k != "no_vote_at_0.8"} for r in cv["rows"]]}
    text = jv.render_coverage({"arms": {arm: {"coverage": old} for arm in jv.ARMS}})
    assert "no vote" not in text
    assert all(line.count("|") == 10 for line in text.splitlines() if line.startswith("|"))


def test_rule():
    good = {"diff": 0.05, "lo": 0.01, "hi": 0.09, "cluster_lo": 0.005, "cluster_hi": 0.1}
    assert jv.rule_met(good, {"diff": 0.0})["met"]
    assert not jv.rule_met({**good, "diff": 0.039}, {"diff": 0.0})["met"]
    assert not jv.rule_met({**good, "cluster_lo": -0.001}, {"diff": 0.0})["met"]
    assert not jv.rule_met(good, {"diff": -0.003})["met"]


def test_gold_frame_populations():
    gold = pd.DataFrame({"label_uid": ["c:1", "c:2", "c:3", "c:4", "c:5"], "decided": [True] * 4 + [False],
                         "expert_source": ["r1", "r1", "r2", "r2_consensus", "r1"],
                         "expert": ["correct", "incorrect", "correct", "correct", ""],
                         "ai_vote": ["Disagree", "Disagree", "Agree", "Disagree", "Disagree"],
                         "pano_id": list("abcde"), "round": ["1", "1", "2", "2", "1"], "label_type": "CurbRamp"})
    labels = pd.DataFrame({"label_uid": ["c:1", "c:2", "c:3", "c:4"], "a": [2, 0, 3, 0], "d": [1, 1, 0, 2]})
    g = jv.gold_frame(gold, labels)
    assert g.label_uid.tolist() == ["c:1", "c:2", "c:3"]  # undecided and meeting verdicts left out
    assert g.primary.tolist() == [True, False, False]     # c:2 has one vote; c:3 is a decoy
    assert g.decisive.tolist() == [False, False, True]


# ---------------------------------------------------------------------------------------------------------------------
# The committed doc
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.exists(JSON), reason="results.json is written by the run")
def test_doc_matches_results_json():
    j = json.load(open(JSON))
    doc = open(DOC).read()
    assert jv.splice(doc, jv.render_blocks(j)) == doc
    text = open(JSON).read()
    for key in ('"label_uid"', '"user_id"', '"raters"', '"label_id"'):
        assert key not in text


@pytest.mark.skipif(not os.path.exists(JSON), reason="results.json is written by the run")
def test_report_fails_closed_without_cityparams(tmp_path, monkeypatch):
    """No cityparams.conf: the doc is not written (the whole privacy gate would otherwise be skipped)."""
    doc = tmp_path / "doc.md"
    doc.write_text(open(DOC).read().replace("| Count | Value |", "| Count | Stale |", 1))
    before = doc.read_text()
    monkeypatch.setattr(jv.ts, "city_lists", lambda: pytest.fail("the gate must refuse before the network"))
    with pytest.raises(SystemExit, match="privacy gate needs it"):
        jv.main(["report", "--json", JSON, "--doc", str(doc), "--cityparams", str(tmp_path / "missing.conf")])
    assert doc.read_text() == before


@pytest.mark.skipif(not os.path.exists(JSON), reason="results.json is written by the run")
def test_report_runs_the_privacy_gate(tmp_path, monkeypatch):
    conf = tmp_path / "cityparams.conf"
    conf.write_text('city-params {\n  db-schema {\n    hidden-xx = "sidewalk_hidden"\n  }\n'
                    '  landing-page-url {\n    prod {\n      hidden-xx = "https://hidden.example.edu"\n    }\n  }\n}\n')
    doc = tmp_path / "doc.md"
    doc.write_text(open(DOC).read() + "\nhidden-xx\n")
    monkeypatch.setattr(jv.ts, "city_lists", lambda: {"public": set(), "non_public_terms": set()})
    with pytest.raises(SystemExit, match="hidden-xx"):
        jv.main(["report", "--json", JSON, "--doc", str(doc), "--cityparams", str(conf)])
    doc.write_text(open(DOC).read())
    jv.main(["report", "--json", JSON, "--doc", str(doc), "--cityparams", str(conf)])
    assert doc.read_text() == open(DOC).read()


# ---------------------------------------------------------------------------------------------------------------------
# Post-merge review of #132 (2026-12-02): the selection and interval machinery, the guards in `score`
# ---------------------------------------------------------------------------------------------------------------------

def _two_type_inputs():
    """Two label types fitted separately, 300 gold AI Disagrees each (two items per panorama), and a pool."""
    lab, vot, gold = [], [], []
    for ti, t in enumerate(("CurbRamp", "Obstacle")):
        d = jv.synthetic(n_labels=1500, n_validators=40, votes_per_label=(2, 5), seed=9 + ti)
        uids = np.array([f"city-a:{ti * 10000 + i}" for i in range(d["n_labels"])])
        a = np.bincount(d["label"], d["agree"], d["n_labels"]).astype(int)
        n = np.bincount(d["label"], minlength=d["n_labels"])
        lab.append(pd.DataFrame({"label_uid": uids, "city": "city-a", "label_type": t,
                                 "labeler": [f"l{i % 9}" for i in range(d["n_labels"])], "a": a, "d": n - a}))
        vot.append(pd.DataFrame({"label_uid": uids[d["label"]], "user_id": [f"u{v}" for v in d["validator"]],
                                 "agree": d["agree"]}))
        pick = np.random.default_rng(ti).choice(d["n_labels"], 300, replace=False)
        gold.append(pd.DataFrame({"label_uid": uids[pick], "decided": True, "expert_source": "r1",
                                  "expert": np.where(d["truth"][pick], "correct", "incorrect"), "ai_vote": "Disagree",
                                  "pano_id": [f"p{ti}-{i // 2}" for i in range(300)],
                                  "round": np.where(np.arange(300) < 150, "1", "2"), "label_type": t,
                                  "severity": "2", "tags": "[]", "stratum": "x"}))
    labels, votes = pd.concat(lab, ignore_index=True), pd.concat(vot, ignore_index=True)
    gold = pd.concat(gold, ignore_index=True)
    pool = pd.DataFrame({"schema": "sidewalk_a", "label_id": labels.label_uid.str.split(":").str[1],
                         "label_type": labels.label_type, "ai_vote": "Disagree"})
    return gold, labels, votes, pool


def test_score_drops_a_gold_item_without_a_posterior():
    """Finding 1. A gold item whose gold ``label_type`` is not the snapshot's has no posterior in its type's fit. Left
    in, its NaN read as 0.5 in ``nested_cv`` but went raw into ``nested_boot``, where ``np.argmin`` over NaN sums
    picked the largest ``kappa`` in every resample: on da1e781 this data gives +1.3 pts with the interval [-4.6,
    +0.7]. It is now left out of every scored population, counted, and the arm results equal those with the item
    removed from the gold table. A second re-typed item has one vote, so ``majority2`` leaves it undecided: it must
    also stay out of the "undecided by majority2" set."""
    gold, labels, votes, pool = _two_type_inputs()
    one = gold.label_uid[1]                     # keep one vote on this item: majority2 leaves it undecided
    keep = votes.index[votes.label_uid == one][1:]
    votes = votes.drop(keep).reset_index(drop=True)
    first = votes[votes.label_uid == one].agree.iloc[0]
    labels.loc[labels.label_uid == one, ["a", "d"]] = [int(first), 1 - int(first)]
    retyped = gold.copy()
    retyped.loc[[0, 1], "label_type"] = "Obstacle"   # the snapshot has both as CurbRamps
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        j, g = jv.score(retyped, labels, votes, pool, {"sidewalk_a": "city-a"}, None, (1.0, 5.0, 50.0), n_boot=200)
    p = j["arms"]["votes"]["primary"]
    assert p["lo"] <= p["diff"] <= p["hi"] and p["cluster_lo"] <= p["diff"] <= p["cluster_hi"]
    assert any("no posterior" in str(w.message) for w in caught)
    assert j["counts"]["in_snapshot_no_posterior"] == 2
    dropped = g.label_uid.isin(gold.label_uid[:2])
    assert not g.loc[dropped, ["scored", "primary", "decisive"]].any(axis=None)
    assert g.loc[g.label_uid == one, "majority2"].item() == "" and g.loc[g.label_uid == one, "ai_disagree"].item()
    j_drop, _ = jv.score(gold.iloc[2:], labels, votes, pool, {"sidewalk_a": "city-a"}, None, (1.0, 5.0, 50.0),
                         n_boot=200)
    assert j["arms"]["votes"]["undecided_by_majority2"] == j_drop["arms"]["votes"]["undecided_by_majority2"]
    assert j["arms"] == j_drop["arms"]


def test_score_selects_on_the_primary_items_and_reports_the_nested_intervals(monkeypatch):
    """The primary and decisive rows carry ``nested_boot``'s intervals (selection redone per resample, on the primary
    items of the other folds), not ``contrast``'s plain ones, and ``nested_cv`` chooses on the primary items only.
    A quarter of the gold items are AI Agrees, outside the primary population."""
    gold, labels, votes, pool = _two_type_inputs()
    gold.loc[gold.index % 4 == 0, "ai_vote"] = "Agree"
    kappas = (1.0, 5.0, 50.0)
    seen = []
    real_cv = jv.nested_cv
    monkeypatch.setattr(jv, "nested_cv", lambda qk, y, fold, sel, ks: (seen.append(np.asarray(sel, bool).copy()),
                                                                         real_cv(qk, y, fold, sel, ks))[1])
    j, g = jv.score(gold, labels, votes, pool, {"sidewalk_a": "city-a"}, None, kappas, n_boot=200)
    assert len(seen) == len(jv.ARMS) and all(np.array_equal(s, g.primary.to_numpy()) for s in seen)
    assert 0 < g.primary.sum() < g.scored.sum()
    gs = g[g.scored].reset_index(drop=True)
    gp = g[g.primary].reset_index(drop=True)
    ref = (gs.majority2 == gs.expert).to_numpy()
    pops = {"primary": gs.primary.to_numpy(), "decisive": gs.decisive.to_numpy()}
    for arm in jv.ARMS:
        a = j["arms"][arm]
        qk = {k: gs[f"q_{arm}_k{k:g}"].to_numpy() for k in kappas}
        iv = jv.nested_boot(qk, gs.y, gs.fold, gs.primary, ref, pops, None, kappas, 200, 0)
        civ = jv.nested_boot(qk, gs.y, gs.fold, gs.primary, ref, pops, gs.pano_id, kappas, 200, 0)
        for row in ("primary", "decisive"):
            assert (a[row]["lo"], a[row]["hi"]) == iv[row]
            assert (a[row]["cluster_lo"], a[row]["cluster_hi"]) == civ[row]
        plain = jv.contrast((gp[f"v_{arm}"] == gp.expert).to_numpy(), (gp.majority2 == gp.expert).to_numpy(),
                            gp.pano_id, 200, 0)
        assert (plain["lo"], plain["hi"]) != iv["primary"]  # so the test tells the two apart


def test_fit_type_keys_a_validator_on_user_id_across_deployments():
    """One parameter pair per validator over every deployment of the type: ``u1`` votes in both cities."""
    labels = pd.DataFrame({"label_uid": ["c1:1", "c1:2", "c2:1", "c2:2"], "city": ["c1", "c1", "c2", "c2"],
                           "label_type": "CurbRamp", "labeler": "", "a": 0, "d": 0})
    votes = pd.DataFrame({"label_uid": ["c1:1", "c1:2", "c2:1", "c2:2", "c1:1", "c2:2"],
                          "user_id": ["u1", "u1", "u1", "u1", "u2", "u2"], "agree": [1, 0, 1, 0, 1, 0]})
    f, uids = jv.fit_type(labels, votes, "CurbRamp", 5.0, "votes")
    assert sorted(f["n_votes"].tolist()) == [2, 4]


@pytest.mark.parametrize("n_boot", [10, 0])
def test_nested_boot_refuses_a_nan_posterior(n_boot):
    """Also with ``n_boot`` 0, where it returns no interval: the NaN check comes first."""
    q = np.array([0.9, 0.1, np.nan, 0.8])
    with pytest.raises(ValueError, match="NaN"):
        jv.nested_boot({1.0: q, 2.0: q}, np.array([1, 0, 1, 1]), np.arange(4) % 2, np.ones(4, bool), np.zeros(4),
                       {"a": np.ones(4, bool)}, None, (1.0, 2.0), n_boot)


def test_counts_row_for_items_without_a_posterior():
    """Shown only when nonzero, on its own row after the AI-Disagree row (it is not a share of the AI Disagrees)."""
    c = {"gold_items": 10, "decided": 9, "decided_masked": 8, "in_snapshot": 7, "ai_disagree_in_snapshot": 6,
         "primary": 4, "n_panos_primary": 4, "primary_by_round": {"1": 2, "2": 2},
         "primary_by_type": {t: 0 for t in jv.LABEL_TYPES}, "decisive": 3}
    lines = jv.render_counts({"counts": {**c, "in_snapshot_no_posterior": 1}, "snapshot": _SNAP}).splitlines()
    row = [i for i, line in enumerate(lines) if "without a posterior" in line]
    ai = [i for i, line in enumerate(lines) if "of which AI Disagrees" in line]
    assert len(row) == 1 and row[0] == ai[0] + 1 and lines[row[0]].endswith("| 1 |")
    assert not lines[row[0]].startswith("| of which")
    for absent in ({**c, "in_snapshot_no_posterior": 0}, c):   # 0, and a results.json without the field
        assert "without a posterior" not in jv.render_counts({"counts": absent, "snapshot": _SNAP})


def _nested_boot_reference(q_by_kappa, y, fold, select, ok_ref, mask, groups, kappas, n_boot, seed):
    """The pre-registered nested bootstrap written out one resample at a time: per resample and outer fold, the
    ``kappa`` with the least weighted squared error on the *other* folds' selection items (ties to the larger), then
    the weighted mean of (verdict right - reference right) over ``mask``; a verdict at exactly 0.5 is never right."""
    w = jv._resample_weights(len(y), groups, n_boot, np.random.default_rng(seed)).astype(float)
    truth = np.where(y == 1, "correct", "incorrect")
    vals = []
    for b in range(n_boot):
        right = np.zeros(len(y))
        for f in sorted(set(fold.tolist())):
            inner = (fold != f) & select
            sse = [float(np.sum(w[b, inner] * (q_by_kappa[k][inner] - y[inner]) ** 2)) for k in kappas]
            best = max(k for k, s in zip(kappas, sse) if s == min(sse))
            right[fold == f] = jv.verdict(q_by_kappa[best][fold == f]) == truth[fold == f]
        if w[b, mask].sum() > 0:
            vals.append(np.sum(w[b, mask] * (right[mask] - ok_ref[mask])) / w[b, mask].sum())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


@pytest.mark.parametrize("clustered", [False, True])
def test_nested_boot_matches_the_written_out_procedure(clustered):
    """Pins the selection inside every resample (not the point estimate's choice, not the fold's own items) and the
    0.5 rule, against a loop that does the procedure literally. The ``kappa`` choice here is unstable across
    resamples, so a fixed choice gives another interval."""
    rng = np.random.default_rng(11)
    n = 150
    y = rng.integers(0, 2, n)
    fold = np.arange(n) % 5
    kappas = (1.0, 5.0, 50.0)
    qk = {1.0: np.clip(np.where(y == 1, 0.65, 0.35) + rng.normal(0, 0.35, n), 0.01, 0.99),
          5.0: np.clip(np.where(y == 1, 0.6, 0.4) + rng.normal(0, 0.3, n), 0.01, 0.99),
          50.0: np.clip(np.where(y == 1, 0.55, 0.45) + rng.normal(0, 0.2, n), 0.01, 0.99)}
    # a verdict of exactly 0.5 on incorrect items: never right, under any kappa
    for k in kappas:
        qk[k][(y == 0) & (np.arange(n) % 7 == 0)] = 0.5
    select = np.arange(n) % 3 != 0
    ref = (rng.random(n) < 0.6).astype(float)
    pops = {"sel": select, "all": np.ones(n, bool)}
    groups = np.arange(n) // 3 if clustered else None
    got = jv.nested_boot(qk, y, fold, select, ref, pops, groups, kappas, 300, 4)
    for name, mask in pops.items():
        assert got[name] == pytest.approx(_nested_boot_reference(qk, y, fold, select, ref, mask, groups, kappas, 300,
                                                                 4))
    # the choice really varies: fixed at any one kappa, the interval is another one
    for k in kappas:
        fixed = jv.nested_boot({k: qk[k]}, y, fold, select, ref, pops, groups, (k,), 300, 4)
        assert fixed["sel"] != pytest.approx(got["sel"])


def _tie_inputs():
    """Two folds. On fold 1 both kappas give 0.75 to correct items (exact squared error 0.0625, so the summed errors
    tie exactly in every resample); on fold 0 only the larger kappa is right."""
    y = np.ones(20, int)
    fold = np.r_[np.zeros(10, int), np.ones(10, int)]
    small = np.r_[np.full(10, 0.25), np.full(10, 0.75)]
    large = np.full(20, 0.75)
    return {1.0: small, 10.0: large}, y, fold


def test_ties_go_to_the_larger_kappa():
    qk, y, fold = _tie_inputs()
    q, chosen = jv.nested_cv(qk, y, fold, np.ones(20, bool), (1.0, 10.0))
    assert chosen[0] == 10.0 and np.allclose(q, 0.75)
    iv = jv.nested_boot(qk, y, fold, np.ones(20, bool), np.zeros(20), {"a": np.ones(20, bool)}, None, (1.0, 10.0), 200)
    assert iv["a"] == (1.0, 1.0)


def test_nested_cv_chooses_on_the_selection_items_only():
    """Items outside ``in_select`` (every other one) strongly favour kappa 1; the selection items favour kappa 10."""
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 90)
    fold = np.arange(90) % 3
    sel = np.arange(90) % 2 == 0
    good, bad = np.where(y == 1, 0.9, 0.1), np.where(y == 1, 0.1, 0.9)
    q1 = np.where(sel, bad, good)
    q10 = np.where(sel, np.where(y == 1, 0.6, 0.4), bad)
    _, chosen = jv.nested_cv({1.0: q1, 10.0: q10}, y, fold, sel, (1.0, 10.0))
    assert set(chosen.values()) == {10.0}


def test_verdict_at_exactly_one_half_is_no_verdict():
    assert jv.verdict(np.array([0.5, 0.5000001, 0.4999999])).tolist() == ["", "correct", "incorrect"]


def test_rule_needs_the_label_level_interval_too():
    good = {"diff": 0.05, "lo": 0.01, "hi": 0.09, "cluster_lo": 0.005, "cluster_hi": 0.1}
    r = jv.rule_met({**good, "lo": -0.001}, {"diff": 0.0})
    assert not r["met"] and not r["parts"]["label_interval_excludes_0"] and r["parts"]["cluster_interval_excludes_0"]


def test_brier_contrast_is_a_minus_b():
    y = np.array([1, 0, 1, 0])
    c = jv.brier_contrast(np.array([0.9, 0.1, 0.9, 0.1]), np.array([0.5, 0.5, 0.5, 0.5]), y, list("abcd"), n_boot=0)
    assert c["a"] == pytest.approx(0.01) and c["b"] == pytest.approx(0.25)
    assert c["diff"] == pytest.approx(-0.24)  # negative: A is closer to the expert


def test_gold_frame_folds_by_panorama_and_soft_target():
    gold = pd.DataFrame({"label_uid": [f"c:{i}" for i in range(12)], "decided": True, "expert_source": "r1",
                         "expert": "correct", "ai_vote": "Disagree", "pano_id": ["pa"] * 6 + ["pb"] * 6,
                         "round": "1", "label_type": "CurbRamp"})
    labels = pd.DataFrame({"label_uid": gold.label_uid, "a": [3, 0, 2, 1, 0, 5] * 2, "d": [0, 2, 1, 1, 0, 1] * 2})
    g = jv.gold_frame(gold, labels)
    assert g.fold.tolist() == [jv.fold_of("pa")] * 6 + [jv.fold_of("pb")] * 6  # a panorama's items share a fold
    assert g.soft.tolist() == pytest.approx([(a + 1) / (a + d + 2) for a, d in zip(labels.a, labels.d)])


def test_labeler_prior_reaches_the_labels():
    """Arm ``labeler``: an unvoted label takes its labeler's precision, not the deployment prior. Labeler 0's voted
    labels are mostly correct, labeler 1's mostly incorrect."""
    d = jv.synthetic(n_labels=3000, n_validators=40, votes_per_label=(3, 5), seed=12)
    n = d["n_labels"] + 2                       # two unvoted labels, one per labeler
    labeler = np.r_[np.where(d["truth"], 0, 1), 0, 1]
    group = np.zeros(n, int)
    f = jv.fit_ds(d["label"], d["validator"], d["agree"], n, 40, group, 1, 5)
    g = jv.fit_ds(d["label"], d["validator"], d["agree"], n, 40, group, 1, 5, labeler=labeler, n_labelers=2)
    assert f["q"][-2] == pytest.approx(f["q"][-1]) == pytest.approx(f["pi"][0])  # votes arm: the deployment prior
    assert g["q"][-2] > 0.9 and g["q"][-1] < 0.1
    assert g["q"][-2] == pytest.approx(g["prior"][-2]) and g["q"][-1] == pytest.approx(g["prior"][-1])


def test_unvoted_label_takes_its_own_deployments_prior():
    """The class prior is per deployment and shrunk towards the type's rate with ``DEPLOY_PRIOR_STRENGTH``
    pseudo-labels, and an unvoted label gets its own deployment's value, not the type's mean."""
    rng = np.random.default_rng(13)
    d = jv.synthetic(n_labels=4000, n_validators=60, votes_per_label=(3, 5), seed=13)
    grp = (np.arange(d["n_labels"]) >= 2000).astype(int)
    truth = np.where(grp == 1, rng.random(d["n_labels"]) < 0.2, d["truth"])
    pa = np.where(truth[d["label"]], d["s"][d["validator"]], 1 - d["p"][d["validator"]])
    agree = (rng.random(len(pa)) < pa).astype(int)
    # one extra voted label in a third, tiny deployment, and an unvoted label in each deployment
    lab = np.r_[d["label"], d["n_labels"]]
    val = np.r_[d["validator"], 0]
    agr = np.r_[agree, 1]
    n = d["n_labels"] + 4
    group = np.r_[grp, 2, 0, 1, 2]
    f = jv.fit_ds(lab, val, agr, n, 60, group, 3, 5)
    assert f["q"][-3] == pytest.approx(f["pi"][0]) and f["q"][-2] == pytest.approx(f["pi"][1])
    assert f["pi"][0] - f["pi"][1] > 0.3
    voted = np.bincount(lab, minlength=n) > 0
    m = f["q"][voted].mean()
    q2 = f["q"][d["n_labels"]]
    assert f["pi"][2] == pytest.approx((q2 + jv.DEPLOY_PRIOR_STRENGTH * m) / (1 + jv.DEPLOY_PRIOR_STRENGTH), abs=1e-5)


def test_fit_refuses_a_label_switched_solution():
    """Votes that carry no information (every vote Agree) give mu_s + mu_p = 1, which ``fit_ds`` refuses."""
    lab = np.repeat(np.arange(50), 3)
    val = np.tile(np.arange(3), 50)
    with pytest.raises(ValueError, match="label-switched"):
        jv.fit_ds(lab, val, np.ones(150, int), 50, 3, np.zeros(50, int), 1, 5)


def test_coverage_counts_reversals_and_only_ai_disagrees():
    labels = pd.DataFrame({"label_uid": [f"city-a:{i}" for i in range(5)], "a": [3, 0, 3, 2, 3],
                           "d": [0, 3, 0, 0, 0]})
    pool = pd.DataFrame({"schema": "sidewalk_a", "label_id": [str(i) for i in range(5)], "label_type": "CurbRamp",
                         "ai_vote": ["Disagree"] * 4 + ["Agree"]})
    q = np.array([0.1, 0.05, 0.9, 0.5, 0.2])  # 0 reverses a correct majority; 3 is no verdict; 4 is an AI Agree
    c = jv.coverage(pool, labels, labels.label_uid.to_numpy(), q, {"sidewalk_a": "city-a"})
    r = c["rows"][0]
    assert c["n_pool_ai_disagree"] == 4 and r["n"] == 4
    assert r["majority2"] == 4 and r["reverses_majority2"] == 1


def test_scoreboard_check_does_not_count_a_missing_verdict_row():
    """Finding 6. An item absent from verdicts.csv is neither decided by the pool's majority2 nor a tally
    difference (on da1e781 its NaN counted as decided, ``NaN != ""``)."""
    gold, labels, votes, pool = _two_type_inputs()
    gold = gold[gold.label_type == "CurbRamp"]
    labels = labels[labels.label_type == "CurbRamp"]
    j0, g = jv.score(gold, labels, votes, pool, {"sidewalk_a": "city-a"}, None, (5.0,), n_boot=0)
    gp = g[g.primary]
    m2 = jv.dg.prior_class(gp.s_a.to_numpy(), gp.s_d.to_numpy(), "majority2")
    sbv = pd.DataFrame({"label_uid": gp.label_uid, "rule_majority2": m2, "h_agree": gp.s_a.astype(str),
                        "h_dis": gp.s_d.astype(str)}).iloc[1:]  # the first primary item is missing
    j, _ = jv.score(gold, labels, votes, pool, {"sidewalk_a": "city-a"}, sbv, (5.0,), n_boot=0)
    sc = j["scoreboard_check"]
    assert sc["pool_majority2"]["n"] == len(gp) - 1
    assert sc["tallies_differ"] == 0 and sc["not_in_verdicts"] == 1 and sc["n"] == len(gp)
    assert "1 not in verdicts.csv" in jv.render_counts({**j, "snapshot": _SNAP})


def test_read_snapshot_asserts_no_expert_vote_reaches_the_fit(tmp_path, monkeypatch):
    """The assert behind ``parse_votes``: if the parser ever let an expert's vote through, the read stops."""
    pd.DataFrame([{"label_id": "1", "user_id": "lab1", "label_type": "CurbRamp",
                   "validations": _validations(("e1", "Agree", "Human"), ("u1", "Agree", "Human"))}]
                 ).to_csv(tmp_path / "c.csv", index=False)
    real = jv.parse_votes
    monkeypatch.setattr(jv, "parse_votes", lambda vj, experts: real(vj, set()))
    with pytest.raises(AssertionError, match="expert vote reached the fit"):
        jv.read_snapshot(str(tmp_path), ["c"], ("CurbRamp",), {"e1"})


_SNAP = {"ai": 0, "expert": 0, "unsure": 0, "duplicate": 0, "human_ad": 1, "n_deployments": 1, "n_labels": 1,
         "n_labels_voted": 1}


# ---------------------------------------------------------------------------------------------------------------------
# `score` end to end, on files
# ---------------------------------------------------------------------------------------------------------------------

_CONF = ('city-params {\n  db-schema {\n    city-a = "sidewalk_a"\n    hidden-xx = "sidewalk_hidden"\n  }\n'
         '  landing-page-url {\n    prod {\n      city-a = "https://a.example.edu"\n'
         '      hidden-xx = "https://hidden.example.edu"\n    }\n  }\n}\n')


@pytest.fixture
def score_files(tmp_path, monkeypatch):
    """A synthetic deployment on disk, the way ``score`` reads it: rawLabels written before the first rating day,
    a gold table, a pool, a cityparams.conf with one non-public deployment, and the live city list stubbed."""
    d = jv.synthetic(n_labels=600, n_validators=25, votes_per_label=(2, 4), seed=21)
    raw = tmp_path / "rawlabels"
    raw.mkdir()
    rows = []
    for i in range(d["n_labels"]):
        sel = d["label"] == i
        vs = [(f"u{v}", "Agree" if a else "Disagree", "Human") for v, a in zip(d["validator"][sel], d["agree"][sel])]
        if i % 5 == 0:
            vs.append(("expert-one-id", "Agree", "Human"))  # an expert's vote: never in the fit
        rows.append({"label_id": str(i), "user_id": f"l{i % 7}", "label_type": "CurbRamp",
                     "validations": _validations(*vs)})
    pd.DataFrame(rows).to_csv(raw / "city-a.csv", index=False)
    old = pd.Timestamp("2026-10-18", tz="UTC").timestamp()
    os.utime(raw / "city-a.csv", (old, old))
    pick = np.random.default_rng(1).choice(d["n_labels"], 120, replace=False)
    pd.DataFrame({"label_uid": [f"city-a:{i}" for i in pick], "city_id": "city-a", "schema": "sidewalk_a",
                  "decided": "True", "expert_source": "r1",
                  "expert": np.where(d["truth"][pick], "correct", "incorrect"), "ai_vote": "Disagree",
                  "pano_id": [f"p{k // 2}" for k in range(120)], "round": np.where(np.arange(120) < 60, "1", "2"),
                  "label_type": "CurbRamp", "severity": "2", "tags": "[]", "stratum": "x"}
                 ).to_csv(tmp_path / "gold.csv", index=False)
    pd.DataFrame({"schema": "sidewalk_a", "label_id": [str(i) for i in range(d["n_labels"])],
                  "label_type": "CurbRamp", "ai_vote": "Disagree"}).to_csv(tmp_path / "pool.csv", index=False)
    (tmp_path / "cityparams.conf").write_text(_CONF)
    monkeypatch.setenv("EXPERTS", "x=expert-one-id,y=expert-two-id")
    monkeypatch.setattr(jv.ts, "city_lists", lambda: {"public": {"city-a"}, "non_public_terms": set(),
                                                      "read_at": "2026-12-02T00:00:00+00:00"})
    argv = ["score", "--rawlabels", str(raw), "--gold", str(tmp_path / "gold.csv"), "--pool",
            str(tmp_path / "pool.csv"), "--scoreboard-verdicts", "", "--cityparams", str(tmp_path / "cityparams.conf"),
            "--out-dir", str(tmp_path / "private"), "--out", str(tmp_path / "public"), "--n-boot", "20"]
    return tmp_path, argv


def _arg(argv, flag, value):
    argv = list(argv)
    argv[argv.index(flag) + 1] = value
    return argv


def test_cmd_score_runs_the_privacy_gate_with_the_conf(score_files, monkeypatch):
    tmp, argv = score_files
    seen = []
    real = jv.ts.privacy_gate
    monkeypatch.setattr(jv.ts, "privacy_gate", lambda text, lists, cities: (seen.append(cities), real(text, lists,
                                                                                                       cities)))
    jv.main(argv)
    assert seen and seen[0] == {"city-a": "sidewalk_a", "hidden-xx": "sidewalk_hidden"}  # the whole conf, not the gold
    j = json.load(open(tmp / "public" / "results.json"))
    assert j["provenance"]["snapshot_matches_pin"] is False
    assert "matches `SNAPSHOT_SHA256` in the module: NO" in jv.render_provenance(j)
    assert (tmp / "private" / "gold_posteriors.csv").exists()


def test_cmd_score_writes_nothing_when_the_gate_refuses(score_files, monkeypatch):
    tmp, argv = score_files

    def refuse(text, lists, cities):
        raise ValueError("private deployment named in the generated text: ['hidden-xx']")
    monkeypatch.setattr(jv.ts, "privacy_gate", refuse)
    with pytest.raises(SystemExit, match="refusing to write results.json: private deployment"):
        jv.main(argv)
    assert not (tmp / "public" / "results.json").exists()
    assert not (tmp / "private" / "results.json").exists()


def test_cmd_score_refuses_results_that_hold_an_expert_id(score_files, monkeypatch):
    tmp, argv = score_files
    real = jv.ts.dumps
    monkeypatch.setattr(jv.ts, "dumps", lambda j: real(j) + "\nexpert-two-id\n")
    with pytest.raises(SystemExit, match="an expert id is in it"):
        jv.main(argv)
    assert not (tmp / "public" / "results.json").exists()


def test_cmd_score_refuses_private_outputs_inside_the_repository(score_files):
    _, argv = score_files
    inside = os.path.join(ROOT, "joint-vote-test-out-must-not-exist")
    try:
        with pytest.raises(SystemExit, match="inside the repository"):
            jv.main(_arg(argv, "--out-dir", inside))
        assert not os.path.exists(inside)
    finally:
        if os.path.isdir(inside):
            import shutil
            shutil.rmtree(inside)


def test_cmd_score_refuses_without_cityparams(score_files, monkeypatch):
    """Finding 5. As ``report``: without cityparams.conf, ``score`` stops before reading anything or the network."""
    tmp, argv = score_files
    monkeypatch.setattr(jv.ts, "city_lists", lambda: pytest.fail("must refuse before the network"))
    with pytest.raises(SystemExit, match="privacy gate needs it"):
        jv.main(_arg(argv, "--cityparams", str(tmp / "missing.conf")))
    assert not (tmp / "private").exists() and not (tmp / "public").exists()


@pytest.mark.parametrize("conf", ["empty", "no_block", "directory"])
def test_cmd_score_refuses_a_conf_without_deployments(score_files, monkeypatch, conf):
    """A conf with an empty ``db-schema`` block (the gate would then know no deployment), none at all, or a directory:
    ``score`` stops before reading anything, fitting, or the network."""
    tmp, argv = score_files
    path = tmp / "bad.conf"
    if conf == "empty":
        path.write_text('city-params {\n  db-schema {\n  }\n  landing-page-url {\n    prod {\n    }\n  }\n}\n')
    elif conf == "no_block":
        path.write_text("city-params {\n}\n")
    else:
        path.mkdir()
    monkeypatch.setattr(jv.ts, "city_lists", lambda: pytest.fail("must refuse before the network"))
    monkeypatch.setattr(jv, "read_snapshot", lambda *a: pytest.fail("must refuse before reading the snapshot"))
    with pytest.raises(SystemExit, match="refusing to score"):
        jv.main(_arg(argv, "--cityparams", str(path)))
    assert not (tmp / "private").exists() and not (tmp / "public").exists()


@pytest.mark.skipif(not os.path.exists(JSON), reason="results.json is written by the run")
def test_snapshot_pin_is_the_committed_runs_snapshot():
    """Finding 7. The pin is the snapshot the committed run read."""
    assert json.load(open(JSON))["provenance"]["snapshot_sha256"] == jv.SNAPSHOT_SHA256
