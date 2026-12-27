"""Tests for analysis/vlm_gemini_neon.py (#47 Neon addendum): the pre-registered outcome rule, partial legs, the
single-run baseline, the round-3 coverage guard, and tables from a synthetic tree (no model call, no network) checked
against the rule and against a committed fixture (``tests/fixtures/vlm_gemini_neon/``)."""
import doctest
import json
import os

import numpy as np
import pandas as pd
import pytest

from analysis import vlm_gemini as vg
from analysis import vlm_gemini_arms as va
from analysis import vlm_gemini_neon as vn

CITIES = [f"pub-{c}" for c in "abcdef"]
TYPES = ("CurbRamp", "NoCurbRamp")
FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "vlm_gemini_neon")
TABLES = ("coverage", "cost", "cost_pilot", "nf_vs_nr", "operating_points", "per_type", "primary_a", "primary_b",
          "replicate")
N_PER_TYPE = 60                     # about the listed crops per type of the synthetic tree
NR_N, NF_N, N2_N = 40, 32, 24       # the synthetic tree's sample sizes, nested like 600 / 400 / 300


def test_doctests():
    res = doctest.testmod(vn)
    assert res.failed == 0 and res.attempted > 0


def test_settings_are_the_preregistered_ones():
    assert (vn.N_BOOT, vn.SEED) == (2000, 47)
    assert vn.EXPERIMENT == "gemini-neon-2026-12"
    assert vn.LEGS == {"N": "gemini-4-neon", "NR": "gemini-4-neon-rewrite", "NF": "gemini-4-neon-fewshot4",
                       "N2": "gemini-4-neon-z2"}
    assert (vn.NR_N, vn.N2_N) == (600, 300)


# ---- the outcome rule: each clause, both sides ----------------------------------------------------------------------

def test_outcome_moves_only_when_all_three_clauses_hold():
    # up: interval above 0, both signs positive on the N2 crops, difference above the gap
    assert vn.outcome(0.01, 0.05, 0.02, 0.03, 0.03, 0.01) == "moves up"
    assert vn.outcome(-0.05, -0.01, -0.02, -0.03, -0.03, 0.01) == "moves down"


def test_outcome_interval_touching_zero_is_no_difference():
    assert vn.outcome(0.0, 0.05, 0.02, 0.03, 0.03, 0.01) == "no difference"
    assert vn.outcome(-0.05, 0.0, -0.02, -0.03, -0.03, 0.01) == "no difference"
    assert vn.outcome(-0.01, 0.05, 0.02, 0.03, 0.03, 0.01) == "no difference"


def test_outcome_wrong_sign_against_n_or_n2_is_noise():
    noise = "inside run-to-run noise"
    assert vn.outcome(0.01, 0.05, -0.001, 0.03, 0.03, 0.01) == noise      # against N, up side
    assert vn.outcome(0.01, 0.05, 0.02, -0.001, 0.03, 0.01) == noise      # against N2, up side
    assert vn.outcome(-0.05, -0.01, 0.001, -0.03, -0.03, 0.01) == noise   # against N, down side
    assert vn.outcome(-0.05, -0.01, -0.02, 0.001, -0.03, 0.01) == noise   # against N2, down side
    assert vn.outcome(0.01, 0.05, 0.0, 0.03, 0.03, 0.01) == noise         # zero has no sign


def test_outcome_difference_at_or_under_the_gap_is_noise():
    noise = "inside run-to-run noise"
    assert vn.outcome(0.01, 0.05, 0.02, 0.03, 0.03, 0.03) == noise        # equal to the gap
    assert vn.outcome(0.01, 0.05, 0.02, 0.03, 0.03, 0.04) == noise        # under it
    assert vn.outcome(-0.05, -0.01, -0.02, -0.03, -0.03, 0.03) == noise
    assert vn.outcome(-0.05, -0.01, -0.02, -0.03, -0.03, -0.02) == "moves down"   # the gap is taken in absolute value
    assert vn.outcome(0.01, 0.05, 0.02, 0.03, 0.03, -0.04) == noise


def test_outcome_incomplete_is_not_read():
    assert vn.outcome(0.01, 0.05, 0.02, 0.03, 0.03, 0.01, complete=False) == "not read"
    assert vn.outcome(None, None, None, None, None, None, complete=False) == "not read"


def test_a_verdict():
    assert vn.a_verdict(0.001, 0.02) == "above"
    assert vn.a_verdict(-0.02, -0.001) == "below"
    assert vn.a_verdict(-0.02, 0.0) == "level" and vn.a_verdict(0.0, 0.02) == "level"
    assert vn.a_verdict(-0.01, 0.01) == "level"


def test_complete_types():
    exp = pd.DataFrame({"label_uid": list("abcd"), "label_type": ["A", "A", "B", "B"]})
    assert vn.complete_types(exp, set("abcd")) == ["A", "B"]
    assert vn.complete_types(exp, set("abc")) == ["A"]
    assert vn.complete_types(exp, set("abcdx")) == ["A", "B"]
    assert vn.complete_types(exp, set()) == []


# ---- characterization: these pass at once and pin assumptions the plan relies on ------------------------------------

def test_wave_samples_are_nested():
    """Smaller samples are subsets of larger ones (so NF and N2 are inside NR's and N's wave 1)."""
    rng = np.random.default_rng(5)
    d = pd.DataFrame({"label_uid": [f"c:{i}" for i in range(500)],
                      "label_class": rng.choice(["correct", "incorrect"], 500, p=[0.55, 0.45])})
    sizes = (300, 400, 450, 500)
    s = {n: set(vg.wave_sample(d, n).label_uid) for n in (100, 150, 200, 250)}
    assert s[100] <= s[150] <= s[200] <= s[250]
    assert sizes == vn.NF_SIZES[1:][::-1] and vn.NF_SIZES[0] == 600


def test_a_new_experiment_counts_only_its_own_ledger_rows(tmp_path):
    """A resume of ``gemini-4-neon`` under the new experiment's cap counts only the new experiment's rows."""
    p = tmp_path / "ledger.jsonl"
    rows = [{"experiment": "gemini-arms-2026-12", "leg": "gemini-4-neon", "est_cost_usd": 22.0},
            {"experiment": vn.EXPERIMENT, "leg": "gemini-4-neon", "est_cost_usd": 0.5},
            {"experiment": vn.EXPERIMENT + "-pilot", "leg": "gemini-4-neon", "est_cost_usd": 0.1},
            {"experiment": vn.EXPERIMENT, "leg": "gemini-4-neon", "est_cost_usd": 0.25}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    spent, last = vg.ledger_spent_usd(str(p), vn.EXPERIMENT, "gemini-4-neon")
    assert spent == pytest.approx(0.75) and last == pytest.approx(0.25)


# ---- the synthetic tree ------------------------------------------------------------------------------------------------

def _tree(tmp_path, nf_missing=0, n2_missing=0, round3_missing=0, n_missing=0, flash_missing=0, wave1_type=None):
    """Listed held-out crops of two types over six deployments (plus one unlisted). N scores every listed crop; NR
    (sharper than N) its wave-1 sample; NF (a little sharper) its sample; N2 (as noisy as N, different draws) its
    sample. Flash 11-12 and Z score every crop; round 3 is near perfect. ``*_missing`` drops that many crops of
    NoCurbRamp from a leg's file. ``wave1_type`` adds a third type with 3 crops per deployment, fewer than every
    sample size, so all of its crops are in wave 1 (as Crosswalk's are in the real run)."""
    rng = np.random.default_rng(0)
    types = TYPES + ((wave1_type,) if wave1_type else ())
    root, scores, arms, staging = (tmp_path / x for x in ("round3", "scores", "arms", "staging"))
    rows = []
    for t in types:
        for c in CITIES + ["other-z"]:
            for i in range(3 if t == wave1_type else N_PER_TYPE // len(CITIES) + 1):
                cls = "incorrect" if (i + len(c)) % 2 else "correct"
                rows.append({"label_uid": f"{c}:{t}{i}", "city": c, "label_type": t, "label_class": cls,
                             "split": "test", "pano_id": f"{c}{t}{i}", "crop_path": f"{cls}/{c}_{i}.webp",
                             "status": "ok"})
    split = pd.DataFrame(rows)
    for t, g in split.groupby("label_type"):
        (root / t).mkdir(parents=True)
        g.to_csv(root / t / "split.csv", index=False)
    listed = split[split.city.isin(CITIES)]

    def sample(n):
        return set(pd.concat([vg.wave_sample(listed[listed.label_type == t], n) for t in types]).label_uid)

    def leg(directory, noise, uids=None, missing=0):
        os.makedirs(directory, exist_ok=True)
        for t in types:
            g = listed[listed.label_type == t]
            if uids is not None:
                g = g[g.label_uid.isin(uids)]
            if missing and t == "NoCurbRamp":
                g = g.iloc[missing:]
            yy = (g.label_class == "incorrect").values
            p = np.clip(yy * 0.6 + 0.2 + rng.normal(0, 1, len(g)) * noise, 0, 1)
            vg.append_rows(str(directory / f"{t}.csv"), [{**{c: None for c in vg.SCORE_COLUMNS}, "label_uid": u,
                                                         "p_incorrect": float(q), "unscored_reason": ""}
                                                        for u, q in zip(g.label_uid, p)])
    leg(scores / vn.LEGS["N"], 0.6, missing=n_missing)
    leg(scores / vn.LEGS["NR"], 0.1, sample(NR_N))
    leg(scores / vn.LEGS["NF"], 0.5, sample(NF_N), nf_missing)
    # N2 is a replicate: N's scores, slightly perturbed (temperature 0 runs differ a little)
    os.makedirs(scores / vn.LEGS["N2"])
    for t in types:
        n = pd.read_csv(scores / vn.LEGS["N"] / f"{t}.csv").set_index("label_uid").p_incorrect
        u = sorted(set(n.index) & sample(N2_N))
        u = u[n2_missing:] if t == "NoCurbRamp" else u
        q = np.clip(n.loc[u].values + rng.normal(0, 0.05, len(u)), 0, 1)
        vg.append_rows(str(scores / vn.LEGS["N2"] / f"{t}.csv"),
                       [{**{c: None for c in vg.SCORE_COLUMNS}, "label_uid": x, "p_incorrect": float(v),
                         "unscored_reason": ""} for x, v in zip(u, q)])
    leg(staging / vn.FLASH_1112, 0.6, missing=flash_missing)
    leg(arms / vn.FLASH_Z, 0.6)
    os.makedirs(staging / "round3", exist_ok=True)
    for t in types:
        g = listed[listed.label_type == t].iloc[round3_missing:]
        pd.DataFrame({"label_uid": g.label_uid, "p_incorrect": (g.label_class == "incorrect") * 0.9 + 0.05}).to_csv(
            staging / "round3" / f"{t}.csv", index=False)
    cities = tmp_path / "cities.txt"
    cities.write_text("\n".join(CITIES) + "\n")
    ledger = tmp_path / "ledger.jsonl"
    with open(ledger, "w") as f:
        for leg_name, n in ((vn.LEGS["N"], 40), (vn.LEGS["NR"], 60), (vn.LEGS["NF"], 48), (vn.LEGS["N2"], 32)):
            for chunk in range(2):
                f.write(json.dumps({"leg": leg_name, "label_type": "CurbRamp", "run_id": "r1", "chunk": chunk,
                                    "experiment": vn.EXPERIMENT, "n_calls": n // 2, "n_scored": n // 2,
                                    "n_unscored": 0, "n_failed": 0, "n_timeouts": chunk, "input_tokens": 1000,
                                    "output_tokens": 10, "thinking_tokens": 100, "est_cost_usd": 0.25,
                                    "wall_s": 60.0 * (chunk + 1)}) + "\n")
        f.write(json.dumps({"leg": vn.LEGS["NF"], "label_type": "CurbRamp", "run_id": "p1", "chunk": 0,
                            "experiment": vn.EXPERIMENT + "-pilot", "n_calls": 10, "n_scored": 10, "n_unscored": 0,
                            "n_failed": 0, "n_timeouts": 0, "input_tokens": 100, "output_tokens": 1,
                            "thinking_tokens": 10, "est_cost_usd": 0.07, "wall_s": 5.0}) + "\n")
        f.write(json.dumps({"leg": vn.LEGS["N"], "label_type": "CurbRamp", "run_id": "old", "chunk": 0,
                            "experiment": "gemini-arms-2026-12", "n_calls": 10, "n_scored": 10, "n_unscored": 0,
                            "n_failed": 0, "n_timeouts": 0, "input_tokens": 100, "output_tokens": 1,
                            "thinking_tokens": 10, "est_cost_usd": 9.0, "wall_s": 5.0}) + "\n")
    return ["tables", "--scores-dir", str(scores), "--arms-dir", str(arms), "--staging-dir", str(staging),
            "--data-root", str(root), "--cities-file", str(cities), "--ledger", str(ledger),
            "--nf-n", str(NF_N), "--nr-n", str(NR_N), "--n2-n", str(N2_N), "--n-boot", "200"]


def _macro(tmp_path, leg_dir, uids):
    out = []
    for t in TYPES:
        sp = pd.read_csv(tmp_path / "round3" / t / "split.csv").set_index("label_uid")
        s = pd.read_csv(leg_dir / f"{t}.csv").set_index("label_uid").p_incorrect
        u = [x for x in sp.index if x in uids]
        out.append(va.auc((sp.loc[u].label_class == "incorrect").astype(int), s.loc[u]))
    return float(np.mean(out))


def test_tables_read_the_rule_and_match_the_fixture(tmp_path):
    args = _tree(tmp_path)
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    vn.main(args + ["--out", str(out1)])
    vn.main(args + ["--out", str(out2)])
    names = sorted(os.listdir(out1))
    assert names == sorted(os.listdir(out2)) == sorted(f"{n}.csv" for n in TABLES)
    for n in names:
        b = (out1 / n).read_bytes()
        assert b == (out2 / n).read_bytes() and b"\r" not in b, n
    a = pd.read_csv(out1 / "primary_a.csv").set_index("crops")
    assert list(a.index) == ["all", "wave2"]
    assert set(a.label_types) == {"CurbRamp,NoCurbRamp"}                 # the types each macro averages
    assert a.loc["all", "n_crops"] == 2 * len(CITIES) * (N_PER_TYPE // len(CITIES) + 1)
    assert a.loc["all", "diff"] == pytest.approx(a.loc["all", "macro_auc_n"] - a.loc["all", "macro_auc_round3"],
                                                 abs=2e-6)
    assert a.loc["all", "verdict"] == "below"                       # round 3 is near perfect here
    assert a.loc["wave2", "n_crops"] == a.loc["all", "n_crops"] - 2 * NR_N
    b = pd.read_csv(out1 / "primary_b.csv").set_index("arm")
    assert list(b.index) == ["NF", "NR"]
    assert b.loc["NR", "n_crops"] == 2 * NR_N and b.loc["NF", "n_crops"] == 2 * NF_N
    for arm, r in b.iterrows():
        assert r["diff"] == pytest.approx(r.macro_auc_arm - r.macro_auc_n, abs=2e-6), arm
        assert r.diff_lo <= r["diff"] <= r.diff_hi, arm
        assert r.gap_n2 >= 0
    # the baseline is N alone on the arm's crops, never the mean of N and N2
    nr = set(pd.concat([pd.read_csv(tmp_path / "scores" / vn.LEGS["NR"] / f"{t}.csv") for t in TYPES]).label_uid)
    assert b.loc["NR", "macro_auc_n"] == pytest.approx(_macro(tmp_path, tmp_path / "scores" / vn.LEGS["N"], nr),
                                                       abs=2e-6)
    assert b.loc["NR", "outcome"] == "moves up"                     # sharper than N by construction
    rep = pd.read_csv(out1 / "replicate.csv").iloc[0]
    assert rep.n_crops == 2 * N2_N
    assert abs(rep["diff"]) == pytest.approx(b.loc["NR", "gap_n2"], abs=2e-6)
    cov = pd.read_csv(out1 / "coverage.csv").set_index("leg")
    assert cov.loc[vn.LEGS["NF"], "complete"] and cov.loc[vn.LEGS["N2"], "n_expected"] == 2 * N2_N
    cost = pd.read_csv(out1 / "cost.csv").set_index("leg")
    assert cost.loc[vn.LEGS["N"], "est_cost_usd"] == pytest.approx(0.5)        # #139's and pilot rows not counted
    assert cost.loc[vn.LEGS["N"], "n_timeouts"] == 1
    pilot = pd.read_csv(out1 / "cost_pilot.csv").set_index("leg")
    assert list(pilot.index) == [vn.LEGS["NF"]]
    ops = pd.read_csv(out1 / "operating_points.csv")
    assert (ops.recall_incorrect_p92 >= ops.recall_incorrect_p95).all()
    for n in TABLES:
        got, want = pd.read_csv(out1 / f"{n}.csv"), pd.read_csv(os.path.join(FIXTURE, f"{n}.csv"))
        pd.testing.assert_frame_equal(got, want, check_exact=False, atol=2e-6, rtol=0, obj=n)
    vn.main(["figures", "--out", str(out1)])
    for n in ("per_type.svg", "arms.svg"):
        assert b"\r" not in (out1 / n).read_bytes(), n
    assert (out1 / "per_type.png").exists() and (out1 / "arms.png").exists()


def test_an_arm_missing_crops_gets_per_type_rows_and_no_verdict(tmp_path):
    args = _tree(tmp_path, nf_missing=3)
    vn.main(args + ["--out", str(tmp_path / "o")])
    b = pd.read_csv(tmp_path / "o" / "primary_b.csv").set_index("arm")
    assert b.loc["NF", "outcome"] == "not read" and pd.isna(b.loc["NF", "macro_auc_arm"])
    assert pd.isna(b.loc["NF", "diff"]) and b.loc["NR", "outcome"] != "not read"
    pt = pd.read_csv(tmp_path / "o" / "per_type.csv")
    nf = pt[pt.leg == "NF"]
    assert list(nf.label_type) == ["CurbRamp"]                      # the finished type only
    cov = pd.read_csv(tmp_path / "o" / "coverage.csv").set_index("leg")
    assert not cov.loc[vn.LEGS["NF"], "complete"] and cov.loc[vn.LEGS["NF"], "complete_types"] == "CurbRamp"


def test_an_incomplete_replicate_reads_no_arm(tmp_path):
    args = _tree(tmp_path, n2_missing=2)
    vn.main(args + ["--out", str(tmp_path / "o")])
    b = pd.read_csv(tmp_path / "o" / "primary_b.csv").set_index("arm")
    assert set(b.outcome) == {"not read"}
    assert b.loc["NR", "diff_lo"] > 0                               # clause (1) holds, still not read


def test_a_refuses_when_round3_lacks_a_crop(tmp_path):
    args = _tree(tmp_path, round3_missing=1)
    with pytest.raises(SystemExit, match="round 3 lacks 2 of the 132 listed crops of A's set"):
        vn.main(args + ["--out", str(tmp_path / "o")])


# ---- added after review 1 of PR 140 -------------------------------------------------------------------------------

def test_outcome_zero_against_n2_has_no_sign():
    assert vn.outcome(0.01, 0.05, 0.02, 0.0, 0.03, 0.01) == "inside run-to-run noise"
    assert vn.outcome(-0.05, -0.01, -0.02, 0.0, -0.03, 0.01) == "inside run-to-run noise"


def test_nf_size_takes_the_largest_n_at_or_under_the_budget():
    assert vn.NF_BUDGET_USD == 45.0 and vn.NF_SIZES == (600, 500, 450, 400, 300)
    counts = {600: {"A": 600}, 500: {"A": 500}, 400: {"A": 400}}
    assert vn.nf_size({"A": 0.09}, counts, 45, (600, 500, 400))[0] == 500          # exactly at the budget fits
    assert vn.nf_size({"A": 0.01}, counts, 45, (600, 500, 400))[0] == 600          # the largest, not the smallest
    assert vn.nf_size({"A": 1.0}, counts, 45, (600, 500, 400))[0] is None
    assert vn.nf_size({"A": 0.1}, counts, 45, (600, 500, 400))[1] == {600: 60.0, 500: 50.0, 400: 40.0}


def test_run_nf_size_reads_only_nf_pilot_rows_per_scored_crop(tmp_path, capsys):
    """The rule's inputs: NF's pilot rows only (not NF's scored rows, not NR's pilot), cost per SCORED crop, and each
    n's own sample counts."""
    root = tmp_path / "round3"
    rows = [{"label_uid": f"pub-{c}:{t}{i}", "city": f"pub-{c}", "label_type": t,
             "label_class": "incorrect" if i % 2 else "correct", "split": "test", "pano_id": f"{c}{t}{i}",
             "crop_path": f"x/{c}_{i}.webp", "status": "ok"} for t in TYPES for c in "ab" for i in range(260)]
    split = pd.DataFrame(rows)
    for t, g in split.groupby("label_type"):
        (root / t).mkdir(parents=True)
        g.to_csv(root / t / "split.csv", index=False)
    cities = tmp_path / "cities.txt"
    cities.write_text("pub-a\npub-b\n")
    ledger = tmp_path / "ledger.jsonl"

    def row(exp, leg, t, usd, calls, scored):
        return json.dumps({"experiment": exp, "leg": leg, "label_type": t, "est_cost_usd": usd, "n_calls": calls,
                           "n_scored": scored}) + "\n"
    ledger.write_text(row(vn.EXPERIMENT + "-pilot", vn.LEGS["NF"], "CurbRamp", 0.16, 10, 8)        # $0.02 per crop
                      + row(vn.EXPERIMENT + "-pilot", vn.LEGS["NF"], "NoCurbRamp", 0.30, 10, 10)   # $0.03 per crop
                      + row(vn.EXPERIMENT + "-pilot", vn.LEGS["NR"], "CurbRamp", 9.0, 10, 10)      # another leg
                      + row(vn.EXPERIMENT, vn.LEGS["NF"], "CurbRamp", 9.0, 10, 10))                # a scored leg
    vn.main(["nf-size", "--ledger", str(ledger), "--data-root", str(root), "--cities-file", str(cities),
             "--budget", "25"])
    out = capsys.readouterr().out
    assert "pilot CurbRamp: $0.02000 per crop (8 crops)" in out and "pilot NoCurbRamp: $0.03000" in out
    # 520 listed per type: n = 600 and 500 take 520 and 500 crops per type, 450 takes 450, ...
    for n, k in ((600, 520), (500, 500), (450, 450), (400, 400), (300, 300)):
        assert f"n={n}: {2 * k} crops, projected ${0.05 * k:.2f}" in out
    assert out.strip().endswith("NF n = 500 (budget $25.00)")


def test_an_incomplete_n_gets_per_type_rows_and_no_a_verdict(tmp_path):
    args = _tree(tmp_path, n_missing=3)
    vn.main(args + ["--out", str(tmp_path / "o")])
    assert len(pd.read_csv(tmp_path / "o" / "primary_a.csv")) == 0
    pt = pd.read_csv(tmp_path / "o" / "per_type.csv")
    assert list(pt[pt.leg == "N"].label_type) == ["CurbRamp"]
    b = pd.read_csv(tmp_path / "o" / "primary_b.csv").set_index("arm")
    assert set(b.outcome) == {"not read"}                          # N is the baseline of both arms


def test_a_refuses_when_a_flash_run_lacks_a_crop(tmp_path):
    args = _tree(tmp_path, flash_missing=1)
    with pytest.raises(SystemExit, match="Flash zero-shot run"):
        vn.main(args + ["--out", str(tmp_path / "o")])


def test_an_unscored_row_reads_not_read_instead_of_exiting(tmp_path):
    """A crop whose only row is unscored (a reply that could not be parsed) is not complete: the arm reads "not
    read", the table run does not exit."""
    args = _tree(tmp_path)
    p = tmp_path / "scores" / vn.LEGS["NF"] / "NoCurbRamp.csv"
    d = pd.read_csv(p)
    d["unscored_reason"] = d.unscored_reason.astype(object)     # all empty reads as float (pandas 3 refuses str)
    d.loc[0, "p_incorrect"] = np.nan
    d.loc[0, "unscored_reason"] = "unparsed reply"
    d.to_csv(p, index=False)
    vn.main(args + ["--out", str(tmp_path / "o")])
    b = pd.read_csv(tmp_path / "o" / "primary_b.csv").set_index("arm")
    assert b.loc["NF", "outcome"] == "not read" and b.loc["NR", "outcome"] != "not read"


def test_clause_3_uses_the_difference_on_the_arms_crops(tmp_path, monkeypatch):
    """``outcome`` gets the arm's own point difference (arm minus N on its crops), not the one on the N2 crops."""
    seen = []
    real = vn.outcome
    monkeypatch.setattr(vn, "outcome", lambda *a, **k: seen.append(a) or real(*a, **k))
    vn.main(_tree(tmp_path) + ["--out", str(tmp_path / "o")])
    b = pd.read_csv(tmp_path / "o" / "primary_b.csv").set_index("arm")
    assert len(seen) == 2                                   # outcome was called, once per arm
    for arm, args in zip(("NF", "NR"), seen):
        assert args[4] == pytest.approx(b.loc[arm, "diff"], abs=2e-6)
        assert args[4] != pytest.approx(b.loc[arm, "diff_vs_n_on_n2"], abs=1e-4)
        assert abs(args[5]) == pytest.approx(b.loc[arm, "gap_n2"], abs=2e-6)  # the replicate gap


# ---- added after review 2 of PR 140 -------------------------------------------------------------------------------

def _sensitivity_args(tmp_path, out="s"):
    return ["sensitivity", "--scores-dir", str(tmp_path / "scores"), "--data-root", str(tmp_path / "round3"),
            "--cities-file", str(tmp_path / "cities.txt"), "--nf-n", str(NF_N), "--out", str(tmp_path / out)]


def test_sensitivity_registered_row_is_primary_b_and_the_share_is_of_these_draws(tmp_path, capsys):
    """The first row repeats tables' seed and draws, so it is NF's interval in ``primary_b.csv`` (NF minus N, not
    the reverse, not NR); then one row per sweep seed and the long run; the share is of the draws at or below 0."""
    args = _tree(tmp_path)
    vn.main(args + ["--out", str(tmp_path / "o")])
    nf = pd.read_csv(tmp_path / "o" / "primary_b.csv").set_index("arm").loc["NF"]
    vn.main(_sensitivity_args(tmp_path) + ["--n-boot", "200", "--seeds", "1,2,3", "--long", "400,5"])
    s = pd.read_csv(tmp_path / "s" / "nf_seed_sensitivity.csv")
    assert list(s.columns) == ["run", "n_boot", "seed", "diff_lo", "diff_hi", "share_at_or_below_0"]
    assert list(s.run) == ["registered"] + ["seed sweep"] * 3 + ["long"]
    assert list(s.seed) == [vn.SEED, 1, 2, 3, 5] and list(s.n_boot) == [200, 200, 200, 200, 400]
    assert (s.loc[0, "diff_lo"], s.loc[0, "diff_hi"]) == (nf.diff_lo, nf.diff_hi)
    # the share, recomputed from the same bootstrap on NF's crops
    cities, _ = vg.load_cities_file(str(tmp_path / "cities.txt"))
    listed = va.load_listed(str(tmp_path / "round3"), cities)
    uids = set(vn.sample(listed, NF_N).label_uid)
    f = va.compare(listed, uids, {"arm": va.leg_rows(str(tmp_path / "scores" / vn.LEGS["NF"]))[0],
                                  "n": va.leg_rows(str(tmp_path / "scores" / vn.LEGS["N"]))[0]})
    b = va.deployment_bootstrap(f, ["arm", "n"], 400, 5)
    assert s.loc[4, "share_at_or_below_0"] == pytest.approx(np.mean(b[:, 0] - b[:, 1] <= 0), abs=1e-6)
    assert 0 < s.loc[4, "share_at_or_below_0"] < 1
    out = capsys.readouterr().out
    assert f"lower bound above 0 at {int((s.diff_lo[1:4] > 0).sum())} of 3 seeds" in out


def test_sensitivity_counts_a_zero_draw_at_or_below_0(tmp_path, capsys):
    """NF scored exactly as N: every draw's difference is 0, so the share is 1 and no lower bound is above 0."""
    _tree(tmp_path)
    for t in TYPES:
        nf, n = (tmp_path / "scores" / vn.LEGS[k] / f"{t}.csv" for k in ("NF", "N"))
        d = pd.read_csv(nf)
        d["p_incorrect"] = d.label_uid.map(pd.read_csv(n).set_index("label_uid").p_incorrect)
        d.to_csv(nf, index=False)
    vn.main(_sensitivity_args(tmp_path) + ["--n-boot", "50", "--seeds", "1,2", "--long", "50,1"])
    s = pd.read_csv(tmp_path / "s" / "nf_seed_sensitivity.csv")
    assert (s.share_at_or_below_0 == 1.0).all() and (s.diff_lo == 0).all() and (s.diff_hi == 0).all()
    assert "lower bound above 0 at 0 of 2 seeds" in capsys.readouterr().out


def test_sensitivity_defaults_and_guards(tmp_path):
    assert vn.SENSITIVITY_SEEDS == tuple(range(1, 41)) and vn.SENSITIVITY_LONG == (40000, 12345)
    _tree(tmp_path, nf_missing=1)
    with pytest.raises(SystemExit, match="NF or N on NF's crops"):
        vn.main(_sensitivity_args(tmp_path) + ["--n-boot", "50", "--seeds", "1", "--long", "50,1"])
    for bad in ("60", "60,3,0"):                       # --long is refused when parsed, before any run
        with pytest.raises(SystemExit) as e:
            vn.main(_sensitivity_args(tmp_path) + ["--long", bad])
        assert e.value.code == 2


def test_wave2_label_types_leave_out_a_type_wholly_in_wave1(tmp_path):
    args = _tree(tmp_path, wave1_type="Crosswalk")
    vn.main(args + ["--out", str(tmp_path / "o")])
    a = pd.read_csv(tmp_path / "o" / "primary_a.csv").set_index("crops")
    assert a.loc["all", "label_types"] == "Crosswalk,CurbRamp,NoCurbRamp"
    assert a.loc["wave2", "label_types"] == "CurbRamp,NoCurbRamp"


def test_an_unscored_n_row_on_an_n2_crop_reads_not_read_with_complete_false(tmp_path):
    """One crop of N has only an unscored row (not a missing row): A, the replicate and both arms are not read, the
    arms' per-type rows keep only the type N finished, and ``complete`` says so on every not-read row."""
    args = _tree(tmp_path)
    uid = pd.read_csv(tmp_path / "scores" / vn.LEGS["N2"] / "NoCurbRamp.csv").label_uid.iloc[0]
    p = tmp_path / "scores" / vn.LEGS["N"] / "NoCurbRamp.csv"
    d = pd.read_csv(p)
    d["unscored_reason"] = d.unscored_reason.astype(object)
    d.loc[d.label_uid == uid, ["p_incorrect", "unscored_reason"]] = [np.nan, "unparsed reply"]
    d.to_csv(p, index=False)
    vn.main(args + ["--out", str(tmp_path / "o")])
    o = tmp_path / "o"
    assert len(pd.read_csv(o / "primary_a.csv")) == 0
    pt = pd.read_csv(o / "per_type.csv")
    for leg in ("N", "NF", "NR"):
        assert list(pt[pt.leg == leg].label_type) == ["CurbRamp"], leg
    assert "N2" not in set(pt.leg)
    rep = pd.read_csv(o / "replicate.csv").iloc[0]
    assert not rep.complete and pd.isna(rep["diff"])
    b = pd.read_csv(o / "primary_b.csv").set_index("arm")
    assert set(b.outcome) == {"not read"} and not b.complete.any()


def test_complete_is_false_on_an_arm_not_read_for_want_of_the_replicate(tmp_path):
    vn.main(_tree(tmp_path, n2_missing=2) + ["--out", str(tmp_path / "o")])
    b = pd.read_csv(tmp_path / "o" / "primary_b.csv").set_index("arm")
    assert set(b.outcome) == {"not read"} and not b.complete.any()
    cov = pd.read_csv(tmp_path / "o" / "coverage.csv").set_index("leg")
    assert cov.loc[vn.LEGS["NF"], "complete"] and not cov.loc[vn.LEGS["N2"], "complete"]


def test_a_flash_crop_missing_outside_ns_types_still_exits_cleanly(tmp_path):
    """N lacks a wave-2 NoCurbRamp crop and Flash 11-12 a wave-1 one: a clean exit naming the Flash run, not a NaN
    error from a per-type row."""
    args = _tree(tmp_path)
    nr = set(pd.read_csv(tmp_path / "scores" / vn.LEGS["NR"] / "NoCurbRamp.csv").label_uid)
    p = tmp_path / "scores" / vn.LEGS["N"] / "NoCurbRamp.csv"
    d = pd.read_csv(p)
    d[d.label_uid != next(u for u in d.label_uid if u not in nr)].to_csv(p, index=False)
    p = tmp_path / "staging" / vn.FLASH_1112 / "NoCurbRamp.csv"
    d = pd.read_csv(p)
    d[d.label_uid != sorted(nr)[0]].to_csv(p, index=False)
    with pytest.raises(SystemExit, match=f"Flash zero-shot run {vn.FLASH_1112} lacks 1 of the 132 listed crops"):
        vn.main(args + ["--out", str(tmp_path / "o")])


def test_an_arm_with_no_rows_is_not_run_not_not_read(tmp_path):
    args = _tree(tmp_path)
    for t in TYPES:
        os.remove(tmp_path / "scores" / vn.LEGS["NF"] / f"{t}.csv")
    vn.main(args + ["--out", str(tmp_path / "o")])
    b = pd.read_csv(tmp_path / "o" / "primary_b.csv").set_index("arm")
    assert b.loc["NF", "outcome"] == "not run" and b.loc["NR", "outcome"] != "not read"
