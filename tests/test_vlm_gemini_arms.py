"""Tests for analysis/vlm_gemini_arms.py (#47): the pre-registered rule, the crop set, and tables from a synthetic tree
of score files and ledgers (no model call, no network), checked against the rule in words and against a committed
fixture (``tests/fixtures/vlm_gemini_arms/``)."""
import doctest
import json
import os

import numpy as np
import pandas as pd
import pytest

from analysis import vlm_gemini as vg
from analysis import vlm_gemini_arms as va

CITIES = [f"pub-{c}" for c in "abcdef"]
TYPES = ("CurbRamp", "NoCurbRamp")
FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "vlm_gemini_arms")
TABLES = ("coverage", "cost", "cost_pilot", "f_vs_f2", "operating_points", "per_type", "primary",
          "twoscale_by_clipping")


def test_doctests():
    res = doctest.testmod(va)
    assert res.failed == 0 and res.attempted > 0


def test_bootstrap_settings_are_the_preregistered_ones():
    assert (va.N_BOOT, va.SEED) == (2000, 47)


def test_moves_needs_the_interval_and_both_single_run_signs():
    assert va.moves(0.01, 0.05, 0.02, 0.03) and va.moves(-0.05, -0.01, -0.02, -0.03)
    assert not va.moves(0.01, 0.05, 0.02, -0.01) and not va.moves(-0.01, 0.05, 0.02, 0.03)
    assert not va.moves(0.0, 0.05, 0.02, 0.03) and not va.moves(-0.05, 0.0, -0.02, -0.03)   # touching 0 is not out


def test_crop_set_is_wave_2_only_when_arm_and_z_cover_every_listed_crop():
    listed = pd.DataFrame({"label_uid": list("abcd"), "label_type": ["A", "A", "B", "B"]})
    assert va.crop_set(listed, set("abcd"), set("abcd"), {"a"}, ["A", "B"]) == (2, set("abcd"))
    assert va.crop_set(listed, set("abc"), set("abcd"), {"a", "c"}, ["A", "B"]) == (1, {"a", "c"})
    assert va.crop_set(listed, set("abcd"), set("ab"), {"a", "c"}, ["A", "B"]) == (1, {"a", "c"})   # Z short
    assert va.crop_set(listed, set("ab"), set("abcd"), {"a", "c"}, ["A"]) == (2, {"a", "b"})


def _boot_frame():
    """Two types over eight deployments; deployment d's crops are easier the larger d, so drawing whole deployments
    and drawing crops give different spreads."""
    rng = np.random.default_rng(11)
    rows = []
    for t in ("A", "B"):
        for d in range(8):
            for i in range(10):
                y = i % 2
                rows.append({"label_type": t, "city": f"d{d}", "y": y,
                             "s": y * (0.2 + 0.1 * d) + rng.normal(0, 0.3),
                             "z": y * 0.6 + rng.normal(0, 0.3)})
    return pd.DataFrame(rows)


def test_deployment_bootstrap_interval_is_pinned():
    """Whole deployments, all of them per draw, one draw for all types, the 2.5/97.5 percentiles: one seeded interval
    pinned (seed 47, 300 draws)."""
    b = va.deployment_bootstrap(_boot_frame(), ["s", "z"], n_boot=300, seed=47)
    assert b.shape == (300, 2) and np.isfinite(b).all()
    lo, hi = va.interval(b[:, 0] - b[:, 1])
    assert (lo, hi) == pytest.approx(PINNED_INTERVAL, abs=1e-9)


PINNED_INTERVAL = (-0.1727109375, 0.04)   # read off this code on 2026-12-06


def test_primary_row_reads_both_single_runs_and_the_sign(monkeypatch):
    """An arm above the 11-12 run but below Z does not move, however its interval against the mean lies; ``diff`` is
    arm minus zero-shot."""
    rng = np.random.default_rng(3)
    y = np.array([0, 1] * 20)
    f = pd.DataFrame({"label_type": "A", "city": [f"c{i % 4}" for i in range(40)], "y": y,
                      "arm": y * 0.3 + rng.random(40) * 0.6, "zs_1112": rng.random(40), "zs_z": y + 0.0})
    f["zs_mean"] = (f.zs_1112 + f.zs_z) / 2
    boot = np.column_stack([0.90 + 0.001 * np.arange(10), np.full(10, 0.88), np.full(10, 0.5), np.full(10, 1.0)])
    monkeypatch.setattr(va, "deployment_bootstrap", lambda *a, **k: boot)
    monkeypatch.setattr(va, "crop_bootstrap", lambda *a, **k: boot[:, :2])
    r = va.primary_row("R", f, 10, 47)
    assert r["diff_lo"] > 0 and r["diff_vs_1112"] > 0 > r["diff_vs_z"] and not r["moves"]
    assert r["diff"] == pytest.approx(r["macro_auc_arm"] - r["macro_auc_zero_shot"])


def _tree(tmp_path):
    """Listed held-out crops of two types over six deployments; zero-shot runs and arms with known signal:
    R and F2 sharper than zero-shot, F a little sharper, N wave 1 only, C on NoCurbRamp with sharp scores where the
    wide crop was clipped; a pilot ledger row that the experiment's cost table must not count."""
    rng = np.random.default_rng(0)
    root, scores, staging = tmp_path / "round3", tmp_path / "scores", tmp_path / "staging"
    rows = []
    for t in TYPES:
        for c in CITIES + ["other-z"]:
            for i in range(20):
                cls = "incorrect" if i % 2 else "correct"
                rows.append({"label_uid": f"{c}:{t}{i}", "city": c, "label_type": t, "label_class": cls,
                             "split": "test", "pano_id": f"{c}{t}{i}", "crop_path": f"{cls}/{c}_{i}.webp",
                             "status": "ok"})
    split = pd.DataFrame(rows)
    for t, g in split.groupby("label_type"):
        (root / t).mkdir(parents=True)
        g.to_csv(root / t / "split.csv", index=False)
    listed = split[split.city.isin(CITIES)]
    wave1 = set(listed.groupby("label_type").head(30).label_uid)
    ncr = listed[listed.label_type == "NoCurbRamp"].label_uid
    clipped = set(ncr.iloc[[k for k in range(len(ncr)) if k % 4 < 2]])         # both classes clipped and not

    def leg(directory, noise, uids=None, types=TYPES):
        os.makedirs(directory, exist_ok=True)
        for t in types:
            g = listed[(listed.label_type == t)]
            if uids is not None:
                g = g[g.label_uid.isin(uids)]
            yy = (g.label_class == "incorrect").values
            sd = np.array([noise(u) for u in g.label_uid]) if callable(noise) else noise
            p = np.clip(yy * 0.6 + 0.2 + rng.normal(0, 1, len(g)) * sd, 0, 1)
            vg.append_rows(str(directory / f"{t}.csv"), [{**{c: None for c in vg.SCORE_COLUMNS}, "label_uid": u,
                                                         "p_incorrect": float(q), "unscored_reason": ""}
                                                        for u, q in zip(g.label_uid, p)])
    leg(staging / va.ZS_1112, 0.5)
    leg(scores / va.ZS_Z, 0.5)
    leg(scores / va.ARMS["R"], 0.2)                                    # clearly better
    leg(scores / va.ARMS["N"], 0.5, wave1)                              # wave 1 only
    leg(scores / va.ARMS["F"], 0.45)
    leg(scores / va.ARMS["F2"], 0.25, wave1)                            # wave 1 only, sharper than F
    leg(scores / va.ARMS["C"], lambda u: 0.15 if u in clipped else 0.8, types=("NoCurbRamp",))
    for ref in va.REFERENCES:
        os.makedirs(staging / ref, exist_ok=True)
        for t in TYPES:
            g = listed[listed.label_type == t]
            pd.DataFrame({"label_uid": g.label_uid, "p_incorrect": (g.label_class == "incorrect") * 0.9}).to_csv(
                staging / ref / f"{t}.csv", index=False)
    context = tmp_path / "context"
    cdir = context / "NoCurbRamp" / "context"
    cdir.mkdir(parents=True)
    g = listed[listed.label_type == "NoCurbRamp"]
    pd.DataFrame({"label_uid": g.label_uid, "wide_path": [f"wide/{u}.webp" for u in g.label_uid],
                  "wide_clipped": [u in clipped for u in g.label_uid]}).to_csv(cdir / "index.csv", index=False)
    for t in ("Obstacle", "SurfaceProblem"):                              # the reader opens all three C types
        (context / t / "context").mkdir(parents=True)
        (context / t / "context" / "index.csv").write_text("label_uid,wide_path,wide_clipped\n")
    sample = tmp_path / "sample"
    sample.mkdir()
    for t in TYPES:
        (sample / f"{t}.txt").write_text("".join(u + "\n" for u in sorted(wave1) if f":{t}" in u))
    cities = tmp_path / "cities.txt"
    cities.write_text("\n".join(CITIES) + "\n")
    ledger = tmp_path / "ledger.jsonl"
    with open(ledger, "w") as f:
        for leg_name, n in ((va.ZS_Z, 240), (va.ARMS["R"], 240), (va.ARMS["N"], 60), (va.ARMS["F"], 240),
                            (va.ARMS["F2"], 60), (va.ARMS["C"], 120)):
            for chunk in range(2):
                f.write(json.dumps({"leg": leg_name, "label_type": "CurbRamp", "run_id": "r1", "chunk": chunk,
                                    "experiment": va.EXPERIMENT, "n_calls": n // 2, "n_scored": n // 2,
                                    "n_unscored": 0, "n_failed": 0, "n_timeouts": 0, "input_tokens": 1000,
                                    "output_tokens": 10, "thinking_tokens": 100, "est_cost_usd": 0.25,
                                    "wall_s": 60.0 * (chunk + 1)}) + "\n")
        f.write(json.dumps({"leg": va.ARMS["R"], "label_type": "CurbRamp", "run_id": "p1", "chunk": 0,
                            "experiment": va.EXPERIMENT + "-pilot", "n_calls": 10, "n_scored": 10, "n_unscored": 0,
                            "n_failed": 0, "n_timeouts": 0, "input_tokens": 100, "output_tokens": 1,
                            "thinking_tokens": 10, "est_cost_usd": 0.07, "wall_s": 5.0}) + "\n")
    l1112 = tmp_path / "l1112.jsonl"
    l1112.write_text(json.dumps({"leg": va.ZS_1112, "label_type": "CurbRamp", "n_calls": 240, "n_scored": 240,
                                 "n_unscored": 0, "n_failed": 0, "input_tokens": 1, "output_tokens": 1,
                                 "thinking_tokens": 1, "est_cost_usd": 0.5, "wall_s": 100.0}) + "\n")
    return ["tables", "--arms-dir", str(scores), "--staging-dir", str(staging), "--data-root", str(root),
            "--cities-file", str(cities), "--sample-dir", str(sample), "--ledger", str(ledger),
            "--ledger-1112", str(l1112), "--context-root", str(context), "--n-boot", "200"]


def _macro_of_mean(tmp_path):
    """The zero-shot reference computed here, independently: the per-crop mean of the two runs' files, on every
    listed crop."""
    out = []
    for t in TYPES:
        sp = pd.read_csv(tmp_path / "round3" / t / "split.csv")
        sp = sp[sp.city.isin(CITIES)].set_index("label_uid")
        a = pd.read_csv(tmp_path / "staging" / va.ZS_1112 / f"{t}.csv").set_index("label_uid").p_incorrect
        b = pd.read_csv(tmp_path / "scores" / va.ZS_Z / f"{t}.csv").set_index("label_uid").p_incorrect
        out.append(va.auc((sp.label_class == "incorrect").astype(int), ((a + b) / 2).loc[sp.index]))
    return float(np.mean(out))


def test_tables_are_byte_stable_read_the_rule_and_match_the_fixture(tmp_path):
    args = _tree(tmp_path)
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    va.main(args + ["--out", str(out1)])
    va.main(args + ["--out", str(out2)])
    names = sorted(os.listdir(out1))
    assert names == sorted(os.listdir(out2)) == sorted(f"{n}.csv" for n in TABLES)
    for n in names:
        b = (out1 / n).read_bytes()
        assert b == (out2 / n).read_bytes() and b"\r" not in b, n
    p = pd.read_csv(out1 / "primary.csv").set_index("arm")
    assert set(p.index) == {"Z", "R", "F", "F2", "C", "N"}
    for arm, r in p.iterrows():                                          # diff is arm minus zero-shot, inside its CI
        assert r["diff"] == pytest.approx(r.macro_auc_arm - r.macro_auc_zero_shot, abs=2e-6), arm
        assert r.diff_lo <= r["diff"] <= r.diff_hi, arm
    assert p.loc["R", "moves"] and p.loc["R", "diff_lo"] > 0 and p.loc["R", "n_crops"] == 240
    assert p.loc["N", "n_crops"] == 60 and p.loc["F2", "n_crops"] == 60                # wave 1 only
    assert p.loc["C", "label_types"] == "NoCurbRamp" and p.loc["C", "n_crops"] == 120
    # the zero-shot reference is the mean of the two runs, not either run
    assert p.loc["R", "macro_auc_zero_shot"] == pytest.approx(_macro_of_mean(tmp_path), abs=2e-6)
    pt = pd.read_csv(out1 / "per_type.csv")
    assert (pt.auc_zero_shot_mean != pt.auc_1112).any() and (pt.auc_zero_shot_mean != pt.auc_z).any()
    assert {"auc_round3", "auc_production", "auc_gemma4-31b-fewshot8"} <= set(pt.columns)
    # the replicate row is Z minus 11-12
    z = pt[pt.arm == "Z"]
    assert p.loc["Z", "macro_auc_arm"] == pytest.approx(z.auc_z.mean(), abs=2e-6)
    assert p.loc["Z", "macro_auc_zero_shot"] == pytest.approx(z.auc_1112.mean(), abs=2e-6)
    # F2 minus F (F2 is the sharper one here)
    ff = pd.read_csv(out1 / "f_vs_f2.csv").iloc[0]
    assert ff.diff_f2_minus_f == pytest.approx(ff.macro_auc_f2 - ff.macro_auc_f, abs=2e-6) and ff.diff_f2_minus_f > 0
    # recall at 0.92 precision can only be at least the recall at 0.95
    ops = pd.read_csv(out1 / "operating_points.csv")
    assert (ops.recall_incorrect_p92 >= ops.recall_incorrect_p95).all()
    assert (ops.recall_incorrect_p92 > ops.recall_incorrect_p95).any()
    # C is sharp exactly where the wide crop was clipped
    clip = pd.read_csv(out1 / "twoscale_by_clipping.csv").set_index("wide_clipped")
    assert clip.loc[True, "auc_twoscale"] > clip.loc[False, "auc_twoscale"]
    num = (out1 / "primary.csv").read_text().splitlines()[1].split(",")
    assert all(len(x.split(".")[1]) <= 6 for x in num if x.replace(".", "").replace("-", "").isdigit() and "." in x)
    cov = pd.read_csv(out1 / "coverage.csv").set_index("arm")
    assert cov.loc["R", "wave"] == 2 and cov.loc["N", "wave"] == 1 and cov.loc["F2", "wave"] == 1
    cost = pd.read_csv(out1 / "cost.csv").set_index("leg")
    assert cost.loc[va.ARMS["R"], "est_cost_usd"] == pytest.approx(0.5)                # the pilot row is not counted
    assert cost.loc[va.ARMS["R"], "scoring_hours"] == pytest.approx(120 / 3600, abs=1e-6)    # cumulative wall_s: max
    pilot = pd.read_csv(out1 / "cost_pilot.csv").set_index("leg")
    assert list(pilot.index) == [va.ARMS["R"]] and pilot.loc[va.ARMS["R"], "est_cost_usd"] == pytest.approx(0.07)
    # every table equals the committed fixture (six decimals as written)
    for n in TABLES:
        got, want = pd.read_csv(out1 / f"{n}.csv"), pd.read_csv(os.path.join(FIXTURE, f"{n}.csv"))
        pd.testing.assert_frame_equal(got, want, check_exact=False, atol=2e-6, rtol=0, obj=n)
    va.main(["figures", "--out", str(out1)])
    for n in ("primary.svg", "per_type.svg"):
        assert b"\r" not in (out1 / n).read_bytes(), n                  # LF on every OS
    assert (out1 / "primary.png").exists() and (out1 / "per_type.png").exists()
