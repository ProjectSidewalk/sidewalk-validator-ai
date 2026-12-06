"""Tests for analysis/vlm_gemini_arms.py (#47): the pre-registered rule, the crop set, and byte-stable tables from a
synthetic tree of score files and ledgers (no model call, no network)."""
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


def test_doctests():
    res = doctest.testmod(va)
    assert res.failed == 0 and res.attempted > 0


def test_moves_needs_the_interval_and_both_single_run_signs():
    assert va.moves(0.01, 0.05, 0.02, 0.03) and va.moves(-0.05, -0.01, -0.02, -0.03)
    assert not va.moves(0.01, 0.05, 0.02, -0.01) and not va.moves(-0.01, 0.05, 0.02, 0.03)


def test_crop_set_is_wave_2_only_when_arm_and_z_cover_every_listed_crop():
    listed = pd.DataFrame({"label_uid": list("abcd"), "label_type": ["A", "A", "B", "B"]})
    assert va.crop_set(listed, set("abcd"), set("abcd"), {"a"}, ["A", "B"]) == (2, set("abcd"))
    assert va.crop_set(listed, set("abc"), set("abcd"), {"a", "c"}, ["A", "B"]) == (1, {"a", "c"})
    assert va.crop_set(listed, set("ab"), set("abcd"), {"a", "c"}, ["A"]) == (2, {"a", "b"})


def test_deployment_bootstrap_draws_whole_deployments_for_all_types_at_once():
    f = pd.DataFrame({"label_type": ["A"] * 4 + ["B"] * 4, "city": list("abab") * 2, "y": [0, 1, 1, 0] * 2,
                      "s": [0.1, 0.2, 0.9, 0.8, 0.1, 0.2, 0.9, 0.8]})
    b = va.deployment_bootstrap(f, ["s"], n_boot=50, seed=1)
    assert b.shape == (50, 1) and np.isfinite(b).all()


def _tree(tmp_path):
    """Listed held-out crops of two types over six deployments; zero-shot runs and arms with known signal."""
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
    y = (listed.label_class == "incorrect").values

    def leg(directory, noise, uids=None):
        os.makedirs(directory, exist_ok=True)
        for t in TYPES:
            g = listed[(listed.label_type == t)]
            if uids is not None:
                g = g[g.label_uid.isin(uids)]
            yy = (g.label_class == "incorrect").values
            p = np.clip(yy * 0.6 + 0.2 + rng.normal(0, noise, len(g)), 0, 1)
            vg.append_rows(str(directory / f"{t}.csv"), [{**{c: None for c in vg.SCORE_COLUMNS}, "label_uid": u,
                                                         "p_incorrect": float(q), "unscored_reason": ""}
                                                        for u, q in zip(g.label_uid, p)])
    leg(staging / va.ZS_1112, 0.5)
    leg(scores / va.ZS_Z, 0.5)
    leg(scores / va.ARMS["R"], 0.2)                                    # clearly better
    wave1 = set(listed.groupby("label_type").head(30).label_uid)
    leg(scores / va.ARMS["N"], 0.5, wave1)                              # wave 1 only
    for ref in va.REFERENCES:
        os.makedirs(staging / ref, exist_ok=True)
        for t in TYPES:
            g = listed[listed.label_type == t]
            pd.DataFrame({"label_uid": g.label_uid, "p_incorrect": (g.label_class == "incorrect") * 0.9}).to_csv(
                staging / ref / f"{t}.csv", index=False)
    sample = tmp_path / "sample"
    sample.mkdir()
    for t in TYPES:
        (sample / f"{t}.txt").write_text("".join(u + "\n" for u in sorted(wave1) if f":{t}" in u))
    cities = tmp_path / "cities.txt"
    cities.write_text("\n".join(CITIES) + "\n")
    ledger = tmp_path / "ledger.jsonl"
    with open(ledger, "w") as f:
        for leg_name, n in ((va.ZS_Z, 240), (va.ARMS["R"], 240), (va.ARMS["N"], 60)):
            for chunk in range(2):
                f.write(json.dumps({"leg": leg_name, "label_type": "CurbRamp", "run_id": "r1", "chunk": chunk,
                                    "experiment": va.EXPERIMENT, "n_calls": n // 2, "n_scored": n // 2,
                                    "n_unscored": 0, "n_failed": 0, "n_timeouts": 0, "input_tokens": 1000,
                                    "output_tokens": 10, "thinking_tokens": 100, "est_cost_usd": 0.25,
                                    "wall_s": 60.0 * (chunk + 1)}) + "\n")
    l1112 = tmp_path / "l1112.jsonl"
    l1112.write_text(json.dumps({"leg": va.ZS_1112, "label_type": "CurbRamp", "n_calls": 240, "n_scored": 240,
                                 "n_unscored": 0, "n_failed": 0, "input_tokens": 1, "output_tokens": 1,
                                 "thinking_tokens": 1, "est_cost_usd": 0.5, "wall_s": 100.0}) + "\n")
    return ["tables", "--arms-dir", str(scores), "--staging-dir", str(staging), "--data-root", str(root),
            "--cities-file", str(cities), "--sample-dir", str(sample), "--ledger", str(ledger),
            "--ledger-1112", str(l1112), "--n-boot", "200"]


def test_tables_are_byte_stable_and_read_the_rule(tmp_path):
    args = _tree(tmp_path)
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    va.main(args + ["--out", str(out1)])
    va.main(args + ["--out", str(out2)])
    names = sorted(os.listdir(out1))
    assert names == sorted(os.listdir(out2)) and "primary.csv" in names
    for n in names:
        b = (out1 / n).read_bytes()
        assert b == (out2 / n).read_bytes() and b"\r" not in b, n
    p = pd.read_csv(out1 / "primary.csv").set_index("arm")
    assert set(p.index) == {"Z", "R", "N"}
    assert p.loc["R", "moves"] and p.loc["R", "diff_lo"] > 0 and p.loc["R", "n_crops"] == 240
    assert p.loc["N", "n_crops"] == 60                                    # wave 1 only
    num = (out1 / "primary.csv").read_text().splitlines()[1].split(",")
    assert all(len(x.split(".")[1]) <= 6 for x in num if x.replace(".", "").replace("-", "").isdigit() and "." in x)
    cov = pd.read_csv(out1 / "coverage.csv").set_index("arm")
    assert cov.loc["R", "wave"] == 2 and cov.loc["N", "wave"] == 1
    cost = pd.read_csv(out1 / "cost.csv").set_index("leg")
    assert cost.loc[va.ARMS["R"], "est_cost_usd"] == pytest.approx(0.5)
    assert cost.loc[va.ARMS["R"], "scoring_hours"] == pytest.approx(120 / 3600, abs=1e-6)    # cumulative wall_s: max per run
    pt = pd.read_csv(out1 / "per_type.csv")
    assert {"auc_round3", "auc_production", "auc_gemma4-31b-fewshot8"} <= set(pt.columns)
    va.main(["figures", "--out", str(out1)])
    assert (out1 / "primary.png").exists() and (out1 / "per_type.svg").exists()
