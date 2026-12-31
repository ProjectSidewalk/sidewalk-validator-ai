"""publish_cards.py, the committed cards/ and the calibration report: every number is traced, and no wrong upload."""
import copy
import csv
import fnmatch
import hashlib
import importlib.util
import json
import os
import re
import shutil

import pytest

import hf_cards
import publish_cards as pc
import publish_to_hf as pub
from conftest import require_mlcroissant

REPO = pc.REPO
TYPES = pub.LABEL_TYPES
SOURCES = os.path.join(pc.CARDS, "sources")
ALL = [(k, t) for k in pc.KINDS for t in TYPES]
DATASETS = pc._read(SOURCES, "datasets.json")
OWN_CROPS = [t for t in TYPES if DATASETS[t]["holds_crops_of"] == t]
LISTS = {"public": set(pc.LEGACY_CITIES.values()) | {"tucson-az"}, "non_public_terms": {"atlantis-zz"}}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests

    def refuse(*a, **k):
        raise AssertionError("a test tried to use the network")
    monkeypatch.setattr(requests.Session, "request", refuse)


def _text(kind, t, name="README.md"):
    with open(os.path.join(pc.card_dir(kind, t), name), encoding="utf-8") as f:
        return f.read()


def _report_module():
    spec = importlib.util.spec_from_file_location("model_calibration_report",
                                                  os.path.join(REPO, "analysis", "model_calibration_report.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- the committed files are what the sources say ---------------------------------------------------------------------

@pytest.mark.parametrize("kind,t", ALL)
def test_committed_cards_equal_a_fresh_render(kind, t):
    fresh = pc.render_one(kind, t)
    assert sorted(os.listdir(pc.card_dir(kind, t))) == sorted(fresh)
    for name, text in fresh.items():
        assert _text(kind, t, name) == text, name


def test_committed_calibration_report_equals_a_fresh_one():
    with open(os.path.join(REPO, "docs", "model-calibration-2026-12.md"), encoding="utf-8") as f:
        assert f.read() == _report_module().report_text()


@pytest.mark.parametrize("t", TYPES)
def test_published_metrics_agree_with_the_retrain_report(t):
    metrics = pc._read(SOURCES, t.lower(), "metrics.json")
    with open(os.path.join(REPO, "docs", "retrain-2026-10", "headline.csv"), newline="") as f:
        rows = {r["split"]: r for r in csv.DictReader(f) if r["label_type"] == t}
    for split in ("test", "test_heldout"):
        assert metrics[split]["n"] == int(rows[split]["n"])
        for key in ("auc", "accuracy", "balanced_accuracy"):
            assert metrics[split][key] == pytest.approx(float(rows[split][key]), abs=1e-9)


def test_split_sizes_must_agree_between_the_two_sources(tmp_path):
    shutil.copytree(SOURCES, tmp_path / "s")
    path = tmp_path / "s" / "obstacle" / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["test"]["n"] += 1
    path.write_text(json.dumps(metrics))
    with pytest.raises(pub.PublishError, match="split sizes"):
        pc.model_context("Obstacle", str(tmp_path / "s"))


# --- failure modes ----------------------------------------------------------------------------------------------------

def test_failure_modes_type_no_result_by_hand():
    """A digit in the text itself (outside a {placeholder}) must be a name or a statistic's definition."""
    with open(hf_cards.FAILURE_MODES_FILE, encoding="utf-8") as f:
        doc = json.load(f)
    items = doc["first"] + doc["last"] + [i for v in doc["by_type"].values() for i in v]
    assert set(doc["by_type"]) == set(TYPES)
    for i in items:
        assert set(re.findall(r"{(\w+)}", i["text"])) == set(i["values"])
        assert not re.search(r"\d", re.sub(r"{\w+}|95% CI", "", i["text"])), i["text"]


def test_failure_modes_cover_the_known_weak_spots():
    surface = " ".join(hf_cards.failure_modes("SurfaceProblem"))
    assert "0.90 on `test` to 0.71" in surface and "0.54 for `brick/cobblestone`" in surface
    assert "outside the US scored AUC 0.61" in surface
    assert ("precision of 0.89 when reweighted to the deployment prior and 0.75 as counted (45 of 178 votes wrong), both "
            "below the 0.92 gate") in surface
    assert ("0.62 reweighted against 0.37 as counted (34 of 54 votes wrong), 0.80 against 0.60 (2 of 5 wrong) and 0.97 "
            "against 0.92 (9 of 119 wrong)") in surface
    assert "does let its gated `correct` verdicts vote" in surface
    obstacle = " ".join(hf_cards.failure_modes("Obstacle"))
    assert ("precision of 0.97 when reweighted to the deployment prior, but only 0.90 as counted (34 of 325 votes wrong), "
            "which is below the 0.92 gate") in obstacle
    assert ("0.74 reweighted against 0.43 as counted (12 of 21 votes wrong) and 0.89 against 0.69 (11 of 35 wrong)") in obstacle
    assert ("right 64% of the time on the held-out deployments (32 votes, reweighted to the deployment prior)"
            in " ".join(hf_cards.failure_modes("Crosswalk")))
    for t in TYPES:
        text = _text("model", t)
        assert "New countries:" in text and "Google Street View" in text and "What the scores were measured on" in text


@pytest.mark.parametrize("where,match", [({"label_type": "$type"}, "2 rows match"),
                                         ({"label_type": "$type", "split": "nope"}, "0 rows match")])
def test_a_pointer_must_name_exactly_one_row(where, match):
    spec = {"file": "docs/retrain-2026-10/headline.csv", "where": where, "column": "auc", "format": ".2f"}
    with pytest.raises(ValueError, match=match):
        hf_cards.sourced_value(spec, "CurbRamp")


def test_a_blank_source_cell_is_refused():
    spec = {"file": "docs/retrain-2026-10/hard.csv", "where": {"label_type": "$type"}, "column": "auc_lo", "format": ".2f"}
    with pytest.raises(ValueError, match="no number"):
        hf_cards.sourced_value(spec, "CurbRamp")


def test_the_model_card_still_flags_what_nobody_filled_in():
    card = hf_cards.model_card(pc.model_context("CurbRamp"))
    assert "TODO: per-label-type failure modes" in card and "TODO: dataset not staged" in card


FAILURE_NUMBERS = {
    "CurbRamp": "0.97 0.91 0.060 0.034 0.091 0.84 0.82 284 116 168 61% 0.48 23 22 64,465 452 166",
    "NoCurbRamp": "0.93 0.88 0.052 0.023 0.082 0.86 0.80 125 4 121 83% 0.64 0.53 0.75 90 64,465 452 166",
    "Obstacle": "0.88 0.87 0.015 0.010 0.040 0.79 0.67 993 83 910 75% 0.97 0.90 34 325 0.92 0.74 0.43 12 21 0.89 0.69 11 35 0.92 0.40 47 35 83% 1.0 46% "
                "64,465 452 166",
    "SurfaceProblem": "0.90 0.71 0.185 0.147 0.225 0.68 0.61 356 142 214 72% 0.89 0.75 45 178 0.92 0.62 0.37 34 54 0.80 0.60 2 5 "
                      "0.97 0.92 9 119 "
                      "0.54 288 93% 0.61 80 0.46 68 64,465 452 166",
    "Crosswalk": "0.98 0.94 0.039 0.004 0.085 0.95 0.89 45 29 16 79% 138 0.90 0.98 64% 32 64,465 452 166"}
"""Every number of each card's failure modes, in order, typed by hand from the result tables."""


@pytest.mark.parametrize("t", TYPES)
def test_failure_mode_numbers_are_the_right_cells(t):
    """A pointer aimed at a neighbouring column still renders; only a second reading of the tables sees it."""
    text = " ".join(hf_cards.failure_modes(t)).replace("95% CI", "")
    assert re.findall(r"\d[\d,.]*\d%?|\d%?", text) == FAILURE_NUMBERS[t].split()


@pytest.mark.parametrize("t", TYPES)
def test_sources_are_as_fetched(t):
    """A number changed by hand in a committed source, then re-rendered, would otherwise pass as published."""
    recorded = pc._read(SOURCES, "models.json")[t]["sha256_of_committed_file"]
    assert set(recorded) == set(pc.MODEL_SOURCES)
    for name, sha in recorded.items():
        with open(os.path.join(SOURCES, t.lower(), name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == sha, name


def test_held_out_deployments_are_the_ones_the_retrain_scored():
    with open(os.path.join(REPO, "docs", "retrain-2026-10", "gate_per_city.csv"), newline="") as f:
        cities = {r["city"] for r in csv.DictReader(f) if r["split"] == "test_heldout"}
    named = set(pc.HELD_OUT["heldout_cities"])
    assert named < cities and len(cities - named) == pc.HELD_OUT["n_non_public_heldout"]


@pytest.mark.parametrize("t", ("Obstacle", "SurfaceProblem"))
def test_counted_votes_agree_with_the_two_retrain_tables(t):
    """The pooled counts on the card are sums over the held-out deployments: the retrain report's own total must match,
    and the counted precision beside each reweighted one must be the one its counts give."""
    folder = os.path.join(REPO, "docs", "retrain-2026-10")
    with open(os.path.join(folder, "gate_per_city.csv"), newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r["label_type"], r["prior"], r["split"]) == (t, "file", "test_heldout")]
    with open(os.path.join(folder, "calibration.csv"), newline="") as f:
        total = next(int(r["agree_heldout_n"]) for r in csv.DictReader(f) if r["label_type"] == t)
    assert len(rows) == 3 and sum(int(r["gated"]) for r in rows) == total
    for r in rows:
        assert float(r["precision_raw"]) == pytest.approx(1 - int(r["n_wrong"]) / int(r["gated"]))


def test_a_sum_adds_every_matching_row_and_needs_one(tmp_path):
    spec = {"file": "docs/retrain-2026-10/gate_per_city.csv", "column": "n_wrong", "format": ",d", "sum": True,
            "where": {"label_type": "$type", "prior": "file", "split": "test_heldout"}}
    assert hf_cards.sourced_value(spec, "Obstacle") == "34"
    assert hf_cards.sourced_value(dict(spec, right_of="gated", format=".4f"), "Obstacle") == f"{291 / 325:.4f}"
    with pytest.raises(ValueError, match="0 rows match"):
        hf_cards.sourced_value(dict(spec, where={"label_type": "nope"}), "Obstacle")
    with pytest.raises(ValueError, match="right_of needs"):
        hf_cards.sourced_value(dict(spec, right_of="gated", sum=False, where=dict(spec["where"], city="tucson-az")), "Obstacle")
    for total in (0, -4):
        (tmp_path / "t.csv").write_text(f"n_wrong,gated\n0,{total}\n")
        with pytest.raises(ValueError, match="total above 0"):
            hf_cards.sourced_value(dict(spec, file="t.csv", where={}, right_of="gated"), "Obstacle", base=str(tmp_path))


# --- wording and thresholds of the model cards ------------------------------------------------------------------------

@pytest.mark.parametrize("th,text", [(None, "n/a"), (0.9995809197425842, "0.9996"), (0.0003757569065783173, "0.0004"),
                                     (0.9999861717224121, "0.999986"), (0.9999983310699463, "0.9999983"),
                                     (0.9999998807907104, "0.99999988"), (0.999864, "0.9999"), (1.0, "1")])
def test_a_threshold_below_one_never_prints_as_one(th, text):
    assert hf_cards.fmt_threshold(th) == text


@pytest.mark.parametrize("t", TYPES)
def test_recall_table_thresholds_can_be_told_apart(t):
    """Two different thresholds of one row print differently, and none under 1 prints as 1."""
    metrics = pc._read(SOURCES, t.lower(), "metrics.json")
    section = _text("model", t).split("Recall at precision on the test split")[1].split("## Calibration")[0]
    assert "1.0000" not in section
    assert "achieves it, rounded to nearest;" in section        # so it can print just below the exact value
    for cls, table in metrics["test"]["recall_at_precision"].items():
        row = next(line for line in section.splitlines() if line.startswith(f"| {cls} |"))
        shown = re.findall(r"([\d.]+) \(≥ ([\d.]+|n/a)\)", row)
        cells = [table[level] for level in ("0.90", "0.92", "0.95", "0.99")]
        assert [r for r, _ in shown] == [f"{c['recall']:.3f}" for c in cells]
        pairs = {(c["threshold"], s) for c, (_, s) in zip(cells, shown)}
        assert len({a for a, _ in pairs}) == len({b for _, b in pairs}) == len(pairs)
        for exact, s in pairs:
            assert (s == "n/a") if exact is None else ((float(s) < 1) == (exact < 1) and abs(float(s) - exact) <= 5e-5)


@pytest.mark.parametrize("t", TYPES)
def test_hard_slice_is_an_earlier_models_errors(t):
    """The list was made from production votes before round 3 (docs/retrain-2026-10.md), not from this model's errors."""
    text = _text("model", t)
    assert "rows an earlier deployed model got wrong" in text and "rows the deployed model got wrong" not in text


def test_the_warning_notice_names_both_revisions():
    text = _text("dataset", "CurbRamp")
    own, other = DATASETS["CurbRamp"]["revision"][:7], DATASETS["Crosswalk"]["revision"][:7]
    assert own != other
    assert f"this repo's revision `{own}` with that repo's `{other}`" in text
    assert "Every crop matches" in text and "Every file matches" not in text


def test_the_warning_notice_needs_equal_content_hashes(monkeypatch):
    """The other dataset may be uploaded again with the same crops under other paths: the live crops then still match by
    sha256, and only the content hash shows that "by path and sha256" is no longer true."""
    changed = copy.deepcopy(DATASETS)
    changed["Crosswalk"].update(content_hash="0" * 64, revision="1" * 40)
    real = pc._read
    monkeypatch.setattr(pc, "_read", lambda *p: changed if p[-1] == "datasets.json" else real(*p))
    hashes = {t: {f"{DATASETS[t]['holds_crops_of']}{i}" for i in range(4)} for t in TYPES}
    assert pc.content_problems("CurbRamp", changed, hashes, ["README.md"]) == []
    with pytest.raises(pub.PublishError, match="content hash"):
        pc.render_one("dataset", "CurbRamp")


# --- calibration report -----------------------------------------------------------------------------------------------

def _report(*rows):
    keys = ("bin_lo", "bin_hi", "n", "weight", "predicted", "observed", "se")
    return {"eval": {"correct": {"reliability": [dict(zip(keys, r)) for r in rows]}}}


def test_calibration_gap_sign_and_limit():
    m = _report_module()
    df = m.bins(_report((.5, .6, 50, 1, .80, .90, .04), (.6, .7, 50, 1, .80, .87, .04), (.7, .8, 9, 1, .80, .70, .04)), "correct")
    assert df.gap.round(3).tolist() == [-.1, -.07, .1]            # negative: the map promises too little
    assert df.within.tolist() == [False, True, False]             # 2.5, 1.75 and 2.5 standard errors
    assert df.counted.tolist() == [True, True, False]
    assert "promises 0.023 less than was observed" in m.reading(df, "Agree")
    assert (m.misses(df), m.misses(df, n_looks=36), m.misses(df, inflate=2)) == (2, 0, 0)


def test_calibration_report_gives_the_whole_picture():
    text = _report_module().report_text()
    for said in ("promises less than was observed in 35", "standard errors in 18, and the map promises too much in none",
                 "17 of them also promise too little", "| 1 | 17 | 11 |", "| 2 | 12 | 5 |", "| 3 | 10 | 4 |", "| 5 | 5 | 2 |",
                 "SurfaceProblem, 0.907 on 128 votes", "range from 0.62 to 0.97", "5 of the 15 held-out"):
        assert said in text, said
    assert "tucson" not in text and "seattle" not in text


# --- dataset facts and Croissant --------------------------------------------------------------------------------------

@pytest.mark.parametrize("t", OWN_CROPS)
def test_croissant_validates_with_mlcroissant(t):
    require_mlcroissant()
    ok, _, warnings = pub.validate_croissant(os.path.join(pc.card_dir("dataset", t), "croissant.json"))
    assert ok and all("license" in w for w in warnings), warnings


def test_mlcroissant_rejects_a_broken_file(tmp_path):
    require_mlcroissant()
    doc = pc.dataset_croissant("Obstacle")
    doc["recordSet"][0]["field"][0]["source"]["fileSet"]["@id"] = "nowhere"
    path = tmp_path / "croissant.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(pub.PublishError, match="does not validate"):
        pub.validate_croissant(str(path))


@pytest.mark.parametrize("t", OWN_CROPS)
def test_croissant_describes_the_real_paths(t):
    doc = json.loads(_text("dataset", t, "croissant.json"))
    glob = next(d["includes"] for d in doc["distribution"] if d["@type"] == "cr:FileSet")
    assert fnmatch.fnmatchcase("train/correct/a_1.webp", glob)
    assert not any(fnmatch.fnmatchcase(p, glob) for p in ("README.md", "croissant.json", "a_1.webp"))
    regex = {f["name"]: f["source"]["transform"]["regex"] for f in doc["recordSet"][0]["field"]
             if "transform" in f["source"]}
    assert re.match(regex["split"], "train/correct/a_1.webp").group(1) == "train"
    assert re.match(regex["label_class"], "train/correct/a_1.webp").group(1) == "correct"
    for text in (doc["description"], _text("dataset", t)):
        assert "Records cannot be loaded" in text


def test_mlcroissant_still_cannot_read_webp_from_a_repo(tmp_path):
    """If a newer version can, the sentence on the cards is out of date."""
    mlc = require_mlcroissant()
    image = tmp_path / "repo" / "train" / "correct" / "a_1.webp"
    image.parent.mkdir(parents=True)
    from PIL import Image
    Image.new("RGB", (8, 8)).save(image)
    path = os.path.join(pc.card_dir("dataset", "Obstacle"), "croissant.json")
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    dataset = mlc.Dataset(jsonld=path, mapping={"repo": str(tmp_path / "repo")})
    with pytest.raises(Exception) as e:
        next(iter(dataset.records("crops")))
    assert "Read(crop-files)" in str(e.value) and "encoding formats" in str(e.value.__cause__)


@pytest.mark.parametrize("t", OWN_CROPS)
def test_dataset_card_states_the_selection_rule_and_the_real_share(t):
    text = _text("dataset", t)
    assert "Disagree count exceeds its Agree count by more than 1," in text
    assert "Agree count exceeds its Disagree count by more than 2." in text
    share = {"NoCurbRamp": "58.0%", "Obstacle": "57.7%", "SurfaceProblem": "60.5%", "Crosswalk": "53.9%"}[t]
    assert f"In the published files {share} are `correct`, not 55%" in text


@pytest.mark.parametrize("t", OWN_CROPS)
def test_dataset_files_treat_the_file_name_as_the_key(t):
    for name in ("README.md", "croissant.json"):
        text = _text("dataset", t, name)
        assert not re.search(r"public deployment|label_id|/v3/api|/tree/|/commit/", text), name
    assert f"| other deployments | {DATASETS[t]['n_other_crops']:,} |" in _text("dataset", t)


def test_curbramp_gets_a_warning_and_no_croissant():
    assert os.listdir(pc.card_dir("dataset", "CurbRamp")) == ["README.md"]
    text = _text("dataset", "CurbRamp")
    assert "Do not use this dataset for CurbRamp" in text and "**Crosswalk** crops" in text
    with pytest.raises(pub.PublishError, match="holds Crosswalk crops"):
        pc.dataset_croissant("CurbRamp")
    assert DATASETS["CurbRamp"]["content_hash"] == DATASETS["Crosswalk"]["content_hash"]


def _crop(path, sha):
    return {"path": path, "sha256": sha, "size": 10}


def test_dataset_facts_count_other_prefixes_together():
    facts = pc.dataset_facts({"sha": "abc", "files": [
        _crop("train/correct/sea_1.webp", "a"), _crop("val/incorrect/atlantis_2.webp", "b"),
        _crop("test/correct/cliffside_park_3.webp", "a"), {"path": ".gitattributes", "size": 5}]})
    assert facts["n"] == 3 and facts["n_distinct_images"] == 2
    assert facts["cities"] == {"cliffside-park-nj": 1, "seattle-wa": 1}
    assert facts["n_other_crops"] == 1
    assert "atlantis" not in json.dumps(facts)


def test_content_hash_is_the_publishers(tmp_path):
    for rel in ("test/correct/b_2.webp", "test/correct/a_1.webp"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(rel.encode())
    rels = ["test/correct/a_1.webp", "test/correct/b_2.webp"]
    files = [_crop(r, pub.sha256_file(str(tmp_path / r))) for r in reversed(rels)]
    assert pc.content_hash(files) == pub.write_sha256sums(str(tmp_path), rels)


@pytest.mark.parametrize("t", TYPES)
def test_dataset_counts_add_up(t):
    d = DATASETS[t]
    assert sum(sum(c.values()) for c in d["counts"].values()) == d["n"]
    assert sum(d["cities"].values()) + d["n_other_crops"] == d["n"]


# --- push -------------------------------------------------------------------------------------------------------------

class FakeHub:
    """Live repos at the recorded revisions, with four stand-in crops per dataset; CurbRamp's equal Crosswalk's."""

    def __init__(self, monkeypatch):
        self.crops = {t: [_crop(f"test/correct/sea_{i}.webp", f"{DATASETS[t]['holds_crops_of']}{i}")
                          for i in range(4)] for t in TYPES}
        recorded = {k: pc.recorded_facts(k) for k in pc.KINDS}
        for t in TYPES:
            recorded["dataset"][t]["content_hash"] = pc.content_hash(self.crops[t])
        self.shas = {pc.repo_id(k, t)[0]: recorded[k][t]["revision"] for k, t in ALL}
        self.commits = []
        monkeypatch.setattr(pc, "recorded_facts", recorded.get)
        monkeypatch.setattr(pub, "commit_push", lambda api, plan, message: self.commits.append(plan))

    def lister(self, repo_type, repo):
        files = next((self.crops[t] for t in TYPES if pub.dataset_repo_id(t) == repo), [])
        return {"sha": self.shas[repo], "files": files}

    def push(self, kinds=pc.KINDS, types=TYPES, yes=True, lists=LISTS):
        return pc.push(kinds, types, yes=yes, lists=lists, api=object(), lister=self.lister)


@pytest.fixture
def hub(monkeypatch):
    return FakeHub(monkeypatch)


def test_push_is_a_dry_run_by_default(hub, capsys):
    hub.push(yes=False)
    assert hub.commits == [] and "dry run; add --yes" in capsys.readouterr().out
    assert pc.push.__defaults__[0] is False


@pytest.mark.parametrize("flags,n", [([], 0), (["--yes"], 15)])
def test_the_command_line_uploads_only_with_yes(hub, monkeypatch, tmp_path, flags, n):
    monkeypatch.setattr(pub, "_hf_api", lambda required=False: object())
    monkeypatch.setattr(pub, "authenticated_listing", lambda api, repo_type, repo: hub.lister(repo_type, repo))
    monkeypatch.setattr(pub, "fetch_repo_listing", hub.lister)
    cities = tmp_path / "cities.json"
    cities.write_text(json.dumps({k: sorted(v) for k, v in LISTS.items()}))
    assert pc.main(["push", "--public-cities", str(cities), *flags]) == 0
    assert len(hub.commits) == n


@pytest.mark.parametrize("terms", [set(), {""}, {"Zz"}])
@pytest.mark.parametrize("yes", [False, True])
def test_push_refuses_when_there_are_no_names_to_look_for(hub, monkeypatch, terms, yes):
    monkeypatch.setattr(pub, "_known_private", set())
    with pytest.raises(pub.PublishError, match="names to keep out is empty"):
        hub.push(("model",), ("Obstacle",), yes=yes, lists=dict(LISTS, non_public_terms=terms))
    assert hub.commits == []


def test_a_plain_city_file_is_refused(hub, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(pub, "_known_private", set())
    monkeypatch.setattr(pub, "fetch_repo_listing", hub.lister)
    cities = tmp_path / "cities.txt"
    cities.write_text("\n".join(sorted(LISTS["public"])))
    assert pc.main(["push", "--public-cities", str(cities)]) == pub.EXIT_ERROR
    assert "names to keep out is empty" in capsys.readouterr().err


def test_a_hub_failure_part_way_says_what_was_sent(hub, monkeypatch):
    repos = [pub.model_repo_id(t) for t in TYPES]

    def commit(api, plan, message):
        if plan["repo_id"] == repos[2]:
            raise OSError("503 from the Hub")
        hub.commits.append(plan)
    monkeypatch.setattr(pub, "commit_push", commit)
    with pytest.raises(pub.RemoteError) as e:
        hub.push(("model",))
    assert [p["repo_id"] for p in hub.commits] == repos[:2]
    text = str(e.value)
    assert f"Committed: {repos[0]}, {repos[1]}. Failed: {repos[2]} (" in text and "503 from the Hub" in text
    assert f"Not tried: {repos[3]}, {repos[4]}." in text
    assert re.findall(r"--what model --label_type (\w+) --yes", text) == list(TYPES[2:])


def test_push_sends_card_files_only_and_deletes_nothing(hub):
    hub.push()
    assert len(hub.commits) == 15
    for plan in hub.commits:
        assert {p for p, _ in plan["files"]} <= {"README.md", "croissant.json"} and plan["deletes"] == []
        assert plan["listing"]["sha"] == hub.shas[plan["repo_id"]]


def test_push_refuses_optimizer_state_and_any_other_file(hub, monkeypatch, tmp_path):
    shutil.copytree(pc.CARDS, tmp_path / "cards")
    monkeypatch.setattr(pc, "card_dir", lambda k, t, out=None: str(tmp_path / "cards" / k / t.lower()))
    (tmp_path / "cards" / "model" / "obstacle" / "optimizer.pt").write_bytes(b"x")
    with pytest.raises(pub.PublishError, match="optimizer.pt is not a card file"):
        hub.push(("model",), ("Obstacle", "Crosswalk"))
    assert hub.commits == []


@pytest.mark.parametrize("edit,match", [(lambda s: s + "\nEdited.\n", "differs from a fresh render"),
                                        (lambda s: s + "\nTODO: later\n", "TODO:"),
                                        (lambda s: s + "\nAtlantis-ZZ\n", "private-deployment name")])
def test_push_refuses_a_changed_card(hub, monkeypatch, tmp_path, edit, match):
    shutil.copytree(pc.CARDS, tmp_path / "cards")
    monkeypatch.setattr(pc, "card_dir", lambda k, t, out=None: str(tmp_path / "cards" / k / t.lower()))
    path = tmp_path / "cards" / "model" / "obstacle" / "README.md"
    path.write_text(edit(path.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(pub.PublishError, match=match):
        hub.push(("model",), ("Obstacle",))
    assert hub.commits == []


def test_push_refuses_a_repo_that_moved_on(hub):
    hub.shas[pub.model_repo_id("Obstacle")] = "f" * 40
    with pytest.raises(pub.PublishError, match="live repo is at fffffff"):
        hub.push(("model",), ("Obstacle",))


def test_push_refuses_crops_the_card_does_not_describe(hub):
    hub.crops["Obstacle"] = [_crop("test/correct/sea_9.webp", "other9")]
    with pytest.raises(pub.PublishError, match="not the ones the card describes"):
        hub.push(("dataset",), ("Obstacle",))


def test_push_refuses_a_dataset_that_holds_another_types_crops(hub):
    """The CurbRamp fault again, in another repo and not recorded: even asking for one type compares all five."""
    hub.crops["Obstacle"] = hub.crops["SurfaceProblem"]
    for t in ("Obstacle", "SurfaceProblem"):
        with pytest.raises(pub.PublishError, match="neither is recorded as the copy"):
            hub.push(("dataset",), (t,))
    assert hub.commits == []


@pytest.mark.parametrize("yes", [False, True])
def test_push_refuses_when_another_dataset_cannot_be_listed(hub, yes):
    """Without that listing nobody can say whether the crops are a copy of its crops, so the check may not pass."""
    lister = hub.lister
    gone = pub.dataset_repo_id("SurfaceProblem")
    hub.lister = lambda repo_type, repo: None if repo == gone else lister(repo_type, repo)
    with pytest.raises(pub.PublishError, match=f"{gone} cannot be listed"):
        hub.push(("dataset",), ("Obstacle",), yes=yes)
    with pytest.raises(pub.PublishError, match="cannot be listed"):
        hub.push(yes=yes)
    assert hub.commits == []
    hub.push(("model",), ("Obstacle",), yes=yes)                # a model card needs no dataset listing
    assert len(hub.commits) == int(yes)


def test_content_check_on_the_recorded_copy():
    hashes = {t: {f"{DATASETS[t]['holds_crops_of']}{i}" for i in range(4)} for t in TYPES}
    assert pc.content_problems("CurbRamp", DATASETS, hashes, ["README.md"]) == []
    assert pc.content_problems("Crosswalk", DATASETS, hashes, ["README.md", "croissant.json"]) == []
    assert "only the warning notice" in pc.content_problems("CurbRamp", DATASETS, hashes,
                                                            ["README.md", "croissant.json"])[0]
    unrecorded = copy.deepcopy(DATASETS)
    unrecorded["CurbRamp"]["holds_crops_of"] = "CurbRamp"
    assert pc.content_problems("CurbRamp", unrecorded, hashes, ["README.md"])
    hashes["CurbRamp"] = {"real1", "real2"}                     # the real curb ramps arrived: the notice is out of date
    assert "do not match Crosswalk" in pc.content_problems("CurbRamp", DATASETS, hashes, ["README.md"])[0]


def test_a_partial_copy_counts_as_a_copy():
    """Six shared crops of a hundred, over the publisher's 5% limit; four are not."""
    def hashes(shared):
        return {"Obstacle": {f"o{i}" for i in range(100)},
                "SurfaceProblem": {f"o{i}" for i in range(shared)} | {f"s{i}" for i in range(100 - shared)}}
    assert pc.find_copies(hashes(6)) == {("Obstacle", "SurfaceProblem")} and pc.find_copies(hashes(4)) == set()
    assert "neither is recorded" in pc.content_problems("Obstacle", DATASETS, hashes(6), ["README.md"])[0]


def test_a_crop_without_a_hash_stops_the_comparison():
    with pytest.raises(pub.PublishError, match="no sha256"):
        pc.crops_in([{"path": "test/correct/sea_1.webp", "size": 1, "sha256": None}])


def test_cards_and_sources_hold_no_email_or_user_id():
    pattern = re.compile(r"[\w.+-]+@[\w-]+\.\w+|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
    for folder, _, names in os.walk(pc.CARDS):
        for name in names:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                assert not pattern.search(f.read()), name


def test_no_card_file_is_gitignored():
    """On a case-insensitive file system the root rule ``CurbRamp`` also hides ``cards/model/curbramp/``."""
    import subprocess
    if not os.path.exists(os.path.join(REPO, ".git")):
        pytest.skip("not a git checkout")
    files = [os.path.relpath(os.path.join(d, n), REPO) for d, _, names in os.walk(pc.CARDS) for n in names]
    r = subprocess.run(["git", "-c", "core.ignorecase=true", "check-ignore", "--no-index", *files], cwd=REPO,
                       capture_output=True, text=True)
    assert r.returncode == 1 and not r.stdout, r.stdout or r.stderr


@pytest.mark.parametrize("t", pub.LABEL_TYPES)
def test_model_card_front_matter_does_not_claim_the_linked_dataset(t):
    """The body says the public dataset is not this model's training data, so the metadata may not say it is."""
    front, body = pc.model_readme(t).split("---\n", 2)[1:]
    assert "training data" in body and f"dataset-{t.lower()}" not in front


def test_the_every_deployment_claim_is_only_for_the_published_retrain():
    assert "every deployment" not in hf_cards._imagery_failure_mode({"gsv": 10})

