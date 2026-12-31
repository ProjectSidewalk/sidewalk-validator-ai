"""Cards for the repos already on Hugging Face: render them from committed sources, and upload only them.

``publish_to_hf.py`` stages a whole model or dataset with its card and needs the weights or the crops. This script is
for the repos as they are today, and never uploads anything but ``README.md`` and ``croissant.json``:

* ``model/<type>``: the five round-3 validators, card rebuilt with the known failure modes;
* ``dataset/<type>``: the five 2025-08 datasets, which have no card. CurbRamp holds the Crosswalk crops (issue #7), so
  it gets a warning notice and no Croissant file;
* ``onnx/<type>``: the five small ONNX models of 2025-04, which have no card.

Three steps::

    python publish_cards.py fetch                      # public Hub API -> cards/sources/ (no images, no weights)
    python publish_cards.py render                     # cards/sources/ + docs/ -> cards/{model,dataset,onnx}/ (offline)
    python publish_cards.py push --public-cities F     # dry run: what would change, and every reason to refuse
    python publish_cards.py push --label_type Crosswalk --what dataset --yes      # one commit per repo

``push`` refuses when a committed card differs from a fresh render or has a ``TODO:``, when the live repo is not at the
revision the card describes, when a dataset's crops belong to another label type, when one of the five datasets cannot be
listed (its crops could not be compared), when a file other than the two above would be sent, when a card holds a name
from the list of names to keep out, and when that list is empty. It only adds or replaces those two files.
Issues: https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/2 and /7.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys

import hf_cards
import hf_croissant
import publish_to_hf as pub

REPO = os.path.dirname(os.path.abspath(__file__))
CARDS = os.path.join(REPO, "cards")
KINDS = ("model", "dataset", "onnx")
ALLOWED = ("README.md", "croissant.json")
"""The only files ``push`` may send. Optimizer state, weights and crops cannot be among them."""

MODEL_SOURCES = ("metrics.json", "confidence_precision_map.json", "calibration_report.json", "training_run.json",
                 "trainer_state.json")
HELD_OUT = {"heldout_cities": ["tucson-az"], "n_non_public_heldout": 2}
"""Round 3's held-out deployments (docs/retrain-2026-10.md, "What round 3 is")."""
TINY_NAMES = {"CurbRamp": "curb_ramp", "NoCurbRamp": "no_curb_ramp", "Obstacle": "obstacle",
              "SurfaceProblem": "surface_problem", "Crosswalk": "crosswalk"}

LEGACY_CITIES = {"amsterdam": "amsterdam", "blackhawk_hills": "blackhawk-hills-il", "cdmx": "cdmx",
                 "chicago": "chicago-il", "cliffside_park": "cliffside-park-nj", "columbus": "columbus-oh",
                 "knox": "knox-oh", "la_piedad": "la-piedad", "mendota": "mendota-il", "newberg": "newberg-or",
                 "oradell": "oradell-nj", "pittsburgh": "pittsburgh-pa", "sea": "seattle-wa", "spgg": "spgg",
                 "st_louis": "st-louis-mo", "teaneck": "teaneck-nj"}
"""Prefix of a 2025-08 crop name -> the deployment named on the card. Other prefixes are counted together."""

DATASET_NOTE = ("holds an earlier selection (uploaded 2025-08-16), **not** the data this model was trained on, which has "
                "not been published.")
DATASET_NOTE_CURBRAMP = ("is **not** this model's training data: by mistake it holds a copy of the Crosswalk crops "
                         "(issue #7). The data this model was trained on has not been published.")


def _read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return json.load(f)


def _dump(obj):
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def repo_id(kind, label_type):
    """The Hub id and Hub repo type of one card's repo."""
    if kind == "model":
        return pub.model_repo_id(label_type), "model"
    if kind == "dataset":
        return pub.dataset_repo_id(label_type), "dataset"
    return f"projectsidewalk/quantized_{TINY_NAMES[label_type]}_dinov2_tiny_onnx", "model"


# ---------------------------------------------------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------------------------------------------------

def content_hash(files):
    """The content hash ``publish_to_hf`` would give these crops (sha256 of the ``SHA256SUMS`` text), from a listing.

    >>> content_hash([{"path": "test/correct/a_1.webp", "sha256": "00"}])[:8]
    '0f5721d6'
    """
    text = "".join(f"{f['sha256']}  {f['path']}\n" for f in sorted(files, key=lambda f: f["path"]))
    return hashlib.sha256(text.encode()).hexdigest()


def crops_in(files):
    """The crop entries of a listing; raises if one has no sha256."""
    crops = [f for f in files if pub._is_crop_path(f["path"], remote=True)]
    if any(not f.get("sha256") for f in crops):
        raise pub.PublishError("a crop in the listing has no sha256; its content cannot be identified")
    return crops


def dataset_facts(listing):
    """What a 2025-08 dataset card says about its files, from the public listing alone."""
    crops = crops_in(listing["files"])
    counts, cities, n_other = {}, {}, 0
    for f in crops:
        split, cls, name = f["path"].split("/")
        counts.setdefault(split, dict.fromkeys(pub.CLASSES, 0))[cls] += 1
        prefix = name.rsplit("_", 1)[0]
        if prefix in LEGACY_CITIES:
            cities[LEGACY_CITIES[prefix]] = cities.get(LEGACY_CITIES[prefix], 0) + 1
        else:
            n_other += 1
    return {"revision": listing["sha"], "n": len(crops), "n_distinct_images": len({f["sha256"] for f in crops}),
            "bytes": sum(f["size"] for f in crops), "content_hash": content_hash(crops),
            "counts": {s: counts[s] for s in ("train", "val", "test")}, "cities": dict(sorted(cities.items())),
            "n_other_crops": n_other}


def find_copies(hashes):
    """``{(a, b)}``, each unordered pair of label types once, whose crop sets overlap beyond ``pub.OVERLAP_LIMIT``."""
    types = list(hashes)
    return {(a, b) for i, a in enumerate(types) for b in types[i + 1:]
            if pub.overlap_fraction(hashes[a], hashes[b]) > pub.OVERLAP_LIMIT}


def trim(name, obj):
    """The part of a published file the card reads: no per-city metrics, no training log."""
    if name == "metrics.json":
        return {k: v for k, v in obj.items() if k not in ("per_city", "slices")}
    if name == "trainer_state.json":
        return {k: v for k, v in obj.items() if k != "log_history"}
    return obj


def fetch(out=CARDS):
    """Read the public repos (listings and small JSON files) into ``cards/sources/``."""
    import requests
    src = os.path.join(out, "sources")
    models, datasets, onnx = {}, {}, {}
    for t in pub.LABEL_TYPES:
        repo, _ = repo_id("model", t)
        listing = pub.fetch_repo_listing("model", repo)
        folder = os.path.join(src, t.lower())
        os.makedirs(folder, exist_ok=True)
        shas, trimmed = {}, {}
        for name in MODEL_SOURCES:
            r = requests.get(f"https://huggingface.co/{repo}/resolve/{listing['sha']}/{name}", timeout=60)
            r.raise_for_status()
            shas[name] = hashlib.sha256(r.content).hexdigest()
            text = _dump(trim(name, r.json()))
            trimmed[name] = hashlib.sha256(text.encode()).hexdigest()
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text)
        card = requests.get(f"https://huggingface.co/{repo}/resolve/{listing['sha']}/README.md", timeout=60)
        card.raise_for_status()
        commit = re.search(r"at commit `([0-9a-f]{40})`", card.text)
        models[t] = {"repo": repo, "revision": listing["sha"], "published_from_commit": commit and commit.group(1),
                     "sha256_of_published_file": shas, "sha256_of_committed_file": trimmed}
        repo, _ = repo_id("dataset", t)
        datasets[t] = {"repo": repo, **dataset_facts(pub.fetch_repo_listing("dataset", repo))}
        repo, _ = repo_id("onnx", t)
        onnx[t] = {"repo": repo, "revision": pub.fetch_repo_listing("model", repo)["sha"]}
    old = _read(src, "datasets.json") if os.path.exists(os.path.join(src, "datasets.json")) else {}
    for t in datasets:                                         # which copy is the wrong one is a human finding (#7)
        datasets[t]["holds_crops_of"] = (old.get(t) or {}).get("holds_crops_of", t)
    for name, obj in (("models.json", models), ("datasets.json", datasets), ("onnx.json", onnx),
                      ("constants.json", {"gate": hf_cards.GATE})):
        with open(os.path.join(src, name), "w", encoding="utf-8") as f:
            f.write(_dump(obj))


# ---------------------------------------------------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------------------------------------------------

def _retrain_train_rows(label_type):
    """Round 3's train rows for one type, from the split-sizes sentence of docs/retrain-2026-10.md."""
    with open(os.path.join(REPO, "docs", "retrain-2026-10.md"), encoding="utf-8") as f:
        text = " ".join(f.read().split())
    text = text[text.index("Split sizes (train / val / test / unseen):"):]
    sizes = re.search(rf"(?<!\w){label_type} ([\d,]+) / ([\d,]+) / ([\d,]+) / ([\d,]+)", text)
    return [int(x.replace(",", "")) for x in sizes.groups()]


def model_context(label_type, sources=None):
    """``hf_cards.model_card``'s input for a published round-3 model, from the committed sources."""
    src = sources or os.path.join(CARDS, "sources")
    d = {n: _read(src, label_type.lower(), n) for n in MODEL_SOURCES}
    train, val, test, heldout = _retrain_train_rows(label_type)
    metrics, rep = d["metrics.json"], d["calibration_report.json"]
    seen = (rep["n_fit"], metrics["test"]["n"], metrics["test_heldout"]["n"])
    if seen != (val, test, heldout):
        raise pub.PublishError(f"{label_type}: split sizes {seen} in the published files, {(val, test, heldout)} in "
                               f"docs/retrain-2026-10.md")
    counts = {"train": train, "val": val, "test": test, "test_heldout": heldout}
    return {"label_type": label_type, "model_repo": repo_id("model", label_type)[0],
            "dataset_repo": repo_id("dataset", label_type)[0], "metrics": metrics,
            "api_map": d["confidence_precision_map.json"], "calibration_report": rep, "trainer": d["trainer_state.json"],
            "training_run": d["training_run.json"], "generation_run": {},
            "dataset": {"split_counts": counts, "pano_sources": {"gsv": sum(counts.values())}, **HELD_OUT},
            "code_commit": _read(src, "models.json")[label_type]["published_from_commit"], "overrides": {}}


def model_readme(label_type):
    """The model repo's card, with the sourced failure modes and what the linked dataset really is."""
    ctx = model_context(label_type)
    ctx["overrides"] = {"failure_modes": hf_cards.failure_modes(label_type),
                        "dataset_note": DATASET_NOTE_CURBRAMP if label_type == "CurbRamp" else DATASET_NOTE}
    rev = _read(CARDS, "sources", "models.json")[label_type]["revision"]
    return hf_cards.model_card(ctx).replace(
        "with `publish_to_hf.py`.", f"with `publish_to_hf.py`; this card was rewritten later from the files of revision "
        f"`{rev[:7]}` and that repo's retrain results (`publish_cards.py`). The weights and the map did not change.")


LEGACY_RULES = ("A label is `incorrect` when its Disagree count exceeds its Agree count by more than 1, and `correct` "
                "when its Agree count exceeds its Disagree count by more than 2. Everything else is left out. The code "
                "then drew `correct` labels at random, up to 55% of the selection, and labels whose crop could not be made "
                "were lost afterwards.")
CROISSANT_NO_RECORDS = ("Records cannot be loaded with `mlcroissant` 1.1.1, which has no reader for the WebP images in this "
                        "repo; download the files instead.")
LEGACY_CROPS = ("Each Google Street View panorama was resized to 8192×4096 and a 2048² perspective view with a 90° field of "
                "view was rendered in the label's compass direction, looking level (pitch 0). Depth Anything V2 (metric, "
                "VKITTI, ViT-L) gave the depth at the label, the crop reaches `6100 / depth` pixels each way from the "
                "label (cut at the view's edge), and its long side was resized to 640 px.")
LEGACY_SPLIT = ("`split_data.py` shuffled the files of each class and cut them 70/15/15, one file at a time.")
LEGACY_LIMITS = (
    "**Related images can sit in different splits.** The split ignored panoramas, so two labels from one panorama can "
    "be in train and test. Scores measured on this test split are likely too high.",
    "**Votes by the AI validator are not excluded.** The rule used the platform's total vote counts, which include "
    "votes of the `SidewalkAI` account if it had voted on the label by then.",
    "**The current models were not trained on this.** They use other crops: corrected for camera tilt, centred on "
    "the label vertically too, sized with another depth model, from more deployments.",
    "**Little is recorded.** There is no file of votes, panorama ids, capture dates or random seed, so none is given "
    "here, and the selection cannot be reproduced exactly.",
    "**Coverage is uneven.** Labels exist where volunteers chose to label, and a few deployments supply most crops.")


def legacy_rules(facts):
    """The selection rule, and the class share the files really have (the two do not agree)."""
    share = sum(r["correct"] for r in facts["counts"].values()) / facts["n"]
    return (f"{LEGACY_RULES} In the published files {share:.1%} are `correct`, not 55%: why was not recorded. Either way the "
            "class balance is not how often labels are right.")


def legacy_summary(facts):
    """A ``dataset_summary``-shaped dict for the shared table helpers."""
    totals = {c: sum(r[c] for r in facts["counts"].values()) for c in pub.CLASSES}
    return {"n": facts["n"], "counts": facts["counts"], "splits": list(facts["counts"]), "class_totals": totals,
            "cities": facts["cities"], "content_hash": facts["content_hash"]}


def dataset_readme(label_type, facts=None):
    """The card of a 2025-08 dataset repo, or the warning notice when it holds another type's crops."""
    facts = facts or _read(CARDS, "sources", "datasets.json")[label_type]
    if facts["holds_crops_of"] != label_type:
        return wrong_content_notice(label_type, facts)
    name = facts["repo"].split("/")[-1]
    ds = legacy_summary(facts)
    split_dirs = {"train": "train", "val": "validation", "test": "test"}
    meta = {"task_categories": ["image-classification"], "size_categories": [hf_cards.size_category(facts["n"])],
            "pretty_name": f"Project Sidewalk {label_type} label validation crops (2025-08)",
            "tags": ["project-sidewalk", "accessibility", "sidewalks", "street-view", "crowdsourcing",
                     "label-validation", label_type.lower()],
            "configs": [{"config_name": "default", "data_files": [
                {"split": split_dirs[s], "path": f"{s}/*/*.webp"} for s in ds["splits"]]}]}
    same = facts["n"] - facts["n_distinct_images"]
    parts = [
        hf_cards.yaml_front_matter(meta), f"# {name}\n",
        f"Street-level image crops of crowdsourced [Project Sidewalk](https://projectsidewalk.org) **{label_type}** "
        f"labels, each marked **correct** (the image shows {hf_cards.LABEL_TYPE_DESCRIPTIONS[label_type]}) or "
        "**incorrect** by validation votes. Uploaded 2025-08-16 with the first generation of validator models. The "
        f"current [`{pub.model_repo_id(label_type)}`](https://huggingface.co/{pub.model_repo_id(label_type)}) was trained "
        "on newer data that has not been published.\n",
        f"- **Crops:** {facts['n']:,} WebP images, `<split>/<correct|incorrect>/<name>.webp`"
        + (f"; {same} are byte-for-byte repeats of another crop" if same else "") + ". The file name is "
        "the key; it is unique within the dataset.\n"
        f"- **Content hash:** `{facts['content_hash']}` (sha256 of the list of `<sha256>  <path>` lines of every crop, "
        "sorted by path).\n",
        "## How labels became correct or incorrect\n", legacy_rules(facts) + "\n",
        "## How a crop was made\n", LEGACY_CROPS + "\n",
        "## Splits\n", hf_cards._counts_table(ds), LEGACY_SPLIT + " The Hub config maps `val` to the `validation` "
        "split.\n",
        "## Cities\n", "| city | crops |\n|---|---|\n"
        + "".join(f"| {c} | {n:,} |\n" for c, n in facts["cities"].items())
        + f"| other deployments | {facts['n_other_crops']:,} |\n",
        "Counts are given for the deployments named here; the remaining crops come from other Project Sidewalk "
        "deployments.\n",
        "## Known problems\n", "".join(f"- {x}\n" for x in LEGACY_LIMITS),
        "## Intended use\n", hf_cards.intended_use_text(label_type) + " Do not compare a model's score on this test "
        "split with the scores on the current model card: the crops, votes and split differ.\n",
        "## Files\n", "| file | contents |\n|---|---|\n| `<split>/<class>/<name>.webp` | the crops |\n"
        "| `croissant.json` | Croissant 1.1 metadata with RAI 1.0 fields. " + CROISSANT_NO_RECORDS + " |\n",
        "## Versioning\n", f"This card describes revision `{facts['revision'][:7]}`; adding it changed no image. The rules "
        "above are read from the project's code; the upload itself recorded none. "
        + hf_cards._doi_sentence(None, "dataset") + "\n",
        "## Citation\n", "There is no paper for this dataset yet. Please cite Project Sidewalk and link the repository:\n",
        "```bibtex\n" + hf_cards.CITATION_BIBTEX + "\n```\n"]
    return hf_cards.link_issues("\n".join(parts))


def wrong_content_notice(label_type, facts):
    """The README of a dataset repo whose crops belong to another label type. Raises when the other repo's recorded crops
    are not the same by path and sha256, which the notice says (``push`` compares the live ones by sha256 only)."""
    other = facts["holds_crops_of"]
    source = _read(CARDS, "sources", "datasets.json")[other]
    other_rev = source["revision"]
    if source["content_hash"] != facts["content_hash"]:
        raise pub.PublishError(f"{facts['repo']} is recorded as holding {other} crops, but its content hash is not that of "
                               f"{source['repo']} at {other_rev[:7]}: the notice cannot say that every crop matches")
    meta = {"pretty_name": f"DO NOT USE: holds {other} crops, not {label_type}", "tags": ["project-sidewalk", "deprecated"]}
    return hf_cards.link_issues("\n".join([
        hf_cards.yaml_front_matter(meta), f"# {facts['repo'].split('/')[-1]}\n",
        f"> **Do not use this dataset for {label_type}.** Its {facts['n']:,} images are the **{other}** crops, uploaded here "
        f"by mistake on 2025-08-16. No {label_type} crops have been published.\n",
        f"Every crop matches [`{pub.dataset_repo_id(other)}`](https://huggingface.co/datasets/{pub.dataset_repo_id(other)}) "
        f"by path and sha256 (content hash `{facts['content_hash']}`, comparing this repo's revision "
        f"`{facts['revision'][:7]}` with that repo's `{other_rev[:7]}`). Use that repo "
        f"for {other} crops; its card describes them. A model trained or scored on this repo as {label_type} data "
        "learned or was tested on the wrong feature.\n",
        f"The [{label_type} model](https://huggingface.co/{pub.model_repo_id(label_type)}) was not trained on these files. "
        "The fault and its fix are tracked in issue #7.\n"]))


def dataset_croissant(label_type, facts=None):
    """Croissant 1.1 + RAI 1.0 for a 2025-08 dataset (images only: there is no table in the repo). Raises for a repo
    that holds another type's crops: correct-looking metadata would help people find the wrong data."""
    facts = facts or _read(CARDS, "sources", "datasets.json")[label_type]
    if facts["holds_crops_of"] != label_type:
        raise pub.PublishError(f"{facts['repo']} holds {facts['holds_crops_of']} crops, not {label_type}: no Croissant")
    plain = hf_croissant.plain_text
    rai = {
        "rai:dataCollection": f"{label_type} labels and their validation vote counts were read from Project "
                              "Sidewalk's rawLabels exports. "
                              "Panoramas are Google Street View. Capture dates were not recorded.",
        "rai:dataCollectionType": list(hf_croissant.COLLECTION_TYPES),
        "rai:dataCollectionMissingData": "Labels without a decisive vote margin were left out. The number left out was "
                                         "not recorded.",
        "rai:dataPreprocessingProtocol": plain(LEGACY_CROPS + " " + LEGACY_SPLIT),
        "rai:dataAnnotationProtocol": plain(legacy_rules(facts)),
        "rai:dataAnnotationPlatform": hf_croissant.ANNOTATION_PLATFORM,
        "rai:annotatorDemographics": hf_croissant.sentences(hf_croissant.ANNOTATOR_DEMOGRAPHICS)[0],
        "rai:machineAnnotationTools": "Depth Anything V2 (metric, VKITTI, ViT-L) sized each crop. Votes by the AI "
                                      "validator account were not excluded from the vote counts.",
        "rai:dataUseCases": plain(hf_cards.intended_use_text(label_type)),
        "rai:dataLimitations": plain(" ".join(LEGACY_LIMITS)),
        "rai:dataBiases": "Labels exist where volunteers chose to label, a few deployments supply most crops, only "
                          "labels with a decisive vote margin are included, and the classes are rebalanced.",
        "rai:personalSensitiveInformation": hf_croissant.PERSONAL_SENSITIVE,
        "rai:dataSocialImpact": hf_croissant.SOCIAL_IMPACT}
    doc = pub.build_croissant(legacy_summary(facts), label_type, facts["repo"], None, [], date_published="2025-08-16",
                              rai=rai)
    doc["description"] = (f"Street-level crops of Project Sidewalk {label_type} labels, marked correct or incorrect from "
                          f"validation votes. First upload, 2025-08-16. {facts['n']} crops; content hash "
                          f"{facts['content_hash']}. " + plain(CROISSANT_NO_RECORDS))
    doc["distribution"] = [d for d in doc["distribution"] if d["@id"] != "split-csv"]
    doc["recordSet"] = [r for r in doc["recordSet"] if r["@id"] != "labels"]
    problems = hf_croissant.lint(doc)
    if problems:
        raise pub.PublishError(f"{label_type} croissant.json: " + "; ".join(problems))
    return doc


def onnx_readme(label_type):
    """The card of a 2025-04 small ONNX model, from docs/distillation-2026-10/."""
    with open(os.path.join(REPO, "docs", "distillation-2026-10", f"bench_{label_type}.csv"), newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["variant"] == "tiny-int8-existing")
    repo, _ = repo_id("onnx", label_type)
    rev = _read(CARDS, "sources", "onnx.json")[label_type]["revision"]
    meta = {"library_name": "onnx", "pipeline_tag": "image-classification", "base_model": "facebook/dinov2-small",
            "tags": ["project-sidewalk", "accessibility", "onnx", "label-validation", label_type.lower()]}
    if row["accuracy"]:
        score = (f"On {int(row['n_crops']):,} of the `test` crops of the 2025-08 dataset: accuracy "
                 f"{float(row['accuracy']):.3f}, AUC {float(row['auc']):.3f}. **These are probably too high:** the model's "
                 "training data is not recorded and very probably overlaps those crops.")
    else:
        score = ("Never scored: the published dataset for this label type holds the crops of another type (issue #7), so "
                 "there was nothing to test it on.")
    return hf_cards.link_issues("\n".join([
        hf_cards.yaml_front_matter(meta), f"# {repo.split('/')[-1]}\n",
        f"An early, small classifier (uploaded 2025-04-18) that says whether a Project Sidewalk **{label_type}** label is "
        "correct or incorrect from a crop centred on it. It is not used by Project Sidewalk. For real use take "
        f"[`{pub.model_repo_id(label_type)}`](https://huggingface.co/{pub.model_repo_id(label_type)}).\n",
        "## What it is\n",
        f"A DINOv2 ViT-S/14 classifier with {float(row['params_m']):.1f}M parameters, stored as dynamic int8 ONNX "
        f"({float(row['size_mb']):.0f} MB). `id2label = {{0: correct, 1: incorrect}}`. The starting weights "
        "(`facebook/dinov2-small`) were worked out from the file, not recorded.\n",
        "## Scores\n", score + "\n",
        "## Known limits\n",
        "- Training labels, split and settings are not recorded, so it cannot be reproduced.\n"
        "- It has no confidence-to-accuracy map. Do not use the larger models' maps with it.\n"
        f"- Score one crop at a time: in a batch of 16 its probability moved by up to "
        f"{float(row['b16_vs_b1_max_abs_dprob']):.2f}, because dynamic int8 scales depend on the whole batch.\n",
        f"Measured in October 2026 by [sidewalk-validator-ai]({hf_cards.CODE_URL}); this card describes revision `{rev[:7]}`.\n"]))


def render_one(kind, label_type):
    """``{file name: text}`` for one repo, from committed files only."""
    if kind == "model":
        return {"README.md": model_readme(label_type)}
    if kind == "onnx":
        return {"README.md": onnx_readme(label_type)}
    out = {"README.md": dataset_readme(label_type)}
    if _read(CARDS, "sources", "datasets.json")[label_type]["holds_crops_of"] == label_type:
        out["croissant.json"] = _dump(dataset_croissant(label_type))
    return out


def card_dir(kind, label_type, out=CARDS):
    return os.path.join(out, kind, label_type.lower())


def render(kinds=KINDS, types=pub.LABEL_TYPES, out=CARDS):
    """Write every card. Offline and deterministic: a test checks that the committed files equal a fresh render."""
    for kind in kinds:
        for t in types:
            folder = card_dir(kind, t, out)
            os.makedirs(folder, exist_ok=True)
            for name, text in render_one(kind, t).items():
                with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                    f.write(text)


# ---------------------------------------------------------------------------------------------------------------------
# push
# ---------------------------------------------------------------------------------------------------------------------

def content_problems(label_type, facts, hashes, files):
    """Why a dataset's crops do not fit the card being pushed (the CurbRamp fault of issue #7); empty when they do.

    ``facts``: cards/sources/datasets.json; ``hashes``: ``{label type: set of live crop sha256}``; ``files``: the names
    about to be sent. A copied set may carry only the warning notice, and the original it was copied from is fine.
    """
    problems = []
    copies = [b if a == label_type else a for a, b in find_copies(hashes) if label_type in (a, b)]
    declared = facts[label_type]["holds_crops_of"]
    for other in copies:
        if declared != other and facts[other]["holds_crops_of"] != label_type:
            problems.append(f"the {label_type} dataset shares its crops with {other}, and neither is recorded as the copy")
    if declared != label_type:
        if declared not in copies:
            problems.append(f"recorded as holding {declared} crops, but the live crops do not match {declared}")
        if "croissant.json" in files:
            problems.append(f"the crops are {declared}'s, so only the warning notice may be published")
    return problems


def recorded_facts(kind):
    """What ``fetch`` recorded about one kind of repo, per label type."""
    return _read(CARDS, "sources", {"model": "models.json", "dataset": "datasets.json", "onnx": "onnx.json"}[kind])


def check_target(kind, label_type, lister, hashes, lists, out=CARDS):
    """``(plan, problems)`` for one repo; ``plan`` has what ``publish_to_hf.commit_push`` needs."""
    repo, repo_type = repo_id(kind, label_type)
    folder = card_dir(kind, label_type, out)
    names = [p for p, _ in pub.list_files(folder)]
    problems = [f"{n} is not a card file" for n in names if n not in ALLOWED or pub.forbidden_reason(n)]
    fresh = render_one(kind, label_type)
    if sorted(fresh) != sorted(names):
        problems.append(f"{folder} holds {sorted(names)}, a fresh render gives {sorted(fresh)}")
    for n in sorted(set(fresh) & set(names)):
        with open(os.path.join(folder, n), encoding="utf-8") as f:
            if f.read() != fresh[n]:
                problems.append(f"{n} differs from a fresh render; run `publish_cards.py render`")
    if pub.count_todos(folder):
        problems.append(f"the card has {pub.count_todos(folder)} '{hf_cards.TODO}' markers")
    try:
        if not pub.check_no_private_names(folder, pub.gate_terms(lists)):
            problems.append("the list of names to keep out is empty, so nothing was checked; give a --public-cities JSON "
                            "with non_public_terms, or use the cities API")
    except pub.PublishError as e:
        problems.append(str(e))
    listing = lister(repo_type, repo)
    recorded = recorded_facts(kind)
    if listing is None:
        problems.append("the repo does not exist or is not visible")
    elif listing["sha"] != recorded[label_type]["revision"]:
        problems.append(f"the live repo is at {listing['sha'][:7]}, the card describes "
                        f"{recorded[label_type]['revision'][:7]}; run fetch and render, and read the difference")
    if kind == "dataset":
        if listing is not None and content_hash(crops_in(listing["files"])) != recorded[label_type]["content_hash"]:
            problems.append("the live crops are not the ones the card describes")
        problems += content_problems(label_type, recorded, hashes, names)
    plan = {"folder": folder, "repo_id": repo, "repo_type": repo_type, "files": pub.list_files(folder), "todos": 0,
            "listing": listing, "listing_error": None, "deletes": []}
    return plan, problems


def push(kinds, types, yes=False, lists=None, api=None, lister=None):
    """Check every target, print the plan, and with ``yes`` commit. One problem anywhere stops every upload.
    A Hub failure part-way raises ``RemoteError`` naming what was committed, what failed and what was not tried."""
    if yes and api is None:
        api = pub._hf_api(required=True)
    lister = lister or ((lambda rt, r: pub.authenticated_listing(api, rt, r)) if api is not None
                        else pub.fetch_repo_listing)
    hashes, unlisted = {}, []
    if "dataset" in kinds:                    # all five, so a copy is seen even when one label type is asked for
        for t in pub.LABEL_TYPES:
            listing = lister("dataset", pub.dataset_repo_id(t))
            hashes[t] = {f["sha256"] for f in crops_in(listing["files"])} if listing else set()
            if not listing:
                unlisted.append(f"{pub.dataset_repo_id(t)} cannot be listed, so the crops cannot be compared with its crops")
    plans, found = [], []
    for kind in kinds:
        for t in types:
            plan, problems = check_target(kind, t, lister, hashes, lists)
            if kind == "dataset":
                problems += unlisted
            pub.print_plan(plan, yes)
            for p in problems:
                print(f"  REFUSED: {p}")
            found += [f"{plan['repo_id']}: {p}" for p in problems]
            plans.append((plan, f"--what {kind} --label_type {t}"))
    if found:
        raise pub.PublishError("nothing uploaded: " + "; ".join(found))
    if not yes:
        print("\n(dry run; add --yes to upload)")
        return
    for i, (plan, _) in enumerate(plans):
        try:
            pub.commit_push(api, plan, "Add card (metadata only; no data or weights changed)")
        except Exception as e:  # any Hub failure, including the Hub rejecting the card's YAML
            def ids(part):
                return ", ".join(p["repo_id"] for p, _ in part) or "none"
            raise pub.RemoteError(
                f"the upload to {plan['repo_id']} failed: {e}. Committed: {ids(plans[:i])}. Failed: {plan['repo_id']} (a "
                f"commit is all or nothing, but look at the repo: the answer may have been lost after it landed). Not tried: "
                f"{ids(plans[i + 1:])}. To send the rest: "
                + "; ".join(f"python publish_cards.py push {args} --yes" for _, args in plans[i:])) from e


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="read the public repos into cards/sources/")
    sub.add_parser("render", help="write every card from committed files, offline")
    q = sub.add_parser("push", help="check and upload the cards (dry run unless --yes)")
    q.add_argument("--label_type", choices=pub.LABEL_TYPES + ("all",), default="all")
    q.add_argument("--what", choices=KINDS + ("all",), default="all")
    q.add_argument("--yes", action="store_true", help="really upload")
    q.add_argument("--cities-api", default=pub.CITIES_API, help="where the public city list is read from")
    q.add_argument("--public-cities", help="a JSON file with public and non_public_terms, instead of --cities-api")
    args = p.parse_args(argv)
    try:
        if args.cmd == "fetch":
            fetch()
        elif args.cmd == "render":
            render()
        else:
            push(KINDS if args.what == "all" else (args.what,),
                 pub.LABEL_TYPES if args.label_type == "all" else (args.label_type,), args.yes,
                 pub.city_lists(args.cities_api, args.public_cities))
        return 0
    except pub.RemoteError as e:
        print(f"ERROR (Hub failure): {e}", file=sys.stderr)
        return pub.EXIT_REMOTE
    except pub.PublishError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return pub.EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
