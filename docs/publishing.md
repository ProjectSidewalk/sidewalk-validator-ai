# Publishing models and datasets to Hugging Face

[`publish_to_hf.py`](../publish_to_hf.py) replaces the manual uploads of 2025
([#7](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/7); cards are part of
[#2](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/2)). It reads the same output root as every
other pipeline step ([`running-on-hyak.md`](running-on-hyak.md)) and, by default, only stages, without network or
token:

```bash
python publish_to_hf.py --label_type CurbRamp --out /path/to/output   # writes CurbRamp/publish/{model,dataset}/
```

| folder | contents |
|---|---|
| `publish/model/` | `model.safetensors`, `config.json`, `preprocessor_config.json` from the best checkpoint (the one `evaluate.py` scores: `best_model_checkpoint` in the latest checkpoint's `trainer_state.json`); that `trainer_state.json` trimmed to its log history and best-checkpoint fields; the map from `calibration/calibrate.py` renamed `confidence_precision_map.json`, with its `calibration_report.json`; `metrics.json`; `training_run.json`; the model card |
| `publish/dataset/` | crops as `<split>/<class>/<city>_<label_id>.webp`, placed by `split.csv` (never by listing a directory), hard-linked or copied (`--link-mode copy`); `split.csv` with `crop_path` rewritten to that layout; `manifest.csv`; this type's `deployment_priors.json` entry; `generation_run.json`; `dataset_info.json`; `SHA256SUMS`; `croissant.json` (Croissant 1.1 with RAI fields, below); the dataset card |

## The October 2026 publish

The round-3 models were published on 2026-10-26 with `--push-staged --what model --allow-todo --yes` (the cards
keep their DOI and dataset-hash `TODO:` markers), one commit per model repo,
from a machine without the crops (they live on klone). `--what model` stages and pushes the model repo alone; the
card's dataset content hash becomes a `TODO` until the dataset is published from the crop machine
(`--what dataset` stages both and uploads the dataset). The five dataset repos are therefore still the 2025-08-16
uploads (train / val / test: Crosswalk 1,108 / 237 / 240, NoCurbRamp 6,404 / 1,372 / 1,374, Obstacle 3,576 / 765 /
769, SurfaceProblem 4,766 / 1,021 / 1,024, CurbRamp the Crosswalk files), and the CurbRamp dataset is still a copy of
the Crosswalk one; republishing them is the open half of
[#7](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/7). sidewalk-ai-api pins the five model
revisions ([sidewalk-ai-api#22](https://github.com/ProjectSidewalk/sidewalk-ai-api/pull/22)) and serves its own copy
of each map, checked by sha256 against the hub file ([#25](https://github.com/ProjectSidewalk/sidewalk-ai-api/pull/25)).
Updating the API after a publish is manual and all-or-nothing: `accuracy_mappings/<type>.json`, the revision and
sha256 in `sidewalk_ai_api/model_map.py`, `accuracy_mappings/provenance.json` and `tests/hub_accuracy_maps.json`
move together, or its build, startup or tests fail.

## Private deployments

Training cities include private deployments. The city lists, read from `/v3/api/cities` or `--public-cities
<file>`, drive two independent checks: private deployments are *removed* from every list and source string ("and N
non-public deployments"), their per-city metrics are pooled into one `non_public` row, manifest rows from them are
dropped and a dataset staging is refused when `split.csv` holds one; then a survivor gate reads every staged text
file and refuses on any case-insensitive hit for any non-public id, display name or hostname the API lists.
`staging.json` records the lists used and `--push-staged` runs the gate again.

## What staging refuses

Staging stops instead of publishing the wrong thing. It refuses training-only files (`optimizer.pt`,
`scheduler.pt`, `rng_state*.pth`, `training_args.bin`, `scaler.pt`, any `checkpoint-*` directory) and checks every
staged folder for them again before upload. It also refuses:

- a manifest with any row whose `label_type` is not `--label_type`, a missing crop, or a `label_uid` that is not
  `<city>:<label_id>`;
- a map whose `calibration_report.json` names another label type or none, or a `run_key.json` for another type;
- a `split.csv` whose sha256 differs from the one `fine_tune_classifier.py` recorded in `dinov2/run_key.json`
  (the split changed after training);
- a `predictions.csv` with duplicate rows or that does not cover exactly the split's `val`/`test`/`test_heldout`
  rows (metrics and map from another split); this check runs only when `metrics.json` or a map exists, since
  without them the card has no evaluation to tie to the split;
- a dataset whose content hash (the sha256 of `SHA256SUMS`) equals another staged label type's;
- a label-level split ([#3](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/3),
  `analysis/split_leak.py`): a `split.csv` with a non-blank `pano_id` in more than one of `train`, `val`, `test` and
  `test_heldout` (structural, no marker needed), or a `dinov2/training_run.json` that records `split_mode`. Such a
  model's test numbers are inflated by design. Both are checked again before `--push-staged`, and the cards refuse
  a recorded `split_mode` too.

Two weaker checks only warn: file times out of order (weights newer than predictions, predictions newer than
metrics or map), and the `train` split against the images per epoch implied by `trainer_state.json` (steps per
epoch × 8 × 4, which flags the CurbRamp/Crosswalk swap, 103 × 32 ≈ 3,300 images against 1,108 crops, but cannot
tell two similar-sized sets apart). The absolute pano-store paths (`pano_path`, `pano_store`) and the store marker
text are dropped from the published CSV and JSON files.

## Cards

The cards follow the Hugging Face model and dataset templates and are filled from the files above: the evaluation
table from `metrics.json`; the prior, ECE, gate coverage and the confidence at which each verdict reaches 0.92
from the map and its report; class balance, split sizes, cities, capture years and content hash from `split.csv`.
What the pipeline does not record goes in `<out>/<label_type>/card_overrides.json`:

```json
{"failure_modes": ["..."], "split_seed": 42, "dataset_license": "<hub license id>", "doi": "...", "model_doi": "...",
 "dataset_note": "...", "rai": {"rai:dataBiases": "..."}}
```

`dataset_note` replaces the dataset-hash `TODO:` of a model whose training data is not published.
Anything still unknown is written as `TODO:` (the DOI lines just say none has been minted yet). The dataset
license is the exception: with no `dataset_license` (or `--dataset-license`), the card has no license metadata and
no license line.

### Croissant metadata

`croissant.json` describes the dataset in [Croissant 1.1](https://docs.mlcommons.org/croissant/docs/croissant-spec-1.1.html)
with the [RAI 1.0](https://docs.mlcommons.org/croissant/docs/croissant-rai-spec.html) fields (`hf_croissant.py`);
`conformsTo` names both. It has two record sets: `labels` (`split.csv`, every column described in
`publish_to_hf.CROISSANT_FIELDS`) and `crops` (the WebP files, with split and class read from the path).

- **The RAI block** holds 18 `rai:` properties, built from the redacted dataset summary, the staged `split.csv`
  and `manifest.csv` (private deployments already dropped), the prior and generation run as the card receives
  them, and the card's own sentences. It never says `TODO:`: a sentence whose input is missing is left out, and a
  property with nothing left is omitted. Only `rai:dataCollectionType` is a list.
- **Two RAI properties are left out on purpose**, `dataCollectionTimeframe` and `dataManipulationProtocol`:
  `mlcroissant` 1.1.1 parses them only as `dataCollectionTimeFrame` and `dataDataManipulationProtocol` and ignores
  the spec's spelling without a warning. Staging refuses either spelling.
- **Changing the wording**: add a `rai` object to `card_overrides.json`, keyed by the prefixed name, then restage
  (an override edited after staging is not applied by `--push-staged`):

  ```json
  {"rai": {"rai:dataBiases": "Replacement text."}}
  ```

  A bare key (`dataBiases`) is refused with the prefixed name in the message.
- **Staging refuses** (`hf_croissant.lint`) an unknown `rai:` key, a list where the RAI spec and `mlcroissant` do not
  both allow several values, an empty value, a `TODO:` marker, text matching a short list of licence words
  (`hf_croissant.LICENCE_STEMS`; licence terms go in the `license` field, and the list is a guard, not a
  classifier), and a `conformsTo` without both URIs. `--push-staged` runs the same lint on the staged file again, so a
  rule tightened since staging asks for a restage.
- **A `split.csv` column with no description** is left out of the `labels` record set with a warning, recorded in
  `publish/staging.json` as `croissant_undescribed_columns` and printed again before `--push-staged`. A test keeps
  `CROISSANT_FIELDS` in step with `data_generation.MANIFEST_COLUMNS`.
- **Validation**: staging validates the file with `mlcroissant` when it is installed and records the result in
  `publish/staging.json` (`croissant_validated`, `croissant_warnings`; that file is not uploaded); `--push-staged`
  prints it. The klone environment does not have `mlcroissant`, so a staging there records `false`. Validate on a
  machine that has it (`pip install mlcroissant==1.1.1`, the version CI pins):

  ```bash
  mlcroissant validate --jsonld ROOT/CurbRamp/publish/dataset/croissant.json
  ```

  It exits 0 when there are only warnings.
- **No licence id, no `license` field.** Croissant 1.1 lists `license` (and `datePublished`, taken from the
  generation run's start) as required, and `mlcroissant` only warns when they are missing, so a file staged without
  `--dataset-license` validates with a warning but is not strictly conforming.

## Cards for the repos already published

[`publish_cards.py`](../publish_cards.py) is for the repos as they are on the Hub today
([#2](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/2),
[#7](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/7)). It needs no weights and no crops, and can send
only `README.md` and `croissant.json`.

```bash
python publish_cards.py fetch       # public listings and small JSON files -> cards/sources/
python publish_cards.py render      # offline -> cards/{model,dataset,onnx}/<type>/
python publish_cards.py push        # dry run over all 15 repos; --label_type and --what narrow it, --yes uploads
```

| folder | what it holds |
|---|---|
| `cards/model/` | the round-3 model cards, with known failure modes in place of the `TODO:` |
| `cards/dataset/` | cards and Croissant files for the 2025-08 datasets. CurbRamp holds the Crosswalk crops, so it gets a warning notice and no Croissant file |
| `cards/onnx/` | short cards for the five small ONNX models of 2025-04 |
| `cards/failure_modes.json` | the failure modes. Each number is a pointer to a file and cell, read when a card is rendered |
| `cards/sources/` | the published files the cards read, with the revision and sha256 of each original |

`push` refuses a card that differs from a fresh render, has a `TODO:`, holds a name from the keep-out list, or describes
another revision than the live one. It also refuses when that list is empty, as with a plain `--public-cities` file: the check
would pass without checking anything. It compares the crops of all five datasets by sha256 and refuses a dataset card or Croissant
file for crops that belong to another label type (`content_problems`), or when any of the five cannot be listed, even if
only one label type is pushed. `holds_crops_of` in `cards/sources/datasets.json`
records which of two equal sets is the misplaced one: a person decides that, and `fetch` keeps it. After a dataset is
republished with `publish_to_hf.py`, set it back to the label type; that upload brings its own card, so the
`cards/dataset/` entry is then out of date and `push` refuses it.

An upload adds a revision that differs only in those card files, and the revisions sidewalk-ai-api pins are untouched.
If the Hub fails part-way, the error lists what was committed, what failed, what was not tried, and the commands for the
rest. Afterwards, record the new revisions and commit the result:

```bash
python publish_cards.py fetch
python publish_cards.py render
python analysis/model_calibration_report.py   # its Models line prints the revisions; a test compares it with a fresh render
```

The card on the Hub names the revision it was written from, which is the one before the upload. The re-rendered card in
`cards/` names the new one. That difference alone is no reason to push again: a second push would only move it on by one.

The Croissant files validate, but `mlcroissant` 1.1.1 cannot load records from these repos: it has no reader for WebP images.

The calibration of the served maps, per label type, is in
[`model-calibration-2026-12.md`](model-calibration-2026-12.md).

## Pushing

```bash
python publish_to_hf.py --label_type CurbRamp --out ROOT --what model  # model only, no crops needed; private cities removed
python publish_to_hf.py --label_type CurbRamp --out ROOT --push-staged --what model --allow-todo --yes   # cards keep 2–3 TODOs
python publish_to_hf.py --audit                                        # live repos: stray files, overlapping datasets
python publish_to_hf.py --label_type CurbRamp --out ROOT --push        # restage, then dry run
python publish_to_hf.py --label_type CurbRamp --out ROOT --push --yes
python publish_to_hf.py --label_type CurbRamp --out ROOT --push-staged --yes   # upload as staged, after editing a card
python publish_to_hf.py --label_type CurbRamp --out ROOT --push --yes --create-repo --repo-prefix <user>/test-validator
python publish_to_hf.py --prune-remote --label_type all [--yes]        # delete stray training files only
```

The dry run prints the files and sizes, the remote head, the remote files the commit would delete, and what share
of the staged crops (by sha256) already sits in each other label type's dataset repo. With `--yes`, which needs
`huggingface_hub>=0.34.4` and a token (`HF_TOKEN` or `huggingface-cli login`), each repo gets exactly one
`create_commit` holding every addition and deletion, based on the head the preview listed. A concurrent change
makes it fail instead of interleaving, an interrupted push leaves the repo as it was, `.gitattributes` stays, and
history is not rewritten, so the revisions sidewalk-ai-api pins keep resolving. (`upload_folder` is avoided: with
`hf_xet` installed, huggingface_hub 2.x splits a large folder into many commits.) `--yes` is refused, for both
repos before either is touched, while a card still contains `TODO:` (unless `--allow-todo`), when a remote cannot be
listed, when more than 5% of the crops are found in another type's dataset repo, or when another type's crops carry
no sha256 to compare. Repos under the `projectsidewalk` namespace (in any letter case) are never created; under
another namespace, `--create-repo` creates them private. `--push` restages, so hand edits to the cards are lost;
`--push-staged` uploads `publish/` as it is, after checking that nothing but the two `README.md` cards changed since
staging (`publish/staging.json`), that the crops still match `SHA256SUMS`, and that the best checkpoint is
unchanged. `--prune-remote` deletes only the training-only files, one commit per repo, and the old blobs stay in
history. Exit code 3 means any Hub failure: unreachable, a listing that failed, or a `create_repo`/`create_commit`
the Hub rejected. The dataset and model repos are two separate commits. If the second fails, the first has landed;
the error names it and prints the `--push-staged --what model --yes` (or `dataset`) command that uploads the rest.

Two practical points for a dataset upload. Make it a private test round with the full CurbRamp set
(`--push --yes --create-repo --repo-prefix <user>/test-validator`), since a commit of ~5,000 additions and
deletions is not exercised offline. Then push CurbRamp before Crosswalk: while the CurbRamp repo still holds the
Crosswalk crops, an unchanged Crosswalk set is refused at 100% overlap against it, as it should be.

## Depth-sized crops only

Serving (sidewalk-ai-api) sizes every crop as `int(6100 / depth_m)` around the label, with the Depth Anything V2
ViT-B (vKITTI) metric depth. Staging, and `--push-staged` again, refuses a run that was not cut that way
([#21](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/21)):

- `generation_run.json` or `dinov2/training_run.json` records `fixed_crop_half_px` (the fixed-size ablation of
  [#51](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/51)) or `job_window_crops` (the crop-job
  windows of [#53](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/53));
- either record names a `depth_encoder` other than `vitb` or a `depth_dataset` other than `vkitti`
  (`fine_tune_classifier.py` copies the encoder into `training_run.json`, so it is read there too);
- either record names a `crop_depth_constant` other than 6100 (`SERVED_CROP_DEPTH_CONSTANT`, a literal that must
  equal `data_generation.CROP_DEPTH_CONSTANT`): the 4000 and 8000 arms of the constant sweep
  ([`crop-constant-2026-11.md`](crop-constant-2026-11.md)) record theirs, and the refusal names it;
- whatever the records say, any row of `split.csv`, or any `ok` row of `manifest.csv`, has no `depth_m` (blank,
  non-numeric, non-finite or ≤ 0), or a `crop_half_px` more than 1 px from `int(6100 / depth_m)`; a file without
  either column is refused too. The staged copies in `publish/dataset/` are checked again before upload.

The records are optional; the rows are not, so a fixed-size or whole-view dataset staged without its
`generation_run.json` is still refused. Every row of `split.csv` counts, whatever its `status` column says, because
a crop is published for each of them; in `manifest.csv` only the `ok` rows have a crop. The 1 px tolerance covers
`depth_m` stored to 4 decimals (17 of 64,465 round-3 rows are off by one, none by more). Under about 0.55 m that
rounding moves the size by more than 1 px, and any size the rounding allows is accepted (no round-3 depth is under
2.4 m). Refusals give row counts, never a label or a city.

### Publishing a model that is not depth-sized

A whole-view or fixed-size model is refused by design, with or without its records. That includes NoSidewalk, whose
crop is the whole view (`--fixed-crop-half-px 1024`, [nosidewalk-2026-11.md](nosidewalk-2026-11.md)); it is also not
among this script's `--label_type` choices. Publishing such a model takes, in this order:

1. sidewalk-ai-api renders that crop for that label type, released and deployed;
2. a reviewed pull request here that adds the label type to `LABEL_TYPES` if it is new and gives `check_depth_sized`
   the served rule for that type alone (for NoSidewalk: `fixed_crop_half_px` 1024 recorded, and every row's
   `crop_half_px` 1024), with tests, leaving the depth rule in force for every other type;
3. cards that describe that crop (`hf_cards.py` writes the depth-sized description today).

Deleting or editing a record, filling in `depth_m`, widening the tolerance or skipping the check is not a fix: the
published model would be fed crops in serving that it was not trained on.
