---
license: mit
library_name: transformers
pipeline_tag: image-classification
base_model: facebook/dinov2-large
tags:
  - project-sidewalk
  - accessibility
  - sidewalks
  - street-view
  - dinov2
  - label-validation
  - obstacle
metrics:
  - accuracy
  - roc_auc
  - f1
  - precision
  - recall
model-index:
  - name: sidewalk-validator-ai-obstacle
    results:
      - task:
          type: image-classification
          name: "Label validation"
        dataset:
          type: unpublished
          name: "sidewalk-validator-ai-obstacle dataset (not published)"
          split: test
        metrics:
          - type: accuracy
            value: 0.8142
            name: Accuracy
          - type: balanced_accuracy
            value: 0.8054
            name: "Balanced accuracy"
          - type: roc_auc
            value: 0.8828
            name: "AUC (incorrect)"
          - type: f1
            value: 0.808
            name: "Macro F1"
---

# sidewalk-validator-ai-obstacle

A binary image classifier that checks one crowdsourced [Project Sidewalk](https://projectsidewalk.org) **Obstacle** label: given a crop of street-level imagery centred on the label, it predicts whether the label is **correct** (the image shows an obstacle in the pedestrian path) or **incorrect**. It is `facebook/dinov2-large` fine-tuned with a two-class head (`id2label = {0: correct, 1: incorrect}`) by [sidewalk-validator-ai](https://github.com/ProjectSidewalk/sidewalk-validator-ai).

## Intended use

Automatic validation of new Obstacle labels in Project Sidewalk. [sidewalk-ai-api](https://github.com/ProjectSidewalk/sidewalk-ai-api) rebuilds the crop from the panorama and label point, runs this model, and looks the verdict's confidence up in `confidence_precision_map.json`. [SidewalkWebpage](https://github.com/ProjectSidewalk/SidewalkWebpage) records the verdict as an Agree/Disagree vote by the `SidewalkAI` account only when that estimated accuracy is at least **0.92** (`ai-validation-min-accuracy`); otherwise it is stored as Unsure. The model is one input to label quality, not a replacement for human validation.

Out of scope: finding features in whole panoramas (that is RampNet's job), other label types, and imagery that is not a label-centred crop made the same way as the training crops.

## Training data

[`projectsidewalk/sidewalk-validator-ai-dataset-obstacle`](https://huggingface.co/datasets/projectsidewalk/sidewalk-validator-ai-dataset-obstacle) holds an earlier selection (uploaded 2025-08-16), **not** the data this model was trained on, which has not been published. Labels are taken as correct or incorrect from **human** validation votes only (AI votes excluded); a label is correct when its Agree votes exceed its Disagree votes by more than 2, incorrect when its Disagree votes exceed its Agree votes by more than 1, and otherwise takes a project expert's verdict if there is one. Split sizes: train 10,554, val 2,262, test 2,266, test_heldout 1,812 (tucson-az and 2 non-public deployments). The split is grouped by panorama (no panorama in two splits), stratified by class, seeded, with optional whole held-out cities (`split_data.py`).

## How the input crop is made

The panorama is resized to 8192×4096. A 2048² perspective view with a 90° field of view is rendered **centred on the label** (`sidewalk-panorama-tools`), with rig-tilt correction from the label's camera pitch and roll (beta = 0.95). Depth Anything V2 (metric, VKITTI, ViT-B) estimates the depth at the view centre; the crop half-width is `6100 / depth_m` pixels, clipped to the view, and the crop's long side is resized to 640 px (training crops are stored as WebP quality 95).

**Deployment order.** The model expects tilt-corrected crops, so the serving API must apply the same correction ([sidewalk-ai-api#17](https://github.com/ProjectSidewalk/sidewalk-ai-api/pull/17)).

## Preprocessing and training

Inference uses this repo's `preprocessor_config.json` (`BitImageProcessor`: resize shortest edge 256, centre-crop 224, ImageNet mean/std); load it with `use_fast=False` to match the API's PIL path. Training adds `RandomResizedCrop(224, scale=(0.7, 1.0))` and horizontal flips; validation uses the processor itself. Hugging Face `Trainer`, learning rate 1e-5, batch 8 × 4 gradient accumulation, 10% warm-up, 25 epochs, seed 42. The published weights are the checkpoint with the best validation macro_f1 (0.816; `checkpoint-6930`); `trainer_state.json` keeps the full log history.

```python
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

processor = AutoImageProcessor.from_pretrained("projectsidewalk/sidewalk-validator-ai-obstacle", use_fast=False)
model = AutoModelForImageClassification.from_pretrained("projectsidewalk/sidewalk-validator-ai-obstacle").eval()
probs = model(**processor(Image.open("crop.webp").convert("RGB"), return_tensors="pt")).logits.softmax(-1)[0]
verdict = model.config.id2label[int(probs.argmax())]   # "correct" or "incorrect"
```

## Evaluation

From `metrics.json` (`evaluate.py`), on the best checkpoint. The verdict is the argmax with ties going to `correct`, as in the API.

**What the scores were measured on.** Crops made by the same pipeline as the training crops, scored against human votes from Project Sidewalk (the crowd's, plus project-team accounts' where the dataset used them), not against a field audit. `test` holds other panoramas from the deployments the model was trained on, so it says how the model does where it has already seen data. `test_heldout` holds 3 deployments with no labels in training; it is the number to read before using the model in a new place. Neither split has the class mix of new labels.

| slice | n (correct / incorrect) | accuracy | balanced accuracy | AUC | macro-F1 |
|---|---|---|---|---|---|
| test (cities seen in training) | 2,266 (1,305 / 961) | 0.814 | 0.805 | 0.883 | 0.808 |
| test_heldout (held-out cities) | 1,812 (587 / 1,225) | 0.724 | 0.759 | 0.868 | 0.716 |
| hard (test + test_heldout rows an earlier deployed model got wrong) | 11 (9 / 2) | 0.455 | 0.667 | 0.556 | 0.450 |

Per class:

| slice | class | precision | recall | F1 | support |
|---|---|---|---|---|---|
| test | correct | 0.823 | 0.864 | 0.843 | 1,305 |
| test | incorrect | 0.801 | 0.747 | 0.773 | 961 |
| test_heldout | correct | 0.547 | 0.857 | 0.668 | 587 |
| test_heldout | incorrect | 0.906 | 0.660 | 0.764 | 1,225 |
| hard | correct | 1.000 | 0.333 | 0.500 | 9 |
| hard | incorrect | 0.250 | 1.000 | 0.400 | 2 |

Recall at precision on the test split (in brackets, the score threshold that achieves it, rounded to nearest; `metrics.json` has it in full):

| class | P ≥ 0.90 | P ≥ 0.92 | P ≥ 0.95 | P ≥ 0.99 |
|---|---|---|---|---|
| correct | 0.664 (≥ 0.999986) | 0.605 (≥ 0.9999983) | 0.000 (≥ n/a) | 0.000 (≥ n/a) |
| incorrect | 0.384 (≥ 0.99999928) | 0.000 (≥ n/a) | 0.000 (≥ n/a) | 0.000 (≥ n/a) |

## Calibration

`confidence_precision_map.json` maps the model's softmax confidence for its verdict to the estimated probability that the verdict is right. It is fitted by `calibration/calibrate.py` with isotonic regression, reweighted from the training class mix to the deployment class prior, and is a drop-in for `sidewalk-ai-api/accuracy_mappings/obstacle.json`.

Lowest confidence at which the map reaches the 0.92 gate:

| verdict | confidence at the gate |
|---|---|
| correct | 1 |
| incorrect | never reaches the gate |

Deployment prior: correct 0.642, incorrect 0.358 under the training margin rule (correct at net human Agree > 2, incorrect at net human Disagree > 1) (from rawLabels of amsterdam, auckland, bayonne-fr, blackhawk-hills-il, burnaby, cdmx, chandigarh-india, chicago-il, cliffside-park-nj, clifton-nj, columbus-oh, cuenca, danville-il, detroit-mi, fort-wayne-in, gainesville-fl, hackensack-nj, houston-tx, knox-oh, la-ca, la-piedad, laurens-ia, madison-wi, maywood-nj, mendota-il, newberg-or, newport-ky, niagara-falls-ny, oradell-nj, paterson-nj, pittsburgh-pa, rancagua-chile, richmond-va, santiago-chile, sao-paulo-brazil, seattle-wa, spgg, st-louis-mo, teaneck-nj, tucson-az, vancouver-wa, virden-il, walla-walla-wa, waltham-ma, washington-dc, west-chester-pa, human votes only (and 8 non-public deployments), measured 2026-10-20). Fitted on 2,262 `val` rows; evaluated on 2,266 `test` rows, reweighted to the same prior.

Overall expected calibration error (ECE): 0.0476.

| verdict | n | weighted share | precision | ECE | coverage at 0.92 | precision at 0.92 |
|---|---|---|---|---|---|---|
| correct | 1,370 | 0.645 | 0.860 | 0.0467 | 0.475 | 0.959 |
| incorrect | 896 | 0.355 | 0.753 | 0.0549 | 0.000 | n/a |

**Held back:** the `incorrect` map is capped at 0.9199: every threshold whose fitted accuracy is higher serves 0.9199 instead, so that verdict never reaches the 0.92 gate and never becomes a vote. Reason: first ship of a retrained revision: the deployment prior is under review (issue [#56](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/56)) and the revision has no production outcomes to fit on yet.
For `incorrect` the cap changes nothing: the uncapped map never reached the gate either.

The map is fitted on the validation split, which also selected the checkpoint, so it is mildly optimistic.

## Known failure modes and limitations

- Trained and evaluated only on Google Street View panoramas from Project Sidewalk deployments (the list under Calibration is where the class mix was counted, not the list of training deployments: it includes the held-out tucson-az); performance elsewhere, and on other imagery, is unmeasured beyond the held-out cities above. The training data came from every deployment with Google Street View labels except the ones held out, so no other deployment is an unseen-city test.

- Test metrics are on the training class mix (about 55:45 correct:incorrect). Production traffic is mostly correct labels, so precision on `incorrect` verdicts is lower in deployment than the test table suggests; the calibrated map accounts for this, the raw metrics do not.
- The `hard` slice is small; read its numbers with wide error bars.
- Correct/incorrect comes from crowd votes, which are themselves noisy; only decisively voted labels are used, so borderline cases are under-represented.
- A crop made without the tilt correction, or with a different depth model, is out of distribution.
- New places: AUC falls from 0.88 on `test` to 0.87 on the deployments held out of training (drop 0.015, 95% CI -0.010 to 0.040). Averaged within each held-out deployment it is 0.79, which is nearer to what one new deployment would see. This is one training run, not an average over seeds.
- New countries: the only held-out deployment outside the US scored AUC 0.67 (n = 993, 83 correct / 910 incorrect). One deployment cannot tell a country effect from that deployment's own streets and imagery. Check a sample of the model's votes before using it in a new country.
- `incorrect` verdicts are less reliable than the `test` table suggests: reweighted to the deployment prior, 75% of them are right. The published map keeps every `incorrect` verdict below the gate.
- New places, by deployment: over the three held-out deployments together, gated `correct` votes have an estimated precision of 0.97 when reweighted to the deployment prior, but only 0.90 as counted (34 of 325 votes wrong), which is below the 0.92 gate. In two of them it is 0.74 reweighted against 0.43 as counted (12 of 21 votes wrong) and 0.89 against 0.69 (11 of 35 wrong), below the 0.92 gate either way.
- Stairs: AUC 0.40 on 47 held-out crops tagged `stairs`, worse than chance, with 35 such crops in training; 83% of the held-out ones come from one deployment, and their crowd labels may themselves be doubtful.
- Its `correct` verdicts reach the gate only at a confidence of exactly 1.0, where 46% of the `test` `correct` verdicts sit. A small numerical difference in serving can move verdicts across that line.
- Faulty source photos: of the 64,465 training and evaluation crops of all five types, 452 were cut from truncated panorama files, so those crops are off target. Another 166 came from files whose size disagrees with the label's record for a different reason; whether those are off target was not measured. The model can confidently confirm a wrong label on such a photo; check that the panorama file is whole before scoring.

## Files

| file | contents |
|---|---|
| `model.safetensors`, `config.json` | weights and `Dinov2ForImageClassification` config |
| `preprocessor_config.json` | the image processor used in validation, evaluation and serving |
| `confidence_precision_map.json` | confidence → estimated accuracy, per verdict (the API's format) |
| `calibration_report.json` | prior, ECE and gate coverage of that map (when present) |
| `metrics.json` | the evaluation above |
| `trainer_state.json` | trimmed: log history and best checkpoint only |
| `training_run.json` | seed, epochs, the final attempt's start and finish time (UTC), Slurm job id, git commit, package versions, generation settings (when present) |

## Lineage

| year | work | relation |
|---|---|---|
| 2019 | Weld et al., ASSETS'19 ([doi](https://doi.org/10.1145/3308561.3353798)) | First deep-learning auto-validation of Project Sidewalk labels on depth-sized crops. |
| 2022 | Duan et al., ASSETS'22 ([doi](https://doi.org/10.1145/3517428.3550381)) | Validated training data and cross-city transfer; the direct ancestor of this pipeline. |
| 2023 | Oquab et al., DINOv2 ([arXiv](https://arxiv.org/abs/2304.07193)) | The pretrained backbone. |
| 2024 | Yang et al., Depth Anything V2 ([code](https://github.com/DepthAnything/Depth-Anything-V2)) | Metric depth that sizes each crop. |

Published from [sidewalk-validator-ai](https://github.com/ProjectSidewalk/sidewalk-validator-ai) at commit `e313251c2571cb2a585835f812eaac85b851b7b4` with `publish_to_hf.py`; this card was rewritten later from the files of revision `64b082c` and that repo's retrain results (`publish_cards.py`). The weights and the map did not change.

## Citation

No DOI has been minted for this model yet.

There is no paper for this model yet. Please cite Project Sidewalk and link the training repository:

```bibtex
@inproceedings{saha2019projectsidewalk,
  author    = {Saha, Manaswi and Saugstad, Michael and Maddali, Hanuma Teja and Zeng, Aileen and Holland, Ryan and Bower, Steven and Dash, Aditya and Chen, Sage and Li, Anthony and Hara, Kotaro and Froehlich, Jon},
  title     = {Project Sidewalk: A Web-based Crowdsourcing Tool for Collecting Sidewalk Accessibility Data at Scale},
  booktitle = {Proceedings of the 2019 CHI Conference on Human Factors in Computing Systems},
  year      = {2019},
  doi       = {10.1145/3290605.3300292}
}
```
