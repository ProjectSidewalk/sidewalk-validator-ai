---
task_categories:
  - image-classification
size_categories:
  - "1K<n<10K"
pretty_name: "Project Sidewalk NoCurbRamp label validation crops (2025-08)"
tags:
  - project-sidewalk
  - accessibility
  - sidewalks
  - street-view
  - crowdsourcing
  - label-validation
  - nocurbramp
configs:
  - config_name: default
    data_files:
      - split: train
        path: "train/*/*.webp"
      - split: validation
        path: "val/*/*.webp"
      - split: test
        path: "test/*/*.webp"
---

# sidewalk-validator-ai-dataset-nocurbramp

Street-level image crops of crowdsourced [Project Sidewalk](https://projectsidewalk.org) **NoCurbRamp** labels, each marked **correct** (the image shows a missing curb ramp (a corner or crossing that should have a ramp but does not)) or **incorrect** by validation votes. Uploaded 2025-08-16 with the first generation of validator models. The current [`projectsidewalk/sidewalk-validator-ai-nocurbramp`](https://huggingface.co/projectsidewalk/sidewalk-validator-ai-nocurbramp) was trained on newer data that has not been published.

- **Crops:** 9,150 WebP images, `<split>/<correct|incorrect>/<name>.webp`; 2 are byte-for-byte repeats of another crop. The file name is the key; it is unique within the dataset.
- **Content hash:** `030c96387a028587053039a11df0607a6443f456e86a7ce7dd47abf9d161eeb0` (sha256 of the list of `<sha256>  <path>` lines of every crop, sorted by path).

## How labels became correct or incorrect

A label is `incorrect` when its Disagree count exceeds its Agree count by more than 1, and `correct` when its Agree count exceeds its Disagree count by more than 2. Everything else is left out. The code then drew `correct` labels at random, up to 55% of the selection, and labels whose crop could not be made were lost afterwards. In the published files 58.0% are `correct`, not 55%: why was not recorded. Either way the class balance is not how often labels are right.

## How a crop was made

Each Google Street View panorama was resized to 8192×4096 and a 2048² perspective view with a 90° field of view was rendered in the label's compass direction, looking level (pitch 0). Depth Anything V2 (metric, VKITTI, ViT-L) gave the depth at the label, the crop reaches `6100 / depth` pixels each way from the label (cut at the view's edge), and its long side was resized to 640 px.

## Splits

| split | correct | incorrect | total | share incorrect |
|---|---|---|---|---|
| train | 3,714 | 2,690 | 6,404 | 0.420 |
| val | 796 | 576 | 1,372 | 0.420 |
| test | 797 | 577 | 1,374 | 0.420 |
| **all** | 5,307 | 3,843 | 9,150 | 0.420 |

`split_data.py` shuffled the files of each class and cut them 70/15/15, one file at a time. The Hub config maps `val` to the `validation` split.

## Cities

| city | crops |
|---|---|
| amsterdam | 270 |
| blackhawk-hills-il | 7 |
| cdmx | 155 |
| chicago-il | 1,808 |
| cliffside-park-nj | 12 |
| columbus-oh | 336 |
| knox-oh | 33 |
| la-piedad | 4 |
| mendota-il | 727 |
| newberg-or | 287 |
| oradell-nj | 135 |
| pittsburgh-pa | 309 |
| seattle-wa | 3,595 |
| spgg | 142 |
| st-louis-mo | 113 |
| teaneck-nj | 528 |
| other deployments | 689 |

Counts are given for the deployments named here; the remaining crops come from other Project Sidewalk deployments.

## Known problems

- **Related images can sit in different splits.** The split ignored panoramas, so two labels from one panorama can be in train and test. Scores measured on this test split are likely too high.
- **Votes by the AI validator are not excluded.** The rule used the platform's total vote counts, which include votes of the `SidewalkAI` account if it had voted on the label by then.
- **The current models were not trained on this.** They use other crops: corrected for camera tilt, centred on the label vertically too, sized with another depth model, from more deployments.
- **Little is recorded.** There is no file of votes, panorama ids, capture dates or random seed, so none is given here, and the selection cannot be reproduced exactly.
- **Coverage is uneven.** Labels exist where volunteers chose to label, and a few deployments supply most crops.

## Intended use

Training and evaluating validators for Project Sidewalk NoCurbRamp labels, and research on crowd label quality. Not suitable for estimating how common a feature is in a city: labels exist where volunteers chose to label, and the classes are rebalanced. Do not compare a model's score on this test split with the scores on the current model card: the crops, votes and split differ.

## Files

| file | contents |
|---|---|
| `<split>/<class>/<name>.webp` | the crops |
| `croissant.json` | Croissant 1.1 metadata with RAI 1.0 fields. Records cannot be loaded with `mlcroissant` 1.1.1, which has no reader for the WebP images in this repo; download the files instead. |

## Versioning

This card describes revision `e737c59`; adding it changed no image. The rules above are read from the project's code; the upload itself recorded none. No DOI has been minted for this dataset yet.

## Citation

There is no paper for this dataset yet. Please cite Project Sidewalk and link the repository:

```bibtex
@inproceedings{saha2019projectsidewalk,
  author    = {Saha, Manaswi and Saugstad, Michael and Maddali, Hanuma Teja and Zeng, Aileen and Holland, Ryan and Bower, Steven and Dash, Aditya and Chen, Sage and Li, Anthony and Hara, Kotaro and Froehlich, Jon},
  title     = {Project Sidewalk: A Web-based Crowdsourcing Tool for Collecting Sidewalk Accessibility Data at Scale},
  booktitle = {Proceedings of the 2019 CHI Conference on Human Factors in Computing Systems},
  year      = {2019},
  doi       = {10.1145/3290605.3300292}
}
```
