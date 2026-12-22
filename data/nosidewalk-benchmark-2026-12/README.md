# NoSidewalk test set (December 2026)

339 NoSidewalk labels in Chicago, Tucson, Oradell and Mexico City, each rated by one expert in production Gallery with
all votes and model verdicts masked. Built from the masked round of November 2026 (250 labels) and the Chicago top-up
of 2026-12-22 (91); two November labels were never answered and are left out. Design:
[`docs/nosidewalk-2026-11.md`](../../docs/nosidewalk-2026-11.md).

Score a model with one command (`--predictions` takes `label_uid,p_correct` files; several are one ensemble):

```bash
python analysis/nosidewalk_benchmark.py score --predictions new.csv --split <the model's split.csv> \
    --compare data/nosidewalk-benchmark-2026-12/reference/fold*.csv
```

| File | What it is |
|---|---|
| `truth.csv` | The ratings. `verdict` is the reading under the current rule; `verdict_first_rated` is what was first entered |
| `exclusions.csv` | Labels, block faces and panoramas that must stay out of training |
| `reference/fold0..4.csv` | The November 2026 five-model ensemble's scores, unchanged |
| `reference/report.md`, `.json` | That ensemble's results |
| `SHA256SUMS` | Pins the ratings, exclusions and reference scores; the script refuses an edited `truth.csv` |

## Rating rule

Judge only pavement that runs along the street. A strip about 2 ft wide against the curb is not a sidewalk (label
correct); a paved path about 3 ft or wider is (label incorrect), even against the curb. Walkways to a front door do not
count. A paved, walkable driveway that joins sidewalks on both sides continues the sidewalk (label incorrect).
SidewalkWebpage#6241 has examples.

The strip rule was settled during the top-up. Four Chicago labels whose November rating or note turned on it were rated
again on 2026-12-22, with the rater knowing why; all four became `correct`. The other November ratings were not redone.
Two top-up labels are `incorrect` because the rater changed their type instead of voting.

## Reading the scores

- **Weights.** Labels were drawn by an earlier model's verdict and by city; `weight` undoes that. Weighted numbers
  describe the eligible labels of these four cities, for any model.
- **Few negatives.** 37 labels are incorrect, 14 of them in Chicago and 2 in Oradell. Per-city and per-tag AUCs are
  rough, and no label has a severity.
- **One rater.** There is no measure yet of how often a second expert would agree.
- **Not a tuning set.** Fix the Agree threshold elsewhere. The 40 % coverage row picks its threshold from scores alone,
  so it is safe for comparing models that have none.
- **Leakage.** These ratings are now public votes, and `data_generation.py` has no switch for `exclusions.csv` yet: a new
  training set can contain these labels. `score --split` stops when it does.
