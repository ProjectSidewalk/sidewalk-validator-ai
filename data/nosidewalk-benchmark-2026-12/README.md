# NoSidewalk test set (December 2026)

339 NoSidewalk labels in Chicago, Tucson, Oradell and Mexico City, each rated by one expert in production Gallery with
all votes and model verdicts masked. Built from the masked round of November 2026 (250 labels) and the Chicago top-up
of 2026-12-22 (91); two November labels, both in Mexico City, were never answered and are left out. Design:
[`docs/nosidewalk-2026-11.md`](../../docs/nosidewalk-2026-11.md).

Score a model with one command (`--predictions` takes `label_uid,p_correct` files; several are one ensemble):

```bash
python analysis/nosidewalk_benchmark.py score --predictions new.csv --split <the model's split.csv> \
    --compare data/nosidewalk-benchmark-2026-12/reference/fold*.csv
```

## Reference results

<!-- nosidewalk-benchmark:start -->
339 labels, 325 decided, 37 of them incorrect (cdmx 9, chicago-il 14, oradell-nj 2, tucson-az 12). With their weights those 37 count for about 16.

The five fold models as one ensemble (median score) reach a weighted AUC of **0.879 [0.826, 0.926]**, or 0.890 on the ratings as first given.
They vote Agree on 40% of labels (weighted) and are right on 196 of 199; agreeing with every label would be right 87.5% of the time.
Of the Chicago labels the ensemble calls incorrect, the rater confirmed 10 of 34 decided (11 of 31 as first rated).
<!-- nosidewalk-benchmark:end -->

Per city and tag: [`reference/report.md`](reference/report.md).

| File | What it is |
|---|---|
| `truth.csv` | The ratings. `verdict` is the reading under the current rule; `verdict_first_rated` is what was first entered. Both are `correct`, `incorrect` or `cant_tell` (Unsure) |
| `exclusions.csv` | Labels, block faces and panoramas that must stay out of training |
| `reference/fold0..4.csv` | The November 2026 five-model ensemble's scores, unchanged |
| `reference/report.md`, `.json` | That ensemble's results |
| `cells.csv` | The sampling counts behind `weight` |
| `SHA256SUMS` | Pins the ratings, sampling counts, exclusions and reference scores; `score` stops if one was edited |

To correct a rating, edit `verdict` and `note` in `truth.csv` and run `python analysis/nosidewalk_benchmark.py freeze`. It
redoes the pins, the reference report, and the results quoted here and in the design document. It stops, and writes
nothing, on any other rating value or if anything but ratings and notes changed.

## Rating rule

Judge only pavement that runs along the street. A strip about 2 ft wide against the curb is not a sidewalk (label
correct); a paved path about 3 ft or wider is (label incorrect), even against the curb. Walkways to a front door do not
count. A paved, walkable driveway that joins sidewalks on both sides continues the sidewalk (label incorrect).
SidewalkWebpage#6241 has examples.

Which ratings predate this rule:

- **November round (250 labels): all of them.** Four Chicago labels were rated again under the rule on 2026-12-22, by the
  same expert, who knew why they were being asked; all four became `correct`. How those four were picked is not recorded.
  In November three were Unsure and one was `incorrect`, and the earlier model had called all four incorrect. The other
  November ratings were not redone.
- **Chicago top-up (91 labels): some of them.** The rule was agreed while the top-up was being rated, and its driveway part
  was added later the same day. Which labels had been rated by then is not recorded, nor is any second look at them. None of
  the 85 ratings in the first export saved that day differs in the later ones.

Two top-up labels, `chicago-il:150774` and `chicago-il:177534`, are `incorrect` because the rater disagreed with
NoSidewalk and changed their type instead of voting.

`chicago-il:95493` is different: it is borderline and stays `correct`. The rater agreed with NoSidewalk in November. The
2026-12-22 public export has it as SurfaceProblem with the tag "narrow sidewalk", and the rater, asked about it, considers
that type acceptable too and did not withdraw the rating. Who changed its type, and when, is not recorded.

## Reading the scores

- **Weights.** Labels were drawn by city and by an earlier model's verdict (`stratum`); `weight` undoes that. It is the
  number of eligible labels a row stands for: eligible labels in the city / labels scored there x scored labels in the
  stratum / answered labels in the stratum. Unsure counts as answered. Each city's weights sum to its eligible labels
  (`cells.csv`), so weighted numbers describe the eligible labels of these four cities, for any model.
- **Few negatives.** Every AUC here, the pooled one included, rests on few incorrect labels, and a handful carry most of the
  weight. A comparison of two models largely turns on those rows. Per-city and per-tag AUCs are rougher still, and no label
  has a severity.
- **Intervals.** They resample the rated labels within each city and stratum, and pick the Agree labels again each time.
  Where a stratum has no misses they are too narrow; read the Wilson bound beside them.
- **One rater.** There is no measure yet of how often a second expert would agree. A second rater should not
  open `truth.csv` or `reference/` first: they show the verdicts, strata and model scores.
- **Not a tuning set.** Fix the Agree threshold elsewhere. The 40 % coverage row picks its threshold from scores alone,
  so it is safe for comparing models that have none.
- **Leakage.** These ratings are now public votes, and `data_generation.py` has no switch for `exclusions.csv` yet: a new
  training set can contain these labels. `score --split` takes one split file per model and stops when a test label, block
  face or panorama is in the fitted rows, or when a file cannot be checked. An ordinary split file names no block faces
  (`data_generation.py` fills them only with `--verdict-unit face`); it is accepted, and the report says that faces were not
  checked. With `--allow-overlap` the report carries a warning.
