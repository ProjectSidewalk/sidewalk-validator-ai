# Truncated pano-store files in round-3 training (#144), December 2026

**Question.** Some pano-store JPEGs are 13312×6656 while the recorded panorama is 16384×8192: the
file holds only the top-left 26×13 of the 32×16 tile grid. Both are 2:1, so `read_store_panorama`'s
aspect check passes them, and crops are cut from the wrong frame. How many round-3 rows sit on such
files, and does it hurt the served validators?

**Answer.** Only a few rows are affected, and they barely move the metrics. **No retrain is needed.**
- **452 of 64,465 rows (0.7%), on 409 panos**, are truncated, and at most **1.6% of any type's positive rows**. They are concentrated in columbus-oh (277) and cdmx (159).
- **The validators do misjudge the flagged crops.** Mean p_correct on the flagged correct test rows is 0.23–0.74, against 0.85–0.93 on the rest, and AUC on the flagged rows alone is 0.25–0.67.
- **There are too few flagged rows to matter.** Dropping them raises test AUC by at most 0.003 (SurfaceProblem, paired 95% CI 0.001–0.005).
- **In serving the failure is not safe.** The AI disagrees with nothing on these panos, because the Disagree maps are held back. But the crops push wrong labels *up* as well as right labels down: 10 of the 20 wrong test labels on truncated panos score p_correct > 0.9, against 554 of 3,966 (14%) on good panos. So a wrong Agree looks more likely there, not less. (20 labels on 19 panos: the direction is clear, the size isn't.)
- **The fix belongs upstream.** Recover the files in the store, then add a recorded-size check to training (#144) and serving (sidewalk-ai-api#32).

## Method

Script: `analysis/store_truncation.py`. klone run dir: `/gscratch/makelab/jfroehli/truncation-2026-12/`.

1. **`rows`** joins each type's round-3 `split.csv` (`retrain-2026-10/<Type>/split.csv`; it holds the decoded native size) to the
   rawLabels snapshot's recorded `pano_width/height`. The join is on `label_uid = city:label_id`, with
   `validate="one_to_one"`. Each row is then classed `ok`, `truncated_13of16` (native 13312×6656, recorded 16384×8192)
   or `mismatch_other`.
2. **`store`** reads only the JPEG header of every file in the klone staging stores. It writes one row per
   (store, city, pano_id), with native and recorded size, mtime and bytes.
3. **`impact`** compares the round-3 test AUC with and without the flagged rows. The test predictions
   (`predictions.csv`) come from the round-3 run. The comparison is a paired bootstrap that resamples panos,
   stratified within city, 2,000 draws, seed 0.

Two jobs ran. **44276284** finished `rows`, then hit its 3 h limit in `store`: a MultiIndex `.loc` per file was the
bottleneck, now replaced by a dict. **44290132** reran `store` (1 h 06) and **44290133** ran `impact`.

| artifact (klone) | sha256 |
|---|---|
| `truncation-2026-12/store_census.csv` | `d93127314c5ed92c07c33649b2aa204e5fdd25e5ef1ac7419e5a4079661b53ec` |
| `truncation-2026-12/rows/rows.csv` | `e63068b26008d7217968360ebde9aefd347ce154d6a3f882e2e8411e3952001f` |

The per-row and per-pano lists stay on klone. The aggregates are in `docs/store-truncation-2026-12/`,
with the hashes of both files in `sha256.txt`.

## Results

### Size pairs (`size_pairs.csv`)

The bulk of the rows (57.0k) are 16384×8192 with a matching record, and 6.7k are genuine 13312×6656 with a
matching record. The pairs that disagree:

| native | recorded | rows | panos |
|---|---|---:|---:|
| 13312×6656 | 16384×8192 | **452** | **409** |
| 16384×8192 | 13312×6656 | 155 | 120 |
| 16384×8192 | 3328×1664 | 9 | 5 |
| 13312×6656 | 3328×1664 | 2 | 2 |

The reverse pair (a full-size file whose label records the smaller size) is a separate problem. It is mostly
seattle-wa, which accounts for 164 of the 166 `mismatch_other` rows. There, labels placed against a
13312-wide frame are now cropped from a 16384-wide image. It is not part of the truncation fix.

### Rows by type and class (`by_type_class.csv`, `by_type_split.csv`)

| type | positive (`correct`) rows flagged, all splits | all flagged |
|---|---|---:|
| CurbRamp | 45 / 5,740 (0.8%) | 86 |
| NoCurbRamp | 101 / 9,982 (1.0%) | 137 |
| Obstacle | 27 / 9,293 (0.3%) | 55 |
| SurfaceProblem | 136 / 8,717 (1.6%) | 173 |
| Crosswalk | 0 / 1,716 | 1 |

(Train-only flagged counts are in
`by_type_split.csv`.) With at most 1.6% of positive rows flagged, retraining won't pay; recovering the
files, then re-cropping, is enough.

### Test impact (`impact_predictions.csv`)

"Flagged" in this table is every size mismatch: the 65 truncated test rows plus 21 `mismatch_other` rows (the
reverse pair above: 2 CurbRamp, 5 NoCurbRamp, 7 Obstacle, 7 SurfaceProblem). The truncated rows alone are in the
second table.

| type | test n | flagged | AUC all | AUC unflagged | Δ [95%] | AUC flagged | p_correct, correct rows: flagged / rest |
|---|---:|---:|---:|---:|---|---:|---|
| CurbRamp | 1,479 | 16 | 0.9676 | 0.9685 | −0.0009 [−0.0017, −0.0003] | 0.67 | 0.56 / 0.93 |
| NoCurbRamp | 2,613 | 25 | 0.9336 | 0.9349 | −0.0013 [−0.0024, −0.0003] | 0.42 | 0.74 / 0.89 |
| Obstacle | 2,266 | 11 | 0.8805 | 0.8821 | −0.0016 [−0.0031, −0.0004] | 0.25 | 0.23 / 0.87 |
| SurfaceProblem | 2,255 | 33 | 0.8964 | 0.8994 | −0.0030 [−0.0050, −0.0014] | 0.60 | 0.53 / 0.85 |
| Crosswalk | 445 | 1 | 0.9798 | 0.9797 | +0.0001 | — | — |

Truncated rows only (point estimates, recomputed from the same `rows.csv` and `predictions.csv`):

| type | truncated test rows | AUC on them | Δ when dropped | wrong labels with p_correct > 0.9: truncated / ok |
|---|---:|---:|---:|---|
| CurbRamp | 14 | 0.60 | −0.0010 | 4 of 10 / 8% |
| NoCurbRamp | 20 | 0.39 | −0.0010 | 3 of 4 / 10% |
| Obstacle | 4 | 0.00 | −0.0007 | 1 of 1 / 22% |
| SurfaceProblem | 26 | 0.60 | −0.0015 | 2 of 4 / 16% |
| Crosswalk | 1 | — | +0.0001 | 0 of 1 / 8% |

- The flagged crops are close to chance, which is expected when a crop is cut from the wrong frame.
- The deltas are real but small; flagged rows are about 1% of the test set.
- The flagged-row AUCs rest on 11–33 rows each and are descriptive only.

### Store files on klone (`store_by_status.csv`)

| store | ok | truncated | other |
|---|---:|---:|---:|
| context-arms (full size) | 15,351 | **169** | 32 |
| round4-disagree | 56 | 0 | 0 |
| s8ps_4k (4096×2048 downscales) | — | — | 29,626 (expected) + 1,459 with no record |

- **Truncated files by city:** columbus-oh 131, cdmx 33, pittsburgh-pa 5. There are 1,688 genuine 13312×6656 files (recorded the same).
- **The truncation is old.** Every truncated file's mtime falls between 2020-07-21 and 2021-08-25; the staging copies preserve mtime.
- **The klone stores are a small subset of production.** The production store's own dry run found far more, for example 396 truncated files in pittsburgh-pa against 5 here. That recovery work is in sidewalk-panorama-tools.
- **The downscaled store can't be checked by size.** A 4096×2048 downscale of a truncated original is still 2:1, so `s8ps_4k` hides truncation. Rows cropped from it need the full-size store's status, joined by (city, pano_id).

## Not done

- **No re-crop experiment.** The plan's step 3(c) was to re-crop flagged rows from a (0,0)-padded 16384×8192 canvas. It was cut because the impact on the test set is already below 0.003 AUC.
- **No pixel spot check.** That check was only needed to set up 3(c).

## Follow-ups

1. **Re-sync and re-crop after recovery.** Once production recovery finishes (sidewalk-panorama-tools refetch mode), re-sync the klone stores (`context-arms`, and regenerate `s8ps_4k` from the recovered originals). Then re-crop the 452 flagged rows before the next retrain.
2. **Training guard (#144): done.** Every script that cuts pixels out of the store compares the file's size with the one the label records (`data_generation.size_mismatch`), per label because one panorama's labels can record different sizes. A mismatch is written as `size_mismatch`, never used, and counted; so are the files whose size proves nothing (`size_unverified`). A mismatch counts toward the same stops as `bad_pano`, and each run prints the refused labels per city. A resumed `data_generation.py` run tries its flagged `ok` rows again, so resuming round 3's directory and splitting again would drop these rows; an existing `split.csv` is not changed by that and still lists the old crops, which stay on disk. Nothing was re-cut or retrained for this: the published crops, splits and numbers are as they were.
   - **Round 3 under the rule:** 616 of its 64,465 rows (1.0%) would now be refused: CurbRamp 104 of 10,437, NoCurbRamp 225 of 18,162, Obstacle 80 of 16,894, SurfaceProblem 206 of 15,852, Crosswalk 1 of 3,120. That is 86 rows of `test` and none of `test_heldout`. (Two of the 618 rows whose sizes differ pass: their factor is 4.)
   - **The crop-constant sweep** (`crop-constant-2026-11.md`) re-cut round 3's CurbRamp and SurfaceProblem rows from the same files, so 310 of its 26,289 rows (1.2%) are such crops, the same ones in every arm. A run in a fresh work directory refuses them and breaks its own G2 gate; `preflight` now says so before any re-cut. See that document's section 8.1.
3. **Serving guard (sidewalk-ai-api#32).** The same check is needed in serving. Until then the served validators can Agree with wrong labels on these panos, as the results above show.
4. **Reverse pairs.** The 155 rows that are 16384 native / 13312 recorded, mostly seattle-wa, are refused by the same rule (follow-up 2). Why those files exist is still open.
